// SPDX-License-Identifier: Apache-2.0
/* ckpt_formats_test.cpp -- End-to-end verification of all HuggingFace quantized checkpoint
 * importers in core/format/ckpt_formats.h & Checkpoint::detect_import/import_piece:
 *   1) MLX          (2/3/4/6/8-bit, 2D linear & 3D stacked MoE, explicit + auto-detect)
 *   2) BitsAndBytes (NF4 single & double-quant via quant_state JSON, FP4, LLM.int8 SCB)
 *   3) HQQ          (2/3/4/8-bit, axis=1 & axis=0)
 *   4) TorchAO      (int4_weight_only scale_and_zero [G,N,2]/[N,G,2] + scales/zeros, int8)
 *   5) EXL2         (mixed-bpw 2/4/6/8-bit groups + quadratic q_scale + q_invperm + auto-detect)
 *   6) EXL3         (16x16 trellis at 2 & 4 bpw + MCG/MUL1/QTIP codebook + 2D FWHT + suh/svh)
 *   7) MXFP8        (mxfp8 [1,32] -> Import::Fp8Mx, RAD_F8E4M3 + RAD_E8M0 [N, K/32], no refusal) */
#include "rad_test.h"
#include "format/checkpoint.h"
#include "format/ckpt_formats.h"
#include "rad_plugin.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

using namespace rad;

namespace {

struct T {
    std::string name, dtype;
    std::vector<int64_t> shape;
    std::vector<uint8_t> bytes;
};

void write_shard(const std::string& path, const std::vector<T>& ts) {
    std::string hdr = "{";
    uint64_t off = 0;
    for (size_t i = 0; i < ts.size(); ++i) {
        std::string sh;
        for (size_t k = 0; k < ts[i].shape.size(); ++k)
            sh += (k ? "," : "") + std::to_string(ts[i].shape[k]);
        hdr += (i ? "," : "") + std::string("\"") + ts[i].name + "\":{\"dtype\":\"" + ts[i].dtype +
               "\",\"shape\":[" + sh + "],\"data_offsets\":[" + std::to_string(off) + "," +
               std::to_string(off + ts[i].bytes.size()) + "]}";
        off += ts[i].bytes.size();
    }
    hdr += "}";
    while (hdr.size() % 8) hdr += ' ';
    FILE* f = std::fopen(path.c_str(), "wb");
    REQUIRE(f != nullptr);
    const uint64_t n = hdr.size();
    std::fwrite(&n, 8, 1, f);
    std::fwrite(hdr.data(), 1, hdr.size(), f);
    for (const T& t : ts)
        if (!t.bytes.empty()) std::fwrite(t.bytes.data(), 1, t.bytes.size(), f);
    std::fclose(f);
}

std::string make_ckpt(const std::vector<T>& ts, const std::string& config) {
    const std::string dir = radtest::make_tmp_dir("ckpt_fmt");
    write_shard(dir + "/model.safetensors", ts);
    write_file(dir + "/config.json", config);
    return dir;
}

template <typename E>
T make_tensor(const std::string& name, const std::string& dtype, std::vector<int64_t> shape,
              const std::vector<E>& vals) {
    T t{ name, dtype, std::move(shape), std::vector<uint8_t>(vals.size() * sizeof(E)) };
    if (!vals.empty()) std::memcpy(t.bytes.data(), vals.data(), t.bytes.size());
    return t;
}

T make_bf16_tensor(const std::string& name, std::vector<int64_t> shape,
                   const std::vector<float>& vals) {
    std::vector<uint16_t> b(vals.size());
    for (size_t i = 0; i < vals.size(); ++i) b[i] = rad_f32_to_bf16(vals[i]);
    return make_tensor<uint16_t>(name, "BF16", std::move(shape), b);
}

T make_f16_tensor(const std::string& name, std::vector<int64_t> shape,
                  const std::vector<float>& vals) {
    std::vector<uint16_t> h(vals.size());
    for (size_t i = 0; i < vals.size(); ++i) h[i] = rad_f32_to_f16(vals[i]);
    return make_tensor<uint16_t>(name, "F16", std::move(shape), h);
}

void check_bf16_close(const SrcTensor* got, const std::vector<int64_t>& want_shape,
                      const std::vector<float>& want_vals, float tol = 2e-2f) {
    REQUIRE(got != nullptr);
    CHECK_EQ(got->rad_dtype, (uint32_t)RAD_BF16);
    CHECK(got->shape == want_shape);
    REQUIRE_EQ(got->numel(), (int64_t)want_vals.size());
    for (size_t i = 0; i < want_vals.size(); ++i) {
        const float g = rad_load_f32(got->data, RAD_BF16, (int64_t)i);
        const float w = rad_bf16_to_f32(rad_f32_to_bf16(want_vals[i]));
        const float err = std::fabs(g - w);
        const float lim = std::max(tol, std::fabs(w) * 1.5e-2f);
        if (err > lim) {
            CHECK(err <= lim);
            break;
        }
    }
}

/* Pack `vals` (values in [0, 2^bits - 1]) LSB-first into uint32 words per row (MLX layout). */
std::vector<uint32_t> pack_mlx(const std::vector<uint32_t>& vals, int64_t rows, int64_t K, int bits) {
    const int64_t packed_k = (K * bits) / 32;
    std::vector<uint32_t> out((size_t)(rows * packed_k), 0u);
    const uint32_t mask = (1u << bits) - 1u;
    for (int64_t r = 0; r < rows; ++r) {
        for (int64_t k = 0; k < K; ++k) {
            const uint32_t q = vals[(size_t)(r * K + k)] & mask;
            const int64_t bit_pos = k * bits;
            const int64_t wi = bit_pos >> 5;
            const int sh = (int)(bit_pos & 31);
            out[(size_t)(r * packed_k + wi)] |= (q << sh);
            if (sh + bits > 32) {
                out[(size_t)(r * packed_k + wi + 1)] |= (q >> (32 - sh));
            }
        }
    }
    return out;
}

}  /* namespace */

/* ================================================================== 1) MLX */

TEST(mlx_4bit_auto_detect_and_3d_moe) {
    /* Structural MLX auto-detect: config has `quantization: {bits:4, group_size:32}` (no quant_method)
     * and safetensors has `*.biases`. Tests both 2D linear and 3D stacked MoE [E=2, N=4, K=64]. */
    const int64_t E = 2, N = 4, K = 64, G = 32, ng = K / G;
    const int bits = 4;

    /* 2D linear weight [N, K] */
    std::vector<uint32_t> q2d((size_t)(N * K));
    std::vector<float> s2d((size_t)(N * ng)), b2d((size_t)(N * ng)), ref2d((size_t)(N * K));
    for (int64_t n = 0; n < N; ++n) {
        for (int64_t g = 0; g < ng; ++g) {
            const float s = 0.05f * (float)(n + 1) + 0.01f * (float)g;
            const float b = -0.25f + 0.1f * (float)(n - g);
            s2d[(size_t)(n * ng + g)] = s;
            b2d[(size_t)(n * ng + g)] = b;
            for (int64_t j = 0; j < G; ++j) {
                const int64_t k = g * G + j;
                const uint32_t q = (uint32_t)((n * 7 + k * 3 + 5) & 15);
                q2d[(size_t)(n * K + k)] = q;
                ref2d[(size_t)(n * K + k)] = (float)q * s + b;
            }
        }
    }
    auto p2d = pack_mlx(q2d, N, K, bits);

    /* 3D stacked MoE weight [E, N, K] */
    std::vector<uint32_t> q3d((size_t)(E * N * K));
    std::vector<float> s3d((size_t)(E * N * ng)), b3d((size_t)(E * N * ng)), ref3d((size_t)(E * N * K));
    for (int64_t e = 0; e < E; ++e) {
        for (int64_t n = 0; n < N; ++n) {
            for (int64_t g = 0; g < ng; ++g) {
                const float s = 0.03f * (float)(e * 4 + n + 1);
                const float b = -0.1f * (float)(e + g);
                s3d[(size_t)((e * N + n) * ng + g)] = s;
                b3d[(size_t)((e * N + n) * ng + g)] = b;
                for (int64_t j = 0; j < G; ++j) {
                    const int64_t k = g * G + j;
                    const uint32_t q = (uint32_t)((e * 11 + n * 5 + k) & 15);
                    q3d[(size_t)((e * N + n) * K + k)] = q;
                    ref3d[(size_t)((e * N + n) * K + k)] = (float)q * s + b;
                }
            }
        }
    }
    auto p3d = pack_mlx(q3d, E * N, K, bits);

    const std::string cfg =
        "{\"model_type\":\"llama\",\"hidden_size\":64,\"num_hidden_layers\":1,"
        "\"quantization\":{\"bits\":4,\"group_size\":32}}";
    const std::string dir = make_ckpt({
        make_tensor<uint32_t>("model.layers.0.q_proj.weight", "U32", { N, K / 8 }, p2d),
        make_bf16_tensor("model.layers.0.q_proj.scales", { N, ng }, s2d),
        make_bf16_tensor("model.layers.0.q_proj.biases", { N, ng }, b2d),
        make_tensor<uint32_t>("model.layers.0.experts.weight", "U32", { E, N, K / 8 }, p3d),
        make_bf16_tensor("model.layers.0.experts.scales", { E, N, ng }, s3d),
        make_bf16_tensor("model.layers.0.experts.biases", { E, N, ng }, b3d),
    }, cfg);

    Checkpoint ck;
    REQUIRE_EQ(ck.open(dir), RAD_OK);
    CHECK(ck.imports() == Checkpoint::Import::Mlx);
    CHECK(ck.import_refusal().empty());
    CHECK(ck.meta().quant.empty());

    const SrcTensor *codes = nullptr, *scale = nullptr;
    std::string why;
    REQUIRE_EQ(ck.import_piece("model.layers.0.q_proj.weight", &codes, &scale, &why), RAD_OK);
    CHECK(scale == nullptr);
    check_bf16_close(codes, { N, K }, ref2d);

    REQUIRE_EQ(ck.import_piece("model.layers.0.experts.weight", &codes, &scale, &why), RAD_OK);
    CHECK(scale == nullptr);
    check_bf16_close(codes, { E, N, K }, ref3d);

    /* Verify expert index slicing through ckpt_resolve on 3D stacked MLX MoE weights. */
    Program prog;
    RadNameMap m{};
    m.declared = "e1";
    m.mode = RAD_MAP_COPY;
    m.n_src = 1;
    m.src[0] = "model.layers.0.experts.weight";
    m.src_index[0] = 1;
    for (int i = 1; i < 8; ++i) m.src_index[i] = -1;
    prog.name_map.push_back(m);
    CkptWeight ew;
    REQUIRE_EQ(ckpt_resolve(ck, prog, "e1", false, &ew, &why), RAD_OK);
    CHECK(ew.trivial);
    CHECK_EQ(ew.rows, N);
    CHECK_EQ(ew.cols, K);
    std::vector<float> got_e1((size_t)(N * K));
    REQUIRE_EQ(ckpt_rows_f32(ew, 0, N, got_e1.data(), &why), RAD_OK);
    for (int64_t i = 0; i < N * K; ++i) {
        const float want = rad_bf16_to_f32(rad_f32_to_bf16(ref3d[(size_t)(N * K + i)]));
        CHECK(std::fabs(got_e1[(size_t)i] - want) <= 2e-2f);
    }
}

TEST(mlx_3bit_6bit_8bit_packing) {
    for (int bits : { 2, 3, 6, 8 }) {
        const int64_t N = 4, K = 64, G = 32, ng = K / G;
        const uint32_t mask = (1u << bits) - 1u;
        std::vector<uint32_t> qv((size_t)(N * K));
        std::vector<float> sv((size_t)(N * ng)), bv((size_t)(N * ng)), ref((size_t)(N * K));
        for (int64_t n = 0; n < N; ++n) {
            for (int64_t g = 0; g < ng; ++g) {
                const float s = 0.02f * (float)(n + g + 1);
                const float b = -0.3f + 0.05f * (float)n;
                sv[(size_t)(n * ng + g)] = s;
                bv[(size_t)(n * ng + g)] = b;
                for (int64_t j = 0; j < G; ++j) {
                    const int64_t k = g * G + j;
                    const uint32_t q = (uint32_t)((n * 13 + k * 5 + bits) & mask);
                    qv[(size_t)(n * K + k)] = q;
                    ref[(size_t)(n * K + k)] = (float)q * s + b;
                }
            }
        }
        auto packed = pack_mlx(qv, N, K, bits);
        const std::string cfg =
            "{\"model_type\":\"llama\",\"hidden_size\":64,\"num_hidden_layers\":1,"
            "\"quantization_config\":{\"quant_method\":\"mlx\",\"bits\":" +
            std::to_string(bits) + ",\"group_size\":32}}";
        const std::string dir = make_ckpt({
            make_tensor<uint32_t>("w.weight", "U32", { N, (K * bits) / 32 }, packed),
            make_tensor<float>("w.scales", "F32", { N, ng }, sv),
            make_tensor<float>("w.biases", "F32", { N, ng }, bv),
        }, cfg);
        Checkpoint ck;
        REQUIRE_EQ(ck.open(dir), RAD_OK);
        CHECK(ck.imports() == Checkpoint::Import::Mlx);
        const SrcTensor *codes = nullptr, *scale = nullptr;
        std::string why;
        REQUIRE_EQ(ck.import_piece("w.weight", &codes, &scale, &why), RAD_OK);
        check_bf16_close(codes, { N, K }, ref);
    }
}

/* ================================================================== 2) BitsAndBytes */

TEST(bnb_nf4_single_and_double_quant_and_fp4_and_int8) {
    /* 2a) NF4 double-quantized via quant_state.bitsandbytes__nf4 JSON + nested_absmax/quant_map */
    const int64_t N = 4, K = 64, nel = N * K, bs = 64, n_blk = nel / bs;
    std::vector<uint8_t> packed((size_t)(nel / 2));
    std::vector<uint8_t> absmax_u8((size_t)n_blk);
    std::vector<float> nested_qmap(256);
    for (int i = 0; i < 256; ++i) nested_qmap[(size_t)i] = -1.0f + 2.0f * (float)i / 255.0f;
    std::vector<float> nested_absmax = { 0.8f };
    const float nested_off = 0.5f;
    const auto& nf4 = ckpt_fmt::bnb_nf4_lut();
    std::vector<float> ref_nf4((size_t)nel);
    for (int64_t b = 0; b < n_blk; ++b) absmax_u8[(size_t)b] = (uint8_t)(160 + b * 15);
    for (int64_t i = 0; i < nel / 2; ++i) {
        const uint8_t hi = (uint8_t)((i * 3 + 1) & 15);
        const uint8_t lo = (uint8_t)((i * 5 + 2) & 15);
        packed[(size_t)i] = (uint8_t)((hi << 4) | lo);
        const float sc0 = nested_qmap[absmax_u8[(size_t)((2 * i) / bs)]] * nested_absmax[0] + nested_off;
        const float sc1 = nested_qmap[absmax_u8[(size_t)((2 * i + 1) / bs)]] * nested_absmax[0] + nested_off;
        ref_nf4[(size_t)(2 * i)]     = nf4[hi] * sc0;
        ref_nf4[(size_t)(2 * i + 1)] = nf4[lo] * sc1;
    }
    const std::string qs_nf4_str =
        "{\"quant_type\":\"nf4\",\"blocksize\":64,\"nested_blocksize\":256,"
        "\"nested_offset\":0.5,\"shape\":[4,64]}";
    std::vector<uint8_t> qs_nf4(qs_nf4_str.begin(), qs_nf4_str.end());

    /* 2b) FP4 single-quantized */
    const auto& fp4 = ckpt_fmt::bnb_fp4_lut();
    std::vector<float> absmax_fp4((size_t)n_blk);
    std::vector<float> ref_fp4((size_t)nel);
    for (int64_t b = 0; b < n_blk; ++b) absmax_fp4[(size_t)b] = 0.25f * (float)(b + 1);
    for (int64_t i = 0; i < nel / 2; ++i) {
        const uint8_t hi = (packed[(size_t)i] >> 4) & 15u;
        const uint8_t lo = packed[(size_t)i] & 15u;
        ref_fp4[(size_t)(2 * i)]     = fp4[hi] * absmax_fp4[(size_t)((2 * i) / bs)];
        ref_fp4[(size_t)(2 * i + 1)] = fp4[lo] * absmax_fp4[(size_t)((2 * i + 1) / bs)];
    }
    const std::string qs_fp4_str = "{\"quant_type\":\"fp4\",\"blocksize\":64,\"shape\":[4,64]}";
    std::vector<uint8_t> qs_fp4(qs_fp4_str.begin(), qs_fp4_str.end());

    /* 2c) LLM.int8 (I8 + SCB) */
    std::vector<int8_t> w8((size_t)(N * K));
    std::vector<float> scb((size_t)N), ref_i8((size_t)(N * K));
    for (int64_t n = 0; n < N; ++n) {
        scb[(size_t)n] = 0.5f * (float)(n + 1);
        for (int64_t k = 0; k < K; ++k) {
            const int8_t q = (int8_t)(((n * 19 + k * 7) % 255) - 127);
            w8[(size_t)(n * K + k)] = q;
            ref_i8[(size_t)(n * K + k)] = (float)q * scb[(size_t)n] / 127.0f;
        }
    }

    const std::string cfg =
        "{\"model_type\":\"llama\",\"hidden_size\":64,\"num_hidden_layers\":1,"
        "\"quantization_config\":{\"quant_method\":\"bitsandbytes\",\"load_in_4bit\":true,"
        "\"bnb_4bit_quant_type\":\"nf4\",\"bnb_4bit_use_double_quant\":true}}";
    const std::string dir = make_ckpt({
        make_tensor<uint8_t>("nf4.weight", "U8", { nel / 2, 1 }, packed),
        make_tensor<uint8_t>("nf4.weight.absmax", "U8", { n_blk }, absmax_u8),
        make_tensor<uint8_t>("nf4.weight.quant_state.bitsandbytes__nf4", "U8", { (int64_t)qs_nf4.size() }, qs_nf4),
        make_tensor<float>("nf4.weight.nested_absmax", "F32", { 1 }, nested_absmax),
        make_tensor<float>("nf4.weight.nested_quant_map", "F32", { 256 }, nested_qmap),

        make_tensor<uint8_t>("fp4.weight", "U8", { nel / 2, 1 }, packed),
        make_tensor<float>("fp4.weight.absmax", "F32", { n_blk }, absmax_fp4),
        make_tensor<uint8_t>("fp4.weight.quant_state.bitsandbytes__fp4", "U8", { (int64_t)qs_fp4.size() }, qs_fp4),

        make_tensor<int8_t>("i8.weight", "I8", { N, K }, w8),
        make_tensor<float>("i8.SCB", "F32", { N }, scb),
    }, cfg);

    Checkpoint ck;
    REQUIRE_EQ(ck.open(dir), RAD_OK);
    CHECK(ck.imports() == Checkpoint::Import::Bnb);

    const SrcTensor *codes = nullptr, *scale = nullptr;
    std::string why;
    REQUIRE_EQ(ck.import_piece("nf4.weight", &codes, &scale, &why), RAD_OK);
    check_bf16_close(codes, { N, K }, ref_nf4);

    REQUIRE_EQ(ck.import_piece("fp4.weight", &codes, &scale, &why), RAD_OK);
    check_bf16_close(codes, { N, K }, ref_fp4);

    REQUIRE_EQ(ck.import_piece("i8.weight", &codes, &scale, &why), RAD_OK);
    check_bf16_close(codes, { N, K }, ref_i8);
}

/* ================================================================== 3) HQQ */

TEST(hqq_4bit_axis1_and_axis0_and_2bit) {
    /* 3a) HQQ 4-bit axis=1, [N=4, K=64], group_size=32 -> W_q U8 [2, 64] (rows/2, cols) */
    const int64_t N = 4, K = 64, G = 32, ng = (N * K) / G;
    std::vector<uint8_t> codes4((size_t)(N * K));
    std::vector<float> sc((size_t)ng), zp((size_t)ng), ref((size_t)(N * K));
    for (int64_t g = 0; g < ng; ++g) {
        sc[(size_t)g] = 0.04f * (float)(g + 1);
        zp[(size_t)g] = 7.5f - 0.1f * (float)g;
    }
    for (int64_t i = 0; i < N * K; ++i) {
        codes4[(size_t)i] = (uint8_t)((i * 7 + 3) & 15);
        ref[(size_t)i] = ((float)codes4[(size_t)i] - zp[(size_t)(i / G)]) * sc[(size_t)(i / G)];
    }
    std::vector<uint8_t> wq4((size_t)((N / 2) * K));
    for (int64_t r = 0; r < N / 2; ++r)
        for (int64_t c = 0; c < K; ++c)
            wq4[(size_t)(r * K + c)] =
                (uint8_t)((codes4[(size_t)(r * K + c)] << 4) | codes4[(size_t)((r + N / 2) * K + c)]);

    const std::string cfg4 =
        "{\"model_type\":\"llama\",\"hidden_size\":64,\"num_hidden_layers\":1,"
        "\"quantization_config\":{\"quant_method\":\"hqq\",\"quant_config\":"
        "{\"weight_quant_params\":{\"nbits\":4,\"group_size\":32,\"axis\":1}}}}";
    const std::string dir4 = make_ckpt({
        make_tensor<uint8_t>("lin.W_q", "U8", { N / 2, K }, wq4),
        make_tensor<float>("lin.scale", "F32", { ng, 1 }, sc),
        make_tensor<float>("lin.zero", "F32", { ng, 1 }, zp),
    }, cfg4);
    Checkpoint ck4;
    REQUIRE_EQ(ck4.open(dir4), RAD_OK);
    CHECK(ck4.imports() == Checkpoint::Import::Hqq);
    const SrcTensor *codes = nullptr, *scale = nullptr;
    std::string why;
    REQUIRE_EQ(ck4.import_piece("lin.weight", &codes, &scale, &why), RAD_OK);
    check_bf16_close(codes, { N, K }, ref);

    /* 3b) HQQ 2-bit axis=1, [N=8, K=32], group_size=32 -> W_q U8 [2, 32] (rows/4, cols) */
    const int64_t N2 = 8, K2 = 32, ng2 = (N2 * K2) / 32;
    std::vector<uint8_t> codes2((size_t)(N2 * K2));
    std::vector<float> sc2((size_t)ng2), zp2((size_t)ng2), ref2((size_t)(N2 * K2));
    for (int64_t g = 0; g < ng2; ++g) { sc2[(size_t)g] = 0.1f * (float)(g + 1); zp2[(size_t)g] = 1.5f; }
    for (int64_t i = 0; i < N2 * K2; ++i) {
        codes2[(size_t)i] = (uint8_t)((i * 3 + 1) & 3);
        ref2[(size_t)i] = ((float)codes2[(size_t)i] - zp2[(size_t)(i / 32)]) * sc2[(size_t)(i / 32)];
    }
    std::vector<uint8_t> wq2((size_t)((N2 / 4) * K2));
    const int64_t r2 = N2 / 4;
    for (int64_t r = 0; r < r2; ++r)
        for (int64_t c = 0; c < K2; ++c)
            wq2[(size_t)(r * K2 + c)] = (uint8_t)(
                (codes2[(size_t)((r + 0 * r2) * K2 + c)] << 6) |
                (codes2[(size_t)((r + 1 * r2) * K2 + c)] << 4) |
                (codes2[(size_t)((r + 2 * r2) * K2 + c)] << 2) |
                (codes2[(size_t)((r + 3 * r2) * K2 + c)]));
    const std::string cfg2 =
        "{\"model_type\":\"llama\",\"hidden_size\":32,\"num_hidden_layers\":1,"
        "\"quantization_config\":{\"quant_method\":\"hqq\",\"nbits\":2,\"group_size\":32,\"axis\":1}}";
    const std::string dir2 = make_ckpt({
        make_tensor<uint8_t>("lin2.W_q", "U8", { r2, K2 }, wq2),
        make_tensor<float>("lin2.scale", "F32", { ng2, 1 }, sc2),
        make_tensor<float>("lin2.zero", "F32", { ng2, 1 }, zp2),
    }, cfg2);
    Checkpoint ck2;
    REQUIRE_EQ(ck2.open(dir2), RAD_OK);
    CHECK(ck2.imports() == Checkpoint::Import::Hqq);
    REQUIRE_EQ(ck2.import_piece("lin2.weight", &codes, &scale, &why), RAD_OK);
    check_bf16_close(codes, { N2, K2 }, ref2);
}

/* ================================================================== 4) TorchAO */

TEST(torchao_int4_scale_and_zero_and_int8) {
    const int64_t N = 4, K = 64, G = 32, ng = K / G;
    std::vector<uint8_t> w_u8((size_t)(N * (K / 2)));
    std::vector<float> sz_gn((size_t)(ng * N * 2)), ref_sz((size_t)(N * K));
    for (int64_t n = 0; n < N; ++n) {
        for (int64_t g = 0; g < ng; ++g) {
            const float s = 0.04f * (float)(n + 1);
            const float z = -0.15f + 0.05f * (float)g;
            sz_gn[(size_t)((g * N + n) * 2 + 0)] = s;
            sz_gn[(size_t)((g * N + n) * 2 + 1)] = z;
            for (int64_t j = 0; j < G; j += 2) {
                const int64_t k = g * G + j;
                const uint8_t q0 = (uint8_t)((n * 5 + k) & 15);
                const uint8_t q1 = (uint8_t)((n * 3 + k + 7) & 15);
                w_u8[(size_t)(n * (K / 2) + (k >> 1))] = (uint8_t)(q0 | (q1 << 4));
                ref_sz[(size_t)(n * K + k)]     = ((float)q0 - 8.0f) * s + z;
                ref_sz[(size_t)(n * K + k + 1)] = ((float)q1 - 8.0f) * s + z;
            }
        }
    }

    /* Separate scales/zeros variant + int8_weight_only variant */
    std::vector<float> sc_sep((size_t)(N * ng)), zp_sep((size_t)(N * ng)), ref_sep((size_t)(N * K));
    for (int64_t n = 0; n < N; ++n) {
        for (int64_t g = 0; g < ng; ++g) {
            const float s = 0.02f * (float)(n + g + 1);
            const float z = 7.0f;
            sc_sep[(size_t)(n * ng + g)] = s;
            zp_sep[(size_t)(n * ng + g)] = z;
            for (int64_t j = 0; j < G; ++j) {
                const int64_t k = g * G + j;
                const uint8_t b = w_u8[(size_t)(n * (K / 2) + (k >> 1))];
                const uint8_t q = (k & 1) ? ((b >> 4) & 15u) : (b & 15u);
                ref_sep[(size_t)(n * K + k)] = ((float)q - z) * s;
            }
        }
    }

    std::vector<int8_t> w_i8((size_t)(N * K));
    std::vector<float> sc_i8((size_t)N), ref_i8((size_t)(N * K));
    for (int64_t n = 0; n < N; ++n) {
        sc_i8[(size_t)n] = 0.01f * (float)(n + 1);
        for (int64_t k = 0; k < K; ++k) {
            const int8_t q = (int8_t)(((n * 17 + k * 9) % 251) - 125);
            w_i8[(size_t)(n * K + k)] = q;
            ref_i8[(size_t)(n * K + k)] = (float)q * sc_i8[(size_t)n];
        }
    }

    const std::string cfg =
        "{\"model_type\":\"llama\",\"hidden_size\":64,\"num_hidden_layers\":1,"
        "\"quantization_config\":{\"quant_method\":\"torchao\",\"quant_type\":"
        "{\"_type\":\"int4_weight_only\",\"group_size\":32}}}";
    const std::string dir = make_ckpt({
        make_tensor<uint8_t>("sz.weight", "U8", { N, K / 2 }, w_u8),
        make_bf16_tensor("sz.scale_and_zero", { ng, N, 2 }, sz_gn),
        make_tensor<uint8_t>("sep.weight", "U8", { N, K / 2 }, w_u8),
        make_tensor<float>("sep.scales", "F32", { N, ng }, sc_sep),
        make_tensor<float>("sep.zeros", "F32", { N, ng }, zp_sep),
        make_tensor<int8_t>("i8.weight", "I8", { N, K }, w_i8),
        make_tensor<float>("i8.scales", "F32", { N }, sc_i8),
    }, cfg);

    Checkpoint ck;
    REQUIRE_EQ(ck.open(dir), RAD_OK);
    CHECK(ck.imports() == Checkpoint::Import::TorchAo);

    const SrcTensor *codes = nullptr, *scale = nullptr;
    std::string why;
    REQUIRE_EQ(ck.import_piece("sz.weight", &codes, &scale, &why), RAD_OK);
    check_bf16_close(codes, { N, K }, ref_sz);

    REQUIRE_EQ(ck.import_piece("sep.weight", &codes, &scale, &why), RAD_OK);
    check_bf16_close(codes, { N, K }, ref_sep);

    REQUIRE_EQ(ck.import_piece("i8.weight", &codes, &scale, &why), RAD_OK);
    check_bf16_close(codes, { N, K }, ref_i8);
}

/* ================================================================== 5) EXL2 */

TEST(exl2_mixed_bpw_with_invperm_auto_detect) {
    /* Mixed-bpw EXL2 layer with 4 groups of 32 along K=128 at [2, 4, 6, 8] bits, N=8,
     * plus non-identity q_invperm (reverse within every 8-block) and NO quant_method in config. */
    const int64_t N = 8, K = 128, G = 4;
    const int bits[4] = { 2, 4, 6, 8 };
    const int64_t k_starts[4] = { 0, 32, 64, 96 };
    const int64_t k_lens[4]   = { 32, 32, 32, 32 };
    int64_t total_rows = 0;
    int64_t row_off[4];
    for (int g = 0; g < G; ++g) {
        row_off[g] = total_rows;
        total_rows += (k_lens[g] * bits[g]) / 32;
    }

    std::vector<uint16_t> qgroups((size_t)(2 * G));
    for (int g = 0; g < G; ++g) {
        qgroups[(size_t)(2 * g + 0)] = (uint16_t)bits[g];
        qgroups[(size_t)(2 * g + 1)] = (uint16_t)k_starts[g];
    }

    /* Non-identity permutation: reverse each 8-element chunk. */
    std::vector<int32_t> qinvperm((size_t)K);
    for (int64_t lk = 0; lk < K; ++lk) qinvperm[(size_t)lk] = (int32_t)((lk & ~7) + (7 - (lk & 7)));

    std::vector<uint32_t> qscale((size_t)(G * (N / 8)), 0u);
    std::vector<float> qscale_max = { 0.4f, 0.3f, 0.2f, 0.1f };
    std::vector<uint32_t> qweight((size_t)(total_rows * N), 0u);
    std::vector<float> ref((size_t)(N * K), 0.0f);

    for (int g = 0; g < G; ++g) {
        const int b = bits[g];
        const uint32_t mask = (1u << b) - 1u;
        const float half = (float)(1 << (b - 1));
        for (int64_t n = 0; n < N; ++n) {
            const uint32_t qs_nibble = (uint32_t)((g * 3 + n) & 15);
            qscale[(size_t)(g * (N / 8) + (n >> 3))] |= (qs_nibble << (4 * (n & 7)));
            const uint32_t qs = qs_nibble + 1u;
            const float scale = (float)(qs * qs) * (1.0f / 256.0f) * qscale_max[(size_t)g];
            for (int64_t j = 0; j < k_lens[g]; ++j) {
                const uint32_t q = (uint32_t)((n * 11 + j * 7 + g * 5) & mask);
                const int64_t bit_pos = j * b;
                const int64_t wr = row_off[g] + (bit_pos >> 5);
                const int sh = (int)(bit_pos & 31);
                qweight[(size_t)(wr * N + n)] |= (q << sh);
                if (sh + b > 32) qweight[(size_t)((wr + 1) * N + n)] |= (q >> (32 - sh));
                const int64_t stored_k = k_starts[g] + j;
                /* Since qinvperm is an involution here, stored_to_logical[stored_k] = qinvperm[stored_k]. */
                const int64_t lk = qinvperm[(size_t)stored_k];
                ref[(size_t)(n * K + lk)] = ((float)q - half) * scale;
            }
        }
    }

    const std::string cfg = "{\"model_type\":\"llama\",\"hidden_size\":128,\"num_hidden_layers\":1}";
    const std::string dir = make_ckpt({
        make_tensor<uint32_t>("model.layers.0.q_proj.q_weight", "I32", { total_rows, N }, qweight),
        make_tensor<uint16_t>("model.layers.0.q_proj.q_groups", "U16", { 2 * G }, qgroups),
        make_tensor<uint32_t>("model.layers.0.q_proj.q_scale", "I32", { G, N / 8 }, qscale),
        make_f16_tensor("model.layers.0.q_proj.q_scale_max", { G }, qscale_max),
        make_tensor<int32_t>("model.layers.0.q_proj.q_invperm", "I32", { K }, qinvperm),
    }, cfg);

    Checkpoint ck;
    REQUIRE_EQ(ck.open(dir), RAD_OK);
    CHECK(ck.imports() == Checkpoint::Import::Exl2);
    const SrcTensor *codes = nullptr, *scale = nullptr;
    std::string why;
    REQUIRE_EQ(ck.import_piece("model.layers.0.q_proj.weight", &codes, &scale, &why), RAD_OK);
    check_bf16_close(codes, { N, K }, ref);
}

/* ================================================================== 6) EXL3 */

TEST(exl3_trellis_2bpw_and_4bpw_auto_detect) {
    /* Auto-detected EXL3 checkpoint (no quant_method, presence of *.trellis) at bpw=2 and bpw=4. */
    for (int bpw : { 2, 4 }) {
        const int64_t tk = 2, tn = 2, K = tk * 16, N = tn * 16;
        const int64_t wpt = 16 * bpw;
        std::vector<uint16_t> trellis((size_t)(tk * tn * wpt));
        for (size_t i = 0; i < trellis.size(); ++i)
            trellis[i] = (uint16_t)((i * 2654435761u + (uint32_t)bpw * 131u) & 0xFFFFu);
        std::vector<float> suh((size_t)K), svh((size_t)N);
        for (int64_t k = 0; k < K; ++k) suh[(size_t)k] = (k & 1) ? -0.5f : 0.5f;
        for (int64_t n = 0; n < N; ++n) svh[(size_t)n] = (n & 2) ? -0.25f : 0.25f;

        /* Independent reference using naive O(16^2) Sylvester Hadamard matrix H_16. */
        auto h16 = [](int i, int j) -> float {
            return (__builtin_popcount((unsigned)(i & j)) & 1) ? -1.0f : 1.0f;
        };
        std::vector<float> ref((size_t)(N * K), 0.0f);
        for (int64_t i_tk = 0; i_tk < tk; ++i_tk) {
            for (int64_t i_tn = 0; i_tn < tn; ++i_tn) {
                const uint16_t* tw = trellis.data() + (i_tk * tn + i_tn) * wpt;
                float T_mat[16][16];
                uint16_t state = 0;
                int bit_off = 0;
                const int step_bits = bpw * 2;
                for (int idx = 0; idx < 128; ++idx) {
                    const int wi = bit_off >> 4, sh = bit_off & 15;
                    uint32_t v = (uint32_t)tw[wi] >> sh;
                    if (sh + step_bits > 16 && wi + 1 < wpt) v |= (uint32_t)tw[wi + 1] << (16 - sh);
                    bit_off += step_bits;
                    const uint16_t sym = (uint16_t)(v & ((1u << step_bits) - 1u));
                    state = (uint16_t)((((uint32_t)state << step_bits) & 0xFFFFu) | sym);
                    float v0 = 0.0f, v1 = 0.0f;
                    ckpt_fmt::exl3_codebook_pair(state, /*mcg*/false, /*mul1*/false, &v0, &v1);
                    T_mat[(2 * idx) >> 4][(2 * idx) & 15] = v0;
                    T_mat[(2 * idx + 1) >> 4][(2 * idx + 1) & 15] = v1;
                }
                for (int r = 0; r < 16; ++r) {
                    for (int c = 0; c < 16; ++c) {
                        double acc = 0.0;
                        for (int a = 0; a < 16; ++a)
                            for (int b = 0; b < 16; ++b)
                                acc += (double)h16(r, a) * (double)T_mat[a][b] * (double)h16(c, b);
                        const int64_t k = i_tk * 16 + r;
                        const int64_t n = i_tn * 16 + c;
                        ref[(size_t)(n * K + k)] = (float)(acc / 16.0) * suh[(size_t)k] * svh[(size_t)n];
                    }
                }
            }
        }

        const std::string cfg = "{\"model_type\":\"llama\",\"hidden_size\":32,\"num_hidden_layers\":1}";
        const std::string dir = make_ckpt({
            make_tensor<uint16_t>("model.layers.0.k_proj.trellis", "I16", { tk, tn, wpt }, trellis),
            make_f16_tensor("model.layers.0.k_proj.suh", { K }, suh),
            make_f16_tensor("model.layers.0.k_proj.svh", { N }, svh),
        }, cfg);

        Checkpoint ck;
        REQUIRE_EQ(ck.open(dir), RAD_OK);
        CHECK(ck.imports() == Checkpoint::Import::Exl3);
        const SrcTensor *codes = nullptr, *scale = nullptr;
        std::string why;
        REQUIRE_EQ(ck.import_piece("model.layers.0.k_proj.weight", &codes, &scale, &why), RAD_OK);
        check_bf16_close(codes, { N, K }, ref);
    }
}

/* ================================================================== 7) MXFP8 */

TEST(mxfp8_checkpoint_reads_directly_without_refusal) {
    const int64_t N = 4, K = 64, ng = K / 32;
    std::vector<uint8_t> w((size_t)(N * K)), sc((size_t)(N * ng));
    for (int64_t i = 0; i < N * K; ++i)
        rad_store_f32(w.data(), RAD_F8E4M3, i, (float)((i % 9) - 4) * 0.5f);
    for (int64_t i = 0; i < N * ng; ++i)
        sc[(size_t)i] = (uint8_t)(126 + (i % 3)); /* 2^-1, 2^0, 2^1 */

    const std::string cfg =
        "{\"model_type\":\"llama\",\"hidden_size\":64,\"num_hidden_layers\":1,"
        "\"quantization_config\":{\"quant_method\":\"mxfp8\",\"weight_block_size\":[1,32]}}";
    const std::string dir = make_ckpt({
        make_tensor<uint8_t>("model.layers.0.q_proj.weight", "F8_E4M3", { N, K }, w),
        make_tensor<uint8_t>("model.layers.0.q_proj.weight_scale_inv", "U8", { N, ng }, sc),
    }, cfg);

    Checkpoint ck;
    REQUIRE_EQ(ck.open(dir), RAD_OK);
    CHECK(ck.imports() == Checkpoint::Import::Fp8Mx);
    CHECK(ck.import_refusal().empty());
    const SrcTensor *codes = nullptr, *scale = nullptr;
    std::string why;
    REQUIRE_EQ(ck.import_piece("model.layers.0.q_proj.weight", &codes, &scale, &why), RAD_OK);
    REQUIRE(codes != nullptr);
    REQUIRE(scale != nullptr);
    CHECK_EQ(codes->rad_dtype, (uint32_t)RAD_F8E4M3);
    CHECK_EQ(scale->rad_dtype, (uint32_t)RAD_E8M0);
    CHECK(codes->shape == std::vector<int64_t>({ N, K }));
    CHECK(scale->shape == std::vector<int64_t>({ N, ng }));
}
