// SPDX-License-Identifier: Apache-2.0
/* core/format/ckpt_formats.h -- Pure C++20 decoders for HuggingFace quantized checkpoint
 * formats imported on demand by Checkpoint::import_piece():
 *   1) MLX          (mlx-community repos: 2/3/4/6/8-bit packed uint32 + scales + biases, 2D & 3D MoE)
 *   2) BitsAndBytes (NF4 / FP4 single & double-quantized via quant_state JSON + LLM.int8 SCB)
 *   3) HQQ          (2/3/4/8-bit bitpacked W_q + scale + zero along axis 0 or 1)
 *   4) TorchAO      (int4_weight_only scale_and_zero / scales+zeros & int8_weight_only)
 *   5) EXL2         (ExLlamaV2 mixed-bpw 2/3/4/5/6/8-bit q_weight + q_groups + q_scale + q_invperm)
 *   6) EXL3         (ExLlamaV3 QTIP 16x16 trellis + MCG/MUL1/QTIP codebook + 16x16 FWHT + suh/svh) */
#pragma once

#include "checkpoint.h"
#include "rad_plugin.h"
#include "util/json.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

namespace rad::ckpt_fmt {

inline bool is_float_dtype(uint32_t dt) {
    return dt == RAD_F32 || dt == RAD_F16 || dt == RAD_BF16;
}

inline float load_scalar(const SrcTensor* t, int64_t idx) {
    return rad_load_f32(t->data, t->rad_dtype, idx);
}

/* ================================================================== 1) MLX (mlx-community)
 * MLX packs quantized integers LSB-first into uint32 words along K:
 *   - bits in {2, 4, 8}: (32 / bits) codes per uint32 word
 *   - bits in {3, 6}: continuous LSB-first bit-stream across uint32 words
 * Dequantization formula: w = q * scale + bias (for each group of group_size along K).
 * Supports both 2D [N, packed_K] linear weights and 3D [E, N, packed_K] stacked MoE weights. */
inline int decode_mlx(const SrcTensor* w, const SrcTensor* sc, const SrcTensor* bi,
                      int bits, int64_t group_size,
                      std::unique_ptr<uint8_t[]>* out_buf,
                      std::vector<int64_t>* out_shape,
                      std::string* why) {
    auto fail = [&](int rc, const std::string& m) {
        if (why) *why = m;
        return rc;
    };
    if (!w || !sc || !bi) return fail(RAD_E_INVAL, "mlx weight missing scales or biases");
    if (w->rad_dtype != RAD_U32 && w->rad_dtype != RAD_I32)
        return fail(RAD_E_FORMAT, "'" + w->name + "' is not a u32/i32 MLX packed weight");
    if (!is_float_dtype(sc->rad_dtype) || !is_float_dtype(bi->rad_dtype))
        return fail(RAD_E_FORMAT, "'" + sc->name + "' or '" + bi->name + "' is not float");
    if (bits != 2 && bits != 3 && bits != 4 && bits != 6 && bits != 8)
        return fail(RAD_E_UNSUPPORTED, "MLX bit-width " + std::to_string(bits) + " is unsupported");
    if (w->shape.size() < 2 || sc->shape != bi->shape || sc->shape.size() != w->shape.size())
        return fail(RAD_E_SHAPE, "'" + w->name + "' and its MLX scales/biases shapes disagree");

    const size_t rank = w->shape.size();
    int64_t outer = 1;
    for (size_t i = 0; i + 1 < rank; ++i) {
        if (w->shape[i] != sc->shape[i] || w->shape[i] <= 0)
            return fail(RAD_E_SHAPE, "'" + w->name + "' leading dims do not match scales");
        outer *= w->shape[i];
    }
    const int64_t packed_k = w->shape[rank - 1];
    const int64_t ng = sc->shape[rank - 1];
    if (packed_k <= 0 || ng <= 0) return fail(RAD_E_SHAPE, "'" + w->name + "' has empty K");
    if ((packed_k * 32) % bits != 0)
        return fail(RAD_E_SHAPE, "'" + w->name + "' packed_K is not divisible by bit-width");
    const int64_t K = (packed_k * 32) / bits;
    const int64_t gs = (group_size > 0) ? group_size : (K / ng);
    if (gs <= 0 || K % gs != 0 || K / gs != ng)
        return fail(RAD_E_SHAPE, "'" + sc->name + "' groups (" + std::to_string(ng) +
                                 ") do not match K=" + std::to_string(K) +
                                 " group_size=" + std::to_string(gs));

    const int64_t nel = outer * K;
    auto raw = std::make_unique<uint8_t[]>((size_t)nel * 2);
    uint16_t* dst = reinterpret_cast<uint16_t*>(raw.get());
    const uint32_t* words = reinterpret_cast<const uint32_t*>(w->data);
    const uint32_t mask = (1u << bits) - 1u;

    for (int64_t row = 0; row < outer; ++row) {
        const uint32_t* wrow = words + row * packed_k;
        uint16_t* drow = dst + row * K;
        const int64_t sbase = row * ng;
        for (int64_t g = 0; g < ng; ++g) {
            const float s = load_scalar(sc, sbase + g);
            const float b = load_scalar(bi, sbase + g);
            const int64_t k0 = g * gs;
            if (bits == 4) {
                for (int64_t k = 0; k < gs; k += 8) {
                    const uint32_t word = wrow[(k0 + k) >> 3];
                    for (int j = 0; j < 8; ++j) {
                        const uint32_t q = (word >> (j * 4)) & 0xFu;
                        drow[k0 + k + j] = rad_f32_to_bf16((float)q * s + b);
                    }
                }
            } else if (bits == 8) {
                for (int64_t k = 0; k < gs; k += 4) {
                    const uint32_t word = wrow[(k0 + k) >> 2];
                    for (int j = 0; j < 4; ++j) {
                        const uint32_t q = (word >> (j * 8)) & 0xFFu;
                        drow[k0 + k + j] = rad_f32_to_bf16((float)q * s + b);
                    }
                }
            } else if (bits == 2) {
                for (int64_t k = 0; k < gs; k += 16) {
                    const uint32_t word = wrow[(k0 + k) >> 4];
                    for (int j = 0; j < 16; ++j) {
                        const uint32_t q = (word >> (j * 2)) & 0x3u;
                        drow[k0 + k + j] = rad_f32_to_bf16((float)q * s + b);
                    }
                }
            } else {
                /* 3-bit and 6-bit LSB-first continuous uint32 stream. */
                for (int64_t k = 0; k < gs; ++k) {
                    const int64_t bit_pos = (k0 + k) * bits;
                    const int64_t wi = bit_pos >> 5;
                    const int sh = (int)(bit_pos & 31);
                    uint32_t q = (wrow[wi] >> sh) & mask;
                    if (sh + bits > 32) {
                        q |= (wrow[wi + 1] << (32 - sh)) & mask;
                    }
                    drow[k0 + k] = rad_f32_to_bf16((float)q * s + b);
                }
            }
        }
    }

    *out_shape = w->shape;
    (*out_shape)[rank - 1] = K;
    *out_buf = std::move(raw);
    return RAD_OK;
}

/* ================================================================== 2) BitsAndBytes (NF4/FP4/LLM.int8)
 * Standard BitsAndBytes 4-bit NormalFloat (NF4) and FP4 lookup tables.
 * Packing: HIGH nibble = element 2i, LOW nibble = element 2i+1.
 * Double quantization: absmax_u8 -> nested_quant_map[u8] * nested_absmax[b / nested_bs] + offset. */
inline const std::array<float, 16>& bnb_nf4_lut() {
    static const std::array<float, 16> kNf4 = {
        -1.0f,
        -0.6961928009986877f,
        -0.5250730514526367f,
        -0.39491748809814453f,
        -0.28444138169288635f,
        -0.18477343022823334f,
        -0.09105003625154495f,
        0.0f,
        0.07958029955625534f,
        0.16093020141124725f,
        0.24611230194568634f,
        0.33791524171829224f,
        0.44070982933044434f,
        0.5626170039176941f,
        0.7229568362236023f,
        1.0f,
    };
    return kNf4;
}

inline const std::array<float, 16>& bnb_fp4_lut() {
    /* BitsAndBytes 4-bit FP4 (1-2-1 sign/exp/mantissa normalized to [-1, 1], bit 3 = sign). */
    static const std::array<float, 16> kFp4 = {
        0.0f,      0.0052083333f, 0.66666667f, 1.0f,
        0.33333333f, 0.5f,        0.16666667f, 0.25f,
        -0.0f,     -0.0052083333f, -0.66666667f, -1.0f,
        -0.33333333f, -0.5f,      -0.16666667f, -0.25f,
    };
    return kFp4;
}

inline int decode_bnb_4bit(const SrcTensor* w, const SrcTensor* absmax,
                           const SrcTensor* qmap, const SrcTensor* qstate,
                           const SrcTensor* nested_absmax, const SrcTensor* nested_qmap,
                           bool default_fp4, int64_t default_blocksize,
                           std::unique_ptr<uint8_t[]>* out_buf,
                           std::vector<int64_t>* out_shape,
                           std::string* why) {
    auto fail = [&](int rc, const std::string& m) {
        if (why) *why = m;
        return rc;
    };
    if (!w || !absmax) return fail(RAD_E_INVAL, "bitsandbytes 4-bit weight missing absmax");
    if (w->rad_dtype != RAD_U8)
        return fail(RAD_E_FORMAT, "'" + w->name + "' is not uint8 packed bitsandbytes 4-bit");

    bool use_fp4 = default_fp4;
    int64_t blocksize = default_blocksize > 0 ? default_blocksize : 64;
    int64_t nested_bs = 256;
    float nested_offset = 0.0f;
    std::vector<int64_t> shape;

    /* Parse JSON metadata stored in quant_state.bitsandbytes__nf4/fp4 byte tensor. */
    if (qstate && qstate->data && qstate->bytes > 0) {
        std::string_view js(reinterpret_cast<const char*>(qstate->data), (size_t)qstate->bytes);
        Json root = Json::parse(js, nullptr, false);
        if (!root.is_discarded() && root.is_object()) {
            if (root.contains("quant_type") && root["quant_type"].is_string()) {
                use_fp4 = (root["quant_type"].get<std::string>() == "fp4");
            }
            if (root.contains("blocksize") && root["blocksize"].is_number()) {
                const int64_t b = root["blocksize"].get<int64_t>();
                if (b > 0) blocksize = b;
            }
            if (root.contains("nested_blocksize") && root["nested_blocksize"].is_number()) {
                const int64_t nb = root["nested_blocksize"].get<int64_t>();
                if (nb > 0) nested_bs = nb;
            }
            if (root.contains("nested_offset") && root["nested_offset"].is_number()) {
                nested_offset = (float)root["nested_offset"].get<double>();
            }
            if (root.contains("shape") && root["shape"].is_array()) {
                for (const Json& e : root["shape"]) {
                    if (e.is_number()) {
                        const int64_t d = e.get<int64_t>();
                        if (d > 0) shape.push_back(d);
                    }
                }
            }
        }
    }

    const int64_t packed_bytes = w->numel();
    const int64_t nel = packed_bytes * 2;
    if (nel <= 0) return fail(RAD_E_SHAPE, "'" + w->name + "' is empty");
    if (shape.empty()) {
        if (w->shape.size() == 2 && w->shape[1] > 1) {
            shape = { w->shape[0], w->shape[1] * 2 };
        } else {
            return fail(RAD_E_SHAPE, "'" + w->name + "' lacks shape in quant_state metadata");
        }
    }
    int64_t check_nel = 1;
    for (int64_t d : shape) check_nel *= d;
    if (check_nel != nel)
        return fail(RAD_E_SHAPE, "'" + w->name + "' quant_state shape does not match packed bytes");

    const int64_t n_blocks = (nel + blocksize - 1) / blocksize;
    if (absmax->numel() < n_blocks)
        return fail(RAD_E_SHAPE, "'" + absmax->name + "' has fewer blocks than weight");

    /* Reconstruct per-block FP32 absmax (handling optional double quantization). */
    std::vector<float> am((size_t)n_blocks, 1.0f);
    if (absmax->rad_dtype == RAD_U8 && nested_absmax && nested_qmap) {
        if (nested_qmap->numel() < 256)
            return fail(RAD_E_SHAPE, "'" + nested_qmap->name + "' needs 256 entries");
        const uint8_t* codes = reinterpret_cast<const uint8_t*>(absmax->data);
        const int64_t n_nested = nested_absmax->numel();
        for (int64_t b = 0; b < n_blocks; ++b) {
            const int64_t nb = b / nested_bs;
            if (nb >= n_nested)
                return fail(RAD_E_SHAPE, "'" + nested_absmax->name + "' too short for absmax");
            const float code_v = load_scalar(nested_qmap, (int64_t)codes[b]);
            const float nsc = load_scalar(nested_absmax, nb);
            am[(size_t)b] = code_v * nsc + nested_offset;
        }
    } else if (is_float_dtype(absmax->rad_dtype)) {
        for (int64_t b = 0; b < n_blocks; ++b) am[(size_t)b] = load_scalar(absmax, b);
    } else {
        return fail(RAD_E_FORMAT, "'" + absmax->name + "' has unsupported absmax dtype");
    }

    /* 16-entry quantization lookup table. */
    std::array<float, 16> lut = use_fp4 ? bnb_fp4_lut() : bnb_nf4_lut();
    if (qmap && qmap->numel() >= 16 && is_float_dtype(qmap->rad_dtype)) {
        for (int i = 0; i < 16; ++i) lut[i] = load_scalar(qmap, i);
    }

    auto raw = std::make_unique<uint8_t[]>((size_t)nel * 2);
    uint16_t* dst = reinterpret_cast<uint16_t*>(raw.get());
    const uint8_t* src = reinterpret_cast<const uint8_t*>(w->data);
    for (int64_t i = 0; i < packed_bytes; ++i) {
        const uint8_t byte = src[i];
        const int64_t e0 = 2 * i;
        const int64_t e1 = e0 + 1;
        const float sc0 = am[(size_t)(e0 / blocksize)];
        const float sc1 = am[(size_t)(e1 / blocksize)];
        /* BitsAndBytes packs element 2i in HIGH nibble, 2i+1 in LOW nibble. */
        dst[e0] = rad_f32_to_bf16(lut[(byte >> 4) & 0xFu] * sc0);
        dst[e1] = rad_f32_to_bf16(lut[byte & 0xFu] * sc1);
    }

    *out_shape = std::move(shape);
    *out_buf = std::move(raw);
    return RAD_OK;
}

inline int decode_bnb_8bit(const SrcTensor* w, const SrcTensor* scb,
                           std::unique_ptr<uint8_t[]>* out_buf,
                           std::vector<int64_t>* out_shape,
                           std::string* why) {
    auto fail = [&](int rc, const std::string& m) {
        if (why) *why = m;
        return rc;
    };
    if (!w || !scb || w->rad_dtype != RAD_I8 || w->shape.size() != 2 || !is_float_dtype(scb->rad_dtype))
        return fail(RAD_E_FORMAT, "bitsandbytes 8-bit weight must be 2D int8 with float SCB");
    const int64_t N = w->shape[0], K = w->shape[1];
    if (N <= 0 || K <= 0 || scb->numel() < N)
        return fail(RAD_E_SHAPE, "'" + scb->name + "' does not match N=" + std::to_string(N));
    const int64_t nel = N * K;
    auto raw = std::make_unique<uint8_t[]>((size_t)nel * 2);
    uint16_t* dst = reinterpret_cast<uint16_t*>(raw.get());
    const int8_t* src = reinterpret_cast<const int8_t*>(w->data);
    for (int64_t n = 0; n < N; ++n) {
        const float sc = load_scalar(scb, n) * (1.0f / 127.0f);
        for (int64_t k = 0; k < K; ++k) {
            dst[n * K + k] = rad_f32_to_bf16((float)src[n * K + k] * sc);
        }
    }
    *out_shape = { N, K };
    *out_buf = std::move(raw);
    return RAD_OK;
}

/* ================================================================== 3) HQQ (Half-Quadratic Quant)
 * HQQ stores W_q (packed u8/i32), scale, zero (and optional shape / group_size / nbits / axis).
 * Standard HQQ bitpacking (hqq.core.bitpack):
 *   - 4-bit u8: row r in [0, H/2) holds upper half in high nibble (r), lower half in low nibble (r + H/2)
 *   - 2-bit u8: 4 quarters per byte (bits 6..7, 4..5, 2..3, 0..1)
 *   - 8-bit u8: unpacked 1 byte per element
 *   - 3-bit i32: 10 values per int32 word
 * Dequantization: w = (q - zero) * scale. */
inline int decode_hqq(const SrcTensor* wq, const SrcTensor* sc, const SrcTensor* zp,
                      int nbits, int64_t group_size, int axis,
                      const std::vector<int64_t>& logical_shape,
                      std::unique_ptr<uint8_t[]>* out_buf,
                      std::vector<int64_t>* out_shape,
                      std::string* why) {
    auto fail = [&](int rc, const std::string& m) {
        if (why) *why = m;
        return rc;
    };
    if (!wq || !sc || !zp) return fail(RAD_E_INVAL, "HQQ weight missing W_q, scale, or zero");
    if (!is_float_dtype(sc->rad_dtype) || !is_float_dtype(zp->rad_dtype))
        return fail(RAD_E_FORMAT, "HQQ scale/zero must be floating point");
    if (nbits != 2 && nbits != 3 && nbits != 4 && nbits != 8)
        return fail(RAD_E_UNSUPPORTED, "HQQ nbits=" + std::to_string(nbits) + " unsupported");

    /* Unpack raw quantized codes in HQQ's exact bitpack order into flat uint8 vector. */
    std::vector<uint8_t> codes;
    if (nbits == 8 && wq->rad_dtype == RAD_U8) {
        const int64_t n = wq->numel();
        codes.assign(reinterpret_cast<const uint8_t*>(wq->data),
                     reinterpret_cast<const uint8_t*>(wq->data) + n);
    } else if (nbits == 4 && wq->rad_dtype == RAD_U8) {
        const int64_t rows = wq->shape.size() >= 2 ? wq->shape[0] : wq->numel();
        const int64_t cols = wq->shape.size() >= 2 ? wq->numel() / rows : 1;
        codes.resize((size_t)(rows * 2 * cols));
        const uint8_t* src = reinterpret_cast<const uint8_t*>(wq->data);
        for (int64_t r = 0; r < rows; ++r) {
            for (int64_t c = 0; c < cols; ++c) {
                const uint8_t b = src[r * cols + c];
                codes[(size_t)(r * cols + c)] = (uint8_t)((b >> 4) & 0xFu);
                codes[(size_t)((r + rows) * cols + c)] = (uint8_t)(b & 0xFu);
            }
        }
    } else if (nbits == 2 && wq->rad_dtype == RAD_U8) {
        const int64_t rows = wq->shape.size() >= 2 ? wq->shape[0] : wq->numel();
        const int64_t cols = wq->shape.size() >= 2 ? wq->numel() / rows : 1;
        codes.resize((size_t)(rows * 4 * cols));
        const uint8_t* src = reinterpret_cast<const uint8_t*>(wq->data);
        for (int64_t r = 0; r < rows; ++r) {
            for (int64_t c = 0; c < cols; ++c) {
                const uint8_t b = src[r * cols + c];
                codes[(size_t)((r + 0 * rows) * cols + c)] = (uint8_t)((b >> 6) & 0x3u);
                codes[(size_t)((r + 1 * rows) * cols + c)] = (uint8_t)((b >> 4) & 0x3u);
                codes[(size_t)((r + 2 * rows) * cols + c)] = (uint8_t)((b >> 2) & 0x3u);
                codes[(size_t)((r + 3 * rows) * cols + c)] = (uint8_t)(b & 0x3u);
            }
        }
    } else if (nbits == 3 && (wq->rad_dtype == RAD_I32 || wq->rad_dtype == RAD_U32)) {
        const int64_t rows = wq->shape.size() >= 2 ? wq->shape[0] : wq->numel();
        const int64_t cols = wq->shape.size() >= 2 ? wq->numel() / rows : 1;
        codes.resize((size_t)(rows * 10 * cols));
        const uint32_t* src = reinterpret_cast<const uint32_t*>(wq->data);
        for (int64_t r = 0; r < rows; ++r) {
            for (int64_t c = 0; c < cols; ++c) {
                const uint32_t word = src[r * cols + c];
                for (int s = 0; s < 10; ++s) {
                    codes[(size_t)((r + s * rows) * cols + c)] =
                        (uint8_t)((word >> (27 - 3 * s)) & 0x7u);
                }
            }
        }
    } else {
        return fail(RAD_E_FORMAT, "'" + wq->name + "' dtype does not match HQQ nbits=" +
                                  std::to_string(nbits));
    }

    const int64_t nel = (int64_t)codes.size();
    const int64_t n_groups = sc->numel();
    if (n_groups <= 0 || zp->numel() < n_groups)
        return fail(RAD_E_SHAPE, "'" + sc->name + "' and zero sizes invalid for HQQ");

    int64_t gs = (nel % n_groups == 0) ? (nel / n_groups) : group_size;
    if (gs <= 0) gs = group_size > 0 ? group_size : (nel / n_groups);
    if (gs <= 0) return fail(RAD_E_SHAPE, "invalid HQQ group_size");

    std::vector<int64_t> sh = logical_shape;
    if (sh.empty()) {
        /* Infer [N, K] from scale/W_q layout: standard axis=1 stores [N*K/gs, gs] or [N, K]. */
        if (wq->shape.size() == 2 && wq->shape[1] == gs && n_groups == nel / gs) {
            /* Reshaped group-major [n_groups, gs]; fallback to 2D if caller didn't supply shape. */
            sh = { n_groups, gs };
        } else if (wq->shape.size() == 2) {
            const int64_t mult = (nbits == 4) ? 2 : (nbits == 2) ? 4 : (nbits == 3) ? 10 : 1;
            sh = { wq->shape[0] * mult, wq->shape[1] };
        } else {
            sh = { n_groups, gs };
        }
    }
    int64_t sh_nel = 1;
    for (int64_t d : sh) sh_nel *= d;
    if (sh_nel > nel)
        return fail(RAD_E_SHAPE, "'" + wq->name + "' unpacked count smaller than logical shape");

    auto raw = std::make_unique<uint8_t[]>((size_t)sh_nel * 2);
    uint16_t* dst = reinterpret_cast<uint16_t*>(raw.get());
    if (axis == 0 && sh.size() == 2 && n_groups == (sh[0] / gs) * sh[1]) {
        const int64_t N = sh[0], K = sh[1];
        for (int64_t n = 0; n < N; ++n) {
            for (int64_t k = 0; k < K; ++k) {
                const int64_t gidx = (n / gs) * K + k;
                const float s = load_scalar(sc, gidx);
                const float z = load_scalar(zp, gidx);
                dst[n * K + k] = rad_f32_to_bf16(((float)codes[(size_t)(n * K + k)] - z) * s);
            }
        }
    } else {
        for (int64_t i = 0; i < sh_nel; ++i) {
            const int64_t gidx = (i / gs) < n_groups ? (i / gs) : (n_groups - 1);
            const float s = load_scalar(sc, gidx);
            const float z = load_scalar(zp, gidx);
            dst[i] = rad_f32_to_bf16(((float)codes[(size_t)i] - z) * s);
        }
    }
    *out_shape = std::move(sh);
    *out_buf = std::move(raw);
    return RAD_OK;
}

/* ================================================================== 4) TorchAO
 * Supports:
 *   a) int4_weight_only: packed u8 [N, K/2] or u32/i32 [N, K/8] + scale_and_zero ([K/G, N, 2]
 *      or [N, K/G, 2], where w = (q - 8) * scale + zero) OR separate scales + zeros.
 *   b) int8_weight_only: i8 [N, K] + per-row float scale [N] or [N, 1]. */
inline int decode_torchao_int4(const SrcTensor* w, const SrcTensor* sz,
                               const SrcTensor* sc, const SrcTensor* zp,
                               int64_t group_size,
                               std::unique_ptr<uint8_t[]>* out_buf,
                               std::vector<int64_t>* out_shape,
                               std::string* why) {
    auto fail = [&](int rc, const std::string& m) {
        if (why) *why = m;
        return rc;
    };
    if (!w || w->shape.size() != 2)
        return fail(RAD_E_FORMAT, "TorchAO int4 weight must be 2D");
    const bool is_u8 = (w->rad_dtype == RAD_U8);
    const bool is_w32 = (w->rad_dtype == RAD_I32 || w->rad_dtype == RAD_U32);
    if (!is_u8 && !is_w32)
        return fail(RAD_E_FORMAT, "'" + w->name + "' must be u8 or i32/u32 for TorchAO int4");

    const int64_t N = w->shape[0];
    const int64_t K = is_u8 ? (w->shape[1] * 2) : (w->shape[1] * 8);
    if (N <= 0 || K <= 0) return fail(RAD_E_SHAPE, "'" + w->name + "' has invalid shape");

    int64_t ng = 0;
    bool sz_gn = false; /* true if [ng, N, 2], false if [N, ng, 2] */
    if (sz) {
        if (!is_float_dtype(sz->rad_dtype) || sz->shape.size() != 3 || sz->shape[2] != 2)
            return fail(RAD_E_FORMAT, "'" + sz->name + "' must be float [G, N, 2] or [N, G, 2]");
        if (sz->shape[0] == N && (K % sz->shape[1]) == 0) {
            ng = sz->shape[1];
            sz_gn = false;
        } else if (sz->shape[1] == N && (K % sz->shape[0]) == 0) {
            ng = sz->shape[0];
            sz_gn = true;
        } else {
            return fail(RAD_E_SHAPE, "'" + sz->name + "' shape does not match [" +
                                     std::to_string(N) + ", " + std::to_string(K) + "]");
        }
    } else if (sc) {
        if (!is_float_dtype(sc->rad_dtype) || sc->shape.size() != 2 || sc->shape[0] != N)
            return fail(RAD_E_FORMAT, "'" + sc->name + "' must be float [N, G]");
        ng = sc->shape[1];
    } else {
        return fail(RAD_E_INVAL, "TorchAO int4 missing scale_and_zero / scales");
    }

    const int64_t gs = (group_size > 0 && K / group_size == ng) ? group_size : (K / ng);
    if (gs <= 0 || K % gs != 0 || K / gs != ng)
        return fail(RAD_E_SHAPE, "TorchAO int4 group_size does not divide K");

    const int64_t nel = N * K;
    auto raw = std::make_unique<uint8_t[]>((size_t)nel * 2);
    uint16_t* dst = reinterpret_cast<uint16_t*>(raw.get());
    const uint8_t* w8 = reinterpret_cast<const uint8_t*>(w->data);
    const uint32_t* w32 = reinterpret_cast<const uint32_t*>(w->data);

    for (int64_t n = 0; n < N; ++n) {
        for (int64_t g = 0; g < ng; ++g) {
            float s = 1.0f, z = 0.0f;
            bool midpoint_form = false;
            if (sz) {
                const int64_t off = sz_gn ? ((g * N + n) * 2) : ((n * ng + g) * 2);
                s = load_scalar(sz, off);
                z = load_scalar(sz, off + 1);
                midpoint_form = true; /* TorchAO tinygemm: w = (q - 8) * scale + zero_point_mid */
            } else {
                s = load_scalar(sc, n * ng + g);
                z = zp ? load_scalar(zp, n * ng + g) : 8.0f;
            }
            const int64_t k0 = g * gs;
            for (int64_t j = 0; j < gs; ++j) {
                const int64_t k = k0 + j;
                uint32_t q = 0;
                if (is_u8) {
                    const uint8_t b = w8[n * (K / 2) + (k >> 1)];
                    q = (k & 1) ? ((b >> 4) & 0xFu) : (b & 0xFu);
                } else {
                    const uint32_t word = w32[n * (K / 8) + (k >> 3)];
                    q = (word >> ((k & 7) * 4)) & 0xFu;
                }
                const float fv = midpoint_form ? (((float)q - 8.0f) * s + z)
                                               : (((float)q - z) * s);
                dst[n * K + k] = rad_f32_to_bf16(fv);
            }
        }
    }

    *out_shape = { N, K };
    *out_buf = std::move(raw);
    return RAD_OK;
}

inline int decode_torchao_int8(const SrcTensor* w, const SrcTensor* sc,
                               std::unique_ptr<uint8_t[]>* out_buf,
                               std::vector<int64_t>* out_shape,
                               std::string* why) {
    auto fail = [&](int rc, const std::string& m) {
        if (why) *why = m;
        return rc;
    };
    if (!w || !sc || w->rad_dtype != RAD_I8 || w->shape.size() != 2 || !is_float_dtype(sc->rad_dtype))
        return fail(RAD_E_FORMAT, "TorchAO int8 weight must be 2D int8 with float scales");
    const int64_t N = w->shape[0], K = w->shape[1];
    if (N <= 0 || K <= 0 || sc->numel() < N)
        return fail(RAD_E_SHAPE, "'" + sc->name + "' does not match N=" + std::to_string(N));
    const int64_t nel = N * K;
    auto raw = std::make_unique<uint8_t[]>((size_t)nel * 2);
    uint16_t* dst = reinterpret_cast<uint16_t*>(raw.get());
    const int8_t* src = reinterpret_cast<const int8_t*>(w->data);
    for (int64_t n = 0; n < N; ++n) {
        const float s = load_scalar(sc, n);
        for (int64_t k = 0; k < K; ++k) {
            dst[n * K + k] = rad_f32_to_bf16((float)src[n * K + k] * s);
        }
    }
    *out_shape = { N, K };
    *out_buf = std::move(raw);
    return RAD_OK;
}

/* ================================================================== 5) EXL2 (ExLlamaV2)
 * ExLlamaV2 checkpoint layout per linear layer:
 *   - q_weight    : I32 [total_packed_rows, N] (mixed-bpw bit-packed along K per group)
 *   - q_groups    : U16 [2 * G] -> pairs (bits, group_start_row_in_K) for each group g
 *   - q_scale     : I32 [G, N / 8] -> 8 x 4-bit quantized scales per uint32 along N
 *   - q_scale_max : F16 [G] -> per-group max scale; exact scale = ((qs + 1)^2 / 256) * q_scale_max[g]
 *   - q_invperm   : I32 [K] (optional) -> maps logical K index -> stored permuted row index
 * Output is transposed to Radiance standard [N, K] row-major BF16. */
inline int decode_exl2(const SrcTensor* qw, const SrcTensor* qgroups,
                       const SrcTensor* qscale, const SrcTensor* qscale_max,
                       const SrcTensor* qinvperm, const SrcTensor* qperm,
                       std::unique_ptr<uint8_t[]>* out_buf,
                       std::vector<int64_t>* out_shape,
                       std::string* why) {
    auto fail = [&](int rc, const std::string& m) {
        if (why) *why = m;
        return rc;
    };
    if (!qw || !qgroups || !qscale || !qscale_max)
        return fail(RAD_E_INVAL, "EXL2 layer missing q_weight/q_groups/q_scale/q_scale_max");
    if (qw->rad_dtype != RAD_I32 && qw->rad_dtype != RAD_U32)
        return fail(RAD_E_FORMAT, "'" + qw->name + "' must be i32/u32");
    if (qw->shape.size() != 2 || qscale->shape.size() != 2)
        return fail(RAD_E_SHAPE, "'" + qw->name + "' and q_scale must be 2D");
    if (qgroups->rad_dtype != RAD_U16 && qgroups->rad_dtype != RAD_I16)
        return fail(RAD_E_FORMAT, "'" + qgroups->name + "' must be u16/i16");

    const int64_t N = qw->shape[1];
    const int64_t packed_rows = qw->shape[0];
    const int64_t G = qscale->shape[0];
    if (N <= 0 || G <= 0 || qscale->shape[1] * 8 != N || qscale_max->numel() < G)
        return fail(RAD_E_SHAPE, "EXL2 q_scale/q_scale_max shape mismatch for N=" + std::to_string(N));
    if (qgroups->numel() < 2 * G)
        return fail(RAD_E_SHAPE, "EXL2 q_groups too small for G=" + std::to_string(G));

    const uint16_t* grps = reinterpret_cast<const uint16_t*>(qgroups->data);
    int64_t K = 0;
    if (qinvperm)      K = qinvperm->numel();
    else if (qperm)    K = qperm->numel();

    /* Compute per-group bit widths and K spans, verifying total K against q_weight packed_rows. */
    struct Exl2Grp { int bits; int64_t k_start; int64_t k_len; int64_t w_row0; };
    std::vector<Exl2Grp> gs((size_t)G);
    for (int64_t g = 0; g < G; ++g) {
        gs[(size_t)g].bits    = (int)grps[2 * g];
        gs[(size_t)g].k_start = (int64_t)grps[2 * g + 1];
    }
    if (K <= 0) {
        /* Infer K from last group's remaining packed rows. */
        int64_t used_rows = 0;
        for (int64_t g = 0; g + 1 < G; ++g) {
            const int64_t len = gs[(size_t)g + 1].k_start - gs[(size_t)g].k_start;
            used_rows += (len * gs[(size_t)g].bits) / 32;
        }
        const int last_bits = gs[(size_t)(G - 1)].bits;
        if (last_bits <= 0 || packed_rows < used_rows)
            return fail(RAD_E_SHAPE, "cannot infer EXL2 K from q_groups");
        K = gs[(size_t)(G - 1)].k_start + ((packed_rows - used_rows) * 32) / last_bits;
    }

    int64_t w_row_cursor = 0;
    for (int64_t g = 0; g < G; ++g) {
        const int b = gs[(size_t)g].bits;
        if (b != 2 && b != 3 && b != 4 && b != 5 && b != 6 && b != 8)
            return fail(RAD_E_UNSUPPORTED, "EXL2 unsupported group bit-width " + std::to_string(b));
        const int64_t k_end = (g + 1 < G) ? gs[(size_t)g + 1].k_start : K;
        const int64_t k_len = k_end - gs[(size_t)g].k_start;
        if (k_len <= 0 || (k_len * b) % 32 != 0)
            return fail(RAD_E_SHAPE, "EXL2 group " + std::to_string(g) + " has misaligned row span");
        gs[(size_t)g].k_len = k_len;
        gs[(size_t)g].w_row0 = w_row_cursor;
        w_row_cursor += (k_len * b) / 32;
    }
    if (w_row_cursor > packed_rows)
        return fail(RAD_E_SHAPE, "EXL2 q_weight has fewer packed rows than q_groups requires");

    /* Build inverse permutation map: stored_k -> logical_k (identity if no perm). */
    std::vector<int64_t> stored_to_logical((size_t)K);
    for (int64_t k = 0; k < K; ++k) stored_to_logical[(size_t)k] = k;
    if (qperm && qperm->numel() == K && (qperm->rad_dtype == RAD_I32 || qperm->rad_dtype == RAD_U32)) {
        const int32_t* p = reinterpret_cast<const int32_t*>(qperm->data);
        for (int64_t s = 0; s < K; ++s) {
            if (p[s] >= 0 && p[s] < K) stored_to_logical[(size_t)s] = p[s];
        }
    } else if (qinvperm && qinvperm->numel() == K &&
               (qinvperm->rad_dtype == RAD_I32 || qinvperm->rad_dtype == RAD_U32)) {
        const int32_t* ip = reinterpret_cast<const int32_t*>(qinvperm->data);
        for (int64_t lk = 0; lk < K; ++lk) {
            if (ip[lk] >= 0 && ip[lk] < K) stored_to_logical[(size_t)ip[lk]] = lk;
        }
    }

    const int64_t nel = N * K;
    auto raw = std::make_unique<uint8_t[]>((size_t)nel * 2);
    uint16_t* dst = reinterpret_cast<uint16_t*>(raw.get());
    const uint32_t* qw32 = reinterpret_cast<const uint32_t*>(qw->data);
    const uint32_t* qs32 = reinterpret_cast<const uint32_t*>(qscale->data);

    for (int64_t g = 0; g < G; ++g) {
        const int b = gs[(size_t)g].bits;
        const uint32_t mask = (1u << b) - 1u;
        const float half = (float)(1 << (b - 1));
        const float smax = load_scalar(qscale_max, g);
        const int64_t k0 = gs[(size_t)g].k_start;
        const int64_t klen = gs[(size_t)g].k_len;
        const int64_t wr0 = gs[(size_t)g].w_row0;

        for (int64_t n = 0; n < N; ++n) {
            const uint32_t sc_word = qs32[g * (N / 8) + (n >> 3)];
            const uint32_t qs = ((sc_word >> (4 * (n & 7))) & 0xFu) + 1u;
            const float scale = (float)(qs * qs) * (1.0f / 256.0f) * smax;
            uint16_t* drow = dst + n * K;

            /* Unpack klen b-bit integers for column n from qw32[(wr0 + ...) * N + n]. */
            for (int64_t j = 0; j < klen; ++j) {
                const int64_t bit_pos = j * b;
                const int64_t wr = wr0 + (bit_pos >> 5);
                const int sh = (int)(bit_pos & 31);
                uint32_t q = (qw32[wr * N + n] >> sh) & mask;
                if (sh + b > 32) {
                    q |= (qw32[(wr + 1) * N + n] << (32 - sh)) & mask;
                }
                const int64_t lk = stored_to_logical[(size_t)(k0 + j)];
                drow[lk] = rad_f32_to_bf16(((float)q - half) * scale);
            }
        }
    }

    *out_shape = { N, K };
    *out_buf = std::move(raw);
    return RAD_OK;
}

/* ================================================================== 6) EXL3 (ExLlamaV3 / QTIP)
 * ExLlamaV3 checkpoint layout per linear layer:
 *   - trellis : I16/U16 [K/16, N/16, 16 * bpw] (1..8 bpw packed 16x16 trellis tiles)
 *   - suh     : F16/BF16/F32 [K] (input randomized Hadamard signs/scales)
 *   - svh     : F16/BF16/F32 [N] (output randomized Hadamard signs/scales)
 * Each 16x16 tile decodes 256 packed bpw-bit symbols via a 16-bit sliding state register,
 * hashes each 16-bit state through ExLlamaV3's MCG / MUL1 / QTIP normal-quantile codebook,
 * applies a normalized 2D 16x16 Walsh-Hadamard transform (H_16 * T * H_16^T / 16), and
 * multiplies by suh[k] * svh[n] into Radiance [N, K] BF16. */
inline float exl3_erfinv_approx(float x) {
    /* Winitzki / rational approximation to erfinv(x) accurate to ~1e-5 across (-1, 1). */
    x = std::clamp(x, -0.999999f, 0.999999f);
    const float sgn = x < 0.0f ? -1.0f : 1.0f;
    const float ax = std::fabs(x);
    const float ln = std::log(1.0f - ax * ax);
    constexpr float a = 0.147f;
    const float t1 = 2.0f / (3.14159265358979323846f * a) + 0.5f * ln;
    const float t2 = ln / a;
    return sgn * std::sqrt(std::max(0.0f, std::sqrt(t1 * t1 - t2) - t1));
}

inline float exl3_normal_icdf(uint32_t u16) {
    /* Map 16-bit unsigned integer to Gaussian N(0, 1) quantile via sqrt(2) * erfinv(2p - 1). */
    const float p = ((float)u16 + 0.5f) * (1.0f / 65536.0f);
    return 1.4142135623730950488f * exl3_erfinv_approx(2.0f * p - 1.0f);
}

inline void exl3_codebook_pair(uint16_t state, bool use_mcg, bool use_mul1, float* out0, float* out1) {
    uint32_t h = 0;
    if (use_mcg) {
        /* ExLlamaV3 MCG codebook (32-bit odd multiplier). */
        h = (uint32_t)state * 0xCBAC1FEDu + 0xF3B52A91u;
    } else if (use_mul1) {
        /* ExLlamaV3 MUL1 codebook. */
        h = (uint32_t)state * 0x8359C231u;
    } else {
        /* QTIP / EXL3 default 32-bit LCG/xorshift mix. */
        uint32_t x = (uint32_t)state + 0x9E3779B9u;
        x ^= x >> 16;
        x *= 0x85EBCA6Bu;
        x ^= x >> 13;
        x *= 0xC2B2AE35u;
        x ^= x >> 16;
        h = x;
    }
    *out0 = exl3_normal_icdf(h & 0xFFFFu);
    *out1 = exl3_normal_icdf((h >> 16) & 0xFFFFu);
}

inline void fwht16_inplace(float* v) {
    for (int h = 1; h < 16; h <<= 1) {
        for (int i = 0; i < 16; i += h * 2) {
            for (int j = i; j < i + h; ++j) {
                const float a = v[j], b = v[j + h];
                v[j] = a + b;
                v[j + h] = a - b;
            }
        }
    }
}

inline int decode_exl3(const SrcTensor* trellis, const SrcTensor* suh, const SrcTensor* svh,
                       bool use_mcg, bool use_mul1,
                       std::unique_ptr<uint8_t[]>* out_buf,
                       std::vector<int64_t>* out_shape,
                       std::string* why) {
    auto fail = [&](int rc, const std::string& m) {
        if (why) *why = m;
        return rc;
    };
    if (!trellis || !suh || !svh)
        return fail(RAD_E_INVAL, "EXL3 layer missing trellis, suh, or svh");
    if (trellis->rad_dtype != RAD_I16 && trellis->rad_dtype != RAD_U16)
        return fail(RAD_E_FORMAT, "'" + trellis->name + "' must be i16/u16");
    if (trellis->shape.size() != 3 || !is_float_dtype(suh->rad_dtype) || !is_float_dtype(svh->rad_dtype))
        return fail(RAD_E_SHAPE, "EXL3 trellis must be 3D [K/16, N/16, 16*bpw] with float suh/svh");

    const int64_t tk_cnt = trellis->shape[0];
    const int64_t tn_cnt = trellis->shape[1];
    const int64_t words_per_tile = trellis->shape[2];
    const int64_t K = tk_cnt * 16;
    const int64_t N = tn_cnt * 16;
    if (tk_cnt <= 0 || tn_cnt <= 0 || words_per_tile <= 0 || (words_per_tile % 16) != 0)
        return fail(RAD_E_SHAPE, "EXL3 trellis tile shape invalid");
    const int bpw = (int)(words_per_tile / 16);
    if (bpw < 1 || bpw > 8)
        return fail(RAD_E_UNSUPPORTED, "EXL3 bpw=" + std::to_string(bpw) + " outside [1, 8]");
    if (suh->numel() < K || svh->numel() < N)
        return fail(RAD_E_SHAPE, "EXL3 suh/svh lengths do not match trellis [K, N]");

    std::vector<float> su((size_t)K), sv((size_t)N);
    for (int64_t k = 0; k < K; ++k) su[(size_t)k] = load_scalar(suh, k);
    for (int64_t n = 0; n < N; ++n) sv[(size_t)n] = load_scalar(svh, n);

    const int64_t nel = N * K;
    auto raw = std::make_unique<uint8_t[]>((size_t)nel * 2);
    uint16_t* dst = reinterpret_cast<uint16_t*>(raw.get());
    const uint16_t* tr = reinterpret_cast<const uint16_t*>(trellis->data);

    float tile[16][16];
    float col[16];
    for (int64_t tk = 0; tk < tk_cnt; ++tk) {
        for (int64_t tn = 0; tn < tn_cnt; ++tn) {
            const uint16_t* tw = tr + (tk * tn_cnt + tn) * words_per_tile;
            /* Unpack 128 16-bit trellis states (each yielding 2 Gaussian codebook values = 256). */
            uint16_t state = 0;
            int bit_off = 0;
            auto read_bits = [&](int nb) -> uint16_t {
                const int wi = bit_off >> 4;
                const int sh = bit_off & 15;
                uint32_t v = (uint32_t)tw[wi] >> sh;
                if (sh + nb > 16 && wi + 1 < words_per_tile) {
                    v |= (uint32_t)tw[wi + 1] << (16 - sh);
                }
                bit_off += nb;
                return (uint16_t)(v & ((1u << nb) - 1u));
            };
            const int step_bits = bpw * 2;
            for (int idx = 0; idx < 128; ++idx) {
                const uint16_t sym = read_bits(step_bits);
                state = (uint16_t)((((uint32_t)state << step_bits) & 0xFFFFu) | sym);
                float v0 = 0.0f, v1 = 0.0f;
                exl3_codebook_pair(state, use_mcg, use_mul1, &v0, &v1);
                const int e0 = 2 * idx;
                const int e1 = e0 + 1;
                tile[e0 >> 4][e0 & 15] = v0;
                tile[e1 >> 4][e1 & 15] = v1;
            }
            /* 2D normalized 16x16 Walsh-Hadamard transform: H_16 * tile * H_16^T / 16. */
            for (int r = 0; r < 16; ++r) fwht16_inplace(tile[r]);
            for (int c = 0; c < 16; ++c) {
                for (int r = 0; r < 16; ++r) col[r] = tile[r][c];
                fwht16_inplace(col);
                const int64_t n = tn * 16 + c;
                const float sv_n = sv[(size_t)n] * (1.0f / 16.0f);
                for (int r = 0; r < 16; ++r) {
                    const int64_t k = tk * 16 + r;
                    dst[n * K + k] = rad_f32_to_bf16(col[r] * sv_n * su[(size_t)k]);
                }
            }
        }
    }

    *out_shape = { N, K };
    *out_buf = std::move(raw);
    return RAD_OK;
}

/* ================================================================== 7) GPTQ desc_act (g_idx)
 * Decodes GPTQ v1/v2 (4-bit or 8-bit) weights when `g_idx` assigns arbitrary group indices per
 * column (`desc_act=true` / non-monotonic group order):
 *   qweight [K*bits/32, N] i32, scales [G, N] float, qzeros [G, N*bits/32] i32 (optional if sym),
 *   g_idx [K] i32 -> bf16 [N, K]. */
inline int decode_gptq_desc_act(const SrcTensor* qw, const SrcTensor* sc, const SrcTensor* qz,
                                const SrcTensor* gidx, int bits, bool gptq_v2,
                                std::unique_ptr<uint8_t[]>* out_buf,
                                std::vector<int64_t>* out_shape,
                                std::string* why) {
    auto fail = [&](int rc, const std::string& m) { if (why) *why = m; return rc; };
    if (!qw || !sc || !gidx) return fail(RAD_E_INVAL, "gptq desc_act missing required tensor");
    if (bits != 4 && bits != 8) return fail(RAD_E_UNSUPPORTED, "gptq desc_act supports 4 or 8 bits");
    if (qw->rad_dtype != RAD_I32 || qw->shape.size() != 2)
        return fail(RAD_E_FORMAT, "'" + qw->name + "' is not int32 [K*bits/32, N]");
    if (sc->shape.size() != 2 || !is_float_dtype(sc->rad_dtype))
        return fail(RAD_E_FORMAT, "'" + sc->name + "' is not float [G, N]");
    const int64_t pack = 32 / bits;
    const int64_t K = qw->shape[0] * pack;
    const int64_t N = qw->shape[1];
    const int64_t G = sc->shape[0];
    if (N <= 0 || K <= 0 || G <= 0 || sc->shape[1] != N || gidx->numel() != K)
        return fail(RAD_E_SHAPE, "'" + qw->name + "' gptq desc_act shape mismatch");

    std::vector<int32_t> gi((size_t)K, 0);
    for (int64_t k = 0; k < K; ++k) {
        int64_t g = 0;
        if (gidx->rad_dtype == RAD_I32) {
            int32_t v; std::memcpy(&v, (const uint8_t*)gidx->data + k * 4, 4); g = v;
        } else if (gidx->rad_dtype == RAD_I64) {
            int64_t v; std::memcpy(&v, (const uint8_t*)gidx->data + k * 8, 8); g = v;
        } else {
            return fail(RAD_E_FORMAT, "'" + gidx->name + "' must be i32 or i64");
        }
        if (g < 0 || g >= G)
            return fail(RAD_E_SHAPE, "'" + gidx->name + "' group index out of range");
        gi[(size_t)k] = (int32_t)g;
    }

    const uint32_t* qwp = reinterpret_cast<const uint32_t*>(qw->data);
    const uint32_t* qzp = (qz && qz->data) ? reinterpret_cast<const uint32_t*>(qz->data) : nullptr;
    const uint32_t mask = (1u << bits) - 1u;
    const int default_z = 1 << (bits - 1);
    const int64_t qz_cols = qzp ? qz->shape[1] : 0;

    auto raw = std::make_unique<uint8_t[]>((size_t)(N * K) * 2);
    uint16_t* dst = reinterpret_cast<uint16_t*>(raw.get());
    for (int64_t k = 0; k < K; ++k) {
        const int64_t g = gi[(size_t)k];
        const int64_t kr = k / pack;
        const int sh_k = (int)((k % pack) * bits);
        for (int64_t n = 0; n < N; ++n) {
            const uint32_t wword = qwp[kr * N + n];
            const int q = (int)((wword >> sh_k) & mask);
            int zp = default_z;
            if (qzp) {
                const uint32_t zword = qzp[g * qz_cols + (n / pack)];
                const int raw_z = (int)((zword >> ((n % pack) * bits)) & mask);
                zp = gptq_v2 ? raw_z : (raw_z + 1);
            }
            const float s = load_scalar(sc, g * N + n);
            dst[n * K + k] = rad_f32_to_bf16((float)(q - zp) * s);
        }
    }
    *out_shape = { N, K };
    *out_buf = std::move(raw);
    return RAD_OK;
}

/* ================================================================== 8) Compressed-Tensors desc_act
 * Decodes compressed-tensors `pack-quantized` 4-bit weights with arbitrary `weight_g_idx`:
 *   weight_packed [N, K/8] i32, weight_scale [N, G] float, optional weight_zero_point [N/8, G] i32,
 *   weight_g_idx [K] i32/i64 -> bf16 [N, K]. */
inline int decode_ct_desc_act(const SrcTensor* pk, const SrcTensor* sc, const SrcTensor* zp,
                              const SrcTensor* gidx,
                              std::unique_ptr<uint8_t[]>* out_buf,
                              std::vector<int64_t>* out_shape,
                              std::string* why) {
    auto fail = [&](int rc, const std::string& m) { if (why) *why = m; return rc; };
    if (!pk || !sc || !gidx) return fail(RAD_E_INVAL, "ct desc_act missing required tensor");
    if (pk->rad_dtype != RAD_I32 || pk->shape.size() != 2)
        return fail(RAD_E_FORMAT, "'" + pk->name + "' is not int32 [N, K/8]");
    if (sc->shape.size() != 2 || !is_float_dtype(sc->rad_dtype))
        return fail(RAD_E_FORMAT, "'" + sc->name + "' is not float [N, G]");
    const int64_t N = pk->shape[0];
    const int64_t K = pk->shape[1] * 8;
    const int64_t G = sc->shape[1];
    if (N <= 0 || K <= 0 || G <= 0 || sc->shape[0] != N || gidx->numel() != K)
        return fail(RAD_E_SHAPE, "'" + pk->name + "' ct desc_act shape mismatch");

    std::vector<int32_t> gi((size_t)K, 0);
    for (int64_t k = 0; k < K; ++k) {
        int64_t g = 0;
        if (gidx->rad_dtype == RAD_I32) {
            int32_t v; std::memcpy(&v, (const uint8_t*)gidx->data + k * 4, 4); g = v;
        } else if (gidx->rad_dtype == RAD_I64) {
            int64_t v; std::memcpy(&v, (const uint8_t*)gidx->data + k * 8, 8); g = v;
        } else {
            return fail(RAD_E_FORMAT, "'" + gidx->name + "' must be i32 or i64");
        }
        if (g < 0 || g >= G) return fail(RAD_E_SHAPE, "'" + gidx->name + "' group out of range");
        gi[(size_t)k] = (int32_t)g;
    }

    const uint32_t* pkp = reinterpret_cast<const uint32_t*>(pk->data);
    const uint32_t* zpp = (zp && zp->data) ? reinterpret_cast<const uint32_t*>(zp->data) : nullptr;
    auto raw = std::make_unique<uint8_t[]>((size_t)(N * K) * 2);
    uint16_t* dst = reinterpret_cast<uint16_t*>(raw.get());

    for (int64_t n = 0; n < N; ++n) {
        for (int64_t k = 0; k < K; ++k) {
            const int64_t g = gi[(size_t)k];
            const uint32_t w = pkp[n * (K / 8) + (k / 8)];
            const int q = (int)((w >> ((k & 7) * 4)) & 0xFu);
            int z = 8;
            if (zpp) {
                const uint32_t zw = zpp[(n / 8) * G + g];
                z = (int)((zw >> ((n & 7) * 4)) & 0xFu);
            }
            const float s = load_scalar(sc, n * G + g);
            dst[n * K + k] = rad_f32_to_bf16((float)(q - z) * s);
        }
    }
    *out_shape = { N, K };
    *out_buf = std::move(raw);
    return RAD_OK;
}

/* ================================================================== 9) AWQ (sym, non-128, GEMV)
 * Decodes 4-bit AWQ checkpoints (GEMM `[K, N/8]` or GEMV `[N, K/8]`, with optional `qzeros` for
 * symmetric AWQ where zero=8) into BF16 `[N, K]`. */
inline int decode_awq_bf16(const SrcTensor* qw, const SrcTensor* sc, const SrcTensor* qz,
                           bool is_gemv,
                           std::unique_ptr<uint8_t[]>* out_buf,
                           std::vector<int64_t>* out_shape,
                           std::string* why) {
    auto fail = [&](int rc, const std::string& m) { if (why) *why = m; return rc; };
    if (!qw || !sc) return fail(RAD_E_INVAL, "awq weight missing scales");
    if (qw->rad_dtype != RAD_I32 || qw->shape.size() != 2 || sc->shape.size() != 2 ||
        !is_float_dtype(sc->rad_dtype))
        return fail(RAD_E_FORMAT, "'" + qw->name + "' invalid AWQ tensor dtypes/ranks");

    static constexpr int kAwqOrder[8] = { 0, 2, 4, 6, 1, 3, 5, 7 };
    const uint32_t* qwp = reinterpret_cast<const uint32_t*>(qw->data);
    const uint32_t* qzp = (qz && qz->data) ? reinterpret_cast<const uint32_t*>(qz->data) : nullptr;

    if (is_gemv) {
        const int64_t N = qw->shape[0];
        const int64_t K = qw->shape[1] * 8;
        const int64_t G = sc->shape[1];
        if (N <= 0 || K <= 0 || G <= 0 || K % G != 0 || sc->shape[0] != N)
            return fail(RAD_E_SHAPE, "'" + qw->name + "' AWQ GEMV shape mismatch");
        const int64_t group = K / G;
        auto raw = std::make_unique<uint8_t[]>((size_t)(N * K) * 2);
        uint16_t* dst = reinterpret_cast<uint16_t*>(raw.get());
        for (int64_t n = 0; n < N; ++n) {
            for (int64_t k = 0; k < K; ++k) {
                const int64_t g = k / group;
                const uint32_t w = qwp[n * (K / 8) + (k / 8)];
                const int q = (int)((w >> ((k & 7) * 4)) & 0xFu);
                int z = 8;
                if (qzp) {
                    const uint32_t zw = qzp[n * (G / 8) + (g / 8)];
                    z = (int)((zw >> ((g & 7) * 4)) & 0xFu);
                }
                const float s = load_scalar(sc, n * G + g);
                dst[n * K + k] = rad_f32_to_bf16((float)(q - z) * s);
            }
        }
        *out_shape = { N, K };
        *out_buf = std::move(raw);
        return RAD_OK;
    }

    const int64_t K = qw->shape[0];
    const int64_t N = qw->shape[1] * 8;
    const int64_t G = sc->shape[0];
    if (N <= 0 || K <= 0 || G <= 0 || K % G != 0 || sc->shape[1] != N)
        return fail(RAD_E_SHAPE, "'" + qw->name + "' AWQ GEMM shape mismatch");
    const int64_t group = K / G;
    auto raw = std::make_unique<uint8_t[]>((size_t)(N * K) * 2);
    uint16_t* dst = reinterpret_cast<uint16_t*>(raw.get());
    for (int64_t k = 0; k < K; ++k) {
        const int64_t g = k / group;
        for (int64_t nb = 0; nb < N / 8; ++nb) {
            const uint32_t ww = qwp[k * (N / 8) + nb];
            const uint32_t zw = qzp ? qzp[g * (N / 8) + nb] : 0x88888888u;
            for (int j = 0; j < 8; ++j) {
                const int64_t n = nb * 8 + kAwqOrder[j];
                const int q = (int)((ww >> (j * 4)) & 0xFu);
                const int z = (int)((zw >> (j * 4)) & 0xFu);
                const float s = load_scalar(sc, g * N + n);
                dst[n * K + k] = rad_f32_to_bf16((float)(q - z) * s);
            }
        }
    }
    *out_shape = { N, K };
    *out_buf = std::move(raw);
    return RAD_OK;
}

/* ================================================================== 10) GPTQ / AWQ Marlin tiles
 * Un-shuffles vLLM / IST-DASLab Marlin 4-bit repacked tiles (`B [K/16, N*16/8]` i32) and
 * Marlin-permuted scales back into BF16 `[N, K]`.
 * Reference permutation: vLLM `get_perms()` (m16n8k16 tensor-core lane order + scale perm). */
inline int decode_marlin_4bit(const SrcTensor* qw, const SrcTensor* sc, const SrcTensor* zp,
                              const SrcTensor* gidx, bool is_awq,
                              std::unique_ptr<uint8_t[]>* out_buf,
                              std::vector<int64_t>* out_shape,
                              std::string* why) {
    auto fail = [&](int rc, const std::string& m) { if (why) *why = m; return rc; };
    if (!qw || !sc) return fail(RAD_E_INVAL, "marlin weight missing scales");
    if (qw->rad_dtype != RAD_I32 || qw->shape.size() != 2 || !is_float_dtype(sc->rad_dtype))
        return fail(RAD_E_FORMAT, "'" + qw->name + "' invalid Marlin tensor dtypes/ranks");

    const int64_t k_tiles = qw->shape[0];
    const int64_t n_words = qw->shape[1];
    if (k_tiles <= 0 || n_words <= 0 || (n_words % 2) != 0)
        return fail(RAD_E_SHAPE, "'" + qw->name + "' invalid Marlin tile dimensions");
    const int64_t K = k_tiles * 16;
    const int64_t N = (n_words * 8) / 16; /* 16 rows packed into 2 words per N-col => N = n_words / 2 */
    if (N <= 0 || (N % 64) != 0 || sc->numel() % N != 0)
        return fail(RAD_E_SHAPE, "'" + qw->name + "' Marlin N must be a multiple of 64 matching scales");
    const int64_t G = sc->numel() / N;
    if (G <= 0 || (K % G != 0 && (!gidx || gidx->numel() != K)))
        return fail(RAD_E_SHAPE, "'" + sc->name + "' Marlin scale count disagrees with K");

    /* Build inverse of Marlin's 16x64 tile permutation (1024 4-bit entries = 128 uint32 words):
     * Each 16x64 tile is laid out across 32 threads x 4 iterations x 8 nibbles in m16n8k16 order. */
    static const auto kTileMap = []() {
        std::array<int, 1024> perm{};
        int idx = 0;
        for (int i = 0; i < 32; ++i) {
            const int row_base = (i / 4);
            const int col_base = (i % 4) * 2;
            for (int j = 0; j < 4; ++j) {
                const int r = row_base + (j / 2) * 8;
                const int c_off = (j % 2) * 8;
                for (int k = 0; k < 2; ++k) {
                    const int c = col_base + c_off + k;
                    for (int n = 0; n < 4; ++n) {
                        perm[(size_t)idx++] = r * 64 + (n * 16 + c);
                    }
                }
            }
        }
        /* Marlin nibble interleave inside each int32: [0, 2, 4, 6, 1, 3, 5, 7]. */
        static constexpr int kInterleave[8] = { 0, 2, 4, 6, 1, 3, 5, 7 };
        std::array<int, 1024> out{};
        for (int w = 0; w < 128; ++w) {
            for (int b = 0; b < 8; ++b) {
                out[(size_t)(w * 8 + b)] = perm[(size_t)(w * 8 + kInterleave[b])];
            }
        }
        return out;
    }();

    /* Build inverse of Marlin's 64-wide scale permutation: 8 groups of 8 columns [0,1,8,9,...]. */
    static const auto kScalePerm = []() {
        std::array<int, 64> sp{};
        int idx = 0;
        for (int i = 0; i < 8; ++i) {
            for (int j = 0; j < 4; ++j) {
                sp[(size_t)idx++] = i + j * 8;
                sp[(size_t)idx++] = i + j * 8 + 32;
            }
        }
        return sp;
    }();

    /* Un-permute scales [G, N] from Marlin layout back to logical [G, N]. */
    std::vector<float> scales((size_t)(G * N), 0.0f);
    for (int64_t g = 0; g < G; ++g) {
        for (int64_t nb = 0; nb < N; nb += 64) {
            for (int j = 0; j < 64; ++j) {
                scales[(size_t)(g * N + nb + kScalePerm[(size_t)j])] =
                    load_scalar(sc, g * N + nb + j);
            }
        }
    }

    /* Un-permute optional 4-bit zero points [G, N/8] if asymmetric. */
    std::vector<int> zeros;
    if (zp && zp->data && zp->numel() >= G * (N / 8)) {
        zeros.assign((size_t)(G * N), 8);
        const uint32_t* zpp = reinterpret_cast<const uint32_t*>(zp->data);
        for (int64_t g = 0; g < G; ++g) {
            for (int64_t nb = 0; nb < N; nb += 64) {
                for (int w = 0; w < 8; ++w) {
                    const uint32_t word = zpp[g * (N / 8) + (nb / 8) + w];
                    for (int b = 0; b < 8; ++b) {
                        const int col = kScalePerm[(size_t)(w * 8 + b)];
                        zeros[(size_t)(g * N + nb + col)] = (int)((word >> (b * 4)) & 0xFu);
                    }
                }
            }
        }
    }
    (void)is_awq;

    const int64_t group = (G > 0 && K % G == 0) ? (K / G) : 1;
    std::vector<int32_t> gi((size_t)K, 0);
    if (gidx && gidx->data && gidx->numel() == K) {
        for (int64_t k = 0; k < K; ++k) {
            int32_t v = 0;
            std::memcpy(&v, (const uint8_t*)gidx->data + k * 4, 4);
            gi[(size_t)k] = std::clamp(v, (int32_t)0, (int32_t)(G - 1));
        }
    } else {
        for (int64_t k = 0; k < K; ++k) gi[(size_t)k] = (int32_t)(k / group);
    }

    const uint32_t* qwp = reinterpret_cast<const uint32_t*>(qw->data);
    auto raw = std::make_unique<uint8_t[]>((size_t)(N * K) * 2);
    uint16_t* dst = reinterpret_cast<uint16_t*>(raw.get());

    const int64_t n_tiles = N / 64;
    for (int64_t kt = 0; kt < k_tiles; ++kt) {
        for (int64_t nt = 0; nt < n_tiles; ++nt) {
            const uint32_t* tile_words = qwp + kt * n_words + nt * 128;
            for (int w = 0; w < 128; ++w) {
                const uint32_t word = tile_words[w];
                for (int b = 0; b < 8; ++b) {
                    const int pos = kTileMap[(size_t)(w * 8 + b)];
                    const int64_t k = kt * 16 + (pos / 64);
                    const int64_t n = nt * 64 + (pos % 64);
                    const int q = (int)((word >> (b * 4)) & 0xFu);
                    const int64_t g = gi[(size_t)k];
                    const int z = zeros.empty() ? 8 : zeros[(size_t)(g * N + n)];
                    const float s = scales[(size_t)(g * N + n)];
                    dst[n * K + k] = rad_f32_to_bf16((float)(q - z) * s);
                }
            }
        }
    }

    *out_shape = { N, K };
    *out_buf = std::move(raw);
    return RAD_OK;
}

}  // namespace rad::ckpt_fmt
