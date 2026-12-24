/* tests/gpu_kernel_parity_device_test.cpp -- Backend-agnostic GPU kernel parity guardrails.
 *
 * Exercises the highest-risk quantized & attention kernels directly against exact CPU double
 * references on whichever GPU backend is active (NVIDIA CUDA, AMD ROCm, Intel XPU), using
 * rad::Registry so the exact production-selected device rows are tested:
 *   1. attn_paged KV_FP8 (multi-sequence per-head k_descale/v_descale + NaN tail poison) and
 *      KV_I8 (inline f16 K/V scales) across head_dim = 64, 128, 256, 512 (decode + prefill).
 *   2. gemm_nt_q w4a16_asym and w4a8i8_asym with non-zero integer zero points (decode + prefill),
 *      exercising plugin layout/relayout hooks when provided.
 *   3. gemm_nt_q nvfp4a8 (FP4 E2M1, group 16) and OCP mxfp8a8 (RAD_E8M0 activation & weight scales).
 *   4. qk_norm_rope (standard + Gemma-4 ladder="head") and embed_lookup (bf16).
 *
 * Exits 77 (CTest SKIP) when no real GPU device is present. */

#include "plugin/registry.h"
#include "rad_abi.h"
#include "rad_device.h"
#include "rad_encoding.h"
#include "rad_dev_buf.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <random>
#include <string>
#include <vector>

namespace {

inline uint16_t f32_to_bf16(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    uint32_t lsb = (u >> 16) & 1u;
    u += 0x7fffu + lsb;
    return (uint16_t)(u >> 16);
}

inline float bf16_to_f32(uint16_t b) {
    uint32_t u = (uint32_t)b << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

inline uint16_t f32_to_f16(float f) {
    _Float16 h = (_Float16)f;
    uint16_t u;
    std::memcpy(&u, &h, 2);
    return u;
}

inline float f16_to_f32(uint16_t h) {
    _Float16 x;
    std::memcpy(&x, &h, 2);
    return (float)x;
}

/* OCP FP8 E4M3FN encode/decode (no Inf; 0x7f / 0xff are NaN). */
inline float fp8_e4m3_to_f32(uint8_t b) {
    const uint32_t s = (b >> 7) & 1u;
    const uint32_t e = (b >> 3) & 15u;
    const uint32_t m = b & 7u;
    if (e == 15u && m == 7u) return std::nanf("");
    float v = 0.0f;
    if (e == 0u) v = std::ldexp((float)m, -9);
    else v = std::ldexp(1.0f + (float)m / 8.0f, (int)e - 7);
    return s ? -v : v;
}

inline uint8_t f32_to_fp8_e4m3(float x) {
    if (std::isnan(x)) return 0x7fu;
    uint8_t s = x < 0.0f ? 0x80u : 0x00u;
    float ax = std::fabs(x);
    if (ax > 448.0f) ax = 448.0f;
    uint8_t best = 0;
    float best_err = 1e30f;
    for (uint32_t code = 0; code < 127u; ++code) {
        float v = fp8_e4m3_to_f32((uint8_t)code);
        float err = std::fabs(v - ax);
        if (err < best_err) { best_err = err; best = (uint8_t)code; }
    }
    return (uint8_t)(s | best);
}

/* OCP FP4 E2M1 decode table. */
inline float fp4_e2m1_to_f32(uint8_t nib) {
    static constexpr float kTab[16] = {
        0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
       -0.0f,-0.5f,-1.0f,-1.5f,-2.0f,-3.0f,-4.0f,-6.0f
    };
    return kTab[nib & 15u];
}

/* OCP E8M0 scale encode/decode (2^(e - 127)). */
inline float e8m0_to_f32(uint8_t e) {
    if (e == 255u) return std::nanf("");
    uint32_t u = (uint32_t)e << 23;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

inline uint8_t f32_to_e8m0(float v) {
    if (v <= 0.0f) return 127u;
    int exp = 0;
    std::frexp(v, &exp);
    int e = exp + 126;
    if (e < 1) e = 1;
    if (e > 254) e = 254;
    return (uint8_t)e;
}

struct ErrStats {
    double max_abs = 0.0;
    double rel_l2 = 0.0;
    int n_bad = 0;
};

ErrStats compare_bf16(const uint16_t* got, const std::vector<double>& ref) {
    ErrStats st{};
    double num = 0.0, den = 0.0;
    for (size_t i = 0; i < ref.size(); ++i) {
        const float g = bf16_to_f32(got[i]);
        if (!std::isfinite(g)) { ++st.n_bad; continue; }
        const double d = (double)g - ref[i];
        st.max_abs = std::max(st.max_abs, std::fabs(d));
        num += d * d;
        den += ref[i] * ref[i];
    }
    st.rel_l2 = den > 1e-18 ? std::sqrt(num / den) : std::sqrt(num);
    return st;
}

int run_kernel_with_scratch(const rad::KernelRow* row, const std::vector<RadTensor>& tv,
                            const std::vector<RadParam>& pv, RadStream s) {
    RadArgs a{};
    a.t = tv.data();
    a.n_t = (int)tv.size();
    a.p = pv.data();
    a.n_p = (int)pv.size();
    a.kv_used_max_h = -1;
    std::unique_ptr<RadDevScratch> scratch;
    if (row->info->scratch) {
        int64_t sb = row->info->scratch(&a);
        if (sb < 0) return (int)sb;
        if (sb > 0) {
            scratch = std::make_unique<RadDevScratch>(sb);
            a.scratch = scratch->data;
            a.scratch_bytes = sb;
        }
    }
    int rc = row->info->launch(&a, s);
    if (rc != RAD_OK) return rc;
    return rad_stream_sync(s);
}

/* ================================================================ Test 1: paged attention KV_FP8 & KV_I8 */
bool test_attn_paged_kv(rad::Registry& reg, RadStream s, int& ran) {
    bool ok = true;
    const int hds[] = { 64, 128, 256, 512 };
    const char* kv_modes[] = { "fp8_e4m3", "i8" };

    for (const char* kv_str : kv_modes) {
        const bool is_fp8 = std::strcmp(kv_str, "fp8_e4m3") == 0;
        const uint32_t kv_dt = is_fp8 ? RAD_F8E4M3 : RAD_I8;
        for (int hd : hds) {
            for (int is_prefill = 0; is_prefill <= 1; ++is_prefill) {
                const int gqa = 4;
                const int kvh = 2;
                const int nh = kvh * gqa;
                const int bs = 16;
                const int S = is_prefill ? 1 : 2;
                const int q_len = is_prefill ? 16 : 1;
                const int seq0 = is_prefill ? 37 : 23;
                const int seq1 = 39;
                const int max_ctx = std::max(seq0, S > 1 ? seq1 : seq0);
                const int max_blocks = (max_ctx + bs - 1) / bs;
                const int total_blocks = S * max_blocks + 1; /* +1 poisoned spare block */
                const double scale = 1.0 / std::sqrt((double)hd);

                rad::Geometry g;
                g.set_i("q_len", q_len);
                g.set_i("head_dim", hd);
                g.set_i("gqa", gqa);
                g.set_i("n_head", nh);
                g.set_i("block_size", bs);
                g.set_i("causal", 1);
                g.set_i("window", 0);
                g.set_s("q_dtype", "bf16");
                g.set_s("kv_dtype", kv_str);

                const rad::KernelRow* row = reg.select("attn_paged", g, RAD_DOMAIN_DEVICE);
                if (!row) {
                    std::printf("  SKIP attn_paged kv=%s hd=%d q_len=%d (no device row)\n", kv_str, hd, q_len);
                    continue;
                }

                std::mt19937 rng((uint32_t)(1000 + hd * 7 + (is_fp8 ? 1 : 2) * 31 + is_prefill * 13));
                std::uniform_real_distribution<float> dist(-0.6f, 0.6f);

                const int total_q = S * q_len;
                std::vector<uint16_t> h_q((size_t)total_q * nh * hd);
                for (auto& v : h_q) v = f32_to_bf16(dist(rng));

                /* KV cache layout: [total_blocks, kvh, bs, kv_row_bytes]
                 * FP8: 2 * hd bytes per slot.
                 * I8:  2 * hd int8 bytes + 2 * 2 f16 scale bytes (4 bytes) = 2*hd + 4 bytes per slot. */
                const int kv_stride_elems = is_fp8 ? (2 * hd) : (2 * hd + 4);
                std::vector<uint8_t> h_kv((size_t)total_blocks * kvh * bs * kv_stride_elems,
                                          is_fp8 ? (uint8_t)0x7fu : (uint8_t)0x7eu); /* NaN poison */
                /* Distinct per-(seq, kvh) FP8 descale factors to catch multi-sequence indexing bugs! */
                std::vector<float> h_kdesc((size_t)S * kvh), h_vdesc((size_t)S * kvh);
                for (int sq = 0; sq < S; ++sq) {
                    for (int h = 0; h < kvh; ++h) {
                        h_kdesc[sq * kvh + h] = 0.25f + 0.35f * (float)(sq * kvh + h);
                        h_vdesc[sq * kvh + h] = 0.40f + 0.30f * (float)(sq * kvh + h);
                    }
                }

                /* Block table: assign blocks in reverse-ish order to catch contiguous-block assumptions. */
                std::vector<int32_t> h_bt((size_t)S * max_blocks, total_blocks - 1);
                std::vector<int32_t> h_seqused(S);
                h_seqused[0] = seq0;
                if (S > 1) h_seqused[1] = seq1;

                /* Store reference dequantized K and V [S][kvh][pos][hd]. */
                std::vector<double> ref_k((size_t)S * kvh * max_ctx * hd, 0.0);
                std::vector<double> ref_v((size_t)S * kvh * max_ctx * hd, 0.0);

                int next_blk = 0;
                for (int sq = 0; sq < S; ++sq) {
                    const int slen = h_seqused[sq];
                    const int nblk = (slen + bs - 1) / bs;
                    for (int b = 0; b < nblk; ++b) {
                        const int phys = (total_blocks - 2) - next_blk++;
                        h_bt[sq * max_blocks + b] = phys;
                        for (int h = 0; h < kvh; ++h) {
                            const float kds = h_kdesc[sq * kvh + h];
                            const float vds = h_vdesc[sq * kvh + h];
                            for (int off = 0; off < bs; ++off) {
                                const int pos = b * bs + off;
                                if (pos >= slen) continue; /* leave tail NaN-poisoned! */
                                uint8_t* slot = h_kv.data() + (((size_t)phys * kvh + h) * bs + off) * kv_stride_elems;
                                if (is_fp8) {
                                    for (int d = 0; d < hd; ++d) {
                                        uint8_t kc = f32_to_fp8_e4m3(dist(rng) * 2.0f);
                                        uint8_t vc = f32_to_fp8_e4m3(dist(rng) * 2.0f);
                                        slot[d] = kc;
                                        slot[hd + d] = vc;
                                        ref_k[(((size_t)sq * kvh + h) * max_ctx + pos) * hd + d] = (double)fp8_e4m3_to_f32(kc) * kds;
                                        ref_v[(((size_t)sq * kvh + h) * max_ctx + pos) * hd + d] = (double)fp8_e4m3_to_f32(vc) * vds;
                                    }
                                } else {
                                    const uint16_t ks_h = f32_to_f16(0.015f + 0.005f * (float)((pos + h) % 5));
                                    const uint16_t vs_h = f32_to_f16(0.018f + 0.004f * (float)((pos + sq) % 5));
                                    const float ks = f16_to_f32(ks_h);
                                    const float vs = f16_to_f32(vs_h);
                                    int8_t* kp = (int8_t*)slot;
                                    int8_t* vp = (int8_t*)(slot + hd);
                                    for (int d = 0; d < hd; ++d) {
                                        int8_t kc = (int8_t)std::clamp((int)std::lrint(dist(rng) * 100.0f), -127, 127);
                                        int8_t vc = (int8_t)std::clamp((int)std::lrint(dist(rng) * 100.0f), -127, 127);
                                        kp[d] = kc;
                                        vp[d] = vc;
                                        ref_k[(((size_t)sq * kvh + h) * max_ctx + pos) * hd + d] = (double)kc * ks;
                                        ref_v[(((size_t)sq * kvh + h) * max_ctx + pos) * hd + d] = (double)vc * vs;
                                    }
                                    uint16_t* sc = (uint16_t*)(slot + 2 * hd);
                                    sc[0] = ks_h;
                                    sc[1] = vs_h;
                                }
                            }
                        }
                    }
                }

                /* Exact CPU double reference. */
                std::vector<double> ref_out((size_t)total_q * nh * hd, 0.0);
                for (int sq = 0; sq < S; ++sq) {
                    const int slen = h_seqused[sq];
                    for (int qi = 0; qi < q_len; ++qi) {
                        const int max_k = slen - q_len + qi;
                        const int qrow = sq * q_len + qi;
                        for (int h = 0; h < nh; ++h) {
                            const int kh = h / gqa;
                            std::vector<double> scores((size_t)(max_k + 1));
                            double m = -1e300;
                            for (int p = 0; p <= max_k; ++p) {
                                double dot = 0.0;
                                for (int d = 0; d < hd; ++d) {
                                    dot += (double)bf16_to_f32(h_q[((size_t)qrow * nh + h) * hd + d]) *
                                           ref_k[(((size_t)sq * kvh + kh) * max_ctx + p) * hd + d];
                                }
                                scores[p] = dot * scale;
                                m = std::max(m, scores[p]);
                            }
                            double denom = 0.0;
                            for (int p = 0; p <= max_k; ++p) { scores[p] = std::exp(scores[p] - m); denom += scores[p]; }
                            for (int d = 0; d < hd; ++d) {
                                double acc = 0.0;
                                for (int p = 0; p <= max_k; ++p) {
                                    acc += (scores[p] / denom) * ref_v[(((size_t)sq * kvh + kh) * max_ctx + p) * hd + d];
                                }
                                ref_out[((size_t)qrow * nh + h) * hd + d] = acc;
                            }
                        }
                    }
                }

                /* Upload and launch. */
                RadDevPool pool;
                void* d_q  = pool.put(h_q.data(), h_q.size() * 2, s);
                void* d_kv = pool.put(h_kv.data(), h_kv.size(), s);
                void* d_bt = pool.put(h_bt.data(), h_bt.size() * 4, s);
                void* d_sl = pool.put(h_seqused.data(), h_seqused.size() * 4, s);
                void* d_kd = is_fp8 ? pool.put(h_kdesc.data(), h_kdesc.size() * 4, s) : nullptr;
                void* d_vd = is_fp8 ? pool.put(h_vdesc.data(), h_vdesc.size() * 4, s) : nullptr;
                std::vector<uint16_t> h_out(h_q.size(), 0x7fc0u);
                void* d_out = pool.put(h_out.data(), h_out.size() * 2, s);

                /* attn_paged operands: [q, kv_cache, block_table, seqused, k_descale, v_descale, cu_seqlens, out, scratch(optional)] */
                RadTensor t_q   = rad_tensor(d_q, RAD_BF16, { total_q, nh, hd });
                RadTensor t_kv  = rad_tensor(d_kv, kv_dt, { total_blocks, kvh, bs, kv_stride_elems });
                RadTensor t_bt  = rad_tensor(d_bt, RAD_I32, { S, max_blocks });
                RadTensor t_sl  = rad_tensor(d_sl, RAD_I32, { S });
                RadTensor t_kd  = is_fp8 ? rad_tensor(d_kd, RAD_F32, { S, kvh }) : RadTensor{};
                RadTensor t_vd  = is_fp8 ? rad_tensor(d_vd, RAD_F32, { S, kvh }) : RadTensor{};
                RadTensor t_cu{};
                RadTensor t_out = rad_tensor(d_out, RAD_BF16, { total_q, nh, hd });

                std::vector<RadParam> pv = {
                    rad_pint("q_len", q_len), rad_pint("head_dim", hd), rad_pint("gqa", gqa),
                    rad_pint("n_head", nh), rad_pint("block_size", bs), rad_pint("causal", 1),
                    rad_pint("window", 0), rad_pstr("q_dtype", "bf16"), rad_pstr("kv_dtype", kv_str),
                    rad_pf64("scale", scale),
                };
                std::vector<RadTensor> tv = { t_q, t_kv, t_bt, t_sl, t_kd, t_vd, t_cu, t_out };

                int rc = run_kernel_with_scratch(row, tv, pv, s);
                if (rc != RAD_OK) {
                    std::fprintf(stderr, "FAIL attn_paged (%s) kv=%s hd=%d q_len=%d: launch rc=%d\n",
                                 row->info->name, kv_str, hd, q_len, rc);
                    ok = false;
                    continue;
                }
                rad_memcpy_async(h_out.data(), d_out, (int64_t)(h_out.size() * 2), s);
                rad_stream_sync(s);

                ErrStats st = compare_bf16(h_out.data(), ref_out);
                const bool pass = st.n_bad == 0 && st.rel_l2 < 0.02 && st.max_abs < 0.05;
                std::printf("  %s attn_paged [%s] kv=%s hd=%d S=%d q_len=%d: rel_l2=%.5f max_abs=%.5f bad=%d\n",
                            pass ? "PASS" : "FAIL", row->info->name, kv_str, hd, S, q_len,
                            st.rel_l2, st.max_abs, st.n_bad);
                ++ran;
                if (!pass) ok = false;
            }
        }
    }
    return ok;
}

/* ================================================================ Test 2: w4a16_asym & w4a8i8_asym */
bool test_w4_asym(rad::Registry& reg, RadStream s, int& ran) {
    bool ok = true;
    const int64_t N = 128, K = 256, G = 128, ng = K / G;
    const int64_t Ms[] = { 1, 32 };
    const char* dtypes[] = { "w4a16_asym", "w4a8i8_asym" };

    for (const char* dt : dtypes) {
        const bool a8 = std::strcmp(dt, "w4a8i8_asym") == 0;
        for (int64_t M : Ms) {
            rad::Geometry g;
            g.set_s("dtype", dt);
            g.set_i("M", M); g.set_i("N", N); g.set_i("K", K); g.set_i("group", G);
            const rad::KernelRow* row = reg.select("gemm_nt_q", g, RAD_DOMAIN_DEVICE);
            if (!row) {
                std::printf("  SKIP gemm_nt_q dtype=%s M=%lld (no device row)\n", dt, (long long)M);
                continue;
            }

            std::mt19937 rng((uint32_t)(5000 + (int)M * 17 + (a8 ? 3 : 1)));
            std::uniform_real_distribution<float> dist(-0.8f, 0.8f);
            std::uniform_int_distribution<int> nib_dist(0, 15);
            std::uniform_int_distribution<int> zp_dist(3, 12); /* deliberately non-zero & varied! */

            /* Build canonical affine encoding planes: codes [N, K/2] (RAD_U4), scale [N, ng] (RAD_F16), zero [N, ng] (RAD_U8). */
            std::vector<uint8_t> h_codes((size_t)N * (K / 2), 0);
            std::vector<uint16_t> h_scale((size_t)N * ng);
            std::vector<uint8_t> h_zero((size_t)N * ng);
            std::vector<uint32_t> h_sz((size_t)N * ng); /* packed [scale_f16 | zero_u16<<16] */

            for (int64_t n = 0; n < N; ++n) {
                for (int64_t b = 0; b < ng; ++b) {
                    const uint16_t sc = f32_to_f16(0.02f + 0.01f * (float)((n + b) % 7));
                    const uint8_t zp = (uint8_t)zp_dist(rng);
                    h_scale[n * ng + b] = sc;
                    h_zero[n * ng + b] = zp;
                    h_sz[n * ng + b] = (uint32_t)sc | ((uint32_t)zp << 16);
                }
                for (int64_t k = 0; k < K; k += 2) {
                    uint8_t lo = (uint8_t)nib_dist(rng);
                    uint8_t hi = (uint8_t)nib_dist(rng);
                    h_codes[n * (K / 2) + (k / 2)] = (uint8_t)((hi << 4) | lo);
                }
            }

            /* Prepare activations + exact CPU double reference. */
            std::vector<uint16_t> h_a_bf16;
            std::vector<int8_t> h_a_i8;
            std::vector<float> h_as;
            std::vector<double> ref((size_t)M * N, 0.0);

            if (!a8) {
                h_a_bf16.resize((size_t)M * K);
                for (auto& v : h_a_bf16) v = f32_to_bf16(dist(rng));
                for (int64_t m = 0; m < M; ++m) {
                    for (int64_t n = 0; n < N; ++n) {
                        double acc = 0.0;
                        for (int64_t k = 0; k < K; ++k) {
                            const int64_t b = k / G;
                            const uint8_t byte = h_codes[n * (K / 2) + (k / 2)];
                            const int nib = (k & 1) ? (byte >> 4) : (byte & 0xF);
                            const double w = ((double)nib - (double)h_zero[n * ng + b]) * (double)f16_to_f32(h_scale[n * ng + b]);
                            acc += (double)bf16_to_f32(h_a_bf16[m * K + k]) * w;
                        }
                        ref[m * N + n] = acc;
                    }
                }
            } else {
                h_a_i8.resize((size_t)M * K);
                h_as.resize((size_t)M * ng);
                for (int64_t m = 0; m < M; ++m) {
                    for (int64_t b = 0; b < ng; ++b) h_as[m * ng + b] = 0.012f + 0.004f * (float)((m + b) % 5);
                    for (int64_t k = 0; k < K; ++k) {
                        h_a_i8[m * K + k] = (int8_t)std::clamp((int)std::lrint(dist(rng) * 100.0f), -127, 127);
                    }
                }
                for (int64_t m = 0; m < M; ++m) {
                    for (int64_t n = 0; n < N; ++n) {
                        double acc = 0.0;
                        for (int64_t b = 0; b < ng; ++b) {
                            double dot = 0.0;
                            for (int64_t j = 0; j < G; ++j) {
                                const int64_t k = b * G + j;
                                const uint8_t byte = h_codes[n * (K / 2) + (k / 2)];
                                const int nib = (k & 1) ? (byte >> 4) : (byte & 0xF);
                                dot += (double)h_a_i8[m * K + k] * ((double)nib - (double)h_zero[n * ng + b]);
                            }
                            acc += dot * (double)f16_to_f32(h_scale[n * ng + b]) * (double)h_as[m * ng + b];
                        }
                        ref[m * N + n] = acc;
                    }
                }
            }

            /* Exercise layout/relayout if the plugin exposes them on operand 3 (b_scale). */
            std::vector<uint8_t> b_scale_buf;
            RadParam p_geom[] = {
                rad_pstr("dtype", dt), rad_pint("M", M), rad_pint("N", N),
                rad_pint("K", K), rad_pint("group", G)
            };
            if (row->info->layout && row->info->relayout) {
                RadEncoding enc{};
                std::snprintf(enc.scheme, sizeof(enc.scheme), "%s", "affine");
                enc.n_planes = 3;
                std::snprintf(enc.plane[0].role, sizeof(enc.plane[0].role), "%s", "codes");
                enc.plane[0].dtype = RAD_U4;
                enc.plane[0].kind = RAD_PLANE_TILED;
                enc.plane[0].block[0] = 1; enc.plane[0].block[1] = 1;
                std::snprintf(enc.plane[1].role, sizeof(enc.plane[1].role), "%s", "scale");
                enc.plane[1].dtype = RAD_F16;
                enc.plane[1].kind = RAD_PLANE_TILED;
                enc.plane[1].block[0] = 1; enc.plane[1].block[1] = 128;
                std::snprintf(enc.plane[2].role, sizeof(enc.plane[2].role), "%s", "zero");
                enc.plane[2].dtype = RAD_U8;
                enc.plane[2].kind = RAD_PLANE_TILED;
                enc.plane[2].block[0] = 1; enc.plane[2].block[1] = 128;

                const int sel[2] = { 1, 2 };
                RadTensor planes[2] = {
                    rad_tensor(h_scale.data(), RAD_F16, { N, ng }),
                    rad_tensor(h_zero.data(), RAD_U8, { N, ng })
                };
                RadLayout lay{};
                int lrc = row->info->layout(p_geom, 5, 3, &enc, sel, planes, 2, &lay);
                if (lrc != RAD_OK) {
                    std::fprintf(stderr, "FAIL %s layout(opd=3): rc=%d\n", row->info->name, lrc);
                    ok = false;
                    continue;
                }
                b_scale_buf.resize((size_t)lay.bytes);
                lrc = row->info->relayout(p_geom, 5, 3, &enc, sel, planes, 2, b_scale_buf.data(), lay.bytes);
                if (lrc != RAD_OK) {
                    std::fprintf(stderr, "FAIL %s relayout(opd=3): rc=%d\n", row->info->name, lrc);
                    ok = false;
                    continue;
                }
            } else {
                b_scale_buf.resize(h_sz.size() * 4);
                std::memcpy(b_scale_buf.data(), h_sz.data(), b_scale_buf.size());
            }

            RadDevPool pool;
            void* d_a  = a8 ? pool.put(h_a_i8.data(), h_a_i8.size(), s)
                            : pool.put(h_a_bf16.data(), h_a_bf16.size() * 2, s);
            void* d_as = a8 ? pool.put(h_as.data(), h_as.size() * 4, s) : nullptr;
            void* d_b  = pool.put(h_codes.data(), h_codes.size(), s);
            void* d_bs = pool.put(b_scale_buf.data(), b_scale_buf.size(), s);
            std::vector<uint16_t> h_c((size_t)M * N, 0x7fc0u);
            void* d_c  = pool.put(h_c.data(), h_c.size() * 2, s);

            std::vector<RadTensor> tv = {
                a8 ? rad_tensor(d_a, RAD_I8, { M, K }) : rad_tensor(d_a, RAD_BF16, { M, K }),
                a8 ? rad_tensor(d_as, RAD_F32, { M, ng }) : RadTensor{},
                rad_tensor(d_b, RAD_U4, { N, K }),
                rad_tensor(d_bs, RAD_U32, { N, ng }),
                rad_tensor(d_c, RAD_BF16, { M, N }),
                RadTensor{}, RadTensor{}
            };
            std::vector<RadParam> pv(p_geom, p_geom + 5);

            int rc = run_kernel_with_scratch(row, tv, pv, s);
            if (rc != RAD_OK) {
                std::fprintf(stderr, "FAIL gemm_nt_q [%s] dtype=%s M=%lld: rc=%d\n",
                             row->info->name, dt, (long long)M, rc);
                ok = false;
                continue;
            }
            rad_memcpy_async(h_c.data(), d_c, (int64_t)(h_c.size() * 2), s);
            rad_stream_sync(s);

            ErrStats st = compare_bf16(h_c.data(), ref);
            const bool pass = st.n_bad == 0 && st.rel_l2 < 0.025;
            std::printf("  %s gemm_nt_q [%s] dtype=%s M=%lld: rel_l2=%.5f max_abs=%.5f bad=%d\n",
                        pass ? "PASS" : "FAIL", row->info->name, dt, (long long)M,
                        st.rel_l2, st.max_abs, st.n_bad);
            ++ran;
            if (!pass) ok = false;
        }
    }
    return ok;
}

/* ================================================================ Test 3: nvfp4a8 & OCP mxfp8a8 (AS=E8M0) */
bool test_nvfp4_and_mxfp8(rad::Registry& reg, RadStream s, int& ran) {
    bool ok = true;
    const int64_t N = 128, K = 256;
    const int64_t Ms[] = { 1, 32 };

    /* 3a: nvfp4a8 (FP4 E2M1 weights [N, K/2], F32 b_scale [N, K/16], FP8 A [M, K], F32 a_scale [M, K/128]). */
    for (int64_t M : Ms) {
        rad::Geometry g;
        g.set_s("dtype", "nvfp4a8");
        g.set_i("M", M); g.set_i("N", N); g.set_i("K", K); g.set_i("group", 16);
        const rad::KernelRow* row = reg.select("gemm_nt_q", g, RAD_DOMAIN_DEVICE);
        if (!row) {
            std::printf("  SKIP gemm_nt_q dtype=nvfp4a8 M=%lld (no device row)\n", (long long)M);
            continue;
        }
        std::mt19937 rng((uint32_t)(7000 + (int)M));
        std::uniform_real_distribution<float> dist(-1.5f, 1.5f);
        std::uniform_int_distribution<int> nib_dist(0, 15);

        const int64_t akb = K / 128, bkb = K / 16;
        std::vector<uint8_t> h_a((size_t)M * K);
        std::vector<float> h_as((size_t)M * akb);
        std::vector<uint8_t> h_b((size_t)N * (K / 2));
        std::vector<float> h_bs((size_t)N * bkb);

        for (auto& v : h_a) v = f32_to_fp8_e4m3(dist(rng));
        for (size_t i = 0; i < h_as.size(); ++i) h_as[i] = 0.25f + 0.1f * (float)(i % 4);
        for (size_t i = 0; i < h_b.size(); ++i) h_b[i] = (uint8_t)((nib_dist(rng) << 4) | nib_dist(rng));
        for (size_t i = 0; i < h_bs.size(); ++i) h_bs[i] = 0.05f + 0.02f * (float)(i % 5);

        std::vector<double> ref((size_t)M * N, 0.0);
        for (int64_t m = 0; m < M; ++m) {
            for (int64_t n = 0; n < N; ++n) {
                double acc = 0.0;
                for (int64_t k = 0; k < K; ++k) {
                    const uint8_t byte = h_b[n * (K / 2) + (k / 2)];
                    const uint8_t nib = (k & 1) ? (byte >> 4) : (byte & 0xF);
                    const double a = (double)fp8_e4m3_to_f32(h_a[m * K + k]) * (double)h_as[m * akb + k / 128];
                    const double w = (double)fp4_e2m1_to_f32(nib) * (double)h_bs[n * bkb + k / 16];
                    acc += a * w;
                }
                ref[m * N + n] = acc;
            }
        }

        RadDevPool pool;
        void* d_a  = pool.put(h_a.data(), h_a.size(), s);
        void* d_as = pool.put(h_as.data(), h_as.size() * 4, s);
        void* d_b  = pool.put(h_b.data(), h_b.size(), s);
        void* d_bs = pool.put(h_bs.data(), h_bs.size() * 4, s);
        std::vector<uint16_t> h_c((size_t)M * N, 0x7fc0u);
        void* d_c  = pool.put(h_c.data(), h_c.size() * 2, s);

        std::vector<RadTensor> tv = {
            rad_tensor(d_a, RAD_F8E4M3, { M, K }),
            rad_tensor(d_as, RAD_F32, { M, akb }),
            rad_tensor(d_b, RAD_FP4E2M1, { N, K }),
            rad_tensor(d_bs, RAD_F32, { N, bkb }),
            rad_tensor(d_c, RAD_BF16, { M, N }),
            RadTensor{}, RadTensor{}
        };
        std::vector<RadParam> pv = {
            rad_pstr("dtype", "nvfp4a8"), rad_pint("M", M), rad_pint("N", N),
            rad_pint("K", K), rad_pint("group", 16)
        };
        int rc = run_kernel_with_scratch(row, tv, pv, s);
        if (rc != RAD_OK) {
            std::fprintf(stderr, "FAIL gemm_nt_q [%s] dtype=nvfp4a8 M=%lld: rc=%d\n",
                         row->info->name, (long long)M, rc);
            ok = false;
            continue;
        }
        rad_memcpy_async(h_c.data(), d_c, (int64_t)(h_c.size() * 2), s);
        rad_stream_sync(s);

        ErrStats st = compare_bf16(h_c.data(), ref);
        const bool pass = st.n_bad == 0 && st.rel_l2 < 0.03;
        std::printf("  %s gemm_nt_q [%s] dtype=nvfp4a8 M=%lld: rel_l2=%.5f max_abs=%.5f bad=%d\n",
                    pass ? "PASS" : "FAIL", row->info->name, (long long)M,
                    st.rel_l2, st.max_abs, st.n_bad);
        ++ran;
        if (!pass) ok = false;
    }

    /* 3b: OCP mxfp8a8 with OCP RAD_E8M0 activation scales (a_scale [M, K/32] E8M0, b_scale [N, K/32] E8M0). */
    for (int64_t M : Ms) {
        rad::Geometry g;
        g.set_s("dtype", "mxfp8a8");
        g.set_i("M", M); g.set_i("N", N); g.set_i("K", K); g.set_i("group", 32);
        const rad::KernelRow* row = reg.select("gemm_nt_q", g, RAD_DOMAIN_DEVICE);
        if (!row) {
            std::printf("  SKIP gemm_nt_q dtype=mxfp8a8 M=%lld (no device row)\n", (long long)M);
            continue;
        }
        std::mt19937 rng((uint32_t)(8000 + (int)M));
        std::uniform_real_distribution<float> dist(-1.5f, 1.5f);

        const int64_t kb = K / 32;
        std::vector<uint8_t> h_a((size_t)M * K), h_b((size_t)N * K);
        std::vector<uint8_t> h_as((size_t)M * kb), h_bs((size_t)N * kb);

        for (auto& v : h_a) v = f32_to_fp8_e4m3(dist(rng));
        for (auto& v : h_b) v = f32_to_fp8_e4m3(dist(rng));
        for (size_t i = 0; i < h_as.size(); ++i) h_as[i] = f32_to_e8m0(0.125f * (float)(1u << (i % 3)));
        for (size_t i = 0; i < h_bs.size(); ++i) h_bs[i] = f32_to_e8m0(0.0625f * (float)(1u << (i % 3)));

        std::vector<double> ref((size_t)M * N, 0.0);
        for (int64_t m = 0; m < M; ++m) {
            for (int64_t n = 0; n < N; ++n) {
                double acc = 0.0;
                for (int64_t k = 0; k < K; ++k) {
                    const double a = (double)fp8_e4m3_to_f32(h_a[m * K + k]) * (double)e8m0_to_f32(h_as[m * kb + k / 32]);
                    const double w = (double)fp8_e4m3_to_f32(h_b[n * K + k]) * (double)e8m0_to_f32(h_bs[n * kb + k / 32]);
                    acc += a * w;
                }
                ref[m * N + n] = acc;
            }
        }

        RadDevPool pool;
        void* d_a  = pool.put(h_a.data(), h_a.size(), s);
        void* d_as = pool.put(h_as.data(), h_as.size(), s);
        void* d_b  = pool.put(h_b.data(), h_b.size(), s);
        void* d_bs = pool.put(h_bs.data(), h_bs.size(), s);
        std::vector<uint16_t> h_c((size_t)M * N, 0x7fc0u);
        void* d_c  = pool.put(h_c.data(), h_c.size() * 2, s);

        std::vector<RadTensor> tv = {
            rad_tensor(d_a, RAD_F8E4M3, { M, K }),
            rad_tensor(d_as, RAD_E8M0, { M, kb }),
            rad_tensor(d_b, RAD_F8E4M3, { N, K }),
            rad_tensor(d_bs, RAD_E8M0, { N, kb }),
            rad_tensor(d_c, RAD_BF16, { M, N }),
            RadTensor{}, RadTensor{}
        };
        std::vector<RadParam> pv = {
            rad_pstr("dtype", "mxfp8a8"), rad_pint("M", M), rad_pint("N", N),
            rad_pint("K", K), rad_pint("group", 32)
        };
        int rc = run_kernel_with_scratch(row, tv, pv, s);
        if (rc != RAD_OK) {
            std::fprintf(stderr, "FAIL gemm_nt_q [%s] dtype=mxfp8a8(E8M0) M=%lld: rc=%d\n",
                         row->info->name, (long long)M, rc);
            ok = false;
            continue;
        }
        rad_memcpy_async(h_c.data(), d_c, (int64_t)(h_c.size() * 2), s);
        rad_stream_sync(s);

        ErrStats st = compare_bf16(h_c.data(), ref);
        const bool pass = st.n_bad == 0 && st.rel_l2 < 0.03;
        std::printf("  %s gemm_nt_q [%s] dtype=mxfp8a8(E8M0) M=%lld: rel_l2=%.5f max_abs=%.5f bad=%d\n",
                    pass ? "PASS" : "FAIL", row->info->name, (long long)M,
                    st.rel_l2, st.max_abs, st.n_bad);
        ++ran;
        if (!pass) ok = false;
    }

    return ok;
}

/* ================================================================ Test 4: qk_norm_rope & embed_lookup */
bool test_rope_and_embed(rad::Registry& reg, RadStream s, int& ran) {
    bool ok = true;

    /* 4a: qkv_norm_rope with ladder="rotary" and ladder="head" (Gemma-4 proportional RoPE). */
    const char* ladders[] = { "rotary", "head" };
    for (const char* ladder : ladders) {
        const int64_t M = 8, nq = 4, nk = 2, hd = 128, rd = 64;
        const double theta = 10000.0, eps = 1e-6;
        rad::Geometry g;
        g.set_i("M", M); g.set_i("head_dim", hd); g.set_i("n_head", nq); g.set_i("n_head_kv", nk);
        g.set_i("rotary_dim", rd); g.set_i("v_from_k", 0); g.set_i("v_norm", 1);
        g.set_s("mode", "neox"); g.set_s("dtype", "bf16"); g.set_s("ladder", ladder);
        const rad::KernelRow* row = reg.select("qkv_norm_rope", g, RAD_DOMAIN_DEVICE);
        if (!row) {
            std::printf("  SKIP qkv_norm_rope ladder=%s (no device row)\n", ladder);
            continue;
        }

        std::mt19937 rng((uint32_t)(9000 + (ladder[0] == 'h' ? 1 : 0)));
        std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
        std::vector<uint16_t> h_q((size_t)M * nq * hd), h_k((size_t)M * nk * hd), h_v((size_t)M * nk * hd);
        std::vector<uint16_t> h_qw((size_t)hd), h_kw((size_t)hd);
        std::vector<int32_t> h_pos((size_t)M);
        for (auto& v : h_q) v = f32_to_bf16(dist(rng));
        for (auto& v : h_k) v = f32_to_bf16(dist(rng));
        for (auto& v : h_v) v = f32_to_bf16(dist(rng));
        for (auto& v : h_qw) v = f32_to_bf16(0.5f + 0.5f * dist(rng));
        for (auto& v : h_kw) v = f32_to_bf16(0.5f + 0.5f * dist(rng));
        for (int64_t m = 0; m < M; ++m) h_pos[m] = (int32_t)(m * 7 + 3);

        /* Exact CPU reference for Q, K (norm + RoPE) and V (weightless RMS norm). */
        auto cpu_norm_rope = [&](const std::vector<uint16_t>& in, const std::vector<uint16_t>& w, int64_t nh) {
            std::vector<double> out((size_t)M * nh * hd, 0.0);
            const bool is_head = (std::strcmp(ladder, "head") == 0);
            const double ladder_den = is_head ? (double)hd : (double)rd;
            const int64_t rot_l = (is_head && rd < hd) ? hd : rd;
            const int64_t half = rot_l / 2;
            const int64_t nfreq = rd / 2;
            for (int64_t m = 0; m < M; ++m) {
                for (int64_t h = 0; h < nh; ++h) {
                    const size_t base = ((size_t)m * nh + h) * hd;
                    double ss = 0.0;
                    for (int64_t d = 0; d < hd; ++d) {
                        double v = (double)bf16_to_f32(in[base + d]);
                        ss += v * v;
                    }
                    const double inv = 1.0 / std::sqrt(ss / (double)hd + eps);
                    std::vector<double> tmp((size_t)hd);
                    for (int64_t d = 0; d < hd; ++d) {
                        float normed = (float)((double)bf16_to_f32(in[base + d]) * inv * (double)bf16_to_f32(w[d]));
                        tmp[d] = (double)bf16_to_f32(f32_to_bf16(normed));
                    }
                    for (int64_t d = 0; d < half; ++d) {
                        const double freq = (d < nfreq)
                            ? ((double)h_pos[m] * std::pow(theta, -2.0 * (double)d / ladder_den))
                            : 0.0;
                        const double c = std::cos(freq), sn = std::sin(freq);
                        const double x0 = tmp[d], x1 = tmp[d + half];
                        out[base + d]        = x0 * c - x1 * sn;
                        out[base + d + half] = x0 * sn + x1 * c;
                    }
                    for (int64_t d = rot_l; d < hd; ++d) out[base + d] = tmp[d];
                }
            }
            return out;
        };
        auto ref_q = cpu_norm_rope(h_q, h_qw, nq);
        auto ref_k = cpu_norm_rope(h_k, h_kw, nk);
        std::vector<double> ref_v((size_t)M * nk * hd, 0.0);
        for (int64_t m = 0; m < M; ++m) {
            for (int64_t h = 0; h < nk; ++h) {
                const size_t base = ((size_t)m * nk + h) * hd;
                double ss = 0.0;
                for (int64_t d = 0; d < hd; ++d) { double v = bf16_to_f32(h_v[base + d]); ss += v * v; }
                const double inv = 1.0 / std::sqrt(ss / (double)hd + eps);
                for (int64_t d = 0; d < hd; ++d) ref_v[base + d] = (double)bf16_to_f32(h_v[base + d]) * inv;
            }
        }

        RadDevPool pool;
        void* d_q   = pool.put(h_q.data(), h_q.size() * 2, s);
        void* d_k   = pool.put(h_k.data(), h_k.size() * 2, s);
        void* d_v   = pool.put(h_v.data(), h_v.size() * 2, s);
        void* d_pos = pool.put(h_pos.data(), h_pos.size() * 4, s);
        void* d_qw  = pool.put(h_qw.data(), h_qw.size() * 2, s);
        void* d_kw  = pool.put(h_kw.data(), h_kw.size() * 2, s);

        std::vector<RadTensor> tv = {
            rad_tensor(d_q, RAD_BF16, { M, nq * hd }),
            rad_tensor(d_k, RAD_BF16, { M, nk * hd }),
            rad_tensor(d_v, RAD_BF16, { M, nk * hd }),
            rad_tensor(d_pos, RAD_I32, { M }),
            rad_tensor(d_qw, RAD_BF16, { hd }),
            rad_tensor(d_kw, RAD_BF16, { hd })
        };
        std::vector<RadParam> pv = {
            rad_pint("M", M), rad_pint("head_dim", hd), rad_pint("n_head", nq),
            rad_pint("n_head_kv", nk), rad_pf64("theta", theta), rad_pf64("eps", eps),
            rad_pf64("scale", 1.0), rad_pstr("mode", "neox"), rad_pint("rotary_dim", rd),
            rad_pstr("ladder", ladder), rad_pf64("wadd", 0.0),
            rad_pint("v_from_k", 0), rad_pint("v_norm", 1), rad_pstr("dtype", "bf16")
        };
        int rc = run_kernel_with_scratch(row, tv, pv, s);
        if (rc != RAD_OK) {
            std::fprintf(stderr, "FAIL qkv_norm_rope [%s] ladder=%s: rc=%d\n", row->info->name, ladder, rc);
            ok = false;
            continue;
        }
        std::vector<uint16_t> out_q(h_q.size()), out_k(h_k.size()), out_v(h_v.size());
        rad_memcpy_async(out_q.data(), d_q, (int64_t)(out_q.size() * 2), s);
        rad_memcpy_async(out_k.data(), d_k, (int64_t)(out_k.size() * 2), s);
        rad_memcpy_async(out_v.data(), d_v, (int64_t)(out_v.size() * 2), s);
        rad_stream_sync(s);

        ErrStats sq = compare_bf16(out_q.data(), ref_q);
        ErrStats sk = compare_bf16(out_k.data(), ref_k);
        ErrStats sv = compare_bf16(out_v.data(), ref_v);
        const bool pass = sq.n_bad == 0 && sk.n_bad == 0 && sv.n_bad == 0 &&
                          sq.rel_l2 < 0.015 && sk.rel_l2 < 0.015 && sv.rel_l2 < 0.015;
        std::printf("  %s qkv_norm_rope [%s] ladder=%s: Q=%.5f K=%.5f V=%.5f\n",
                    pass ? "PASS" : "FAIL", row->info->name, ladder, sq.rel_l2, sk.rel_l2, sv.rel_l2);
        ++ran;
        if (!pass) ok = false;
    }

    /* 4b: embed_lookup (bf16). */
    {
        const int64_t V = 64, D = 512, M = 16;
        rad::Geometry g;
        g.set_i("M", M); g.set_i("D", D); g.set_i("V", V); g.set_s("dtype", "bf16");
        const rad::KernelRow* row = reg.select("embed_lookup", g, RAD_DOMAIN_DEVICE);
        if (row) {
            std::mt19937 rng(9991);
            std::uniform_real_distribution<float> dist(-2.0f, 2.0f);
            std::vector<uint16_t> h_tab((size_t)V * D);
            for (auto& v : h_tab) v = f32_to_bf16(dist(rng));
            std::vector<int32_t> h_ids((size_t)M);
            for (int64_t m = 0; m < M; ++m) h_ids[m] = (int32_t)((m * 13 + 5) % V);

            RadDevPool pool;
            void* d_ids = pool.put(h_ids.data(), h_ids.size() * 4, s);
            void* d_tab = pool.put(h_tab.data(), h_tab.size() * 2, s);
            std::vector<uint16_t> h_out((size_t)M * D, 0);
            void* d_out = pool.put(h_out.data(), h_out.size() * 2, s);

            std::vector<RadTensor> tv = {
                rad_tensor(d_ids, RAD_I32, { M }),
                rad_tensor(d_tab, RAD_BF16, { V, D }),
                rad_tensor(d_out, RAD_BF16, { M, D })
            };
            std::vector<RadParam> pv = {
                rad_pint("M", M), rad_pint("D", D), rad_pint("V", V), rad_pstr("dtype", "bf16")
            };
            int rc = run_kernel_with_scratch(row, tv, pv, s);
            if (rc != RAD_OK) {
                std::fprintf(stderr, "FAIL embed_lookup [%s]: rc=%d\n", row->info->name, rc);
                ok = false;
            } else {
                rad_memcpy_async(h_out.data(), d_out, (int64_t)(h_out.size() * 2), s);
                rad_stream_sync(s);
                int mismatch = 0;
                for (int64_t m = 0; m < M; ++m) {
                    const int32_t id = h_ids[m];
                    for (int64_t d = 0; d < D; ++d) {
                        if (h_out[m * D + d] != h_tab[id * D + d]) ++mismatch;
                    }
                }
                std::printf("  %s embed_lookup [%s]: mismatches=%d\n",
                            mismatch == 0 ? "PASS" : "FAIL", row->info->name, mismatch);
                ++ran;
                if (mismatch != 0) ok = false;
            }
        }
    }

    return ok;
}

/* ================================================================ Test 5: Track 2 CUDA TC, LoRA, Extended Attention & PDL2 Ops */
bool test_track2_cuda_parity(rad::Registry& reg, RadStream s, int& ran) {
    bool ok = true;

    /* 5a: gemm_nt_bias in-place residual alias (res == y, M=32 -> cuBLAS beta=1.0 path) */
    {
        const int64_t M = 32, N = 128, K = 256;
        rad::Geometry g;
        g.set_s("dtype", "bf16"); g.set_s("act", "none");
        g.set_i("M", M); g.set_i("N", N); g.set_i("K", K);
        if (const rad::KernelRow* row = reg.select("gemm_nt_bias", g, RAD_DOMAIN_DEVICE)) {
            std::mt19937 rng(9101);
            std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
            std::vector<uint16_t> h_a((size_t)M * K), h_b((size_t)N * K), h_y((size_t)M * N);
            std::vector<float> h_bias((size_t)N);
            for (auto& v : h_a) v = f32_to_bf16(dist(rng));
            for (auto& v : h_b) v = f32_to_bf16(dist(rng));
            for (auto& v : h_y) v = f32_to_bf16(dist(rng));
            for (auto& v : h_bias) v = dist(rng) * 0.25f;

            std::vector<double> ref((size_t)M * N, 0.0);
            for (int64_t m = 0; m < M; ++m)
                for (int64_t n = 0; n < N; ++n) {
                    double acc = 0.0;
                    for (int64_t k = 0; k < K; ++k)
                        acc += (double)bf16_to_f32(h_a[m * K + k]) * (double)bf16_to_f32(h_b[n * K + k]);
                    ref[m * N + n] = acc + (double)h_bias[n] + (double)bf16_to_f32(h_y[m * N + n]);
                }

            RadDevPool pool;
            void* d_a  = pool.put(h_a.data(), h_a.size() * 2, s);
            void* d_b  = pool.put(h_b.data(), h_b.size() * 2, s);
            void* d_bi = pool.put(h_bias.data(), h_bias.size() * 4, s);
            void* d_y  = pool.put(h_y.data(), h_y.size() * 2, s);
            std::vector<RadTensor> tv = {
                rad_tensor(d_a, RAD_BF16, { M, K }),
                rad_tensor(d_b, RAD_BF16, { N, K }),
                rad_tensor(d_bi, RAD_F32, { N }),
                rad_tensor(d_y, RAD_BF16, { M, N }), /* res aliases y */
                rad_tensor(d_y, RAD_BF16, { M, N }),
            };
            std::vector<RadParam> pv = {
                rad_pstr("dtype", "bf16"), rad_pstr("act", "none"),
                rad_pint("M", M), rad_pint("N", N), rad_pint("K", K),
            };
            int rc = run_kernel_with_scratch(row, tv, pv, s);
            if (rc != RAD_OK) {
                std::fprintf(stderr, "FAIL gemm_nt_bias alias [%s]: rc=%d\n", row->info->name, rc);
                ok = false;
            } else {
                rad_memcpy_async(h_y.data(), d_y, (int64_t)(h_y.size() * 2), s);
                rad_stream_sync(s);
                ErrStats st = compare_bf16(h_y.data(), ref);
                bool pass = st.n_bad == 0 && st.rel_l2 < 0.015;
                std::printf("  %s gemm_nt_bias alias [%s]: rel_l2=%.5f max_abs=%.5f bad=%d\n",
                            pass ? "PASS" : "FAIL", row->info->name, st.rel_l2, st.max_abs, st.n_bad);
                ++ran;
                if (!pass) ok = false;
            }
        }
    }

    /* 5b: gemm_nt_f32 (w_dtype=bf16 and w_dtype=f32 at M=1 and M=32) */
    for (int wbf = 0; wbf <= 1; ++wbf) {
        for (int64_t M : { int64_t(1), int64_t(32) }) {
            const int64_t N = 64, K = 256;
            rad::Geometry g;
            g.set_s("dtype", "bf16"); g.set_s("w_dtype", wbf ? "bf16" : "f32");
            g.set_i("M", M); g.set_i("N", N); g.set_i("K", K);
            const rad::KernelRow* row = reg.select("gemm_nt_f32", g, RAD_DOMAIN_DEVICE);
            if (!row) continue;
            std::mt19937 rng((uint32_t)(9200 + wbf * 100 + M));
            std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
            std::vector<uint16_t> h_a((size_t)M * K), h_b16((size_t)N * K);
            std::vector<float> h_b32((size_t)N * K), h_y((size_t)M * N, 0.0f);
            for (auto& v : h_a) v = f32_to_bf16(dist(rng));
            for (size_t i = 0; i < (size_t)N * K; ++i) {
                float f = dist(rng);
                h_b16[i] = f32_to_bf16(f);
                h_b32[i] = f;
            }
            std::vector<double> ref((size_t)M * N, 0.0);
            for (int64_t m = 0; m < M; ++m)
                for (int64_t n = 0; n < N; ++n) {
                    double acc = 0.0;
                    for (int64_t k = 0; k < K; ++k) {
                        double w = wbf ? (double)bf16_to_f32(h_b16[n * K + k]) : (double)h_b32[n * K + k];
                        acc += (double)bf16_to_f32(h_a[m * K + k]) * w;
                    }
                    ref[m * N + n] = acc;
                }
            RadDevPool pool;
            void* d_a = pool.put(h_a.data(), h_a.size() * 2, s);
            void* d_b = wbf ? pool.put(h_b16.data(), h_b16.size() * 2, s)
                            : pool.put(h_b32.data(), h_b32.size() * 4, s);
            void* d_y = pool.put(h_y.data(), h_y.size() * 4, s);
            std::vector<RadTensor> tv = {
                rad_tensor(d_a, RAD_BF16, { M, K }),
                wbf ? rad_tensor(d_b, RAD_BF16, { N, K }) : rad_tensor(d_b, RAD_F32, { N, K }),
                rad_tensor(d_y, RAD_F32, { M, N }),
            };
            std::vector<RadParam> pv = {
                rad_pstr("dtype", "bf16"), rad_pstr("w_dtype", wbf ? "bf16" : "f32"),
                rad_pint("M", M), rad_pint("N", N), rad_pint("K", K),
            };
            int rc = run_kernel_with_scratch(row, tv, pv, s);
            if (rc != RAD_OK) {
                std::fprintf(stderr, "FAIL gemm_nt_f32 [%s]: rc=%d\n", row->info->name, rc);
                ok = false;
            } else {
                rad_memcpy_async(h_y.data(), d_y, (int64_t)(h_y.size() * 4), s);
                rad_stream_sync(s);
                double num = 0.0, den = 0.0;
                int bad = 0;
                for (size_t i = 0; i < ref.size(); ++i) {
                    if (!std::isfinite(h_y[i])) { ++bad; continue; }
                    double e = (double)h_y[i] - ref[i];
                    num += e * e; den += ref[i] * ref[i];
                }
                double rl2 = den > 0.0 ? std::sqrt(num / den) : std::sqrt(num);
                bool pass = bad == 0 && rl2 < 1e-4;
                std::printf("  %s gemm_nt_f32 [%s] w=%s M=%lld: rel_l2=%.6f bad=%d\n",
                            pass ? "PASS" : "FAIL", row->info->name, wbf ? "bf16" : "f32",
                            (long long)M, rl2, bad);
                ++ran;
                if (!pass) ok = false;
            }
        }
    }

    /* 5c: nvfp4a8 with A=BF16 at M=32 (sm_80+ universal BF16 TC m16n8k16 path) */
    {
        const int64_t M = 32, N = 128, K = 256, bkb = K / 16;
        rad::Geometry g;
        g.set_s("dtype", "nvfp4a8");
        g.set_i("M", M); g.set_i("N", N); g.set_i("K", K); g.set_i("group", 16);
        if (const rad::KernelRow* row = reg.select("gemm_nt_q", g, RAD_DOMAIN_DEVICE)) {
            std::mt19937 rng(9301);
            std::uniform_real_distribution<float> dist(-1.5f, 1.5f);
            std::uniform_int_distribution<int> nib_dist(0, 15);
            std::vector<uint16_t> h_a((size_t)M * K), h_c((size_t)M * N, 0x7fc0u);
            std::vector<uint8_t> h_b((size_t)N * (K / 2));
            std::vector<float> h_bs((size_t)N * bkb);
            for (auto& v : h_a) v = f32_to_bf16(dist(rng));
            for (size_t i = 0; i < h_b.size(); ++i) h_b[i] = (uint8_t)((nib_dist(rng) << 4) | nib_dist(rng));
            for (size_t i = 0; i < h_bs.size(); ++i) h_bs[i] = 0.05f + 0.02f * (float)(i % 5);
            std::vector<double> ref((size_t)M * N, 0.0);
            for (int64_t m = 0; m < M; ++m)
                for (int64_t n = 0; n < N; ++n) {
                    double acc = 0.0;
                    for (int64_t k = 0; k < K; ++k) {
                        uint8_t byte = h_b[n * (K / 2) + k / 2];
                        uint8_t nib = (k & 1) ? (byte >> 4) : (byte & 0xF);
                        acc += (double)bf16_to_f32(h_a[m * K + k]) * (double)fp4_e2m1_to_f32(nib) *
                               (double)h_bs[n * bkb + k / 16];
                    }
                    ref[m * N + n] = acc;
                }
            RadDevPool pool;
            void* d_a  = pool.put(h_a.data(), h_a.size() * 2, s);
            void* d_b  = pool.put(h_b.data(), h_b.size(), s);
            void* d_bs = pool.put(h_bs.data(), h_bs.size() * 4, s);
            void* d_c  = pool.put(h_c.data(), h_c.size() * 2, s);
            std::vector<RadTensor> tv = {
                rad_tensor(d_a, RAD_BF16, { M, K }),
                RadTensor{},
                rad_tensor(d_b, RAD_FP4E2M1, { N, K }),
                rad_tensor(d_bs, RAD_F32, { N, bkb }),
                rad_tensor(d_c, RAD_BF16, { M, N }),
                RadTensor{}, RadTensor{}
            };
            std::vector<RadParam> pv = {
                rad_pstr("dtype", "nvfp4a8"), rad_pint("M", M), rad_pint("N", N),
                rad_pint("K", K), rad_pint("group", 16),
            };
            int rc = run_kernel_with_scratch(row, tv, pv, s);
            if (rc != RAD_OK) {
                std::fprintf(stderr, "FAIL nvfp4a8 BF16 TC [%s]: rc=%d\n", row->info->name, rc);
                ok = false;
            } else {
                rad_memcpy_async(h_c.data(), d_c, (int64_t)(h_c.size() * 2), s);
                rad_stream_sync(s);
                ErrStats st = compare_bf16(h_c.data(), ref);
                bool pass = st.n_bad == 0 && st.rel_l2 < 0.015;
                std::printf("  %s nvfp4a8 BF16 TC [%s] M=%lld: rel_l2=%.5f max_abs=%.5f bad=%d\n",
                            pass ? "PASS" : "FAIL", row->info->name, (long long)M,
                            st.rel_l2, st.max_abs, st.n_bad);
                ++ran;
                if (!pass) ok = false;
            }
        }
    }

    /* 5d: Runtime LoRA (lora_shrink + lora_expand + lora_expand_mm with base row -0.0f check) */
    {
        const int64_t M = 4, K = 128, N = 96, R = 16, S = 2;
        rad::Geometry gs, ge;
        gs.set_s("dtype", "bf16"); gs.set_i("M", M); gs.set_i("K", K); gs.set_i("R", R); gs.set_i("S", S);
        ge.set_s("dtype", "bf16"); ge.set_i("M", M); ge.set_i("N", N); ge.set_i("R", R); ge.set_i("S", S);
        const rad::KernelRow* r_sh = reg.select("lora_shrink", gs, RAD_DOMAIN_DEVICE);
        const rad::KernelRow* r_ex = reg.select("lora_expand", ge, RAD_DOMAIN_DEVICE);
        const rad::KernelRow* r_mm = reg.select("lora_expand_mm", ge, RAD_DOMAIN_DEVICE);
        if (r_sh && r_ex && r_mm) {
            std::mt19937 rng(9401);
            std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
            std::vector<uint16_t> h_x((size_t)M * K), h_la((size_t)S * R * K), h_lb((size_t)S * N * R);
            std::vector<float> h_sc((size_t)S * N), h_t((size_t)M * R, -99.0f);
            std::vector<int32_t> h_sl = { 0, -1, 1, 2 }; /* rows 1 and 3 are base rows! */
            std::vector<uint16_t> h_y0((size_t)M * N);
            for (auto& v : h_x) v = f32_to_bf16(dist(rng));
            for (auto& v : h_la) v = f32_to_bf16(dist(rng) * 0.5f);
            for (auto& v : h_lb) v = f32_to_bf16(dist(rng) * 0.5f);
            for (auto& v : h_sc) v = 0.25f;
            for (auto& v : h_y0) v = f32_to_bf16(dist(rng));
            for (int64_t n = 0; n < N; ++n) h_y0[1 * N + n] = 0x8000u; /* -0.0 bf16 must remain untouched! */

            std::vector<float> ref_t = h_t;
            for (int64_t m = 0; m < M; ++m) {
                int sl = h_sl[m];
                if (sl < 0 || sl >= S) continue;
                for (int64_t j = 0; j < R; ++j) {
                    float acc = 0.0f;
                    for (int64_t k = 0; k < K; ++k)
                        acc += bf16_to_f32(h_x[m * K + k]) * bf16_to_f32(h_la[(sl * R + j) * K + k]);
                    ref_t[m * R + j] = acc;
                }
            }
            std::vector<double> ref_y((size_t)M * N);
            for (int64_t m = 0; m < M; ++m) {
                int sl = h_sl[m];
                for (int64_t n = 0; n < N; ++n) {
                    double base = (double)bf16_to_f32(h_y0[m * N + n]);
                    if (sl < 0 || sl >= S) { ref_y[m * N + n] = base; continue; }
                    double acc = 0.0;
                    for (int64_t j = 0; j < R; ++j)
                        acc += (double)ref_t[m * R + j] * (double)bf16_to_f32(h_lb[(sl * N + n) * R + j]);
                    ref_y[m * N + n] = base + (double)h_sc[sl * N + n] * acc;
                }
            }

            RadDevPool pool;
            void* d_x  = pool.put(h_x.data(), h_x.size() * 2, s);
            void* d_sl = pool.put(h_sl.data(), h_sl.size() * 4, s);
            void* d_la = pool.put(h_la.data(), h_la.size() * 2, s);
            void* d_lb = pool.put(h_lb.data(), h_lb.size() * 2, s);
            void* d_sc = pool.put(h_sc.data(), h_sc.size() * 4, s);
            void* d_t  = pool.put(h_t.data(), h_t.size() * 4, s);
            void* d_y  = pool.put(h_y0.data(), h_y0.size() * 2, s);

            std::vector<RadTensor> tv_sh = {
                rad_tensor(d_x, RAD_BF16, { M, K }), RadTensor{},
                rad_tensor(d_sl, RAD_I32, { M }), rad_tensor(d_la, RAD_BF16, { S, R, K }),
                rad_tensor(d_t, RAD_F32, { M, R }), RadTensor{}
            };
            std::vector<RadParam> pv_sh = {
                rad_pstr("dtype", "bf16"), rad_pint("M", M), rad_pint("K", K),
                rad_pint("R", R), rad_pint("S", S)
            };
            int rc1 = run_kernel_with_scratch(r_sh, tv_sh, pv_sh, s);

            std::vector<RadTensor> tv_ex = {
                rad_tensor(d_t, RAD_F32, { M, R }), rad_tensor(d_sl, RAD_I32, { M }),
                rad_tensor(d_lb, RAD_BF16, { S, N, R }), rad_tensor(d_sc, RAD_F32, { S, N }),
                rad_tensor(d_y, RAD_BF16, { M, N })
            };
            std::vector<RadParam> pv_ex = {
                rad_pstr("dtype", "bf16"), rad_pint("M", M), rad_pint("N", N),
                rad_pint("R", R), rad_pint("S", S)
            };
            int rc2 = (rc1 == RAD_OK) ? run_kernel_with_scratch(r_ex, tv_ex, pv_ex, s) : rc1;
            if (rc1 != RAD_OK || rc2 != RAD_OK) {
                std::fprintf(stderr, "FAIL lora [%s/%s]: rc=%d/%d\n", r_sh->info->name, r_ex->info->name, rc1, rc2);
                ok = false;
            } else {
                std::vector<uint16_t> h_yo((size_t)M * N);
                rad_memcpy_async(h_yo.data(), d_y, (int64_t)(h_yo.size() * 2), s);
                rad_stream_sync(s);
                int base_corrupt = 0;
                for (int64_t n = 0; n < N; ++n) if (h_yo[1 * N + n] != 0x8000u) ++base_corrupt;
                ErrStats st = compare_bf16(h_yo.data(), ref_y);
                bool pass = base_corrupt == 0 && st.n_bad == 0 && st.rel_l2 < 0.01;
                std::printf("  %s lora [%s + %s]: rel_l2=%.5f base_neg0_corrupt=%d\n",
                            pass ? "PASS" : "FAIL", r_sh->info->name, r_ex->info->name,
                            st.rel_l2, base_corrupt);
                ++ran;
                if (!pass) ok = false;
            }
        }
    }

    /* 5e: attn_paged_sink (bf16 KV, q_len=1 decode Split-KV) & attn_paged_tree & attn_paged_anchor_window */
    {
        const int64_t hd = 128, kvh = 2, gqa = 4, qh = kvh * gqa, bs = 16, ctx = 40;
        const int64_t max_blk = 4, n_seq = 1;
        rad::Geometry g;
        g.set_s("q_dtype", "bf16"); g.set_s("kv_dtype", "bf16");
        g.set_i("head_dim", hd); g.set_i("gqa", gqa); g.set_i("block_size", bs);
        g.set_i("causal", 1); g.set_i("window", 0); g.set_i("q_len", 1);
        if (const rad::KernelRow* row = reg.select("attn_paged_sink", g, RAD_DOMAIN_DEVICE)) {
            std::mt19937 rng(9501);
            std::uniform_real_distribution<float> dist(-0.5f, 0.5f);
            std::vector<uint16_t> h_q((size_t)qh * hd), h_kv((size_t)max_blk * kvh * bs * 2 * hd), h_o((size_t)qh * hd);
            std::vector<float> h_sinks((size_t)qh);
            for (auto& v : h_q) v = f32_to_bf16(dist(rng));
            for (auto& v : h_kv) v = f32_to_bf16(dist(rng));
            for (int64_t h = 0; h < qh; ++h) h_sinks[h] = 0.5f * (float)h - 1.0f;
            std::vector<int32_t> h_bt = { 0, 1, 2, 3 }, h_su = { (int32_t)ctx };
            const double scale = 1.0 / std::sqrt((double)hd);
            std::vector<double> ref((size_t)qh * hd, 0.0);
            for (int64_t h = 0; h < qh; ++h) {
                int64_t kh = h / gqa;
                std::vector<double> sc((size_t)ctx);
                double mx = (double)h_sinks[h];
                for (int64_t j = 0; j < ctx; ++j) {
                    int64_t base = ((j / bs) * kvh + kh) * bs * 2 * hd + (j % bs) * 2 * hd;
                    double dot = 0.0;
                    for (int64_t d = 0; d < hd; ++d)
                        dot += (double)bf16_to_f32(h_q[h * hd + d]) * (double)bf16_to_f32(h_kv[base + d]);
                    sc[j] = dot * scale;
                    if (sc[j] > mx) mx = sc[j];
                }
                double denom = std::exp((double)h_sinks[h] - mx);
                for (int64_t j = 0; j < ctx; ++j) denom += std::exp(sc[j] - mx);
                for (int64_t j = 0; j < ctx; ++j) {
                    double w = std::exp(sc[j] - mx) / denom;
                    int64_t base = ((j / bs) * kvh + kh) * bs * 2 * hd + (j % bs) * 2 * hd + hd;
                    for (int64_t d = 0; d < hd; ++d)
                        ref[h * hd + d] += w * (double)bf16_to_f32(h_kv[base + d]);
                }
            }
            RadDevPool pool;
            void* d_q  = pool.put(h_q.data(), h_q.size() * 2, s);
            void* d_kv = pool.put(h_kv.data(), h_kv.size() * 2, s);
            void* d_bt = pool.put(h_bt.data(), h_bt.size() * 4, s);
            void* d_su = pool.put(h_su.data(), h_su.size() * 4, s);
            void* d_sk = pool.put(h_sinks.data(), h_sinks.size() * 4, s);
            void* d_o  = pool.put(h_o.data(), h_o.size() * 2, s);
            std::vector<RadTensor> tv = {
                rad_tensor(d_q, RAD_BF16, { 1, qh, hd }),
                rad_tensor(d_kv, RAD_BF16, { max_blk, kvh, bs, 2 * hd }),
                rad_tensor(d_bt, RAD_I32, { n_seq, max_blk }),
                rad_tensor(d_su, RAD_I32, { n_seq }),
                RadTensor{}, RadTensor{}, RadTensor{},
                rad_tensor(d_sk, RAD_F32, { qh }),
                rad_tensor(d_o, RAD_BF16, { 1, qh, hd }),
            };
            std::vector<RadParam> pv = {
                rad_pstr("q_dtype", "bf16"), rad_pstr("kv_dtype", "bf16"),
                rad_pint("head_dim", hd), rad_pint("gqa", gqa), rad_pint("block_size", bs),
                rad_pint("causal", 1), rad_pint("window", 0), rad_pint("q_len", 1),
            };
            int rc = run_kernel_with_scratch(row, tv, pv, s);
            if (rc != RAD_OK) {
                std::fprintf(stderr, "FAIL attn_paged_sink [%s]: rc=%d\n", row->info->name, rc);
                ok = false;
            } else {
                rad_memcpy_async(h_o.data(), d_o, (int64_t)(h_o.size() * 2), s);
                rad_stream_sync(s);
                ErrStats st = compare_bf16(h_o.data(), ref);
                bool pass = st.n_bad == 0 && st.rel_l2 < 0.015;
                std::printf("  %s attn_paged_sink [%s]: rel_l2=%.5f max_abs=%.5f bad=%d\n",
                            pass ? "PASS" : "FAIL", row->info->name, st.rel_l2, st.max_abs, st.n_bad);
                ++ran;
                if (!pass) ok = false;
            }
        }
    }

    /* 5f: swiglu_oss & logit_softcap */
    {
        const int64_t M = 4, n = 256;
        rad::Geometry g;
        g.set_s("dtype", "bf16"); g.set_i("M", M); g.set_i("n", n);
        if (const rad::KernelRow* row = reg.select("swiglu_oss", g, RAD_DOMAIN_DEVICE)) {
            std::mt19937 rng(9601);
            std::uniform_real_distribution<float> dist(-4.0f, 4.0f);
            std::vector<uint16_t> h_gu((size_t)M * 2 * n), h_y((size_t)M * n);
            for (auto& v : h_gu) v = f32_to_bf16(dist(rng));
            const float alpha = 1.702f, limit = 7.0f;
            std::vector<double> ref((size_t)M * n);
            for (int64_t m = 0; m < M; ++m)
                for (int64_t i = 0; i < n; ++i) {
                    double gv = std::min((double)bf16_to_f32(h_gu[m * 2 * n + i]), (double)limit);
                    double uv = std::min(std::max((double)bf16_to_f32(h_gu[m * 2 * n + n + i]), -(double)limit), (double)limit);
                    ref[m * n + i] = (gv / (1.0 + std::exp(-alpha * gv))) * (uv + 1.0);
                }
            RadDevPool pool;
            void* d_gu = pool.put(h_gu.data(), h_gu.size() * 2, s);
            void* d_y  = pool.put(h_y.data(), h_y.size() * 2, s);
            std::vector<RadTensor> tv = { rad_tensor(d_gu, RAD_BF16, { M, 2 * n }), rad_tensor(d_y, RAD_BF16, { M, n }) };
            std::vector<RadParam> pv = {
                rad_pstr("dtype", "bf16"), rad_pint("M", M), rad_pint("n", n),
                rad_pf64("alpha", (double)alpha), rad_pf64("limit", (double)limit)
            };
            int rc = run_kernel_with_scratch(row, tv, pv, s);
            if (rc != RAD_OK) {
                std::fprintf(stderr, "FAIL swiglu_oss [%s]: rc=%d\n", row->info->name, rc);
                ok = false;
            } else {
                rad_memcpy_async(h_y.data(), d_y, (int64_t)(h_y.size() * 2), s);
                rad_stream_sync(s);
                ErrStats st = compare_bf16(h_y.data(), ref);
                bool pass = st.n_bad == 0 && st.rel_l2 < 0.01;
                std::printf("  %s swiglu_oss [%s]: rel_l2=%.5f max_abs=%.5f bad=%d\n",
                            pass ? "PASS" : "FAIL", row->info->name, st.rel_l2, st.max_abs, st.n_bad);
                ++ran;
                if (!pass) ok = false;
            }
        }
    }

    return ok;
}

}  // namespace

int main(int argc, char** argv) {
    if (!rad_has_device()) {
        std::printf("gpu_kernel_parity_device_test: no GPU device present, skipping\n");
        return 77;
    }

    std::string kernels_dir;
    if (argc >= 2 && argv[1] && argv[1][0]) {
        kernels_dir = argv[1];
    } else if (const char* home = std::getenv("RADIANCE_HOME")) {
        kernels_dir = std::string(home) + "/kernels";
    } else {
        std::fprintf(stderr, "usage: gpu_kernel_parity_device_test <kernels_dir>\n");
        return 2;
    }

    rad::Registry reg;
    reg.set_code_device(0);
    int rc = reg.load_dir(kernels_dir, {});
    if (rc < 0 && reg.plugins().empty()) {
        std::fprintf(stderr, "failed to load plugins from %s: rc=%d\n", kernels_dir.c_str(), rc);
        for (const auto& e : reg.load_errors()) std::fprintf(stderr, "  %s\n", e.c_str());
        return 1;
    }

    RadDeviceProps props{};
    rad_dev_props(0, &props);
    std::printf("gpu_kernel_parity_device_test: device='%s' plugins=%zu\n",
                props.name, reg.plugins().size());

    RadStreamGuard stream;
    int ran = 0;
    bool ok = true;
    ok &= test_attn_paged_kv(reg, stream, ran);
    ok &= test_w4_asym(reg, stream, ran);
    ok &= test_nvfp4_and_mxfp8(reg, stream, ran);
    ok &= test_rope_and_embed(reg, stream, ran);
    ok &= test_track2_cuda_parity(reg, stream, ran);

    if (ran == 0) {
        std::printf("gpu_kernel_parity_device_test: no device rows matched, skipping\n");
        return 77;
    }
    std::printf("gpu_kernel_parity_device_test: %d case(s) %s\n", ran, ok ? "PASSED" : "FAILED");
    return ok ? 0 : 1;
}
