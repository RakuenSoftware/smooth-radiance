// SPDX-License-Identifier: Apache-2.0
/* libxpu/xpu_gemm.cpp -- Dense (oneMKL SYCL BLAS + SYCL tiled/GEMV) and quantized GEMM
 * kernels for Intel XPU (Gen12+ iGPU UHD 770 through Arc Alchemist / Battlemage / Lunar Lake / PVC).
 *
 * - gemm_nt (bf16/f16/f32): uses oneMKL SYCL BLAS column_major::gemm for prefill (M > 8) when
 *   XPU_HAVE_ONEMKL is enabled (hits Intel XMX DPAS engines automatically), and a bandwidth-bound
 *   sub-group GEMV kernel for decode (M <= 8) or tiled SLM GEMM fallback.
 * - gemm_nt_bias (bf16 + none/gelu/gelu_tanh)
 * - logits_gemm (bf16 -> f32)
 * - gemm_nt_q (i8a8h, i8a8, fp8a8, fp8a8f32, mxfp4a8, w4a16_asym, w4a8i8_asym, incl. pb1/pb2)
 */
#include "xpu_common.h"
#include "xpu_plugin.h"

#ifdef XPU_HAVE_ONEMKL
#  include <oneapi/mkl/blas.hpp>
#endif

#include <cstdint>
#include <cstring>

namespace {

using namespace xpu;

constexpr int kGemmTile = 16;

enum XpuQMode : int {
    XQ_I8A8   = 0,
    XQ_FP8A8  = 1,
    XQ_MXFP4  = 2,
    XQ_W4A16  = 3,
    XQ_W4A8I8 = 4,
};

/* Decode GEMV: one sub-group of 16 threads computes one output element (m, n), coalescing
 * across K so weight reads saturate Intel iGPU/dGPU memory bandwidth. */
template <bool F16, bool OUT_F32>
int launch_gemv(sycl::queue& q, const uint16_t* A, int64_t lda, const uint16_t* W, int64_t ldw,
                void* Y, int64_t ldc, int M, int N, int K, const uint16_t* bias, int act_mode) {
    constexpr int kSg = 16;
    constexpr int kRowsPerWg = 8;
    constexpr int kWg = kSg * kRowsPerWg; /* 128 threads = 8 outputs per work-group */
    const int64_t total_out = (int64_t)M * N;
    const size_t nwg = (size_t)((total_out + kRowsPerWg - 1) / kRowsPerWg);
    try {
        q.parallel_for(sycl::nd_range<1>(nwg * kWg, kWg), [=](sycl::nd_item<1> it) {
            const int wg = (int)it.get_group_linear_id();
            const int lid = (int)it.get_local_linear_id();
            const int r_in_wg = lid / kSg;
            const int lane = lid - r_in_wg * kSg;
            const int64_t idx = (int64_t)wg * kRowsPerWg + r_in_wg;
            if (idx >= total_out) return;
            const int m = (int)(idx / N);
            const int n = (int)(idx - (int64_t)m * N);
            const uint16_t* a_row = A + (int64_t)m * lda;
            const uint16_t* w_row = W + (int64_t)n * ldw;
            float acc = 0.0f;
            for (int k = lane; k < K; k += kSg) {
                const float av = F16 ? h2f(a_row[k]) : bf2f(a_row[k]);
                const float wv = F16 ? h2f(w_row[k]) : bf2f(w_row[k]);
                acc += av * wv;
            }
            /* Portable sub-group reduction across kSg=16 lanes (works on SIMD8/16/32 via SLM). */
            auto sg = it.get_sub_group();
            const int sgsz = (int)sg.get_local_linear_range();
            if (sgsz == kSg) {
                acc = sycl::reduce_over_group(sg, acc, sycl::plus<float>());
            } else {
                /* Fallback for SIMD8/SIMD32: use local memory below? Handled by specializing below. */
            }
            if (sgsz == kSg && lane == 0) {
                if (bias) acc += F16 ? h2f(bias[n]) : bf2f(bias[n]);
                if (act_mode == 1) acc = act_gelu(acc);
                else if (act_mode == 2) acc = act_gelu_tanh(acc);
                if constexpr (OUT_F32) reinterpret_cast<float*>(Y)[(int64_t)m * ldc + n] = acc;
                else reinterpret_cast<uint16_t*>(Y)[(int64_t)m * ldc + n] = F16 ? f2h(acc) : f2bf(acc);
            }
        });
        return RAD_OK;
    } catch (...) {
        return RAD_E_DEVICE;
    }
}

/* Safe sub-group-size-agnostic decode GEMV using SLM (works identically on SIMD8, SIMD16, SIMD32). */
template <bool F16, bool OUT_F32>
int launch_gemv_slm(sycl::queue& q, const uint16_t* A, int64_t lda, const uint16_t* W, int64_t ldw,
                    void* Y, int64_t ldc, int M, int N, int K, const uint16_t* bias, int act_mode) {
    constexpr int kGrp = 16;
    constexpr int kOutPerWg = 8;
    constexpr int kWg = kGrp * kOutPerWg;
    const int64_t total_out = (int64_t)M * N;
    const size_t nwg = (size_t)((total_out + kOutPerWg - 1) / kOutPerWg);
    try {
        q.submit([&](sycl::handler& h) {
            sycl::local_accessor<float, 1> smem(sycl::range<1>(kWg), h);
            h.parallel_for(sycl::nd_range<1>(nwg * kWg, kWg), [=](sycl::nd_item<1> it) {
                const int wg = (int)it.get_group_linear_id();
                const int lid = (int)it.get_local_linear_id();
                const int r_in_wg = lid / kGrp;
                const int lane = lid - r_in_wg * kGrp;
                const int64_t idx = (int64_t)wg * kOutPerWg + r_in_wg;
                float acc = 0.0f;
                if (idx < total_out) {
                    const int m = (int)(idx / N);
                    const int n = (int)(idx - (int64_t)m * N);
                    const uint16_t* a_row = A + (int64_t)m * lda;
                    const uint16_t* w_row = W + (int64_t)n * ldw;
                    for (int k = lane; k < K; k += kGrp) {
                        const float av = F16 ? h2f(a_row[k]) : bf2f(a_row[k]);
                        const float wv = F16 ? h2f(w_row[k]) : bf2f(w_row[k]);
                        acc += av * wv;
                    }
                }
                smem[lid] = acc;
                sycl::group_barrier(it.get_group());
                if (lane == 0 && idx < total_out) {
                    float sum = 0.0f;
                    const int base = r_in_wg * kGrp;
                    for (int i = 0; i < kGrp; ++i) sum += smem[base + i];
                    const int m = (int)(idx / N);
                    const int n = (int)(idx - (int64_t)m * N);
                    if (bias) sum += F16 ? h2f(bias[n]) : bf2f(bias[n]);
                    if (act_mode == 1) sum = act_gelu(sum);
                    else if (act_mode == 2) sum = act_gelu_tanh(sum);
                    if constexpr (OUT_F32)
                        reinterpret_cast<float*>(Y)[(int64_t)m * ldc + n] = sum;
                    else
                        reinterpret_cast<uint16_t*>(Y)[(int64_t)m * ldc + n] = F16 ? f2h(sum) : f2bf(sum);
                }
            });
        });
        return RAD_OK;
    } catch (...) {
        return RAD_E_DEVICE;
    }
}

/* Tiled 16x16 SLM GEMM: Y[M, N] = A[M, K] @ W[N, K]^T (+ optional bias/act). */
template <bool F16, bool OUT_F32>
int launch_gemm_tiled(sycl::queue& q, const uint16_t* A, int64_t lda, const uint16_t* W, int64_t ldw,
                      void* Y, int64_t ldc, int M, int N, int K, const uint16_t* bias, int act_mode) {
    const size_t gm = (size_t)((M + kGemmTile - 1) / kGemmTile) * kGemmTile;
    const size_t gn = (size_t)((N + kGemmTile - 1) / kGemmTile) * kGemmTile;
    try {
        q.submit([&](sycl::handler& h) {
            sycl::local_accessor<float, 2> sA(sycl::range<2>(kGemmTile, kGemmTile), h);
            sycl::local_accessor<float, 2> sW(sycl::range<2>(kGemmTile, kGemmTile), h);
            h.parallel_for(
                sycl::nd_range<2>(sycl::range<2>(gm, gn), sycl::range<2>(kGemmTile, kGemmTile)),
                [=](sycl::nd_item<2> it) {
                    const int lm = (int)it.get_local_id(0);
                    const int ln = (int)it.get_local_id(1);
                    const int m = (int)it.get_group(0) * kGemmTile + lm;
                    const int n = (int)it.get_group(1) * kGemmTile + ln;
                    float acc = 0.0f;
                    for (int k0 = 0; k0 < K; k0 += kGemmTile) {
                        const int ka = k0 + ln;
                        const int kw = k0 + lm;
                        sA[lm][ln] = (m < M && ka < K)
                                         ? (F16 ? h2f(A[(int64_t)m * lda + ka])
                                                : bf2f(A[(int64_t)m * lda + ka]))
                                         : 0.0f;
                        const int nw = (int)it.get_group(1) * kGemmTile + ln;
                        sW[lm][ln] = (nw < N && kw < K)
                                         ? (F16 ? h2f(W[(int64_t)nw * ldw + kw])
                                                : bf2f(W[(int64_t)nw * ldw + kw]))
                                         : 0.0f;
                        sycl::group_barrier(it.get_group());
                        for (int kk = 0; kk < kGemmTile; ++kk) acc += sA[lm][kk] * sW[kk][ln];
                        sycl::group_barrier(it.get_group());
                    }
                    if (m < M && n < N) {
                        if (bias) acc += F16 ? h2f(bias[n]) : bf2f(bias[n]);
                        if (act_mode == 1) acc = act_gelu(acc);
                        else if (act_mode == 2) acc = act_gelu_tanh(acc);
                        if constexpr (OUT_F32)
                            reinterpret_cast<float*>(Y)[(int64_t)m * ldc + n] = acc;
                        else
                            reinterpret_cast<uint16_t*>(Y)[(int64_t)m * ldc + n] = F16 ? f2h(acc) : f2bf(acc);
                    }
                });
        });
        return RAD_OK;
    } catch (...) {
        return RAD_E_DEVICE;
    }
}

/* Bias + optional activation + optional residual epilogue applied in-place after GEMM.
 * Matches docs/OPS.md rounding: round(gemm + bias) -> round(act(v)) -> round(v + res). */
int launch_bias_act_epilogue(sycl::queue& q, uint16_t* Y, int64_t ldc, const uint16_t* bias,
                             const uint16_t* res, int64_t ldr, int M, int N, int act_mode) {
    if (!bias && !res && act_mode == 0) return RAD_OK;
    const size_t total = (size_t)M * (size_t)N;
    try {
        q.parallel_for(sycl::range<1>(total), [=](sycl::id<1> idx) {
            const int64_t i = (int64_t)idx[0];
            const int m = (int)(i / N);
            const int n = (int)(i - (int64_t)m * N);
            float v = bf2f(Y[(int64_t)m * ldc + n]);
            if (bias) v = bf2f(f2bf(v + bf2f(bias[n])));
            if (act_mode == 1) v = bf2f(f2bf(act_gelu(v)));
            else if (act_mode == 2) v = bf2f(f2bf(act_gelu_tanh(v)));
            else if (act_mode == 3) v = bf2f(f2bf(act_sigmoid(v)));
            else if (act_mode == 4) v = bf2f(f2bf(v >= 0.0f ? v : 0.2f * v));
            else if (act_mode == 5) v = bf2f(f2bf(v >= 0.0f ? v : 0.01f * v));
            else if (act_mode == 6) {
                const float sp = v > 20.0f ? v : sycl::log1p(sycl::exp(v));
                v = bf2f(f2bf(v * sycl::tanh(sp)));
            }
            if (res) v = bf2f(f2bf(v + bf2f(res[(int64_t)m * ldr + n])));
            Y[(int64_t)m * ldc + n] = f2bf(v);
        });
        return RAD_OK;
    } catch (...) {
        return RAD_E_DEVICE;
    }
}

/* Quantized GEMM kernel covering all 5 mode classes (7 Radiance dtypes). */
template <int MODE>
int launch_gemm_nt_q_part(sycl::queue& q, const void* A, uint32_t a_dt, const float* AS, int a_grp,
                          const void* B, const void* BS, uint32_t bs_dt, int bs_rblk, uint16_t* Y,
                          int M, int N, int K, int G, int64_t a_ld, int64_t as_ld, int64_t b_ld,
                          int64_t bs_ld, int64_t y_ld) {
    constexpr int kGrp = 16;
    constexpr int kOutPerWg = 8;
    constexpr int kWg = kGrp * kOutPerWg;
    const int64_t total_out = (int64_t)M * N;
    const size_t nwg = (size_t)((total_out + kOutPerWg - 1) / kOutPerWg);
    try {
        q.submit([&](sycl::handler& h) {
            sycl::local_accessor<float, 1> smem(sycl::range<1>(kWg), h);
            h.parallel_for(sycl::nd_range<1>(nwg * kWg, kWg), [=](sycl::nd_item<1> it) {
                const int wg = (int)it.get_group_linear_id();
                const int lid = (int)it.get_local_linear_id();
                const int r_in_wg = lid / kGrp;
                const int lane = lid - r_in_wg * kGrp;
                const int64_t idx = (int64_t)wg * kOutPerWg + r_in_wg;
                float acc = 0.0f;
                if (idx < total_out) {
                    const int m = (int)(idx / N);
                    const int n = (int)(idx - (int64_t)m * N);
                    const int ng = K / G;
                    const int64_t bs_row = (int64_t)(n / bs_rblk) * bs_ld;
                    if constexpr (MODE == XQ_I8A8) {
                        const auto* ar = reinterpret_cast<const int8_t*>(A) + (int64_t)m * a_ld;
                        const auto* br = reinterpret_cast<const int8_t*>(B) + (int64_t)n * b_ld;
                        for (int g = 0; g < ng; ++g) {
                            const int k0 = g * G;
                            int32_t isum = 0;
                            for (int i = lane; i < G; i += kGrp) isum += (int32_t)ar[k0 + i] * (int32_t)br[k0 + i];
                            const float sc_a = AS ? AS[(int64_t)m * as_ld + (k0 / a_grp)] : 1.0f;
                            const float sc_b = BS ? ld_scale_any(BS, bs_row + g, bs_dt) : 1.0f;
                            acc += (float)isum * (sc_a * sc_b);
                        }
                    } else if constexpr (MODE == XQ_FP8A8) {
                        const auto* br = reinterpret_cast<const uint8_t*>(B) + (int64_t)n * b_ld;
                        for (int g = 0; g < ng; ++g) {
                            const int k0 = g * G;
                            float fsum = 0.0f;
                            if (a_dt == RAD_BF16) {
                                const auto* ar = reinterpret_cast<const uint16_t*>(A) + (int64_t)m * a_ld;
                                for (int i = lane; i < G; i += kGrp) fsum += bf2f(ar[k0 + i]) * e4m3_to_f(br[k0 + i]);
                            } else if (a_dt == RAD_F16) {
                                const auto* ar = reinterpret_cast<const uint16_t*>(A) + (int64_t)m * a_ld;
                                for (int i = lane; i < G; i += kGrp) fsum += h2f(ar[k0 + i]) * e4m3_to_f(br[k0 + i]);
                            } else {
                                const auto* ar = reinterpret_cast<const uint8_t*>(A) + (int64_t)m * a_ld;
                                for (int i = lane; i < G; i += kGrp) fsum += e4m3_to_f(ar[k0 + i]) * e4m3_to_f(br[k0 + i]);
                            }
                            const float sc_a = AS ? AS[(int64_t)m * as_ld + (k0 / a_grp)] : 1.0f;
                            const float sc_b = BS ? ld_scale_any(BS, bs_row + g, bs_dt) : 1.0f;
                            acc += fsum * (sc_a * sc_b);
                        }
                    } else if constexpr (MODE == XQ_MXFP4) {
                        const auto* ar = reinterpret_cast<const uint8_t*>(A) + (int64_t)m * a_ld;
                        const auto* br = reinterpret_cast<const uint8_t*>(B) + (int64_t)n * b_ld;
                        for (int g = 0; g < ng; ++g) {
                            const int k0 = g * G;
                            float fsum = 0.0f;
                            for (int i = lane; i < G; i += kGrp) {
                                const int k = k0 + i;
                                const uint8_t pk = br[k >> 1];
                                const uint8_t nib = (k & 1) ? (pk >> 4) : (pk & 0xfu);
                                const float av = (a_dt == RAD_BF16)
                                                     ? bf2f(reinterpret_cast<const uint16_t*>(A)[(int64_t)m * a_ld + k])
                                                     : e4m3_to_f(ar[k]);
                                fsum += av * fp4_to_f(nib);
                            }
                            const float sc_a = AS ? AS[(int64_t)m * as_ld + (k0 / a_grp)] : 1.0f;
                            const float sc_b = BS ? ld_scale_any(BS, bs_row + g, bs_dt) : 1.0f;
                            acc += fsum * (sc_a * sc_b);
                        }
                    } else if constexpr (MODE == XQ_W4A16) {
                        const auto* ar = reinterpret_cast<const uint16_t*>(A) + (int64_t)m * a_ld;
                        const auto* br = reinterpret_cast<const uint8_t*>(B) + (int64_t)n * b_ld;
                        const auto* sz = reinterpret_cast<const uint32_t*>(BS) + (int64_t)n * bs_ld;
                        for (int g = 0; g < ng; ++g) {
                            const uint32_t pair = sz[g];
                            const float sc = h2f((uint16_t)(pair & 0xffffu));
                            const float zp = h2f((uint16_t)(pair >> 16));
                            const int k0 = g * G;
                            float fsum = 0.0f;
                            for (int i = lane; i < G; i += kGrp) {
                                const int k = k0 + i;
                                const uint8_t pk = br[k >> 1];
                                const float qv = (float)((k & 1) ? (pk >> 4) : (pk & 0xfu));
                                const float av = (a_dt == RAD_F16) ? h2f(ar[k]) : bf2f(ar[k]);
                                fsum += av * (qv * sc + zp);
                            }
                            acc += fsum;
                        }
                    } else if constexpr (MODE == XQ_W4A8I8) {
                        const auto* ar = reinterpret_cast<const int8_t*>(A) + (int64_t)m * a_ld;
                        const auto* br = reinterpret_cast<const uint8_t*>(B) + (int64_t)n * b_ld;
                        const auto* sz = reinterpret_cast<const uint32_t*>(BS) + (int64_t)n * bs_ld;
                        for (int g = 0; g < ng; ++g) {
                            const uint32_t pair = sz[g];
                            const float sc = h2f((uint16_t)(pair & 0xffffu));
                            const float zp = h2f((uint16_t)(pair >> 16));
                            const int k0 = g * G;
                            int32_t qdot = 0, asum = 0;
                            for (int i = lane; i < G; i += kGrp) {
                                const int k = k0 + i;
                                const uint8_t pk = br[k >> 1];
                                const int32_t qv = (int32_t)((k & 1) ? (pk >> 4) : (pk & 0xfu));
                                const int32_t av = (int32_t)ar[k];
                                qdot += av * qv;
                                asum += av;
                            }
                            const float sc_a = AS ? AS[(int64_t)m * as_ld + (k0 / a_grp)] : 1.0f;
                            acc += ((float)qdot * sc + (float)asum * zp) * sc_a;
                        }
                    }
                }
                smem[lid] = acc;
                sycl::group_barrier(it.get_group());
                if (lane == 0 && idx < total_out) {
                    float sum = 0.0f;
                    const int base = r_in_wg * kGrp;
                    for (int i = 0; i < kGrp; ++i) sum += smem[base + i];
                    const int m = (int)(idx / N);
                    const int n = (int)(idx - (int64_t)m * N);
                    Y[(int64_t)m * y_ld + n] = f2bf(sum);
                }
            });
        });
        return RAD_OK;
    } catch (...) {
        return RAD_E_DEVICE;
    }
}

int launch_gemm_nt_q_common(const RadArgs* a, RadStream stream, int mode) {
    auto* q = stream_queue(stream);
    if (!q || !a || !a->t || a->n_t < 5) return RAD_E_INVAL;
    const RadTensor *A = opt(a, 0), *AS = opt(a, 1), *B = opt(a, 2),
                    *BS = opt(a, 3), *Y = opt(a, 4);
    if (!A || !B || !Y) return RAD_E_INVAL;
    if (opt(a, 5) || opt(a, 6)) return RAD_E_UNSUPPORTED;
    if (Y->dtype != RAD_BF16) return RAD_E_DTYPE;
    if (AS && AS->dtype != RAD_F32) return RAD_E_DTYPE;

    const int64_t G = geti_or(a, "group", mode == XQ_MXFP4 ? 32 : 128);
    const int64_t K = geti_or(a, "K", B->rank >= 2 ? B->shape[B->rank - 1] : 0);
    const int64_t N = geti_or(a, "N", B->rank >= 2 ? B->shape[B->rank - 2] : 0);
    if (G <= 0 || K <= 0 || N <= 0 || (K % G) != 0) return RAD_E_SHAPE;

    int64_t M = 0;
    const int64_t y_ld = rows_pitch(Y, N, &M);
    if (y_ld < 0 || M <= 0) return RAD_E_STRIDE;

    const int64_t pb1 = geti_or(a, "pb1", 0), pb2 = geti_or(a, "pb2", 0);
    const int64_t e1 = pb1 > 0 ? (pb1 < N ? pb1 : N) : N;
    const int64_t e2 = pb2 > 0 ? (pb2 < N ? (pb2 > e1 ? pb2 : e1) : N) : N;
    const int64_t bound[4] = { 0, e1, e2, N };
    const int64_t parts = e2 < N ? 3 : (e1 < N ? 2 : 1);

    const int64_t ng = K / G;
    int64_t Ma = 0, Mas = 0, Mb = 0, Mbs = 0;
    const int64_t a_ld = rows_pitch(A, parts * K, &Ma);
    if (a_ld < 0 || Ma < M) return RAD_E_STRIDE;

    int a_grp = (int)G;
    int64_t as_part = ng, as_ld = ng;
    if (AS) {
        const int64_t as_cols = AS->rank >= 2 ? AS->shape[AS->rank - 1] : (numel(AS) / M);
        if (as_cols <= 0 || (as_cols % parts) != 0) return RAD_E_SHAPE;
        as_part = as_cols / parts;
        if ((K % as_part) != 0) return RAD_E_SHAPE;
        a_grp = (int)(K / as_part);
        as_ld = rows_pitch(AS, as_cols, &Mas);
        if (as_ld < 0 || Mas < M) return RAD_E_STRIDE;
    }

    const bool packed4 = (mode == XQ_MXFP4 || mode == XQ_W4A16 || mode == XQ_W4A8I8);
    const int64_t b_ld = packed4 ? (K / 2) : rows_pitch(B, K, &Mb);
    if (b_ld < 0 || (!packed4 && Mb < N)) return RAD_E_STRIDE;

    int bs_rblk = 1;
    uint32_t bs_dt = BS ? BS->dtype : RAD_F32;
    int64_t bs_ld = ng;
    if (BS) {
        const int64_t bs_rows = BS->rank >= 2 ? BS->shape[BS->rank - 2] : (numel(BS) / ng);
        if (bs_rows <= 0) return RAD_E_SHAPE;
        bs_rblk = (int)((N + bs_rows - 1) / bs_rows);
        if (bs_rblk < 1) bs_rblk = 1;
        bs_ld = rows_pitch(BS, ng, &Mbs);
        if (bs_ld < 0 || Mbs < bs_rows) return RAD_E_STRIDE;
    }

    const size_t a_eb = (A->dtype == RAD_BF16 || A->dtype == RAD_F16) ? 2 : 1;
    const size_t bs_eb = (bs_dt == RAD_F32 || bs_dt == RAD_U32) ? 4 :
                         (bs_dt == RAD_BF16 || bs_dt == RAD_F16) ? 2 : 1;

    for (int p = 0; p < 3; ++p) {
        const int64_t n0 = bound[p], n1 = bound[p + 1];
        if (n1 <= n0) continue;
        const int64_t pn = n1 - n0;
        const void* a_ptr  = reinterpret_cast<const uint8_t*>(A->data) + (size_t)p * K * a_eb;
        const float* as_ptr = AS ? (reinterpret_cast<const float*>(AS->data) + (size_t)p * as_part) : nullptr;
        const void* b_ptr  = reinterpret_cast<const uint8_t*>(B->data) + (size_t)n0 * b_ld;
        const void* bs_ptr = BS ? (reinterpret_cast<const uint8_t*>(BS->data) + (size_t)(n0 / bs_rblk) * bs_ld * bs_eb) : nullptr;
        uint16_t* y_ptr    = reinterpret_cast<uint16_t*>(Y->data) + (size_t)n0;
        int rc = RAD_E_UNSUPPORTED;
        if (mode == XQ_I8A8)
            rc = launch_gemm_nt_q_part<XQ_I8A8>(*q, a_ptr, A->dtype, as_ptr, a_grp, b_ptr, bs_ptr,
                                                bs_dt, bs_rblk, y_ptr, (int)M, (int)pn, (int)K, (int)G,
                                                a_ld, as_ld, b_ld, bs_ld, y_ld);
        else if (mode == XQ_FP8A8)
            rc = launch_gemm_nt_q_part<XQ_FP8A8>(*q, a_ptr, A->dtype, as_ptr, a_grp, b_ptr, bs_ptr,
                                                 bs_dt, bs_rblk, y_ptr, (int)M, (int)pn, (int)K, (int)G,
                                                 a_ld, as_ld, b_ld, bs_ld, y_ld);
        else if (mode == XQ_MXFP4)
            rc = launch_gemm_nt_q_part<XQ_MXFP4>(*q, a_ptr, A->dtype, as_ptr, a_grp, b_ptr, bs_ptr,
                                                 bs_dt, bs_rblk, y_ptr, (int)M, (int)pn, (int)K, (int)G,
                                                 a_ld, as_ld, b_ld, bs_ld, y_ld);
        else if (mode == XQ_W4A16)
            rc = launch_gemm_nt_q_part<XQ_W4A16>(*q, a_ptr, A->dtype, as_ptr, a_grp, b_ptr, bs_ptr,
                                                 bs_dt, bs_rblk, y_ptr, (int)M, (int)pn, (int)K, (int)G,
                                                 a_ld, as_ld, b_ld, bs_ld, y_ld);
        else if (mode == XQ_W4A8I8)
            rc = launch_gemm_nt_q_part<XQ_W4A8I8>(*q, a_ptr, A->dtype, as_ptr, a_grp, b_ptr, bs_ptr,
                                                  bs_dt, bs_rblk, y_ptr, (int)M, (int)pn, (int)K, (int)G,
                                                  a_ld, as_ld, b_ld, bs_ld, y_ld);
        if (rc != RAD_OK) return rc;
    }
    return RAD_OK;
}

}  // namespace

/* ================================================================== ABI-52 entry points */

extern "C" int xpu_rad_gemm_nt(const RadArgs* a, RadStream stream) {
    auto* q = stream_queue(stream);
    const RadTensor *A = opt(a, 0), *W = opt(a, 1), *Y = opt(a, 2);
    if (!q || !A || !W || !Y) return RAD_E_INVAL;
    const bool f16  = (A->dtype == RAD_F16 && W->dtype == RAD_F16 && Y->dtype == RAD_F16);
    const bool bf16 = (A->dtype == RAD_BF16 && W->dtype == RAD_BF16 && Y->dtype == RAD_BF16);
    if (!f16 && !bf16) return RAD_E_DTYPE;

    const int64_t K = geti_or(a, "K", W->rank >= 2 ? W->shape[W->rank - 1] : 0);
    const int64_t N = geti_or(a, "N", W->rank >= 2 ? W->shape[W->rank - 2] : 0);
    if (K <= 0 || N <= 0 || numel(W) < N * K) return RAD_E_SHAPE;
    int64_t M = 0, Ma = 0, Mw = 0;
    const int64_t ldc = rows_pitch(Y, N, &M);
    const int64_t lda = rows_pitch(A, K, &Ma);
    const int64_t ldw = rows_pitch(W, K, &Mw);
    if (ldc < 0 || lda < 0 || ldw < 0) return RAD_E_STRIDE;
    if (M <= 0 || Ma < M || Mw < N) return RAD_E_SHAPE;

#ifdef XPU_HAVE_ONEMKL
    /* Row-major Y[M,N] = A[M,K] @ W[N,K]^T is col-major Y^T[N,M] = W^T[N,K] @ A[K,M]. */
    if (M > 8) {
        try {
            if (bf16) {
                oneapi::mkl::blas::column_major::gemm(
                    *q, oneapi::mkl::transpose::trans, oneapi::mkl::transpose::nontrans,
                    N, M, K, 1.0f,
                    reinterpret_cast<const oneapi::mkl::bfloat16*>(W->data), ldw,
                    reinterpret_cast<const oneapi::mkl::bfloat16*>(A->data), lda,
                    0.0f, reinterpret_cast<oneapi::mkl::bfloat16*>(Y->data), ldc);
                return RAD_OK;
            }
            if (f16) {
                oneapi::mkl::blas::column_major::gemm(
                    *q, oneapi::mkl::transpose::trans, oneapi::mkl::transpose::nontrans,
                    N, M, K, sycl::half(1.0f),
                    reinterpret_cast<const sycl::half*>(W->data), ldw,
                    reinterpret_cast<const sycl::half*>(A->data), lda,
                    sycl::half(0.0f), reinterpret_cast<sycl::half*>(Y->data), ldc);
                return RAD_OK;
            }
        } catch (...) {
            /* Fall through cleanly to built-in SYCL tiled GEMM if device lacks MKL kernel. */
        }
    }
#endif

    if (M <= 8) {
        if (f16)
            return launch_gemv_slm<true, false>(*q, (const uint16_t*)A->data, lda,
                                                (const uint16_t*)W->data, ldw, Y->data, ldc,
                                                (int)M, (int)N, (int)K, nullptr, 0);
        return launch_gemv_slm<false, false>(*q, (const uint16_t*)A->data, lda,
                                             (const uint16_t*)W->data, ldw, Y->data, ldc,
                                             (int)M, (int)N, (int)K, nullptr, 0);
    }
    if (f16)
        return launch_gemm_tiled<true, false>(*q, (const uint16_t*)A->data, lda,
                                              (const uint16_t*)W->data, ldw, Y->data, ldc,
                                              (int)M, (int)N, (int)K, nullptr, 0);
    return launch_gemm_tiled<false, false>(*q, (const uint16_t*)A->data, lda,
                                           (const uint16_t*)W->data, ldw, Y->data, ldc,
                                           (int)M, (int)N, (int)K, nullptr, 0);
}

extern "C" int xpu_rad_gemm_nt_bias(const RadArgs* a, RadStream stream) {
    auto* q = stream_queue(stream);
    if (!q || !a || a->n_t < 5) return RAD_E_INVAL;
    const RadTensor *A = opt(a, 0), *W = opt(a, 1), *B = opt(a, 2), *RES = opt(a, 3), *Y = opt(a, 4);
    if (!A || !W || !B || !Y) return RAD_E_INVAL;
    if (A->dtype != RAD_BF16 || W->dtype != RAD_BF16 || B->dtype != RAD_BF16 || Y->dtype != RAD_BF16)
        return RAD_E_DTYPE;
    if (RES && RES->dtype != RAD_BF16) return RAD_E_DTYPE;

    const char* acts = gets(a, "act");
    int act_mode = 0;
    if (acts && *acts) {
        if (std::strcmp(acts, "none") == 0) act_mode = 0;
        else if (std::strcmp(acts, "gelu") == 0) act_mode = 1;
        else if (std::strcmp(acts, "gelu_tanh") == 0) act_mode = 2;
        else if (std::strcmp(acts, "sigmoid") == 0) act_mode = 3;
        else if (std::strcmp(acts, "lrelu") == 0) act_mode = 4;
        else if (std::strcmp(acts, "lrelu001") == 0) act_mode = 5;
        else if (std::strcmp(acts, "mish") == 0) act_mode = 6;
        else return RAD_E_UNSUPPORTED;
    }

    const int64_t K = geti_or(a, "K", W->rank >= 2 ? W->shape[W->rank - 1] : 0);
    const int64_t N = geti_or(a, "N", W->rank >= 2 ? W->shape[W->rank - 2] : 0);
    if (K <= 0 || N <= 0 || numel(W) < N * K) return RAD_E_SHAPE;
    int64_t M = 0, Ma = 0, Mw = 0, Mr = 0;
    const int64_t ldc = rows_pitch(Y, N, &M);
    const int64_t lda = rows_pitch(A, K, &Ma);
    const int64_t ldw = rows_pitch(W, K, &Mw);
    const int64_t ldr = RES ? rows_pitch(RES, N, &Mr) : 0;
    if (ldc < 0 || lda < 0 || ldw < 0 || ldr < 0 || M <= 0 || Ma < M || Mw < N || (RES && Mr < M))
        return RAD_E_STRIDE;
    const uint16_t* bp = reinterpret_cast<const uint16_t*>(B->data);
    const uint16_t* rp = RES ? reinterpret_cast<const uint16_t*>(RES->data) : nullptr;

#ifdef XPU_HAVE_ONEMKL
    if (M > 8) {
        try {
            oneapi::mkl::blas::column_major::gemm(
                *q, oneapi::mkl::transpose::trans, oneapi::mkl::transpose::nontrans,
                N, M, K, 1.0f,
                reinterpret_cast<const oneapi::mkl::bfloat16*>(W->data), ldw,
                reinterpret_cast<const oneapi::mkl::bfloat16*>(A->data), lda,
                0.0f, reinterpret_cast<oneapi::mkl::bfloat16*>(Y->data), ldc);
            return launch_bias_act_epilogue(*q, (uint16_t*)Y->data, ldc, bp, rp, ldr, (int)M, (int)N, act_mode);
        } catch (...) {}
    }
#endif

    int rc = RAD_OK;
    if (M <= 8)
        rc = launch_gemv_slm<false, false>(*q, (const uint16_t*)A->data, lda,
                                           (const uint16_t*)W->data, ldw, Y->data, ldc,
                                           (int)M, (int)N, (int)K, nullptr, 0);
    else
        rc = launch_gemm_tiled<false, false>(*q, (const uint16_t*)A->data, lda,
                                             (const uint16_t*)W->data, ldw, Y->data, ldc,
                                             (int)M, (int)N, (int)K, nullptr, 0);
    if (rc != RAD_OK) return rc;
    return launch_bias_act_epilogue(*q, (uint16_t*)Y->data, ldc, bp, rp, ldr, (int)M, (int)N, act_mode);
}

extern "C" int xpu_rad_logits_gemm(const RadArgs* a, RadStream stream) {
    auto* q = stream_queue(stream);
    const RadTensor *A = opt(a, 0), *W = opt(a, 1), *Y = opt(a, 2);
    if (!q || !A || !W || !Y) return RAD_E_INVAL;
    if (A->dtype != RAD_BF16 || W->dtype != RAD_BF16 || Y->dtype != RAD_F32) return RAD_E_DTYPE;

    const int64_t K = geti_or(a, "n_embd", W->rank >= 2 ? W->shape[W->rank - 1] : 0);
    const int64_t N = geti_or(a, "n_vocab", W->rank >= 2 ? W->shape[W->rank - 2] : 0);
    if (K <= 0 || N <= 0 || numel(W) < N * K) return RAD_E_SHAPE;
    int64_t M = 0, Ma = 0, Mw = 0;
    const int64_t ldc = rows_pitch(Y, N, &M);
    const int64_t lda = rows_pitch(A, K, &Ma);
    const int64_t ldw = rows_pitch(W, K, &Mw);
    if (ldc < 0 || lda < 0 || ldw < 0 || M <= 0 || Ma < M || Mw < N) return RAD_E_STRIDE;

#ifdef XPU_HAVE_ONEMKL
    if (M > 8) {
        try {
            oneapi::mkl::blas::column_major::gemm(
                *q, oneapi::mkl::transpose::trans, oneapi::mkl::transpose::nontrans,
                N, M, K, 1.0f,
                reinterpret_cast<const oneapi::mkl::bfloat16*>(W->data), ldw,
                reinterpret_cast<const oneapi::mkl::bfloat16*>(A->data), lda,
                0.0f, reinterpret_cast<float*>(Y->data), ldc);
            return RAD_OK;
        } catch (...) {}
    }
#endif

    if (M <= 8)
        return launch_gemv_slm<false, true>(*q, (const uint16_t*)A->data, lda,
                                            (const uint16_t*)W->data, ldw, Y->data, ldc,
                                            (int)M, (int)N, (int)K, nullptr, 0);
    return launch_gemm_tiled<false, true>(*q, (const uint16_t*)A->data, lda,
                                          (const uint16_t*)W->data, ldw, Y->data, ldc,
                                          (int)M, (int)N, (int)K, nullptr, 0);
}

extern "C" int xpu_rad_gemm_nt_q_i8(const RadArgs* a, RadStream s) {
    return launch_gemm_nt_q_common(a, s, XQ_I8A8);
}
extern "C" int xpu_rad_gemm_nt_q_fp8(const RadArgs* a, RadStream s) {
    return launch_gemm_nt_q_common(a, s, XQ_FP8A8);
}
extern "C" int xpu_rad_gemm_nt_q_mxfp4(const RadArgs* a, RadStream s) {
    return launch_gemm_nt_q_common(a, s, XQ_MXFP4);
}
extern "C" int xpu_rad_gemm_nt_q_w4a16(const RadArgs* a, RadStream s) {
    return launch_gemm_nt_q_common(a, s, XQ_W4A16);
}
extern "C" int xpu_rad_gemm_nt_q_w4a8i8(const RadArgs* a, RadStream s) {
    return launch_gemm_nt_q_common(a, s, XQ_W4A8I8);
}

/* Probe Intel GPU availability for rad_plugin_open(). */
extern "C" int xpu_has_gpu_device(void) {
    try {
        for (const auto& plat : sycl::platform::get_platforms()) {
            for (const auto& dev : plat.get_devices(sycl::info::device_type::gpu)) {
                const uint32_t vid = dev.get_info<sycl::info::device::vendor_id>();
                if (vid == 0x8086u) return 1;
            }
        }
    } catch (...) {}
    return 0;
}
