// SPDX-License-Identifier: Apache-2.0
/* libxpu/xpu_gemm.cpp -- High-throughput Dense (oneMKL SYCL BLAS + subgroup-vectorized
 * SYCL GEMV/GEMM) and Quantized GEMM kernels for Intel XPU (UHD 770 through Arc Alchemist /
 * Battlemage / Lunar Lake / PVC).
 *
 * Handler-free nd_launch, 16-byte vec_n_t loads, hardware sub-group reductions (zero SLM
 * barriers in K-loops), and optional oneDNN quantized matmul integration adapted from
 * vllm-project/vllm-xpu-kernels (Apache-2.0). Modified for smooth-radiance: pure C++20/SYCL,
 * zero PyTorch dependency. */
#include "xpu_common.h"
#include "xpu_plugin.h"
#include "xpu_vllm_infra.h"
#include "xpu_onednn.h"

#ifdef XPU_HAVE_ONEMKL
#  include <oneapi/mkl/blas.hpp>
#endif

#include <cstdint>
#include <cstring>

extern "C" {
int xpu_launch_gemm_w4a16_xmx(sycl::queue& q, const uint16_t* A, uint32_t a_dt,
                              const uint8_t* B, const uint32_t* BS, uint16_t* Y,
                              int M, int N, int K, int G,
                              int64_t a_ld, int64_t b_ld, int64_t bs_ld, int64_t y_ld);
int xpu_launch_gemm_w4a8_xmx(sycl::queue& q, const int8_t* A, const float* AS, int a_grp,
                             const uint8_t* B, const uint32_t* BS, uint16_t* Y,
                             int M, int N, int K, int G,
                             int64_t a_ld, int64_t as_ld, int64_t b_ld, int64_t bs_ld, int64_t y_ld);
int xpu_launch_gemm_mxfp4_xmx(sycl::queue& q, const void* A, uint32_t a_dt,
                              const void* AS, uint32_t as_dt, int a_grp,
                              const uint8_t* B, const void* BS, uint32_t bs_dt, int bs_rblk,
                              uint16_t* Y, int M, int N, int K, int G,
                              int64_t a_ld, int64_t as_ld, int64_t b_ld, int64_t bs_ld, int64_t y_ld);
}

namespace {

using namespace xpu;

constexpr int kGemmTile = 16;

inline bool is_aligned16(const void* p) { return (reinterpret_cast<uintptr_t>(p) & 15u) == 0u; }

enum XpuQMode : int {
    XQ_I8A8   = 0,
    XQ_FP8A8  = 1,
    XQ_MXFP4  = 2,
    XQ_W4A16  = 3,
    XQ_W4A8I8 = 4,
};

/* ================================================================== Subgroup-Vectorized Decode GEMV
 * 1 sub-group of 16 lanes per output (m, n), 16-byte vec_n_t<uint16_t, 8> loads across K
 * when aligned (zero SLM barriers, handler-free nd_launch!). */
template <bool F16, bool OUT_F32>
int launch_gemv_sg16(sycl::queue& q, const uint16_t* A, int64_t lda, const uint16_t* W, int64_t ldw,
                     void* Y, int64_t ldc, int M, int N, int K, const uint16_t* bias, int act_mode) {
    constexpr int kSg = 16;
    constexpr int kOutPerWg = 8;
    constexpr int kWg = kSg * kOutPerWg;
    const int64_t total_out = (int64_t)M * N;
    const size_t nwg = (size_t)((total_out + kOutPerWg - 1) / kOutPerWg);
    const bool vec8 = (K % 8 == 0) && (lda % 8 == 0) && (ldw % 8 == 0) &&
                      is_aligned16(A) && is_aligned16(W);
    try {
        if (vec8) {
            const int kv = K / 8;
            const int64_t ldav = lda / 8, ldwv = ldw / 8;
            const auto* av = reinterpret_cast<const vec_n_t<uint16_t, 8>*>(A);
            const auto* wv = reinterpret_cast<const vec_n_t<uint16_t, 8>*>(W);
            sycl_submit_1d(q, nwg * kWg, kWg, [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(kSg)]] {
                auto sg = it.get_sub_group();
                const int r_in_wg = (int)sg.get_group_linear_id();
                const int lane = (int)sg.get_local_linear_id();
                const int64_t idx = (int64_t)it.get_group_linear_id() * kOutPerWg + r_in_wg;
                if (idx >= total_out) return;
                const int m = (int)(idx / N);
                const int n = (int)(idx - (int64_t)m * N);
                const auto* a_row = av + (int64_t)m * ldav;
                const auto* w_row = wv + (int64_t)n * ldwv;
                float acc = 0.0f;
                for (int k = lane; k < kv; k += kSg) {
                    const vec_n_t<uint16_t, 8> va = a_row[k];
                    const vec_n_t<uint16_t, 8> vw = w_row[k];
#pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        const float af = F16 ? h2f(va.val[j]) : bf2f(va.val[j]);
                        const float wf = F16 ? h2f(vw.val[j]) : bf2f(vw.val[j]);
                        acc += af * wf;
                    }
                }
                const float sum = sycl::reduce_over_group(sg, acc, sycl::plus<float>());
                if (lane == 0) {
                    float v = sum;
                    if (bias) v += F16 ? h2f(bias[n]) : bf2f(bias[n]);
                    if (act_mode == 1) v = act_gelu(v);
                    else if (act_mode == 2) v = act_gelu_tanh(v);
                    if constexpr (OUT_F32) reinterpret_cast<float*>(Y)[(int64_t)m * ldc + n] = v;
                    else reinterpret_cast<uint16_t*>(Y)[(int64_t)m * ldc + n] = F16 ? f2h(v) : f2bf(v);
                }
            });
            return RAD_OK;
        }
        sycl_submit_1d(q, nwg * kWg, kWg, [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(kSg)]] {
            auto sg = it.get_sub_group();
            const int r_in_wg = (int)sg.get_group_linear_id();
            const int lane = (int)sg.get_local_linear_id();
            const int64_t idx = (int64_t)it.get_group_linear_id() * kOutPerWg + r_in_wg;
            if (idx >= total_out) return;
            const int m = (int)(idx / N);
            const int n = (int)(idx - (int64_t)m * N);
            const uint16_t* a_row = A + (int64_t)m * lda;
            const uint16_t* w_row = W + (int64_t)n * ldw;
            float acc = 0.0f;
            for (int k = lane; k < K; k += kSg) {
                const float af = F16 ? h2f(a_row[k]) : bf2f(a_row[k]);
                const float wf = F16 ? h2f(w_row[k]) : bf2f(w_row[k]);
                acc += af * wf;
            }
            const float sum = sycl::reduce_over_group(sg, acc, sycl::plus<float>());
            if (lane == 0) {
                float v = sum;
                if (bias) v += F16 ? h2f(bias[n]) : bf2f(bias[n]);
                if (act_mode == 1) v = act_gelu(v);
                else if (act_mode == 2) v = act_gelu_tanh(v);
                if constexpr (OUT_F32) reinterpret_cast<float*>(Y)[(int64_t)m * ldc + n] = v;
                else reinterpret_cast<uint16_t*>(Y)[(int64_t)m * ldc + n] = F16 ? f2h(v) : f2bf(v);
            }
        });
        return RAD_OK;
    } catch (...) {
        return RAD_E_DEVICE;
    }
}

/* Tiled 16x16 SLM GEMM fallback: Y[M, N] = A[M, K] @ W[N, K]^T (+ optional bias/act). */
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
#pragma unroll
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

/* Bias + optional activation + optional residual epilogue applied in-place after GEMM. */
int launch_bias_act_epilogue(sycl::queue& q, uint16_t* Y, int64_t ldc, const uint16_t* bias,
                             const uint16_t* res, int64_t ldr, int M, int N, int act_mode) {
    if (!bias && !res && act_mode == 0) return RAD_OK;
    const size_t total = (size_t)M * (size_t)N;
    try {
        sycl_submit(q, sycl::range<1>(total), [=](sycl::id<1> idx) {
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

/* 16x16 SLM-tiled INT8 quantized GEMM for prefill (M >= 16) on non-XMX GPUs: reuses every
 * loaded int8 activation & weight byte 16x in SLM across each group G. */
int launch_gemm_nt_q_i8_tiled(sycl::queue& q, const int8_t* A, const float* AS, int a_grp,
                              const int8_t* B, const void* BS, uint32_t bs_dt, int bs_rblk,
                              uint16_t* Y, int M, int N, int K, int G,
                              int64_t a_ld, int64_t as_ld, int64_t b_ld, int64_t bs_ld, int64_t y_ld) {
    constexpr int kT = 16;
    const size_t gm = (size_t)((M + kT - 1) / kT) * kT;
    const size_t gn = (size_t)((N + kT - 1) / kT) * kT;
    const int ng = K / G;
    try {
        q.submit([&](sycl::handler& h) {
            sycl::local_accessor<int8_t, 2> sA(sycl::range<2>(kT, kT), h);
            sycl::local_accessor<int8_t, 2> sB(sycl::range<2>(kT, kT), h);
            h.parallel_for(
                sycl::nd_range<2>(sycl::range<2>(gm, gn), sycl::range<2>(kT, kT)),
                [=](sycl::nd_item<2> it) {
                    const int lm = (int)it.get_local_id(0);
                    const int ln = (int)it.get_local_id(1);
                    const int m  = (int)it.get_group(0) * kT + lm;
                    const int n  = (int)it.get_group(1) * kT + ln;
                    const int n_col = (int)it.get_group(1) * kT + lm;
                    const int64_t bs_row = (n < N) ? ((int64_t)(n / bs_rblk) * bs_ld) : 0;
                    float acc = 0.0f;
                    for (int g = 0; g < ng; ++g) {
                        const int k_base = g * G;
                        int32_t isum = 0;
                        for (int k0 = 0; k0 < G; k0 += kT) {
                            const int ka = k_base + k0 + ln;
                            const int kb = k_base + k0 + ln;
                            sA[lm][ln] = (m < M && ka < K) ? A[(int64_t)m * a_ld + ka] : (int8_t)0;
                            sB[lm][ln] = (n_col < N && kb < K) ? B[(int64_t)n_col * b_ld + kb] : (int8_t)0;
                            sycl::group_barrier(it.get_group());
#pragma unroll
                            for (int kk = 0; kk < kT; ++kk) {
                                isum += (int32_t)sA[lm][kk] * (int32_t)sB[ln][kk];
                            }
                            sycl::group_barrier(it.get_group());
                        }
                        if (m < M && n < N) {
                            const float sc_a = AS ? AS[(int64_t)m * as_ld + (k_base / a_grp)] : 1.0f;
                            const float sc_b = BS ? ld_scale_any(BS, bs_row + g, bs_dt) : 1.0f;
                            acc += (float)isum * (sc_a * sc_b);
                        }
                    }
                    if (m < M && n < N) Y[(int64_t)m * y_ld + n] = f2bf(acc);
                });
        });
        return RAD_OK;
    } catch (...) {
        return RAD_E_DEVICE;
    }
}

/* 16x16 SLM-tiled FP8/W4 quantized GEMM for prefill (M >= 16) on non-XMX iGPUs:
 * reuses every loaded activation & dequantized weight 16x in SLM across each group G. */
int launch_gemm_nt_q_fp8_tiled(sycl::queue& q, const void* A, uint32_t a_dt,
                               const void* AS, uint32_t as_dt, int a_grp,
                               const uint8_t* B, const void* BS, uint32_t bs_dt, int bs_rblk,
                               uint16_t* Y, int M, int N, int K, int G,
                               int64_t a_ld, int64_t as_ld, int64_t b_ld, int64_t bs_ld, int64_t y_ld) {
    constexpr int kT = 16;
    const size_t gm = (size_t)((M + kT - 1) / kT) * kT;
    const size_t gn = (size_t)((N + kT - 1) / kT) * kT;
    const int ng = K / G;
    try {
        q.submit([&](sycl::handler& h) {
            sycl::local_accessor<float, 2> sA(sycl::range<2>(kT, kT), h);
            sycl::local_accessor<float, 2> sB(sycl::range<2>(kT, kT), h);
            h.parallel_for(
                sycl::nd_range<2>(sycl::range<2>(gm, gn), sycl::range<2>(kT, kT)),
                [=](sycl::nd_item<2> it) {
                    const int lm = (int)it.get_local_id(0);
                    const int ln = (int)it.get_local_id(1);
                    const int m  = (int)it.get_group(0) * kT + lm;
                    const int n  = (int)it.get_group(1) * kT + ln;
                    const int n_col = (int)it.get_group(1) * kT + lm;
                    const int64_t bs_row = (n < N) ? ((int64_t)(n / bs_rblk) * bs_ld) : 0;
                    float acc = 0.0f;
                    for (int g = 0; g < ng; ++g) {
                        const int k_base = g * G;
                        float fsum = 0.0f;
                        for (int k0 = 0; k0 < G; k0 += kT) {
                            const int ka = k_base + k0 + ln;
                            float av = 0.0f;
                            if (m < M && ka < K) {
                                if (a_dt == RAD_BF16)
                                    av = bf2f(reinterpret_cast<const uint16_t*>(A)[(int64_t)m * a_ld + ka]);
                                else if (a_dt == RAD_F16)
                                    av = h2f(reinterpret_cast<const uint16_t*>(A)[(int64_t)m * a_ld + ka]);
                                else
                                    av = e4m3_to_f(reinterpret_cast<const uint8_t*>(A)[(int64_t)m * a_ld + ka]);
                            }
                            sA[lm][ln] = av;
                            sB[lm][ln] = (n_col < N && ka < K) ? e4m3_to_f(B[(int64_t)n_col * b_ld + ka]) : 0.0f;
                            sycl::group_barrier(it.get_group());
#pragma unroll
                            for (int kk = 0; kk < kT; ++kk) fsum += sA[lm][kk] * sB[ln][kk];
                            sycl::group_barrier(it.get_group());
                        }
                        if (m < M && n < N) {
                            const float sc_a = AS ? ld_scale_any(AS, (int64_t)m * as_ld + (k_base / a_grp), as_dt) : 1.0f;
                            const float sc_b = BS ? ld_scale_any(BS, bs_row + g, bs_dt) : 1.0f;
                            acc += fsum * (sc_a * sc_b);
                        }
                    }
                    if (m < M && n < N) Y[(int64_t)m * y_ld + n] = f2bf(acc);
                });
        });
        return RAD_OK;
    } catch (...) {
        return RAD_E_DEVICE;
    }
}

template <bool W4A8>
int launch_gemm_nt_q_w4_tiled(sycl::queue& q, const void* A, uint32_t a_dt,
                              const void* AS, uint32_t as_dt, int a_grp,
                              const uint8_t* B, const uint32_t* BS,
                              uint16_t* Y, int M, int N, int K, int G,
                              int64_t a_ld, int64_t as_ld, int64_t b_ld, int64_t bs_ld, int64_t y_ld) {
    constexpr int kT = 16;
    const size_t gm = (size_t)((M + kT - 1) / kT) * kT;
    const size_t gn = (size_t)((N + kT - 1) / kT) * kT;
    const int ng = K / G;
    try {
        q.submit([&](sycl::handler& h) {
            sycl::local_accessor<float, 2> sA(sycl::range<2>(kT, kT), h);
            sycl::local_accessor<float, 2> sB(sycl::range<2>(kT, kT), h);
            h.parallel_for(
                sycl::nd_range<2>(sycl::range<2>(gm, gn), sycl::range<2>(kT, kT)),
                [=](sycl::nd_item<2> it) {
                    const int lm = (int)it.get_local_id(0);
                    const int ln = (int)it.get_local_id(1);
                    const int m  = (int)it.get_group(0) * kT + lm;
                    const int n  = (int)it.get_group(1) * kT + ln;
                    const int n_col = (int)it.get_group(1) * kT + lm;
                    float acc = 0.0f;
                    for (int g = 0; g < ng; ++g) {
                        const int k_base = g * G;
                        float sc_n = 0.0f, zv_n = 0.0f;
                        if (n_col < N) {
                            const uint32_t pair = BS[(int64_t)n_col * bs_ld + g];
                            sc_n = h2f((uint16_t)(pair & 0xffffu));
                            zv_n = (float)(int32_t)(pair >> 16);
                        }
                        float fsum = 0.0f;
                        for (int k0 = 0; k0 < G; k0 += kT) {
                            const int ka = k_base + k0 + ln;
                            float av = 0.0f;
                            if (m < M && ka < K) {
                                if constexpr (W4A8) {
                                    av = (float)reinterpret_cast<const int8_t*>(A)[(int64_t)m * a_ld + ka];
                                } else {
                                    const uint16_t raw = reinterpret_cast<const uint16_t*>(A)[(int64_t)m * a_ld + ka];
                                    av = (a_dt == RAD_F16) ? h2f(raw) : bf2f(raw);
                                }
                            }
                            sA[lm][ln] = av;
                            float wv = 0.0f;
                            if (n_col < N && ka < K) {
                                const uint8_t pk = B[(int64_t)n_col * b_ld + (ka >> 1)];
                                const int nib = (ka & 1) ? (pk >> 4) : (pk & 0xfu);
                                wv = ((float)nib - zv_n) * sc_n;
                            }
                            sB[lm][ln] = wv;
                            sycl::group_barrier(it.get_group());
#pragma unroll
                            for (int kk = 0; kk < kT; ++kk) fsum += sA[lm][kk] * sB[ln][kk];
                            sycl::group_barrier(it.get_group());
                        }
                        if (m < M && n < N) {
                            if constexpr (W4A8) {
                                const float sc_a = AS ? ld_scale_any(AS, (int64_t)m * as_ld + (k_base / a_grp), as_dt) : 1.0f;
                                acc += fsum * sc_a;
                            } else {
                                acc += fsum;
                            }
                        }
                    }
                    if (m < M && n < N) Y[(int64_t)m * y_ld + n] = f2bf(acc);
                });
        });
        return RAD_OK;
    } catch (...) {
        return RAD_E_DEVICE;
    }
}

/* 16x16 SLM-tiled MXFP4 quantized GEMM for prefill (M >= 16) on non-XMX iGPUs. */
int launch_gemm_nt_q_mxfp4_tiled(sycl::queue& q, const void* A, uint32_t a_dt,
                                 const void* AS, uint32_t as_dt, int a_grp,
                                 const uint8_t* B, const void* BS, uint32_t bs_dt, int bs_rblk,
                                 uint16_t* Y, int M, int N, int K, int G,
                                 int64_t a_ld, int64_t as_ld, int64_t b_ld, int64_t bs_ld, int64_t y_ld) {
    constexpr int kT = 16;
    const size_t gm = (size_t)((M + kT - 1) / kT) * kT;
    const size_t gn = (size_t)((N + kT - 1) / kT) * kT;
    const int ng = K / G;
    try {
        q.submit([&](sycl::handler& h) {
            sycl::local_accessor<float, 2> sA(sycl::range<2>(kT, kT), h);
            sycl::local_accessor<float, 2> sB(sycl::range<2>(kT, kT), h);
            h.parallel_for(
                sycl::nd_range<2>(sycl::range<2>(gm, gn), sycl::range<2>(kT, kT)),
                [=](sycl::nd_item<2> it) {
                    const int lm = (int)it.get_local_id(0);
                    const int ln = (int)it.get_local_id(1);
                    const int m  = (int)it.get_group(0) * kT + lm;
                    const int n  = (int)it.get_group(1) * kT + ln;
                    const int n_col = (int)it.get_group(1) * kT + lm;
                    const int64_t bs_row = (n < N) ? ((int64_t)(n / bs_rblk) * bs_ld) : 0;
                    float acc = 0.0f;
                    for (int g = 0; g < ng; ++g) {
                        const int k_base = g * G;
                        float fsum = 0.0f;
                        for (int k0 = 0; k0 < G; k0 += kT) {
                            const int ka = k_base + k0 + ln;
                            float av = 0.0f;
                            if (m < M && ka < K) {
                                av = (a_dt == RAD_BF16)
                                         ? bf2f(reinterpret_cast<const uint16_t*>(A)[(int64_t)m * a_ld + ka])
                                         : e4m3_to_f(reinterpret_cast<const uint8_t*>(A)[(int64_t)m * a_ld + ka]);
                            }
                            sA[lm][ln] = av;
                            float wv = 0.0f;
                            if (n_col < N && ka < K) {
                                const uint8_t pk = B[(int64_t)n_col * b_ld + (ka >> 1)];
                                const uint8_t nib = (ka & 1) ? (pk >> 4) : (pk & 0xfu);
                                wv = fp4_to_f(nib);
                            }
                            sB[lm][ln] = wv;
                            sycl::group_barrier(it.get_group());
#pragma unroll
                            for (int kk = 0; kk < kT; ++kk) fsum += sA[lm][kk] * sB[ln][kk];
                            sycl::group_barrier(it.get_group());
                        }
                        if (m < M && n < N) {
                            const float sc_a = AS ? ld_scale_any(AS, (int64_t)m * as_ld + (k_base / a_grp), as_dt) : 1.0f;
                            const float sc_b = BS ? ld_scale_any(BS, bs_row + g, bs_dt) : 1.0f;
                            acc += fsum * (sc_a * sc_b);
                        }
                    }
                    if (m < M && n < N) Y[(int64_t)m * y_ld + n] = f2bf(acc);
                });
        });
        return RAD_OK;
    } catch (...) {
        return RAD_E_DEVICE;
    }
}

/* Subgroup-vectorized Quantized GEMM covering all 5 mode classes (7 Radiance dtypes).
 * Uses hardware sub-group reduction (zero SLM barriers!) + 4-byte/8-byte vectorized inner loads. */
template <int MODE>
int launch_gemm_nt_q_part(sycl::queue& q, const void* A, uint32_t a_dt, const void* AS, uint32_t as_dt, int a_grp,
                          const void* B, const void* BS, uint32_t bs_dt, int bs_rblk, uint16_t* Y,
                          int M, int N, int K, int G, int64_t a_ld, int64_t as_ld, int64_t b_ld,
                          int64_t bs_ld, int64_t y_ld) {
    constexpr int kSg = 16;
    constexpr int kOutPerWg = 8;
    constexpr int kWg = kSg * kOutPerWg;
    const int64_t total_out = (int64_t)M * N;
    const size_t nwg = (size_t)((total_out + kOutPerWg - 1) / kOutPerWg);
    const bool i8_vec4 = (MODE == XQ_I8A8) && (G % 64 == 0) && (a_ld % 4 == 0) && (b_ld % 4 == 0) &&
                         ((reinterpret_cast<uintptr_t>(A) & 3u) == 0u) &&
                         ((reinterpret_cast<uintptr_t>(B) & 3u) == 0u);
    const bool fp8_vec4 = (MODE == XQ_FP8A8) && (a_dt != RAD_BF16 && a_dt != RAD_F16) &&
                          (G % 64 == 0) && (a_ld % 4 == 0) && (b_ld % 4 == 0) &&
                          ((reinterpret_cast<uintptr_t>(A) & 3u) == 0u) &&
                          ((reinterpret_cast<uintptr_t>(B) & 3u) == 0u);
    try {
        sycl_submit_1d(q, nwg * kWg, kWg, [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(kSg)]] {
            auto sg = it.get_sub_group();
            const int r_in_wg = (int)sg.get_group_linear_id();
            const int lane = (int)sg.get_local_linear_id();
            const int64_t idx = (int64_t)it.get_group_linear_id() * kOutPerWg + r_in_wg;
            if (idx >= total_out) return;
            const int m = (int)(idx / N);
            const int n = (int)(idx - (int64_t)m * N);
            const int ng = K / G;
            const int64_t bs_row = (int64_t)(n / bs_rblk) * bs_ld;
            float acc = 0.0f;

            if constexpr (MODE == XQ_I8A8) {
                const auto* ar = reinterpret_cast<const int8_t*>(A) + (int64_t)m * a_ld;
                const auto* br = reinterpret_cast<const int8_t*>(B) + (int64_t)n * b_ld;
                for (int g = 0; g < ng; ++g) {
                    const int k0 = g * G;
                    int32_t isum = 0;
                    if (i8_vec4) {
                        const auto* a4 = reinterpret_cast<const vec_n_t<int8_t, 4>*>(ar + k0);
                        const auto* b4 = reinterpret_cast<const vec_n_t<int8_t, 4>*>(br + k0);
                        const int gv = G / 4;
                        for (int i = lane; i < gv; i += kSg) {
                            const vec_n_t<int8_t, 4> va = a4[i];
                            const vec_n_t<int8_t, 4> vb = b4[i];
                            isum += (int32_t)va.val[0] * (int32_t)vb.val[0] +
                                    (int32_t)va.val[1] * (int32_t)vb.val[1] +
                                    (int32_t)va.val[2] * (int32_t)vb.val[2] +
                                    (int32_t)va.val[3] * (int32_t)vb.val[3];
                        }
                    } else {
                        for (int i = lane; i < G; i += kSg) isum += (int32_t)ar[k0 + i] * (int32_t)br[k0 + i];
                    }
                    const float sc_a = AS ? ld_scale_any(AS, (int64_t)m * as_ld + (k0 / a_grp), as_dt) : 1.0f;
                    const float sc_b = BS ? ld_scale_any(BS, bs_row + g, bs_dt) : 1.0f;
                    acc += (float)isum * (sc_a * sc_b);
                }
            } else if constexpr (MODE == XQ_FP8A8) {
                const auto* br = reinterpret_cast<const uint8_t*>(B) + (int64_t)n * b_ld;
                for (int g = 0; g < ng; ++g) {
                    const int k0 = g * G;
                    float fsum = 0.0f;
                    if (fp8_vec4) {
                        const auto* a4 = reinterpret_cast<const vec_n_t<uint8_t, 4>*>(
                            reinterpret_cast<const uint8_t*>(A) + (int64_t)m * a_ld + k0);
                        const auto* b4 = reinterpret_cast<const vec_n_t<uint8_t, 4>*>(br + k0);
                        const int gv = G / 4;
                        for (int i = lane; i < gv; i += kSg) {
                            const vec_n_t<uint8_t, 4> va = a4[i];
                            const vec_n_t<uint8_t, 4> vb = b4[i];
#pragma unroll
                            for (int j = 0; j < 4; ++j)
                                fsum += e4m3_to_f(va.val[j]) * e4m3_to_f(vb.val[j]);
                        }
                    } else if (a_dt == RAD_BF16) {
                        const auto* ar = reinterpret_cast<const uint16_t*>(A) + (int64_t)m * a_ld;
                        for (int i = lane; i < G; i += kSg) fsum += bf2f(ar[k0 + i]) * e4m3_to_f(br[k0 + i]);
                    } else if (a_dt == RAD_F16) {
                        const auto* ar = reinterpret_cast<const uint16_t*>(A) + (int64_t)m * a_ld;
                        for (int i = lane; i < G; i += kSg) fsum += h2f(ar[k0 + i]) * e4m3_to_f(br[k0 + i]);
                    } else {
                        const auto* ar = reinterpret_cast<const uint8_t*>(A) + (int64_t)m * a_ld;
                        for (int i = lane; i < G; i += kSg) fsum += e4m3_to_f(ar[k0 + i]) * e4m3_to_f(br[k0 + i]);
                    }
                    const float sc_a = AS ? ld_scale_any(AS, (int64_t)m * as_ld + (k0 / a_grp), as_dt) : 1.0f;
                    const float sc_b = BS ? ld_scale_any(BS, bs_row + g, bs_dt) : 1.0f;
                    acc += fsum * (sc_a * sc_b);
                }
            } else if constexpr (MODE == XQ_MXFP4) {
                const auto* ar = reinterpret_cast<const uint8_t*>(A) + (int64_t)m * a_ld;
                const auto* br = reinterpret_cast<const uint8_t*>(B) + (int64_t)n * b_ld;
                for (int g = 0; g < ng; ++g) {
                    const int k0 = g * G;
                    /* Process paired nibbles per byte (16 lanes x 2 elems = 32 elems in 1 iter!). */
                    const int byte_off = (k0 >> 1) + lane;
                    const uint8_t pk = br[byte_off];
                    const int k_even = k0 + lane * 2;
                    float fsum = 0.0f;
                    if (a_dt == RAD_BF16) {
                        const auto* abf = reinterpret_cast<const uint16_t*>(A) + (int64_t)m * a_ld;
                        fsum = bf2f(abf[k_even])     * fp4_to_f(pk & 0xfu) +
                               bf2f(abf[k_even + 1]) * fp4_to_f(pk >> 4);
                    } else {
                        fsum = e4m3_to_f(ar[k_even])     * fp4_to_f(pk & 0xfu) +
                               e4m3_to_f(ar[k_even + 1]) * fp4_to_f(pk >> 4);
                    }
                    const float sc_a = AS ? ld_scale_any(AS, (int64_t)m * as_ld + (k0 / a_grp), as_dt) : 1.0f;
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
                    const float zv = (float)(int32_t)(pair >> 16);
                    const int k0 = g * G;
                    float fsum = 0.0f;
                    for (int b = lane; b < (G >> 1); b += kSg) {
                        const uint8_t pk = br[(k0 >> 1) + b];
                        const int ke = k0 + b * 2;
                        const float a0 = (a_dt == RAD_F16) ? h2f(ar[ke])     : bf2f(ar[ke]);
                        const float a1 = (a_dt == RAD_F16) ? h2f(ar[ke + 1]) : bf2f(ar[ke + 1]);
                        fsum += a0 * ((float)(pk & 0xfu) - zv) +
                                a1 * ((float)(pk >> 4)   - zv);
                    }
                    acc += fsum * sc;
                }
            } else if constexpr (MODE == XQ_W4A8I8) {
                const auto* ar = reinterpret_cast<const int8_t*>(A) + (int64_t)m * a_ld;
                const auto* br = reinterpret_cast<const uint8_t*>(B) + (int64_t)n * b_ld;
                const auto* sz = reinterpret_cast<const uint32_t*>(BS) + (int64_t)n * bs_ld;
                for (int g = 0; g < ng; ++g) {
                    const uint32_t pair = sz[g];
                    const float sc = h2f((uint16_t)(pair & 0xffffu));
                    const int32_t zv = (int32_t)(pair >> 16);
                    const int k0 = g * G;
                    int32_t qdot = 0, asum = 0;
                    for (int b = lane; b < (G >> 1); b += kSg) {
                        const uint8_t pk = br[(k0 >> 1) + b];
                        const int ke = k0 + b * 2;
                        const int32_t a0 = (int32_t)ar[ke], a1 = (int32_t)ar[ke + 1];
                        qdot += a0 * (int32_t)(pk & 0xfu) + a1 * (int32_t)(pk >> 4);
                        asum += a0 + a1;
                    }
                    const float sc_a = AS ? ld_scale_any(AS, (int64_t)m * as_ld + (k0 / a_grp), as_dt) : 1.0f;
                    acc += (float)(qdot - zv * asum) * sc * sc_a;
                }
            }

            const float sum = sycl::reduce_over_group(sg, acc, sycl::plus<float>());
            if (lane == 0) Y[(int64_t)m * y_ld + n] = f2bf(sum);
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
    if (AS && AS->dtype != RAD_F32 && AS->dtype != RAD_E8M0 && AS->dtype != RAD_U8)
        return RAD_E_DTYPE;
    const uint32_t as_dt = AS ? AS->dtype : RAD_F32;
    const size_t as_eb = (as_dt == RAD_F32) ? 4 : 1;

    int64_t G = geti_or(a, "group", mode == XQ_MXFP4 ? 32 : 128);
    const int64_t K = geti_or(a, "K", B->rank >= 2 ? B->shape[B->rank - 1] : 0);
    const int64_t N = geti_or(a, "N", B->rank >= 2 ? B->shape[B->rank - 2] : 0);
    if (mode == XQ_FP8A8 && BS && (BS->dtype == RAD_E8M0 || BS->dtype == RAD_U8)) {
        const int64_t bs_cols = BS->rank >= 2 ? BS->shape[BS->rank - 1] : 0;
        if (bs_cols > 0 && K > 0 && (K % bs_cols) == 0) G = K / bs_cols;
        else G = 32;
    }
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
        const void* as_ptr = AS ? (reinterpret_cast<const uint8_t*>(AS->data) + (size_t)p * as_part * as_eb) : nullptr;
        const void* b_ptr  = reinterpret_cast<const uint8_t*>(B->data) + (size_t)n0 * b_ld;
        const void* bs_ptr = BS ? (reinterpret_cast<const uint8_t*>(BS->data) + (size_t)(n0 / bs_rblk) * bs_ld * bs_eb) : nullptr;
        uint16_t* y_ptr    = reinterpret_cast<uint16_t*>(Y->data) + (size_t)n0;
        int rc = RAD_E_UNSUPPORTED;
#ifdef XPU_HAVE_ONEDNN
        if (M > 8) {
            bool ok = false;
            if (mode == XQ_I8A8)
                ok = onednn_engine().try_i8a8(*q, a_ptr, a_ld, as_ptr, as_dt, as_ld, a_grp, b_ptr, b_ld,
                                              bs_ptr, bs_ld, bs_dt, bs_rblk, y_ptr, y_ld, M, pn, K, (int)G);
            else if (mode == XQ_FP8A8)
                ok = onednn_engine().try_fp8(*q, a_ptr, A->dtype, a_ld, as_ptr, as_dt, as_ld, a_grp,
                                             b_ptr, b_ld, bs_ptr, bs_ld, bs_dt, bs_rblk,
                                             y_ptr, y_ld, M, pn, K, (int)G);
            else if (mode == XQ_MXFP4)
                ok = onednn_engine().try_mxfp4(*q, a_ptr, A->dtype, a_ld, as_ptr, as_dt, as_ld, a_grp,
                                               b_ptr, b_ld, bs_ptr, bs_ld, bs_dt, bs_rblk,
                                               y_ptr, y_ld, M, pn, K, (int)G);
            if (ok) continue;
        }
#endif
        if (M > 8 && dev_caps(*q).has_xmx) {
            if (mode == XQ_MXFP4) {
                rc = xpu_launch_gemm_mxfp4_xmx(
                    *q, a_ptr, A->dtype, as_ptr, as_dt, a_grp,
                    reinterpret_cast<const uint8_t*>(b_ptr), bs_ptr, bs_dt, bs_rblk,
                    y_ptr, (int)M, (int)pn, (int)K, (int)G, a_ld, as_ld, b_ld, bs_ld, y_ld);
                if (rc == RAD_OK) continue;
            } else if (mode == XQ_W4A16 && as_dt == RAD_F32) {
                rc = xpu_launch_gemm_w4a16_xmx(
                    *q, reinterpret_cast<const uint16_t*>(a_ptr), A->dtype,
                    reinterpret_cast<const uint8_t*>(b_ptr), reinterpret_cast<const uint32_t*>(bs_ptr),
                    y_ptr, (int)M, (int)pn, (int)K, (int)G, a_ld, b_ld, bs_ld, y_ld);
                if (rc == RAD_OK) continue;
            } else if (mode == XQ_W4A8I8 && as_dt == RAD_F32) {
                rc = xpu_launch_gemm_w4a8_xmx(
                    *q, reinterpret_cast<const int8_t*>(a_ptr), reinterpret_cast<const float*>(as_ptr), a_grp,
                    reinterpret_cast<const uint8_t*>(b_ptr), reinterpret_cast<const uint32_t*>(bs_ptr),
                    y_ptr, (int)M, (int)pn, (int)K, (int)G, a_ld, as_ld, b_ld, bs_ld, y_ld);
                if (rc == RAD_OK) continue;
            }
        }
        if (mode == XQ_I8A8) {
            if (M >= 16 && (G % 16) == 0 && as_dt == RAD_F32)
                rc = launch_gemm_nt_q_i8_tiled(*q, reinterpret_cast<const int8_t*>(a_ptr),
                                               reinterpret_cast<const float*>(as_ptr),
                                               a_grp, reinterpret_cast<const int8_t*>(b_ptr), bs_ptr,
                                               bs_dt, bs_rblk, y_ptr, (int)M, (int)pn, (int)K, (int)G,
                                               a_ld, as_ld, b_ld, bs_ld, y_ld);
            else
                rc = launch_gemm_nt_q_part<XQ_I8A8>(*q, a_ptr, A->dtype, as_ptr, as_dt, a_grp, b_ptr, bs_ptr,
                                                    bs_dt, bs_rblk, y_ptr, (int)M, (int)pn, (int)K, (int)G,
                                                    a_ld, as_ld, b_ld, bs_ld, y_ld);
        } else if (mode == XQ_FP8A8) {
            if (M >= 16 && (G % 16) == 0)
                rc = launch_gemm_nt_q_fp8_tiled(*q, a_ptr, A->dtype, as_ptr, as_dt, a_grp,
                                                reinterpret_cast<const uint8_t*>(b_ptr), bs_ptr,
                                                bs_dt, bs_rblk, y_ptr, (int)M, (int)pn, (int)K, (int)G,
                                                a_ld, as_ld, b_ld, bs_ld, y_ld);
            else
                rc = launch_gemm_nt_q_part<XQ_FP8A8>(*q, a_ptr, A->dtype, as_ptr, as_dt, a_grp, b_ptr, bs_ptr,
                                                     bs_dt, bs_rblk, y_ptr, (int)M, (int)pn, (int)K, (int)G,
                                                     a_ld, as_ld, b_ld, bs_ld, y_ld);
        } else if (mode == XQ_MXFP4) {
            if (M >= 16 && (G % 16) == 0)
                rc = launch_gemm_nt_q_mxfp4_tiled(*q, a_ptr, A->dtype, as_ptr, as_dt, a_grp,
                                                  reinterpret_cast<const uint8_t*>(b_ptr), bs_ptr,
                                                  bs_dt, bs_rblk, y_ptr, (int)M, (int)pn, (int)K, (int)G,
                                                  a_ld, as_ld, b_ld, bs_ld, y_ld);
            else
                rc = launch_gemm_nt_q_part<XQ_MXFP4>(*q, a_ptr, A->dtype, as_ptr, as_dt, a_grp, b_ptr, bs_ptr,
                                                     bs_dt, bs_rblk, y_ptr, (int)M, (int)pn, (int)K, (int)G,
                                                     a_ld, as_ld, b_ld, bs_ld, y_ld);
        } else if (mode == XQ_W4A16) {
            if (M >= 16 && (G % 16) == 0)
                rc = launch_gemm_nt_q_w4_tiled<false>(*q, a_ptr, A->dtype, as_ptr, as_dt, a_grp,
                                                      reinterpret_cast<const uint8_t*>(b_ptr),
                                                      reinterpret_cast<const uint32_t*>(bs_ptr),
                                                      y_ptr, (int)M, (int)pn, (int)K, (int)G,
                                                      a_ld, as_ld, b_ld, bs_ld, y_ld);
            else
                rc = launch_gemm_nt_q_part<XQ_W4A16>(*q, a_ptr, A->dtype, as_ptr, as_dt, a_grp, b_ptr, bs_ptr,
                                                     bs_dt, bs_rblk, y_ptr, (int)M, (int)pn, (int)K, (int)G,
                                                     a_ld, as_ld, b_ld, bs_ld, y_ld);
        } else if (mode == XQ_W4A8I8) {
            if (M >= 16 && (G % 16) == 0)
                rc = launch_gemm_nt_q_w4_tiled<true>(*q, a_ptr, A->dtype, as_ptr, as_dt, a_grp,
                                                     reinterpret_cast<const uint8_t*>(b_ptr),
                                                     reinterpret_cast<const uint32_t*>(bs_ptr),
                                                     y_ptr, (int)M, (int)pn, (int)K, (int)G,
                                                     a_ld, as_ld, b_ld, bs_ld, y_ld);
            else
                rc = launch_gemm_nt_q_part<XQ_W4A8I8>(*q, a_ptr, A->dtype, as_ptr, as_dt, a_grp, b_ptr, bs_ptr,
                                                      bs_dt, bs_rblk, y_ptr, (int)M, (int)pn, (int)K, (int)G,
                                                      a_ld, as_ld, b_ld, bs_ld, y_ld);
        }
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
        } catch (...) {}
    }
#endif
#ifdef XPU_HAVE_ONEDNN
    if (M > 8 && onednn_engine().try_dense(*q, A->data, lda, W->data, ldw, nullptr,
                                           Y->data, ldc, M, N, K, f16, false, 0))
        return RAD_OK;
#endif

    if (M <= 8) {
        if (f16)
            return launch_gemv_sg16<true, false>(*q, (const uint16_t*)A->data, lda,
                                                 (const uint16_t*)W->data, ldw, Y->data, ldc,
                                                 (int)M, (int)N, (int)K, nullptr, 0);
        return launch_gemv_sg16<false, false>(*q, (const uint16_t*)A->data, lda,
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

#ifdef XPU_HAVE_ONEDNN
    if (M > 8 && !rp && act_mode >= 0 && act_mode <= 3 &&
        onednn_engine().try_dense(*q, A->data, lda, W->data, ldw, bp,
                                  Y->data, ldc, M, N, K, false, false, act_mode))
        return RAD_OK;
#endif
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
        rc = launch_gemv_sg16<false, false>(*q, (const uint16_t*)A->data, lda,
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

#ifdef XPU_HAVE_ONEDNN
    if (M > 8 && onednn_engine().try_dense(*q, A->data, lda, W->data, ldw, nullptr,
                                           Y->data, ldc, M, N, K, false, true, 0))
        return RAD_OK;
#endif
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
        return launch_gemv_sg16<false, true>(*q, (const uint16_t*)A->data, lda,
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

/* ================================================================== gemm_nt_f32 */
extern "C" int xpu_rad_gemm_nt_f32(const RadArgs* a, RadStream stream) {
    auto* q = stream_queue(stream);
    const RadTensor *A = opt(a, 0), *W = opt(a, 1), *Y = opt(a, 2);
    if (!q || !A || !W || !Y) return RAD_E_INVAL;
    if (A->dtype != RAD_BF16 || (W->dtype != RAD_F32 && W->dtype != RAD_BF16) || Y->dtype != RAD_F32)
        return RAD_E_DTYPE;
    const int64_t K = geti_or(a, "K", W->rank >= 2 ? W->shape[W->rank - 1] : 0);
    const int64_t N = geti_or(a, "N", W->rank >= 2 ? W->shape[W->rank - 2] : 0);
    if (K <= 0 || N <= 0 || numel(W) < N * K) return RAD_E_SHAPE;
    int64_t M = 0, Ma = 0, Mw = 0;
    const int64_t ldc = rows_pitch(Y, N, &M);
    const int64_t lda = rows_pitch(A, K, &Ma);
    const int64_t ldw = rows_pitch(W, K, &Mw);
    if (ldc < 0 || lda < 0 || ldw < 0 || M <= 0 || Ma < M || Mw < N) return RAD_E_STRIDE;

    if (W->dtype == RAD_BF16) {
#ifdef XPU_HAVE_ONEDNN
        if (M > 8 && onednn_engine().try_dense(*q, A->data, lda, W->data, ldw, nullptr,
                                               Y->data, ldc, M, N, K, false, true, 0))
            return RAD_OK;
#endif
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
            return launch_gemv_sg16<false, true>(*q, (const uint16_t*)A->data, lda,
                                                 (const uint16_t*)W->data, ldw, Y->data, ldc,
                                                 (int)M, (int)N, (int)K, nullptr, 0);
        return launch_gemm_tiled<false, true>(*q, (const uint16_t*)A->data, lda,
                                              (const uint16_t*)W->data, ldw, Y->data, ldc,
                                              (int)M, (int)N, (int)K, nullptr, 0);
    }

    /* W is F32, A is BF16 -> Y is F32 (router/gate projections). */
    const auto* ap = reinterpret_cast<const uint16_t*>(A->data);
    const auto* wp = reinterpret_cast<const float*>(W->data);
    auto* yp = reinterpret_cast<float*>(Y->data);
    constexpr int kSg = 16;
    constexpr int kOutPerWg = 8;
    constexpr int kWg = kSg * kOutPerWg;
    const int64_t total_out = M * N;
    const size_t nwg = (size_t)((total_out + kOutPerWg - 1) / kOutPerWg);
    try {
        sycl_submit_1d(*q, nwg * kWg, kWg, [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(kSg)]] {
            auto sg = it.get_sub_group();
            const int r_in_wg = (int)sg.get_group_linear_id();
            const int lane = (int)sg.get_local_linear_id();
            const int64_t idx = (int64_t)it.get_group_linear_id() * kOutPerWg + r_in_wg;
            if (idx >= total_out) return;
            const int m = (int)(idx / N);
            const int n = (int)(idx - (int64_t)m * N);
            const uint16_t* a_row = ap + (int64_t)m * lda;
            const float*    w_row = wp + (int64_t)n * ldw;
            float acc = 0.0f;
            for (int k = lane; k < (int)K; k += kSg) acc += bf2f(a_row[k]) * w_row[k];
            const float sum = sycl::reduce_over_group(sg, acc, sycl::plus<float>());
            if (lane == 0) yp[(int64_t)m * ldc + n] = sum;
        });
        return RAD_OK;
    } catch (...) {
        return RAD_E_DEVICE;
    }
}

/* ================================================================== LoRA shrink / expand */
extern "C" int xpu_rad_lora_shrink(const RadArgs* a, RadStream stream) {
    auto* q = stream_queue(stream);
    if (!q || !a || !a->t || a->n_t < 5) return RAD_E_INVAL;
    const RadTensor *A = opt(a, 0), *AS = opt(a, 1), *SLOT = opt(a, 2),
                    *LA = opt(a, 3), *T = opt(a, 4);
    const RadTensor* RSC = (a->n_t > 5) ? opt(a, 5) : nullptr;
    if (!A || !SLOT || !LA || !T) return RAD_E_INVAL;
    if (SLOT->dtype != RAD_I32 || T->dtype != RAD_F32) return RAD_E_DTYPE;
    if (LA->dtype != RAD_BF16 && LA->dtype != RAD_F16 && LA->dtype != RAD_F32) return RAD_E_DTYPE;
    const int64_t K = geti_or(a, "K", LA->rank >= 3 ? LA->shape[2] : 0);
    const int64_t R = geti_or(a, "R", LA->rank >= 3 ? LA->shape[1] : 0);
    const int64_t S = geti_or(a, "S", LA->rank >= 3 ? LA->shape[0] : 0);
    const int64_t grp = geti_or(a, "group", K > 0 ? K : 1);
    if (K <= 0 || R <= 0 || S <= 0 || grp <= 0) return RAD_E_SHAPE;

    int64_t M = 0, Ma = 0, Mas = 0;
    const int64_t t_ld = rows_pitch(T, R, &M);
    const int64_t a_ld = rows_pitch(A, K, &Ma);
    const int64_t as_cols = AS ? (AS->rank >= 2 ? AS->shape[AS->rank - 1] : (K / grp)) : 1;
    const int64_t as_ld = AS ? rows_pitch(AS, as_cols, &Mas) : 1;
    if (t_ld < 0 || a_ld < 0 || (AS && (as_ld < 0 || Mas < M)) || M <= 0 || Ma < M || numel(SLOT) < M)
        return RAD_E_STRIDE;
    const int64_t a_grp = (AS && as_cols > 0 && (K % as_cols) == 0) ? (K / as_cols) : grp;
    const int64_t la_ss = (LA->rank >= 3) ? LA->stride[0] : (R * K);
    const int64_t la_rs = (LA->rank >= 3) ? LA->stride[1] : K;

    const void *ap = A->data, *asp = AS ? AS->data : nullptr, *lap = LA->data;
    const auto* slotp = reinterpret_cast<const int32_t*>(SLOT->data);
    const float* rscp = (RSC && RSC->dtype == RAD_F32) ? reinterpret_cast<const float*>(RSC->data) : nullptr;
    auto* tp = reinterpret_cast<float*>(T->data);
    const uint32_t adt = A->dtype, asdt = AS ? AS->dtype : RAD_F32, ladt = LA->dtype;

    constexpr int kSg = 16;
    constexpr int kOutPerWg = 8;
    constexpr int kWg = kSg * kOutPerWg;
    const int64_t total_out = M * R;
    const size_t nwg = (size_t)((total_out + kOutPerWg - 1) / kOutPerWg);
    try {
        sycl_submit_1d(*q, nwg * kWg, kWg, [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(kSg)]] {
            auto sg = it.get_sub_group();
            const int r_in_wg = (int)sg.get_group_linear_id();
            const int lane = (int)sg.get_local_linear_id();
            const int64_t idx = (int64_t)it.get_group_linear_id() * kOutPerWg + r_in_wg;
            if (idx >= total_out) return;
            const int64_t m = idx / R;
            const int64_t r = idx - m * R;
            const int32_t sl = slotp[m];
            if (sl < 0 || (int64_t)sl >= S) {
                if (lane == 0) tp[m * t_ld + r] = 0.0f;
                return;
            }
            const int64_t w_off = (int64_t)sl * la_ss + r * la_rs;
            float acc = 0.0f;
            for (int64_t k = lane; k < K; k += kSg) {
                float av = 0.0f;
                if (adt == RAD_BF16)      av = bf2f(reinterpret_cast<const uint16_t*>(ap)[m * a_ld + k]);
                else if (adt == RAD_F16)  av = h2f(reinterpret_cast<const uint16_t*>(ap)[m * a_ld + k]);
                else if (adt == RAD_F32)  av = reinterpret_cast<const float*>(ap)[m * a_ld + k];
                else if (adt == RAD_I8)   av = (float)reinterpret_cast<const int8_t*>(ap)[m * a_ld + k];
                else                      av = e4m3_to_f(reinterpret_cast<const uint8_t*>(ap)[m * a_ld + k]);
                if (asp) av *= ld_scale_any(asp, m * as_ld + (k / a_grp), asdt);
                const float wv = ld_any(lap, w_off + k, ladt);
                acc += av * wv;
            }
            float sum = sycl::reduce_over_group(sg, acc, sycl::plus<float>());
            if (rscp) sum *= rscp[m];
            if (lane == 0) tp[m * t_ld + r] = sum;
        });
        return RAD_OK;
    } catch (...) {
        return RAD_E_DEVICE;
    }
}

extern "C" int xpu_rad_lora_expand(const RadArgs* a, RadStream stream) {
    auto* q = stream_queue(stream);
    if (!q || !a || !a->t || a->n_t < 5) return RAD_E_INVAL;
    const RadTensor *T = opt(a, 0), *SLOT = opt(a, 1), *LB = opt(a, 2),
                    *SC = opt(a, 3), *Y = opt(a, 4);
    if (!T || !SLOT || !LB || !SC || !Y) return RAD_E_INVAL;
    if (T->dtype != RAD_F32 || SLOT->dtype != RAD_I32 || SC->dtype != RAD_F32) return RAD_E_DTYPE;
    if ((LB->dtype != RAD_BF16 && LB->dtype != RAD_F16 && LB->dtype != RAD_F32) ||
        (Y->dtype != RAD_BF16 && Y->dtype != RAD_F16 && Y->dtype != RAD_F32))
        return RAD_E_DTYPE;
    const int64_t N = geti_or(a, "N", LB->rank >= 3 ? LB->shape[1] : 0);
    const int64_t R = geti_or(a, "R", LB->rank >= 3 ? LB->shape[2] : 0);
    const int64_t S = geti_or(a, "S", LB->rank >= 3 ? LB->shape[0] : 0);
    if (N <= 0 || R <= 0 || S <= 0 || numel(SC) < S) return RAD_E_SHAPE;

    int64_t M = 0, Mt = 0;
    const int64_t y_ld = rows_pitch(Y, N, &M);
    const int64_t t_ld = rows_pitch(T, R, &Mt);
    if (y_ld < 0 || t_ld < 0 || M <= 0 || Mt < M || numel(SLOT) < M) return RAD_E_STRIDE;
    const int64_t lb_ss = (LB->rank >= 3) ? LB->stride[0] : (N * R);
    const int64_t lb_rs = (LB->rank >= 3) ? LB->stride[1] : R;

    const auto* tp = reinterpret_cast<const float*>(T->data);
    const auto* slotp = reinterpret_cast<const int32_t*>(SLOT->data);
    const auto* scp = reinterpret_cast<const float*>(SC->data);
    const void* lbp = LB->data;
    void* yp = Y->data;
    const uint32_t lbdt = LB->dtype, ydt = Y->dtype;

    const int64_t total = M * N;
    constexpr size_t kWg = 128;
    const size_t global = (size_t)((total + (int64_t)kWg - 1) / (int64_t)kWg) * kWg;
    try {
        sycl_submit_1d(*q, global, kWg, [=](sycl::nd_item<1> it) {
            const int64_t gid = (int64_t)it.get_global_linear_id();
            if (gid >= total) return;
            const int64_t m = gid / N;
            const int64_t n = gid - m * N;
            const int32_t sl = slotp[m];
            /* Base rows (slot < 0) must stay untouched bit-for-bit (including -0.0f). */
            if (sl < 0 || (int64_t)sl >= S) return;
            const float* t_row = tp + m * t_ld;
            const int64_t w_off = (int64_t)sl * lb_ss + n * lb_rs;
            float acc = 0.0f;
            for (int64_t r = 0; r < R; ++r) acc += t_row[r] * ld_any(lbp, w_off + r, lbdt);
            const float delta = acc * scp[sl];
            const int64_t yidx = m * y_ld + n;
            st_any(yp, yidx, ld_any(yp, yidx, ydt) + delta, ydt);
        });
        return RAD_OK;
    } catch (...) {
        return RAD_E_DEVICE;
    }
}

extern "C" int xpu_rad_lora_expand_mm(const RadArgs* a, RadStream stream) {
    return xpu_rad_lora_expand(a, stream);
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
