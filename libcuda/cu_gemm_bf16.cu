// SPDX-License-Identifier: Apache-2.0
/* cu_gemm_bf16.cu -- BF16 / F16 dense GEMM and biased GEMM for NVIDIA GPUs (sm_80+ & Blackwell).
 *
 * Decode (M <= 8): coalesced warp-per-row GEMV adapted from Basalt's bf16_gemv.cu (MIT,
 * Copyright (c) 2026 Jesus Gulfo), generalized to multi-row M <= 8 with vectorized 16B loads so
 * each weight row is read once across the decode batch.
 * Prefill (M > 8): dynamic cuBLAS cublasGemmEx (CUBLAS_COMPUTE_32F, full Tensor Cores across
 * Ampere/Ada/Blackwell) loaded via Basalt's zero-link cublas_library pattern, with a portable
 * shared-memory tiled CUDA fallback when cuBLAS is absent or operands alias (res == y).
 */
#include "cu_args.h"
#include "cu_common.h"
#include "cu_cublas.h"
#include "cu_pdl.h"
#include "cu_plugin.h"

#include <cmath>

namespace {

enum ActKind : int { ACT_NONE = 0, ACT_GELU = 1, ACT_GELU_TANH = 2 };

__device__ __forceinline__ float apply_act(float v, int act) {
    if (act == ACT_NONE) return v;
    if (act == ACT_GELU) return 0.5f * v * (1.0f + erff(v * 0.70710678118654752440f));
    constexpr float kS = 0.79788456080286535588f;
    return 0.5f * v * (1.0f + tanhf(kS * (v + 0.044715f * v * v * v)));
}

/* ---- Coalesced warp-per-row decode GEMV (M <= 8) ----
 * Each warp computes one output column n across m0..m0+MT-1 simultaneously, amortizing every
 * weight read across the decode batch. */
template <bool IS_F16, int MT>
__global__ __launch_bounds__(256) void gemm_decode_kernel(
    const uint16_t* __restrict__ A, const uint16_t* __restrict__ B, uint16_t* __restrict__ Y,
    int M, int N, int K, int lda, int ldb, int ldy, int m0) {
    constexpr int kWarps = 8;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int n = blockIdx.x * kWarps + warp;
    if (n >= N) return;

    const uint16_t* brow = B + (size_t)n * ldb;
    const int K8 = K & ~7;
    const bool vec_ok = (((uintptr_t)brow & 15u) == 0) && (((uintptr_t)A & 15u) == 0) &&
                        ((lda & 7) == 0);
    /* PDL2: prefetch first 16B of weights before pdl_wait(). */
    uint4 pre_w4 = make_uint4(0u, 0u, 0u, 0u);
    if (vec_ok && lane < (K8 >> 3)) pre_w4 = cu::ld_cs_u4(brow + (size_t)lane * 8);
    cu::pdl_wait();

    float acc[MT];
#pragma unroll
    for (int r = 0; r < MT; ++r) acc[r] = 0.0f;

    if (vec_ok) {
        for (int k8 = lane; k8 < (K8 >> 3); k8 += 32) {
            const uint4 w4 = (k8 == lane) ? pre_w4 : cu::ld_cs_u4(brow + (size_t)k8 * 8);
            const uint32_t ww[4] = { w4.x, w4.y, w4.z, w4.w };
            float wf[8];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                wf[2 * j]     = IS_F16 ? cu::f16_to_f32(ww[j] & 0xffffu) : cu::bf16_to_f32(ww[j] & 0xffffu);
                wf[2 * j + 1] = IS_F16 ? cu::f16_to_f32(ww[j] >> 16)     : cu::bf16_to_f32(ww[j] >> 16);
            }
#pragma unroll
            for (int r = 0; r < MT; ++r) {
                if (m0 + r >= M) break;
                const uint4 a4 = reinterpret_cast<const uint4*>(A + (size_t)(m0 + r) * lda)[k8];
                const uint32_t aa[4] = { a4.x, a4.y, a4.z, a4.w };
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const float a0 = IS_F16 ? cu::f16_to_f32(aa[j] & 0xffffu) : cu::bf16_to_f32(aa[j] & 0xffffu);
                    const float a1 = IS_F16 ? cu::f16_to_f32(aa[j] >> 16)     : cu::bf16_to_f32(aa[j] >> 16);
                    acc[r] += a0 * wf[2 * j];
                    acc[r] += a1 * wf[2 * j + 1];
                }
            }
        }
        for (int k = K8 + lane; k < K; k += 32) {
            const float wf = IS_F16 ? cu::f16_to_f32(brow[k]) : cu::bf16_to_f32(brow[k]);
#pragma unroll
            for (int r = 0; r < MT; ++r) {
                if (m0 + r >= M) break;
                const float af = IS_F16 ? cu::f16_to_f32(A[(size_t)(m0 + r) * lda + k])
                                        : cu::bf16_to_f32(A[(size_t)(m0 + r) * lda + k]);
                acc[r] += af * wf;
            }
        }
    } else {
        for (int k = lane; k < K; k += 32) {
            const float wf = IS_F16 ? cu::f16_to_f32(brow[k]) : cu::bf16_to_f32(brow[k]);
#pragma unroll
            for (int r = 0; r < MT; ++r) {
                if (m0 + r >= M) break;
                const float af = IS_F16 ? cu::f16_to_f32(A[(size_t)(m0 + r) * lda + k])
                                        : cu::bf16_to_f32(A[(size_t)(m0 + r) * lda + k]);
                acc[r] += af * wf;
            }
        }
    }

#pragma unroll
    for (int r = 0; r < MT; ++r) {
        if (m0 + r >= M) break;
        acc[r] = cu::wave_sum(acc[r]);
    }
    cu::pdl_launch_dependents();
    if (lane == 0) {
#pragma unroll
        for (int r = 0; r < MT; ++r) {
            if (m0 + r >= M) break;
            Y[(size_t)(m0 + r) * ldy + n] = IS_F16 ? cu::f32_to_f16(acc[r]) : cu::f32_to_bf16(acc[r]);
        }
    }
}

/* ---- Portable 32x32 tiled fallback GEMM (also used for gemm_nt_bias with res == y aliasing) ---- */
constexpr int kTm = 32, kTn = 32, kTk = 32;

template <bool IS_F16, bool WITH_BIAS>
__global__ __launch_bounds__(256) void gemm_tiled_kernel(
    const uint16_t* __restrict__ A, const uint16_t* __restrict__ B, uint16_t* __restrict__ Y,
    const void* __restrict__ bias, int bias_f32, const uint16_t* __restrict__ res, int res_ld,
    int act, int M, int N, int K, int lda, int ldb, int ldy) {
    __shared__ float sA[kTm][kTk + 1];
    __shared__ float sB[kTn][kTk + 1];

    const int tid = threadIdx.x;
    const int ty  = tid >> 4;   /* 0..15 */
    const int tx  = tid & 15;   /* 0..15 */
    const int m0  = blockIdx.y * kTm;
    const int n0  = blockIdx.x * kTn;

    float c00 = 0.f, c01 = 0.f, c10 = 0.f, c11 = 0.f;
    for (int k0 = 0; k0 < K; k0 += kTk) {
        for (int i = tid; i < kTm * kTk; i += 256) {
            const int r = i / kTk, c = i % kTk;
            const int gm = m0 + r, gk = k0 + c;
            float v = 0.f;
            if (gm < M && gk < K) {
                const uint16_t raw = A[(size_t)gm * lda + gk];
                v = IS_F16 ? cu::f16_to_f32(raw) : cu::bf16_to_f32(raw);
            }
            sA[r][c] = v;
        }
        for (int i = tid; i < kTn * kTk; i += 256) {
            const int r = i / kTk, c = i % kTk;
            const int gn = n0 + r, gk = k0 + c;
            float v = 0.f;
            if (gn < N && gk < K) {
                const uint16_t raw = B[(size_t)gn * ldb + gk];
                v = IS_F16 ? cu::f16_to_f32(raw) : cu::bf16_to_f32(raw);
            }
            sB[r][c] = v;
        }
        __syncthreads();
#pragma unroll
        for (int k = 0; k < kTk; ++k) {
            const float a0 = sA[ty][k];
            const float a1 = sA[ty + 16][k];
            const float b0 = sB[tx][k];
            const float b1 = sB[tx + 16][k];
            c00 += a0 * b0;
            c01 += a0 * b1;
            c10 += a1 * b0;
            c11 += a1 * b1;
        }
        __syncthreads();
    }

    auto store_one = [&](int gm, int gn, float v) {
        if (gm >= M || gn >= N) return;
        if constexpr (WITH_BIAS) {
            if (bias) {
                const float bv = bias_f32 ? ((const float*)bias)[gn]
                                          : cu::bf16_to_f32(((const uint16_t*)bias)[gn]);
                v += bv;
            }
            if (act != ACT_NONE) {
                /* Match libref's rounding boundary: round biased product before activation. */
                v = cu::bf16_to_f32(cu::f32_to_bf16(v));
                v = apply_act(v, act);
            }
            if (res) {
                v = cu::bf16_to_f32(cu::f32_to_bf16(v));
                v += cu::bf16_to_f32(res[(size_t)gm * res_ld + gn]);
            }
        }
        Y[(size_t)gm * ldy + gn] = IS_F16 ? cu::f32_to_f16(v) : cu::f32_to_bf16(v);
    };
    store_one(m0 + ty,      n0 + tx,      c00);
    store_one(m0 + ty,      n0 + tx + 16, c01);
    store_one(m0 + ty + 16, n0 + tx,      c10);
    store_one(m0 + ty + 16, n0 + tx + 16, c11);
}

/* Epilogue applied in-place to Y after cuBLAS or decode GEMV computes Y = A * B^T (when res != Y). */
__global__ __launch_bounds__(256) void gemm_bias_epilogue_kernel(
    uint16_t* __restrict__ Y, const void* __restrict__ bias, int bias_f32,
    const uint16_t* __restrict__ res, int res_ld, int act, int M, int N, int ldy) {
    const int n = blockIdx.x * 256 + threadIdx.x;
    if (n >= N) return;
    const float bv = bias ? (bias_f32 ? ((const float*)bias)[n]
                                      : cu::bf16_to_f32(((const uint16_t*)bias)[n]))
                          : 0.0f;
    for (int m = (int)blockIdx.y; m < M; m += (int)gridDim.y) {
        float v = cu::bf16_to_f32(Y[(size_t)m * ldy + n]);
        if (bias) {
            v += bv;
            v = cu::bf16_to_f32(cu::f32_to_bf16(v));
        }
        if (act != ACT_NONE) {
            v = apply_act(v, act);
            v = cu::bf16_to_f32(cu::f32_to_bf16(v));
        }
        if (res) v += cu::bf16_to_f32(res[(size_t)m * res_ld + n]);
        Y[(size_t)m * ldy + n] = cu::f32_to_bf16(v);
    }
}

template <bool IS_F16>
int gemm_plain_run(const RadArgs* a, RadStream stream) {
    if (!a || a->n_t < 3) return RAD_E_INVAL;
    const RadTensor* A = &a->t[0];
    const RadTensor* B = &a->t[1];
    const RadTensor* Y = &a->t[2];
    const uint32_t want_dt = IS_F16 ? RAD_F16 : RAD_BF16;
    if (A->dtype != want_dt || B->dtype != want_dt || Y->dtype != want_dt) return RAD_E_DTYPE;

    const long long N = cu_geti_or(a, "N", cu_dim(B, 0));
    const long long K = cu_geti_or(a, "K", cu_dim(B, (int)B->rank - 1));
    if (N <= 0 || K <= 0) return RAD_OK;

    long long arows = 0, brows = 0, yrows = 0;
    const long long lda = cu_rows_pitch(A, K, &arows);
    const long long ldb = cu_rows_pitch(B, K, &brows);
    const long long ldy = cu_rows_pitch(Y, N, &yrows);
    if (lda < K || ldb < K || ldy < N) return RAD_E_STRIDE;
    const long long param_M = cu_geti_or(a, "M", arows);
    const long long M = (param_M > 0 && param_M <= arows && param_M <= yrows) ? param_M : arows;
    if (M <= 0) return RAD_OK;
    if (arows < M || brows < N || yrows < M) return RAD_E_SHAPE;

    const cudaStream_t st = reinterpret_cast<cudaStream_t>(stream);
    /* Prefill / batched M > 8: use dynamic cuBLAS Tensor Cores when available. */
    if (M > 8 && rad_cu_cublas_available()) {
        const int rc = IS_F16
            ? rad_cu_cublas_gemm_f16(A->data, (int)lda, B->data, (int)ldb, Y->data, (int)ldy,
                                     (int)M, (int)N, (int)K, st)
            : rad_cu_cublas_gemm_bf16(A->data, (int)lda, B->data, (int)ldb, Y->data, (int)ldy,
                                      (int)M, (int)N, (int)K, st);
        if (rc == RAD_OK) return RAD_OK;
        (void)cudaGetLastError();
    }

    if (M <= 8) {
        const unsigned grid = (unsigned)((N + 7) / 8);
        if (M == 1)
            cu::launch_pdl(gemm_decode_kernel<IS_F16, 1>, dim3(grid), dim3(256), 0, st,
                           (const uint16_t*)A->data, (const uint16_t*)B->data, (uint16_t*)Y->data,
                           (int)M, (int)N, (int)K, (int)lda, (int)ldb, (int)ldy, 0);
        else if (M <= 4)
            cu::launch_pdl(gemm_decode_kernel<IS_F16, 4>, dim3(grid), dim3(256), 0, st,
                           (const uint16_t*)A->data, (const uint16_t*)B->data, (uint16_t*)Y->data,
                           (int)M, (int)N, (int)K, (int)lda, (int)ldb, (int)ldy, 0);
        else
            cu::launch_pdl(gemm_decode_kernel<IS_F16, 8>, dim3(grid), dim3(256), 0, st,
                           (const uint16_t*)A->data, (const uint16_t*)B->data, (uint16_t*)Y->data,
                           (int)M, (int)N, (int)K, (int)lda, (int)ldb, (int)ldy, 0);
    } else {
        const dim3 grid((unsigned)((N + kTn - 1) / kTn), (unsigned)((M + kTm - 1) / kTm));
        gemm_tiled_kernel<IS_F16, false><<<grid, 256, 0, st>>>(
            (const uint16_t*)A->data, (const uint16_t*)B->data, (uint16_t*)Y->data,
            nullptr, 0, nullptr, 0, ACT_NONE, (int)M, (int)N, (int)K, (int)lda, (int)ldb, (int)ldy);
    }
    return cudaGetLastError() == cudaSuccess ? RAD_OK : RAD_E_DEVICE;
}

}  // namespace

extern "C" int cu_rad_gemm_bf16(const RadArgs* a, RadStream stream) {
    return gemm_plain_run<false>(a, stream);
}

extern "C" int cu_rad_gemm_f16(const RadArgs* a, RadStream stream) {
    return gemm_plain_run<true>(a, stream);
}

extern "C" int cu_rad_gemm_nt_bias(const RadArgs* a, RadStream stream) {
    if (!a || a->n_t < 5) return RAD_E_INVAL;
    const RadTensor* A    = &a->t[0];
    const RadTensor* B    = &a->t[1];
    const RadTensor* Bias = cu_opt(a, 2);
    const RadTensor* Res  = cu_opt(a, 3);
    const RadTensor* Y    = &a->t[4];
    if (!cu_is_bf16(A) || !cu_is_bf16(B) || !cu_is_bf16(Y)) return RAD_E_DTYPE;

    int bias_f32 = 0;
    if (Bias && Bias->data) {
        if (Bias->dtype == RAD_F32) bias_f32 = 1;
        else if (Bias->dtype != RAD_BF16) return RAD_E_DTYPE;
    }
    if (Res && Res->data && !cu_is_bf16(Res)) return RAD_E_DTYPE;

    int act = ACT_NONE;
    if (const char* s = cu_gets(a, "act")) {
        if (std::strcmp(s, "none") == 0)           act = ACT_NONE;
        else if (std::strcmp(s, "gelu") == 0)      act = ACT_GELU;
        else if (std::strcmp(s, "gelu_tanh") == 0) act = ACT_GELU_TANH;
        else return RAD_E_UNSUPPORTED;
    }

    const long long N = cu_geti_or(a, "N", cu_dim(B, 0));
    const long long K = cu_geti_or(a, "K", cu_dim(B, (int)B->rank - 1));
    if (N <= 0 || K <= 0) return RAD_OK;

    long long arows = 0, brows = 0, yrows = 0, rrows = 0;
    const long long lda = cu_rows_pitch(A, K, &arows);
    const long long ldb = cu_rows_pitch(B, K, &brows);
    const long long ldy = cu_rows_pitch(Y, N, &yrows);
    if (lda < K || ldb < K || ldy < N) return RAD_E_STRIDE;
    const long long param_M = cu_geti_or(a, "M", arows);
    const long long M = (param_M > 0 && param_M <= arows && param_M <= yrows) ? param_M : arows;
    if (M <= 0) return RAD_OK;
    if (arows < M || brows < N || yrows < M) return RAD_E_SHAPE;

    long long res_ld = 0;
    const uint16_t* res_p = nullptr;
    if (Res && Res->data) {
        res_ld = cu_rows_pitch(Res, N, &rrows);
        if (res_ld < N || rrows < M) return RAD_E_SHAPE;
        res_p = (const uint16_t*)Res->data;
    }

    const cudaStream_t st = reinterpret_cast<cudaStream_t>(stream);
    const bool alias = res_p && (res_p == (const uint16_t*)Y->data);

    /* Fast path: when res does not alias Y, use cuBLAS (M > 8) or coalesced decode GEMV (M <= 8) + epilogue. */
    const bool need_epi = (Bias && Bias->data) || act != ACT_NONE || res_p;
    if (!alias && M <= 8) {
        const unsigned grid = (unsigned)((N + 7) / 8);
        if (M == 1)
            cu::launch_pdl(gemm_decode_kernel<false, 1>, dim3(grid), dim3(256), 0, st,
                           (const uint16_t*)A->data, (const uint16_t*)B->data, (uint16_t*)Y->data,
                           (int)M, (int)N, (int)K, (int)lda, (int)ldb, (int)ldy, 0);
        else if (M <= 4)
            cu::launch_pdl(gemm_decode_kernel<false, 4>, dim3(grid), dim3(256), 0, st,
                           (const uint16_t*)A->data, (const uint16_t*)B->data, (uint16_t*)Y->data,
                           (int)M, (int)N, (int)K, (int)lda, (int)ldb, (int)ldy, 0);
        else
            cu::launch_pdl(gemm_decode_kernel<false, 8>, dim3(grid), dim3(256), 0, st,
                           (const uint16_t*)A->data, (const uint16_t*)B->data, (uint16_t*)Y->data,
                           (int)M, (int)N, (int)K, (int)lda, (int)ldb, (int)ldy, 0);
        if (need_epi) {
            const dim3 eg((unsigned)((N + 255) / 256), (unsigned)M);
            gemm_bias_epilogue_kernel<<<eg, 256, 0, st>>>(
                (uint16_t*)Y->data, (Bias && Bias->data) ? Bias->data : nullptr, bias_f32,
                res_p, (int)res_ld, act, (int)M, (int)N, (int)ldy);
        }
        return cudaGetLastError() == cudaSuccess ? RAD_OK : RAD_E_DEVICE;
    }
    if (M > 8 && rad_cu_cublas_available() && (!alias || (act == ACT_NONE && res_ld == ldy))) {
        const float beta = alias ? 1.0f : 0.0f;
        if (rad_cu_cublas_gemm_bf16_beta(A->data, (int)lda, B->data, (int)ldb, Y->data, (int)ldy,
                                         (int)M, (int)N, (int)K, beta, st) == RAD_OK) {
            const bool post_epi = alias ? (Bias && Bias->data) : need_epi;
            if (post_epi) {
                const unsigned gy = (unsigned)(M < 65535 ? M : 65535);
                const dim3 eg((unsigned)((N + 255) / 256), gy);
                gemm_bias_epilogue_kernel<<<eg, 256, 0, st>>>(
                    (uint16_t*)Y->data, (Bias && Bias->data) ? Bias->data : nullptr, bias_f32,
                    alias ? nullptr : res_p, (int)res_ld, alias ? ACT_NONE : act,
                    (int)M, (int)N, (int)ldy);
                return cudaGetLastError() == cudaSuccess ? RAD_OK : RAD_E_DEVICE;
            }
            return RAD_OK;
        }
        (void)cudaGetLastError();
    }

    const dim3 grid((unsigned)((N + kTn - 1) / kTn), (unsigned)((M + kTm - 1) / kTm));
    gemm_tiled_kernel<false, true><<<grid, 256, 0, st>>>(
        (const uint16_t*)A->data, (const uint16_t*)B->data, (uint16_t*)Y->data,
        (Bias && Bias->data) ? Bias->data : nullptr, bias_f32, res_p, (int)res_ld, act,
        (int)M, (int)N, (int)K, (int)lda, (int)ldb, (int)ldy);
    return cudaGetLastError() == cudaSuccess ? RAD_OK : RAD_E_DEVICE;
}

/* ================================================================== gemm_nt_f32
 * Y[M, N] (f32) = A[M, K] (bf16) * B[N, K]^T (f32 or bf16). Used by MoE routers & gating heads.
 * Uses cuBLAS BF16->F32 TC for prefill when w_dtype=bf16, and PDL2 warp-per-row GEMV otherwise. */
namespace {

using namespace cu;

template <bool W_BF16, int MT>
__global__ __launch_bounds__(256) void gemm_nt_f32_wpr_kernel(
    const uint16_t* __restrict__ A, const void* __restrict__ B, float* __restrict__ Y,
    int M, int N, int K, int lda, int ldb, int ldy) {
    const int tid  = (int)threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int n    = (int)blockIdx.x * 8 + warp;
    const int m0   = (int)blockIdx.y * MT;
    if (n >= N || m0 >= M) return;

    pdl_wait();

    float acc[MT];
#pragma unroll
    for (int m = 0; m < MT; ++m) acc[m] = 0.0f;

    const int m_lim = (M - m0 < MT) ? (M - m0) : MT;
    if constexpr (W_BF16) {
        const uint16_t* brow = reinterpret_cast<const uint16_t*>(B) + (size_t)n * ldb;
        for (int k = lane; k < K; k += 32) {
            const float bv = bf16_to_f32(brow[k]);
#pragma unroll
            for (int m = 0; m < MT; ++m)
                if (m < m_lim)
                    acc[m] = fmaf(bf16_to_f32(A[(size_t)(m0 + m) * lda + k]), bv, acc[m]);
        }
    } else {
        const float* brow = reinterpret_cast<const float*>(B) + (size_t)n * ldb;
        for (int k = lane; k < K; k += 32) {
            const float bv = brow[k];
#pragma unroll
            for (int m = 0; m < MT; ++m)
                if (m < m_lim)
                    acc[m] = fmaf(bf16_to_f32(A[(size_t)(m0 + m) * lda + k]), bv, acc[m]);
        }
    }

#pragma unroll
    for (int m = 0; m < MT; ++m) acc[m] = wave_sum(acc[m]);

    pdl_launch_dependents();
    if (lane == 0) {
#pragma unroll
        for (int m = 0; m < MT; ++m)
            if (m < m_lim) Y[(size_t)(m0 + m) * ldy + n] = acc[m];
    }
}

}  // namespace

extern "C" int cu_rad_gemm_nt_f32(const RadArgs* a, RadStream stream) {
    if (!a || a->n_t < 3) return RAD_E_INVAL;
    const RadTensor *A = &a->t[0], *B = &a->t[1], *Y = &a->t[2];
    if (!A->data || !B->data || !Y->data) return RAD_E_INVAL;
    const char* wd = cu_gets(a, "w_dtype");
    bool w_bf16 = (B->dtype == RAD_BF16);
    if (wd) {
        if (std::strcmp(wd, "bf16") == 0) w_bf16 = true;
        else if (std::strcmp(wd, "f32") == 0) w_bf16 = false;
        else return RAD_E_DTYPE;
    }
    if (A->dtype != RAD_BF16 || Y->dtype != RAD_F32 ||
        B->dtype != (w_bf16 ? RAD_BF16 : RAD_F32))
        return RAD_E_DTYPE;

    const long long N = cu_geti_or(a, "N", cu_dim(B, 0));
    const long long K = cu_geti_or(a, "K", cu_dim(B, (int)B->rank - 1));
    if (N <= 0 || K <= 0) return RAD_OK;

    long long arows = 0, brows = 0, yrows = 0;
    const long long lda = cu_rows_pitch(A, K, &arows);
    const long long ldb = cu_rows_pitch(B, K, &brows);
    const long long ldy = cu_rows_pitch(Y, N, &yrows);
    if (lda < K || ldb < K || ldy < N) return RAD_E_STRIDE;
    const long long param_M = cu_geti_or(a, "M", arows);
    const long long M = (param_M > 0 && param_M <= arows && param_M <= yrows) ? param_M : arows;
    if (M <= 0) return RAD_OK;
    if (arows < M || brows < N || yrows < M) return RAD_E_SHAPE;

    const cudaStream_t st = reinterpret_cast<cudaStream_t>(stream);
    if (w_bf16 && M > 8 && rad_cu_cublas_available()) {
        if (rad_cu_cublas_gemm_bf16_f32(A->data, (int)lda, B->data, (int)ldb,
                                        (float*)Y->data, (int)ldy,
                                        (int)M, (int)N, (int)K, st) == RAD_OK)
            return RAD_OK;
        (void)cudaGetLastError();
    }

    const unsigned gx = (unsigned)((N + 7) / 8);
    if (M == 1) {
        if (w_bf16)
            cu::launch_pdl(gemm_nt_f32_wpr_kernel<true, 1>, dim3(gx, 1), dim3(256), 0, st,
                           (const uint16_t*)A->data, B->data, (float*)Y->data,
                           (int)M, (int)N, (int)K, (int)lda, (int)ldb, (int)ldy);
        else
            cu::launch_pdl(gemm_nt_f32_wpr_kernel<false, 1>, dim3(gx, 1), dim3(256), 0, st,
                           (const uint16_t*)A->data, B->data, (float*)Y->data,
                           (int)M, (int)N, (int)K, (int)lda, (int)ldb, (int)ldy);
    } else if (M <= 4) {
        const unsigned gy = (unsigned)((M + 3) / 4);
        if (w_bf16)
            cu::launch_pdl(gemm_nt_f32_wpr_kernel<true, 4>, dim3(gx, gy), dim3(256), 0, st,
                           (const uint16_t*)A->data, B->data, (float*)Y->data,
                           (int)M, (int)N, (int)K, (int)lda, (int)ldb, (int)ldy);
        else
            cu::launch_pdl(gemm_nt_f32_wpr_kernel<false, 4>, dim3(gx, gy), dim3(256), 0, st,
                           (const uint16_t*)A->data, B->data, (float*)Y->data,
                           (int)M, (int)N, (int)K, (int)lda, (int)ldb, (int)ldy);
    } else {
        const unsigned gy = (unsigned)((M + 7) / 8);
        if (w_bf16)
            cu::launch_pdl(gemm_nt_f32_wpr_kernel<true, 8>, dim3(gx, gy), dim3(256), 0, st,
                           (const uint16_t*)A->data, B->data, (float*)Y->data,
                           (int)M, (int)N, (int)K, (int)lda, (int)ldb, (int)ldy);
        else
            cu::launch_pdl(gemm_nt_f32_wpr_kernel<false, 8>, dim3(gx, gy), dim3(256), 0, st,
                           (const uint16_t*)A->data, B->data, (float*)Y->data,
                           (int)M, (int)N, (int)K, (int)lda, (int)ldb, (int)ldy);
    }
    return cudaGetLastError() == cudaSuccess ? RAD_OK : RAD_E_DEVICE;
}
