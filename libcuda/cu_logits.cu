// SPDX-License-Identifier: Apache-2.0
/* cu_logits.cu -- LM-head logits_gemm (BF16 and int8 r4d.i8lm.r128) for NVIDIA GPUs.
 *
 * BF16 decode (M <= 8): coalesced warp-per-row GEMV adapted from Basalt's bf16_gemv.cu.
 * BF16 prefill (M > 8): dynamic cuBLAS cublasGemmEx (BF16 x BF16 -> F32).
 * INT8 (r4d.i8lm.r128): per-128-group bf16-scaled int8 codes, FP32 accumulation matching libref.
 */
#include "cu_args.h"
#include "cu_common.h"
#include "cu_cublas.h"
#include "cu_pdl.h"
#include "cu_plugin.h"

namespace {

template <int MT>
__global__ __launch_bounds__(256) void logits_bf16_kernel(
    const uint16_t* __restrict__ X, const uint16_t* __restrict__ H, float* __restrict__ LG,
    int M, int NV, int K, int lda, int ldb, int ldy, int m0) {
    constexpr int kWarps = 8;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int v = blockIdx.x * kWarps + warp;
    const bool live = (v < NV);
    const uint16_t* hrow = live ? (H + (size_t)v * ldb) : H;
    const int K8 = K & ~7;
    const bool vec_ok = live && (((uintptr_t)hrow & 15u) == 0) && (((uintptr_t)X & 15u) == 0) &&
                        ((lda & 7) == 0);
    uint4 pre_w4 = make_uint4(0u, 0u, 0u, 0u);
    if (vec_ok && lane < (K8 >> 3)) {
        pre_w4 = cu::ld_cs_u4(reinterpret_cast<const uint4*>(hrow) + lane);
    }
    cu::pdl_wait();
    if (!live) {
        cu::pdl_launch_dependents();
        return;
    }

    float acc[MT];
#pragma unroll
    for (int r = 0; r < MT; ++r) acc[r] = 0.0f;

    if (vec_ok) {
        const uint4* hv = reinterpret_cast<const uint4*>(hrow);
        for (int k8 = lane; k8 < (K8 >> 3); k8 += 32) {
            const uint4 w4 = (k8 == lane) ? pre_w4 : cu::ld_cs_u4(hv + k8);
            const uint32_t ww[4] = { w4.x, w4.y, w4.z, w4.w };
            float wf[8];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                wf[2 * j]     = cu::bf16_to_f32(ww[j] & 0xffffu);
                wf[2 * j + 1] = cu::bf16_to_f32(ww[j] >> 16);
            }
#pragma unroll
            for (int r = 0; r < MT; ++r) {
                if (m0 + r >= M) break;
                const uint4 a4 = reinterpret_cast<const uint4*>(X + (size_t)(m0 + r) * lda)[k8];
                const uint32_t aa[4] = { a4.x, a4.y, a4.z, a4.w };
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    acc[r] += cu::bf16_to_f32(aa[j] & 0xffffu) * wf[2 * j];
                    acc[r] += cu::bf16_to_f32(aa[j] >> 16)     * wf[2 * j + 1];
                }
            }
        }
        for (int k = K8 + lane; k < K; k += 32) {
            const float wf = cu::bf16_to_f32(hrow[k]);
#pragma unroll
            for (int r = 0; r < MT; ++r) {
                if (m0 + r >= M) break;
                acc[r] += cu::bf16_to_f32(X[(size_t)(m0 + r) * lda + k]) * wf;
            }
        }
    } else {
        for (int k = lane; k < K; k += 32) {
            const float wf = cu::bf16_to_f32(hrow[k]);
#pragma unroll
            for (int r = 0; r < MT; ++r) {
                if (m0 + r >= M) break;
                acc[r] += cu::bf16_to_f32(X[(size_t)(m0 + r) * lda + k]) * wf;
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
            LG[(size_t)(m0 + r) * ldy + v] = acc[r];
        }
    }
}

/* int8 lm_head (r4d.i8lm.r128): row = [int8 codes (K bytes) | bf16 scales (K/128 * 2 bytes)].
 * Vectorized 16B streaming loads (8 lanes per 128-group = 4 rows/warp, 16 rows/CTA) + PDL2. */
template <int MT>
__global__ __launch_bounds__(128) void logits_i8_kernel(
    const uint16_t* __restrict__ X, const uint8_t* __restrict__ H, float* __restrict__ LG,
    int M, int NV, int K, int lda, int h_row_bytes, int ldy, int m0) {
    constexpr int kKL = 8;
    const int tid  = (int)threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int wr   = lane / kKL;
    const int kl   = lane & (kKL - 1);
    const int v    = (int)blockIdx.x * 16 + warp * 4 + wr;
    const bool live = (v < NV);
    const int ng = K >> 7;

    const uint8_t* row = live ? (H + (size_t)v * h_row_bytes) : H;
    const int8_t* codes = reinterpret_cast<const int8_t*>(row);
    const uint16_t* scales = reinterpret_cast<const uint16_t*>(row + K);

    /* Basalt PDL2: prefetch first 16B of int8 head weights BEFORE pdl_wait(). */
    uint4 pre_w = make_uint4(0u, 0u, 0u, 0u);
    if (live && ng > 0) pre_w = cu::ld_cs_u4(codes + kl * 16);
    cu::pdl_wait();

    if (!live) {
        cu::pdl_launch_dependents();
        return;
    }

    float acc[MT];
#pragma unroll
    for (int r = 0; r < MT; ++r) acc[r] = 0.0f;

    const bool x_aln16 = (((uintptr_t)X & 15u) == 0u) && ((lda & 7) == 0);
    for (int g = 0; g < ng; ++g) {
        const float sc = cu::bf16_to_f32(scales[g]);
        const int base = (g << 7) + (kl << 4);
        const uint4 wv = (g == 0) ? pre_w : cu::ld_cs_u4(codes + base);
        const uint32_t ww[4] = { wv.x, wv.y, wv.z, wv.w };
        float wf[16];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const uint32_t u = ww[i];
            wf[4 * i + 0] = (float)(int8_t)(u & 0xFFu) * sc;
            wf[4 * i + 1] = (float)(int8_t)((u >> 8) & 0xFFu) * sc;
            wf[4 * i + 2] = (float)(int8_t)((u >> 16) & 0xFFu) * sc;
            wf[4 * i + 3] = (float)(int8_t)((u >> 24) & 0xFFu) * sc;
        }
#pragma unroll
        for (int r = 0; r < MT; ++r) {
            if (m0 + r >= M) break;
            const uint16_t* xr = X + (size_t)(m0 + r) * lda + base;
            float s = acc[r];
            if (x_aln16) {
                const uint4 x0 = *reinterpret_cast<const uint4*>(xr);
                const uint4 x1 = *reinterpret_cast<const uint4*>(xr + 8);
                const uint32_t xx[8] = { x0.x, x0.y, x0.z, x0.w, x1.x, x1.y, x1.z, x1.w };
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    s = fmaf(cu::bf16_to_f32((uint16_t)(xx[i] & 0xFFFFu)), wf[2 * i + 0], s);
                    s = fmaf(cu::bf16_to_f32((uint16_t)(xx[i] >> 16)),     wf[2 * i + 1], s);
                }
            } else {
#pragma unroll
                for (int i = 0; i < 16; ++i) s = fmaf(cu::bf16_to_f32(xr[i]), wf[i], s);
            }
            acc[r] = s;
        }
    }

#pragma unroll
    for (int r = 0; r < MT; ++r) {
        if (m0 + r >= M) break;
        acc[r] = cu::xor_sum<kKL>(acc[r]);
    }
    cu::pdl_launch_dependents();
    if (kl == 0) {
#pragma unroll
        for (int r = 0; r < MT; ++r) {
            if (m0 + r >= M) break;
            LG[(size_t)(m0 + r) * ldy + v] = acc[r];
        }
    }
}

}  // namespace

extern "C" int cu_rad_logits_gemm_bf16(const RadArgs* a, RadStream stream) {
    if (!a || a->n_t < 3) return RAD_E_INVAL;
    const RadTensor* X  = &a->t[0];
    const RadTensor* H  = &a->t[1];
    const RadTensor* LG = &a->t[2];
    if (!cu_is_bf16(X) || !cu_is_bf16(H) || LG->dtype != RAD_F32) return RAD_E_DTYPE;

    const long long NV = cu_geti_or(a, "n_vocab", cu_dim(H, 0));
    const long long K  = cu_geti_or(a, "n_embd", cu_dim(H, (int)H->rank - 1));
    if (NV <= 0 || K <= 0) return RAD_OK;

    long long xrows = 0, hrows = 0, lrows = 0;
    const long long lda = cu_rows_pitch(X, K, &xrows);
    const long long ldb = cu_rows_pitch(H, K, &hrows);
    const long long ldy = cu_rows_pitch(LG, NV, &lrows);
    if (lda < K || ldb < K || ldy < NV) return RAD_E_STRIDE;
    const long long param_M = cu_geti_or(a, "M", xrows);
    const long long M = (param_M > 0 && param_M <= xrows && param_M <= lrows) ? param_M : xrows;
    if (M <= 0) return RAD_OK;
    if (xrows < M || hrows < NV || lrows < M) return RAD_E_SHAPE;

    const cudaStream_t st = reinterpret_cast<cudaStream_t>(stream);
    if (M > 16 && rad_cu_cublas_available()) {
        if (rad_cu_cublas_gemm_bf16_f32(X->data, (int)lda, H->data, (int)ldb, (float*)LG->data,
                                        (int)ldy, (int)M, (int)NV, (int)K, st) == RAD_OK)
            return RAD_OK;
        (void)cudaGetLastError();
    }

    const unsigned grid = (unsigned)((NV + 7) / 8);
    for (long long mb = 0; mb < M; mb += 8) {
        const long long rem = M - mb;
        if (rem <= 1)
            cu::launch_pdl(logits_bf16_kernel<1>, dim3(grid), dim3(256), 0, st,
                           (const uint16_t*)X->data, (const uint16_t*)H->data, (float*)LG->data,
                           (int)M, (int)NV, (int)K, (int)lda, (int)ldb, (int)ldy, (int)mb);
        else if (rem <= 4)
            cu::launch_pdl(logits_bf16_kernel<4>, dim3(grid), dim3(256), 0, st,
                           (const uint16_t*)X->data, (const uint16_t*)H->data, (float*)LG->data,
                           (int)M, (int)NV, (int)K, (int)lda, (int)ldb, (int)ldy, (int)mb);
        else
            cu::launch_pdl(logits_bf16_kernel<8>, dim3(grid), dim3(256), 0, st,
                           (const uint16_t*)X->data, (const uint16_t*)H->data, (float*)LG->data,
                           (int)M, (int)NV, (int)K, (int)lda, (int)ldb, (int)ldy, (int)mb);
    }
    return cudaGetLastError() == cudaSuccess ? RAD_OK : RAD_E_DEVICE;
}

extern "C" int cu_rad_logits_gemm_i8(const RadArgs* a, RadStream stream) {
    if (!a || a->n_t < 3) return RAD_E_INVAL;
    const RadTensor* X  = &a->t[0];
    const RadTensor* H  = &a->t[1];
    const RadTensor* LG = &a->t[2];
    if (!cu_is_bf16(X) || H->dtype != RAD_I8 || LG->dtype != RAD_F32) return RAD_E_DTYPE;

    const long long NV = cu_geti_or(a, "n_vocab", cu_dim(H, 0));
    const long long K  = cu_geti_or(a, "n_embd", 0);
    if (NV <= 0 || K <= 0) return RAD_OK;
    if ((K % cu_lm::kScaleGroup) != 0) return RAD_E_SHAPE;

    const long long h_rb = cu_lm::row_bytes(K);
    /* core/runtime/ctx.cpp and kbench pass H->shape as logical [n_vocab, n_embd] even though
     * the backing r4d.i8lm.r128 plane has h_rb bytes per row. */
    if (H->rank != 2 || H->shape[0] < NV || H->shape[1] < K) return RAD_E_SHAPE;

    long long xrows = 0, lrows = 0;
    const long long lda = cu_rows_pitch(X, K, &xrows);
    const long long ldy = cu_rows_pitch(LG, NV, &lrows);
    if (lda < K || ldy < NV) return RAD_E_STRIDE;
    const long long param_M = cu_geti_or(a, "M", xrows);
    const long long M = (param_M > 0 && param_M <= xrows && param_M <= lrows) ? param_M : xrows;
    if (M <= 0) return RAD_OK;
    if (xrows < M || lrows < M) return RAD_E_SHAPE;

    const cudaStream_t st = reinterpret_cast<cudaStream_t>(stream);
    const unsigned grid = (unsigned)((NV + 15) / 16);
    for (long long mb = 0; mb < M; mb += 8) {
        const long long rem = M - mb;
        if (rem <= 1)
            cu::launch_pdl(logits_i8_kernel<1>, dim3(grid), dim3(128), 0, st,
                           (const uint16_t*)X->data, (const uint8_t*)H->data, (float*)LG->data,
                           (int)M, (int)NV, (int)K, (int)lda, (int)h_rb, (int)ldy, (int)mb);
        else if (rem <= 4)
            cu::launch_pdl(logits_i8_kernel<4>, dim3(grid), dim3(128), 0, st,
                           (const uint16_t*)X->data, (const uint8_t*)H->data, (float*)LG->data,
                           (int)M, (int)NV, (int)K, (int)lda, (int)h_rb, (int)ldy, (int)mb);
        else
            cu::launch_pdl(logits_i8_kernel<8>, dim3(grid), dim3(128), 0, st,
                           (const uint16_t*)X->data, (const uint8_t*)H->data, (float*)LG->data,
                           (int)M, (int)NV, (int)K, (int)lda, (int)h_rb, (int)ldy, (int)mb);
    }
    return cudaGetLastError() == cudaSuccess ? RAD_OK : RAD_E_DEVICE;
}
