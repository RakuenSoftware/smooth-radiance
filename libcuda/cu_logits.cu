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
    if (v >= NV) return;

    const uint16_t* hrow = H + (size_t)v * ldb;
    float acc[MT];
#pragma unroll
    for (int r = 0; r < MT; ++r) acc[r] = 0.0f;

    const int K8 = K & ~7;
    const bool vec_ok = (((uintptr_t)hrow & 15u) == 0) && (((uintptr_t)X & 15u) == 0) &&
                        ((lda & 7) == 0);
    if (vec_ok) {
        const uint4* hv = reinterpret_cast<const uint4*>(hrow);
        for (int k8 = lane; k8 < (K8 >> 3); k8 += 32) {
            const uint4 w4 = hv[k8];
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
        const float sum = cu::wave_sum(acc[r]);
        if (lane == 0) LG[(size_t)(m0 + r) * ldy + v] = sum;
    }
}

/* int8 lm_head (r4d.i8lm.r128): row = [int8 codes (K bytes) | bf16 scales (K/128 * 2 bytes)].
 * Each warp handles one vocab row, 32 lanes walk 4 elements per lane per 128-group. */
template <int MT>
__global__ __launch_bounds__(256) void logits_i8_kernel(
    const uint16_t* __restrict__ X, const uint8_t* __restrict__ H, float* __restrict__ LG,
    int M, int NV, int K, int lda, int h_row_bytes, int ldy, int m0) {
    constexpr int kWarps = 8;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int v = blockIdx.x * kWarps + warp;
    if (v >= NV) return;

    const uint8_t* row = H + (size_t)v * h_row_bytes;
    const int8_t* codes = reinterpret_cast<const int8_t*>(row);
    const uint16_t* scales = reinterpret_cast<const uint16_t*>(row + K);
    const int ng = K >> 7;

    float acc[MT];
#pragma unroll
    for (int r = 0; r < MT; ++r) acc[r] = 0.0f;

    for (int g = 0; g < ng; ++g) {
        const float sc = cu::bf16_to_f32(scales[g]);
        const int base = (g << 7) + (lane << 2);
        const uint32_t w4 = *reinterpret_cast<const uint32_t*>(codes + base);
        const float w0 = (float)(int8_t)(w4 & 0xffu) * sc;
        const float w1 = (float)(int8_t)((w4 >> 8) & 0xffu) * sc;
        const float w2 = (float)(int8_t)((w4 >> 16) & 0xffu) * sc;
        const float w3 = (float)(int8_t)((w4 >> 24) & 0xffu) * sc;
#pragma unroll
        for (int r = 0; r < MT; ++r) {
            if (m0 + r >= M) break;
            const uint16_t* xr = X + (size_t)(m0 + r) * lda + base;
            acc[r] += cu::bf16_to_f32(xr[0]) * w0;
            acc[r] += cu::bf16_to_f32(xr[1]) * w1;
            acc[r] += cu::bf16_to_f32(xr[2]) * w2;
            acc[r] += cu::bf16_to_f32(xr[3]) * w3;
        }
    }

#pragma unroll
    for (int r = 0; r < MT; ++r) {
        if (m0 + r >= M) break;
        const float sum = cu::wave_sum(acc[r]);
        if (lane == 0) LG[(size_t)(m0 + r) * ldy + v] = sum;
    }
}

}  // namespace

extern "C" int cu_rad_logits_gemm_bf16(const RadArgs* a, RadStream stream) {
    if (!a || a->n_t < 3) return RAD_E_INVAL;
    const RadTensor* X  = &a->t[0];
    const RadTensor* H  = &a->t[1];
    const RadTensor* LG = &a->t[2];
    if (!cu_is_bf16(X) || !cu_is_bf16(H) || LG->dtype != RAD_F32) return RAD_E_DTYPE;

    const long long M  = cu_geti_or(a, "M", cu_dim(X, 0));
    const long long NV = cu_geti_or(a, "n_vocab", cu_dim(H, 0));
    const long long K  = cu_geti_or(a, "n_embd", cu_dim(H, (int)H->rank - 1));
    if (M <= 0 || NV <= 0 || K <= 0) return RAD_OK;

    long long xrows = 0, hrows = 0, lrows = 0;
    const long long lda = cu_rows_pitch(X, K, &xrows);
    const long long ldb = cu_rows_pitch(H, K, &hrows);
    const long long ldy = cu_rows_pitch(LG, NV, &lrows);
    if (lda < K || ldb < K || ldy < NV) return RAD_E_STRIDE;
    if (xrows < M || hrows < NV || lrows < M) return RAD_E_SHAPE;

    const cudaStream_t st = reinterpret_cast<cudaStream_t>(stream);
    if (M > 8 && rad_cu_cublas_available()) {
        if (rad_cu_cublas_gemm_bf16_f32(X->data, (int)lda, H->data, (int)ldb, (float*)LG->data,
                                        (int)ldy, (int)M, (int)NV, (int)K, st) == RAD_OK)
            return RAD_OK;
    }

    const unsigned grid = (unsigned)((NV + 7) / 8);
    for (long long mb = 0; mb < M; mb += 8) {
        const long long rem = M - mb;
        if (rem <= 1)
            logits_bf16_kernel<1><<<grid, 256, 0, st>>>(
                (const uint16_t*)X->data, (const uint16_t*)H->data, (float*)LG->data,
                (int)M, (int)NV, (int)K, (int)lda, (int)ldb, (int)ldy, (int)mb);
        else if (rem <= 4)
            logits_bf16_kernel<4><<<grid, 256, 0, st>>>(
                (const uint16_t*)X->data, (const uint16_t*)H->data, (float*)LG->data,
                (int)M, (int)NV, (int)K, (int)lda, (int)ldb, (int)ldy, (int)mb);
        else
            logits_bf16_kernel<8><<<grid, 256, 0, st>>>(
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

    const long long M  = cu_geti_or(a, "M", cu_dim(X, 0));
    const long long NV = cu_geti_or(a, "n_vocab", cu_dim(H, 0));
    const long long K  = cu_geti_or(a, "n_embd", 0);
    if (M <= 0 || NV <= 0 || K <= 0) return RAD_OK;
    if ((K % cu_lm::kScaleGroup) != 0) return RAD_E_SHAPE;

    const long long h_rb = cu_lm::row_bytes(K);
    if (H->rank != 2 || H->shape[0] < NV || H->shape[1] < h_rb) return RAD_E_SHAPE;

    long long xrows = 0, lrows = 0;
    const long long lda = cu_rows_pitch(X, K, &xrows);
    const long long ldy = cu_rows_pitch(LG, NV, &lrows);
    if (lda < K || ldy < NV) return RAD_E_STRIDE;
    if (xrows < M || lrows < M) return RAD_E_SHAPE;

    const cudaStream_t st = reinterpret_cast<cudaStream_t>(stream);
    const unsigned grid = (unsigned)((NV + 7) / 8);
    for (long long mb = 0; mb < M; mb += 8) {
        const long long rem = M - mb;
        if (rem <= 1)
            logits_i8_kernel<1><<<grid, 256, 0, st>>>(
                (const uint16_t*)X->data, (const uint8_t*)H->data, (float*)LG->data,
                (int)M, (int)NV, (int)K, (int)lda, (int)h_rb, (int)ldy, (int)mb);
        else if (rem <= 4)
            logits_i8_kernel<4><<<grid, 256, 0, st>>>(
                (const uint16_t*)X->data, (const uint8_t*)H->data, (float*)LG->data,
                (int)M, (int)NV, (int)K, (int)lda, (int)h_rb, (int)ldy, (int)mb);
        else
            logits_i8_kernel<8><<<grid, 256, 0, st>>>(
                (const uint16_t*)X->data, (const uint8_t*)H->data, (float*)LG->data,
                (int)M, (int)NV, (int)K, (int)lda, (int)h_rb, (int)ldy, (int)mb);
    }
    return cudaGetLastError() == cudaSuccess ? RAD_OK : RAD_E_DEVICE;
}
