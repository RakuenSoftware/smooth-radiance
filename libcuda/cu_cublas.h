// SPDX-License-Identifier: Apache-2.0
/* cu_cublas.h -- dynamic runtime loader and per-device handle cache for cuBLAS / cuBLASLt.
 *
 * Adapted from Basalt (https://github.com/jesdga95/basalt, src/platform/cublas_library.cpp,
 * MIT License, Copyright (c) 2026 Jesus Gulfo).
 *
 * libcuda never links libcublas.so directly: symbols are resolved lazily via dlopen() so the
 * plugin loads cleanly even if cuBLAS is in a non-standard toolkit directory and degrades
 * gracefully to custom CUDA kernels if cuBLAS is unavailable.
 */
#ifndef CU_CUBLAS_H
#define CU_CUBLAS_H

#include <cublasLt.h>
#include <cublas_v2.h>
#include <cuda_runtime.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Returns 1 if cuBLAS/cuBLASLt loaded successfully, 0 otherwise. */
int rad_cu_cublas_available(void);

/* Eagerly initializes the cached cuBLAS handle on the current CUDA device (outside stream
 * capture) so Pass 1 CUDA Graph recording does not fall back off cuBLAS. */
void rad_cu_cublas_warm(void);

/* Releases cached cuBLAS handles (called from rad_plugin_close). */
void rad_cu_cublas_shutdown(void);

/* Row-major Y[M, N] = A[M, K] * B[N, K]^T with FP32 accumulation via cuBLAS.
 * Returns 0 on success, negative RAD_E_* on failure. */
int rad_cu_cublas_gemm_bf16(const void* A, int lda, const void* B, int ldb, void* Y, int ldy,
                            int M, int N, int K, cudaStream_t stream);
int rad_cu_cublas_gemm_bf16_beta(const void* A, int lda, const void* B, int ldb, void* Y, int ldy,
                                 int M, int N, int K, float beta, cudaStream_t stream);
int rad_cu_cublas_gemm_f16(const void* A, int lda, const void* B, int ldb, void* Y, int ldy,
                           int M, int N, int K, cudaStream_t stream);
int rad_cu_cublas_gemm_bf16_f32(const void* A, int lda, const void* B, int ldb, float* Y, int ldy,
                                int M, int N, int K, cudaStream_t stream);
int rad_cu_cublas_gemm_f32(const void* A, int lda, const void* B, int ldb, float* Y, int ldy,
                           int M, int N, int K, cudaStream_t stream);

#ifdef __cplusplus
}
#endif

#endif /* CU_CUBLAS_H */
