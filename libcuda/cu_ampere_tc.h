// SPDX-License-Identifier: Apache-2.0
/* cu_ampere_tc.h -- Declarations for Ampere sm_80/sm_86 FP8 & MXFP4 FP16-Tensor-Core kernels.
 *
 * Adapted from dunkman/Basalt-Ampere (MIT/Apache-2.0). Compiled into a dedicated sm_80+ object
 * unit (cu_ampere_tc.cu) when RAD_CUDA_ARCHITECTURES includes an arch >= 80. Unpacks E4M3 and
 * E2M1 to exact FP16 in SMEM/registers and executes mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32,
 * giving RTX 30-series / A100 10-20x prefill speedup over scalar FP32 fallbacks.
 */
#ifndef CU_AMPERE_TC_H
#define CU_AMPERE_TC_H

#include <cuda_runtime.h>
#include <stdint.h>

#ifdef CU_HAVE_SM80

int cu_amp_launch_gemm_fp8a8(
    cudaStream_t cs,
    const uint8_t* A, const float* AS, const uint8_t* B,
    const void* BS, uint32_t bs_dt, int bs_rblk, uint16_t* Y,
    int M, int N, int K, int G, int a_ld, int b_ld, int y_ld, int as_ld, int bs_ld);

int cu_amp_launch_gemm_mxfp8a8(
    cudaStream_t cs,
    const uint8_t* A, const void* AS, uint32_t as_dt, int a_grp,
    const uint8_t* B, const uint8_t* BS, uint16_t* Y,
    int M, int N, int K, int a_ld, int b_ld, int y_ld, int as_ld, int bs_ld);

int cu_amp_launch_gemm_mxfp4a8(
    cudaStream_t cs,
    const void* A, uint32_t a_dt, const float* AS, int a_grp,
    const uint8_t* B, const uint8_t* BS, uint16_t* Y,
    int M, int N, int K, int a_ld, int b_row_bytes, int y_ld, int as_ld, int bs_ld);

int cu_amp_launch_moe_gemm_fp8a8(
    cudaStream_t cs,
    const uint8_t* A, const float* AS, int a_grp,
    const uint8_t* W0, const void* WS0, uint32_t ws0_dt, int ws0_rblk,
    const uint8_t* W1, const void* WS1, uint32_t ws1_dt, int ws1_rblk,
    const int32_t* sorted_tok, const int32_t* expert_off,
    uint16_t* Y, int T, int AR, int N, int N0, int N1, int K0, int K1,
    int parts, int n_expert, int top_k, int sorted_a,
    int64_t a_ld, int64_t as_ld, int64_t w0_es, int64_t w0_rs, int64_t ws0_es, int64_t ws0_rs,
    int64_t w1_es, int64_t w1_rs, int64_t ws1_es, int64_t ws1_rs, int64_t y_ld);

int cu_amp_launch_moe_gemm_mxfp8a8(
    cudaStream_t cs,
    const uint8_t* A, const float* AS, int a_grp,
    const uint8_t* W0, const uint8_t* WS0,
    const uint8_t* W1, const uint8_t* WS1,
    const int32_t* sorted_tok, const int32_t* expert_off,
    uint16_t* Y, int T, int AR, int N, int N0, int N1, int K0, int K1,
    int parts, int n_expert, int top_k, int sorted_a,
    int64_t a_ld, int64_t as_ld, int64_t w0_es, int64_t w0_rs, int64_t ws0_es, int64_t ws0_rs,
    int64_t w1_es, int64_t w1_rs, int64_t ws1_es, int64_t ws1_rs, int64_t y_ld);

int cu_amp_launch_moe_gemm_mxfp4a8(
    cudaStream_t cs,
    const void* A, uint32_t a_dt, const float* AS, int a_grp,
    const uint8_t* W0, const uint8_t* WS0,
    const uint8_t* W1, const uint8_t* WS1,
    const int32_t* sorted_tok, const int32_t* expert_off,
    uint16_t* Y, int T, int AR, int N, int N0, int N1, int K0, int K1,
    int parts, int n_expert, int top_k, int sorted_a,
    int64_t a_ld, int64_t as_ld, int64_t w0_es, int64_t w0_rs, int64_t ws0_es, int64_t ws0_rs,
    int64_t w1_es, int64_t w1_rs, int64_t ws1_es, int64_t ws1_rs, int64_t y_ld);

#endif /* CU_HAVE_SM80 */
#endif /* CU_AMPERE_TC_H */
