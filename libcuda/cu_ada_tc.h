// SPDX-License-Identifier: Apache-2.0
/* cu_ada_tc.h -- Declarations for Ada Lovelace sm_89 native FP8/MXFP4 Tensor Core kernels.
 *
 * Adapted from KurrynDev13/Basalt-Ada (MIT/Apache-2.0). Compiled into a dedicated sm_89+
 * object unit (cu_ada_tc.cu) when RAD_CUDA_ARCHITECTURES includes an arch >= 89 and nvcc >= 12.1.
 * Callers gate dispatch at runtime on cu::device_cc() >= 89 (below Blackwell sm_120a).
 */
#ifndef CU_ADA_TC_H
#define CU_ADA_TC_H

#include <cuda_runtime.h>
#include <stdint.h>

#ifdef CU_HAVE_SM89

/* Ada sm_89 FP8 (mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32) GEMM:
 *   - M > 16:  128x64 2-stage cp.async + XOR-128B ldmatrix + L2 swizzle (<=49.9 KiB -> 2 CTAs/SM)
 *   - M <= 16: 4-warp split-K FP8 TC decode GEMV (8 rows/CTA, 16B streaming loads) */
int cu_ada_launch_gemm_fp8a8(
    cudaStream_t cs,
    const uint8_t* A, const float* AS, const uint8_t* B,
    const void* BS, uint32_t bs_dt, int bs_rblk, uint16_t* Y,
    int M, int N, int K, int G, int a_ld, int b_ld, int y_ld, int as_ld, int bs_ld);

/* Ada sm_89+ MXFP8 (E4M3 x E4M3 + UE8M0[1x32] -> FP32) GEMM:
 *   - M > 16:  128x64 2-stage cp.async + XOR-128B ldmatrix + native m16n8k32 FP8 TC per 32-block
 *   - M <= 16: 1-warp-per-row 16B streaming decode GEMV with HW cvt.rn.f16x2.e4m3x2 & PDL2 */
int cu_ada_launch_gemm_mxfp8a8(
    cudaStream_t cs,
    const uint8_t* A, const void* AS, uint32_t as_dt, int a_grp,
    const uint8_t* B, const uint8_t* BS, uint16_t* Y,
    int M, int N, int K, int a_ld, int b_ld, int y_ld, int as_ld, int bs_ld);

/* Ada sm_89 MXFP4 (E4M3 x E2M1 + UE8M0 -> FP32) GEMM:
 *   - M > 16 (A=FP8): 128x64 2-stage cp.async + __byte_perm e2m1->e4m3 + FP8 TC (41 KiB -> 2 CTAs/SM)
 *   - M <= 16 (A=FP8 or BF16): vectorized 16B streaming decode GEMV with HW cvt.rn.f16x2.e4m3x2 */
int cu_ada_launch_gemm_mxfp4a8(
    cudaStream_t cs,
    const void* A, uint32_t a_dt, const float* AS, int a_grp,
    const uint8_t* B, const uint8_t* BS, uint16_t* Y,
    int M, int N, int K, int a_ld, int b_row_bytes, int y_ld, int as_ld, int bs_ld);

/* Ada sm_89 / Hopper sm_90 grouped MoE prefill TC GEMM for fp8a8 (group=128, with ws_rblk),
 * mxfp8a8 (group=32), and mxfp4a8 (group=32). */
int cu_ada_launch_moe_gemm_fp8a8(
    cudaStream_t cs,
    const uint8_t* A, const float* AS, int a_grp,
    const uint8_t* W0, const void* WS0, uint32_t ws0_dt, int ws0_rblk,
    const uint8_t* W1, const void* WS1, uint32_t ws1_dt, int ws1_rblk,
    const int32_t* sorted_tok, const int32_t* expert_off,
    uint16_t* Y, int T, int AR, int N, int N0, int N1, int K0, int K1,
    int parts, int n_expert, int top_k, int sorted_a,
    int64_t a_ld, int64_t as_ld, int64_t w0_es, int64_t w0_rs, int64_t ws0_es, int64_t ws0_rs,
    int64_t w1_es, int64_t w1_rs, int64_t ws1_es, int64_t ws1_rs, int64_t y_ld);

int cu_ada_launch_moe_gemm_mxfp8a8(
    cudaStream_t cs,
    const uint8_t* A, const float* AS, int a_grp,
    const uint8_t* W0, const uint8_t* WS0,
    const uint8_t* W1, const uint8_t* WS1,
    const int32_t* sorted_tok, const int32_t* expert_off,
    uint16_t* Y, int T, int AR, int N, int N0, int N1, int K0, int K1,
    int parts, int n_expert, int top_k, int sorted_a,
    int64_t a_ld, int64_t as_ld, int64_t w0_es, int64_t w0_rs, int64_t ws0_es, int64_t ws0_rs,
    int64_t w1_es, int64_t w1_rs, int64_t ws1_es, int64_t ws1_rs, int64_t y_ld);

int cu_ada_launch_moe_gemm_mxfp4a8(
    cudaStream_t cs,
    const void* A, uint32_t a_dt, const float* AS, int a_grp,
    const uint8_t* W0, const uint8_t* WS0,
    const uint8_t* W1, const uint8_t* WS1,
    const int32_t* sorted_tok, const int32_t* expert_off,
    uint16_t* Y, int T, int AR, int N, int N0, int N1, int K0, int K1,
    int parts, int n_expert, int top_k, int sorted_a,
    int64_t a_ld, int64_t as_ld, int64_t w0_es, int64_t w0_rs, int64_t ws0_es, int64_t ws0_rs,
    int64_t w1_es, int64_t w1_rs, int64_t ws1_es, int64_t ws1_rs, int64_t y_ld);

#endif /* CU_HAVE_SM89 */
#endif /* CU_ADA_TC_H */
