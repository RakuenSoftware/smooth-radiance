// SPDX-License-Identifier: Apache-2.0
/* cu_blackwell_tc.h -- Declarations for Blackwell sm_120a block-scaled Tensor Core kernels.
 *
 * Compiled into a dedicated sm_120a object unit (cu_blackwell_tc.cu) when RAD_CUDA_ARCHITECTURES
 * includes 120 and nvcc >= 12.8. Callers gate dispatch at runtime on cu::device_cc() >= 120.
 */
#ifndef CU_BLACKWELL_TC_H
#define CU_BLACKWELL_TC_H

#include <cuda_runtime.h>
#include <stdint.h>

#ifdef CU_HAVE_SM120A

/* Blackwell sm_120a FP8 (E4M3 x E4M3 -> FP32, full-rate mxf8f6f4 scale=0x7F) GEMM:
 *   - M > 16:  128x128 2-stage cp.async + XOR-128B ldmatrix + L2 swizzle Tensor Core GEMM
 *   - M <= 16: vectorized 16B streaming decode GEMV with HW cvt.rn.bf16x2.e4m3x2 + PDL2 */
int cu_bw_launch_gemm_fp8a8(
    cudaStream_t cs,
    const uint8_t* A, const float* AS, const uint8_t* B,
    const void* BS, uint32_t bs_dt, int bs_rblk, uint16_t* Y,
    int M, int N, int K, int G, int a_ld, int b_ld, int y_ld, int as_ld, int bs_ld);

/* Blackwell sm_120a MXFP4 (E4M3 x E2M1 + UE8M0 -> FP32 native mxf8f6f4 block_scale) GEMM:
 *   - M > 16 (A=FP8, K%128==0, a_grp%32==0): 128x128 2-stage cp.async native W4A8 TC GEMM
 *   - M <= 16 (A=FP8 or BF16): vectorized 16B streaming decode GEMV with HW cvt + PDL2 */
int cu_bw_launch_gemm_mxfp4a8(
    cudaStream_t cs,
    const void* A, uint32_t a_dt, const float* AS, int a_grp,
    const uint8_t* B, const uint8_t* BS, uint16_t* Y,
    int M, int N, int K, int a_ld, int b_row_bytes, int y_ld, int as_ld, int bs_ld);

/* Blackwell sm_120a grouped MoE prefill TC GEMM for fp8a8 (group=128) and mxfp4a8 (group=32).
 * Returns 1 if handled, 0 to fall back to generic/decode MoE kernel. */
int cu_bw_launch_moe_gemm_fp8a8(
    cudaStream_t cs,
    const uint8_t* A, const float* AS, int a_grp,
    const uint8_t* W0, const void* WS0, uint32_t ws0_dt,
    const uint8_t* W1, const void* WS1, uint32_t ws1_dt,
    const int32_t* sorted_tok, const int32_t* expert_off,
    uint16_t* Y, int T, int AR, int N, int N0, int N1, int K0, int K1,
    int parts, int n_expert, int top_k, int sorted_a,
    int64_t a_ld, int64_t as_ld, int64_t w0_es, int64_t w0_rs, int64_t ws0_es, int64_t ws0_rs,
    int64_t w1_es, int64_t w1_rs, int64_t ws1_es, int64_t ws1_rs, int64_t y_ld);

int cu_bw_launch_moe_gemm_mxfp4a8(
    cudaStream_t cs,
    const void* A, uint32_t a_dt, const float* AS, int a_grp,
    const uint8_t* W0, const uint8_t* WS0,
    const uint8_t* W1, const uint8_t* WS1,
    const int32_t* sorted_tok, const int32_t* expert_off,
    uint16_t* Y, int T, int AR, int N, int N0, int N1, int K0, int K1,
    int parts, int n_expert, int top_k, int sorted_a,
    int64_t a_ld, int64_t as_ld, int64_t w0_es, int64_t w0_rs, int64_t ws0_es, int64_t ws0_rs,
    int64_t w1_es, int64_t w1_rs, int64_t ws1_es, int64_t ws1_rs, int64_t y_ld);

#endif /* CU_HAVE_SM120A */
#endif /* CU_BLACKWELL_TC_H */
