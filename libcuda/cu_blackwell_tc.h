// SPDX-License-Identifier: Apache-2.0
/* cu_blackwell_tc.h -- Declarations for Blackwell sm_120a / sm_121a block-scaled Tensor Core kernels.
 *
 * Compiled into a dedicated sm_120a / sm_121a object unit (cu_blackwell_tc.cu) when
 * RAD_CUDA_ARCHITECTURES includes 120 and/or 121 (nvcc >= 12.8 / 12.9). Callers gate dispatch at
 * runtime via cu_bw_tc_supported(cu::device_cc()) so architecture-locked cubins match exact SM.
 */
#ifndef CU_BLACKWELL_TC_H
#define CU_BLACKWELL_TC_H

#include <cuda_runtime.h>
#include <stdint.h>

#if defined(CU_HAVE_BW_TC) || defined(CU_HAVE_SM120A) || defined(CU_HAVE_SM121A)

inline bool cu_bw_tc_supported(int cc) {
#ifdef CU_HAVE_SM120A
    if (cc == 120) return true;
#endif
#ifdef CU_HAVE_SM121A
    if (cc == 121) return true;
#endif
    (void)cc;
    return false;
}

/* Blackwell sm_120a/121a FP8 (E4M3 x E4M3 -> FP32, full-rate mxf8f6f4 scale=0x7F) GEMM:
 *   - M > 16:  128x64 2-stage cp.async + XOR-128B ldmatrix + L2 swizzle (2 CTAs/SM)
 *   - M <= 16: 4-warp split-K FP8 TC decode GEMV + PDL2 */
int cu_bw_launch_gemm_fp8a8(
    cudaStream_t cs,
    const uint8_t* A, const float* AS, const uint8_t* B,
    const void* BS, uint32_t bs_dt, int bs_rblk, uint16_t* Y,
    int M, int N, int K, int G, int a_ld, int b_ld, int y_ld, int as_ld, int bs_ld);

/* Blackwell sm_120a/121a native MXFP8 (E4M3 x E4M3 + hardware UE8M0[1x32] mxf8f6f4) GEMM:
 *   - M > 16 (K%128==0): 128x64 2-stage cp.async + full-rate HW block-scaled TC (2 CTAs/SM)
 *   - M <= 16: 4-warp split-K HW UE8M0 TC decode + PDL2 */
int cu_bw_launch_gemm_mxfp8a8(
    cudaStream_t cs,
    const uint8_t* A, const float* AS, int a_grp,
    const uint8_t* B, const uint8_t* BS, uint16_t* Y,
    int M, int N, int K, int a_ld, int b_ld, int y_ld, int as_ld, int bs_ld);

/* Blackwell sm_120a/121a native OCP MXFP8xMXFP8 (BOTH A and B UE8M0[1x32] in HW mxf8f6f4):
 *   - Direct accumulate into acc (zero FP32 scale FMAs, 1-barrier 2-CTA/SM prefill & PDL2 decode) */
int cu_bw_launch_gemm_mxfp8_ocp(
    cudaStream_t cs,
    const uint8_t* A, const uint8_t* AS_u8,
    const uint8_t* B, const uint8_t* BS_u8, uint16_t* Y,
    int M, int N, int K, int a_ld, int b_ld, int y_ld, int as_ld, int bs_ld);

/* Blackwell sm_120a/121a MXFP4 (E4M3 x E2M1 + UE8M0 -> FP32 native mxf8f6f4 block_scale) GEMM:
 *   - M > 16 (A=FP8, K%128==0, a_grp%32==0): 128x64 2-stage cp.async native W4A8 TC (2 CTAs/SM)
 *   - M <= 16 (A=FP8 or BF16): vectorized 16B streaming decode GEMV with HW cvt + PDL2 */
int cu_bw_launch_gemm_mxfp4a8(
    cudaStream_t cs,
    const void* A, uint32_t a_dt, const float* AS, int a_grp,
    const uint8_t* B, const uint8_t* BS, uint16_t* Y,
    int M, int N, int K, int a_ld, int b_row_bytes, int y_ld, int as_ld, int bs_ld);

/* Blackwell sm_120a/121a NVFP4 (E4M3 x E2M1 + F32 blk-16) TC GEMM:
 *   - M=2..16: 4-warp split-K native E2M1 TC decode + PDL2
 *   - M > 16:  128x64 2-stage cp.async native E2M1 TC prefill (45 KiB SMEM, 2 CTAs/SM) */
int cu_bw_launch_gemm_nvfp4a8(
    cudaStream_t cs,
    const uint8_t* A, const float* AS, int a_grp,
    const uint8_t* B, const float* BS, uint16_t* Y,
    int M, int N, int K, int a_ld, int b_row_bytes, int y_ld, int as_ld, int bs_ld);

/* Blackwell sm_120a/121a grouped MoE prefill TC GEMM for fp8a8 (group=128, with ws_rblk),
 * mxfp8a8 (group=32, native UE8M0 HW scaling), and mxfp4a8 (group=32, native E2M1 HW scaling).
 * Returns 1 if handled, 0 to fall back to decode MoE kernel. */
int cu_bw_launch_moe_gemm_fp8a8(
    cudaStream_t cs,
    const uint8_t* A, const float* AS, int a_grp,
    const uint8_t* W0, const void* WS0, uint32_t ws0_dt, int ws0_rblk,
    const uint8_t* W1, const void* WS1, uint32_t ws1_dt, int ws1_rblk,
    const int32_t* sorted_tok, const int32_t* expert_off,
    uint16_t* Y, int T, int AR, int N, int N0, int N1, int K0, int K1,
    int parts, int n_expert, int top_k, int sorted_a,
    int64_t a_ld, int64_t as_ld, int64_t w0_es, int64_t w0_rs, int64_t ws0_es, int64_t ws0_rs,
    int64_t w1_es, int64_t w1_rs, int64_t ws1_es, int64_t ws1_rs, int64_t y_ld);

int cu_bw_launch_moe_gemm_mxfp8a8(
    cudaStream_t cs,
    const uint8_t* A, const float* AS, int a_grp,
    const uint8_t* W0, const uint8_t* WS0,
    const uint8_t* W1, const uint8_t* WS1,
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

int cu_bw_launch_moe_gemm_nvfp4a8(
    cudaStream_t cs,
    const void* A, uint32_t a_dt, const float* AS, int a_grp,
    const uint8_t* W0, const void* WS0, uint32_t ws0_dt,
    const uint8_t* W1, const void* WS1, uint32_t ws1_dt,
    const int32_t* sorted_tok, const int32_t* expert_off,
    uint16_t* Y, int T, int AR, int N, int N0, int N1, int K0, int K1,
    int parts, int n_expert, int top_k, int sorted_a,
    int64_t a_ld, int64_t as_ld, int64_t w0_es, int64_t w0_rs, int64_t ws0_es, int64_t ws0_rs,
    int64_t w1_es, int64_t w1_rs, int64_t ws1_es, int64_t ws1_rs, int64_t y_ld);

#endif /* CU_HAVE_BW_TC || CU_HAVE_SM120A || CU_HAVE_SM121A */
#endif /* CU_BLACKWELL_TC_H */
