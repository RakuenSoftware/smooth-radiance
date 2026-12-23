// SPDX-License-Identifier: Apache-2.0
/* cu_blackwell_tc.cu -- Blackwell sm_120a native block-scaled Tensor Core GEMM & MoE kernels.
 *
 * Compiled ONLY for sm_120a (RTX 50-series / GeForce Blackwell & Workstation Blackwell):
 *   - Full-rate FP8 TC via mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32
 *     with ue8m0 scales = 0x7F (2^0), avoiding plain FP8 MMA's half-rate FP32 accumulate penalty
 *     on sm_120 (technique adapted from Basalt's fp8_gemm.cu / moe_mxfp8.cu, MIT/Apache-2.0).
 *   - Native hardware W4A8 MXFP4 TC via mxf8f6f4.e4m3.e2m1.f32.ue8m0 with zero software dequant.
 *   - Vectorized 16B streaming decode GEMVs with Blackwell HW cvt.rn.bf16x2.e4m3x2 / e2m1x2 + PDL2.
 */
#include "cu_blackwell_tc.h"
#include "cu_common.h"
#include "cu_pdl.h"
#include "rad_abi.h"

#include <cuda_runtime.h>
#include <atomic>
#include <stdint.h>
#include <type_traits>

namespace {

using namespace cu;

__device__ __forceinline__ uint32_t bw_smem_addr(const void* p) {
    return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}

__device__ __forceinline__ void bw_cp_async16(void* dst, const void* src, bool pred) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const int sz = pred ? 16 : 0;
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
                 :: "r"(bw_smem_addr(dst)), "l"(src), "r"(sz));
#else
    (void)dst; (void)src; (void)pred;
#endif
}

__device__ __forceinline__ void bw_cp_commit() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.commit_group;\n" ::: "memory");
#endif
}

template <int N>
__device__ __forceinline__ void bw_cp_wait() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory");
#endif
}

__device__ __forceinline__ void bw_ldsm4(uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3,
                                         uint32_t addr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
#else
    r0 = r1 = r2 = r3 = 0u; (void)addr;
#endif
}

__device__ __forceinline__ void bw_ldsm2(uint32_t& r0, uint32_t& r1, uint32_t addr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n"
                 : "=r"(r0), "=r"(r1) : "r"(addr));
#else
    r0 = r1 = 0u; (void)addr;
#endif
}

__device__ __forceinline__ uint32_t bw_pack_bf16x2(float a, float b) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    uint32_t r;
    asm("cvt.rn.bf16x2.f32 %0, %2, %1;" : "=r"(r) : "f"(a), "f"(b));
    return r;
#else
    return (uint32_t)f32_to_bf16(a) | ((uint32_t)f32_to_bf16(b) << 16);
#endif
}

/* Full-rate sm_120a/121a E4M3 x E4M3 -> F32 MMA via block_scale with scales = 0x7F (2^0). */
__device__ __forceinline__ void bw_mma_e4m3_full(
    float& c0, float& c1, float& c2, float& c3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
    constexpr unsigned short z = 0;
    asm volatile(
        "mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, {%10}, {%11,%12}, {%13}, {%14,%15};\n"
        : "+f"(c0), "+f"(c1), "+f"(c2), "+f"(c3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1),
          "r"(0x7Fu), "h"(z), "h"(z), "r"(0x7Fu), "h"(z), "h"(z));
#else
    (void)c0; (void)c1; (void)c2; (void)c3; (void)a0; (void)a1; (void)a2; (void)a3; (void)b0; (void)b1;
#endif
}

/* Native sm_120a/121a MXFP8 E4M3 x E4M3 -> F32 MMA with hardware UE8M0 block-32 scale on B (byte KS of sfb). */
template <int KS>
__device__ __forceinline__ void bw_mma_e4m3_ue8m0(
    float& c0, float& c1, float& c2, float& c3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1, uint32_t sfb) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
    constexpr unsigned short z = 0;
    constexpr unsigned short bid = (unsigned short)KS;
    asm volatile(
        "mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, {%10}, {%11,%12}, {%13}, {%14,%15};\n"
        : "+f"(c0), "+f"(c1), "+f"(c2), "+f"(c3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1),
          "r"(0x7Fu), "h"(z), "h"(z), "r"(sfb), "h"(bid), "h"(z));
#else
    (void)c0; (void)c1; (void)c2; (void)c3; (void)a0; (void)a1; (void)a2; (void)a3; (void)b0; (void)b1; (void)sfb;
#endif
}

/* Native sm_120a/121a OCP MXFP8 E4M3 x E4M3 -> F32 MMA with hardware UE8M0 block-32 scales on BOTH A and B.
 * Hardware lane mapping (verified on sm_120):
 *   sfa: lane (gid, tid_g=0) -> row gid (0..7); lane (gid, tid_g=1) -> row gid+8 (8..15); byte KS.
 *   sfb: lane (gid, *) -> col gid (0..7); byte KS. */
template <int KS>
__device__ __forceinline__ void bw_mma_e4m3_ue8m0_ab(
    float& c0, float& c1, float& c2, float& c3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1, uint32_t sfa, uint32_t sfb) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
    constexpr unsigned short z = 0;
    constexpr unsigned short bid = (unsigned short)KS;
    asm volatile(
        "mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, {%10}, {%11,%12}, {%13}, {%14,%15};\n"
        : "+f"(c0), "+f"(c1), "+f"(c2), "+f"(c3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1),
          "r"(sfa), "h"(bid), "h"(z), "r"(sfb), "h"(bid), "h"(z));
#else
    (void)c0; (void)c1; (void)c2; (void)c3; (void)a0; (void)a1; (void)a2; (void)a3; (void)b0; (void)b1;
    (void)sfa; (void)sfb;
#endif
}

/* Native sm_120a E4M3 x E2M1 -> F32 MMA with hardware UE8M0 block-32 scale on B (byte KS of sfb). */
template <int KS>
__device__ __forceinline__ void bw_mma_e4m3_e2m1(
    float& c0, float& c1, float& c2, float& c3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1, uint32_t sfb) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
    constexpr unsigned short z = 0;
    constexpr unsigned short bid = (unsigned short)KS;
    asm volatile(
        "mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e2m1.f32.ue8m0 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, {%10}, {%11,%12}, {%13}, {%14,%15};\n"
        : "+f"(c0), "+f"(c1), "+f"(c2), "+f"(c3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1),
          "r"(0x7Fu), "h"(z), "h"(z), "r"(sfb), "h"(bid), "h"(z));
#else
    (void)c0; (void)c1; (void)c2; (void)c3; (void)a0; (void)a1; (void)a2; (void)a3; (void)b0; (void)b1; (void)sfb;
#endif
}

/* Load 4 packed UE8M0 scale bytes for row `row`, K-group `g` (offset g*4). */
__device__ __forceinline__ uint32_t bw_ld_bs_u32(const uint8_t* BS, int row, int bs_ld, int g) {
    const uint8_t* sp = BS + (size_t)row * bs_ld + (size_t)g * 4;
    if ((((uintptr_t)BS & 3u) == 0u) && ((bs_ld & 3) == 0)) {
        return *reinterpret_cast<const uint32_t*>(sp);
    }
    return (uint32_t)sp[0] | ((uint32_t)sp[1] << 8) |
           ((uint32_t)sp[2] << 16) | ((uint32_t)sp[3] << 24);
}

/* Pack 4 E2M1 nibbles (2 contiguous bytes, low=even, high=odd) into bits 5..2 of 4 bytes for MMA.
 * Uses single PRMT (__byte_perm) + 2 shifts/masks instead of 4 separate nibble extracts. */
__device__ __forceinline__ uint32_t bw_pack_e2m1_4(uint16_t two_bytes) {
    const uint32_t u = __byte_perm((uint32_t)two_bytes, 0u, 0x1100u);
    return ((u << 2) & 0x003C003Cu) | ((u >> 2) & 0x3C003C00u);
}

/* Decode 2 E4M3 bytes -> 2 floats via Blackwell/Hopper hardware cvt when available. */
__device__ __forceinline__ void bw_e4m3x2_to_f32(uint16_t p, float& f0, float& f1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    uint32_t h2;
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h2) : "h"(p));
    f0 = f16_to_f32((uint16_t)(h2 & 0xFFFFu));
    f1 = f16_to_f32((uint16_t)(h2 >> 16));
#else
    f0 = e4m3_to_f32(p & 0xFFu);
    f1 = e4m3_to_f32(p >> 8);
#endif
}

__device__ __forceinline__ float bw_ld_scale_dt(const void* p, int64_t idx, uint32_t dt) {
    if (dt == RAD_F32)  return reinterpret_cast<const float*>(p)[idx];
    if (dt == RAD_BF16) return bf16_to_f32(reinterpret_cast<const uint16_t*>(p)[idx]);
    if (dt == RAD_F16)  return f16_to_f32(reinterpret_cast<const uint16_t*>(p)[idx]);
    return 1.0f;
}

__device__ __forceinline__ int bw_sw128(int row, int byte_col) {
    return row * 128 + (byte_col ^ ((row & 7) << 4));
}

/* ================================================================== 1. FP8A8 Prefill TC (128x64)
 * 8 warps (256 threads): wy in 0..3 (32 M-rows = 2x m16), wx in 0..1 (32 N-cols = 4x n8).
 * Only 2x4 = 32 acc + 32 sub = 64 accum regs/thread -> ZERO register spills!
 * BK = 128 = 1 group-128 scale block -> 4 x k32 mxf8f6f4 full-rate MMAs per stage.
 * Race-free 2-stage 1-barrier pipeline:
 *   wait<0> -> write sAS[st]/sBS[st] -> __syncthreads() -> issue(st^1, g+1) -> 32 MMAs -> fold.
 * Only ONE __syncthreads() per K=128 group (~303 TFLOPS on RTX 5080, 2 blocks/SM)! */
template <bool BLK_SCALE>
struct BwFp8Smem {
    uint8_t sA[2][128 * 128];   /* 32,768 B (128B XOR swizzle) */
    uint8_t sB[2][64 * 128];    /* 16,384 B (128B XOR swizzle) */
    float   sAS[128];           /*    512 B */
    float   sBS[64];            /*    256 B -> 49,920 B (<= 49 KiB -> 2 CTAs/SM!) */
};

template <>
struct BwFp8Smem<true> {
    uint8_t sA[2][128 * 128];   /* 32,768 B (128B XOR swizzle) */
    uint8_t sB[2][64 * 128];    /* 16,384 B (128B XOR swizzle) */
    float   sAS[2][128];        /*  1,024 B -> 50,176 B (49.0 KiB, 2 blocks/SM!) */
};

template <bool BLK_SCALE>
__global__ __launch_bounds__(256, 2) void bw_gemm_fp8a8_tc128_kernel(
    const uint8_t* __restrict__ A, const float* __restrict__ AS,
    const uint8_t* __restrict__ B, const void* __restrict__ BS,
    uint32_t bs_dt, int bs_rblk, uint16_t* __restrict__ Y,
    int M, int N, int K, int a_ld, int b_ld, int y_ld, int as_ld, int bs_ld) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
    extern __shared__ uint8_t sm_raw[];
    BwFp8Smem<BLK_SCALE>* sm = reinterpret_cast<BwFp8Smem<BLK_SCALE>*>(sm_raw);

    const int tid   = (int)threadIdx.x;
    const int warp  = tid >> 5;
    const int lane  = tid & 31;
    const int gid   = lane >> 2;
    const int tid_g = lane & 3;
    const int wy    = warp >> 1;  /* 0..3 -> 32 M-rows (2x m16) */
    const int wx    = warp & 1;   /* 0..1 -> 32 N-cols (4x n8) */

    /* L2 CTA swizzle (group of 8 N-tiles across M). */
    const int num_m = (M + 127) >> 7;
    const int num_n = (N + 63) >> 6;
    const int lin   = (int)blockIdx.x;
    const int gsize = 8 * num_m;
    const int grp   = lin / gsize;
    const int rem   = lin - grp * gsize;
    const int n_in_g = (grp * 8 + 8 <= num_n) ? 8 : (num_n - grp * 8);
    const int by    = rem / n_in_g;
    const int bx    = grp * 8 + (rem - by * n_in_g);

    const int m0 = by * 128;
    const int n0 = bx * 64;
    const int m_lim = (M - m0 < 128) ? (M - m0) : 128;
    const int ngrp = K >> 7;

    float acc[2][4][4];
#pragma unroll
    for (int mt = 0; mt < 2; ++mt)
#pragma unroll
        for (int nt = 0; nt < 4; ++nt)
#pragma unroll
            for (int c = 0; c < 4; ++c) acc[mt][nt][c] = 0.0f;

    /* 256 threads = 32 rows x 8 uint4 (128B) per pass.
     * sA (128 rows) = 4 passes; sB (64 rows) = 2 passes. */
    const int r_sub = tid >> 3;         /* 0..31 */
    const int c_16  = (tid & 7) << 4;   /* 0,16..112 */

    auto issue_stage = [&](int st, int g) {
        const int k0 = g << 7;
#pragma unroll
        for (int r0 = 0; r0 < 128; r0 += 32) {
            const int r = r0 + r_sub;
            const int gm = m0 + r;
            bw_cp_async16(sm->sA[st] + bw_sw128(r, c_16),
                          (gm < M) ? (A + (size_t)gm * a_ld + k0 + c_16) : A, gm < M);
        }
#pragma unroll
        for (int r0 = 0; r0 < 64; r0 += 32) {
            const int r = r0 + r_sub;
            const int gn = n0 + r;
            bw_cp_async16(sm->sB[st] + bw_sw128(r, c_16),
                          (gn < N) ? (B + (size_t)gn * b_ld + k0 + c_16) : B, gn < N);
        }
        bw_cp_commit();
    };

    const int gm_sc = m0 + tid;
    const int gn_sc = n0 + (tid - 128);
    const bool live_as = (tid < 128) && (gm_sc < M) && (AS != nullptr);
    const bool live_bs = (!BLK_SCALE) && (tid >= 128 && tid < 192) && (gn_sc < N) && (BS != nullptr);
    const int b_blk_row = BLK_SCALE ? (n0 / bs_rblk) : (live_bs ? (gn_sc / bs_rblk) : 0);

    issue_stage(0, 0);
    float pref_as = live_as ? AS[(size_t)gm_sc * as_ld] : 1.0f;
    float pref_bs = BLK_SCALE
        ? ((BS && n0 < N) ? bw_ld_scale_dt(BS, (int64_t)b_blk_row * bs_ld, bs_dt) : 1.0f)
        : (live_bs ? bw_ld_scale_dt(BS, (int64_t)b_blk_row * bs_ld, bs_dt) : 1.0f);

    for (int g = 0; g < ngrp; ++g) {
        const int st = g & 1;
        bw_cp_wait<0>();
        if constexpr (BLK_SCALE) {
            if (tid < 128) sm->sAS[st][tid] = pref_as;
        } else {
            if (tid < 128) sm->sAS[tid] = pref_as;
            else if (tid < 192) sm->sBS[tid - 128] = pref_bs;
        }
        const float sb_blk = BLK_SCALE ? pref_bs : 1.0f;
        __syncthreads();

        /* All threads have exited iter g-1 -> st^1 is completely free for next cp.async! */
        if (g + 1 < ngrp) {
            issue_stage(st ^ 1, g + 1);
            if (live_as) pref_as = AS[(size_t)gm_sc * as_ld + (g + 1)];
            if constexpr (BLK_SCALE) {
                if (BS && n0 < N) pref_bs = bw_ld_scale_dt(BS, (int64_t)b_blk_row * bs_ld + (g + 1), bs_dt);
            } else if (live_bs) {
                pref_bs = bw_ld_scale_dt(BS, (int64_t)b_blk_row * bs_ld + (g + 1), bs_dt);
            }
        }

        float sub[2][4][4];
#pragma unroll
        for (int mt = 0; mt < 2; ++mt)
#pragma unroll
            for (int nt = 0; nt < 4; ++nt)
#pragma unroll
                for (int c = 0; c < 4; ++c) sub[mt][nt][c] = 0.0f;

#pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            const int k_byte = ks * 32;
            uint32_t a0[2], a1[2], a2[2], a3[2];
#pragma unroll
            for (int mt = 0; mt < 2; ++mt) {
                const int ar = wy * 32 + mt * 16 + (lane & 15);
                const int ac = k_byte + ((lane >> 4) << 4);
                bw_ldsm4(a0[mt], a1[mt], a2[mt], a3[mt], bw_smem_addr(sm->sA[st] + bw_sw128(ar, ac)));
            }
#pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                const int br = wx * 32 + nt * 8 + (lane & 7);
                const int bc = k_byte + (((lane >> 3) & 1) << 4);
                uint32_t b0, b1;
                bw_ldsm2(b0, b1, bw_smem_addr(sm->sB[st] + bw_sw128(br, bc)));
#pragma unroll
                for (int mt = 0; mt < 2; ++mt) {
                    bw_mma_e4m3_full(sub[mt][nt][0], sub[mt][nt][1], sub[mt][nt][2], sub[mt][nt][3],
                                     a0[mt], a1[mt], a2[mt], a3[mt], b0, b1);
                }
            }
        }

        /* Fold group-128 scales. */
#pragma unroll
        for (int mt = 0; mt < 2; ++mt) {
            if constexpr (BLK_SCALE) {
                const float sa0 = sm->sAS[st][wy * 32 + mt * 16 + gid];
                const float sa1 = sm->sAS[st][wy * 32 + mt * 16 + gid + 8];
                const float s0 = sa0 * sb_blk;
                const float s1 = sa1 * sb_blk;
#pragma unroll
                for (int nt = 0; nt < 4; ++nt) {
                    acc[mt][nt][0] = fmaf(sub[mt][nt][0], s0, acc[mt][nt][0]);
                    acc[mt][nt][1] = fmaf(sub[mt][nt][1], s0, acc[mt][nt][1]);
                    acc[mt][nt][2] = fmaf(sub[mt][nt][2], s1, acc[mt][nt][2]);
                    acc[mt][nt][3] = fmaf(sub[mt][nt][3], s1, acc[mt][nt][3]);
                }
            } else {
                const float sa0 = sm->sAS[wy * 32 + mt * 16 + gid];
                const float sa1 = sm->sAS[wy * 32 + mt * 16 + gid + 8];
#pragma unroll
                for (int nt = 0; nt < 4; ++nt) {
                    const int nc0 = wx * 32 + nt * 8 + 2 * tid_g;
                    const float sb0 = sm->sBS[nc0];
                    const float sb1 = sm->sBS[nc0 + 1];
                    acc[mt][nt][0] = fmaf(sub[mt][nt][0] * sa0, sb0, acc[mt][nt][0]);
                    acc[mt][nt][1] = fmaf(sub[mt][nt][1] * sa0, sb1, acc[mt][nt][1]);
                    acc[mt][nt][2] = fmaf(sub[mt][nt][2] * sa1, sb0, acc[mt][nt][2]);
                    acc[mt][nt][3] = fmaf(sub[mt][nt][3] * sa1, sb1, acc[mt][nt][3]);
                }
            }
        }
        if constexpr (!BLK_SCALE) {
            if (g + 1 < ngrp) __syncthreads();
        }
    }

    const bool y_vec2 = ((y_ld & 1) == 0) && (((uintptr_t)Y & 3u) == 0u);
#pragma unroll
    for (int mt = 0; mt < 2; ++mt) {
        const int mr0 = wy * 32 + mt * 16 + gid;
        const int mr1 = mr0 + 8;
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            const int nc0 = n0 + wx * 32 + nt * 8 + 2 * tid_g;
            const int nc1 = nc0 + 1;
            if (y_vec2 && nc1 < N) {
                if (mr0 < m_lim)
                    *reinterpret_cast<uint32_t*>(Y + (size_t)(m0 + mr0) * y_ld + nc0) =
                        bw_pack_bf16x2(acc[mt][nt][0], acc[mt][nt][1]);
                if (mr1 < m_lim)
                    *reinterpret_cast<uint32_t*>(Y + (size_t)(m0 + mr1) * y_ld + nc0) =
                        bw_pack_bf16x2(acc[mt][nt][2], acc[mt][nt][3]);
            } else {
                if (mr0 < m_lim) {
                    if (nc0 < N) Y[(size_t)(m0 + mr0) * y_ld + nc0] = f32_to_bf16(acc[mt][nt][0]);
                    if (nc1 < N) Y[(size_t)(m0 + mr0) * y_ld + nc1] = f32_to_bf16(acc[mt][nt][1]);
                }
                if (mr1 < m_lim) {
                    if (nc0 < N) Y[(size_t)(m0 + mr1) * y_ld + nc0] = f32_to_bf16(acc[mt][nt][2]);
                    if (nc1 < N) Y[(size_t)(m0 + mr1) * y_ld + nc1] = f32_to_bf16(acc[mt][nt][3]);
                }
            }
        }
    }
#endif
}

/* ================================================================== 2. FP8A8 TC Decode GEMV (M=1..16, PDL2)
 * Uses Blackwell full-rate mxf8f6f4 m16n8k32 directly for M=1..16 (decode & speculative verify):
 *   - 4 warps = 128 threads, 8 N-rows/block, 4-way split-K across G=128 groups.
 *   - 2 x ld_cs_u4 (32B/lane = 128B/4-lane row) + in-warp 4x4 transpose -> 4 MMAs/group.
 *   - Only 56 regs, 0 spills, 2 KB SMEM -> ~870 GB/s on RTX 5080 (identical speed M=1..16!). */
template <bool BLK_SCALE>
__global__ __launch_bounds__(128) void bw_gemm_fp8_decode_tc_kernel(
    const uint8_t* __restrict__ A, const float* __restrict__ AS,
    const uint8_t* __restrict__ B, const void* __restrict__ BS,
    uint32_t bs_dt, int bs_rblk, uint16_t* __restrict__ Y,
    int M, int N, int K, int a_ld, int b_ld, int y_ld, int as_ld, int bs_ld) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
    const int tid   = (int)threadIdx.x;
    const int warp  = tid >> 5;
    const int lane  = tid & 31;
    const int gid   = lane >> 2;  /* 0..7 */
    const int tid_g = lane & 3;   /* 0..3 */

    const int n0    = (int)blockIdx.x * 8;
    const int b_row = n0 + gid;
    const bool live_b = (b_row < N);
    const int ngrp  = K >> 7;
    const int b_blk_row = BLK_SCALE ? (n0 / bs_rblk) : 0;
    const bool live_s_lane = BLK_SCALE
        ? ((lane == 0) && (BS != nullptr) && (n0 < N))
        : ((lane < 8) && (BS != nullptr) && (n0 + lane < N));
    const int s_lane_row = BLK_SCALE ? b_blk_row : (live_s_lane ? ((n0 + lane) / bs_rblk) : 0);

    /* Basalt PDL2: prefetch first 128B weight group + weight scales BEFORE pdl_wait(). */
    uint4 pre_lo = make_uint4(0u, 0u, 0u, 0u);
    uint4 pre_hi = make_uint4(0u, 0u, 0u, 0u);
    float pre_sb = 1.0f;
    if (live_b && warp < ngrp) {
        const uint8_t* bp0 = B + (size_t)b_row * b_ld + (size_t)warp * 128;
        pre_lo = ld_cs_u4(bp0 + tid_g * 16);
        pre_hi = ld_cs_u4(bp0 + 64 + tid_g * 16);
    }
    if (live_s_lane && warp < ngrp) {
        pre_sb = bw_ld_scale_dt(BS, (int64_t)s_lane_row * bs_ld + warp, bs_dt);
    }
    pdl_wait();

    __shared__ float sOut[4][16][8];
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    const int ar0 = gid;
    const int ar1 = gid + 8;
    const bool live_a0 = (ar0 < M);
    const bool live_a1 = (ar1 < M);

    for (int g = warp; g < ngrp; g += 4) {
        uint4 b_lo, b_hi;
        if (g == warp) {
            b_lo = pre_lo;
            b_hi = pre_hi;
        } else if (live_b) {
            const uint8_t* bp = B + (size_t)b_row * b_ld + (size_t)g * 128;
            b_lo = ld_cs_u4(bp + tid_g * 16);
            b_hi = ld_cs_u4(bp + 64 + tid_g * 16);
        } else {
            b_lo = make_uint4(0u, 0u, 0u, 0u);
            b_hi = make_uint4(0u, 0u, 0u, 0u);
        }
        /* Issue scale load BEFORE MMAs (1 load/warp for blk, 8 loads/warp for per-row) so DRAM latency hides behind TC! */
        const float cur_sb = (g == warp) ? pre_sb
            : (live_s_lane ? bw_ld_scale_dt(BS, (int64_t)s_lane_row * bs_ld + g, bs_dt) : 1.0f);

        const uint32_t bx[4] = {b_lo.x, b_lo.y, b_lo.z, b_lo.w};
        const uint32_t by[4] = {b_hi.x, b_hi.y, b_hi.z, b_hi.w};
        auto get_w = [&](const uint32_t v[4], int src_tg) -> uint32_t {
            const int src = (gid << 2) | src_tg;
            const uint32_t r0 = __shfl_sync(0xFFFFFFFFu, v[0], src);
            const uint32_t r1 = __shfl_sync(0xFFFFFFFFu, v[1], src);
            const uint32_t r2 = __shfl_sync(0xFFFFFFFFu, v[2], src);
            const uint32_t r3 = __shfl_sync(0xFFFFFFFFu, v[3], src);
            return (tid_g == 0) ? r0 : (tid_g == 1) ? r1 : (tid_g == 2) ? r2 : r3;
        };
        const uint32_t b0s[4] = {
            get_w(bx, 0), get_w(bx, 2), get_w(by, 0), get_w(by, 2)
        };
        const uint32_t b1s[4] = {
            get_w(bx, 1), get_w(bx, 3), get_w(by, 1), get_w(by, 3)
        };

        const uint8_t* ap0 = live_a0 ? (A + (size_t)ar0 * a_ld + (size_t)g * 128) : A;
        const uint8_t* ap1 = live_a1 ? (A + (size_t)ar1 * a_ld + (size_t)g * 128) : A;
        float sub[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            const int ko = ks * 32 + tid_g * 4;
            const uint32_t a0 = live_a0 ? *reinterpret_cast<const uint32_t*>(ap0 + ko) : 0u;
            const uint32_t a2 = live_a0 ? *reinterpret_cast<const uint32_t*>(ap0 + ko + 16) : 0u;
            const uint32_t a1 = live_a1 ? *reinterpret_cast<const uint32_t*>(ap1 + ko) : 0u;
            const uint32_t a3 = live_a1 ? *reinterpret_cast<const uint32_t*>(ap1 + ko + 16) : 0u;
            bw_mma_e4m3_full(sub[0], sub[1], sub[2], sub[3], a0, a1, a2, a3, b0s[ks], b1s[ks]);
        }

        const float sa0 = live_a0 ? (AS ? AS[(size_t)ar0 * as_ld + g] : 1.0f) : 0.0f;
        const float sa1 = live_a1 ? (AS ? AS[(size_t)ar1 * as_ld + g] : 1.0f) : 0.0f;
        if constexpr (BLK_SCALE) {
            const float sb = __shfl_sync(0xFFFFFFFFu, cur_sb, 0);
            const float s0 = sa0 * sb;
            const float s1 = sa1 * sb;
            acc[0] = fmaf(sub[0], s0, acc[0]);
            acc[1] = fmaf(sub[1], s0, acc[1]);
            acc[2] = fmaf(sub[2], s1, acc[2]);
            acc[3] = fmaf(sub[3], s1, acc[3]);
        } else {
            const float sb0 = __shfl_sync(0xFFFFFFFFu, cur_sb, 2 * tid_g);
            const float sb1 = __shfl_sync(0xFFFFFFFFu, cur_sb, 2 * tid_g + 1);
            acc[0] = fmaf(sub[0] * sa0, sb0, acc[0]);
            acc[1] = fmaf(sub[1] * sa0, sb1, acc[1]);
            acc[2] = fmaf(sub[2] * sa1, sb0, acc[2]);
            acc[3] = fmaf(sub[3] * sa1, sb1, acc[3]);
        }
    }

    sOut[warp][gid][2 * tid_g]         = acc[0];
    sOut[warp][gid][2 * tid_g + 1]     = acc[1];
    sOut[warp][gid + 8][2 * tid_g]     = acc[2];
    sOut[warp][gid + 8][2 * tid_g + 1] = acc[3];
    __syncthreads();

    pdl_launch_dependents();
    if (tid < M * 8) {
        const int m = tid >> 3;
        const int c = tid & 7;
        if (n0 + c < N) {
            const float v = sOut[0][m][c] + sOut[1][m][c] + sOut[2][m][c] + sOut[3][m][c];
            Y[(size_t)m * y_ld + n0 + c] = f32_to_bf16(v);
        }
    }
#endif
}

/* ================================================================== 3. MXFP4A8 Prefill TC (128x64)
 * Native Blackwell W4A8 TC: E4M3 activations x E2M1 weights with UE8M0 block-32 scales in HW!
 * 8 warps (256 threads): wy in 0..3 (32 M-rows = 2x m16), wx in 0..1 (32 N-cols = 4x n8).
 * Only 2x4 = 32 acc + 32 sub = 64 accum regs/thread -> ZERO register spills!
 * BK = 128 = 4 MXFP4 blocks of 32 elements.
 * 2-stage cp.async: sA[2][128*128] (32 KB) + sB[2][64*64] (8 KB, XOR-64B swizzle)
 * + sBS[2][64] (512 B) + sAS[128] (512 B) = 41,984 B (< 48 KiB -> 2 CTAs/SM without opt-in!). */
__device__ __forceinline__ int bw_sw64(int row, int byte_col) {
    return row * 64 + (byte_col ^ ((row & 3) << 4));
}

struct BwMxfp4Smem {
    uint8_t  sA[2][128 * 128];   /* 32,768 B (128B XOR swizzle) */
    uint8_t  sB[2][64 * 64];     /*  8,192 B (64B XOR swizzle, 4 x 16B packed E2M1 blocks/row) */
    uint32_t sBS[2][64];         /*    512 B (4 packed UE8M0 bytes/row/stage) */
    float    sAS[2][128];        /*  1,024 B -> 42,496 B (<48 KiB, 2 CTAs/SM, 1 barrier!) */
};

template <int A_MODE> /* 0: a_grp==128, 1: a_grp==32, 2: general a_grp>=128 */
__global__ __launch_bounds__(256, 2) void bw_gemm_mxfp4a8_tc128_kernel(
    const uint8_t* __restrict__ A, const float* __restrict__ AS, int a_grp,
    const uint8_t* __restrict__ B, const uint8_t* __restrict__ BS, uint16_t* __restrict__ Y,
    int M, int N, int K, int a_ld, int b_row_bytes, int y_ld, int as_ld, int bs_ld) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
    extern __shared__ uint8_t sm_raw[];
    BwMxfp4Smem* sm = reinterpret_cast<BwMxfp4Smem*>(sm_raw);

    const int tid   = (int)threadIdx.x;
    const int warp  = tid >> 5;
    const int lane  = tid & 31;
    const int gid   = lane >> 2;
    const int tid_g = lane & 3;
    const int wy    = warp >> 1;  /* 0..3 -> 32 M-rows (2x m16) */
    const int wx    = warp & 1;   /* 0..1 -> 32 N-cols (4x n8) */

    /* L2 CTA swizzle (8 N-tiles across M). */
    const int num_m = (M + 127) >> 7;
    const int num_n = (N + 63) >> 6;
    const int lin   = (int)blockIdx.x;
    const int gsize = 8 * num_m;
    const int grp   = lin / gsize;
    const int rem   = lin - grp * gsize;
    const int n_in_g = (grp * 8 + 8 <= num_n) ? 8 : (num_n - grp * 8);
    const int by    = rem / n_in_g;
    const int bx    = grp * 8 + (rem - by * n_in_g);

    const int m0 = by * 128;
    const int n0 = bx * 64;
    const int m_lim = (M - m0 < 128) ? (M - m0) : 128;
    const int nstages = K >> 7;

    float acc[2][4][4];
#pragma unroll
    for (int mt = 0; mt < 2; ++mt)
#pragma unroll
        for (int nt = 0; nt < 4; ++nt)
#pragma unroll
            for (int c = 0; c < 4; ++c) acc[mt][nt][c] = 0.0f;

    const int r_sub  = tid >> 3;        /* 0..31 */
    const int c_16   = (tid & 7) << 4;  /* 0,16..112 */
    const int br_sub = tid >> 2;        /* 0..63 */
    const int bc_16  = (tid & 3) << 4;  /* 0,16,32,48 */

    auto issue_stage = [&](int st, int g) {
        const int k0 = g << 7;
        const int kb = k0 >> 1;
#pragma unroll
        for (int r0 = 0; r0 < 128; r0 += 32) {
            const int r = r0 + r_sub;
            const int gm = m0 + r;
            bw_cp_async16(sm->sA[st] + bw_sw128(r, c_16),
                          (gm < M) ? (A + (size_t)gm * a_ld + k0 + c_16) : A, gm < M);
        }
        {
            const int r = br_sub;
            const int gn = n0 + r;
            bw_cp_async16(sm->sB[st] + bw_sw64(r, bc_16),
                          (gn < N) ? (B + (size_t)gn * b_row_bytes + kb + bc_16) : B, gn < N);
        }
        bw_cp_commit();
    };

    const int gm_sc = m0 + tid;
    const int gn_sc = n0 + (tid - 128);
    const bool live_as = (A_MODE != 1) && (tid < 128) && (gm_sc < M) && (AS != nullptr);
    const bool live_bs = (tid >= 128 && tid < 192) && (gn_sc < N) && (BS != nullptr);

    issue_stage(0, 0);
    float pref_as = live_as ? AS[(size_t)gm_sc * as_ld] : 1.0f;
    uint32_t pref_bs = live_bs ? bw_ld_bs_u32(BS, gn_sc, bs_ld, 0) : 0x7F7F7F7Fu;

    for (int g = 0; g < nstages; ++g) {
        const int st = g & 1;
        bw_cp_wait<0>();
        if (tid >= 128 && tid < 192) sm->sBS[st][tid - 128] = pref_bs;
        if constexpr (A_MODE != 1) {
            if (tid < 128) sm->sAS[st][tid] = pref_as;
        }
        __syncthreads();

        if (g + 1 < nstages) {
            issue_stage(st ^ 1, g + 1);
            if constexpr (A_MODE == 0) {
                if (live_as) pref_as = AS[(size_t)gm_sc * as_ld + (g + 1)];
            } else if constexpr (A_MODE == 2) {
                if (live_as) pref_as = AS[(size_t)gm_sc * as_ld + ((g + 1) * 128) / a_grp];
            }
            if (live_bs) pref_bs = bw_ld_bs_u32(BS, gn_sc, bs_ld, g + 1);
        }

        uint32_t sfb[4];
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            sfb[nt] = sm->sBS[st][wx * 32 + nt * 8 + gid];
        }

        if constexpr (A_MODE != 1) {
            float sub[2][4][4];
#pragma unroll
            for (int mt = 0; mt < 2; ++mt)
#pragma unroll
                for (int nt = 0; nt < 4; ++nt)
#pragma unroll
                    for (int c = 0; c < 4; ++c) sub[mt][nt][c] = 0.0f;

            auto step_ks = [&](auto ks_tag) {
                constexpr int KS = decltype(ks_tag)::value;
                const int k_byte = KS * 32;
                uint32_t a0[2], a1[2], a2[2], a3[2];
#pragma unroll
                for (int mt = 0; mt < 2; ++mt) {
                    const int ar = wy * 32 + mt * 16 + (lane & 15);
                    const int ac = k_byte + ((lane >> 4) << 4);
                    bw_ldsm4(a0[mt], a1[mt], a2[mt], a3[mt], bw_smem_addr(sm->sA[st] + bw_sw128(ar, ac)));
                }
#pragma unroll
                for (int nt = 0; nt < 4; ++nt) {
                    const int br = wx * 32 + nt * 8 + gid;
                    const int sb_col = (KS * 16) ^ ((br & 3) << 4);
                    const uint16_t p0 = *reinterpret_cast<const uint16_t*>(sm->sB[st] + br * 64 + sb_col + tid_g * 2);
                    const uint16_t p1 = *reinterpret_cast<const uint16_t*>(sm->sB[st] + br * 64 + sb_col + 8 + tid_g * 2);
                    const uint32_t b0 = bw_pack_e2m1_4(p0);
                    const uint32_t b1 = bw_pack_e2m1_4(p1);
#pragma unroll
                    for (int mt = 0; mt < 2; ++mt) {
                        bw_mma_e4m3_e2m1<KS>(sub[mt][nt][0], sub[mt][nt][1], sub[mt][nt][2], sub[mt][nt][3],
                                             a0[mt], a1[mt], a2[mt], a3[mt], b0, b1, sfb[nt]);
                    }
                }
            };
            step_ks(std::integral_constant<int, 0>{});
            step_ks(std::integral_constant<int, 1>{});
            step_ks(std::integral_constant<int, 2>{});
            step_ks(std::integral_constant<int, 3>{});

#pragma unroll
            for (int mt = 0; mt < 2; ++mt) {
                const float sa0 = sm->sAS[st][wy * 32 + mt * 16 + gid];
                const float sa1 = sm->sAS[st][wy * 32 + mt * 16 + gid + 8];
#pragma unroll
                for (int nt = 0; nt < 4; ++nt) {
                    acc[mt][nt][0] = fmaf(sub[mt][nt][0], sa0, acc[mt][nt][0]);
                    acc[mt][nt][1] = fmaf(sub[mt][nt][1], sa0, acc[mt][nt][1]);
                    acc[mt][nt][2] = fmaf(sub[mt][nt][2], sa1, acc[mt][nt][2]);
                    acc[mt][nt][3] = fmaf(sub[mt][nt][3], sa1, acc[mt][nt][3]);
                }
            }
        } else {
            auto step_ks32 = [&](auto ks_tag) {
                constexpr int KS = decltype(ks_tag)::value;
                const int k_byte = KS * 32;
                float sa0[2], sa1[2];
#pragma unroll
                for (int mt = 0; mt < 2; ++mt) {
                    const int gm0 = m0 + wy * 32 + mt * 16 + gid;
                    const int gm1 = gm0 + 8;
                    const int ag  = g * 4 + KS;
                    sa0[mt] = (gm0 < M && AS) ? AS[(size_t)gm0 * as_ld + ag] : 1.0f;
                    sa1[mt] = (gm1 < M && AS) ? AS[(size_t)gm1 * as_ld + ag] : 1.0f;
                }
                uint32_t a0[2], a1[2], a2[2], a3[2];
#pragma unroll
                for (int mt = 0; mt < 2; ++mt) {
                    const int ar = wy * 32 + mt * 16 + (lane & 15);
                    const int ac = k_byte + ((lane >> 4) << 4);
                    bw_ldsm4(a0[mt], a1[mt], a2[mt], a3[mt], bw_smem_addr(sm->sA[st] + bw_sw128(ar, ac)));
                }
#pragma unroll
                for (int nt = 0; nt < 4; ++nt) {
                    const int br = wx * 32 + nt * 8 + gid;
                    const int sb_col = (KS * 16) ^ ((br & 3) << 4);
                    const uint16_t p0 = *reinterpret_cast<const uint16_t*>(sm->sB[st] + br * 64 + sb_col + tid_g * 2);
                    const uint16_t p1 = *reinterpret_cast<const uint16_t*>(sm->sB[st] + br * 64 + sb_col + 8 + tid_g * 2);
                    const uint32_t b0 = bw_pack_e2m1_4(p0);
                    const uint32_t b1 = bw_pack_e2m1_4(p1);
                    float d[2][4];
#pragma unroll
                    for (int mt = 0; mt < 2; ++mt) {
                        d[mt][0] = 0.0f; d[mt][1] = 0.0f; d[mt][2] = 0.0f; d[mt][3] = 0.0f;
                        bw_mma_e4m3_e2m1<KS>(d[mt][0], d[mt][1], d[mt][2], d[mt][3],
                                             a0[mt], a1[mt], a2[mt], a3[mt], b0, b1, sfb[nt]);
                    }
#pragma unroll
                    for (int mt = 0; mt < 2; ++mt) {
                        acc[mt][nt][0] = fmaf(d[mt][0], sa0[mt], acc[mt][nt][0]);
                        acc[mt][nt][1] = fmaf(d[mt][1], sa0[mt], acc[mt][nt][1]);
                        acc[mt][nt][2] = fmaf(d[mt][2], sa1[mt], acc[mt][nt][2]);
                        acc[mt][nt][3] = fmaf(d[mt][3], sa1[mt], acc[mt][nt][3]);
                    }
                }
            };
            step_ks32(std::integral_constant<int, 0>{});
            step_ks32(std::integral_constant<int, 1>{});
            step_ks32(std::integral_constant<int, 2>{});
            step_ks32(std::integral_constant<int, 3>{});
        }
    }

    const bool y_vec2 = ((y_ld & 1) == 0) && (((uintptr_t)Y & 3u) == 0u);
#pragma unroll
    for (int mt = 0; mt < 2; ++mt) {
        const int mr0 = wy * 32 + mt * 16 + gid;
        const int mr1 = mr0 + 8;
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            const int nc0 = n0 + wx * 32 + nt * 8 + 2 * tid_g;
            const int nc1 = nc0 + 1;
            if (y_vec2 && nc1 < N) {
                if (mr0 < m_lim)
                    *reinterpret_cast<uint32_t*>(Y + (size_t)(m0 + mr0) * y_ld + nc0) =
                        bw_pack_bf16x2(acc[mt][nt][0], acc[mt][nt][1]);
                if (mr1 < m_lim)
                    *reinterpret_cast<uint32_t*>(Y + (size_t)(m0 + mr1) * y_ld + nc0) =
                        bw_pack_bf16x2(acc[mt][nt][2], acc[mt][nt][3]);
            } else {
                if (mr0 < m_lim) {
                    if (nc0 < N) Y[(size_t)(m0 + mr0) * y_ld + nc0] = f32_to_bf16(acc[mt][nt][0]);
                    if (nc1 < N) Y[(size_t)(m0 + mr0) * y_ld + nc1] = f32_to_bf16(acc[mt][nt][1]);
                }
                if (mr1 < m_lim) {
                    if (nc0 < N) Y[(size_t)(m0 + mr1) * y_ld + nc0] = f32_to_bf16(acc[mt][nt][2]);
                    if (nc1 < N) Y[(size_t)(m0 + mr1) * y_ld + nc1] = f32_to_bf16(acc[mt][nt][3]);
                }
            }
        }
    }
#endif
}

/* ================================================================== 3b. Native MXFP8A8 (128x64)
 * Full-rate Blackwell sm_120a/121a mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.e4m3.e4m3.ue8m0!
 * Passes packed 4xUE8M0 weight scales directly into the Tensor Core hardware:
 *   - 2x TC throughput vs plain sm_89 mma.sync.e4m3 on sm_120 (avoids half-rate FP32 penalty)
 *   - Zero software UE8M0 decode or inner-loop scale multiplies for a_grp >= 128
 *   - <= 50,176 B SMEM -> 2 CTAs/SM! */
template <bool A_G32>
struct BwMxfp8Smem {
    uint8_t  sA[2][128 * 128];   /* 32,768 B (128B XOR swizzle) */
    uint8_t  sB[2][64 * 128];    /* 16,384 B (128B XOR swizzle) */
    uint32_t sBS[2][64];         /*    512 B (4 packed UE8M0 bytes/row/stage) */
    float    sAS[128];           /*    512 B -> 50,176 B (== 49 KiB -> 2 CTAs/SM!) */
};

template <>
struct BwMxfp8Smem<true> {
    uint8_t  sA[2][128 * 128];   /* 32,768 B (128B XOR swizzle) */
    uint8_t  sB[2][64 * 128];    /* 16,384 B (128B XOR swizzle) */
    uint32_t sBS[2][64];         /*    512 B -> 49,664 B (48.5 KiB -> 2 CTAs/SM, 1 barrier!) */
};

template <int A_MODE> /* 0: a_grp==128, 1: a_grp==32, 2: general a_grp>=128 */
__global__ __launch_bounds__(256, 2) void bw_gemm_mxfp8a8_tc128_kernel(
    const uint8_t* __restrict__ A, const float* __restrict__ AS, int a_grp,
    const uint8_t* __restrict__ B, const uint8_t* __restrict__ BS, uint16_t* __restrict__ Y,
    int M, int N, int K, int a_ld, int b_ld, int y_ld, int as_ld, int bs_ld) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
    extern __shared__ uint8_t sm_raw[];
    BwMxfp8Smem<(A_MODE == 1)>* sm = reinterpret_cast<BwMxfp8Smem<(A_MODE == 1)>*>(sm_raw);

    const int tid   = (int)threadIdx.x;
    const int warp  = tid >> 5;
    const int lane  = tid & 31;
    const int gid   = lane >> 2;
    const int tid_g = lane & 3;
    const int wy    = warp >> 1;  /* 0..3 -> 32 M-rows (2x m16) */
    const int wx    = warp & 1;   /* 0..1 -> 32 N-cols (4x n8) */

    const int num_m = (M + 127) >> 7;
    const int num_n = (N + 63) >> 6;
    const int lin   = (int)blockIdx.x;
    const int gsize = 8 * num_m;
    const int grp   = lin / gsize;
    const int rem   = lin - grp * gsize;
    const int n_in_g = (grp * 8 + 8 <= num_n) ? 8 : (num_n - grp * 8);
    const int by    = rem / n_in_g;
    const int bx    = grp * 8 + (rem - by * n_in_g);

    const int m0 = by * 128;
    const int n0 = bx * 64;
    const int m_lim = (M - m0 < 128) ? (M - m0) : 128;
    const int nstages = K >> 7;

    float acc[2][4][4];
#pragma unroll
    for (int mt = 0; mt < 2; ++mt)
#pragma unroll
        for (int nt = 0; nt < 4; ++nt)
#pragma unroll
            for (int c = 0; c < 4; ++c) acc[mt][nt][c] = 0.0f;

    const int r_sub = tid >> 3;         /* 0..31 */
    const int c_16  = (tid & 7) << 4;   /* 0,16..112 */

    auto issue_stage = [&](int st, int g) {
        const int k0 = g << 7;
#pragma unroll
        for (int r0 = 0; r0 < 128; r0 += 32) {
            const int r = r0 + r_sub;
            const int gm = m0 + r;
            bw_cp_async16(sm->sA[st] + bw_sw128(r, c_16),
                          (gm < M) ? (A + (size_t)gm * a_ld + k0 + c_16) : A, gm < M);
        }
#pragma unroll
        for (int r0 = 0; r0 < 64; r0 += 32) {
            const int r = r0 + r_sub;
            const int gn = n0 + r;
            bw_cp_async16(sm->sB[st] + bw_sw128(r, c_16),
                          (gn < N) ? (B + (size_t)gn * b_ld + k0 + c_16) : B, gn < N);
        }
        bw_cp_commit();
    };

    const int gm_sc = m0 + tid;
    const int gn_sc = n0 + (tid - 128);
    const bool live_as = (A_MODE != 1) && (tid < 128) && (gm_sc < M) && (AS != nullptr);
    const bool live_bs = (tid >= 128 && tid < 192) && (gn_sc < N) && (BS != nullptr);

    issue_stage(0, 0);
    float pref_as = live_as ? AS[(size_t)gm_sc * as_ld] : 1.0f;
    uint32_t pref_bs = live_bs ? bw_ld_bs_u32(BS, gn_sc, bs_ld, 0) : 0x7F7F7F7Fu;

    for (int g = 0; g < nstages; ++g) {
        const int st = g & 1;
        bw_cp_wait<0>();
        if (tid >= 128 && tid < 192) sm->sBS[st][tid - 128] = pref_bs;
        if constexpr (A_MODE != 1) {
            if (tid < 128) sm->sAS[tid] = pref_as;
        }
        __syncthreads();

        if (g + 1 < nstages) {
            issue_stage(st ^ 1, g + 1);
            if constexpr (A_MODE == 0) {
                if (live_as) pref_as = AS[(size_t)gm_sc * as_ld + (g + 1)];
            } else if constexpr (A_MODE == 2) {
                if (live_as) pref_as = AS[(size_t)gm_sc * as_ld + ((g + 1) * 128) / a_grp];
            }
            if (live_bs) pref_bs = bw_ld_bs_u32(BS, gn_sc, bs_ld, g + 1);
        }

        uint32_t sfb[4];
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            sfb[nt] = sm->sBS[st][wx * 32 + nt * 8 + gid];
        }

        if constexpr (A_MODE != 1) {
            float sub[2][4][4];
#pragma unroll
            for (int mt = 0; mt < 2; ++mt)
#pragma unroll
                for (int nt = 0; nt < 4; ++nt)
#pragma unroll
                    for (int c = 0; c < 4; ++c) sub[mt][nt][c] = 0.0f;

            auto step_ks = [&](auto ks_tag) {
                constexpr int KS = decltype(ks_tag)::value;
                const int k_byte = KS * 32;
                uint32_t a0[2], a1[2], a2[2], a3[2];
#pragma unroll
                for (int mt = 0; mt < 2; ++mt) {
                    const int ar = wy * 32 + mt * 16 + (lane & 15);
                    const int ac = k_byte + ((lane >> 4) << 4);
                    bw_ldsm4(a0[mt], a1[mt], a2[mt], a3[mt], bw_smem_addr(sm->sA[st] + bw_sw128(ar, ac)));
                }
#pragma unroll
                for (int nt = 0; nt < 4; ++nt) {
                    const int br_ld = wx * 32 + nt * 8 + (lane & 7);
                    const int bc    = k_byte + (((lane >> 3) & 1) << 4);
                    uint32_t b0, b1;
                    bw_ldsm2(b0, b1, bw_smem_addr(sm->sB[st] + bw_sw128(br_ld, bc)));
#pragma unroll
                    for (int mt = 0; mt < 2; ++mt) {
                        bw_mma_e4m3_ue8m0<KS>(sub[mt][nt][0], sub[mt][nt][1], sub[mt][nt][2], sub[mt][nt][3],
                                              a0[mt], a1[mt], a2[mt], a3[mt], b0, b1, sfb[nt]);
                    }
                }
            };
            step_ks(std::integral_constant<int, 0>{});
            step_ks(std::integral_constant<int, 1>{});
            step_ks(std::integral_constant<int, 2>{});
            step_ks(std::integral_constant<int, 3>{});

#pragma unroll
            for (int mt = 0; mt < 2; ++mt) {
                const float sa0 = sm->sAS[wy * 32 + mt * 16 + gid];
                const float sa1 = sm->sAS[wy * 32 + mt * 16 + gid + 8];
#pragma unroll
                for (int nt = 0; nt < 4; ++nt) {
                    acc[mt][nt][0] = fmaf(sub[mt][nt][0], sa0, acc[mt][nt][0]);
                    acc[mt][nt][1] = fmaf(sub[mt][nt][1], sa0, acc[mt][nt][1]);
                    acc[mt][nt][2] = fmaf(sub[mt][nt][2], sa1, acc[mt][nt][2]);
                    acc[mt][nt][3] = fmaf(sub[mt][nt][3], sa1, acc[mt][nt][3]);
                }
            }
            if (g + 1 < nstages) __syncthreads();
        } else {
            auto step_ks32 = [&](auto ks_tag) {
                constexpr int KS = decltype(ks_tag)::value;
                const int k_byte = KS * 32;
                float sa0[2], sa1[2];
#pragma unroll
                for (int mt = 0; mt < 2; ++mt) {
                    const int gm0 = m0 + wy * 32 + mt * 16 + gid;
                    const int gm1 = gm0 + 8;
                    const int ag  = g * 4 + KS;
                    sa0[mt] = (gm0 < M && AS) ? AS[(size_t)gm0 * as_ld + ag] : 1.0f;
                    sa1[mt] = (gm1 < M && AS) ? AS[(size_t)gm1 * as_ld + ag] : 1.0f;
                }
                uint32_t a0[2], a1[2], a2[2], a3[2];
#pragma unroll
                for (int mt = 0; mt < 2; ++mt) {
                    const int ar = wy * 32 + mt * 16 + (lane & 15);
                    const int ac = k_byte + ((lane >> 4) << 4);
                    bw_ldsm4(a0[mt], a1[mt], a2[mt], a3[mt], bw_smem_addr(sm->sA[st] + bw_sw128(ar, ac)));
                }
#pragma unroll
                for (int nt = 0; nt < 4; ++nt) {
                    const int br_ld = wx * 32 + nt * 8 + (lane & 7);
                    const int bc    = k_byte + (((lane >> 3) & 1) << 4);
                    uint32_t b0, b1;
                    bw_ldsm2(b0, b1, bw_smem_addr(sm->sB[st] + bw_sw128(br_ld, bc)));
                    float d[2][4];
#pragma unroll
                    for (int mt = 0; mt < 2; ++mt) {
                        d[mt][0] = 0.0f; d[mt][1] = 0.0f; d[mt][2] = 0.0f; d[mt][3] = 0.0f;
                        bw_mma_e4m3_ue8m0<KS>(d[mt][0], d[mt][1], d[mt][2], d[mt][3],
                                              a0[mt], a1[mt], a2[mt], a3[mt], b0, b1, sfb[nt]);
                    }
#pragma unroll
                    for (int mt = 0; mt < 2; ++mt) {
                        acc[mt][nt][0] = fmaf(d[mt][0], sa0[mt], acc[mt][nt][0]);
                        acc[mt][nt][1] = fmaf(d[mt][1], sa0[mt], acc[mt][nt][1]);
                        acc[mt][nt][2] = fmaf(d[mt][2], sa1[mt], acc[mt][nt][2]);
                        acc[mt][nt][3] = fmaf(d[mt][3], sa1[mt], acc[mt][nt][3]);
                    }
                }
            };
            step_ks32(std::integral_constant<int, 0>{});
            step_ks32(std::integral_constant<int, 1>{});
            step_ks32(std::integral_constant<int, 2>{});
            step_ks32(std::integral_constant<int, 3>{});
        }
    }

    const bool y_vec2 = ((y_ld & 1) == 0) && (((uintptr_t)Y & 3u) == 0u);
#pragma unroll
    for (int mt = 0; mt < 2; ++mt) {
        const int mr0 = wy * 32 + mt * 16 + gid;
        const int mr1 = mr0 + 8;
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            const int nc0 = n0 + wx * 32 + nt * 8 + 2 * tid_g;
            const int nc1 = nc0 + 1;
            if (y_vec2 && nc1 < N) {
                if (mr0 < m_lim)
                    *reinterpret_cast<uint32_t*>(Y + (size_t)(m0 + mr0) * y_ld + nc0) =
                        bw_pack_bf16x2(acc[mt][nt][0], acc[mt][nt][1]);
                if (mr1 < m_lim)
                    *reinterpret_cast<uint32_t*>(Y + (size_t)(m0 + mr1) * y_ld + nc0) =
                        bw_pack_bf16x2(acc[mt][nt][2], acc[mt][nt][3]);
            } else {
                if (mr0 < m_lim) {
                    if (nc0 < N) Y[(size_t)(m0 + mr0) * y_ld + nc0] = f32_to_bf16(acc[mt][nt][0]);
                    if (nc1 < N) Y[(size_t)(m0 + mr0) * y_ld + nc1] = f32_to_bf16(acc[mt][nt][1]);
                }
                if (mr1 < m_lim) {
                    if (nc0 < N) Y[(size_t)(m0 + mr1) * y_ld + nc0] = f32_to_bf16(acc[mt][nt][2]);
                    if (nc1 < N) Y[(size_t)(m0 + mr1) * y_ld + nc1] = f32_to_bf16(acc[mt][nt][3]);
                }
            }
        }
    }
#endif
}

/* ================================================================== 3b-ocp. Native OCP MXFP8xMXFP8 (BOTH UE8M0)
 * Passes BOTH sfa (A UE8M0[1x32]) and sfb (B UE8M0[1x32]) directly into sm_120a mxf8f6f4.block_scale!
 *   - Direct accumulate into acc[2][4][4] (no sub array -> zero FP32 scale FMAs!)
 *   - 49,664 B SMEM (48.5 KiB -> 2 CTAs/SM, 1-barrier pipeline!):
 *     sBS[2][64] loaded in parallel by 64 threads; sfa loaded ONLY by active tid_g ∈ {0, 1} lanes! */
__global__ __launch_bounds__(256, 2) void bw_gemm_mxfp8_ocp_tc128_kernel(
    const uint8_t* __restrict__ A, const uint8_t* __restrict__ AS_u8,
    const uint8_t* __restrict__ B, const uint8_t* __restrict__ BS_u8, uint16_t* __restrict__ Y,
    int M, int N, int K, int a_ld, int b_ld, int y_ld, int as_ld, int bs_ld) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
    extern __shared__ uint8_t sm_raw[];
    BwMxfp8Smem<true>* sm = reinterpret_cast<BwMxfp8Smem<true>*>(sm_raw);

    const int tid   = (int)threadIdx.x;
    const int warp  = tid >> 5;
    const int lane  = tid & 31;
    const int gid   = lane >> 2;
    const int tid_g = lane & 3;
    const int wy    = warp >> 1;
    const int wx    = warp & 1;

    const int num_m = (M + 127) >> 7;
    const int num_n = (N + 63) >> 6;
    const int lin   = (int)blockIdx.x;
    const int gsize = 8 * num_m;
    const int grp   = lin / gsize;
    const int rem   = lin - grp * gsize;
    const int n_in_g = (grp * 8 + 8 <= num_n) ? 8 : (num_n - grp * 8);
    const int by    = rem / n_in_g;
    const int bx    = grp * 8 + (rem - by * n_in_g);

    const int m0 = by * 128;
    const int n0 = bx * 64;
    const int m_lim = (M - m0 < 128) ? (M - m0) : 128;
    const int nstages = K >> 7;

    float acc[2][4][4];
#pragma unroll
    for (int mt = 0; mt < 2; ++mt)
#pragma unroll
        for (int nt = 0; nt < 4; ++nt)
#pragma unroll
            for (int c = 0; c < 4; ++c) acc[mt][nt][c] = 0.0f;

    const int r_sub = tid >> 3;
    const int c_16  = (tid & 7) << 4;

    auto issue_stage = [&](int st, int g) {
        const int k0 = g << 7;
#pragma unroll
        for (int r0 = 0; r0 < 128; r0 += 32) {
            const int r = r0 + r_sub;
            const int gm = m0 + r;
            bw_cp_async16(sm->sA[st] + bw_sw128(r, c_16),
                          (gm < M) ? (A + (size_t)gm * a_ld + k0 + c_16) : A, gm < M);
        }
#pragma unroll
        for (int r0 = 0; r0 < 64; r0 += 32) {
            const int r = r0 + r_sub;
            const int gn = n0 + r;
            bw_cp_async16(sm->sB[st] + bw_sw128(r, c_16),
                          (gn < N) ? (B + (size_t)gn * b_ld + k0 + c_16) : B, gn < N);
        }
        bw_cp_commit();
    };

    const int gn_sc = n0 + (tid - 128);
    const bool live_bs = (tid >= 128 && tid < 192) && (gn_sc < N) && (BS_u8 != nullptr);
    const bool need_sfa = ((tid_g & 2) == 0) && (AS_u8 != nullptr);
    const int sfa_gm0 = m0 + wy * 32 + gid + ((tid_g & 1) << 3);
    const int sfa_gm1 = sfa_gm0 + 16;

    issue_stage(0, 0);
    uint32_t pref_bs   = live_bs ? bw_ld_bs_u32(BS_u8, gn_sc, bs_ld, 0) : 0x7F7F7F7Fu;
    uint32_t pref_sfa0 = (need_sfa && sfa_gm0 < M) ? bw_ld_bs_u32(AS_u8, sfa_gm0, as_ld, 0) : 0x7F7F7F7Fu;
    uint32_t pref_sfa1 = (need_sfa && sfa_gm1 < M) ? bw_ld_bs_u32(AS_u8, sfa_gm1, as_ld, 0) : 0x7F7F7F7Fu;

    for (int g = 0; g < nstages; ++g) {
        const int st = g & 1;
        bw_cp_wait<0>();
        if (tid >= 128 && tid < 192) sm->sBS[st][tid - 128] = pref_bs;
        const uint32_t sfa[2] = { pref_sfa0, pref_sfa1 };
        __syncthreads();

        if (g + 1 < nstages) {
            issue_stage(st ^ 1, g + 1);
            if (live_bs) pref_bs = bw_ld_bs_u32(BS_u8, gn_sc, bs_ld, g + 1);
            if (need_sfa) {
                if (sfa_gm0 < M) pref_sfa0 = bw_ld_bs_u32(AS_u8, sfa_gm0, as_ld, g + 1);
                if (sfa_gm1 < M) pref_sfa1 = bw_ld_bs_u32(AS_u8, sfa_gm1, as_ld, g + 1);
            }
        }

        uint32_t sfb[4];
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) sfb[nt] = sm->sBS[st][wx * 32 + nt * 8 + gid];

        auto step_ks = [&](auto ks_tag) {
            constexpr int KS = decltype(ks_tag)::value;
            const int k_byte = KS * 32;
            uint32_t a0[2], a1[2], a2[2], a3[2];
#pragma unroll
            for (int mt = 0; mt < 2; ++mt) {
                const int ar = wy * 32 + mt * 16 + (lane & 15);
                const int ac = k_byte + ((lane >> 4) << 4);
                bw_ldsm4(a0[mt], a1[mt], a2[mt], a3[mt], bw_smem_addr(sm->sA[st] + bw_sw128(ar, ac)));
            }
#pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                const int br_ld = wx * 32 + nt * 8 + (lane & 7);
                const int bc    = k_byte + (((lane >> 3) & 1) << 4);
                uint32_t b0, b1;
                bw_ldsm2(b0, b1, bw_smem_addr(sm->sB[st] + bw_sw128(br_ld, bc)));
#pragma unroll
                for (int mt = 0; mt < 2; ++mt) {
                    bw_mma_e4m3_ue8m0_ab<KS>(acc[mt][nt][0], acc[mt][nt][1], acc[mt][nt][2], acc[mt][nt][3],
                                             a0[mt], a1[mt], a2[mt], a3[mt], b0, b1, sfa[mt], sfb[nt]);
                }
            }
        };
        step_ks(std::integral_constant<int, 0>{});
        step_ks(std::integral_constant<int, 1>{});
        step_ks(std::integral_constant<int, 2>{});
        step_ks(std::integral_constant<int, 3>{});
    }

    const bool y_vec2 = ((y_ld & 1) == 0) && (((uintptr_t)Y & 3u) == 0u);
#pragma unroll
    for (int mt = 0; mt < 2; ++mt) {
        const int mr0 = wy * 32 + mt * 16 + gid;
        const int mr1 = mr0 + 8;
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            const int nc0 = n0 + wx * 32 + nt * 8 + 2 * tid_g;
            const int nc1 = nc0 + 1;
            if (y_vec2 && nc1 < N) {
                if (mr0 < m_lim)
                    *reinterpret_cast<uint32_t*>(Y + (size_t)(m0 + mr0) * y_ld + nc0) =
                        bw_pack_bf16x2(acc[mt][nt][0], acc[mt][nt][1]);
                if (mr1 < m_lim)
                    *reinterpret_cast<uint32_t*>(Y + (size_t)(m0 + mr1) * y_ld + nc0) =
                        bw_pack_bf16x2(acc[mt][nt][2], acc[mt][nt][3]);
            } else {
                if (mr0 < m_lim) {
                    if (nc0 < N) Y[(size_t)(m0 + mr0) * y_ld + nc0] = f32_to_bf16(acc[mt][nt][0]);
                    if (nc1 < N) Y[(size_t)(m0 + mr0) * y_ld + nc1] = f32_to_bf16(acc[mt][nt][1]);
                }
                if (mr1 < m_lim) {
                    if (nc0 < N) Y[(size_t)(m0 + mr1) * y_ld + nc0] = f32_to_bf16(acc[mt][nt][2]);
                    if (nc1 < N) Y[(size_t)(m0 + mr1) * y_ld + nc1] = f32_to_bf16(acc[mt][nt][3]);
                }
            }
        }
    }
#endif
}

__global__ __launch_bounds__(128) void bw_gemm_mxfp8_ocp_decode_tc_kernel(
    const uint8_t* __restrict__ A, const uint8_t* __restrict__ AS_u8,
    const uint8_t* __restrict__ B, const uint8_t* __restrict__ BS_u8, uint16_t* __restrict__ Y,
    int M, int N, int K, int a_ld, int b_ld, int y_ld, int as_ld, int bs_ld) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
    const int tid   = (int)threadIdx.x;
    const int warp  = tid >> 5;
    const int lane  = tid & 31;
    const int gid   = lane >> 2;
    const int tid_g = lane & 3;

    const int n0    = (int)blockIdx.x * 8;
    const int b_row = n0 + gid;
    const bool live_b = (b_row < N);
    const int ngrp  = K >> 7;

    uint4 pre_lo = make_uint4(0u, 0u, 0u, 0u);
    uint4 pre_hi = make_uint4(0u, 0u, 0u, 0u);
    uint32_t pre_sfb = 0x7F7F7F7Fu;
    if (live_b && warp < ngrp) {
        const uint8_t* bp0 = B + (size_t)b_row * b_ld + (size_t)warp * 128;
        pre_lo = ld_cs_u4(bp0 + tid_g * 16);
        pre_hi = ld_cs_u4(bp0 + 64 + tid_g * 16);
        if (BS_u8) pre_sfb = bw_ld_bs_u32(BS_u8, b_row, bs_ld, warp);
    }
    pdl_wait();

    __shared__ float sOut[4][16][8];
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    const int ar0 = gid;
    const int ar1 = gid + 8;
    const bool live_a0 = (ar0 < M);
    const bool live_a1 = (ar1 < M);
    const int sfa_row  = gid + ((tid_g & 1) << 3);
    const bool live_sfa = (AS_u8 != nullptr) && (sfa_row < M);

    for (int g = warp; g < ngrp; g += 4) {
        uint4 b_lo, b_hi;
        uint32_t sfb = 0x7F7F7F7Fu;
        if (g == warp) {
            b_lo = pre_lo; b_hi = pre_hi; sfb = pre_sfb;
        } else if (live_b) {
            const uint8_t* bp = B + (size_t)b_row * b_ld + (size_t)g * 128;
            b_lo = ld_cs_u4(bp + tid_g * 16);
            b_hi = ld_cs_u4(bp + 64 + tid_g * 16);
            if (BS_u8) sfb = bw_ld_bs_u32(BS_u8, b_row, bs_ld, g);
        } else {
            b_lo = make_uint4(0u, 0u, 0u, 0u);
            b_hi = make_uint4(0u, 0u, 0u, 0u);
        }
        const uint32_t sfa = live_sfa ? bw_ld_bs_u32(AS_u8, sfa_row, as_ld, g) : 0x7F7F7F7Fu;

        const uint32_t bx[4] = {b_lo.x, b_lo.y, b_lo.z, b_lo.w};
        const uint32_t by[4] = {b_hi.x, b_hi.y, b_hi.z, b_hi.w};
        auto get_w = [&](const uint32_t v[4], int src_tg) -> uint32_t {
            const int src = (gid << 2) | src_tg;
            const uint32_t r0 = __shfl_sync(0xFFFFFFFFu, v[0], src);
            const uint32_t r1 = __shfl_sync(0xFFFFFFFFu, v[1], src);
            const uint32_t r2 = __shfl_sync(0xFFFFFFFFu, v[2], src);
            const uint32_t r3 = __shfl_sync(0xFFFFFFFFu, v[3], src);
            return (tid_g == 0) ? r0 : (tid_g == 1) ? r1 : (tid_g == 2) ? r2 : r3;
        };
        const uint32_t b0s[4] = { get_w(bx, 0), get_w(bx, 2), get_w(by, 0), get_w(by, 2) };
        const uint32_t b1s[4] = { get_w(bx, 1), get_w(bx, 3), get_w(by, 1), get_w(by, 3) };

        const uint8_t* ap0 = live_a0 ? (A + (size_t)ar0 * a_ld + (size_t)g * 128) : A;
        const uint8_t* ap1 = live_a1 ? (A + (size_t)ar1 * a_ld + (size_t)g * 128) : A;

        auto step_ks = [&](auto ks_tag) {
            constexpr int KS = decltype(ks_tag)::value;
            const int ko = KS * 32 + tid_g * 4;
            const uint32_t a0 = live_a0 ? *reinterpret_cast<const uint32_t*>(ap0 + ko) : 0u;
            const uint32_t a2 = live_a0 ? *reinterpret_cast<const uint32_t*>(ap0 + ko + 16) : 0u;
            const uint32_t a1 = live_a1 ? *reinterpret_cast<const uint32_t*>(ap1 + ko) : 0u;
            const uint32_t a3 = live_a1 ? *reinterpret_cast<const uint32_t*>(ap1 + ko + 16) : 0u;
            bw_mma_e4m3_ue8m0_ab<KS>(acc[0], acc[1], acc[2], acc[3], a0, a1, a2, a3, b0s[KS], b1s[KS], sfa, sfb);
        };
        step_ks(std::integral_constant<int, 0>{});
        step_ks(std::integral_constant<int, 1>{});
        step_ks(std::integral_constant<int, 2>{});
        step_ks(std::integral_constant<int, 3>{});
    }

    sOut[warp][gid][2 * tid_g]         = acc[0];
    sOut[warp][gid][2 * tid_g + 1]     = acc[1];
    sOut[warp][gid + 8][2 * tid_g]     = acc[2];
    sOut[warp][gid + 8][2 * tid_g + 1] = acc[3];
    __syncthreads();

    pdl_launch_dependents();
    if (tid < M * 8) {
        const int m = tid >> 3;
        const int c = tid & 7;
        if (n0 + c < N) {
            const float v = sOut[0][m][c] + sOut[1][m][c] + sOut[2][m][c] + sOut[3][m][c];
            Y[(size_t)m * y_ld + n0 + c] = f32_to_bf16(v);
        }
    }
#endif
}

/* ================================================================== 3c. Native MXFP8 TC Decode (M=1..16, PDL2)
 * Uses Blackwell full-rate mxf8f6f4.block_scale UE8M0 m16n8k32 directly for M=1..16!
 * Identical 4-warp split-K structure to bw_gemm_fp8_decode_tc_kernel -> ~850+ GB/s flat across M=1..16. */
template <int A_MODE> /* 0: a_grp==128 (zero div!), 1: a_grp==32, 2: general a_grp>=128 */
__global__ __launch_bounds__(128) void bw_gemm_mxfp8_decode_tc_kernel(
    const uint8_t* __restrict__ A, const float* __restrict__ AS, int a_grp,
    const uint8_t* __restrict__ B, const uint8_t* __restrict__ BS, uint16_t* __restrict__ Y,
    int M, int N, int K, int a_ld, int b_ld, int y_ld, int as_ld, int bs_ld) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
    const int tid   = (int)threadIdx.x;
    const int warp  = tid >> 5;
    const int lane  = tid & 31;
    const int gid   = lane >> 2;  /* 0..7 */
    const int tid_g = lane & 3;   /* 0..3 */

    const int n0    = (int)blockIdx.x * 8;
    const int b_row = n0 + gid;
    const bool live_b = (b_row < N);
    const int ngrp  = K >> 7;

    /* PDL2: prefetch first 128B weight group + packed 4xUE8M0 scales BEFORE pdl_wait(). */
    uint4 pre_lo = make_uint4(0u, 0u, 0u, 0u);
    uint4 pre_hi = make_uint4(0u, 0u, 0u, 0u);
    uint32_t pre_sfb = 0x7F7F7F7Fu;
    if (live_b && warp < ngrp) {
        const uint8_t* bp0 = B + (size_t)b_row * b_ld + (size_t)warp * 128;
        pre_lo = ld_cs_u4(bp0 + tid_g * 16);
        pre_hi = ld_cs_u4(bp0 + 64 + tid_g * 16);
        if (BS) pre_sfb = bw_ld_bs_u32(BS, b_row, bs_ld, warp);
    }
    pdl_wait();

    __shared__ float sOut[4][16][8];
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    const int ar0 = gid;
    const int ar1 = gid + 8;
    const bool live_a0 = (ar0 < M);
    const bool live_a1 = (ar1 < M);

    for (int g = warp; g < ngrp; g += 4) {
        uint4 b_lo, b_hi;
        uint32_t sfb = 0x7F7F7F7Fu;
        if (g == warp) {
            b_lo = pre_lo; b_hi = pre_hi; sfb = pre_sfb;
        } else if (live_b) {
            const uint8_t* bp = B + (size_t)b_row * b_ld + (size_t)g * 128;
            b_lo = ld_cs_u4(bp + tid_g * 16);
            b_hi = ld_cs_u4(bp + 64 + tid_g * 16);
            if (BS) sfb = bw_ld_bs_u32(BS, b_row, bs_ld, g);
        } else {
            b_lo = make_uint4(0u, 0u, 0u, 0u);
            b_hi = make_uint4(0u, 0u, 0u, 0u);
        }

        const uint32_t bx[4] = {b_lo.x, b_lo.y, b_lo.z, b_lo.w};
        const uint32_t by[4] = {b_hi.x, b_hi.y, b_hi.z, b_hi.w};
        auto get_w = [&](const uint32_t v[4], int src_tg) -> uint32_t {
            const int src = (gid << 2) | src_tg;
            const uint32_t r0 = __shfl_sync(0xFFFFFFFFu, v[0], src);
            const uint32_t r1 = __shfl_sync(0xFFFFFFFFu, v[1], src);
            const uint32_t r2 = __shfl_sync(0xFFFFFFFFu, v[2], src);
            const uint32_t r3 = __shfl_sync(0xFFFFFFFFu, v[3], src);
            return (tid_g == 0) ? r0 : (tid_g == 1) ? r1 : (tid_g == 2) ? r2 : r3;
        };
        const uint32_t b0s[4] = { get_w(bx, 0), get_w(bx, 2), get_w(by, 0), get_w(by, 2) };
        const uint32_t b1s[4] = { get_w(bx, 1), get_w(bx, 3), get_w(by, 1), get_w(by, 3) };

        const uint8_t* ap0 = live_a0 ? (A + (size_t)ar0 * a_ld + (size_t)g * 128) : A;
        const uint8_t* ap1 = live_a1 ? (A + (size_t)ar1 * a_ld + (size_t)g * 128) : A;

        if constexpr (A_MODE != 1) {
            float sub[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            auto step_ks = [&](auto ks_tag) {
                constexpr int KS = decltype(ks_tag)::value;
                const int ko = KS * 32 + tid_g * 4;
                const uint32_t a0 = live_a0 ? *reinterpret_cast<const uint32_t*>(ap0 + ko) : 0u;
                const uint32_t a2 = live_a0 ? *reinterpret_cast<const uint32_t*>(ap0 + ko + 16) : 0u;
                const uint32_t a1 = live_a1 ? *reinterpret_cast<const uint32_t*>(ap1 + ko) : 0u;
                const uint32_t a3 = live_a1 ? *reinterpret_cast<const uint32_t*>(ap1 + ko + 16) : 0u;
                bw_mma_e4m3_ue8m0<KS>(sub[0], sub[1], sub[2], sub[3], a0, a1, a2, a3, b0s[KS], b1s[KS], sfb);
            };
            step_ks(std::integral_constant<int, 0>{});
            step_ks(std::integral_constant<int, 1>{});
            step_ks(std::integral_constant<int, 2>{});
            step_ks(std::integral_constant<int, 3>{});

            const int ag = (A_MODE == 0) ? g : ((g * 128) / a_grp);
            const float sa0 = live_a0 ? (AS ? AS[(size_t)ar0 * as_ld + ag] : 1.0f) : 0.0f;
            const float sa1 = live_a1 ? (AS ? AS[(size_t)ar1 * as_ld + ag] : 1.0f) : 0.0f;
            acc[0] = fmaf(sub[0], sa0, acc[0]);
            acc[1] = fmaf(sub[1], sa0, acc[1]);
            acc[2] = fmaf(sub[2], sa1, acc[2]);
            acc[3] = fmaf(sub[3], sa1, acc[3]);
        } else {
            auto step_ks32 = [&](auto ks_tag) {
                constexpr int KS = decltype(ks_tag)::value;
                const int ko = KS * 32 + tid_g * 4;
                const uint32_t a0 = live_a0 ? *reinterpret_cast<const uint32_t*>(ap0 + ko) : 0u;
                const uint32_t a2 = live_a0 ? *reinterpret_cast<const uint32_t*>(ap0 + ko + 16) : 0u;
                const uint32_t a1 = live_a1 ? *reinterpret_cast<const uint32_t*>(ap1 + ko) : 0u;
                const uint32_t a3 = live_a1 ? *reinterpret_cast<const uint32_t*>(ap1 + ko + 16) : 0u;
                float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
                bw_mma_e4m3_ue8m0<KS>(d0, d1, d2, d3, a0, a1, a2, a3, b0s[KS], b1s[KS], sfb);
                const int ag = g * 4 + KS;
                const float sa0 = live_a0 ? (AS ? AS[(size_t)ar0 * as_ld + ag] : 1.0f) : 0.0f;
                const float sa1 = live_a1 ? (AS ? AS[(size_t)ar1 * as_ld + ag] : 1.0f) : 0.0f;
                acc[0] = fmaf(d0, sa0, acc[0]);
                acc[1] = fmaf(d1, sa0, acc[1]);
                acc[2] = fmaf(d2, sa1, acc[2]);
                acc[3] = fmaf(d3, sa1, acc[3]);
            };
            step_ks32(std::integral_constant<int, 0>{});
            step_ks32(std::integral_constant<int, 1>{});
            step_ks32(std::integral_constant<int, 2>{});
            step_ks32(std::integral_constant<int, 3>{});
        }
    }

    sOut[warp][gid][2 * tid_g]         = acc[0];
    sOut[warp][gid][2 * tid_g + 1]     = acc[1];
    sOut[warp][gid + 8][2 * tid_g]     = acc[2];
    sOut[warp][gid + 8][2 * tid_g + 1] = acc[3];
    __syncthreads();

    pdl_launch_dependents();
    if (tid < M * 8) {
        const int m = tid >> 3;
        const int c = tid & 7;
        if (n0 + c < N) {
            const float v = sOut[0][m][c] + sOut[1][m][c] + sOut[2][m][c] + sOut[3][m][c];
            Y[(size_t)m * y_ld + n0 + c] = f32_to_bf16(v);
        }
    }
#endif
}

/* ================================================================== 3d. Native MXFP4 TC Decode (M=1..16, PDL2)
 * Uses Blackwell native mxf8f6f4.block_scale.e4m3.e2m1 directly for M=1..16!
 * Single 16B ld_cs_u4/lane (= 64B = 128 E2M1 weights per row) + in-warp broadcast + 4-op PRMT pack. */
template <int A_MODE> /* 0: a_grp==128 (zero div!), 1: a_grp==32, 2: general a_grp>=128 */
__global__ __launch_bounds__(128) void bw_gemm_mxfp4_decode_tc_kernel(
    const uint8_t* __restrict__ A, const float* __restrict__ AS, int a_grp,
    const uint8_t* __restrict__ B, const uint8_t* __restrict__ BS, uint16_t* __restrict__ Y,
    int M, int N, int K, int a_ld, int b_row_bytes, int y_ld, int as_ld, int bs_ld) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
    const int tid   = (int)threadIdx.x;
    const int warp  = tid >> 5;
    const int lane  = tid & 31;
    const int gid   = lane >> 2;  /* 0..7 */
    const int tid_g = lane & 3;   /* 0..3 */

    const int n0    = (int)blockIdx.x * 8;
    const int b_row = n0 + gid;
    const bool live_b = (b_row < N);
    const int ngrp  = K >> 7;

    uint4 pre_bv = make_uint4(0u, 0u, 0u, 0u);
    uint32_t pre_sfb = 0x7F7F7F7Fu;
    if (live_b && warp < ngrp) {
        pre_bv = ld_cs_u4(B + (size_t)b_row * b_row_bytes + (size_t)warp * 64 + tid_g * 16);
        if (BS) pre_sfb = bw_ld_bs_u32(BS, b_row, bs_ld, warp);
    }
    pdl_wait();

    __shared__ float sOut[4][16][8];
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    const int ar0 = gid;
    const int ar1 = gid + 8;
    const bool live_a0 = (ar0 < M);
    const bool live_a1 = (ar1 < M);

    for (int g = warp; g < ngrp; g += 4) {
        uint4 bv = make_uint4(0u, 0u, 0u, 0u);
        uint32_t sfb = 0x7F7F7F7Fu;
        if (g == warp) {
            bv = pre_bv; sfb = pre_sfb;
        } else if (live_b) {
            bv = ld_cs_u4(B + (size_t)b_row * b_row_bytes + (size_t)g * 64 + tid_g * 16);
            if (BS) sfb = bw_ld_bs_u32(BS, b_row, bs_ld, g);
        }

        const uint8_t* ap0 = live_a0 ? (A + (size_t)ar0 * a_ld + (size_t)g * 128) : A;
        const uint8_t* ap1 = live_a1 ? (A + (size_t)ar1 * a_ld + (size_t)g * 128) : A;

        if constexpr (A_MODE != 1) {
            float sub[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            auto step_ks = [&](auto ks_tag) {
                constexpr int KS = decltype(ks_tag)::value;
                const int src = (gid << 2) | KS;
                const uint32_t w0 = __shfl_sync(0xFFFFFFFFu, bv.x, src);
                const uint32_t w1 = __shfl_sync(0xFFFFFFFFu, bv.y, src);
                const uint32_t w2 = __shfl_sync(0xFFFFFFFFu, bv.z, src);
                const uint32_t w3 = __shfl_sync(0xFFFFFFFFu, bv.w, src);
                const uint16_t p0 = (tid_g == 0) ? (uint16_t)(w0 & 0xFFFFu) :
                                    (tid_g == 1) ? (uint16_t)(w0 >> 16) :
                                    (tid_g == 2) ? (uint16_t)(w1 & 0xFFFFu) : (uint16_t)(w1 >> 16);
                const uint16_t p1 = (tid_g == 0) ? (uint16_t)(w2 & 0xFFFFu) :
                                    (tid_g == 1) ? (uint16_t)(w2 >> 16) :
                                    (tid_g == 2) ? (uint16_t)(w3 & 0xFFFFu) : (uint16_t)(w3 >> 16);
                const uint32_t b0 = bw_pack_e2m1_4(p0);
                const uint32_t b1 = bw_pack_e2m1_4(p1);
                const int ko = KS * 32 + tid_g * 4;
                const uint32_t a0 = live_a0 ? *reinterpret_cast<const uint32_t*>(ap0 + ko) : 0u;
                const uint32_t a2 = live_a0 ? *reinterpret_cast<const uint32_t*>(ap0 + ko + 16) : 0u;
                const uint32_t a1 = live_a1 ? *reinterpret_cast<const uint32_t*>(ap1 + ko) : 0u;
                const uint32_t a3 = live_a1 ? *reinterpret_cast<const uint32_t*>(ap1 + ko + 16) : 0u;
                bw_mma_e4m3_e2m1<KS>(sub[0], sub[1], sub[2], sub[3], a0, a1, a2, a3, b0, b1, sfb);
            };
            step_ks(std::integral_constant<int, 0>{});
            step_ks(std::integral_constant<int, 1>{});
            step_ks(std::integral_constant<int, 2>{});
            step_ks(std::integral_constant<int, 3>{});

            const int ag = (A_MODE == 0) ? g : ((g * 128) / a_grp);
            const float sa0 = live_a0 ? (AS ? AS[(size_t)ar0 * as_ld + ag] : 1.0f) : 0.0f;
            const float sa1 = live_a1 ? (AS ? AS[(size_t)ar1 * as_ld + ag] : 1.0f) : 0.0f;
            acc[0] = fmaf(sub[0], sa0, acc[0]);
            acc[1] = fmaf(sub[1], sa0, acc[1]);
            acc[2] = fmaf(sub[2], sa1, acc[2]);
            acc[3] = fmaf(sub[3], sa1, acc[3]);
        } else {
            auto step_ks32 = [&](auto ks_tag) {
                constexpr int KS = decltype(ks_tag)::value;
                const int src = (gid << 2) | KS;
                const uint32_t w0 = __shfl_sync(0xFFFFFFFFu, bv.x, src);
                const uint32_t w1 = __shfl_sync(0xFFFFFFFFu, bv.y, src);
                const uint32_t w2 = __shfl_sync(0xFFFFFFFFu, bv.z, src);
                const uint32_t w3 = __shfl_sync(0xFFFFFFFFu, bv.w, src);
                const uint16_t p0 = (tid_g == 0) ? (uint16_t)(w0 & 0xFFFFu) :
                                    (tid_g == 1) ? (uint16_t)(w0 >> 16) :
                                    (tid_g == 2) ? (uint16_t)(w1 & 0xFFFFu) : (uint16_t)(w1 >> 16);
                const uint16_t p1 = (tid_g == 0) ? (uint16_t)(w2 & 0xFFFFu) :
                                    (tid_g == 1) ? (uint16_t)(w2 >> 16) :
                                    (tid_g == 2) ? (uint16_t)(w3 & 0xFFFFu) : (uint16_t)(w3 >> 16);
                const uint32_t b0 = bw_pack_e2m1_4(p0);
                const uint32_t b1 = bw_pack_e2m1_4(p1);
                const int ko = KS * 32 + tid_g * 4;
                const uint32_t a0 = live_a0 ? *reinterpret_cast<const uint32_t*>(ap0 + ko) : 0u;
                const uint32_t a2 = live_a0 ? *reinterpret_cast<const uint32_t*>(ap0 + ko + 16) : 0u;
                const uint32_t a1 = live_a1 ? *reinterpret_cast<const uint32_t*>(ap1 + ko) : 0u;
                const uint32_t a3 = live_a1 ? *reinterpret_cast<const uint32_t*>(ap1 + ko + 16) : 0u;
                float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
                bw_mma_e4m3_e2m1<KS>(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1, sfb);
                const int ag = g * 4 + KS;
                const float sa0 = live_a0 ? (AS ? AS[(size_t)ar0 * as_ld + ag] : 1.0f) : 0.0f;
                const float sa1 = live_a1 ? (AS ? AS[(size_t)ar1 * as_ld + ag] : 1.0f) : 0.0f;
                acc[0] = fmaf(d0, sa0, acc[0]);
                acc[1] = fmaf(d1, sa0, acc[1]);
                acc[2] = fmaf(d2, sa1, acc[2]);
                acc[3] = fmaf(d3, sa1, acc[3]);
            };
            step_ks32(std::integral_constant<int, 0>{});
            step_ks32(std::integral_constant<int, 1>{});
            step_ks32(std::integral_constant<int, 2>{});
            step_ks32(std::integral_constant<int, 3>{});
        }
    }

    sOut[warp][gid][2 * tid_g]         = acc[0];
    sOut[warp][gid][2 * tid_g + 1]     = acc[1];
    sOut[warp][gid + 8][2 * tid_g]     = acc[2];
    sOut[warp][gid + 8][2 * tid_g + 1] = acc[3];
    __syncthreads();

    pdl_launch_dependents();
    if (tid < M * 8) {
        const int m = tid >> 3;
        const int c = tid & 7;
        if (n0 + c < N) {
            const float v = sOut[0][m][c] + sOut[1][m][c] + sOut[2][m][c] + sOut[3][m][c];
            Y[(size_t)m * y_ld + n0 + c] = f32_to_bf16(v);
        }
    }
#endif
}

/* ================================================================== 3e. Native NVFP4 (F32 blk-16) TC Decode & Prefill
 * Splits each 32-element m16n8k32.e4m3.e2m1 MMA into exact 16-element half-blocks
 * ((a0,a1,0,0) x (b0,0) and (0,0,a2,a3) x (0,b1)) so F32 block-16 scales apply with full precision! */
template <bool A_G128>
__global__ __launch_bounds__(128) void bw_gemm_nvfp4_decode_tc_kernel(
    const uint8_t* __restrict__ A, const float* __restrict__ AS, int a_grp,
    const uint8_t* __restrict__ B, const float* __restrict__ BS, uint16_t* __restrict__ Y,
    int M, int N, int K, int a_ld, int b_row_bytes, int y_ld, int as_ld, int bs_ld) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
    const int tid   = (int)threadIdx.x;
    const int warp  = tid >> 5;
    const int lane  = tid & 31;
    const int gid   = lane >> 2;  /* 0..7 */
    const int tid_g = lane & 3;   /* 0..3 */

    const int n0    = (int)blockIdx.x * 8;
    const int b_row = n0 + gid;
    const bool live_b = (b_row < N);
    const int ngrp  = K >> 7;

    uint4 pre_bv = make_uint4(0u, 0u, 0u, 0u);
    float2 pre_s2 = make_float2(1.0f, 1.0f);
    if (live_b && warp < ngrp) {
        pre_bv = ld_cs_u4(B + (size_t)b_row * b_row_bytes + (size_t)warp * 64 + tid_g * 16);
        if (BS) {
            const float* sp = BS + (size_t)b_row * bs_ld + (size_t)warp * 8 + tid_g * 2;
            pre_s2 = make_float2(sp[0], sp[1]);
        }
    }
    pdl_wait();

    __shared__ float sOut[4][16][8];
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    const int ar0 = gid;
    const int ar1 = gid + 8;
    const bool live_a0 = (ar0 < M);
    const bool live_a1 = (ar1 < M);

    for (int g = warp; g < ngrp; g += 4) {
        uint4 bv = make_uint4(0u, 0u, 0u, 0u);
        float2 s2 = make_float2(1.0f, 1.0f);
        if (g == warp) {
            bv = pre_bv; s2 = pre_s2;
        } else if (live_b) {
            bv = ld_cs_u4(B + (size_t)b_row * b_row_bytes + (size_t)g * 64 + tid_g * 16);
            if (BS) {
                const float* sp = BS + (size_t)b_row * bs_ld + (size_t)g * 8 + tid_g * 2;
                s2 = make_float2(sp[0], sp[1]);
            }
        }

        const uint8_t* ap0 = live_a0 ? (A + (size_t)ar0 * a_ld + (size_t)g * 128) : A;
        const uint8_t* ap1 = live_a1 ? (A + (size_t)ar1 * a_ld + (size_t)g * 128) : A;
        float sa0_g = 1.0f, sa1_g = 1.0f;
        if constexpr (A_G128) {
            sa0_g = live_a0 ? (AS ? AS[(size_t)ar0 * as_ld + g] : 1.0f) : 0.0f;
            sa1_g = live_a1 ? (AS ? AS[(size_t)ar1 * as_ld + g] : 1.0f) : 0.0f;
        }

#pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            const int src = (gid << 2) | ks;
            const uint32_t w0 = __shfl_sync(0xFFFFFFFFu, bv.x, src);
            const uint32_t w1 = __shfl_sync(0xFFFFFFFFu, bv.y, src);
            const uint32_t w2 = __shfl_sync(0xFFFFFFFFu, bv.z, src);
            const uint32_t w3 = __shfl_sync(0xFFFFFFFFu, bv.w, src);
            const uint16_t p0 = (tid_g == 0) ? (uint16_t)(w0 & 0xFFFFu) :
                                (tid_g == 1) ? (uint16_t)(w0 >> 16) :
                                (tid_g == 2) ? (uint16_t)(w1 & 0xFFFFu) : (uint16_t)(w1 >> 16);
            const uint16_t p1 = (tid_g == 0) ? (uint16_t)(w2 & 0xFFFFu) :
                                (tid_g == 1) ? (uint16_t)(w2 >> 16) :
                                (tid_g == 2) ? (uint16_t)(w3 & 0xFFFFu) : (uint16_t)(w3 >> 16);
            const uint32_t b0 = bw_pack_e2m1_4(p0);
            const uint32_t b1 = bw_pack_e2m1_4(p1);

            const int sc_l0 = ((2 * tid_g) << 2) | ks;
            const int sc_l1 = ((2 * tid_g + 1) << 2) | ks;
            const float sb_lo0 = __shfl_sync(0xFFFFFFFFu, s2.x, sc_l0);
            const float sb_lo1 = __shfl_sync(0xFFFFFFFFu, s2.x, sc_l1);
            const float sb_hi0 = __shfl_sync(0xFFFFFFFFu, s2.y, sc_l0);
            const float sb_hi1 = __shfl_sync(0xFFFFFFFFu, s2.y, sc_l1);

            const int ko = ks * 32 + tid_g * 4;
            const uint32_t a0 = live_a0 ? *reinterpret_cast<const uint32_t*>(ap0 + ko) : 0u;
            const uint32_t a2 = live_a0 ? *reinterpret_cast<const uint32_t*>(ap0 + ko + 16) : 0u;
            const uint32_t a1 = live_a1 ? *reinterpret_cast<const uint32_t*>(ap1 + ko) : 0u;
            const uint32_t a3 = live_a1 ? *reinterpret_cast<const uint32_t*>(ap1 + ko + 16) : 0u;

            float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
            float e0 = 0.0f, e1 = 0.0f, e2 = 0.0f, e3 = 0.0f;
            bw_mma_e4m3_e2m1<0>(d0, d1, d2, d3, a0, a1, 0u, 0u, b0, 0u, 0x7Fu);
            bw_mma_e4m3_e2m1<0>(e0, e1, e2, e3, 0u, 0u, a2, a3, 0u, b1, 0x7Fu);

            if constexpr (A_G128) {
                acc[0] = fmaf(fmaf(d0, sb_lo0, e0 * sb_hi0), sa0_g, acc[0]);
                acc[1] = fmaf(fmaf(d1, sb_lo1, e1 * sb_hi1), sa0_g, acc[1]);
                acc[2] = fmaf(fmaf(d2, sb_lo0, e2 * sb_hi0), sa1_g, acc[2]);
                acc[3] = fmaf(fmaf(d3, sb_lo1, e3 * sb_hi1), sa1_g, acc[3]);
            } else {
                const int ag_lo = (g * 128 + ks * 32) / a_grp;
                const int ag_hi = (g * 128 + ks * 32 + 16) / a_grp;
                const float sa0_lo = live_a0 ? (AS ? AS[(size_t)ar0 * as_ld + ag_lo] : 1.0f) : 0.0f;
                const float sa1_lo = live_a1 ? (AS ? AS[(size_t)ar1 * as_ld + ag_lo] : 1.0f) : 0.0f;
                const float sa0_hi = (ag_hi == ag_lo) ? sa0_lo : (live_a0 ? (AS ? AS[(size_t)ar0 * as_ld + ag_hi] : 1.0f) : 0.0f);
                const float sa1_hi = (ag_hi == ag_lo) ? sa1_lo : (live_a1 ? (AS ? AS[(size_t)ar1 * as_ld + ag_hi] : 1.0f) : 0.0f);
                acc[0] = fmaf(d0 * sa0_lo, sb_lo0, fmaf(e0 * sa0_hi, sb_hi0, acc[0]));
                acc[1] = fmaf(d1 * sa0_lo, sb_lo1, fmaf(e1 * sa0_hi, sb_hi1, acc[1]));
                acc[2] = fmaf(d2 * sa1_lo, sb_lo0, fmaf(e2 * sa1_hi, sb_hi0, acc[2]));
                acc[3] = fmaf(d3 * sa1_lo, sb_lo1, fmaf(e3 * sa1_hi, sb_hi1, acc[3]));
            }
        }
    }

    sOut[warp][gid][2 * tid_g]         = acc[0];
    sOut[warp][gid][2 * tid_g + 1]     = acc[1];
    sOut[warp][gid + 8][2 * tid_g]     = acc[2];
    sOut[warp][gid + 8][2 * tid_g + 1] = acc[3];
    __syncthreads();

    pdl_launch_dependents();
    if (tid < M * 8) {
        const int m = tid >> 3;
        const int c = tid & 7;
        if (n0 + c < N) {
            const float v = sOut[0][m][c] + sOut[1][m][c] + sOut[2][m][c] + sOut[3][m][c];
            Y[(size_t)m * y_ld + n0 + c] = f32_to_bf16(v);
        }
    }
#endif
}

struct BwNvfp4Smem {
    uint8_t sA[2][128 * 128];   /* 32,768 B (128B XOR swizzle) */
    uint8_t sB[2][64 * 64];     /*  8,192 B (64B XOR swizzle) */
    float   sBS[2][64][8];      /*  4,096 B (8 F32 blk-16 scales/row/stage) */
    float   sAS[2][128];        /*  1,024 B -> 46,080 B (<48 KiB, 2 CTAs/SM, 1 barrier!) */
};

template <bool A_G128>
__global__ __launch_bounds__(256, 2) void bw_gemm_nvfp4a8_tc128_kernel(
    const uint8_t* __restrict__ A, const float* __restrict__ AS, int a_grp,
    const uint8_t* __restrict__ B, const float* __restrict__ BS, uint16_t* __restrict__ Y,
    int M, int N, int K, int a_ld, int b_row_bytes, int y_ld, int as_ld, int bs_ld) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
    extern __shared__ uint8_t sm_raw[];
    BwNvfp4Smem* sm = reinterpret_cast<BwNvfp4Smem*>(sm_raw);

    const int tid   = (int)threadIdx.x;
    const int warp  = tid >> 5;
    const int lane  = tid & 31;
    const int gid   = lane >> 2;
    const int tid_g = lane & 3;
    const int wy    = warp >> 1;
    const int wx    = warp & 1;

    const int num_m = (M + 127) >> 7;
    const int num_n = (N + 63) >> 6;
    const int lin   = (int)blockIdx.x;
    const int gsize = 8 * num_m;
    const int grp   = lin / gsize;
    const int rem   = lin - grp * gsize;
    const int n_in_g = (grp * 8 + 8 <= num_n) ? 8 : (num_n - grp * 8);
    const int by    = rem / n_in_g;
    const int bx    = grp * 8 + (rem - by * n_in_g);

    const int m0 = by * 128;
    const int n0 = bx * 64;
    const int m_lim = (M - m0 < 128) ? (M - m0) : 128;
    const int nstages = K >> 7;

    float acc[2][4][4];
#pragma unroll
    for (int mt = 0; mt < 2; ++mt)
#pragma unroll
        for (int nt = 0; nt < 4; ++nt)
#pragma unroll
            for (int c = 0; c < 4; ++c) acc[mt][nt][c] = 0.0f;

    const int r_sub  = tid >> 3;        /* 0..31 */
    const int c_16   = (tid & 7) << 4;  /* 0,16..112 */
    const int br_sub = tid >> 2;        /* 0..63 */
    const int bc_16  = (tid & 3) << 4;  /* 0,16,32,48 */
    const int bs_c2  = (tid & 3) << 1;  /* 0,2,4,6 */
    const int gn_bs  = n0 + br_sub;
    const bool live_bs = (gn_bs < N) && (BS != nullptr);

    auto issue_stage = [&](int st, int g) {
        const int k0 = g << 7;
        const int kb = k0 >> 1;
#pragma unroll
        for (int r0 = 0; r0 < 128; r0 += 32) {
            const int r = r0 + r_sub;
            const int gm = m0 + r;
            bw_cp_async16(sm->sA[st] + bw_sw128(r, c_16),
                          (gm < M) ? (A + (size_t)gm * a_ld + k0 + c_16) : A, gm < M);
        }
        bw_cp_async16(sm->sB[st] + bw_sw64(br_sub, bc_16),
                      (gn_bs < N) ? (B + (size_t)gn_bs * b_row_bytes + kb + bc_16) : B, gn_bs < N);
        bw_cp_commit();
    };

    const int gm_sc  = m0 + tid;
    const bool live_as = A_G128 && (tid < 128) && (gm_sc < M) && (AS != nullptr);

    issue_stage(0, 0);
    float pref_as = live_as ? AS[(size_t)gm_sc * as_ld] : 1.0f;
    float2 pref_bs = make_float2(1.0f, 1.0f);
    if (live_bs) {
        const float* sp = BS + (size_t)gn_bs * bs_ld + bs_c2;
        pref_bs = make_float2(sp[0], sp[1]);
    }

    for (int g = 0; g < nstages; ++g) {
        const int st = g & 1;
        bw_cp_wait<0>();
        sm->sBS[st][br_sub][bs_c2]     = pref_bs.x;
        sm->sBS[st][br_sub][bs_c2 + 1] = pref_bs.y;
        if constexpr (A_G128) {
            if (tid < 128) sm->sAS[st][tid] = pref_as;
        }
        __syncthreads();

        if (g + 1 < nstages) {
            issue_stage(st ^ 1, g + 1);
            if constexpr (A_G128) {
                if (live_as) pref_as = AS[(size_t)gm_sc * as_ld + (g + 1)];
            }
            if (live_bs) {
                const float* sp = BS + (size_t)gn_bs * bs_ld + (size_t)(g + 1) * 8 + bs_c2;
                pref_bs = make_float2(sp[0], sp[1]);
            }
        }

#pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            const int k_byte = ks * 32;
            uint32_t a0[2], a1[2], a2[2], a3[2];
#pragma unroll
            for (int mt = 0; mt < 2; ++mt) {
                const int ar = wy * 32 + mt * 16 + (lane & 15);
                const int ac = k_byte + ((lane >> 4) << 4);
                bw_ldsm4(a0[mt], a1[mt], a2[mt], a3[mt], bw_smem_addr(sm->sA[st] + bw_sw128(ar, ac)));
            }
            if constexpr (A_G128) {
                const float sa0_0 = sm->sAS[st][wy * 32 + gid];
                const float sa1_0 = sm->sAS[st][wy * 32 + gid + 8];
                const float sa0_1 = sm->sAS[st][wy * 32 + 16 + gid];
                const float sa1_1 = sm->sAS[st][wy * 32 + 16 + gid + 8];
#pragma unroll
                for (int nt = 0; nt < 4; ++nt) {
                    const int br = wx * 32 + nt * 8 + gid;
                    const int sb_col = (ks * 16) ^ ((br & 3) << 4);
                    const uint16_t p0 = *reinterpret_cast<const uint16_t*>(sm->sB[st] + br * 64 + sb_col + tid_g * 2);
                    const uint16_t p1 = *reinterpret_cast<const uint16_t*>(sm->sB[st] + br * 64 + sb_col + 8 + tid_g * 2);
                    const uint32_t b0 = bw_pack_e2m1_4(p0);
                    const uint32_t b1 = bw_pack_e2m1_4(p1);
                    const int nc0 = wx * 32 + nt * 8 + 2 * tid_g;
                    const float sb_lo0 = sm->sBS[st][nc0][ks * 2];
                    const float sb_lo1 = sm->sBS[st][nc0 + 1][ks * 2];
                    const float sb_hi0 = sm->sBS[st][nc0][ks * 2 + 1];
                    const float sb_hi1 = sm->sBS[st][nc0 + 1][ks * 2 + 1];
#pragma unroll
                    for (int mt = 0; mt < 2; ++mt) {
                        const float sa0 = (mt == 0) ? sa0_0 : sa0_1;
                        const float sa1 = (mt == 0) ? sa1_0 : sa1_1;
                        float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
                        bw_mma_e4m3_e2m1<0>(d0, d1, d2, d3, a0[mt], a1[mt], 0u, 0u, b0, 0u, 0x7Fu);
                        acc[mt][nt][0] = fmaf(d0 * sa0, sb_lo0, acc[mt][nt][0]);
                        acc[mt][nt][1] = fmaf(d1 * sa0, sb_lo1, acc[mt][nt][1]);
                        acc[mt][nt][2] = fmaf(d2 * sa1, sb_lo0, acc[mt][nt][2]);
                        acc[mt][nt][3] = fmaf(d3 * sa1, sb_lo1, acc[mt][nt][3]);
                        d0 = 0.0f; d1 = 0.0f; d2 = 0.0f; d3 = 0.0f;
                        bw_mma_e4m3_e2m1<0>(d0, d1, d2, d3, 0u, 0u, a2[mt], a3[mt], 0u, b1, 0x7Fu);
                        acc[mt][nt][0] = fmaf(d0 * sa0, sb_hi0, acc[mt][nt][0]);
                        acc[mt][nt][1] = fmaf(d1 * sa0, sb_hi1, acc[mt][nt][1]);
                        acc[mt][nt][2] = fmaf(d2 * sa1, sb_hi0, acc[mt][nt][2]);
                        acc[mt][nt][3] = fmaf(d3 * sa1, sb_hi1, acc[mt][nt][3]);
                    }
                }
            } else {
                const int ag_lo = (g * 128 + ks * 32) / a_grp;
                const int ag_hi = (g * 128 + ks * 32 + 16) / a_grp;
                float sa0_lo[2], sa1_lo[2], sa0_hi[2], sa1_hi[2];
#pragma unroll
                for (int mt = 0; mt < 2; ++mt) {
                    const int gm0 = m0 + wy * 32 + mt * 16 + gid;
                    const int gm1 = gm0 + 8;
                    sa0_lo[mt] = (gm0 < M && AS) ? AS[(size_t)gm0 * as_ld + ag_lo] : 1.0f;
                    sa1_lo[mt] = (gm1 < M && AS) ? AS[(size_t)gm1 * as_ld + ag_lo] : 1.0f;
                    sa0_hi[mt] = (ag_hi == ag_lo) ? sa0_lo[mt] : ((gm0 < M && AS) ? AS[(size_t)gm0 * as_ld + ag_hi] : 1.0f);
                    sa1_hi[mt] = (ag_hi == ag_lo) ? sa1_lo[mt] : ((gm1 < M && AS) ? AS[(size_t)gm1 * as_ld + ag_hi] : 1.0f);
                }
#pragma unroll
                for (int nt = 0; nt < 4; ++nt) {
                    const int br = wx * 32 + nt * 8 + gid;
                    const int sb_col = (ks * 16) ^ ((br & 3) << 4);
                    const uint16_t p0 = *reinterpret_cast<const uint16_t*>(sm->sB[st] + br * 64 + sb_col + tid_g * 2);
                    const uint16_t p1 = *reinterpret_cast<const uint16_t*>(sm->sB[st] + br * 64 + sb_col + 8 + tid_g * 2);
                    const uint32_t b0 = bw_pack_e2m1_4(p0);
                    const uint32_t b1 = bw_pack_e2m1_4(p1);
                    const int nc0 = wx * 32 + nt * 8 + 2 * tid_g;
                    const float sb_lo0 = sm->sBS[st][nc0][ks * 2];
                    const float sb_lo1 = sm->sBS[st][nc0 + 1][ks * 2];
                    const float sb_hi0 = sm->sBS[st][nc0][ks * 2 + 1];
                    const float sb_hi1 = sm->sBS[st][nc0 + 1][ks * 2 + 1];
#pragma unroll
                    for (int mt = 0; mt < 2; ++mt) {
                        float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
                        float e0 = 0.0f, e1 = 0.0f, e2 = 0.0f, e3 = 0.0f;
                        bw_mma_e4m3_e2m1<0>(d0, d1, d2, d3, a0[mt], a1[mt], 0u, 0u, b0, 0u, 0x7Fu);
                        bw_mma_e4m3_e2m1<0>(e0, e1, e2, e3, 0u, 0u, a2[mt], a3[mt], 0u, b1, 0x7Fu);
                        acc[mt][nt][0] = fmaf(d0 * sa0_lo[mt], sb_lo0, fmaf(e0 * sa0_hi[mt], sb_hi0, acc[mt][nt][0]));
                        acc[mt][nt][1] = fmaf(d1 * sa0_lo[mt], sb_lo1, fmaf(e1 * sa0_hi[mt], sb_hi1, acc[mt][nt][1]));
                        acc[mt][nt][2] = fmaf(d2 * sa1_lo[mt], sb_lo0, fmaf(e2 * sa1_hi[mt], sb_hi0, acc[mt][nt][2]));
                        acc[mt][nt][3] = fmaf(d3 * sa1_lo[mt], sb_lo1, fmaf(e3 * sa1_hi[mt], sb_hi1, acc[mt][nt][3]));
                    }
                }
            }
        }
    }

    const bool y_vec2 = ((y_ld & 1) == 0) && (((uintptr_t)Y & 3u) == 0u);
#pragma unroll
    for (int mt = 0; mt < 2; ++mt) {
        const int mr0 = wy * 32 + mt * 16 + gid;
        const int mr1 = mr0 + 8;
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            const int nc0 = n0 + wx * 32 + nt * 8 + 2 * tid_g;
            const int nc1 = nc0 + 1;
            if (y_vec2 && nc1 < N) {
                if (mr0 < m_lim)
                    *reinterpret_cast<uint32_t*>(Y + (size_t)(m0 + mr0) * y_ld + nc0) =
                        bw_pack_bf16x2(acc[mt][nt][0], acc[mt][nt][1]);
                if (mr1 < m_lim)
                    *reinterpret_cast<uint32_t*>(Y + (size_t)(m0 + mr1) * y_ld + nc0) =
                        bw_pack_bf16x2(acc[mt][nt][2], acc[mt][nt][3]);
            } else {
                if (mr0 < m_lim) {
                    if (nc0 < N) Y[(size_t)(m0 + mr0) * y_ld + nc0] = f32_to_bf16(acc[mt][nt][0]);
                    if (nc1 < N) Y[(size_t)(m0 + mr0) * y_ld + nc1] = f32_to_bf16(acc[mt][nt][1]);
                }
                if (mr1 < m_lim) {
                    if (nc0 < N) Y[(size_t)(m0 + mr1) * y_ld + nc0] = f32_to_bf16(acc[mt][nt][2]);
                    if (nc1 < N) Y[(size_t)(m0 + mr1) * y_ld + nc1] = f32_to_bf16(acc[mt][nt][3]);
                }
            }
        }
    }
#endif
}

template <int MT>
__global__ __launch_bounds__(128) void bw_gemm_mxfp8_decode_wpr_kernel(
    const uint8_t* __restrict__ A, const float* __restrict__ AS, int a_grp,
    const uint8_t* __restrict__ B, const uint8_t* __restrict__ BS, uint16_t* __restrict__ Y,
    int M, int N, int K, int a_ld, int b_ld, int y_ld, int as_ld, int bs_ld) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
    __shared__ __align__(16) uint4 sA[MT > 1 ? MT : 1][MT > 1 ? 32 : 1];

    const int tid  = (int)threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int sg   = lane >> 1;
    const int kl   = lane & 1;

    const int n = (int)blockIdx.x * 4 + wave;
    const bool live = n < N;
    const uint8_t* b_row = live ? (B + (size_t)n * b_ld) : B;
    const int ngrp = K >> 5;

    uint4 pre_bv = make_uint4(0u, 0u, 0u, 0u);
    if (live && sg < ngrp) pre_bv = ld_cs_u4(b_row + (size_t)lane * 16);
    pdl_wait();

    float acc[MT];
#pragma unroll
    for (int m = 0; m < MT; ++m) acc[m] = 0.0f;

    auto dot16 = [](uint4 av, uint4 bv) -> float {
        const uint32_t aw[4] = { av.x, av.y, av.z, av.w };
        const uint32_t bw[4] = { bv.x, bv.y, bv.z, bv.w };
        float sum = 0.0f;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            float a0, a1, a2, a3, b0, b1, b2, b3;
            bw_e4m3x2_to_f32((uint16_t)(aw[i] & 0xFFFFu), a0, a1);
            bw_e4m3x2_to_f32((uint16_t)(bw[i] & 0xFFFFu), b0, b1);
            bw_e4m3x2_to_f32((uint16_t)(aw[i] >> 16),     a2, a3);
            bw_e4m3x2_to_f32((uint16_t)(bw[i] >> 16),     b2, b3);
            sum = fmaf(a0, b0, sum);
            sum = fmaf(a1, b1, sum);
            sum = fmaf(a2, b2, sum);
            sum = fmaf(a3, b3, sum);
        }
        return sum;
    };

    for (int g0 = 0; g0 < ngrp; g0 += 16) {
        const int g = g0 + sg;
        const bool g_ok = live && (g < ngrp);
        if constexpr (MT == 1) {
            float sub = 0.0f;
            if (g_ok) {
                const uint4 bv = (g0 == 0) ? pre_bv : ld_cs_u4(b_row + (size_t)g0 * 32 + (size_t)lane * 16);
                const uint4 av = *reinterpret_cast<const uint4*>(A + (size_t)g0 * 32 + (size_t)lane * 16);
                sub = dot16(av, bv);
            }
            sub += __shfl_xor_sync(0xFFFFFFFFu, sub, 1);
            if (g_ok && kl == 0) {
                const float sb = BS ? ue8m0_to_f32(BS[(size_t)n * bs_ld + g]) : 1.0f;
                const float sa = AS ? AS[(g * 32) / a_grp] : 1.0f;
                acc[0] = fmaf(sub * sa, sb, acc[0]);
            }
        } else {
            const int rem_u = ((ngrp - g0) * 32) >> 4;
            const int load_u = rem_u < 32 ? rem_u : 32;
            for (int idx = tid; idx < MT * load_u; idx += 128) {
                const int r = idx / load_u;
                const int c = idx % load_u;
                const int rr = r < M ? r : (M - 1);
                sA[r][c] = *reinterpret_cast<const uint4*>(A + (size_t)rr * a_ld + (size_t)g0 * 32 + (size_t)c * 16);
            }
            __syncthreads();

            uint4 bv = g_ok ? ((g0 == 0) ? pre_bv : ld_cs_u4(b_row + (size_t)g0 * 32 + (size_t)lane * 16))
                            : make_uint4(0u, 0u, 0u, 0u);
            const float sb = (g_ok && kl == 0) ? (BS ? ue8m0_to_f32(BS[(size_t)n * bs_ld + g]) : 1.0f) : 0.0f;
            const int ag = (g * 32) / a_grp;
#pragma unroll
            for (int m = 0; m < MT; ++m) {
                float sub = g_ok ? dot16(sA[m][lane], bv) : 0.0f;
                sub += __shfl_xor_sync(0xFFFFFFFFu, sub, 1);
                if (g_ok && kl == 0 && m < M) {
                    const float sa = AS ? AS[(size_t)m * as_ld + ag] : 1.0f;
                    acc[m] = fmaf(sub * sa, sb, acc[m]);
                }
            }
            __syncthreads();
        }
    }

#pragma unroll
    for (int m = 0; m < MT; ++m) {
        acc[m] += __shfl_down_sync(0xFFFFFFFFu, acc[m], 2);
        acc[m] += __shfl_down_sync(0xFFFFFFFFu, acc[m], 4);
        acc[m] += __shfl_down_sync(0xFFFFFFFFu, acc[m], 8);
        acc[m] += __shfl_down_sync(0xFFFFFFFFu, acc[m], 16);
    }

    pdl_launch_dependents();
    if (live && lane == 0) {
#pragma unroll
        for (int m = 0; m < MT; ++m)
            if (m < M) Y[(size_t)m * y_ld + n] = f32_to_bf16(acc[m]);
    }
#endif
}

/* ================================================================== 4. MXFP4A8 Decode GEMV (PDL2)
 * 4 warps = 128 threads, 1 warp per output row (4 output rows/CTA), 1 lane per 32-element block
 * (16B uint4 streaming weight load = 32 nibbles!). Reads M <= 16 activations in registers/L1. */
template <int MT, bool A_FP8>
__global__ __launch_bounds__(128) void bw_gemm_mxfp4_decode_kernel(
    const void* __restrict__ A, const float* __restrict__ AS, int a_grp,
    const uint8_t* __restrict__ B, const uint8_t* __restrict__ BS, uint16_t* __restrict__ Y,
    int M, int N, int K, int a_ld, int b_row_bytes, int y_ld, int as_ld, int bs_ld) {
    const int tid  = (int)threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int n    = (int)blockIdx.x * 4 + warp;
    const bool live = (n < N);
    const int ngrp = K >> 5;

    /* Basalt PDL2: prefetch first 16B MXFP4 block (32 weights) + scale BEFORE pdl_wait(). */
    uint4 pre_w = make_uint4(0u, 0u, 0u, 0u);
    uint8_t pre_s = 0x7Fu;
    if (live && lane < ngrp) {
        pre_w = ld_cs_u4(B + (size_t)n * b_row_bytes + (size_t)lane * 16u);
        pre_s = BS[(size_t)n * bs_ld + lane];
    }
    pdl_wait();

    if (!live) {
        pdl_launch_dependents();
        return;
    }

    float acc[MT];
#pragma unroll
    for (int m = 0; m < MT; ++m) acc[m] = 0.0f;

    const uint8_t* brow = B + (size_t)n * b_row_bytes;
    const uint8_t* srow = BS + (size_t)n * bs_ld;

    for (int g = lane; g < ngrp; g += 32) {
        const uint4 w4 = (g == lane) ? pre_w : ld_cs_u4(brow + (size_t)g * 16u);
        const float sb = ue8m0_to_f32((g == lane) ? pre_s : srow[g]);
        const uint32_t ww[4] = { w4.x, w4.y, w4.z, w4.w };
        float bv[32];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const uint32_t u = ww[i];
            bv[8 * i + 0] = e2m1_to_f32((u >>  0) & 0xFu);
            bv[8 * i + 1] = e2m1_to_f32((u >>  4) & 0xFu);
            bv[8 * i + 2] = e2m1_to_f32((u >>  8) & 0xFu);
            bv[8 * i + 3] = e2m1_to_f32((u >> 12) & 0xFu);
            bv[8 * i + 4] = e2m1_to_f32((u >> 16) & 0xFu);
            bv[8 * i + 5] = e2m1_to_f32((u >> 20) & 0xFu);
            bv[8 * i + 6] = e2m1_to_f32((u >> 24) & 0xFu);
            bv[8 * i + 7] = e2m1_to_f32((u >> 28) & 0xFu);
        }
        const int k0 = g << 5;
        const int ag = k0 / a_grp;
#pragma unroll
        for (int m = 0; m < MT; ++m) {
            if (m < M) {
                float dot = 0.0f;
                if constexpr (A_FP8) {
                    const uint8_t* ap = reinterpret_cast<const uint8_t*>(A) + (size_t)m * a_ld + k0;
                    const uint4 a0 = *reinterpret_cast<const uint4*>(ap);
                    const uint4 a1 = *reinterpret_cast<const uint4*>(ap + 16);
                    const uint32_t aw[8] = { a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w };
#pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        float f0, f1, f2, f3;
                        bw_e4m3x2_to_f32((uint16_t)(aw[i] & 0xFFFFu), f0, f1);
                        bw_e4m3x2_to_f32((uint16_t)(aw[i] >> 16),     f2, f3);
                        dot = fmaf(f0, bv[4 * i + 0], dot);
                        dot = fmaf(f1, bv[4 * i + 1], dot);
                        dot = fmaf(f2, bv[4 * i + 2], dot);
                        dot = fmaf(f3, bv[4 * i + 3], dot);
                    }
                } else {
                    const uint16_t* ap = reinterpret_cast<const uint16_t*>(A) + (size_t)m * a_ld + k0;
#pragma unroll
                    for (int i = 0; i < 32; ++i) dot = fmaf(bf16_to_f32(ap[i]), bv[i], dot);
                }
                const float sa = AS ? AS[(size_t)m * as_ld + ag] : 1.0f;
                acc[m] += (dot * sa) * sb;
            }
        }
    }

#pragma unroll
    for (int m = 0; m < MT; ++m) acc[m] = wave_sum(acc[m]);
    pdl_launch_dependents();
    if (lane == 0) {
#pragma unroll
        for (int m = 0; m < MT; ++m) {
            if (m < M) Y[(size_t)m * y_ld + n] = f32_to_bf16(acc[m]);
        }
    }
}

/* ================================================================== 5. Grouped MoE Prefill TC
 * Grid: (n_tiles, n_expert). Loops over 64-token chunks of each expert's assigned rows
 * [expert_off[e], expert_off[e+1]), skipping empty experts immediately.
 * 2-stage cp.async double-buffering + hoisted loop-invariant expert/part indices (zero div in K loop)
 * + <= 50,176 B SMEM (49 KiB -> 2 CTAs/SM!). */
struct BwMoeFp8Smem {
    uint8_t sA[2][64 * 128];  /* 16,384 B (128B XOR swizzle, 2-stage cp.async) */
    uint8_t sB[2][128 * 128]; /* 32,768 B (128B XOR swizzle, 2-stage cp.async) */
    float   sAS[64];          /*    256 B */
    float   sBS[128];         /*    512 B */
    int32_t sTok[64];         /*    256 B -> 50,176 B total (== 49 KiB -> 2 CTAs/SM!) */
};

__global__ __launch_bounds__(256, 2) void bw_moe_fp8a8_tc_kernel(
    const uint8_t* __restrict__ A, const float* __restrict__ AS, int a_grp,
    const uint8_t* __restrict__ W0, const void* __restrict__ WS0, uint32_t ws0_dt, int ws0_rblk,
    const uint8_t* __restrict__ W1, const void* __restrict__ WS1, uint32_t ws1_dt, int ws1_rblk,
    const int32_t* __restrict__ sorted_tok, const int32_t* __restrict__ expert_off,
    uint16_t* __restrict__ Y, int T, int AR, int N, int N0, int N1, int K0, int K1,
    int parts, int n_expert, int top_k, int sorted_a,
    int64_t a_ld, int64_t as_ld, int64_t w0_es, int64_t w0_rs, int64_t ws0_es, int64_t ws0_rs,
    int64_t w1_es, int64_t w1_rs, int64_t ws1_es, int64_t ws1_rs, int64_t y_ld) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
    const int e = (int)blockIdx.y;
    const int row_start = expert_off[e];
    const int row_end   = expert_off[e + 1];
    if (row_start >= row_end) return;

    extern __shared__ uint8_t sm_raw[];
    BwMoeFp8Smem* sm = reinterpret_cast<BwMoeFp8Smem*>(sm_raw);
    const int tid   = (int)threadIdx.x;
    const int warp  = tid >> 5;
    const int lane  = tid & 31;
    const int gid   = lane >> 2;
    const int tid_g = lane & 3;
    const int wy    = warp >> 2;  /* 0..1 -> 32 M-rows each */
    const int wx    = warp & 3;   /* 0..3 -> 32 N-cols each */

    const int n0  = (int)blockIdx.x * 128;
    const int odd = e & 1;
    const int ix  = e >> 1;
    const int ne  = odd ? N1 : N0;
    const int ke  = odd ? K1 : K0;
    const int fy  = N / parts;
    const int fc  = ne / parts;
    const uint8_t* W   = (odd ? W1  : W0) + (int64_t)ix * (odd ? w1_es : w0_es);
    const void*    WS  = odd ? WS1 : WS0;
    const uint32_t wdt = odd ? ws1_dt : ws0_dt;
    const int      wrb = odd ? (ws1_rblk > 0 ? ws1_rblk : 1) : (ws0_rblk > 0 ? ws0_rblk : 1);
    const int64_t  wrs = odd ? w1_rs  : w0_rs;
    const int64_t wses = odd ? ws1_es : ws0_es;
    const int64_t wsrs = odd ? ws1_rs : ws0_rs;
    const int ngrp = ke >> 7;
    const bool g128 = (a_grp == 128);

    const int r_sub = tid >> 3;         /* 0..31 */
    const int c_16  = (tid & 7) << 4;   /* 0,16..112 */

    /* Hoist loop-invariant W row indices & scale row index (zero div inside K loop!). */
    int wr_b[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int col = n0 + i * 32 + r_sub;
        int wr = -1;
        if (col < N) {
            const int pp = col / fy;
            const int jj = col - pp * fy;
            if (jj < fc) wr = pp * fc + jj;
        }
        wr_b[i] = wr;
    }
    int ws_row_s = -1;
    if (tid >= 64 && tid < 192) {
        const int col = n0 + (tid - 64);
        if (col < N) {
            const int pp = col / fy;
            const int jj = col - pp * fy;
            if (jj < fc) ws_row_s = (pp * fc + jj) / wrb;
        }
    }
    const int64_t ws_base = (int64_t)ix * wses + (int64_t)(ws_row_s >= 0 ? ws_row_s : 0) * wsrs;
    const bool y_vec2 = ((y_ld & 1) == 0) && (((uintptr_t)Y & 3u) == 0u);

    for (int m0 = row_start; m0 < row_end; m0 += 64) {
        const int m_lim = (row_end - m0 < 64) ? (row_end - m0) : 64;
        if (tid < 64) {
            int tok = -1;
            if (tid < m_lim) {
                const int row = m0 + tid;
                const int flat = (row < T) ? sorted_tok[row] : -1;
                if (flat >= 0) {
                    const int t = sorted_a ? row : (flat / top_k);
                    if (t >= 0 && t < AR) tok = t;
                }
            }
            sm->sTok[tid] = tok;
        }
        __syncthreads();

        const int tok_a0 = sm->sTok[r_sub];
        const int tok_a1 = sm->sTok[32 + r_sub];
        const int tok_as = (tid < 64) ? sm->sTok[tid] : -1;

        auto issue_stage = [&](int st, int g) {
            const int k0 = g << 7;
            bw_cp_async16(sm->sA[st] + bw_sw128(r_sub, c_16),
                          (tok_a0 >= 0) ? (A + (int64_t)tok_a0 * a_ld + k0 + c_16) : A, tok_a0 >= 0);
            bw_cp_async16(sm->sA[st] + bw_sw128(32 + r_sub, c_16),
                          (tok_a1 >= 0) ? (A + (int64_t)tok_a1 * a_ld + k0 + c_16) : A, tok_a1 >= 0);
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int r = i * 32 + r_sub;
                const int wr = wr_b[i];
                bw_cp_async16(sm->sB[st] + bw_sw128(r, c_16),
                              (wr >= 0) ? (W + (int64_t)wr * wrs + k0 + c_16) : W, wr >= 0);
            }
            bw_cp_commit();
        };

        float acc[2][4][4];
#pragma unroll
        for (int mt = 0; mt < 2; ++mt)
#pragma unroll
            for (int nt = 0; nt < 4; ++nt)
#pragma unroll
                for (int c = 0; c < 4; ++c) acc[mt][nt][c] = 0.0f;

        if (ngrp > 0) issue_stage(0, 0);
        float pref_as = (tid < 64 && tok_as >= 0 && AS) ? AS[(int64_t)tok_as * as_ld] : 1.0f;
        float pref_bs = (ws_row_s >= 0) ? (WS ? bw_ld_scale_dt(WS, ws_base, wdt) : 1.0f) : 0.0f;

        for (int g = 0; g < ngrp; ++g) {
            const int st = g & 1;
            bw_cp_wait<0>();
            if (tid < 64) sm->sAS[tid] = pref_as;
            else if (tid < 192) sm->sBS[tid - 64] = pref_bs;
            __syncthreads();

            if (g + 1 < ngrp) {
                issue_stage(st ^ 1, g + 1);
                if (tid < 64 && tok_as >= 0 && AS) {
                    const int ag = g128 ? (g + 1) : (((g + 1) << 7) / a_grp);
                    pref_as = AS[(int64_t)tok_as * as_ld + ag];
                } else if (ws_row_s >= 0 && WS) {
                    pref_bs = bw_ld_scale_dt(WS, ws_base + (g + 1), wdt);
                }
            }

            float sub[2][4][4];
#pragma unroll
            for (int mt = 0; mt < 2; ++mt)
#pragma unroll
                for (int nt = 0; nt < 4; ++nt)
#pragma unroll
                    for (int c = 0; c < 4; ++c) sub[mt][nt][c] = 0.0f;

#pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                const int k_byte = ks * 32;
                uint32_t a0[2], a1[2], a2[2], a3[2];
#pragma unroll
                for (int mt = 0; mt < 2; ++mt) {
                    const int ar = wy * 32 + mt * 16 + (lane & 15);
                    const int ac = k_byte + ((lane >> 4) << 4);
                    bw_ldsm4(a0[mt], a1[mt], a2[mt], a3[mt], bw_smem_addr(sm->sA[st] + bw_sw128(ar, ac)));
                }
#pragma unroll
                for (int nt = 0; nt < 4; ++nt) {
                    const int br = wx * 32 + nt * 8 + (lane & 7);
                    const int bc = k_byte + (((lane >> 3) & 1) << 4);
                    uint32_t b0, b1;
                    bw_ldsm2(b0, b1, bw_smem_addr(sm->sB[st] + bw_sw128(br, bc)));
#pragma unroll
                    for (int mt = 0; mt < 2; ++mt) {
                        bw_mma_e4m3_full(sub[mt][nt][0], sub[mt][nt][1], sub[mt][nt][2], sub[mt][nt][3],
                                         a0[mt], a1[mt], a2[mt], a3[mt], b0, b1);
                    }
                }
            }

#pragma unroll
            for (int mt = 0; mt < 2; ++mt) {
                const float sa0 = sm->sAS[wy * 32 + mt * 16 + gid];
                const float sa1 = sm->sAS[wy * 32 + mt * 16 + gid + 8];
#pragma unroll
                for (int nt = 0; nt < 4; ++nt) {
                    const int nc0 = wx * 32 + nt * 8 + 2 * tid_g;
                    const float sb0 = sm->sBS[nc0];
                    const float sb1 = sm->sBS[nc0 + 1];
                    acc[mt][nt][0] = fmaf(sub[mt][nt][0] * sa0, sb0, acc[mt][nt][0]);
                    acc[mt][nt][1] = fmaf(sub[mt][nt][1] * sa0, sb1, acc[mt][nt][1]);
                    acc[mt][nt][2] = fmaf(sub[mt][nt][2] * sa1, sb0, acc[mt][nt][2]);
                    acc[mt][nt][3] = fmaf(sub[mt][nt][3] * sa1, sb1, acc[mt][nt][3]);
                }
            }
            if (g + 1 < ngrp) __syncthreads();
        }

#pragma unroll
        for (int mt = 0; mt < 2; ++mt) {
            const int mr0 = wy * 32 + mt * 16 + gid;
            const int mr1 = mr0 + 8;
            const bool v0 = (mr0 < m_lim) && (sm->sTok[mr0] >= 0);
            const bool v1 = (mr1 < m_lim) && (sm->sTok[mr1] >= 0);
#pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                const int nc0 = n0 + wx * 32 + nt * 8 + 2 * tid_g;
                const int nc1 = nc0 + 1;
                if (y_vec2 && nc1 < N) {
                    if (mr0 < m_lim)
                        *reinterpret_cast<uint32_t*>(Y + (int64_t)(m0 + mr0) * y_ld + nc0) =
                            v0 ? bw_pack_bf16x2(acc[mt][nt][0], acc[mt][nt][1]) : 0u;
                    if (mr1 < m_lim)
                        *reinterpret_cast<uint32_t*>(Y + (int64_t)(m0 + mr1) * y_ld + nc0) =
                            v1 ? bw_pack_bf16x2(acc[mt][nt][2], acc[mt][nt][3]) : 0u;
                } else {
                    if (mr0 < m_lim) {
                        if (nc0 < N) Y[(int64_t)(m0 + mr0) * y_ld + nc0] = v0 ? f32_to_bf16(acc[mt][nt][0]) : 0;
                        if (nc1 < N) Y[(int64_t)(m0 + mr0) * y_ld + nc1] = v0 ? f32_to_bf16(acc[mt][nt][1]) : 0;
                    }
                    if (mr1 < m_lim) {
                        if (nc0 < N) Y[(int64_t)(m0 + mr1) * y_ld + nc0] = v1 ? f32_to_bf16(acc[mt][nt][2]) : 0;
                        if (nc1 < N) Y[(int64_t)(m0 + mr1) * y_ld + nc1] = v1 ? f32_to_bf16(acc[mt][nt][3]) : 0;
                    }
                }
            }
        }
        if (m0 + 64 < row_end) __syncthreads();
    }
#endif
}

template <bool A_G32>
struct BwMoeMxfp8Smem {
    uint8_t  sA[2][64 * 128];   /* 16,384 B (128B XOR swizzle, 2-stage cp.async) */
    uint8_t  sB[2][128 * 128];  /* 32,768 B (128B XOR swizzle, 2-stage cp.async) */
    uint32_t sBS[128];          /*    512 B (4 packed UE8M0 bytes/row) */
    float    sAS[64];           /*    256 B */
    int32_t  sTok[64];          /*    256 B -> 50,176 B total (== 49 KiB -> 2 CTAs/SM!) */
};

template <>
struct BwMoeMxfp8Smem<true> {
    uint8_t  sA[2][64 * 128];   /* 16,384 B */
    uint8_t  sB[2][128 * 128];  /* 32,768 B */
    uint32_t sBS[128];          /*    512 B */
    int32_t  sTok[64];          /*    256 B -> 49,920 B total (<= 49 KiB -> 2 CTAs/SM!) */
};

template <bool A_G32>
__global__ __launch_bounds__(256, 2) void bw_moe_mxfp8a8_tc_kernel(
    const uint8_t* __restrict__ A, const float* __restrict__ AS, int a_grp,
    const uint8_t* __restrict__ W0, const uint8_t* __restrict__ WS0,
    const uint8_t* __restrict__ W1, const uint8_t* __restrict__ WS1,
    const int32_t* __restrict__ sorted_tok, const int32_t* __restrict__ expert_off,
    uint16_t* __restrict__ Y, int T, int AR, int N, int N0, int N1, int K0, int K1,
    int parts, int n_expert, int top_k, int sorted_a,
    int64_t a_ld, int64_t as_ld, int64_t w0_es, int64_t w0_rs, int64_t ws0_es, int64_t ws0_rs,
    int64_t w1_es, int64_t w1_rs, int64_t ws1_es, int64_t ws1_rs, int64_t y_ld) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
    const int e = (int)blockIdx.y;
    const int row_start = expert_off[e];
    const int row_end   = expert_off[e + 1];
    if (row_start >= row_end) return;

    extern __shared__ uint8_t sm_raw[];
    BwMoeMxfp8Smem<A_G32>* sm = reinterpret_cast<BwMoeMxfp8Smem<A_G32>*>(sm_raw);
    const int tid   = (int)threadIdx.x;
    const int warp  = tid >> 5;
    const int lane  = tid & 31;
    const int gid   = lane >> 2;
    const int tid_g = lane & 3;
    const int wy    = warp >> 2;
    const int wx    = warp & 3;

    const int n0  = (int)blockIdx.x * 128;
    const int odd = e & 1;
    const int ix  = e >> 1;
    const int ne  = odd ? N1 : N0;
    const int ke  = odd ? K1 : K0;
    const int fy  = N / parts;
    const int fc  = ne / parts;
    const uint8_t* W  = (odd ? W1  : W0) + (int64_t)ix * (odd ? w1_es : w0_es);
    const uint8_t* WS = (odd ? WS1 : WS0);
    const int64_t  wrs = odd ? w1_rs  : w0_rs;
    const int64_t wses = odd ? ws1_es : ws0_es;
    const int64_t wsrs = odd ? ws1_rs : ws0_rs;
    const int nstages = ke >> 7;
    const bool g128 = (a_grp == 128);

    const int r_sub = tid >> 3;
    const int c_16  = (tid & 7) << 4;

    int wr_b[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int col = n0 + i * 32 + r_sub;
        int wr = -1;
        if (col < N) {
            const int pp = col / fy;
            const int jj = col - pp * fy;
            if (jj < fc) wr = pp * fc + jj;
        }
        wr_b[i] = wr;
    }
    int wr_s = -1;
    if (tid >= 128) {
        const int col = n0 + (tid - 128);
        if (col < N) {
            const int pp = col / fy;
            const int jj = col - pp * fy;
            if (jj < fc) wr_s = pp * fc + jj;
        }
    }
    const uint8_t* ws_row_ptr = (wr_s >= 0 && WS) ? (WS + (int64_t)ix * wses + (int64_t)wr_s * wsrs) : nullptr;
    const bool ws_aln4 = ws_row_ptr && ((((uintptr_t)ws_row_ptr) & 3u) == 0u);
    auto load_ws4 = [&](int g_idx) -> uint32_t {
        if (!ws_row_ptr) return 0x7F7F7F7Fu;
        const uint8_t* sp = ws_row_ptr + g_idx * 4;
        if (ws_aln4) return *reinterpret_cast<const uint32_t*>(sp);
        return (uint32_t)sp[0] | ((uint32_t)sp[1] << 8) |
               ((uint32_t)sp[2] << 16) | ((uint32_t)sp[3] << 24);
    };
    const bool y_vec2 = ((y_ld & 1) == 0) && (((uintptr_t)Y & 3u) == 0u);

    for (int m0 = row_start; m0 < row_end; m0 += 64) {
        const int m_lim = (row_end - m0 < 64) ? (row_end - m0) : 64;
        if (tid < 64) {
            int tok = -1;
            if (tid < m_lim) {
                const int row = m0 + tid;
                const int flat = (row < T) ? sorted_tok[row] : -1;
                if (flat >= 0) {
                    const int t = sorted_a ? row : (flat / top_k);
                    if (t >= 0 && t < AR) tok = t;
                }
            }
            sm->sTok[tid] = tok;
        }
        __syncthreads();

        const int tok_a0 = sm->sTok[r_sub];
        const int tok_a1 = sm->sTok[32 + r_sub];
        const int tok_as = (tid < 64) ? sm->sTok[tid] : -1;

        auto issue_stage = [&](int st, int g) {
            const int k0 = g << 7;
            bw_cp_async16(sm->sA[st] + bw_sw128(r_sub, c_16),
                          (tok_a0 >= 0) ? (A + (int64_t)tok_a0 * a_ld + k0 + c_16) : A, tok_a0 >= 0);
            bw_cp_async16(sm->sA[st] + bw_sw128(32 + r_sub, c_16),
                          (tok_a1 >= 0) ? (A + (int64_t)tok_a1 * a_ld + k0 + c_16) : A, tok_a1 >= 0);
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int r = i * 32 + r_sub;
                const int wr = wr_b[i];
                bw_cp_async16(sm->sB[st] + bw_sw128(r, c_16),
                              (wr >= 0) ? (W + (int64_t)wr * wrs + k0 + c_16) : W, wr >= 0);
            }
            bw_cp_commit();
        };

        float acc[2][4][4];
#pragma unroll
        for (int mt = 0; mt < 2; ++mt)
#pragma unroll
            for (int nt = 0; nt < 4; ++nt)
#pragma unroll
                for (int c = 0; c < 4; ++c) acc[mt][nt][c] = 0.0f;

        if (nstages > 0) issue_stage(0, 0);
        float pref_as = (!A_G32 && tid < 64 && tok_as >= 0 && AS) ? AS[(int64_t)tok_as * as_ld] : 1.0f;
        uint32_t pref_bs = (tid >= 128) ? load_ws4(0) : 0x7F7F7F7Fu;

        for (int g = 0; g < nstages; ++g) {
            const int st = g & 1;
            bw_cp_wait<0>();
            if (tid >= 128) sm->sBS[tid - 128] = pref_bs;
            if constexpr (!A_G32) {
                if (tid < 64) sm->sAS[tid] = pref_as;
            }
            __syncthreads();

            if (g + 1 < nstages) {
                issue_stage(st ^ 1, g + 1);
                if constexpr (!A_G32) {
                    if (tid < 64 && tok_as >= 0 && AS) {
                        const int ag = g128 ? (g + 1) : (((g + 1) << 7) / a_grp);
                        pref_as = AS[(int64_t)tok_as * as_ld + ag];
                    }
                }
                if (tid >= 128) pref_bs = load_ws4(g + 1);
            }

            uint32_t sfb[4];
#pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                sfb[nt] = sm->sBS[wx * 32 + nt * 8 + gid];
            }

            float sub[2][4][4];
            if constexpr (!A_G32) {
#pragma unroll
                for (int mt = 0; mt < 2; ++mt)
#pragma unroll
                    for (int nt = 0; nt < 4; ++nt)
#pragma unroll
                        for (int c = 0; c < 4; ++c) sub[mt][nt][c] = 0.0f;
            }

            auto step_ks = [&](auto ks_tag) {
                constexpr int KS = decltype(ks_tag)::value;
                const int k_byte = KS * 32;
                [[maybe_unused]] float sa0_k[2], sa1_k[2];
                if constexpr (A_G32) {
#pragma unroll
                    for (int mt = 0; mt < 2; ++mt) {
                        const int t0 = sm->sTok[wy * 32 + mt * 16 + gid];
                        const int t1 = sm->sTok[wy * 32 + mt * 16 + gid + 8];
                        sa0_k[mt] = (t0 >= 0 && AS) ? AS[(int64_t)t0 * as_ld + g * 4 + KS] : 1.0f;
                        sa1_k[mt] = (t1 >= 0 && AS) ? AS[(int64_t)t1 * as_ld + g * 4 + KS] : 1.0f;
                    }
                }
                uint32_t a0[2], a1[2], a2[2], a3[2];
#pragma unroll
                for (int mt = 0; mt < 2; ++mt) {
                    const int ar = wy * 32 + mt * 16 + (lane & 15);
                    const int ac = k_byte + ((lane >> 4) << 4);
                    bw_ldsm4(a0[mt], a1[mt], a2[mt], a3[mt], bw_smem_addr(sm->sA[st] + bw_sw128(ar, ac)));
                }
#pragma unroll
                for (int nt = 0; nt < 4; ++nt) {
                    const int br_ld = wx * 32 + nt * 8 + (lane & 7);
                    const int bc    = k_byte + (((lane >> 3) & 1) << 4);
                    uint32_t b0, b1;
                    bw_ldsm2(b0, b1, bw_smem_addr(sm->sB[st] + bw_sw128(br_ld, bc)));
#pragma unroll
                    for (int mt = 0; mt < 2; ++mt) {
                        if constexpr (A_G32) {
                            float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
                            bw_mma_e4m3_ue8m0<KS>(d0, d1, d2, d3, a0[mt], a1[mt], a2[mt], a3[mt], b0, b1, sfb[nt]);
                            acc[mt][nt][0] = fmaf(d0, sa0_k[mt], acc[mt][nt][0]);
                            acc[mt][nt][1] = fmaf(d1, sa0_k[mt], acc[mt][nt][1]);
                            acc[mt][nt][2] = fmaf(d2, sa1_k[mt], acc[mt][nt][2]);
                            acc[mt][nt][3] = fmaf(d3, sa1_k[mt], acc[mt][nt][3]);
                        } else {
                            bw_mma_e4m3_ue8m0<KS>(sub[mt][nt][0], sub[mt][nt][1], sub[mt][nt][2], sub[mt][nt][3],
                                                  a0[mt], a1[mt], a2[mt], a3[mt], b0, b1, sfb[nt]);
                        }
                    }
                }
            };
            step_ks(std::integral_constant<int, 0>{});
            step_ks(std::integral_constant<int, 1>{});
            step_ks(std::integral_constant<int, 2>{});
            step_ks(std::integral_constant<int, 3>{});

            if constexpr (!A_G32) {
#pragma unroll
                for (int mt = 0; mt < 2; ++mt) {
                    const float sa0 = sm->sAS[wy * 32 + mt * 16 + gid];
                    const float sa1 = sm->sAS[wy * 32 + mt * 16 + gid + 8];
#pragma unroll
                    for (int nt = 0; nt < 4; ++nt) {
                        acc[mt][nt][0] = fmaf(sub[mt][nt][0], sa0, acc[mt][nt][0]);
                        acc[mt][nt][1] = fmaf(sub[mt][nt][1], sa0, acc[mt][nt][1]);
                        acc[mt][nt][2] = fmaf(sub[mt][nt][2], sa1, acc[mt][nt][2]);
                        acc[mt][nt][3] = fmaf(sub[mt][nt][3], sa1, acc[mt][nt][3]);
                    }
                }
            }
            if (g + 1 < nstages) __syncthreads();
        }

#pragma unroll
        for (int mt = 0; mt < 2; ++mt) {
            const int mr0 = wy * 32 + mt * 16 + gid;
            const int mr1 = mr0 + 8;
            const bool v0 = (mr0 < m_lim) && (sm->sTok[mr0] >= 0);
            const bool v1 = (mr1 < m_lim) && (sm->sTok[mr1] >= 0);
#pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                const int nc0 = n0 + wx * 32 + nt * 8 + 2 * tid_g;
                const int nc1 = nc0 + 1;
                if (y_vec2 && nc1 < N) {
                    if (mr0 < m_lim)
                        *reinterpret_cast<uint32_t*>(Y + (int64_t)(m0 + mr0) * y_ld + nc0) =
                            v0 ? bw_pack_bf16x2(acc[mt][nt][0], acc[mt][nt][1]) : 0u;
                    if (mr1 < m_lim)
                        *reinterpret_cast<uint32_t*>(Y + (int64_t)(m0 + mr1) * y_ld + nc0) =
                            v1 ? bw_pack_bf16x2(acc[mt][nt][2], acc[mt][nt][3]) : 0u;
                } else {
                    if (mr0 < m_lim) {
                        if (nc0 < N) Y[(int64_t)(m0 + mr0) * y_ld + nc0] = v0 ? f32_to_bf16(acc[mt][nt][0]) : 0;
                        if (nc1 < N) Y[(int64_t)(m0 + mr0) * y_ld + nc1] = v0 ? f32_to_bf16(acc[mt][nt][1]) : 0;
                    }
                    if (mr1 < m_lim) {
                        if (nc0 < N) Y[(int64_t)(m0 + mr1) * y_ld + nc0] = v1 ? f32_to_bf16(acc[mt][nt][2]) : 0;
                        if (nc1 < N) Y[(int64_t)(m0 + mr1) * y_ld + nc1] = v1 ? f32_to_bf16(acc[mt][nt][3]) : 0;
                    }
                }
            }
        }
        if (m0 + 64 < row_end) __syncthreads();
    }
#endif
}

struct BwMoeMxfp4Smem {
    uint8_t  sA[2][64 * 128];   /* 16,384 B (128B XOR swizzle, 2-stage cp.async) */
    uint8_t  sB[2][128 * 64];   /* 16,384 B (64B XOR swizzle, 2-stage cp.async) */
    uint32_t sBS[2][128];       /*  1,024 B (double-buffered -> 1 barrier!) */
    float    sAS[2][4][64];     /*  2,048 B (double-buffered -> 1 barrier!) */
    int32_t  sTok[64];          /*    256 B -> 36,096 B (<48 KiB -> 2 CTAs/SM, 1 barrier!) */
};

template <bool A_G32>
__global__ __launch_bounds__(256, 2) void bw_moe_mxfp4a8_tc_kernel(
    const uint8_t* __restrict__ A, const float* __restrict__ AS, int a_grp,
    const uint8_t* __restrict__ W0, const uint8_t* __restrict__ WS0,
    const uint8_t* __restrict__ W1, const uint8_t* __restrict__ WS1,
    const int32_t* __restrict__ sorted_tok, const int32_t* __restrict__ expert_off,
    uint16_t* __restrict__ Y, int T, int AR, int N, int N0, int N1, int K0, int K1,
    int parts, int n_expert, int top_k, int sorted_a,
    int64_t a_ld, int64_t as_ld, int64_t w0_es, int64_t w0_rs, int64_t ws0_es, int64_t ws0_rs,
    int64_t w1_es, int64_t w1_rs, int64_t ws1_es, int64_t ws1_rs, int64_t y_ld) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
    const int e = (int)blockIdx.y;
    const int row_start = expert_off[e];
    const int row_end   = expert_off[e + 1];
    if (row_start >= row_end) return;

    extern __shared__ uint8_t sm_raw[];
    BwMoeMxfp4Smem* sm = reinterpret_cast<BwMoeMxfp4Smem*>(sm_raw);
    const int tid   = (int)threadIdx.x;
    const int warp  = tid >> 5;
    const int lane  = tid & 31;
    const int gid   = lane >> 2;
    const int tid_g = lane & 3;
    const int wy    = warp >> 2;
    const int wx    = warp & 3;

    const int n0  = (int)blockIdx.x * 128;
    const int odd = e & 1;
    const int ix  = e >> 1;
    const int ne  = odd ? N1 : N0;
    const int ke  = odd ? K1 : K0;
    const int fy  = N / parts;
    const int fc  = ne / parts;
    const uint8_t* W  = (odd ? W1  : W0) + (int64_t)ix * (odd ? w1_es : w0_es);
    const uint8_t* WS = (odd ? WS1 : WS0);
    const int64_t  wrs = odd ? w1_rs  : w0_rs;
    const int64_t wses = odd ? ws1_es : ws0_es;
    const int64_t wsrs = odd ? ws1_rs : ws0_rs;
    const int nstages = ke >> 7;
    const bool g128 = (a_grp == 128);

    const int r_sub  = tid >> 3;
    const int c_16   = (tid & 7) << 4;
    const int br_sub = tid >> 2;
    const int bc_16  = (tid & 3) << 4;

    int wr_b[2];
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int col = n0 + i * 64 + br_sub;
        int wr = -1;
        if (col < N) {
            const int pp = col / fy;
            const int jj = col - pp * fy;
            if (jj < fc) wr = pp * fc + jj;
        }
        wr_b[i] = wr;
    }
    int wr_s = -1;
    if (tid >= 128) {
        const int col = n0 + (tid - 128);
        if (col < N) {
            const int pp = col / fy;
            const int jj = col - pp * fy;
            if (jj < fc) wr_s = pp * fc + jj;
        }
    }
    const uint8_t* ws_row_ptr = (wr_s >= 0 && WS) ? (WS + (int64_t)ix * wses + (int64_t)wr_s * wsrs) : nullptr;
    const bool ws_aln4 = ws_row_ptr && ((((uintptr_t)ws_row_ptr) & 3u) == 0u);
    auto load_ws4 = [&](int g_idx) -> uint32_t {
        if (!ws_row_ptr) return 0x7F7F7F7Fu;
        const uint8_t* sp = ws_row_ptr + g_idx * 4;
        if (ws_aln4) return *reinterpret_cast<const uint32_t*>(sp);
        return (uint32_t)sp[0] | ((uint32_t)sp[1] << 8) |
               ((uint32_t)sp[2] << 16) | ((uint32_t)sp[3] << 24);
    };
    const bool y_vec2 = ((y_ld & 1) == 0) && (((uintptr_t)Y & 3u) == 0u);

    for (int m0 = row_start; m0 < row_end; m0 += 64) {
        const int m_lim = (row_end - m0 < 64) ? (row_end - m0) : 64;
        if (tid < 64) {
            int tok = -1;
            if (tid < m_lim) {
                const int row = m0 + tid;
                const int flat = (row < T) ? sorted_tok[row] : -1;
                if (flat >= 0) {
                    const int t = sorted_a ? row : (flat / top_k);
                    if (t >= 0 && t < AR) tok = t;
                }
            }
            sm->sTok[tid] = tok;
        }
        __syncthreads();

        const int tok_a0 = sm->sTok[r_sub];
        const int tok_a1 = sm->sTok[32 + r_sub];
        const int ks_i   = tid >> 6;
        const int mr_i   = tid & 63;
        const int tok_as = sm->sTok[mr_i];

        auto issue_stage = [&](int st, int g) {
            const int k0 = g << 7;
            const int kb = k0 >> 1;
            bw_cp_async16(sm->sA[st] + bw_sw128(r_sub, c_16),
                          (tok_a0 >= 0) ? (A + (int64_t)tok_a0 * a_ld + k0 + c_16) : A, tok_a0 >= 0);
            bw_cp_async16(sm->sA[st] + bw_sw128(32 + r_sub, c_16),
                          (tok_a1 >= 0) ? (A + (int64_t)tok_a1 * a_ld + k0 + c_16) : A, tok_a1 >= 0);
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                const int r = i * 64 + br_sub;
                const int wr = wr_b[i];
                bw_cp_async16(sm->sB[st] + bw_sw64(r, bc_16),
                              (wr >= 0) ? (W + (int64_t)wr * wrs + kb + bc_16) : W, wr >= 0);
            }
            bw_cp_commit();
        };

        float acc[2][4][4];
#pragma unroll
        for (int mt = 0; mt < 2; ++mt)
#pragma unroll
            for (int nt = 0; nt < 4; ++nt)
#pragma unroll
                for (int c = 0; c < 4; ++c) acc[mt][nt][c] = 0.0f;

        if (nstages > 0) issue_stage(0, 0);
        float pref_as = 1.0f;
        if constexpr (A_G32) {
            pref_as = (tok_as >= 0 && AS) ? AS[(int64_t)tok_as * as_ld + ks_i] : 1.0f;
        } else if (tid < 64) {
            pref_as = (tok_as >= 0 && AS) ? AS[(int64_t)tok_as * as_ld] : 1.0f;
        }
        uint32_t pref_bs = (tid >= 128) ? load_ws4(0) : 0x7F7F7F7Fu;

        for (int g = 0; g < nstages; ++g) {
            const int st = g & 1;
            bw_cp_wait<0>();
            if (tid >= 128) sm->sBS[st][tid - 128] = pref_bs;
            if constexpr (A_G32) {
                sm->sAS[st][ks_i][mr_i] = pref_as;
            } else if (tid < 64) {
                sm->sAS[st][0][tid] = pref_as;
            }
            __syncthreads();

            if (g + 1 < nstages) {
                issue_stage(st ^ 1, g + 1);
                if constexpr (A_G32) {
                    if (tok_as >= 0 && AS) pref_as = AS[(int64_t)tok_as * as_ld + (g + 1) * 4 + ks_i];
                } else if (tid < 64 && tok_as >= 0 && AS) {
                    const int ag = g128 ? (g + 1) : (((g + 1) << 7) / a_grp);
                    pref_as = AS[(int64_t)tok_as * as_ld + ag];
                }
                if (tid >= 128) pref_bs = load_ws4(g + 1);
            }

            uint32_t sfb[4];
#pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                sfb[nt] = sm->sBS[st][wx * 32 + nt * 8 + gid];
            }

            float sub[2][4][4];
            if constexpr (!A_G32) {
#pragma unroll
                for (int mt = 0; mt < 2; ++mt)
#pragma unroll
                    for (int nt = 0; nt < 4; ++nt)
#pragma unroll
                        for (int c = 0; c < 4; ++c) sub[mt][nt][c] = 0.0f;
            }

            auto step_ks = [&](auto ks_tag) {
                constexpr int KS = decltype(ks_tag)::value;
                const int k_byte = KS * 32;
                uint32_t a0[2], a1[2], a2[2], a3[2];
#pragma unroll
                for (int mt = 0; mt < 2; ++mt) {
                    const int ar = wy * 32 + mt * 16 + (lane & 15);
                    const int ac = k_byte + ((lane >> 4) << 4);
                    bw_ldsm4(a0[mt], a1[mt], a2[mt], a3[mt], bw_smem_addr(sm->sA[st] + bw_sw128(ar, ac)));
                }
#pragma unroll
                for (int nt = 0; nt < 4; ++nt) {
                    const int br = wx * 32 + nt * 8 + gid;
                    const int sb_col = (KS * 16) ^ ((br & 3) << 4);
                    const uint16_t p0 = *reinterpret_cast<const uint16_t*>(sm->sB[st] + br * 64 + sb_col + tid_g * 2);
                    const uint16_t p1 = *reinterpret_cast<const uint16_t*>(sm->sB[st] + br * 64 + sb_col + 8 + tid_g * 2);
                    const uint32_t b0 = bw_pack_e2m1_4(p0);
                    const uint32_t b1 = bw_pack_e2m1_4(p1);
#pragma unroll
                    for (int mt = 0; mt < 2; ++mt) {
                        if constexpr (A_G32) {
                            float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
                            bw_mma_e4m3_e2m1<KS>(d0, d1, d2, d3, a0[mt], a1[mt], a2[mt], a3[mt], b0, b1, sfb[nt]);
                            const float sa0 = sm->sAS[st][KS][wy * 32 + mt * 16 + gid];
                            const float sa1 = sm->sAS[st][KS][wy * 32 + mt * 16 + gid + 8];
                            acc[mt][nt][0] = fmaf(d0, sa0, acc[mt][nt][0]);
                            acc[mt][nt][1] = fmaf(d1, sa0, acc[mt][nt][1]);
                            acc[mt][nt][2] = fmaf(d2, sa1, acc[mt][nt][2]);
                            acc[mt][nt][3] = fmaf(d3, sa1, acc[mt][nt][3]);
                        } else {
                            bw_mma_e4m3_e2m1<KS>(sub[mt][nt][0], sub[mt][nt][1], sub[mt][nt][2], sub[mt][nt][3],
                                                 a0[mt], a1[mt], a2[mt], a3[mt], b0, b1, sfb[nt]);
                        }
                    }
                }
            };
            step_ks(std::integral_constant<int, 0>{});
            step_ks(std::integral_constant<int, 1>{});
            step_ks(std::integral_constant<int, 2>{});
            step_ks(std::integral_constant<int, 3>{});

            if constexpr (!A_G32) {
#pragma unroll
                for (int mt = 0; mt < 2; ++mt) {
                    const float sa0 = sm->sAS[st][0][wy * 32 + mt * 16 + gid];
                    const float sa1 = sm->sAS[st][0][wy * 32 + mt * 16 + gid + 8];
#pragma unroll
                    for (int nt = 0; nt < 4; ++nt) {
                        acc[mt][nt][0] = fmaf(sub[mt][nt][0], sa0, acc[mt][nt][0]);
                        acc[mt][nt][1] = fmaf(sub[mt][nt][1], sa0, acc[mt][nt][1]);
                        acc[mt][nt][2] = fmaf(sub[mt][nt][2], sa1, acc[mt][nt][2]);
                        acc[mt][nt][3] = fmaf(sub[mt][nt][3], sa1, acc[mt][nt][3]);
                    }
                }
            }
        }

#pragma unroll
        for (int mt = 0; mt < 2; ++mt) {
            const int mr0 = wy * 32 + mt * 16 + gid;
            const int mr1 = mr0 + 8;
            const bool v0 = (mr0 < m_lim) && (sm->sTok[mr0] >= 0);
            const bool v1 = (mr1 < m_lim) && (sm->sTok[mr1] >= 0);
#pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                const int nc0 = n0 + wx * 32 + nt * 8 + 2 * tid_g;
                const int nc1 = nc0 + 1;
                if (y_vec2 && nc1 < N) {
                    if (mr0 < m_lim)
                        *reinterpret_cast<uint32_t*>(Y + (int64_t)(m0 + mr0) * y_ld + nc0) =
                            v0 ? bw_pack_bf16x2(acc[mt][nt][0], acc[mt][nt][1]) : 0u;
                    if (mr1 < m_lim)
                        *reinterpret_cast<uint32_t*>(Y + (int64_t)(m0 + mr1) * y_ld + nc0) =
                            v1 ? bw_pack_bf16x2(acc[mt][nt][2], acc[mt][nt][3]) : 0u;
                } else {
                    if (mr0 < m_lim) {
                        if (nc0 < N) Y[(int64_t)(m0 + mr0) * y_ld + nc0] = v0 ? f32_to_bf16(acc[mt][nt][0]) : 0;
                        if (nc1 < N) Y[(int64_t)(m0 + mr0) * y_ld + nc1] = v0 ? f32_to_bf16(acc[mt][nt][1]) : 0;
                    }
                    if (mr1 < m_lim) {
                        if (nc0 < N) Y[(int64_t)(m0 + mr1) * y_ld + nc0] = v1 ? f32_to_bf16(acc[mt][nt][2]) : 0;
                        if (nc1 < N) Y[(int64_t)(m0 + mr1) * y_ld + nc1] = v1 ? f32_to_bf16(acc[mt][nt][3]) : 0;
                    }
                }
            }
        }
        if (m0 + 64 < row_end) __syncthreads();
    }
#endif
}

__global__ __launch_bounds__(256) void bw_moe_zero_tail_kernel(
    const int32_t* __restrict__ expert_off, uint16_t* __restrict__ Y,
    int T, int N, int n_expert, int64_t y_ld) {
    const int row_hi = expert_off[n_expert];
    const int64_t idx = (int64_t)blockIdx.x * 256 + (int64_t)threadIdx.x;
    const int rows = T - row_hi;
    if (rows <= 0 || idx >= (int64_t)rows * N) return;
    const int r = row_hi + (int)(idx / N);
    const int c = (int)(idx % N);
    Y[(int64_t)r * y_ld + c] = 0;
}

/* Native Blackwell sm_120a NVFP4 (FP4 E2M1 + block-16 F32/E4M3 scales) grouped MoE TC kernel.
 * 2-stage cp.async pipeline (BM=64, BN=128, BK=128 -> 45,312 B SMEM < 48 KiB -> 2 CTAs/SM). */
struct BwMoeNvfp4Smem {
    uint8_t sA[2][64 * 128];     /* 16,384 B (128B XOR swizzle, 2-stage cp.async) */
    uint8_t sB[2][128 * 64];     /* 16,384 B (64B XOR swizzle, 2-stage cp.async) */
    float   sBS[2][128][8];      /*  8,192 B (8 block-16 scales per 128-K stage) */
    float   sAS[2][8][64];       /*  4,096 B (up to 8 group-16 scales per 128-K stage) */
    int32_t sTok[64];            /*    256 B -> 45,312 B (<48 KiB -> 2 CTAs/SM, 1 barrier!) */
};

template <bool A_G128>
__global__ __launch_bounds__(256, 2) void bw_moe_nvfp4a8_tc_kernel(
    const uint8_t* __restrict__ A, const float* __restrict__ AS, int a_grp,
    const uint8_t* __restrict__ W0, const void* __restrict__ WS0, uint32_t ws0_dt,
    const uint8_t* __restrict__ W1, const void* __restrict__ WS1, uint32_t ws1_dt,
    const int32_t* __restrict__ sorted_tok, const int32_t* __restrict__ expert_off,
    uint16_t* __restrict__ Y, int T, int AR, int N, int N0, int N1, int K0, int K1,
    int parts, int n_expert, int top_k, int sorted_a,
    int64_t a_ld, int64_t as_ld, int64_t w0_es, int64_t w0_rs, int64_t ws0_es, int64_t ws0_rs,
    int64_t w1_es, int64_t w1_rs, int64_t ws1_es, int64_t ws1_rs, int64_t y_ld) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
    const int e = (int)blockIdx.y;
    const int row_start = expert_off[e];
    const int row_end   = expert_off[e + 1];
    if (row_start >= row_end) return;

    extern __shared__ uint8_t sm_raw[];
    BwMoeNvfp4Smem* sm = reinterpret_cast<BwMoeNvfp4Smem*>(sm_raw);
    const int tid   = (int)threadIdx.x;
    const int warp  = tid >> 5;
    const int lane  = tid & 31;
    const int gid   = lane >> 2;
    const int tid_g = lane & 3;
    const int wy    = warp >> 2;
    const int wx    = warp & 3;

    const int n0  = (int)blockIdx.x * 128;
    const int odd = e & 1;
    const int ix  = e >> 1;
    const int ne  = odd ? N1 : N0;
    const int ke  = odd ? K1 : K0;
    const int fy  = N / parts;
    const int fc  = ne / parts;
    const uint8_t* W  = (odd ? W1  : W0) + (int64_t)ix * (odd ? w1_es : w0_es);
    const void*    WS = (odd ? WS1 : WS0);
    const uint32_t ws_dt = odd ? ws1_dt : ws0_dt;
    const int64_t  wrs = odd ? w1_rs  : w0_rs;
    const int64_t wses = odd ? ws1_es : ws0_es;
    const int64_t wsrs = odd ? ws1_rs : ws0_rs;
    const int nstages  = ke >> 7;

    const int r_sub  = tid >> 3;
    const int c_16   = (tid & 7) << 4;
    const int br_sub = tid >> 2;
    const int bc_16  = (tid & 3) << 4;

    int wr_b[2];
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int col = n0 + i * 64 + br_sub;
        int wr = -1;
        if (col < N) {
            const int pp = col / fy;
            const int jj = col - pp * fy;
            if (jj < fc) wr = pp * fc + jj;
        }
        wr_b[i] = wr;
    }

    const int bs_row = tid >> 1;       /* 0..127 */
    const int bs_c4  = (tid & 1) << 2; /* 0 or 4 */
    int wr_bs = -1;
    {
        const int col = n0 + bs_row;
        if (col < N) {
            const int pp = col / fy;
            const int jj = col - pp * fy;
            if (jj < fc) wr_bs = pp * fc + jj;
        }
    }
    auto load_bs4 = [&](int g_idx) -> float4 {
        if (wr_bs < 0 || !WS) return make_float4(1.0f, 1.0f, 1.0f, 1.0f);
        const int64_t base = (int64_t)ix * wses + (int64_t)wr_bs * wsrs + (int64_t)g_idx * 8 + bs_c4;
        if (ws_dt == RAD_F32) {
            const float* sp = reinterpret_cast<const float*>(WS) + base;
            return make_float4(sp[0], sp[1], sp[2], sp[3]);
        }
        if (ws_dt == RAD_F8E4M3) {
            const uint8_t* sp = reinterpret_cast<const uint8_t*>(WS) + base;
            float f0, f1, f2, f3;
            bw_e4m3x2_to_f32((uint16_t)sp[0] | ((uint16_t)sp[1] << 8), f0, f1);
            bw_e4m3x2_to_f32((uint16_t)sp[2] | ((uint16_t)sp[3] << 8), f2, f3);
            return make_float4(f0, f1, f2, f3);
        }
        return make_float4(1.0f, 1.0f, 1.0f, 1.0f);
    };
    const bool y_vec2 = ((y_ld & 1) == 0) && (((uintptr_t)Y & 3u) == 0u);

    for (int m0 = row_start; m0 < row_end; m0 += 64) {
        const int m_lim = (row_end - m0 < 64) ? (row_end - m0) : 64;
        if (tid < 64) {
            int tok = -1;
            if (tid < m_lim) {
                const int row = m0 + tid;
                const int flat = (row < T) ? sorted_tok[row] : -1;
                if (flat >= 0) {
                    const int t = sorted_a ? row : (flat / top_k);
                    if (t >= 0 && t < AR) tok = t;
                }
            }
            sm->sTok[tid] = tok;
        }
        __syncthreads();

        const int tok_a0 = sm->sTok[r_sub];
        const int tok_a1 = sm->sTok[32 + r_sub];
        const int ks_i   = tid >> 6;
        const int mr_i   = tid & 63;
        const int tok_as = sm->sTok[mr_i];

        auto issue_stage = [&](int st, int g) {
            const int k0 = g << 7;
            const int kb = k0 >> 1;
            bw_cp_async16(sm->sA[st] + bw_sw128(r_sub, c_16),
                          (tok_a0 >= 0) ? (A + (int64_t)tok_a0 * a_ld + k0 + c_16) : A, tok_a0 >= 0);
            bw_cp_async16(sm->sA[st] + bw_sw128(32 + r_sub, c_16),
                          (tok_a1 >= 0) ? (A + (int64_t)tok_a1 * a_ld + k0 + c_16) : A, tok_a1 >= 0);
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                const int r = i * 64 + br_sub;
                const int wr = wr_b[i];
                bw_cp_async16(sm->sB[st] + bw_sw64(r, bc_16),
                              (wr >= 0) ? (W + (int64_t)wr * wrs + kb + bc_16) : W, wr >= 0);
            }
            bw_cp_commit();
        };

        float acc[2][4][4];
#pragma unroll
        for (int mt = 0; mt < 2; ++mt)
#pragma unroll
            for (int nt = 0; nt < 4; ++nt)
#pragma unroll
                for (int c = 0; c < 4; ++c) acc[mt][nt][c] = 0.0f;

        if (nstages > 0) issue_stage(0, 0);
        float pref_as0 = 1.0f, pref_as1 = 1.0f;
        if constexpr (A_G128) {
            if (tid < 64 && tok_as >= 0 && AS) pref_as0 = AS[(int64_t)tok_as * as_ld];
        } else if (tok_as >= 0 && AS) {
            pref_as0 = AS[(int64_t)tok_as * as_ld + (ks_i * 32) / a_grp];
            pref_as1 = AS[(int64_t)tok_as * as_ld + (ks_i * 32 + 16) / a_grp];
        }
        float4 pref_bs = (nstages > 0) ? load_bs4(0) : make_float4(1.0f, 1.0f, 1.0f, 1.0f);

        for (int g = 0; g < nstages; ++g) {
            const int st = g & 1;
            bw_cp_wait<0>();
            sm->sBS[st][bs_row][bs_c4 + 0] = pref_bs.x;
            sm->sBS[st][bs_row][bs_c4 + 1] = pref_bs.y;
            sm->sBS[st][bs_row][bs_c4 + 2] = pref_bs.z;
            sm->sBS[st][bs_row][bs_c4 + 3] = pref_bs.w;
            if constexpr (A_G128) {
                if (tid < 64) sm->sAS[st][0][tid] = pref_as0;
            } else {
                sm->sAS[st][ks_i * 2 + 0][mr_i] = pref_as0;
                sm->sAS[st][ks_i * 2 + 1][mr_i] = pref_as1;
            }
            __syncthreads();

            if (g + 1 < nstages) {
                issue_stage(st ^ 1, g + 1);
                if constexpr (A_G128) {
                    if (tid < 64 && tok_as >= 0 && AS) pref_as0 = AS[(int64_t)tok_as * as_ld + (g + 1)];
                } else if (tok_as >= 0 && AS) {
                    const int k_next = (g + 1) * 128 + ks_i * 32;
                    pref_as0 = AS[(int64_t)tok_as * as_ld + k_next / a_grp];
                    pref_as1 = AS[(int64_t)tok_as * as_ld + (k_next + 16) / a_grp];
                }
                pref_bs = load_bs4(g + 1);
            }

#pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                const int k_byte = ks * 32;
                uint32_t a0[2], a1[2], a2[2], a3[2];
#pragma unroll
                for (int mt = 0; mt < 2; ++mt) {
                    const int ar = wy * 32 + mt * 16 + (lane & 15);
                    const int ac = k_byte + ((lane >> 4) << 4);
                    bw_ldsm4(a0[mt], a1[mt], a2[mt], a3[mt], bw_smem_addr(sm->sA[st] + bw_sw128(ar, ac)));
                }
                const int as_lo = A_G128 ? 0 : (ks * 2);
                const int as_hi = A_G128 ? 0 : (ks * 2 + 1);
                const float sa0_lo0 = sm->sAS[st][as_lo][wy * 32 + gid];
                const float sa1_lo0 = sm->sAS[st][as_lo][wy * 32 + gid + 8];
                const float sa0_lo1 = sm->sAS[st][as_lo][wy * 32 + 16 + gid];
                const float sa1_lo1 = sm->sAS[st][as_lo][wy * 32 + 16 + gid + 8];
                const float sa0_hi0 = A_G128 ? sa0_lo0 : sm->sAS[st][as_hi][wy * 32 + gid];
                const float sa1_hi0 = A_G128 ? sa1_lo0 : sm->sAS[st][as_hi][wy * 32 + gid + 8];
                const float sa0_hi1 = A_G128 ? sa0_lo1 : sm->sAS[st][as_hi][wy * 32 + 16 + gid];
                const float sa1_hi1 = A_G128 ? sa1_lo1 : sm->sAS[st][as_hi][wy * 32 + 16 + gid + 8];

#pragma unroll
                for (int nt = 0; nt < 4; ++nt) {
                    const int br = wx * 32 + nt * 8 + gid;
                    const int sb_col = (ks * 16) ^ ((br & 3) << 4);
                    const uint16_t p0 = *reinterpret_cast<const uint16_t*>(sm->sB[st] + br * 64 + sb_col + tid_g * 2);
                    const uint16_t p1 = *reinterpret_cast<const uint16_t*>(sm->sB[st] + br * 64 + sb_col + 8 + tid_g * 2);
                    const uint32_t b0 = bw_pack_e2m1_4(p0);
                    const uint32_t b1 = bw_pack_e2m1_4(p1);
                    const int nc0 = wx * 32 + nt * 8 + 2 * tid_g;
                    const float sb_lo0 = sm->sBS[st][nc0][ks * 2];
                    const float sb_lo1 = sm->sBS[st][nc0 + 1][ks * 2];
                    const float sb_hi0 = sm->sBS[st][nc0][ks * 2 + 1];
                    const float sb_hi1 = sm->sBS[st][nc0 + 1][ks * 2 + 1];
#pragma unroll
                    for (int mt = 0; mt < 2; ++mt) {
                        const float sal0 = (mt == 0) ? sa0_lo0 : sa0_lo1;
                        const float sal1 = (mt == 0) ? sa1_lo0 : sa1_lo1;
                        const float sah0 = (mt == 0) ? sa0_hi0 : sa0_hi1;
                        const float sah1 = (mt == 0) ? sa1_hi0 : sa1_hi1;
                        float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
                        float e0 = 0.0f, e1 = 0.0f, e2 = 0.0f, e3 = 0.0f;
                        bw_mma_e4m3_e2m1<0>(d0, d1, d2, d3, a0[mt], a1[mt], 0u, 0u, b0, 0u, 0x7Fu);
                        bw_mma_e4m3_e2m1<0>(e0, e1, e2, e3, 0u, 0u, a2[mt], a3[mt], 0u, b1, 0x7Fu);
                        acc[mt][nt][0] = fmaf(d0 * sal0, sb_lo0, fmaf(e0 * sah0, sb_hi0, acc[mt][nt][0]));
                        acc[mt][nt][1] = fmaf(d1 * sal0, sb_lo1, fmaf(e1 * sah0, sb_hi1, acc[mt][nt][1]));
                        acc[mt][nt][2] = fmaf(d2 * sal1, sb_lo0, fmaf(e2 * sah1, sb_hi0, acc[mt][nt][2]));
                        acc[mt][nt][3] = fmaf(d3 * sal1, sb_lo1, fmaf(e3 * sah1, sb_hi1, acc[mt][nt][3]));
                    }
                }
            }
        }

#pragma unroll
        for (int mt = 0; mt < 2; ++mt) {
            const int mr0 = wy * 32 + mt * 16 + gid;
            const int mr1 = mr0 + 8;
            const bool v0 = (mr0 < m_lim) && (sm->sTok[mr0] >= 0);
            const bool v1 = (mr1 < m_lim) && (sm->sTok[mr1] >= 0);
#pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                const int nc0 = n0 + wx * 32 + nt * 8 + 2 * tid_g;
                const int nc1 = nc0 + 1;
                if (y_vec2 && nc1 < N) {
                    if (mr0 < m_lim)
                        *reinterpret_cast<uint32_t*>(Y + (int64_t)(m0 + mr0) * y_ld + nc0) =
                            v0 ? bw_pack_bf16x2(acc[mt][nt][0], acc[mt][nt][1]) : 0u;
                    if (mr1 < m_lim)
                        *reinterpret_cast<uint32_t*>(Y + (int64_t)(m0 + mr1) * y_ld + nc0) =
                            v1 ? bw_pack_bf16x2(acc[mt][nt][2], acc[mt][nt][3]) : 0u;
                } else {
                    if (mr0 < m_lim) {
                        if (nc0 < N) Y[(int64_t)(m0 + mr0) * y_ld + nc0] = v0 ? f32_to_bf16(acc[mt][nt][0]) : 0;
                        if (nc1 < N) Y[(int64_t)(m0 + mr0) * y_ld + nc1] = v0 ? f32_to_bf16(acc[mt][nt][1]) : 0;
                    }
                    if (mr1 < m_lim) {
                        if (nc0 < N) Y[(int64_t)(m0 + mr1) * y_ld + nc0] = v1 ? f32_to_bf16(acc[mt][nt][2]) : 0;
                        if (nc1 < N) Y[(int64_t)(m0 + mr1) * y_ld + nc1] = v1 ? f32_to_bf16(acc[mt][nt][3]) : 0;
                    }
                }
            }
        }
        if (m0 + 64 < row_end) __syncthreads();
    }
#endif
}

}  // namespace

/* ================================================================== Host entry points */

int cu_bw_launch_gemm_fp8a8(
    cudaStream_t cs,
    const uint8_t* A, const float* AS, const uint8_t* B,
    const void* BS, uint32_t bs_dt, int bs_rblk, uint16_t* Y,
    int M, int N, int K, int G, int a_ld, int b_ld, int y_ld, int as_ld, int bs_ld) {
    const bool align16 = (((uintptr_t)A & 15u) == 0u) && (((uintptr_t)B & 15u) == 0u) &&
                         ((a_ld & 15) == 0) && ((b_ld & 15) == 0);
    if (!align16 || G != 128 || (K & 127) != 0) return 0;

    if (M <= 16) {
        const dim3 grid((unsigned)((N + 7) / 8));
        const bool blk_scale_8 = (bs_rblk >= 8) && ((bs_rblk & 7) == 0);
        if (blk_scale_8) {
            launch_pdl(bw_gemm_fp8_decode_tc_kernel<true>, grid, dim3(128), 0, cs,
                       A, AS, B, BS, bs_dt, bs_rblk, Y, M, N, K, a_ld, b_ld, y_ld, as_ld, bs_ld);
        } else {
            launch_pdl(bw_gemm_fp8_decode_tc_kernel<false>, grid, dim3(128), 0, cs,
                       A, AS, B, BS, bs_dt, bs_rblk, Y, M, N, K, a_ld, b_ld, y_ld, as_ld, bs_ld);
        }
        return 1;
    }

    const bool blk_scale = (bs_rblk >= 64) && ((bs_rblk & 63) == 0);
    auto* kern = blk_scale ? bw_gemm_fp8a8_tc128_kernel<true> : bw_gemm_fp8a8_tc128_kernel<false>;
    const size_t smem_sz = blk_scale ? sizeof(BwFp8Smem<true>) : sizeof(BwFp8Smem<false>);
    static std::atomic<int> smem_ok[64][2]{};
    const int dev = device_index();
    const int idx = blk_scale ? 1 : 0;
    int ok = smem_ok[dev][idx].load(std::memory_order_relaxed);
    if (ok == 0) {
        cudaError_t e1 = cudaFuncSetAttribute(kern, cudaFuncAttributePreferredSharedMemoryCarveout,
                                              cudaSharedmemCarveoutMaxShared);
        cudaError_t e2 = cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                              (int)smem_sz);
        if (e1 != cudaSuccess || e2 != cudaSuccess) (void)cudaGetLastError();
        ok = (e2 == cudaSuccess) ? 1 : -1;
        smem_ok[dev][idx].store(ok, std::memory_order_relaxed);
    }
    if (ok <= 0) return 0;

    const unsigned num_m = (unsigned)((M + 127) / 128);
    const unsigned num_n = (unsigned)((N + 63) / 64);
    kern<<<dim3(num_m * num_n), 256, smem_sz, cs>>>(
        A, AS, B, BS, bs_dt, bs_rblk, Y, M, N, K, a_ld, b_ld, y_ld, as_ld, bs_ld);
    return 1;
}

int cu_bw_launch_gemm_mxfp8a8(
    cudaStream_t cs,
    const uint8_t* A, const float* AS, int a_grp,
    const uint8_t* B, const uint8_t* BS, uint16_t* Y,
    int M, int N, int K, int a_ld, int b_ld, int y_ld, int as_ld, int bs_ld) {
    if ((K & 31) != 0 || (AS && (a_grp < 32 || (a_grp & 31) != 0))) return 0;
    const bool aln16 = ((((uintptr_t)A | (uintptr_t)B) & 15u) == 0u) && (((a_ld | b_ld) & 15) == 0);
    if (!aln16) return 0;

    const bool tc_ok = (K & 127) == 0 && (a_grp == 32 || (a_grp >= 128 && (a_grp & 127) == 0));
    const int a_mode = (a_grp == 128) ? 0 : (a_grp == 32 ? 1 : 2);
    if (M <= 16) {
        if (tc_ok) {
            const dim3 grid((unsigned)((N + 7) / 8));
            if (a_mode == 0) {
                launch_pdl(bw_gemm_mxfp8_decode_tc_kernel<0>, grid, dim3(128), 0, cs,
                           A, AS, a_grp, B, BS, Y, M, N, K, a_ld, b_ld, y_ld, as_ld, bs_ld);
            } else if (a_mode == 1) {
                launch_pdl(bw_gemm_mxfp8_decode_tc_kernel<1>, grid, dim3(128), 0, cs,
                           A, AS, a_grp, B, BS, Y, M, N, K, a_ld, b_ld, y_ld, as_ld, bs_ld);
            } else {
                launch_pdl(bw_gemm_mxfp8_decode_tc_kernel<2>, grid, dim3(128), 0, cs,
                           A, AS, a_grp, B, BS, Y, M, N, K, a_ld, b_ld, y_ld, as_ld, bs_ld);
            }
            return 1;
        }
        const dim3 grid((unsigned)((N + 3) / 4));
#define BW_MX8_DEC(MT)                                                                              \
    launch_pdl(bw_gemm_mxfp8_decode_wpr_kernel<MT>, grid, dim3(128), 0, cs,                         \
               A, AS, a_grp, B, BS, Y, M, N, K, a_ld, b_ld, y_ld, as_ld, bs_ld)
        if (M == 1)      BW_MX8_DEC(1);
        else if (M <= 4) BW_MX8_DEC(4);
        else if (M <= 8) BW_MX8_DEC(8);
        else             BW_MX8_DEC(16);
#undef BW_MX8_DEC
        return 1;
    }

    if (tc_ok) {
        auto* kern = (a_mode == 0) ? bw_gemm_mxfp8a8_tc128_kernel<0>
                   : (a_mode == 1) ? bw_gemm_mxfp8a8_tc128_kernel<1>
                                   : bw_gemm_mxfp8a8_tc128_kernel<2>;
        const size_t smem_sz = (a_mode == 1) ? sizeof(BwMxfp8Smem<true>) : sizeof(BwMxfp8Smem<false>);
        static std::atomic<int> smem_ok[64][3]{};
        const int dev = device_index();
        int ok = smem_ok[dev][a_mode].load(std::memory_order_relaxed);
        if (ok == 0) {
            cudaError_t e1 = cudaFuncSetAttribute(kern, cudaFuncAttributePreferredSharedMemoryCarveout,
                                                  cudaSharedmemCarveoutMaxShared);
            cudaError_t e2 = cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                                  (int)smem_sz);
            if (e1 != cudaSuccess || e2 != cudaSuccess) (void)cudaGetLastError();
            ok = (e2 == cudaSuccess) ? 1 : -1;
            smem_ok[dev][a_mode].store(ok, std::memory_order_relaxed);
        }
        if (ok <= 0) return 0;
        const unsigned num_m = (unsigned)((M + 127) / 128);
        const unsigned num_n = (unsigned)((N + 63) / 64);
        kern<<<dim3(num_m * num_n), 256, smem_sz, cs>>>(
            A, AS, a_grp, B, BS, Y, M, N, K, a_ld, b_ld, y_ld, as_ld, bs_ld);
        return 1;
    }
    return 0;
}

int cu_bw_launch_gemm_mxfp8_ocp(
    cudaStream_t cs,
    const uint8_t* A, const uint8_t* AS_u8,
    const uint8_t* B, const uint8_t* BS_u8, uint16_t* Y,
    int M, int N, int K, int a_ld, int b_ld, int y_ld, int as_ld, int bs_ld) {
    if ((K & 127) != 0) return 0;
    const bool aln16 = ((((uintptr_t)A | (uintptr_t)B) & 15u) == 0u) && (((a_ld | b_ld) & 15) == 0);
    if (!aln16) return 0;

    if (M <= 16) {
        const dim3 grid((unsigned)((N + 7) / 8));
        launch_pdl(bw_gemm_mxfp8_ocp_decode_tc_kernel, grid, dim3(128), 0, cs,
                   A, AS_u8, B, BS_u8, Y, M, N, K, a_ld, b_ld, y_ld, as_ld, bs_ld);
        return 1;
    }

    static std::atomic<int> smem_ok[64]{};
    const int dev = device_index();
    int ok = smem_ok[dev].load(std::memory_order_relaxed);
    if (ok == 0) {
        cudaError_t e1 = cudaFuncSetAttribute(bw_gemm_mxfp8_ocp_tc128_kernel,
                                              cudaFuncAttributePreferredSharedMemoryCarveout,
                                              cudaSharedmemCarveoutMaxShared);
        cudaError_t e2 = cudaFuncSetAttribute(bw_gemm_mxfp8_ocp_tc128_kernel,
                                              cudaFuncAttributeMaxDynamicSharedMemorySize,
                                              (int)sizeof(BwMxfp8Smem<true>));
        if (e1 != cudaSuccess || e2 != cudaSuccess) (void)cudaGetLastError();
        ok = (e2 == cudaSuccess) ? 1 : -1;
        smem_ok[dev].store(ok, std::memory_order_relaxed);
    }
    if (ok <= 0) return 0;
    const unsigned num_m = (unsigned)((M + 127) / 128);
    const unsigned num_n = (unsigned)((N + 63) / 64);
    bw_gemm_mxfp8_ocp_tc128_kernel<<<dim3(num_m * num_n), 256, sizeof(BwMxfp8Smem<true>), cs>>>(
        A, AS_u8, B, BS_u8, Y, M, N, K, a_ld, b_ld, y_ld, as_ld, bs_ld);
    return 1;
}

int cu_bw_launch_gemm_mxfp4a8(
    cudaStream_t cs,
    const void* A, uint32_t a_dt, const float* AS, int a_grp,
    const uint8_t* B, const uint8_t* BS, uint16_t* Y,
    int M, int N, int K, int a_ld, int b_row_bytes, int y_ld, int as_ld, int bs_ld) {
    if (AS && (a_grp < 32 || (a_grp & 31) != 0)) return 0;
    const bool b_aln16 = (((uintptr_t)B & 15u) == 0u) && ((b_row_bytes & 15) == 0);
    const bool a_aln16 = (a_dt == RAD_F8E4M3)
        ? ((((uintptr_t)A & 15u) == 0u) && ((a_ld & 15) == 0))
        : ((((uintptr_t)A & 15u) == 0u) && ((a_ld & 7) == 0));

    const bool mxfp4_tc_ok = (a_dt == RAD_F8E4M3) && b_aln16 && a_aln16 && ((K & 127) == 0) &&
                             (a_grp == 32 || (a_grp >= 128 && (a_grp & 127) == 0));
    const int a_mode = (a_grp == 128) ? 0 : (a_grp == 32 ? 1 : 2);

    if (M <= 16 && b_aln16 && a_aln16) {
        if (mxfp4_tc_ok && M >= 2) {
            const dim3 grid((unsigned)((N + 7) / 8));
            if (a_mode == 0) {
                launch_pdl(bw_gemm_mxfp4_decode_tc_kernel<0>, grid, dim3(128), 0, cs,
                           (const uint8_t*)A, AS, a_grp, B, BS, Y, M, N, K, a_ld, b_row_bytes, y_ld, as_ld, bs_ld);
            } else if (a_mode == 1) {
                launch_pdl(bw_gemm_mxfp4_decode_tc_kernel<1>, grid, dim3(128), 0, cs,
                           (const uint8_t*)A, AS, a_grp, B, BS, Y, M, N, K, a_ld, b_row_bytes, y_ld, as_ld, bs_ld);
            } else {
                launch_pdl(bw_gemm_mxfp4_decode_tc_kernel<2>, grid, dim3(128), 0, cs,
                           (const uint8_t*)A, AS, a_grp, B, BS, Y, M, N, K, a_ld, b_row_bytes, y_ld, as_ld, bs_ld);
            }
            return 1;
        }
        const dim3 grid((unsigned)((N + 3) / 4));
        if (a_dt == RAD_F8E4M3) {
            if (M == 1)
                launch_pdl(bw_gemm_mxfp4_decode_kernel<1, true>, grid, dim3(128), 0, cs,
                           A, AS, a_grp, B, BS, Y, M, N, K, a_ld, b_row_bytes, y_ld, as_ld, bs_ld);
            else if (M <= 4)
                launch_pdl(bw_gemm_mxfp4_decode_kernel<4, true>, grid, dim3(128), 0, cs,
                           A, AS, a_grp, B, BS, Y, M, N, K, a_ld, b_row_bytes, y_ld, as_ld, bs_ld);
            else if (M <= 8)
                launch_pdl(bw_gemm_mxfp4_decode_kernel<8, true>, grid, dim3(128), 0, cs,
                           A, AS, a_grp, B, BS, Y, M, N, K, a_ld, b_row_bytes, y_ld, as_ld, bs_ld);
            else
                launch_pdl(bw_gemm_mxfp4_decode_kernel<16, true>, grid, dim3(128), 0, cs,
                           A, AS, a_grp, B, BS, Y, M, N, K, a_ld, b_row_bytes, y_ld, as_ld, bs_ld);
        } else {
            if (M == 1)
                launch_pdl(bw_gemm_mxfp4_decode_kernel<1, false>, grid, dim3(128), 0, cs,
                           A, AS, a_grp, B, BS, Y, M, N, K, a_ld, b_row_bytes, y_ld, as_ld, bs_ld);
            else if (M <= 4)
                launch_pdl(bw_gemm_mxfp4_decode_kernel<4, false>, grid, dim3(128), 0, cs,
                           A, AS, a_grp, B, BS, Y, M, N, K, a_ld, b_row_bytes, y_ld, as_ld, bs_ld);
            else if (M <= 8)
                launch_pdl(bw_gemm_mxfp4_decode_kernel<8, false>, grid, dim3(128), 0, cs,
                           A, AS, a_grp, B, BS, Y, M, N, K, a_ld, b_row_bytes, y_ld, as_ld, bs_ld);
            else
                launch_pdl(bw_gemm_mxfp4_decode_kernel<16, false>, grid, dim3(128), 0, cs,
                           A, AS, a_grp, B, BS, Y, M, N, K, a_ld, b_row_bytes, y_ld, as_ld, bs_ld);
        }
        return 1;
    }

    if (M > 16 && mxfp4_tc_ok) {
        auto* kern = (a_mode == 0) ? bw_gemm_mxfp4a8_tc128_kernel<0>
                   : (a_mode == 1) ? bw_gemm_mxfp4a8_tc128_kernel<1>
                                   : bw_gemm_mxfp4a8_tc128_kernel<2>;
        const unsigned num_m = (unsigned)((M + 127) / 128);
        const unsigned num_n = (unsigned)((N + 63) / 64);
        kern<<<dim3(num_m * num_n), 256, sizeof(BwMxfp4Smem), cs>>>(
            (const uint8_t*)A, AS, a_grp, B, BS, Y, M, N, K, a_ld, b_row_bytes, y_ld, as_ld, bs_ld);
        return 1;
    }
    return 0;
}

int cu_bw_launch_gemm_nvfp4a8(
    cudaStream_t cs,
    const uint8_t* A, const float* AS, int a_grp,
    const uint8_t* B, const float* BS, uint16_t* Y,
    int M, int N, int K, int a_ld, int b_row_bytes, int y_ld, int as_ld, int bs_ld) {
    if ((K & 127) != 0 || (AS && (a_grp < 16 || (a_grp & 15) != 0))) return 0;
    const bool aln16 = ((((uintptr_t)A | (uintptr_t)B) & 15u) == 0u) && (((a_ld | b_row_bytes) & 15) == 0);
    if (!aln16) return 0;

    const bool g128 = (a_grp == 128);
    if (M >= 2 && M <= 16) {
        const dim3 grid((unsigned)((N + 7) / 8));
        if (g128) {
            launch_pdl(bw_gemm_nvfp4_decode_tc_kernel<true>, grid, dim3(128), 0, cs,
                       A, AS, a_grp, B, BS, Y, M, N, K, a_ld, b_row_bytes, y_ld, as_ld, bs_ld);
        } else {
            launch_pdl(bw_gemm_nvfp4_decode_tc_kernel<false>, grid, dim3(128), 0, cs,
                       A, AS, a_grp, B, BS, Y, M, N, K, a_ld, b_row_bytes, y_ld, as_ld, bs_ld);
        }
        return 1;
    }
    if (M > 16) {
        auto* kern = g128 ? bw_gemm_nvfp4a8_tc128_kernel<true> : bw_gemm_nvfp4a8_tc128_kernel<false>;
        const unsigned num_m = (unsigned)((M + 127) / 128);
        const unsigned num_n = (unsigned)((N + 63) / 64);
        kern<<<dim3(num_m * num_n), 256, sizeof(BwNvfp4Smem), cs>>>(
            A, AS, a_grp, B, BS, Y, M, N, K, a_ld, b_row_bytes, y_ld, as_ld, bs_ld);
        return 1;
    }
    return 0;
}

int cu_bw_launch_moe_gemm_fp8a8(
    cudaStream_t cs,
    const uint8_t* A, const float* AS, int a_grp,
    const uint8_t* W0, const void* WS0, uint32_t ws0_dt, int ws0_rblk,
    const uint8_t* W1, const void* WS1, uint32_t ws1_dt, int ws1_rblk,
    const int32_t* sorted_tok, const int32_t* expert_off,
    uint16_t* Y, int T, int AR, int N, int N0, int N1, int K0, int K1,
    int parts, int n_expert, int top_k, int sorted_a,
    int64_t a_ld, int64_t as_ld, int64_t w0_es, int64_t w0_rs, int64_t ws0_es, int64_t ws0_rs,
    int64_t w1_es, int64_t w1_rs, int64_t ws1_es, int64_t ws1_rs, int64_t y_ld) {
    if (T <= n_expert * 4 || (K0 & 127) != 0 || (K1 & 127) != 0 || a_grp < 128 || (a_grp & 127) != 0)
        return 0;
    if ((((uintptr_t)A | (uintptr_t)W0 | (uintptr_t)W1) & 15u) != 0u ||
        ((a_ld | w0_es | w0_rs | w1_es | w1_rs) & 15) != 0)
        return 0;
    static std::atomic<int> smem_ok[64]{};
    const int dev = device_index();
    int ok = smem_ok[dev].load(std::memory_order_relaxed);
    if (ok == 0) {
        cudaError_t e1 = cudaFuncSetAttribute(bw_moe_fp8a8_tc_kernel,
                                              cudaFuncAttributePreferredSharedMemoryCarveout,
                                              cudaSharedmemCarveoutMaxShared);
        cudaError_t e2 = cudaFuncSetAttribute(bw_moe_fp8a8_tc_kernel,
                                              cudaFuncAttributeMaxDynamicSharedMemorySize,
                                              (int)sizeof(BwMoeFp8Smem));
        if (e1 != cudaSuccess || e2 != cudaSuccess) (void)cudaGetLastError();
        ok = (e2 == cudaSuccess) ? 1 : -1;
        smem_ok[dev].store(ok, std::memory_order_relaxed);
    }
    if (ok <= 0) return 0;
    const dim3 grid((unsigned)((N + 127) / 128), (unsigned)n_expert);
    bw_moe_fp8a8_tc_kernel<<<grid, 256, sizeof(BwMoeFp8Smem), cs>>>(
        A, AS, a_grp, W0, WS0, ws0_dt, ws0_rblk, W1, WS1, ws1_dt, ws1_rblk,
        sorted_tok, expert_off, Y, T, AR, N, N0, N1, K0, K1, parts, n_expert, top_k, sorted_a,
        a_ld, as_ld, w0_es, w0_rs, ws0_es, ws0_rs, w1_es, w1_rs, ws1_es, ws1_rs, y_ld);
    bw_moe_zero_tail_kernel<<<(unsigned)(((int64_t)T * N + 255) / 256), 256, 0, cs>>>(
        expert_off, Y, T, N, n_expert, y_ld);
    return 1;
}

int cu_bw_launch_moe_gemm_mxfp8a8(
    cudaStream_t cs,
    const uint8_t* A, const float* AS, int a_grp,
    const uint8_t* W0, const uint8_t* WS0,
    const uint8_t* W1, const uint8_t* WS1,
    const int32_t* sorted_tok, const int32_t* expert_off,
    uint16_t* Y, int T, int AR, int N, int N0, int N1, int K0, int K1,
    int parts, int n_expert, int top_k, int sorted_a,
    int64_t a_ld, int64_t as_ld, int64_t w0_es, int64_t w0_rs, int64_t ws0_es, int64_t ws0_rs,
    int64_t w1_es, int64_t w1_rs, int64_t ws1_es, int64_t ws1_rs, int64_t y_ld) {
    if (T <= n_expert * 4 || (K0 & 127) != 0 || (K1 & 127) != 0 ||
        !(a_grp == 32 || (a_grp >= 128 && (a_grp & 127) == 0)))
        return 0;
    if ((((uintptr_t)A | (uintptr_t)W0 | (uintptr_t)W1) & 15u) != 0u ||
        ((a_ld | w0_es | w0_rs | w1_es | w1_rs) & 15) != 0)
        return 0;
    const bool g32 = (a_grp == 32);
    auto* kern = g32 ? bw_moe_mxfp8a8_tc_kernel<true> : bw_moe_mxfp8a8_tc_kernel<false>;
    const size_t smem_sz = g32 ? sizeof(BwMoeMxfp8Smem<true>) : sizeof(BwMoeMxfp8Smem<false>);
    static std::atomic<int> smem_ok[64][2]{};
    const int dev = device_index();
    const int idx = g32 ? 1 : 0;
    int ok = smem_ok[dev][idx].load(std::memory_order_relaxed);
    if (ok == 0) {
        cudaError_t e1 = cudaFuncSetAttribute(kern, cudaFuncAttributePreferredSharedMemoryCarveout,
                                              cudaSharedmemCarveoutMaxShared);
        cudaError_t e2 = cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                              (int)smem_sz);
        if (e1 != cudaSuccess || e2 != cudaSuccess) (void)cudaGetLastError();
        ok = (e2 == cudaSuccess) ? 1 : -1;
        smem_ok[dev][idx].store(ok, std::memory_order_relaxed);
    }
    if (ok <= 0) return 0;
    const dim3 grid((unsigned)((N + 127) / 128), (unsigned)n_expert);
    kern<<<grid, 256, smem_sz, cs>>>(
        A, AS, a_grp, W0, WS0, W1, WS1, sorted_tok, expert_off, Y,
        T, AR, N, N0, N1, K0, K1, parts, n_expert, top_k, sorted_a,
        a_ld, as_ld, w0_es, w0_rs, ws0_es, ws0_rs, w1_es, w1_rs, ws1_es, ws1_rs, y_ld);
    bw_moe_zero_tail_kernel<<<(unsigned)(((int64_t)T * N + 255) / 256), 256, 0, cs>>>(
        expert_off, Y, T, N, n_expert, y_ld);
    return 1;
}

int cu_bw_launch_moe_gemm_mxfp4a8(
    cudaStream_t cs,
    const void* A, uint32_t a_dt, const float* AS, int a_grp,
    const uint8_t* W0, const uint8_t* WS0,
    const uint8_t* W1, const uint8_t* WS1,
    const int32_t* sorted_tok, const int32_t* expert_off,
    uint16_t* Y, int T, int AR, int N, int N0, int N1, int K0, int K1,
    int parts, int n_expert, int top_k, int sorted_a,
    int64_t a_ld, int64_t as_ld, int64_t w0_es, int64_t w0_rs, int64_t ws0_es, int64_t ws0_rs,
    int64_t w1_es, int64_t w1_rs, int64_t ws1_es, int64_t ws1_rs, int64_t y_ld) {
    if (a_dt != RAD_F8E4M3 || T <= n_expert * 4 || (K0 & 127) != 0 || (K1 & 127) != 0 ||
        !(a_grp == 32 || (a_grp >= 128 && (a_grp & 127) == 0)))
        return 0;
    if ((((uintptr_t)A | (uintptr_t)W0 | (uintptr_t)W1) & 15u) != 0u ||
        ((a_ld | w0_es | w0_rs | w1_es | w1_rs) & 15) != 0)
        return 0;
    const dim3 grid((unsigned)((N + 127) / 128), (unsigned)n_expert);
    auto* kern = (a_grp == 32) ? bw_moe_mxfp4a8_tc_kernel<true> : bw_moe_mxfp4a8_tc_kernel<false>;
    kern<<<grid, 256, sizeof(BwMoeMxfp4Smem), cs>>>(
        (const uint8_t*)A, AS, a_grp, W0, WS0, W1, WS1, sorted_tok, expert_off, Y,
        T, AR, N, N0, N1, K0, K1, parts, n_expert, top_k, sorted_a,
        a_ld, as_ld, w0_es, w0_rs, ws0_es, ws0_rs, w1_es, w1_rs, ws1_es, ws1_rs, y_ld);
    bw_moe_zero_tail_kernel<<<(unsigned)(((int64_t)T * N + 255) / 256), 256, 0, cs>>>(
        expert_off, Y, T, N, n_expert, y_ld);
    return 1;
}

int cu_bw_launch_moe_gemm_nvfp4a8(
    cudaStream_t cs,
    const void* A, uint32_t a_dt, const float* AS, int a_grp,
    const uint8_t* W0, const void* WS0, uint32_t ws0_dt,
    const uint8_t* W1, const void* WS1, uint32_t ws1_dt,
    const int32_t* sorted_tok, const int32_t* expert_off,
    uint16_t* Y, int T, int AR, int N, int N0, int N1, int K0, int K1,
    int parts, int n_expert, int top_k, int sorted_a,
    int64_t a_ld, int64_t as_ld, int64_t w0_es, int64_t w0_rs, int64_t ws0_es, int64_t ws0_rs,
    int64_t w1_es, int64_t w1_rs, int64_t ws1_es, int64_t ws1_rs, int64_t y_ld) {
    if (a_dt != RAD_F8E4M3 || T <= n_expert * 4 || (K0 & 127) != 0 || (K1 & 127) != 0 ||
        !(a_grp == 16 || a_grp == 32 || a_grp == 64 || a_grp == 128))
        return 0;
    if ((WS0 && ws0_dt != RAD_F32 && ws0_dt != RAD_F8E4M3) ||
        (WS1 && ws1_dt != RAD_F32 && ws1_dt != RAD_F8E4M3))
        return 0;
    if ((((uintptr_t)A | (uintptr_t)W0 | (uintptr_t)W1) & 15u) != 0u ||
        ((a_ld | w0_es | w0_rs | w1_es | w1_rs) & 15) != 0)
        return 0;
    const dim3 grid((unsigned)((N + 127) / 128), (unsigned)n_expert);
    auto* kern = (a_grp == 128) ? bw_moe_nvfp4a8_tc_kernel<true> : bw_moe_nvfp4a8_tc_kernel<false>;
    kern<<<grid, 256, sizeof(BwMoeNvfp4Smem), cs>>>(
        (const uint8_t*)A, AS, a_grp, W0, WS0, ws0_dt, W1, WS1, ws1_dt, sorted_tok, expert_off, Y,
        T, AR, N, N0, N1, K0, K1, parts, n_expert, top_k, sorted_a,
        a_ld, as_ld, w0_es, w0_rs, ws0_es, ws0_rs, w1_es, w1_rs, ws1_es, ws1_rs, y_ld);
    bw_moe_zero_tail_kernel<<<(unsigned)(((int64_t)T * N + 255) / 256), 256, 0, cs>>>(
        expert_off, Y, T, N, n_expert, y_ld);
    return 1;
}
