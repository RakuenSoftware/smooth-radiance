// SPDX-License-Identifier: Apache-2.0
/* cu_ada_tc.cu -- Ada Lovelace sm_89 native FP8 & MXFP4 Tensor Core GEMM & MoE kernels.
 *
 * Adapted from KurrynDev13/Basalt-Ada (MIT/Apache-2.0):
 *   - Native Ada FP8 TC via mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 (no sm_120a needed)
 *   - Fits 2 CTAs/SM inside Ada's 99 KiB (101,376 B) opt-in SMEM budget:
 *       * FP8 prefill (128x64, BK=128, 2-stage cp.async): 49,920 B / 50,176 B -> 2 CTAs/SM
 *       * MXFP4 prefill (128x64, BK=128, 2-stage cp.async, __byte_perm e2m1->e4m3): 41,984 B -> 2 CTAs/SM
 *   - Vectorized 16B streaming FP8 TC decode (M=1..16) & MXFP4 decode with HW cvt.rn.f16x2.e4m3x2
 *   - Grouped MoE prefill TC (64x128, 2 CTAs/SM) for fp8a8 and mxfp4a8
 */
#include "cu_ada_tc.h"
#include "cu_common.h"
#include "cu_pdl.h"
#include "rad_abi.h"

#include <cuda_runtime.h>
#include <atomic>
#include <stdint.h>
#include <type_traits>

namespace {

using namespace cu;

__device__ __forceinline__ uint32_t ada_smem_addr(const void* p) {
    return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}

__device__ __forceinline__ void ada_cp_async16(void* dst, const void* src, bool pred) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const int sz = pred ? 16 : 0;
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
                 :: "r"(ada_smem_addr(dst)), "l"(src), "r"(sz));
#else
    (void)dst; (void)src; (void)pred;
#endif
}

__device__ __forceinline__ void ada_cp_commit() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.commit_group;\n" ::: "memory");
#endif
}

template <int N>
__device__ __forceinline__ void ada_cp_wait() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory");
#endif
}

__device__ __forceinline__ void ada_ldsm4(uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3,
                                          uint32_t addr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
#else
    r0 = r1 = r2 = r3 = 0u; (void)addr;
#endif
}

__device__ __forceinline__ void ada_ldsm2(uint32_t& r0, uint32_t& r1, uint32_t addr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n"
                 : "=r"(r0), "=r"(r1) : "r"(addr));
#else
    r0 = r1 = 0u; (void)addr;
#endif
}

__device__ __forceinline__ uint32_t ada_pack_bf16x2(float a, float b) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    uint32_t r;
    asm("cvt.rn.bf16x2.f32 %0, %2, %1;" : "=r"(r) : "f"(a), "f"(b));
    return r;
#else
    return (uint32_t)f32_to_bf16(a) | ((uint32_t)f32_to_bf16(b) << 16);
#endif
}

/* Ada sm_89 native E4M3 x E4M3 -> F32 Tensor Core MMA (identical register layout to sm_120a). */
__device__ __forceinline__ void ada_mma_e4m3(
    float& c0, float& c1, float& c2, float& c3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(c0), "+f"(c1), "+f"(c2), "+f"(c3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#else
    (void)c0; (void)c1; (void)c2; (void)c3; (void)a0; (void)a1; (void)a2; (void)a3; (void)b0; (void)b1;
#endif
}

/* Convert 4 packed E2M1 nibbles (2 contiguous bytes, low nibble = even) into 4 exact E4M3 bytes
 * using Basalt-Ada's __byte_perm LUT (moe_mxfp8.cu). */
__device__ __forceinline__ uint32_t ada_unpack_e2m1_e4m3x4(uint16_t two_bytes) {
    const uint32_t u = (uint32_t)two_bytes;
    const uint32_t x = (u & 0x000Fu) | ((u & 0x00F0u) << 4) |
                       ((u & 0x0F00u) << 8) | ((u & 0xF000u) << 12);
    const uint32_t m = x & 0x07070707u;
    const uint32_t sel = (m & 0x7u) | ((m >> 4) & 0x70u) |
                         ((m >> 8) & 0x700u) | ((m >> 12) & 0x7000u);
    return __byte_perm(0x3C383000u, 0x4C484440u, sel) | ((x & 0x08080808u) << 4);
}

__device__ __forceinline__ void ada_e4m3x2_to_f32(uint16_t p, float& f0, float& f1) {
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

__device__ __forceinline__ float ada_ld_scale_dt(const void* p, int64_t idx, uint32_t dt) {
    if (dt == RAD_F32)  return reinterpret_cast<const float*>(p)[idx];
    if (dt == RAD_BF16) return bf16_to_f32(reinterpret_cast<const uint16_t*>(p)[idx]);
    if (dt == RAD_F16)  return f16_to_f32(reinterpret_cast<const uint16_t*>(p)[idx]);
    return 1.0f;
}

__device__ __forceinline__ int ada_sw128(int row, int byte_col) {
    return row * 128 + (byte_col ^ ((row & 7) << 4));
}

/* ================================================================== 1. Ada FP8A8 Prefill TC (128x64)
 * Fits 2 CTAs/SM inside Ada's 99 KiB (101,376 B) opt-in SMEM:
 *   BLK_SCALE=true:  50,176 B * 2 = 100,352 B <= 101,376 B (2 CTAs/SM)
 *   BLK_SCALE=false: 49,920 B * 2 =  99,840 B <= 101,376 B (2 CTAs/SM) */
template <bool BLK_SCALE>
struct AdaFp8Smem {
    uint8_t sA[2][128 * 128];   /* 32,768 B */
    uint8_t sB[2][64 * 128];    /* 16,384 B */
    float   sAS[128];           /*    512 B (single-buffered, written before sync) */
    float   sBS[64];            /*    256 B -> 49,920 B total! */
};

template <>
struct AdaFp8Smem<true> {
    uint8_t sA[2][128 * 128];   /* 32,768 B */
    uint8_t sB[2][64 * 128];    /* 16,384 B */
    float   sAS[2][128];        /*  1,024 B -> 50,176 B total! */
};

template <bool BLK_SCALE>
__global__ __launch_bounds__(256, 2) void ada_gemm_fp8a8_tc128_kernel(
    const uint8_t* __restrict__ A, const float* __restrict__ AS,
    const uint8_t* __restrict__ B, const void* __restrict__ BS,
    uint32_t bs_dt, int bs_rblk, uint16_t* __restrict__ Y,
    int M, int N, int K, int a_ld, int b_ld, int y_ld, int as_ld, int bs_ld) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    extern __shared__ uint8_t sm_raw[];
    AdaFp8Smem<BLK_SCALE>* sm = reinterpret_cast<AdaFp8Smem<BLK_SCALE>*>(sm_raw);

    const int tid   = (int)threadIdx.x;
    const int warp  = tid >> 5;
    const int lane  = tid & 31;
    const int gid   = lane >> 2;
    const int tid_g = lane & 3;
    const int wy    = warp >> 1;  /* 0..3 -> 32 M-rows */
    const int wx    = warp & 1;   /* 0..1 -> 32 N-cols */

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
    const int ngrp = K >> 7;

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
            ada_cp_async16(sm->sA[st] + ada_sw128(r, c_16),
                           (gm < M) ? (A + (size_t)gm * a_ld + k0 + c_16) : A, gm < M);
        }
#pragma unroll
        for (int r0 = 0; r0 < 64; r0 += 32) {
            const int r = r0 + r_sub;
            const int gn = n0 + r;
            ada_cp_async16(sm->sB[st] + ada_sw128(r, c_16),
                           (gn < N) ? (B + (size_t)gn * b_ld + k0 + c_16) : B, gn < N);
        }
        ada_cp_commit();
    };

    const int gm_sc = m0 + tid;
    const int gn_sc = n0 + (tid - 128);
    const bool live_as = (tid < 128) && (gm_sc < M) && (AS != nullptr);
    const bool live_bs = (!BLK_SCALE) && (tid >= 128 && tid < 192) && (gn_sc < N) && (BS != nullptr);
    const int b_blk_row = BLK_SCALE ? (n0 / bs_rblk) : (live_bs ? (gn_sc / bs_rblk) : 0);

    issue_stage(0, 0);
    float pref_as = live_as ? AS[(size_t)gm_sc * as_ld] : 1.0f;
    float pref_bs = BLK_SCALE
        ? ((BS && n0 < N) ? ada_ld_scale_dt(BS, (int64_t)b_blk_row * bs_ld, bs_dt) : 1.0f)
        : (live_bs ? ada_ld_scale_dt(BS, (int64_t)b_blk_row * bs_ld, bs_dt) : 1.0f);

    for (int g = 0; g < ngrp; ++g) {
        const int st = g & 1;
        ada_cp_wait<0>();
        if constexpr (BLK_SCALE) {
            if (tid < 128) sm->sAS[st][tid] = pref_as;
        } else {
            if (tid < 128) sm->sAS[tid] = pref_as;
            if (tid >= 128 && tid < 192) sm->sBS[tid - 128] = pref_bs;
        }
        const float sb_blk = BLK_SCALE ? pref_bs : 1.0f;
        __syncthreads();

        if (g + 1 < ngrp) {
            issue_stage(st ^ 1, g + 1);
            if (live_as) pref_as = AS[(size_t)gm_sc * as_ld + (g + 1)];
            if constexpr (BLK_SCALE) {
                if (BS && n0 < N) pref_bs = ada_ld_scale_dt(BS, (int64_t)b_blk_row * bs_ld + (g + 1), bs_dt);
            } else if (live_bs) {
                pref_bs = ada_ld_scale_dt(BS, (int64_t)b_blk_row * bs_ld + (g + 1), bs_dt);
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
                ada_ldsm4(a0[mt], a1[mt], a2[mt], a3[mt], ada_smem_addr(sm->sA[st] + ada_sw128(ar, ac)));
            }
#pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                const int br = wx * 32 + nt * 8 + (lane & 7);
                const int bc = k_byte + (((lane >> 3) & 1) << 4);
                uint32_t b0, b1;
                ada_ldsm2(b0, b1, ada_smem_addr(sm->sB[st] + ada_sw128(br, bc)));
#pragma unroll
                for (int mt = 0; mt < 2; ++mt) {
                    ada_mma_e4m3(sub[mt][nt][0], sub[mt][nt][1], sub[mt][nt][2], sub[mt][nt][3],
                                 a0[mt], a1[mt], a2[mt], a3[mt], b0, b1);
                }
            }
        }

        if constexpr (BLK_SCALE) {
#pragma unroll
            for (int mt = 0; mt < 2; ++mt) {
                const float s0 = sm->sAS[st][wy * 32 + mt * 16 + gid] * sb_blk;
                const float s1 = sm->sAS[st][wy * 32 + mt * 16 + gid + 8] * sb_blk;
#pragma unroll
                for (int nt = 0; nt < 4; ++nt) {
                    acc[mt][nt][0] = fmaf(sub[mt][nt][0], s0, acc[mt][nt][0]);
                    acc[mt][nt][1] = fmaf(sub[mt][nt][1], s0, acc[mt][nt][1]);
                    acc[mt][nt][2] = fmaf(sub[mt][nt][2], s1, acc[mt][nt][2]);
                    acc[mt][nt][3] = fmaf(sub[mt][nt][3], s1, acc[mt][nt][3]);
                }
            }
        } else {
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
            /* Ensure sAS/sBS reads finish before next iter overwrites single-buffered scales. */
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
                        ada_pack_bf16x2(acc[mt][nt][0], acc[mt][nt][1]);
                if (mr1 < m_lim)
                    *reinterpret_cast<uint32_t*>(Y + (size_t)(m0 + mr1) * y_ld + nc0) =
                        ada_pack_bf16x2(acc[mt][nt][2], acc[mt][nt][3]);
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

/* ================================================================== 2. Ada FP8A8 TC Decode (M=1..16)
 * 4 warps = 128 threads, 8 N-rows/CTA, 4-way split-K across G=128 groups using native ada_mma_e4m3. */
template <bool BLK_SCALE>
__global__ __launch_bounds__(128) void ada_gemm_fp8_decode_tc_kernel(
    const uint8_t* __restrict__ A, const float* __restrict__ AS,
    const uint8_t* __restrict__ B, const void* __restrict__ BS,
    uint32_t bs_dt, int bs_rblk, uint16_t* __restrict__ Y,
    int M, int N, int K, int a_ld, int b_ld, int y_ld, int as_ld, int bs_ld) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    const int tid   = (int)threadIdx.x;
    const int warp  = tid >> 5;
    const int lane  = tid & 31;
    const int gid   = lane >> 2;
    const int tid_g = lane & 3;

    const int n0    = (int)blockIdx.x * 8;
    const int b_row = n0 + gid;
    const bool live_b = (b_row < N);
    const int ngrp  = K >> 7;

    /* PDL2 (Hopper sm_90 / sm_100): prefetch first weight group before pdl_wait(). */
    uint4 pre_lo = make_uint4(0u, 0u, 0u, 0u);
    uint4 pre_hi = make_uint4(0u, 0u, 0u, 0u);
    if (live_b && warp < ngrp) {
        const uint8_t* bp = B + (size_t)b_row * b_ld + (size_t)warp * 128;
        pre_lo = ld_cs_u4(bp + tid_g * 16);
        pre_hi = ld_cs_u4(bp + 64 + tid_g * 16);
    }
    pdl_wait();

    __shared__ float sOut[4][16][8];
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    const int ar0 = gid;
    const int ar1 = gid + 8;
    const bool live_a0 = (ar0 < M);
    const bool live_a1 = (ar1 < M);
    const int b_blk_row = BLK_SCALE ? (n0 / bs_rblk) : 0;
    const int nc0 = n0 + 2 * tid_g;
    const int nc1 = nc0 + 1;
    const int bs_row0 = (!BLK_SCALE && nc0 < N) ? (nc0 / bs_rblk) : 0;
    const int bs_row1 = (!BLK_SCALE && nc1 < N) ? (nc1 / bs_rblk) : 0;

    for (int g = warp; g < ngrp; g += 4) {
        uint4 b_lo = make_uint4(0u, 0u, 0u, 0u);
        uint4 b_hi = make_uint4(0u, 0u, 0u, 0u);
        if (live_b) {
            if (g == warp) {
                b_lo = pre_lo;
                b_hi = pre_hi;
            } else {
                const uint8_t* bp = B + (size_t)b_row * b_ld + (size_t)g * 128;
                b_lo = ld_cs_u4(bp + tid_g * 16);
                b_hi = ld_cs_u4(bp + 64 + tid_g * 16);
            }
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
        float sub[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            const int ko = ks * 32 + tid_g * 4;
            const uint32_t a0 = live_a0 ? *reinterpret_cast<const uint32_t*>(ap0 + ko) : 0u;
            const uint32_t a2 = live_a0 ? *reinterpret_cast<const uint32_t*>(ap0 + ko + 16) : 0u;
            const uint32_t a1 = live_a1 ? *reinterpret_cast<const uint32_t*>(ap1 + ko) : 0u;
            const uint32_t a3 = live_a1 ? *reinterpret_cast<const uint32_t*>(ap1 + ko + 16) : 0u;
            ada_mma_e4m3(sub[0], sub[1], sub[2], sub[3], a0, a1, a2, a3, b0s[ks], b1s[ks]);
        }

        const float sa0 = live_a0 ? (AS ? AS[(size_t)ar0 * as_ld + g] : 1.0f) : 0.0f;
        const float sa1 = live_a1 ? (AS ? AS[(size_t)ar1 * as_ld + g] : 1.0f) : 0.0f;
        if constexpr (BLK_SCALE) {
            const float sb = (BS && n0 < N) ? ada_ld_scale_dt(BS, (int64_t)b_blk_row * bs_ld + g, bs_dt) : 1.0f;
            const float s0 = sa0 * sb;
            const float s1 = sa1 * sb;
            acc[0] = fmaf(sub[0], s0, acc[0]);
            acc[1] = fmaf(sub[1], s0, acc[1]);
            acc[2] = fmaf(sub[2], s1, acc[2]);
            acc[3] = fmaf(sub[3], s1, acc[3]);
        } else {
            const float sb0 = (BS && nc0 < N) ? ada_ld_scale_dt(BS, (int64_t)bs_row0 * bs_ld + g, bs_dt) : 1.0f;
            const float sb1 = (BS && nc1 < N) ? ada_ld_scale_dt(BS, (int64_t)bs_row1 * bs_ld + g, bs_dt) : 1.0f;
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

/* ================================================================== 3. Ada MXFP4A8 Prefill TC (128x64)
 * 41,984 B SMEM (< 48 KiB -> 2 CTAs/SM without opt-in!).
 * Unpacks packed E2M1 -> exact E4M3 via __byte_perm LUT and runs native Ada FP8 TC per k32 block. */
struct AdaMxfp4Smem {
    uint8_t  sA[2][128 * 128];   /* 32,768 B (128B XOR swizzle) */
    uint8_t  sB[2][64][64];      /*  8,192 B (4 x 16B packed E2M1 blocks/row) */
    uint32_t sBS[2][64];         /*    512 B (4 packed UE8M0 bytes/row) */
    float    sAS[128];           /*    512 B -> 41,984 B total (2 CTAs/SM!) */
};

template <bool A_GRP_32>
__global__ __launch_bounds__(256, 2) void ada_gemm_mxfp4a8_tc_kernel(
    const uint8_t* __restrict__ A, const float* __restrict__ AS, int a_grp,
    const uint8_t* __restrict__ B, const uint8_t* __restrict__ BS, uint16_t* __restrict__ Y,
    int M, int N, int K, int a_ld, int b_row_bytes, int y_ld, int as_ld, int bs_ld) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    extern __shared__ uint8_t sm_raw[];
    AdaMxfp4Smem* sm = reinterpret_cast<AdaMxfp4Smem*>(sm_raw);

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

    const int r_sub  = tid >> 3;         /* 0..31 */
    const int c_16   = (tid & 7) << 4;   /* 0,16..112 */
    const int br_sub = tid >> 2;         /* 0..63 */
    const int bc_16  = (tid & 3) << 4;   /* 0,16,32,48 */

    auto issue_stage = [&](int st, int g) {
        const int k0 = g << 7;
        const int kb = k0 >> 1;
#pragma unroll
        for (int r0 = 0; r0 < 128; r0 += 32) {
            const int r = r0 + r_sub;
            const int gm = m0 + r;
            ada_cp_async16(sm->sA[st] + ada_sw128(r, c_16),
                           (gm < M) ? (A + (size_t)gm * a_ld + k0 + c_16) : A, gm < M);
        }
        {
            const int gn = n0 + br_sub;
            ada_cp_async16(&sm->sB[st][br_sub][bc_16],
                           (gn < N) ? (B + (size_t)gn * b_row_bytes + kb + bc_16) : B, gn < N);
        }
        ada_cp_commit();
    };

    issue_stage(0, 0);

    for (int g = 0; g < nstages; ++g) {
        const int st = g & 1;
        if (g + 1 < nstages) {
            issue_stage(st ^ 1, g + 1);
            ada_cp_wait<1>();
        } else {
            ada_cp_wait<0>();
        }
        if (tid < 64) {
            const int gn = n0 + tid;
            if (gn < N) {
                const uint8_t* sp = BS + (size_t)gn * bs_ld + g * 4;
                sm->sBS[st][tid] = (uint32_t)sp[0] | ((uint32_t)sp[1] << 8) |
                                   ((uint32_t)sp[2] << 16) | ((uint32_t)sp[3] << 24);
            } else {
                sm->sBS[st][tid] = 0x7F7F7F7Fu;
            }
        }
        if constexpr (!A_GRP_32) {
            if (tid < 128) {
                const int gm = m0 + tid;
                sm->sAS[tid] = (gm < M && AS) ? AS[(size_t)gm * as_ld + (g * 128) / a_grp] : 1.0f;
            }
        }
        __syncthreads();

        auto step_ks = [&](int ks) {
            const int k_byte = ks * 32;
            uint32_t a0[2], a1[2], a2[2], a3[2];
#pragma unroll
            for (int mt = 0; mt < 2; ++mt) {
                const int ar = wy * 32 + mt * 16 + (lane & 15);
                const int ac = k_byte + ((lane >> 4) << 4);
                ada_ldsm4(a0[mt], a1[mt], a2[mt], a3[mt], ada_smem_addr(sm->sA[st] + ada_sw128(ar, ac)));
            }
            float sa0[2], sa1[2];
#pragma unroll
            for (int mt = 0; mt < 2; ++mt) {
                if constexpr (A_GRP_32) {
                    const int gm0 = m0 + wy * 32 + mt * 16 + gid;
                    const int gm1 = gm0 + 8;
                    const int ag = g * 4 + ks;
                    sa0[mt] = (gm0 < M && AS) ? AS[(size_t)gm0 * as_ld + ag] : 1.0f;
                    sa1[mt] = (gm1 < M && AS) ? AS[(size_t)gm1 * as_ld + ag] : 1.0f;
                } else {
                    sa0[mt] = sm->sAS[wy * 32 + mt * 16 + gid];
                    sa1[mt] = sm->sAS[wy * 32 + mt * 16 + gid + 8];
                }
            }
#pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                const int br = wx * 32 + nt * 8 + gid;
                const uint16_t p0 = *reinterpret_cast<const uint16_t*>(&sm->sB[st][br][ks * 16 + tid_g * 2]);
                const uint16_t p1 = *reinterpret_cast<const uint16_t*>(&sm->sB[st][br][ks * 16 + 8 + tid_g * 2]);
                const uint32_t b0 = ada_unpack_e2m1_e4m3x4(p0);
                const uint32_t b1 = ada_unpack_e2m1_e4m3x4(p1);
                /* UE8M0 scale for output columns nc0 and nc1 of this n8 tile: */
                const int nc0 = wx * 32 + nt * 8 + 2 * tid_g;
                const float sb0 = ue8m0_to_f32((sm->sBS[st][nc0] >> (ks * 8)) & 0xFFu);
                const float sb1 = ue8m0_to_f32((sm->sBS[st][nc0 + 1] >> (ks * 8)) & 0xFFu);
#pragma unroll
                for (int mt = 0; mt < 2; ++mt) {
                    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
                    ada_mma_e4m3(d0, d1, d2, d3, a0[mt], a1[mt], a2[mt], a3[mt], b0, b1);
                    acc[mt][nt][0] = fmaf(d0 * sa0[mt], sb0, acc[mt][nt][0]);
                    acc[mt][nt][1] = fmaf(d1 * sa0[mt], sb1, acc[mt][nt][1]);
                    acc[mt][nt][2] = fmaf(d2 * sa1[mt], sb0, acc[mt][nt][2]);
                    acc[mt][nt][3] = fmaf(d3 * sa1[mt], sb1, acc[mt][nt][3]);
                }
            }
        };
#pragma unroll
        for (int ks = 0; ks < 4; ++ks) step_ks(ks);
        __syncthreads();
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
                        ada_pack_bf16x2(acc[mt][nt][0], acc[mt][nt][1]);
                if (mr1 < m_lim)
                    *reinterpret_cast<uint32_t*>(Y + (size_t)(m0 + mr1) * y_ld + nc0) =
                        ada_pack_bf16x2(acc[mt][nt][2], acc[mt][nt][3]);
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

/* ================================================================== 4. Ada MXFP4A8 Decode GEMV
 * 4 warps = 128 threads, 1 warp/row, 16B streaming loads + HW cvt.rn.f16x2.e4m3x2. */
template <int MT, bool A_FP8>
__global__ __launch_bounds__(128) void ada_gemm_mxfp4_decode_kernel(
    const void* __restrict__ A, const float* __restrict__ AS, int a_grp,
    const uint8_t* __restrict__ B, const uint8_t* __restrict__ BS, uint16_t* __restrict__ Y,
    int M, int N, int K, int a_ld, int b_row_bytes, int y_ld, int as_ld, int bs_ld) {
    const int tid  = (int)threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int n    = (int)blockIdx.x * 4 + warp;
    const bool live = (n < N);
    const int ngrp = K >> 5;

    /* PDL2 (Hopper sm_90 / sm_100): prefetch first 16B MXFP4 block + scale before pdl_wait(). */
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
                        ada_e4m3x2_to_f32((uint16_t)(aw[i] & 0xFFFFu), f0, f1);
                        ada_e4m3x2_to_f32((uint16_t)(aw[i] >> 16),     f2, f3);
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
        for (int m = 0; m < MT; ++m)
            if (m < M) Y[(size_t)m * y_ld + n] = f32_to_bf16(acc[m]);
    }
}

/* ================================================================== 5. Ada Grouped MoE Prefill TC */
struct AdaMoeFp8Smem {
    uint8_t sA[64 * 128];
    uint8_t sB[128 * 128];
    float   sAS[64];
    float   sBS[128];
    int32_t sTok[64];
};

__global__ __launch_bounds__(256, 2) void ada_moe_fp8a8_tc_kernel(
    const uint8_t* __restrict__ A, const float* __restrict__ AS, int a_grp,
    const uint8_t* __restrict__ W0, const void* __restrict__ WS0, uint32_t ws0_dt, int ws0_rblk,
    const uint8_t* __restrict__ W1, const void* __restrict__ WS1, uint32_t ws1_dt, int ws1_rblk,
    const int32_t* __restrict__ sorted_tok, const int32_t* __restrict__ expert_off,
    uint16_t* __restrict__ Y, int T, int AR, int N, int N0, int N1, int K0, int K1,
    int parts, int n_expert, int top_k, int sorted_a,
    int64_t a_ld, int64_t as_ld, int64_t w0_es, int64_t w0_rs, int64_t ws0_es, int64_t ws0_rs,
    int64_t w1_es, int64_t w1_rs, int64_t ws1_es, int64_t ws1_rs, int64_t y_ld) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    const int e = (int)blockIdx.y;
    const int row_start = expert_off[e];
    const int row_end   = expert_off[e + 1];
    if (row_start >= row_end) return;

    __shared__ __align__(16) AdaMoeFp8Smem sm;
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
    const uint8_t* W   = odd ? W1  : W0;
    const void*    WS  = odd ? WS1 : WS0;
    const uint32_t wdt = odd ? ws1_dt : ws0_dt;
    const int      wrb = odd ? (ws1_rblk > 0 ? ws1_rblk : 1) : (ws0_rblk > 0 ? ws0_rblk : 1);
    const int64_t  wes = odd ? w1_es  : w0_es;
    const int64_t  wrs = odd ? w1_rs  : w0_rs;
    const int64_t wses = odd ? ws1_es : ws0_es;
    const int64_t wsrs = odd ? ws1_rs : ws0_rs;
    const int ngrp = ke >> 7;

    const int r_sub = tid >> 3;
    const int c_16  = (tid & 7) << 4;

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
            sm.sTok[tid] = tok;
        }
        __syncthreads();

        float acc[2][4][4];
#pragma unroll
        for (int mt = 0; mt < 2; ++mt)
#pragma unroll
            for (int nt = 0; nt < 4; ++nt)
#pragma unroll
                for (int c = 0; c < 4; ++c) acc[mt][nt][c] = 0.0f;

        for (int g = 0; g < ngrp; ++g) {
            const int k0 = g << 7;
#pragma unroll
            for (int r0 = 0; r0 < 64; r0 += 32) {
                const int r = r0 + r_sub;
                const int tok = sm.sTok[r];
                const int sw_off = ada_sw128(r, c_16);
                *reinterpret_cast<uint4*>(sm.sA + sw_off) = (tok >= 0)
                    ? *reinterpret_cast<const uint4*>(A + (int64_t)tok * a_ld + k0 + c_16)
                    : make_uint4(0u, 0u, 0u, 0u);
            }
#pragma unroll
            for (int r0 = 0; r0 < 128; r0 += 32) {
                const int r = r0 + r_sub;
                const int col = n0 + r;
                const int sw_off = ada_sw128(r, c_16);
                int wr_idx = -1;
                if (col < N) {
                    const int pp = col / fy;
                    const int jj = col - pp * fy;
                    if (jj < fc) wr_idx = pp * fc + jj;
                }
                *reinterpret_cast<uint4*>(sm.sB + sw_off) = (wr_idx >= 0)
                    ? *reinterpret_cast<const uint4*>(W + (int64_t)ix * wes + (int64_t)wr_idx * wrs + k0 + c_16)
                    : make_uint4(0u, 0u, 0u, 0u);
            }
            if (tid < 64) {
                const int tok = sm.sTok[tid];
                sm.sAS[tid] = (tok >= 0 && AS) ? AS[(int64_t)tok * as_ld + k0 / a_grp] : 1.0f;
            } else if (tid < 192) {
                const int r = tid - 64;
                const int col = n0 + r;
                float sb = 0.0f;
                if (col < N) {
                    const int pp = col / fy;
                    const int jj = col - pp * fy;
                    if (jj < fc) {
                        const int wr_idx = pp * fc + jj;
                        const int ws_row = wr_idx / wrb;
                        sb = WS ? ada_ld_scale_dt(WS, (int64_t)ix * wses + (int64_t)ws_row * wsrs + g, wdt) : 1.0f;
                    }
                }
                sm.sBS[r] = sb;
            }
            __syncthreads();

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
                    ada_ldsm4(a0[mt], a1[mt], a2[mt], a3[mt], ada_smem_addr(sm.sA + ada_sw128(ar, ac)));
                }
#pragma unroll
                for (int nt = 0; nt < 4; ++nt) {
                    const int br = wx * 32 + nt * 8 + (lane & 7);
                    const int bc = k_byte + (((lane >> 3) & 1) << 4);
                    uint32_t b0, b1;
                    ada_ldsm2(b0, b1, ada_smem_addr(sm.sB + ada_sw128(br, bc)));
#pragma unroll
                    for (int mt = 0; mt < 2; ++mt) {
                        ada_mma_e4m3(sub[mt][nt][0], sub[mt][nt][1], sub[mt][nt][2], sub[mt][nt][3],
                                     a0[mt], a1[mt], a2[mt], a3[mt], b0, b1);
                    }
                }
            }

#pragma unroll
            for (int mt = 0; mt < 2; ++mt) {
                const float sa0 = sm.sAS[wy * 32 + mt * 16 + gid];
                const float sa1 = sm.sAS[wy * 32 + mt * 16 + gid + 8];
#pragma unroll
                for (int nt = 0; nt < 4; ++nt) {
                    const int nc0 = wx * 32 + nt * 8 + 2 * tid_g;
                    const float sb0 = sm.sBS[nc0];
                    const float sb1 = sm.sBS[nc0 + 1];
                    acc[mt][nt][0] += (sub[mt][nt][0] * sa0) * sb0;
                    acc[mt][nt][1] += (sub[mt][nt][1] * sa0) * sb1;
                    acc[mt][nt][2] += (sub[mt][nt][2] * sa1) * sb0;
                    acc[mt][nt][3] += (sub[mt][nt][3] * sa1) * sb1;
                }
            }
            __syncthreads();
        }

#pragma unroll
        for (int mt = 0; mt < 2; ++mt) {
            const int mr0 = wy * 32 + mt * 16 + gid;
            const int mr1 = mr0 + 8;
            const bool v0 = (mr0 < m_lim) && (sm.sTok[mr0] >= 0);
            const bool v1 = (mr1 < m_lim) && (sm.sTok[mr1] >= 0);
#pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                const int nc0 = n0 + wx * 32 + nt * 8 + 2 * tid_g;
                const int nc1 = nc0 + 1;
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
        __syncthreads();
    }
#endif
}

struct AdaMoeMxfp4Smem {
    uint8_t  sA[64 * 128];
    uint8_t  sB[128][64];
    uint32_t sBS[128];
    float    sAS[4][64];
    int32_t  sTok[64];
};

template <bool A_G32>
__global__ __launch_bounds__(256, 2) void ada_moe_mxfp4a8_tc_kernel(
    const uint8_t* __restrict__ A, const float* __restrict__ AS, int a_grp,
    const uint8_t* __restrict__ W0, const uint8_t* __restrict__ WS0,
    const uint8_t* __restrict__ W1, const uint8_t* __restrict__ WS1,
    const int32_t* __restrict__ sorted_tok, const int32_t* __restrict__ expert_off,
    uint16_t* __restrict__ Y, int T, int AR, int N, int N0, int N1, int K0, int K1,
    int parts, int n_expert, int top_k, int sorted_a,
    int64_t a_ld, int64_t as_ld, int64_t w0_es, int64_t w0_rs, int64_t ws0_es, int64_t ws0_rs,
    int64_t w1_es, int64_t w1_rs, int64_t ws1_es, int64_t ws1_rs, int64_t y_ld) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    const int e = (int)blockIdx.y;
    const int row_start = expert_off[e];
    const int row_end   = expert_off[e + 1];
    if (row_start >= row_end) return;

    __shared__ __align__(16) AdaMoeMxfp4Smem sm;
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
    const uint8_t* W  = odd ? W1  : W0;
    const uint8_t* WS = odd ? WS1 : WS0;
    const int64_t  wes = odd ? w1_es  : w0_es;
    const int64_t  wrs = odd ? w1_rs  : w0_rs;
    const int64_t wses = odd ? ws1_es : ws0_es;
    const int64_t wsrs = odd ? ws1_rs : ws0_rs;
    const int nstages = ke >> 7;

    const int r_sub  = tid >> 3;
    const int c_16   = (tid & 7) << 4;
    const int br_sub = tid >> 2;
    const int bc_16  = (tid & 3) << 4;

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
            sm.sTok[tid] = tok;
        }
        __syncthreads();

        float acc[2][4][4];
#pragma unroll
        for (int mt = 0; mt < 2; ++mt)
#pragma unroll
            for (int nt = 0; nt < 4; ++nt)
#pragma unroll
                for (int c = 0; c < 4; ++c) acc[mt][nt][c] = 0.0f;

        for (int g = 0; g < nstages; ++g) {
            const int k0 = g << 7;
            const int kb = k0 >> 1;
#pragma unroll
            for (int r0 = 0; r0 < 64; r0 += 32) {
                const int r = r0 + r_sub;
                const int tok = sm.sTok[r];
                const int sw_off = ada_sw128(r, c_16);
                *reinterpret_cast<uint4*>(sm.sA + sw_off) = (tok >= 0)
                    ? *reinterpret_cast<const uint4*>(A + (int64_t)tok * a_ld + k0 + c_16)
                    : make_uint4(0u, 0u, 0u, 0u);
            }
#pragma unroll
            for (int r0 = 0; r0 < 128; r0 += 64) {
                const int r = r0 + br_sub;
                const int col = n0 + r;
                int wr_idx = -1;
                if (col < N) {
                    const int pp = col / fy;
                    const int jj = col - pp * fy;
                    if (jj < fc) wr_idx = pp * fc + jj;
                }
                *reinterpret_cast<uint4*>(&sm.sB[r][bc_16]) = (wr_idx >= 0)
                    ? *reinterpret_cast<const uint4*>(W + (int64_t)ix * wes + (int64_t)wr_idx * wrs + kb + bc_16)
                    : make_uint4(0u, 0u, 0u, 0u);
            }
            if constexpr (A_G32) {
                const int ks_i = tid >> 6;
                const int mr_i = tid & 63;
                const int tok = sm.sTok[mr_i];
                sm.sAS[ks_i][mr_i] = (tok >= 0 && AS) ? AS[(int64_t)tok * as_ld + g * 4 + ks_i] : 1.0f;
            } else if (tid < 64) {
                const int tok = sm.sTok[tid];
                sm.sAS[0][tid] = (tok >= 0 && AS) ? AS[(int64_t)tok * as_ld + k0 / a_grp] : 1.0f;
            }
            if (tid < 128) {
                const int r = tid;
                const int col = n0 + r;
                uint32_t sf = 0x7F7F7F7Fu;
                if (col < N) {
                    const int pp = col / fy;
                    const int jj = col - pp * fy;
                    if (jj < fc && WS) {
                        const int wr_idx = pp * fc + jj;
                        const uint8_t* sp = WS + (int64_t)ix * wses + (int64_t)wr_idx * wsrs + g * 4;
                        sf = (uint32_t)sp[0] | ((uint32_t)sp[1] << 8) |
                             ((uint32_t)sp[2] << 16) | ((uint32_t)sp[3] << 24);
                    }
                }
                sm.sBS[r] = sf;
            }
            __syncthreads();

#pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                const int k_byte = ks * 32;
                uint32_t a0[2], a1[2], a2[2], a3[2];
#pragma unroll
                for (int mt = 0; mt < 2; ++mt) {
                    const int ar = wy * 32 + mt * 16 + (lane & 15);
                    const int ac = k_byte + ((lane >> 4) << 4);
                    ada_ldsm4(a0[mt], a1[mt], a2[mt], a3[mt], ada_smem_addr(sm.sA + ada_sw128(ar, ac)));
                }
#pragma unroll
                for (int nt = 0; nt < 4; ++nt) {
                    const int br = wx * 32 + nt * 8 + gid;
                    const uint16_t p0 = *reinterpret_cast<const uint16_t*>(&sm.sB[br][ks * 16 + tid_g * 2]);
                    const uint16_t p1 = *reinterpret_cast<const uint16_t*>(&sm.sB[br][ks * 16 + 8 + tid_g * 2]);
                    const uint32_t b0 = ada_unpack_e2m1_e4m3x4(p0);
                    const uint32_t b1 = ada_unpack_e2m1_e4m3x4(p1);
                    const int nc0 = wx * 32 + nt * 8 + 2 * tid_g;
                    const float sb0 = ue8m0_to_f32((sm.sBS[nc0] >> (ks * 8)) & 0xFFu);
                    const float sb1 = ue8m0_to_f32((sm.sBS[nc0 + 1] >> (ks * 8)) & 0xFFu);
#pragma unroll
                    for (int mt = 0; mt < 2; ++mt) {
                        float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
                        ada_mma_e4m3(d0, d1, d2, d3, a0[mt], a1[mt], a2[mt], a3[mt], b0, b1);
                        const float sa0 = sm.sAS[A_G32 ? ks : 0][wy * 32 + mt * 16 + gid];
                        const float sa1 = sm.sAS[A_G32 ? ks : 0][wy * 32 + mt * 16 + gid + 8];
                        acc[mt][nt][0] = fmaf(d0 * sa0, sb0, acc[mt][nt][0]);
                        acc[mt][nt][1] = fmaf(d1 * sa0, sb1, acc[mt][nt][1]);
                        acc[mt][nt][2] = fmaf(d2 * sa1, sb0, acc[mt][nt][2]);
                        acc[mt][nt][3] = fmaf(d3 * sa1, sb1, acc[mt][nt][3]);
                    }
                }
            }
            __syncthreads();
        }

#pragma unroll
        for (int mt = 0; mt < 2; ++mt) {
            const int mr0 = wy * 32 + mt * 16 + gid;
            const int mr1 = mr0 + 8;
            const bool v0 = (mr0 < m_lim) && (sm.sTok[mr0] >= 0);
            const bool v1 = (mr1 < m_lim) && (sm.sTok[mr1] >= 0);
#pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                const int nc0 = n0 + wx * 32 + nt * 8 + 2 * tid_g;
                const int nc1 = nc0 + 1;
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
        __syncthreads();
    }
#endif
}

__global__ __launch_bounds__(256) void ada_moe_zero_tail_kernel(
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

}  // namespace

/* ================================================================== Host entry points */

int cu_ada_launch_gemm_fp8a8(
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
            launch_pdl(ada_gemm_fp8_decode_tc_kernel<true>, grid, dim3(128), 0, cs,
                       A, AS, B, BS, bs_dt, bs_rblk, Y, M, N, K, a_ld, b_ld, y_ld, as_ld, bs_ld);
        } else {
            launch_pdl(ada_gemm_fp8_decode_tc_kernel<false>, grid, dim3(128), 0, cs,
                       A, AS, B, BS, bs_dt, bs_rblk, Y, M, N, K, a_ld, b_ld, y_ld, as_ld, bs_ld);
        }
        return 1;
    }

    const bool blk_scale = (bs_rblk >= 64) && ((bs_rblk & 63) == 0);
    auto* kern = blk_scale ? ada_gemm_fp8a8_tc128_kernel<true> : ada_gemm_fp8a8_tc128_kernel<false>;
    const size_t smem_sz = blk_scale ? sizeof(AdaFp8Smem<true>) : sizeof(AdaFp8Smem<false>);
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

/* ================================================================== 1b. Ada/Hopper MXFP8A8
 * Native m16n8k32 FP8 Tensor Core prefill (M > 8, K % 128 == 0, G = 32, a_grp = 32 or 128)
 * with <= 49,920 B SMEM -> 2 CTAs/SM on Ada & Hopper!
 * And 1-warp-per-row 16B streaming decode GEMV with HW cvt.rn.f16x2.e4m3x2 & PDL2 (M <= 8). */
namespace {

struct AdaMxfp8Smem {
    uint8_t sA[2][128 * 128];   /* 32,768 B */
    uint8_t sB[2][64 * 128];    /* 16,384 B */
    float   sAS[128];           /*    512 B (used when !A_G32; L1 direct for A_G32) */
    uint8_t sBS[4][64];         /*    256 B -> 49,920 B total (<= 50,176 B -> 2 CTAs/SM!) */
};

template <bool AS_E8M0>
__device__ __forceinline__ float ada_ld_as(const void* AS, size_t idx) {
    if (!AS) return 1.0f;
    if constexpr (AS_E8M0) return ue8m0_to_f32(reinterpret_cast<const uint8_t*>(AS)[idx]);
    return reinterpret_cast<const float*>(AS)[idx];
}

template <bool A_G32, bool AS_E8M0>
__global__ __launch_bounds__(256, 2) void ada_gemm_mxfp8a8_tc128_kernel(
    const uint8_t* __restrict__ A, const void* __restrict__ AS, int a_grp,
    const uint8_t* __restrict__ B, const uint8_t* __restrict__ BS, uint16_t* __restrict__ Y,
    int M, int N, int K, int a_ld, int b_ld, int y_ld, int as_ld, int bs_ld) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    extern __shared__ uint8_t sm_raw[];
    AdaMxfp8Smem* sm = reinterpret_cast<AdaMxfp8Smem*>(sm_raw);

    const int tid   = (int)threadIdx.x;
    const int warp  = tid >> 5;
    const int lane  = tid & 31;
    const int gid   = lane >> 2;
    const int tid_g = lane & 3;
    const int wy    = warp >> 1;  /* 0..3 -> 32 M-rows */
    const int wx    = warp & 1;   /* 0..1 -> 32 N-cols */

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
    const int nstage = K >> 7;  /* 128 elements = 4 MXFP8 groups per stage */

    float acc[2][4][4];
#pragma unroll
    for (int mt = 0; mt < 2; ++mt)
#pragma unroll
        for (int nt = 0; nt < 4; ++nt)
#pragma unroll
            for (int c = 0; c < 4; ++c) acc[mt][nt][c] = 0.0f;

    const int r_sub = tid >> 3;
    const int c_16  = (tid & 7) << 4;

    auto issue_stage = [&](int st, int s) {
        const int k0 = s << 7;
#pragma unroll
        for (int r0 = 0; r0 < 128; r0 += 32) {
            const int r = r0 + r_sub;
            const int gm = m0 + r;
            ada_cp_async16(sm->sA[st] + ada_sw128(r, c_16),
                           (gm < M) ? (A + (size_t)gm * a_ld + k0 + c_16) : A, gm < M);
        }
#pragma unroll
        for (int r0 = 0; r0 < 64; r0 += 32) {
            const int r = r0 + r_sub;
            const int gn = n0 + r;
            ada_cp_async16(sm->sB[st] + ada_sw128(r, c_16),
                           (gn < N) ? (B + (size_t)gn * b_ld + k0 + c_16) : B, gn < N);
        }
        ada_cp_commit();
    };

    issue_stage(0, 0);

    for (int s = 0; s < nstage; ++s) {
        const int st = s & 1;
        ada_cp_wait<0>();
        /* Load 4 raw UE8M0 scale bytes for 64 N-rows (256 threads -> 1 thread per (ks, n)) */
        {
            const int ks = tid >> 6;  /* 0..3 */
            const int nr = tid & 63;  /* 0..63 */
            const int gn = n0 + nr;
            sm->sBS[ks][nr] = (gn < N && BS) ? BS[(size_t)gn * bs_ld + (s * 4 + ks)] : 0x7Fu;
        }
        if constexpr (!A_G32) {
            if (tid < 128) {
                const int gm = m0 + tid;
                sm->sAS[tid] = (gm < M) ? ada_ld_as<AS_E8M0>(AS, (size_t)gm * as_ld + ((s * 128) / a_grp)) : 1.0f;
            }
        }
        __syncthreads();

        if (s + 1 < nstage) issue_stage(st ^ 1, s + 1);

#pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            const int k_byte = ks * 32;
            uint32_t a0[2], a1[2], a2[2], a3[2];
#pragma unroll
            for (int mt = 0; mt < 2; ++mt) {
                const int ar = wy * 32 + mt * 16 + (lane & 15);
                const int ac = k_byte + ((lane >> 4) << 4);
                ada_ldsm4(a0[mt], a1[mt], a2[mt], a3[mt], ada_smem_addr(sm->sA[st] + ada_sw128(ar, ac)));
            }
            float sa0_0, sa1_0, sa0_1, sa1_1;
            if constexpr (A_G32) {
                const int ag = s * 4 + ks;
                const int gm00 = m0 + wy * 32 + 0  + gid;
                const int gm10 = m0 + wy * 32 + 8  + gid;
                const int gm01 = m0 + wy * 32 + 16 + gid;
                const int gm11 = m0 + wy * 32 + 24 + gid;
                sa0_0 = (gm00 < M) ? ada_ld_as<AS_E8M0>(AS, (size_t)gm00 * as_ld + ag) : 1.0f;
                sa1_0 = (gm10 < M) ? ada_ld_as<AS_E8M0>(AS, (size_t)gm10 * as_ld + ag) : 1.0f;
                sa0_1 = (gm01 < M) ? ada_ld_as<AS_E8M0>(AS, (size_t)gm01 * as_ld + ag) : 1.0f;
                sa1_1 = (gm11 < M) ? ada_ld_as<AS_E8M0>(AS, (size_t)gm11 * as_ld + ag) : 1.0f;
            } else {
                sa0_0 = sm->sAS[wy * 32 + 0  + gid];
                sa1_0 = sm->sAS[wy * 32 + 8  + gid];
                sa0_1 = sm->sAS[wy * 32 + 16 + gid];
                sa1_1 = sm->sAS[wy * 32 + 24 + gid];
            }
#pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                const int br = wx * 32 + nt * 8 + (lane & 7);
                const int bc = k_byte + (((lane >> 3) & 1) << 4);
                uint32_t b0, b1;
                ada_ldsm2(b0, b1, ada_smem_addr(sm->sB[st] + ada_sw128(br, bc)));
                const int nc0 = wx * 32 + nt * 8 + 2 * tid_g;
                const float sb0 = ue8m0_to_f32(sm->sBS[ks][nc0]);
                const float sb1 = ue8m0_to_f32(sm->sBS[ks][nc0 + 1]);
                float c0 = 0.0f, c1 = 0.0f, c2 = 0.0f, c3 = 0.0f;
                ada_mma_e4m3(c0, c1, c2, c3, a0[0], a1[0], a2[0], a3[0], b0, b1);
                acc[0][nt][0] = fmaf(c0 * sa0_0, sb0, acc[0][nt][0]);
                acc[0][nt][1] = fmaf(c1 * sa0_0, sb1, acc[0][nt][1]);
                acc[0][nt][2] = fmaf(c2 * sa1_0, sb0, acc[0][nt][2]);
                acc[0][nt][3] = fmaf(c3 * sa1_0, sb1, acc[0][nt][3]);
                float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
                ada_mma_e4m3(d0, d1, d2, d3, a0[1], a1[1], a2[1], a3[1], b0, b1);
                acc[1][nt][0] = fmaf(d0 * sa0_1, sb0, acc[1][nt][0]);
                acc[1][nt][1] = fmaf(d1 * sa0_1, sb1, acc[1][nt][1]);
                acc[1][nt][2] = fmaf(d2 * sa1_1, sb0, acc[1][nt][2]);
                acc[1][nt][3] = fmaf(d3 * sa1_1, sb1, acc[1][nt][3]);
            }
        }
        if (s + 1 < nstage) __syncthreads();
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
                        ada_pack_bf16x2(acc[mt][nt][0], acc[mt][nt][1]);
                if (mr1 < m_lim)
                    *reinterpret_cast<uint32_t*>(Y + (size_t)(m0 + mr1) * y_ld + nc0) =
                        ada_pack_bf16x2(acc[mt][nt][2], acc[mt][nt][3]);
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

/* 1-warp-per-row 16B streaming MXFP8 decode GEMV (M <= 16):
 * 4 warps = 128 threads -> 4 output rows/CTA.
 * 32 lanes x 16 bytes = 512 bytes = 16 MXFP8 groups of 32 per step (2 lanes per group).
 * Uses HW cvt.rn.f16x2.e4m3x2 + ld_cs_u4 + PDL2 prefetch. */
template <int MT, bool AS_E8M0>
__global__ __launch_bounds__(128) void ada_gemm_mxfp8_decode_wpr_kernel(
    const uint8_t* __restrict__ A, const void* __restrict__ AS, int a_grp,
    const uint8_t* __restrict__ B, const uint8_t* __restrict__ BS, uint16_t* __restrict__ Y,
    int M, int N, int K, int a_ld, int b_ld, int y_ld, int as_ld, int bs_ld) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    __shared__ __align__(16) uint4 sA[MT > 1 ? MT : 1][MT > 1 ? 32 : 1];

    const int tid  = (int)threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int sg   = lane >> 1;  /* 0..15 -> MXFP8 group offset within 512B step */
    const int kl   = lane & 1;   /* 0..1 -> low/high 16 bytes of 32-element group */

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
            ada_e4m3x2_to_f32((uint16_t)(aw[i] & 0xFFFFu), a0, a1);
            ada_e4m3x2_to_f32((uint16_t)(bw[i] & 0xFFFFu), b0, b1);
            ada_e4m3x2_to_f32((uint16_t)(aw[i] >> 16),     a2, a3);
            ada_e4m3x2_to_f32((uint16_t)(bw[i] >> 16),     b2, b3);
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
                const float sa = ada_ld_as<AS_E8M0>(AS, (size_t)((g * 32) / a_grp));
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
                    const float sa = ada_ld_as<AS_E8M0>(AS, (size_t)m * as_ld + ag);
                    acc[m] = fmaf(sub * sa, sb, acc[m]);
                }
            }
            __syncthreads();
        }
    }

    /* Reduce across the 16 sub-groups (even lanes 0,2,4,...,30 hold sums). */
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

struct AdaMoeMxfp8Smem {
    uint8_t sA[64 * 128];     /*  8,192 B */
    uint8_t sB[128 * 128];    /* 16,384 B */
    uint8_t sBS[4][128];      /*    512 B (4 raw UE8M0 bytes/row) */
    float   sAS[4][64];       /*  1,024 B */
    int32_t sTok[64];         /*    256 B -> 26,368 B total (2 CTAs/SM!) */
};

template <bool A_G32>
__global__ __launch_bounds__(256, 2) void ada_moe_mxfp8a8_tc_kernel(
    const uint8_t* __restrict__ A, const float* __restrict__ AS, int a_grp,
    const uint8_t* __restrict__ W0, const uint8_t* __restrict__ WS0,
    const uint8_t* __restrict__ W1, const uint8_t* __restrict__ WS1,
    const int32_t* __restrict__ sorted_tok, const int32_t* __restrict__ expert_off,
    uint16_t* __restrict__ Y, int T, int AR, int N, int N0, int N1, int K0, int K1,
    int parts, int n_expert, int top_k, int sorted_a,
    int64_t a_ld, int64_t as_ld, int64_t w0_es, int64_t w0_rs, int64_t ws0_es, int64_t ws0_rs,
    int64_t w1_es, int64_t w1_rs, int64_t ws1_es, int64_t ws1_rs, int64_t y_ld) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    const int e = (int)blockIdx.y;
    const int row_start = expert_off[e];
    const int row_end   = expert_off[e + 1];
    if (row_start >= row_end) return;

    __shared__ __align__(16) AdaMoeMxfp8Smem sm;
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
    const uint8_t* W  = odd ? W1  : W0;
    const uint8_t* WS = odd ? WS1 : WS0;
    const int64_t  wes = odd ? w1_es  : w0_es;
    const int64_t  wrs = odd ? w1_rs  : w0_rs;
    const int64_t wses = odd ? ws1_es : ws0_es;
    const int64_t wsrs = odd ? ws1_rs : ws0_rs;
    const int nstages = ke >> 7;

    const int r_sub = tid >> 3;
    const int c_16  = (tid & 7) << 4;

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
            sm.sTok[tid] = tok;
        }
        __syncthreads();

        float acc[2][4][4];
#pragma unroll
        for (int mt = 0; mt < 2; ++mt)
#pragma unroll
            for (int nt = 0; nt < 4; ++nt)
#pragma unroll
                for (int c = 0; c < 4; ++c) acc[mt][nt][c] = 0.0f;

        for (int g = 0; g < nstages; ++g) {
            const int k0 = g << 7;
#pragma unroll
            for (int r0 = 0; r0 < 64; r0 += 32) {
                const int r = r0 + r_sub;
                const int tok = sm.sTok[r];
                const int sw_off = ada_sw128(r, c_16);
                *reinterpret_cast<uint4*>(sm.sA + sw_off) = (tok >= 0)
                    ? *reinterpret_cast<const uint4*>(A + (int64_t)tok * a_ld + k0 + c_16)
                    : make_uint4(0u, 0u, 0u, 0u);
            }
#pragma unroll
            for (int r0 = 0; r0 < 128; r0 += 32) {
                const int r = r0 + r_sub;
                const int col = n0 + r;
                const int sw_off = ada_sw128(r, c_16);
                int wr_idx = -1;
                if (col < N) {
                    const int pp = col / fy;
                    const int jj = col - pp * fy;
                    if (jj < fc) wr_idx = pp * fc + jj;
                }
                *reinterpret_cast<uint4*>(sm.sB + sw_off) = (wr_idx >= 0)
                    ? *reinterpret_cast<const uint4*>(W + (int64_t)ix * wes + (int64_t)wr_idx * wrs + k0 + c_16)
                    : make_uint4(0u, 0u, 0u, 0u);
            }
            if constexpr (A_G32) {
                const int ks_i = tid >> 6;
                const int mr_i = tid & 63;
                const int tok = sm.sTok[mr_i];
                sm.sAS[ks_i][mr_i] = (tok >= 0 && AS) ? AS[(int64_t)tok * as_ld + g * 4 + ks_i] : 1.0f;
            } else if (tid < 64) {
                const int tok = sm.sTok[tid];
                sm.sAS[0][tid] = (tok >= 0 && AS) ? AS[(int64_t)tok * as_ld + k0 / a_grp] : 1.0f;
            }
            for (int idx = tid; idx < 4 * 128; idx += 256) {
                const int ks_i = idx >> 7;
                const int r    = idx & 127;
                const int col  = n0 + r;
                uint8_t sf = 0x7Fu;
                if (col < N) {
                    const int pp = col / fy;
                    const int jj = col - pp * fy;
                    if (jj < fc && WS) {
                        const int wr_idx = pp * fc + jj;
                        sf = WS[(int64_t)ix * wses + (int64_t)wr_idx * wsrs + g * 4 + ks_i];
                    }
                }
                sm.sBS[ks_i][r] = sf;
            }
            __syncthreads();

#pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                const int k_byte = ks * 32;
                uint32_t a0[2], a1[2], a2[2], a3[2];
#pragma unroll
                for (int mt = 0; mt < 2; ++mt) {
                    const int ar = wy * 32 + mt * 16 + (lane & 15);
                    const int ac = k_byte + ((lane >> 4) << 4);
                    ada_ldsm4(a0[mt], a1[mt], a2[mt], a3[mt], ada_smem_addr(sm.sA + ada_sw128(ar, ac)));
                }
                const int as_k = A_G32 ? ks : 0;
                const float sa0_0 = sm.sAS[as_k][wy * 32 + 0  + gid];
                const float sa1_0 = sm.sAS[as_k][wy * 32 + 8  + gid];
                const float sa0_1 = sm.sAS[as_k][wy * 32 + 16 + gid];
                const float sa1_1 = sm.sAS[as_k][wy * 32 + 24 + gid];
#pragma unroll
                for (int nt = 0; nt < 4; ++nt) {
                    const int br = wx * 32 + nt * 8 + (lane & 7);
                    const int bc = k_byte + (((lane >> 3) & 1) << 4);
                    uint32_t b0, b1;
                    ada_ldsm2(b0, b1, ada_smem_addr(sm.sB + ada_sw128(br, bc)));
                    const int nc0 = wx * 32 + nt * 8 + 2 * tid_g;
                    const float sb0 = ue8m0_to_f32(sm.sBS[ks][nc0]);
                    const float sb1 = ue8m0_to_f32(sm.sBS[ks][nc0 + 1]);
                    float c0 = 0.0f, c1 = 0.0f, c2 = 0.0f, c3 = 0.0f;
                    ada_mma_e4m3(c0, c1, c2, c3, a0[0], a1[0], a2[0], a3[0], b0, b1);
                    acc[0][nt][0] = fmaf(c0 * sa0_0, sb0, acc[0][nt][0]);
                    acc[0][nt][1] = fmaf(c1 * sa0_0, sb1, acc[0][nt][1]);
                    acc[0][nt][2] = fmaf(c2 * sa1_0, sb0, acc[0][nt][2]);
                    acc[0][nt][3] = fmaf(c3 * sa1_0, sb1, acc[0][nt][3]);
                    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
                    ada_mma_e4m3(d0, d1, d2, d3, a0[1], a1[1], a2[1], a3[1], b0, b1);
                    acc[1][nt][0] = fmaf(d0 * sa0_1, sb0, acc[1][nt][0]);
                    acc[1][nt][1] = fmaf(d1 * sa0_1, sb1, acc[1][nt][1]);
                    acc[1][nt][2] = fmaf(d2 * sa1_1, sb0, acc[1][nt][2]);
                    acc[1][nt][3] = fmaf(d3 * sa1_1, sb1, acc[1][nt][3]);
                }
            }
            __syncthreads();
        }

#pragma unroll
        for (int mt = 0; mt < 2; ++mt) {
            const int mr0 = wy * 32 + mt * 16 + gid;
            const int mr1 = mr0 + 8;
            const bool v0 = (mr0 < m_lim) && (sm.sTok[mr0] >= 0);
            const bool v1 = (mr1 < m_lim) && (sm.sTok[mr1] >= 0);
#pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                const int nc0 = n0 + wx * 32 + nt * 8 + 2 * tid_g;
                const int nc1 = nc0 + 1;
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
        __syncthreads();
    }
#endif
}

}  // namespace

int cu_ada_launch_gemm_mxfp8a8(
    cudaStream_t cs,
    const uint8_t* A, const void* AS, uint32_t as_dt, int a_grp,
    const uint8_t* B, const uint8_t* BS, uint16_t* Y,
    int M, int N, int K, int a_ld, int b_ld, int y_ld, int as_ld, int bs_ld) {
    if ((K & 31) != 0 || (AS && (a_grp < 32 || (a_grp & 31) != 0))) return 0;
    const bool as_e8m0 = (AS != nullptr) && (as_dt == RAD_E8M0 || as_dt == RAD_U8);
    if (AS && !as_e8m0 && as_dt != RAD_F32) return 0;
    const bool aln16 = ((((uintptr_t)A | (uintptr_t)B) & 15u) == 0u) && (((a_ld | b_ld) & 15) == 0);
    if (!aln16) return 0;

    const bool tc_ok = (K & 127) == 0 && (a_grp == 32 || (a_grp >= 128 && (a_grp & 127) == 0));
    if (M <= 8 || (!tc_ok && M <= 16)) {
        const dim3 grid((unsigned)((N + 3) / 4));
#define ADA_MX8_DEC(MT, E8)                                                                         \
    launch_pdl(ada_gemm_mxfp8_decode_wpr_kernel<MT, E8>, grid, dim3(128), 0, cs,                    \
               A, AS, a_grp, B, BS, Y, M, N, K, a_ld, b_ld, y_ld, as_ld, bs_ld)
        if (as_e8m0) {
            if (M == 1)      ADA_MX8_DEC(1, true);
            else if (M <= 4) ADA_MX8_DEC(4, true);
            else if (M <= 8) ADA_MX8_DEC(8, true);
            else             ADA_MX8_DEC(16, true);
        } else {
            if (M == 1)      ADA_MX8_DEC(1, false);
            else if (M <= 4) ADA_MX8_DEC(4, false);
            else if (M <= 8) ADA_MX8_DEC(8, false);
            else             ADA_MX8_DEC(16, false);
        }
#undef ADA_MX8_DEC
        return 1;
    }

    if (tc_ok) {
        const bool g32 = (a_grp == 32);
        auto* kern = g32
            ? (as_e8m0 ? ada_gemm_mxfp8a8_tc128_kernel<true, true>  : ada_gemm_mxfp8a8_tc128_kernel<true, false>)
            : (as_e8m0 ? ada_gemm_mxfp8a8_tc128_kernel<false, true> : ada_gemm_mxfp8a8_tc128_kernel<false, false>);
        const size_t smem_sz = sizeof(AdaMxfp8Smem);
        static std::atomic<int> smem_ok[64][4]{};
        const int dev = device_index();
        const int idx = (g32 ? 2 : 0) | (as_e8m0 ? 1 : 0);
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
            A, AS, a_grp, B, BS, Y, M, N, K, a_ld, b_ld, y_ld, as_ld, bs_ld);
        return 1;
    }
    return 0;
}

int cu_ada_launch_gemm_mxfp4a8(
    cudaStream_t cs,
    const void* A, uint32_t a_dt, const float* AS, int a_grp,
    const uint8_t* B, const uint8_t* BS, uint16_t* Y,
    int M, int N, int K, int a_ld, int b_row_bytes, int y_ld, int as_ld, int bs_ld) {
    if (AS && (a_grp < 32 || (a_grp & 31) != 0)) return 0;
    const bool b_aln16 = (((uintptr_t)B & 15u) == 0u) && ((b_row_bytes & 15) == 0);
    const bool a_aln16 = (a_dt == RAD_F8E4M3)
        ? ((((uintptr_t)A & 15u) == 0u) && ((a_ld & 15) == 0))
        : ((((uintptr_t)A & 15u) == 0u) && ((a_ld & 7) == 0));

    if (M <= 16 && b_aln16 && a_aln16) {
        const dim3 grid((unsigned)((N + 3) / 4));
#define ADA_MX_DEC(MT, FP8)                                                                         \
    launch_pdl(ada_gemm_mxfp4_decode_kernel<MT, FP8>, grid, dim3(128), 0, cs,                       \
               A, AS, a_grp, B, BS, Y, M, N, K, a_ld, b_row_bytes, y_ld, as_ld, bs_ld)
        if (a_dt == RAD_F8E4M3) {
            if (M == 1)      ADA_MX_DEC(1, true);
            else if (M <= 4) ADA_MX_DEC(4, true);
            else if (M <= 8) ADA_MX_DEC(8, true);
            else             ADA_MX_DEC(16, true);
        } else {
            if (M == 1)      ADA_MX_DEC(1, false);
            else if (M <= 4) ADA_MX_DEC(4, false);
            else if (M <= 8) ADA_MX_DEC(8, false);
            else             ADA_MX_DEC(16, false);
        }
#undef ADA_MX_DEC
        return 1;
    }

    if (M > 16 && a_dt == RAD_F8E4M3 && b_aln16 && a_aln16 && (K & 127) == 0 &&
        (a_grp == 32 || (a_grp >= 128 && (a_grp & 127) == 0))) {
        const bool g32 = (a_grp == 32);
        auto* kern = g32 ? ada_gemm_mxfp4a8_tc_kernel<true> : ada_gemm_mxfp4a8_tc_kernel<false>;
        const unsigned num_m = (unsigned)((M + 127) / 128);
        const unsigned num_n = (unsigned)((N + 63) / 64);
        kern<<<dim3(num_m * num_n), 256, sizeof(AdaMxfp4Smem), cs>>>(
            (const uint8_t*)A, AS, a_grp, B, BS, Y, M, N, K, a_ld, b_row_bytes, y_ld, as_ld, bs_ld);
        return 1;
    }
    return 0;
}

int cu_ada_launch_moe_gemm_fp8a8(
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
    const dim3 grid((unsigned)((N + 127) / 128), (unsigned)n_expert);
    ada_moe_fp8a8_tc_kernel<<<grid, 256, 0, cs>>>(
        A, AS, a_grp, W0, WS0, ws0_dt, ws0_rblk, W1, WS1, ws1_dt, ws1_rblk,
        sorted_tok, expert_off, Y, T, AR, N, N0, N1, K0, K1, parts, n_expert, top_k, sorted_a,
        a_ld, as_ld, w0_es, w0_rs, ws0_es, ws0_rs, w1_es, w1_rs, ws1_es, ws1_rs, y_ld);
    ada_moe_zero_tail_kernel<<<(unsigned)(((int64_t)T * N + 255) / 256), 256, 0, cs>>>(
        expert_off, Y, T, N, n_expert, y_ld);
    return 1;
}

int cu_ada_launch_moe_gemm_mxfp8a8(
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
    const dim3 grid((unsigned)((N + 127) / 128), (unsigned)n_expert);
    auto* kern = (a_grp == 32) ? ada_moe_mxfp8a8_tc_kernel<true> : ada_moe_mxfp8a8_tc_kernel<false>;
    kern<<<grid, 256, 0, cs>>>(
        A, AS, a_grp, W0, WS0, W1, WS1, sorted_tok, expert_off, Y,
        T, AR, N, N0, N1, K0, K1, parts, n_expert, top_k, sorted_a,
        a_ld, as_ld, w0_es, w0_rs, ws0_es, ws0_rs, w1_es, w1_rs, ws1_es, ws1_rs, y_ld);
    ada_moe_zero_tail_kernel<<<(unsigned)(((int64_t)T * N + 255) / 256), 256, 0, cs>>>(
        expert_off, Y, T, N, n_expert, y_ld);
    return 1;
}

int cu_ada_launch_moe_gemm_mxfp4a8(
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
    auto* kern = (a_grp == 32) ? ada_moe_mxfp4a8_tc_kernel<true> : ada_moe_mxfp4a8_tc_kernel<false>;
    kern<<<grid, 256, 0, cs>>>(
        (const uint8_t*)A, AS, a_grp, W0, WS0, W1, WS1, sorted_tok, expert_off, Y,
        T, AR, N, N0, N1, K0, K1, parts, n_expert, top_k, sorted_a,
        a_ld, as_ld, w0_es, w0_rs, ws0_es, ws0_rs, w1_es, w1_rs, ws1_es, ws1_rs, y_ld);
    ada_moe_zero_tail_kernel<<<(unsigned)(((int64_t)T * N + 255) / 256), 256, 0, cs>>>(
        expert_off, Y, T, N, n_expert, y_ld);
    return 1;
}
