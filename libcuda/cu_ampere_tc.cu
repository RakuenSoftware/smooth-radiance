// SPDX-License-Identifier: Apache-2.0
/* cu_ampere_tc.cu -- Ampere sm_80/sm_86 FP8 & MXFP4 FP16-Tensor-Core GEMM & MoE kernels.
 *
 * Adapted from dunkman/Basalt-Ampere (MIT/Apache-2.0):
 *   - Bitwise exact E4M3 -> FP16 (fp4_cvt.cuh) and E2M1 -> FP16 LUT for sm_80/sm_86
 *   - mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 + ldmatrix.sync.aligned.m8n8.x4/x2
 *   - 64x64 tiles using 16-24 KiB static SMEM -> high occupancy on RTX 3080/3090 (sm_86) & A100 (sm_80)
 *   - Vectorized 16B streaming decode GEMVs for FP8 & MXFP4 (M <= 16)
 */
#include "cu_ampere_tc.h"
#include "cu_common.h"
#include "cu_pdl.h"
#include "rad_abi.h"

#include <cuda_runtime.h>
#include <stdint.h>

namespace {

using namespace cu;

__device__ __forceinline__ uint32_t amp_smem_addr(const void* p) {
    return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}

__device__ __forceinline__ void amp_ldsm4(uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3,
                                          uint32_t addr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
#else
    r0 = r1 = r2 = r3 = 0u; (void)addr;
#endif
}

__device__ __forceinline__ void amp_ldsm2(uint32_t& r0, uint32_t& r1, uint32_t addr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n"
                 : "=r"(r0), "=r"(r1) : "r"(addr));
#else
    r0 = r1 = 0u; (void)addr;
#endif
}

__device__ __forceinline__ void amp_mma_f16(
    float& c0, float& c1, float& c2, float& c3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(c0), "+f"(c1), "+f"(c2), "+f"(c3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#else
    (void)c0; (void)c1; (void)c2; (void)c3; (void)a0; (void)a1; (void)a2; (void)a3; (void)b0; (void)b1;
#endif
}

__device__ __forceinline__ uint32_t amp_pack_bf16x2(float a, float b) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    uint32_t r;
    asm("cvt.rn.bf16x2.f32 %0, %2, %1;" : "=r"(r) : "f"(a), "f"(b));
    return r;
#else
    return (uint32_t)f32_to_bf16(a) | ((uint32_t)f32_to_bf16(b) << 16);
#endif
}

/* Exact bitwise E4M3 -> FP16 (from Basalt-Ampere fp4_cvt.cuh). Zero LUT/SMEM needed. */
__device__ __forceinline__ uint32_t amp_e4m3_to_f16_bits(uint32_t b) {
    const uint32_t s = (b & 0x80u) << 8;
    const uint32_t e = (b >> 3) & 0xFu;
    const uint32_t m = b & 0x7u;
    if (e == 0xFu && m == 0x7u) return s | 0x7E00u;
    if (e > 0u) return s | ((e + 8u) << 10) | (m << 7);
    if (m == 0u) return s;
    const uint32_t shift = (m >= 4u) ? 1u : (m >= 2u) ? 2u : 3u;
    return s | ((9u - shift) << 10) | (((m << shift) & 0x7u) << 7);
}

__device__ __forceinline__ void amp_e4m3x4_to_f16x2(uint32_t w, uint32_t& lo, uint32_t& hi) {
    lo = amp_e4m3_to_f16_bits(w & 0xFFu) | (amp_e4m3_to_f16_bits((w >> 8) & 0xFFu) << 16);
    hi = amp_e4m3_to_f16_bits((w >> 16) & 0xFFu) | (amp_e4m3_to_f16_bits((w >> 24) & 0xFFu) << 16);
}

/* Exact E2M1 -> FP16 pair (from Basalt-Ampere fp4_cvt.cuh). */
__device__ __forceinline__ uint32_t amp_e2m1x2_to_f16x2(uint32_t byte) {
    static constexpr uint16_t kE2M1[16] = {
        0x0000, 0x3800, 0x3C00, 0x3E00, 0x4000, 0x4200, 0x4400, 0x4600,
        0x8000, 0xB800, 0xBC00, 0xBE00, 0xC000, 0xC200, 0xC400, 0xC600,
    };
    return (uint32_t)kE2M1[byte & 0xFu] | ((uint32_t)kE2M1[(byte >> 4) & 0xFu] << 16);
}

__device__ __forceinline__ float amp_ld_scale_dt(const void* p, int64_t idx, uint32_t dt) {
    if (dt == RAD_F32)  return reinterpret_cast<const float*>(p)[idx];
    if (dt == RAD_BF16) return bf16_to_f32(reinterpret_cast<const uint16_t*>(p)[idx]);
    if (dt == RAD_F16)  return f16_to_f32(reinterpret_cast<const uint16_t*>(p)[idx]);
    return 1.0f;
}

/* XOR-swizzled 128-byte (64 FP16 elements) row indexing for bank-conflict-free ldmatrix. */
__device__ __forceinline__ int amp_sw64h(int row, int col_h) {
    return row * 64 + (col_h ^ ((row & 7) << 3));
}

/* XOR-swizzled 64-byte (32 FP16 elements) row indexing for K=32 MXFP4 tiles. */
__device__ __forceinline__ int amp_sw32h(int row, int col_h) {
    return row * 32 + (col_h ^ ((row & 3) << 3));
}

/* ================================================================== 1. Ampere FP8A8 Prefill TC (64x64)
 * 4 warps = 128 threads (2x2 warps -> 32x32 per warp: 2x m16 by 4x n8).
 * Processes BK=64 per inner pass (2 passes = 1 G=128 scale group).
 * Static SMEM = 2 * 64 * 64 * 2 B = 16,384 B (16 KiB -> high occupancy on sm_80/sm_86!). */
__global__ __launch_bounds__(128, 4) void amp_gemm_fp8a8_tc64_kernel(
    const uint8_t* __restrict__ A, const float* __restrict__ AS,
    const uint8_t* __restrict__ B, const void* __restrict__ BS,
    uint32_t bs_dt, int bs_rblk, uint16_t* __restrict__ Y,
    int M, int N, int K, int a_ld, int b_ld, int y_ld, int as_ld, int bs_ld) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    __shared__ __align__(16) uint16_t sA[64 * 64];  /* 8,192 B (XOR sw64h) */
    __shared__ __align__(16) uint16_t sB[64 * 64];  /* 8,192 B (XOR sw64h) */
    __shared__ float sAS[64];
    __shared__ float sBS[64];

    const int tid   = (int)threadIdx.x;
    const int warp  = tid >> 5;
    const int lane  = tid & 31;
    const int gid   = lane >> 2;
    const int tid_g = lane & 3;
    const int wy    = warp >> 1;  /* 0..1 -> 32 M-rows */
    const int wx    = warp & 1;   /* 0..1 -> 32 N-cols */

    const int m0 = (int)blockIdx.y * 64;
    const int n0 = (int)blockIdx.x * 64;
    const int m_lim = (M - m0 < 64) ? (M - m0) : 64;
    const int ngrp = K >> 7;

    float acc[2][4][4];
#pragma unroll
    for (int mt = 0; mt < 2; ++mt)
#pragma unroll
        for (int nt = 0; nt < 4; ++nt)
#pragma unroll
            for (int c = 0; c < 4; ++c) acc[mt][nt][c] = 0.0f;

    /* 128 threads = 16 rows x 8 groups of 8 bytes (64 bytes = 64 FP8 -> 64 FP16). */
    const int r_sub = tid >> 3;        /* 0..15 */
    const int c_8   = (tid & 7) << 3;  /* 0,8..56 */

    for (int g = 0; g < ngrp; ++g) {
        if (tid < 64) {
            const int gm = m0 + tid;
            sAS[tid] = (gm < M && AS) ? AS[(size_t)gm * as_ld + g] : 1.0f;
        } else {
            const int r = tid - 64;
            const int gn = n0 + r;
            sBS[r] = (gn < N && BS) ? amp_ld_scale_dt(BS, (int64_t)(gn / bs_rblk) * bs_ld + g, bs_dt) : 1.0f;
        }

        float sub[2][4][4];
#pragma unroll
        for (int mt = 0; mt < 2; ++mt)
#pragma unroll
            for (int nt = 0; nt < 4; ++nt)
#pragma unroll
                for (int c = 0; c < 4; ++c) sub[mt][nt][c] = 0.0f;

#pragma unroll
        for (int half = 0; half < 2; ++half) {
            const int k0 = (g << 7) + (half << 6);
#pragma unroll
            for (int r0 = 0; r0 < 64; r0 += 16) {
                const int r = r0 + r_sub;
                const int gm = m0 + r;
                uint4 v = make_uint4(0u, 0u, 0u, 0u);
                if (gm < M) {
                    const uint2 u = *reinterpret_cast<const uint2*>(A + (size_t)gm * a_ld + k0 + c_8);
                    amp_e4m3x4_to_f16x2(u.x, v.x, v.y);
                    amp_e4m3x4_to_f16x2(u.y, v.z, v.w);
                }
                *reinterpret_cast<uint4*>(sA + amp_sw64h(r, c_8)) = v;
            }
#pragma unroll
            for (int r0 = 0; r0 < 64; r0 += 16) {
                const int r = r0 + r_sub;
                const int gn = n0 + r;
                uint4 v = make_uint4(0u, 0u, 0u, 0u);
                if (gn < N) {
                    const uint2 u = *reinterpret_cast<const uint2*>(B + (size_t)gn * b_ld + k0 + c_8);
                    amp_e4m3x4_to_f16x2(u.x, v.x, v.y);
                    amp_e4m3x4_to_f16x2(u.y, v.z, v.w);
                }
                *reinterpret_cast<uint4*>(sB + amp_sw64h(r, c_8)) = v;
            }
            __syncthreads();

#pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                const int kh = ks * 16;
                uint32_t a0[2], a1[2], a2[2], a3[2];
#pragma unroll
                for (int mt = 0; mt < 2; ++mt) {
                    const int ar = wy * 32 + mt * 16 + (lane & 15);
                    const int ac = kh + ((lane >> 4) << 3);
                    amp_ldsm4(a0[mt], a1[mt], a2[mt], a3[mt], amp_smem_addr(sA + amp_sw64h(ar, ac)));
                }
#pragma unroll
                for (int nt = 0; nt < 4; ++nt) {
                    const int br = wx * 32 + nt * 8 + (lane & 7);
                    const int bc = kh + (((lane >> 3) & 1) << 3);
                    uint32_t b0, b1;
                    amp_ldsm2(b0, b1, amp_smem_addr(sB + amp_sw64h(br, bc)));
#pragma unroll
                    for (int mt = 0; mt < 2; ++mt) {
                        amp_mma_f16(sub[mt][nt][0], sub[mt][nt][1], sub[mt][nt][2], sub[mt][nt][3],
                                    a0[mt], a1[mt], a2[mt], a3[mt], b0, b1);
                    }
                }
            }
            __syncthreads();
        }

#pragma unroll
        for (int mt = 0; mt < 2; ++mt) {
            const float sa0 = sAS[wy * 32 + mt * 16 + gid];
            const float sa1 = sAS[wy * 32 + mt * 16 + gid + 8];
#pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                const int nc0 = wx * 32 + nt * 8 + 2 * tid_g;
                const float sb0 = sBS[nc0];
                const float sb1 = sBS[nc0 + 1];
                acc[mt][nt][0] = fmaf(sub[mt][nt][0] * sa0, sb0, acc[mt][nt][0]);
                acc[mt][nt][1] = fmaf(sub[mt][nt][1] * sa0, sb1, acc[mt][nt][1]);
                acc[mt][nt][2] = fmaf(sub[mt][nt][2] * sa1, sb0, acc[mt][nt][2]);
                acc[mt][nt][3] = fmaf(sub[mt][nt][3] * sa1, sb1, acc[mt][nt][3]);
            }
        }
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
                        amp_pack_bf16x2(acc[mt][nt][0], acc[mt][nt][1]);
                if (mr1 < m_lim)
                    *reinterpret_cast<uint32_t*>(Y + (size_t)(m0 + mr1) * y_ld + nc0) =
                        amp_pack_bf16x2(acc[mt][nt][2], acc[mt][nt][3]);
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

/* ================================================================== 2. Ampere FP8A8 Vectorized Decode
 * 4 warps = 128 threads, 16 rows/CTA (8 lanes/row, 16B ld_cs_u4 loads -> 128 elems = 1 group/step). */
template <int MT>
__global__ __launch_bounds__(128) void amp_gemm_fp8_decode_kernel(
    const uint8_t* __restrict__ A, const float* __restrict__ AS,
    const uint8_t* __restrict__ B, const void* __restrict__ BS,
    uint32_t bs_dt, int bs_rblk, uint16_t* __restrict__ Y,
    int M, int N, int K, int a_ld, int b_ld, int y_ld, int as_ld, int bs_ld) {
    constexpr int kKL = 8;
    __shared__ float sA[MT][128];

    const int tid  = (int)threadIdx.x;
    const int lane = tid & 31;
    const int wave = tid >> 5;
    const int wr   = lane / kKL;
    const int kl   = lane & (kKL - 1);
    const int n    = (int)blockIdx.x * 16 + wave * 4 + wr;
    const bool live = n < N;
    const int bs_row = live ? (n / bs_rblk) : 0;
    const uint8_t* b_row = live ? (B + (size_t)n * b_ld) : B;

    float acc[MT];
#pragma unroll
    for (int m = 0; m < MT; ++m) acc[m] = 0.0f;

    const int ngrp = K >> 7;
    for (int g = 0; g < ngrp; ++g) {
        const float sb = (live && BS) ? amp_ld_scale_dt(BS, (int64_t)bs_row * bs_ld + g, bs_dt) : 1.0f;
        float bv[16];
        if (live) {
            const uint4 pk = ld_cs_u4(b_row + (size_t)g * 128 + kl * 16);
            const uint32_t w[4] = { pk.x, pk.y, pk.z, pk.w };
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                uint32_t lo, hi;
                amp_e4m3x4_to_f16x2(w[i], lo, hi);
                bv[4 * i + 0] = f16_to_f32((uint16_t)(lo & 0xFFFFu));
                bv[4 * i + 1] = f16_to_f32((uint16_t)(lo >> 16));
                bv[4 * i + 2] = f16_to_f32((uint16_t)(hi & 0xFFFFu));
                bv[4 * i + 3] = f16_to_f32((uint16_t)(hi >> 16));
            }
        }
        if constexpr (MT == 1) {
            float sub = 0.0f;
            if (live) {
                const uint4 apk = *reinterpret_cast<const uint4*>(A + (size_t)g * 128 + kl * 16);
                const uint32_t aw[4] = { apk.x, apk.y, apk.z, apk.w };
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    uint32_t lo, hi;
                    amp_e4m3x4_to_f16x2(aw[i], lo, hi);
                    sub = fmaf(f16_to_f32((uint16_t)(lo & 0xFFFFu)), bv[4 * i + 0], sub);
                    sub = fmaf(f16_to_f32((uint16_t)(lo >> 16)),     bv[4 * i + 1], sub);
                    sub = fmaf(f16_to_f32((uint16_t)(hi & 0xFFFFu)), bv[4 * i + 2], sub);
                    sub = fmaf(f16_to_f32((uint16_t)(hi >> 16)),     bv[4 * i + 3], sub);
                }
            }
            sub = xor_sum<kKL>(sub);
            if (live && kl == 0) {
                const float sa = AS ? AS[g] : 1.0f;
                acc[0] = fmaf(sub * sa, sb, acc[0]);
            }
        } else {
            for (int idx = tid; idx < MT * 32; idx += 128) {
                const int m = idx >> 5;
                const int c4 = idx & 31;
                const int rr = m < M ? m : (M - 1);
                const uint32_t aw = *reinterpret_cast<const uint32_t*>(A + (size_t)rr * a_ld + (size_t)g * 128 + c4 * 4);
                uint32_t lo, hi;
                amp_e4m3x4_to_f16x2(aw, lo, hi);
                sA[m][c4 * 4 + 0] = f16_to_f32((uint16_t)(lo & 0xFFFFu));
                sA[m][c4 * 4 + 1] = f16_to_f32((uint16_t)(lo >> 16));
                sA[m][c4 * 4 + 2] = f16_to_f32((uint16_t)(hi & 0xFFFFu));
                sA[m][c4 * 4 + 3] = f16_to_f32((uint16_t)(hi >> 16));
            }
            __syncthreads();
            float sub[MT];
#pragma unroll
            for (int m = 0; m < MT; ++m) sub[m] = 0.0f;
            if (live) {
                const int c0 = kl * 16;
#pragma unroll
                for (int m = 0; m < MT; ++m)
#pragma unroll
                    for (int i = 0; i < 16; ++i) sub[m] = fmaf(sA[m][c0 + i], bv[i], sub[m]);
            }
#pragma unroll
            for (int m = 0; m < MT; ++m) {
                const float s = xor_sum<kKL>(sub[m]);
                if (live && kl == 0 && m < M) {
                    const float sa = AS ? AS[(size_t)m * as_ld + g] : 1.0f;
                    acc[m] = fmaf(s * sa, sb, acc[m]);
                }
            }
            __syncthreads();
        }
    }

    if (live && kl == 0) {
#pragma unroll
        for (int m = 0; m < MT; ++m)
            if (m < M) Y[(size_t)m * y_ld + n] = f32_to_bf16(acc[m]);
    }
}

/* ================================================================== 3. Ampere MXFP4A8 Prefill TC (64x64)
 * Processes 1 MXFP4 block (K=32) per inner step: 2 x m16n8k16 FP16 MMAs, folds UE8M0 + AS!
 * Static SMEM = 2 * 64 * 32 * 2 B = 8,192 B (8 KiB -> max occupancy on sm_80/sm_86!). */
template <bool A_FP8>
__global__ __launch_bounds__(128, 4) void amp_gemm_mxfp4a8_tc64_kernel(
    const void* __restrict__ A, const float* __restrict__ AS, int a_grp,
    const uint8_t* __restrict__ B, const uint8_t* __restrict__ BS, uint16_t* __restrict__ Y,
    int M, int N, int K, int a_ld, int b_row_bytes, int y_ld, int as_ld, int bs_ld) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    __shared__ __align__(16) uint16_t sA[64 * 32];  /* 4,096 B (XOR sw32h) */
    __shared__ __align__(16) uint16_t sB[64 * 32];  /* 4,096 B (XOR sw32h) */
    __shared__ float sAS[64];
    __shared__ float sBS[64];

    const int tid   = (int)threadIdx.x;
    const int warp  = tid >> 5;
    const int lane  = tid & 31;
    const int gid   = lane >> 2;
    const int tid_g = lane & 3;
    const int wy    = warp >> 1;
    const int wx    = warp & 1;

    const int m0 = (int)blockIdx.y * 64;
    const int n0 = (int)blockIdx.x * 64;
    const int m_lim = (M - m0 < 64) ? (M - m0) : 64;
    const int nblk = K >> 5;

    float acc[2][4][4];
#pragma unroll
    for (int mt = 0; mt < 2; ++mt)
#pragma unroll
        for (int nt = 0; nt < 4; ++nt)
#pragma unroll
            for (int c = 0; c < 4; ++c) acc[mt][nt][c] = 0.0f;

    /* 128 threads = 32 rows x 4 groups of 8 elements (32 elements/row). */
    const int r_sub = tid >> 2;        /* 0..31 */
    const int c_8   = (tid & 3) << 3;  /* 0,8,16,24 */

    for (int g = 0; g < nblk; ++g) {
        const int k0 = g << 5;
        const int ag = k0 / a_grp;
        if (tid < 64) {
            const int gm = m0 + tid;
            sAS[tid] = (gm < M && AS) ? AS[(size_t)gm * as_ld + ag] : 1.0f;
        } else {
            const int r = tid - 64;
            const int gn = n0 + r;
            sBS[r] = (gn < N) ? ue8m0_to_f32(BS[(size_t)gn * bs_ld + g]) : 0.0f;
        }
#pragma unroll
        for (int r0 = 0; r0 < 64; r0 += 32) {
            const int r = r0 + r_sub;
            const int gm = m0 + r;
            uint4 v = make_uint4(0u, 0u, 0u, 0u);
            if (gm < M) {
                if constexpr (A_FP8) {
                    const uint2 u = *reinterpret_cast<const uint2*>(
                        reinterpret_cast<const uint8_t*>(A) + (size_t)gm * a_ld + k0 + c_8);
                    amp_e4m3x4_to_f16x2(u.x, v.x, v.y);
                    amp_e4m3x4_to_f16x2(u.y, v.z, v.w);
                } else {
                    const uint16_t* ap = reinterpret_cast<const uint16_t*>(A) + (size_t)gm * a_ld + k0 + c_8;
                    uint16_t tmp[8];
#pragma unroll
                    for (int i = 0; i < 8; ++i) tmp[i] = f32_to_f16(bf16_to_f32(ap[i]));
                    v = *reinterpret_cast<const uint4*>(tmp);
                }
            }
            *reinterpret_cast<uint4*>(sA + amp_sw32h(r, c_8)) = v;
        }
#pragma unroll
        for (int r0 = 0; r0 < 64; r0 += 32) {
            const int r = r0 + r_sub;
            const int gn = n0 + r;
            uint4 v = make_uint4(0u, 0u, 0u, 0u);
            if (gn < N) {
                const uint32_t w = *reinterpret_cast<const uint32_t*>(
                    B + (size_t)gn * b_row_bytes + (size_t)g * 16 + (c_8 >> 1));
                v.x = amp_e2m1x2_to_f16x2((w >>  0) & 0xFFu);
                v.y = amp_e2m1x2_to_f16x2((w >>  8) & 0xFFu);
                v.z = amp_e2m1x2_to_f16x2((w >> 16) & 0xFFu);
                v.w = amp_e2m1x2_to_f16x2((w >> 24) & 0xFFu);
            }
            *reinterpret_cast<uint4*>(sB + amp_sw32h(r, c_8)) = v;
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
        for (int ks = 0; ks < 2; ++ks) {
            const int kh = ks * 16;
            uint32_t a0[2], a1[2], a2[2], a3[2];
#pragma unroll
            for (int mt = 0; mt < 2; ++mt) {
                const int ar = wy * 32 + mt * 16 + (lane & 15);
                const int ac = kh + ((lane >> 4) << 3);
                amp_ldsm4(a0[mt], a1[mt], a2[mt], a3[mt], amp_smem_addr(sA + amp_sw32h(ar, ac)));
            }
#pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                const int br = wx * 32 + nt * 8 + (lane & 7);
                const int bc = kh + (((lane >> 3) & 1) << 3);
                uint32_t b0, b1;
                amp_ldsm2(b0, b1, amp_smem_addr(sB + amp_sw32h(br, bc)));
#pragma unroll
                for (int mt = 0; mt < 2; ++mt) {
                    amp_mma_f16(sub[mt][nt][0], sub[mt][nt][1], sub[mt][nt][2], sub[mt][nt][3],
                                a0[mt], a1[mt], a2[mt], a3[mt], b0, b1);
                }
            }
        }

#pragma unroll
        for (int mt = 0; mt < 2; ++mt) {
            const float sa0 = sAS[wy * 32 + mt * 16 + gid];
            const float sa1 = sAS[wy * 32 + mt * 16 + gid + 8];
#pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                const int nc0 = wx * 32 + nt * 8 + 2 * tid_g;
                const float sb0 = sBS[nc0];
                const float sb1 = sBS[nc0 + 1];
                acc[mt][nt][0] = fmaf(sub[mt][nt][0] * sa0, sb0, acc[mt][nt][0]);
                acc[mt][nt][1] = fmaf(sub[mt][nt][1] * sa0, sb1, acc[mt][nt][1]);
                acc[mt][nt][2] = fmaf(sub[mt][nt][2] * sa1, sb0, acc[mt][nt][2]);
                acc[mt][nt][3] = fmaf(sub[mt][nt][3] * sa1, sb1, acc[mt][nt][3]);
            }
        }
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
                        amp_pack_bf16x2(acc[mt][nt][0], acc[mt][nt][1]);
                if (mr1 < m_lim)
                    *reinterpret_cast<uint32_t*>(Y + (size_t)(m0 + mr1) * y_ld + nc0) =
                        amp_pack_bf16x2(acc[mt][nt][2], acc[mt][nt][3]);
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

/* ================================================================== 4. Ampere MXFP4A8 Decode GEMV */
template <int MT, bool A_FP8>
__global__ __launch_bounds__(128) void amp_gemm_mxfp4_decode_kernel(
    const void* __restrict__ A, const float* __restrict__ AS, int a_grp,
    const uint8_t* __restrict__ B, const uint8_t* __restrict__ BS, uint16_t* __restrict__ Y,
    int M, int N, int K, int a_ld, int b_row_bytes, int y_ld, int as_ld, int bs_ld) {
    const int tid  = (int)threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int n    = (int)blockIdx.x * 4 + warp;
    if (n >= N) return;
    const int ngrp = K >> 5;

    float acc[MT];
#pragma unroll
    for (int m = 0; m < MT; ++m) acc[m] = 0.0f;

    const uint8_t* brow = B + (size_t)n * b_row_bytes;
    const uint8_t* srow = BS + (size_t)n * bs_ld;

    for (int g = lane; g < ngrp; g += 32) {
        const uint4 w4 = ld_cs_u4(brow + (size_t)g * 16u);
        const float sb = ue8m0_to_f32(srow[g]);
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
                        uint32_t lo, hi;
                        amp_e4m3x4_to_f16x2(aw[i], lo, hi);
                        dot = fmaf(f16_to_f32((uint16_t)(lo & 0xFFFFu)), bv[4 * i + 0], dot);
                        dot = fmaf(f16_to_f32((uint16_t)(lo >> 16)),     bv[4 * i + 1], dot);
                        dot = fmaf(f16_to_f32((uint16_t)(hi & 0xFFFFu)), bv[4 * i + 2], dot);
                        dot = fmaf(f16_to_f32((uint16_t)(hi >> 16)),     bv[4 * i + 3], dot);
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
    if (lane == 0) {
#pragma unroll
        for (int m = 0; m < MT; ++m)
            if (m < M) Y[(size_t)m * y_ld + n] = f32_to_bf16(acc[m]);
    }
}

/* ================================================================== 5. Ampere MoE Prefill TC (64x64) */
__global__ __launch_bounds__(128, 4) void amp_moe_fp8a8_tc64_kernel(
    const uint8_t* __restrict__ A, const float* __restrict__ AS, int a_grp,
    const uint8_t* __restrict__ W0, const void* __restrict__ WS0, uint32_t ws0_dt, int ws0_rblk,
    const uint8_t* __restrict__ W1, const void* __restrict__ WS1, uint32_t ws1_dt, int ws1_rblk,
    const int32_t* __restrict__ sorted_tok, const int32_t* __restrict__ expert_off,
    uint16_t* __restrict__ Y, int T, int AR, int N, int N0, int N1, int K0, int K1,
    int parts, int n_expert, int top_k, int sorted_a,
    int64_t a_ld, int64_t as_ld, int64_t w0_es, int64_t w0_rs, int64_t ws0_es, int64_t ws0_rs,
    int64_t w1_es, int64_t w1_rs, int64_t ws1_es, int64_t ws1_rs, int64_t y_ld) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const int e = (int)blockIdx.y;
    const int row_start = expert_off[e];
    const int row_end   = expert_off[e + 1];
    if (row_start >= row_end) return;

    __shared__ __align__(16) uint16_t sA[64 * 64];
    __shared__ __align__(16) uint16_t sB[64 * 64];
    __shared__ float sAS[64];
    __shared__ float sBS[64];
    __shared__ int32_t sTok[64];

    const int tid   = (int)threadIdx.x;
    const int warp  = tid >> 5;
    const int lane  = tid & 31;
    const int gid   = lane >> 2;
    const int tid_g = lane & 3;
    const int wy    = warp >> 1;
    const int wx    = warp & 1;

    const int n0  = (int)blockIdx.x * 64;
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
    const int c_8   = (tid & 7) << 3;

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
            sTok[tid] = tok;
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
            if (tid < 64) {
                const int tok = sTok[tid];
                sAS[tid] = (tok >= 0 && AS) ? AS[(int64_t)tok * as_ld + (g * 128) / a_grp] : 1.0f;
            } else {
                const int r = tid - 64;
                const int col = n0 + r;
                float sb = 0.0f;
                if (col < N) {
                    const int pp = col / fy;
                    const int jj = col - pp * fy;
                    if (jj < fc) {
                        const int wr_idx = pp * fc + jj;
                        const int ws_row = wr_idx / wrb;
                        sb = WS ? amp_ld_scale_dt(WS, (int64_t)ix * wses + (int64_t)ws_row * wsrs + g, wdt) : 1.0f;
                    }
                }
                sBS[r] = sb;
            }

            float sub[2][4][4];
#pragma unroll
            for (int mt = 0; mt < 2; ++mt)
#pragma unroll
                for (int nt = 0; nt < 4; ++nt)
#pragma unroll
                    for (int c = 0; c < 4; ++c) sub[mt][nt][c] = 0.0f;

#pragma unroll
            for (int half = 0; half < 2; ++half) {
                const int k0 = (g << 7) + (half << 6);
#pragma unroll
                for (int r0 = 0; r0 < 64; r0 += 16) {
                    const int r = r0 + r_sub;
                    const int tok = sTok[r];
                    uint4 v = make_uint4(0u, 0u, 0u, 0u);
                    if (tok >= 0) {
                        const uint2 u = *reinterpret_cast<const uint2*>(A + (int64_t)tok * a_ld + k0 + c_8);
                        amp_e4m3x4_to_f16x2(u.x, v.x, v.y);
                        amp_e4m3x4_to_f16x2(u.y, v.z, v.w);
                    }
                    *reinterpret_cast<uint4*>(sA + amp_sw64h(r, c_8)) = v;
                }
#pragma unroll
                for (int r0 = 0; r0 < 64; r0 += 16) {
                    const int r = r0 + r_sub;
                    const int col = n0 + r;
                    int wr_idx = -1;
                    if (col < N) {
                        const int pp = col / fy;
                        const int jj = col - pp * fy;
                        if (jj < fc) wr_idx = pp * fc + jj;
                    }
                    uint4 v = make_uint4(0u, 0u, 0u, 0u);
                    if (wr_idx >= 0) {
                        const uint2 u = *reinterpret_cast<const uint2*>(
                            W + (int64_t)ix * wes + (int64_t)wr_idx * wrs + k0 + c_8);
                        amp_e4m3x4_to_f16x2(u.x, v.x, v.y);
                        amp_e4m3x4_to_f16x2(u.y, v.z, v.w);
                    }
                    *reinterpret_cast<uint4*>(sB + amp_sw64h(r, c_8)) = v;
                }
                __syncthreads();

#pragma unroll
                for (int ks = 0; ks < 4; ++ks) {
                    const int kh = ks * 16;
                    uint32_t a0[2], a1[2], a2[2], a3[2];
#pragma unroll
                    for (int mt = 0; mt < 2; ++mt) {
                        const int ar = wy * 32 + mt * 16 + (lane & 15);
                        const int ac = kh + ((lane >> 4) << 3);
                        amp_ldsm4(a0[mt], a1[mt], a2[mt], a3[mt], amp_smem_addr(sA + amp_sw64h(ar, ac)));
                    }
#pragma unroll
                    for (int nt = 0; nt < 4; ++nt) {
                        const int br = wx * 32 + nt * 8 + (lane & 7);
                        const int bc = kh + (((lane >> 3) & 1) << 3);
                        uint32_t b0, b1;
                        amp_ldsm2(b0, b1, amp_smem_addr(sB + amp_sw64h(br, bc)));
#pragma unroll
                        for (int mt = 0; mt < 2; ++mt)
                            amp_mma_f16(sub[mt][nt][0], sub[mt][nt][1], sub[mt][nt][2], sub[mt][nt][3],
                                        a0[mt], a1[mt], a2[mt], a3[mt], b0, b1);
                    }
                }
                __syncthreads();
            }

#pragma unroll
            for (int mt = 0; mt < 2; ++mt) {
                const float sa0 = sAS[wy * 32 + mt * 16 + gid];
                const float sa1 = sAS[wy * 32 + mt * 16 + gid + 8];
#pragma unroll
                for (int nt = 0; nt < 4; ++nt) {
                    const int nc0 = wx * 32 + nt * 8 + 2 * tid_g;
                    const float sb0 = sBS[nc0];
                    const float sb1 = sBS[nc0 + 1];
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
            const bool v0 = (mr0 < m_lim) && (sTok[mr0] >= 0);
            const bool v1 = (mr1 < m_lim) && (sTok[mr1] >= 0);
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

template <bool A_FP8>
__global__ __launch_bounds__(128, 4) void amp_moe_mxfp4a8_tc64_kernel(
    const void* __restrict__ A, const float* __restrict__ AS, int a_grp,
    const uint8_t* __restrict__ W0, const uint8_t* __restrict__ WS0,
    const uint8_t* __restrict__ W1, const uint8_t* __restrict__ WS1,
    const int32_t* __restrict__ sorted_tok, const int32_t* __restrict__ expert_off,
    uint16_t* __restrict__ Y, int T, int AR, int N, int N0, int N1, int K0, int K1,
    int parts, int n_expert, int top_k, int sorted_a,
    int64_t a_ld, int64_t as_ld, int64_t w0_es, int64_t w0_rs, int64_t ws0_es, int64_t ws0_rs,
    int64_t w1_es, int64_t w1_rs, int64_t ws1_es, int64_t ws1_rs, int64_t y_ld) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const int e = (int)blockIdx.y;
    const int row_start = expert_off[e];
    const int row_end   = expert_off[e + 1];
    if (row_start >= row_end) return;

    __shared__ __align__(16) uint16_t sA[64 * 32];
    __shared__ __align__(16) uint16_t sB[64 * 32];
    __shared__ float sAS[64];
    __shared__ float sBS[64];
    __shared__ int32_t sTok[64];

    const int tid   = (int)threadIdx.x;
    const int warp  = tid >> 5;
    const int lane  = tid & 31;
    const int gid   = lane >> 2;
    const int tid_g = lane & 3;
    const int wy    = warp >> 1;
    const int wx    = warp & 1;

    const int n0  = (int)blockIdx.x * 64;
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
    const int nblk = ke >> 5;
    const int r_sub = tid >> 2;
    const int c_8   = (tid & 3) << 3;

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
            sTok[tid] = tok;
        }
        __syncthreads();

        float acc[2][4][4];
#pragma unroll
        for (int mt = 0; mt < 2; ++mt)
#pragma unroll
            for (int nt = 0; nt < 4; ++nt)
#pragma unroll
                for (int c = 0; c < 4; ++c) acc[mt][nt][c] = 0.0f;

        for (int g = 0; g < nblk; ++g) {
            const int k0 = g << 5;
            const int ag = k0 / a_grp;
            if (tid < 64) {
                const int tok = sTok[tid];
                sAS[tid] = (tok >= 0 && AS) ? AS[(int64_t)tok * as_ld + ag] : 1.0f;
            } else {
                const int r = tid - 64;
                const int col = n0 + r;
                float sb = 0.0f;
                if (col < N) {
                    const int pp = col / fy;
                    const int jj = col - pp * fy;
                    if (jj < fc && WS) {
                        const int wr_idx = pp * fc + jj;
                        sb = ue8m0_to_f32(WS[(int64_t)ix * wses + (int64_t)wr_idx * wsrs + g]);
                    }
                }
                sBS[r] = sb;
            }
#pragma unroll
            for (int r0 = 0; r0 < 64; r0 += 32) {
                const int r = r0 + r_sub;
                const int tok = sTok[r];
                uint4 v = make_uint4(0u, 0u, 0u, 0u);
                if (tok >= 0) {
                    if constexpr (A_FP8) {
                        const uint2 u = *reinterpret_cast<const uint2*>(
                            reinterpret_cast<const uint8_t*>(A) + (int64_t)tok * a_ld + k0 + c_8);
                        amp_e4m3x4_to_f16x2(u.x, v.x, v.y);
                        amp_e4m3x4_to_f16x2(u.y, v.z, v.w);
                    } else {
                        const uint16_t* ap = reinterpret_cast<const uint16_t*>(A) + (int64_t)tok * a_ld + k0 + c_8;
                        uint16_t tmp[8];
#pragma unroll
                        for (int i = 0; i < 8; ++i) tmp[i] = f32_to_f16(bf16_to_f32(ap[i]));
                        v = *reinterpret_cast<const uint4*>(tmp);
                    }
                }
                *reinterpret_cast<uint4*>(sA + amp_sw32h(r, c_8)) = v;
            }
#pragma unroll
            for (int r0 = 0; r0 < 64; r0 += 32) {
                const int r = r0 + r_sub;
                const int col = n0 + r;
                int wr_idx = -1;
                if (col < N) {
                    const int pp = col / fy;
                    const int jj = col - pp * fy;
                    if (jj < fc) wr_idx = pp * fc + jj;
                }
                uint4 v = make_uint4(0u, 0u, 0u, 0u);
                if (wr_idx >= 0) {
                    const uint32_t w = *reinterpret_cast<const uint32_t*>(
                        W + (int64_t)ix * wes + (int64_t)wr_idx * wrs + (int64_t)g * 16 + (c_8 >> 1));
                    v.x = amp_e2m1x2_to_f16x2((w >>  0) & 0xFFu);
                    v.y = amp_e2m1x2_to_f16x2((w >>  8) & 0xFFu);
                    v.z = amp_e2m1x2_to_f16x2((w >> 16) & 0xFFu);
                    v.w = amp_e2m1x2_to_f16x2((w >> 24) & 0xFFu);
                }
                *reinterpret_cast<uint4*>(sB + amp_sw32h(r, c_8)) = v;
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
            for (int ks = 0; ks < 2; ++ks) {
                const int kh = ks * 16;
                uint32_t a0[2], a1[2], a2[2], a3[2];
#pragma unroll
                for (int mt = 0; mt < 2; ++mt) {
                    const int ar = wy * 32 + mt * 16 + (lane & 15);
                    const int ac = kh + ((lane >> 4) << 3);
                    amp_ldsm4(a0[mt], a1[mt], a2[mt], a3[mt], amp_smem_addr(sA + amp_sw32h(ar, ac)));
                }
#pragma unroll
                for (int nt = 0; nt < 4; ++nt) {
                    const int br = wx * 32 + nt * 8 + (lane & 7);
                    const int bc = kh + (((lane >> 3) & 1) << 3);
                    uint32_t b0, b1;
                    amp_ldsm2(b0, b1, amp_smem_addr(sB + amp_sw32h(br, bc)));
#pragma unroll
                    for (int mt = 0; mt < 2; ++mt)
                        amp_mma_f16(sub[mt][nt][0], sub[mt][nt][1], sub[mt][nt][2], sub[mt][nt][3],
                                    a0[mt], a1[mt], a2[mt], a3[mt], b0, b1);
                }
            }

#pragma unroll
            for (int mt = 0; mt < 2; ++mt) {
                const float sa0 = sAS[wy * 32 + mt * 16 + gid];
                const float sa1 = sAS[wy * 32 + mt * 16 + gid + 8];
#pragma unroll
                for (int nt = 0; nt < 4; ++nt) {
                    const int nc0 = wx * 32 + nt * 8 + 2 * tid_g;
                    const float sb0 = sBS[nc0];
                    const float sb1 = sBS[nc0 + 1];
                    acc[mt][nt][0] = fmaf(sub[mt][nt][0] * sa0, sb0, acc[mt][nt][0]);
                    acc[mt][nt][1] = fmaf(sub[mt][nt][1] * sa0, sb1, acc[mt][nt][1]);
                    acc[mt][nt][2] = fmaf(sub[mt][nt][2] * sa1, sb0, acc[mt][nt][2]);
                    acc[mt][nt][3] = fmaf(sub[mt][nt][3] * sa1, sb1, acc[mt][nt][3]);
                }
            }
            __syncthreads();
        }

#pragma unroll
        for (int mt = 0; mt < 2; ++mt) {
            const int mr0 = wy * 32 + mt * 16 + gid;
            const int mr1 = mr0 + 8;
            const bool v0 = (mr0 < m_lim) && (sTok[mr0] >= 0);
            const bool v1 = (mr1 < m_lim) && (sTok[mr1] >= 0);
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

/* ================================================================== 6. Ampere MXFP8A8 (64x64 FP16 TC) */
template <bool AS_E8M0>
__global__ __launch_bounds__(128, 4) void amp_gemm_mxfp8a8_tc64_kernel(
    const uint8_t* __restrict__ A, const void* __restrict__ AS, int a_grp,
    const uint8_t* __restrict__ B, const uint8_t* __restrict__ BS, uint16_t* __restrict__ Y,
    int M, int N, int K, int a_ld, int b_ld, int y_ld, int as_ld, int bs_ld) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    __shared__ __align__(16) uint16_t sA[64 * 64];
    __shared__ __align__(16) uint16_t sB[64 * 64];
    __shared__ float sAS[2][64];
    __shared__ float sBS[2][64];

    const int tid   = (int)threadIdx.x;
    const int warp  = tid >> 5;
    const int lane  = tid & 31;
    const int gid   = lane >> 2;
    const int tid_g = lane & 3;
    const int wy    = warp >> 1;
    const int wx    = warp & 1;

    const int m0 = (int)blockIdx.y * 64;
    const int n0 = (int)blockIdx.x * 64;
    const int r_sub = tid >> 3;
    const int c_8   = (tid & 7) << 3;
    const int ngrp  = K >> 5;

    float acc[2][4][4];
#pragma unroll
    for (int mt = 0; mt < 2; ++mt)
#pragma unroll
        for (int nt = 0; nt < 4; ++nt)
#pragma unroll
            for (int c = 0; c < 4; ++c) acc[mt][nt][c] = 0.0f;

    /* Process 64 K-elements = 2 MXFP8 groups per outer step (64x64 FP16 SMEM tile). */
    for (int g0 = 0; g0 < ngrp; g0 += 2) {
        const int k0 = g0 << 5;
#pragma unroll
        for (int r0 = 0; r0 < 64; r0 += 16) {
            const int r = r0 + r_sub;
            const int gm = m0 + r;
            uint4 v = make_uint4(0u, 0u, 0u, 0u);
            if (gm < M && k0 + c_8 < K) {
                const uint2 u = *reinterpret_cast<const uint2*>(A + (size_t)gm * a_ld + k0 + c_8);
                amp_e4m3x4_to_f16x2(u.x, v.x, v.y);
                amp_e4m3x4_to_f16x2(u.y, v.z, v.w);
            }
            *reinterpret_cast<uint4*>(sA + amp_sw64h(r, c_8)) = v;
        }
#pragma unroll
        for (int r0 = 0; r0 < 64; r0 += 16) {
            const int r = r0 + r_sub;
            const int gn = n0 + r;
            uint4 v = make_uint4(0u, 0u, 0u, 0u);
            if (gn < N && k0 + c_8 < K) {
                const uint2 u = *reinterpret_cast<const uint2*>(B + (size_t)gn * b_ld + k0 + c_8);
                amp_e4m3x4_to_f16x2(u.x, v.x, v.y);
                amp_e4m3x4_to_f16x2(u.y, v.z, v.w);
            }
            *reinterpret_cast<uint4*>(sB + amp_sw64h(r, c_8)) = v;
        }
        {
            const int sub_g = tid >> 6;  /* 0..1 */
            const int idx64 = tid & 63;
            const int g = g0 + sub_g;
            const int gm = m0 + idx64;
            const int gn = n0 + idx64;
            float sa_val = 1.0f;
            if (gm < M && g < ngrp && AS) {
                const size_t aidx = (size_t)gm * as_ld + (g * 32) / a_grp;
                sa_val = AS_E8M0 ? ue8m0_to_f32(reinterpret_cast<const uint8_t*>(AS)[aidx])
                                 : reinterpret_cast<const float*>(AS)[aidx];
            }
            sAS[sub_g][idx64] = sa_val;
            sBS[sub_g][idx64] = (gn < N && g < ngrp && BS) ? ue8m0_to_f32(BS[(size_t)gn * bs_ld + g]) : 1.0f;
        }
        __syncthreads();

#pragma unroll
        for (int sg = 0; sg < 2; ++sg) {
            if (g0 + sg >= ngrp) break;
            float sub[2][4][4];
#pragma unroll
            for (int mt = 0; mt < 2; ++mt)
#pragma unroll
                for (int nt = 0; nt < 4; ++nt)
#pragma unroll
                    for (int c = 0; c < 4; ++c) sub[mt][nt][c] = 0.0f;
#pragma unroll
            for (int ks = 0; ks < 2; ++ks) {
                const int kh = sg * 32 + ks * 16;
                uint32_t a0[2], a1[2], a2[2], a3[2];
#pragma unroll
                for (int mt = 0; mt < 2; ++mt) {
                    const int ar = wy * 32 + mt * 16 + (lane & 15);
                    const int ac = kh + ((lane >> 4) << 3);
                    amp_ldsm4(a0[mt], a1[mt], a2[mt], a3[mt], amp_smem_addr(sA + amp_sw64h(ar, ac)));
                }
#pragma unroll
                for (int nt = 0; nt < 4; ++nt) {
                    const int br = wx * 32 + nt * 8 + (lane & 7);
                    const int bc = kh + (((lane >> 3) & 1) << 3);
                    uint32_t b0, b1;
                    amp_ldsm2(b0, b1, amp_smem_addr(sB + amp_sw64h(br, bc)));
#pragma unroll
                    for (int mt = 0; mt < 2; ++mt)
                        amp_mma_f16(sub[mt][nt][0], sub[mt][nt][1], sub[mt][nt][2], sub[mt][nt][3],
                                    a0[mt], a1[mt], a2[mt], a3[mt], b0, b1);
                }
            }
#pragma unroll
            for (int mt = 0; mt < 2; ++mt) {
                const float sa0 = sAS[sg][wy * 32 + mt * 16 + gid];
                const float sa1 = sAS[sg][wy * 32 + mt * 16 + gid + 8];
#pragma unroll
                for (int nt = 0; nt < 4; ++nt) {
                    const int nc0 = wx * 32 + nt * 8 + 2 * tid_g;
                    const float sb0 = sBS[sg][nc0];
                    const float sb1 = sBS[sg][nc0 + 1];
                    acc[mt][nt][0] = fmaf(sub[mt][nt][0] * sa0, sb0, acc[mt][nt][0]);
                    acc[mt][nt][1] = fmaf(sub[mt][nt][1] * sa0, sb1, acc[mt][nt][1]);
                    acc[mt][nt][2] = fmaf(sub[mt][nt][2] * sa1, sb0, acc[mt][nt][2]);
                    acc[mt][nt][3] = fmaf(sub[mt][nt][3] * sa1, sb1, acc[mt][nt][3]);
                }
            }
        }
        __syncthreads();
    }

#pragma unroll
    for (int mt = 0; mt < 2; ++mt) {
        const int gm0 = m0 + wy * 32 + mt * 16 + gid;
        const int gm1 = gm0 + 8;
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            const int gn0 = n0 + wx * 32 + nt * 8 + 2 * tid_g;
            const int gn1 = gn0 + 1;
            if (gm0 < M) {
                if (gn0 < N) Y[(size_t)gm0 * y_ld + gn0] = f32_to_bf16(acc[mt][nt][0]);
                if (gn1 < N) Y[(size_t)gm0 * y_ld + gn1] = f32_to_bf16(acc[mt][nt][1]);
            }
            if (gm1 < M) {
                if (gn0 < N) Y[(size_t)gm1 * y_ld + gn0] = f32_to_bf16(acc[mt][nt][2]);
                if (gn1 < N) Y[(size_t)gm1 * y_ld + gn1] = f32_to_bf16(acc[mt][nt][3]);
            }
        }
    }
#endif
}

__global__ __launch_bounds__(128, 4) void amp_moe_mxfp8a8_tc64_kernel(
    const uint8_t* __restrict__ A, const float* __restrict__ AS, int a_grp,
    const uint8_t* __restrict__ W0, const uint8_t* __restrict__ WS0,
    const uint8_t* __restrict__ W1, const uint8_t* __restrict__ WS1,
    const int32_t* __restrict__ sorted_tok, const int32_t* __restrict__ expert_off,
    uint16_t* __restrict__ Y, int T, int AR, int N, int N0, int N1, int K0, int K1,
    int parts, int n_expert, int top_k, int sorted_a,
    int64_t a_ld, int64_t as_ld, int64_t w0_es, int64_t w0_rs, int64_t ws0_es, int64_t ws0_rs,
    int64_t w1_es, int64_t w1_rs, int64_t ws1_es, int64_t ws1_rs, int64_t y_ld) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const int e = (int)blockIdx.y;
    const int row_start = expert_off[e];
    const int row_end   = expert_off[e + 1];
    if (row_start >= row_end) return;

    __shared__ __align__(16) uint16_t sA[64 * 64];
    __shared__ __align__(16) uint16_t sB[64 * 64];
    __shared__ float sAS[2][64];
    __shared__ float sBS[2][64];
    __shared__ int32_t sTok[64];

    const int tid   = (int)threadIdx.x;
    const int warp  = tid >> 5;
    const int lane  = tid & 31;
    const int gid   = lane >> 2;
    const int tid_g = lane & 3;
    const int wy    = warp >> 1;
    const int wx    = warp & 1;

    const int n0  = (int)blockIdx.x * 64;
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
    const int ngrp  = ke >> 5;
    const int r_sub = tid >> 3;
    const int c_8   = (tid & 7) << 3;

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
            sTok[tid] = tok;
        }
        __syncthreads();

        float acc[2][4][4];
#pragma unroll
        for (int mt = 0; mt < 2; ++mt)
#pragma unroll
            for (int nt = 0; nt < 4; ++nt)
#pragma unroll
                for (int c = 0; c < 4; ++c) acc[mt][nt][c] = 0.0f;

        for (int g0 = 0; g0 < ngrp; g0 += 2) {
            const int k0 = g0 << 5;
#pragma unroll
            for (int r0 = 0; r0 < 64; r0 += 16) {
                const int r = r0 + r_sub;
                const int tok = sTok[r];
                uint4 v = make_uint4(0u, 0u, 0u, 0u);
                if (tok >= 0 && k0 + c_8 < ke) {
                    const uint2 u = *reinterpret_cast<const uint2*>(A + (int64_t)tok * a_ld + k0 + c_8);
                    amp_e4m3x4_to_f16x2(u.x, v.x, v.y);
                    amp_e4m3x4_to_f16x2(u.y, v.z, v.w);
                }
                *reinterpret_cast<uint4*>(sA + amp_sw64h(r, c_8)) = v;
            }
#pragma unroll
            for (int r0 = 0; r0 < 64; r0 += 16) {
                const int r = r0 + r_sub;
                const int col = n0 + r;
                int wr_idx = -1;
                if (col < N) {
                    const int pp = col / fy;
                    const int jj = col - pp * fy;
                    if (jj < fc) wr_idx = pp * fc + jj;
                }
                uint4 v = make_uint4(0u, 0u, 0u, 0u);
                if (wr_idx >= 0 && k0 + c_8 < ke) {
                    const uint2 u = *reinterpret_cast<const uint2*>(
                        W + (int64_t)ix * wes + (int64_t)wr_idx * wrs + k0 + c_8);
                    amp_e4m3x4_to_f16x2(u.x, v.x, v.y);
                    amp_e4m3x4_to_f16x2(u.y, v.z, v.w);
                }
                *reinterpret_cast<uint4*>(sB + amp_sw64h(r, c_8)) = v;
            }
            {
                const int sub_g = tid >> 6;
                const int idx64 = tid & 63;
                const int g = g0 + sub_g;
                const int tok = sTok[idx64];
                sAS[sub_g][idx64] = (tok >= 0 && g < ngrp && AS) ? AS[(int64_t)tok * as_ld + (g * 32) / a_grp] : 1.0f;
                const int col = n0 + idx64;
                float sb = 0.0f;
                if (col < N && g < ngrp) {
                    const int pp = col / fy;
                    const int jj = col - pp * fy;
                    if (jj < fc) {
                        const int wr_idx = pp * fc + jj;
                        sb = WS ? ue8m0_to_f32(WS[(int64_t)ix * wses + (int64_t)wr_idx * wsrs + g]) : 1.0f;
                    }
                }
                sBS[sub_g][idx64] = sb;
            }
            __syncthreads();

#pragma unroll
            for (int sg = 0; sg < 2; ++sg) {
                if (g0 + sg >= ngrp) break;
                float sub[2][4][4];
#pragma unroll
                for (int mt = 0; mt < 2; ++mt)
#pragma unroll
                    for (int nt = 0; nt < 4; ++nt)
#pragma unroll
                        for (int c = 0; c < 4; ++c) sub[mt][nt][c] = 0.0f;
#pragma unroll
                for (int ks = 0; ks < 2; ++ks) {
                    const int kh = sg * 32 + ks * 16;
                    uint32_t a0[2], a1[2], a2[2], a3[2];
#pragma unroll
                    for (int mt = 0; mt < 2; ++mt) {
                        const int ar = wy * 32 + mt * 16 + (lane & 15);
                        const int ac = kh + ((lane >> 4) << 3);
                        amp_ldsm4(a0[mt], a1[mt], a2[mt], a3[mt], amp_smem_addr(sA + amp_sw64h(ar, ac)));
                    }
#pragma unroll
                    for (int nt = 0; nt < 4; ++nt) {
                        const int br = wx * 32 + nt * 8 + (lane & 7);
                        const int bc = kh + (((lane >> 3) & 1) << 3);
                        uint32_t b0, b1;
                        amp_ldsm2(b0, b1, amp_smem_addr(sB + amp_sw64h(br, bc)));
#pragma unroll
                        for (int mt = 0; mt < 2; ++mt)
                            amp_mma_f16(sub[mt][nt][0], sub[mt][nt][1], sub[mt][nt][2], sub[mt][nt][3],
                                        a0[mt], a1[mt], a2[mt], a3[mt], b0, b1);
                    }
                }
#pragma unroll
                for (int mt = 0; mt < 2; ++mt) {
                    const float sa0 = sAS[sg][wy * 32 + mt * 16 + gid];
                    const float sa1 = sAS[sg][wy * 32 + mt * 16 + gid + 8];
#pragma unroll
                    for (int nt = 0; nt < 4; ++nt) {
                        const int nc0 = wx * 32 + nt * 8 + 2 * tid_g;
                        const float sb0 = sBS[sg][nc0];
                        const float sb1 = sBS[sg][nc0 + 1];
                        acc[mt][nt][0] = fmaf(sub[mt][nt][0] * sa0, sb0, acc[mt][nt][0]);
                        acc[mt][nt][1] = fmaf(sub[mt][nt][1] * sa0, sb1, acc[mt][nt][1]);
                        acc[mt][nt][2] = fmaf(sub[mt][nt][2] * sa1, sb0, acc[mt][nt][2]);
                        acc[mt][nt][3] = fmaf(sub[mt][nt][3] * sa1, sb1, acc[mt][nt][3]);
                    }
                }
            }
            __syncthreads();
        }

#pragma unroll
        for (int mt = 0; mt < 2; ++mt) {
            const int mr0 = wy * 32 + mt * 16 + gid;
            const int mr1 = mr0 + 8;
            const bool v0 = (mr0 < m_lim) && (sTok[mr0] >= 0);
            const bool v1 = (mr1 < m_lim) && (sTok[mr1] >= 0);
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

__global__ __launch_bounds__(256) void amp_moe_zero_tail_kernel(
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

int cu_amp_launch_gemm_fp8a8(
    cudaStream_t cs,
    const uint8_t* A, const float* AS, const uint8_t* B,
    const void* BS, uint32_t bs_dt, int bs_rblk, uint16_t* Y,
    int M, int N, int K, int G, int a_ld, int b_ld, int y_ld, int as_ld, int bs_ld) {
    const bool align16 = (((uintptr_t)A & 15u) == 0u) && (((uintptr_t)B & 15u) == 0u) &&
                         ((a_ld & 15) == 0) && ((b_ld & 15) == 0);
    if (!align16 || G != 128 || (K & 127) != 0) return 0;

    if (M <= 16) {
        const unsigned grid = (unsigned)((N + 15) / 16);
#define AMP_FP8_DEC(MT)                                                                             \
    amp_gemm_fp8_decode_kernel<MT><<<grid, 128, 0, cs>>>(                                           \
        A, AS, B, BS, bs_dt, bs_rblk, Y, M, N, K, a_ld, b_ld, y_ld, as_ld, bs_ld)
        if (M == 1)      AMP_FP8_DEC(1);
        else if (M <= 4) AMP_FP8_DEC(4);
        else if (M <= 8) AMP_FP8_DEC(8);
        else             AMP_FP8_DEC(16);
#undef AMP_FP8_DEC
        return 1;
    }

    const dim3 grid((unsigned)((N + 63) / 64), (unsigned)((M + 63) / 64));
    amp_gemm_fp8a8_tc64_kernel<<<grid, 128, 0, cs>>>(
        A, AS, B, BS, bs_dt, bs_rblk, Y, M, N, K, a_ld, b_ld, y_ld, as_ld, bs_ld);
    return 1;
}

int cu_amp_launch_gemm_mxfp8a8(
    cudaStream_t cs,
    const uint8_t* A, const void* AS, uint32_t as_dt, int a_grp,
    const uint8_t* B, const uint8_t* BS, uint16_t* Y,
    int M, int N, int K, int a_ld, int b_ld, int y_ld, int as_ld, int bs_ld) {
    if (M <= 16 || (K & 31) != 0 || (AS && (a_grp < 32 || (a_grp & 31) != 0))) return 0;
    const bool as_e8m0 = (AS != nullptr) && (as_dt == RAD_E8M0 || as_dt == RAD_U8);
    if (AS && !as_e8m0 && as_dt != RAD_F32) return 0;
    const bool align8 = ((((uintptr_t)A | (uintptr_t)B) & 7u) == 0u) && (((a_ld | b_ld) & 7) == 0);
    if (!align8) return 0;
    const dim3 grid((unsigned)((N + 63) / 64), (unsigned)((M + 63) / 64));
    if (as_e8m0)
        amp_gemm_mxfp8a8_tc64_kernel<true><<<grid, 128, 0, cs>>>(
            A, AS, a_grp, B, BS, Y, M, N, K, a_ld, b_ld, y_ld, as_ld, bs_ld);
    else
        amp_gemm_mxfp8a8_tc64_kernel<false><<<grid, 128, 0, cs>>>(
            A, AS, a_grp, B, BS, Y, M, N, K, a_ld, b_ld, y_ld, as_ld, bs_ld);
    return 1;
}

int cu_amp_launch_gemm_mxfp4a8(
    cudaStream_t cs,
    const void* A, uint32_t a_dt, const float* AS, int a_grp,
    const uint8_t* B, const uint8_t* BS, uint16_t* Y,
    int M, int N, int K, int a_ld, int b_row_bytes, int y_ld, int as_ld, int bs_ld) {
    if (AS && (a_grp < 32 || (a_grp & 31) != 0)) return 0;
    const bool b_aln16 = (((uintptr_t)B & 15u) == 0u) && ((b_row_bytes & 15) == 0);
    const bool a_aln16 = (a_dt == RAD_F8E4M3)
        ? ((((uintptr_t)A & 15u) == 0u) && ((a_ld & 15) == 0))
        : ((((uintptr_t)A & 15u) == 0u) && ((a_ld & 7) == 0));
    if (!b_aln16 || !a_aln16 || (K & 31) != 0) return 0;

    if (M <= 16) {
        const dim3 grid((unsigned)((N + 3) / 4));
#define AMP_MX_DEC(MT, FP8)                                                                         \
    amp_gemm_mxfp4_decode_kernel<MT, FP8><<<grid, 128, 0, cs>>>(                                    \
        A, AS, a_grp, B, BS, Y, M, N, K, a_ld, b_row_bytes, y_ld, as_ld, bs_ld)
        if (a_dt == RAD_F8E4M3) {
            if (M == 1)      AMP_MX_DEC(1, true);
            else if (M <= 4) AMP_MX_DEC(4, true);
            else if (M <= 8) AMP_MX_DEC(8, true);
            else             AMP_MX_DEC(16, true);
        } else {
            if (M == 1)      AMP_MX_DEC(1, false);
            else if (M <= 4) AMP_MX_DEC(4, false);
            else if (M <= 8) AMP_MX_DEC(8, false);
            else             AMP_MX_DEC(16, false);
        }
#undef AMP_MX_DEC
        return 1;
    }

    const dim3 grid((unsigned)((N + 63) / 64), (unsigned)((M + 63) / 64));
    if (a_dt == RAD_F8E4M3)
        amp_gemm_mxfp4a8_tc64_kernel<true><<<grid, 128, 0, cs>>>(
            A, AS, a_grp, B, BS, Y, M, N, K, a_ld, b_row_bytes, y_ld, as_ld, bs_ld);
    else
        amp_gemm_mxfp4a8_tc64_kernel<false><<<grid, 128, 0, cs>>>(
            A, AS, a_grp, B, BS, Y, M, N, K, a_ld, b_row_bytes, y_ld, as_ld, bs_ld);
    return 1;
}

int cu_amp_launch_moe_gemm_fp8a8(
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
    const dim3 grid((unsigned)((N + 63) / 64), (unsigned)n_expert);
    amp_moe_fp8a8_tc64_kernel<<<grid, 128, 0, cs>>>(
        A, AS, a_grp, W0, WS0, ws0_dt, ws0_rblk, W1, WS1, ws1_dt, ws1_rblk,
        sorted_tok, expert_off, Y, T, AR, N, N0, N1, K0, K1, parts, n_expert, top_k, sorted_a,
        a_ld, as_ld, w0_es, w0_rs, ws0_es, ws0_rs, w1_es, w1_rs, ws1_es, ws1_rs, y_ld);
    amp_moe_zero_tail_kernel<<<(unsigned)(((int64_t)T * N + 255) / 256), 256, 0, cs>>>(
        expert_off, Y, T, N, n_expert, y_ld);
    return 1;
}

int cu_amp_launch_moe_gemm_mxfp8a8(
    cudaStream_t cs,
    const uint8_t* A, const float* AS, int a_grp,
    const uint8_t* W0, const uint8_t* WS0,
    const uint8_t* W1, const uint8_t* WS1,
    const int32_t* sorted_tok, const int32_t* expert_off,
    uint16_t* Y, int T, int AR, int N, int N0, int N1, int K0, int K1,
    int parts, int n_expert, int top_k, int sorted_a,
    int64_t a_ld, int64_t as_ld, int64_t w0_es, int64_t w0_rs, int64_t ws0_es, int64_t ws0_rs,
    int64_t w1_es, int64_t w1_rs, int64_t ws1_es, int64_t ws1_rs, int64_t y_ld) {
    if (T <= n_expert * 4 || (K0 & 31) != 0 || (K1 & 31) != 0 ||
        (AS && (a_grp < 32 || (a_grp & 31) != 0)))
        return 0;
    if ((((uintptr_t)A | (uintptr_t)W0 | (uintptr_t)W1) & 7u) != 0u ||
        ((a_ld | w0_es | w0_rs | w1_es | w1_rs) & 7) != 0)
        return 0;
    const dim3 grid((unsigned)((N + 63) / 64), (unsigned)n_expert);
    amp_moe_mxfp8a8_tc64_kernel<<<grid, 128, 0, cs>>>(
        A, AS, a_grp, W0, WS0, W1, WS1, sorted_tok, expert_off, Y,
        T, AR, N, N0, N1, K0, K1, parts, n_expert, top_k, sorted_a,
        a_ld, as_ld, w0_es, w0_rs, ws0_es, ws0_rs, w1_es, w1_rs, ws1_es, ws1_rs, y_ld);
    amp_moe_zero_tail_kernel<<<(unsigned)(((int64_t)T * N + 255) / 256), 256, 0, cs>>>(
        expert_off, Y, T, N, n_expert, y_ld);
    return 1;
}

int cu_amp_launch_moe_gemm_mxfp4a8(
    cudaStream_t cs,
    const void* A, uint32_t a_dt, const float* AS, int a_grp,
    const uint8_t* W0, const uint8_t* WS0,
    const uint8_t* W1, const uint8_t* WS1,
    const int32_t* sorted_tok, const int32_t* expert_off,
    uint16_t* Y, int T, int AR, int N, int N0, int N1, int K0, int K1,
    int parts, int n_expert, int top_k, int sorted_a,
    int64_t a_ld, int64_t as_ld, int64_t w0_es, int64_t w0_rs, int64_t ws0_es, int64_t ws0_rs,
    int64_t w1_es, int64_t w1_rs, int64_t ws1_es, int64_t ws1_rs, int64_t y_ld) {
    if (T <= n_expert * 4 || (K0 & 31) != 0 || (K1 & 31) != 0 ||
        (AS && (a_grp < 32 || (a_grp & 31) != 0))) return 0;
    const bool a_aln = (a_dt == RAD_F8E4M3)
        ? ((((uintptr_t)A & 15u) == 0u) && ((a_ld & 15) == 0))
        : ((((uintptr_t)A & 15u) == 0u) && ((a_ld & 7) == 0));
    if (!a_aln || (((uintptr_t)W0 | (uintptr_t)W1) & 15u) != 0u ||
        ((w0_es | w0_rs | w1_es | w1_rs) & 15) != 0)
        return 0;
    const dim3 grid((unsigned)((N + 63) / 64), (unsigned)n_expert);
    if (a_dt == RAD_F8E4M3)
        amp_moe_mxfp4a8_tc64_kernel<true><<<grid, 128, 0, cs>>>(
            A, AS, a_grp, W0, WS0, W1, WS1, sorted_tok, expert_off, Y,
            T, AR, N, N0, N1, K0, K1, parts, n_expert, top_k, sorted_a,
            a_ld, as_ld, w0_es, w0_rs, ws0_es, ws0_rs, w1_es, w1_rs, ws1_es, ws1_rs, y_ld);
    else
        amp_moe_mxfp4a8_tc64_kernel<false><<<grid, 128, 0, cs>>>(
            A, AS, a_grp, W0, WS0, W1, WS1, sorted_tok, expert_off, Y,
            T, AR, N, N0, N1, K0, K1, parts, n_expert, top_k, sorted_a,
            a_ld, as_ld, w0_es, w0_rs, ws0_es, ws0_rs, w1_es, w1_rs, ws1_es, ws1_rs, y_ld);
    amp_moe_zero_tail_kernel<<<(unsigned)(((int64_t)T * N + 255) / 256), 256, 0, cs>>>(
        expert_off, Y, T, N, n_expert, y_ld);
    return 1;
}
