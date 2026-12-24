// SPDX-License-Identifier: Apache-2.0
/* cu_gemm_q.cu -- Quantized GEMM kernels for libcuda (sm_80+ and Blackwell sm_120+).
 *
 * Implements gemm_nt_q for:
 *   - i8a8h (group 256 IQ8R and group 128 retrieval FFN): __dp4a int8x4 dot products with
 *     exact per-group integer sub-sums and libref's fold order (sub * a_scale) * b_scale.
 *     Decode arm (M <= 16): warp-32 weight-row streaming (8 lanes/row, 16-byte loads).
 *     Prefill arm (M > 16): 64x64 shared-memory tiled __dp4a kernel.
 *   - fp8a8 (group 128 E4M3): E4M3 codes with per-group f32 activation scales and per-row
 *     or 2D-tiled weight scales.
 *   - mxfp4a8 (group 32 OCP MXFP4 E2M1 + UE8M0): packed 4-bit weights with UE8M0 block scales,
 *     supporting optional ParoQuant parts (pb1/pb2).
 */
#include "cu_ada_tc.h"
#include "cu_ampere_tc.h"
#include "cu_args.h"
#include "cu_blackwell_tc.h"
#include "cu_common.h"
#include "cu_pdl.h"
#include "cu_plugin.h"

#include <cuda_runtime.h>
#include <atomic>
#include <stdint.h>

namespace {

using namespace cu;

__device__ __forceinline__ float iq8r_fold(float acc, int32_t sub, float sa, float sb) {
    const float t = (float)sub * sa;
    return acc + t * sb;
}

template <int N>
__device__ __forceinline__ int32_t i32_xor_sum(int32_t v) {
    return xor_sum_i32<N>(v);
}

template <bool ALIGN16>
__device__ __forceinline__ void ld16_i8(const int8_t* __restrict__ p, uint32_t d[4]) {
    if constexpr (ALIGN16) {
        const uint4 v = *reinterpret_cast<const uint4*>(p);
        d[0] = v.x; d[1] = v.y; d[2] = v.z; d[3] = v.w;
    } else {
        const uint8_t* q = reinterpret_cast<const uint8_t*>(p);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            d[i] = (uint32_t)q[4 * i] | ((uint32_t)q[4 * i + 1] << 8) |
                   ((uint32_t)q[4 * i + 2] << 16) | ((uint32_t)q[4 * i + 3] << 24);
        }
    }
}

/* ================================================================== i8a8h decode arm (M <= 16)
 * KL = 8 lanes walk one weight row (16 codes per step -> 128 codes/step across 8 lanes).
 * GRP = 256 -> 2 steps/group; GRP = 128 -> 1 step/group.
 * 4 warps = 128 threads -> 16 output columns per block. */
template <int GRP, int MT, bool ALIGN16>
__global__ __launch_bounds__(128) void gemm_i8_decode_kernel(
    const int8_t* __restrict__ A, const float* __restrict__ AS, const int8_t* __restrict__ B,
    const uint16_t* __restrict__ BS, uint16_t* __restrict__ Y, int M, int N, int K,
    int a_ld, int b_ld, int y_ld, int as_ld, int bs_ld) {
    constexpr int kKL = 8;
    constexpr int kRowsWave = kWave / kKL;  /* 4 */
    constexpr int kWaves = 4;
    constexpr int kRowsBlk = kWaves * kRowsWave;  /* 16 */
    constexpr int kSteps = GRP / (kKL * 16);  /* 2 for 256, 1 for 128 */
    constexpr int kRowW = GRP / 4;
    constexpr int kUnits = GRP / 16;

    __shared__ __align__(16) uint32_t sA[MT][kRowW];

    const int tid  = (int)threadIdx.x;
    const int lane = tid & 31;
    const int wave = tid >> 5;
    const int wr   = lane / kKL;
    const int kl   = lane & (kKL - 1);

    const int n = (int)blockIdx.x * kRowsBlk + wave * kRowsWave + wr;
    const bool live = n < N;
    const int8_t* b_row = live ? (B + (size_t)n * b_ld) : B;

    /* Basalt PDL2: prefetch first 16B of weights BEFORE pdl_wait(). */
    uint32_t pre_bw[4] = { 0u, 0u, 0u, 0u };
    if constexpr (ALIGN16) {
        if (live && K > 0) {
            const uint4 v = ld_cs_u4(b_row + kl * 16);
            pre_bw[0] = v.x; pre_bw[1] = v.y; pre_bw[2] = v.z; pre_bw[3] = v.w;
        }
    }
    pdl_wait();

    float acc[MT];
#pragma unroll
    for (int m = 0; m < MT; ++m) acc[m] = 0.0f;

    const int ngrp = K / GRP;

    for (int g = 0; g < ngrp; ++g) {
        if constexpr (MT == 1) {
            int32_t v = 0;
            if (live) {
#pragma unroll
                for (int s = 0; s < kSteps; ++s) {
                    const int k = s * (kKL * 16) + kl * 16;
                    uint32_t bw[4], aw[4];
                    if (ALIGN16 && g == 0 && s == 0) {
                        bw[0] = pre_bw[0]; bw[1] = pre_bw[1]; bw[2] = pre_bw[2]; bw[3] = pre_bw[3];
                    } else if constexpr (ALIGN16) {
                        const uint4 bv = ld_cs_u4(b_row + (size_t)g * GRP + k);
                        bw[0] = bv.x; bw[1] = bv.y; bw[2] = bv.z; bw[3] = bv.w;
                    } else {
                        ld16_i8<false>(b_row + (size_t)g * GRP + k, bw);
                    }
                    ld16_i8<ALIGN16>(A + (size_t)g * GRP + k, aw);
                    v = dp4a((int)aw[0], (int)bw[0], v);
                    v = dp4a((int)aw[1], (int)bw[1], v);
                    v = dp4a((int)aw[2], (int)bw[2], v);
                    v = dp4a((int)aw[3], (int)bw[3], v);
                }
            }
            const int32_t sub = i32_xor_sum<kKL>(v);
            if (live && kl == 0) {
                const float sb = bf16_to_f32(BS[(size_t)n * bs_ld + g]);
                acc[0] = iq8r_fold(acc[0], sub, AS[g], sb);
            }
        } else {
            for (int idx = tid; idx < MT * kUnits; idx += 128) {
                const int r = idx / kUnits;
                const int c = idx % kUnits;
                const int rr = r < M ? r : (M - 1);
                uint32_t d[4];
                ld16_i8<ALIGN16>(A + (size_t)rr * a_ld + (size_t)g * GRP + c * 16, d);
                *reinterpret_cast<uint4*>(&sA[r][c * 4]) = make_uint4(d[0], d[1], d[2], d[3]);
            }
            __syncthreads();

            int32_t sub[MT];
#pragma unroll
            for (int m = 0; m < MT; ++m) sub[m] = 0;

            if (live) {
#pragma unroll
                for (int s = 0; s < kSteps; ++s) {
                    const int k = s * (kKL * 16) + kl * 16;
                    uint32_t bw[4];
                    if (ALIGN16 && g == 0 && s == 0) {
                        bw[0] = pre_bw[0]; bw[1] = pre_bw[1]; bw[2] = pre_bw[2]; bw[3] = pre_bw[3];
                    } else if constexpr (ALIGN16) {
                        const uint4 bv = ld_cs_u4(b_row + (size_t)g * GRP + k);
                        bw[0] = bv.x; bw[1] = bv.y; bw[2] = bv.z; bw[3] = bv.w;
                    } else {
                        ld16_i8<false>(b_row + (size_t)g * GRP + k, bw);
                    }
                    const int w0 = k >> 2;
#pragma unroll
                    for (int m = 0; m < MT; ++m) {
                        const uint4 av = *reinterpret_cast<const uint4*>(&sA[m][w0]);
                        sub[m] = dp4a((int)av.x, (int)bw[0], sub[m]);
                        sub[m] = dp4a((int)av.y, (int)bw[1], sub[m]);
                        sub[m] = dp4a((int)av.z, (int)bw[2], sub[m]);
                        sub[m] = dp4a((int)av.w, (int)bw[3], sub[m]);
                    }
                }
            }
#pragma unroll
            for (int m = 0; m < MT; ++m) sub[m] = i32_xor_sum<kKL>(sub[m]);

            if (live && kl == 0) {
                const float sb = bf16_to_f32(BS[(size_t)n * bs_ld + g]);
#pragma unroll
                for (int m = 0; m < MT; ++m) {
                    if (m < M) {
                        const float sa = AS[(size_t)m * as_ld + g];
                        acc[m] = iq8r_fold(acc[m], sub[m], sa, sb);
                    }
                }
            }
            __syncthreads();
        }
    }

    pdl_launch_dependents();
    if (live && kl == 0) {
#pragma unroll
        for (int m = 0; m < MT; ++m) {
            if (m < M) Y[(size_t)m * y_ld + n] = f32_to_bf16(acc[m]);
        }
    }
}

/* ================================================================== i8a8h high-occupancy WPR decode
 * 1 output row per warp (4 rows/block, 128 threads/block) -> 4x more blocks than kRowsBlk=16,
 * saturating all SMs on N=512..8192 (attn_k, attn_o, ffn_down).
 * All 32 lanes issue one 512B-coalesced streaming ld_cs_u4 transaction per iteration:
 *   GRP=128: 4 sub-warps x 8 lanes (4 groups/step)
 *   GRP=256: 2 sub-warps x 16 lanes (2 groups/step)
 * PDL2 prefetches the first 512B of weights before pdl_wait(). */
template <int GRP, int MT>
__global__ __launch_bounds__(128) void gemm_i8_decode_wpr_kernel(
    const int8_t* __restrict__ A, const float* __restrict__ AS, const int8_t* __restrict__ B,
    const uint16_t* __restrict__ BS, uint16_t* __restrict__ Y, int M, int N, int K,
    int a_ld, int b_ld, int y_ld, int as_ld, int bs_ld) {
    constexpr int kSubLanes = GRP / 16;         /* 8 for GRP=128, 16 for GRP=256 */
    constexpr int kSubGrps  = 32 / kSubLanes;   /* 4 for GRP=128, 2 for GRP=256 */
    constexpr int kStepB    = 512;              /* 32 lanes * 16 bytes */
    constexpr int kStepW    = kStepB / 4;       /* 128 uint32 words */
    constexpr int kStepU    = kStepB / 16;      /* 32 uint4 chunks */

    __shared__ __align__(16) uint32_t sA[MT > 1 ? MT : 1][MT > 1 ? kStepW : 1];

    const int tid  = (int)threadIdx.x;
    const int lane = tid & 31;
    const int wave = tid >> 5;
    const int sg   = lane / kSubLanes;
    const int kl   = lane & (kSubLanes - 1);

    const int n = (int)blockIdx.x * 4 + wave;
    const bool live = n < N;
    const int8_t* b_row = live ? (B + (size_t)n * b_ld) : B;
    const int ngrp = K / GRP;

    /* PDL2: prefetch first 512B (kSubGrps groups) of B before pdl_wait(). */
    uint4 pre_bv = make_uint4(0u, 0u, 0u, 0u);
    if (live && sg < ngrp) {
        pre_bv = ld_cs_u4(b_row + (size_t)lane * 16);
    }
    pdl_wait();

    float acc[MT];
#pragma unroll
    for (int m = 0; m < MT; ++m) acc[m] = 0.0f;

    for (int g0 = 0; g0 < ngrp; g0 += kSubGrps) {
        const int g = g0 + sg;
        const bool g_ok = live && (g < ngrp);
        if constexpr (MT == 1) {
            int32_t v = 0;
            if (g_ok) {
                const uint4 bv = (g0 == 0) ? pre_bv : ld_cs_u4(b_row + (size_t)g0 * GRP + (size_t)lane * 16);
                const uint4 av = *reinterpret_cast<const uint4*>(A + (size_t)g0 * GRP + (size_t)lane * 16);
                v = dp4a((int)av.x, (int)bv.x, v);
                v = dp4a((int)av.y, (int)bv.y, v);
                v = dp4a((int)av.z, (int)bv.z, v);
                v = dp4a((int)av.w, (int)bv.w, v);
            }
            const int32_t sub = i32_xor_sum<kSubLanes>(v);
            if (g_ok && kl == 0) {
                const float sb = bf16_to_f32(BS[(size_t)n * bs_ld + g]);
                acc[0] = iq8r_fold(acc[0], sub, AS[g], sb);
            }
        } else {
            const int rem_u = ((ngrp - g0) * GRP) >> 4;
            const int load_u = rem_u < kStepU ? rem_u : kStepU;
            for (int idx = tid; idx < MT * load_u; idx += 128) {
                const int r = idx / load_u;
                const int c = idx % load_u;
                const int rr = r < M ? r : (M - 1);
                *reinterpret_cast<uint4*>(&sA[r][c * 4]) =
                    *reinterpret_cast<const uint4*>(A + (size_t)rr * a_ld + (size_t)g0 * GRP + (size_t)c * 16);
            }
            __syncthreads();

            int32_t sub[MT];
#pragma unroll
            for (int m = 0; m < MT; ++m) sub[m] = 0;

            if (g_ok) {
                const uint4 bv = (g0 == 0) ? pre_bv : ld_cs_u4(b_row + (size_t)g0 * GRP + (size_t)lane * 16);
                const int w0 = lane * 4;
#pragma unroll
                for (int m = 0; m < MT; ++m) {
                    const uint4 av = *reinterpret_cast<const uint4*>(&sA[m][w0]);
                    sub[m] = dp4a((int)av.x, (int)bv.x, sub[m]);
                    sub[m] = dp4a((int)av.y, (int)bv.y, sub[m]);
                    sub[m] = dp4a((int)av.z, (int)bv.z, sub[m]);
                    sub[m] = dp4a((int)av.w, (int)bv.w, sub[m]);
                }
            }
#pragma unroll
            for (int m = 0; m < MT; ++m) sub[m] = i32_xor_sum<kSubLanes>(sub[m]);

            if (g_ok && kl == 0) {
                const float sb = bf16_to_f32(BS[(size_t)n * bs_ld + g]);
#pragma unroll
                for (int m = 0; m < MT; ++m) {
                    if (m < M) {
                        acc[m] = iq8r_fold(acc[m], sub[m], AS[(size_t)m * as_ld + g], sb);
                    }
                }
            }
            __syncthreads();
        }
    }

    /* Reduce partial sums across the kSubGrps sub-warps (lanes 0, 8, 16, 24 or 0, 16). */
#pragma unroll
    for (int m = 0; m < MT; ++m) {
        if constexpr (kSubGrps == 4) {
            acc[m] += __shfl_down_sync(0xFFFFFFFFu, acc[m], 8);
            acc[m] += __shfl_down_sync(0xFFFFFFFFu, acc[m], 16);
        } else {
            acc[m] += __shfl_down_sync(0xFFFFFFFFu, acc[m], 16);
        }
    }

    pdl_launch_dependents();
    if (live && lane == 0) {
#pragma unroll
        for (int m = 0; m < MT; ++m) {
            if (m < M) Y[(size_t)m * y_ld + n] = f32_to_bf16(acc[m]);
        }
    }
}

/* ================================================================== i8a8h INT8 TC Prefill (sm_80+)
 * 128x128 output tile, 8 warps (256 threads), BK = 128, 2-stage cp.async + XOR-128B ldmatrix,
 * L2 SWIZZLE=8, exact per-group int32 sub-sum + iq8r_fold in ascending group order! */
__device__ __forceinline__ uint32_t q_smem_addr(const void* p) {
    return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}
__device__ __forceinline__ void q_cp_async16(void* dst, const void* src, bool pred) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const int sz = pred ? 16 : 0;
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
                 :: "r"(q_smem_addr(dst)), "l"(src), "r"(sz));
#else
    (void)dst; (void)src; (void)pred;
#endif
}
__device__ __forceinline__ void q_cp_commit() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.commit_group;\n" ::: "memory");
#endif
}
template <int N>
__device__ __forceinline__ void q_cp_wait() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory");
#endif
}
__device__ __forceinline__ void q_ldsm4(uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, uint32_t addr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
#else
    r0 = r1 = r2 = r3 = 0u; (void)addr;
#endif
}
__device__ __forceinline__ void q_ldsm2(uint32_t& r0, uint32_t& r1, uint32_t addr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n"
                 : "=r"(r0), "=r"(r1) : "r"(addr));
#else
    r0 = r1 = 0u; (void)addr;
#endif
}
__device__ __forceinline__ void q_mma_s8(
    int32_t& d0, int32_t& d1, int32_t& d2, int32_t& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+r"(d0), "+r"(d1), "+r"(d2), "+r"(d3)
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#else
    (void)d0; (void)d1; (void)d2; (void)d3; (void)a0; (void)a1; (void)a2; (void)a3; (void)b0; (void)b1;
#endif
}
__device__ __forceinline__ int q_sw128(int r, int bc) { return r * 128 + (bc ^ ((r & 7) << 4)); }

/* ================================================================== i8a8h INT8 TC Prefill (sm_80+)
 * 128x64 output tile, 8 warps (256 threads, 4x2 warp grid: 32x32 = 2x4 MMA per warp), BK = 128,
 * 2-stage cp.async + XOR-128B ldmatrix, L2 SWIZZLE=8, 49.9 KB SMEM -> 2 blocks/SM (16 warps/SM)
 * with only 32 acc + 32 sub = 64 accum regs/thread (ZERO register spills!).
 * Scales AS/BS are prefetched into registers before the 32 mma.sync loop. */
struct I8Tc128x64Smem {
    uint8_t sA[2][128 * 128];   /* 32,768 B */
    uint8_t sB[2][64 * 128];    /* 16,384 B */
    float   sAS[128];           /*    512 B */
    float   sBS[64];            /*    256 B -> 49,920 B (2 blocks/SM in 100 KB SMEM!) */
};

template <int GRP>
__global__ __launch_bounds__(256, 2) void gemm_i8_mma128_kernel(
    const int8_t* __restrict__ A, const float* __restrict__ AS, const int8_t* __restrict__ B,
    const uint16_t* __restrict__ BS, uint16_t* __restrict__ Y, int M, int N, int K,
    int a_ld, int b_ld, int y_ld, int as_ld, int bs_ld) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    extern __shared__ uint8_t sm_raw[];
    I8Tc128x64Smem* sm = reinterpret_cast<I8Tc128x64Smem*>(sm_raw);

    const int tid   = (int)threadIdx.x;
    const int warp  = tid >> 5;
    const int lane  = tid & 31;
    const int gid   = lane >> 2;
    const int tid_g = lane & 3;
    const int wy    = warp >> 1;  /* 0..3 -> 32 M rows per warp (2x m16) */
    const int wx    = warp & 1;   /* 0..1 -> 32 N cols per warp (4x n8) */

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
    constexpr int kStPerGrp = GRP / 128;  /* 2 for 256, 1 for 128 */

    float acc[2][4][4];
    int32_t sub[2][4][4];
#pragma unroll
    for (int mt = 0; mt < 2; ++mt)
#pragma unroll
        for (int nt = 0; nt < 4; ++nt)
#pragma unroll
            for (int c = 0; c < 4; ++c) { acc[mt][nt][c] = 0.0f; sub[mt][nt][c] = 0; }

    /* 256 threads = 32 rows x 8 uint4 (128B) per pass.
     * sA (128 rows) = 4 passes; sB (64 rows) = 2 passes. */
    const int r_sub = tid >> 3;         /* 0..31 */
    const int c_16  = (tid & 7) << 4;   /* 0..112 step 16 */

    auto issue_stage = [&](int st, int ks_blk) {
        const int k0 = ks_blk << 7;
#pragma unroll
        for (int r0 = 0; r0 < 128; r0 += 32) {
            const int r = r0 + r_sub;
            const int gm = m0 + r;
            q_cp_async16(sm->sA[st] + q_sw128(r, c_16),
                         (gm < M) ? (A + (size_t)gm * a_ld + k0 + c_16) : A, gm < M);
        }
#pragma unroll
        for (int r0 = 0; r0 < 64; r0 += 32) {
            const int r = r0 + r_sub;
            const int gn = n0 + r;
            q_cp_async16(sm->sB[st] + q_sw128(r, c_16),
                         (gn < N) ? (B + (size_t)gn * b_ld + k0 + c_16) : B, gn < N);
        }
        q_cp_commit();
    };

    const int gm_sc = m0 + tid;
    const int gn_sc = n0 + (tid - 128);
    const bool live_as = (tid < 128) && (gm_sc < M);
    const bool live_bs = (tid >= 128 && tid < 192) && (gn_sc < N);

    issue_stage(0, 0);
    float pref_as = live_as ? AS[(size_t)gm_sc * as_ld] : 0.0f;
    float pref_bs = live_bs ? bf16_to_f32(BS[(size_t)gn_sc * bs_ld]) : 0.0f;

    for (int s = 0; s < nstages; ++s) {
        const int st = s & 1;
        if (s + 1 < nstages) {
            issue_stage(st ^ 1, s + 1);
            q_cp_wait<1>();
        } else {
            q_cp_wait<0>();
        }

        const bool fold_now = (kStPerGrp == 1) || ((s & 1) == 1);
        if (fold_now) {
            if (tid < 128) sm->sAS[tid] = pref_as;
            else if (tid < 192) sm->sBS[tid - 128] = pref_bs;
        }
        __syncthreads();

        const int next_g = (kStPerGrp == 1) ? (s + 1) : ((s >> 1) + 1);
        if (fold_now && next_g < (K / GRP)) {
            if (live_as) pref_as = AS[(size_t)gm_sc * as_ld + next_g];
            if (live_bs) pref_bs = bf16_to_f32(BS[(size_t)gn_sc * bs_ld + next_g]);
        }

#pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            const int kb = ks * 32;
            uint32_t a0[2], a1[2], a2[2], a3[2];
#pragma unroll
            for (int mt = 0; mt < 2; ++mt) {
                const int ar = wy * 32 + mt * 16 + (lane & 15);
                const int ac = kb + ((lane >> 4) << 4);
                q_ldsm4(a0[mt], a1[mt], a2[mt], a3[mt], q_smem_addr(sm->sA[st] + q_sw128(ar, ac)));
            }
#pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                const int br = wx * 32 + nt * 8 + (lane & 7);
                const int bc = kb + (((lane >> 3) & 1) << 4);
                uint32_t b0, b1;
                q_ldsm2(b0, b1, q_smem_addr(sm->sB[st] + q_sw128(br, bc)));
#pragma unroll
                for (int mt = 0; mt < 2; ++mt) {
                    q_mma_s8(sub[mt][nt][0], sub[mt][nt][1], sub[mt][nt][2], sub[mt][nt][3],
                             a0[mt], a1[mt], a2[mt], a3[mt], b0, b1);
                }
            }
        }

        if (fold_now) {
#pragma unroll
            for (int mt = 0; mt < 2; ++mt) {
                const float sa0 = sm->sAS[wy * 32 + mt * 16 + gid];
                const float sa1 = sm->sAS[wy * 32 + mt * 16 + gid + 8];
#pragma unroll
                for (int nt = 0; nt < 4; ++nt) {
                    const int nc0 = wx * 32 + nt * 8 + 2 * tid_g;
                    const float sb0 = sm->sBS[nc0];
                    const float sb1 = sm->sBS[nc0 + 1];
                    acc[mt][nt][0] = iq8r_fold(acc[mt][nt][0], sub[mt][nt][0], sa0, sb0);
                    acc[mt][nt][1] = iq8r_fold(acc[mt][nt][1], sub[mt][nt][1], sa0, sb1);
                    acc[mt][nt][2] = iq8r_fold(acc[mt][nt][2], sub[mt][nt][2], sa1, sb0);
                    acc[mt][nt][3] = iq8r_fold(acc[mt][nt][3], sub[mt][nt][3], sa1, sb1);
                    sub[mt][nt][0] = sub[mt][nt][1] = sub[mt][nt][2] = sub[mt][nt][3] = 0;
                }
            }
        }
        __syncthreads();
    }

#pragma unroll
    for (int mt = 0; mt < 2; ++mt) {
        const int mr0 = wy * 32 + mt * 16 + gid;
        const int mr1 = mr0 + 8;
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            const int nc0 = n0 + wx * 32 + nt * 8 + 2 * tid_g;
            const int nc1 = nc0 + 1;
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
#else
    (void)A; (void)AS; (void)B; (void)BS; (void)Y; (void)M; (void)N; (void)K;
    (void)a_ld; (void)b_ld; (void)y_ld; (void)as_ld; (void)bs_ld;
#endif
}

/* ================================================================== i8a8h tiled prefill (M > 16)
 * 64x64 output tile, 4 warps = 128 threads.
 * Each warp computes a 32x32 quarter: 4 rows (8-row lane groups) x 8 columns (4 lanes/row) ->
 * actually 4 rows x 8 cols per thread, 8x4 thread layout inside each 32-lane warp:
 *   wy = wave >> 1 (0..1 -> M0 = wy*32), wx = wave & 1 (0..1 -> N0 = wx*32)
 *   ty = lane >> 2 (0..7 -> rows 4*ty + 0..3), tx = lane & 3 (0..3 -> cols 8*tx + 0..7)
 * Staging slab is KS = 64 bytes (16 uint32_t dwords) along K.
 * Exact per-GRP int32 accumulation, then iq8r_fold in ascending group order! */
template <int GRP, bool ALIGN16>
__global__ __launch_bounds__(128) void gemm_i8_tile64_kernel(
    const int8_t* __restrict__ A, const float* __restrict__ AS, const int8_t* __restrict__ B,
    const uint16_t* __restrict__ BS, uint16_t* __restrict__ Y, int M, int N, int K,
    int a_ld, int b_ld, int y_ld, int as_ld, int bs_ld) {
    constexpr int kKS = 64;
    constexpr int kKW = kKS / 4;       /* 16 dwords */
    constexpr int kSlabs = GRP / kKS;  /* 4 for 256, 2 for 128 */

    __shared__ __align__(16) uint32_t sA[64][kKW + 1];
    __shared__ __align__(16) uint32_t sB[64][kKW + 1];

    const int tid  = (int)threadIdx.x;
    const int lane = tid & 31;
    const int wave = tid >> 5;
    const int wy   = wave >> 1;
    const int wx   = wave & 1;
    const int ty   = lane >> 2;  /* 0..7 */
    const int tx   = lane & 3;   /* 0..3 */

    const int m0 = (int)blockIdx.y * 64;
    const int n0 = (int)blockIdx.x * 64;
    const int rm = wy * 32 + ty * 4;
    const int rn = wx * 32 + tx * 8;

    float acc[4][8];
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
        for (int j = 0; j < 8; ++j) acc[i][j] = 0.0f;

    const int ngrp = K / GRP;
    const int load_r = tid >> 1;          /* 0..63 */
    const int load_c = (tid & 1) * 32;    /* 0 or 32 bytes */

    for (int g = 0; g < ngrp; ++g) {
        int32_t sub[4][8];
#pragma unroll
        for (int i = 0; i < 4; ++i)
#pragma unroll
            for (int j = 0; j < 8; ++j) sub[i][j] = 0;

        for (int sl = 0; sl < kSlabs; ++sl) {
            const int kbase = g * GRP + sl * kKS + load_c;
            const int gm = m0 + load_r;
            const int gn = n0 + load_r;

            uint32_t da0[4] = {0, 0, 0, 0}, da1[4] = {0, 0, 0, 0};
            if (gm < M) {
                ld16_i8<ALIGN16>(A + (size_t)gm * a_ld + kbase, da0);
                ld16_i8<ALIGN16>(A + (size_t)gm * a_ld + kbase + 16, da1);
            }
            const int wc = load_c >> 2;
            sA[load_r][wc + 0] = da0[0]; sA[load_r][wc + 1] = da0[1];
            sA[load_r][wc + 2] = da0[2]; sA[load_r][wc + 3] = da0[3];
            sA[load_r][wc + 4] = da1[0]; sA[load_r][wc + 5] = da1[1];
            sA[load_r][wc + 6] = da1[2]; sA[load_r][wc + 7] = da1[3];

            uint32_t db0[4] = {0, 0, 0, 0}, db1[4] = {0, 0, 0, 0};
            if (gn < N) {
                ld16_i8<ALIGN16>(B + (size_t)gn * b_ld + kbase, db0);
                ld16_i8<ALIGN16>(B + (size_t)gn * b_ld + kbase + 16, db1);
            }
            sB[load_r][wc + 0] = db0[0]; sB[load_r][wc + 1] = db0[1];
            sB[load_r][wc + 2] = db0[2]; sB[load_r][wc + 3] = db0[3];
            sB[load_r][wc + 4] = db1[0]; sB[load_r][wc + 5] = db1[1];
            sB[load_r][wc + 6] = db1[2]; sB[load_r][wc + 7] = db1[3];

            __syncthreads();

#pragma unroll
            for (int kw = 0; kw < kKW; ++kw) {
                int av[4];
#pragma unroll
                for (int i = 0; i < 4; ++i) av[i] = (int)sA[rm + i][kw];
                int bv[8];
#pragma unroll
                for (int j = 0; j < 8; ++j) bv[j] = (int)sB[rn + j][kw];
#pragma unroll
                for (int i = 0; i < 4; ++i)
#pragma unroll
                    for (int j = 0; j < 8; ++j) sub[i][j] = dp4a(av[i], bv[j], sub[i][j]);
            }
            __syncthreads();
        }

        float sa[4], sb[8];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int gm = m0 + rm + i;
            sa[i] = gm < M ? AS[(size_t)gm * as_ld + g] : 0.0f;
        }
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int gn = n0 + rn + j;
            sb[j] = gn < N ? bf16_to_f32(BS[(size_t)gn * bs_ld + g]) : 0.0f;
        }
#pragma unroll
        for (int i = 0; i < 4; ++i)
#pragma unroll
            for (int j = 0; j < 8; ++j) acc[i][j] = iq8r_fold(acc[i][j], sub[i][j], sa[i], sb[j]);
    }

#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int gm = m0 + rm + i;
        if (gm >= M) continue;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int gn = n0 + rn + j;
            if (gn < N) Y[(size_t)gm * y_ld + gn] = f32_to_bf16(acc[i][j]);
        }
    }
}

template <int GRP>
int launch_gemm_i8a8h(const RadArgs* a, RadStream stream) {
    if (!a || !a->t || a->n_t < 5) return RAD_E_INVAL;
    const RadTensor *A = &a->t[0], *AS = &a->t[1], *B = &a->t[2], *BS = &a->t[3], *Y = &a->t[4];
    if (!A->data || !AS->data || !B->data || !BS->data || !Y->data) return RAD_E_INVAL;
    if (cu_opt(a, 5) || cu_opt(a, 6)) return RAD_E_UNSUPPORTED;

    const char* dt = cu_gets(a, "dtype");
    if (!dt || (std::strcmp(dt, "i8a8h") != 0 && std::strcmp(dt, "i8a8") != 0)) return RAD_E_DTYPE;
    if (A->dtype != RAD_I8 || B->dtype != RAD_I8 || AS->dtype != RAD_F32 ||
        BS->dtype != RAD_BF16 || Y->dtype != RAD_BF16)
        return RAD_E_DTYPE;

    const int64_t group = cu_geti_or(a, "group", GRP);
    if (group != GRP) return RAD_E_UNSUPPORTED;
    const int64_t K = cu_geti_or(a, "K", B->rank >= 2 ? B->shape[B->rank - 1] : 0);
    const int64_t N = cu_geti_or(a, "N", B->rank >= 2 ? B->shape[B->rank - 2] : 0);
    if (K <= 0 || N <= 0 || (K % GRP) != 0) return RAD_E_SHAPE;
    const int64_t M = cu_numel(Y) / N;
    if (M <= 0 || cu_numel(A) < M * K || cu_numel(B) < N * K) return RAD_E_SHAPE;

    const int64_t ng = K / GRP;
    int64_t a_ld = 0, b_ld = 0, y_ld = 0, as_ld = 0, bs_ld = 0;
    if (!cu_row_pitch(A, K, M, &a_ld) || !cu_row_pitch(B, K, N, &b_ld) ||
        !cu_row_pitch(Y, N, M, &y_ld) || !cu_row_pitch(AS, ng, M, &as_ld) ||
        !cu_row_pitch(BS, ng, N, &bs_ld))
        return RAD_E_STRIDE;

    const bool align16 = (((uintptr_t)A->data & 15u) == 0 && ((uintptr_t)B->data & 15u) == 0 &&
                          (a_ld & 15) == 0 && (b_ld & 15) == 0);
    cudaStream_t cs = (cudaStream_t)stream;

    if (M <= 16) {
        if (align16 && M <= 8) {
            const dim3 grid((unsigned)((N + 3) / 4));
#define CU_I8_WPR(MT)                                                                               \
            launch_pdl(gemm_i8_decode_wpr_kernel<GRP, MT>, grid, dim3(128), 0, cs,                  \
                       (const int8_t*)A->data, (const float*)AS->data, (const int8_t*)B->data,      \
                       (const uint16_t*)BS->data, (uint16_t*)Y->data, (int)M, (int)N, (int)K,       \
                       (int)a_ld, (int)b_ld, (int)y_ld, (int)as_ld, (int)bs_ld)
            if (M == 1)      CU_I8_WPR(1);
            else if (M <= 4) CU_I8_WPR(4);
            else             CU_I8_WPR(8);
#undef CU_I8_WPR
            return cudaGetLastError() == cudaSuccess ? RAD_OK : RAD_E_DEVICE;
        }
        const dim3 grid((unsigned)((N + 15) / 16));
#define CU_I8_DEC(MT)                                                                               \
    do {                                                                                            \
        if (align16)                                                                                \
            launch_pdl(gemm_i8_decode_kernel<GRP, MT, true>, grid, dim3(128), 0, cs,                \
                       (const int8_t*)A->data, (const float*)AS->data, (const int8_t*)B->data,      \
                       (const uint16_t*)BS->data, (uint16_t*)Y->data, (int)M, (int)N, (int)K,       \
                       (int)a_ld, (int)b_ld, (int)y_ld, (int)as_ld, (int)bs_ld);                    \
        else                                                                                        \
            launch_pdl(gemm_i8_decode_kernel<GRP, MT, false>, grid, dim3(128), 0, cs,               \
                       (const int8_t*)A->data, (const float*)AS->data, (const int8_t*)B->data,      \
                       (const uint16_t*)BS->data, (uint16_t*)Y->data, (int)M, (int)N, (int)K,       \
                       (int)a_ld, (int)b_ld, (int)y_ld, (int)as_ld, (int)bs_ld);                    \
    } while (0)
        if (M == 1)      CU_I8_DEC(1);
        else if (M <= 4) CU_I8_DEC(4);
        else if (M <= 8) CU_I8_DEC(8);
        else             CU_I8_DEC(16);
#undef CU_I8_DEC
    } else {
        if (align16 && device_cc() >= 80 &&
            kernel_ptx_ok((const void*)gemm_i8_mma128_kernel<GRP>, 80) && (K & 127) == 0) {
            static std::atomic<int> i8_smem_ok[64]{};
            const int dev = device_index();
            int ok = i8_smem_ok[dev].load(std::memory_order_relaxed);
            if (ok == 0) {
                cudaError_t e1 = cudaFuncSetAttribute(gemm_i8_mma128_kernel<GRP>,
                                                      cudaFuncAttributePreferredSharedMemoryCarveout,
                                                      cudaSharedmemCarveoutMaxShared);
                cudaError_t e2 = cudaFuncSetAttribute(gemm_i8_mma128_kernel<GRP>,
                                                      cudaFuncAttributeMaxDynamicSharedMemorySize,
                                                      (int)sizeof(I8Tc128x64Smem));
                if (e1 != cudaSuccess || e2 != cudaSuccess) (void)cudaGetLastError();
                ok = (e2 == cudaSuccess) ? 1 : -1;
                i8_smem_ok[dev].store(ok, std::memory_order_relaxed);
            }
            if (ok > 0) {
                const unsigned num_m = (unsigned)((M + 127) / 128);
                const unsigned num_n = (unsigned)((N + 63) / 64);
                gemm_i8_mma128_kernel<GRP><<<dim3(num_m * num_n), 256, sizeof(I8Tc128x64Smem), cs>>>(
                    (const int8_t*)A->data, (const float*)AS->data, (const int8_t*)B->data,
                    (const uint16_t*)BS->data, (uint16_t*)Y->data, (int)M, (int)N, (int)K,
                    (int)a_ld, (int)b_ld, (int)y_ld, (int)as_ld, (int)bs_ld);
                return cudaGetLastError() == cudaSuccess ? RAD_OK : RAD_E_DEVICE;
            }
        }
        const dim3 grid((unsigned)((N + 63) / 64), (unsigned)((M + 63) / 64));
        if (align16)
            gemm_i8_tile64_kernel<GRP, true><<<grid, 128, 0, cs>>>(
                (const int8_t*)A->data, (const float*)AS->data, (const int8_t*)B->data,
                (const uint16_t*)BS->data, (uint16_t*)Y->data, (int)M, (int)N, (int)K, (int)a_ld,
                (int)b_ld, (int)y_ld, (int)as_ld, (int)bs_ld);
        else
            gemm_i8_tile64_kernel<GRP, false><<<grid, 128, 0, cs>>>(
                (const int8_t*)A->data, (const float*)AS->data, (const int8_t*)B->data,
                (const uint16_t*)BS->data, (uint16_t*)Y->data, (int)M, (int)N, (int)K, (int)a_ld,
                (int)b_ld, (int)y_ld, (int)as_ld, (int)bs_ld);
    }
    return cudaGetLastError() == cudaSuccess ? RAD_OK : RAD_E_DEVICE;
}

/* ================================================================== fp8a8 (E4M3 group-128) */
__device__ __forceinline__ float ld_scale_dt(const void* p, int64_t idx, uint32_t dt) {
    if (dt == RAD_F32)  return reinterpret_cast<const float*>(p)[idx];
    if (dt == RAD_BF16) return bf16_to_f32(reinterpret_cast<const uint16_t*>(p)[idx]);
    if (dt == RAD_F16)  return f16_to_f32(reinterpret_cast<const uint16_t*>(p)[idx]);
    if (dt == RAD_E8M0 || dt == RAD_U8) return ue8m0_to_f32(reinterpret_cast<const uint8_t*>(p)[idx]);
    return 1.0f;
}

template <int MT>
__global__ __launch_bounds__(128) void gemm_fp8_decode_kernel(
    const uint8_t* __restrict__ A, const void* __restrict__ AS, uint32_t as_dt,
    const uint8_t* __restrict__ B, const void* __restrict__ BS, uint32_t bs_dt, int bs_rblk,
    uint16_t* __restrict__ Y, int M, int N, int K, int G, int a_grp,
    int a_ld, int b_ld, int y_ld, int as_ld, int bs_ld) {
    constexpr int kKL = 8;
    constexpr int kRowsBlk = 16;

    const int tid  = (int)threadIdx.x;
    const int lane = tid & 31;
    const int wave = tid >> 5;
    const int wr   = lane / kKL;
    const int kl   = lane & (kKL - 1);

    const int n = (int)blockIdx.x * kRowsBlk + wave * 4 + wr;
    if (n >= N) return;

    const int ngrp = K / G;
    const int bs_row = n / bs_rblk;

    float acc[MT];
#pragma unroll
    for (int m = 0; m < MT; ++m) acc[m] = 0.0f;

    for (int g = 0; g < ngrp; ++g) {
        const int k0 = g * G;
        float sub[MT];
#pragma unroll
        for (int m = 0; m < MT; ++m) sub[m] = 0.0f;

        for (int k = kl * 4; k < G; k += kKL * 4) {
            const uint8_t* bp = B + (size_t)n * b_ld + k0 + k;
            float bv0 = e4m3_to_f32(bp[0]), bv1 = e4m3_to_f32(bp[1]);
            float bv2 = e4m3_to_f32(bp[2]), bv3 = e4m3_to_f32(bp[3]);
#pragma unroll
            for (int m = 0; m < MT; ++m) {
                if (m < M) {
                    const uint8_t* ap = A + (size_t)m * a_ld + k0 + k;
                    sub[m] += e4m3_to_f32(ap[0]) * bv0 + e4m3_to_f32(ap[1]) * bv1 +
                              e4m3_to_f32(ap[2]) * bv2 + e4m3_to_f32(ap[3]) * bv3;
                }
            }
        }
#pragma unroll
        for (int m = 0; m < MT; ++m) sub[m] = xor_sum<kKL>(sub[m]);
        if (kl == 0) {
            const float sb = BS ? ld_scale_dt(BS, (int64_t)bs_row * bs_ld + g, bs_dt) : 1.0f;
            const int ag = (g * G) / a_grp;
#pragma unroll
            for (int m = 0; m < MT; ++m) {
                if (m < M) {
                    const float sa = AS ? ld_scale_dt(AS, (int64_t)m * as_ld + ag, as_dt) : 1.0f;
                    acc[m] += (sub[m] * sa) * sb;
                }
            }
        }
    }

    if (kl == 0) {
#pragma unroll
        for (int m = 0; m < MT; ++m) {
            if (m < M) Y[(size_t)m * y_ld + n] = f32_to_bf16(acc[m]);
        }
    }
}

__global__ __launch_bounds__(256) void gemm_fp8_tile32_kernel(
    const uint8_t* __restrict__ A, const void* __restrict__ AS, uint32_t as_dt,
    const uint8_t* __restrict__ B, const void* __restrict__ BS, uint32_t bs_dt, int bs_rblk,
    uint16_t* __restrict__ Y, int M, int N, int K, int G, int a_grp,
    int a_ld, int b_ld, int y_ld, int as_ld, int bs_ld) {
    /* 32x32 output tile, 16x16 threads (2x2 outputs/thread), KS=32 staged in smem as float. */
    __shared__ float sA[32][33];
    __shared__ float sB[32][33];

    const int tx = (int)threadIdx.x;  /* 0..15 */
    const int ty = (int)threadIdx.y;  /* 0..15 */
    const int tid = ty * 16 + tx;
    const int m0 = (int)blockIdx.y * 32;
    const int n0 = (int)blockIdx.x * 32;

    float acc[2][2] = {{0, 0}, {0, 0}};
    const int ngrp = K / G;

    for (int g = 0; g < ngrp; ++g) {
        float sub[2][2] = {{0, 0}, {0, 0}};
        for (int kk = 0; kk < G; kk += 32) {
            for (int idx = tid; idx < 32 * 32; idx += 256) {
                const int r = idx >> 5, c = idx & 31;
                const int gm = m0 + r, gn = n0 + r, gk = g * G + kk + c;
                sA[r][c] = (gm < M && gk < K) ? e4m3_to_f32(A[(size_t)gm * a_ld + gk]) : 0.0f;
                sB[r][c] = (gn < N && gk < K) ? e4m3_to_f32(B[(size_t)gn * b_ld + gk]) : 0.0f;
            }
            __syncthreads();
#pragma unroll
            for (int k = 0; k < 32; ++k) {
                const float a0 = sA[ty * 2 + 0][k], a1 = sA[ty * 2 + 1][k];
                const float b0 = sB[tx * 2 + 0][k], b1 = sB[tx * 2 + 1][k];
                sub[0][0] += a0 * b0; sub[0][1] += a0 * b1;
                sub[1][0] += a1 * b0; sub[1][1] += a1 * b1;
            }
            __syncthreads();
        }
        const int ag = (g * G) / a_grp;
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int gm = m0 + ty * 2 + i;
            const float sa = (gm < M && AS) ? ld_scale_dt(AS, (int64_t)gm * as_ld + ag, as_dt) : 1.0f;
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                const int gn = n0 + tx * 2 + j;
                const float sb = (gn < N && BS) ? ld_scale_dt(BS, (int64_t)(gn / bs_rblk) * bs_ld + g, bs_dt) : 1.0f;
                acc[i][j] += (sub[i][j] * sa) * sb;
            }
        }
    }

#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int gm = m0 + ty * 2 + i;
        if (gm >= M) continue;
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            const int gn = n0 + tx * 2 + j;
            if (gn < N) Y[(size_t)gm * y_ld + gn] = f32_to_bf16(acc[i][j]);
        }
    }
}

/* ================================================================== mxfp4a8 (E2M1 + UE8M0, G=32) */
__global__ __launch_bounds__(128) void gemm_mxfp4_kernel(
    const void* __restrict__ A, uint32_t a_dt, const float* __restrict__ AS, int a_grp,
    const uint8_t* __restrict__ B, const uint8_t* __restrict__ BS, uint16_t* __restrict__ Y,
    int M, int N, int K, int a_ld, int b_row_bytes, int y_ld, int as_ld, int bs_ld) {
    /* One warp = 4 output rows, 8 lanes per output row; each lane processes 4 elements per group of 32. */
    constexpr int kKL = 8;
    const int tid  = (int)threadIdx.x;
    const int lane = tid & 31;
    const int wave = tid >> 5;
    const int wr   = lane / kKL;
    const int kl   = lane & (kKL - 1);

    const int n = (int)blockIdx.x * 16 + wave * 4 + wr;
    if (n >= N) return;

    const int ngrp = K / 32;
    const uint8_t* brow = B + (size_t)n * b_row_bytes;

    for (int m = (int)blockIdx.y; m < M; m += (int)gridDim.y) {
        float acc = 0.0f;
        for (int g = 0; g < ngrp; ++g) {
            const int k0 = g * 32 + kl * 4;
            const uint8_t p0 = brow[k0 >> 1];
            const uint8_t p1 = brow[(k0 >> 1) + 1];
            const float b0 = e2m1_to_f32(p0 & 0xfu);
            const float b1 = e2m1_to_f32(p0 >> 4);
            const float b2 = e2m1_to_f32(p1 & 0xfu);
            const float b3 = e2m1_to_f32(p1 >> 4);

            float a0, a1, a2, a3;
            if (a_dt == RAD_F8E4M3) {
                const uint8_t* ap = reinterpret_cast<const uint8_t*>(A) + (size_t)m * a_ld + k0;
                a0 = e4m3_to_f32(ap[0]); a1 = e4m3_to_f32(ap[1]);
                a2 = e4m3_to_f32(ap[2]); a3 = e4m3_to_f32(ap[3]);
            } else {
                const uint16_t* ap = reinterpret_cast<const uint16_t*>(A) + (size_t)m * a_ld + k0;
                a0 = bf16_to_f32(ap[0]); a1 = bf16_to_f32(ap[1]);
                a2 = bf16_to_f32(ap[2]); a3 = bf16_to_f32(ap[3]);
            }
            float sub = a0 * b0 + a1 * b1 + a2 * b2 + a3 * b3;
            sub = xor_sum<kKL>(sub);
            if (kl == 0) {
                const float sb = ue8m0_to_f32(BS[(size_t)n * bs_ld + g]);
                const float sa = AS ? AS[(size_t)m * as_ld + (g * 32) / a_grp] : 1.0f;
                acc += (sub * sa) * sb;
            }
        }
        if (kl == 0) Y[(size_t)m * y_ld + n] = f32_to_bf16(acc);
    }
}

/* ================================================================== nvfp4a8 (E2M1 + F32 blk-16) */
__device__ __forceinline__ void q_e4m3x2_to_f32(uint16_t p, float& f0, float& f1) {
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

template <int MT, bool A_FP8>
__global__ __launch_bounds__(128) void gemm_nvfp4_decode_wpr_kernel(
    const void* __restrict__ A, const float* __restrict__ AS, int a_grp,
    const uint8_t* __restrict__ B, const float* __restrict__ BS, uint16_t* __restrict__ Y,
    int M, int N, int K, int a_ld, int b_row_bytes, int y_ld, int as_ld, int bs_ld) {
    /* 4 warps = 128 threads -> 4 output rows/CTA, 1 lane per 32 elements = 2 blk-16 groups (16B load). */
    const int tid  = (int)threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int n    = (int)blockIdx.x * 4 + warp;
    const bool live = (n < N);
    const int n32  = K >> 5;

    uint4 pre_w = make_uint4(0u, 0u, 0u, 0u);
    if (live && lane < n32)
        pre_w = ld_cs_u4(B + (size_t)n * b_row_bytes + (size_t)lane * 16u);
    pdl_wait();
    if (!live) {
        pdl_launch_dependents();
        return;
    }

    float acc[MT];
#pragma unroll
    for (int m = 0; m < MT; ++m) acc[m] = 0.0f;

    const uint8_t* brow = B + (size_t)n * b_row_bytes;
    const float*   srow = BS + (size_t)n * bs_ld;

    for (int g32 = lane; g32 < n32; g32 += 32) {
        const uint4 w4 = (g32 == lane) ? pre_w : ld_cs_u4(brow + (size_t)g32 * 16u);
        const float sb0 = srow[g32 * 2 + 0];
        const float sb1 = srow[g32 * 2 + 1];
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
        const int k0 = g32 << 5;
        const int ag0 = k0 / a_grp;
        const int ag1 = (k0 + 16) / a_grp;
#pragma unroll
        for (int m = 0; m < MT; ++m) {
            if (m < M) {
                float d0 = 0.0f, d1 = 0.0f;
                if constexpr (A_FP8) {
                    const uint8_t* ap = reinterpret_cast<const uint8_t*>(A) + (size_t)m * a_ld + k0;
                    const uint4 a0 = *reinterpret_cast<const uint4*>(ap);
                    const uint4 a1 = *reinterpret_cast<const uint4*>(ap + 16);
                    const uint32_t aw0[4] = { a0.x, a0.y, a0.z, a0.w };
                    const uint32_t aw1[4] = { a1.x, a1.y, a1.z, a1.w };
#pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        float f0, f1, f2, f3;
                        q_e4m3x2_to_f32((uint16_t)(aw0[i] & 0xFFFFu), f0, f1);
                        q_e4m3x2_to_f32((uint16_t)(aw0[i] >> 16),     f2, f3);
                        d0 = fmaf(f0, bv[4 * i + 0], d0); d0 = fmaf(f1, bv[4 * i + 1], d0);
                        d0 = fmaf(f2, bv[4 * i + 2], d0); d0 = fmaf(f3, bv[4 * i + 3], d0);
                        q_e4m3x2_to_f32((uint16_t)(aw1[i] & 0xFFFFu), f0, f1);
                        q_e4m3x2_to_f32((uint16_t)(aw1[i] >> 16),     f2, f3);
                        d1 = fmaf(f0, bv[16 + 4 * i + 0], d1); d1 = fmaf(f1, bv[16 + 4 * i + 1], d1);
                        d1 = fmaf(f2, bv[16 + 4 * i + 2], d1); d1 = fmaf(f3, bv[16 + 4 * i + 3], d1);
                    }
                } else {
                    const uint16_t* ap = reinterpret_cast<const uint16_t*>(A) + (size_t)m * a_ld + k0;
#pragma unroll
                    for (int i = 0; i < 16; ++i) d0 = fmaf(bf16_to_f32(ap[i]), bv[i], d0);
#pragma unroll
                    for (int i = 0; i < 16; ++i) d1 = fmaf(bf16_to_f32(ap[16 + i]), bv[16 + i], d1);
                }
                const float sa0 = AS ? AS[(size_t)m * as_ld + ag0] : 1.0f;
                const float sa1 = AS ? AS[(size_t)m * as_ld + ag1] : 1.0f;
                acc[m] += (d0 * sa0) * sb0 + (d1 * sa1) * sb1;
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

__global__ __launch_bounds__(128) void gemm_nvfp4_kernel(
    const void* __restrict__ A, uint32_t a_dt, const float* __restrict__ AS, int a_grp,
    const uint8_t* __restrict__ B, const float* __restrict__ BS, uint16_t* __restrict__ Y,
    int M, int N, int K, int a_ld, int b_row_bytes, int y_ld, int as_ld, int bs_ld) {
    /* 1 warp = 4 output rows, 8 lanes/row; each lane processes 2 elements per blk-16 group. */
    constexpr int kKL = 8;
    const int tid  = (int)threadIdx.x;
    const int lane = tid & 31;
    const int wave = tid >> 5;
    const int wr   = lane / kKL;
    const int kl   = lane & (kKL - 1);

    const int n = (int)blockIdx.x * 16 + wave * 4 + wr;
    if (n >= N) return;

    const int ngrp = K / 16;
    const uint8_t* brow = B + (size_t)n * b_row_bytes;

    for (int m = (int)blockIdx.y; m < M; m += (int)gridDim.y) {
        float acc = 0.0f;
        for (int g = 0; g < ngrp; ++g) {
            const int k0 = g * 16 + kl * 2;
            const uint8_t pk = brow[k0 >> 1];
            const float b0 = e2m1_to_f32(pk & 0xfu);
            const float b1 = e2m1_to_f32(pk >> 4);
            float a0, a1;
            if (a_dt == RAD_F8E4M3) {
                const uint8_t* ap = reinterpret_cast<const uint8_t*>(A) + (size_t)m * a_ld + k0;
                a0 = e4m3_to_f32(ap[0]); a1 = e4m3_to_f32(ap[1]);
            } else {
                const uint16_t* ap = reinterpret_cast<const uint16_t*>(A) + (size_t)m * a_ld + k0;
                a0 = bf16_to_f32(ap[0]); a1 = bf16_to_f32(ap[1]);
            }
            float sub = xor_sum<kKL>(a0 * b0 + a1 * b1);
            if (kl == 0) {
                const float sb = BS[(size_t)n * bs_ld + g];
                const float sa = AS ? AS[(size_t)m * as_ld + (g * 16) / a_grp] : 1.0f;
                acc += (sub * sa) * sb;
            }
        }
        if (kl == 0) Y[(size_t)m * y_ld + n] = f32_to_bf16(acc);
    }
}

}  // namespace

extern "C" int cu_rad_gemm_i8a8h_g256(const RadArgs* a, RadStream stream) {
    return launch_gemm_i8a8h<256>(a, stream);
}

extern "C" int cu_rad_gemm_i8a8h_g128(const RadArgs* a, RadStream stream) {
    return launch_gemm_i8a8h<128>(a, stream);
}

extern "C" int cu_rad_gemm_fp8a8(const RadArgs* a, RadStream stream) {
    if (!a || !a->t || a->n_t < 5) return RAD_E_INVAL;
    const RadTensor *A = &a->t[0], *AS = &a->t[1], *B = &a->t[2], *BS = &a->t[3], *Y = &a->t[4];
    if (!A->data || !B->data || !Y->data) return RAD_E_INVAL;
    if (cu_opt(a, 5) || cu_opt(a, 6)) return RAD_E_UNSUPPORTED;
    if (A->dtype != RAD_F8E4M3 || B->dtype != RAD_F8E4M3 || Y->dtype != RAD_BF16)
        return RAD_E_DTYPE;
    const uint32_t as_dt = AS->data ? AS->dtype : RAD_F32;
    if (AS->data && as_dt != RAD_F32 && as_dt != RAD_E8M0 && as_dt != RAD_U8) return RAD_E_DTYPE;

    int64_t G = cu_geti_or(a, "group", 128);
    const int64_t K = cu_geti_or(a, "K", B->rank >= 2 ? B->shape[B->rank - 1] : 0);
    const int64_t N = cu_geti_or(a, "N", B->rank >= 2 ? B->shape[B->rank - 2] : 0);
    if (BS->data && (BS->dtype == RAD_E8M0 || BS->dtype == RAD_U8)) {
        const int64_t bs_cols = BS->rank >= 2 ? BS->shape[BS->rank - 1] : 0;
        if (bs_cols > 0 && K > 0 && (K % bs_cols) == 0) G = K / bs_cols;
        else G = 32;
    }
    if (G <= 0 || K <= 0 || N <= 0 || (K % G) != 0 || (G % 32) != 0) return RAD_E_SHAPE;
    const int64_t M = cu_numel(Y) / N;
    if (M <= 0 || cu_numel(A) < M * K || cu_numel(B) < N * K) return RAD_E_SHAPE;

    const int64_t ng = K / G;
    int64_t a_ld = 0, b_ld = 0, y_ld = 0, as_ld = ng, bs_ld = ng;
    if (!cu_row_pitch(A, K, M, &a_ld) || !cu_row_pitch(B, K, N, &b_ld) ||
        !cu_row_pitch(Y, N, M, &y_ld))
        return RAD_E_STRIDE;
    int64_t a_grp = G;
    if (AS->data) {
        const int64_t as_cols = AS->rank >= 2 ? AS->shape[AS->rank - 1] : (cu_numel(AS) / M);
        if (as_cols <= 0 || (K % as_cols) != 0) return RAD_E_SHAPE;
        a_grp = K / as_cols;
        if (!cu_row_pitch(AS, as_cols, M, &as_ld)) return RAD_E_STRIDE;
    }

    int bs_rblk = 1;
    uint32_t bs_dt = BS->data ? BS->dtype : RAD_F32;
    if (BS->data) {
        if (bs_dt != RAD_F32 && bs_dt != RAD_BF16 && bs_dt != RAD_F16 &&
            bs_dt != RAD_E8M0 && bs_dt != RAD_U8) return RAD_E_DTYPE;
        const int64_t bs_rows = BS->rank >= 2 ? BS->shape[BS->rank - 2] : (cu_numel(BS) / ng);
        if (bs_rows <= 0) return RAD_E_SHAPE;
        bs_rblk = (int)grid_block(N, bs_rows);
        if (bs_rblk < 1) bs_rblk = 1;
        if (!cu_row_pitch(BS, ng, bs_rows, &bs_ld)) return RAD_E_STRIDE;
    }

    const bool as_e8m0 = AS->data && (as_dt == RAD_E8M0 || as_dt == RAD_U8);
    const bool is_mxfp8 = (G == 32) && (bs_rblk == 1) && (bs_dt == RAD_E8M0 || bs_dt == RAD_U8);
    const bool is_ocp_mxfp8 = is_mxfp8 && as_e8m0 && (a_grp == 32);
    const bool tc_fp8_ok = (G == 128) && (a_grp == 128) && !as_e8m0 &&
                           (bs_dt == RAD_F32 || bs_dt == RAD_BF16 || bs_dt == RAD_F16);
    cudaStream_t cs = (cudaStream_t)stream;
    const int cc = device_cc();
#if defined(CU_HAVE_BW_TC) || defined(CU_HAVE_SM120A) || defined(CU_HAVE_SM121A)
    /* Architecture-locked sm_120a / sm_121a cubins match exact SM; unlisted/future SMs fall
     * cleanly through to PTX-JITtable cu_ada_tc below. */
    if (is_ocp_mxfp8 && cu_bw_tc_supported(cc) &&
        cu_bw_launch_gemm_mxfp8_ocp(cs, (const uint8_t*)A->data, (const uint8_t*)AS->data,
                                    (const uint8_t*)B->data, (const uint8_t*)BS->data,
                                    (uint16_t*)Y->data, (int)M, (int)N, (int)K,
                                    (int)a_ld, (int)b_ld, (int)y_ld, (int)as_ld, (int)bs_ld)) {
        return cudaGetLastError() == cudaSuccess ? RAD_OK : RAD_E_DEVICE;
    }
    if (is_mxfp8 && !as_e8m0 && cu_bw_tc_supported(cc) &&
        cu_bw_launch_gemm_mxfp8a8(cs, (const uint8_t*)A->data, (const float*)AS->data, (int)a_grp,
                                  (const uint8_t*)B->data, (const uint8_t*)BS->data,
                                  (uint16_t*)Y->data, (int)M, (int)N, (int)K,
                                  (int)a_ld, (int)b_ld, (int)y_ld, (int)as_ld, (int)bs_ld)) {
        return cudaGetLastError() == cudaSuccess ? RAD_OK : RAD_E_DEVICE;
    }
    if (tc_fp8_ok && cu_bw_tc_supported(cc) &&
        cu_bw_launch_gemm_fp8a8(cs, (const uint8_t*)A->data, (const float*)AS->data,
                                (const uint8_t*)B->data, BS->data, bs_dt, bs_rblk,
                                (uint16_t*)Y->data, (int)M, (int)N, (int)K, (int)G,
                                (int)a_ld, (int)b_ld, (int)y_ld, (int)as_ld, (int)bs_ld)) {
        return cudaGetLastError() == cudaSuccess ? RAD_OK : RAD_E_DEVICE;
    }
#endif
#ifdef CU_HAVE_SM89
    if (is_mxfp8 && cc >= 89 &&
        cu_ada_launch_gemm_mxfp8a8(cs, (const uint8_t*)A->data, AS->data, as_dt, (int)a_grp,
                                   (const uint8_t*)B->data, (const uint8_t*)BS->data,
                                   (uint16_t*)Y->data, (int)M, (int)N, (int)K,
                                   (int)a_ld, (int)b_ld, (int)y_ld, (int)as_ld, (int)bs_ld)) {
        return cudaGetLastError() == cudaSuccess ? RAD_OK : RAD_E_DEVICE;
    }
    if (tc_fp8_ok && cc >= 89 &&
        cu_ada_launch_gemm_fp8a8(cs, (const uint8_t*)A->data, (const float*)AS->data,
                                 (const uint8_t*)B->data, BS->data, bs_dt, bs_rblk,
                                 (uint16_t*)Y->data, (int)M, (int)N, (int)K, (int)G,
                                 (int)a_ld, (int)b_ld, (int)y_ld, (int)as_ld, (int)bs_ld)) {
        return cudaGetLastError() == cudaSuccess ? RAD_OK : RAD_E_DEVICE;
    }
#endif
#ifdef CU_HAVE_SM80
    if (is_mxfp8 && cc >= 80 &&
        cu_amp_launch_gemm_mxfp8a8(cs, (const uint8_t*)A->data, AS->data, as_dt, (int)a_grp,
                                   (const uint8_t*)B->data, (const uint8_t*)BS->data,
                                   (uint16_t*)Y->data, (int)M, (int)N, (int)K,
                                   (int)a_ld, (int)b_ld, (int)y_ld, (int)as_ld, (int)bs_ld)) {
        return cudaGetLastError() == cudaSuccess ? RAD_OK : RAD_E_DEVICE;
    }
    if (tc_fp8_ok && cc >= 80 &&
        cu_amp_launch_gemm_fp8a8(cs, (const uint8_t*)A->data, (const float*)AS->data,
                                 (const uint8_t*)B->data, BS->data, bs_dt, bs_rblk,
                                 (uint16_t*)Y->data, (int)M, (int)N, (int)K, (int)G,
                                 (int)a_ld, (int)b_ld, (int)y_ld, (int)as_ld, (int)bs_ld)) {
        return cudaGetLastError() == cudaSuccess ? RAD_OK : RAD_E_DEVICE;
    }
#endif
    if (M <= 16) {
        const unsigned grid = (unsigned)((N + 15) / 16);
        if (M == 1)
            gemm_fp8_decode_kernel<1><<<grid, 128, 0, cs>>>(
                (const uint8_t*)A->data, AS->data, as_dt, (const uint8_t*)B->data,
                BS->data, bs_dt, bs_rblk, (uint16_t*)Y->data, (int)M, (int)N, (int)K, (int)G,
                (int)a_grp, (int)a_ld, (int)b_ld, (int)y_ld, (int)as_ld, (int)bs_ld);
        else if (M <= 4)
            gemm_fp8_decode_kernel<4><<<grid, 128, 0, cs>>>(
                (const uint8_t*)A->data, AS->data, as_dt, (const uint8_t*)B->data,
                BS->data, bs_dt, bs_rblk, (uint16_t*)Y->data, (int)M, (int)N, (int)K, (int)G,
                (int)a_grp, (int)a_ld, (int)b_ld, (int)y_ld, (int)as_ld, (int)bs_ld);
        else if (M <= 8)
            gemm_fp8_decode_kernel<8><<<grid, 128, 0, cs>>>(
                (const uint8_t*)A->data, AS->data, as_dt, (const uint8_t*)B->data,
                BS->data, bs_dt, bs_rblk, (uint16_t*)Y->data, (int)M, (int)N, (int)K, (int)G,
                (int)a_grp, (int)a_ld, (int)b_ld, (int)y_ld, (int)as_ld, (int)bs_ld);
        else
            gemm_fp8_decode_kernel<16><<<grid, 128, 0, cs>>>(
                (const uint8_t*)A->data, AS->data, as_dt, (const uint8_t*)B->data,
                BS->data, bs_dt, bs_rblk, (uint16_t*)Y->data, (int)M, (int)N, (int)K, (int)G,
                (int)a_grp, (int)a_ld, (int)b_ld, (int)y_ld, (int)as_ld, (int)bs_ld);
    } else {
        const dim3 grid((unsigned)((N + 31) / 32), (unsigned)((M + 31) / 32));
        const dim3 blk(16, 16);
        gemm_fp8_tile32_kernel<<<grid, blk, 0, cs>>>(
            (const uint8_t*)A->data, AS->data, as_dt, (const uint8_t*)B->data,
            BS->data, bs_dt, bs_rblk, (uint16_t*)Y->data, (int)M, (int)N, (int)K, (int)G,
            (int)a_grp, (int)a_ld, (int)b_ld, (int)y_ld, (int)as_ld, (int)bs_ld);
    }
    return cudaGetLastError() == cudaSuccess ? RAD_OK : RAD_E_DEVICE;
}

extern "C" int cu_rad_gemm_mxfp4a8(const RadArgs* a, RadStream stream) {
    if (!a || !a->t || a->n_t < 5) return RAD_E_INVAL;
    const RadTensor *A = &a->t[0], *AS = &a->t[1], *B = &a->t[2], *BS = &a->t[3], *Y = &a->t[4];
    if (!A->data || !B->data || !BS->data || !Y->data) return RAD_E_INVAL;
    if (cu_opt(a, 5)) return RAD_E_UNSUPPORTED;
    if ((A->dtype != RAD_F8E4M3 && A->dtype != RAD_BF16) || B->dtype != RAD_FP4E2M1 ||
        (BS->dtype != RAD_U8 && BS->dtype != RAD_E8M0) || Y->dtype != RAD_BF16)
        return RAD_E_DTYPE;

    const int64_t K = cu_geti_or(a, "K", B->rank >= 2 ? B->shape[B->rank - 1] : 0);
    const int64_t N = cu_geti_or(a, "N", B->rank >= 2 ? B->shape[B->rank - 2] : 0);
    if (K <= 0 || N <= 0 || (K % 32) != 0) return RAD_E_SHAPE;
    const int64_t M = cu_numel(Y) / N;
    if (M <= 0 || cu_numel(B) < N * K) return RAD_E_SHAPE;

    const int64_t pb1 = cu_geti_or(a, "pb1", 0), pb2 = cu_geti_or(a, "pb2", 0);
    const int64_t e1 = pb1 > 0 ? (pb1 < N ? pb1 : N) : N;
    const int64_t e2 = pb2 > 0 ? (pb2 < N ? (pb2 > e1 ? pb2 : e1) : N) : N;
    const int64_t bound[4] = { 0, e1, e2, N };
    const int64_t parts = e2 < N ? 3 : (e1 < N ? 2 : 1);

    const int64_t acols = parts * K;
    int64_t a_ld = 0, y_ld = 0, bs_ld = 0;
    if (!cu_row_pitch(A, acols, M, &a_ld) || !cu_row_pitch(Y, N, M, &y_ld) ||
        !cu_row_pitch(BS, K / 32, N, &bs_ld))
        return RAD_E_STRIDE;

    int64_t as_ld = 0;
    int a_grp = (int)K;
    int64_t as_part = 0;
    if (AS->data) {
        if (AS->dtype != RAD_F32) return RAD_E_DTYPE;
        const int64_t as_cols = AS->rank >= 2 ? AS->shape[AS->rank - 1] : (cu_numel(AS) / M);
        if (as_cols <= 0 || (as_cols % parts) != 0) return RAD_E_SHAPE;
        as_part = as_cols / parts;
        if ((K % as_part) != 0) return RAD_E_SHAPE;
        a_grp = (int)(K / as_part);
        if (!cu_row_pitch(AS, as_cols, M, &as_ld)) return RAD_E_STRIDE;
    }

    const int64_t b_row_bytes = K / 2;
    const size_t a_eb = A->dtype == RAD_F8E4M3 ? 1 : 2;
    cudaStream_t cs = (cudaStream_t)stream;
    const int cc = device_cc();

    for (int p = 0; p < 3; ++p) {
        const int64_t n0 = bound[p], n1 = bound[p + 1];
        if (n1 <= n0) continue;
        const int64_t pn = n1 - n0;
        const void* a_ptr = (const uint8_t*)A->data + (size_t)p * K * a_eb;
        const float* as_ptr = AS->data ? ((const float*)AS->data + (size_t)p * as_part) : nullptr;
        const uint8_t* b_ptr = (const uint8_t*)B->data + (size_t)n0 * b_row_bytes;
        const uint8_t* bs_ptr = (const uint8_t*)BS->data + (size_t)n0 * bs_ld;
        uint16_t* y_ptr = (uint16_t*)Y->data + (size_t)n0;
#if defined(CU_HAVE_BW_TC) || defined(CU_HAVE_SM120A) || defined(CU_HAVE_SM121A)
        if (cu_bw_tc_supported(cc) &&
            cu_bw_launch_gemm_mxfp4a8(cs, a_ptr, A->dtype, as_ptr, a_grp, b_ptr, bs_ptr, y_ptr,
                                      (int)M, (int)pn, (int)K, (int)a_ld, (int)b_row_bytes,
                                      (int)y_ld, (int)as_ld, (int)bs_ld)) {
            continue;
        }
#endif
#ifdef CU_HAVE_SM89
        if (cc >= 89 &&
            cu_ada_launch_gemm_mxfp4a8(cs, a_ptr, A->dtype, as_ptr, a_grp, b_ptr, bs_ptr, y_ptr,
                                       (int)M, (int)pn, (int)K, (int)a_ld, (int)b_row_bytes,
                                       (int)y_ld, (int)as_ld, (int)bs_ld)) {
            continue;
        }
#endif
#ifdef CU_HAVE_SM80
        if (cc >= 80 &&
            cu_amp_launch_gemm_mxfp4a8(cs, a_ptr, A->dtype, as_ptr, a_grp, b_ptr, bs_ptr, y_ptr,
                                       (int)M, (int)pn, (int)K, (int)a_ld, (int)b_row_bytes,
                                       (int)y_ld, (int)as_ld, (int)bs_ld)) {
            continue;
        }
#endif
        const unsigned gy = (unsigned)(M < 65535 ? M : 65535);
        const dim3 grid((unsigned)((pn + 15) / 16), gy);
        gemm_mxfp4_kernel<<<grid, 128, 0, cs>>>(
            a_ptr, A->dtype, as_ptr, a_grp, b_ptr, bs_ptr, y_ptr,
            (int)M, (int)pn, (int)K, (int)a_ld, (int)b_row_bytes, (int)y_ld, (int)as_ld, (int)bs_ld);
    }
    return cudaGetLastError() == cudaSuccess ? RAD_OK : RAD_E_DEVICE;
}

/* Universal sm_80+ NVFP4 BF16 Tensor Core prefill kernel (64x64 tile, BK=64 = 4x group-16 blocks).
 * Both E2M1 weights and E4M3 activations convert EXACTLY into BF16; mma.sync.m16n8k16.f32.bf16
 * has K=16 matching NVFP4's exact block-16 scale granularity! Serves Ampere, Ada, Hopper,
 * Datacenter Blackwell sm_100, and A=BF16 NVFP4 on sm_120/sm_121. */
namespace {

[[maybe_unused]] __device__ __forceinline__ void nvfp4_mma_bf16(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#else
    (void)d0; (void)d1; (void)d2; (void)d3; (void)a0; (void)a1; (void)a2; (void)a3; (void)b0; (void)b1;
#endif
}

template <bool A_FP8>
__global__ __launch_bounds__(128, 4) void gemm_nvfp4_tc_m16n8k16_kernel(
    const void* __restrict__ A, const float* __restrict__ AS, int a_grp,
    const uint8_t* __restrict__ B, const float* __restrict__ BS, uint16_t* __restrict__ Y,
    int M, int N, int K, int a_ld, int b_row_bytes, int y_ld, int as_ld, int bs_ld) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    __shared__ __align__(16) uint16_t sA[64][68];
    __shared__ __align__(16) uint16_t sB[64][68];
    __shared__ float sAS[4][64];
    __shared__ float sBS[4][64];

    const int tid   = (int)threadIdx.x;
    const int warp  = tid >> 5;
    const int lane  = tid & 31;
    const int gid   = lane >> 2;
    const int tid_g = lane & 3;
    const int wy    = warp >> 1;  /* 0..1 -> 32 M-rows (2x m16) */
    const int wx    = warp & 1;   /* 0..1 -> 32 N-cols (4x n8) */

    const int m0    = (int)blockIdx.y * 64;
    const int n0    = (int)blockIdx.x * 64;
    const int m_lim = (M - m0 < 64) ? (M - m0) : 64;

    float acc[2][4][4];
#pragma unroll
    for (int mt = 0; mt < 2; ++mt)
#pragma unroll
        for (int nt = 0; nt < 4; ++nt)
#pragma unroll
            for (int c = 0; c < 4; ++c) acc[mt][nt][c] = 0.0f;

    /* 128 threads load 64x64 elems = 32 elems/thread -> 4 iterations of 8 elems. */
    const int r_sub = tid >> 3;         /* 0..15 */
    const int c_8   = (tid & 7) << 3;   /* 0,8,16,...,56 */

    for (int k0 = 0; k0 < K; k0 += 64) {
        const int g0 = k0 >> 4;
#pragma unroll
        for (int r0 = 0; r0 < 64; r0 += 16) {
            const int r  = r0 + r_sub;
            const int gm = m0 + r;
            if constexpr (A_FP8) {
                uint16_t tmp[8] = { 0, 0, 0, 0, 0, 0, 0, 0 };
                if (gm < M) {
                    const uint8_t* ap = reinterpret_cast<const uint8_t*>(A) + (size_t)gm * a_ld + k0 + c_8;
#pragma unroll
                    for (int i = 0; i < 8; ++i) tmp[i] = f32_to_bf16(e4m3_to_f32(ap[i]));
                }
#pragma unroll
                for (int i = 0; i < 8; ++i) sA[r][c_8 + i] = tmp[i];
            } else {
                uint16_t tmp[8] = { 0, 0, 0, 0, 0, 0, 0, 0 };
                if (gm < M) {
                    const uint16_t* ap = reinterpret_cast<const uint16_t*>(A) + (size_t)gm * a_ld + k0 + c_8;
#pragma unroll
                    for (int i = 0; i < 8; ++i) tmp[i] = ap[i];
                }
#pragma unroll
                for (int i = 0; i < 8; ++i) sA[r][c_8 + i] = tmp[i];
            }
        }
#pragma unroll
        for (int r0 = 0; r0 < 64; r0 += 16) {
            const int r  = r0 + r_sub;
            const int gn = n0 + r;
            uint16_t tmp[8] = { 0, 0, 0, 0, 0, 0, 0, 0 };
            if (gn < N) {
                const uint32_t pk = *reinterpret_cast<const uint32_t*>(
                    B + (size_t)gn * b_row_bytes + (size_t)(k0 >> 1) + (c_8 >> 1));
#pragma unroll
                for (int i = 0; i < 8; ++i)
                    tmp[i] = f32_to_bf16(e2m1_to_f32((pk >> (4 * i)) & 0xFu));
            }
#pragma unroll
            for (int i = 0; i < 8; ++i) sB[r][c_8 + i] = tmp[i];
        }
        /* Load 4x64 = 256 scales across 128 threads (2 per thread). */
        for (int idx = tid; idx < 256; idx += 128) {
            const int sg = idx >> 6;
            const int r  = idx & 63;
            const int gm = m0 + r;
            const int gn = n0 + r;
            sAS[sg][r] = (gm < M && AS) ? AS[(size_t)gm * as_ld + (k0 + sg * 16) / a_grp] : 1.0f;
            sBS[sg][r] = (gn < N) ? BS[(size_t)gn * bs_ld + g0 + sg] : 0.0f;
        }
        __syncthreads();

#pragma unroll
        for (int sg = 0; sg < 4; ++sg) {
            const int kd = sg * 16;
            uint32_t a0[2], a1[2], a2[2], a3[2];
#pragma unroll
            for (int mt = 0; mt < 2; ++mt) {
                const int mr0 = wy * 32 + mt * 16 + gid;
                const int mr1 = mr0 + 8;
                a0[mt] = *reinterpret_cast<const uint32_t*>(&sA[mr0][kd + 2 * tid_g]);
                a1[mt] = *reinterpret_cast<const uint32_t*>(&sA[mr1][kd + 2 * tid_g]);
                a2[mt] = *reinterpret_cast<const uint32_t*>(&sA[mr0][kd + 8 + 2 * tid_g]);
                a3[mt] = *reinterpret_cast<const uint32_t*>(&sA[mr1][kd + 8 + 2 * tid_g]);
            }
#pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                const int nr = wx * 32 + nt * 8 + gid;
                const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sB[nr][kd + 2 * tid_g]);
                const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sB[nr][kd + 8 + 2 * tid_g]);
                const int nc0 = wx * 32 + nt * 8 + 2 * tid_g;
                const float sb0 = sBS[sg][nc0];
                const float sb1 = sBS[sg][nc0 + 1];
#pragma unroll
                for (int mt = 0; mt < 2; ++mt) {
                    const int mr0 = wy * 32 + mt * 16 + gid;
                    const float sa0 = sAS[sg][mr0];
                    const float sa1 = sAS[sg][mr0 + 8];
                    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
                    nvfp4_mma_bf16(d0, d1, d2, d3, a0[mt], a1[mt], a2[mt], a3[mt], b0, b1);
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
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            const int nc0 = n0 + wx * 32 + nt * 8 + 2 * tid_g;
            const int nc1 = nc0 + 1;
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
#endif
}

}  // namespace

extern "C" int cu_rad_gemm_nvfp4a8(const RadArgs* a, RadStream stream) {
    if (!a || !a->t || a->n_t < 5) return RAD_E_INVAL;
    const RadTensor *A = &a->t[0], *AS = &a->t[1], *B = &a->t[2], *BS = &a->t[3], *Y = &a->t[4];
    if (!A->data || !B->data || !BS->data || !Y->data) return RAD_E_INVAL;
    if (cu_opt(a, 5)) return RAD_E_UNSUPPORTED;
    if ((A->dtype != RAD_F8E4M3 && A->dtype != RAD_BF16) || B->dtype != RAD_FP4E2M1 ||
        BS->dtype != RAD_F32 || Y->dtype != RAD_BF16)
        return RAD_E_DTYPE;

    const int64_t K = cu_geti_or(a, "K", B->rank >= 2 ? B->shape[B->rank - 1] : 0);
    const int64_t N = cu_geti_or(a, "N", B->rank >= 2 ? B->shape[B->rank - 2] : 0);
    if (K <= 0 || N <= 0 || (K % 16) != 0) return RAD_E_SHAPE;
    const int64_t M = cu_numel(Y) / N;
    if (M <= 0 || cu_numel(B) < N * K) return RAD_E_SHAPE;

    const int64_t pb1 = cu_geti_or(a, "pb1", 0), pb2 = cu_geti_or(a, "pb2", 0);
    const int64_t e1 = pb1 > 0 ? (pb1 < N ? pb1 : N) : N;
    const int64_t e2 = pb2 > 0 ? (pb2 < N ? (pb2 > e1 ? pb2 : e1) : N) : N;
    const int64_t bound[4] = { 0, e1, e2, N };
    const int64_t parts = e2 < N ? 3 : (e1 < N ? 2 : 1);

    const int64_t acols = parts * K;
    int64_t a_ld = 0, y_ld = 0, bs_ld = 0;
    if (!cu_row_pitch(A, acols, M, &a_ld) || !cu_row_pitch(Y, N, M, &y_ld) ||
        !cu_row_pitch(BS, K / 16, N, &bs_ld))
        return RAD_E_STRIDE;

    int64_t as_ld = 0;
    int a_grp = (int)K;
    int64_t as_part = 0;
    if (AS->data) {
        if (AS->dtype != RAD_F32) return RAD_E_DTYPE;
        const int64_t as_cols = AS->rank >= 2 ? AS->shape[AS->rank - 1] : (cu_numel(AS) / M);
        if (as_cols <= 0 || (as_cols % parts) != 0) return RAD_E_SHAPE;
        as_part = as_cols / parts;
        if ((K % as_part) != 0) return RAD_E_SHAPE;
        a_grp = (int)(K / as_part);
        if (!cu_row_pitch(AS, as_cols, M, &as_ld)) return RAD_E_STRIDE;
    }

    const int64_t b_row_bytes = K / 2;
    const size_t a_eb = A->dtype == RAD_F8E4M3 ? 1 : 2;
    cudaStream_t cs = (cudaStream_t)stream;
    const int cc = device_cc();

    for (int p = 0; p < 3; ++p) {
        const int64_t n0 = bound[p], n1 = bound[p + 1];
        if (n1 <= n0) continue;
        const int64_t pn = n1 - n0;
        const void* a_ptr = (const uint8_t*)A->data + (size_t)p * K * a_eb;
        const float* as_ptr = AS->data ? ((const float*)AS->data + (size_t)p * as_part) : nullptr;
        const uint8_t* b_ptr = (const uint8_t*)B->data + (size_t)n0 * b_row_bytes;
        const float* bs_ptr = (const float*)BS->data + (size_t)n0 * bs_ld;
        uint16_t* y_ptr = (uint16_t*)Y->data + (size_t)n0;

#if defined(CU_HAVE_BW_TC) || defined(CU_HAVE_SM120A) || defined(CU_HAVE_SM121A)
        if (A->dtype == RAD_F8E4M3 && cu_bw_tc_supported(cc) &&
            cu_bw_launch_gemm_nvfp4a8(cs, (const uint8_t*)a_ptr, as_ptr, a_grp, b_ptr, bs_ptr,
                                      y_ptr, (int)M, (int)pn, (int)K, (int)a_ld,
                                      (int)b_row_bytes, (int)y_ld, (int)as_ld, (int)bs_ld)) {
            continue;
        }
#endif
        if (M > 16 && cc >= 80 && (K & 63) == 0 && (b_row_bytes & 3) == 0 &&
            (((uintptr_t)b_ptr & 3u) == 0u) && (!AS->data || (a_grp >= 16 && (a_grp & 15) == 0)) &&
            kernel_ptx_ok((const void*)gemm_nvfp4_tc_m16n8k16_kernel<false>, 80)) {
            const dim3 grid((unsigned)((pn + 63) / 64), (unsigned)((M + 63) / 64));
            if (A->dtype == RAD_F8E4M3)
                gemm_nvfp4_tc_m16n8k16_kernel<true><<<grid, 128, 0, cs>>>(
                    a_ptr, as_ptr, a_grp, b_ptr, bs_ptr, y_ptr,
                    (int)M, (int)pn, (int)K, (int)a_ld, (int)b_row_bytes,
                    (int)y_ld, (int)as_ld, (int)bs_ld);
            else
                gemm_nvfp4_tc_m16n8k16_kernel<false><<<grid, 128, 0, cs>>>(
                    a_ptr, as_ptr, a_grp, b_ptr, bs_ptr, y_ptr,
                    (int)M, (int)pn, (int)K, (int)a_ld, (int)b_row_bytes,
                    (int)y_ld, (int)as_ld, (int)bs_ld);
            continue;
        }

        const bool b_aln16 = (((uintptr_t)b_ptr & 15u) == 0u) && ((b_row_bytes & 15) == 0);
        const bool a_aln16 = (A->dtype == RAD_F8E4M3)
            ? ((((uintptr_t)a_ptr & 15u) == 0u) && ((a_ld & 15) == 0))
            : ((((uintptr_t)a_ptr & 15u) == 0u) && ((a_ld & 7) == 0));
        if (M <= 16 && (K & 31) == 0 && b_aln16 && a_aln16 && (!AS->data || (a_grp >= 16 && (a_grp & 15) == 0))) {
            const dim3 grid((unsigned)((pn + 3) / 4));
#define CU_NV4_DEC(MT, FP8)                                                                         \
    launch_pdl(gemm_nvfp4_decode_wpr_kernel<MT, FP8>, grid, dim3(128), 0, cs,                       \
               a_ptr, as_ptr, a_grp, b_ptr, bs_ptr, y_ptr, (int)M, (int)pn, (int)K,                 \
               (int)a_ld, (int)b_row_bytes, (int)y_ld, (int)as_ld, (int)bs_ld)
            if (A->dtype == RAD_F8E4M3) {
                if (M == 1)      CU_NV4_DEC(1, true);
                else if (M <= 4) CU_NV4_DEC(4, true);
                else if (M <= 8) CU_NV4_DEC(8, true);
                else             CU_NV4_DEC(16, true);
            } else {
                if (M == 1)      CU_NV4_DEC(1, false);
                else if (M <= 4) CU_NV4_DEC(4, false);
                else if (M <= 8) CU_NV4_DEC(8, false);
                else             CU_NV4_DEC(16, false);
            }
#undef CU_NV4_DEC
            continue;
        }
        const unsigned gy = (unsigned)(M < 65535 ? M : 65535);
        const dim3 grid((unsigned)((pn + 15) / 16), gy);
        gemm_nvfp4_kernel<<<grid, 128, 0, cs>>>(
            a_ptr, A->dtype, as_ptr, a_grp, b_ptr, bs_ptr, y_ptr,
            (int)M, (int)pn, (int)K, (int)a_ld, (int)b_row_bytes, (int)y_ld, (int)as_ld, (int)bs_ld);
    }
    return cudaGetLastError() == cudaSuccess ? RAD_OK : RAD_E_DEVICE;
}

/* ================================================================== w4a16_asym & w4a8i8_asym
 * 4-bit unsigned asymmetric weights (`u4` packed [N, K/2], low nibble = even k, high nibble =
 * odd k) with packed uint32 `b_scale` [N, K/128] holding `(uint32_t)scale_f16 | (zero_u16 << 16)`.
 * Used by vLLM AWQ, GPTQ (sym/asym), compressed-tensors W4A16, and ParoQuant int4. */
namespace {

__device__ __forceinline__ float ld_a_f16_narrow(const uint16_t* p, bool a_bf16) {
    if (a_bf16) return f16_to_f32(f32_to_f16(bf16_to_f32(*p)));
    return f16_to_f32(*p);
}

[[maybe_unused]] __device__ __forceinline__ uint32_t narrow_bf16x2_to_f16x2(uint32_t u) {
    const float f0 = bf16_to_f32((uint16_t)(u & 0xFFFFu));
    const float f1 = bf16_to_f32((uint16_t)(u >> 16));
    return (uint32_t)f32_to_f16(f0) | ((uint32_t)f32_to_f16(f1) << 16);
}

[[maybe_unused]] __device__ __forceinline__ void q_mma_f16(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#else
    (void)d0; (void)d1; (void)d2; (void)d3; (void)a0; (void)a1; (void)a2; (void)a3; (void)b0; (void)b1;
#endif
}

[[maybe_unused]] __device__ __forceinline__ uint32_t q_u4x2_to_f16x2_subz(uint8_t byte, uint32_t h2_1024z) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const uint32_t magic = 0x64006400u | (uint32_t)(byte & 0x0Fu) | ((uint32_t)(byte >> 4) << 16);
    uint32_t out;
    asm("sub.f16x2 %0, %1, %2;" : "=r"(out) : "r"(magic), "r"(h2_1024z));
    return out;
#else
    (void)byte; (void)h2_1024z; return 0u;
#endif
}

[[maybe_unused]] __device__ __forceinline__ uint32_t q_u4x4_to_i8x4(uint16_t u) {
    const uint32_t lo = (uint32_t)u & 0x0F0Fu;
    const uint32_t hi = ((uint32_t)u >> 4) & 0x0F0Fu;
    return __byte_perm(lo, hi, 0x5140u);
}

[[maybe_unused]] __device__ __forceinline__ int q_sw32(int r, int c16) { return r * 32 + (c16 ^ ((r & 4) << 2)); }
[[maybe_unused]] __device__ __forceinline__ int q_sw64(int r, int c16) { return r * 64 + (c16 ^ ((r & 3) << 4)); }

/* Decode arm (M <= 16): 4 warps = 128 threads -> 16 rows/block (8 lanes/row).
 * Each lane processes 16 elements (8 packed bytes) per step -> 8 lanes = 128 elements = 1 group.
 * Direct L1-cached A loads (ZERO SMEM, ZERO __syncthreads() in K loop -> ~4x faster at M=4..16!). */
template <int MT, bool A_BF16>
__global__ __launch_bounds__(128) void gemm_w4a16_asym_decode_kernel(
    const uint16_t* __restrict__ A, const uint8_t* __restrict__ B,
    const uint32_t* __restrict__ BS, uint16_t* __restrict__ Y,
    int M, int N, int K, int a_ld, int b_ld, int y_ld, int bs_ld) {
    constexpr int kKL = 8;
    constexpr int kRowsWave = kWave / kKL;  /* 4 */
    constexpr int kRowsBlk  = 4 * kRowsWave; /* 16 */

    const int tid  = (int)threadIdx.x;
    const int lane = tid & 31;
    const int wave = tid >> 5;
    const int wr   = lane / kKL;
    const int kl   = lane & (kKL - 1);

    const int n = (int)blockIdx.x * kRowsBlk + wave * kRowsWave + wr;
    const bool live = n < N;
    const uint8_t*  b_row  = live ? (B + (size_t)n * b_ld) : B;
    const uint32_t* bs_row = live ? (BS + (size_t)n * bs_ld) : BS;

    uint2 pre_b = make_uint2(0u, 0u);
    if (live && K > 0)
        pre_b = *reinterpret_cast<const uint2*>(b_row + kl * 8);
    pdl_wait();

    float acc[MT];
#pragma unroll
    for (int m = 0; m < MT; ++m) acc[m] = 0.0f;

    const int ng = K / 128;
    for (int g = 0; g < ng; ++g) {
        const uint32_t sz = live ? bs_row[g] : 0u;
        const float sb = f16_to_f32((uint16_t)(sz & 0xFFFFu));
        const float zf = (float)(sz >> 16);

        uint2 pk;
        if (live) {
            pk = (g == 0) ? pre_b : *reinterpret_cast<const uint2*>(b_row + (size_t)g * 64 + kl * 8);
        } else {
            pk = make_uint2(0u, 0u);
        }

        float wv[16];
        const uint32_t w0 = pk.x, w1 = pk.y;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            wv[i]     = (float)((w0 >> (4 * i)) & 0xFu) - zf;
            wv[i + 8] = (float)((w1 >> (4 * i)) & 0xFu) - zf;
        }

        const size_t k_off = (size_t)g * 128 + kl * 16;
#pragma unroll
        for (int m = 0; m < MT; ++m) {
            float sub = 0.0f;
            if (live && m < M) {
                const uint16_t* ap = A + (size_t)m * a_ld + k_off;
#pragma unroll
                for (int i = 0; i < 16; ++i)
                    sub = fmaf(ld_a_f16_narrow(ap + i, A_BF16), wv[i], sub);
            }
            sub = xor_sum<kKL>(sub);
            if (live && kl == 0 && m < M) acc[m] = fmaf(sub, sb, acc[m]);
        }
    }

    if (live && kl == 0) {
#pragma unroll
        for (int m = 0; m < MT; ++m)
            if (m < M) Y[(size_t)m * y_ld + n] = f32_to_bf16(acc[m]);
    }
    pdl_launch_dependents();
}

/* Prefill FP16 Tensor Core arm for w4a16_asym (sm_80+, M > 16):
 *   - 128x64 output tile, 8 warps (256 threads, 4x2 warp grid: 32x32 = 2x4 m16n8k16 per warp)
 *   - BK = 64 (2 stages = 1 full 128-element group), 2-stage double-buffered SMEM, 1 barrier/stage
 *   - 37,376 B SMEM (36.5 KiB -> 2 CTAs/SM on Ampere, Ada, Hopper, and Blackwell!)
 *   - Fast magic-bias u4->f16x2 register dequant (sub.f16x2, 0 bank conflicts via q_sw32) */
struct W4A16TcSmem {
    uint16_t sA[2][128 * 64];  /* 32,768 B (128B rows, q_sw128 -> ldmatrix.x4!) */
    uint8_t  sB[2][64 * 32];   /*  4,096 B (32B rows, q_sw32 -> 0 bank conflicts!) */
    uint32_t sBS[2][64];       /*    512 B -> 37,376 B (36.5 KiB -> 2 CTAs/SM!) */
};

template <bool A_BF16>
__global__ __launch_bounds__(256, 2) void gemm_w4a16_asym_tc128_kernel(
    const uint16_t* __restrict__ A, const uint8_t* __restrict__ B,
    const uint32_t* __restrict__ BS, uint16_t* __restrict__ Y,
    int M, int N, int K, int a_ld, int b_ld, int y_ld, int bs_ld) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    extern __shared__ uint8_t sm_raw[];
    W4A16TcSmem* sm = reinterpret_cast<W4A16TcSmem*>(sm_raw);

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
    const int nstages = K >> 6; /* BK = 64 */

    float acc[2][4][4];
#pragma unroll
    for (int mt = 0; mt < 2; ++mt)
#pragma unroll
        for (int nt = 0; nt < 4; ++nt)
#pragma unroll
            for (int c = 0; c < 4; ++c) acc[mt][nt][c] = 0.0f;

    float sub[2][4][4];

    const int r_sub  = tid >> 3;        /* 0..31 */
    const int c_16   = (tid & 7) << 4;  /* byte offset 0,16..112 within 128B row */
    const int c_u16  = (tid & 7) << 3;  /* u16 element offset 0,8..56 within 64-elem row */
    const int br_sub = tid >> 1;        /* 0..63 for tid < 128 */
    const int bc_16  = (tid & 1) << 4;  /* 0 or 16 bytes within 32B row */
    const int gn_b   = n0 + br_sub;
    const int gn_sc  = n0 + (tid - 128);
    const bool live_bs = (tid >= 128 && tid < 192) && (gn_sc < N);

    auto issue_stage = [&](int st, int stage) {
        const int k0 = stage << 6;
        const int kb = k0 >> 1;
        if constexpr (!A_BF16) {
            uint8_t* dstA = reinterpret_cast<uint8_t*>(sm->sA[st]);
#pragma unroll
            for (int r0 = 0; r0 < 128; r0 += 32) {
                const int r = r0 + r_sub;
                const int gm = m0 + r;
                q_cp_async16(dstA + q_sw128(r, c_16),
                             (gm < M) ? (const void*)(A + (size_t)gm * a_ld + k0 + c_u16) : (const void*)A,
                             gm < M);
            }
        } else {
            uint8_t* dstA = reinterpret_cast<uint8_t*>(sm->sA[st]);
#pragma unroll
            for (int r0 = 0; r0 < 128; r0 += 32) {
                const int r = r0 + r_sub;
                const int gm = m0 + r;
                uint4 v = make_uint4(0u, 0u, 0u, 0u);
                if (gm < M) {
                    const uint4 raw = *reinterpret_cast<const uint4*>(A + (size_t)gm * a_ld + k0 + c_u16);
                    v.x = narrow_bf16x2_to_f16x2(raw.x);
                    v.y = narrow_bf16x2_to_f16x2(raw.y);
                    v.z = narrow_bf16x2_to_f16x2(raw.z);
                    v.w = narrow_bf16x2_to_f16x2(raw.w);
                }
                *reinterpret_cast<uint4*>(dstA + q_sw128(r, c_16)) = v;
            }
        }
        if (tid < 128) {
            q_cp_async16(sm->sB[st] + q_sw32(br_sub, bc_16),
                         (gn_b < N) ? (const void*)(B + (size_t)gn_b * b_ld + kb + bc_16) : (const void*)B,
                         gn_b < N);
        }
        q_cp_commit();
    };

    issue_stage(0, 0);
    uint32_t pref_bs = live_bs ? BS[(size_t)gn_sc * bs_ld] : 0u;

    uint32_t h2_1024z[4];
    float sb0[4], sb1[4];

    for (int stage = 0; stage < nstages; ++stage) {
        const int st = stage & 1;
        q_cp_wait<0>();
        if (st == 0 && tid >= 128 && tid < 192) sm->sBS[(stage >> 1) & 1][tid - 128] = pref_bs;
        __syncthreads();

        if (stage + 1 < nstages) {
            issue_stage(st ^ 1, stage + 1);
            if (st == 1 && live_bs) pref_bs = BS[(size_t)gn_sc * bs_ld + ((stage + 1) >> 1)];
        }

        if (st == 0) {
            const int bst = (stage >> 1) & 1;
#pragma unroll
            for (int mt = 0; mt < 2; ++mt)
#pragma unroll
                for (int nt = 0; nt < 4; ++nt)
#pragma unroll
                    for (int c = 0; c < 4; ++c) sub[mt][nt][c] = 0.0f;
#pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                const uint32_t sz_b = sm->sBS[bst][wx * 32 + nt * 8 + gid];
                const uint32_t zv = sz_b >> 16;
                const uint32_t h_z = 0x6400u + zv;
                h2_1024z[nt] = h_z | (h_z << 16);
                const uint32_t sz0 = sm->sBS[bst][wx * 32 + nt * 8 + 2 * tid_g];
                const uint32_t sz1 = sm->sBS[bst][wx * 32 + nt * 8 + 2 * tid_g + 1];
                sb0[nt] = f16_to_f32((uint16_t)(sz0 & 0xFFFFu));
                sb1[nt] = f16_to_f32((uint16_t)(sz1 & 0xFFFFu));
            }
        }

        const uint8_t* sA_bytes = reinterpret_cast<const uint8_t*>(sm->sA[st]);
#pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            const int a_col_b = ks * 32;
            uint32_t a0[2], a1[2], a2[2], a3[2];
#pragma unroll
            for (int mt = 0; mt < 2; ++mt) {
                const int ar = wy * 32 + mt * 16 + (lane & 15);
                const int ac = a_col_b + ((lane >> 4) << 4);
                q_ldsm4(a0[mt], a1[mt], a2[mt], a3[mt], q_smem_addr(sA_bytes + q_sw128(ar, ac)));
            }
            const int b_c16 = (ks >> 1) << 4;
            const int b_off = ((ks & 1) << 3) + tid_g;
#pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                const int br = wx * 32 + nt * 8 + gid;
                const uint8_t* bp = sm->sB[st] + q_sw32(br, b_c16) + b_off;
                const uint32_t b0 = q_u4x2_to_f16x2_subz(bp[0], h2_1024z[nt]);
                const uint32_t b1 = q_u4x2_to_f16x2_subz(bp[4], h2_1024z[nt]);
#pragma unroll
                for (int mt = 0; mt < 2; ++mt) {
                    q_mma_f16(sub[mt][nt][0], sub[mt][nt][1], sub[mt][nt][2], sub[mt][nt][3],
                              a0[mt], a1[mt], a2[mt], a3[mt], b0, b1);
                }
            }
        }

        if (st == 1) {
#pragma unroll
            for (int mt = 0; mt < 2; ++mt) {
#pragma unroll
                for (int nt = 0; nt < 4; ++nt) {
                    acc[mt][nt][0] = fmaf(sub[mt][nt][0], sb0[nt], acc[mt][nt][0]);
                    acc[mt][nt][1] = fmaf(sub[mt][nt][1], sb1[nt], acc[mt][nt][1]);
                    acc[mt][nt][2] = fmaf(sub[mt][nt][2], sb0[nt], acc[mt][nt][2]);
                    acc[mt][nt][3] = fmaf(sub[mt][nt][3], sb1[nt], acc[mt][nt][3]);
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
                        (uint32_t)f32_to_bf16(acc[mt][nt][0]) | ((uint32_t)f32_to_bf16(acc[mt][nt][1]) << 16);
                if (mr1 < m_lim)
                    *reinterpret_cast<uint32_t*>(Y + (size_t)(m0 + mr1) * y_ld + nc0) =
                        (uint32_t)f32_to_bf16(acc[mt][nt][2]) | ((uint32_t)f32_to_bf16(acc[mt][nt][3]) << 16);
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

/* Prefill tiled arm for w4a16_asym (M > 16): 32x32 output tile, 16x16 threads. */
template <bool A_BF16>
__global__ __launch_bounds__(256) void gemm_w4a16_asym_tile32_kernel(
    const uint16_t* __restrict__ A, const uint8_t* __restrict__ B,
    const uint32_t* __restrict__ BS, uint16_t* __restrict__ Y,
    int M, int N, int K, int a_ld, int b_ld, int y_ld, int bs_ld) {
    __shared__ float sA[32][33];
    __shared__ float sB[32][33];

    const int tx = (int)threadIdx.x;  /* 0..15 */
    const int ty = (int)threadIdx.y;  /* 0..15 */
    const int m0 = (int)blockIdx.y * 32;
    const int n0 = (int)blockIdx.x * 32;

    float acc[2][2] = { { 0.0f, 0.0f }, { 0.0f, 0.0f } };
    const int ng = K / 128;

    for (int g = 0; g < ng; ++g) {
        float sub[2][2] = { { 0.0f, 0.0f }, { 0.0f, 0.0f } };
        for (int tk = 0; tk < 128; tk += 32) {
            const int k0 = g * 128 + tk;
            for (int r = ty; r < 32; r += 16) {
                const int gm = m0 + r;
                for (int c = tx; c < 32; c += 16) {
                    sA[r][c] = (gm < M)
                        ? ld_a_f16_narrow(A + (size_t)gm * a_ld + k0 + c, A_BF16)
                        : 0.0f;
                }
            }
            for (int r = ty; r < 32; r += 16) {
                const int gn = n0 + r;
                const uint32_t sz = (gn < N) ? BS[(size_t)gn * bs_ld + g] : 0u;
                const float zf = (float)(sz >> 16);
                for (int c = tx; c < 16; c += 16) {
                    if (gn < N) {
                        const uint8_t byte = B[(size_t)gn * b_ld + (k0 >> 1) + c];
                        sB[r][2 * c + 0] = (float)(byte & 0xFu) - zf;
                        sB[r][2 * c + 1] = (float)(byte >> 4) - zf;
                    } else {
                        sB[r][2 * c + 0] = 0.0f;
                        sB[r][2 * c + 1] = 0.0f;
                    }
                }
            }
            __syncthreads();
#pragma unroll
            for (int k = 0; k < 32; ++k) {
                const float a0 = sA[ty][k], a1 = sA[ty + 16][k];
                const float b0 = sB[tx][k], b1 = sB[tx + 16][k];
                sub[0][0] = fmaf(a0, b0, sub[0][0]);
                sub[0][1] = fmaf(a0, b1, sub[0][1]);
                sub[1][0] = fmaf(a1, b0, sub[1][0]);
                sub[1][1] = fmaf(a1, b1, sub[1][1]);
            }
            __syncthreads();
        }
        const int gn0 = n0 + tx, gn1 = n0 + tx + 16;
        const float sb0 = (gn0 < N) ? f16_to_f32((uint16_t)(BS[(size_t)gn0 * bs_ld + g] & 0xFFFFu)) : 0.0f;
        const float sb1 = (gn1 < N) ? f16_to_f32((uint16_t)(BS[(size_t)gn1 * bs_ld + g] & 0xFFFFu)) : 0.0f;
        acc[0][0] = fmaf(sub[0][0], sb0, acc[0][0]);
        acc[0][1] = fmaf(sub[0][1], sb1, acc[0][1]);
        acc[1][0] = fmaf(sub[1][0], sb0, acc[1][0]);
        acc[1][1] = fmaf(sub[1][1], sb1, acc[1][1]);
    }

    for (int dm = 0; dm < 2; ++dm) {
        const int gm = m0 + ty + dm * 16;
        if (gm >= M) continue;
        for (int dn = 0; dn < 2; ++dn) {
            const int gn = n0 + tx + dn * 16;
            if (gn < N) Y[(size_t)gm * y_ld + gn] = f32_to_bf16(acc[dm][dn]);
        }
    }
}

/* Unpack 8 nibbles in uint32_t `u` (elem 0..7 from LSB) into two i8x4 words for __dp4a:
 *   q0 holds [n0, n1, n2, n3] in bytes 0..3; q1 holds [n4, n5, n6, n7] in bytes 0..3.
 * Since each nibble is 0..15 (< 128), it is a valid non-negative signed int8 for __dp4a! */
__device__ __forceinline__ void unpack_u4x8_to_i8x4(uint32_t u, uint32_t& q0, uint32_t& q1) {
    q0 = ((u >>  0) & 0x0Fu) |
         (((u >>  4) & 0x0Fu) << 8) |
         (((u >>  8) & 0x0Fu) << 16) |
         (((u >> 12) & 0x0Fu) << 24);
    q1 = ((u >> 16) & 0x0Fu) |
         (((u >> 20) & 0x0Fu) << 8) |
         (((u >> 24) & 0x0Fu) << 16) |
         (((u >> 28) & 0x0Fu) << 24);
}

/* w4a8i8_asym decode arm (M <= 16): exact integer __dp4a dot product per 128-group:
 *   sum_k a_k * (q_k - z) = sum(a_k * q_k) - z * sum(a_k). */
template <int MT>
__global__ __launch_bounds__(128) void gemm_w4a8i8_asym_decode_kernel(
    const int8_t* __restrict__ A, const float* __restrict__ AS,
    const uint8_t* __restrict__ B, const uint32_t* __restrict__ BS,
    uint16_t* __restrict__ Y, int M, int N, int K,
    int a_ld, int b_ld, int y_ld, int as_ld, int bs_ld) {
    constexpr int kKL = 8;
    constexpr int kRowsWave = kWave / kKL;  /* 4 */
    constexpr int kRowsBlk  = 4 * kRowsWave; /* 16 */

    __shared__ __align__(16) uint32_t sA[MT][32];

    const int tid  = (int)threadIdx.x;
    const int lane = tid & 31;
    const int wave = tid >> 5;
    const int wr   = lane / kKL;
    const int kl   = lane & (kKL - 1);

    const int n = (int)blockIdx.x * kRowsBlk + wave * kRowsWave + wr;
    const bool live = n < N;
    const uint8_t*  b_row  = live ? (B + (size_t)n * b_ld) : B;
    const uint32_t* bs_row = live ? (BS + (size_t)n * bs_ld) : BS;

    uint2 pre_b = make_uint2(0u, 0u);
    if (live && K > 0) pre_b = *reinterpret_cast<const uint2*>(b_row + kl * 8);
    pdl_wait();

    float acc[MT];
#pragma unroll
    for (int m = 0; m < MT; ++m) acc[m] = 0.0f;

    const int ng = K / 128;
    for (int g = 0; g < ng; ++g) {
        const uint32_t sz = live ? bs_row[g] : 0u;
        const float sb = f16_to_f32((uint16_t)(sz & 0xFFFFu));
        const int32_t zv = (int32_t)(sz >> 16);

        uint2 pk = live ? ((g == 0) ? pre_b : *reinterpret_cast<const uint2*>(b_row + (size_t)g * 64 + kl * 8))
                        : make_uint2(0u, 0u);
        uint32_t bq[4];
        unpack_u4x8_to_i8x4(pk.x, bq[0], bq[1]);
        unpack_u4x8_to_i8x4(pk.y, bq[2], bq[3]);

        if constexpr (MT == 1) {
            int32_t dot = 0, asum = 0;
            if (live) {
                const uint4 av = *reinterpret_cast<const uint4*>(A + (size_t)g * 128 + kl * 16);
                dot  = dp4a((int)av.x, (int)bq[0], dot);
                dot  = dp4a((int)av.y, (int)bq[1], dot);
                dot  = dp4a((int)av.z, (int)bq[2], dot);
                dot  = dp4a((int)av.w, (int)bq[3], dot);
                asum = dp4a((int)av.x, 0x01010101, asum);
                asum = dp4a((int)av.y, 0x01010101, asum);
                asum = dp4a((int)av.z, 0x01010101, asum);
                asum = dp4a((int)av.w, 0x01010101, asum);
            }
            const int32_t sub = i32_xor_sum<kKL>(dot) - zv * i32_xor_sum<kKL>(asum);
            if (live && kl == 0) acc[0] += (float)sub * AS[g] * sb;
        } else {
            for (int idx = tid; idx < MT * 8; idx += 128) {
                const int m = idx >> 3;
                const int c = idx & 7;
                const int rr = m < M ? m : (M - 1);
                const uint4 av = *reinterpret_cast<const uint4*>(A + (size_t)rr * a_ld + (size_t)g * 128 + c * 16);
                *reinterpret_cast<uint4*>(&sA[m][c * 4]) = av;
            }
            __syncthreads();

            int32_t dot[MT], asum[MT];
#pragma unroll
            for (int m = 0; m < MT; ++m) { dot[m] = 0; asum[m] = 0; }
            if (live) {
                const int w0 = kl * 4;
#pragma unroll
                for (int m = 0; m < MT; ++m) {
                    const uint4 av = *reinterpret_cast<const uint4*>(&sA[m][w0]);
                    dot[m]  = dp4a((int)av.x, (int)bq[0], dot[m]);
                    dot[m]  = dp4a((int)av.y, (int)bq[1], dot[m]);
                    dot[m]  = dp4a((int)av.z, (int)bq[2], dot[m]);
                    dot[m]  = dp4a((int)av.w, (int)bq[3], dot[m]);
                    asum[m] = dp4a((int)av.x, 0x01010101, asum[m]);
                    asum[m] = dp4a((int)av.y, 0x01010101, asum[m]);
                    asum[m] = dp4a((int)av.z, 0x01010101, asum[m]);
                    asum[m] = dp4a((int)av.w, 0x01010101, asum[m]);
                }
            }
#pragma unroll
            for (int m = 0; m < MT; ++m) {
                const int32_t sub = i32_xor_sum<kKL>(dot[m]) - zv * i32_xor_sum<kKL>(asum[m]);
                if (live && kl == 0 && m < M)
                    acc[m] += (float)sub * AS[(size_t)m * as_ld + g] * sb;
            }
            __syncthreads();
        }
    }

    if (live && kl == 0) {
#pragma unroll
        for (int m = 0; m < MT; ++m)
            if (m < M) Y[(size_t)m * y_ld + n] = f32_to_bf16(acc[m]);
    }
    pdl_launch_dependents();
}

/* w4a8i8_asym INT8 Tensor Core prefill arm (sm_80+, M > 16):
 *   - 128x64 output tile, 8 warps (256 threads, 4x2 warp grid: 32x32 = 2x4 m16n8k32.s8 per warp)
 *   - BK = 128 (1 full 128-group per stage), 2-stage cp.async, 1 barrier/stage
 *   - 42,496 B SMEM (41.5 KiB -> 2 CTAs/SM on Ampere, Ada, Hopper, and Blackwell!)
 *   - Exact in-register row-sum(A) via dp4a on ldmatrix.x4 fragments + 2-step warp XOR sum! */
struct W4A8TcSmem {
    uint8_t  sA[2][128 * 128];  /* 32,768 B (XOR-128B swizzle) */
    uint8_t  sB[2][64 * 64];    /*  8,192 B (XOR-64B swizzle) */
    float    sAS[2][128];       /*  1,024 B */
    uint32_t sBS[2][64];        /*    512 B -> 42,496 B (41.5 KiB -> 2 CTAs/SM!) */
};

__global__ __launch_bounds__(256, 2) void gemm_w4a8i8_asym_tc128_kernel(
    const int8_t* __restrict__ A, const float* __restrict__ AS,
    const uint8_t* __restrict__ B, const uint32_t* __restrict__ BS,
    uint16_t* __restrict__ Y, int M, int N, int K,
    int a_ld, int b_ld, int y_ld, int as_ld, int bs_ld) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    extern __shared__ uint8_t sm_raw[];
    W4A8TcSmem* sm = reinterpret_cast<W4A8TcSmem*>(sm_raw);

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
    const int ng = K >> 7;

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
    const int gn_b   = n0 + br_sub;
    const int gm_sc  = m0 + tid;
    const int gn_sc  = n0 + (tid - 128);
    const bool live_as = (tid < 128) && (gm_sc < M);
    const bool live_bs = (tid >= 128 && tid < 192) && (gn_sc < N);

    auto issue_stage = [&](int st, int g) {
        const int k0 = g << 7;
        const int kb = k0 >> 1;
#pragma unroll
        for (int r0 = 0; r0 < 128; r0 += 32) {
            const int r = r0 + r_sub;
            const int gm = m0 + r;
            q_cp_async16(sm->sA[st] + q_sw128(r, c_16),
                         (gm < M) ? (const void*)(A + (size_t)gm * a_ld + k0 + c_16) : (const void*)A,
                         gm < M);
        }
        q_cp_async16(sm->sB[st] + q_sw64(br_sub, bc_16),
                     (gn_b < N) ? (const void*)(B + (size_t)gn_b * b_ld + kb + bc_16) : (const void*)B,
                     gn_b < N);
        q_cp_commit();
    };

    issue_stage(0, 0);
    float    pref_as = live_as ? AS[(size_t)gm_sc * as_ld] : 0.0f;
    uint32_t pref_bs = live_bs ? BS[(size_t)gn_sc * bs_ld] : 0u;

    for (int g = 0; g < ng; ++g) {
        const int st = g & 1;
        q_cp_wait<0>();
        if (tid < 128) sm->sAS[st][tid] = pref_as;
        else if (tid < 192) sm->sBS[st][tid - 128] = pref_bs;
        __syncthreads();

        if (g + 1 < ng) {
            issue_stage(st ^ 1, g + 1);
            if (live_as) pref_as = AS[(size_t)gm_sc * as_ld + (g + 1)];
            if (live_bs) pref_bs = BS[(size_t)gn_sc * bs_ld + (g + 1)];
        }

        int32_t sub[2][4][4];
#pragma unroll
        for (int mt = 0; mt < 2; ++mt)
#pragma unroll
            for (int nt = 0; nt < 4; ++nt)
#pragma unroll
                for (int c = 0; c < 4; ++c) sub[mt][nt][c] = 0;

        int32_t asum0[2] = { 0, 0 };
        int32_t asum1[2] = { 0, 0 };

#pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            const int k_byte = ks * 32;
            uint32_t a0[2], a1[2], a2[2], a3[2];
#pragma unroll
            for (int mt = 0; mt < 2; ++mt) {
                const int ar = wy * 32 + mt * 16 + (lane & 15);
                const int ac = k_byte + ((lane >> 4) << 4);
                q_ldsm4(a0[mt], a1[mt], a2[mt], a3[mt], q_smem_addr(sm->sA[st] + q_sw128(ar, ac)));
                asum0[mt] = dp4a((int)a0[mt], 0x01010101, dp4a((int)a2[mt], 0x01010101, asum0[mt]));
                asum1[mt] = dp4a((int)a1[mt], 0x01010101, dp4a((int)a3[mt], 0x01010101, asum1[mt]));
            }
            const int bc = ks << 4;
#pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                const int br = wx * 32 + nt * 8 + gid;
                const uint8_t* bp = sm->sB[st] + q_sw64(br, bc);
                const uint16_t u0 = *reinterpret_cast<const uint16_t*>(bp + tid_g * 2);
                const uint16_t u1 = *reinterpret_cast<const uint16_t*>(bp + 8 + tid_g * 2);
                const uint32_t b0 = q_u4x4_to_i8x4(u0);
                const uint32_t b1 = q_u4x4_to_i8x4(u1);
#pragma unroll
                for (int mt = 0; mt < 2; ++mt) {
                    q_mma_s8(sub[mt][nt][0], sub[mt][nt][1], sub[mt][nt][2], sub[mt][nt][3],
                             a0[mt], a1[mt], a2[mt], a3[mt], b0, b1);
                }
            }
        }

#pragma unroll
        for (int mt = 0; mt < 2; ++mt) {
            asum0[mt] += __shfl_xor_sync(0xFFFFFFFFu, asum0[mt], 1);
            asum0[mt] += __shfl_xor_sync(0xFFFFFFFFu, asum0[mt], 2);
            asum1[mt] += __shfl_xor_sync(0xFFFFFFFFu, asum1[mt], 1);
            asum1[mt] += __shfl_xor_sync(0xFFFFFFFFu, asum1[mt], 2);
        }

        float sb0[4], sb1[4];
        int32_t zv0[4], zv1[4];
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            const uint32_t sz0 = sm->sBS[st][wx * 32 + nt * 8 + 2 * tid_g];
            const uint32_t sz1 = sm->sBS[st][wx * 32 + nt * 8 + 2 * tid_g + 1];
            sb0[nt] = f16_to_f32((uint16_t)(sz0 & 0xFFFFu));
            zv0[nt] = (int32_t)(sz0 >> 16);
            sb1[nt] = f16_to_f32((uint16_t)(sz1 & 0xFFFFu));
            zv1[nt] = (int32_t)(sz1 >> 16);
        }

#pragma unroll
        for (int mt = 0; mt < 2; ++mt) {
            const float sa0 = sm->sAS[st][wy * 32 + mt * 16 + gid];
            const float sa1 = sm->sAS[st][wy * 32 + mt * 16 + gid + 8];
#pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                acc[mt][nt][0] = fmaf((float)(sub[mt][nt][0] - zv0[nt] * asum0[mt]) * sa0, sb0[nt], acc[mt][nt][0]);
                acc[mt][nt][1] = fmaf((float)(sub[mt][nt][1] - zv1[nt] * asum0[mt]) * sa0, sb1[nt], acc[mt][nt][1]);
                acc[mt][nt][2] = fmaf((float)(sub[mt][nt][2] - zv0[nt] * asum1[mt]) * sa1, sb0[nt], acc[mt][nt][2]);
                acc[mt][nt][3] = fmaf((float)(sub[mt][nt][3] - zv1[nt] * asum1[mt]) * sa1, sb1[nt], acc[mt][nt][3]);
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
                        (uint32_t)f32_to_bf16(acc[mt][nt][0]) | ((uint32_t)f32_to_bf16(acc[mt][nt][1]) << 16);
                if (mr1 < m_lim)
                    *reinterpret_cast<uint32_t*>(Y + (size_t)(m0 + mr1) * y_ld + nc0) =
                        (uint32_t)f32_to_bf16(acc[mt][nt][2]) | ((uint32_t)f32_to_bf16(acc[mt][nt][3]) << 16);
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

/* w4a8i8_asym tiled prefill arm (M > 16): 64x64 output tile, 256 threads (16x16), __dp4a. */
__global__ __launch_bounds__(256) void gemm_w4a8i8_asym_tile64_kernel(
    const int8_t* __restrict__ A, const float* __restrict__ AS,
    const uint8_t* __restrict__ B, const uint32_t* __restrict__ BS,
    uint16_t* __restrict__ Y, int M, int N, int K,
    int a_ld, int b_ld, int y_ld, int as_ld, int bs_ld) {
    /* Tile 64 rows of M x 64 rows of N over full 128-element groups (32 int32 words). */
    __shared__ uint32_t sA[64][33];
    __shared__ uint32_t sB[64][33];
    __shared__ int32_t  sAsum[64];

    const int tid = (int)threadIdx.x;
    const int tx = tid & 15;  /* 0..15 -> 4 cols of N (strided by 16) */
    const int ty = tid >> 4;  /* 0..15 -> 4 rows of M (strided by 16) */
    const int m0 = (int)blockIdx.y * 64;
    const int n0 = (int)blockIdx.x * 64;

    float acc[4][4];
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
        for (int j = 0; j < 4; ++j) acc[i][j] = 0.0f;

    const int ng = K / 128;
    for (int g = 0; g < ng; ++g) {
        /* Load sA [64][32] words (128 bytes/row) and compute per-row sum(a) in registers/SMEM. */
        for (int idx = tid; idx < 64 * 32; idx += 256) {
            const int r = idx >> 5;
            const int w = idx & 31;
            const int gm = m0 + r;
            uint32_t val = 0u;
            if (gm < M)
                val = *reinterpret_cast<const uint32_t*>(A + (size_t)gm * a_ld + (size_t)g * 128 + w * 4);
            sA[r][w] = val;
        }
        /* Load & unpack sB [64][32] words from packed u4 [64][64 bytes]. */
        for (int idx = tid; idx < 64 * 16; idx += 256) {
            const int r = idx >> 4;
            const int u = idx & 15;
            const int gn = n0 + r;
            uint32_t q0 = 0u, q1 = 0u;
            if (gn < N) {
                const uint32_t pk = *reinterpret_cast<const uint32_t*>(B + (size_t)gn * b_ld + (size_t)g * 64 + u * 4);
                unpack_u4x8_to_i8x4(pk, q0, q1);
            }
            sB[r][2 * u + 0] = q0;
            sB[r][2 * u + 1] = q1;
        }
        __syncthreads();

        /* Compute sAsum[r] = sum_{k=0..127} A[m0+r, k] using 64 threads (4 threads/row or 1/row). */
        if (tid < 64) {
            int32_t s = 0;
#pragma unroll
            for (int w = 0; w < 32; ++w) s = dp4a((int)sA[tid][w], 0x01010101, s);
            sAsum[tid] = s;
        }
        __syncthreads();

        int32_t dot[4][4];
#pragma unroll
        for (int i = 0; i < 4; ++i)
#pragma unroll
            for (int j = 0; j < 4; ++j) dot[i][j] = 0;

#pragma unroll
        for (int w = 0; w < 32; ++w) {
            int av[4], bv[4];
#pragma unroll
            for (int i = 0; i < 4; ++i) av[i] = (int)sA[ty + i * 16][w];
#pragma unroll
            for (int j = 0; j < 4; ++j) bv[j] = (int)sB[tx + j * 16][w];
#pragma unroll
            for (int i = 0; i < 4; ++i)
#pragma unroll
                for (int j = 0; j < 4; ++j)
                    dot[i][j] = dp4a(av[i], bv[j], dot[i][j]);
        }

        float sa[4], sb[4];
        int32_t asum[4], zv[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int gm = m0 + ty + i * 16;
            sa[i] = (gm < M) ? AS[(size_t)gm * as_ld + g] : 0.0f;
            asum[i] = sAsum[ty + i * 16];
        }
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int gn = n0 + tx + j * 16;
            const uint32_t sz = (gn < N) ? BS[(size_t)gn * bs_ld + g] : 0u;
            sb[j] = f16_to_f32((uint16_t)(sz & 0xFFFFu));
            zv[j] = (int32_t)(sz >> 16);
        }
#pragma unroll
        for (int i = 0; i < 4; ++i)
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int32_t sub = dot[i][j] - zv[j] * asum[i];
                acc[i][j] += (float)sub * sa[i] * sb[j];
            }
        __syncthreads();
    }

#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int gm = m0 + ty + i * 16;
        if (gm >= M) continue;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int gn = n0 + tx + j * 16;
            if (gn < N) Y[(size_t)gm * y_ld + gn] = f32_to_bf16(acc[i][j]);
        }
    }
}

}  // namespace

extern "C" int cu_rad_gemm_w4a16_asym(const RadArgs* a, RadStream stream) {
    if (!a || !a->t || a->n_t < 5) return RAD_E_INVAL;
    const RadTensor *A = &a->t[0], *B = &a->t[2], *BS = &a->t[3], *Y = &a->t[4];
    if (!A->data || !B->data || !BS->data || !Y->data) return RAD_E_INVAL;
    if (cu_opt(a, 5) || cu_opt(a, 6)) return RAD_E_UNSUPPORTED;
    if ((A->dtype != RAD_BF16 && A->dtype != RAD_F16) || B->dtype != RAD_U4 ||
        BS->dtype != RAD_U32 || Y->dtype != RAD_BF16)
        return RAD_E_DTYPE;

    const int64_t G = cu_geti_or(a, "group", 128);
    const int64_t K = cu_geti_or(a, "K", B->rank >= 2 ? B->shape[B->rank - 1] : 0);
    const int64_t N = cu_geti_or(a, "N", B->rank >= 2 ? B->shape[B->rank - 2] : 0);
    if (G != 128 || K <= 0 || N <= 0 || (K % 128) != 0) return RAD_E_SHAPE;
    const int64_t M = cu_numel(Y) / N;
    if (M <= 0 || cu_numel(B) < N * K) return RAD_E_SHAPE;

    const int64_t pb1 = cu_geti_or(a, "pb1", 0), pb2 = cu_geti_or(a, "pb2", 0);
    const int64_t e1 = pb1 > 0 ? (pb1 < N ? pb1 : N) : N;
    const int64_t e2 = pb2 > 0 ? (pb2 < N ? (pb2 > e1 ? pb2 : e1) : N) : N;
    const int64_t bound[4] = { 0, e1, e2, N };
    const int64_t parts = e2 < N ? 3 : (e1 < N ? 2 : 1);
    const int64_t acols = parts * K;

    int64_t a_ld = 0, y_ld = 0, bs_ld = 0;
    if (!cu_row_pitch(A, acols, M, &a_ld) || !cu_row_pitch(Y, N, M, &y_ld) ||
        !cu_row_pitch(BS, K / 128, N, &bs_ld))
        return RAD_E_STRIDE;

    const int64_t b_row_bytes = K / 2;
    const bool a_bf16 = A->dtype == RAD_BF16;
    cudaStream_t cs = (cudaStream_t)stream;

    for (int p = 0; p < 3; ++p) {
        const int64_t n0 = bound[p], n1 = bound[p + 1];
        if (n1 <= n0) continue;
        const int64_t pn = n1 - n0;
        const uint16_t* a_ptr = (const uint16_t*)A->data + (size_t)p * K;
        const uint8_t*  b_ptr = (const uint8_t*)B->data + (size_t)n0 * b_row_bytes;
        const uint32_t* bs_ptr = (const uint32_t*)BS->data + (size_t)n0 * bs_ld;
        uint16_t* y_ptr = (uint16_t*)Y->data + (size_t)n0;
        const bool b_aln8 = (((uintptr_t)b_ptr & 7u) == 0u) && ((b_row_bytes & 7) == 0);
        const bool ab_aln16 = (((uintptr_t)a_ptr & 15u) == 0u) && ((a_ld & 7) == 0) &&
                              (((uintptr_t)b_ptr & 15u) == 0u) && ((b_row_bytes & 15) == 0);
        if (M <= 16 && b_aln8) {
            const unsigned grid = (unsigned)((pn + 15) / 16);
#define CU_W4A16_DEC(MT, BF)                                                                        \
    launch_pdl(gemm_w4a16_asym_decode_kernel<MT, BF>, dim3(grid), dim3(128), 0, cs,                 \
               a_ptr, b_ptr, bs_ptr, y_ptr, (int)M, (int)pn, (int)K,                                \
               (int)a_ld, (int)b_row_bytes, (int)y_ld, (int)bs_ld)
            if (a_bf16) {
                if (M == 1)      CU_W4A16_DEC(1, true);
                else if (M <= 4) CU_W4A16_DEC(4, true);
                else if (M <= 8) CU_W4A16_DEC(8, true);
                else             CU_W4A16_DEC(16, true);
            } else {
                if (M == 1)      CU_W4A16_DEC(1, false);
                else if (M <= 4) CU_W4A16_DEC(4, false);
                else if (M <= 8) CU_W4A16_DEC(8, false);
                else             CU_W4A16_DEC(16, false);
            }
#undef CU_W4A16_DEC
        } else if (device_cc() >= 80 && ab_aln16) {
            const unsigned grid = (unsigned)(((M + 127) / 128) * ((pn + 63) / 64));
            if (a_bf16)
                gemm_w4a16_asym_tc128_kernel<true><<<grid, 256, sizeof(W4A16TcSmem), cs>>>(
                    a_ptr, b_ptr, bs_ptr, y_ptr, (int)M, (int)pn, (int)K,
                    (int)a_ld, (int)b_row_bytes, (int)y_ld, (int)bs_ld);
            else
                gemm_w4a16_asym_tc128_kernel<false><<<grid, 256, sizeof(W4A16TcSmem), cs>>>(
                    a_ptr, b_ptr, bs_ptr, y_ptr, (int)M, (int)pn, (int)K,
                    (int)a_ld, (int)b_row_bytes, (int)y_ld, (int)bs_ld);
        } else {
            const dim3 grid((unsigned)((pn + 31) / 32), (unsigned)((M + 31) / 32));
            const dim3 blk(16, 16);
            if (a_bf16)
                gemm_w4a16_asym_tile32_kernel<true><<<grid, blk, 0, cs>>>(
                    a_ptr, b_ptr, bs_ptr, y_ptr, (int)M, (int)pn, (int)K,
                    (int)a_ld, (int)b_row_bytes, (int)y_ld, (int)bs_ld);
            else
                gemm_w4a16_asym_tile32_kernel<false><<<grid, blk, 0, cs>>>(
                    a_ptr, b_ptr, bs_ptr, y_ptr, (int)M, (int)pn, (int)K,
                    (int)a_ld, (int)b_row_bytes, (int)y_ld, (int)bs_ld);
        }
    }
    return cudaGetLastError() == cudaSuccess ? RAD_OK : RAD_E_DEVICE;
}

extern "C" int cu_rad_gemm_w4a8i8_asym(const RadArgs* a, RadStream stream) {
    if (!a || !a->t || a->n_t < 5) return RAD_E_INVAL;
    const RadTensor *A = &a->t[0], *AS = &a->t[1], *B = &a->t[2], *BS = &a->t[3], *Y = &a->t[4];
    if (!A->data || !AS->data || !B->data || !BS->data || !Y->data) return RAD_E_INVAL;
    if (cu_opt(a, 5) || cu_opt(a, 6)) return RAD_E_UNSUPPORTED;
    if (A->dtype != RAD_I8 || AS->dtype != RAD_F32 || B->dtype != RAD_U4 ||
        BS->dtype != RAD_U32 || Y->dtype != RAD_BF16)
        return RAD_E_DTYPE;

    const int64_t G = cu_geti_or(a, "group", 128);
    const int64_t K = cu_geti_or(a, "K", B->rank >= 2 ? B->shape[B->rank - 1] : 0);
    const int64_t N = cu_geti_or(a, "N", B->rank >= 2 ? B->shape[B->rank - 2] : 0);
    if (G != 128 || K <= 0 || N <= 0 || (K % 128) != 0) return RAD_E_SHAPE;
    const int64_t M = cu_numel(Y) / N;
    if (M <= 0 || cu_numel(B) < N * K) return RAD_E_SHAPE;

    const int64_t pb1 = cu_geti_or(a, "pb1", 0), pb2 = cu_geti_or(a, "pb2", 0);
    const int64_t e1 = pb1 > 0 ? (pb1 < N ? pb1 : N) : N;
    const int64_t e2 = pb2 > 0 ? (pb2 < N ? (pb2 > e1 ? pb2 : e1) : N) : N;
    const int64_t bound[4] = { 0, e1, e2, N };
    const int64_t parts = e2 < N ? 3 : (e1 < N ? 2 : 1);
    const int64_t acols = parts * K;
    const int64_t ng = K / 128;

    int64_t a_ld = 0, as_ld = 0, y_ld = 0, bs_ld = 0;
    if (!cu_row_pitch(A, acols, M, &a_ld) || !cu_row_pitch(AS, parts * ng, M, &as_ld) ||
        !cu_row_pitch(Y, N, M, &y_ld) || !cu_row_pitch(BS, ng, N, &bs_ld))
        return RAD_E_STRIDE;

    const int64_t b_row_bytes = K / 2;
    cudaStream_t cs = (cudaStream_t)stream;

    for (int p = 0; p < 3; ++p) {
        const int64_t n0 = bound[p], n1 = bound[p + 1];
        if (n1 <= n0) continue;
        const int64_t pn = n1 - n0;
        const int8_t*   a_ptr = (const int8_t*)A->data + (size_t)p * K;
        const float*   as_ptr = (const float*)AS->data + (size_t)p * ng;
        const uint8_t*  b_ptr = (const uint8_t*)B->data + (size_t)n0 * b_row_bytes;
        const uint32_t* bs_ptr = (const uint32_t*)BS->data + (size_t)n0 * bs_ld;
        uint16_t* y_ptr = (uint16_t*)Y->data + (size_t)n0;
        const bool ab_aln = (((uintptr_t)a_ptr & 15u) == 0u) && ((a_ld & 15) == 0) &&
                            (((uintptr_t)b_ptr & 7u) == 0u) && ((b_row_bytes & 7) == 0);
        const bool ab_aln16 = (((uintptr_t)a_ptr & 15u) == 0u) && ((a_ld & 15) == 0) &&
                              (((uintptr_t)b_ptr & 15u) == 0u) && ((b_row_bytes & 15) == 0);
        if (M <= 16 && ab_aln) {
            const unsigned grid = (unsigned)((pn + 15) / 16);
#define CU_W4A8_DEC(MT)                                                                             \
    launch_pdl(gemm_w4a8i8_asym_decode_kernel<MT>, dim3(grid), dim3(128), 0, cs,                    \
               a_ptr, as_ptr, b_ptr, bs_ptr, y_ptr, (int)M, (int)pn, (int)K,                        \
               (int)a_ld, (int)b_row_bytes, (int)y_ld, (int)as_ld, (int)bs_ld)
            if (M == 1)      CU_W4A8_DEC(1);
            else if (M <= 4) CU_W4A8_DEC(4);
            else if (M <= 8) CU_W4A8_DEC(8);
            else             CU_W4A8_DEC(16);
#undef CU_W4A8_DEC
        } else if (device_cc() >= 80 && ab_aln16) {
            const unsigned grid = (unsigned)(((M + 127) / 128) * ((pn + 63) / 64));
            gemm_w4a8i8_asym_tc128_kernel<<<grid, 256, sizeof(W4A8TcSmem), cs>>>(
                a_ptr, as_ptr, b_ptr, bs_ptr, y_ptr, (int)M, (int)pn, (int)K,
                (int)a_ld, (int)b_row_bytes, (int)y_ld, (int)as_ld, (int)bs_ld);
        } else {
            const dim3 grid((unsigned)((pn + 63) / 64), (unsigned)((M + 63) / 64));
            gemm_w4a8i8_asym_tile64_kernel<<<grid, 256, 0, cs>>>(
                a_ptr, as_ptr, b_ptr, bs_ptr, y_ptr, (int)M, (int)pn, (int)K,
                (int)a_ld, (int)b_row_bytes, (int)y_ld, (int)as_ld, (int)bs_ld);
        }
    }
    return cudaGetLastError() == cudaSuccess ? RAD_OK : RAD_E_DEVICE;
}
