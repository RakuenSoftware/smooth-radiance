// SPDX-License-Identifier: Apache-2.0
/* cu_moe.cu -- MoE grouped GEMM and fused router kernels for libcuda (sm_80+ / Blackwell).
 *
 * Implements:
 *   - moe_gemm                 (bf16 grouped GEMM, a_order token/sorted, n_expert <= 65536)
 *   - moe_gemm_q               (i8a8h, fp8a8, mxfp4a8 parity-split 2-class grouped GEMM)
 *   - router_gemm_topk_scatter (fused bf16 router GEMM + optional shared gate + softmax top-k
 *                               + stable counting sort with protect & expert_base)
 *
 * Router & expert-plan design adapted from Basalt's CUDA MoE kernels (MIT).
 */
#include "cu_ada_tc.h"
#include "cu_ampere_tc.h"
#include "cu_args.h"
#include "cu_blackwell_tc.h"
#include "cu_common.h"
#include "cu_pdl.h"
#include "cu_plugin.h"

#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>
#include <cstdlib>
#include <cstring>

namespace {

using namespace cu;

__device__ __forceinline__ void moe_mma_bf16(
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

__device__ __forceinline__ void moe_mma_s8(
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

__global__ __launch_bounds__(256) void moe_zero_tail_kernel(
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

/* ================================================================== moe_gemm BF16 TC Prefill (sm_80+)
 * Grid: ((N+127)/128, n_expert). Loops over 64-token chunks per active expert using m16n8k16.bf16. */
__global__ __launch_bounds__(256, 2) void moe_gemm_bf16_tc_kernel(
    const uint16_t* __restrict__ A, const uint16_t* __restrict__ W,
    const int32_t* __restrict__ sorted_tok, const int32_t* __restrict__ expert_off,
    uint16_t* __restrict__ Y, int T, int AR, int N, int K, int n_expert, int top_k,
    int sorted_a, int64_t a_ld, int64_t w_es, int64_t w_rs, int64_t y_ld) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const int e = (int)blockIdx.y;
    const int row_start = expert_off[e];
    const int row_end   = expert_off[e + 1];
    if (row_start >= row_end) return;

    __shared__ __align__(16) uint16_t sA[64][36];
    __shared__ __align__(16) uint16_t sW[128][36];
    __shared__ int32_t sTok[64];

    const int tid   = (int)threadIdx.x;
    const int warp  = tid >> 5;
    const int lane  = tid & 31;
    const int gid   = lane >> 2;
    const int tid_g = lane & 3;
    const int wy    = warp >> 2;
    const int wx    = warp & 3;
    const int n0    = (int)blockIdx.x * 128;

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

        for (int k0 = 0; k0 < K; k0 += 32) {
            /* Stage A[64][32] (64*32/256 = 8 elems/thread) and W[128][32] (16 elems/thread). */
            for (int idx = tid; idx < 64 * 16; idx += 256) {
                const int r = idx >> 4;
                const int c2 = (idx & 15) * 2;
                const int tok = sTok[r];
                uint16_t v0 = 0, v1 = 0;
                if (tok >= 0 && k0 + c2 < K) {
                    const uint16_t* ar = A + (int64_t)tok * a_ld + k0 + c2;
                    v0 = ar[0];
                    if (k0 + c2 + 1 < K) v1 = ar[1];
                }
                sA[r][c2] = v0; sA[r][c2 + 1] = v1;
            }
            for (int idx = tid; idx < 128 * 16; idx += 256) {
                const int r = idx >> 4;
                const int c2 = (idx & 15) * 2;
                const int col = n0 + r;
                uint16_t v0 = 0, v1 = 0;
                if (col < N && k0 + c2 < K) {
                    const uint16_t* wr = W + (int64_t)e * w_es + (int64_t)col * w_rs + k0 + c2;
                    v0 = wr[0];
                    if (k0 + c2 + 1 < K) v1 = wr[1];
                }
                sW[r][c2] = v0; sW[r][c2 + 1] = v1;
            }
            __syncthreads();

#pragma unroll
            for (int ks = 0; ks < 2; ++ks) {
                const int kd = ks * 16;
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
                    const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sW[nr][kd + 2 * tid_g]);
                    const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sW[nr][kd + 8 + 2 * tid_g]);
#pragma unroll
                    for (int mt = 0; mt < 2; ++mt) {
                        moe_mma_bf16(acc[mt][nt][0], acc[mt][nt][1], acc[mt][nt][2], acc[mt][nt][3],
                                     a0[mt], a1[mt], a2[mt], a3[mt], b0, b1);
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

/* ================================================================== moe_gemm_q i8a8h TC Prefill (sm_80+)
 * Grid: ((N+127)/128, n_expert). 64x128 tile, BK = 128, mma.sync.m16n8k32.s8. */
__global__ __launch_bounds__(256, 2) void moe_gemm_i8_tc_kernel(
    const int8_t* __restrict__ A, const float* __restrict__ AS, int a_grp,
    const int8_t* __restrict__ W0, const void* __restrict__ WS0, uint32_t ws0_dt,
    const int8_t* __restrict__ W1, const void* __restrict__ WS1, uint32_t ws1_dt,
    const int32_t* __restrict__ sorted_tok, const int32_t* __restrict__ expert_off,
    uint16_t* __restrict__ Y, int T, int AR, int N, int N0, int N1, int K0, int K1,
    int parts, int w_grp, int n_expert, int top_k, int sorted_a,
    int64_t a_ld, int64_t as_ld, int64_t w0_es, int64_t w0_rs, int64_t ws0_es, int64_t ws0_rs,
    int64_t w1_es, int64_t w1_rs, int64_t ws1_es, int64_t ws1_rs, int64_t y_ld) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const int e = (int)blockIdx.y;
    const int row_start = expert_off[e];
    const int row_end   = expert_off[e + 1];
    if (row_start >= row_end) return;

    __shared__ __align__(16) uint32_t sA[64][33];
    __shared__ __align__(16) uint32_t sW[128][33];
    __shared__ float sAS[64];
    __shared__ float sWS[128];
    __shared__ int32_t sTok[64];

    const int tid   = (int)threadIdx.x;
    const int warp  = tid >> 5;
    const int lane  = tid & 31;
    const int gid   = lane >> 2;
    const int tid_g = lane & 3;
    const int wy    = warp >> 2;
    const int wx    = warp & 3;
    const int n0    = (int)blockIdx.x * 128;

    const int odd = e & 1;
    const int ix  = e >> 1;
    const int ne  = odd ? N1 : N0;
    const int ke  = odd ? K1 : K0;
    const int fy  = N / parts;
    const int fc  = ne / parts;
    const int8_t*  W   = odd ? W1  : W0;
    const void*    WS  = odd ? WS1 : WS0;
    const uint32_t wdt = odd ? ws1_dt : ws0_dt;
    const int64_t  wes = odd ? w1_es  : w0_es;
    const int64_t  wrs = odd ? w1_rs  : w0_rs;
    const int64_t wses = odd ? ws1_es : ws0_es;
    const int64_t wsrs = odd ? ws1_rs : ws0_rs;
    const int nstages  = ke >> 7;
    const int st_per_g = w_grp >> 7;  /* 1 for 128, 2 for 256 */

    const int r_sub = tid >> 3;
    const int c_16  = (tid & 7) << 4;
    const int wc    = (tid & 7) << 2;

    auto ld_ws = [&](int wr_idx, int g) -> float {
        if (!WS) return 1.0f;
        const int64_t idx = (int64_t)ix * wses + (int64_t)wr_idx * wsrs + g;
        if (wdt == RAD_F32)  return reinterpret_cast<const float*>(WS)[idx];
        if (wdt == RAD_BF16) return bf16_to_f32(reinterpret_cast<const uint16_t*>(WS)[idx]);
        if (wdt == RAD_F16)  return f16_to_f32(reinterpret_cast<const uint16_t*>(WS)[idx]);
        return 1.0f;
    };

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
        int32_t sub[2][4][4];
#pragma unroll
        for (int mt = 0; mt < 2; ++mt)
#pragma unroll
            for (int nt = 0; nt < 4; ++nt)
#pragma unroll
                for (int c = 0; c < 4; ++c) { acc[mt][nt][c] = 0.0f; sub[mt][nt][c] = 0; }

        for (int s = 0; s < nstages; ++s) {
            const int k0 = s << 7;
#pragma unroll
            for (int r0 = 0; r0 < 64; r0 += 32) {
                const int r = r0 + r_sub;
                const int tok = sTok[r];
                uint4 v = make_uint4(0u, 0u, 0u, 0u);
                if (tok >= 0) v = *reinterpret_cast<const uint4*>(A + (int64_t)tok * a_ld + k0 + c_16);
                sA[r][wc + 0] = v.x; sA[r][wc + 1] = v.y; sA[r][wc + 2] = v.z; sA[r][wc + 3] = v.w;
            }
#pragma unroll
            for (int r0 = 0; r0 < 128; r0 += 32) {
                const int r = r0 + r_sub;
                const int col = n0 + r;
                uint4 v = make_uint4(0u, 0u, 0u, 0u);
                if (col < N) {
                    const int pp = col / fy;
                    const int jj = col - pp * fy;
                    if (jj < fc) {
                        const int wr_idx = pp * fc + jj;
                        v = *reinterpret_cast<const uint4*>(W + (int64_t)ix * wes + (int64_t)wr_idx * wrs + k0 + c_16);
                    }
                }
                sW[r][wc + 0] = v.x; sW[r][wc + 1] = v.y; sW[r][wc + 2] = v.z; sW[r][wc + 3] = v.w;
            }
            const bool fold_now = (st_per_g == 1) || ((s & 1) == 1);
            if (fold_now) {
                const int g = (st_per_g == 1) ? s : (s >> 1);
                const int g_k0 = g * w_grp;
                if (tid < 64) {
                    const int tok = sTok[tid];
                    sAS[tid] = (tok >= 0 && AS) ? AS[(int64_t)tok * as_ld + g_k0 / a_grp] : 1.0f;
                } else if (tid < 192) {
                    const int r = tid - 64;
                    const int col = n0 + r;
                    float sb = 0.0f;
                    if (col < N) {
                        const int pp = col / fy;
                        const int jj = col - pp * fy;
                        if (jj < fc) sb = ld_ws(pp * fc + jj, g);
                    }
                    sWS[r] = sb;
                }
            }
            __syncthreads();

#pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                const int kw = ks * 8;
                uint32_t a0[2], a1[2], a2[2], a3[2];
#pragma unroll
                for (int mt = 0; mt < 2; ++mt) {
                    const int mr0 = wy * 32 + mt * 16 + gid;
                    const int mr1 = mr0 + 8;
                    a0[mt] = sA[mr0][kw + tid_g];
                    a1[mt] = sA[mr1][kw + tid_g];
                    a2[mt] = sA[mr0][kw + 4 + tid_g];
                    a3[mt] = sA[mr1][kw + 4 + tid_g];
                }
#pragma unroll
                for (int nt = 0; nt < 4; ++nt) {
                    const int nr = wx * 32 + nt * 8 + gid;
                    const uint32_t b0 = sW[nr][kw + tid_g];
                    const uint32_t b1 = sW[nr][kw + 4 + tid_g];
#pragma unroll
                    for (int mt = 0; mt < 2; ++mt) {
                        moe_mma_s8(sub[mt][nt][0], sub[mt][nt][1], sub[mt][nt][2], sub[mt][nt][3],
                                   a0[mt], a1[mt], a2[mt], a3[mt], b0, b1);
                    }
                }
            }

            if (fold_now) {
#pragma unroll
                for (int mt = 0; mt < 2; ++mt) {
                    const float sa0 = sAS[wy * 32 + mt * 16 + gid];
                    const float sa1 = sAS[wy * 32 + mt * 16 + gid + 8];
#pragma unroll
                    for (int nt = 0; nt < 4; ++nt) {
                        const int nc0 = wx * 32 + nt * 8 + 2 * tid_g;
                        const float sb0 = sWS[nc0];
                        const float sb1 = sWS[nc0 + 1];
                        acc[mt][nt][0] += ((float)sub[mt][nt][0] * sa0) * sb0;
                        acc[mt][nt][1] += ((float)sub[mt][nt][1] * sa0) * sb1;
                        acc[mt][nt][2] += ((float)sub[mt][nt][2] * sa1) * sb0;
                        acc[mt][nt][3] += ((float)sub[mt][nt][3] * sa1) * sb1;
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

/* ================================================================== moe_gemm (bf16)
 * One block per (T_row, N_tile16) for decode/medium T: 128 threads = 4 warps, 4 rows/warp,
 * 8 lanes per output column walking K in parallel -> coalesced weight reads, zero wasted work
 * on empty experts. Handles both a_order="token" and "sorted", respects [row_lo, row_hi), and
 * zeroes dropped/out-of-range rows >= row_hi. */
__global__ __launch_bounds__(128) void moe_gemm_bf16_kernel(
    const uint16_t* __restrict__ A, const uint16_t* __restrict__ W,
    const int32_t* __restrict__ sorted_tok, const int32_t* __restrict__ expert_off,
    uint16_t* __restrict__ Y, int T, int AR, int N, int K, int n_expert, int top_k,
    int sorted_a, int64_t a_ld, int64_t w_es, int64_t w_rs, int64_t y_ld) {
    constexpr int kKL = 8;
    const int tid  = (int)threadIdx.x;
    const int lane = tid & 31;
    const int wave = tid >> 5;
    const int wr   = lane / kKL;
    const int kl   = lane & (kKL - 1);

    const int n = (int)blockIdx.x * 16 + wave * 4 + wr;
    pdl_wait();
    if (n >= N) {
        pdl_launch_dependents();
        return;
    }

    const int row_lo = expert_off[0];
    const int row_hi = expert_off[n_expert];

    for (int row = (int)blockIdx.y; row < T; row += (int)gridDim.y) {
        if (row < row_lo) continue;

        const int flat = sorted_tok[row];
        if (flat < 0 || row >= row_hi) {
            if (kl == 0) Y[(int64_t)row * y_ld + n] = 0;
            continue;
        }

        /* Binary search expert_off[0..n_expert] to find expert e owning `row`. */
        int lo = 0, hi = n_expert;
        while (lo + 1 < hi) {
            const int mid = (lo + hi) >> 1;
            if (expert_off[mid] <= row) lo = mid;
            else                        hi = mid;
        }
        const int e = lo;
        const int tok = sorted_a ? row : (flat / top_k);
        if (tok < 0 || tok >= AR) {
            if (kl == 0) Y[(int64_t)row * y_ld + n] = 0;
            continue;
        }

        const uint16_t* a_row = A + (int64_t)tok * a_ld;
        const uint16_t* w_row = W + (int64_t)e * w_es + (int64_t)n * w_rs;
        const bool vec8 = (((uintptr_t)a_row | (uintptr_t)w_row) & 15u) == 0u;

        float sum = 0.0f;
        int k = 0;
        if (vec8 && K >= kKL * 8) {
            for (k = kl * 8; k + 7 < K; k += kKL * 8) {
                const uint4 av = *reinterpret_cast<const uint4*>(a_row + k);
                const uint4 wv = ld_cs_u4(w_row + k);
                const uint32_t au[4] = { av.x, av.y, av.z, av.w };
                const uint32_t wu[4] = { wv.x, wv.y, wv.z, wv.w };
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    sum = fmaf(bf16_to_f32((uint16_t)(au[i] & 0xFFFFu)), bf16_to_f32((uint16_t)(wu[i] & 0xFFFFu)), sum);
                    sum = fmaf(bf16_to_f32((uint16_t)(au[i] >> 16)),     bf16_to_f32((uint16_t)(wu[i] >> 16)),     sum);
                }
            }
            const int rem_base = (K / (kKL * 8)) * (kKL * 8);
            for (int kk = rem_base + kl; kk < K; kk += kKL)
                sum = fmaf(bf16_to_f32(a_row[kk]), bf16_to_f32(w_row[kk]), sum);
        } else {
            for (k = kl * 4; k + 3 < K; k += kKL * 4) {
                sum += bf16_to_f32(a_row[k + 0]) * bf16_to_f32(w_row[k + 0]);
                sum += bf16_to_f32(a_row[k + 1]) * bf16_to_f32(w_row[k + 1]);
                sum += bf16_to_f32(a_row[k + 2]) * bf16_to_f32(w_row[k + 2]);
                sum += bf16_to_f32(a_row[k + 3]) * bf16_to_f32(w_row[k + 3]);
            }
            const int rem_base = (K / (kKL * 4)) * (kKL * 4);
            for (int kk = rem_base + kl; kk < K; kk += kKL)
                sum += bf16_to_f32(a_row[kk]) * bf16_to_f32(w_row[kk]);
        }

        sum = xor_sum<kKL>(sum);
        if (kl == 0) Y[(int64_t)row * y_ld + n] = f32_to_bf16(sum);
    }
    pdl_launch_dependents();
}

__device__ __forceinline__ void moe_e4m3x2_to_f32(uint16_t p, float& f0, float& f1) {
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

/* ================================================================== moe_gemm_q (i8a8h / fp8a8 / mxfp4a8) */
template <int MODE> /* 0 = i8a8h, 1 = fp8a8/mxfp8a8, 2 = mxfp4a8 (g32), 3 = nvfp4a8 (g16) */
__global__ __launch_bounds__(128) void moe_gemm_q_kernel(
    const void* __restrict__ A, uint32_t a_dt, const float* __restrict__ AS, int a_grp,
    const void* __restrict__ W0, const void* __restrict__ WS0, uint32_t ws0_dt, int ws0_rblk,
    const void* __restrict__ W1, const void* __restrict__ WS1, uint32_t ws1_dt, int ws1_rblk,
    const int32_t* __restrict__ sorted_tok, const int32_t* __restrict__ expert_off,
    uint16_t* __restrict__ Y, int T, int AR, int N, int N0, int N1, int K0, int K1,
    int parts, int w_grp, int n_expert, int top_k, int sorted_a,
    int64_t a_ld, int64_t as_ld, int64_t w0_es, int64_t w0_rs, int64_t ws0_es, int64_t ws0_rs,
    int64_t w1_es, int64_t w1_rs, int64_t ws1_es, int64_t ws1_rs, int64_t y_ld) {
    constexpr int kKL = 8;
    const int tid  = (int)threadIdx.x;
    const int lane = tid & 31;
    const int wave = tid >> 5;
    const int wr   = lane / kKL;
    const int kl   = lane & (kKL - 1);

    const int col = (int)blockIdx.x * 16 + wave * 4 + wr;
    pdl_wait();
    if (col >= N) {
        pdl_launch_dependents();
        return;
    }

    const int row_lo = expert_off[0];
    const int row_hi = expert_off[n_expert];

    for (int row = (int)blockIdx.y; row < T; row += (int)gridDim.y) {
        if (row < row_lo) continue;

        const int flat = sorted_tok[row];
        if (flat < 0 || row >= row_hi) {
            if (kl == 0) Y[(int64_t)row * y_ld + col] = 0;
            continue;
        }

        int lo = 0, hi = n_expert;
        while (lo + 1 < hi) {
            const int mid = (lo + hi) >> 1;
            if (expert_off[mid] <= row) lo = mid;
            else                        hi = mid;
        }
        const int e = lo;
        const int tok = sorted_a ? row : (flat / top_k);
        if (tok < 0 || tok >= AR) {
            if (kl == 0) Y[(int64_t)row * y_ld + col] = 0;
            continue;
        }

        const int odd = e & 1;
        const int ix  = e >> 1;
        const int ne  = odd ? N1 : N0;
        const int ke  = odd ? K1 : K0;
        const int fy  = N / parts;
        const int fc  = ne / parts;
        const int pp  = col / fy;
        const int jj  = col - pp * fy;
        if (jj >= fc) {
            if (kl == 0) Y[(int64_t)row * y_ld + col] = 0;
            continue;
        }
        const int wr_idx = pp * fc + jj;

        const void* W  = odd ? W1  : W0;
        const void* WS = odd ? WS1 : WS0;
        const uint32_t ws_dt = odd ? ws1_dt : ws0_dt;
        const int      wrb   = odd ? (ws1_rblk > 0 ? ws1_rblk : 1) : (ws0_rblk > 0 ? ws0_rblk : 1);
        const int ws_row     = wr_idx / wrb;
        const int64_t w_es  = odd ? w1_es  : w0_es;
        const int64_t w_rs  = odd ? w1_rs  : w0_rs;
        const int64_t ws_es = odd ? ws1_es : ws0_es;
        const int64_t ws_rs = odd ? ws1_rs : ws0_rs;

        const int ngrp = ke / w_grp;
        float acc = 0.0f;

        auto ld_ws = [&](int g) -> float {
            if (!WS) return 1.0f;
            const int64_t idx = (int64_t)ix * ws_es + (int64_t)ws_row * ws_rs + g;
            if (ws_dt == RAD_F32)  return reinterpret_cast<const float*>(WS)[idx];
            if (ws_dt == RAD_BF16) return bf16_to_f32(reinterpret_cast<const uint16_t*>(WS)[idx]);
            if (ws_dt == RAD_F16)  return f16_to_f32(reinterpret_cast<const uint16_t*>(WS)[idx]);
            if (ws_dt == RAD_F8E4M3) return e4m3_to_f32(reinterpret_cast<const uint8_t*>(WS)[idx]);
            if (ws_dt == RAD_U8 || ws_dt == RAD_E8M0) return ue8m0_to_f32(reinterpret_cast<const uint8_t*>(WS)[idx]);
            return 1.0f;
        };

        for (int g = 0; g < ngrp; ++g) {
            const int k0 = g * w_grp;
            if constexpr (MODE == 0) {
                /* i8a8h: vectorized 16B __dp4a when aligned, safe scalar fallback otherwise. */
                const int8_t* a_row = reinterpret_cast<const int8_t*>(A) + (int64_t)tok * a_ld + k0;
                const int8_t* w_row = reinterpret_cast<const int8_t*>(W) + (int64_t)ix * w_es + (int64_t)wr_idx * w_rs + k0;
                int32_t sub = 0;
                if ((w_grp & 127) == 0 && (((uintptr_t)a_row | (uintptr_t)w_row) & 15u) == 0u) {
                    for (int k = kl * 16; k < w_grp; k += kKL * 16) {
                        const uint4 av = *reinterpret_cast<const uint4*>(a_row + k);
                        const uint4 wv = ld_cs_u4(w_row + k);
                        sub = dp4a((int)av.x, (int)wv.x, sub);
                        sub = dp4a((int)av.y, (int)wv.y, sub);
                        sub = dp4a((int)av.z, (int)wv.z, sub);
                        sub = dp4a((int)av.w, (int)wv.w, sub);
                    }
                } else {
                    for (int k = kl * 4; k < w_grp; k += kKL * 4) {
                        int av = (int)(uint8_t)a_row[k] | ((int)(uint8_t)a_row[k + 1] << 8) |
                                 ((int)(uint8_t)a_row[k + 2] << 16) | ((int)(uint8_t)a_row[k + 3] << 24);
                        int wv = (int)(uint8_t)w_row[k] | ((int)(uint8_t)w_row[k + 1] << 8) |
                                 ((int)(uint8_t)w_row[k + 2] << 16) | ((int)(uint8_t)w_row[k + 3] << 24);
                        sub = dp4a(av, wv, sub);
                    }
                }
                sub = xor_sum_i32<kKL>(sub);
                if (kl == 0) {
                    const float sa = AS ? AS[(int64_t)tok * as_ld + k0 / a_grp] : 1.0f;
                    const float sb = ld_ws(g);
                    acc += ((float)sub * sa) * sb;
                }
            } else if constexpr (MODE == 1) {
                /* fp8a8 / mxfp8a8: vectorized 16B/4B streaming loads + HW cvt.rn.f16x2.e4m3x2. */
                const uint8_t* a_row = reinterpret_cast<const uint8_t*>(A) + (int64_t)tok * a_ld + k0;
                const uint8_t* w_row = reinterpret_cast<const uint8_t*>(W) + (int64_t)ix * w_es + (int64_t)wr_idx * w_rs + k0;
                float sub = 0.0f;
                if ((w_grp & 127) == 0 && (((uintptr_t)a_row | (uintptr_t)w_row) & 15u) == 0u) {
                    for (int k = kl * 16; k < w_grp; k += kKL * 16) {
                        const uint4 av = *reinterpret_cast<const uint4*>(a_row + k);
                        const uint4 wv = ld_cs_u4(w_row + k);
                        const uint32_t au[4] = { av.x, av.y, av.z, av.w };
                        const uint32_t wu[4] = { wv.x, wv.y, wv.z, wv.w };
#pragma unroll
                        for (int i = 0; i < 4; ++i) {
                            float a0, a1, a2, a3, w0v, w1v, w2v, w3v;
                            moe_e4m3x2_to_f32((uint16_t)(au[i] & 0xFFFFu), a0, a1);
                            moe_e4m3x2_to_f32((uint16_t)(wu[i] & 0xFFFFu), w0v, w1v);
                            moe_e4m3x2_to_f32((uint16_t)(au[i] >> 16),     a2, a3);
                            moe_e4m3x2_to_f32((uint16_t)(wu[i] >> 16),     w2v, w3v);
                            sub = fmaf(a0, w0v, sub); sub = fmaf(a1, w1v, sub);
                            sub = fmaf(a2, w2v, sub); sub = fmaf(a3, w3v, sub);
                        }
                    }
                } else if ((((uintptr_t)a_row | (uintptr_t)w_row) & 3u) == 0u) {
                    for (int k = kl * 4; k < w_grp; k += kKL * 4) {
                        const uint32_t au = *reinterpret_cast<const uint32_t*>(a_row + k);
                        const uint32_t wu = ld_cs_u32(w_row + k);
                        float a0, a1, a2, a3, w0v, w1v, w2v, w3v;
                        moe_e4m3x2_to_f32((uint16_t)(au & 0xFFFFu), a0, a1);
                        moe_e4m3x2_to_f32((uint16_t)(wu & 0xFFFFu), w0v, w1v);
                        moe_e4m3x2_to_f32((uint16_t)(au >> 16),     a2, a3);
                        moe_e4m3x2_to_f32((uint16_t)(wu >> 16),     w2v, w3v);
                        sub = fmaf(a0, w0v, sub); sub = fmaf(a1, w1v, sub);
                        sub = fmaf(a2, w2v, sub); sub = fmaf(a3, w3v, sub);
                    }
                } else {
                    for (int k = kl * 4; k < w_grp; k += kKL * 4) {
                        sub += e4m3_to_f32(a_row[k + 0]) * e4m3_to_f32(w_row[k + 0]) +
                               e4m3_to_f32(a_row[k + 1]) * e4m3_to_f32(w_row[k + 1]) +
                               e4m3_to_f32(a_row[k + 2]) * e4m3_to_f32(w_row[k + 2]) +
                               e4m3_to_f32(a_row[k + 3]) * e4m3_to_f32(w_row[k + 3]);
                    }
                }
                sub = xor_sum<kKL>(sub);
                if (kl == 0) {
                    const float sa = AS ? AS[(int64_t)tok * as_ld + k0 / a_grp] : 1.0f;
                    const float sb = ld_ws(g);
                    acc += (sub * sa) * sb;
                }
            } else if constexpr (MODE == 2) {
                /* mxfp4a8: w_grp == 32, packed nibbles (4 elems per lane across 8 lanes) */
                const uint8_t* w_row = reinterpret_cast<const uint8_t*>(W) + (int64_t)ix * w_es + (int64_t)wr_idx * w_rs;
                const int k = k0 + kl * 4;
                const uint8_t p0 = w_row[k >> 1];
                const uint8_t p1 = w_row[(k >> 1) + 1];
                float b0 = e2m1_to_f32(p0 & 0xfu), b1 = e2m1_to_f32(p0 >> 4);
                float b2 = e2m1_to_f32(p1 & 0xfu), b3 = e2m1_to_f32(p1 >> 4);
                float a0, a1, a2, a3;
                if (a_dt == RAD_F8E4M3) {
                    const uint8_t* ap = reinterpret_cast<const uint8_t*>(A) + (int64_t)tok * a_ld + k;
                    if (((uintptr_t)ap & 3u) == 0u) {
                        const uint32_t au = *reinterpret_cast<const uint32_t*>(ap);
                        moe_e4m3x2_to_f32((uint16_t)(au & 0xFFFFu), a0, a1);
                        moe_e4m3x2_to_f32((uint16_t)(au >> 16),     a2, a3);
                    } else {
                        a0 = e4m3_to_f32(ap[0]); a1 = e4m3_to_f32(ap[1]);
                        a2 = e4m3_to_f32(ap[2]); a3 = e4m3_to_f32(ap[3]);
                    }
                } else {
                    const uint16_t* ap = reinterpret_cast<const uint16_t*>(A) + (int64_t)tok * a_ld + k;
                    a0 = bf16_to_f32(ap[0]); a1 = bf16_to_f32(ap[1]);
                    a2 = bf16_to_f32(ap[2]); a3 = bf16_to_f32(ap[3]);
                }
                float sub = a0 * b0 + a1 * b1 + a2 * b2 + a3 * b3;
                sub = xor_sum<kKL>(sub);
                if (kl == 0) {
                    const float sa = AS ? AS[(int64_t)tok * as_ld + k0 / a_grp] : 1.0f;
                    const float sb = ld_ws(g);
                    acc += (sub * sa) * sb;
                }
            } else {
                /* nvfp4a8: w_grp == 16, packed nibbles (2 elems = 1 byte per lane across 8 lanes) */
                const uint8_t* w_row = reinterpret_cast<const uint8_t*>(W) + (int64_t)ix * w_es + (int64_t)wr_idx * w_rs;
                const int k = k0 + kl * 2;
                const uint8_t p0 = w_row[k >> 1];
                const float b0 = e2m1_to_f32(p0 & 0xfu);
                const float b1 = e2m1_to_f32(p0 >> 4);
                float a0, a1;
                if (a_dt == RAD_F8E4M3) {
                    const uint8_t* ap = reinterpret_cast<const uint8_t*>(A) + (int64_t)tok * a_ld + k;
                    moe_e4m3x2_to_f32((uint16_t)ap[0] | ((uint16_t)ap[1] << 8), a0, a1);
                } else {
                    const uint16_t* ap = reinterpret_cast<const uint16_t*>(A) + (int64_t)tok * a_ld + k;
                    a0 = bf16_to_f32(ap[0]); a1 = bf16_to_f32(ap[1]);
                }
                float sub = a0 * b0 + a1 * b1;
                sub = xor_sum<kKL>(sub);
                if (kl == 0) {
                    const float sa = AS ? AS[(int64_t)tok * as_ld + k0 / a_grp] : 1.0f;
                    const float sb = ld_ws(g);
                    acc += (sub * sa) * sb;
                }
            }
        }
        if (kl == 0) Y[(int64_t)row * y_ld + col] = f32_to_bf16(acc);
    }
    pdl_launch_dependents();
}

/* ================================================================== router_gemm_topk_scatter
 * Pass 1: router GEMM (A[M, K] @ B[ne, K]^T -> logits[M, ne]) + optional shared gate (N=1).
 * Pass 2: single-block softmax top-k + stable counting sort with protect & expert_base
 * (supports M <= 64, n_expert <= 512, top_k <= 32, M*top_k <= 2048). */
struct ProtectMap {
    int n_prot;
    int prot[8];
};

bool parse_protect(const char* s, int64_t n_local, ProtectMap* pm) {
    pm->n_prot = 0;
    if (!s || !*s) return true;
    const char* c = s;
    while (*c) {
        if (pm->n_prot >= 8) return false;
        char* end = nullptr;
        const long long v = std::strtoll(c, &end, 10);
        if (end == c || v < 0 || v >= n_local) return false;
        if (pm->n_prot > 0 && v <= pm->prot[pm->n_prot - 1]) return false;
        pm->prot[pm->n_prot++] = (int)v;
        c = end;
        if (*c == ',') ++c;
        else if (*c) return false;
    }
    return true;
}

__global__ __launch_bounds__(256) void router_gemm_kernel(
    const uint16_t* __restrict__ A, const uint16_t* __restrict__ B,
    const uint16_t* __restrict__ GB, uint16_t* __restrict__ LG, uint16_t* __restrict__ GOUT,
    int M, int NE, int K, int64_t a_ld, int64_t b_ld, int64_t lg_ld, int64_t g_ld) {
    /* One warp computes one (m, e) logit (exact ascending f32 chain when 1 thread or warp sum).
     * For router GEMM, exact ascending order per thread avoids any tie-break drift:
     * total outputs M * (NE + 1) <= 64 * 513 = 32,832 -> one thread per output is blazing fast! */
    const int64_t idx = (int64_t)blockIdx.x * 256 + (int64_t)threadIdx.x;
    const int cols = GB ? (NE + 1) : NE;
    if (idx >= (int64_t)M * cols) return;
    const int m = (int)(idx / cols);
    const int c = (int)(idx % cols);

    const uint16_t* ar = A + (int64_t)m * a_ld;
    const uint16_t* br = (c < NE) ? (B + (int64_t)c * b_ld) : GB;
    float sum = 0.0f;
    for (int k = 0; k < K; ++k) sum = sum + bf16_to_f32(ar[k]) * bf16_to_f32(br[k]);
    if (c < NE) LG[(int64_t)m * lg_ld + c] = f32_to_bf16(sum);
    else        GOUT[(int64_t)m * g_ld]    = f32_to_bf16(sum);
}

__global__ __launch_bounds__(256) void router_topk_scatter_kernel(
    const uint16_t* __restrict__ LG, int64_t lg_ld,
    int32_t* __restrict__ ids, int64_t ids_ld,
    uint16_t* __restrict__ w, int64_t w_ld,
    int32_t* __restrict__ sorted_tok, int32_t* __restrict__ off, int32_t* __restrict__ cnt,
    int M, int NE, int NL, int top_k, int norm, int expert_base, ProtectMap pm) {
    __shared__ int sPlace[512];
    __shared__ int sCnt[512];
    __shared__ int sOff[513];
    __shared__ int sSlots[2048];

    const int tid = (int)threadIdx.x;

    /* Step 1: Build protect permutation table in shared memory. */
    if (tid == 0) {
        int next = 0;
        for (int e = 0; e < NL; ++e) {
            bool is_p = false;
            for (int j = 0; j < pm.n_prot; ++j)
                if (pm.prot[j] == e) { is_p = true; break; }
            if (!is_p) sPlace[e] = next++;
        }
        for (int j = 0; j < pm.n_prot; ++j) sPlace[pm.prot[j]] = next++;
    }

    /* Step 2: Top-k softmax selection (one thread per token m < M, exact libref tie-breaking). */
    if (tid < M) {
        const uint16_t* lr = LG + (int64_t)tid * lg_ld;
        float mx = -INFINITY;
        for (int e = 0; e < NE; ++e) {
            const float v = bf16_to_f32(lr[e]);
            if (v > mx) mx = v;
        }
        float sum = 0.0f;
        for (int e = 0; e < NE; ++e) sum += expf(bf16_to_f32(lr[e]) - mx);
        const float inv = sum > 0.0f ? (1.0f / sum) : 0.0f;

        float pv = INFINITY;
        int pi = -1;
        float wsum = 0.0f;
        float wtmp[32];
        for (int r = 0; r < top_k; ++r) {
            float bv = -INFINITY;
            int bi = -1;
            for (int e = 0; e < NE; ++e) {
                const float v = bf16_to_f32(lr[e]);
                if (v > pv || (v == pv && e <= pi)) continue;
                if (bi < 0 || v > bv) { bv = v; bi = e; }
            }
            if (bi < 0) break;
            pv = bv;
            pi = bi;
            const float p = expf(bv - mx) * inv;
            ids[(int64_t)tid * ids_ld + r] = bi;
            wtmp[r] = p;
            wsum += p;
            sSlots[tid * top_k + r] = bi;
        }
        if (norm && wsum > 0.0f) {
            const float n2 = 1.0f / wsum;
            for (int r = 0; r < top_k; ++r) {
                const float rbf = bf16_to_f32(f32_to_bf16(wtmp[r]));
                w[(int64_t)tid * w_ld + r] = f32_to_bf16(rbf * n2);
            }
        } else {
            for (int r = 0; r < top_k; ++r)
                w[(int64_t)tid * w_ld + r] = f32_to_bf16(wtmp[r]);
        }
    }
    __syncthreads();

    /* Step 3: Stable counting sort over T = M * top_k slots (thread 0, <= 2048 slots -> ~3 us). */
    if (tid == 0) {
        const int T = M * top_k;
        for (int e = 0; e < NL; ++e) sCnt[e] = 0;
        for (int i = 0; i < T; ++i) {
            const int le = sSlots[i] - expert_base;
            if (le >= 0 && le < NL) sCnt[sPlace[le]]++;
        }
        int run = 0;
        for (int e = 0; e < NL; ++e) {
            sOff[e] = run;
            off[e] = run;
            cnt[e] = sCnt[e];
            run += sCnt[e];
        }
        sOff[NL] = run;
        off[NL] = run;
        for (int i = run; i < T; ++i) sorted_tok[i] = -1;
        for (int i = 0; i < T; ++i) {
            const int le = sSlots[i] - expert_base;
            if (le >= 0 && le < NL) {
                const int pl = sPlace[le];
                sorted_tok[sOff[pl]++] = i;
            }
        }
    }
}

}  // namespace

extern "C" int cu_rad_moe_gemm_bf16(const RadArgs* a, RadStream stream) {
    if (!a || !a->t || a->n_t < 5) return RAD_E_INVAL;
    const RadTensor* A   = cu_opt(a, 0);
    const RadTensor* W   = cu_opt(a, 1);
    const RadTensor* ST  = cu_opt(a, 2);
    const RadTensor* OFF = cu_opt(a, 3);
    const RadTensor* Y   = cu_opt(a, 4);
    if (!A || !W || !ST || !OFF || !Y) return RAD_E_INVAL;
    if (A->dtype != RAD_BF16 || W->dtype != RAD_BF16 || Y->dtype != RAD_BF16) return RAD_E_DTYPE;
    if (ST->dtype != RAD_I32 || OFF->dtype != RAD_I32) return RAD_E_DTYPE;

    const char* ord = cu_gets(a, "a_order");
    const int sorted_a = (ord && std::strcmp(ord, "sorted") == 0) ? 1 : 0;
    if (ord && !sorted_a && std::strcmp(ord, "token") != 0) return RAD_E_UNSUPPORTED;

    const int64_t N = cu_geti_or(a, "N", W->rank >= 3 ? W->shape[1] : 0);
    const int64_t K = cu_geti_or(a, "K", W->rank >= 3 ? W->shape[2] : 0);
    const int64_t n_expert = cu_geti_or(a, "n_expert", W->rank >= 3 ? W->shape[0] : 0);
    const int64_t top_k = cu_geti_or(a, "top_k", 1);
    if (N <= 0 || K <= 0 || n_expert <= 0 || n_expert > 65535 || top_k <= 0) return RAD_E_SHAPE;

    const int64_t T = cu_numel(Y) / N;
    const int64_t M = T / top_k;
    const int64_t AR = sorted_a ? T : M;
    if (T <= 0 || M <= 0 || cu_numel(A) < AR * K || cu_numel(ST) < T || cu_numel(OFF) < n_expert + 1)
        return RAD_E_SHAPE;
    if (W->rank < 3 || W->shape[0] < n_expert || W->shape[1] < N || W->shape[2] < K ||
        W->stride[2] != 1)
        return RAD_E_STRIDE;

    int64_t a_ld = 0, y_ld = 0;
    if (!cu_row_pitch(A, K, AR, &a_ld) || !cu_row_pitch(Y, N, T, &y_ld)) return RAD_E_STRIDE;

    cudaStream_t cs = (cudaStream_t)stream;
    if (T > n_expert * 4 && device_cc() >= 80 &&
        kernel_ptx_ok((const void*)moe_gemm_bf16_tc_kernel, 80)) {
        const dim3 grid((unsigned)((N + 127) / 128), (unsigned)n_expert);
        moe_gemm_bf16_tc_kernel<<<grid, 256, 0, cs>>>(
            (const uint16_t*)A->data, (const uint16_t*)W->data,
            (const int32_t*)ST->data, (const int32_t*)OFF->data, (uint16_t*)Y->data,
            (int)T, (int)AR, (int)N, (int)K, (int)n_expert, (int)top_k, sorted_a,
            a_ld, W->stride[0], W->stride[1], y_ld);
        moe_zero_tail_kernel<<<(unsigned)(((int64_t)T * N + 255) / 256), 256, 0, cs>>>(
            (const int32_t*)OFF->data, (uint16_t*)Y->data, (int)T, (int)N, (int)n_expert, y_ld);
        return cudaGetLastError() == cudaSuccess ? RAD_OK : RAD_E_DEVICE;
    }

    const unsigned gy = (unsigned)(T < 65535 ? T : 65535);
    const dim3 grid((unsigned)((N + 15) / 16), gy);
    launch_pdl(moe_gemm_bf16_kernel, grid, dim3(128), 0, cs,
               (const uint16_t*)A->data, (const uint16_t*)W->data,
               (const int32_t*)ST->data, (const int32_t*)OFF->data, (uint16_t*)Y->data,
               (int)T, (int)AR, (int)N, (int)K, (int)n_expert, (int)top_k, sorted_a,
               a_ld, W->stride[0], W->stride[1], y_ld);
    return cudaGetLastError() == cudaSuccess ? RAD_OK : RAD_E_DEVICE;
}

static int launch_moe_gemm_q(const RadArgs* a, RadStream stream, int mode) {
    if (!a || !a->t || a->n_t < 9) return RAD_E_INVAL;
    const RadTensor* A   = cu_opt(a, 0);
    const RadTensor* AS  = cu_opt(a, 1);
    const RadTensor* W0  = cu_opt(a, 2);
    const RadTensor* WS0 = cu_opt(a, 3);
    const RadTensor* ST  = cu_opt(a, 4);
    const RadTensor* OFF = cu_opt(a, 5);
    const RadTensor* W1  = cu_opt(a, 6);
    const RadTensor* WS1 = cu_opt(a, 7);
    const RadTensor* Y   = cu_opt(a, 8);
    if (!A || !W0 || !ST || !OFF || !W1 || !Y) return RAD_E_INVAL;
    if (Y->dtype != RAD_BF16 || ST->dtype != RAD_I32 || OFF->dtype != RAD_I32) return RAD_E_DTYPE;
    if (AS && AS->dtype != RAD_F32) return RAD_E_DTYPE;

    const char* ord = cu_gets(a, "a_order");
    const int sorted_a = (ord && std::strcmp(ord, "sorted") == 0) ? 1 : 0;
    if (ord && !sorted_a && std::strcmp(ord, "token") != 0) return RAD_E_UNSUPPORTED;

    const int64_t N0 = cu_geti_or(a, "N", W0->rank >= 3 ? W0->shape[1] : 0);
    const int64_t K0 = cu_geti_or(a, "K", W0->rank >= 3 ? W0->shape[2] : 0);
    const int64_t N1 = cu_geti_or(a, "N_odd", N0);
    const int64_t K1 = cu_geti_or(a, "K_odd", K0);
    const int64_t parts = cu_geti_or(a, "parts", 1);
    const int64_t n_expert = cu_geti_or(a, "n_expert", 0);
    const int64_t top_k = cu_geti_or(a, "top_k", 1);
    int64_t w_grp = (mode == 3) ? 16 : cu_geti_or(a, "group", mode == 2 ? 32 : 128);
    int64_t a_grp = cu_geti_or(a, "a_group", cu_geti_or(a, "group", w_grp));
    const bool ws0_u8 = WS0 && (WS0->dtype == RAD_E8M0 || WS0->dtype == RAD_U8);
    const bool ws1_u8 = WS1 && (WS1->dtype == RAD_E8M0 || WS1->dtype == RAD_U8);
    if (mode == 1 && (ws0_u8 || ws1_u8)) {
        const RadTensor* ref_ws = ws0_u8 ? WS0 : WS1;
        const int64_t ref_k = ws0_u8 ? K0 : K1;
        const int64_t ws_cols = ref_ws->rank >= 3 ? ref_ws->shape[2] : 0;
        if (ws_cols > 0 && ref_k > 0 && (ref_k % ws_cols) == 0) w_grp = ref_k / ws_cols;
        else w_grp = 32;
    }
    if (N0 <= 0 || K0 <= 0 || N1 <= 0 || K1 <= 0 || parts <= 0 || n_expert <= 0 ||
        n_expert > 65535 || top_k <= 0 || w_grp <= 0 || a_grp <= 0 ||
        (K0 % w_grp) != 0 || (K1 % w_grp) != 0)
        return RAD_E_SHAPE;

    const int64_t N = N0 > N1 ? N0 : N1;
    const int64_t K = K0 > K1 ? K0 : K1;
    const int64_t T = cu_numel(Y) / N;
    const int64_t M = T / top_k;
    const int64_t AR = sorted_a ? T : M;
    if (T <= 0 || M <= 0 || cu_numel(ST) < T || cu_numel(OFF) < n_expert + 1) return RAD_E_SHAPE;

    if (AS) {
        const int64_t as_cols = AS->rank >= 2 ? AS->shape[AS->rank - 1] : (cu_numel(AS) / AR);
        if (as_cols > 0 && (K % as_cols) == 0) a_grp = K / as_cols;
    }

    int64_t a_ld = 0, as_ld = K / a_grp, y_ld = 0;
    if (!cu_row_pitch(A, K, AR, &a_ld) || !cu_row_pitch(Y, N, T, &y_ld)) return RAD_E_STRIDE;
    if (AS && !cu_row_pitch(AS, K / a_grp, AR, &as_ld)) return RAD_E_STRIDE;

    auto w_strides = [&](const RadTensor* W, int64_t n, int64_t k, int64_t* es, int64_t* rs) {
        if (mode == 2 || mode == 3) {
            *rs = k / 2;
            *es = n * (*rs);
            return true;
        }
        if (W->rank < 3 || W->stride[2] != 1) return false;
        *es = W->stride[0];
        *rs = W->stride[1];
        return true;
    };
    int64_t w0_es = 0, w0_rs = 0, w1_es = 0, w1_rs = 0;
    if (!w_strides(W0, N0, K0, &w0_es, &w0_rs) || !w_strides(W1, N1, K1, &w1_es, &w1_rs))
        return RAD_E_STRIDE;

    int64_t ws0_es = 0, ws0_rs = 0, ws1_es = 0, ws1_rs = 0;
    int ws0_rblk = 1, ws1_rblk = 1;
    if (WS0) {
        if (WS0->rank < 3 || WS0->stride[2] != 1) return RAD_E_STRIDE;
        ws0_es = WS0->stride[0]; ws0_rs = WS0->stride[1];
        ws0_rblk = (int)grid_block(N0, WS0->shape[1]);
        if (ws0_rblk < 1) ws0_rblk = 1;
    }
    if (WS1) {
        if (WS1->rank < 3 || WS1->stride[2] != 1) return RAD_E_STRIDE;
        ws1_es = WS1->stride[0]; ws1_rs = WS1->stride[1];
        ws1_rblk = (int)grid_block(N1, WS1->shape[1]);
        if (ws1_rblk < 1) ws1_rblk = 1;
    }

    const unsigned gy = (unsigned)(T < 65535 ? T : 65535);
    const dim3 grid((unsigned)((N + 15) / 16), gy);
    cudaStream_t cs = (cudaStream_t)stream;

    const int cc = device_cc();
    if (mode == 0 && T > n_expert * 4 && cc >= 80 &&
        kernel_ptx_ok((const void*)moe_gemm_i8_tc_kernel, 80) &&
        (w_grp == 128 || w_grp == 256) && ws0_rblk == 1 && ws1_rblk == 1 &&
        (K0 & 127) == 0 && (K1 & 127) == 0 && (a_grp >= w_grp) && (a_grp % w_grp) == 0 &&
        (((uintptr_t)A->data | (uintptr_t)W0->data | (uintptr_t)W1->data) & 15u) == 0u &&
        ((a_ld | w0_es | w0_rs | w1_es | w1_rs) & 15) == 0) {
        const dim3 tc_grid((unsigned)((N + 127) / 128), (unsigned)n_expert);
        moe_gemm_i8_tc_kernel<<<tc_grid, 256, 0, cs>>>(
            (const int8_t*)A->data, AS ? (const float*)AS->data : nullptr, (int)a_grp,
            (const int8_t*)W0->data, WS0 ? WS0->data : nullptr, WS0 ? WS0->dtype : RAD_F32,
            (const int8_t*)W1->data, WS1 ? WS1->data : nullptr, WS1 ? WS1->dtype : RAD_F32,
            (const int32_t*)ST->data, (const int32_t*)OFF->data, (uint16_t*)Y->data,
            (int)T, (int)AR, (int)N, (int)N0, (int)N1, (int)K0, (int)K1,
            (int)parts, (int)w_grp, (int)n_expert, (int)top_k, sorted_a,
            a_ld, as_ld, w0_es, w0_rs, ws0_es, ws0_rs, w1_es, w1_rs, ws1_es, ws1_rs, y_ld);
        moe_zero_tail_kernel<<<(unsigned)(((int64_t)T * N + 255) / 256), 256, 0, cs>>>(
            (const int32_t*)OFF->data, (uint16_t*)Y->data, (int)T, (int)N, (int)n_expert, y_ld);
        return cudaGetLastError() == cudaSuccess ? RAD_OK : RAD_E_DEVICE;
    }

    const bool tc_moe_fp8_ok = (mode == 1) && (w_grp == 128) && !ws0_u8 && !ws1_u8;
    const bool tc_moe_mxfp8_ok = (mode == 1) && (w_grp == 32) && ws0_rblk == 1 && ws1_rblk == 1 &&
                                 (!WS0 || ws0_u8) && (!WS1 || ws1_u8) && (ws0_u8 || ws1_u8);
#if defined(CU_HAVE_BW_TC) || defined(CU_HAVE_SM120A) || defined(CU_HAVE_SM121A)
    if (tc_moe_fp8_ok && cu_bw_tc_supported(cc) &&
        cu_bw_launch_moe_gemm_fp8a8(
            cs, (const uint8_t*)A->data, AS ? (const float*)AS->data : nullptr, (int)a_grp,
            (const uint8_t*)W0->data, WS0 ? WS0->data : nullptr, WS0 ? WS0->dtype : RAD_F32, ws0_rblk,
            (const uint8_t*)W1->data, WS1 ? WS1->data : nullptr, WS1 ? WS1->dtype : RAD_F32, ws1_rblk,
            (const int32_t*)ST->data, (const int32_t*)OFF->data, (uint16_t*)Y->data,
            (int)T, (int)AR, (int)N, (int)N0, (int)N1, (int)K0, (int)K1,
            (int)parts, (int)n_expert, (int)top_k, sorted_a,
            a_ld, as_ld, w0_es, w0_rs, ws0_es, ws0_rs, w1_es, w1_rs, ws1_es, ws1_rs, y_ld)) {
        return cudaGetLastError() == cudaSuccess ? RAD_OK : RAD_E_DEVICE;
    }
    if (tc_moe_mxfp8_ok && cu_bw_tc_supported(cc) &&
        cu_bw_launch_moe_gemm_mxfp8a8(
            cs, (const uint8_t*)A->data, AS ? (const float*)AS->data : nullptr, (int)a_grp,
            (const uint8_t*)W0->data, WS0 ? (const uint8_t*)WS0->data : nullptr,
            (const uint8_t*)W1->data, WS1 ? (const uint8_t*)WS1->data : nullptr,
            (const int32_t*)ST->data, (const int32_t*)OFF->data, (uint16_t*)Y->data,
            (int)T, (int)AR, (int)N, (int)N0, (int)N1, (int)K0, (int)K1,
            (int)parts, (int)n_expert, (int)top_k, sorted_a,
            a_ld, as_ld, w0_es, w0_rs, ws0_es, ws0_rs, w1_es, w1_rs, ws1_es, ws1_rs, y_ld)) {
        return cudaGetLastError() == cudaSuccess ? RAD_OK : RAD_E_DEVICE;
    }
    if (mode == 2 && cu_bw_tc_supported(cc) &&
        cu_bw_launch_moe_gemm_mxfp4a8(
            cs, A->data, A->dtype, AS ? (const float*)AS->data : nullptr, (int)a_grp,
            (const uint8_t*)W0->data, WS0 ? (const uint8_t*)WS0->data : nullptr,
            (const uint8_t*)W1->data, WS1 ? (const uint8_t*)WS1->data : nullptr,
            (const int32_t*)ST->data, (const int32_t*)OFF->data, (uint16_t*)Y->data,
            (int)T, (int)AR, (int)N, (int)N0, (int)N1, (int)K0, (int)K1,
            (int)parts, (int)n_expert, (int)top_k, sorted_a,
            a_ld, as_ld, w0_es, w0_rs, ws0_es, ws0_rs, w1_es, w1_rs, ws1_es, ws1_rs, y_ld)) {
        return cudaGetLastError() == cudaSuccess ? RAD_OK : RAD_E_DEVICE;
    }
    if (mode == 3 && ws0_rblk == 1 && ws1_rblk == 1 && cu_bw_tc_supported(cc) &&
        cu_bw_launch_moe_gemm_nvfp4a8(
            cs, A->data, A->dtype, AS ? (const float*)AS->data : nullptr, (int)a_grp,
            (const uint8_t*)W0->data, WS0 ? WS0->data : nullptr, WS0 ? WS0->dtype : RAD_F32,
            (const uint8_t*)W1->data, WS1 ? WS1->data : nullptr, WS1 ? WS1->dtype : RAD_F32,
            (const int32_t*)ST->data, (const int32_t*)OFF->data, (uint16_t*)Y->data,
            (int)T, (int)AR, (int)N, (int)N0, (int)N1, (int)K0, (int)K1,
            (int)parts, (int)n_expert, (int)top_k, sorted_a,
            a_ld, as_ld, w0_es, w0_rs, ws0_es, ws0_rs, w1_es, w1_rs, ws1_es, ws1_rs, y_ld)) {
        return cudaGetLastError() == cudaSuccess ? RAD_OK : RAD_E_DEVICE;
    }
#endif
#ifdef CU_HAVE_SM89
    if (tc_moe_fp8_ok && cc >= 89 &&
        cu_ada_launch_moe_gemm_fp8a8(
            cs, (const uint8_t*)A->data, AS ? (const float*)AS->data : nullptr, (int)a_grp,
            (const uint8_t*)W0->data, WS0 ? WS0->data : nullptr, WS0 ? WS0->dtype : RAD_F32, ws0_rblk,
            (const uint8_t*)W1->data, WS1 ? WS1->data : nullptr, WS1 ? WS1->dtype : RAD_F32, ws1_rblk,
            (const int32_t*)ST->data, (const int32_t*)OFF->data, (uint16_t*)Y->data,
            (int)T, (int)AR, (int)N, (int)N0, (int)N1, (int)K0, (int)K1,
            (int)parts, (int)n_expert, (int)top_k, sorted_a,
            a_ld, as_ld, w0_es, w0_rs, ws0_es, ws0_rs, w1_es, w1_rs, ws1_es, ws1_rs, y_ld)) {
        return cudaGetLastError() == cudaSuccess ? RAD_OK : RAD_E_DEVICE;
    }
    if (tc_moe_mxfp8_ok && cc >= 89 &&
        cu_ada_launch_moe_gemm_mxfp8a8(
            cs, (const uint8_t*)A->data, AS ? (const float*)AS->data : nullptr, (int)a_grp,
            (const uint8_t*)W0->data, WS0 ? (const uint8_t*)WS0->data : nullptr,
            (const uint8_t*)W1->data, WS1 ? (const uint8_t*)WS1->data : nullptr,
            (const int32_t*)ST->data, (const int32_t*)OFF->data, (uint16_t*)Y->data,
            (int)T, (int)AR, (int)N, (int)N0, (int)N1, (int)K0, (int)K1,
            (int)parts, (int)n_expert, (int)top_k, sorted_a,
            a_ld, as_ld, w0_es, w0_rs, ws0_es, ws0_rs, w1_es, w1_rs, ws1_es, ws1_rs, y_ld)) {
        return cudaGetLastError() == cudaSuccess ? RAD_OK : RAD_E_DEVICE;
    }
    if (mode == 2 && cc >= 89 &&
        cu_ada_launch_moe_gemm_mxfp4a8(
            cs, A->data, A->dtype, AS ? (const float*)AS->data : nullptr, (int)a_grp,
            (const uint8_t*)W0->data, WS0 ? (const uint8_t*)WS0->data : nullptr,
            (const uint8_t*)W1->data, WS1 ? (const uint8_t*)WS1->data : nullptr,
            (const int32_t*)ST->data, (const int32_t*)OFF->data, (uint16_t*)Y->data,
            (int)T, (int)AR, (int)N, (int)N0, (int)N1, (int)K0, (int)K1,
            (int)parts, (int)n_expert, (int)top_k, sorted_a,
            a_ld, as_ld, w0_es, w0_rs, ws0_es, ws0_rs, w1_es, w1_rs, ws1_es, ws1_rs, y_ld)) {
        return cudaGetLastError() == cudaSuccess ? RAD_OK : RAD_E_DEVICE;
    }
#endif
#ifdef CU_HAVE_SM80
    if (tc_moe_fp8_ok && cc >= 80 &&
        cu_amp_launch_moe_gemm_fp8a8(
            cs, (const uint8_t*)A->data, AS ? (const float*)AS->data : nullptr, (int)a_grp,
            (const uint8_t*)W0->data, WS0 ? WS0->data : nullptr, WS0 ? WS0->dtype : RAD_F32, ws0_rblk,
            (const uint8_t*)W1->data, WS1 ? WS1->data : nullptr, WS1 ? WS1->dtype : RAD_F32, ws1_rblk,
            (const int32_t*)ST->data, (const int32_t*)OFF->data, (uint16_t*)Y->data,
            (int)T, (int)AR, (int)N, (int)N0, (int)N1, (int)K0, (int)K1,
            (int)parts, (int)n_expert, (int)top_k, sorted_a,
            a_ld, as_ld, w0_es, w0_rs, ws0_es, ws0_rs, w1_es, w1_rs, ws1_es, ws1_rs, y_ld)) {
        return cudaGetLastError() == cudaSuccess ? RAD_OK : RAD_E_DEVICE;
    }
    if (tc_moe_mxfp8_ok && cc >= 80 &&
        cu_amp_launch_moe_gemm_mxfp8a8(
            cs, (const uint8_t*)A->data, AS ? (const float*)AS->data : nullptr, (int)a_grp,
            (const uint8_t*)W0->data, WS0 ? (const uint8_t*)WS0->data : nullptr,
            (const uint8_t*)W1->data, WS1 ? (const uint8_t*)WS1->data : nullptr,
            (const int32_t*)ST->data, (const int32_t*)OFF->data, (uint16_t*)Y->data,
            (int)T, (int)AR, (int)N, (int)N0, (int)N1, (int)K0, (int)K1,
            (int)parts, (int)n_expert, (int)top_k, sorted_a,
            a_ld, as_ld, w0_es, w0_rs, ws0_es, ws0_rs, w1_es, w1_rs, ws1_es, ws1_rs, y_ld)) {
        return cudaGetLastError() == cudaSuccess ? RAD_OK : RAD_E_DEVICE;
    }
    if (mode == 2 && cc >= 80 &&
        cu_amp_launch_moe_gemm_mxfp4a8(
            cs, A->data, A->dtype, AS ? (const float*)AS->data : nullptr, (int)a_grp,
            (const uint8_t*)W0->data, WS0 ? (const uint8_t*)WS0->data : nullptr,
            (const uint8_t*)W1->data, WS1 ? (const uint8_t*)WS1->data : nullptr,
            (const int32_t*)ST->data, (const int32_t*)OFF->data, (uint16_t*)Y->data,
            (int)T, (int)AR, (int)N, (int)N0, (int)N1, (int)K0, (int)K1,
            (int)parts, (int)n_expert, (int)top_k, sorted_a,
            a_ld, as_ld, w0_es, w0_rs, ws0_es, ws0_rs, w1_es, w1_rs, ws1_es, ws1_rs, y_ld)) {
        return cudaGetLastError() == cudaSuccess ? RAD_OK : RAD_E_DEVICE;
    }
#endif
#define CU_MQ(MD)                                                                                   \
    launch_pdl(moe_gemm_q_kernel<MD>, grid, dim3(128), 0, cs,                                       \
               A->data, A->dtype, AS ? (const float*)AS->data : nullptr, (int)a_grp,                \
               W0->data, WS0 ? WS0->data : nullptr, WS0 ? WS0->dtype : RAD_F32, ws0_rblk,           \
               W1->data, WS1 ? WS1->data : nullptr, WS1 ? WS1->dtype : RAD_F32, ws1_rblk,           \
               (const int32_t*)ST->data, (const int32_t*)OFF->data, (uint16_t*)Y->data,             \
               (int)T, (int)AR, (int)N, (int)N0, (int)N1, (int)K0, (int)K1,                         \
               (int)parts, (int)w_grp, (int)n_expert, (int)top_k, sorted_a,                         \
               a_ld, as_ld, w0_es, w0_rs, ws0_es, ws0_rs, w1_es, w1_rs, ws1_es, ws1_rs, y_ld)
    if (mode == 0)      CU_MQ(0);
    else if (mode == 1) CU_MQ(1);
    else if (mode == 2) CU_MQ(2);
    else                CU_MQ(3);
#undef CU_MQ
    return cudaGetLastError() == cudaSuccess ? RAD_OK : RAD_E_DEVICE;
}

extern "C" int cu_rad_moe_gemm_i8a8h(const RadArgs* a, RadStream stream) {
    return launch_moe_gemm_q(a, stream, 0);
}

extern "C" int cu_rad_moe_gemm_fp8a8(const RadArgs* a, RadStream stream) {
    return launch_moe_gemm_q(a, stream, 1);
}

extern "C" int cu_rad_moe_gemm_mxfp4a8(const RadArgs* a, RadStream stream) {
    return launch_moe_gemm_q(a, stream, 2);
}

extern "C" int cu_rad_moe_gemm_nvfp4a8(const RadArgs* a, RadStream stream) {
    return launch_moe_gemm_q(a, stream, 3);
}

extern "C" int cu_rad_router_gemm_topk_scatter(const RadArgs* a, RadStream stream) {
    if (!a || !a->t || a->n_t < 9) return RAD_E_INVAL;
    const RadTensor* A    = cu_opt(a, 0);
    const RadTensor* B    = cu_opt(a, 1);
    const RadTensor* GB   = cu_opt(a, 2);
    const RadTensor* LG   = cu_opt(a, 3);
    const RadTensor* IDS  = cu_opt(a, 4);
    const RadTensor* W    = cu_opt(a, 5);
    const RadTensor* ST   = cu_opt(a, 6);
    const RadTensor* OFF  = cu_opt(a, 7);
    const RadTensor* CNT  = cu_opt(a, 8);
    const RadTensor* GOUT = cu_opt(a, 9);

    if (!A || !B || !LG || !IDS || !W || !ST || !OFF || !CNT) return RAD_E_INVAL;
    if ((GB != nullptr) != (GOUT != nullptr)) return RAD_E_INVAL;
    if (A->dtype != RAD_BF16 || B->dtype != RAD_BF16 || LG->dtype != RAD_BF16 || W->dtype != RAD_BF16)
        return RAD_E_DTYPE;
    if (GB && (GB->dtype != RAD_BF16 || GOUT->dtype != RAD_BF16)) return RAD_E_DTYPE;
    if (IDS->dtype != RAD_I32 || ST->dtype != RAD_I32 || OFF->dtype != RAD_I32 || CNT->dtype != RAD_I32)
        return RAD_E_DTYPE;

    const int64_t NE = cu_geti_or(a, "n_expert", 0);
    const int64_t NL = cu_geti_or(a, "n_local", NE);
    const int64_t K  = cu_geti_or(a, "K", 0);
    const int64_t tk = cu_geti_or(a, "top_k", 1);
    const int norm   = (int)cu_geti_or(a, "norm", 0);
    const int base   = (int)cu_geti_or(a, "expert_base", 0);
    if (NE <= 0 || NE > 512 || NL <= 0 || NL > NE || K <= 0 || tk <= 0 || tk > 32 || base < 0)
        return RAD_E_SHAPE;

    const int64_t M = cu_numel(LG) / NE;
    if (M <= 0 || M > 64 || M * tk > 2048) return RAD_E_UNSUPPORTED;

    ProtectMap pm{};
    if (!parse_protect(cu_gets(a, "protect"), NL, &pm)) return RAD_E_SHAPE;

    int64_t a_ld = 0, b_ld = 0, lg_ld = 0, ids_ld = 0, w_ld = 0, g_ld = 1;
    if (!cu_row_pitch(A, K, M, &a_ld) || !cu_row_pitch(B, K, NE, &b_ld) ||
        !cu_row_pitch(LG, NE, M, &lg_ld) || !cu_row_pitch(IDS, tk, M, &ids_ld) ||
        !cu_row_pitch(W, tk, M, &w_ld))
        return RAD_E_STRIDE;
    if (GOUT && !cu_row_pitch(GOUT, 1, M, &g_ld)) return RAD_E_STRIDE;

    cudaStream_t cs = (cudaStream_t)stream;
    const int64_t gemm_out = M * (GB ? (NE + 1) : NE);
    router_gemm_kernel<<<(unsigned)((gemm_out + 255) / 256), 256, 0, cs>>>(
        (const uint16_t*)A->data, (const uint16_t*)B->data,
        GB ? (const uint16_t*)GB->data : nullptr,
        (uint16_t*)LG->data, GOUT ? (uint16_t*)GOUT->data : nullptr,
        (int)M, (int)NE, (int)K, a_ld, b_ld, lg_ld, g_ld);
    if (cudaGetLastError() != cudaSuccess) return RAD_E_DEVICE;

    router_topk_scatter_kernel<<<1, 256, 0, cs>>>(
        (const uint16_t*)LG->data, lg_ld,
        (int32_t*)IDS->data, ids_ld, (uint16_t*)W->data, w_ld,
        (int32_t*)ST->data, (int32_t*)OFF->data, (int32_t*)CNT->data,
        (int)M, (int)NE, (int)NL, (int)tk, norm, base, pm);
    return cudaGetLastError() == cudaSuccess ? RAD_OK : RAD_E_DEVICE;
}

/* ================================================================== router_topk_scatter, moe_scatter, moe_gather (PDL2) */
namespace {

__global__ __launch_bounds__(256) void moe_scatter_small_kernel(
    const int32_t* __restrict__ ids, int64_t ids_ld, int top_k,
    int32_t* __restrict__ sorted_tok, int32_t* __restrict__ off, int32_t* __restrict__ cnt,
    int M, int NL, int expert_base, ProtectMap pm) {
    __shared__ int32_t sPlace[512];
    __shared__ int32_t sCnt[512];
    __shared__ int32_t sOff[513];
    const int tid = (int)threadIdx.x;
    pdl_wait();
    for (int e = tid; e < NL; e += 256) {
        int pl = e;
        if (pm.n_prot > 0) {
            int p_idx = -1, below = 0;
            for (int j = 0; j < pm.n_prot; ++j) {
                if (pm.prot[j] == e) p_idx = j;
                else if (pm.prot[j] < e) ++below;
            }
            pl = (p_idx >= 0) ? (NL - pm.n_prot + p_idx) : (e - below);
        }
        sPlace[e] = pl;
    }
    __syncthreads();
    if (tid == 0) {
        const int T = M * top_k;
        for (int e = 0; e < NL; ++e) sCnt[e] = 0;
        for (int i = 0; i < T; ++i) {
            const int m = i / top_k, j = i - m * top_k;
            const int le = ids[(int64_t)m * ids_ld + j] - expert_base;
            if (le >= 0 && le < NL) sCnt[sPlace[le]]++;
        }
        int run = 0;
        for (int e = 0; e < NL; ++e) {
            sOff[e] = run;
            off[e] = run;
            cnt[e] = sCnt[e];
            run += sCnt[e];
        }
        sOff[NL] = run;
        off[NL] = run;
        for (int i = run; i < T; ++i) sorted_tok[i] = -1;
        for (int i = 0; i < T; ++i) {
            const int m = i / top_k, j = i - m * top_k;
            const int le = ids[(int64_t)m * ids_ld + j] - expert_base;
            if (le >= 0 && le < NL) sorted_tok[sOff[sPlace[le]]++] = i;
        }
    }
    pdl_launch_dependents();
}

template <bool SHARED, bool W32>
__global__ __launch_bounds__(256) void cu_moe_gather_kernel(
    const uint16_t* __restrict__ ye, const void* __restrict__ ew,
    const int32_t* __restrict__ sorted, const uint16_t* __restrict__ sh,
    const uint16_t* __restrict__ sg, uint16_t* __restrict__ y,
    int M, int n, int top_k, int T, int tb, int64_t ye_ld, int64_t ew_ld, int64_t y_ld,
    int64_t sh_ld, int64_t sg_ld, int sig) {
    extern __shared__ __align__(16) uint32_t smem[];
    int32_t* __restrict__ s_inv = (int32_t*)smem;
    float* __restrict__ s_w = (float*)(s_inv + tb * top_k);
    float* __restrict__ s_g = s_w + tb * top_k;

    const int tid = (int)threadIdx.x;
    const int t0  = (int)blockIdx.y * tb;
    const int nt  = (M - t0 < tb) ? (M - t0) : tb;
    const int lo  = t0 * top_k, hi = lo + nt * top_k;

    pdl_wait();
    for (int tt = 0; tt < nt; ++tt) {
        const int64_t wrow = (int64_t)(t0 + tt) * ew_ld;
        for (int j = tid; j < top_k; j += 256) {
            s_inv[tt * top_k + j] = -1;
            s_w[tt * top_k + j] = W32
                ? reinterpret_cast<const float*>(ew)[wrow + j]
                : bf16_to_f32(reinterpret_cast<const uint16_t*>(ew)[wrow + j]);
        }
    }
    if constexpr (SHARED) {
        if (tid < nt) {
            const float v0 = bf16_to_f32(sg[(int64_t)(t0 + tid) * sg_ld]);
            s_g[tid] = sig ? (1.0f / (1.0f + (float)exp(-(double)v0))) : v0;
        }
    }
    __syncthreads();

    for (int i = tid; i < T; i += 256) {
        const int32_t f = sorted[i];
        if (f >= lo && f < hi) s_inv[f - lo] = i;
    }
    __syncthreads();

    const int c = (int)blockIdx.x * 256 + tid;
    if (c < n) {
        for (int tt = 0; tt < nt; ++tt) {
            const int32_t* __restrict__ inv = s_inv + tt * top_k;
            const float* __restrict__ w = s_w + tt * top_k;
            float acc = 0.0f;
            for (int j = 0; j < top_k; ++j) {
                const int32_t i = inv[j];
                if (i < 0) continue;
                acc = acc + w[j] * bf16_to_f32(ye[(int64_t)i * ye_ld + c]);
            }
            const int t = t0 + tt;
            uint16_t v = f32_to_bf16(acc);
            if constexpr (SHARED) {
                const float p = bf16_to_f32(sh[(int64_t)t * sh_ld + c]) * s_g[tt];
                v = f32_to_bf16(bf16_to_f32(f32_to_bf16(p)) + bf16_to_f32(v));
            }
            y[(int64_t)t * y_ld + c] = v;
        }
    }
    pdl_launch_dependents();
}

}  // namespace

extern "C" int cu_rad_router_topk_scatter(const RadArgs* a, RadStream stream) {
    if (!a || !a->t || a->n_t < 6) return RAD_E_INVAL;
    const RadTensor* LG  = cu_opt(a, 0);
    const RadTensor* IDS = cu_opt(a, 1);
    const RadTensor* W   = cu_opt(a, 2);
    const RadTensor* ST  = cu_opt(a, 3);
    const RadTensor* OFF = cu_opt(a, 4);
    const RadTensor* CNT = cu_opt(a, 5);
    if (!LG || !IDS || !W || !ST || !OFF || !CNT) return RAD_E_INVAL;
    if (LG->dtype != RAD_BF16 || W->dtype != RAD_BF16) return RAD_E_DTYPE;
    if (IDS->dtype != RAD_I32 || ST->dtype != RAD_I32 || OFF->dtype != RAD_I32 || CNT->dtype != RAD_I32)
        return RAD_E_DTYPE;

    const int64_t NE = cu_geti_or(a, "n_expert", 0);
    const int64_t NL = cu_geti_or(a, "n_local", NE);
    const int64_t tk = cu_geti_or(a, "top_k", 1);
    const int norm   = (int)cu_geti_or(a, "norm", 0);
    const int base   = (int)cu_geti_or(a, "expert_base", 0);
    if (NE <= 0 || NE > 512 || NL <= 0 || NL > NE || tk <= 0 || tk > 32 || base < 0)
        return RAD_E_SHAPE;

    const int64_t M = cu_numel(LG) / NE;
    if (M <= 0 || M > 64 || M * tk > 2048) return RAD_E_UNSUPPORTED;

    ProtectMap pm{};
    if (!parse_protect(cu_gets(a, "protect"), NL, &pm)) return RAD_E_SHAPE;

    int64_t lg_ld = 0, ids_ld = 0, w_ld = 0;
    if (!cu_row_pitch(LG, NE, M, &lg_ld) || !cu_row_pitch(IDS, tk, M, &ids_ld) ||
        !cu_row_pitch(W, tk, M, &w_ld))
        return RAD_E_STRIDE;

    cudaStream_t cs = (cudaStream_t)stream;
    launch_pdl(router_topk_scatter_kernel, dim3(1), dim3(256), 0, cs,
               (const uint16_t*)LG->data, lg_ld,
               (int32_t*)IDS->data, ids_ld, (uint16_t*)W->data, w_ld,
               (int32_t*)ST->data, (int32_t*)OFF->data, (int32_t*)CNT->data,
               (int)M, (int)NE, (int)NL, (int)tk, norm, base, pm);
    return cudaGetLastError() == cudaSuccess ? RAD_OK : RAD_E_DEVICE;
}

extern "C" int cu_rad_moe_scatter(const RadArgs* a, RadStream stream) {
    if (!a || !a->t || a->n_t < 4) return RAD_E_INVAL;
    const RadTensor* IDS = cu_opt(a, 0);
    const RadTensor* ST  = cu_opt(a, 1);
    const RadTensor* OFF = cu_opt(a, 2);
    const RadTensor* CNT = cu_opt(a, 3);
    if (!IDS || !ST || !OFF || !CNT) return RAD_E_INVAL;
    if (IDS->dtype != RAD_I32 || ST->dtype != RAD_I32 || OFF->dtype != RAD_I32 || CNT->dtype != RAD_I32)
        return RAD_E_DTYPE;

    const int64_t NL   = cu_geti_or(a, "n_expert", 0);
    const int64_t tk   = cu_geti_or(a, "top_k", 1);
    const int base     = (int)cu_geti_or(a, "expert_base", 0);
    if (NL <= 0 || NL > 512 || tk <= 0 || base < 0) return RAD_E_SHAPE;
    const int64_t T = cu_numel(ST);
    const int64_t M = T / tk;
    if (M <= 0 || T != M * tk || T > 2048) return RAD_E_UNSUPPORTED;
    if (cu_numel(OFF) < NL + 1 || cu_numel(CNT) < NL) return RAD_E_SHAPE;

    ProtectMap pm{};
    if (!parse_protect(cu_gets(a, "protect"), NL, &pm)) return RAD_E_SHAPE;

    int64_t ids_ld = 0;
    if (!cu_row_pitch(IDS, tk, M, &ids_ld)) return RAD_E_STRIDE;

    cudaStream_t cs = (cudaStream_t)stream;
    launch_pdl(moe_scatter_small_kernel, dim3(1), dim3(256), 0, cs,
               (const int32_t*)IDS->data, ids_ld, (int)tk,
               (int32_t*)ST->data, (int32_t*)OFF->data, (int32_t*)CNT->data,
               (int)M, (int)NL, base, pm);
    return cudaGetLastError() == cudaSuccess ? RAD_OK : RAD_E_DEVICE;
}

extern "C" int cu_rad_moe_gather(const RadArgs* a, RadStream stream) {
    if (!a || !a->t || a->n_t < 6) return RAD_E_INVAL;
    const RadTensor* YE  = cu_opt(a, 0);
    const RadTensor* EW  = cu_opt(a, 1);
    const RadTensor* ST  = cu_opt(a, 2);
    const RadTensor* SH  = cu_opt(a, 3);
    const RadTensor* SG  = cu_opt(a, 4);
    const RadTensor* Y   = cu_opt(a, 5);
    if (!YE || !EW || !ST || !Y) return RAD_E_INVAL;
    if ((SH != nullptr) != (SG != nullptr)) return RAD_E_INVAL;
    if (YE->dtype != RAD_BF16 || Y->dtype != RAD_BF16 || ST->dtype != RAD_I32) return RAD_E_DTYPE;
    if (EW->dtype != RAD_BF16 && EW->dtype != RAD_F32) return RAD_E_DTYPE;
    if (SH && (SH->dtype != RAD_BF16 || SG->dtype != RAD_BF16)) return RAD_E_DTYPE;

    int sig = 0;
    if (SH) {
        const char* act = cu_gets(a, "act");
        if (act && std::strcmp(act, "sigmoid") == 0) sig = 1;
        else if (act && std::strcmp(act, "none") != 0) return RAD_E_UNSUPPORTED;
    }

    const int64_t n  = cu_geti_or(a, "n", Y->rank >= 2 ? Y->shape[Y->rank - 1] : 0);
    const int64_t tk = cu_geti_or(a, "top_k", 1);
    if (n <= 0 || tk <= 0 || tk > 64) return RAD_E_SHAPE;
    const int64_t M = cu_numel(Y) / n;
    const int64_t T = M * tk;
    if (M <= 0 || T > 0x7fffffffLL || cu_numel(ST) < T || !cu_contig(ST)) return RAD_E_SHAPE;

    int64_t ye_ld = 0, ew_ld = 0, y_ld = 0, sh_ld = 0, sg_ld = 0;
    if (!cu_row_pitch(YE, n, T, &ye_ld) || !cu_row_pitch(EW, tk, M, &ew_ld) ||
        !cu_row_pitch(Y, n, M, &y_ld))
        return RAD_E_STRIDE;
    if (SH && (!cu_row_pitch(SH, n, M, &sh_ld) || !cu_row_pitch(SG, 1, M, &sg_ld)))
        return RAD_E_STRIDE;

    int tb = (int)((M + 63) / 64);
    if (tb < 1) tb = 1;
    if (tb > 64) tb = 64;
    if (tb * tk > 2048) tb = (int)(2048 / tk);
    if (tb < 1) tb = 1;

    const size_t smem = (size_t)tb * (size_t)tk * (sizeof(int32_t) + sizeof(float)) +
                        (size_t)tb * sizeof(float);
    const dim3 grid((unsigned)((n + 255) / 256), (unsigned)((M + tb - 1) / tb));
    const cudaStream_t cs = (cudaStream_t)stream;
    const bool w32 = EW->dtype == RAD_F32;
#define CU_MG(SH_, W32_)                                                                            \
    launch_pdl(cu_moe_gather_kernel<SH_, W32_>, grid, dim3(256), smem, cs,                          \
               (const uint16_t*)YE->data, EW->data, (const int32_t*)ST->data,                       \
               SH ? (const uint16_t*)SH->data : nullptr, SG ? (const uint16_t*)SG->data : nullptr,  \
               (uint16_t*)Y->data, (int)M, (int)n, (int)tk, (int)T, tb,                             \
               ye_ld, ew_ld, y_ld, sh_ld, sg_ld, sig)
    if (SH) { if (w32) CU_MG(true, true);  else CU_MG(true, false); }
    else    { if (w32) CU_MG(false, true); else CU_MG(false, false); }
#undef CU_MG
    return cudaGetLastError() == cudaSuccess ? RAD_OK : RAD_E_DEVICE;
}
