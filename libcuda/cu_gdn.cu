// SPDX-License-Identifier: Apache-2.0
/* cu_gdn.cu -- Gated DeltaNet (GDN) kernels for libcuda (sm_80+ / Blackwell sm_120+).
 *
 * Implements:
 *   - gdn_kkt_solve                 (head_k=128, chunk=64, varlen via cu)
 *   - gdn_chunk_scan                (head_k=128, head_v=128, chunk=64, f32/f16 state)
 *   - gdn_recurrent_update          (head_k=128, head_v=128, per_candidate & anchor, f32/f16)
 *   - gdn_conv_recurrent_update     (conv_width=4, q_len=1..8, per_candidate & anchor)
 *   - gdn_conv_recurrent_update_had (same + group 128 or 256 FWHT128 int8 quant epilogue)
 *
 * Deadlock-free design: gdn_conv_recurrent_update uses Radiance's scratch arena for a
 * race-free 2-pass (or 3-pass for _had) same-stream pipeline, eliminating cross-block
 * spinlocks while staying 100% compatible with both per_candidate and anchor state forms.
 */
#include "cu_args.h"
#include "cu_common.h"
#include "cu_pdl.h"
#include "cu_plugin.h"
#include "rad_gdn_anchor.h"

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>
#include <cstring>

namespace {

using namespace cu;

constexpr int kGdnK     = 128;
constexpr int kGdnV     = 128;
constexpr int kGdnChunk = 64;
constexpr int kRecFstr  = 648;    /* rad_gdn_anchor_fstr(128, 128) */
constexpr int kRecVb    = 512;    /* 4 * 128 */
constexpr int kRecGb    = 640;    /* 4 * 128 + 128 */
constexpr int kRecRec   = 16;     /* rad_gdn_anchor_tmax(128, 128) */
constexpr int kRecMark  = 10368;  /* 16 * 648 */

__device__ __forceinline__ float ld_f_or_bf(const void* p, int64_t idx, int is_bf16) {
    if (is_bf16) return bf16_to_f32(reinterpret_cast<const uint16_t*>(p)[idx]);
    return reinterpret_cast<const float*>(p)[idx];
}

template <int SDT>
__device__ __forceinline__ float ld_state(const void* p, int64_t idx) {
    if constexpr (SDT == 1) return f16_to_f32(reinterpret_cast<const uint16_t*>(p)[idx]);
    else                    return reinterpret_cast<const float*>(p)[idx];
}

template <int SDT>
__device__ __forceinline__ void st_state(void* p, int64_t idx, float v) {
    if constexpr (SDT == 1) reinterpret_cast<uint16_t*>(p)[idx] = f32_to_f16(v);
    else                    reinterpret_cast<float*>(p)[idx] = v;
}

__device__ __forceinline__ float gdn_softplus(float x, float thr) {
    return x > thr ? x : log1pf(expf(x));
}

__device__ __forceinline__ float gdn_sigmoid(float x) {
    return 1.0f / (1.0f + expf(-x));
}

__device__ __forceinline__ float gdn_silu(float x) {
    return x / (1.0f + expf(-x));
}

__device__ __forceinline__ void gdn_mma_m16n8k16_bf16(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#else
    (void)d0; (void)d1; (void)d2; (void)d3; (void)a0; (void)a1; (void)a2; (void)a3; (void)b0; (void)b1;
#endif
}

/* ================================================================== gdn_kkt_solve
 * One block per (chunk_slot, Hv), 128 threads (4 warps).
 * Computes strict lower-triangular M[i][j] = beta[i] * exp(g[i] - g[j]) * dot(k[i], k[j])
 * using BF16 Tensor Core MMA (sm_80+) and inverts (I + M) via exact forward substitution. */
__global__ __launch_bounds__(128) void gdn_kkt_solve_kernel(
    const uint16_t* __restrict__ K, const float* __restrict__ Beta, const float* __restrict__ G,
    uint16_t* __restrict__ A, const int32_t* __restrict__ cu, int N, int Hv, int Hg) {
    __shared__ __align__(16) uint16_t sK[kGdnChunk][kGdnK + 8];
    __shared__ float sG[kGdnChunk];
    __shared__ float sB[kGdnChunk];
    __shared__ float sA[kGdnChunk][kGdnChunk + 1];

    const int tid  = (int)threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int cidx = (int)blockIdx.x;
    const int h = (int)blockIdx.y;
    const int hk = h / (Hv / Hg);

    /* Find owning sequence and local chunk index. */
    int seq = -1, local_c = 0, bos = 0, L = 0;
    int acc_c = 0;
    for (int n = 0; n < N; ++n) {
        const int s0 = cu[n], s1 = cu[n + 1];
        const int slen = s1 - s0;
        const int nc = (slen + kGdnChunk - 1) / kGdnChunk;
        if (cidx < acc_c + nc) {
            seq = n;
            local_c = cidx - acc_c;
            bos = s0 + local_c * kGdnChunk;
            L = (s1 - bos) < kGdnChunk ? (s1 - bos) : kGdnChunk;
            break;
        }
        acc_c += nc;
    }
    if (seq < 0 || L <= 0) return;

    /* Coalesced load of K[L, 128], G[L], Beta[L] into shared memory. */
    if (tid < L) {
        const int t = bos + tid;
        sG[tid] = G[(int64_t)t * Hv + h];
        sB[tid] = Beta[(int64_t)t * Hv + h];
    }
    for (int idx = tid; idx < kGdnChunk * (kGdnK / 8); idx += 128) {
        const int r = idx >> 4;
        const int d8 = (idx & 15) << 3;
        if (r < L) {
            const uint16_t* kp = K + ((int64_t)(bos + r) * Hg + hk) * kGdnK + d8;
            if (((uintptr_t)kp & 15u) == 0u) {
                *reinterpret_cast<uint4*>(&sK[r][d8]) = *reinterpret_cast<const uint4*>(kp);
            } else {
#pragma unroll
                for (int i = 0; i < 8; ++i) sK[r][d8 + i] = kp[i];
            }
        } else {
            *reinterpret_cast<uint4*>(&sK[r][d8]) = make_uint4(0u, 0u, 0u, 0u);
        }
    }
    __syncthreads();

    /* Step 1: K @ K^T -> strict lower-triangular M[i][j] = beta[i] * exp(g[i] - g[j]) * dot(k[i], k[j]). */
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    {
        const int gid   = lane >> 2;
        const int tid_g = lane & 3;
        const int r0 = warp * 16 + gid;
        const int r1 = r0 + 8;

        uint32_t a_frag[8][4];
#pragma unroll
        for (int kt = 0; kt < 8; ++kt) {
            const int d0 = kt * 16 + 2 * tid_g;
            a_frag[kt][0] = *reinterpret_cast<const uint32_t*>(&sK[r0][d0]);
            a_frag[kt][1] = *reinterpret_cast<const uint32_t*>(&sK[r1][d0]);
            a_frag[kt][2] = *reinterpret_cast<const uint32_t*>(&sK[r0][d0 + 8]);
            a_frag[kt][3] = *reinterpret_cast<const uint32_t*>(&sK[r1][d0 + 8]);
        }

        const float g0 = (r0 < L) ? sG[r0] : 0.0f;
        const float b0 = (r0 < L) ? sB[r0] : 0.0f;
        const float g1 = (r1 < L) ? sG[r1] : 0.0f;
        const float b1 = (r1 < L) ? sB[r1] : 0.0f;

#pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            float c0 = 0.0f, c1 = 0.0f, c2 = 0.0f, c3 = 0.0f;
            const int kn = nt * 8 + gid;
#pragma unroll
            for (int kt = 0; kt < 8; ++kt) {
                const int d0 = kt * 16 + 2 * tid_g;
                const uint32_t kb0 = *reinterpret_cast<const uint32_t*>(&sK[kn][d0]);
                const uint32_t kb1 = *reinterpret_cast<const uint32_t*>(&sK[kn][d0 + 8]);
                gdn_mma_m16n8k16_bf16(c0, c1, c2, c3,
                                      a_frag[kt][0], a_frag[kt][1], a_frag[kt][2], a_frag[kt][3],
                                      kb0, kb1);
            }
            const int j0 = nt * 8 + 2 * tid_g;
            const int j1 = j0 + 1;
            if (r0 < L) {
                sA[r0][j0] = (j0 < r0) ? (b0 * c0 * expf(g0 - sG[j0])) : ((j0 == r0) ? 1.0f : 0.0f);
                sA[r0][j1] = (j1 < r0) ? (b0 * c1 * expf(g0 - sG[j1])) : ((j1 == r0) ? 1.0f : 0.0f);
            }
            if (r1 < L) {
                sA[r1][j0] = (j0 < r1) ? (b1 * c2 * expf(g1 - sG[j0])) : ((j0 == r1) ? 1.0f : 0.0f);
                sA[r1][j1] = (j1 < r1) ? (b1 * c3 * expf(g1 - sG[j1])) : ((j1 == r1) ? 1.0f : 0.0f);
            }
        }
    }
#else
    if (tid < L) {
        const float gi = sG[tid];
        const float bi = sB[tid];
        for (int j = 0; j < tid; ++j) {
            float dot = 0.0f;
            for (int d = 0; d < kGdnK; ++d)
                dot += bf16_to_f32(sK[tid][d]) * bf16_to_f32(sK[j][d]);
            sA[tid][j] = bi * dot * expf(gi - sG[j]);
        }
        sA[tid][tid] = 1.0f;
        for (int j = tid + 1; j < kGdnChunk; ++j) sA[tid][j] = 0.0f;
    }
#endif
    __syncthreads();

    /* Step 2: row-by-row forward substitution for (I + M)^{-1}. */
    for (int i = 1; i < L; ++i) {
        float val = (tid == i) ? 1.0f : 0.0f;
        if (tid < i) {
            float sum = 0.0f;
            for (int l = tid; l < i; ++l) sum -= sA[i][l] * sA[l][tid];
            val = sum;
        }
        __syncthreads();
        if (tid <= i) sA[i][tid] = val;
        __syncthreads();
    }

    /* Store A[L, 64] as bf16. */
    if (tid < L) {
        uint16_t* ap = A + ((int64_t)(bos + tid) * Hv + h) * kGdnChunk;
        for (int j = 0; j < kGdnChunk; ++j) ap[j] = f32_to_bf16(sA[tid][j]);
    }
}

/* ================================================================== gdn_chunk_scan
 * Grid: (4, Hv, N) where blockIdx.x selects 32 rows of V (BV = 32).
 * Block: 128 threads = 32 V-rows x 4 K-quads (32 K elements per thread in St[32]). */
template <int SDT, bool HAS_H0, bool HAS_HT>
__global__ __launch_bounds__(128) void gdn_chunk_scan_kernel(
    const uint16_t* __restrict__ Q, const uint16_t* __restrict__ K, const uint16_t* __restrict__ V,
    const uint16_t* __restrict__ A, const float* __restrict__ G, const float* __restrict__ Beta,
    const void* __restrict__ h0, uint16_t* __restrict__ O, void* __restrict__ ht,
    const int32_t* __restrict__ cu, const int32_t* __restrict__ sidx, int64_t sidx_str,
    int64_t st_slot, int64_t st_head, int Hv, int Hg, float scale) {
    constexpr int kBV = 32;
    constexpr int kQ  = 32;  /* 128 / 4 */

    __shared__ __align__(16) uint16_t sK[kGdnChunk][kGdnK + 8];
    __shared__ float sVp[kGdnChunk][kBV + 1];
    __shared__ float sG[kGdnChunk];
    __shared__ float sB[kGdnChunk];
    /* sW (steps 1-2) and sP (steps 3-4) have disjoint lifetimes; sharing storage keeps smem < 42 KiB. */
    __shared__ union {
        float sW[kGdnChunk][kBV + 1];
        float sP[kGdnChunk][kGdnChunk + 1];
    } sTmp;
    auto& sW = sTmp.sW;
    auto& sP = sTmp.sP;

    const int tid = (int)threadIdx.x;
    const int vl  = tid >> 2;         /* 0..31 */
    const int qid = tid & 3;          /* 0..3 */
    const int d0  = qid * kQ;
    const int v0  = (int)blockIdx.x * kBV;
    const int vr  = v0 + vl;          /* 0..127 */
    const int h   = (int)blockIdx.y;
    const int n   = (int)blockIdx.z;
    const int hk  = h / (Hv / Hg);

    const int s0 = cu[n], s1 = cu[n + 1];
    const int slen = s1 - s0;
    const int slot = sidx ? sidx[(int64_t)n * sidx_str] : n;
    if (slot < 0) return;

    float St[kQ];
    if constexpr (HAS_H0) {
        const int64_t base = (int64_t)slot * st_slot + (int64_t)h * st_head + (int64_t)vr * kGdnK + d0;
#pragma unroll
        for (int i = 0; i < kQ; ++i) St[i] = ld_state<SDT>(h0, base + i);
    } else {
#pragma unroll
        for (int i = 0; i < kQ; ++i) St[i] = 0.0f;
    }

    for (int c0 = 0; c0 < slen; c0 += kGdnChunk) {
        const int bos = s0 + c0;
        const int L = (slen - c0) < kGdnChunk ? (slen - c0) : kGdnChunk;

        /* Stage K[L, 128], G[L], Beta[L] into shared memory. */
        if (tid < L) {
            sG[tid] = G[(int64_t)(bos + tid) * Hv + h];
            sB[tid] = Beta[(int64_t)(bos + tid) * Hv + h];
        }
        for (int idx = tid; idx < L * kGdnK; idx += 128) {
            const int j = idx / kGdnK, d = idx % kGdnK;
            sK[j][d] = K[((int64_t)(bos + j) * Hg + hk) * kGdnK + d];
        }
        __syncthreads();

        /* 1) U = K S^T -> W[j, vl] = beta[j] * (V[j, vr] - exp(g[j]) * U[j, vr]) */
        for (int j = 0; j < L; ++j) {
            float u = 0.0f;
#pragma unroll
            for (int i = 0; i < kQ; ++i) u += bf16_to_f32(sK[j][d0 + i]) * St[i];
            u = xor_sum<4>(u);
            if (qid == 0) {
                const float vj = bf16_to_f32(V[((int64_t)(bos + j) * Hv + h) * kGdnV + vr]);
                sW[j][vl] = sB[j] * (vj - expf(sG[j]) * u);
            }
        }
        __syncthreads();

        /* 2) Vp = A @ W (A is lower triangular [L, 64]). */
        for (int i = qid; i < L; i += 4) {
            const uint16_t* ai = A + ((int64_t)(bos + i) * Hv + h) * kGdnChunk;
            float acc = 0.0f;
            for (int j = 0; j <= i; ++j) acc += bf16_to_f32(ai[j]) * sW[j][vl];
            sVp[i][vl] = acc;
        }
        __syncthreads();

        /* 3) P[i][j] = scale * exp(g[i] - g[j]) * dot(Q[i], K[j]) for j <= i.
         * On sm_80+, 4 warps compute Q[64,128] @ K[64,128]^T via BF16 Tensor Core MMA (0 extra smem). */
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
        {
            const int warp  = tid >> 5;
            const int lane  = tid & 31;
            const int gid   = lane >> 2;
            const int tid_g = lane & 3;
            const int r0 = warp * 16 + gid;
            const int r1 = r0 + 8;
            const uint16_t* qp0 = (r0 < L) ? (Q + ((int64_t)(bos + r0) * Hg + hk) * kGdnK) : nullptr;
            const uint16_t* qp1 = (r1 < L) ? (Q + ((int64_t)(bos + r1) * Hg + hk) * kGdnK) : nullptr;
            uint32_t q_frag[8][4];
#pragma unroll
            for (int kt = 0; kt < 8; ++kt) {
                const int d0 = kt * 16 + 2 * tid_g;
                q_frag[kt][0] = qp0 ? ((uint32_t)qp0[d0] | ((uint32_t)qp0[d0 + 1] << 16)) : 0u;
                q_frag[kt][1] = qp1 ? ((uint32_t)qp1[d0] | ((uint32_t)qp1[d0 + 1] << 16)) : 0u;
                q_frag[kt][2] = qp0 ? ((uint32_t)qp0[d0 + 8] | ((uint32_t)qp0[d0 + 9] << 16)) : 0u;
                q_frag[kt][3] = qp1 ? ((uint32_t)qp1[d0 + 8] | ((uint32_t)qp1[d0 + 9] << 16)) : 0u;
            }
            const float g0 = (r0 < L) ? sG[r0] : 0.0f;
            const float g1 = (r1 < L) ? sG[r1] : 0.0f;
#pragma unroll
            for (int nt = 0; nt < 8; ++nt) {
                float c0 = 0.0f, c1 = 0.0f, c2 = 0.0f, c3 = 0.0f;
                const int kn = nt * 8 + gid;
#pragma unroll
                for (int kt = 0; kt < 8; ++kt) {
                    const int d0 = kt * 16 + 2 * tid_g;
                    const uint32_t kb0 = (kn < L) ? *reinterpret_cast<const uint32_t*>(&sK[kn][d0]) : 0u;
                    const uint32_t kb1 = (kn < L) ? *reinterpret_cast<const uint32_t*>(&sK[kn][d0 + 8]) : 0u;
                    gdn_mma_m16n8k16_bf16(c0, c1, c2, c3,
                                          q_frag[kt][0], q_frag[kt][1], q_frag[kt][2], q_frag[kt][3],
                                          kb0, kb1);
                }
                const int j0 = nt * 8 + 2 * tid_g;
                const int j1 = j0 + 1;
                if (r0 < L) {
                    sP[r0][j0] = (j0 <= r0) ? (scale * expf(g0 - sG[j0]) * c0) : 0.0f;
                    sP[r0][j1] = (j1 <= r0) ? (scale * expf(g0 - sG[j1]) * c1) : 0.0f;
                }
                if (r1 < L) {
                    sP[r1][j0] = (j0 <= r1) ? (scale * expf(g1 - sG[j0]) * c2) : 0.0f;
                    sP[r1][j1] = (j1 <= r1) ? (scale * expf(g1 - sG[j1]) * c3) : 0.0f;
                }
            }
        }
#else
        for (int idx = tid; idx < L * L; idx += 128) {
            const int i = idx / L, j = idx % L;
            if (j <= i) {
                const uint16_t* qi = Q + ((int64_t)(bos + i) * Hg + hk) * kGdnK;
                float dot = 0.0f;
                for (int d = 0; d < kGdnK; ++d) dot += bf16_to_f32(qi[d]) * bf16_to_f32(sK[j][d]);
                sP[i][j] = scale * expf(sG[i] - sG[j]) * dot;
            } else {
                sP[i][j] = 0.0f;
            }
        }
#endif
        __syncthreads();

        /* 4) O[i, vr] = scale * exp(g[i]) * dot(Q[i], S[vr]) + sum_{j<=i} sP[i][j] * sVp[j][vl]. */
        for (int i = 0; i < L; ++i) {
            const uint16_t* qi = Q + ((int64_t)(bos + i) * Hg + hk) * kGdnK + d0;
            float qs = 0.0f;
#pragma unroll
            for (int k = 0; k < kQ; ++k) qs += bf16_to_f32(qi[k]) * St[k];
            qs = xor_sum<4>(qs);
            if (qid == 0) {
                float outv = scale * expf(sG[i]) * qs;
                for (int j = 0; j <= i; ++j) outv += sP[i][j] * sVp[j][vl];
                O[((int64_t)(bos + i) * Hv + h) * kGdnV + vr] = f32_to_bf16(outv);
            }
        }

        /* 5) Update state: S = exp(g_last) * S + sum_j Vp[j, vr] * (exp(g_last - g[j]) * K[j]). */
        const float glast = sG[L - 1];
        const float decay = expf(glast);
#pragma unroll
        for (int k = 0; k < kQ; ++k) St[k] *= decay;
        for (int j = 0; j < L; ++j) {
            const float vp_gs = sVp[j][vl] * expf(glast - sG[j]);
#pragma unroll
            for (int k = 0; k < kQ; ++k) St[k] += vp_gs * bf16_to_f32(sK[j][d0 + k]);
        }
        __syncthreads();
    }

    if constexpr (HAS_HT) {
        const int64_t base = (int64_t)slot * st_slot + (int64_t)h * st_head + (int64_t)vr * kGdnK + d0;
#pragma unroll
        for (int i = 0; i < kQ; ++i) st_state<SDT>(ht, base + i, St[i]);
    }
}

/* ================================================================== gdn_recurrent_update
 * Grid: (Hv, n_seq). Block: 512 threads (128 V-rows x 4 K-quads, 32 K elements/thread). */
template <int SDT>
__global__ __launch_bounds__(512) void gdn_recurrent_kernel(
    const uint16_t* __restrict__ Q, int64_t q_hs, int64_t q_ts,
    const uint16_t* __restrict__ K, int64_t k_hs, int64_t k_ts,
    const uint16_t* __restrict__ V, int64_t v_hs, int64_t v_ts,
    const void* __restrict__ AV, int64_t a_p,
    const void* __restrict__ BV, int64_t b_p,
    const void* __restrict__ AL, int64_t al_s,
    const void* __restrict__ DT, int64_t dt_s, int dt_flags,
    void* __restrict__ state, int64_t st_slot, int64_t st_head,
    const int32_t* __restrict__ sidx, int sw, int64_t sidx_p, int anchor,
    const int32_t* __restrict__ nacc, const int32_t* __restrict__ cu,
    const void* __restrict__ Z, int64_t z_hs, int64_t z_ts,
    const void* __restrict__ NW, int64_t nw_s,
    uint16_t* __restrict__ O, int64_t o_hs, int64_t o_ts,
    int Hg, int Hv, float scale, float l2eps, float neps, float spthr, int dact) {
    constexpr int kQ = 32;

    __shared__ float sQn[kGdnK];
    __shared__ float sKn[kGdnK];
    __shared__ float sO[kGdnV];
    __shared__ float sRed[4];

    const int tid = (int)threadIdx.x;
    const int vr  = tid >> 2;    /* 0..127 */
    const int qid = tid & 3;     /* 0..3 */
    const int d0  = qid * kQ;
    const int h   = (int)blockIdx.x;
    const int n   = (int)blockIdx.y;
    const int hk  = h / (Hv / Hg);

    pdl_wait();

    const int bos  = cu[n];
    const int qlen = cu[n + 1] - bos;
    if (qlen <= 0 && !anchor) return;
    if (anchor && qlen > kRecRec) return;

    const int na = nacc ? nacc[n] : 1;
    const int rd = na > 0 ? (na - 1) : 0;
    int slot_in = sidx ? sidx[(int64_t)n * sidx_p + (rd < sw ? rd : (sw - 1))] : n;
    int acol[6] = {0, 0, 0, 0, 0, 0};
    if (anchor) {
        if (na > kRecRec) return;
        int pad = 0;
        for (int c = 0; c < 6; ++c) {
            acol[c] = sidx ? sidx[(int64_t)n * sidx_p + c] : -1;
            pad |= (acol[c] < 0);
        }
        if (pad) return;
        const int64_t mark_off = (int64_t)acol[4] * st_slot + (int64_t)h * st_head + kRecMark;
        const int mv = (int)(ld_state<SDT>(state, mark_off) + 0.5f);
        slot_in = acol[(mv >= 1 && mv <= 3) ? (3 - (mv - 1)) : 2];
    }
    if (slot_in < 0) return;

    const int64_t in_base = (int64_t)slot_in * st_slot + (int64_t)h * st_head + (int64_t)vr * kGdnK + d0;
    float St[kQ];
#pragma unroll
    for (int i = 0; i < kQ; ++i) St[i] = ld_state<SDT>(state, in_base + i);

    const int f_a  = (dt_flags >> 0) & 1;
    const int f_z  = (dt_flags >> 1) & 1;
    const int f_nw = (dt_flags >> 2) & 1;
    const int f_al = (dt_flags >> 3) & 1;
    const int f_dt = (dt_flags >> 4) & 1;
    const int f_b  = (dt_flags >> 5) & 1;

    const float alog = AL ? ld_f_or_bf(AL, (int64_t)h * al_s, f_al) : 0.0f;
    const float dtb  = DT ? ld_f_or_bf(DT, (int64_t)h * dt_s, f_dt) : 0.0f;
    const float dec0 = -expf(alog);

    if (anchor) {
        const int64_t fb = (int64_t)acol[4] * st_slot + (int64_t)h * st_head;
        const int agi = vr >> 5;
        for (int t = 0; t < na; ++t) {
            const int64_t f = fb + (int64_t)t * kRecFstr;
            const float dec = expf(ld_state<SDT>(state, f + kRecGb + 2 * agi));
            const float bt  = ld_state<SDT>(state, f + kRecGb + 2 * agi + 1);
            const float ve  = ld_state<SDT>(state, f + kRecVb + vr);
            float sk2 = 0.0f;
#pragma unroll
            for (int i = 0; i < kQ; ++i) {
                St[i] *= dec;
                sk2 += St[i] * ld_state<SDT>(state, f + agi * kGdnK + d0 + i);
            }
            sk2 = xor_sum<4>(sk2);
            const float au = bt * (ve - sk2);
#pragma unroll
            for (int i = 0; i < kQ; ++i)
                St[i] += au * ld_state<SDT>(state, f + agi * kGdnK + d0 + i);
        }
        __syncthreads();
        const int64_t ap = (int64_t)acol[2] * st_slot + (int64_t)h * st_head + (int64_t)vr * kGdnK + d0;
#pragma unroll
        for (int i = 0; i < kQ; ++i) st_state<SDT>(state, ap + i, St[i]);
        __syncthreads();
        if (tid == 0) {
            for (int c = 0; c < 3; ++c)
                st_state<SDT>(state, (int64_t)acol[c + 3] * st_slot + (int64_t)h * st_head + kRecMark,
                              (float)(c + 1));
        }
        __syncthreads();
    }

    const bool dup_f = anchor && (acol[3] != acol[4] || acol[5] != acol[4]);

    for (int t = 0; t < qlen; ++t) {
        const int tok = bos + t;

        /* Normalize Q and K in first 4 threads. */
        if (tid < 4) {
            const uint16_t* qp = Q + (int64_t)tok * q_ts + (int64_t)hk * q_hs + d0;
            const uint16_t* kp = K + (int64_t)tok * k_ts + (int64_t)hk * k_hs + d0;
            float sq = 0.0f, sk = 0.0f;
            float ql[kQ], kl[kQ];
#pragma unroll
            for (int i = 0; i < kQ; ++i) {
                ql[i] = bf16_to_f32(qp[i]);
                kl[i] = bf16_to_f32(kp[i]);
                sq += ql[i] * ql[i];
                sk += kl[i] * kl[i];
            }
            sq = xor_sum<4>(sq);
            sk = xor_sum<4>(sk);
            const float qs = rsqrtf(sq + l2eps) * scale;
            const float ks = rsqrtf(sk + l2eps);
#pragma unroll
            for (int i = 0; i < kQ; ++i) {
                sQn[d0 + i] = ql[i] * qs;
                sKn[d0 + i] = kl[i] * ks;
            }
        }
        __syncthreads();

        const float av = ld_f_or_bf(AV, (int64_t)tok * a_p + h, f_a);
        const float bv = ld_f_or_bf(BV, (int64_t)tok * b_p + h, f_b);
        const float gv = dec0 * gdn_softplus(av + dtb, spthr);
        const float bt = gdn_sigmoid(bv);
        const float dec = expf(gv);
        const float ve = bf16_to_f32(V[(int64_t)tok * v_ts + (int64_t)h * v_hs + vr]);

        /* Record anchor factors if anchor form. */
        if (anchor) {
            for (int c = 0; c < 3; ++c) {
                if (c != 1 && !dup_f) continue;
                const int64_t f = (int64_t)acol[c + 3] * st_slot + (int64_t)h * st_head + (int64_t)t * kRecFstr;
                if (vr < 4) {
#pragma unroll
                    for (int i = 0; i < kQ; ++i)
                        st_state<SDT>(state, f + vr * kGdnK + d0 + i, sKn[d0 + i]);
                    if (qid == 0) {
                        st_state<SDT>(state, f + kRecGb + 2 * vr, gv);
                        st_state<SDT>(state, f + kRecGb + 2 * vr + 1, bt);
                    }
                }
                if (qid == 0) st_state<SDT>(state, f + kRecVb + vr, ve);
            }
        }

        /* Delta rule update. */
        float sk2 = 0.0f;
#pragma unroll
        for (int i = 0; i < kQ; ++i) {
            St[i] *= dec;
            sk2 += St[i] * sKn[d0 + i];
        }
        sk2 = xor_sum<4>(sk2);
        const float uu = bt * (ve - sk2);

        float ov = 0.0f;
#pragma unroll
        for (int i = 0; i < kQ; ++i) {
            St[i] += uu * sKn[d0 + i];
            ov += St[i] * sQn[d0 + i];
        }
        ov = xor_sum<4>(ov);
        if (qid == 0) sO[vr] = ov;

        /* Per-candidate state write for this token's slot. */
        if (!anchor) {
            const int slot_out = sidx ? sidx[(int64_t)n * sidx_p + (t < sw ? t : (sw - 1))] : n;
            if (slot_out >= 0) {
                const int64_t out_base =
                    (int64_t)slot_out * st_slot + (int64_t)h * st_head + (int64_t)vr * kGdnK + d0;
#pragma unroll
                for (int i = 0; i < kQ; ++i) st_state<SDT>(state, out_base + i, St[i]);
            }
        }
        __syncthreads();

        /* Gated RMSNorm over V = 128 channels (first 128 threads = 4 warps). */
        if (tid < kGdnV) {
            const float x = sO[tid];
            float sq = wave_sum(x * x);
            if ((tid & 31) == 0) sRed[tid >> 5] = sq;
        }
        __syncthreads();
        if (tid < kGdnV) {
            const float tot = sRed[0] + sRed[1] + sRed[2] + sRed[3];
            const float inv = rsqrtf(tot / (float)kGdnV + neps);
            float r = sO[tid] * inv;
            if (NW) r *= ld_f_or_bf(NW, (int64_t)tid * nw_s, f_nw);
            if (Z) {
                const float zz = ld_f_or_bf(Z, (int64_t)tok * z_ts + (int64_t)h * z_hs + tid, f_z);
                r *= (dact == 1 ? gdn_sigmoid(zz) : gdn_silu(zz));
            }
            O[(int64_t)tok * o_ts + (int64_t)h * o_hs + tid] = f32_to_bf16(r);
        }
        __syncthreads();
    }
    pdl_launch_dependents();
}

/* ================================================================== conv pass for decode fold */
__global__ __launch_bounds__(256) void gdn_conv_decode_kernel(
    const uint16_t* __restrict__ X, int64_t x_pitch,
    const void* __restrict__ CW, int64_t cw_pitch, int cw_f32,
    const void* __restrict__ CB, int cb_f32,
    uint16_t* __restrict__ CST, int64_t cs_s0, int64_t cs_s1, int64_t cs_s2,
    const int32_t* __restrict__ CID, const int32_t* __restrict__ NA,
    const int32_t* __restrict__ CU, uint16_t* __restrict__ scratch_qkv,
    int n_seq, int T, int conv_dim, int Hg, int Hv) {
    const int64_t idx = (int64_t)blockIdx.x * 256 + (int64_t)threadIdx.x;
    pdl_wait();
    if (idx >= (int64_t)n_seq * conv_dim) {
        pdl_launch_dependents();
        return;
    }

    const int n = (int)(idx / conv_dim);
    const int c = (int)(idx % conv_dim);
    const int bos = CU[n];
    const int slen = CU[n + 1] - bos;
    if (slen <= 0) return;

    const int slot = CID[n];
    if (slot < 0) return;
    const int off = NA ? (NA[n] - 1) : 0;

    const int64_t cs_base = (int64_t)slot * cs_s0 + (int64_t)c * cs_s1;
    float h0 = bf16_to_f32(CST[cs_base + (off + 0) * cs_s2]);
    float h1 = bf16_to_f32(CST[cs_base + (off + 1) * cs_s2]);
    float h2 = bf16_to_f32(CST[cs_base + (off + 2) * cs_s2]);

    float w0, w1, w2, w3;
    if (cw_f32) {
        const float* wp = reinterpret_cast<const float*>(CW) + (int64_t)c * cw_pitch;
        w0 = wp[0]; w1 = wp[1]; w2 = wp[2]; w3 = wp[3];
    } else {
        const uint16_t* wp = reinterpret_cast<const uint16_t*>(CW) + (int64_t)c * cw_pitch;
        w0 = bf16_to_f32(wp[0]); w1 = bf16_to_f32(wp[1]);
        w2 = bf16_to_f32(wp[2]); w3 = bf16_to_f32(wp[3]);
    }
    const float bias = CB ? (cb_f32 ? reinterpret_cast<const float*>(CB)[c]
                                    : bf16_to_f32(reinterpret_cast<const uint16_t*>(CB)[c]))
                          : 0.0f;

    /* Scratch layout: Q[T, Hg*128], K[T, Hg*128], V[T, Hv*128] contiguous bf16. */
    const int q_dim = Hg * kGdnK;
    const int k_dim = Hg * kGdnK;
    const int v_dim = Hv * kGdnV;
    uint16_t* dst_base = nullptr;
    int dst_stride = 0, dst_col = 0;
    if (c < q_dim) {
        dst_base = scratch_qkv;
        dst_stride = q_dim;
        dst_col = c;
    } else if (c < q_dim + k_dim) {
        dst_base = scratch_qkv + (int64_t)T * q_dim;
        dst_stride = k_dim;
        dst_col = c - q_dim;
    } else {
        dst_base = scratch_qkv + (int64_t)T * (q_dim + k_dim);
        dst_stride = v_dim;
        dst_col = c - q_dim - k_dim;
    }

    /* Update conv_state rolling history: shift h1, h2 to [0, 1], then tokens at [2 + t]. */
    CST[cs_base + 0 * cs_s2] = f32_to_bf16(h1);
    CST[cs_base + 1 * cs_s2] = f32_to_bf16(h2);

    float tap0 = h0, tap1 = h1, tap2 = h2;
    for (int t = 0; t < slen; ++t) {
        const uint16_t xb = X[(int64_t)(bos + t) * x_pitch + c];
        CST[cs_base + (t + 2) * cs_s2] = xb;
        const float tap3 = bf16_to_f32(xb);
        const float acc = bias + tap0 * w0 + tap1 * w1 + tap2 * w2 + tap3 * w3;
        dst_base[(int64_t)(bos + t) * dst_stride + dst_col] = f32_to_bf16(gdn_silu(acc));
        tap0 = tap1;
        tap1 = tap2;
        tap2 = tap3;
    }
    pdl_launch_dependents();
}

/* ================================================================== host helpers */
bool gdn_state_strides(const RadTensor* t, int64_t K, int64_t min_slots, int64_t Hv,
                       int64_t* st_slot, int64_t* st_head) {
    if (t->rank == 4) {
        if (t->stride[3] != 1 || t->stride[2] != K) return false;
        if (t->shape[0] < min_slots || t->shape[1] < Hv || t->shape[3] < K) return false;
        *st_slot = t->stride[0];
        *st_head = t->stride[1];
        return true;
    }
    if (t->rank == 3) {
        if (t->stride[2] != 1 || t->stride[1] != K) return false;
        *st_slot = 0;
        *st_head = t->stride[0];
        return true;
    }
    return false;
}

int conv_recurrent_launch(const RadArgs* a, RadStream stream, int had) {
    if (!a || !a->t || a->n_t < 16) return RAD_E_INVAL;
    const RadTensor* X   = cu_opt(a, 0);
    const RadTensor* CW  = cu_opt(a, 1);
    const RadTensor* CB  = cu_opt(a, 2);
    const RadTensor* CST = cu_opt(a, 3);
    const RadTensor* CID = cu_opt(a, 4);
    const RadTensor* AV  = cu_opt(a, 5);
    const RadTensor* BV  = cu_opt(a, 6);
    const RadTensor* AL  = cu_opt(a, 7);
    const RadTensor* DT  = cu_opt(a, 8);
    const RadTensor* S   = cu_opt(a, 9);
    const RadTensor* SI  = cu_opt(a, 10);
    const RadTensor* NA  = cu_opt(a, 11);
    const RadTensor* CU  = cu_opt(a, 12);
    const RadTensor* Z   = cu_opt(a, 13);
    const RadTensor* NW  = cu_opt(a, 14);
    const RadTensor* O   = cu_opt(a, 15);
    const RadTensor* OQ  = had ? cu_opt(a, 16) : nullptr;
    const RadTensor* OS  = had ? cu_opt(a, 17) : nullptr;

    if (!X || !CW || !CST || !CID || !AV || !BV || !AL || !DT || !S || !SI || !CU || !Z || !NW || !O)
        return RAD_E_INVAL;
    if (had && (!OQ || !OS)) return RAD_E_INVAL;

    const char* sf = cu_gets(a, "state_form");
    const int anchor = sf && std::strcmp(sf, "anchor") == 0;
    if (sf && !anchor && std::strcmp(sf, "per_candidate") != 0) return RAD_E_UNSUPPORTED;

    if (cu_geti_or(a, "head_k", kGdnK) != kGdnK || cu_geti_or(a, "head_v", kGdnV) != kGdnV ||
        cu_geti_or(a, "conv_width", 4) != 4)
        return RAD_E_UNSUPPORTED;

    if (X->dtype != RAD_BF16 || CST->dtype != RAD_BF16 || O->dtype != RAD_BF16) return RAD_E_DTYPE;
    if (CW->dtype != RAD_BF16 && CW->dtype != RAD_F32) return RAD_E_DTYPE;
    if (CB && CB->dtype != RAD_BF16 && CB->dtype != RAD_F32) return RAD_E_DTYPE;
    if (CID->dtype != RAD_I32 || CU->dtype != RAD_I32) return RAD_E_DTYPE;
    if (NA && NA->dtype != RAD_I32) return RAD_E_DTYPE;

    int64_t T = 0, Hv = 0, o_hs = 0, o_ts = 0;
    if (!cu_plane3(O, kGdnV, &T, &Hv, &o_hs, &o_ts) || T <= 0 || Hv <= 0) return RAD_E_SHAPE;

    const int64_t conv_dim = CW->rank >= 2 ? CW->shape[0] : (cu_numel(CW) / 4);
    const int64_t qk_dim = conv_dim - Hv * kGdnV;
    if (qk_dim <= 0 || (qk_dim % (2 * kGdnK)) != 0) return RAD_E_SHAPE;
    const int64_t Hg = qk_dim / (2 * kGdnK);
    if (Hg <= 0 || (Hv % Hg) != 0) return RAD_E_SHAPE;

    int64_t x_pitch = 0, cw_pitch = 0;
    if (!cu_row_pitch(X, conv_dim, T, &x_pitch) || !cu_row_pitch(CW, 4, conv_dim, &cw_pitch))
        return RAD_E_STRIDE;
    if (CST->rank != 3 || CST->stride[2] != 1 || CST->shape[1] != conv_dim) return RAD_E_STRIDE;

    const int64_t n_seq = CU->shape[CU->rank - 1] - 1;
    if (n_seq <= 0 || cu_numel(CID) < n_seq) return RAD_E_SHAPE;

    auto fl = [](const RadTensor* t, int bit) {
        const int bf = t && t->dtype == RAD_BF16;
        return (!t || t->dtype == RAD_F32 || bf) ? (bf << bit) : -1;
    };
    const int dt_flags = fl(AV, 0) | fl(Z, 1) | fl(NW, 2) | fl(AL, 3) | fl(DT, 4) | fl(BV, 5);
    if (dt_flags < 0) return RAD_E_DTYPE;

    int dact = 0;
    if (const char* acts = cu_gets(a, "act")) {
        if (std::strcmp(acts, "silu") == 0) dact = 0;
        else if (std::strcmp(acts, "sigmoid") == 0) dact = 1;
        else return RAD_E_UNSUPPORTED;
    }

    int64_t a_p = 0, b_p = 0;
    if (!cu_row_pitch(AV, Hv, T, &a_p) || !cu_row_pitch(BV, Hv, T, &b_p)) return RAD_E_STRIDE;

    int64_t z_hs = 0, z_ts = 0;
    if (Z->rank == 2) {
        if (Z->stride[1] != 1 || Z->shape[1] < Hv * kGdnV || Z->shape[0] < T) return RAD_E_SHAPE;
        z_ts = Z->stride[0];
        z_hs = kGdnV;
    } else {
        int64_t Tz = 0, Hz = 0;
        if (!cu_plane3(Z, kGdnV, &Tz, &Hz, &z_hs, &z_ts) || Tz != T || Hz != Hv) return RAD_E_SHAPE;
    }

    const uint32_t st_dt = S->dtype;
    if (st_dt != RAD_F32 && st_dt != RAD_F16) return RAD_E_DTYPE;
    int64_t st_slot = 0, st_head = 0;
    if (!gdn_state_strides(S, kGdnK, 1, Hv, &st_slot, &st_head)) return RAD_E_STRIDE;
    if (anchor && st_slot <= 0) return RAD_E_SHAPE;

    if (SI->dtype != RAD_I32 && SI->dtype != RAD_U32) return RAD_E_DTYPE;
    const int sw = (int)(SI->rank >= 2 ? SI->shape[SI->rank - 1] : 1);
    const int64_t sidx_p = SI->rank >= 2 ? SI->stride[SI->rank - 2] : SI->stride[0];
    if (anchor && sw < 6) return RAD_E_SHAPE;

    const int64_t need_scratch = T * conv_dim * (int64_t)sizeof(uint16_t);
    if (!a->scratch || a->scratch_bytes < need_scratch) return RAD_E_NOMEM;

    uint16_t* sc_qkv = reinterpret_cast<uint16_t*>(a->scratch);
    uint16_t* sc_q = sc_qkv;
    uint16_t* sc_k = sc_qkv + T * Hg * kGdnK;
    uint16_t* sc_v = sc_k   + T * Hg * kGdnK;

    cudaStream_t cs = (cudaStream_t)stream;

    /* Pass 1: Depthwise causal convolution + conv_state rolling window update. */
    const int64_t conv_items = n_seq * conv_dim;
    launch_pdl(gdn_conv_decode_kernel, dim3((unsigned)((conv_items + 255) / 256)), dim3(256), 0, cs,
               (const uint16_t*)X->data, x_pitch, CW->data, cw_pitch, CW->dtype == RAD_F32 ? 1 : 0,
               CB ? CB->data : nullptr, (CB && CB->dtype == RAD_F32) ? 1 : 0,
               (uint16_t*)CST->data, CST->stride[0], CST->stride[1], CST->stride[2],
               (const int32_t*)CID->data, NA ? (const int32_t*)NA->data : nullptr,
               (const int32_t*)CU->data, sc_qkv, (int)n_seq, (int)T, (int)conv_dim, (int)Hg, (int)Hv);
    if (cudaGetLastError() != cudaSuccess) return RAD_E_DEVICE;

    /* Pass 2: GDN recurrence over convolved Q, K, V in scratch -> O + state update. */
    const float fscale = (float)rad_args_getf_or(a, "scale", 1.0);
    const float l2eps  = (float)rad_args_getf_or(a, "l2_eps", 1e-6);
    const float neps   = (float)rad_args_getf_or(a, "eps", 1e-6);
    const float spthr  = (float)rad_args_getf_or(a, "softplus_thr", 20.0);
    const int64_t al_s = AL->stride[AL->rank - 1];
    const int64_t dt_s = DT->stride[DT->rank - 1];
    const int64_t nw_s = NW->stride[NW->rank - 1];

    const dim3 rgrid((unsigned)Hv, (unsigned)n_seq);
    if (st_dt == RAD_F16) {
        launch_pdl(gdn_recurrent_kernel<1>, rgrid, dim3(512), 0, cs,
                   sc_q, (int64_t)kGdnK, (int64_t)(Hg * kGdnK),
                   sc_k, (int64_t)kGdnK, (int64_t)(Hg * kGdnK),
                   sc_v, (int64_t)kGdnV, (int64_t)(Hv * kGdnV),
                   AV->data, a_p, BV->data, b_p, AL->data, al_s, DT->data, dt_s, dt_flags,
                   S->data, st_slot, st_head, (const int32_t*)SI->data, sw, sidx_p, anchor,
                   NA ? (const int32_t*)NA->data : nullptr, (const int32_t*)CU->data,
                   Z->data, z_hs, z_ts, NW->data, nw_s, (uint16_t*)O->data, o_hs, o_ts,
                   (int)Hg, (int)Hv, fscale, l2eps, neps, spthr, dact);
    } else {
        launch_pdl(gdn_recurrent_kernel<0>, rgrid, dim3(512), 0, cs,
                   sc_q, (int64_t)kGdnK, (int64_t)(Hg * kGdnK),
                   sc_k, (int64_t)kGdnK, (int64_t)(Hg * kGdnK),
                   sc_v, (int64_t)kGdnV, (int64_t)(Hv * kGdnV),
                   AV->data, a_p, BV->data, b_p, AL->data, al_s, DT->data, dt_s, dt_flags,
                   S->data, st_slot, st_head, (const int32_t*)SI->data, sw, sidx_p, anchor,
                   NA ? (const int32_t*)NA->data : nullptr, (const int32_t*)CU->data,
                   Z->data, z_hs, z_ts, NW->data, nw_s, (uint16_t*)O->data, o_hs, o_ts,
                   (int)Hg, (int)Hv, fscale, l2eps, neps, spthr, dact);
    }
    if (cudaGetLastError() != cudaSuccess) return RAD_E_DEVICE;

    /* Pass 3 (for _had): run had_quant_act_i8g over O -> OQ, OS. */
    if (had) {
        const int64_t qgrp = had == 2 ? 256 : 128;
        RadTensor o2d = *O;
        o2d.rank = 2;
        o2d.shape[0] = T;
        o2d.shape[1] = Hv * kGdnV;
        o2d.stride[0] = o_ts;
        o2d.stride[1] = 1;
        const RadTensor ts[3] = { o2d, *OQ, *OS };
        const RadParam ps[3] = { RAD_INT("n", Hv * kGdnV), RAD_INT("group", qgrp),
                                 RAD_STR("dtype", "bf16") };
        RadArgs ha{};
        ha.t = ts;
        ha.n_t = 3;
        ha.p = ps;
        ha.n_p = 3;
        ha.rank = a->rank;
        ha.world_size = a->world_size;
        return cu_rad_had_quant_act_i8g(&ha, stream);
    }
    return RAD_OK;
}

}  // namespace

extern "C" int cu_rad_gdn_kkt_solve(const RadArgs* a, RadStream stream) {
    if (!a || !a->t || a->n_t < 5) return RAD_E_INVAL;
    const RadTensor* k  = cu_opt(a, 0);
    const RadTensor* bt = cu_opt(a, 1);
    const RadTensor* g  = cu_opt(a, 2);
    const RadTensor* cu = cu_opt(a, 3);
    const RadTensor* A  = cu_opt(a, 4);
    if (!k || !bt || !g || !cu || !A) return RAD_E_INVAL;
    if (k->dtype != RAD_BF16 || A->dtype != RAD_BF16 || bt->dtype != RAD_F32 || g->dtype != RAD_F32)
        return RAD_E_DTYPE;
    if (cu->dtype != RAD_I32 || cu->rank < 1 || cu->shape[cu->rank - 1] < 2) return RAD_E_SHAPE;
    if (cu_geti_or(a, "head_k", kGdnK) != kGdnK || cu_geti_or(a, "chunk", kGdnChunk) != kGdnChunk)
        return RAD_E_UNSUPPORTED;

    const int N = (int)(cu->shape[cu->rank - 1] - 1);
    int64_t T = 0, Hg = 0, q_hs = 0, q_ts = 0;
    if (!cu_plane3(k, kGdnK, &T, &Hg, &q_hs, &q_ts) || q_hs != kGdnK || q_ts != Hg * kGdnK)
        return RAD_E_SHAPE;
    const int64_t Hv = cu_numel(bt) / T;
    if (Hv <= 0 || Hg <= 0 || (Hv % Hg) != 0) return RAD_E_SHAPE;
    if (cu_numel(g) < T * Hv || cu_numel(A) < T * Hv * kGdnChunk) return RAD_E_SHAPE;

    const int nchunk_ub = (int)((T + kGdnChunk - 1) / kGdnChunk) + N;
    const dim3 grid((unsigned)nchunk_ub, (unsigned)Hv);
    gdn_kkt_solve_kernel<<<grid, 128, 0, (cudaStream_t)stream>>>(
        (const uint16_t*)k->data, (const float*)bt->data, (const float*)g->data,
        (uint16_t*)A->data, (const int32_t*)cu->data, N, (int)Hv, (int)Hg);
    return cudaGetLastError() == cudaSuccess ? RAD_OK : RAD_E_DEVICE;
}

extern "C" int cu_rad_gdn_chunk_scan(const RadArgs* a, RadStream stream) {
    if (!a || !a->t || a->n_t < 9) return RAD_E_INVAL;
    const RadTensor* q    = cu_opt(a, 0);
    const RadTensor* k    = cu_opt(a, 1);
    const RadTensor* v    = cu_opt(a, 2);
    const RadTensor* A    = cu_opt(a, 3);
    const RadTensor* g    = cu_opt(a, 4);
    const RadTensor* bt   = cu_opt(a, 5);
    const RadTensor* h0   = cu_opt(a, 6);
    const RadTensor* cu   = cu_opt(a, 7);
    const RadTensor* o    = cu_opt(a, 8);
    const RadTensor* ht   = cu_opt(a, 9);
    const RadTensor* sidx = cu_opt(a, 10);
    if (!q || !k || !v || !A || !g || !bt || !cu || !o) return RAD_E_INVAL;
    if (q->dtype != RAD_BF16 || k->dtype != RAD_BF16 || v->dtype != RAD_BF16 ||
        A->dtype != RAD_BF16 || o->dtype != RAD_BF16 || g->dtype != RAD_F32 || bt->dtype != RAD_F32)
        return RAD_E_DTYPE;
    if (cu->dtype != RAD_I32 || cu->rank < 1 || cu->shape[cu->rank - 1] < 2) return RAD_E_SHAPE;
    if (cu_geti_or(a, "head_k", kGdnK) != kGdnK || cu_geti_or(a, "head_v", kGdnV) != kGdnV ||
        cu_geti_or(a, "chunk", kGdnChunk) != kGdnChunk)
        return RAD_E_UNSUPPORTED;

    const int N = (int)(cu->shape[cu->rank - 1] - 1);
    int64_t T = 0, Hg = 0, hs = 0, ts = 0;
    if (!cu_plane3(q, kGdnK, &T, &Hg, &hs, &ts)) return RAD_E_SHAPE;
    const int64_t Hv = cu_numel(bt) / T;
    if (Hv <= 0 || Hg <= 0 || (Hv % Hg) != 0) return RAD_E_SHAPE;

    uint32_t st_dt = h0 ? h0->dtype : (ht ? ht->dtype : RAD_F32);
    if (st_dt != RAD_F32 && st_dt != RAD_F16) return RAD_E_DTYPE;
    if ((h0 && h0->dtype != st_dt) || (ht && ht->dtype != st_dt)) return RAD_E_DTYPE;

    int64_t st_slot = Hv * kGdnV * kGdnK, st_head = kGdnV * kGdnK;
    const int64_t min_s = sidx ? 1 : (int64_t)N;
    if (h0 && !gdn_state_strides(h0, kGdnK, min_s, Hv, &st_slot, &st_head)) return RAD_E_STRIDE;
    if (ht) {
        int64_t hs2 = st_slot, hh2 = st_head;
        if (!gdn_state_strides(ht, kGdnK, min_s, Hv, &hs2, &hh2)) return RAD_E_STRIDE;
        if (h0 && (hs2 != st_slot || hh2 != st_head)) return RAD_E_STRIDE;
        st_slot = hs2; st_head = hh2;
    }

    int64_t sidx_str = 1;
    if (sidx) {
        if (sidx->dtype != RAD_I32 && sidx->dtype != RAD_U32) return RAD_E_DTYPE;
        sidx_str = sidx->stride[0];
    }

    const float scale = (float)rad_args_getf_or(a, "scale", 1.0);
    const dim3 grid(4u, (unsigned)Hv, (unsigned)N);
    cudaStream_t cs = (cudaStream_t)stream;

#define CU_CS(SDT, H0B, HTB)                                                                        \
    gdn_chunk_scan_kernel<SDT, H0B, HTB><<<grid, 128, 0, cs>>>(                                     \
        (const uint16_t*)q->data, (const uint16_t*)k->data, (const uint16_t*)v->data,               \
        (const uint16_t*)A->data, (const float*)g->data, (const float*)bt->data,                    \
        h0 ? h0->data : nullptr, (uint16_t*)o->data, ht ? ht->data : nullptr,                       \
        (const int32_t*)cu->data, sidx ? (const int32_t*)sidx->data : nullptr, sidx_str,            \
        st_slot, st_head, (int)Hv, (int)Hg, scale)
#define CU_CS_PICK(SDT)                                                                             \
    do {                                                                                            \
        if (h0 && ht) CU_CS(SDT, true, true);                                                       \
        else if (h0)  CU_CS(SDT, true, false);                                                      \
        else if (ht)  CU_CS(SDT, false, true);                                                      \
        else          CU_CS(SDT, false, false);                                                     \
    } while (0)
    if (st_dt == RAD_F16) CU_CS_PICK(1);
    else                  CU_CS_PICK(0);
#undef CU_CS_PICK
#undef CU_CS
    return cudaGetLastError() == cudaSuccess ? RAD_OK : RAD_E_DEVICE;
}

extern "C" int cu_rad_gdn_recurrent_update(const RadArgs* a, RadStream stream) {
    if (!a || !a->t || a->n_t < 14) return RAD_E_INVAL;
    const RadTensor* Q  = cu_opt(a, 0);
    const RadTensor* K  = cu_opt(a, 1);
    const RadTensor* V  = cu_opt(a, 2);
    const RadTensor* AV = cu_opt(a, 3);
    const RadTensor* BV = cu_opt(a, 4);
    const RadTensor* AL = cu_opt(a, 5);
    const RadTensor* DT = cu_opt(a, 6);
    const RadTensor* S  = cu_opt(a, 7);
    const RadTensor* SI = cu_opt(a, 8);
    const RadTensor* NA = cu_opt(a, 9);
    const RadTensor* CU = cu_opt(a, 10);
    const RadTensor* Z  = cu_opt(a, 11);
    const RadTensor* NW = cu_opt(a, 12);
    const RadTensor* O  = cu_opt(a, 13);
    if (cu_opt(a, 14) || cu_opt(a, 15)) return RAD_E_UNSUPPORTED;
    if (!Q || !K || !V || !AV || !BV || !S || !CU || !O) return RAD_E_INVAL;

    const char* sf = cu_gets(a, "state_form");
    const int anchor = sf && std::strcmp(sf, "anchor") == 0;
    if (sf && !anchor && std::strcmp(sf, "per_candidate") != 0) return RAD_E_UNSUPPORTED;
    if (cu_geti_or(a, "head_k", kGdnK) != kGdnK || cu_geti_or(a, "head_v", kGdnV) != kGdnV)
        return RAD_E_UNSUPPORTED;
    if (Q->dtype != RAD_BF16 || K->dtype != RAD_BF16 || V->dtype != RAD_BF16 || O->dtype != RAD_BF16)
        return RAD_E_DTYPE;

    auto fl = [](const RadTensor* t, int bit) {
        const int bf = t && t->dtype == RAD_BF16;
        return (!t || t->dtype == RAD_F32 || bf) ? (bf << bit) : -1;
    };
    const int dt_flags = fl(AV, 0) | fl(Z, 1) | fl(NW, 2) | fl(AL, 3) | fl(DT, 4) | fl(BV, 5);
    if (dt_flags < 0) return RAD_E_DTYPE;

    int dact = 0;
    if (const char* acts = cu_gets(a, "act")) {
        if (std::strcmp(acts, "silu") == 0) dact = 0;
        else if (std::strcmp(acts, "sigmoid") == 0) dact = 1;
        else return RAD_E_UNSUPPORTED;
    }

    int64_t T = 0, Hg = 0, q_hs = 0, q_ts = 0;
    int64_t Tk = 0, Hgk = 0, k_hs = 0, k_ts = 0;
    int64_t Tv = 0, Hv = 0, v_hs = 0, v_ts = 0;
    int64_t To = 0, Ho = 0, o_hs = 0, o_ts = 0;
    if (!cu_plane3(Q, kGdnK, &T, &Hg, &q_hs, &q_ts) ||
        !cu_plane3(K, kGdnK, &Tk, &Hgk, &k_hs, &k_ts) || Tk != T || Hgk != Hg ||
        !cu_plane3(V, kGdnV, &Tv, &Hv, &v_hs, &v_ts) || Tv != T ||
        !cu_plane3(O, kGdnV, &To, &Ho, &o_hs, &o_ts) || To != T || Ho != Hv)
        return RAD_E_SHAPE;
    if (Hg <= 0 || Hv <= 0 || (Hv % Hg) != 0) return RAD_E_SHAPE;

    int64_t a_p = 0, b_p = 0;
    if (!cu_row_pitch(AV, Hv, T, &a_p) || !cu_row_pitch(BV, Hv, T, &b_p)) return RAD_E_STRIDE;

    int64_t z_hs = 0, z_ts = 0;
    if (Z) {
        if (Z->rank == 2) {
            if (Z->stride[1] != 1 || Z->shape[1] < Hv * kGdnV || Z->shape[0] < T) return RAD_E_SHAPE;
            z_ts = Z->stride[0]; z_hs = kGdnV;
        } else {
            int64_t Tz = 0, Hz = 0;
            if (!cu_plane3(Z, kGdnV, &Tz, &Hz, &z_hs, &z_ts) || Tz != T || Hz != Hv)
                return RAD_E_SHAPE;
        }
    }

    if (CU->dtype != RAD_I32 || CU->rank < 1 || CU->shape[CU->rank - 1] < 2) return RAD_E_SHAPE;
    const int64_t n_seq = CU->shape[CU->rank - 1] - 1;
    if (NA && (NA->dtype != RAD_I32 || cu_numel(NA) < n_seq)) return RAD_E_SHAPE;

    const uint32_t st_dt = S->dtype;
    if (st_dt != RAD_F32 && st_dt != RAD_F16) return RAD_E_DTYPE;
    int64_t st_slot = 0, st_head = 0;
    if (!gdn_state_strides(S, kGdnK, SI ? 1 : n_seq, Hv, &st_slot, &st_head)) return RAD_E_STRIDE;
    if (anchor && (st_slot <= 0 || !SI || T > (int64_t)kRecRec * n_seq)) return RAD_E_SHAPE;

    int sw = 1;
    int64_t sidx_p = 1;
    if (SI) {
        if (SI->dtype != RAD_I32 && SI->dtype != RAD_U32) return RAD_E_DTYPE;
        sw = (int)(SI->rank >= 2 ? SI->shape[SI->rank - 1] : 1);
        sidx_p = SI->rank >= 2 ? SI->stride[SI->rank - 2] : SI->stride[0];
    }
    if (anchor && sw < 6) return RAD_E_SHAPE;

    const float scale = (float)rad_args_getf_or(a, "scale", 1.0);
    const float l2eps = (float)rad_args_getf_or(a, "l2_eps", 1e-6);
    const float neps  = (float)rad_args_getf_or(a, "eps", 1e-6);
    const float spthr = (float)rad_args_getf_or(a, "softplus_thr", 20.0);
    const int64_t al_s = AL ? AL->stride[AL->rank - 1] : 1;
    const int64_t dt_s = DT ? DT->stride[DT->rank - 1] : 1;
    const int64_t nw_s = NW ? NW->stride[NW->rank - 1] : 1;

    const dim3 grid((unsigned)Hv, (unsigned)n_seq);
    cudaStream_t cs = (cudaStream_t)stream;
    if (st_dt == RAD_F16) {
        launch_pdl(gdn_recurrent_kernel<1>, grid, dim3(512), 0, cs,
                   (const uint16_t*)Q->data, q_hs, q_ts, (const uint16_t*)K->data, k_hs, k_ts,
                   (const uint16_t*)V->data, v_hs, v_ts, AV->data, a_p, BV->data, b_p,
                   AL ? AL->data : nullptr, al_s, DT ? DT->data : nullptr, dt_s, dt_flags,
                   S->data, st_slot, st_head, SI ? (const int32_t*)SI->data : nullptr, sw, sidx_p, anchor,
                   NA ? (const int32_t*)NA->data : nullptr, (const int32_t*)CU->data,
                   Z ? Z->data : nullptr, z_hs, z_ts, NW ? NW->data : nullptr, nw_s,
                   (uint16_t*)O->data, o_hs, o_ts, (int)Hg, (int)Hv, scale, l2eps, neps, spthr, dact);
    } else {
        launch_pdl(gdn_recurrent_kernel<0>, grid, dim3(512), 0, cs,
                   (const uint16_t*)Q->data, q_hs, q_ts, (const uint16_t*)K->data, k_hs, k_ts,
                   (const uint16_t*)V->data, v_hs, v_ts, AV->data, a_p, BV->data, b_p,
                   AL ? AL->data : nullptr, al_s, DT ? DT->data : nullptr, dt_s, dt_flags,
                   S->data, st_slot, st_head, SI ? (const int32_t*)SI->data : nullptr, sw, sidx_p, anchor,
                   NA ? (const int32_t*)NA->data : nullptr, (const int32_t*)CU->data,
                   Z ? Z->data : nullptr, z_hs, z_ts, NW ? NW->data : nullptr, nw_s,
                   (uint16_t*)O->data, o_hs, o_ts, (int)Hg, (int)Hv, scale, l2eps, neps, spthr, dact);
    }
    return cudaGetLastError() == cudaSuccess ? RAD_OK : RAD_E_DEVICE;
}

extern "C" int cu_rad_gdn_conv_recurrent_update(const RadArgs* a, RadStream stream) {
    return conv_recurrent_launch(a, stream, 0);
}

extern "C" int cu_rad_gdn_conv_recurrent_update_had(const RadArgs* a, RadStream stream) {
    if (!a) return RAD_E_INVAL;
    const int64_t grp = cu_geti_or(a, "group", kGdnV);
    if (grp != kGdnV && grp != 2 * kGdnV) return RAD_E_UNSUPPORTED;
    return conv_recurrent_launch(a, stream, grp == 2 * kGdnV ? 2 : 1);
}

extern "C" int64_t cu_rad_gdn_conv_recurrent_scratch(const RadArgs* a) {
    if (!a) return 0;
    int64_t T = 0, conv_dim = 0;
    if (a->t && a->n_t >= 2) {
        const RadTensor* X  = &a->t[0];
        const RadTensor* CW = &a->t[1];
        conv_dim = CW->rank >= 2 ? CW->shape[0] : (cu_numel(CW) / 4);
        T = X->rank >= 2 ? X->shape[0] : (conv_dim > 0 ? cu_numel(X) / conv_dim : 0);
    } else {
        const int64_t Hk = cu_geti_or(a, "n_head_k", 0);
        const int64_t Hv = cu_geti_or(a, "n_head_v", 0);
        const int64_t hk = cu_geti_or(a, "head_k", 0);
        const int64_t hv = cu_geti_or(a, "head_v", 0);
        const int64_t M  = cu_geti_or(a, "q_len", 0);
        const int64_t S  = cu_geti_or(a, "n_seq", 1);
        conv_dim = 2 * Hk * hk + Hv * hv;
        T = S * M;
    }
    if (T <= 0 || conv_dim <= 0) return 0;
    const int64_t bytes = T * conv_dim * (int64_t)sizeof(uint16_t);
    return (bytes + 255) & ~255LL;
}
