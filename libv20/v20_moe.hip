/* v20_moe.hip -- High-throughput wave64 Mixture-of-Experts kernels for Vega 20 (MI60, gfx906):
 *
 *   1. v20_rad_moe_scatter / v20_rad_moe_scatter_inv (+ scratch)
 *      Stable counting sort of routing slots by local expert id (n_expert <= 512),
 *      supporting expert_base and protect. Small path (T <= 1024): single wave64 workgroup
 *      with zero-LDS DPP wave prefix scan; general path (T > 1024): 3-pass tiled histogram/scan/place.
 *   1b. v20_rad_router_gemm_topk_scatter
 *      Fused wave64 bf16 router GEMM (multi-row MT<=8 weight reuse + optional shared gate) +
 *      exact lower-id tie-breaking, NaN/Inf-safe softmax top-k (lane-parked, zero local scratch) +
 *      single-WG stable scatter (1 <= M <= 64, M*top_k <= 1024).
 *   2. v20_rad_moe_gather / v20_rad_moe_gather_inv (+ scratch)
 *      Weighted scatter back to token order in ascending slot order (bf16 or f32 routing weights),
 *      with vectorized 4-bf16 (8B) fast path and optional shared arm (act in {"none", "sigmoid"},
 *      exact two-narrow bf16 rounding).
 *   3. v20_rad_moe_gemm_i8a8 (+ scratch + v20_rad_layout_moe_i8 guard hook)
 *      Run-aligned (blockmap) wave64 sdot4_i8x4 grouped GEMM for i8a8/i8a8h (group=128, a_group in
 *      {128, 256}), zero VGPR spills / zero private memory:
 *        - Decode & concurrent decode (avg rows/expert <= 4): FM=4 batched NT streaming
 *          (8 lanes/row for short K<=1024, 16 lanes/row for wide K>1024), loading each active
 *          expert's weights ONCE across all 1..4 rows in the run with zero LDS and zero barriers.
 *        - Prefill (dense runs): run-aligned LDS-tiled TM=32/64 x TN=64 x KC=64 sdot4 with
 *          0-conflict ds_read_b64 and 2x4 / 4x4 register accumulators (0 VGPR spills).
 *   4. v20_rad_moe_gemm_bf16 (+ scratch)
 *      Run-aligned wave64 FP32-accumulated BF16 grouped GEMM (K % 8 == 0, including unpadded
 *      Gemma-4 K=704), zero VGPR spills / zero private memory:
 *        - Decode & concurrent decode: FM=4 batched NT streaming (16 lanes/row x 4 rows/wave64).
 *        - Prefill: run-aligned LDS-tiled TM=32/64 x TN=64 x KC=32 with 0-conflict ds_read_b64.
 */
#include "v20_common.h"
#include "v20_args.h"
#include "v20_plugin.h"

#include <climits>
#include <cstdint>
#include <cstdlib>
#include <cstring>

namespace {

/* ================================================================== 1. moe_scatter / _inv */

constexpr uint32_t kMaxExpert    = 512u;
constexpr uint32_t kScatterSmall = 1024u;
constexpr uint32_t kScatWaves    = 4u; /* 4 x wave64 = 256 threads */
constexpr uint32_t kScatterTile  = 256u;
constexpr uint32_t kMaxProtect   = 8u;

struct V20Protect {
    int32_t  id[kMaxProtect];
    uint32_t n;
};

__device__ __forceinline__ int32_t v20_sort_place(int32_t e, uint32_t n_expert, V20Protect p) {
    uint32_t before = 0u;
#pragma unroll
    for (uint32_t j = 0u; j < kMaxProtect; ++j) {
        if (j < p.n) {
            if (e == p.id[j]) return (int32_t)(n_expert - p.n + j);
            before += (uint32_t)(p.id[j] < e);
        }
    }
    return e - (int32_t)before;
}

inline int v20_protect_of(const RadArgs* a, long long n_expert, V20Protect* out) {
    out->n = 0u;
    for (uint32_t i = 0u; i < kMaxProtect; ++i) out->id[i] = -1;
    const char* s = v20_gets(a, "protect");
    if (!s || !*s) return RAD_OK;
    for (const char* c = s; *c;) {
        if (out->n >= kMaxProtect) return V20_NO(RAD_E_SHAPE);
        char* end = nullptr;
        const long long v = std::strtoll(c, &end, 10);
        if (end == c || v < 0 || v >= n_expert) return V20_NO(RAD_E_SHAPE);
        if (out->n > 0u && v <= (long long)out->id[out->n - 1u]) return V20_NO(RAD_E_SHAPE);
        out->id[out->n++] = (int32_t)v;
        c = end;
        if (*c == ',') {
            ++c;
            if (!*c) return V20_NO(RAD_E_SHAPE);
        } else if (*c) {
            return V20_NO(RAD_E_SHAPE);
        }
    }
    return RAD_OK;
}

/* Wave64 inclusive prefix sum over uint32_t via DPP + lane-31 broadcast (zero LDS). */
__device__ __forceinline__ uint32_t v20_wave_incl_u32(uint32_t x, uint32_t lane) {
    int v = (int)x;
    int s = __builtin_amdgcn_mov_dpp(v, 0x111, 0xf, 0xf, false); if ((lane & 15u) >= 1u) v += s;
    s = __builtin_amdgcn_mov_dpp(v, 0x112, 0xf, 0xf, false);     if ((lane & 15u) >= 2u) v += s;
    s = __builtin_amdgcn_mov_dpp(v, 0x114, 0xf, 0xf, false);     if ((lane & 15u) >= 4u) v += s;
    s = __builtin_amdgcn_mov_dpp(v, 0x118, 0xf, 0xf, false);     if ((lane & 15u) >= 8u) v += s;
    /* Propagate row-15 totals across the 4 rows of wave64 via __shfl. */
    const int r0 = __shfl(v, 15, 64);
    if (lane >= 16u && lane < 32u) v += r0;
    const int r1 = __shfl(v, 31, 64);
    if (lane >= 32u && lane < 48u) v += r1;
    const int r2 = __shfl(v, 47, 64);
    if (lane >= 48u) v += r2;
    return (uint32_t)v;
}

struct V20ScatterLds {
    int32_t e[kScatterSmall];
    int32_t tk[kScatterSmall];
    int32_t run[kScatterSmall];
    int32_t cnt[kMaxExpert + 1u];
    int32_t off[kMaxExpert + 1u];
    int32_t wt[kScatWaves];
};

template <bool WRITE_INV>
__device__ __forceinline__ void v20_scatter_small_place(
    int32_t* __restrict__ sorted, int32_t* __restrict__ off, int32_t* __restrict__ cnt,
    uint32_t T, uint32_t n_expert, V20ScatterLds& sl, int32_t* __restrict__ inv) {
    constexpr uint32_t kBlk = kScatWaves * kWave;
    const uint32_t tid  = (uint32_t)threadIdx.x;
    const uint32_t lane = tid & (kWave - 1u);
    const uint32_t wave = tid >> 6;

    /* 1. Histogram of placed experts + per-expert unordered ticket (sl.cnt zeroed by caller). */
    for (uint32_t i = tid; i < T; i += kBlk) {
        const int32_t p = sl.e[i];
        if (p >= 0) sl.tk[i] = atomicAdd(&sl.cnt[p], 1);
    }
    __syncthreads();

    /* 2. Exclusive prefix sum over sl.cnt[0..n_expert) in chunks of 256. */
    uint32_t carry = 0u;
    for (uint32_t b = 0u; b < n_expert; b += kBlk) {
        const uint32_t idx = b + tid;
        const uint32_t v   = (idx < n_expert) ? (uint32_t)sl.cnt[idx] : 0u;
        const uint32_t inc = v20_wave_incl_u32(v, lane);
        if (lane == kWave - 1u) sl.wt[wave] = (int32_t)inc;
        __syncthreads();
        uint32_t below = 0u, tot = 0u;
#pragma unroll
        for (uint32_t w = 0u; w < kScatWaves; ++w) {
            const uint32_t c = (uint32_t)sl.wt[w];
            if (w < wave) below += c;
            tot += c;
        }
        if (idx < n_expert) {
            const uint32_t exc = carry + below + inc - v;
            sl.off[idx] = (int32_t)exc;
            off[idx]    = (int32_t)exc;
            cnt[idx]    = (int32_t)v;
        }
        carry += tot;
        __syncthreads();
    }
    if (tid == 0u) {
        sl.off[n_expert] = (int32_t)carry;
        off[n_expert]    = (int32_t)carry;
    }
    __syncthreads();

    /* 3. Scatter slots into per-expert runs, then stable-rank within each expert's O(cnt[e]) run. */
    const uint32_t live = (uint32_t)sl.off[n_expert];
    for (uint32_t i = live + tid; i < T; i += kBlk) sorted[i] = -1;
    for (uint32_t i = tid; i < T; i += kBlk) {
        const int32_t p = sl.e[i];
        if (p >= 0) sl.run[sl.off[p] + sl.tk[i]] = (int32_t)i;
    }
    __syncthreads();

    for (uint32_t i = tid; i < T; i += kBlk) {
        const int32_t p = sl.e[i];
        if (p < 0) {
            if constexpr (WRITE_INV) inv[i] = -1;
            continue;
        }
        const int32_t o = sl.off[p], n = sl.cnt[p];
        int32_t rk = 0;
        for (int32_t k = 0; k < n; ++k) rk += (sl.run[o + k] < (int32_t)i) ? 1 : 0;
        const int32_t pos = o + rk;
        sorted[pos] = (int32_t)i;
        if constexpr (WRITE_INV) inv[i] = pos;
    }
}

template <bool WRITE_INV>
__global__ __launch_bounds__(kScatWaves * kWave) void v20_scatter_small_kernel(
    const int32_t* __restrict__ ids, int32_t* __restrict__ sorted,
    int32_t* __restrict__ off, int32_t* __restrict__ cnt,
    uint32_t T, uint32_t n_expert, int32_t base, V20Protect prot,
    int32_t* __restrict__ inv) {
    __shared__ V20ScatterLds sl;
    constexpr uint32_t kBlk = kScatWaves * kWave;
    const uint32_t tid = (uint32_t)threadIdx.x;
    for (uint32_t e = tid; e < n_expert; e += kBlk) sl.cnt[e] = 0;
    for (uint32_t i = tid; i < T; i += kBlk) {
        const int64_t l = (int64_t)ids[i] - (int64_t)base;
        sl.e[i] = (l >= 0 && l < (int64_t)n_expert)
                      ? v20_sort_place((int32_t)l, n_expert, prot)
                      : -1;
    }
    __syncthreads();
    v20_scatter_small_place<WRITE_INV>(sorted, off, cnt, T, n_expert, sl, inv);
}

/* ================================================================== 1b. router_gemm_topk_scatter */

constexpr uint32_t kRouterMaxTopK = 32u;
constexpr uint32_t kRouterMaxOwn  = kMaxExpert / kWave; /* 8 experts per lane */

/* Multi-row wave64 BF16 router GEMM (+ optional shared gate row):
 *   64 lanes/col (1024B coalesced per wave64) x 1 col/wave64 x 4 waves = 4 output columns/block
 *   (32+ blocks on MI60 even at M=1, ne=128). Reuses router weights across MT in {1, 4, 8} rows. */
template <int MT>
__global__ __launch_bounds__(256) void v20_router_gemm_bf16_mt_kernel(
    const uint16_t* __restrict__ A, const uint16_t* __restrict__ B,
    const uint16_t* __restrict__ gate_b,
    uint16_t* __restrict__ logits, uint16_t* __restrict__ gate_out,
    int M, int K, int n_expert, int a_ld, int b_ld, int lg_ld, int g_ld) {
    const int tid   = (int)threadIdx.x;
    const int wave  = tid >> 6;
    const int lane  = tid & 63;
    const int col   = (int)blockIdx.x * 4 + wave;
    const int m0    = (int)blockIdx.y * MT;
    const int total = n_expert + (gate_b ? 1 : 0);
    if (col >= total || m0 >= M) return;

    const uint16_t* brow = (col < n_expert) ? (B + (size_t)col * b_ld) : gate_b;
    const bool bal16     = ((((uintptr_t)brow) & 15u) == 0u);
    const int  m_lim     = (M - m0 < MT) ? (M - m0) : MT;

    float acc[MT];
#pragma unroll
    for (int m = 0; m < MT; ++m) acc[m] = 0.0f;

    const int K8 = K & ~7;
    const bool a_stride16 = ((a_ld & 7) == 0) && ((((uintptr_t)A) & 15u) == 0u);
    for (int k = lane * 8; k < K8; k += 512) {
        v20_u32x4 bv;
        if (bal16) {
            bv = *(const v20_u32x4*)(brow + k);
        } else {
            const uint32_t* bq = (const uint32_t*)(brow + k);
            bv = v20_u32x4{ ldg_u32(bq + 0), ldg_u32(bq + 1), ldg_u32(bq + 2), ldg_u32(bq + 3) };
        }
        const float b0 = bf16_to_f32((uint16_t)(bv.x & 0xffffu));
        const float b1 = bf16_to_f32((uint16_t)(bv.x >> 16));
        const float b2 = bf16_to_f32((uint16_t)(bv.y & 0xffffu));
        const float b3 = bf16_to_f32((uint16_t)(bv.y >> 16));
        const float b4 = bf16_to_f32((uint16_t)(bv.z & 0xffffu));
        const float b5 = bf16_to_f32((uint16_t)(bv.z >> 16));
        const float b6 = bf16_to_f32((uint16_t)(bv.w & 0xffffu));
        const float b7 = bf16_to_f32((uint16_t)(bv.w >> 16));
#pragma unroll
        for (int m = 0; m < MT; ++m) {
            const int rr = (m < m_lim) ? (m0 + m) : (M - 1);
            const uint16_t* arow = A + (size_t)rr * a_ld + k;
            v20_u32x4 av;
            if (a_stride16) {
                av = *(const v20_u32x4*)arow;
            } else {
                const uint32_t* aq = (const uint32_t*)arow;
                av = v20_u32x4{ ldg_u32(aq + 0), ldg_u32(aq + 1), ldg_u32(aq + 2), ldg_u32(aq + 3) };
            }
            float v = acc[m];
            v = __builtin_fmaf(bf16_to_f32((uint16_t)(av.x & 0xffffu)), b0, v);
            v = __builtin_fmaf(bf16_to_f32((uint16_t)(av.x >> 16)),     b1, v);
            v = __builtin_fmaf(bf16_to_f32((uint16_t)(av.y & 0xffffu)), b2, v);
            v = __builtin_fmaf(bf16_to_f32((uint16_t)(av.y >> 16)),     b3, v);
            v = __builtin_fmaf(bf16_to_f32((uint16_t)(av.z & 0xffffu)), b4, v);
            v = __builtin_fmaf(bf16_to_f32((uint16_t)(av.z >> 16)),     b5, v);
            v = __builtin_fmaf(bf16_to_f32((uint16_t)(av.w & 0xffffu)), b6, v);
            v = __builtin_fmaf(bf16_to_f32((uint16_t)(av.w >> 16)),     b7, v);
            acc[m] = v;
        }
    }
    for (int k = K8 + lane; k < K; k += 64) {
        const float bv = bf16_to_f32((uint16_t)ldg_u16(brow + k));
#pragma unroll
        for (int m = 0; m < MT; ++m) {
            if (m < m_lim) {
                const float av = bf16_to_f32((uint16_t)ldg_u16(A + (size_t)(m0 + m) * a_ld + k));
                acc[m] = __builtin_fmaf(av, bv, acc[m]);
            }
        }
    }

#pragma unroll
    for (int m = 0; m < MT; ++m) {
        const float s = wave_sum_dpp(acc[m]);
        if (lane == 0 && m < m_lim) {
            const uint16_t out_h = f32_to_bf16(s);
            if (col < n_expert) logits[(size_t)(m0 + m) * lg_ld + col] = out_h;
            else                gate_out[(size_t)(m0 + m) * g_ld]      = out_h;
        }
    }
}

/* Scalar fallback for unaligned A/B pointers or non-multiple-of-2 pitches on router GEMM. */
__global__ __launch_bounds__(256) void v20_router_gemm_bf16_scalar_kernel(
    const uint16_t* __restrict__ A, const uint16_t* __restrict__ B,
    const uint16_t* __restrict__ gate_b,
    uint16_t* __restrict__ logits, uint16_t* __restrict__ gate_out,
    int M, int K, int n_expert, int a_ld, int b_ld, int lg_ld, int g_ld) {
    const int tid   = (int)threadIdx.x;
    const int wave  = tid >> 6;
    const int lane  = tid & 63;
    const int col   = (int)blockIdx.x * 4 + wave;
    const int m     = (int)blockIdx.y;
    const int total = n_expert + (gate_b ? 1 : 0);
    if (col >= total || m >= M) return;
    const uint16_t* arow = A + (size_t)m * a_ld;
    const uint16_t* brow = (col < n_expert) ? (B + (size_t)col * b_ld) : gate_b;
    float acc = 0.0f;
    for (int k = lane; k < K; k += kWave)
        acc = __builtin_fmaf(bf16_to_f32((uint16_t)ldg_u16(arow + k)),
                             bf16_to_f32((uint16_t)ldg_u16(brow + k)), acc);
    const float sum = wave_sum_dpp(acc);
    if (lane == 0) {
        const uint16_t out_h = f32_to_bf16(sum);
        if (col < n_expert) logits[(size_t)m * lg_ld + col] = out_h;
        else                gate_out[(size_t)m * g_ld]      = out_h;
    }
}

/* Wave64 argmax with ties broken to the LOWER expert index (matches libref topk_next). */
__device__ __forceinline__ void v20_wave_argmax_lo(float& val, int32_t& idx) {
    auto step = [&](float ov, int32_t oi) {
        if (oi >= 0 && (idx < 0 || ov > val || (ov == val && oi < idx))) {
            val = ov;
            idx = oi;
        }
    };
    step(v20_xor_lane<32>(val), (int32_t)v20_xor_lane_u32<32>((uint32_t)idx));
    step(v20_xor_lane<16>(val), (int32_t)v20_xor_lane_u32<16>((uint32_t)idx));
    step(v20_xor_lane<8>(val),  (int32_t)v20_xor_lane_u32<8>((uint32_t)idx));
    step(v20_xor_lane<4>(val),  (int32_t)v20_xor_lane_u32<4>((uint32_t)idx));
    step(v20_xor_lane<2>(val),  (int32_t)v20_xor_lane_u32<2>((uint32_t)idx));
    step(v20_xor_lane<1>(val),  (int32_t)v20_xor_lane_u32<1>((uint32_t)idx));
}

template <bool F32W>
__global__ __launch_bounds__(kScatWaves * kWave) void v20_router_topk_scatter_kernel(
    const uint16_t* __restrict__ logits,
    int32_t* __restrict__ ids, void* __restrict__ ew,
    int32_t* __restrict__ sorted, int32_t* __restrict__ off, int32_t* __restrict__ cnt,
    uint32_t M, uint32_t n_expert, uint32_t n_local, uint32_t top_k,
    int norm, int32_t base, V20Protect prot,
    uint32_t lg_ld, uint32_t ids_ld, uint32_t ew_ld) {
    __shared__ V20ScatterLds sl;
    constexpr uint32_t kBlk = kScatWaves * kWave;
    const uint32_t tid  = (uint32_t)threadIdx.x;
    const uint32_t lane = tid & (kWave - 1u);
    const uint32_t wave = tid >> 6;

    for (uint32_t e = tid; e < n_local; e += kBlk) sl.cnt[e] = 0;

    for (uint32_t m = wave; m < M; m += kScatWaves) {
        float    lv[kRouterMaxOwn];
        uint32_t oob_mask = 0u;
        uint32_t sel_mask = 0u;
        float    lmax = -INFINITY;
#pragma unroll
        for (uint32_t o = 0; o < kRouterMaxOwn; ++o) {
            const uint32_t e = lane + o * kWave;
            if (e < n_expert) {
                const float v = bf16_to_f32((uint16_t)ldg_u16(logits + (size_t)m * lg_ld + e));
                lv[o] = v;
                if (v == v) {
                    lmax = fmaxf(lmax, v);
                } else {
                    sel_mask |= (1u << o);
                }
            } else {
                lv[o] = -INFINITY;
                oob_mask |= (1u << o);
                sel_mask |= (1u << o);
            }
        }
        const float mx = wave_max(lmax);
        float lsum = 0.0f;
#pragma unroll
        for (uint32_t o = 0; o < kRouterMaxOwn; ++o) {
            if (((oob_mask >> o) & 1u) == 0u) lsum += __expf(lv[o] - mx);
        }
        const float tot = wave_sum(lsum);
        const float inv = (tot > 0.0f) ? (1.0f / tot) : 0.0f;

        int32_t my_id = -1;
        float   my_p  = 0.0f;
        float   wsum  = 0.0f;

        for (uint32_t r = 0; r < top_k; ++r) {
            float   bv = -INFINITY;
            int32_t bi = -1;
#pragma unroll
            for (uint32_t o = 0; o < kRouterMaxOwn; ++o) {
                if (((sel_mask >> o) & 1u) == 0u) {
                    const int32_t e = (int32_t)(lane + o * kWave);
                    const float   v = lv[o];
                    if (bi < 0 || v > bv || (v == bv && e < bi)) {
                        bv = v;
                        bi = e;
                    }
                }
            }
            v20_wave_argmax_lo(bv, bi);
            if (bi >= 0 && ((uint32_t)bi & (kWave - 1u)) == lane) {
                const uint32_t o = (uint32_t)bi >> 6;
                sel_mask |= (1u << o);
            }
            const float p = (bi >= 0 && inv > 0.0f) ? (__expf(bv - mx) * inv) : 0.0f;
            wsum += p;
            if (lane == r) {
                my_id = bi;
                if constexpr (F32W) my_p = p;
                else                my_p = bf16_to_f32(f32_to_bf16(p));
            }
        }

        if (lane < top_k) {
            const float wn = (norm && wsum > 0.0f) ? (1.0f / wsum) : 1.0f;
            const float w  = my_p * wn;
            ids[(size_t)m * ids_ld + lane] = my_id;
            if constexpr (F32W) ((float*)ew)[(size_t)m * ew_ld + lane] = w;
            else                ((uint16_t*)ew)[(size_t)m * ew_ld + lane] = f32_to_bf16(w);
            const int64_t l = (int64_t)my_id - (int64_t)base;
            sl.e[m * top_k + lane] = (my_id >= 0 && l >= 0 && l < (int64_t)n_local)
                                         ? v20_sort_place((int32_t)l, n_local, prot)
                                         : -1;
        }
    }
    __syncthreads();
    v20_scatter_small_place<false>(sorted, off, cnt, M * top_k, n_local, sl, nullptr);
}

/* 3-pass tiled scatter for T > 1024 */
__global__ __launch_bounds__(kScatterTile) void v20_scatter_hist_kernel(
    const int32_t* __restrict__ ids, int32_t* __restrict__ bcnt,
    uint32_t T, uint32_t n_expert, int32_t base, V20Protect prot) {
    __shared__ int32_t s_h[kMaxExpert];
    const uint32_t tid = (uint32_t)threadIdx.x;
    const uint32_t b   = (uint32_t)blockIdx.x;
    for (uint32_t e = tid; e < n_expert; e += kScatterTile) s_h[e] = 0;
    __syncthreads();
    const uint32_t i = b * kScatterTile + tid;
    if (i < T) {
        const int64_t l = (int64_t)ids[i] - (int64_t)base;
        if (l >= 0 && l < (int64_t)n_expert)
            atomicAdd(&s_h[v20_sort_place((int32_t)l, n_expert, prot)], 1);
    }
    __syncthreads();
    for (uint32_t e = tid; e < n_expert; e += kScatterTile)
        bcnt[(size_t)b * n_expert + e] = s_h[e];
}

__global__ __launch_bounds__(kMaxExpert) void v20_scatter_scan_kernel(
    int32_t* __restrict__ bcnt, int32_t* __restrict__ off, int32_t* __restrict__ cnt,
    uint32_t n_tile, uint32_t n_expert) {
    __shared__ uint32_t s_wt[kMaxExpert / kWave];
    const uint32_t tid  = (uint32_t)threadIdx.x;
    const uint32_t lane = tid & (kWave - 1u);
    const uint32_t wave = tid >> 6;
    uint32_t sum = 0u;
    if (tid < n_expert) {
        for (uint32_t b = 0u; b < n_tile; ++b) {
            const uint32_t c = (uint32_t)bcnt[(size_t)b * n_expert + tid];
            bcnt[(size_t)b * n_expert + tid] = (int32_t)sum;
            sum += c;
        }
        cnt[tid] = (int32_t)sum;
    }
    const uint32_t inc = v20_wave_incl_u32(sum, lane);
    if (lane == kWave - 1u) s_wt[wave] = inc;
    __syncthreads();
    uint32_t below = 0u, tot = 0u;
    constexpr uint32_t kNW = kMaxExpert / kWave;
#pragma unroll
    for (uint32_t w = 0u; w < kNW; ++w) {
        const uint32_t c = s_wt[w];
        if (w < wave) below += c;
        tot += c;
    }
    if (tid < n_expert) off[tid] = (int32_t)(below + inc - sum);
    if (tid == 0u)      off[n_expert] = (int32_t)tot;
}

template <bool WRITE_INV>
__global__ __launch_bounds__(kScatterTile) void v20_scatter_place_kernel(
    const int32_t* __restrict__ ids, const int32_t* __restrict__ bcnt,
    const int32_t* __restrict__ off, int32_t* __restrict__ sorted,
    uint32_t T, uint32_t n_expert, int32_t base, V20Protect prot,
    int32_t* __restrict__ inv) {
    __shared__ int32_t s_e[kScatterTile];
    const uint32_t tid = (uint32_t)threadIdx.x;
    const uint32_t b   = (uint32_t)blockIdx.x;
    const uint32_t i   = b * kScatterTile + tid;
    int32_t p = -1;
    if (i < T) {
        const int64_t l = (int64_t)ids[i] - (int64_t)base;
        if (l >= 0 && l < (int64_t)n_expert) p = v20_sort_place((int32_t)l, n_expert, prot);
    }
    s_e[tid] = p;
    __syncthreads();
    if (i < T) {
        if (p >= 0) {
            uint32_t rk = 0u;
            for (uint32_t j = 0u; j < tid; ++j) rk += (uint32_t)(s_e[j] == p);
            const int32_t pos = off[p] + bcnt[(size_t)b * n_expert + (uint32_t)p] + (int32_t)rk;
            sorted[pos] = (int32_t)i;
            if constexpr (WRITE_INV) inv[i] = pos;
        } else {
            if constexpr (WRITE_INV) inv[i] = -1;
        }
    }
    const uint32_t live = (uint32_t)off[n_expert];
    if (i >= live && i < T) sorted[i] = -1;
}

inline int v20_scatter_dims(const RadArgs* a, long long* T_out, long long* ne_out) {
    if (!a) return V20_NO(RAD_E_INVAL);
    const long long n_expert = v20_geti_or(a, "n_expert", 0);
    const long long top_k    = v20_geti_or(a, "top_k", 1);
    if (n_expert <= 0 || n_expert > (long long)kMaxExpert || top_k <= 0)
        return V20_NO(RAD_E_SHAPE);
    long long T = 0;
    const RadTensor* ids = v20_opt(a, 0);
    if (ids && ids->data) {
        T = v20_numel(ids);
    } else {
        const long long M = v20_geti_or(a, "M", 0);
        if (M <= 0 || M > (long long)INT32_MAX / top_k) return V20_NO(RAD_E_SHAPE);
        T = M * top_k;
    }
    if (T <= 0 || T > (long long)INT32_MAX) return V20_NO(RAD_E_SHAPE);
    *T_out  = T;
    *ne_out = n_expert;
    return RAD_OK;
}

inline int v20_moe_scatter_body(const RadArgs* a, RadStream stream, const RadTensor* inv) {
    if (!a || a->n_t < 4) return V20_NO(RAD_E_INVAL);
    const RadTensor* ids    = v20_opt(a, 0);
    const RadTensor* sorted = v20_opt(a, 1);
    const RadTensor* off    = v20_opt(a, 2);
    const RadTensor* cnt    = v20_opt(a, 3);
    if (!ids || !sorted || !off || !cnt) return V20_NO(RAD_E_INVAL);
    if (!ids->data || !sorted->data || !off->data || !cnt->data) return V20_NO(RAD_E_INVAL);
    if (inv && !inv->data) return V20_NO(RAD_E_INVAL);

    if (!v20_is_i32(ids) || !v20_is_i32(sorted) || !v20_is_i32(off) || !v20_is_i32(cnt))
        return V20_NO(RAD_E_DTYPE);
    if (inv && !v20_is_i32(inv)) return V20_NO(RAD_E_DTYPE);
    if (!v20_contig(ids) || !v20_contig(sorted) || !v20_contig(off) || !v20_contig(cnt))
        return V20_NO(RAD_E_STRIDE);
    if (inv && !v20_contig(inv)) return V20_NO(RAD_E_STRIDE);

    long long T = 0, n_expert = 0;
    const int drc = v20_scatter_dims(a, &T, &n_expert);
    if (drc != RAD_OK) return drc;

    const long long base = v20_geti_or(a, "expert_base", 0);
    if (base < 0 || base > (long long)INT32_MAX) return V20_NO(RAD_E_SHAPE);
    if (v20_numel(sorted) < T || v20_numel(off) < n_expert + 1 || v20_numel(cnt) < n_expert)
        return V20_NO(RAD_E_SHAPE);
    if (inv && v20_numel(inv) < T) return V20_NO(RAD_E_SHAPE);

    V20Protect prot{};
    const int prc = v20_protect_of(a, n_expert, &prot);
    if (prc != RAD_OK) return prc;

    const int32_t* idp = (const int32_t*)v20_p(ids);
    int32_t* sp        = (int32_t*)v20_wp(sorted);
    int32_t* op        = (int32_t*)v20_wp(off);
    int32_t* cp        = (int32_t*)v20_wp(cnt);
    int32_t* ip        = inv ? (int32_t*)v20_wp(inv) : nullptr;
    const hipStream_t st = (hipStream_t)stream;

    if (T <= (long long)kScatterSmall) {
        if (ip) {
            v20_scatter_small_kernel<true><<<1u, kScatWaves * kWave, 0, st>>>(
                idp, sp, op, cp, (uint32_t)T, (uint32_t)n_expert, (int32_t)base, prot, ip);
        } else {
            v20_scatter_small_kernel<false><<<1u, kScatWaves * kWave, 0, st>>>(
                idp, sp, op, cp, (uint32_t)T, (uint32_t)n_expert, (int32_t)base, prot, nullptr);
        }
        return hipGetLastError() == hipSuccess ? RAD_OK : V20_NO(RAD_E_DEVICE);
    }

    const long long n_tile = (T + (long long)kScatterTile - 1) / (long long)kScatterTile;
    const int64_t need = (int64_t)n_tile * (int64_t)n_expert * (int64_t)sizeof(int32_t);
    if (!a->scratch || a->scratch_bytes < need) return V20_NO(RAD_E_SCRATCH);
    if (!v20_aligned(a->scratch, 4)) return V20_NO(RAD_E_ALIGN);
    int32_t* bcnt = (int32_t*)a->scratch;

    v20_scatter_hist_kernel<<<(unsigned)n_tile, kScatterTile, 0, st>>>(
        idp, bcnt, (uint32_t)T, (uint32_t)n_expert, (int32_t)base, prot);
    if (hipGetLastError() != hipSuccess) return V20_NO(RAD_E_DEVICE);
    v20_scatter_scan_kernel<<<1u, kMaxExpert, 0, st>>>(
        bcnt, op, cp, (uint32_t)n_tile, (uint32_t)n_expert);
    if (hipGetLastError() != hipSuccess) return V20_NO(RAD_E_DEVICE);
    if (ip) {
        v20_scatter_place_kernel<true><<<(unsigned)n_tile, kScatterTile, 0, st>>>(
            idp, bcnt, op, sp, (uint32_t)T, (uint32_t)n_expert, (int32_t)base, prot, ip);
    } else {
        v20_scatter_place_kernel<false><<<(unsigned)n_tile, kScatterTile, 0, st>>>(
            idp, bcnt, op, sp, (uint32_t)T, (uint32_t)n_expert, (int32_t)base, prot, nullptr);
    }
    return hipGetLastError() == hipSuccess ? RAD_OK : V20_NO(RAD_E_DEVICE);
}

/* ================================================================== 2. moe_gather / _inv */

constexpr uint32_t kGatherThr   = 256u;
constexpr uint32_t kGatherSlots = 64u;
constexpr uint32_t kGatherSelfT = 512u;

__global__ __launch_bounds__(kGatherThr) void v20_gather_inv_init_kernel(
    int32_t* __restrict__ inv, uint32_t T) {
    const uint32_t i = (uint32_t)blockIdx.x * kGatherThr + (uint32_t)threadIdx.x;
    if (i < T) inv[i] = -1;
}

__global__ __launch_bounds__(kGatherThr) void v20_gather_inv_fill_kernel(
    const int32_t* __restrict__ sorted, int32_t* __restrict__ inv, uint32_t T) {
    const uint32_t p = (uint32_t)blockIdx.x * kGatherThr + (uint32_t)threadIdx.x;
    if (p < T) {
        const int32_t f = sorted[p];
        if (f >= 0 && (uint32_t)f < T) inv[(uint32_t)f] = (int32_t)p;
    }
}

/* Vectorized 4-bf16 (8B) gather fast path when n % 4 == 0 and pitches are 8B-aligned:
 * each wave64 reads 512B coalesced per expert slot instead of 128B. */
template <bool F32W, bool SELF>
__global__ __launch_bounds__(kGatherThr) void v20_gather_vec4_kernel(
    const uint16_t* __restrict__ ye, const void* __restrict__ ew,
    const int32_t* __restrict__ sorted, const int32_t* __restrict__ inv,
    uint16_t* __restrict__ Y,
    uint32_t M, uint32_t n, uint32_t top_k, uint32_t T,
    uint32_t ye_ld, uint32_t ew_ld, uint32_t y_ld,
    const uint16_t* __restrict__ sh, const uint16_t* __restrict__ sg,
    uint32_t sh_ld, uint32_t sg_ld, int sig) {
    __shared__ int32_t s_pos[kGatherSlots];
    __shared__ float   s_w[kGatherSlots];

    const uint32_t m   = (uint32_t)blockIdx.x;
    const uint32_t tid = (uint32_t)threadIdx.x;
    if (m >= M) return;

    const uint32_t base_f = m * top_k;
    if constexpr (SELF) {
        for (uint32_t s = tid; s < top_k; s += kGatherThr) {
            s_pos[s] = -1;
            if constexpr (F32W) s_w[s] = ldg_f32((const float*)ew + (size_t)m * ew_ld + s);
            else s_w[s] = bf16_to_f32((uint16_t)ldg_u16((const uint16_t*)ew + (size_t)m * ew_ld + s));
        }
        __syncthreads();
        for (uint32_t p = tid; p < T; p += kGatherThr) {
            const int32_t f = sorted[p];
            if (f >= (int32_t)base_f && f < (int32_t)(base_f + top_k))
                s_pos[(uint32_t)f - base_f] = (int32_t)p;
        }
        __syncthreads();
    } else if (top_k <= kGatherSlots) {
        for (uint32_t s = tid; s < top_k; s += kGatherThr) {
            s_pos[s] = inv[base_f + s];
            if constexpr (F32W) s_w[s] = ldg_f32((const float*)ew + (size_t)m * ew_ld + s);
            else s_w[s] = bf16_to_f32((uint16_t)ldg_u16((const uint16_t*)ew + (size_t)m * ew_ld + s));
        }
        __syncthreads();
    }

    const uint32_t stride4 = (uint32_t)gridDim.y * kGatherThr * 4u;
    for (uint32_t c4 = ((uint32_t)blockIdx.y * kGatherThr + tid) * 4u; c4 < n; c4 += stride4) {
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        if (SELF || top_k <= kGatherSlots) {
            for (uint32_t s = 0u; s < top_k; ++s) {
                const int32_t p = s_pos[s];
                if (p >= 0) {
                    const float w = s_w[s];
                    const v20_u32x2 v = *(const v20_u32x2*)(ye + (size_t)(uint32_t)p * ye_ld + c4);
                    a0 = __builtin_fmaf(bf16_to_f32((uint16_t)(v.x & 0xffffu)), w, a0);
                    a1 = __builtin_fmaf(bf16_to_f32((uint16_t)(v.x >> 16)),     w, a1);
                    a2 = __builtin_fmaf(bf16_to_f32((uint16_t)(v.y & 0xffffu)), w, a2);
                    a3 = __builtin_fmaf(bf16_to_f32((uint16_t)(v.y >> 16)),     w, a3);
                }
            }
        } else {
            for (uint32_t s = 0u; s < top_k; ++s) {
                const int32_t p = inv[base_f + s];
                if (p >= 0) {
                    const float w = F32W
                        ? ldg_f32((const float*)ew + (size_t)m * ew_ld + s)
                        : bf16_to_f32((uint16_t)ldg_u16((const uint16_t*)ew + (size_t)m * ew_ld + s));
                    const v20_u32x2 v = *(const v20_u32x2*)(ye + (size_t)(uint32_t)p * ye_ld + c4);
                    a0 = __builtin_fmaf(bf16_to_f32((uint16_t)(v.x & 0xffffu)), w, a0);
                    a1 = __builtin_fmaf(bf16_to_f32((uint16_t)(v.x >> 16)),     w, a1);
                    a2 = __builtin_fmaf(bf16_to_f32((uint16_t)(v.y & 0xffffu)), w, a2);
                    a3 = __builtin_fmaf(bf16_to_f32((uint16_t)(v.y >> 16)),     w, a3);
                }
            }
        }
        if (sh) {
            float g = bf16_to_f32((uint16_t)ldg_u16(sg + (size_t)m * sg_ld));
            if (sig) g = 1.0f / (1.0f + __expf(-g));
            const v20_u32x2 sv = *(const v20_u32x2*)(sh + (size_t)m * sh_ld + c4);
            a0 = bf16_to_f32(f32_to_bf16(a0)) + bf16_to_f32(f32_to_bf16(bf16_to_f32((uint16_t)(sv.x & 0xffffu)) * g));
            a1 = bf16_to_f32(f32_to_bf16(a1)) + bf16_to_f32(f32_to_bf16(bf16_to_f32((uint16_t)(sv.x >> 16))     * g));
            a2 = bf16_to_f32(f32_to_bf16(a2)) + bf16_to_f32(f32_to_bf16(bf16_to_f32((uint16_t)(sv.y & 0xffffu)) * g));
            a3 = bf16_to_f32(f32_to_bf16(a3)) + bf16_to_f32(f32_to_bf16(bf16_to_f32((uint16_t)(sv.y >> 16))     * g));
        }
        const v20_u32x2 outv{
            (uint32_t)f32_to_bf16(a0) | ((uint32_t)f32_to_bf16(a1) << 16),
            (uint32_t)f32_to_bf16(a2) | ((uint32_t)f32_to_bf16(a3) << 16)
        };
        *(v20_u32x2*)(Y + (size_t)m * y_ld + c4) = outv;
    }
}

template <bool F32W, bool SELF>
__global__ __launch_bounds__(kGatherThr) void v20_gather_kernel(
    const uint16_t* __restrict__ ye, const void* __restrict__ ew,
    const int32_t* __restrict__ sorted, const int32_t* __restrict__ inv,
    uint16_t* __restrict__ Y,
    uint32_t M, uint32_t n, uint32_t top_k, uint32_t T,
    uint32_t ye_ld, uint32_t ew_ld, uint32_t y_ld,
    const uint16_t* __restrict__ sh, const uint16_t* __restrict__ sg,
    uint32_t sh_ld, uint32_t sg_ld, int sig) {
    __shared__ int32_t s_pos[kGatherSlots];
    __shared__ float   s_w[kGatherSlots];

    const uint32_t m   = (uint32_t)blockIdx.x;
    const uint32_t tid = (uint32_t)threadIdx.x;
    if (m >= M) return;

    const uint32_t base_f = m * top_k;
    if constexpr (SELF) {
        for (uint32_t s = tid; s < top_k; s += kGatherThr) {
            s_pos[s] = -1;
            if constexpr (F32W) s_w[s] = ldg_f32((const float*)ew + (size_t)m * ew_ld + s);
            else s_w[s] = bf16_to_f32((uint16_t)ldg_u16((const uint16_t*)ew + (size_t)m * ew_ld + s));
        }
        __syncthreads();
        for (uint32_t p = tid; p < T; p += kGatherThr) {
            const int32_t f = sorted[p];
            if (f >= (int32_t)base_f && f < (int32_t)(base_f + top_k))
                s_pos[(uint32_t)f - base_f] = (int32_t)p;
        }
        __syncthreads();
    } else if (top_k <= kGatherSlots) {
        for (uint32_t s = tid; s < top_k; s += kGatherThr) {
            s_pos[s] = inv[base_f + s];
            if constexpr (F32W) s_w[s] = ldg_f32((const float*)ew + (size_t)m * ew_ld + s);
            else s_w[s] = bf16_to_f32((uint16_t)ldg_u16((const uint16_t*)ew + (size_t)m * ew_ld + s));
        }
        __syncthreads();
    }

    const uint32_t stride = (uint32_t)gridDim.y * kGatherThr;
    for (uint32_t col = (uint32_t)blockIdx.y * kGatherThr + tid; col < n; col += stride) {
        float acc = 0.0f;
        if (SELF || top_k <= kGatherSlots) {
            for (uint32_t s = 0u; s < top_k; ++s) {
                const int32_t p = s_pos[s];
                if (p >= 0) {
                    const float v = bf16_to_f32((uint16_t)ldg_u16(ye + (size_t)(uint32_t)p * ye_ld + col));
                    acc = __builtin_fmaf(v, s_w[s], acc);
                }
            }
        } else {
            for (uint32_t s = 0u; s < top_k; ++s) {
                const int32_t p = inv[base_f + s];
                if (p >= 0) {
                    const float v = bf16_to_f32((uint16_t)ldg_u16(ye + (size_t)(uint32_t)p * ye_ld + col));
                    const float w = F32W
                        ? ldg_f32((const float*)ew + (size_t)m * ew_ld + s)
                        : bf16_to_f32((uint16_t)ldg_u16((const uint16_t*)ew + (size_t)m * ew_ld + s));
                    acc = __builtin_fmaf(v, w, acc);
                }
            }
        }
        if (sh) {
            float g = bf16_to_f32((uint16_t)ldg_u16(sg + (size_t)m * sg_ld));
            if (sig) g = 1.0f / (1.0f + __expf(-g));
            const float sv = bf16_to_f32((uint16_t)ldg_u16(sh + (size_t)m * sh_ld + col));
            acc = bf16_to_f32(f32_to_bf16(acc)) + bf16_to_f32(f32_to_bf16(sv * g));
        }
        Y[(size_t)m * y_ld + col] = f32_to_bf16(acc);
    }
}

inline int v20_moe_gather_body(const RadArgs* a, RadStream stream, bool given) {
    if (!a || a->n_t < 6) return V20_NO(RAD_E_INVAL);
    const RadTensor* ye     = v20_opt(a, 0);
    const RadTensor* ew     = v20_opt(a, 1);
    const RadTensor* sorted = v20_opt(a, 2);
    const RadTensor* sh     = v20_opt(a, 3);
    const RadTensor* sg     = v20_opt(a, 4);
    const RadTensor* Y      = v20_opt(a, 5);
    if (!ye || !ew || !sorted || !Y) return V20_NO(RAD_E_INVAL);
    if (!ye->data || !ew->data || !sorted->data || !Y->data) return V20_NO(RAD_E_INVAL);
    const bool has_sh = sh && sh->data;
    const bool has_sg = sg && sg->data;
    if (has_sh != has_sg) return V20_NO(RAD_E_INVAL);
    if (!has_sh) { sh = nullptr; sg = nullptr; }

    const long long n     = v20_geti_or(a, "n", 0);
    const long long top_k = v20_geti_or(a, "top_k", 0);
    if (n <= 0 || top_k <= 0 || n > (long long)INT32_MAX || top_k > (long long)INT32_MAX)
        return V20_NO(RAD_E_SHAPE);

    if (!v20_is_bf16(ye) || (!v20_is_bf16(ew) && !v20_is_f32(ew)) || !v20_is_bf16(Y))
        return V20_NO(RAD_E_DTYPE);
    if (!v20_is_i32(sorted)) return V20_NO(RAD_E_DTYPE);
    if (!v20_contig(sorted)) return V20_NO(RAD_E_STRIDE);
    if (sh && (!v20_is_bf16(sh) || !v20_is_bf16(sg))) return V20_NO(RAD_E_DTYPE);

    long long M = 0, Te = 0, Mw = 0;
    const long long y_ld  = v20_rows_pitch(Y, n, &M);
    const long long ye_ld = v20_rows_pitch(ye, n, &Te);
    const long long ew_ld = v20_rows_pitch(ew, top_k, &Mw);
    if (y_ld < n || y_ld > (long long)INT32_MAX ||
        ye_ld < n || ye_ld > (long long)INT32_MAX ||
        ew_ld < top_k || ew_ld > (long long)INT32_MAX)
        return V20_NO(RAD_E_STRIDE);
    if (M <= 0 || M > (long long)INT32_MAX / top_k || Mw < M) return V20_NO(RAD_E_SHAPE);
    const long long T = M * top_k;
    if (Te < T || v20_numel(sorted) < T) return V20_NO(RAD_E_SHAPE);

    long long sh_ld = 0, sg_ld = 1;
    int sig = 0;
    if (sh) {
        long long shrows = 0, sgrows = 0;
        sh_ld = v20_rows_pitch(sh, n, &shrows);
        sg_ld = v20_rows_pitch(sg, 1, &sgrows);
        if (sh_ld < n || sh_ld > (long long)INT32_MAX ||
            sg_ld < 1 || sg_ld > (long long)INT32_MAX)
            return V20_NO(RAD_E_STRIDE);
        if (shrows < M || sgrows < M) return V20_NO(RAD_E_SHAPE);
        const char* act = v20_gets(a, "act");
        if (act && std::strcmp(act, "sigmoid") == 0)     sig = 1;
        else if (act && std::strcmp(act, "none") != 0)   return V20_NO(RAD_E_UNSUPPORTED);
    }

    const bool self = !given && (T <= (long long)kGatherSelfT) && (top_k <= (long long)kGatherSlots);
    const hipStream_t st = (hipStream_t)stream;

    const int32_t* inv_p = given ? (const int32_t*)v20_p(sorted) : nullptr;
    if (!given && !self) {
        const int64_t need = (int64_t)T * (int64_t)sizeof(int32_t);
        if (!a->scratch || a->scratch_bytes < need) return V20_NO(RAD_E_SCRATCH);
        if (!v20_aligned(a->scratch, 4)) return V20_NO(RAD_E_ALIGN);
        int32_t* inv_w = (int32_t*)a->scratch;
        const unsigned blks = (unsigned)((T + (long long)kGatherThr - 1) / (long long)kGatherThr);
        v20_gather_inv_init_kernel<<<blks, kGatherThr, 0, st>>>(inv_w, (uint32_t)T);
        if (hipGetLastError() != hipSuccess) return V20_NO(RAD_E_DEVICE);
        v20_gather_inv_fill_kernel<<<blks, kGatherThr, 0, st>>>(
            (const int32_t*)v20_p(sorted), inv_w, (uint32_t)T);
        if (hipGetLastError() != hipSuccess) return V20_NO(RAD_E_DEVICE);
        inv_p = inv_w;
    }

    const uint16_t* yep = (const uint16_t*)v20_p(ye);
    const void*     ewp = v20_p(ew);
    const int32_t*  stp = (const int32_t*)v20_p(sorted);
    uint16_t*       yp  = (uint16_t*)v20_wp(Y);
    const uint16_t* shp = sh ? (const uint16_t*)v20_p(sh) : nullptr;
    const uint16_t* sgp = sg ? (const uint16_t*)v20_p(sg) : nullptr;
    const bool f32w = v20_is_f32(ew);

    const bool can_vec4 = ((n & 3) == 0) && ((ye_ld & 3) == 0) && ((y_ld & 3) == 0) &&
                          v20_aligned(yep, 8) && v20_aligned(yp, 8) &&
                          (!shp || (((sh_ld & 3) == 0) && v20_aligned(shp, 8)));

    if (can_vec4) {
        const long long n4 = n >> 2;
        const long long gy = (n4 + (long long)kGatherThr - 1) / (long long)kGatherThr;
        const dim3 grid((unsigned)M, (unsigned)(gy < 65535 ? gy : 65535));
        if (f32w) {
            if (self) v20_gather_vec4_kernel<true, true><<<grid, kGatherThr, 0, st>>>(
                yep, ewp, stp, inv_p, yp, (uint32_t)M, (uint32_t)n, (uint32_t)top_k, (uint32_t)T,
                (uint32_t)ye_ld, (uint32_t)ew_ld, (uint32_t)y_ld, shp, sgp, (uint32_t)sh_ld, (uint32_t)sg_ld, sig);
            else v20_gather_vec4_kernel<true, false><<<grid, kGatherThr, 0, st>>>(
                yep, ewp, stp, inv_p, yp, (uint32_t)M, (uint32_t)n, (uint32_t)top_k, (uint32_t)T,
                (uint32_t)ye_ld, (uint32_t)ew_ld, (uint32_t)y_ld, shp, sgp, (uint32_t)sh_ld, (uint32_t)sg_ld, sig);
        } else {
            if (self) v20_gather_vec4_kernel<false, true><<<grid, kGatherThr, 0, st>>>(
                yep, ewp, stp, inv_p, yp, (uint32_t)M, (uint32_t)n, (uint32_t)top_k, (uint32_t)T,
                (uint32_t)ye_ld, (uint32_t)ew_ld, (uint32_t)y_ld, shp, sgp, (uint32_t)sh_ld, (uint32_t)sg_ld, sig);
            else v20_gather_vec4_kernel<false, false><<<grid, kGatherThr, 0, st>>>(
                yep, ewp, stp, inv_p, yp, (uint32_t)M, (uint32_t)n, (uint32_t)top_k, (uint32_t)T,
                (uint32_t)ye_ld, (uint32_t)ew_ld, (uint32_t)y_ld, shp, sgp, (uint32_t)sh_ld, (uint32_t)sg_ld, sig);
        }
    } else {
        const long long gy = (n + (long long)kGatherThr - 1) / (long long)kGatherThr;
        const dim3 grid((unsigned)M, (unsigned)(gy < 65535 ? gy : 65535));
        if (f32w) {
            if (self) v20_gather_kernel<true, true><<<grid, kGatherThr, 0, st>>>(
                yep, ewp, stp, inv_p, yp, (uint32_t)M, (uint32_t)n, (uint32_t)top_k, (uint32_t)T,
                (uint32_t)ye_ld, (uint32_t)ew_ld, (uint32_t)y_ld, shp, sgp, (uint32_t)sh_ld, (uint32_t)sg_ld, sig);
            else v20_gather_kernel<true, false><<<grid, kGatherThr, 0, st>>>(
                yep, ewp, stp, inv_p, yp, (uint32_t)M, (uint32_t)n, (uint32_t)top_k, (uint32_t)T,
                (uint32_t)ye_ld, (uint32_t)ew_ld, (uint32_t)y_ld, shp, sgp, (uint32_t)sh_ld, (uint32_t)sg_ld, sig);
        } else {
            if (self) v20_gather_kernel<false, true><<<grid, kGatherThr, 0, st>>>(
                yep, ewp, stp, inv_p, yp, (uint32_t)M, (uint32_t)n, (uint32_t)top_k, (uint32_t)T,
                (uint32_t)ye_ld, (uint32_t)ew_ld, (uint32_t)y_ld, shp, sgp, (uint32_t)sh_ld, (uint32_t)sg_ld, sig);
            else v20_gather_kernel<false, false><<<grid, kGatherThr, 0, st>>>(
                yep, ewp, stp, inv_p, yp, (uint32_t)M, (uint32_t)n, (uint32_t)top_k, (uint32_t)T,
                (uint32_t)ye_ld, (uint32_t)ew_ld, (uint32_t)y_ld, shp, sgp, (uint32_t)sh_ld, (uint32_t)sg_ld, sig);
        }
    }
    return hipGetLastError() == hipSuccess ? RAD_OK : V20_NO(RAD_E_DEVICE);
}

/* ================================================================== shared MoE table & blockmap */

constexpr uint32_t kMapTail       = 0xffffffffu;
constexpr uint32_t kMapMinFM      = 4u;
constexpr int64_t  kMoeDirectMaxT = 16; /* T <= 16: 1-kernel direct decode (0 blockmap launch, 0 scratch) */

__device__ __forceinline__ int v20_moe_find_expert(const int32_t* __restrict__ off, int n_expert, int row) {
    if (row >= off[n_expert]) return -1;
    int lo = 0, hi = n_expert;
    while (lo + 1 < hi) {
        const int mid = (lo + hi) >> 1;
        if (off[mid] <= row) lo = mid;
        else                 hi = mid;
    }
    return lo;
}

struct V20MoeTab {
    const void* const* tab; /* pointer array (s0 == 0) or stacked base (s0 > 0) */
    unsigned long long s0;  /* byte stride between entries when stacked; 0 for pointer table */
    int                ld;  /* element stride along dim 1 */
    int                pad;
};

struct V20MoeQTabs {
    V20MoeTab w[2];
    V20MoeTab s[2];
    int       sdt[2]; /* 0 = bf16, 1 = f16, 2 = f32 */
};

__device__ __forceinline__ const uint8_t* v20_moe_tab_at(const V20MoeTab& t, int e) {
    if (t.s0 == 0ull) return (const uint8_t*)t.tab[e];
    return (const uint8_t*)t.tab + (size_t)e * (size_t)t.s0;
}

__device__ __forceinline__ float v20_moe_load_scale(const uint8_t* p, int sdt) {
    if (sdt == 0) return bf16_to_f32((uint16_t)ldg_u16((const uint16_t*)p));
    if (sdt == 1) return f16_to_f32((uint16_t)ldg_u16((const uint16_t*)p));
    return ldg_f32((const float*)p);
}

__device__ __forceinline__ v20_u32x4 v20_moe_load16(const uint8_t* p, bool al16, bool nt) {
    if (al16) {
        if (nt) return __builtin_nontemporal_load((const v20_u32x4*)p);
        return *(const v20_u32x4*)p;
    }
    const uint32_t* q = (const uint32_t*)p;
    if (nt) {
        return v20_u32x4{
            __builtin_nontemporal_load(q + 0), __builtin_nontemporal_load(q + 1),
            __builtin_nontemporal_load(q + 2), __builtin_nontemporal_load(q + 3)
        };
    }
    return v20_u32x4{ ldg_u32(q + 0), ldg_u32(q + 1), ldg_u32(q + 2), ldg_u32(q + 3) };
}

inline int v20_moe_tab_of(const RadTensor* t, int elem_bytes, long long entries,
                          long long rows, long long cols, int ld_align_elems, V20MoeTab* out) {
    if (!t || !t->data || t->rank != 3) return V20_NO(RAD_E_SHAPE);
    if (t->shape[0] < entries || t->shape[1] < rows || t->shape[2] < cols)
        return V20_NO(RAD_E_SHAPE);
    if (t->stride[2] != 1 || t->stride[1] < cols || t->stride[1] > (long long)INT32_MAX)
        return V20_NO(RAD_E_STRIDE);
    if (ld_align_elems > 1 && (t->stride[1] % ld_align_elems) != 0)
        return V20_NO(RAD_E_STRIDE);
    if (t->stride[0] < 0) return V20_NO(RAD_E_STRIDE);
    if (t->stride[0] == 0) {
        if (!v20_aligned(t->data, 8)) return V20_NO(RAD_E_ALIGN);
    } else {
        if (entries > 1 && t->stride[0] < rows * t->stride[1]) return V20_NO(RAD_E_STRIDE);
        if (t->stride[0] > (long long)(INT64_MAX / elem_bytes)) return V20_NO(RAD_E_STRIDE);
        if (entries > 1 && ld_align_elems > 1 && (t->stride[0] % ld_align_elems) != 0)
            return V20_NO(RAD_E_STRIDE);
        const unsigned base_align =
            (unsigned)elem_bytes * (unsigned)(ld_align_elems > 1 ? ld_align_elems : 1);
        if (!v20_aligned(t->data, base_align)) return V20_NO(RAD_E_ALIGN);
    }
    out->tab = (const void* const*)t->data;
    out->s0  = (unsigned long long)((uint64_t)t->stride[0] * (uint64_t)elem_bytes);
    out->ld  = (int)t->stride[1];
    out->pad = 0;
    return RAD_OK;
}

/* Upper bound on run-aligned blockmap tile count for any expert distribution and FM. */
inline int64_t v20_moe_map_cap(int64_t T, int64_t n_expert, int64_t FM) {
    const int64_t bound = n_expert + 1 + T / FM;
    return (T < bound) ? T : bound;
}

inline int64_t v20_moe_map_bytes(int64_t cap) {
    const int64_t raw = (1 + 2 * cap) * (int64_t)sizeof(uint32_t);
    return (raw + 15) & ~(int64_t)15;
}

inline int64_t v20_moe_map_scratch_common(const RadArgs* a, int y_idx) {
    if (!a) return V20_NO(RAD_E_INVAL);
    const long long ne    = v20_geti_or(a, "n_expert", 0);
    const long long top_k = v20_geti_or(a, "top_k", 1);
    if (ne < 1 || ne > 65536 || top_k < 1) return V20_NO(RAD_E_SHAPE);

    long long N_out = 0;
    if (y_idx == 8) {
        const RadTensor* W0 = v20_opt(a, 2);
        const long long N_even = v20_geti_or(a, "N", (W0 && W0->rank >= 3) ? W0->shape[1] : 0);
        const long long N_odd  = (ne > 1) ? v20_geti_or(a, "N_odd", N_even) : N_even;
        N_out = (N_even > N_odd) ? N_even : N_odd;
    } else {
        const RadTensor* W = v20_opt(a, 1);
        N_out = v20_geti_or(a, "N", (W && W->rank >= 3) ? W->shape[1] : 0);
    }

    long long T = 0;
    const RadTensor* Y = v20_opt(a, y_idx);
    if (Y && Y->data && N_out > 0) {
        const long long y_ld = v20_rows_pitch(Y, N_out, &T);
        if (y_ld < N_out) return V20_NO(RAD_E_STRIDE);
    } else {
        const long long M = v20_geti_or(a, "M", 0);
        if (M <= 0 || M > (long long)INT32_MAX / top_k) return V20_NO(RAD_E_SHAPE);
        T = M * top_k;
    }
    if (T <= 0 || T > (long long)INT32_MAX) return V20_NO(RAD_E_SHAPE);
    if (T <= kMoeDirectMaxT) {
        if (y_idx == 8) return 0; /* i8a8 uses 1-kernel direct path for all T <= 16 */
        const RadTensor* W = v20_opt(a, 1);
        const long long K  = v20_geti_or(a, "K", (W && W->rank >= 3) ? W->shape[2] : 0);
        if (K > 0 && K <= 512) return 0;
    }
    const int64_t cap = v20_moe_map_cap(T, ne, (int64_t)kMapMinFM);
    return v20_moe_map_bytes(cap);
}

/* Single-workgroup run-aligned blockmap builder (works for all 1 <= n_expert <= 65536):
 *   map[0]         = total active tiles (<= cap)
 *   map[1 + 2*b+0] = expert id e (or kMapTail for dropped tail rows)
 *   map[1 + 2*b+1] = starting sorted row r0 for tile b (tile covers [r0, min(r0+FM, end))).
 * Zero VGPR spills, 1040 B LDS, ~2-3 us. */
__global__ __launch_bounds__(256) void v20_moe_blockmap_kernel(
    const int32_t* __restrict__ off, uint32_t n_expert, uint32_t T,
    uint32_t FM, uint32_t cap, uint32_t* __restrict__ map) {
    constexpr uint32_t kNT = 256u;
    constexpr uint32_t kNW = 4u;
    __shared__ uint32_t s_wt[kNW];

    const uint32_t tid  = (uint32_t)threadIdx.x;
    const uint32_t lane = tid & 63u;
    const uint32_t wave = tid >> 6;
    const uint32_t live = (uint32_t)off[n_expert];

    uint32_t carry = 0u;
    for (uint32_t b = 0u; b <= n_expert; b += kNT) {
        const uint32_t e = b + tid;
        uint32_t lo = 0u, run = 0u, tiles = 0u;
        if (e < n_expert) {
            const int32_t l = off[e];
            const int32_t h = off[e + 1u];
            if (h > l) {
                lo    = (uint32_t)l;
                run   = (uint32_t)(h - l);
                tiles = (run + FM - 1u) / FM;
            }
        } else if (e == n_expert) {
            if (T > live) {
                lo    = live;
                run   = T - live;
                tiles = (run + FM - 1u) / FM;
            }
        }

        const uint32_t inc = v20_wave_incl_u32(tiles, lane);
        if (lane == 63u) s_wt[wave] = inc;
        __syncthreads();

        uint32_t below = 0u, tot = 0u;
#pragma unroll
        for (uint32_t w = 0u; w < kNW; ++w) {
            const uint32_t c = s_wt[w];
            if (w < wave) below += c;
            tot += c;
        }
        const uint32_t base_o = carry + below + inc - tiles;
        carry += tot;
        __syncthreads();

        if (tiles > 0u) {
            const uint32_t tag = (e < n_expert) ? e : kMapTail;
            uint32_t o = base_o;
            for (uint32_t r = 0u; r < run && o < cap; r += FM, ++o) {
                map[1u + 2u * o + 0u] = tag;
                map[1u + 2u * o + 1u] = lo + r;
            }
        }
    }
    if (tid == 0u) map[0] = (carry < cap) ? carry : cap;
}

/* ================================================================== 3. moe_gemm_q (i8a8 / i8a8h) */

constexpr int kMoeI8Group   = 128;
constexpr int kMoeTileBN    = 64;
constexpr int kMoeTilePad   = 18; /* 16 dwords (64B) + 2 dwords: 8B-aligned, 0-conflict ds_read_b64 */

/* Tier 0 — Single-kernel direct decode (T <= 16, e.g. M=1 single-stream decode):
 *   Skips blockmap launch & scratch completely (saves 60 kernel launches/token on 30-layer MoE).
 *   LANES_PER_ROW == 8  (K <= 1024): 8 rows/wave64 = 32 cols/blk, 128B/row coalesced.
 *   LANES_PER_ROW == 64 (K >  1024): 1 row/wave64  =  4 cols/blk, 1024B/wave64 coalesced. */
template <int LANES_PER_ROW, bool A_SORTED, int A_GROUP>
__global__ __launch_bounds__(256) void v20_moe_i8a8_direct_kernel(
    const int8_t* __restrict__ A, const float* __restrict__ AS,
    V20MoeQTabs tabs,
    const int32_t* __restrict__ sorted, const int32_t* __restrict__ off,
    uint16_t* __restrict__ Y,
    int T, int arows, int ne, int N_out, int N_even, int K_even, int N_odd, int K_odd,
    int parts, int top_k, int a_ld, int sa_ld, int y_ld) {
    static_assert(LANES_PER_ROW == 8 || LANES_PER_ROW == 16 || LANES_PER_ROW == 64,
                  "LANES_PER_ROW must be 8, 16, or 64");
    constexpr int kGroupsPerIter = LANES_PER_ROW / 8;  /* 1, 2, or 8 */
    constexpr int kRowsPerWave   = 64 / LANES_PER_ROW; /* 8, 4, or 1 */
    constexpr int kColsPerBlk    = 4 * kRowsPerWave;   /* 32, 16, or 4 */
    constexpr int kRowMask       = LANES_PER_ROW - 1;  /* 7, 15, or 63 */

    const int r = (int)blockIdx.y;
    if (r >= T) return;

    const int tid  = (int)threadIdx.x;
    const int wave = tid >> 6;
    const int lane = tid & 63;
    const int rw   = lane / LANES_PER_ROW;
    const int gl   = (lane >> 3) & (kGroupsPerIter - 1);
    const int kl   = lane & 7;
    const int col  = (int)blockIdx.x * kColsPerBlk + wave * kRowsPerWave + rw;
    if (col >= N_out) return;

    const int e = v20_moe_find_expert(off, ne, r);
    if (e < 0) {
        if ((lane & kRowMask) == 0) Y[(size_t)r * y_ld + col] = 0u;
        return;
    }
    const int f = sorted[r];
    const int t = (f < 0) ? -1 : (A_SORTED ? r : (f / top_k));
    if (t < 0 || t >= arows) {
        if ((lane & kRowMask) == 0) Y[(size_t)r * y_ld + col] = 0u;
        return;
    }

    const int par = e & 1;
    const int eix = e >> 1;
    const int N_e = par ? N_odd : N_even;
    const int K_e = par ? K_odd : K_even;
    const int G_e = K_e / kMoeI8Group;
    const int fy  = N_out / parts;
    const int fc  = N_e / parts;

    int wr = col;
    if (parts > 1 || N_e != N_out) {
        const int pp = col / fy;
        const int cp = col - pp * fy;
        wr = (cp < fc) ? (pp * fc + cp) : -1;
    }
    if (wr < 0) {
        if ((lane & kRowMask) == 0) Y[(size_t)r * y_ld + col] = 0u;
        return;
    }

    const uint8_t* w_base = v20_moe_tab_at(tabs.w[par], eix);
    const uint8_t* s_base = v20_moe_tab_at(tabs.s[par], eix);
    const int      w_ld   = tabs.w[par].ld;
    const int      s_ld   = tabs.s[par].ld;
    const int      sdt    = tabs.sdt[par];
    const size_t   s_eb   = (sdt == 2) ? 4u : 2u;

    const uint8_t* brow  = w_base + (size_t)wr * w_ld;
    const uint8_t* arow  = (const uint8_t*)(A + (size_t)t * a_ld);
    const bool     bal16 = ((((uintptr_t)brow) & 15u) == 0u);
    const bool     aal16 = ((((uintptr_t)arow) & 15u) == 0u);

    float acc = 0.0f;
    for (int g = gl; g < G_e; g += kGroupsPerIter) {
        const size_t kb = (size_t)g * kMoeI8Group + (size_t)kl * 16u;
        const v20_u32x4 bv = v20_moe_load16(brow + kb, bal16, true);
        const v20_u32x4 av = v20_moe_load16(arow + kb, aal16, false);
        int32_t s = 0;
        s = sdot4_i8x4(av.x, bv.x, s);
        s = sdot4_i8x4(av.y, bv.y, s);
        s = sdot4_i8x4(av.z, bv.z, s);
        s = sdot4_i8x4(av.w, bv.w, s);
        const int32_t tot = v20_xor_sum_i32<8>(s);
        if (kl == 0) {
            const int ag = (A_GROUP == 256) ? (g >> 1) : g;
            const float sa = ldg_f32(AS + (size_t)t * sa_ld + ag);
            const float sb = v20_moe_load_scale(s_base + ((size_t)wr * s_ld + (size_t)g) * s_eb, sdt);
            acc = __builtin_fmaf((float)tot * sa, sb, acc);
        }
    }

    if constexpr (LANES_PER_ROW == 8) {
        if (kl == 0) Y[(size_t)r * y_ld + col] = f32_to_bf16(acc);
    } else if constexpr (LANES_PER_ROW == 16) {
        float v = (kl == 0) ? acc : 0.0f;
        v += v20_xor_lane<8>(v);
        if ((lane & 15) == 0) Y[(size_t)r * y_ld + col] = f32_to_bf16(v);
    } else {
        float v = (kl == 0) ? acc : 0.0f;
        v += v20_xor_lane<8>(v);
        v += v20_xor_lane<16>(v);
        v += v20_xor_lane<32>(v);
        if (lane == 0) Y[(size_t)r * y_ld + col] = f32_to_bf16(v);
    }
}

/* Tier 1a — Short-K (K <= 1024, G <= 8) run-aligned FM=4 NT streaming sdot4 kernel:
 *   8 lanes/weight-row (128B = 1 full group coalesced per iter!) x 8 rows/wave64 x 4 waves
 *   = 32 output columns/block. 100% lane utilization for ALL K in {128, 256, 384, 512, 768, 1024}.
 *   Loads each expert's weights ONCE across 1..4 rows in the run (zero LDS, zero barriers, 0 spills). */
template <bool A_SORTED, int A_GROUP>
__global__ __launch_bounds__(256) void v20_moe_i8a8_stream_kshort_kernel(
    const int8_t* __restrict__ A, const float* __restrict__ AS,
    V20MoeQTabs tabs,
    const int32_t* __restrict__ sorted, const int32_t* __restrict__ off,
    const uint32_t* __restrict__ map,
    uint16_t* __restrict__ Y,
    int T, int arows, int N_out, int N_even, int K_even, int N_odd, int K_odd,
    int parts, int top_k, int a_ld, int sa_ld, int y_ld) {
    const uint32_t tile_id = (uint32_t)blockIdx.z * (uint32_t)gridDim.y + (uint32_t)blockIdx.y;
    if (tile_id >= map[0]) return;

    const int tid  = (int)threadIdx.x;
    const int wave = tid >> 6;
    const int lane = tid & 63;
    const int rw   = lane >> 3; /* 0..7: 8 output cols per wave64 */
    const int kl   = lane & 7;  /* 0..7: 8 lanes x 16B = 128B (exact 1 group) */
    const int col  = (int)blockIdx.x * 32 + wave * 8 + rw;
    if (col >= N_out) return;

    const uint32_t tag = map[1u + 2u * tile_id + 0u];
    const int      r0  = (int)map[1u + 2u * tile_id + 1u];

    if (tag == kMapTail) {
        const int r1 = (r0 + 4 < T) ? (r0 + 4) : T;
        if (kl == 0) {
            for (int r = r0; r < r1; ++r) Y[(size_t)r * y_ld + col] = 0u;
        }
        return;
    }

    const int e    = (int)tag;
    const int eend = off[e + 1];
    const int r1   = (r0 + 4 < eend) ? (r0 + 4) : eend;
    const int nr   = r1 - r0;
    if (nr <= 0) return;

    const int par = e & 1;
    const int eix = e >> 1;
    const int N_e = par ? N_odd : N_even;
    const int K_e = par ? K_odd : K_even;
    const int G_e = K_e / kMoeI8Group;
    const int fy  = N_out / parts;
    const int fc  = N_e / parts;

    int wr = col;
    if (parts > 1 || N_e != N_out) {
        const int pp = col / fy;
        const int cp = col - pp * fy;
        wr = (cp < fc) ? (pp * fc + cp) : -1;
    }
    if (wr < 0) {
        if (kl == 0) {
            for (int r = r0; r < r1; ++r) Y[(size_t)r * y_ld + col] = 0u;
        }
        return;
    }

    int tok[4];
#pragma unroll
    for (int m = 0; m < 4; ++m) {
        if (m < nr) {
            const int r = r0 + m;
            const int f = sorted[r];
            int t = (f < 0) ? -1 : (A_SORTED ? r : (f / top_k));
            if (t < 0 || t >= arows) t = -1;
            tok[m] = t;
        } else {
            tok[m] = -1;
        }
    }

    const uint8_t* w_base = v20_moe_tab_at(tabs.w[par], eix);
    const uint8_t* s_base = v20_moe_tab_at(tabs.s[par], eix);
    const int      w_ld   = tabs.w[par].ld;
    const int      s_ld   = tabs.s[par].ld;
    const int      sdt    = tabs.sdt[par];
    const size_t   s_eb   = (sdt == 2) ? 4u : 2u;

    const uint8_t* brow  = w_base + (size_t)wr * w_ld;
    const bool     bal16 = ((((uintptr_t)brow) & 15u) == 0u);
    const bool     aal16 = ((((uintptr_t)A) & 15u) == 0u) && ((a_ld & 15) == 0);

    if (nr == 1) {
        const int t0 = tok[0];
        if (t0 < 0) {
            if (kl == 0) Y[(size_t)r0 * y_ld + col] = 0u;
            return;
        }
        const uint8_t* a0 = (const uint8_t*)(A + (size_t)t0 * a_ld);
        const bool a0_16  = aal16 || ((((uintptr_t)a0) & 15u) == 0u);
        float acc = 0.0f;
        for (int g = 0; g < G_e; ++g) {
            const size_t kb = (size_t)g * kMoeI8Group + (size_t)kl * 16u;
            const v20_u32x4 bv = v20_moe_load16(brow + kb, bal16, true);
            const v20_u32x4 av = v20_moe_load16(a0 + kb, a0_16, false);
            int32_t s = 0;
            s = sdot4_i8x4(av.x, bv.x, s);
            s = sdot4_i8x4(av.y, bv.y, s);
            s = sdot4_i8x4(av.z, bv.z, s);
            s = sdot4_i8x4(av.w, bv.w, s);
            const int32_t tot = v20_xor_sum_i32<8>(s);
            if (kl == 0) {
                const int ag = (A_GROUP == 256) ? (g >> 1) : g;
                const float sa = ldg_f32(AS + (size_t)t0 * sa_ld + ag);
                const float sb = v20_moe_load_scale(s_base + ((size_t)wr * s_ld + (size_t)g) * s_eb, sdt);
                acc = __builtin_fmaf((float)tot * sa, sb, acc);
            }
        }
        if (kl == 0) Y[(size_t)r0 * y_ld + col] = f32_to_bf16(acc);
        return;
    }

    float acc[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
    for (int g = 0; g < G_e; ++g) {
        const size_t kb = (size_t)g * kMoeI8Group + (size_t)kl * 16u;
        const v20_u32x4 bv = v20_moe_load16(brow + kb, bal16, true);
        const float sb = (kl == 0)
                             ? v20_moe_load_scale(s_base + ((size_t)wr * s_ld + (size_t)g) * s_eb, sdt)
                             : 0.0f;
        const int ag = (A_GROUP == 256) ? (g >> 1) : g;
#pragma unroll
        for (int m = 0; m < 4; ++m) {
            if (m < nr && tok[m] >= 0) {
                const uint8_t* am = (const uint8_t*)(A + (size_t)tok[m] * a_ld);
                const v20_u32x4 av = v20_moe_load16(am + kb, aal16, false);
                int32_t s = 0;
                s = sdot4_i8x4(av.x, bv.x, s);
                s = sdot4_i8x4(av.y, bv.y, s);
                s = sdot4_i8x4(av.z, bv.z, s);
                s = sdot4_i8x4(av.w, bv.w, s);
                const int32_t tot = v20_xor_sum_i32<8>(s);
                if (kl == 0) {
                    const float sa = ldg_f32(AS + (size_t)tok[m] * sa_ld + ag);
                    acc[m] = __builtin_fmaf((float)tot * sa, sb, acc[m]);
                }
            }
        }
    }
    if (kl == 0) {
#pragma unroll
        for (int m = 0; m < 4; ++m) {
            if (m < nr) Y[(size_t)(r0 + m) * y_ld + col] = (tok[m] >= 0) ? f32_to_bf16(acc[m]) : 0u;
        }
    }
}

/* Tier 1b — Wide-K (K > 1024, e.g. Gemma-4 K=2816, Qwen3.6 K=2048) run-aligned FM=4 NT streaming:
 *   KW_GROUPS == 2: 16 lanes/row (2 groups = 256B/step) x 4 rows/wave64 = 16 cols/blk (exact 11 iters for K=2816).
 *   KW_GROUPS == 4: 32 lanes/row (4 groups = 512B/step) x 2 rows/wave64 =  8 cols/blk (zero 4096B bank aliasing for K=2048).
 *   Reuses each loaded weight across 1..4 rows in the expert run (zero LDS, zero barriers, 0 spills). */
template <int KW_GROUPS, bool A_SORTED, int A_GROUP>
__global__ __launch_bounds__(256) void v20_moe_i8a8_stream_kwide_kernel(
    const int8_t* __restrict__ A, const float* __restrict__ AS,
    V20MoeQTabs tabs,
    const int32_t* __restrict__ sorted, const int32_t* __restrict__ off,
    const uint32_t* __restrict__ map,
    uint16_t* __restrict__ Y,
    int T, int arows, int N_out, int N_even, int K_even, int N_odd, int K_odd,
    int parts, int top_k, int a_ld, int sa_ld, int y_ld) {
    static_assert(KW_GROUPS == 2 || KW_GROUPS == 4, "KW_GROUPS must be 2 or 4");
    constexpr int kLanesPerRow = KW_GROUPS * 8;        /* 16 or 32 */
    constexpr int kRowsPerWave = 64 / kLanesPerRow;    /* 4 or 2 */
    constexpr int kColsPerBlk  = 4 * kRowsPerWave;     /* 16 or 8 */
    constexpr int kRowMask     = kLanesPerRow - 1;     /* 15 or 31 */

    const uint32_t tile_id = (uint32_t)blockIdx.z * (uint32_t)gridDim.y + (uint32_t)blockIdx.y;
    if (tile_id >= map[0]) return;

    const int tid  = (int)threadIdx.x;
    const int wave = tid >> 6;
    const int lane = tid & 63;
    const int rw   = lane / kLanesPerRow;
    const int gl   = (lane >> 3) & (KW_GROUPS - 1);
    const int kl   = lane & 7;
    const int col  = (int)blockIdx.x * kColsPerBlk + wave * kRowsPerWave + rw;
    if (col >= N_out) return;

    const uint32_t tag = map[1u + 2u * tile_id + 0u];
    const int      r0  = (int)map[1u + 2u * tile_id + 1u];

    if (tag == kMapTail) {
        const int r1 = (r0 + 4 < T) ? (r0 + 4) : T;
        if ((lane & kRowMask) == 0) {
            for (int r = r0; r < r1; ++r) Y[(size_t)r * y_ld + col] = 0u;
        }
        return;
    }

    const int e    = (int)tag;
    const int eend = off[e + 1];
    const int r1   = (r0 + 4 < eend) ? (r0 + 4) : eend;
    const int nr   = r1 - r0;
    if (nr <= 0) return;

    const int par = e & 1;
    const int eix = e >> 1;
    const int N_e = par ? N_odd : N_even;
    const int K_e = par ? K_odd : K_even;
    const int G_e = K_e / kMoeI8Group;
    const int fy  = N_out / parts;
    const int fc  = N_e / parts;

    int wr = col;
    if (parts > 1 || N_e != N_out) {
        const int pp = col / fy;
        const int cp = col - pp * fy;
        wr = (cp < fc) ? (pp * fc + cp) : -1;
    }
    if (wr < 0) {
        if ((lane & kRowMask) == 0) {
            for (int r = r0; r < r1; ++r) Y[(size_t)r * y_ld + col] = 0u;
        }
        return;
    }

    int tok[4];
#pragma unroll
    for (int m = 0; m < 4; ++m) {
        if (m < nr) {
            const int r = r0 + m;
            const int f = sorted[r];
            int t = (f < 0) ? -1 : (A_SORTED ? r : (f / top_k));
            if (t < 0 || t >= arows) t = -1;
            tok[m] = t;
        } else {
            tok[m] = -1;
        }
    }

    const uint8_t* w_base = v20_moe_tab_at(tabs.w[par], eix);
    const uint8_t* s_base = v20_moe_tab_at(tabs.s[par], eix);
    const int      w_ld   = tabs.w[par].ld;
    const int      s_ld   = tabs.s[par].ld;
    const int      sdt    = tabs.sdt[par];
    const size_t   s_eb   = (sdt == 2) ? 4u : 2u;

    const uint8_t* brow  = w_base + (size_t)wr * w_ld;
    const bool     bal16 = ((((uintptr_t)brow) & 15u) == 0u);
    const bool     aal16 = ((((uintptr_t)A) & 15u) == 0u) && ((a_ld & 15) == 0);

    if (nr == 1) {
        const int t0 = tok[0];
        if (t0 < 0) {
            if ((lane & kRowMask) == 0) Y[(size_t)r0 * y_ld + col] = 0u;
            return;
        }
        const uint8_t* a0 = (const uint8_t*)(A + (size_t)t0 * a_ld);
        const bool a0_16  = aal16 || ((((uintptr_t)a0) & 15u) == 0u);
        float acc = 0.0f;
        for (int g = gl; g < G_e; g += KW_GROUPS) {
            const size_t kb = (size_t)g * kMoeI8Group + (size_t)kl * 16u;
            const v20_u32x4 bv = v20_moe_load16(brow + kb, bal16, true);
            const v20_u32x4 av = v20_moe_load16(a0 + kb, a0_16, false);
            int32_t s = 0;
            s = sdot4_i8x4(av.x, bv.x, s);
            s = sdot4_i8x4(av.y, bv.y, s);
            s = sdot4_i8x4(av.z, bv.z, s);
            s = sdot4_i8x4(av.w, bv.w, s);
            const int32_t tot = v20_xor_sum_i32<8>(s);
            if (kl == 0) {
                const int ag = (A_GROUP == 256) ? (g >> 1) : g;
                const float sa = ldg_f32(AS + (size_t)t0 * sa_ld + ag);
                const float sb = v20_moe_load_scale(s_base + ((size_t)wr * s_ld + (size_t)g) * s_eb, sdt);
                acc = __builtin_fmaf((float)tot * sa, sb, acc);
            }
        }
        float v = (kl == 0) ? acc : 0.0f;
        v += v20_xor_lane<8>(v);
        if constexpr (KW_GROUPS == 4) v += v20_xor_lane<16>(v);
        if ((lane & kRowMask) == 0) Y[(size_t)r0 * y_ld + col] = f32_to_bf16(v);
        return;
    }

    float acc[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
    for (int g = gl; g < G_e; g += KW_GROUPS) {
        const size_t kb = (size_t)g * kMoeI8Group + (size_t)kl * 16u;
        const v20_u32x4 bv = v20_moe_load16(brow + kb, bal16, true);
        const float sb = (kl == 0)
                             ? v20_moe_load_scale(s_base + ((size_t)wr * s_ld + (size_t)g) * s_eb, sdt)
                             : 0.0f;
        const int ag = (A_GROUP == 256) ? (g >> 1) : g;
#pragma unroll
        for (int m = 0; m < 4; ++m) {
            if (m < nr && tok[m] >= 0) {
                const uint8_t* am = (const uint8_t*)(A + (size_t)tok[m] * a_ld);
                const v20_u32x4 av = v20_moe_load16(am + kb, aal16, false);
                int32_t s = 0;
                s = sdot4_i8x4(av.x, bv.x, s);
                s = sdot4_i8x4(av.y, bv.y, s);
                s = sdot4_i8x4(av.z, bv.z, s);
                s = sdot4_i8x4(av.w, bv.w, s);
                const int32_t tot = v20_xor_sum_i32<8>(s);
                if (kl == 0) {
                    const float sa = ldg_f32(AS + (size_t)tok[m] * sa_ld + ag);
                    acc[m] = __builtin_fmaf((float)tot * sa, sb, acc[m]);
                }
            }
        }
    }
#pragma unroll
    for (int m = 0; m < 4; ++m) {
        float v = (kl == 0) ? acc[m] : 0.0f;
        v += v20_xor_lane<8>(v);
        if constexpr (KW_GROUPS == 4) v += v20_xor_lane<16>(v);
        if ((lane & kRowMask) == 0 && m < nr)
            Y[(size_t)(r0 + m) * y_ld + col] = (tok[m] >= 0) ? f32_to_bf16(v) : 0u;
    }
}

/* Tier 2 — Run-aligned LDS-tiled wave64 sdot4_i8x4 kernel for prefill (TM in {16, 32, 64}, TN=64, KC=64):
 *   Matches libv20/v20_gemm_w8a8.hip's zero-spill ds_read_b64 microkernel:
 *   - ONE expert run [r0, r1) per block from map (zero cross-expert straddling, zero serial loops)
 *   - s_wr[64] in LDS trims 4 VGPRs so TM=16 and TM=32 fit <=64 VGPRs with V20_WAVES(4) (0 spills!)
 *   - B_NT=true on TM=16/32 avoids thrashing L2 with single-use expert weights. */
template <int TM, bool A_SORTED, int A_GROUP, bool B_NT>
__device__ __forceinline__ void v20_moe_i8a8_tiled_body(
    const int8_t* __restrict__ A, const float* __restrict__ AS,
    V20MoeQTabs tabs,
    const int32_t* __restrict__ sorted, const int32_t* __restrict__ off,
    const uint32_t* __restrict__ map,
    uint16_t* __restrict__ Y,
    int T, int arows, int N_out, int N_even, int K_even, int N_odd, int K_odd,
    int parts, int top_k, int a_ld, int sa_ld, int y_ld) {
    static_assert(TM == 16 || TM == 32 || TM == 64, "TM must be 16, 32, or 64");
    constexpr int MI = TM / 16;

    const uint32_t tile_id = (uint32_t)blockIdx.z * (uint32_t)gridDim.y + (uint32_t)blockIdx.y;
    if (tile_id >= map[0]) return;

    __shared__ __align__(16) uint32_t sA[TM][kMoeTilePad];
    __shared__ __align__(16) uint32_t sB[kMoeTileBN][kMoeTilePad];
    __shared__ int32_t s_tok[TM];
    __shared__ int32_t s_wr[kMoeTileBN];

    const int tid    = (int)threadIdx.x;
    const int tr     = tid >> 4; /* 0..15 */
    const int tc     = tid & 15; /* 0..15 */
    const int st_row = tid >> 2; /* 0..63 */
    const int st_stp = tid & 3;  /* 0..3 (four 16B chunks across KC=64) */
    const int n0     = (int)blockIdx.x * kMoeTileBN;
    if (n0 >= N_out) return;

    const uint32_t tag = map[1u + 2u * tile_id + 0u];
    const int      r0  = (int)map[1u + 2u * tile_id + 1u];

    if (tag == kMapTail) {
        const int r1 = (r0 + TM < T) ? (r0 + TM) : T;
#pragma unroll
        for (int i = 0; i < MI; ++i) {
            const int m = r0 + tr + i * 16;
            if (m < r1) {
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const int col = n0 + tc + j * 16;
                    if (col < N_out) Y[(size_t)m * y_ld + col] = 0u;
                }
            }
        }
        return;
    }

    const int ee   = (int)tag;
    const int eend = off[ee + 1];
    const int r1   = (r0 + TM < eend) ? (r0 + TM) : eend;
    const int mr   = r1 - r0;
    if (mr <= 0) return;

    const int par = ee & 1;
    const int eix = ee >> 1;
    const int N_e = par ? N_odd : N_even;
    const int K_e = par ? K_odd : K_even;
    const int G_e = K_e / kMoeI8Group;
    const int fy  = N_out / parts;
    const int fc  = N_e / parts;

    if (tid < TM) {
        int tok = -1;
        if (tid < mr) {
            const int idx = r0 + tid;
            const int f   = sorted[idx];
            tok = (f < 0) ? -1 : (A_SORTED ? idx : (f / top_k));
            if (tok < 0 || tok >= arows) tok = -1;
        }
        s_tok[tid] = tok;
    }
    if (tid < kMoeTileBN) {
        const int col = n0 + tid;
        int wr = -1;
        if (col < N_out) {
            if (parts == 1 && N_e == N_out) {
                wr = col;
            } else {
                const int pp = col / fy;
                const int cp = col - pp * fy;
                wr = (cp < fc) ? (pp * fc + cp) : -1;
            }
        }
        s_wr[tid] = wr;
    }
    __syncthreads();

    const uint8_t* w_base = v20_moe_tab_at(tabs.w[par], eix);
    const uint8_t* s_base = v20_moe_tab_at(tabs.s[par], eix);
    const int      w_ld   = tabs.w[par].ld;
    const int      s_ld   = tabs.s[par].ld;
    const int      sdt    = tabs.sdt[par];
    const size_t   s_eb   = (sdt == 2) ? 4u : 2u;

    const int st_wr = s_wr[st_row];
    const uint8_t* st_brow = (st_wr >= 0) ? (w_base + (size_t)st_wr * w_ld) : nullptr;
    const bool st_bal16 = st_brow && ((((uintptr_t)st_brow) & 15u) == 0u);

    const int tok_st = (st_row < TM) ? s_tok[st_row] : -1;
    const uint8_t* st_arow = (tok_st >= 0) ? (const uint8_t*)(A + (size_t)tok_st * a_ld) : nullptr;
    const bool st_aal16 = st_arow && ((((uintptr_t)st_arow) & 15u) == 0u);

    float   acc[MI][4];
    int32_t sub[MI][4];
#pragma unroll
    for (int i = 0; i < MI; ++i) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            acc[i][j] = 0.0f;
            sub[i][j] = 0;
        }
    }

    for (int g = 0; g < G_e; ++g) {
#pragma unroll 1
        for (int half = 0; half < 2; ++half) {
            const size_t k_base = (size_t)g * kMoeI8Group + (size_t)half * 64u + (size_t)st_stp * 16u;

            if (st_row < TM) {
                v20_u32x4 av{ 0u, 0u, 0u, 0u };
                if (st_arow) av = v20_moe_load16(st_arow + k_base, st_aal16, false);
                *(v20_u32x2*)(&sA[st_row][st_stp * 4 + 0]) = v20_u32x2{ av.x, av.y };
                *(v20_u32x2*)(&sA[st_row][st_stp * 4 + 2]) = v20_u32x2{ av.z, av.w };
            }

            v20_u32x4 bv{ 0u, 0u, 0u, 0u };
            if (st_brow) bv = v20_moe_load16(st_brow + k_base, st_bal16, B_NT);
            *(v20_u32x2*)(&sB[st_row][st_stp * 4 + 0]) = v20_u32x2{ bv.x, bv.y };
            *(v20_u32x2*)(&sB[st_row][st_stp * 4 + 2]) = v20_u32x2{ bv.z, bv.w };

            __syncthreads();

#pragma unroll 4
            for (int kc = 0; kc < 8; ++kc) {
                v20_u32x2 bf[4];
#pragma unroll
                for (int j = 0; j < 4; ++j)
                    bf[j] = *(const v20_u32x2*)(&sB[tc + j * 16][kc * 2]);
#pragma unroll
                for (int i = 0; i < MI; ++i) {
                    const v20_u32x2 af = *(const v20_u32x2*)(&sA[tr + i * 16][kc * 2]);
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        sub[i][j] = sdot4_i8x4(af.x, bf[j].x, sub[i][j]);
                        sub[i][j] = sdot4_i8x4(af.y, bf[j].y, sub[i][j]);
                    }
                }
            }
            __syncthreads();
        }

        const int ag = (A_GROUP == 256) ? (g >> 1) : g;
        float sb[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int wj = s_wr[tc + j * 16];
            sb[j] = (wj >= 0)
                        ? v20_moe_load_scale(s_base + ((size_t)wj * s_ld + (size_t)g) * s_eb, sdt)
                        : 0.0f;
        }
#pragma unroll
        for (int i = 0; i < MI; ++i) {
            const int ti = s_tok[tr + i * 16];
            const float sa = (ti >= 0) ? ldg_f32(AS + (size_t)ti * sa_ld + ag) : 0.0f;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                acc[i][j] = __builtin_fmaf((float)sub[i][j] * sa, sb[j], acc[i][j]);
                sub[i][j] = 0;
            }
        }
    }

#pragma unroll
    for (int i = 0; i < MI; ++i) {
        const int m = r0 + tr + i * 16;
        if (m >= r1) continue;
        const int ti = s_tok[tr + i * 16];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int col = n0 + tc + j * 16;
            if (col < N_out) {
                Y[(size_t)m * y_ld + col] = (ti >= 0 && s_wr[tc + j * 16] >= 0)
                                                ? f32_to_bf16(acc[i][j])
                                                : 0u;
            }
        }
    }
}

template <bool A_SORTED, int A_GROUP>
__global__ __launch_bounds__(256) V20_WAVES(4) void v20_moe_i8a8_tiled16_kernel(
    const int8_t* __restrict__ A, const float* __restrict__ AS,
    V20MoeQTabs tabs,
    const int32_t* __restrict__ sorted, const int32_t* __restrict__ off,
    const uint32_t* __restrict__ map,
    uint16_t* __restrict__ Y,
    int T, int arows, int N_out, int N_even, int K_even, int N_odd, int K_odd,
    int parts, int top_k, int a_ld, int sa_ld, int y_ld) {
    v20_moe_i8a8_tiled_body<16, A_SORTED, A_GROUP, true>(
        A, AS, tabs, sorted, off, map, Y, T, arows, N_out, N_even, K_even, N_odd, K_odd,
        parts, top_k, a_ld, sa_ld, y_ld);
}

template <bool A_SORTED, int A_GROUP>
__global__ __launch_bounds__(256) V20_WAVES(4) void v20_moe_i8a8_tiled32_kernel(
    const int8_t* __restrict__ A, const float* __restrict__ AS,
    V20MoeQTabs tabs,
    const int32_t* __restrict__ sorted, const int32_t* __restrict__ off,
    const uint32_t* __restrict__ map,
    uint16_t* __restrict__ Y,
    int T, int arows, int N_out, int N_even, int K_even, int N_odd, int K_odd,
    int parts, int top_k, int a_ld, int sa_ld, int y_ld) {
    v20_moe_i8a8_tiled_body<32, A_SORTED, A_GROUP, true>(
        A, AS, tabs, sorted, off, map, Y, T, arows, N_out, N_even, K_even, N_odd, K_odd,
        parts, top_k, a_ld, sa_ld, y_ld);
}

template <bool A_SORTED, int A_GROUP>
__global__ __launch_bounds__(256) V20_WAVES(2) void v20_moe_i8a8_tiled64_kernel(
    const int8_t* __restrict__ A, const float* __restrict__ AS,
    V20MoeQTabs tabs,
    const int32_t* __restrict__ sorted, const int32_t* __restrict__ off,
    const uint32_t* __restrict__ map,
    uint16_t* __restrict__ Y,
    int T, int arows, int N_out, int N_even, int K_even, int N_odd, int K_odd,
    int parts, int top_k, int a_ld, int sa_ld, int y_ld) {
    v20_moe_i8a8_tiled_body<64, A_SORTED, A_GROUP, false>(
        A, AS, tabs, sorted, off, map, Y, T, arows, N_out, N_even, K_even, N_odd, K_odd,
        parts, top_k, a_ld, sa_ld, y_ld);
}

/* ================================================================== 4. moe_gemm (bf16) */

__device__ __forceinline__ void v20_bf16_fma_u32(uint32_t a2, uint32_t b2, float& acc) {
    acc = __builtin_fmaf(bf16_to_f32((uint16_t)(a2 & 0xffffu)),
                         bf16_to_f32((uint16_t)(b2 & 0xffffu)), acc);
    acc = __builtin_fmaf(bf16_to_f32((uint16_t)(a2 >> 16)),
                         bf16_to_f32((uint16_t)(b2 >> 16)), acc);
}

/* Tier 0 — Single-kernel direct BF16 decode (T <= 16, e.g. M=1 single-stream decode):
 *   Skips blockmap launch & scratch completely.
 *   LANES_PER_ROW == 8  (K <= 512, e.g. Gemma-4 TP=2 down K=352): 8 rows/wave64 = 32 cols/blk.
 *   LANES_PER_ROW == 16 (K >  512, e.g. Gemma-4 TP=1 down K=704): 4 rows/wave64 = 16 cols/blk. */
template <int LANES_PER_ROW, bool A_SORTED>
__global__ __launch_bounds__(256) void v20_moe_bf16_direct_kernel(
    const uint16_t* __restrict__ A, V20MoeTab wtab,
    const int32_t* __restrict__ sorted, const int32_t* __restrict__ off,
    uint16_t* __restrict__ Y,
    int T, int arows, int ne, int N, int K, int top_k, int a_ld, int y_ld) {
    static_assert(LANES_PER_ROW == 8 || LANES_PER_ROW == 16, "LANES_PER_ROW must be 8 or 16");
    constexpr int kRowsPerWave = 64 / LANES_PER_ROW;
    constexpr int kColsPerBlk  = 4 * kRowsPerWave;
    constexpr int kStepK       = LANES_PER_ROW * 8;

    const int r = (int)blockIdx.y;
    if (r >= T) return;

    const int tid  = (int)threadIdx.x;
    const int wave = tid >> 6;
    const int lane = tid & 63;
    const int rw   = lane / LANES_PER_ROW;
    const int kl   = lane & (LANES_PER_ROW - 1);
    const int col  = (int)blockIdx.x * kColsPerBlk + wave * kRowsPerWave + rw;
    if (col >= N) return;

    const int e = v20_moe_find_expert(off, ne, r);
    if (e < 0) {
        if (kl == 0) Y[(size_t)r * y_ld + col] = 0u;
        return;
    }
    const int f = sorted[r];
    const int t = (f < 0) ? -1 : (A_SORTED ? r : (f / top_k));
    if (t < 0 || t >= arows) {
        if (kl == 0) Y[(size_t)r * y_ld + col] = 0u;
        return;
    }

    const uint8_t* w_base = v20_moe_tab_at(wtab, e);
    const size_t   w_rb   = (size_t)wtab.ld * 2u;
    const uint8_t* brow   = w_base + (size_t)col * w_rb;
    const uint8_t* arow   = (const uint8_t*)(A + (size_t)t * a_ld);
    const bool     bal16  = ((((uintptr_t)brow) & 15u) == 0u);
    const bool     aal16  = ((((uintptr_t)arow) & 15u) == 0u);

    float acc = 0.0f;
    for (int k = kl * 8; k < K; k += kStepK) {
        const size_t boff = (size_t)k * 2u;
        const v20_u32x4 bv = v20_moe_load16(brow + boff, bal16, true);
        const v20_u32x4 av = v20_moe_load16(arow + boff, aal16, false);
        v20_bf16_fma_u32(av.x, bv.x, acc);
        v20_bf16_fma_u32(av.y, bv.y, acc);
        v20_bf16_fma_u32(av.z, bv.z, acc);
        v20_bf16_fma_u32(av.w, bv.w, acc);
    }
    const float v = v20_xor_sum<LANES_PER_ROW>(acc);
    if (kl == 0) Y[(size_t)r * y_ld + col] = f32_to_bf16(v);
}

/* Tier 1 — Run-aligned FM=4 wave64 NT streaming BF16 kernel for decode & concurrent decode:
 *   16 lanes/row (128 bf16 = 256B per step) x 4 rows/wave64 x 4 waves = 16 output cols/block.
 *   Reuses each loaded weight across 1..4 rows of the same expert in one pass (0 LDS, 0 spills). */
template <bool A_SORTED>
__global__ __launch_bounds__(256) void v20_moe_bf16_stream_kernel(
    const uint16_t* __restrict__ A, V20MoeTab wtab,
    const int32_t* __restrict__ sorted, const int32_t* __restrict__ off,
    const uint32_t* __restrict__ map,
    uint16_t* __restrict__ Y,
    int T, int arows, int N, int K, int top_k, int a_ld, int y_ld) {
    const uint32_t tile_id = (uint32_t)blockIdx.z * (uint32_t)gridDim.y + (uint32_t)blockIdx.y;
    if (tile_id >= map[0]) return;

    const int tid  = (int)threadIdx.x;
    const int wave = tid >> 6;
    const int lane = tid & 63;
    const int rw   = lane >> 4; /* 0..3: 4 cols per wave64 */
    const int kl   = lane & 15; /* 0..15: 16 lanes x 8 bf16 = 128 bf16/iter */
    const int col  = (int)blockIdx.x * 16 + wave * 4 + rw;
    if (col >= N) return;

    const uint32_t tag = map[1u + 2u * tile_id + 0u];
    const int      r0  = (int)map[1u + 2u * tile_id + 1u];

    if (tag == kMapTail) {
        const int r1 = (r0 + 4 < T) ? (r0 + 4) : T;
        if (kl == 0) {
            for (int r = r0; r < r1; ++r) Y[(size_t)r * y_ld + col] = 0u;
        }
        return;
    }

    const int e    = (int)tag;
    const int eend = off[e + 1];
    const int r1   = (r0 + 4 < eend) ? (r0 + 4) : eend;
    const int nr   = r1 - r0;
    if (nr <= 0) return;

    int tok[4];
#pragma unroll
    for (int m = 0; m < 4; ++m) {
        if (m < nr) {
            const int r = r0 + m;
            const int f = sorted[r];
            int t = (f < 0) ? -1 : (A_SORTED ? r : (f / top_k));
            if (t < 0 || t >= arows) t = -1;
            tok[m] = t;
        } else {
            tok[m] = -1;
        }
    }

    const uint8_t* w_base = v20_moe_tab_at(wtab, e);
    const size_t   w_rb   = (size_t)wtab.ld * 2u;
    const uint8_t* brow   = w_base + (size_t)col * w_rb;
    const bool     bal16  = ((((uintptr_t)brow) & 15u) == 0u);
    const bool     aal16  = ((((uintptr_t)A) & 15u) == 0u) && ((a_ld & 7) == 0);

    if (nr == 1) {
        const int t0 = tok[0];
        if (t0 < 0) {
            if (kl == 0) Y[(size_t)r0 * y_ld + col] = 0u;
            return;
        }
        const uint8_t* a0 = (const uint8_t*)(A + (size_t)t0 * a_ld);
        const bool a0_16  = aal16 || ((((uintptr_t)a0) & 15u) == 0u);
        float acc = 0.0f;
        for (int k = kl * 8; k < K; k += 128) {
            const size_t boff = (size_t)k * 2u;
            const v20_u32x4 bv = v20_moe_load16(brow + boff, bal16, true);
            const v20_u32x4 av = v20_moe_load16(a0 + boff, a0_16, false);
            v20_bf16_fma_u32(av.x, bv.x, acc);
            v20_bf16_fma_u32(av.y, bv.y, acc);
            v20_bf16_fma_u32(av.z, bv.z, acc);
            v20_bf16_fma_u32(av.w, bv.w, acc);
        }
        const float v = v20_xor_sum<16>(acc);
        if (kl == 0) Y[(size_t)r0 * y_ld + col] = f32_to_bf16(v);
        return;
    }

    float acc[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
    for (int k = kl * 8; k < K; k += 128) {
        const size_t boff = (size_t)k * 2u;
        const v20_u32x4 bv = v20_moe_load16(brow + boff, bal16, true);
        const float b0 = bf16_to_f32((uint16_t)(bv.x & 0xffffu));
        const float b1 = bf16_to_f32((uint16_t)(bv.x >> 16));
        const float b2 = bf16_to_f32((uint16_t)(bv.y & 0xffffu));
        const float b3 = bf16_to_f32((uint16_t)(bv.y >> 16));
        const float b4 = bf16_to_f32((uint16_t)(bv.z & 0xffffu));
        const float b5 = bf16_to_f32((uint16_t)(bv.z >> 16));
        const float b6 = bf16_to_f32((uint16_t)(bv.w & 0xffffu));
        const float b7 = bf16_to_f32((uint16_t)(bv.w >> 16));
#pragma unroll
        for (int m = 0; m < 4; ++m) {
            if (m < nr && tok[m] >= 0) {
                const uint8_t* am = (const uint8_t*)(A + (size_t)tok[m] * a_ld);
                const v20_u32x4 av = v20_moe_load16(am + boff, aal16, false);
                float v = acc[m];
                v = __builtin_fmaf(bf16_to_f32((uint16_t)(av.x & 0xffffu)), b0, v);
                v = __builtin_fmaf(bf16_to_f32((uint16_t)(av.x >> 16)),     b1, v);
                v = __builtin_fmaf(bf16_to_f32((uint16_t)(av.y & 0xffffu)), b2, v);
                v = __builtin_fmaf(bf16_to_f32((uint16_t)(av.y >> 16)),     b3, v);
                v = __builtin_fmaf(bf16_to_f32((uint16_t)(av.z & 0xffffu)), b4, v);
                v = __builtin_fmaf(bf16_to_f32((uint16_t)(av.z >> 16)),     b5, v);
                v = __builtin_fmaf(bf16_to_f32((uint16_t)(av.w & 0xffffu)), b6, v);
                v = __builtin_fmaf(bf16_to_f32((uint16_t)(av.w >> 16)),     b7, v);
                acc[m] = v;
            }
        }
    }
#pragma unroll
    for (int m = 0; m < 4; ++m) {
        const float v = v20_xor_sum<16>(acc[m]);
        if (kl == 0 && m < nr)
            Y[(size_t)(r0 + m) * y_ld + col] = (tok[m] >= 0) ? f32_to_bf16(v) : 0u;
    }
}

/* Tier 2 — Run-aligned LDS-tiled wave64 BF16 GEMM for prefill (TM in {16, 32, 64}, TN=64, KC=32):
 *   Matches libv20/v20_gemm_bf16.hip: hoisted bf16->f32 unpack (once per B/A load, not per FMA),
 *   0-conflict ds_read_b64, V20_WAVES(4), B_NT=true for TM=16/32, 0 VGPR spills. */
template <int TM, bool A_SORTED, bool B_NT>
__device__ __forceinline__ void v20_moe_bf16_tiled_body(
    const uint16_t* __restrict__ A, V20MoeTab wtab,
    const int32_t* __restrict__ sorted, const int32_t* __restrict__ off,
    const uint32_t* __restrict__ map,
    uint16_t* __restrict__ Y,
    int T, int arows, int N, int K, int top_k, int a_ld, int y_ld) {
    static_assert(TM == 16 || TM == 32 || TM == 64, "TM must be 16, 32, or 64");
    constexpr int MI = TM / 16;

    const uint32_t tile_id = (uint32_t)blockIdx.z * (uint32_t)gridDim.y + (uint32_t)blockIdx.y;
    if (tile_id >= map[0]) return;

    __shared__ __align__(16) uint32_t sA[TM][kMoeTilePad];
    __shared__ __align__(16) uint32_t sB[kMoeTileBN][kMoeTilePad];
    __shared__ int32_t s_tok[TM];

    const int tid    = (int)threadIdx.x;
    const int tr     = tid >> 4;
    const int tc     = tid & 15;
    const int st_row = tid >> 2;
    const int st_stp = tid & 3;
    const int n0     = (int)blockIdx.x * kMoeTileBN;
    if (n0 >= N) return;

    const uint32_t tag = map[1u + 2u * tile_id + 0u];
    const int      r0  = (int)map[1u + 2u * tile_id + 1u];

    if (tag == kMapTail) {
        const int r1 = (r0 + TM < T) ? (r0 + TM) : T;
#pragma unroll
        for (int i = 0; i < MI; ++i) {
            const int m = r0 + tr + i * 16;
            if (m < r1) {
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const int col = n0 + tc + j * 16;
                    if (col < N) Y[(size_t)m * y_ld + col] = 0u;
                }
            }
        }
        return;
    }

    const int ee   = (int)tag;
    const int eend = off[ee + 1];
    const int r1   = (r0 + TM < eend) ? (r0 + TM) : eend;
    const int mr   = r1 - r0;
    if (mr <= 0) return;

    if (tid < TM) {
        int tok = -1;
        if (tid < mr) {
            const int idx = r0 + tid;
            const int f   = sorted[idx];
            tok = (f < 0) ? -1 : (A_SORTED ? idx : (f / top_k));
            if (tok < 0 || tok >= arows) tok = -1;
        }
        s_tok[tid] = tok;
    }
    __syncthreads();

    const uint8_t* w_base = v20_moe_tab_at(wtab, ee);
    const size_t   w_rb   = (size_t)wtab.ld * 2u;
    const int      bn     = n0 + st_row;
    const uint8_t* st_brow = (bn < N) ? (w_base + (size_t)bn * w_rb) : nullptr;
    const bool st_bal16 = st_brow && ((((uintptr_t)st_brow) & 15u) == 0u);

    const int tok_st = (st_row < TM) ? s_tok[st_row] : -1;
    const uint8_t* st_arow = (tok_st >= 0) ? (const uint8_t*)(A + (size_t)tok_st * a_ld) : nullptr;
    const bool st_aal16 = st_arow && ((((uintptr_t)st_arow) & 15u) == 0u);

    float acc[MI][4];
#pragma unroll
    for (int i = 0; i < MI; ++i) {
#pragma unroll
        for (int j = 0; j < 4; ++j) acc[i][j] = 0.0f;
    }

    for (uint32_t k0 = 0u; k0 < (uint32_t)K; k0 += 32u) {
        const uint32_t k_off = k0 + (uint32_t)st_stp * 8u;
        const bool     k_ok  = (k_off < (uint32_t)K);

        if (st_row < TM) {
            v20_u32x4 av{ 0u, 0u, 0u, 0u };
            if (st_arow && k_ok) av = v20_moe_load16(st_arow + (size_t)k_off * 2u, st_aal16, false);
            *(v20_u32x2*)(&sA[st_row][st_stp * 4 + 0]) = v20_u32x2{ av.x, av.y };
            *(v20_u32x2*)(&sA[st_row][st_stp * 4 + 2]) = v20_u32x2{ av.z, av.w };
        }

        v20_u32x4 bv{ 0u, 0u, 0u, 0u };
        if (st_brow && k_ok) bv = v20_moe_load16(st_brow + (size_t)k_off * 2u, st_bal16, B_NT);
        *(v20_u32x2*)(&sB[st_row][st_stp * 4 + 0]) = v20_u32x2{ bv.x, bv.y };
        *(v20_u32x2*)(&sB[st_row][st_stp * 4 + 2]) = v20_u32x2{ bv.z, bv.w };

        __syncthreads();

#pragma unroll 4
        for (int kc = 0; kc < 8; ++kc) {
            v20_u32x2 ap[MI], bp[4];
#pragma unroll
            for (int i = 0; i < MI; ++i) ap[i] = *(const v20_u32x2*)(&sA[tr + i * 16][kc * 2]);
#pragma unroll
            for (int j = 0; j < 4; ++j)  bp[j] = *(const v20_u32x2*)(&sB[tc + j * 16][kc * 2]);

            float bt[4];
#pragma unroll
            for (int j = 0; j < 4; ++j) bt[j] = bf16_to_f32((uint16_t)(bp[j].x & 0xffffu));
#pragma unroll
            for (int i = 0; i < MI; ++i) {
                const float a = bf16_to_f32((uint16_t)(ap[i].x & 0xffffu));
#pragma unroll
                for (int j = 0; j < 4; ++j) acc[i][j] = __builtin_fmaf(a, bt[j], acc[i][j]);
            }
#pragma unroll
            for (int j = 0; j < 4; ++j) bt[j] = bf16_to_f32((uint16_t)(bp[j].x >> 16));
#pragma unroll
            for (int i = 0; i < MI; ++i) {
                const float a = bf16_to_f32((uint16_t)(ap[i].x >> 16));
#pragma unroll
                for (int j = 0; j < 4; ++j) acc[i][j] = __builtin_fmaf(a, bt[j], acc[i][j]);
            }
#pragma unroll
            for (int j = 0; j < 4; ++j) bt[j] = bf16_to_f32((uint16_t)(bp[j].y & 0xffffu));
#pragma unroll
            for (int i = 0; i < MI; ++i) {
                const float a = bf16_to_f32((uint16_t)(ap[i].y & 0xffffu));
#pragma unroll
                for (int j = 0; j < 4; ++j) acc[i][j] = __builtin_fmaf(a, bt[j], acc[i][j]);
            }
#pragma unroll
            for (int j = 0; j < 4; ++j) bt[j] = bf16_to_f32((uint16_t)(bp[j].y >> 16));
#pragma unroll
            for (int i = 0; i < MI; ++i) {
                const float a = bf16_to_f32((uint16_t)(ap[i].y >> 16));
#pragma unroll
                for (int j = 0; j < 4; ++j) acc[i][j] = __builtin_fmaf(a, bt[j], acc[i][j]);
            }
        }
        __syncthreads();
    }

#pragma unroll
    for (int i = 0; i < MI; ++i) {
        const int m = r0 + tr + i * 16;
        if (m >= r1) continue;
        const int ti = s_tok[tr + i * 16];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int col = n0 + tc + j * 16;
            if (col < N) Y[(size_t)m * y_ld + col] = (ti >= 0) ? f32_to_bf16(acc[i][j]) : 0u;
        }
    }
}

template <bool A_SORTED>
__global__ __launch_bounds__(256) V20_WAVES(4) void v20_moe_bf16_tiled16_kernel(
    const uint16_t* __restrict__ A, V20MoeTab wtab,
    const int32_t* __restrict__ sorted, const int32_t* __restrict__ off,
    const uint32_t* __restrict__ map,
    uint16_t* __restrict__ Y,
    int T, int arows, int N, int K, int top_k, int a_ld, int y_ld) {
    v20_moe_bf16_tiled_body<16, A_SORTED, true>(A, wtab, sorted, off, map, Y, T, arows, N, K, top_k, a_ld, y_ld);
}

template <bool A_SORTED>
__global__ __launch_bounds__(256) V20_WAVES(4) void v20_moe_bf16_tiled32_kernel(
    const uint16_t* __restrict__ A, V20MoeTab wtab,
    const int32_t* __restrict__ sorted, const int32_t* __restrict__ off,
    const uint32_t* __restrict__ map,
    uint16_t* __restrict__ Y,
    int T, int arows, int N, int K, int top_k, int a_ld, int y_ld) {
    v20_moe_bf16_tiled_body<32, A_SORTED, true>(A, wtab, sorted, off, map, Y, T, arows, N, K, top_k, a_ld, y_ld);
}

template <bool A_SORTED>
__global__ __launch_bounds__(256) V20_WAVES(2) void v20_moe_bf16_tiled64_kernel(
    const uint16_t* __restrict__ A, V20MoeTab wtab,
    const int32_t* __restrict__ sorted, const int32_t* __restrict__ off,
    const uint32_t* __restrict__ map,
    uint16_t* __restrict__ Y,
    int T, int arows, int N, int K, int top_k, int a_ld, int y_ld) {
    v20_moe_bf16_tiled_body<64, A_SORTED, false>(A, wtab, sorted, off, map, Y, T, arows, N, K, top_k, a_ld, y_ld);
}

}  /* namespace */

/* ================================================================== exported C entry points */

extern "C" int64_t v20_rad_moe_scatter_scratch(const RadArgs* a) {
    long long T = 0, n_expert = 0;
    const int rc = v20_scatter_dims(a, &T, &n_expert);
    if (rc != RAD_OK) return rc;
    if (T <= (long long)kScatterSmall) return 0;
    const long long n_tile = (T + (long long)kScatterTile - 1) / (long long)kScatterTile;
    return (int64_t)n_tile * (int64_t)n_expert * (int64_t)sizeof(int32_t);
}

extern "C" int v20_rad_moe_scatter(const RadArgs* a, RadStream stream) {
    return v20_moe_scatter_body(a, stream, nullptr);
}

extern "C" int v20_rad_moe_scatter_inv(const RadArgs* a, RadStream stream) {
    const RadTensor* inv = v20_opt(a, 4);
    if (!inv) return V20_NO(RAD_E_INVAL);
    return v20_moe_scatter_body(a, stream, inv);
}

extern "C" int v20_rad_router_gemm_topk_scatter(const RadArgs* a, RadStream stream) {
    if (!a || !a->t || a->n_t < 9) return V20_NO(RAD_E_INVAL);
    const RadTensor* A      = v20_opt(a, 0);
    const RadTensor* B      = v20_opt(a, 1);
    const RadTensor* gate_b = (a->n_t > 2) ? v20_opt(a, 2) : nullptr;
    const RadTensor* logits = v20_opt(a, 3);
    const RadTensor* ids    = v20_opt(a, 4);
    const RadTensor* ew     = v20_opt(a, 5);
    const RadTensor* sorted = v20_opt(a, 6);
    const RadTensor* off    = v20_opt(a, 7);
    const RadTensor* cnt    = v20_opt(a, 8);
    const RadTensor* gate   = (a->n_t > 9) ? v20_opt(a, 9) : nullptr;

    if (!A || !B || !logits || !ids || !ew || !sorted || !off || !cnt)
        return V20_NO(RAD_E_INVAL);
    if (!A->data || !B->data || !logits->data || !ids->data || !ew->data ||
        !sorted->data || !off->data || !cnt->data)
        return V20_NO(RAD_E_INVAL);
    const bool has_gate_b = gate_b && gate_b->data;
    const bool has_gate   = gate && gate->data;
    if (has_gate_b != has_gate) return V20_NO(RAD_E_INVAL);

    if (!v20_is_bf16(A) || !v20_is_bf16(B) || !v20_is_bf16(logits) ||
        !v20_is_i32(ids) || (!v20_is_bf16(ew) && !v20_is_f32(ew)) ||
        !v20_is_i32(sorted) || !v20_is_i32(off) || !v20_is_i32(cnt))
        return V20_NO(RAD_E_DTYPE);
    if (has_gate && (!v20_is_bf16(gate_b) || !v20_is_bf16(gate)))
        return V20_NO(RAD_E_DTYPE);

    const char* dt = v20_gets(a, "dtype");
    if (dt && std::strcmp(dt, "bf16") != 0) return V20_NO(RAD_E_DTYPE);

    const long long K        = v20_geti_or(a, "K", B->rank >= 2 ? B->shape[B->rank - 1] : 0);
    const long long n_expert = v20_geti_or(a, "n_expert", 0);
    const long long n_local  = v20_geti_or(a, "n_local", n_expert);
    const long long top_k    = v20_geti_or(a, "top_k", 1);
    const int       norm     = (int)v20_geti_or(a, "norm", 0);
    const long long base     = v20_geti_or(a, "expert_base", 0);
    if (K < 1 || K > (long long)(INT32_MAX - 512) ||
        n_expert < 1 || n_expert > (long long)kMaxExpert ||
        n_local < 1 || n_local > n_expert ||
        top_k < 1 || top_k > n_expert || top_k > (long long)kRouterMaxTopK ||
        base < 0 || base > (long long)INT32_MAX)
        return V20_NO(RAD_E_SHAPE);

    V20Protect prot{};
    const int prc = v20_protect_of(a, n_local, &prot);
    if (prc != RAD_OK) return prc;

    long long M = 0, arows = 0, brows = 0, irows = 0, wrows = 0;
    const long long lg_ld  = v20_rows_pitch(logits, n_expert, &M);
    const long long a_ld   = v20_rows_pitch(A, K, &arows);
    const long long b_ld   = v20_rows_pitch(B, K, &brows);
    const long long ids_ld = v20_rows_pitch(ids, top_k, &irows);
    const long long ew_ld  = v20_rows_pitch(ew, top_k, &wrows);
    if (lg_ld < n_expert || lg_ld > (long long)INT32_MAX ||
        a_ld < K || a_ld > (long long)INT32_MAX ||
        b_ld < K || b_ld > (long long)INT32_MAX ||
        ids_ld < top_k || ids_ld > (long long)INT32_MAX ||
        ew_ld < top_k || ew_ld > (long long)INT32_MAX)
        return V20_NO(RAD_E_STRIDE);
    if (!v20_contig(sorted) || !v20_contig(off) || !v20_contig(cnt))
        return V20_NO(RAD_E_STRIDE);
    if (M < 1 || M > 64 || M * top_k > (long long)kScatterSmall ||
        arows < M || brows < n_expert || irows < M || wrows < M ||
        v20_numel(sorted) < M * top_k || v20_numel(off) < n_local + 1 || v20_numel(cnt) < n_local)
        return V20_NO(RAD_E_SHAPE);

    long long g_ld = 1;
    if (has_gate) {
        long long gb_rows = 0, g_rows = 0;
        const long long gb_ld = v20_rows_pitch(gate_b, K, &gb_rows);
        g_ld = v20_rows_pitch(gate, 1, &g_rows);
        if (gb_ld < K || gb_ld > (long long)INT32_MAX || g_ld < 1 || g_ld > (long long)INT32_MAX)
            return V20_NO(RAD_E_STRIDE);
        if (gb_rows < 1 || g_rows < M) return V20_NO(RAD_E_SHAPE);
    }

    const hipStream_t st = (hipStream_t)stream;
    const int total_cols = (int)n_expert + (has_gate ? 1 : 0);
    const uint16_t* Ap   = (const uint16_t*)v20_p(A);
    const uint16_t* Bp   = (const uint16_t*)v20_p(B);
    const uint16_t* GBp  = has_gate ? (const uint16_t*)v20_p(gate_b) : nullptr;
    uint16_t*       LGp  = (uint16_t*)v20_wp(logits);
    uint16_t*       Gp   = has_gate ? (uint16_t*)v20_wp(gate) : nullptr;

    const bool fast_vec = v20_aligned(Ap, 4) && v20_aligned(Bp, 4) &&
                          ((a_ld & 1) == 0) && ((b_ld & 1) == 0) &&
                          (!GBp || v20_aligned(GBp, 4));
    if (fast_vec) {
        const unsigned gx = (unsigned)((total_cols + 3) / 4);
        if (M == 1) {
            v20_router_gemm_bf16_mt_kernel<1><<<dim3(gx, 1u), 256u, 0, st>>>(
                Ap, Bp, GBp, LGp, Gp, (int)M, (int)K, (int)n_expert,
                (int)a_ld, (int)b_ld, (int)lg_ld, (int)g_ld);
        } else if (M <= 4) {
            v20_router_gemm_bf16_mt_kernel<4><<<dim3(gx, 1u), 256u, 0, st>>>(
                Ap, Bp, GBp, LGp, Gp, (int)M, (int)K, (int)n_expert,
                (int)a_ld, (int)b_ld, (int)lg_ld, (int)g_ld);
        } else {
            const unsigned gy = (unsigned)((M + 7) / 8);
            v20_router_gemm_bf16_mt_kernel<8><<<dim3(gx, gy), 256u, 0, st>>>(
                Ap, Bp, GBp, LGp, Gp, (int)M, (int)K, (int)n_expert,
                (int)a_ld, (int)b_ld, (int)lg_ld, (int)g_ld);
        }
    } else {
        const dim3 g1((unsigned)((total_cols + 3) / 4), (unsigned)M);
        v20_router_gemm_bf16_scalar_kernel<<<g1, 256u, 0, st>>>(
            Ap, Bp, GBp, LGp, Gp, (int)M, (int)K, (int)n_expert,
            (int)a_ld, (int)b_ld, (int)lg_ld, (int)g_ld);
    }
    if (hipGetLastError() != hipSuccess) return V20_NO(RAD_E_DEVICE);

    if (v20_is_f32(ew)) {
        v20_router_topk_scatter_kernel<true><<<1u, kScatWaves * kWave, 0, st>>>(
            LGp, (int32_t*)v20_wp(ids), v20_wp(ew),
            (int32_t*)v20_wp(sorted), (int32_t*)v20_wp(off), (int32_t*)v20_wp(cnt),
            (uint32_t)M, (uint32_t)n_expert, (uint32_t)n_local, (uint32_t)top_k,
            norm, (int32_t)base, prot, (uint32_t)lg_ld, (uint32_t)ids_ld, (uint32_t)ew_ld);
    } else {
        v20_router_topk_scatter_kernel<false><<<1u, kScatWaves * kWave, 0, st>>>(
            LGp, (int32_t*)v20_wp(ids), v20_wp(ew),
            (int32_t*)v20_wp(sorted), (int32_t*)v20_wp(off), (int32_t*)v20_wp(cnt),
            (uint32_t)M, (uint32_t)n_expert, (uint32_t)n_local, (uint32_t)top_k,
            norm, (int32_t)base, prot, (uint32_t)lg_ld, (uint32_t)ids_ld, (uint32_t)ew_ld);
    }
    return hipGetLastError() == hipSuccess ? RAD_OK : V20_NO(RAD_E_DEVICE);
}

extern "C" int64_t v20_rad_moe_gather_scratch(const RadArgs* a) {
    if (!a) return V20_NO(RAD_E_INVAL);
    const long long top_k = v20_geti_or(a, "top_k", 1);
    const long long n     = v20_geti_or(a, "n", 0);
    if (top_k <= 0) return V20_NO(RAD_E_SHAPE);
    long long M = 0;
    const RadTensor* Y = v20_opt(a, 5);
    if (Y && Y->data && n > 0) {
        if (v20_rows_pitch(Y, n, &M) < n) return V20_NO(RAD_E_SHAPE);
    } else {
        M = v20_geti_or(a, "M", 0);
    }
    if (M <= 0 || M > (long long)INT32_MAX / top_k) return V20_NO(RAD_E_SHAPE);
    const long long T = M * top_k;
    if (T <= (long long)kGatherSelfT && top_k <= (long long)kGatherSlots) return 0;
    return (int64_t)T * (int64_t)sizeof(int32_t);
}

extern "C" int v20_rad_moe_gather(const RadArgs* a, RadStream stream) {
    return v20_moe_gather_body(a, stream, false);
}

extern "C" int v20_rad_moe_gather_inv(const RadArgs* a, RadStream stream) {
    return v20_moe_gather_body(a, stream, true);
}

extern "C" int64_t v20_rad_moe_gemm_i8a8_scratch(const RadArgs* a) {
    return v20_moe_map_scratch_common(a, 8);
}

extern "C" int64_t v20_rad_moe_gemm_bf16_scratch(const RadArgs* a) {
    return v20_moe_map_scratch_common(a, 4);
}

extern "C" int v20_rad_moe_gemm_i8a8(const RadArgs* a, RadStream stream) {
    if (!a || a->n_t < 9) return V20_NO(RAD_E_INVAL);
    const RadTensor* A   = v20_opt(a, 0);
    const RadTensor* AS  = v20_opt(a, 1);
    const RadTensor* W0  = v20_opt(a, 2);
    const RadTensor* WS0 = v20_opt(a, 3);
    const RadTensor* ST  = v20_opt(a, 4);
    const RadTensor* OF  = v20_opt(a, 5);
    const RadTensor* W1  = v20_opt(a, 6);
    const RadTensor* WS1 = v20_opt(a, 7);
    const RadTensor* Y   = v20_opt(a, 8);
    if (!A || !AS || !W0 || !WS0 || !ST || !OF || !Y) return V20_NO(RAD_E_INVAL);
    if (!A->data || !AS->data || !W0->data || !WS0->data || !ST->data || !OF->data || !Y->data)
        return V20_NO(RAD_E_INVAL);

    if (!v20_is_i8(A) || !v20_is_f32(AS) || !v20_is_i8(W0) ||
        !v20_is_i32(ST) || !v20_is_i32(OF) || !v20_is_bf16(Y))
        return V20_NO(RAD_E_DTYPE);
    if (!v20_contig(ST) || !v20_contig(OF)) return V20_NO(RAD_E_STRIDE);

    const char* dt = v20_gets(a, "dtype");
    if (dt && std::strcmp(dt, "i8a8") != 0 && std::strcmp(dt, "i8a8h") != 0)
        return V20_NO(RAD_E_DTYPE);
    const char* ord = v20_gets(a, "a_order");
    const bool a_sorted = ord && std::strcmp(ord, "sorted") == 0;
    if (ord && !a_sorted && std::strcmp(ord, "token") != 0) return V20_NO(RAD_E_UNSUPPORTED);

    const long long grp  = v20_geti_or(a, "group", kMoeI8Group);
    const long long agrp = v20_geti_or(a, "a_group", grp);
    if (grp != kMoeI8Group || (agrp != 128 && agrp != 256)) return V20_NO(RAD_E_SHAPE);

    const long long N_even = v20_geti_or(a, "N", W0->rank >= 3 ? W0->shape[1] : 0);
    const long long K_even = v20_geti_or(a, "K", W0->rank >= 3 ? W0->shape[2] : 0);
    const long long N_odd  = v20_geti_or(a, "N_odd", N_even);
    const long long K_odd  = v20_geti_or(a, "K_odd", K_even);
    const long long parts  = v20_geti_or(a, "parts", 1);
    const long long ne     = v20_geti_or(a, "n_expert", 0);
    const long long top_k  = v20_geti_or(a, "top_k", 0);

    if (N_even < 1 || N_odd < 1 || K_even < kMoeI8Group || K_odd < kMoeI8Group ||
        (K_even % kMoeI8Group) != 0 || (K_odd % kMoeI8Group) != 0 ||
        parts < 1 || (N_even % parts) != 0 || (N_odd % parts) != 0 ||
        ne < 1 || ne > 65536 || top_k < 1 || top_k > (long long)INT32_MAX)
        return V20_NO(RAD_E_SHAPE);

    const long long N_out = (N_even > N_odd) ? N_even : N_odd;
    const long long K_max = (K_even > K_odd) ? K_even : K_odd;
    if (N_out > (long long)INT32_MAX || K_max > (long long)(INT32_MAX - 512) || (K_max % agrp) != 0)
        return V20_NO(RAD_E_SHAPE);

    long long T = 0, arows = 0, sarows = 0;
    const long long y_ld  = v20_rows_pitch(Y, N_out, &T);
    const long long a_ld  = v20_rows_pitch(A, K_max, &arows);
    const long long sa_ld = v20_rows_pitch(AS, K_max / agrp, &sarows);
    if (y_ld < N_out || y_ld > (long long)INT32_MAX ||
        a_ld < K_max || a_ld > (long long)INT32_MAX || (a_ld % 4) != 0 ||
        sa_ld < K_max / agrp || sa_ld > (long long)INT32_MAX)
        return V20_NO(RAD_E_STRIDE);
    if (T < 1 || T > (long long)INT32_MAX || T < top_k || (T % top_k) != 0 ||
        arows < 1 || arows > (long long)INT32_MAX || sarows < arows)
        return V20_NO(RAD_E_SHAPE);
    const long long req_ar = a_sorted ? T : (T / top_k);
    if (arows < req_ar || v20_numel(ST) < T || v20_numel(OF) < ne + 1)
        return V20_NO(RAD_E_SHAPE);
    if (!v20_aligned(v20_p(A), 4)) return V20_NO(RAD_E_ALIGN);

    auto scale_dt = [](const RadTensor* s, int* sdt, int* eb) -> bool {
        if (v20_is_bf16(s)) { *sdt = 0; *eb = 2; return true; }
        if (v20_is_f16(s))  { *sdt = 1; *eb = 2; return true; }
        if (v20_is_f32(s))  { *sdt = 2; *eb = 4; return true; }
        return false;
    };

    const long long n_even = (ne + 1) / 2;
    const long long n_odd  = ne / 2;
    V20MoeQTabs tabs{};
    int eb0 = 2;
    if (!scale_dt(WS0, &tabs.sdt[0], &eb0)) return V20_NO(RAD_E_DTYPE);
    int rc = v20_moe_tab_of(W0, 1, n_even, N_even, K_even, 4, &tabs.w[0]);
    if (rc != RAD_OK) return rc;
    rc = v20_moe_tab_of(WS0, eb0, n_even, N_even, K_even / kMoeI8Group, 1, &tabs.s[0]);
    if (rc != RAD_OK) return rc;

    if (n_odd > 0) {
        if (!W1 || !WS1 || !W1->data || !WS1->data) return V20_NO(RAD_E_INVAL);
        if (!v20_is_i8(W1)) return V20_NO(RAD_E_DTYPE);
        int eb1 = 2;
        if (!scale_dt(WS1, &tabs.sdt[1], &eb1)) return V20_NO(RAD_E_DTYPE);
        rc = v20_moe_tab_of(W1, 1, n_odd, N_odd, K_odd, 4, &tabs.w[1]);
        if (rc != RAD_OK) return rc;
        rc = v20_moe_tab_of(WS1, eb1, n_odd, N_odd, K_odd / kMoeI8Group, 1, &tabs.s[1]);
        if (rc != RAD_OK) return rc;
    } else {
        tabs.w[1]   = tabs.w[0];
        tabs.s[1]   = tabs.s[0];
        tabs.sdt[1] = tabs.sdt[0];
    }

    /* Tier selection:
     *   T <= 16       -> 1-kernel direct decode (zero blockmap launch, zero scratch!)
     *   avg <= 6      -> FM=4  NT streaming (zero LDS, loads W once per 1..4 rows of each expert)
     *   6 < avg <= 18 -> FM=16 LDS-tiled sdot4 (TM=16 x TN=64, V20_WAVES(4), B_NT=true)
     *   18 < avg < 48 -> FM=32 LDS-tiled sdot4 (TM=32 x TN=64, V20_WAVES(4), B_NT=true)
     *   avg >= 48     -> FM=64 LDS-tiled sdot4 (TM=64 x TN=64, V20_WAVES(2), B_NT=false) */
    const hipStream_t st  = (hipStream_t)stream;
    const int8_t*     Ap  = (const int8_t*)v20_p(A);
    const float*      ASp = (const float*)v20_p(AS);
    const int32_t*    STp = (const int32_t*)v20_p(ST);
    const int32_t*    OFp = (const int32_t*)v20_p(OF);
    uint16_t*         Yp  = (uint16_t*)v20_wp(Y);
    const bool k_short    = (K_max <= 1024);
    const bool k_wide_p2  = (!k_short && (K_max % 1024) == 0);

    if (T <= kMoeDirectMaxT) {
#define V20_MOE_I8_DIRECT(SORTED_B, AGRP_V)                                                      \
        do {                                                                                     \
            if (k_short) {                                                                       \
                const dim3 grid((unsigned)((N_out + 31) / 32), (unsigned)T);                     \
                v20_moe_i8a8_direct_kernel<8, SORTED_B, AGRP_V><<<grid, 256u, 0, st>>>(          \
                    Ap, ASp, tabs, STp, OFp, Yp,                                                 \
                    (int)T, (int)arows, (int)ne, (int)N_out, (int)N_even, (int)K_even,           \
                    (int)N_odd, (int)K_odd, (int)parts, (int)top_k,                              \
                    (int)a_ld, (int)sa_ld, (int)y_ld);                                           \
            } else if (k_wide_p2) {                                                              \
                const dim3 grid((unsigned)((N_out + 3) / 4), (unsigned)T);                       \
                v20_moe_i8a8_direct_kernel<64, SORTED_B, AGRP_V><<<grid, 256u, 0, st>>>(         \
                    Ap, ASp, tabs, STp, OFp, Yp,                                                 \
                    (int)T, (int)arows, (int)ne, (int)N_out, (int)N_even, (int)K_even,           \
                    (int)N_odd, (int)K_odd, (int)parts, (int)top_k,                              \
                    (int)a_ld, (int)sa_ld, (int)y_ld);                                           \
            } else {                                                                             \
                const dim3 grid((unsigned)((N_out + 15) / 16), (unsigned)T);                     \
                v20_moe_i8a8_direct_kernel<16, SORTED_B, AGRP_V><<<grid, 256u, 0, st>>>(         \
                    Ap, ASp, tabs, STp, OFp, Yp,                                                 \
                    (int)T, (int)arows, (int)ne, (int)N_out, (int)N_even, (int)K_even,           \
                    (int)N_odd, (int)K_odd, (int)parts, (int)top_k,                              \
                    (int)a_ld, (int)sa_ld, (int)y_ld);                                           \
            }                                                                                    \
        } while (0)
        if (a_sorted) {
            if (agrp == 256) V20_MOE_I8_DIRECT(true, 256);
            else             V20_MOE_I8_DIRECT(true, 128);
        } else {
            if (agrp == 256) V20_MOE_I8_DIRECT(false, 256);
            else             V20_MOE_I8_DIRECT(false, 128);
        }
#undef V20_MOE_I8_DIRECT
        return hipGetLastError() == hipSuccess ? RAD_OK : V20_NO(RAD_E_DEVICE);
    }

    const bool use_stream = (T <= ne * 6);
    const int  FM         = use_stream ? 4 : ((T <= ne * 18) ? 16 : ((T < ne * 48) ? 32 : 64));
    const int64_t cap     = v20_moe_map_cap(T, ne, (int64_t)FM);
    const int64_t need    = v20_moe_map_bytes(cap);
    if (!a->scratch || a->scratch_bytes < need) return V20_NO(RAD_E_SCRATCH);
    if (!v20_aligned(a->scratch, 4)) return V20_NO(RAD_E_ALIGN);

    const int cols_per_blk = use_stream ? (k_short ? 32 : (k_wide_p2 ? 8 : 16)) : kMoeTileBN;
    const long long n_blks = (N_out + cols_per_blk - 1) / cols_per_blk;

    uint32_t* mp = (uint32_t*)a->scratch;
    v20_moe_blockmap_kernel<<<1u, 256u, 0, st>>>(
        OFp, (uint32_t)ne, (uint32_t)T, (uint32_t)FM, (uint32_t)cap, mp);
    if (hipGetLastError() != hipSuccess) return V20_NO(RAD_E_DEVICE);

    /* Keep n_blks on grid.x for L2/HBM expert locality; split cap across (grid.y, grid.z) <= 65535. */
    const unsigned gy = (unsigned)((cap <= 65535) ? cap : 65535);
    const unsigned gz = (unsigned)((cap + 65534) / 65535);
    const dim3 grid((unsigned)n_blks, gy, gz);

#define V20_MOE_I8_LAUNCH(SORTED_B, AGRP_V)                                                      \
    do {                                                                                         \
        if (use_stream) {                                                                        \
            if (k_short) {                                                                       \
                v20_moe_i8a8_stream_kshort_kernel<SORTED_B, AGRP_V><<<grid, 256u, 0, st>>>(      \
                    Ap, ASp, tabs, STp, OFp, mp, Yp,                                             \
                    (int)T, (int)arows, (int)N_out, (int)N_even, (int)K_even,                    \
                    (int)N_odd, (int)K_odd, (int)parts, (int)top_k,                              \
                    (int)a_ld, (int)sa_ld, (int)y_ld);                                           \
            } else if (k_wide_p2) {                                                              \
                v20_moe_i8a8_stream_kwide_kernel<4, SORTED_B, AGRP_V><<<grid, 256u, 0, st>>>(    \
                    Ap, ASp, tabs, STp, OFp, mp, Yp,                                             \
                    (int)T, (int)arows, (int)N_out, (int)N_even, (int)K_even,                    \
                    (int)N_odd, (int)K_odd, (int)parts, (int)top_k,                              \
                    (int)a_ld, (int)sa_ld, (int)y_ld);                                           \
            } else {                                                                             \
                v20_moe_i8a8_stream_kwide_kernel<2, SORTED_B, AGRP_V><<<grid, 256u, 0, st>>>(    \
                    Ap, ASp, tabs, STp, OFp, mp, Yp,                                             \
                    (int)T, (int)arows, (int)N_out, (int)N_even, (int)K_even,                    \
                    (int)N_odd, (int)K_odd, (int)parts, (int)top_k,                              \
                    (int)a_ld, (int)sa_ld, (int)y_ld);                                           \
            }                                                                                    \
        } else if (FM == 16) {                                                                   \
            v20_moe_i8a8_tiled16_kernel<SORTED_B, AGRP_V><<<grid, 256u, 0, st>>>(                \
                Ap, ASp, tabs, STp, OFp, mp, Yp,                                                 \
                (int)T, (int)arows, (int)N_out, (int)N_even, (int)K_even,                        \
                (int)N_odd, (int)K_odd, (int)parts, (int)top_k,                                  \
                (int)a_ld, (int)sa_ld, (int)y_ld);                                               \
        } else if (FM == 32) {                                                                   \
            v20_moe_i8a8_tiled32_kernel<SORTED_B, AGRP_V><<<grid, 256u, 0, st>>>(                \
                Ap, ASp, tabs, STp, OFp, mp, Yp,                                                 \
                (int)T, (int)arows, (int)N_out, (int)N_even, (int)K_even,                        \
                (int)N_odd, (int)K_odd, (int)parts, (int)top_k,                                  \
                (int)a_ld, (int)sa_ld, (int)y_ld);                                               \
        } else {                                                                                 \
            v20_moe_i8a8_tiled64_kernel<SORTED_B, AGRP_V><<<grid, 256u, 0, st>>>(                \
                Ap, ASp, tabs, STp, OFp, mp, Yp,                                                 \
                (int)T, (int)arows, (int)N_out, (int)N_even, (int)K_even,                        \
                (int)N_odd, (int)K_odd, (int)parts, (int)top_k,                                  \
                (int)a_ld, (int)sa_ld, (int)y_ld);                                               \
        }                                                                                        \
    } while (0)

    if (a_sorted) {
        if (agrp == 256) V20_MOE_I8_LAUNCH(true, 256);
        else             V20_MOE_I8_LAUNCH(true, 128);
    } else {
        if (agrp == 256) V20_MOE_I8_LAUNCH(false, 256);
        else             V20_MOE_I8_LAUNCH(false, 128);
    }
#undef V20_MOE_I8_LAUNCH

    return hipGetLastError() == hipSuccess ? RAD_OK : V20_NO(RAD_E_DEVICE);
}

extern "C" int v20_rad_moe_gemm_bf16(const RadArgs* a, RadStream stream) {
    if (!a || a->n_t < 5) return V20_NO(RAD_E_INVAL);
    const RadTensor* A  = v20_opt(a, 0);
    const RadTensor* W  = v20_opt(a, 1);
    const RadTensor* ST = v20_opt(a, 2);
    const RadTensor* OF = v20_opt(a, 3);
    const RadTensor* Y  = v20_opt(a, 4);
    if (!A || !W || !ST || !OF || !Y) return V20_NO(RAD_E_INVAL);
    if (!A->data || !W->data || !ST->data || !OF->data || !Y->data) return V20_NO(RAD_E_INVAL);

    if (!v20_is_bf16(A) || !v20_is_bf16(W) || !v20_is_i32(ST) || !v20_is_i32(OF) || !v20_is_bf16(Y))
        return V20_NO(RAD_E_DTYPE);
    if (!v20_contig(ST) || !v20_contig(OF)) return V20_NO(RAD_E_STRIDE);

    const char* dt = v20_gets(a, "dtype");
    if (dt && std::strcmp(dt, "bf16") != 0) return V20_NO(RAD_E_DTYPE);
    const char* ord = v20_gets(a, "a_order");
    const bool a_sorted = ord && std::strcmp(ord, "sorted") == 0;
    if (ord && !a_sorted && std::strcmp(ord, "token") != 0) return V20_NO(RAD_E_UNSUPPORTED);

    const long long N     = v20_geti_or(a, "N", W->rank >= 3 ? W->shape[1] : 0);
    const long long K     = v20_geti_or(a, "K", W->rank >= 3 ? W->shape[2] : 0);
    const long long ne    = v20_geti_or(a, "n_expert", 0);
    const long long top_k = v20_geti_or(a, "top_k", 0);
    if (N < 1 || K < 8 || (K % 8) != 0 || N > (long long)INT32_MAX ||
        K > (long long)(INT32_MAX - 512) ||
        ne < 1 || ne > 65536 || top_k < 1 || top_k > (long long)INT32_MAX)
        return V20_NO(RAD_E_SHAPE);

    long long T = 0, arows = 0;
    const long long y_ld = v20_rows_pitch(Y, N, &T);
    const long long a_ld = v20_rows_pitch(A, K, &arows);
    if (y_ld < N || y_ld > (long long)INT32_MAX ||
        a_ld < K || a_ld > (long long)INT32_MAX || (a_ld % 2) != 0)
        return V20_NO(RAD_E_STRIDE);
    if (T < 1 || T > (long long)INT32_MAX || T < top_k || (T % top_k) != 0 ||
        arows < 1 || arows > (long long)INT32_MAX)
        return V20_NO(RAD_E_SHAPE);
    const long long req_ar = a_sorted ? T : (T / top_k);
    if (arows < req_ar || v20_numel(ST) < T || v20_numel(OF) < ne + 1)
        return V20_NO(RAD_E_SHAPE);
    if (!v20_aligned(v20_p(A), 4)) return V20_NO(RAD_E_ALIGN);

    V20MoeTab wtab{};
    const int rc = v20_moe_tab_of(W, 2, ne, N, K, 2, &wtab);
    if (rc != RAD_OK) return rc;

    const hipStream_t st  = (hipStream_t)stream;
    const uint16_t*   Ap  = (const uint16_t*)v20_p(A);
    const int32_t*    STp = (const int32_t*)v20_p(ST);
    const int32_t*    OFp = (const int32_t*)v20_p(OF);
    uint16_t*         Yp  = (uint16_t*)v20_wp(Y);

    if (T <= kMoeDirectMaxT && K <= 512) {
        const dim3 grid((unsigned)((N + 31) / 32), (unsigned)T);
        if (a_sorted) {
            v20_moe_bf16_direct_kernel<8, true><<<grid, 256u, 0, st>>>(
                Ap, wtab, STp, OFp, Yp, (int)T, (int)arows, (int)ne, (int)N, (int)K,
                (int)top_k, (int)a_ld, (int)y_ld);
        } else {
            v20_moe_bf16_direct_kernel<8, false><<<grid, 256u, 0, st>>>(
                Ap, wtab, STp, OFp, Yp, (int)T, (int)arows, (int)ne, (int)N, (int)K,
                (int)top_k, (int)a_ld, (int)y_ld);
        }
        return hipGetLastError() == hipSuccess ? RAD_OK : V20_NO(RAD_E_DEVICE);
    }

    const bool use_stream = (T <= ne * 6);
    const int  FM         = use_stream ? 4 : ((T <= ne * 18) ? 16 : ((T < ne * 48) ? 32 : 64));
    const int64_t cap     = v20_moe_map_cap(T, ne, (int64_t)FM);
    const int64_t need    = v20_moe_map_bytes(cap);
    if (!a->scratch || a->scratch_bytes < need) return V20_NO(RAD_E_SCRATCH);
    if (!v20_aligned(a->scratch, 4)) return V20_NO(RAD_E_ALIGN);

    const int cols_per_blk = use_stream ? 16 : kMoeTileBN;
    const long long n_blks = (N + cols_per_blk - 1) / cols_per_blk;

    uint32_t* mp = (uint32_t*)a->scratch;
    v20_moe_blockmap_kernel<<<1u, 256u, 0, st>>>(
        OFp, (uint32_t)ne, (uint32_t)T, (uint32_t)FM, (uint32_t)cap, mp);
    if (hipGetLastError() != hipSuccess) return V20_NO(RAD_E_DEVICE);

    /* Keep n_blks on grid.x for L2/HBM expert locality; split cap across (grid.y, grid.z) <= 65535. */
    const unsigned gy = (unsigned)((cap <= 65535) ? cap : 65535);
    const unsigned gz = (unsigned)((cap + 65534) / 65535);
    const dim3 grid((unsigned)n_blks, gy, gz);
    if (use_stream) {
        if (a_sorted) {
            v20_moe_bf16_stream_kernel<true><<<grid, 256u, 0, st>>>(
                Ap, wtab, STp, OFp, mp, Yp, (int)T, (int)arows, (int)N, (int)K,
                (int)top_k, (int)a_ld, (int)y_ld);
        } else {
            v20_moe_bf16_stream_kernel<false><<<grid, 256u, 0, st>>>(
                Ap, wtab, STp, OFp, mp, Yp, (int)T, (int)arows, (int)N, (int)K,
                (int)top_k, (int)a_ld, (int)y_ld);
        }
    } else if (FM == 16) {
        if (a_sorted) {
            v20_moe_bf16_tiled16_kernel<true><<<grid, 256u, 0, st>>>(
                Ap, wtab, STp, OFp, mp, Yp, (int)T, (int)arows, (int)N, (int)K,
                (int)top_k, (int)a_ld, (int)y_ld);
        } else {
            v20_moe_bf16_tiled16_kernel<false><<<grid, 256u, 0, st>>>(
                Ap, wtab, STp, OFp, mp, Yp, (int)T, (int)arows, (int)N, (int)K,
                (int)top_k, (int)a_ld, (int)y_ld);
        }
    } else if (FM == 32) {
        if (a_sorted) {
            v20_moe_bf16_tiled32_kernel<true><<<grid, 256u, 0, st>>>(
                Ap, wtab, STp, OFp, mp, Yp, (int)T, (int)arows, (int)N, (int)K,
                (int)top_k, (int)a_ld, (int)y_ld);
        } else {
            v20_moe_bf16_tiled32_kernel<false><<<grid, 256u, 0, st>>>(
                Ap, wtab, STp, OFp, mp, Yp, (int)T, (int)arows, (int)N, (int)K,
                (int)top_k, (int)a_ld, (int)y_ld);
        }
    } else {
        if (a_sorted) {
            v20_moe_bf16_tiled64_kernel<true><<<grid, 256u, 0, st>>>(
                Ap, wtab, STp, OFp, mp, Yp, (int)T, (int)arows, (int)N, (int)K,
                (int)top_k, (int)a_ld, (int)y_ld);
        } else {
            v20_moe_bf16_tiled64_kernel<false><<<grid, 256u, 0, st>>>(
                Ap, wtab, STp, OFp, mp, Yp, (int)T, (int)arows, (int)N, (int)K,
                (int)top_k, (int)a_ld, (int)y_ld);
        }
    }

    return hipGetLastError() == hipSuccess ? RAD_OK : V20_NO(RAD_E_DEVICE);
}

/* ================================================================== 5. moe_gemm_q layout guard */

extern "C" int v20_rad_layout_moe_i8(const RadParam* p, int n_p, int operand,
                                     const RadEncoding* enc, const int* sel,
                                     const RadTensor* pl, int n, RadLayout* out) {
    (void)out;
    if (operand != 2 && operand != 3 && operand != 6 && operand != 7) return RAD_E_UNSUPPORTED;
    if (!pl) return RAD_E_INVAL;

    const bool odd      = (operand == 6 || operand == 7);
    const bool is_scale = (operand == 3 || operand == 7);

    long long N = v20_pgeti_or(p, n_p, "N", 0);
    long long K = v20_pgeti_or(p, n_p, "K", 0);
    if (odd) {
        const long long n1 = v20_pgeti_or(p, n_p, "N_odd", -1);
        const long long k1 = v20_pgeti_or(p, n_p, "K_odd", -1);
        if (n1 >= 0) N = n1;
        if (k1 >= 0) K = k1;
    }
    const long long grp   = v20_pgeti_or(p, n_p, "group", kMoeI8Group);
    const long long parts = v20_pgeti_or(p, n_p, "parts", 1);
    if (N <= 0 || K <= 0 || grp != kMoeI8Group || (K % kMoeI8Group) != 0 ||
        parts < 1 || (N % parts) != 0)
        return RAD_E_SHAPE;

    const char* dt = v20_pgets(p, n_p, "dtype");
    const char* want_rot = nullptr;
    if (dt && std::strcmp(dt, "i8a8h") == 0)     want_rot = "fwht128";
    else if (dt && std::strcmp(dt, "i8a8") == 0) want_rot = "";
    else                                          return RAD_E_DTYPE;

    if (!enc || !rad_enc_is(enc, "affine")) return RAD_E_DTYPE;
    if (std::strncmp(enc->transform, want_rot, RAD_ENC_STR) != 0) return RAD_E_DTYPE;
    if (enc->n_planes != 2) return RAD_E_DTYPE;
    if (enc->plane[0].dtype != RAD_I8 || enc->plane[0].block[1] != 1 ||
        std::strncmp(enc->plane[0].role, "codes", RAD_ENC_STR) != 0)
        return RAD_E_DTYPE;

    const int s = rad_enc_find(enc, "scale");
    if (s < 0) return RAD_E_DTYPE;
    const uint32_t sdt = enc->plane[s].dtype;
    if (sdt != RAD_BF16 && sdt != RAD_F16 && sdt != RAD_F32) return RAD_E_DTYPE;
    if (enc->plane[s].kind != RAD_PLANE_TILED ||
        enc->plane[s].block[0] != 1 || enc->plane[s].block[1] != kMoeI8Group)
        return RAD_E_DTYPE;

    if (n != 1 || !sel || sel[0] < 0 || sel[0] >= enc->n_planes) return RAD_E_SHAPE;
    const char* want_role = is_scale ? "scale" : "codes";
    if (std::strncmp(enc->plane[sel[0]].role, want_role, RAD_ENC_STR) != 0) return RAD_E_SHAPE;

    const long long want_cols = is_scale ? (K / kMoeI8Group) : K;
    if (pl[0].rank != 2 || pl[0].shape[0] != N || pl[0].shape[1] != want_cols)
        return RAD_E_SHAPE;

    return RAD_E_UNSUPPORTED; /* keep container bytes row-major in place */
}

/* ================================================================== 6. Quantized MoE GEMM parity
 *    (fp8a8 / fp8a8f32, w4a8, mxfp4a8) for Vega 20 (MI50/MI60, gfx906, wave64)
 *
 * All three share the exact run-aligned FM=4 blockmap (v20_moe_blockmap_kernel) and launch 4
 * waves/WG x 4 cols/wave = 16 cols/WG (16 lanes per col, 8 elements per lane per 128-group),
 * reusing each expert's weight fetch across up to 4 rows in a run with hardware sdot4 / fdot2. */

namespace {

inline int v20_moe_tab_of_4bit(const RadTensor* t, long long entries, long long rows,
                               long long cols_elems, V20MoeTab* out) {
    if (!t || !t->data || t->rank != 3 || (cols_elems & 1)) return V20_NO(RAD_E_SHAPE);
    if (t->shape[0] < entries || t->shape[1] < rows || t->shape[2] < cols_elems)
        return V20_NO(RAD_E_SHAPE);
    if (t->stride[2] != 1 || t->stride[1] < cols_elems || (t->stride[1] & 1))
        return V20_NO(RAD_E_STRIDE);
    if (t->stride[0] < 0 || (t->stride[0] & 1)) return V20_NO(RAD_E_STRIDE);
    out->tab = (const void* const*)t->data;
    out->s0  = (unsigned long long)((uint64_t)t->stride[0] >> 1);
    out->ld  = (int)(t->stride[1] >> 1); /* row stride in bytes */
    out->pad = 0;
    return RAD_OK;
}

__device__ __forceinline__ uint32_t v20_unpack_i4_lo(uint32_t pk) {
    /* Low 4 nibbles (bits 0..15) -> 4 signed int8 bytes. */
    const uint32_t n0 = (uint32_t)((int32_t)((pk & 0x0Fu) << 28) >> 28) & 0xFFu;
    const uint32_t n1 = (uint32_t)((int32_t)(((pk >> 4) & 0x0Fu) << 28) >> 28) & 0xFFu;
    const uint32_t n2 = (uint32_t)((int32_t)(((pk >> 8) & 0x0Fu) << 28) >> 28) & 0xFFu;
    const uint32_t n3 = (uint32_t)((int32_t)(((pk >> 12) & 0x0Fu) << 28) >> 28) & 0xFFu;
    return n0 | (n1 << 8) | (n2 << 16) | (n3 << 24);
}

template <bool A_SORTED>
__global__ __launch_bounds__(256) void v20_moe_fp8a8_kernel(
    const uint8_t* __restrict__ A, const float* __restrict__ AS,
    V20MoeQTabs tabs, const int32_t* __restrict__ sorted, const uint32_t* __restrict__ bmap,
    uint16_t* __restrict__ Y, int T, int arows, int N_out, int N_even, int N_odd,
    int K_even, int K_odd, int top_k, int a_ld, int sa_ld, int y_ld)
{
    const uint32_t mb = (uint32_t)blockIdx.y + (uint32_t)blockIdx.z * 65535u;
    (void)T;
    const uint32_t n_blocks = bmap[0];
    if (mb >= n_blocks) return;
    const uint32_t e     = bmap[1u + mb * 3u + 0u];
    const uint32_t r0    = bmap[1u + mb * 3u + 1u];
    const uint32_t count = bmap[1u + mb * 3u + 2u];

    const uint32_t tid   = (uint32_t)threadIdx.x;
    const uint32_t wave  = tid >> 6;
    const uint32_t lane  = tid & 63u;
    const uint32_t c_loc = lane >> 4;   /* 0..3: 4 cols per wave */
    const uint32_t kl    = lane & 15u;  /* 0..15: 16 lanes/col x 8 elems = 128 group */
    const int n = (int)(blockIdx.x * 16u + wave * 4u + c_loc);
    if (n >= N_out) return;

    const int cls = (int)(e & 1u);
    const int e2  = (int)(e >> 1);
    const int Ne  = cls ? N_odd : N_even;
    const int Ke  = cls ? K_odd : K_even;
    if (n >= Ne) {
        if (kl == 0u) {
            for (uint32_t r = 0u; r < count; ++r)
                Y[(size_t)(r0 + r) * (size_t)y_ld + (size_t)n] = 0u;
        }
        return;
    }

    int tok[4];
#pragma unroll
    for (int r = 0; r < 4; ++r) {
        if ((uint32_t)r < count) {
            const int32_t s = sorted[r0 + (uint32_t)r];
            const int t = (s < 0) ? -1 : (A_SORTED ? (int)(r0 + (uint32_t)r) : (s / top_k));
            tok[r] = (t >= 0 && t < arows) ? t : -1;
        } else {
            tok[r] = -1;
        }
    }

    const uint8_t* wrow = v20_moe_tab_at(tabs.w[cls], e2) + (size_t)n * (size_t)tabs.w[cls].ld;
    const uint8_t* ws_base = v20_moe_tab_at(tabs.s[cls], e2);
    const int sdt = tabs.sdt[cls];
    const int sb = (sdt == 2) ? 4 : 2;
    const int ws_row = n >> 7; /* 128x128 block scale */
    const uint8_t* ws_ptr = ws_base + (size_t)ws_row * (size_t)tabs.s[cls].ld * (size_t)sb;

    float acc[4] = { 0.f, 0.f, 0.f, 0.f };
    const int nb = Ke >> 7;
    for (int b = 0; b < nb; ++b) {
        const int ko = (b << 7) + (int)(kl << 3);
        const uint32_t w0 = *(const uint32_t*)(wrow + ko);
        const uint32_t w1 = *(const uint32_t*)(wrow + ko + 4);
        uint32_t bh0, bh1, bh2, bh3;
        e4m3x4_to_f16x4(w0, bh0, bh1);
        e4m3x4_to_f16x4(w1, bh2, bh3);
        const float sw = v20_moe_load_scale(ws_ptr + (size_t)b * (size_t)sb, sdt);
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            if (tok[r] < 0) continue;
            const uint8_t* arow = A + (size_t)tok[r] * (size_t)a_ld + ko;
            const uint32_t a0 = *(const uint32_t*)(arow);
            const uint32_t a1 = *(const uint32_t*)(arow + 4);
            uint32_t ah0, ah1, ah2, ah3;
            e4m3x4_to_f16x4(a0, ah0, ah1);
            e4m3x4_to_f16x4(a1, ah2, ah3);
            float s = dot4_f16x4(ah0, ah1, bh0, bh1, 0.0f);
            s = dot4_f16x4(ah2, ah3, bh2, bh3, s);
            s = v20_xor_sum<16>(s);
            const float sa = AS[(size_t)tok[r] * (size_t)sa_ld + b];
            acc[r] += (s * sa) * sw;
        }
    }
    if (kl == 0u) {
        for (uint32_t r = 0u; r < count; ++r)
            Y[(size_t)(r0 + r) * (size_t)y_ld + (size_t)n] =
                (tok[r] >= 0) ? f32_to_bf16(acc[r]) : 0u;
    }
}

template <bool A_SORTED>
__global__ __launch_bounds__(256) void v20_moe_w4a8_kernel(
    const int8_t* __restrict__ A, const float* __restrict__ AS,
    V20MoeQTabs tabs, const int32_t* __restrict__ sorted, const uint32_t* __restrict__ bmap,
    uint16_t* __restrict__ Y, int T, int arows, int N_out, int N_even, int N_odd,
    int K_even, int K_odd, int top_k, int a_ld, int sa_ld, int y_ld)
{
    const uint32_t mb = (uint32_t)blockIdx.y + (uint32_t)blockIdx.z * 65535u;
    (void)T;
    if (mb >= bmap[0]) return;
    const uint32_t e     = bmap[1u + mb * 3u + 0u];
    const uint32_t r0    = bmap[1u + mb * 3u + 1u];
    const uint32_t count = bmap[1u + mb * 3u + 2u];

    const uint32_t tid   = (uint32_t)threadIdx.x;
    const uint32_t wave  = tid >> 6;
    const uint32_t lane  = tid & 63u;
    const uint32_t c_loc = lane >> 4;
    const uint32_t kl    = lane & 15u;
    const int n = (int)(blockIdx.x * 16u + wave * 4u + c_loc);
    if (n >= N_out) return;

    const int cls = (int)(e & 1u);
    const int e2  = (int)(e >> 1);
    const int Ne  = cls ? N_odd : N_even;
    const int Ke  = cls ? K_odd : K_even;
    if (n >= Ne) {
        if (kl == 0u)
            for (uint32_t r = 0u; r < count; ++r)
                Y[(size_t)(r0 + r) * (size_t)y_ld + (size_t)n] = 0u;
        return;
    }

    int tok[4];
#pragma unroll
    for (int r = 0; r < 4; ++r) {
        if ((uint32_t)r < count) {
            const int32_t s = sorted[r0 + (uint32_t)r];
            const int t = (s < 0) ? -1 : (A_SORTED ? (int)(r0 + (uint32_t)r) : (s / top_k));
            tok[r] = (t >= 0 && t < arows) ? t : -1;
        } else {
            tok[r] = -1;
        }
    }

    const uint8_t* wrow = v20_moe_tab_at(tabs.w[cls], e2) + (size_t)n * (size_t)tabs.w[cls].ld;
    const uint8_t* ws_base = v20_moe_tab_at(tabs.s[cls], e2);
    const int sdt = tabs.sdt[cls];
    const int sb = (sdt == 2) ? 4 : 2;
    const uint8_t* ws_ptr = ws_base + (size_t)n * (size_t)tabs.s[cls].ld * (size_t)sb;

    float acc[4] = { 0.f, 0.f, 0.f, 0.f };
    const int nb = Ke >> 7;
    for (int b = 0; b < nb; ++b) {
        const int ko = (b << 7) + (int)(kl << 3);
        const uint32_t pk = *(const uint32_t*)(wrow + (ko >> 1));
        const uint32_t b0 = v20_unpack_i4_lo(pk);
        const uint32_t b1 = v20_unpack_i4_lo(pk >> 16);
        const float sw = v20_moe_load_scale(ws_ptr + (size_t)b * (size_t)sb, sdt);
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            if (tok[r] < 0) continue;
            const int8_t* arow = A + (size_t)tok[r] * (size_t)a_ld + ko;
            const uint32_t a0 = *(const uint32_t*)(arow);
            const uint32_t a1 = *(const uint32_t*)(arow + 4);
            int32_t isum = sdot4_i8x4(a0, b0, 0);
            isum = sdot4_i8x4(a1, b1, isum);
            isum = v20_xor_sum_i32<16>(isum);
            const float sa = AS[(size_t)tok[r] * (size_t)sa_ld + b];
            acc[r] += ((float)isum * sa) * sw;
        }
    }
    if (kl == 0u) {
        for (uint32_t r = 0u; r < count; ++r)
            Y[(size_t)(r0 + r) * (size_t)y_ld + (size_t)n] =
                (tok[r] >= 0) ? f32_to_bf16(acc[r]) : 0u;
    }
}

template <bool A_SORTED>
__global__ __launch_bounds__(256) void v20_moe_mxfp4a8_kernel(
    const uint8_t* __restrict__ A, const float* __restrict__ AS,
    V20MoeQTabs tabs, const int32_t* __restrict__ sorted, const uint32_t* __restrict__ bmap,
    uint16_t* __restrict__ Y, int T, int arows, int N_out, int N_even, int N_odd,
    int K_even, int K_odd, int top_k, int a_ld, int sa_ld, int y_ld)
{
    const uint32_t mb = (uint32_t)blockIdx.y + (uint32_t)blockIdx.z * 65535u;
    (void)T;
    if (mb >= bmap[0]) return;
    const uint32_t e     = bmap[1u + mb * 3u + 0u];
    const uint32_t r0    = bmap[1u + mb * 3u + 1u];
    const uint32_t count = bmap[1u + mb * 3u + 2u];

    const uint32_t tid   = (uint32_t)threadIdx.x;
    const uint32_t wave  = tid >> 6;
    const uint32_t lane  = tid & 63u;
    const uint32_t c_loc = lane >> 4;
    const uint32_t kl    = lane & 15u; /* 16 lanes x 8 elems = 128 elems = 4 OCP 32-blocks */
    const int n = (int)(blockIdx.x * 16u + wave * 4u + c_loc);
    if (n >= N_out) return;

    const int cls = (int)(e & 1u);
    const int e2  = (int)(e >> 1);
    const int Ne  = cls ? N_odd : N_even;
    const int Ke  = cls ? K_odd : K_even;
    if (n >= Ne) {
        if (kl == 0u)
            for (uint32_t r = 0u; r < count; ++r)
                Y[(size_t)(r0 + r) * (size_t)y_ld + (size_t)n] = 0u;
        return;
    }

    int tok[4];
#pragma unroll
    for (int r = 0; r < 4; ++r) {
        if ((uint32_t)r < count) {
            const int32_t s = sorted[r0 + (uint32_t)r];
            const int t = (s < 0) ? -1 : (A_SORTED ? (int)(r0 + (uint32_t)r) : (s / top_k));
            tok[r] = (t >= 0 && t < arows) ? t : -1;
        } else {
            tok[r] = -1;
        }
    }

    const uint8_t* wrow = v20_moe_tab_at(tabs.w[cls], e2) + (size_t)n * (size_t)tabs.w[cls].ld;
    const uint8_t* ws_ptr = v20_moe_tab_at(tabs.s[cls], e2) + (size_t)n * (size_t)tabs.s[cls].ld;

    float acc[4] = { 0.f, 0.f, 0.f, 0.f };
    const int nb = Ke >> 7;
    const int sub32 = (int)(kl >> 2); /* 0..3: which 32-block inside the 128-group */
    for (int b = 0; b < nb; ++b) {
        const int ko = (b << 7) + (int)(kl << 3);
        const uint32_t pk = *(const uint32_t*)(wrow + (ko >> 1));
        uint32_t bh0, bh1, bh2, bh3;
        fp4_e2m1x8_to_f16x8(pk, bh0, bh1, bh2, bh3);
        const float sw = e8m0_to_f32(ws_ptr[(b << 2) + sub32]);
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            if (tok[r] < 0) continue;
            const uint8_t* arow = A + (size_t)tok[r] * (size_t)a_ld + ko;
            const uint32_t a0 = *(const uint32_t*)(arow);
            const uint32_t a1 = *(const uint32_t*)(arow + 4);
            uint32_t ah0, ah1, ah2, ah3;
            e4m3x4_to_f16x4(a0, ah0, ah1);
            e4m3x4_to_f16x4(a1, ah2, ah3);
            float s = dot4_f16x4(ah0, ah1, bh0, bh1, 0.0f);
            s = dot4_f16x4(ah2, ah3, bh2, bh3, s);
            /* Multiply by this 32-block's E8M0 scale before summing across all 16 lanes. */
            s = v20_xor_sum<16>(s * sw);
            const float sa = AS[(size_t)tok[r] * (size_t)sa_ld + b];
            acc[r] += s * sa;
        }
    }
    if (kl == 0u) {
        for (uint32_t r = 0u; r < count; ++r)
            Y[(size_t)(r0 + r) * (size_t)y_ld + (size_t)n] =
                (tok[r] >= 0) ? f32_to_bf16(acc[r]) : 0u;
    }
}

enum class V20MoeQKind { Fp8A8, W4A8, MxFp4A8 };

static int v20_moe_gemm_q_common(const RadArgs* a, RadStream stream, V20MoeQKind kind) {
    if (!a || a->n_t < 9) return V20_NO(RAD_E_INVAL);
    const RadTensor* A   = v20_opt(a, 0);
    const RadTensor* AS  = v20_opt(a, 1);
    const RadTensor* W0  = v20_opt(a, 2);
    const RadTensor* WS0 = v20_opt(a, 3);
    const RadTensor* ST  = v20_opt(a, 4);
    const RadTensor* OF  = v20_opt(a, 5);
    const RadTensor* W1  = v20_opt(a, 6);
    const RadTensor* WS1 = v20_opt(a, 7);
    const RadTensor* Y   = v20_opt(a, 8);
    if (!A || !AS || !W0 || !WS0 || !ST || !OF || !Y) return V20_NO(RAD_E_INVAL);
    if (!A->data || !AS->data || !W0->data || !WS0->data || !ST->data || !OF->data || !Y->data)
        return V20_NO(RAD_E_INVAL);
    if (!v20_is_f32(AS) || !v20_is_i32(ST) || !v20_is_i32(OF) || !v20_is_bf16(Y))
        return V20_NO(RAD_E_DTYPE);
    if (!v20_contig(ST) || !v20_contig(OF)) return V20_NO(RAD_E_STRIDE);

    if (kind == V20MoeQKind::Fp8A8) {
        if (A->dtype != RAD_F8E4M3 || W0->dtype != RAD_F8E4M3) return V20_NO(RAD_E_DTYPE);
    } else if (kind == V20MoeQKind::W4A8) {
        if (!v20_is_i8(A) || W0->dtype != RAD_I4) return V20_NO(RAD_E_DTYPE);
    } else {
        if (A->dtype != RAD_F8E4M3 || W0->dtype != RAD_FP4E2M1 || WS0->dtype != RAD_E8M0)
            return V20_NO(RAD_E_DTYPE);
    }

    const char* ord = v20_gets(a, "a_order");
    const bool a_sorted = ord && std::strcmp(ord, "sorted") == 0;
    if (ord && !a_sorted && std::strcmp(ord, "token") != 0) return V20_NO(RAD_E_UNSUPPORTED);

    const long long N_even = v20_geti_or(a, "N", W0->rank >= 3 ? W0->shape[1] : 0);
    const long long K_even = v20_geti_or(a, "K", W0->rank >= 3 ? W0->shape[2] : 0);
    const long long N_odd  = v20_geti_or(a, "N_odd", N_even);
    const long long K_odd  = v20_geti_or(a, "K_odd", K_even);
    const long long ne     = v20_geti_or(a, "n_expert", 0);
    const long long top_k  = v20_geti_or(a, "top_k", 0);
    if (N_even < 1 || N_odd < 1 || K_even < 128 || K_odd < 128 || (K_even % 128) != 0 ||
        (K_odd % 128) != 0 || ne < 1 || ne > 65536 || top_k < 1)
        return V20_NO(RAD_E_SHAPE);

    const long long N_out = (N_even > N_odd) ? N_even : N_odd;
    const long long K_max = (K_even > K_odd) ? K_even : K_odd;
    long long T = 0, arows = 0, sarows = 0;
    const long long y_ld  = v20_rows_pitch(Y, N_out, &T);
    const long long a_ld  = v20_rows_pitch(A, K_max, &arows);
    const long long sa_ld = v20_rows_pitch(AS, K_max / 128, &sarows);
    if (y_ld < N_out || a_ld < K_max || (a_ld % 4) != 0 || sa_ld < K_max / 128)
        return V20_NO(RAD_E_STRIDE);
    if (T < 1 || T < top_k || (T % top_k) != 0 || arows < (a_sorted ? T : T / top_k) ||
        sarows < arows || v20_numel(ST) < T || v20_numel(OF) < ne + 1)
        return V20_NO(RAD_E_SHAPE);

    auto scale_dt = [](const RadTensor* s, int* sdt, int* eb) -> bool {
        if (v20_is_bf16(s)) { *sdt = 0; *eb = 2; return true; }
        if (v20_is_f16(s))  { *sdt = 1; *eb = 2; return true; }
        if (v20_is_f32(s))  { *sdt = 2; *eb = 4; return true; }
        return false;
    };

    const long long n_even = (ne + 1) / 2;
    const long long n_odd  = ne / 2;
    V20MoeQTabs tabs{};
    int rc = RAD_OK;
    if (kind == V20MoeQKind::Fp8A8) {
        int eb0 = 2;
        if (!scale_dt(WS0, &tabs.sdt[0], &eb0)) return V20_NO(RAD_E_DTYPE);
        rc = v20_moe_tab_of(W0, 1, n_even, N_even, K_even, 4, &tabs.w[0]);
        if (rc != RAD_OK) return rc;
        rc = v20_moe_tab_of(WS0, eb0, n_even, (N_even + 127) / 128, K_even / 128, 1, &tabs.s[0]);
        if (rc != RAD_OK) return rc;
    } else if (kind == V20MoeQKind::W4A8) {
        int eb0 = 2;
        if (!scale_dt(WS0, &tabs.sdt[0], &eb0)) return V20_NO(RAD_E_DTYPE);
        rc = v20_moe_tab_of_4bit(W0, n_even, N_even, K_even, &tabs.w[0]);
        if (rc != RAD_OK) return rc;
        rc = v20_moe_tab_of(WS0, eb0, n_even, N_even, K_even / 128, 1, &tabs.s[0]);
        if (rc != RAD_OK) return rc;
    } else {
        tabs.sdt[0] = 0;
        rc = v20_moe_tab_of_4bit(W0, n_even, N_even, K_even, &tabs.w[0]);
        if (rc != RAD_OK) return rc;
        rc = v20_moe_tab_of(WS0, 1, n_even, N_even, K_even / 32, 1, &tabs.s[0]);
        if (rc != RAD_OK) return rc;
    }

    if (n_odd > 0) {
        if (!W1 || !WS1 || !W1->data || !WS1->data) return V20_NO(RAD_E_INVAL);
        if (kind == V20MoeQKind::Fp8A8) {
            if (W1->dtype != RAD_F8E4M3) return V20_NO(RAD_E_DTYPE);
            int eb1 = 2;
            if (!scale_dt(WS1, &tabs.sdt[1], &eb1)) return V20_NO(RAD_E_DTYPE);
            rc = v20_moe_tab_of(W1, 1, n_odd, N_odd, K_odd, 4, &tabs.w[1]);
            if (rc != RAD_OK) return rc;
            rc = v20_moe_tab_of(WS1, eb1, n_odd, (N_odd + 127) / 128, K_odd / 128, 1, &tabs.s[1]);
            if (rc != RAD_OK) return rc;
        } else if (kind == V20MoeQKind::W4A8) {
            if (W1->dtype != RAD_I4) return V20_NO(RAD_E_DTYPE);
            int eb1 = 2;
            if (!scale_dt(WS1, &tabs.sdt[1], &eb1)) return V20_NO(RAD_E_DTYPE);
            rc = v20_moe_tab_of_4bit(W1, n_odd, N_odd, K_odd, &tabs.w[1]);
            if (rc != RAD_OK) return rc;
            rc = v20_moe_tab_of(WS1, eb1, n_odd, N_odd, K_odd / 128, 1, &tabs.s[1]);
            if (rc != RAD_OK) return rc;
        } else {
            if (W1->dtype != RAD_FP4E2M1 || WS1->dtype != RAD_E8M0) return V20_NO(RAD_E_DTYPE);
            tabs.sdt[1] = 0;
            rc = v20_moe_tab_of_4bit(W1, n_odd, N_odd, K_odd, &tabs.w[1]);
            if (rc != RAD_OK) return rc;
            rc = v20_moe_tab_of(WS1, 1, n_odd, N_odd, K_odd / 32, 1, &tabs.s[1]);
            if (rc != RAD_OK) return rc;
        }
    } else {
        tabs.w[1]   = tabs.w[0];
        tabs.s[1]   = tabs.s[0];
        tabs.sdt[1] = tabs.sdt[0];
    }

    constexpr int FM = 4;
    const int64_t cap  = v20_moe_map_cap(T, ne, FM);
    const int64_t need = v20_moe_map_bytes(cap);
    if (!a->scratch || a->scratch_bytes < need) return V20_NO(RAD_E_SCRATCH);
    if (!v20_aligned(a->scratch, 4)) return V20_NO(RAD_E_ALIGN);

    hipStream_t st = (hipStream_t)stream;
    uint32_t* mp = (uint32_t*)a->scratch;
    v20_moe_blockmap_kernel<<<1u, 256u, 0, st>>>(
        (const int32_t*)OF->data, (uint32_t)ne, (uint32_t)T, (uint32_t)FM, (uint32_t)cap, mp);
    if (hipGetLastError() != hipSuccess) return V20_NO(RAD_E_DEVICE);

    const long long n_blks = (N_out + 15) / 16;
    const unsigned gy = (unsigned)((cap <= 65535) ? cap : 65535);
    const unsigned gz = (unsigned)((cap + 65534) / 65535);
    const dim3 grid((unsigned)n_blks, gy, gz);

    const float* ASp    = (const float*)AS->data;
    const int32_t* STp  = (const int32_t*)ST->data;
    uint16_t* Yp        = (uint16_t*)Y->data;

    if (kind == V20MoeQKind::Fp8A8) {
        const uint8_t* Ap = (const uint8_t*)A->data;
        if (a_sorted)
            v20_moe_fp8a8_kernel<true><<<grid, 256u, 0, st>>>(
                Ap, ASp, tabs, STp, mp, Yp, (int)T, (int)arows, (int)N_out, (int)N_even, (int)N_odd,
                (int)K_even, (int)K_odd, (int)top_k, (int)a_ld, (int)sa_ld, (int)y_ld);
        else
            v20_moe_fp8a8_kernel<false><<<grid, 256u, 0, st>>>(
                Ap, ASp, tabs, STp, mp, Yp, (int)T, (int)arows, (int)N_out, (int)N_even, (int)N_odd,
                (int)K_even, (int)K_odd, (int)top_k, (int)a_ld, (int)sa_ld, (int)y_ld);
    } else if (kind == V20MoeQKind::W4A8) {
        const int8_t* Ap = (const int8_t*)A->data;
        if (a_sorted)
            v20_moe_w4a8_kernel<true><<<grid, 256u, 0, st>>>(
                Ap, ASp, tabs, STp, mp, Yp, (int)T, (int)arows, (int)N_out, (int)N_even, (int)N_odd,
                (int)K_even, (int)K_odd, (int)top_k, (int)a_ld, (int)sa_ld, (int)y_ld);
        else
            v20_moe_w4a8_kernel<false><<<grid, 256u, 0, st>>>(
                Ap, ASp, tabs, STp, mp, Yp, (int)T, (int)arows, (int)N_out, (int)N_even, (int)N_odd,
                (int)K_even, (int)K_odd, (int)top_k, (int)a_ld, (int)sa_ld, (int)y_ld);
    } else {
        const uint8_t* Ap = (const uint8_t*)A->data;
        if (a_sorted)
            v20_moe_mxfp4a8_kernel<true><<<grid, 256u, 0, st>>>(
                Ap, ASp, tabs, STp, mp, Yp, (int)T, (int)arows, (int)N_out, (int)N_even, (int)N_odd,
                (int)K_even, (int)K_odd, (int)top_k, (int)a_ld, (int)sa_ld, (int)y_ld);
        else
            v20_moe_mxfp4a8_kernel<false><<<grid, 256u, 0, st>>>(
                Ap, ASp, tabs, STp, mp, Yp, (int)T, (int)arows, (int)N_out, (int)N_even, (int)N_odd,
                (int)K_even, (int)K_odd, (int)top_k, (int)a_ld, (int)sa_ld, (int)y_ld);
    }
    return hipGetLastError() == hipSuccess ? RAD_OK : V20_NO(RAD_E_DEVICE);
}

}  // namespace

extern "C" int64_t v20_rad_moe_gemm_fp8a8_scratch(const RadArgs* a) {
    return v20_moe_map_scratch_common(a, 8);
}
extern "C" int v20_rad_moe_gemm_fp8a8(const RadArgs* a, RadStream stream) {
    return v20_moe_gemm_q_common(a, stream, V20MoeQKind::Fp8A8);
}
extern "C" int64_t v20_rad_moe_gemm_w4a8_scratch(const RadArgs* a) {
    return v20_moe_map_scratch_common(a, 8);
}
extern "C" int v20_rad_moe_gemm_w4a8(const RadArgs* a, RadStream stream) {
    return v20_moe_gemm_q_common(a, stream, V20MoeQKind::W4A8);
}
extern "C" int64_t v20_rad_moe_gemm_mxfp4a8_scratch(const RadArgs* a) {
    return v20_moe_map_scratch_common(a, 8);
}
extern "C" int v20_rad_moe_gemm_mxfp4a8(const RadArgs* a, RadStream stream) {
    return v20_moe_gemm_q_common(a, stream, V20MoeQKind::MxFp4A8);
}
