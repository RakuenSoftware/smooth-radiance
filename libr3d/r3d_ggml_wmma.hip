// SPDX-License-Identifier: Apache-2.0
/* r3d_ggml_wmma.hip -- RDNA3 (gfx11) hardware wmma_i8 prefill & verify/decode kernels for
 * gemm_nt_ggml, logits_gemm_ggml, and moe_gemm_ggml over all 18 integer-code & I-quant lattice
 * GGUF block formats:
 *   q4_0, q4_1, q5_0, q5_1, q8_0, iq4_nl, q2_K, q3_K, q4_K, q5_K, q6_K, iq4_xs,
 *   iq2_xxs, iq2_xs, iq2_s, iq3_xxs, iq3_s, iq1_s.
 *
 * Three specialized paths:
 *   1. M > 16 (or MoE): 64x64 output tile, K=64 double-slab staging across all 256 threads
 *      (100% load/unpack utilization, half the LDS barriers, ~11.6 KiB LDS) + exact MAGIC
 *      single-add int32->f32 conversion + __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32.
 *   2. 4 <= M <= 16 (non-MoE verify / small-batch decode): 16x64 output tile, 8 wave32s arranged
 *      2 (split-K) x 4 (N) with zero wasted M-half tiles.
 *   3. 1 <= M <= 3 Q8_0 (non-MoE decode): 0-LDS Wave32 DPP GEMV (Strata rdna_mmvq.cu).
 */
#include "r3d_plugin.h"
#include "r3d_common.h"
#include "rad_ggml_decode.h"

#include <cstdint>
#include <cstring>

namespace {

/* Exact single-add int32 -> f32 for |v| < 2^22 (16-elem int8 dot <= 258,064 << 4,194,304). */
__device__ __forceinline__ float r3d_gg_i2f_magic(int32_t v) {
    return __int_as_float(0x4B400000 + v) - 12582912.0f;
}

__device__ __forceinline__ float r3d_gg_bf2f(uint16_t b) {
    return __uint_as_float((uint32_t)b << 16);
}

__device__ __forceinline__ uint16_t r3d_gg_f2bf(float f) {
    uint32_t u = __float_as_uint(f);
    if ((u & 0x7fffffffu) > 0x7f800000u) return (uint16_t)((u >> 16) | 0x0040u);
    u += 0x7fffu + ((u >> 16) & 1u);
    return (uint16_t)(u >> 16);
}

template <bool OUT_F32>
__device__ __forceinline__ void r3d_gg_store(void* y_ptr, int64_t off, float v) {
    if constexpr (OUT_F32) ((float*)y_ptr)[off] = v;
    else                   ((uint16_t*)y_ptr)[off] = r3d_gg_f2bf(v);
}

__device__ __forceinline__ const uint8_t* r3d_gg_expert_ptr(const uint8_t* w_base,
                                                            const uint8_t* const* wtab,
                                                            int e, size_t w_es) {
    return wtab ? wtab[e] : (w_base + (size_t)e * w_es);
}

/* Single-pass BF16 -> RadGgmlQ8_1 activation quantizer (4 lanes per 32-elem slab, 64 slabs per
 * 256-thread workgroup). Runs once per prefill/MoE GEMM into scratch so all N/64 output tile
 * workgroups read pre-quantized Q8_1 from L2 instead of re-quantizing A 64x redundantly. */
__global__ void __launch_bounds__(256)
r3d_gg_quant_a_q8_kernel(const uint16_t* __restrict__ a, int64_t a_ld, int64_t a_rows,
                         int n_units, RadGgmlQ8_1* __restrict__ a_q8) {
    const int64_t slab_idx = ((int64_t)blockIdx.x * 64) + ((int64_t)threadIdx.x >> 2);
    const int64_t total_slabs = a_rows * (int64_t)n_units;
    if (slab_idx >= total_slabs) return;

    const int lane4 = (int)threadIdx.x & 3;
    const int64_t row = slab_idx / n_units;
    const int u = (int)(slab_idx % n_units);

    const uint16_t* ap = a + row * a_ld + (int64_t)u * 32 + lane4 * 8;
    float xv[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) xv[i] = r3d_gg_bf2f(ap[i]);

    float amax = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) amax = fmaxf(amax, fabsf(xv[i]));
    amax = fmaxf(amax, __shfl_xor(amax, 1));
    amax = fmaxf(amax, __shfl_xor(amax, 2));

    const float d  = amax * (1.0f / 127.0f);
    const float id = (amax > 0.0f) ? (127.0f / amax) : 0.0f;

    int qv[8];
    int32_t sum = 0;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        int qi = (int)nearbyintf(xv[i] * id);
        if (qi > 127) qi = 127;
        if (qi < -127) qi = -127;
        qv[i] = qi;
        sum += qi;
    }

    RadGgmlQ8_1* dst = a_q8 + slab_idx;
    dst->q[2 * lane4 + 0] = rad_ggml_pack_i8x4(qv[0], qv[1], qv[2], qv[3]);
    dst->q[2 * lane4 + 1] = rad_ggml_pack_i8x4(qv[4], qv[5], qv[6], qv[7]);

    const int32_t half_sum = sum + __shfl_xor(sum, 1);
    if (lane4 == 0) {
        dst->d  = d;
        dst->s0 = d * (float)half_sum;
    } else if (lane4 == 2) {
        dst->s1 = d * (float)half_sum;
    }
}

template <int T, bool OUT_F32, bool MOE>
__global__ void __launch_bounds__(256)
r3d_gg_wmma_i8_kernel(const uint16_t* __restrict__ a, const RadGgmlQ8_1* __restrict__ a_q8,
                      int64_t a_ld, int64_t a_rows,
                      const uint8_t* __restrict__ w_base, const uint8_t* const* __restrict__ wtab,
                      size_t rb, size_t w_es,
                      const int32_t* __restrict__ sorted_tok,
                      const int32_t* __restrict__ expert_off,
                      int top_k, int sorted_a,
                      void* __restrict__ y, int64_t y_ld,
                      int M, int N, int K) {
    const int tid  = (int)threadIdx.x;
    const int warp = tid >> 5;       /* 0..7 */
    const int lane = tid & 31;
    const int r    = lane & 15;      /* 0..15 */
    const int half = lane >> 4;      /* 0..1 */
    const int wy   = warp >> 2;      /* 0..1 -> 32 M rows (2x16) */
    const int wx   = warp & 3;       /* 0..3 -> 16 N cols */

    int row_start = 0, row_end = M;
    const uint8_t* cur_w = w_base;
    int m_tile_base = (int)blockIdx.y * 64;
    if constexpr (MOE) {
        const int e = (int)blockIdx.y;
        row_start = expert_off[e];
        row_end   = expert_off[e + 1];
        if (row_start >= row_end) return;
        cur_w = r3d_gg_expert_ptr(w_base, wtab, e, w_es);
        m_tile_base = row_start;
    }

    const int n0 = (int)blockIdx.x * 64;
    const int n_units = K >> 5;
    const int wn_col = wx * 16 + r;

    __shared__ RadGgmlQ8_1  smem_a[2][64];
    __shared__ RadGgmlW32Q8 smem_w[2][64];
    __shared__ int64_t      smem_arow[64];

    const int m_loop_end = MOE ? row_end : ((m_tile_base + 64 < M) ? (m_tile_base + 64) : M);
    for (int m0 = m_tile_base; m0 < m_loop_end; m0 += 64) {
        const int m_lim = MOE ? ((row_end - m0 < 64) ? (row_end - m0) : 64)
                              : ((M - m0 < 64) ? (M - m0) : 64);
        if (tid < 64) {
            if (tid < m_lim) {
                if constexpr (MOE) {
                    const int s = m0 + tid;
                    const int32_t flat = sorted_tok[s];
                    int64_t ar = -1;
                    if (flat >= 0) {
                        ar = sorted_a ? (int64_t)s : (int64_t)(flat / top_k);
                        if (ar < 0 || ar >= a_rows) ar = -1;
                    }
                    smem_arow[tid] = ar;
                } else {
                    smem_arow[tid] = (int64_t)(m0 + tid);
                }
            } else {
                smem_arow[tid] = -1;
            }
        }
        group_barrier();

        float acc[2][8];
        #pragma unroll
        for (int mt = 0; mt < 2; ++mt)
            #pragma unroll
            for (int e = 0; e < 8; ++e) acc[mt][e] = 0.0f;

        /* All 256 threads cooperatively load 2 K-slabs (K=64) per barrier:
         *   tid   0..63  -> A[u],     tid  64..127 -> A[u+1]
         *   tid 128..191 -> W[u],     tid 192..255 -> W[u+1] */
        for (int u0 = 0; u0 < n_units; u0 += 2) {
            const int n_pair = (u0 + 1 < n_units) ? 2 : 1;
            const int half_blk = (tid >> 6) & 1;   /* 0 for u0, 1 for u0+1 */
            const int idx64 = tid & 63;
            if (tid < 128) {
                const int64_t ar = (half_blk < n_pair) ? smem_arow[idx64] : -1;
                if (ar >= 0) {
                    if (a_q8) {
                        smem_a[half_blk][idx64] = a_q8[ar * (int64_t)n_units + (u0 + half_blk)];
                    } else {
                        const uint16_t* ap = a + ar * a_ld + (int64_t)(u0 + half_blk) * 32;
                        float xv[32];
                        #pragma unroll
                        for (int k = 0; k < 32; ++k) xv[k] = r3d_gg_bf2f(ap[k]);
                        rad_ggml_quantize_q8_1(xv, &smem_a[half_blk][idx64]);
                    }
                } else {
                    RadGgmlQ8_1 z{};
                    smem_a[half_blk][idx64] = z;
                }
            } else {
                if (half_blk < n_pair && (n0 + idx64) < N) {
                    rad_ggml_unpack_w32_q8<T>(cur_w + (size_t)(n0 + idx64) * rb, u0 + half_blk,
                                              &smem_w[half_blk][idx64]);
                } else {
                    RadGgmlW32Q8 z{};
                    smem_w[half_blk][idx64] = z;
                }
            }
            group_barrier();

            #pragma unroll
            for (int p = 0; p < 2; ++p) {
                if (p >= n_pair) break;
                const RadGgmlW32Q8 w_reg = smem_w[p][wn_col];
                const v4int b0 = v4int{ w_reg.q[0], w_reg.q[1], w_reg.q[2], w_reg.q[3] };
                const v4int b1 = v4int{ w_reg.q[4], w_reg.q[5], w_reg.q[6], w_reg.q[7] };

                #pragma unroll
                for (int mt = 0; mt < 2; ++mt) {
                    const int m_base = wy * 32 + mt * 16;
                    if (m_base >= m_lim) continue;
                    const RadGgmlQ8_1 a_frag = smem_a[p][m_base + r];
                    const v4int a0 = v4int{ a_frag.q[0], a_frag.q[1], a_frag.q[2], a_frag.q[3] };
                    const v4int a1 = v4int{ a_frag.q[4], a_frag.q[5], a_frag.q[6], a_frag.q[7] };
                    const v8int z8 = v8int{ 0, 0, 0, 0, 0, 0, 0, 0 };
                    const v8int d0 = wmma_i8(a0, b0, z8);
                    const v8int d1 = wmma_i8(a1, b1, z8);
                    #pragma unroll
                    for (int e = 0; e < 8; ++e) {
                        const int mr = m_base + 2 * e + half;
                        const float ad  = smem_a[p][mr].d;
                        const float as0 = smem_a[p][mr].s0;
                        const float as1 = smem_a[p][mr].s1;
                        acc[mt][e] += (w_reg.d0 * ad) * r3d_gg_i2f_magic(d0[e]) + w_reg.m0 * as0 +
                                      (w_reg.d1 * ad) * r3d_gg_i2f_magic(d1[e]) + w_reg.m1 * as1;
                    }
                }
            }
            group_barrier();
        }

        const int nc = n0 + wn_col;
        if (nc < N) {
            #pragma unroll
            for (int mt = 0; mt < 2; ++mt) {
                const int m_base = wy * 32 + mt * 16;
                #pragma unroll
                for (int e = 0; e < 8; ++e) {
                    const int mr = m_base + 2 * e + half;
                    if (mr < m_lim) {
                        const bool valid = smem_arow[mr] >= 0;
                        r3d_gg_store<OUT_F32>(y, (int64_t)(m0 + mr) * y_ld + nc,
                                              valid ? acc[mt][e] : 0.0f);
                    }
                }
            }
        }
        group_barrier();
    }
}

/* Verify / small-batch decode Wave32 INT8 WMMA kernel (4 <= M <= 16, non-MoE):
 * 16x64 output tile per 256-thread block: 8 waves arranged 2 (split-K) x 4 (N cols 16 each).
 * Each split-K half processes alternating K-slabs, eliminating wasted M-tiles and idle lanes. */
template <int T, bool OUT_F32>
__global__ void __launch_bounds__(256)
r3d_gg_wmma_i8_m16_kernel(const uint16_t* __restrict__ a, int64_t a_ld,
                          const uint8_t* __restrict__ w_base, size_t rb,
                          void* __restrict__ y, int64_t y_ld,
                          int M, int N, int K) {
    const int tid  = (int)threadIdx.x;
    const int warp = tid >> 5;       /* 0..7 */
    const int lane = tid & 31;
    const int r    = lane & 15;      /* 0..15 */
    const int half = lane >> 4;      /* 0..1 */
    const int wk   = warp >> 2;      /* 0..1 -> K-split half */
    const int wx   = warp & 3;       /* 0..3 -> 16 N cols */
    const int n0   = (int)blockIdx.x * 64;
    const int wn_col = wx * 16 + r;
    const int n_units = K >> 5;

    __shared__ RadGgmlQ8_1  smem_a[2][16];
    __shared__ RadGgmlW32Q8 smem_w[2][64];
    __shared__ float        smem_red[16][64];

    float acc[8];
    #pragma unroll
    for (int e = 0; e < 8; ++e) acc[e] = 0.0f;

    for (int u0 = 0; u0 < n_units; u0 += 2) {
        const int n_pair = (u0 + 1 < n_units) ? 2 : 1;
        if (tid < 32) {
            const int p = tid >> 4;
            const int mr = tid & 15;
            if (p < n_pair && mr < M) {
                const uint16_t* ap = a + (int64_t)mr * a_ld + (int64_t)(u0 + p) * 32;
                float xv[32];
                #pragma unroll
                for (int k = 0; k < 32; ++k) xv[k] = r3d_gg_bf2f(ap[k]);
                rad_ggml_quantize_q8_1(xv, &smem_a[p][mr]);
            } else {
                RadGgmlQ8_1 z{};
                smem_a[p][mr] = z;
            }
        } else if (tid < 160) {
            const int idx = tid - 32;
            const int p = idx >> 6;
            const int wn = idx & 63;
            if (p < n_pair && (n0 + wn) < N) {
                rad_ggml_unpack_w32_q8<T>(w_base + (size_t)(n0 + wn) * rb, u0 + p, &smem_w[p][wn]);
            } else {
                RadGgmlW32Q8 z{};
                smem_w[p][wn] = z;
            }
        }
        group_barrier();

        if (wk < n_pair) {
            const RadGgmlW32Q8 w_reg = smem_w[wk][wn_col];
            const RadGgmlQ8_1  a_frag = smem_a[wk][r];
            const v4int b0 = v4int{ w_reg.q[0], w_reg.q[1], w_reg.q[2], w_reg.q[3] };
            const v4int b1 = v4int{ w_reg.q[4], w_reg.q[5], w_reg.q[6], w_reg.q[7] };
            const v4int a0 = v4int{ a_frag.q[0], a_frag.q[1], a_frag.q[2], a_frag.q[3] };
            const v4int a1 = v4int{ a_frag.q[4], a_frag.q[5], a_frag.q[6], a_frag.q[7] };
            const v8int z8 = v8int{ 0, 0, 0, 0, 0, 0, 0, 0 };
            const v8int d0 = wmma_i8(a0, b0, z8);
            const v8int d1 = wmma_i8(a1, b1, z8);
            #pragma unroll
            for (int e = 0; e < 8; ++e) {
                const int mr = 2 * e + half;
                const float ad  = smem_a[wk][mr].d;
                const float as0 = smem_a[wk][mr].s0;
                const float as1 = smem_a[wk][mr].s1;
                acc[e] += (w_reg.d0 * ad) * r3d_gg_i2f_magic(d0[e]) + w_reg.m0 * as0 +
                          (w_reg.d1 * ad) * r3d_gg_i2f_magic(d1[e]) + w_reg.m1 * as1;
            }
        }
        group_barrier();
    }

    if (wk == 1) {
        #pragma unroll
        for (int e = 0; e < 8; ++e) smem_red[2 * e + half][wn_col] = acc[e];
    }
    group_barrier();

    if (wk == 0) {
        const int nc = n0 + wn_col;
        if (nc < N) {
            #pragma unroll
            for (int e = 0; e < 8; ++e) {
                const int mr = 2 * e + half;
                if (mr < M) {
                    r3d_gg_store<OUT_F32>(y, (int64_t)mr * y_ld + nc,
                                          acc[e] + smem_red[mr][wn_col]);
                }
            }
        }
    }
}

/* 0-LDS Wave32 DPP Q8_0 GEMV for ultra-low-latency decode (1 <= M <= 3, non-MoE; Strata rdna_mmvq).
 * 8 wave32s per CTA = 8 output rows; each lane handles strided 32-elem Q8_0 blocks directly in
 * registers and reduces via hardware DPP shuffles with zero LDS usage. */
template <bool OUT_F32>
__global__ void __launch_bounds__(256)
r3d_gg_q80_dpp_kernel(const uint16_t* __restrict__ a, int64_t a_ld,
                      const uint8_t* __restrict__ w_base, size_t rb,
                      void* __restrict__ y, int64_t y_ld,
                      int M, int N, int K) {
    const int warp = (int)threadIdx.x >> 5;
    const int lane = (int)threadIdx.x & 31;
    const int n_row = (int)blockIdx.x * 8 + warp;
    if (n_row >= N) return;

    const int n_units = K >> 5;
    const uint8_t* w_row = w_base + (size_t)n_row * rb;
    float acc[3] = { 0.0f, 0.0f, 0.0f };

    for (int u = lane; u < n_units; u += 32) {
        const uint8_t* wb = w_row + (size_t)u * 34u;
        const float wd = rad_ggml_f16_to_f32(rad_ggml_ld_u16(wb));
        int32_t wq[8];
        #pragma unroll
        for (int g = 0; g < 8; ++g) wq[g] = (int32_t)rad_ggml_ld_u32(wb + 2 + 4 * g);

        for (int m = 0; m < M; ++m) {
            const uint16_t* ap = a + (int64_t)m * a_ld + (int64_t)u * 32;
            float xv[32];
            #pragma unroll
            for (int k = 0; k < 32; ++k) xv[k] = r3d_gg_bf2f(ap[k]);
            RadGgmlQ8_1 aq;
            rad_ggml_quantize_q8_1(xv, &aq);
            int32_t s = 0;
            #pragma unroll
            for (int g = 0; g < 8; ++g) s = rad_ggml_sdot4(wq[g], aq.q[g], s);
            acc[m] += (wd * aq.d) * r3d_gg_i2f_magic(s);
        }
    }

    for (int m = 0; m < M; ++m) {
        const float sum = wave_sum(acc[m]);
        if (lane == 0) r3d_gg_store<OUT_F32>(y, (int64_t)m * y_ld + n_row, sum);
    }
}

int r3d_gg_resolve(const RadArgs* a, const RadTensor& w, int64_t K, int* ty_out, size_t* rb_out) {
    const char* ts = rad_param_gets(a->p, a->n_p, "type", nullptr);
    const int ty = rad_ggml_type_from_name(ts);
    if (ty < 0 || !rad_ggml_uses_q8_1(ty)) return RAD_E_UNSUPPORTED;
    const int blk = rad_ggml_block_elems(ty);
    if (K <= 0 || K % blk) return RAD_E_SHAPE;
    if (w.dtype == RAD_F32) {
        *ty_out = RAD_GG_F32;
        *rb_out = (size_t)K * sizeof(float);
        return RAD_OK;
    }
    if (w.dtype != RAD_U8) return RAD_E_DTYPE;
    const size_t rb = (size_t)(K / blk) * (size_t)rad_ggml_block_bytes(ty);
    const int64_t w_last = w.shape[w.rank - 1];
    if (w_last != (int64_t)rb && w_last != K) return RAD_E_SHAPE;
    *ty_out = ty;
    *rb_out = rb;
    return RAD_OK;
}

int64_t r3d_gg_q8_scratch_bytes(int64_t a_rows, int64_t K) {
    if (a_rows <= 0 || K <= 0 || (K & 31) != 0) return 0;
    const int64_t raw = a_rows * (K >> 5) * (int64_t)sizeof(RadGgmlQ8_1);
    return (raw + 255) & ~255ll;
}

/* Wave32 decode GEMV for all 19 other GGUF block formats at 1 <= M <= 3 (8 output rows/block,
 * 1 Wave32 per output row; decodes each 32-value weight slab once and reuses across M rows). */
template <int T, bool OUT_F32>
__global__ void __launch_bounds__(256)
r3d_gg_gemv_all_kernel(const uint16_t* __restrict__ a, int64_t a_ld,
                       const uint8_t* __restrict__ w_base, size_t rb,
                       void* __restrict__ y, int64_t y_ld,
                       int M, int N, int K) {
    const int warp = (int)threadIdx.x >> 5;
    const int lane = (int)threadIdx.x & 31;
    const int n = (int)blockIdx.x * 8 + warp;
    if (n >= N) return;

    const uint8_t* wrow = w_base + (size_t)n * rb;
    const int n_units = K >> 5;
    float acc[3] = { 0.0f, 0.0f, 0.0f };

    for (int u = lane; u < n_units; u += 32) {
        float w[32];
        rad_ggml_decode32<T>(wrow, u, w);
        const int k0 = u << 5;
        for (int m = 0; m < M; ++m) {
            const uint16_t* ap = a + (int64_t)m * a_ld + k0;
            float s = 0.0f;
            #pragma unroll
            for (int j = 0; j < 32; ++j) s += w[j] * r3d_gg_bf2f(ap[j]);
            acc[m] += s;
        }
    }

    for (int m = 0; m < M; ++m) {
        float v = acc[m];
        v += __shfl_xor(v, 16, 32);
        v += __shfl_xor(v, 8, 32);
        v += __shfl_xor(v, 4, 32);
        v += __shfl_xor(v, 2, 32);
        v += __shfl_xor(v, 1, 32);
        if (lane == 0) r3d_gg_store<OUT_F32>(y, (int64_t)m * y_ld + n, v);
    }
}

template <bool OUT_F32, bool MOE>
int r3d_gg_dispatch(int ty, hipStream_t stream,
                    const uint16_t* a, void* scratch, int64_t scratch_bytes,
                    int64_t a_ld, int64_t a_rows,
                    const uint8_t* w_base, const uint8_t* const* wtab,
                    size_t rb, size_t w_es,
                    const int32_t* sorted_tok, const int32_t* expert_off,
                    int top_k, int sorted_a,
                    void* y, int64_t y_ld,
                    int M, int N, int K, int n_expert) {
    if constexpr (!MOE) {
        if (ty == RAD_GG_Q8_0 && M >= 1 && M <= 3) {
            const dim3 grid((unsigned)((N + 7) / 8), 1u, 1u);
            r3d_gg_q80_dpp_kernel<OUT_F32><<<grid, 256, 0, stream>>>(
                a, a_ld, w_base, rb, y, y_ld, M, N, K);
            return RAD_OK;
        }
        if (M >= 1 && M <= 3) {
            const dim3 grid((unsigned)((N + 7) / 8), 1u, 1u);
#define R3D_GG_GEMV_CASE(ENUM) \
    case ENUM: \
        r3d_gg_gemv_all_kernel<ENUM, OUT_F32><<<grid, 256, 0, stream>>>( \
            a, a_ld, w_base, rb, y, y_ld, M, N, K); \
        return RAD_OK;
            switch (ty) {
                R3D_GG_GEMV_CASE(RAD_GG_Q4_0)
                R3D_GG_GEMV_CASE(RAD_GG_Q4_1)
                R3D_GG_GEMV_CASE(RAD_GG_Q5_0)
                R3D_GG_GEMV_CASE(RAD_GG_Q5_1)
                R3D_GG_GEMV_CASE(RAD_GG_IQ4_NL)
                R3D_GG_GEMV_CASE(RAD_GG_Q2_K)
                R3D_GG_GEMV_CASE(RAD_GG_Q3_K)
                R3D_GG_GEMV_CASE(RAD_GG_Q4_K)
                R3D_GG_GEMV_CASE(RAD_GG_Q5_K)
                R3D_GG_GEMV_CASE(RAD_GG_Q6_K)
                R3D_GG_GEMV_CASE(RAD_GG_IQ4_XS)
                R3D_GG_GEMV_CASE(RAD_GG_IQ2_XXS)
                R3D_GG_GEMV_CASE(RAD_GG_IQ2_XS)
                R3D_GG_GEMV_CASE(RAD_GG_IQ2_S)
                R3D_GG_GEMV_CASE(RAD_GG_IQ3_XXS)
                R3D_GG_GEMV_CASE(RAD_GG_IQ3_S)
                R3D_GG_GEMV_CASE(RAD_GG_IQ1_S)
                R3D_GG_GEMV_CASE(RAD_GG_IQ1_M)
                R3D_GG_GEMV_CASE(RAD_GG_F32)
                default: return RAD_E_UNSUPPORTED;
            }
#undef R3D_GG_GEMV_CASE
        }
        if (M >= 4 && M <= 16) {
            const dim3 grid((unsigned)((N + 63) / 64), 1u, 1u);
#define R3D_GG_M16_CASE(ENUM) \
    case ENUM: \
        r3d_gg_wmma_i8_m16_kernel<ENUM, OUT_F32><<<grid, 256, 0, stream>>>( \
            a, a_ld, w_base, rb, y, y_ld, M, N, K); \
        return RAD_OK;
            switch (ty) {
                R3D_GG_M16_CASE(RAD_GG_Q4_0)
                R3D_GG_M16_CASE(RAD_GG_Q4_1)
                R3D_GG_M16_CASE(RAD_GG_Q5_0)
                R3D_GG_M16_CASE(RAD_GG_Q5_1)
                R3D_GG_M16_CASE(RAD_GG_Q8_0)
                R3D_GG_M16_CASE(RAD_GG_IQ4_NL)
                R3D_GG_M16_CASE(RAD_GG_Q2_K)
                R3D_GG_M16_CASE(RAD_GG_Q3_K)
                R3D_GG_M16_CASE(RAD_GG_Q4_K)
                R3D_GG_M16_CASE(RAD_GG_Q5_K)
                R3D_GG_M16_CASE(RAD_GG_Q6_K)
                R3D_GG_M16_CASE(RAD_GG_IQ4_XS)
                R3D_GG_M16_CASE(RAD_GG_IQ2_XXS)
                R3D_GG_M16_CASE(RAD_GG_IQ2_XS)
                R3D_GG_M16_CASE(RAD_GG_IQ2_S)
                R3D_GG_M16_CASE(RAD_GG_IQ3_XXS)
                R3D_GG_M16_CASE(RAD_GG_IQ3_S)
                R3D_GG_M16_CASE(RAD_GG_IQ1_S)
                R3D_GG_M16_CASE(RAD_GG_IQ1_M)
                R3D_GG_M16_CASE(RAD_GG_F32)
                default: return RAD_E_UNSUPPORTED;
            }
#undef R3D_GG_M16_CASE
        }
    }
    const RadGgmlQ8_1* a_q8 = nullptr;
    const int64_t need = r3d_gg_q8_scratch_bytes(a_rows, K);
    if (scratch && scratch_bytes >= need && need > 0 && (MOE || N > 64)) {
        const int n_units = K >> 5;
        const int64_t total_slabs = a_rows * (int64_t)n_units;
        const unsigned qgrid = (unsigned)((total_slabs + 63) / 64);
        auto* qbuf = reinterpret_cast<RadGgmlQ8_1*>(scratch);
        r3d_gg_quant_a_q8_kernel<<<qgrid, 256, 0, stream>>>(a, a_ld, a_rows, n_units, qbuf);
        a_q8 = qbuf;
    }
    const dim3 grid((unsigned)((N + 63) / 64),
                    MOE ? (unsigned)n_expert : (unsigned)((M + 63) / 64), 1u);
#define R3D_GG_CASE(ENUM) \
    case ENUM: \
        r3d_gg_wmma_i8_kernel<ENUM, OUT_F32, MOE><<<grid, 256, 0, stream>>>( \
            a, a_q8, a_ld, a_rows, w_base, wtab, rb, w_es, sorted_tok, expert_off, top_k, sorted_a, \
            y, y_ld, M, N, K); \
        return RAD_OK;
    switch (ty) {
        R3D_GG_CASE(RAD_GG_Q4_0)
        R3D_GG_CASE(RAD_GG_Q4_1)
        R3D_GG_CASE(RAD_GG_Q5_0)
        R3D_GG_CASE(RAD_GG_Q5_1)
        R3D_GG_CASE(RAD_GG_Q8_0)
        R3D_GG_CASE(RAD_GG_IQ4_NL)
        R3D_GG_CASE(RAD_GG_Q2_K)
        R3D_GG_CASE(RAD_GG_Q3_K)
        R3D_GG_CASE(RAD_GG_Q4_K)
        R3D_GG_CASE(RAD_GG_Q5_K)
        R3D_GG_CASE(RAD_GG_Q6_K)
        R3D_GG_CASE(RAD_GG_IQ4_XS)
        R3D_GG_CASE(RAD_GG_IQ2_XXS)
        R3D_GG_CASE(RAD_GG_IQ2_XS)
        R3D_GG_CASE(RAD_GG_IQ2_S)
        R3D_GG_CASE(RAD_GG_IQ3_XXS)
        R3D_GG_CASE(RAD_GG_IQ3_S)
        R3D_GG_CASE(RAD_GG_IQ1_S)
        R3D_GG_CASE(RAD_GG_IQ1_M)
        R3D_GG_CASE(RAD_GG_F32)
        default: return RAD_E_UNSUPPORTED;
    }
#undef R3D_GG_CASE
}

int r3d_gg_gemm_impl(const RadArgs* a, RadStream s, const char* nk, const char* kk, bool out_f32) {
    if (!a || a->n_t < 3) return RAD_E_INVAL;
    const RadTensor &A = a->t[0], &W = a->t[1], &Y = a->t[2];
    const int64_t N = rad_param_geti(a->p, a->n_p, nk, 0);
    const int64_t K = rad_param_geti(a->p, a->n_p, kk, 0);
    if (N <= 0 || K <= 0 || A.rank != 2 || W.rank != 2 || Y.rank != 2 ||
        A.shape[1] != K || W.shape[0] < N || Y.shape[1] != N || A.shape[0] != Y.shape[0])
        return RAD_E_SHAPE;
    const int64_t M = A.shape[0];
    if (M <= 0) return RAD_OK;
    if (A.dtype != RAD_BF16 || Y.dtype != (out_f32 ? RAD_F32 : RAD_BF16)) return RAD_E_DTYPE;

    int ty = -1;
    size_t rb = 0;
    const int rc = r3d_gg_resolve(a, W, K, &ty, &rb);
    if (rc < 0) return rc;

    const int64_t a_ld = A.stride[0] > 0 ? A.stride[0] : K;
    const int64_t y_ld = Y.stride[0] > 0 ? Y.stride[0] : N;
    const hipStream_t stream = (hipStream_t)s;

    if (out_f32) {
        return r3d_gg_dispatch<true, false>(ty, stream,
            (const uint16_t*)A.data, a->scratch, a->scratch_bytes, a_ld, M,
            (const uint8_t*)W.data, nullptr, rb, 0,
            nullptr, nullptr, 1, 0, Y.data, y_ld, (int)M, (int)N, (int)K, 1);
    }
    return r3d_gg_dispatch<false, false>(ty, stream,
        (const uint16_t*)A.data, a->scratch, a->scratch_bytes, a_ld, M,
        (const uint8_t*)W.data, nullptr, rb, 0,
        nullptr, nullptr, 1, 0, Y.data, y_ld, (int)M, (int)N, (int)K, 1);
}

}  // namespace

extern "C" int64_t r3d_rad_gemm_nt_ggml_wmma_scratch(const RadArgs* a) {
    if (!a) return 0;
    const bool has_t = (a->t && a->n_t >= 1 && a->t[0].rank >= 2);
    const int64_t M = has_t ? a->t[0].shape[0] : rad_param_geti(a->p, a->n_p, "M", 0);
    if (M <= 16) return 0;
    const int64_t K = rad_param_geti(a->p, a->n_p, "K", has_t ? a->t[0].shape[1] : 0);
    return r3d_gg_q8_scratch_bytes(M, K);
}

extern "C" int64_t r3d_rad_logits_gemm_ggml_wmma_scratch(const RadArgs* a) {
    if (!a) return 0;
    const bool has_t = (a->t && a->n_t >= 1 && a->t[0].rank >= 2);
    const int64_t M = has_t ? a->t[0].shape[0] : rad_param_geti(a->p, a->n_p, "M", 0);
    if (M <= 16) return 0;
    const int64_t K = rad_param_geti(a->p, a->n_p, "n_embd", has_t ? a->t[0].shape[1] : 0);
    return r3d_gg_q8_scratch_bytes(M, K);
}

extern "C" int64_t r3d_rad_moe_gemm_ggml_wmma_scratch(const RadArgs* a) {
    if (!a) return 0;
    const bool has_t = (a->t && a->n_t >= 1 && a->t[0].rank >= 2);
    const int64_t rows = has_t ? a->t[0].shape[0] : rad_param_geti(a->p, a->n_p, "M", 0);
    const int64_t K = rad_param_geti(a->p, a->n_p, "K", has_t ? a->t[0].shape[1] : 0);
    return r3d_gg_q8_scratch_bytes(rows, K);
}

extern "C" int r3d_rad_gemm_nt_ggml_wmma(const RadArgs* a, RadStream s) {
    return r3d_gg_gemm_impl(a, s, "N", "K", false);
}

extern "C" int r3d_rad_logits_gemm_ggml_wmma(const RadArgs* a, RadStream s) {
    return r3d_gg_gemm_impl(a, s, "n_vocab", "n_embd", true);
}

extern "C" int r3d_rad_moe_gemm_ggml_wmma(const RadArgs* a, RadStream s) {
    if (!a || a->n_t < 5) return RAD_E_INVAL;
    const RadTensor &A = a->t[0], &W = a->t[1], &sorted = a->t[2], &off = a->t[3], &Y = a->t[4];
    const int64_t N = rad_param_geti(a->p, a->n_p, "N", 0);
    const int64_t K = rad_param_geti(a->p, a->n_p, "K", 0);
    const int64_t ne = rad_param_geti(a->p, a->n_p, "n_expert", 0);
    const int64_t top_k = rad_param_geti(a->p, a->n_p, "top_k", 0);
    const char* ord = rad_param_gets(a->p, a->n_p, "a_order", "token");
    const int sorted_a = (ord && !std::strcmp(ord, "sorted")) ? 1 : 0;
    if (N <= 0 || K <= 0 || ne <= 0 || top_k <= 0 || A.rank != 2 || A.shape[1] != K ||
        Y.rank != 2 || Y.shape[1] != N || W.rank != 3 || W.shape[0] < ne || W.shape[1] != N)
        return RAD_E_SHAPE;
    if (A.dtype != RAD_BF16 || Y.dtype != RAD_BF16 || sorted.dtype != RAD_I32 ||
        off.dtype != RAD_I32)
        return RAD_E_DTYPE;

    int ty = -1;
    size_t rb = 0;
    const int rc = r3d_gg_resolve(a, W, K, &ty, &rb);
    if (rc < 0) return rc;

    const int64_t T = Y.shape[0];
    if (T <= 0) return RAD_OK;
    const int64_t a_ld = A.stride[0] > 0 ? A.stride[0] : K;
    const int64_t y_ld = Y.stride[0] > 0 ? Y.stride[0] : N;
    const bool is_wtab = (W.stride[0] == 0);
    const uint8_t* w_base = is_wtab ? nullptr : (const uint8_t*)W.data;
    const uint8_t* const* wtab = is_wtab ? (const uint8_t* const*)W.data : nullptr;
    const size_t w_es = is_wtab ? 0 : (size_t)N * rb;
    const hipStream_t stream = (hipStream_t)s;

    return r3d_gg_dispatch<false, true>(ty, stream,
        (const uint16_t*)A.data, a->scratch, a->scratch_bytes, a_ld, A.shape[0],
        w_base, wtab, rb, w_es,
        (const int32_t*)sorted.data, (const int32_t*)off.data, (int)top_k, sorted_a,
        Y.data, y_ld, (int)T, (int)N, (int)K, (int)ne);
}
