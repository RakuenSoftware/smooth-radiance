// SPDX-License-Identifier: Apache-2.0
/* cdna_ggml_mfma.hip -- CDNA1 (gfx908, MI100) hardware mfma_i8 prefill kernels for gemm_nt_ggml,
 * logits_gemm_ggml, and moe_gemm_ggml over all 12 integer-code GGUF block formats.
 *
 * 256 threads = 4 wave64s (2x2 grid), each wave64 computes a 32x32 output tile (2x2 MFMA 16x16x16
 * tiles) = 64x64 output tile per workgroup using __builtin_amdgcn_mfma_i32_16x16x16i8 on Q8_1
 * activations and unpacked RadGgmlW32Q8 weights.
 */
#include "cdna_plugin.h"
#include "cdna_common.h"
#include "rad_ggml_decode.h"

#include <cstdint>
#include <cstring>

namespace {

__device__ __forceinline__ float cdna_gg_bf2f(uint16_t b) {
    return __uint_as_float((uint32_t)b << 16);
}

__device__ __forceinline__ uint16_t cdna_gg_f2bf(float f) {
    uint32_t u = __float_as_uint(f);
    if ((u & 0x7fffffffu) > 0x7f800000u) return (uint16_t)((u >> 16) | 0x0040u);
    u += 0x7fffu + ((u >> 16) & 1u);
    return (uint16_t)(u >> 16);
}

template <bool OUT_F32>
__device__ __forceinline__ void cdna_gg_store(void* y_ptr, int64_t off, float v) {
    if constexpr (OUT_F32) ((float*)y_ptr)[off] = v;
    else                   ((uint16_t*)y_ptr)[off] = cdna_gg_f2bf(v);
}

__device__ __forceinline__ const uint8_t* cdna_gg_expert_ptr(const uint8_t* w_base,
                                                             const uint8_t* const* wtab,
                                                             int e, size_t w_es) {
    return wtab ? wtab[e] : (w_base + (size_t)e * w_es);
}

template <int T, bool OUT_F32, bool MOE>
__global__ void __launch_bounds__(256)
cdna_gg_mfma_i8_kernel(const uint16_t* __restrict__ a, int64_t a_ld, int64_t a_rows,
                       const uint8_t* __restrict__ w_base, const uint8_t* const* __restrict__ wtab,
                       size_t rb, size_t w_es,
                       const int32_t* __restrict__ sorted_tok,
                       const int32_t* __restrict__ expert_off,
                       int top_k, int sorted_a,
                       void* __restrict__ y, int64_t y_ld,
                       int M, int N, int K) {
    const int tid  = (int)threadIdx.x;
    const int warp = tid >> 6;       /* 0..3 (wave64) */
    const int lane = tid & 63;
    const int r    = lane & 15;      /* 0..15 */
    const int g    = lane >> 4;      /* 0..3 -> 4 k-elements (i8x4) and 4 M rows */
    const int wy   = warp >> 1;      /* 0..1 -> 32 M rows (2x16) */
    const int wx   = warp & 1;       /* 0..1 -> 32 N cols (2x16) */

    int row_start = 0, row_end = M;
    const uint8_t* cur_w = w_base;
    int m_tile_base = (int)blockIdx.y * 64;
    if constexpr (MOE) {
        const int e = (int)blockIdx.y;
        row_start = expert_off[e];
        row_end   = expert_off[e + 1];
        if (row_start >= row_end) return;
        cur_w = cdna_gg_expert_ptr(w_base, wtab, e, w_es);
        m_tile_base = row_start;
    }

    const int n0 = (int)blockIdx.x * 64;
    const int n_units = K >> 5;

    __shared__ RadGgmlQ8_1  smem_a[64];
    __shared__ RadGgmlW32Q8 smem_w[64];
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
        __syncthreads();

        float acc[2][2][4];
        #pragma unroll
        for (int mt = 0; mt < 2; ++mt)
            #pragma unroll
            for (int nt = 0; nt < 2; ++nt)
                #pragma unroll
                for (int e = 0; e < 4; ++e) acc[mt][nt][e] = 0.0f;

        for (int u = 0; u < n_units; ++u) {
            if (tid < 64) {
                const int64_t ar = smem_arow[tid];
                if (ar >= 0) {
                    const uint16_t* ap = a + ar * a_ld + (int64_t)u * 32;
                    float xv[32];
                    #pragma unroll
                    for (int k = 0; k < 32; ++k) xv[k] = cdna_gg_bf2f(ap[k]);
                    rad_ggml_quantize_q8_1(xv, &smem_a[tid]);
                } else {
                    RadGgmlQ8_1 z{};
                    smem_a[tid] = z;
                }
            } else if (tid < 128) {
                const int wn = tid - 64;
                if (n0 + wn < N) {
                    rad_ggml_unpack_w32_q8<T>(cur_w + (size_t)(n0 + wn) * rb, u, &smem_w[wn]);
                } else {
                    RadGgmlW32Q8 z{};
                    smem_w[wn] = z;
                }
            }
            __syncthreads();

            const v4int z4 = v4int{ 0, 0, 0, 0 };
            #pragma unroll
            for (int mt = 0; mt < 2; ++mt) {
                const int m_base = wy * 32 + mt * 16;
                const int a0 = smem_a[m_base + r].q[g];
                const int a1 = smem_a[m_base + r].q[4 + g];
                #pragma unroll
                for (int nt = 0; nt < 2; ++nt) {
                    const int wn_col = wx * 32 + nt * 16 + r;
                    const RadGgmlW32Q8 w_reg = smem_w[wn_col];
                    const v4int d0 = mfma_i8(a0, w_reg.q[g], z4);
                    const v4int d1 = mfma_i8(a1, w_reg.q[4 + g], z4);
                    #pragma unroll
                    for (int e = 0; e < 4; ++e) {
                        const int mr = m_base + 4 * g + e;
                        const float ad  = smem_a[mr].d;
                        const float as0 = smem_a[mr].s0;
                        const float as1 = smem_a[mr].s1;
                        acc[mt][nt][e] += (w_reg.d0 * ad) * (float)d0[e] + w_reg.m0 * as0 +
                                          (w_reg.d1 * ad) * (float)d1[e] + w_reg.m1 * as1;
                    }
                }
            }
            __syncthreads();
        }

        #pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
            const int nc = n0 + wx * 32 + nt * 16 + r;
            if (nc < N) {
                #pragma unroll
                for (int mt = 0; mt < 2; ++mt) {
                    const int m_base = wy * 32 + mt * 16;
                    #pragma unroll
                    for (int e = 0; e < 4; ++e) {
                        const int mr = m_base + 4 * g + e;
                        if (mr < m_lim) {
                            const bool valid = smem_arow[mr] >= 0;
                            cdna_gg_store<OUT_F32>(y, (int64_t)(m0 + mr) * y_ld + nc,
                                                   valid ? acc[mt][nt][e] : 0.0f);
                        }
                    }
                }
            }
        }
        __syncthreads();
    }
}

int cdna_gg_resolve(const RadArgs* a, const RadTensor& w, int64_t K, int* ty_out, size_t* rb_out) {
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

/* Wave64 decode / small-batch GEMV for M <= 16 (4 output rows/block, 1 Wave64 per output row;
 * decodes each 32-value weight slab once and reuses across up to 8 activation rows per pass). */
template <int T, bool OUT_F32, bool MOE>
__global__ void __launch_bounds__(256)
cdna_gg_gemv_kernel(const uint16_t* __restrict__ a, int64_t a_ld, int64_t a_rows,
                    const uint8_t* __restrict__ w_base, const uint8_t* const* __restrict__ wtab,
                    size_t rb, size_t w_es,
                    const int32_t* __restrict__ sorted_tok,
                    const int32_t* __restrict__ expert_off,
                    int top_k, int sorted_a,
                    void* __restrict__ y, int64_t y_ld,
                    int M, int N, int K) {
    const int warp = (int)threadIdx.x >> 6;  /* 0..3 */
    const int lane = (int)threadIdx.x & 63;
    const int n = (int)blockIdx.x * 4 + warp;
    if (n >= N) return;

    int row_start = 0, row_end = M;
    const uint8_t* cur_w = w_base;
    if constexpr (MOE) {
        const int e = (int)blockIdx.y;
        row_start = expert_off[e];
        row_end   = expert_off[e + 1];
        if (row_start >= row_end) return;
        cur_w = cdna_gg_expert_ptr(w_base, wtab, e, w_es);
    }

    const uint8_t* wrow = cur_w + (size_t)n * rb;
    const int n_units = K >> 5;

    for (int m0 = row_start; m0 < row_end; m0 += 8) {
        const int cnt = (row_end - m0 < 8) ? (row_end - m0) : 8;
        int64_t arow[8];
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            if (r < cnt) {
                if constexpr (MOE) {
                    const int s = m0 + r;
                    const int32_t flat = sorted_tok[s];
                    int64_t ar = -1;
                    if (flat >= 0) {
                        ar = sorted_a ? (int64_t)s : (int64_t)(flat / top_k);
                        if (ar < 0 || ar >= a_rows) ar = -1;
                    }
                    arow[r] = ar;
                } else {
                    arow[r] = (int64_t)(m0 + r);
                }
            } else {
                arow[r] = -1;
            }
        }

        float acc[8] = { 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f };
        for (int u = lane; u < n_units; u += 64) {
            float w[32];
            rad_ggml_decode32<T>(wrow, u, w);
            const int k0 = u << 5;
            for (int r = 0; r < cnt; ++r) {
                if (arow[r] < 0) continue;
                const uint16_t* ap = a + arow[r] * a_ld + k0;
                float s = 0.0f;
                #pragma unroll
                for (int j = 0; j < 32; ++j) s += w[j] * cdna_gg_bf2f(ap[j]);
                acc[r] += s;
            }
        }

        for (int r = 0; r < cnt; ++r) {
            const float sum = wave_sum(acc[r]);
            if (lane == 0) {
                cdna_gg_store<OUT_F32>(y, (int64_t)(m0 + r) * y_ld + n,
                                       arow[r] >= 0 ? sum : 0.0f);
            }
        }
    }
}

template <bool OUT_F32, bool MOE>
int cdna_gg_dispatch(int ty, hipStream_t stream,
                     const uint16_t* a, int64_t a_ld, int64_t a_rows,
                     const uint8_t* w_base, const uint8_t* const* wtab,
                     size_t rb, size_t w_es,
                     const int32_t* sorted_tok, const int32_t* expert_off,
                     int top_k, int sorted_a,
                     void* y, int64_t y_ld,
                     int M, int N, int K, int n_expert) {
    if (M <= 16) {
        const dim3 grid((unsigned)((N + 3) / 4), MOE ? (unsigned)n_expert : 1u, 1u);
#define CDNA_GG_GEMV_CASE(ENUM) \
    case ENUM: \
        cdna_gg_gemv_kernel<ENUM, OUT_F32, MOE><<<grid, 256, 0, stream>>>( \
            a, a_ld, a_rows, w_base, wtab, rb, w_es, sorted_tok, expert_off, top_k, sorted_a, \
            y, y_ld, M, N, K); \
        return RAD_OK;
        switch (ty) {
            CDNA_GG_GEMV_CASE(RAD_GG_Q4_0)
            CDNA_GG_GEMV_CASE(RAD_GG_Q4_1)
            CDNA_GG_GEMV_CASE(RAD_GG_Q5_0)
            CDNA_GG_GEMV_CASE(RAD_GG_Q5_1)
            CDNA_GG_GEMV_CASE(RAD_GG_Q8_0)
            CDNA_GG_GEMV_CASE(RAD_GG_IQ4_NL)
            CDNA_GG_GEMV_CASE(RAD_GG_Q2_K)
            CDNA_GG_GEMV_CASE(RAD_GG_Q3_K)
            CDNA_GG_GEMV_CASE(RAD_GG_Q4_K)
            CDNA_GG_GEMV_CASE(RAD_GG_Q5_K)
            CDNA_GG_GEMV_CASE(RAD_GG_Q6_K)
            CDNA_GG_GEMV_CASE(RAD_GG_IQ4_XS)
            CDNA_GG_GEMV_CASE(RAD_GG_IQ2_XXS)
            CDNA_GG_GEMV_CASE(RAD_GG_IQ2_XS)
            CDNA_GG_GEMV_CASE(RAD_GG_IQ2_S)
            CDNA_GG_GEMV_CASE(RAD_GG_IQ3_XXS)
            CDNA_GG_GEMV_CASE(RAD_GG_IQ3_S)
            CDNA_GG_GEMV_CASE(RAD_GG_IQ1_S)
            CDNA_GG_GEMV_CASE(RAD_GG_IQ1_M)
            CDNA_GG_GEMV_CASE(RAD_GG_F32)
            default: return RAD_E_UNSUPPORTED;
        }
#undef CDNA_GG_GEMV_CASE
    }
    const dim3 grid((unsigned)((N + 63) / 64),
                    MOE ? (unsigned)n_expert : (unsigned)((M + 63) / 64), 1u);
#define CDNA_GG_CASE(ENUM) \
    case ENUM: \
        cdna_gg_mfma_i8_kernel<ENUM, OUT_F32, MOE><<<grid, 256, 0, stream>>>( \
            a, a_ld, a_rows, w_base, wtab, rb, w_es, sorted_tok, expert_off, top_k, sorted_a, \
            y, y_ld, M, N, K); \
        return RAD_OK;
    switch (ty) {
        CDNA_GG_CASE(RAD_GG_Q4_0)
        CDNA_GG_CASE(RAD_GG_Q4_1)
        CDNA_GG_CASE(RAD_GG_Q5_0)
        CDNA_GG_CASE(RAD_GG_Q5_1)
        CDNA_GG_CASE(RAD_GG_Q8_0)
        CDNA_GG_CASE(RAD_GG_IQ4_NL)
        CDNA_GG_CASE(RAD_GG_Q2_K)
        CDNA_GG_CASE(RAD_GG_Q3_K)
        CDNA_GG_CASE(RAD_GG_Q4_K)
        CDNA_GG_CASE(RAD_GG_Q5_K)
        CDNA_GG_CASE(RAD_GG_Q6_K)
        CDNA_GG_CASE(RAD_GG_IQ4_XS)
        CDNA_GG_CASE(RAD_GG_IQ2_XXS)
        CDNA_GG_CASE(RAD_GG_IQ2_XS)
        CDNA_GG_CASE(RAD_GG_IQ2_S)
        CDNA_GG_CASE(RAD_GG_IQ3_XXS)
        CDNA_GG_CASE(RAD_GG_IQ3_S)
        CDNA_GG_CASE(RAD_GG_IQ1_S)
        CDNA_GG_CASE(RAD_GG_IQ1_M)
        CDNA_GG_CASE(RAD_GG_F32)
        default: return RAD_E_UNSUPPORTED;
    }
#undef CDNA_GG_CASE
}

int cdna_gg_gemm_impl(const RadArgs* a, RadStream s, const char* nk, const char* kk, bool out_f32) {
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
    const int rc = cdna_gg_resolve(a, W, K, &ty, &rb);
    if (rc < 0) return rc;

    const int64_t a_ld = A.stride[0] > 0 ? A.stride[0] : K;
    const int64_t y_ld = Y.stride[0] > 0 ? Y.stride[0] : N;
    const hipStream_t stream = (hipStream_t)s;

    if (out_f32) {
        return cdna_gg_dispatch<true, false>(ty, stream,
            (const uint16_t*)A.data, a_ld, M, (const uint8_t*)W.data, nullptr, rb, 0,
            nullptr, nullptr, 1, 0, Y.data, y_ld, (int)M, (int)N, (int)K, 1);
    }
    return cdna_gg_dispatch<false, false>(ty, stream,
        (const uint16_t*)A.data, a_ld, M, (const uint8_t*)W.data, nullptr, rb, 0,
        nullptr, nullptr, 1, 0, Y.data, y_ld, (int)M, (int)N, (int)K, 1);
}

}  // namespace

extern "C" int cdna_rad_gemm_nt_ggml_mfma(const RadArgs* a, RadStream s) {
    return cdna_gg_gemm_impl(a, s, "N", "K", false);
}

extern "C" int cdna_rad_logits_gemm_ggml_mfma(const RadArgs* a, RadStream s) {
    return cdna_gg_gemm_impl(a, s, "n_vocab", "n_embd", true);
}

extern "C" int cdna_rad_moe_gemm_ggml_mfma(const RadArgs* a, RadStream s) {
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
    const int rc = cdna_gg_resolve(a, W, K, &ty, &rb);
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

    return cdna_gg_dispatch<false, true>(ty, stream,
        (const uint16_t*)A.data, a_ld, A.shape[0], w_base, wtab, rb, w_es,
        (const int32_t*)sorted.data, (const int32_t*)off.data, (int)top_k, sorted_a,
        Y.data, y_ld, (int)T, (int)N, (int)K, (int)ne);
}
