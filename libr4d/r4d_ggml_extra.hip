// SPDX-License-Identifier: Apache-2.0
/* r4d_ggml_extra.hip -- RDNA4 (gfx12) Wave32 kernels for the 12 GGUF block formats not covered by
 * r4d_ds41_ggml.hip:
 *   256-value: q2_K, q3_K, q4_K, iq4_xs, iq2_xs, iq2_s, iq3_s, iq1_m
 *   32-value:  q4_0, q4_1, q5_0, q5_1
 *
 * Serves gemm_nt_ggml, logits_gemm_ggml, moe_gemm_ggml, and embed_lookup_ggml:
 *   - M <= 16 decode: 1 Wave32 per output row (8 rows/block), decoding each 32-value weight slab
 *     once via kernelcommon/rad_ggml_decode.h and reusing across up to 8 activation rows per pass.
 *   - M > 16 prefill: 64x64 output tile per 256-thread block, dequantising each 32-value weight
 *     slab into LDS once and reusing across 64 activation rows (4x4 register accumulators).
 *   - embed_lookup_ggml: 1 block (256 threads) per token, dequantising 32-value slabs times `mult`.
 */
#include "r4d.h"
#include "r4d_args.h"
#include "r4d_plugin.h"
#include "rad_ggml_decode.h"

#include <cstdint>
#include <cstring>

namespace {

__device__ __forceinline__ float r4d_gex_bf2f(uint16_t b) {
    return __uint_as_float((uint32_t)b << 16);
}

__device__ __forceinline__ uint16_t r4d_gex_f2bf(float f) {
    uint32_t u = __float_as_uint(f);
    if ((u & 0x7fffffffu) > 0x7f800000u) return (uint16_t)((u >> 16) | 0x0040u);
    u += 0x7fffu + ((u >> 16) & 1u);
    return (uint16_t)(u >> 16);
}

template <bool OUT_F32>
__device__ __forceinline__ void r4d_gex_store(void* y_ptr, int64_t off, float v) {
    if constexpr (OUT_F32) ((float*)y_ptr)[off] = v;
    else                   ((uint16_t*)y_ptr)[off] = r4d_gex_f2bf(v);
}

__device__ __forceinline__ const uint8_t* r4d_gex_expert_ptr(const uint8_t* w_base,
                                                             const uint8_t* const* wtab,
                                                             int e, size_t w_es) {
    return wtab ? wtab[e] : (w_base + (size_t)e * w_es);
}

/* Wave32 decode / small-batch GEMV (M <= 16, 8 output rows/block, 1 Wave32 per output row). */
template <int T, bool OUT_F32, bool MOE>
__global__ void __launch_bounds__(256)
r4d_gex_gemv_kernel(const uint16_t* __restrict__ a, int64_t a_ld, int64_t a_rows,
                    const uint8_t* __restrict__ w_base, const uint8_t* const* __restrict__ wtab,
                    size_t rb, size_t w_es,
                    const int32_t* __restrict__ sorted_tok,
                    const int32_t* __restrict__ expert_off,
                    int top_k, int sorted_a,
                    void* __restrict__ y, int64_t y_ld,
                    int M, int N, int K) {
    const int warp = (int)threadIdx.x >> 5; /* 0..7 */
    const int lane = (int)threadIdx.x & 31;
    const int n = (int)blockIdx.x * 8 + warp;
    if (n >= N) return;

    int row_start = 0, row_end = M;
    const uint8_t* cur_w = w_base;
    if constexpr (MOE) {
        const int e = (int)blockIdx.y;
        row_start = expert_off[e];
        row_end   = expert_off[e + 1];
        if (row_start >= row_end) return;
        cur_w = r4d_gex_expert_ptr(w_base, wtab, e, w_es);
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
        for (int u = lane; u < n_units; u += 32) {
            float w[32];
            rad_ggml_decode32<T>(wrow, u, w);
            const int k0 = u << 5;
            for (int r = 0; r < cnt; ++r) {
                if (arow[r] < 0) continue;
                const uint16_t* ap = a + arow[r] * a_ld + k0;
                float s = 0.0f;
                #pragma unroll
                for (int j = 0; j < 32; ++j) s += w[j] * r4d_gex_bf2f(ap[j]);
                acc[r] += s;
            }
        }

        for (int r = 0; r < cnt; ++r) {
            float v = acc[r];
            v += __shfl_xor(v, 16, 32);
            v += __shfl_xor(v, 8, 32);
            v += __shfl_xor(v, 4, 32);
            v += __shfl_xor(v, 2, 32);
            v += __shfl_xor(v, 1, 32);
            if (lane == 0) {
                r4d_gex_store<OUT_F32>(y, (int64_t)(m0 + r) * y_ld + n,
                                       arow[r] >= 0 ? v : 0.0f);
            }
        }
    }
}

/* LDS-tiled prefill GEMM (M > 16): 64x64 output tile per 256-thread block (16x16 threads, 4x4
 * register tile each). Each 32-value K-slab is dequantised into LDS once by 64 threads and reused
 * across all 64 activation rows. */
template <int T, bool OUT_F32, bool MOE>
__global__ void __launch_bounds__(256)
r4d_gex_tiled_kernel(const uint16_t* __restrict__ a, int64_t a_ld, int64_t a_rows,
                     const uint8_t* __restrict__ w_base, const uint8_t* const* __restrict__ wtab,
                     size_t rb, size_t w_es,
                     const int32_t* __restrict__ sorted_tok,
                     const int32_t* __restrict__ expert_off,
                     int top_k, int sorted_a,
                     void* __restrict__ y, int64_t y_ld,
                     int M, int N, int K) {
    const int tid = (int)threadIdx.x;
    const int ty  = tid >> 4;  /* 0..15 -> 4 M rows */
    const int tx  = tid & 15;  /* 0..15 -> 4 N cols */

    int row_start = 0, row_end = M;
    const uint8_t* cur_w = w_base;
    int m_tile_base = (int)blockIdx.y * 64;
    if constexpr (MOE) {
        const int e = (int)blockIdx.y;
        row_start = expert_off[e];
        row_end   = expert_off[e + 1];
        if (row_start >= row_end) return;
        cur_w = r4d_gex_expert_ptr(w_base, wtab, e, w_es);
        m_tile_base = row_start;
    }

    const int n0 = (int)blockIdx.x * 64;
    const int n_units = K >> 5;

    __shared__ float   smem_a[64][33];
    __shared__ float   smem_w[64][33];
    __shared__ int64_t smem_arow[64];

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

        float acc[4][4];
        #pragma unroll
        for (int i = 0; i < 4; ++i)
            #pragma unroll
            for (int j = 0; j < 4; ++j) acc[i][j] = 0.0f;

        for (int u = 0; u < n_units; ++u) {
            const int k0 = u << 5;
            /* Threads 0..63 decode 64 weight rows; threads 64..255 load A (64x32 = 2048 bf16). */
            if (tid < 64) {
                if (n0 + tid < N) {
                    float wv[32];
                    rad_ggml_decode32<T>(cur_w + (size_t)(n0 + tid) * rb, u, wv);
                    #pragma unroll
                    for (int k = 0; k < 32; ++k) smem_w[tid][k] = wv[k];
                } else {
                    #pragma unroll
                    for (int k = 0; k < 32; ++k) smem_w[tid][k] = 0.0f;
                }
            }
            for (int idx = tid; idx < 64 * 32; idx += 256) {
                const int mr = idx >> 5;
                const int kk = idx & 31;
                const int64_t ar = smem_arow[mr];
                smem_a[mr][kk] = (ar >= 0) ? r4d_gex_bf2f(a[ar * a_ld + k0 + kk]) : 0.0f;
            }
            __syncthreads();

            for (int k = 0; k < 32; ++k) {
                float av[4], wv[4];
                #pragma unroll
                for (int i = 0; i < 4; ++i) av[i] = smem_a[ty * 4 + i][k];
                #pragma unroll
                for (int j = 0; j < 4; ++j) wv[j] = smem_w[tx * 4 + j][k];
                #pragma unroll
                for (int i = 0; i < 4; ++i)
                    #pragma unroll
                    for (int j = 0; j < 4; ++j)
                        acc[i][j] += av[i] * wv[j];
            }
            __syncthreads();
        }

        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int mr = ty * 4 + i;
            if (mr >= m_lim) continue;
            const bool valid = smem_arow[mr] >= 0;
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int nc = n0 + tx * 4 + j;
                if (nc < N) {
                    r4d_gex_store<OUT_F32>(y, (int64_t)(m0 + mr) * y_ld + nc,
                                           valid ? acc[i][j] : 0.0f);
                }
            }
        }
        __syncthreads();
    }
}

template <int T>
__global__ void __launch_bounds__(256)
r4d_gex_embed_kernel(const int32_t* __restrict__ ids, const uint8_t* __restrict__ tbl,
                     size_t rb, uint16_t* __restrict__ out, int64_t out_ld,
                     int M, int n_vocab, int n_embd, float mult) {
    const int tok = (int)blockIdx.x;
    if (tok >= M) return;
    const int id = ids[tok];
    const int n_units = n_embd >> 5;
    uint16_t* dst = out + (int64_t)tok * out_ld;

    if (id < 0 || id >= n_vocab) {
        for (int c = (int)threadIdx.x; c < n_embd; c += 256) dst[c] = 0u;
        return;
    }

    const uint8_t* row = tbl + (size_t)id * rb;
    for (int u = (int)threadIdx.x; u < n_units; u += 256) {
        float w[32];
        rad_ggml_decode32<T>(row, u, w);
        const int c0 = u << 5;
        #pragma unroll
        for (int j = 0; j < 32; ++j) dst[c0 + j] = r4d_gex_f2bf(w[j] * mult);
    }
}

int r4d_gex_resolve(const RadArgs* a, const RadTensor& w, int64_t K, int* ty_out, size_t* rb_out) {
    const char* ts = rad_param_gets(a->p, a->n_p, "type", nullptr);
    const int ty = rad_ggml_type_from_name(ts);
    if (ty < 0) return RAD_E_UNSUPPORTED;
    const int blk = rad_ggml_block_elems(ty);
    if (blk <= 0 || K <= 0 || (K % blk) != 0) return RAD_E_SHAPE;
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

template <bool OUT_F32, bool MOE>
int r4d_gex_dispatch(int ty, hipStream_t stream,
                     const uint16_t* a, int64_t a_ld, int64_t a_rows,
                     const uint8_t* w_base, const uint8_t* const* wtab,
                     size_t rb, size_t w_es,
                     const int32_t* sorted_tok, const int32_t* expert_off,
                     int top_k, int sorted_a,
                     void* y, int64_t y_ld,
                     int M, int N, int K, int n_expert) {
    const bool use_gemv = (M <= 16);
    const dim3 grid = use_gemv
        ? dim3((unsigned)((N + 7) / 8), MOE ? (unsigned)n_expert : 1u, 1u)
        : dim3((unsigned)((N + 63) / 64), MOE ? (unsigned)n_expert : (unsigned)((M + 63) / 64), 1u);

#define R4D_GEX_CASE(ENUM) \
    case ENUM: \
        if (use_gemv) { \
            r4d_gex_gemv_kernel<ENUM, OUT_F32, MOE><<<grid, 256, 0, stream>>>( \
                a, a_ld, a_rows, w_base, wtab, rb, w_es, sorted_tok, expert_off, top_k, sorted_a, \
                y, y_ld, M, N, K); \
        } else { \
            r4d_gex_tiled_kernel<ENUM, OUT_F32, MOE><<<grid, 256, 0, stream>>>( \
                a, a_ld, a_rows, w_base, wtab, rb, w_es, sorted_tok, expert_off, top_k, sorted_a, \
                y, y_ld, M, N, K); \
        } \
        return hipGetLastError() == hipSuccess ? RAD_OK : RAD_E_DEVICE;

    switch (ty) {
        R4D_GEX_CASE(RAD_GG_Q4_0)
        R4D_GEX_CASE(RAD_GG_Q4_1)
        R4D_GEX_CASE(RAD_GG_Q5_0)
        R4D_GEX_CASE(RAD_GG_Q5_1)
        R4D_GEX_CASE(RAD_GG_Q2_K)
        R4D_GEX_CASE(RAD_GG_Q3_K)
        R4D_GEX_CASE(RAD_GG_Q4_K)
        R4D_GEX_CASE(RAD_GG_IQ4_XS)
        R4D_GEX_CASE(RAD_GG_IQ2_XS)
        R4D_GEX_CASE(RAD_GG_IQ2_S)
        R4D_GEX_CASE(RAD_GG_IQ3_S)
        R4D_GEX_CASE(RAD_GG_IQ1_M)
        R4D_GEX_CASE(RAD_GG_F32)
        default: return RAD_E_UNSUPPORTED;
    }
#undef R4D_GEX_CASE
}

int r4d_gex_gemm_impl(const RadArgs* a, RadStream s, const char* nk, const char* kk, bool out_f32) {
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
    const int rc = r4d_gex_resolve(a, W, K, &ty, &rb);
    if (rc < 0) return rc;

    const int64_t a_ld = A.stride[0] > 0 ? A.stride[0] : K;
    const int64_t y_ld = Y.stride[0] > 0 ? Y.stride[0] : N;
    const hipStream_t stream = (hipStream_t)s;

    if (out_f32) {
        return r4d_gex_dispatch<true, false>(ty, stream,
            (const uint16_t*)A.data, a_ld, M, (const uint8_t*)W.data, nullptr, rb, 0,
            nullptr, nullptr, 1, 0, Y.data, y_ld, (int)M, (int)N, (int)K, 1);
    }
    return r4d_gex_dispatch<false, false>(ty, stream,
        (const uint16_t*)A.data, a_ld, M, (const uint8_t*)W.data, nullptr, rb, 0,
        nullptr, nullptr, 1, 0, Y.data, y_ld, (int)M, (int)N, (int)K, 1);
}

}  // namespace

extern "C" int r4d_rad_gemm_nt_ggml_extra(const RadArgs* a, RadStream s) {
    return r4d_gex_gemm_impl(a, s, "N", "K", false);
}

extern "C" int r4d_rad_logits_gemm_ggml_extra(const RadArgs* a, RadStream s) {
    return r4d_gex_gemm_impl(a, s, "n_vocab", "n_embd", true);
}

extern "C" int r4d_rad_moe_gemm_ggml_extra(const RadArgs* a, RadStream s) {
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
    const int rc = r4d_gex_resolve(a, W, K, &ty, &rb);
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

    return r4d_gex_dispatch<false, true>(ty, stream,
        (const uint16_t*)A.data, a_ld, A.shape[0],
        w_base, wtab, rb, w_es,
        (const int32_t*)sorted.data, (const int32_t*)off.data, (int)top_k, sorted_a,
        Y.data, y_ld, (int)T, (int)N, (int)K, (int)ne);
}

extern "C" int r4d_rad_embed_lookup_ggml_extra(const RadArgs* a, RadStream s) {
    if (!a || a->n_t < 3) return RAD_E_INVAL;
    const RadTensor &IDS = a->t[0], &TBL = a->t[1], &OUT = a->t[2];
    const int64_t n_vocab = rad_param_geti(a->p, a->n_p, "n_vocab", TBL.rank >= 2 ? TBL.shape[0] : 0);
    const int64_t n_embd  = rad_param_geti(a->p, a->n_p, "n_embd",  OUT.rank >= 2 ? OUT.shape[1] : 0);
    const float mult      = (float)rad_param_getf(a->p, a->n_p, "mult", 1.0);
    if (IDS.dtype != RAD_I32 || OUT.dtype != RAD_BF16) return RAD_E_DTYPE;
    if (n_vocab <= 0 || n_embd <= 0 || OUT.rank != 2 || OUT.shape[1] != n_embd || TBL.rank != 2)
        return RAD_E_SHAPE;
    const int64_t M = OUT.shape[0];
    if (M <= 0) return RAD_OK;

    int ty = -1;
    size_t rb = 0;
    const int rc = r4d_gex_resolve(a, TBL, n_embd, &ty, &rb);
    if (rc < 0) return rc;

    const int64_t out_ld = OUT.stride[0] > 0 ? OUT.stride[0] : n_embd;
    const hipStream_t stream = (hipStream_t)s;

#define R4D_GEX_EMB_CASE(ENUM) \
    case ENUM: \
        r4d_gex_embed_kernel<ENUM><<<(unsigned)M, 256, 0, stream>>>( \
            (const int32_t*)IDS.data, (const uint8_t*)TBL.data, rb, (uint16_t*)OUT.data, \
            out_ld, (int)M, (int)n_vocab, (int)n_embd, mult); \
        return hipGetLastError() == hipSuccess ? RAD_OK : RAD_E_DEVICE;

    switch (ty) {
        R4D_GEX_EMB_CASE(RAD_GG_Q4_0)
        R4D_GEX_EMB_CASE(RAD_GG_Q4_1)
        R4D_GEX_EMB_CASE(RAD_GG_Q5_0)
        R4D_GEX_EMB_CASE(RAD_GG_Q5_1)
        R4D_GEX_EMB_CASE(RAD_GG_Q2_K)
        R4D_GEX_EMB_CASE(RAD_GG_Q3_K)
        R4D_GEX_EMB_CASE(RAD_GG_Q4_K)
        R4D_GEX_EMB_CASE(RAD_GG_IQ4_XS)
        R4D_GEX_EMB_CASE(RAD_GG_IQ2_XS)
        R4D_GEX_EMB_CASE(RAD_GG_IQ2_S)
        R4D_GEX_EMB_CASE(RAD_GG_IQ3_S)
        R4D_GEX_EMB_CASE(RAD_GG_IQ1_M)
        R4D_GEX_EMB_CASE(RAD_GG_F32)
        default: return RAD_E_UNSUPPORTED;
    }
#undef R4D_GEX_EMB_CASE
}
