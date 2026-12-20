/* gen_ggml.hip -- portable AMD HIP + NVIDIA CUDA kernels for gemm_nt_ggml, moe_gemm_ggml,
 * logits_gemm_ggml, and embed_lookup_ggml over all 19 llama.cpp GGUF block formats + f32 logical.
 *
 * Uses kernelcommon/rad_ggml_decode.h for bit-exact 32-value slab decoding and hardware
 * sdot4/dp4a Q8_1 dot products across all integer-code GGUF formats (q4_0, q4_1, q5_0, q5_1,
 * q8_0, iq4_nl, q2_K, q3_K, q4_K, q5_K, q6_K, iq4_xs), plus exact f32 decode for I-quant lattice
 * formats (iq2_xxs, iq2_xs, iq2_s, iq3_xxs, iq3_s, iq1_s, iq1_m) and logical f32 operands.
 *
 * Portable across wave32 (RDNA2/3/3.5/4, NVIDIA CUDA) and wave64 (Vega20, CDNA).
 */
#include "gen_plugin.h"
#include "gen_common.h"
#include "rad_ggml_decode.h"

#include <cstdint>
#include <cstring>

namespace {

__device__ __forceinline__ float gen_gg_dot_w32_a32(const RadGgmlW32Q8& w, const RadGgmlQ8_1& a) {
    int32_t acc0 = 0, acc1 = 0;
    acc0 = rad_ggml_sdot4(w.q[0], a.q[0], acc0);
    acc0 = rad_ggml_sdot4(w.q[1], a.q[1], acc0);
    acc0 = rad_ggml_sdot4(w.q[2], a.q[2], acc0);
    acc0 = rad_ggml_sdot4(w.q[3], a.q[3], acc0);
    acc1 = rad_ggml_sdot4(w.q[4], a.q[4], acc1);
    acc1 = rad_ggml_sdot4(w.q[5], a.q[5], acc1);
    acc1 = rad_ggml_sdot4(w.q[6], a.q[6], acc1);
    acc1 = rad_ggml_sdot4(w.q[7], a.q[7], acc1);
    return (w.d0 * a.d) * (float)acc0 + w.m0 * a.s0 +
           (w.d1 * a.d) * (float)acc1 + w.m1 * a.s1;
}

template <bool OUT_F32>
__device__ __forceinline__ void gen_gg_store(void* y_ptr, int64_t off, float v) {
    if constexpr (OUT_F32) ((float*)y_ptr)[off] = v;
    else                   ((uint16_t*)y_ptr)[off] = gen_f2bf(v);
}

/* Resolve an expert's weight base pointer: stacked (w_es > 0) or device pointer table (wtab). */
__device__ __forceinline__ const uint8_t* gen_gg_expert_ptr(const uint8_t* w_base,
                                                            const uint8_t* const* wtab,
                                                            int e, size_t w_es) {
    return wtab ? wtab[e] : (w_base + (size_t)e * w_es);
}

/* ================================================================== 1. Q8_1 sdot4/dp4a GEMV */

/* Weight-streaming batched decode GEMV (M <= 48) for the 12 integer-code GGUF formats.
 * 256 threads = 8 sub-warps of 32 lanes; each sub-warp owns 1 output row (8 rows/block sharing
 * the quantized Q8_1 activation cache in LDS). Processes up to 8 activation rows per weight pass. */
template <int T, bool OUT_F32, bool MOE>
__global__ void __launch_bounds__(256)
gen_gg_gemv_q8_kernel(const uint16_t* __restrict__ a, int64_t a_ld, int64_t a_rows,
                      const uint8_t* __restrict__ w_base, const uint8_t* const* __restrict__ wtab,
                      size_t rb, size_t w_es,
                      const int32_t* __restrict__ sorted_tok,
                      const int32_t* __restrict__ expert_off,
                      int top_k, int sorted_a,
                      void* __restrict__ y, int64_t y_ld,
                      int M, int N, int K) {
    constexpr int kRowsPass = 8;
    const int tid = (int)threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    int row_start = 0, row_end = M;
    const uint8_t* cur_w = w_base;
    if constexpr (MOE) {
        const int e = (int)blockIdx.y;
        row_start = expert_off[e];
        row_end   = expert_off[e + 1];
        if (row_start >= row_end) return;
        cur_w = gen_gg_expert_ptr(w_base, wtab, e, w_es);
    }

    const int n_row = (int)blockIdx.x * 8 + warp;
    const int n_units = K >> 5;
    const uint8_t* w_row = (n_row < N) ? (cur_w + (size_t)n_row * rb) : nullptr;

    __shared__ RadGgmlQ8_1 smem_q8[kRowsPass][32];
    __shared__ int64_t smem_arow[kRowsPass];

    for (int m0 = row_start; m0 < row_end; m0 += kRowsPass) {
        const int mp = (row_end - m0 < kRowsPass) ? (row_end - m0) : kRowsPass;
        if (tid < mp) {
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
        }
        __syncthreads();

        float acc[kRowsPass];
        #pragma unroll
        for (int r = 0; r < kRowsPass; ++r) acc[r] = 0.0f;

        for (int u0 = 0; u0 < n_units; u0 += 32) {
            /* All 256 threads cooperatively quantize up to 8 rows x 32 units = 256 slabs. */
            const int qr = tid >> 5;
            const int qu = tid & 31;
            if (qr < mp && (u0 + qu) < n_units) {
                const int64_t ar = smem_arow[qr];
                if (ar >= 0) {
                    const uint16_t* ap = a + ar * a_ld + (int64_t)(u0 + qu) * 32;
                    float xv[32];
                    #pragma unroll
                    for (int j = 0; j < 32; ++j) xv[j] = gen_bf2f(ap[j]);
                    rad_ggml_quantize_q8_1(xv, &smem_q8[qr][qu]);
                } else {
                    RadGgmlQ8_1 z{};
                    smem_q8[qr][qu] = z;
                }
            }
            __syncthreads();

            if (w_row && (u0 + lane) < n_units) {
                const int u = u0 + lane;
                RadGgmlW32Q8 w;
                rad_ggml_unpack_w32_q8<T>(w_row, u, &w);
                for (int r = 0; r < mp; ++r) {
                    if (smem_arow[r] >= 0)
                        acc[r] += gen_gg_dot_w32_a32(w, smem_q8[r][lane]);
                }
            }
            __syncthreads();
        }

        if (n_row < N) {
            for (int r = 0; r < mp; ++r) {
                const float sum = gen_wave_sum32(acc[r]);
                if (lane == 0) {
                    const float val = (smem_arow[r] >= 0) ? sum : 0.0f;
                    gen_gg_store<OUT_F32>(y, (int64_t)(m0 + r) * y_ld + n_row, val);
                }
            }
        }
    }
}

/* ================================================================== 2. Exact F32 GEMV (I-quants) */

template <int T, bool OUT_F32, bool MOE>
__global__ void __launch_bounds__(256)
gen_gg_gemv_f32_kernel(const uint16_t* __restrict__ a, int64_t a_ld, int64_t a_rows,
                       const uint8_t* __restrict__ w_base, const uint8_t* const* __restrict__ wtab,
                       size_t rb, size_t w_es,
                       const int32_t* __restrict__ sorted_tok,
                       const int32_t* __restrict__ expert_off,
                       int top_k, int sorted_a,
                       void* __restrict__ y, int64_t y_ld,
                       int M, int N, int K) {
    constexpr int kRowsPass = 4;
    const int tid = (int)threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    int row_start = 0, row_end = M;
    const uint8_t* cur_w = w_base;
    if constexpr (MOE) {
        const int e = (int)blockIdx.y;
        row_start = expert_off[e];
        row_end   = expert_off[e + 1];
        if (row_start >= row_end) return;
        cur_w = gen_gg_expert_ptr(w_base, wtab, e, w_es);
    }

    const int n_row = (int)blockIdx.x * 8 + warp;
    const int n_units = K >> 5;
    const uint8_t* w_row = (n_row < N) ? (cur_w + (size_t)n_row * rb) : nullptr;

    __shared__ float smem_x[kRowsPass][32 * 32];
    __shared__ int64_t smem_arow[kRowsPass];

    for (int m0 = row_start; m0 < row_end; m0 += kRowsPass) {
        const int mp = (row_end - m0 < kRowsPass) ? (row_end - m0) : kRowsPass;
        if (tid < mp) {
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
        }
        __syncthreads();

        float acc[kRowsPass];
        #pragma unroll
        for (int r = 0; r < kRowsPass; ++r) acc[r] = 0.0f;

        for (int u0 = 0; u0 < n_units; u0 += 32) {
            const int chunk_elems = ((n_units - u0) < 32 ? (n_units - u0) : 32) * 32;
            for (int r = 0; r < mp; ++r) {
                const int64_t ar = smem_arow[r];
                for (int k = tid; k < chunk_elems; k += 256)
                    smem_x[r][k] = (ar >= 0) ? gen_bf2f(a[ar * a_ld + (int64_t)u0 * 32 + k]) : 0.0f;
            }
            __syncthreads();

            if (w_row && (u0 + lane) < n_units) {
                float wv[32];
                rad_ggml_decode32<T>(w_row, u0 + lane, wv);
                for (int r = 0; r < mp; ++r) {
                    if (smem_arow[r] >= 0) {
                        const float* xp = &smem_x[r][lane * 32];
                        float s = 0.0f;
                        #pragma unroll
                        for (int j = 0; j < 32; ++j) s += wv[j] * xp[j];
                        acc[r] += s;
                    }
                }
            }
            __syncthreads();
        }

        if (n_row < N) {
            for (int r = 0; r < mp; ++r) {
                const float sum = gen_wave_sum32(acc[r]);
                if (lane == 0) {
                    const float val = (smem_arow[r] >= 0) ? sum : 0.0f;
                    gen_gg_store<OUT_F32>(y, (int64_t)(m0 + r) * y_ld + n_row, val);
                }
            }
        }
    }
}

/* ================================================================== 3. Tiled Prefill (Q8_1 sdot4) */

/* 64x64 output tile per block (256 threads = 16x16 grid, each thread computes a 4x4 tile = 16
 * outputs). Every K=32 slab is quantized once into Q8_1 LDS (64 rows) and each weight row is
 * unpacked once into GenGgW32Q8 LDS (64 rows), giving 64x weight reuse + hardware sdot4/dp4a. */
template <int T, bool OUT_F32, bool MOE>
__global__ void __launch_bounds__(256)
gen_gg_tiled_q8_kernel(const uint16_t* __restrict__ a, int64_t a_ld, int64_t a_rows,
                       const uint8_t* __restrict__ w_base, const uint8_t* const* __restrict__ wtab,
                       size_t rb, size_t w_es,
                       const int32_t* __restrict__ sorted_tok,
                       const int32_t* __restrict__ expert_off,
                       int top_k, int sorted_a,
                       void* __restrict__ y, int64_t y_ld,
                       int M, int N, int K) {
    const int tid = (int)threadIdx.x;
    const int ty = tid >> 4;   /* 0..15 -> 4 M rows */
    const int tx = tid & 15;   /* 0..15 -> 4 N cols */

    int row_start = 0, row_end = M;
    const uint8_t* cur_w = w_base;
    int m_tile_base = (int)blockIdx.y * 64;
    if constexpr (MOE) {
        const int e = (int)blockIdx.y;
        row_start = expert_off[e];
        row_end   = expert_off[e + 1];
        if (row_start >= row_end) return;
        cur_w = gen_gg_expert_ptr(w_base, wtab, e, w_es);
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

        float acc[4][4];
        #pragma unroll
        for (int i = 0; i < 4; ++i)
            #pragma unroll
            for (int j = 0; j < 4; ++j) acc[i][j] = 0.0f;

        for (int u = 0; u < n_units; ++u) {
            if (tid < 64) {
                const int64_t ar = smem_arow[tid];
                if (ar >= 0) {
                    const uint16_t* ap = a + ar * a_ld + (int64_t)u * 32;
                    float xv[32];
                    #pragma unroll
                    for (int k = 0; k < 32; ++k) xv[k] = gen_bf2f(ap[k]);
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

            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const RadGgmlQ8_1 a_reg = smem_a[ty * 4 + i];
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    acc[i][j] += gen_gg_dot_w32_a32(smem_w[tx * 4 + j], a_reg);
                }
            }
            __syncthreads();
        }

        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int mr = ty * 4 + i;
            if (mr < m_lim) {
                const bool valid = smem_arow[mr] >= 0;
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const int nc = n0 + tx * 4 + j;
                    if (nc < N) {
                        gen_gg_store<OUT_F32>(y, (int64_t)(m0 + mr) * y_ld + nc,
                                              valid ? acc[i][j] : 0.0f);
                    }
                }
            }
        }
        __syncthreads();
    }
}

/* ================================================================== 4. Tiled Prefill (F32/I-quant) */

template <int T, bool OUT_F32, bool MOE>
__global__ void __launch_bounds__(256)
gen_gg_tiled_f32_kernel(const uint16_t* __restrict__ a, int64_t a_ld, int64_t a_rows,
                        const uint8_t* __restrict__ w_base, const uint8_t* const* __restrict__ wtab,
                        size_t rb, size_t w_es,
                        const int32_t* __restrict__ sorted_tok,
                        const int32_t* __restrict__ expert_off,
                        int top_k, int sorted_a,
                        void* __restrict__ y, int64_t y_ld,
                        int M, int N, int K) {
    const int tid = (int)threadIdx.x;
    const int ty = tid >> 4;
    const int tx = tid & 15;

    int row_start = 0, row_end = M;
    const uint8_t* cur_w = w_base;
    int m_tile_base = (int)blockIdx.y * 64;
    if constexpr (MOE) {
        const int e = (int)blockIdx.y;
        row_start = expert_off[e];
        row_end   = expert_off[e + 1];
        if (row_start >= row_end) return;
        cur_w = gen_gg_expert_ptr(w_base, wtab, e, w_es);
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
            /* Load 64x32 activations across all 256 threads (8 elements/thread). */
            for (int idx = tid; idx < 64 * 32; idx += 256) {
                const int r = idx >> 5;
                const int c = idx & 31;
                const int64_t ar = smem_arow[r];
                smem_a[r][c] = (ar >= 0) ? gen_bf2f(a[ar * a_ld + (int64_t)u * 32 + c]) : 0.0f;
            }
            /* Decode 64 weight rows (1 unit per thread for tid < 64). */
            if (tid < 64) {
                if (n0 + tid < N) {
                    rad_ggml_decode32<T>(cur_w + (size_t)(n0 + tid) * rb, u, smem_w[tid]);
                } else {
                    for (int c = 0; c < 32; ++c) smem_w[tid][c] = 0.0f;
                }
            }
            __syncthreads();

            for (int k = 0; k < 32; ++k) {
                float a_reg[4], w_reg[4];
                #pragma unroll
                for (int i = 0; i < 4; ++i) a_reg[i] = smem_a[ty * 4 + i][k];
                #pragma unroll
                for (int j = 0; j < 4; ++j) w_reg[j] = smem_w[tx * 4 + j][k];
                #pragma unroll
                for (int i = 0; i < 4; ++i)
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) acc[i][j] += a_reg[i] * w_reg[j];
            }
            __syncthreads();
        }

        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int mr = ty * 4 + i;
            if (mr < m_lim) {
                const bool valid = smem_arow[mr] >= 0;
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const int nc = n0 + tx * 4 + j;
                    if (nc < N) {
                        gen_gg_store<OUT_F32>(y, (int64_t)(m0 + mr) * y_ld + nc,
                                              valid ? acc[i][j] : 0.0f);
                    }
                }
            }
        }
        __syncthreads();
    }
}

/* ================================================================== 5. Embed Lookup */

template <int T>
__global__ void __launch_bounds__(256)
gen_gg_embed_kernel(const int32_t* __restrict__ tok,
                    const uint8_t* __restrict__ w_base, size_t rb,
                    uint16_t* __restrict__ x, int64_t x_ld,
                    int64_t V, int64_t voff, int E, float mult) {
    const int m = (int)blockIdx.x;
    const int tid = (int)threadIdx.x;
    const int64_t id = (int64_t)tok[m] - voff;
    uint16_t* dst = x + (int64_t)m * x_ld;
    const int n_units = E >> 5;
    if (id < 0 || id >= V) {
        for (int i = tid; i < E; i += 256) dst[i] = 0u;
        return;
    }
    const uint8_t* w_row = w_base + (size_t)id * rb;
    for (int u = tid; u < n_units; u += 256) {
        float wv[32];
        rad_ggml_decode32<T>(w_row, u, wv);
        #pragma unroll
        for (int j = 0; j < 32; ++j) dst[u * 32 + j] = gen_f2bf(wv[j] * mult);
    }
}

/* ================================================================== Host dispatch */

int gen_gg_resolve_type(const RadArgs* a, const RadTensor& w, int64_t K, int* ty_out,
                        size_t* rb_out) {
    const char* ts = rad_param_gets(a->p, a->n_p, "type", nullptr);
    const int ty = rad_ggml_type_from_name(ts);
    if (ty < 0) return RAD_E_UNSUPPORTED;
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

template <int T, bool OUT_F32, bool MOE>
void launch_typed(bool use_gemv, hipStream_t stream,
                  const uint16_t* a, int64_t a_ld, int64_t a_rows,
                  const uint8_t* w_base, const uint8_t* const* wtab,
                  size_t rb, size_t w_es,
                  const int32_t* sorted_tok, const int32_t* expert_off,
                  int top_k, int sorted_a,
                  void* y, int64_t y_ld,
                  int M, int N, int K, int n_expert) {
    constexpr bool kQ8 = (T == RAD_GG_Q4_0 || T == RAD_GG_Q4_1 || T == RAD_GG_Q5_0 ||
                          T == RAD_GG_Q5_1 || T == RAD_GG_Q8_0 || T == RAD_GG_IQ4_NL ||
                          T == RAD_GG_Q2_K || T == RAD_GG_Q3_K || T == RAD_GG_Q4_K ||
                          T == RAD_GG_Q5_K || T == RAD_GG_Q6_K || T == RAD_GG_IQ4_XS ||
                          T == RAD_GG_IQ2_XXS || T == RAD_GG_IQ2_XS || T == RAD_GG_IQ2_S ||
                          T == RAD_GG_IQ3_XXS || T == RAD_GG_IQ3_S || T == RAD_GG_IQ1_S);
    if (use_gemv) {
        const dim3 grid((unsigned)((N + 7) / 8), MOE ? (unsigned)n_expert : 1u, 1u);
        if constexpr (kQ8) {
            gen_gg_gemv_q8_kernel<T, OUT_F32, MOE><<<grid, 256, 0, stream>>>(
                a, a_ld, a_rows, w_base, wtab, rb, w_es, sorted_tok, expert_off, top_k, sorted_a,
                y, y_ld, M, N, K);
        } else {
            gen_gg_gemv_f32_kernel<T, OUT_F32, MOE><<<grid, 256, 0, stream>>>(
                a, a_ld, a_rows, w_base, wtab, rb, w_es, sorted_tok, expert_off, top_k, sorted_a,
                y, y_ld, M, N, K);
        }
    } else {
        const dim3 grid((unsigned)((N + 63) / 64),
                        MOE ? (unsigned)n_expert : (unsigned)((M + 63) / 64), 1u);
        if constexpr (kQ8) {
            gen_gg_tiled_q8_kernel<T, OUT_F32, MOE><<<grid, 256, 0, stream>>>(
                a, a_ld, a_rows, w_base, wtab, rb, w_es, sorted_tok, expert_off, top_k, sorted_a,
                y, y_ld, M, N, K);
        } else {
            gen_gg_tiled_f32_kernel<T, OUT_F32, MOE><<<grid, 256, 0, stream>>>(
                a, a_ld, a_rows, w_base, wtab, rb, w_es, sorted_tok, expert_off, top_k, sorted_a,
                y, y_ld, M, N, K);
        }
    }
}

template <bool OUT_F32, bool MOE>
int dispatch_all(int ty, bool use_gemv, hipStream_t stream,
                 const uint16_t* a, int64_t a_ld, int64_t a_rows,
                 const uint8_t* w_base, const uint8_t* const* wtab,
                 size_t rb, size_t w_es,
                 const int32_t* sorted_tok, const int32_t* expert_off,
                 int top_k, int sorted_a,
                 void* y, int64_t y_ld,
                 int M, int N, int K, int n_expert) {
#define GEN_GG_CASE(ENUM) \
    case ENUM: \
        launch_typed<ENUM, OUT_F32, MOE>(use_gemv, stream, a, a_ld, a_rows, w_base, wtab, \
            rb, w_es, sorted_tok, expert_off, top_k, sorted_a, y, y_ld, M, N, K, n_expert); \
        return RAD_OK;
    switch (ty) {
        GEN_GG_CASE(RAD_GG_Q4_0)
        GEN_GG_CASE(RAD_GG_Q4_1)
        GEN_GG_CASE(RAD_GG_Q5_0)
        GEN_GG_CASE(RAD_GG_Q5_1)
        GEN_GG_CASE(RAD_GG_Q8_0)
        GEN_GG_CASE(RAD_GG_IQ4_NL)
        GEN_GG_CASE(RAD_GG_Q2_K)
        GEN_GG_CASE(RAD_GG_Q3_K)
        GEN_GG_CASE(RAD_GG_Q4_K)
        GEN_GG_CASE(RAD_GG_Q5_K)
        GEN_GG_CASE(RAD_GG_Q6_K)
        GEN_GG_CASE(RAD_GG_IQ4_XS)
        GEN_GG_CASE(RAD_GG_IQ2_XXS)
        GEN_GG_CASE(RAD_GG_IQ2_XS)
        GEN_GG_CASE(RAD_GG_IQ2_S)
        GEN_GG_CASE(RAD_GG_IQ3_XXS)
        GEN_GG_CASE(RAD_GG_IQ3_S)
        GEN_GG_CASE(RAD_GG_IQ1_S)
        GEN_GG_CASE(RAD_GG_IQ1_M)
        GEN_GG_CASE(RAD_GG_F32)
        default: return RAD_E_UNSUPPORTED;
    }
#undef GEN_GG_CASE
}

int gen_gg_gemm_impl(const RadArgs* a, RadStream s, const char* nk, const char* kk,
                     bool out_f32, bool force_gemv) {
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
    const int rc = gen_gg_resolve_type(a, W, K, &ty, &rb);
    if (rc < 0) return rc;

    const int64_t a_ld = A.stride[0] > 0 ? A.stride[0] : K;
    const int64_t y_ld = Y.stride[0] > 0 ? Y.stride[0] : N;
    const bool use_gemv = force_gemv || M <= 48;
    const hipStream_t stream = (hipStream_t)s;

    if (out_f32) {
        return dispatch_all<true, false>(ty, use_gemv, stream,
            (const uint16_t*)A.data, a_ld, M, (const uint8_t*)W.data, nullptr, rb, 0,
            nullptr, nullptr, 1, 0, Y.data, y_ld, (int)M, (int)N, (int)K, 1);
    }
    return dispatch_all<false, false>(ty, use_gemv, stream,
        (const uint16_t*)A.data, a_ld, M, (const uint8_t*)W.data, nullptr, rb, 0,
        nullptr, nullptr, 1, 0, Y.data, y_ld, (int)M, (int)N, (int)K, 1);
}

int gen_gg_moe_impl(const RadArgs* a, RadStream s, bool force_gemv) {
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
    const int rc = gen_gg_resolve_type(a, W, K, &ty, &rb);
    if (rc < 0) return rc;

    const int64_t T = Y.shape[0];
    if (T <= 0) return RAD_OK;
    const int64_t a_ld = A.stride[0] > 0 ? A.stride[0] : K;
    const int64_t y_ld = Y.stride[0] > 0 ? Y.stride[0] : N;
    const bool is_wtab = (W.stride[0] == 0);
    const uint8_t* w_base = is_wtab ? nullptr : (const uint8_t*)W.data;
    const uint8_t* const* wtab = is_wtab ? (const uint8_t* const*)W.data : nullptr;
    const size_t w_es = is_wtab ? 0 : (size_t)N * rb;
    const bool use_gemv = force_gemv || (T <= (int64_t)ne * 16);
    const hipStream_t stream = (hipStream_t)s;

    return dispatch_all<false, true>(ty, use_gemv, stream,
        (const uint16_t*)A.data, a_ld, A.shape[0], w_base, wtab, rb, w_es,
        (const int32_t*)sorted.data, (const int32_t*)off.data, (int)top_k, sorted_a,
        Y.data, y_ld, (int)T, (int)N, (int)K, (int)ne);
}

}  // namespace

extern "C" int gen_rad_gemm_nt_ggml_gemv(const RadArgs* a, RadStream s) {
    return gen_gg_gemm_impl(a, s, "N", "K", false, true);
}

extern "C" int gen_rad_gemm_nt_ggml_tiled(const RadArgs* a, RadStream s) {
    return gen_gg_gemm_impl(a, s, "N", "K", false, false);
}

extern "C" int gen_rad_logits_gemm_ggml_gemv(const RadArgs* a, RadStream s) {
    return gen_gg_gemm_impl(a, s, "n_vocab", "n_embd", true, true);
}

extern "C" int gen_rad_logits_gemm_ggml_tiled(const RadArgs* a, RadStream s) {
    return gen_gg_gemm_impl(a, s, "n_vocab", "n_embd", true, false);
}

extern "C" int gen_rad_moe_gemm_ggml_gemv(const RadArgs* a, RadStream s) {
    return gen_gg_moe_impl(a, s, true);
}

extern "C" int gen_rad_moe_gemm_ggml_tiled(const RadArgs* a, RadStream s) {
    return gen_gg_moe_impl(a, s, false);
}

extern "C" int gen_rad_embed_lookup_ggml(const RadArgs* a, RadStream s) {
    if (!a || a->n_t < 3) return RAD_E_INVAL;
    const RadTensor &tok = a->t[0], &W = a->t[1], &X = a->t[2];
    const int64_t E = rad_param_geti(a->p, a->n_p, "n_embd", 0);
    const int64_t V = rad_param_geti(a->p, a->n_p, "n_vocab", 0);
    const int64_t voff = rad_param_geti(a->p, a->n_p, "vocab_offset", 0);
    const float mult = (float)rad_param_getf(a->p, a->n_p, "mult", 1.0);
    if (E <= 0 || V <= 0 || voff < 0 || W.rank != 2 || W.shape[0] < V || X.dtype != RAD_BF16 ||
        tok.dtype != RAD_I32)
        return RAD_E_SHAPE;
    const int64_t M = (X.rank >= 2) ? X.shape[0] : (X.shape[0] / E);
    if (M <= 0) return RAD_OK;

    int ty = -1;
    size_t rb = 0;
    const int rc = gen_gg_resolve_type(a, W, E, &ty, &rb);
    if (rc < 0) return rc;

    const int64_t x_ld = (X.rank >= 2 && X.stride[0] > 0) ? X.stride[0] : E;
    const hipStream_t stream = (hipStream_t)s;

#define GEN_GG_EMB(ENUM) \
    case ENUM: \
        gen_gg_embed_kernel<ENUM><<<(unsigned)M, 256, 0, stream>>>( \
            (const int32_t*)tok.data, (const uint8_t*)W.data, rb, (uint16_t*)X.data, x_ld, \
            V, voff, (int)E, mult); \
        return RAD_OK;
    switch (ty) {
        GEN_GG_EMB(RAD_GG_Q4_0)
        GEN_GG_EMB(RAD_GG_Q4_1)
        GEN_GG_EMB(RAD_GG_Q5_0)
        GEN_GG_EMB(RAD_GG_Q5_1)
        GEN_GG_EMB(RAD_GG_Q8_0)
        GEN_GG_EMB(RAD_GG_IQ4_NL)
        GEN_GG_EMB(RAD_GG_Q2_K)
        GEN_GG_EMB(RAD_GG_Q3_K)
        GEN_GG_EMB(RAD_GG_Q4_K)
        GEN_GG_EMB(RAD_GG_Q5_K)
        GEN_GG_EMB(RAD_GG_Q6_K)
        GEN_GG_EMB(RAD_GG_IQ4_XS)
        GEN_GG_EMB(RAD_GG_IQ2_XXS)
        GEN_GG_EMB(RAD_GG_IQ2_XS)
        GEN_GG_EMB(RAD_GG_IQ2_S)
        GEN_GG_EMB(RAD_GG_IQ3_XXS)
        GEN_GG_EMB(RAD_GG_IQ3_S)
        GEN_GG_EMB(RAD_GG_IQ1_S)
        GEN_GG_EMB(RAD_GG_IQ1_M)
        GEN_GG_EMB(RAD_GG_F32)
        default: return RAD_E_UNSUPPORTED;
    }
#undef GEN_GG_EMB
}
