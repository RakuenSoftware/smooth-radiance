// SPDX-License-Identifier: Apache-2.0
/* cu_ggml_mma.cu -- NVIDIA CUDA INT8 Tensor Core (mma.sync) prefill kernels for gemm_nt_ggml,
 * logits_gemm_ggml, and moe_gemm_ggml over all 19 llama.cpp GGUF block formats + f32 logical.
 *
 * - sm_80+ (Ampere / Ada / Hopper / Blackwell): uses mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32
 *   for 32-element uniform-scale formats (Q4_0, Q4_1, Q5_0, Q5_1, Q8_0, IQ4_NL, Q4_K, Q5_K, IQ4_XS,
 *   IQ2_XXS, IQ3_XXS, IQ3_S, IQ1_S, F32) and two mma.sync.aligned.m16n8k16 calls for split-16 scale
 *   formats (Q2_K, Q3_K, Q6_K, IQ2_XS, IQ2_S, IQ1_M).
 * - sm_75 (Turing): uses mma.sync.aligned.m16n8k16.row.col.s32.s8.s8.s32 across all 19 formats.
 * - sm_60/61 (Pascal): falls back cleanly at runtime to a 64x64 tiled __dp4a/scalar kernel.
 *
 * Each 128-thread block (4 warps arranged 2x2) computes a 64x64 output tile (each warp owns 32x32
 * = 2x4 m16n8 tiles) using ~6.6 KiB of conflict-free shared memory (odd-stride padded slabs).
 * Decode (M <= 16) runs on libgeneric/gen_ggml.hip's weight-streaming __dp4a GEMV.
 */
#include "cu_args.h"
#include "cu_plugin.h"
#include "rad_ggml_decode.h"

#include <cuda_runtime.h>
#include <atomic>
#include <cstdint>
#include <cstring>

namespace {

__device__ __forceinline__ float cu_gg_bf2f(uint16_t b) {
    return __uint_as_float((uint32_t)b << 16);
}

__device__ __forceinline__ uint16_t cu_gg_f2bf(float f) {
    uint32_t u = __float_as_uint(f);
    if ((u & 0x7fffffffu) > 0x7f800000u) return (uint16_t)((u >> 16) | 0x0040u);
    u += 0x7fffu + ((u >> 16) & 1u);
    return (uint16_t)(u >> 16);
}

template <bool OUT_F32>
__device__ __forceinline__ void cu_gg_store(void* y_ptr, int64_t off, float v) {
    if constexpr (OUT_F32) ((float*)y_ptr)[off] = v;
    else                   ((uint16_t*)y_ptr)[off] = cu_gg_f2bf(v);
}

__device__ __forceinline__ const uint8_t* cu_gg_expert_ptr(const uint8_t* w_base,
                                                           const uint8_t* const* wtab,
                                                           int e, size_t w_es) {
    return wtab ? wtab[e] : (w_base + (size_t)e * w_es);
}

/* Pad RadGgmlW32Q8 (48 B = 12 dwords) to 52 B (13 dwords, odd stride) to eliminate bank conflicts. */
struct CuGgmlW32Pad {
    RadGgmlW32Q8 w;
    uint32_t     pad;
};

__device__ __forceinline__ void cu_mma_m16n8k16_s8(
    int32_t& d0, int32_t& d1, int32_t& d2, int32_t& d3,
    uint32_t a0, uint32_t a1, uint32_t b0,
    int32_t c0, int32_t c1, int32_t c2, int32_t c3) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.s32.s8.s8.s32 "
        "{%0, %1, %2, %3}, {%4, %5}, {%6}, {%7, %8, %9, %10};\n"
        : "=r"(d0), "=r"(d1), "=r"(d2), "=r"(d3)
        : "r"(a0), "r"(a1), "r"(b0), "r"(c0), "r"(c1), "r"(c2), "r"(c3));
#elif defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
    asm volatile(
        "mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 "
        "{%0, %1}, {%2}, {%3}, {%4, %5};\n"
        : "=r"(d0), "=r"(d1)
        : "r"(a0), "r"(b0), "r"(c0), "r"(c1));
    asm volatile(
        "mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 "
        "{%0, %1}, {%2}, {%3}, {%4, %5};\n"
        : "=r"(d2), "=r"(d3)
        : "r"(a1), "r"(b0), "r"(c2), "r"(c3));
#else
    d0 = c0; d1 = c1; d2 = c2; d3 = c3;
#endif
}

__device__ __forceinline__ void cu_mma_m16n8k32_s8(
    int32_t& d0, int32_t& d1, int32_t& d2, int32_t& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    int32_t c0, int32_t c1, int32_t c2, int32_t c3) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
        : "=r"(d0), "=r"(d1), "=r"(d2), "=r"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1),
          "r"(c0), "r"(c1), "r"(c2), "r"(c3));
#elif defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
    int32_t t0, t1, t2, t3;
    cu_mma_m16n8k16_s8(t0, t1, t2, t3, a0, a1, b0, c0, c1, c2, c3);
    cu_mma_m16n8k16_s8(d0, d1, d2, d3, a2, a3, b1, t0, t1, t2, t3);
#else
    d0 = c0; d1 = c1; d2 = c2; d3 = c3;
#endif
}

/* ================================================================== Tensor Core MMA kernel */

/* Coalesced 4-thread-per-row BF16 load + warp-shuffle Q8_1 quantization into smem_a[row].
 * Each 4-lane group (lane4 = tid & 3) loads 8 consecutive BF16 values (16 bytes via uint4 when
 * 16-byte aligned -> 64 bytes = 1 coalesced cache sector per row), reduces amax via 2 XOR shuffles,
 * packs 8 int8 codes into 2 dwords, and reduces s0/s1 via 1 XOR shuffle. */
__device__ __forceinline__ void cu_gg_load_quant_a64(
    const uint16_t* __restrict__ a, int64_t a_ld, int64_t u_off,
    const int64_t* __restrict__ smem_arow, int row_base,
    RadGgmlQ8_1* __restrict__ smem_a, int tid) {
    const int row   = row_base + (tid >> 2);
    const int lane4 = tid & 3;
    const int64_t ar = smem_arow[row];

    float xv[8];
    float amax = 0.0f;
    if (ar >= 0) {
        const uint16_t* ap = a + ar * a_ld + u_off + lane4 * 8;
        if (((uintptr_t)ap & 15u) == 0u) {
            const uint4 raw = *(const uint4*)ap;
            const uint32_t w[4] = { raw.x, raw.y, raw.z, raw.w };
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                xv[2 * i + 0] = cu_gg_bf2f((uint16_t)(w[i] & 0xFFFFu));
                xv[2 * i + 1] = cu_gg_bf2f((uint16_t)(w[i] >> 16));
            }
        } else {
            #pragma unroll
            for (int i = 0; i < 8; ++i) xv[i] = cu_gg_bf2f(ap[i]);
        }
        #pragma unroll
        for (int i = 0; i < 8; ++i) amax = fmaxf(amax, fabsf(xv[i]));
    } else {
        #pragma unroll
        for (int i = 0; i < 8; ++i) xv[i] = 0.0f;
    }

    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2));

    const float d  = amax * (1.0f / 127.0f);
    const float id = (amax > 0.0f) ? (127.0f / amax) : 0.0f;

    int qv[8];
    int32_t sum = 0;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        int qi = __float2int_rn(xv[i] * id);
        if (qi > 127) qi = 127;
        if (qi < -127) qi = -127;
        qv[i] = qi;
        sum += qi;
    }

    smem_a[row].q[2 * lane4 + 0] = rad_ggml_pack_i8x4(qv[0], qv[1], qv[2], qv[3]);
    smem_a[row].q[2 * lane4 + 1] = rad_ggml_pack_i8x4(qv[4], qv[5], qv[6], qv[7]);

    const int32_t half_sum = sum + __shfl_xor_sync(0xFFFFFFFFu, sum, 1);
    if (lane4 == 0) {
        smem_a[row].d  = d;
        smem_a[row].s0 = d * (float)half_sum;
    } else if (lane4 == 2) {
        smem_a[row].s1 = d * (float)half_sum;
    }
}

/* Single-pass BF16 -> RadGgmlQ8_1 activation quantizer (4 threads per 32-elem slab, 64 slabs per
 * 256-thread block). Runs once per GEMM into scratch so all N/128 output tile blocks read
 * pre-quantized RadGgmlQ8_1 from L2 instead of re-quantizing A 32-64x redundantly. */
__global__ void __launch_bounds__(256)
cu_gg_quant_a_q8_kernel(const uint16_t* __restrict__ a, int64_t a_ld, int64_t a_rows,
                        int n_units, RadGgmlQ8_1* __restrict__ a_q8) {
    const int64_t slab_idx = ((int64_t)blockIdx.x * 64) + ((int64_t)threadIdx.x >> 2);
    const int64_t total_slabs = a_rows * (int64_t)n_units;
    if (slab_idx >= total_slabs) return;

    const int lane4 = (int)threadIdx.x & 3;
    const int64_t row = slab_idx / n_units;
    const int u = (int)(slab_idx % n_units);

    const uint16_t* ap = a + row * a_ld + (int64_t)u * 32 + lane4 * 8;
    float xv[8];
    if (((uintptr_t)ap & 15u) == 0u) {
        const uint4 raw = *(const uint4*)ap;
        const uint32_t w[4] = { raw.x, raw.y, raw.z, raw.w };
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            xv[2 * i + 0] = cu_gg_bf2f((uint16_t)(w[i] & 0xFFFFu));
            xv[2 * i + 1] = cu_gg_bf2f((uint16_t)(w[i] >> 16));
        }
    } else {
        #pragma unroll
        for (int i = 0; i < 8; ++i) xv[i] = cu_gg_bf2f(ap[i]);
    }

    float amax = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) amax = fmaxf(amax, fabsf(xv[i]));
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2));

    const float d  = amax * (1.0f / 127.0f);
    const float id = (amax > 0.0f) ? (127.0f / amax) : 0.0f;

    int qv[8];
    int32_t sum = 0;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        int qi = __float2int_rn(xv[i] * id);
        if (qi > 127) qi = 127;
        if (qi < -127) qi = -127;
        qv[i] = qi;
        sum += qi;
    }

    RadGgmlQ8_1* dst = a_q8 + slab_idx;
    dst->q[2 * lane4 + 0] = rad_ggml_pack_i8x4(qv[0], qv[1], qv[2], qv[3]);
    dst->q[2 * lane4 + 1] = rad_ggml_pack_i8x4(qv[4], qv[5], qv[6], qv[7]);

    const int32_t half_sum = sum + __shfl_xor_sync(0xFFFFFFFFu, sum, 1);
    if (lane4 == 0) {
        dst->d  = d;
        dst->s0 = d * (float)half_sum;
    } else if (lane4 == 2) {
        dst->s1 = d * (float)half_sum;
    }
}

/* Coalesced 4-thread-per-row load of pre-quantized RadGgmlQ8_1 (44 bytes = 11 dwords) from L2. */
__device__ __forceinline__ void cu_gg_load_prequant_a64(
    const RadGgmlQ8_1* __restrict__ a_q8, int n_units, int u,
    const int64_t* __restrict__ smem_arow, int row_base,
    RadGgmlQ8_1* __restrict__ smem_a, int tid) {
    const int row   = row_base + (tid >> 2);
    const int lane4 = tid & 3;
    const int64_t ar = smem_arow[row];
    uint32_t* dst = reinterpret_cast<uint32_t*>(&smem_a[row]);
    if (ar >= 0) {
        const uint32_t* src = reinterpret_cast<const uint32_t*>(a_q8 + ar * (int64_t)n_units + u);
        #pragma unroll
        for (int i = lane4; i < 11; i += 4) dst[i] = src[i];
    } else {
        #pragma unroll
        for (int i = lane4; i < 11; i += 4) dst[i] = 0u;
    }
}

/* 128x128 output tile per 256-thread block (8 warps arranged 2x4, each warp owns 64x32 = 4x4
 * m16n8 tiles), stepping K by 64 (2x 32-element slabs per barrier) so all 256 threads stay active
 * during both coalesced A loading/quantization and weight unpacking. */
template <int T, bool OUT_F32, bool MOE>
__global__ void __launch_bounds__(256, 2)
cu_gg_mma_i8_kernel(const uint16_t* __restrict__ a, const RadGgmlQ8_1* __restrict__ a_q8,
                    int64_t a_ld, int64_t a_rows,
                    const uint8_t* __restrict__ w_base, const uint8_t* const* __restrict__ wtab,
                    size_t rb, size_t w_es,
                    const int32_t* __restrict__ sorted_tok,
                    const int32_t* __restrict__ expert_off,
                    int top_k, int sorted_a,
                    void* __restrict__ y, int64_t y_ld,
                    int M, int N, int K) {
    constexpr bool kUniform32 = rad_ggml_uniform_scale32(T);

    const int tid   = (int)threadIdx.x;  /* 0..255 */
    const int warp  = tid >> 5;          /* 0..7 */
    const int lane  = tid & 31;          /* 0..31 */
    const int gid   = lane >> 2;         /* 0..7 */
    const int tid_g = lane & 3;          /* 0..3 */
    const int wy    = warp >> 2;         /* 0..1 -> 64 M rows (4x16) */
    const int wx    = warp & 3;          /* 0..3 -> 32 N cols (4x8) */

    int row_start = 0, row_end = M;
    const uint8_t* cur_w = w_base;
    int m_tile_base = (int)blockIdx.y * 128;
    if constexpr (MOE) {
        const int e = (int)blockIdx.y;
        row_start = expert_off[e];
        row_end   = expert_off[e + 1];
        if (row_start >= row_end) return;
        cur_w = cu_gg_expert_ptr(w_base, wtab, e, w_es);
        m_tile_base = row_start;
    }

    const int n0 = (int)blockIdx.x * 128;
    const int n_units = K >> 5;

    __shared__ RadGgmlQ8_1  smem_a[2][128];
    __shared__ CuGgmlW32Pad smem_w[2][128];
    __shared__ int64_t      smem_arow[128];

    const int m_loop_end = MOE ? row_end : ((m_tile_base + 128 < M) ? (m_tile_base + 128) : M);
    for (int m0 = m_tile_base; m0 < m_loop_end; m0 += 128) {
        const int m_lim = MOE ? ((row_end - m0 < 128) ? (row_end - m0) : 128)
                              : ((M - m0 < 128) ? (M - m0) : 128);
        if (tid < 128) {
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

        float acc[4][4][4];
        #pragma unroll
        for (int mt = 0; mt < 4; ++mt)
            #pragma unroll
            for (int nt = 0; nt < 4; ++nt)
                #pragma unroll
                for (int c = 0; c < 4; ++c) acc[mt][nt][c] = 0.0f;

        for (int u = 0; u < n_units; u += 2) {
            const int nu = (u + 1 < n_units) ? 2 : 1;

            /* Load pre-quantized Q8_1 from L2 scratch (fast path) or quantize BF16 in-kernel. */
            if (a_q8) {
                cu_gg_load_prequant_a64(a_q8, n_units, u, smem_arow, 0,  smem_a[0], tid);
                cu_gg_load_prequant_a64(a_q8, n_units, u, smem_arow, 64, smem_a[0], tid);
                if (nu == 2) {
                    cu_gg_load_prequant_a64(a_q8, n_units, u + 1, smem_arow, 0,  smem_a[1], tid);
                    cu_gg_load_prequant_a64(a_q8, n_units, u + 1, smem_arow, 64, smem_a[1], tid);
                }
            } else {
                cu_gg_load_quant_a64(a, a_ld, (int64_t)u * 32, smem_arow, 0,  smem_a[0], tid);
                cu_gg_load_quant_a64(a, a_ld, (int64_t)u * 32, smem_arow, 64, smem_a[0], tid);
                if (nu == 2) {
                    cu_gg_load_quant_a64(a, a_ld, (int64_t)(u + 1) * 32, smem_arow, 0,  smem_a[1], tid);
                    cu_gg_load_quant_a64(a, a_ld, (int64_t)(u + 1) * 32, smem_arow, 64, smem_a[1], tid);
                }
            }

            /* Unpack 128 weight rows x nu slabs in parallel (warps 0..3 -> slab 0, warps 4..7 ->
             * slab 1, keeping uniform u&1 parity across every warp for zero branch divergence). */
            const int ws = tid >> 7;
            const int wn = tid & 127;
            if (ws < nu) {
                if (n0 + wn < N) {
                    rad_ggml_unpack_w32_q8<T>(cur_w + (size_t)(n0 + wn) * rb, u + ws,
                                              &smem_w[ws][wn].w);
                } else {
                    RadGgmlW32Q8 z{};
                    smem_w[ws][wn].w = z;
                }
            }
            __syncthreads();

            for (int s = 0; s < nu; ++s) {
                uint32_t b0[4], b1[4];
                #pragma unroll
                for (int nt = 0; nt < 4; ++nt) {
                    const int w_idx = wx * 32 + nt * 8 + gid;
                    b0[nt] = (uint32_t)smem_w[s][w_idx].w.q[tid_g];
                    b1[nt] = (uint32_t)smem_w[s][w_idx].w.q[4 + tid_g];
                }

                #pragma unroll
                for (int mt = 0; mt < 4; ++mt) {
                    const int mr0 = wy * 64 + mt * 16 + gid;
                    const int mr1 = mr0 + 8;

                    const uint32_t a0 = (uint32_t)smem_a[s][mr0].q[tid_g];
                    const uint32_t a1 = (uint32_t)smem_a[s][mr1].q[tid_g];
                    const uint32_t a2 = (uint32_t)smem_a[s][mr0].q[4 + tid_g];
                    const uint32_t a3 = (uint32_t)smem_a[s][mr1].q[4 + tid_g];

                    const float ad0  = smem_a[s][mr0].d;
                    const float ad1  = smem_a[s][mr1].d;
                    const float as00 = smem_a[s][mr0].s0;
                    const float as01 = smem_a[s][mr0].s1;
                    const float as10 = smem_a[s][mr1].s0;
                    const float as11 = smem_a[s][mr1].s1;

                    #pragma unroll
                    for (int nt = 0; nt < 4; ++nt) {
                        const int nc0 = wx * 32 + nt * 8 + 2 * tid_g;
                        const int nc1 = nc0 + 1;

                        if constexpr (kUniform32) {
                            int32_t d0, d1, d2, d3;
                            cu_mma_m16n8k32_s8(d0, d1, d2, d3, a0, a1, a2, a3, b0[nt], b1[nt],
                                               0, 0, 0, 0);
                            const float wd0 = smem_w[s][nc0].w.d0;
                            const float wm0 = smem_w[s][nc0].w.m0;
                            const float wd1 = smem_w[s][nc1].w.d0;
                            const float wm1 = smem_w[s][nc1].w.m0;
                            const float s0  = as00 + as01;
                            const float s1  = as10 + as11;
                            acc[mt][nt][0] += (wd0 * ad0) * (float)d0 + wm0 * s0;
                            acc[mt][nt][1] += (wd1 * ad0) * (float)d1 + wm1 * s0;
                            acc[mt][nt][2] += (wd0 * ad1) * (float)d2 + wm0 * s1;
                            acc[mt][nt][3] += (wd1 * ad1) * (float)d3 + wm1 * s1;
                        } else {
                            int32_t p0, p1, p2, p3;
                            int32_t q0, q1, q2, q3;
                            cu_mma_m16n8k16_s8(p0, p1, p2, p3, a0, a1, b0[nt], 0, 0, 0, 0);
                            cu_mma_m16n8k16_s8(q0, q1, q2, q3, a2, a3, b1[nt], 0, 0, 0, 0);
                            const RadGgmlW32Q8& w0 = smem_w[s][nc0].w;
                            const RadGgmlW32Q8& w1 = smem_w[s][nc1].w;
                            acc[mt][nt][0] += (w0.d0 * ad0) * (float)p0 + w0.m0 * as00 +
                                              (w0.d1 * ad0) * (float)q0 + w0.m1 * as01;
                            acc[mt][nt][1] += (w1.d0 * ad0) * (float)p1 + w1.m0 * as00 +
                                              (w1.d1 * ad0) * (float)q1 + w1.m1 * as01;
                            acc[mt][nt][2] += (w0.d0 * ad1) * (float)p2 + w0.m0 * as10 +
                                              (w0.d1 * ad1) * (float)q2 + w0.m1 * as11;
                            acc[mt][nt][3] += (w1.d0 * ad1) * (float)p3 + w1.m0 * as10 +
                                              (w1.d1 * ad1) * (float)q3 + w1.m1 * as11;
                        }
                    }
                }
            }
            __syncthreads();
        }

        #pragma unroll
        for (int mt = 0; mt < 4; ++mt) {
            const int mr0 = wy * 64 + mt * 16 + gid;
            const int mr1 = mr0 + 8;
            const bool in0 = mr0 < m_lim;
            const bool in1 = mr1 < m_lim;
            const bool v0  = in0 && smem_arow[mr0] >= 0;
            const bool v1  = in1 && smem_arow[mr1] >= 0;
            #pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                const int nc0 = n0 + wx * 32 + nt * 8 + 2 * tid_g;
                const int nc1 = nc0 + 1;
                if (in0) {
                    if (nc0 < N)
                        cu_gg_store<OUT_F32>(y, (int64_t)(m0 + mr0) * y_ld + nc0,
                                             v0 ? acc[mt][nt][0] : 0.0f);
                    if (nc1 < N)
                        cu_gg_store<OUT_F32>(y, (int64_t)(m0 + mr0) * y_ld + nc1,
                                             v0 ? acc[mt][nt][1] : 0.0f);
                }
                if (in1) {
                    if (nc0 < N)
                        cu_gg_store<OUT_F32>(y, (int64_t)(m0 + mr1) * y_ld + nc0,
                                             v1 ? acc[mt][nt][2] : 0.0f);
                    if (nc1 < N)
                        cu_gg_store<OUT_F32>(y, (int64_t)(m0 + mr1) * y_ld + nc1,
                                             v1 ? acc[mt][nt][3] : 0.0f);
                }
            }
        }
        __syncthreads();
    }
}

/* ================================================================== Pascal (sm_60/61) fallback */

__device__ __forceinline__ float cu_gg_dot_w32_a32(const RadGgmlW32Q8& w, const RadGgmlQ8_1& a) {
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

template <int T, bool OUT_F32, bool MOE>
__global__ void __launch_bounds__(256)
cu_gg_tiled_dp4a_kernel(const uint16_t* __restrict__ a, const RadGgmlQ8_1* __restrict__ a_q8,
                        int64_t a_ld, int64_t a_rows,
                        const uint8_t* __restrict__ w_base, const uint8_t* const* __restrict__ wtab,
                        size_t rb, size_t w_es,
                        const int32_t* __restrict__ sorted_tok,
                        const int32_t* __restrict__ expert_off,
                        int top_k, int sorted_a,
                        void* __restrict__ y, int64_t y_ld,
                        int M, int N, int K) {
    const int tid = (int)threadIdx.x;
    const int ty  = tid >> 4;
    const int tx  = tid & 15;

    int row_start = 0, row_end = M;
    const uint8_t* cur_w = w_base;
    int m_tile_base = (int)blockIdx.y * 64;
    if constexpr (MOE) {
        const int e = (int)blockIdx.y;
        row_start = expert_off[e];
        row_end   = expert_off[e + 1];
        if (row_start >= row_end) return;
        cur_w = cu_gg_expert_ptr(w_base, wtab, e, w_es);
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
                    if (a_q8) {
                        smem_a[tid] = a_q8[ar * (int64_t)n_units + u];
                    } else {
                        const uint16_t* ap = a + ar * a_ld + (int64_t)u * 32;
                        float xv[32];
                        #pragma unroll
                        for (int k = 0; k < 32; ++k) xv[k] = cu_gg_bf2f(ap[k]);
                        rad_ggml_quantize_q8_1(xv, &smem_a[tid]);
                    }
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
                for (int j = 0; j < 4; ++j)
                    acc[i][j] += cu_gg_dot_w32_a32(smem_w[tx * 4 + j], a_reg);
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
                    if (nc < N)
                        cu_gg_store<OUT_F32>(y, (int64_t)(m0 + mr) * y_ld + nc,
                                             valid ? acc[i][j] : 0.0f);
                }
            }
        }
        __syncthreads();
    }
}

/* ================================================================== Host dispatch */

bool cu_gg_has_tensor_cores() {
    static std::atomic<signed char> memo[64]{};
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) {
        (void)cudaGetLastError();
        return false;
    }
    signed char v = memo[dev].load(std::memory_order_relaxed);
    if (v == 0) {
        int maj = 0, min = 0;
        bool ok = false;
        if (cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess &&
            cudaDeviceGetAttribute(&min, cudaDevAttrComputeCapabilityMinor, dev) == cudaSuccess) {
            ok = (maj * 10 + min) >= 75;
        } else {
            (void)cudaGetLastError();
        }
        v = ok ? 2 : 1;
        memo[dev].store(v, std::memory_order_relaxed);
    }
    return v == 2;
}

int cu_gg_resolve(const RadArgs* a, const RadTensor& w, int64_t K, int* ty_out, size_t* rb_out) {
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

template <int T, bool OUT_F32, bool MOE>
void cu_gg_launch_one(bool use_tc, cudaStream_t stream,
                      const uint16_t* a, const RadGgmlQ8_1* a_q8, int64_t a_ld, int64_t a_rows,
                      const uint8_t* w_base, const uint8_t* const* wtab,
                      size_t rb, size_t w_es,
                      const int32_t* sorted_tok, const int32_t* expert_off,
                      int top_k, int sorted_a,
                      void* y, int64_t y_ld,
                      int M, int N, int K, int n_expert) {
    if (use_tc) {
        const dim3 grid((unsigned)((N + 127) / 128),
                        MOE ? (unsigned)n_expert : (unsigned)((M + 127) / 128), 1u);
        cu_gg_mma_i8_kernel<T, OUT_F32, MOE><<<grid, 256, 0, stream>>>(
            a, a_q8, a_ld, a_rows, w_base, wtab, rb, w_es, sorted_tok, expert_off, top_k, sorted_a,
            y, y_ld, M, N, K);
    } else {
        const dim3 grid((unsigned)((N + 63) / 64),
                        MOE ? (unsigned)n_expert : (unsigned)((M + 63) / 64), 1u);
        cu_gg_tiled_dp4a_kernel<T, OUT_F32, MOE><<<grid, 256, 0, stream>>>(
            a, a_q8, a_ld, a_rows, w_base, wtab, rb, w_es, sorted_tok, expert_off, top_k, sorted_a,
            y, y_ld, M, N, K);
    }
}

int64_t cu_gg_q8_scratch_bytes(int64_t a_rows, int64_t K) {
    if (a_rows <= 0 || K <= 0 || (K & 31) != 0) return 0;
    const int64_t raw = a_rows * (K >> 5) * (int64_t)sizeof(RadGgmlQ8_1);
    return (raw + 255) & ~255ll;
}

template <bool OUT_F32, bool MOE>
int cu_gg_dispatch(int ty, cudaStream_t stream,
                   const uint16_t* a, void* scratch, int64_t scratch_bytes,
                   int64_t a_ld, int64_t a_rows,
                   const uint8_t* w_base, const uint8_t* const* wtab,
                   size_t rb, size_t w_es,
                   const int32_t* sorted_tok, const int32_t* expert_off,
                   int top_k, int sorted_a,
                   void* y, int64_t y_ld,
                   int M, int N, int K, int n_expert) {
    const bool use_tc = cu_gg_has_tensor_cores();
    const RadGgmlQ8_1* a_q8 = nullptr;
    const int64_t need = cu_gg_q8_scratch_bytes(a_rows, K);
    if (scratch && scratch_bytes >= need && need > 0 && (MOE || N > 128)) {
        const int n_units = K >> 5;
        const int64_t total_slabs = a_rows * (int64_t)n_units;
        const unsigned qgrid = (unsigned)((total_slabs + 63) / 64);
        auto* qbuf = reinterpret_cast<RadGgmlQ8_1*>(scratch);
        cu_gg_quant_a_q8_kernel<<<qgrid, 256, 0, stream>>>(a, a_ld, a_rows, n_units, qbuf);
        a_q8 = qbuf;
    }
#define CU_GG_CASE(ENUM) \
    case ENUM: \
        cu_gg_launch_one<ENUM, OUT_F32, MOE>(use_tc, stream, a, a_q8, a_ld, a_rows, w_base, wtab, \
            rb, w_es, sorted_tok, expert_off, top_k, sorted_a, y, y_ld, M, N, K, n_expert); \
        return RAD_OK;
    switch (ty) {
        CU_GG_CASE(RAD_GG_Q4_0)
        CU_GG_CASE(RAD_GG_Q4_1)
        CU_GG_CASE(RAD_GG_Q5_0)
        CU_GG_CASE(RAD_GG_Q5_1)
        CU_GG_CASE(RAD_GG_Q8_0)
        CU_GG_CASE(RAD_GG_IQ4_NL)
        CU_GG_CASE(RAD_GG_Q2_K)
        CU_GG_CASE(RAD_GG_Q3_K)
        CU_GG_CASE(RAD_GG_Q4_K)
        CU_GG_CASE(RAD_GG_Q5_K)
        CU_GG_CASE(RAD_GG_Q6_K)
        CU_GG_CASE(RAD_GG_IQ4_XS)
        CU_GG_CASE(RAD_GG_IQ2_XXS)
        CU_GG_CASE(RAD_GG_IQ2_XS)
        CU_GG_CASE(RAD_GG_IQ2_S)
        CU_GG_CASE(RAD_GG_IQ3_XXS)
        CU_GG_CASE(RAD_GG_IQ3_S)
        CU_GG_CASE(RAD_GG_IQ1_S)
        CU_GG_CASE(RAD_GG_IQ1_M)
        CU_GG_CASE(RAD_GG_F32)
        default: return RAD_E_UNSUPPORTED;
    }
#undef CU_GG_CASE
}

int cu_gg_gemm_impl(const RadArgs* a, RadStream s, const char* nk, const char* kk, bool out_f32) {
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
    const int rc = cu_gg_resolve(a, W, K, &ty, &rb);
    if (rc < 0) return rc;

    const int64_t a_ld = A.stride[0] > 0 ? A.stride[0] : K;
    const int64_t y_ld = Y.stride[0] > 0 ? Y.stride[0] : N;
    const cudaStream_t stream = (cudaStream_t)s;

    if (out_f32) {
        return cu_gg_dispatch<true, false>(ty, stream,
            (const uint16_t*)A.data, a->scratch, a->scratch_bytes, a_ld, M,
            (const uint8_t*)W.data, nullptr, rb, 0,
            nullptr, nullptr, 1, 0, Y.data, y_ld, (int)M, (int)N, (int)K, 1);
    }
    return cu_gg_dispatch<false, false>(ty, stream,
        (const uint16_t*)A.data, a->scratch, a->scratch_bytes, a_ld, M,
        (const uint8_t*)W.data, nullptr, rb, 0,
        nullptr, nullptr, 1, 0, Y.data, y_ld, (int)M, (int)N, (int)K, 1);
}

}  // namespace

extern "C" int64_t cu_rad_gemm_nt_ggml_mma_scratch(const RadArgs* a) {
    if (!a || a->n_t < 1) return 0;
    const int64_t K = rad_param_geti(a->p, a->n_p, "K", a->t[0].rank >= 2 ? a->t[0].shape[1] : 0);
    const int64_t M = a->t[0].rank >= 2 ? a->t[0].shape[0] : rad_param_geti(a->p, a->n_p, "M", 0);
    return cu_gg_q8_scratch_bytes(M, K);
}

extern "C" int64_t cu_rad_logits_gemm_ggml_mma_scratch(const RadArgs* a) {
    if (!a || a->n_t < 1) return 0;
    const int64_t K = rad_param_geti(a->p, a->n_p, "n_embd", a->t[0].rank >= 2 ? a->t[0].shape[1] : 0);
    const int64_t M = a->t[0].rank >= 2 ? a->t[0].shape[0] : rad_param_geti(a->p, a->n_p, "M", 0);
    return cu_gg_q8_scratch_bytes(M, K);
}

extern "C" int64_t cu_rad_moe_gemm_ggml_mma_scratch(const RadArgs* a) {
    if (!a || a->n_t < 1) return 0;
    const int64_t K = rad_param_geti(a->p, a->n_p, "K", a->t[0].rank >= 2 ? a->t[0].shape[1] : 0);
    const int64_t rows = a->t[0].rank >= 2 ? a->t[0].shape[0] : rad_param_geti(a->p, a->n_p, "M", 0);
    return cu_gg_q8_scratch_bytes(rows, K);
}

extern "C" int cu_rad_gemm_nt_ggml_mma(const RadArgs* a, RadStream s) {
    return cu_gg_gemm_impl(a, s, "N", "K", false);
}

extern "C" int cu_rad_logits_gemm_ggml_mma(const RadArgs* a, RadStream s) {
    return cu_gg_gemm_impl(a, s, "n_vocab", "n_embd", true);
}

extern "C" int cu_rad_moe_gemm_ggml_mma(const RadArgs* a, RadStream s) {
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
    const int rc = cu_gg_resolve(a, W, K, &ty, &rb);
    if (rc < 0) return rc;

    const int64_t T = Y.shape[0];
    if (T <= 0) return RAD_OK;
    const int64_t a_ld = A.stride[0] > 0 ? A.stride[0] : K;
    const int64_t y_ld = Y.stride[0] > 0 ? Y.stride[0] : N;
    const bool is_wtab = (W.stride[0] == 0);
    const uint8_t* w_base = is_wtab ? nullptr : (const uint8_t*)W.data;
    const uint8_t* const* wtab = is_wtab ? (const uint8_t* const*)W.data : nullptr;
    const size_t w_es = is_wtab ? 0 : (size_t)N * rb;
    const cudaStream_t stream = (cudaStream_t)s;

    return cu_gg_dispatch<false, true>(ty, stream,
        (const uint16_t*)A.data, a->scratch, a->scratch_bytes, a_ld, A.shape[0],
        w_base, wtab, rb, w_es,
        (const int32_t*)sorted.data, (const int32_t*)off.data, (int)top_k, sorted_a,
        Y.data, y_ld, (int)T, (int)N, (int)K, (int)ne);
}
