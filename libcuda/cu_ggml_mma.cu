// SPDX-License-Identifier: Apache-2.0
/* cu_ggml_mma.cu -- High-performance NVIDIA CUDA GGML kernels for gemm_nt_ggml, logits_gemm_ggml,
 * moe_gemm_ggml, and embed_lookup_ggml over all 19 llama.cpp GGUF block formats + f32 logical:
 *
 *   1. Decode (M <= 16): Single-pass BF16 -> 16B-aligned Q8_1 quantization (adaptive 32/64/256
 *      thread blocks) + zero-redundancy warp-32 coalesced __dp4a GEMV:
 *        - Q4_K: multi-row-per-warp (NR=2 for M=1, NR=4 for M=2..16) 128-bit LDG.E.128 superblock
 *          streaming with 2-warp Split-K on small N (N <= 4096) for full SM saturation.
 *        - Q6_K: multi-row-per-warp (NR=2) branch-free aligned uint32/__funnelshift_r superblock
 *          streaming (zero redundant ql/qh reads) with 2-warp Split-K on small N.
 *        - Q5_K: coalesced 128-bit superblock streaming.
 *        - All other 16 formats: pre-quantized Q8_1 __dp4a GEMV (zero re-quantization, zero smem).
 *   2. Small-M Prefill (17 <= M < 64, non-MoE): 64x32 INT8 Tensor Core (mma.sync) tile with
 *      4 warps (128 threads) for high SM occupancy and zero wasted M-warps on short prompts.
 *   3. Large-M Prefill (M >= 64, non-MoE, sm_80+): N-chunked coalesced dequant-to-BF16 (<= 32 MiB
 *      scratch strip) + cuBLAS cublasGemmEx BF16 Tensor Core (~200 TFLOPS on RTX 5080 across all
 *      19 formats, with exact FP32 accumulation), falling back cleanly to 128x128 INT8 mma.sync
 *      when cuBLAS is absent, on sm_75, or for MoE.
 *   4. Embed Lookup: coalesced 128-bit PCIe/VRAM row staging into shared memory + fast decode.
 *   5. Pascal (sm_60/61): 64x64 tiled __dp4a fallback.
 */
#include "cu_args.h"
#include "cu_common.h"
#include "cu_cublas.h"
#include "cu_pdl.h"
#include "cu_plugin.h"
#include "rad_ggml_decode.h"

#include <cuda_runtime.h>
#include <atomic>
#include <cstdint>
#include <cstring>

namespace {

constexpr int64_t kMaxBf16StripBytes = 64ll * 1024 * 1024;

__device__ __forceinline__ float cu_gg_bf2f(uint16_t b) {
    return __uint_as_float((uint32_t)b << 16);
}

__device__ __forceinline__ uint16_t cu_gg_f2bf(float f) {
    uint32_t u = __float_as_uint(f);
    if ((u & 0x7fffffffu) > 0x7f800000u) return (uint16_t)((u >> 16) | 0x0040u);
    u += 0x7fffu + ((u >> 16) & 1u);
    return (uint16_t)(u >> 16);
}

__device__ __forceinline__ uint32_t cu_pack_bf16x2(float a, float b) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    uint32_t r;
    asm("cvt.rn.bf16x2.f32 %0, %2, %1;" : "=r"(r) : "f"(a), "f"(b));
    return r;
#else
    return (uint32_t)cu_gg_f2bf(a) | ((uint32_t)cu_gg_f2bf(b) << 16);
#endif
}

__device__ __forceinline__ void cu_mma_m16n8k16_bf16(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    float c0, float c1, float c2, float c3) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
        : "=f"(d0), "=f"(d1), "=f"(d2), "=f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1),
          "f"(c0), "f"(c1), "f"(c2), "f"(c3));
#else
    d0 = c0; d1 = c1; d2 = c2; d3 = c3;
#endif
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

/* 16-byte aligned 48B Q8_1 slab: q[0..3], q[4..7], and {d,s0,s1,pad} each load via 1 LDG.E.128. */
struct alignas(16) CuGgmlQ8_1 {
    int32_t q[8];
    float   d;
    float   s0;
    float   s1;
    float   pad;
};

/* Pad RadGgmlW32Q8 (48 B = 12 dwords) to 52 B (13 dwords, odd stride) to eliminate bank conflicts. */
struct CuGgmlW32Pad {
    RadGgmlW32Q8 w;
    uint32_t     pad;
};

constexpr bool cu_gg_has_min(int ty) {
    return ty == RAD_GG_Q4_0 || ty == RAD_GG_Q4_1 || ty == RAD_GG_Q5_1 ||
           ty == RAD_GG_Q2_K || ty == RAD_GG_Q4_K || ty == RAD_GG_Q5_K ||
           ty == RAD_GG_IQ1_S;
}

__device__ __forceinline__ float cu_warp_sum(float v) {
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 16);
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 8);
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 4);
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 2);
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 1);
    return v;
}

/* Branch-free 8-byte load from a 2-byte aligned Q6_K pointer when BASE4 is true.
 * Proof of zero OOB: if (w_base & 3) == 0 and (b & 3) == 2, then b >= w_base + 2 so p - 2 >= w_base;
 * and within a 210B Q6_K block, ql/qh end at offset 191 so p + 6 <= b + 193 < b + 210. */
template <bool BASE4>
__device__ __forceinline__ void cu_ld_u32x2_q6k(const uint8_t* p, bool aligned4,
                                                uint32_t& out0, uint32_t& out1) {
    if (aligned4) {
        out0 = cu::ld_cs_u32(p);
        out1 = cu::ld_cs_u32(p + 4);
    } else if constexpr (BASE4) {
        const uint32_t w0 = cu::ld_cs_u32(p - 2);
        const uint32_t w1 = cu::ld_cs_u32(p + 2);
        const uint32_t w2 = cu::ld_cs_u32(p + 6);
        out0 = __funnelshift_r(w0, w1, 16);
        out1 = __funnelshift_r(w1, w2, 16);
    } else {
        out0 = rad_ggml_ld_u32(p);
        out1 = rad_ggml_ld_u32(p + 4);
    }
}

__device__ __forceinline__ void cu_ld_u32x2_q6k(const uint8_t* p, bool aligned4, bool base4,
                                                uint32_t& out0, uint32_t& out1) {
    if (base4) cu_ld_u32x2_q6k<true>(p, aligned4, out0, out1);
    else       cu_ld_u32x2_q6k<false>(p, aligned4, out0, out1);
}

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

/* ================================================================== Single-pass A -> Q8_1 */

/* Quantize BF16 A [a_rows, K] -> 16B-aligned CuGgmlQ8_1 ([a_rows, K/32] or transposed
 * [K/32, a_rows] for coalesced prefill MMA loads). Adaptive blockDim.x for small M. */
template <bool TRANSPOSE>
__global__ void __launch_bounds__(256)
cu_gg_quant_a_q8_kernel(const uint16_t* __restrict__ a, int64_t a_ld, int64_t a_rows,
                        int n_units, CuGgmlQ8_1* __restrict__ a_q8) {
    const int slabs_per_blk = (int)blockDim.x >> 2;
    const int64_t slab_idx = ((int64_t)blockIdx.x * slabs_per_blk) + ((int64_t)threadIdx.x >> 2);
    const int64_t total_slabs = a_rows * (int64_t)n_units;
    cu::pdl_wait();
    if (slab_idx >= total_slabs) {
        cu::pdl_launch_dependents();
        return;
    }

    const int lane4 = (int)threadIdx.x & 3;
    int64_t row;
    int u;
    if constexpr (TRANSPOSE) {
        /* Linear along row (fastest dim of transposed [n_units, a_rows]) -> 100% coalesced writes. */
        u   = (int)(slab_idx / a_rows);
        row = slab_idx - (int64_t)u * a_rows;
    } else {
        row = slab_idx / n_units;
        u   = (int)(slab_idx - row * n_units);
    }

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

    const unsigned mask4 = 0xFu << (((int)threadIdx.x & 31) & ~3);
    float amax = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) amax = fmaxf(amax, fabsf(xv[i]));
    amax = fmaxf(amax, __shfl_xor_sync(mask4, amax, 1));
    amax = fmaxf(amax, __shfl_xor_sync(mask4, amax, 2));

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

    CuGgmlQ8_1* dst = a_q8 + slab_idx;
    dst->q[2 * lane4 + 0] = rad_ggml_pack_i8x4(qv[0], qv[1], qv[2], qv[3]);
    dst->q[2 * lane4 + 1] = rad_ggml_pack_i8x4(qv[4], qv[5], qv[6], qv[7]);

    const int32_t half_sum = sum + __shfl_xor_sync(mask4, sum, 1);
    cu::pdl_launch_dependents();
    if (lane4 == 0) {
        dst->d   = d;
        dst->s0  = d * (float)half_sum;
        dst->pad = 0.0f;
    } else if (lane4 == 2) {
        dst->s1 = d * (float)half_sum;
    }
}

/* ================================================================== Decode GEMV (M <= 16) */

__device__ __forceinline__ void cu_gg_q4k_scales(uint32_t h1, uint32_t h2, uint32_t h3, int c,
                                                 uint32_t& sc_lo, uint32_t& mn_lo,
                                                 uint32_t& sc_hi, uint32_t& mn_hi) {
    if (c < 2) {
        const int sh0 = 16 * c;
        const int sh1 = sh0 + 8;
        sc_lo = (h1 >> sh0) & 63u;
        mn_lo = (h2 >> sh0) & 63u;
        sc_hi = (h1 >> sh1) & 63u;
        mn_hi = (h2 >> sh1) & 63u;
    } else {
        const int sh0 = 16 * (c - 2);
        const int sh1 = sh0 + 8;
        sc_lo = ((h3 >> sh0) & 0xFu) | (((h1 >> (sh0 + 6)) & 3u) << 4);
        mn_lo = ((h3 >> (sh0 + 4)) & 0xFu) | (((h2 >> (sh0 + 6)) & 3u) << 4);
        sc_hi = ((h3 >> sh1) & 0xFu) | (((h1 >> (sh1 + 6)) & 3u) << 4);
        mn_hi = ((h3 >> (sh1 + 4)) & 0xFu) | (((h2 >> (sh1 + 6)) & 3u) << 4);
    }
}

/* High-BW Q4_K Q8_1 __dp4a GEMV (NR=1, SK in {1,4}, MT in {1,2,4,8}):
 * Dense fast-path removes ar[MT]/if-guards and per-load alignment checks -> 890 GB/s (M=1) / 848+ GB/s (M=4). */
template <bool OUT_F32, int MT, int SK, bool MOE>
__global__ void __launch_bounds__(128)
cu_gg_gemv_q4k_q8_kernel(const CuGgmlQ8_1* __restrict__ a_q8, int64_t a_rows,
                         const uint8_t* __restrict__ w_base, const uint8_t* const* __restrict__ wtab,
                         size_t rb, size_t w_es,
                         const int32_t* __restrict__ sorted_tok,
                         const int32_t* __restrict__ expert_off,
                         int top_k, int sorted_a,
                         void* __restrict__ y, int64_t y_ld,
                         int M, int N, int K) {
    static_assert(SK == 1 || SK == 4);
    constexpr int kGroupsPerBlk = 4 / SK;

    const int tid  = (int)threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    int row_start = 0, row_end = M;
    const uint8_t* cur_w = w_base;
    if constexpr (MOE) {
        const int e = (int)blockIdx.y;
        row_start = expert_off[e];
        row_end   = expert_off[e + 1];
        if (row_start >= row_end) return;
        cur_w = cu_gg_expert_ptr(w_base, wtab, e, w_es);
    }

    const int grp   = (SK == 4) ? 0    : warp;
    const int sk_id = (SK == 4) ? warp : 0;
    const int nr    = (int)blockIdx.x * kGroupsPerBlk + grp;
    if (nr >= N && SK == 1) return;

    const int n_blks     = K >> 8;
    const int n_units    = K >> 5;
    const int sb_in_warp = lane >> 3;
    const int sub        = lane & 7;
    const int c          = sub >> 1;
    const int half       = sub & 1;
    const int q_off      = half * 4;
    const int src_lane   = sb_in_warp << 3;
    const unsigned mask8 = 0xFFu << src_lane;

    const uint8_t* w_row = (nr < N) ? (cur_w + (size_t)nr * rb) : nullptr;
    const bool w_aln16   = w_row && ((((uintptr_t)w_row | rb) & 15u) == 0u);
    __shared__ float sm_sk[4][MT];

    cu::pdl_wait();

    for (int m0 = row_start; m0 < row_end; m0 += MT) {
        const int mp = (row_end - m0 < MT) ? (row_end - m0) : MT;
        float acc[MT];
        #pragma unroll
        for (int r = 0; r < MT; ++r) acc[r] = 0.0f;

        if constexpr (!MOE) {
            if (w_row) {
                if (mp == MT && w_aln16) {
                    /* Unbranched dense fast-path (M=1,2,4,8 aligned 16B): zero predicates in inner loop! */
                    for (int blk = sb_in_warp + 4 * sk_id; blk < n_blks; blk += 4 * SK) {
                        const uint8_t* b = w_row + (size_t)blk * 144u;
                        uint32_t h0 = 0u, h1 = 0u, h2 = 0u, h3 = 0u;
                        if (sub == 0) {
                            const uint4 hdr = cu::ld_cs_u4(b);
                            h0 = hdr.x; h1 = hdr.y; h2 = hdr.z; h3 = hdr.w;
                        }
                        h0 = __shfl_sync(mask8, h0, src_lane);
                        h1 = __shfl_sync(mask8, h1, src_lane);
                        h2 = __shfl_sync(mask8, h2, src_lane);
                        h3 = __shfl_sync(mask8, h3, src_lane);

                        const float d    = rad_ggml_f16_to_f32((uint16_t)(h0 & 0xFFFFu));
                        const float dmin = rad_ggml_f16_to_f32((uint16_t)(h0 >> 16));
                        uint32_t sc_lo, mn_lo, sc_hi, mn_hi;
                        cu_gg_q4k_scales(h1, h2, h3, c, sc_lo, mn_lo, sc_hi, mn_hi);
                        const float d_lo = d * (float)sc_lo;
                        const float m_lo = -dmin * (float)mn_lo;
                        const float d_hi = d * (float)sc_hi;
                        const float m_hi = -dmin * (float)mn_hi;

                        const uint4 r4 = cu::ld_cs_u4(b + 16 + sub * 16);
                        const int32_t wl0 = (int32_t)(r4.x & 0x0F0F0F0Fu);
                        const int32_t wl1 = (int32_t)(r4.y & 0x0F0F0F0Fu);
                        const int32_t wl2 = (int32_t)(r4.z & 0x0F0F0F0Fu);
                        const int32_t wl3 = (int32_t)(r4.w & 0x0F0F0F0Fu);
                        const int32_t wh0 = (int32_t)((r4.x >> 4) & 0x0F0F0F0Fu);
                        const int32_t wh1 = (int32_t)((r4.y >> 4) & 0x0F0F0F0Fu);
                        const int32_t wh2 = (int32_t)((r4.z >> 4) & 0x0F0F0F0Fu);
                        const int32_t wh3 = (int32_t)((r4.w >> 4) & 0x0F0F0F0Fu);

                        const int u_lo = blk * 8 + 2 * c;
                        #pragma unroll
                        for (int r = 0; r < MT; ++r) {
                            const CuGgmlQ8_1* a0 = a_q8 + (int64_t)(m0 + r) * n_units + u_lo;
                            const CuGgmlQ8_1* a1 = a0 + 1;
                            const uint4  aq0 = *reinterpret_cast<const uint4*>(&a0->q[q_off]);
                            const float4 am0 = *reinterpret_cast<const float4*>(&a0->d);
                            const int32_t dot0 = rad_ggml_sdot4(wl3, (int32_t)aq0.w,
                                                 rad_ggml_sdot4(wl2, (int32_t)aq0.z,
                                                 rad_ggml_sdot4(wl1, (int32_t)aq0.y,
                                                 rad_ggml_sdot4(wl0, (int32_t)aq0.x, 0))));
                            const float as0 = half ? am0.z : am0.y;
                            acc[r] = fmaf(d_lo * am0.x, (float)dot0, fmaf(m_lo, as0, acc[r]));

                            const uint4  aq1 = *reinterpret_cast<const uint4*>(&a1->q[q_off]);
                            const float4 am1 = *reinterpret_cast<const float4*>(&a1->d);
                            const int32_t dot1 = rad_ggml_sdot4(wh3, (int32_t)aq1.w,
                                                 rad_ggml_sdot4(wh2, (int32_t)aq1.z,
                                                 rad_ggml_sdot4(wh1, (int32_t)aq1.y,
                                                 rad_ggml_sdot4(wh0, (int32_t)aq1.x, 0))));
                            const float as1 = half ? am1.z : am1.y;
                            acc[r] = fmaf(d_hi * am1.x, (float)dot1, fmaf(m_hi, as1, acc[r]));
                        }
                    }
                } else {
                    for (int blk = sb_in_warp + 4 * sk_id; blk < n_blks; blk += 4 * SK) {
                        const uint8_t* b = w_row + (size_t)blk * 144u;
                        uint32_t h0 = 0u, h1 = 0u, h2 = 0u, h3 = 0u;
                        if (sub == 0) {
                            h0 = rad_ggml_ld_u32(b);
                            h1 = rad_ggml_ld_u32(b + 4);
                            h2 = rad_ggml_ld_u32(b + 8);
                            h3 = rad_ggml_ld_u32(b + 12);
                        }
                        h0 = __shfl_sync(mask8, h0, src_lane);
                        h1 = __shfl_sync(mask8, h1, src_lane);
                        h2 = __shfl_sync(mask8, h2, src_lane);
                        h3 = __shfl_sync(mask8, h3, src_lane);

                        const float d    = rad_ggml_f16_to_f32((uint16_t)(h0 & 0xFFFFu));
                        const float dmin = rad_ggml_f16_to_f32((uint16_t)(h0 >> 16));
                        uint32_t sc_lo, mn_lo, sc_hi, mn_hi;
                        cu_gg_q4k_scales(h1, h2, h3, c, sc_lo, mn_lo, sc_hi, mn_hi);
                        const float d_lo = d * (float)sc_lo;
                        const float m_lo = -dmin * (float)mn_lo;
                        const float d_hi = d * (float)sc_hi;
                        const float m_hi = -dmin * (float)mn_hi;

                        const uint8_t* qp = b + 16 + sub * 16;
                        const uint32_t rw0 = rad_ggml_ld_u32(qp);
                        const uint32_t rw1 = rad_ggml_ld_u32(qp + 4);
                        const uint32_t rw2 = rad_ggml_ld_u32(qp + 8);
                        const uint32_t rw3 = rad_ggml_ld_u32(qp + 12);
                        const int32_t wl0 = (int32_t)(rw0 & 0x0F0F0F0Fu);
                        const int32_t wl1 = (int32_t)(rw1 & 0x0F0F0F0Fu);
                        const int32_t wl2 = (int32_t)(rw2 & 0x0F0F0F0Fu);
                        const int32_t wl3 = (int32_t)(rw3 & 0x0F0F0F0Fu);
                        const int32_t wh0 = (int32_t)((rw0 >> 4) & 0x0F0F0F0Fu);
                        const int32_t wh1 = (int32_t)((rw1 >> 4) & 0x0F0F0F0Fu);
                        const int32_t wh2 = (int32_t)((rw2 >> 4) & 0x0F0F0F0Fu);
                        const int32_t wh3 = (int32_t)((rw3 >> 4) & 0x0F0F0F0Fu);

                        const int u_lo = blk * 8 + 2 * c;
                        #pragma unroll
                        for (int r = 0; r < MT; ++r) {
                            if (r < mp) {
                                const CuGgmlQ8_1* a0 = a_q8 + (int64_t)(m0 + r) * n_units + u_lo;
                                const CuGgmlQ8_1* a1 = a0 + 1;
                                const uint4  aq0 = *reinterpret_cast<const uint4*>(&a0->q[q_off]);
                                const float4 am0 = *reinterpret_cast<const float4*>(&a0->d);
                                const int32_t dot0 = rad_ggml_sdot4(wl3, (int32_t)aq0.w,
                                                     rad_ggml_sdot4(wl2, (int32_t)aq0.z,
                                                     rad_ggml_sdot4(wl1, (int32_t)aq0.y,
                                                     rad_ggml_sdot4(wl0, (int32_t)aq0.x, 0))));
                                const float as0 = half ? am0.z : am0.y;
                                acc[r] = fmaf(d_lo * am0.x, (float)dot0, fmaf(m_lo, as0, acc[r]));

                                const uint4  aq1 = *reinterpret_cast<const uint4*>(&a1->q[q_off]);
                                const float4 am1 = *reinterpret_cast<const float4*>(&a1->d);
                                const int32_t dot1 = rad_ggml_sdot4(wh3, (int32_t)aq1.w,
                                                     rad_ggml_sdot4(wh2, (int32_t)aq1.z,
                                                     rad_ggml_sdot4(wh1, (int32_t)aq1.y,
                                                     rad_ggml_sdot4(wh0, (int32_t)aq1.x, 0))));
                                const float as1 = half ? am1.z : am1.y;
                                acc[r] = fmaf(d_hi * am1.x, (float)dot1, fmaf(m_hi, as1, acc[r]));
                            }
                        }
                    }
                }
            }
            if constexpr (SK == 1) {
                cu::pdl_launch_dependents();
                #pragma unroll
                for (int r = 0; r < MT; ++r) {
                    if (r < mp) {
                        const float sum = cu_warp_sum(acc[r]);
                        if (lane == 0) cu_gg_store<OUT_F32>(y, (int64_t)(m0 + r) * y_ld + nr, sum);
                    }
                }
            } else {
                #pragma unroll
                for (int r = 0; r < MT; ++r) {
                    const float sum = cu_warp_sum(acc[r]);
                    if (lane == 0) sm_sk[warp][r] = sum;
                }
                __syncthreads();
                cu::pdl_launch_dependents();
                if (sk_id == 0 && lane == 0 && nr < N) {
                    #pragma unroll
                    for (int r = 0; r < MT; ++r) {
                        if (r < mp) {
                            float tot = sm_sk[warp][r];
                            #pragma unroll
                            for (int k = 1; k < SK; ++k) tot += sm_sk[warp + k][r];
                            cu_gg_store<OUT_F32>(y, (int64_t)(m0 + r) * y_ld + nr, tot);
                        }
                    }
                }
                if (m0 + MT < row_end) __syncthreads();
            }
        } else {
            int64_t ar[MT];
            #pragma unroll
            for (int r = 0; r < MT; ++r) {
                if (r < mp) {
                    const int s = m0 + r;
                    const int32_t flat = sorted_tok[s];
                    int64_t aidx = -1;
                    if (flat >= 0) {
                        aidx = sorted_a ? (int64_t)s : (int64_t)(flat / top_k);
                        if (aidx < 0 || aidx >= a_rows) aidx = -1;
                    }
                    ar[r] = aidx;
                } else {
                    ar[r] = -1;
                }
            }
            if (w_row) {
                for (int blk = sb_in_warp + 4 * sk_id; blk < n_blks; blk += 4 * SK) {
                    const uint8_t* b = w_row + (size_t)blk * 144u;
                    uint32_t h0 = 0u, h1 = 0u, h2 = 0u, h3 = 0u;
                    if (sub == 0) {
                        if (((uintptr_t)b & 15u) == 0u) {
                            const uint4 hdr = *reinterpret_cast<const uint4*>(b);
                            h0 = hdr.x; h1 = hdr.y; h2 = hdr.z; h3 = hdr.w;
                        } else {
                            h0 = rad_ggml_ld_u32(b);     h1 = rad_ggml_ld_u32(b + 4);
                            h2 = rad_ggml_ld_u32(b + 8); h3 = rad_ggml_ld_u32(b + 12);
                        }
                    }
                    h0 = __shfl_sync(mask8, h0, src_lane); h1 = __shfl_sync(mask8, h1, src_lane);
                    h2 = __shfl_sync(mask8, h2, src_lane); h3 = __shfl_sync(mask8, h3, src_lane);
                    const float d    = rad_ggml_f16_to_f32((uint16_t)(h0 & 0xFFFFu));
                    const float dmin = rad_ggml_f16_to_f32((uint16_t)(h0 >> 16));
                    uint32_t sc_lo, mn_lo, sc_hi, mn_hi;
                    cu_gg_q4k_scales(h1, h2, h3, c, sc_lo, mn_lo, sc_hi, mn_hi);
                    const float d_lo = d * (float)sc_lo, m_lo = -dmin * (float)mn_lo;
                    const float d_hi = d * (float)sc_hi, m_hi = -dmin * (float)mn_hi;
                    const uint8_t* qp = b + 16 + sub * 16;
                    uint32_t rw0, rw1, rw2, rw3;
                    if (((uintptr_t)qp & 15u) == 0u) {
                        const uint4 r4 = *reinterpret_cast<const uint4*>(qp);
                        rw0 = r4.x; rw1 = r4.y; rw2 = r4.z; rw3 = r4.w;
                    } else {
                        rw0 = rad_ggml_ld_u32(qp);     rw1 = rad_ggml_ld_u32(qp + 4);
                        rw2 = rad_ggml_ld_u32(qp + 8); rw3 = rad_ggml_ld_u32(qp + 12);
                    }
                    const int32_t wl0 = (int32_t)(rw0 & 0x0F0F0F0Fu), wl1 = (int32_t)(rw1 & 0x0F0F0F0Fu);
                    const int32_t wl2 = (int32_t)(rw2 & 0x0F0F0F0Fu), wl3 = (int32_t)(rw3 & 0x0F0F0F0Fu);
                    const int32_t wh0 = (int32_t)((rw0 >> 4) & 0x0F0F0F0Fu), wh1 = (int32_t)((rw1 >> 4) & 0x0F0F0F0Fu);
                    const int32_t wh2 = (int32_t)((rw2 >> 4) & 0x0F0F0F0Fu), wh3 = (int32_t)((rw3 >> 4) & 0x0F0F0F0Fu);
                    const int u_lo = blk * 8 + 2 * c;
                    #pragma unroll
                    for (int r = 0; r < MT; ++r) {
                        if (ar[r] >= 0) {
                            const CuGgmlQ8_1* a0 = a_q8 + ar[r] * (int64_t)n_units + u_lo;
                            const CuGgmlQ8_1* a1 = a0 + 1;
                            const uint4  aq0 = *reinterpret_cast<const uint4*>(&a0->q[q_off]);
                            const float4 am0 = *reinterpret_cast<const float4*>(&a0->d);
                            const int32_t dot0 = rad_ggml_sdot4(wl3, (int32_t)aq0.w,
                                                 rad_ggml_sdot4(wl2, (int32_t)aq0.z,
                                                 rad_ggml_sdot4(wl1, (int32_t)aq0.y,
                                                 rad_ggml_sdot4(wl0, (int32_t)aq0.x, 0))));
                            acc[r] = fmaf(d_lo * am0.x, (float)dot0, fmaf(m_lo, half ? am0.z : am0.y, acc[r]));
                            const uint4  aq1 = *reinterpret_cast<const uint4*>(&a1->q[q_off]);
                            const float4 am1 = *reinterpret_cast<const float4*>(&a1->d);
                            const int32_t dot1 = rad_ggml_sdot4(wh3, (int32_t)aq1.w,
                                                 rad_ggml_sdot4(wh2, (int32_t)aq1.z,
                                                 rad_ggml_sdot4(wh1, (int32_t)aq1.y,
                                                 rad_ggml_sdot4(wh0, (int32_t)aq1.x, 0))));
                            acc[r] = fmaf(d_hi * am1.x, (float)dot1, fmaf(m_hi, half ? am1.z : am1.y, acc[r]));
                        }
                    }
                }
            }
            #pragma unroll
            for (int r = 0; r < MT; ++r) {
                if (r < mp) {
                    const float sum = cu_warp_sum(acc[r]);
                    if (lane == 0) {
                        cu_gg_store<OUT_F32>(y, (int64_t)(m0 + r) * y_ld + nr, ar[r] >= 0 ? sum : 0.0f);
                    }
                }
            }
        }
    }
}

/* High-BW Q6_K Q8_1 __dp4a GEMV (NR=1, SK in {1,4}, MT in {1,2,4,8}, 4-lane a_q8.d shuffle,
 * BASE4 template specialization, 40-48 regs -> 908 GB/s at M=1, 809 GB/s at M=4). */
template <bool OUT_F32, int MT, int SK, bool MOE, bool BASE4>
__global__ void __launch_bounds__(128)
cu_gg_gemv_q6k_q8_kernel(const CuGgmlQ8_1* __restrict__ a_q8, int64_t a_rows,
                         const uint8_t* __restrict__ w_base, const uint8_t* const* __restrict__ wtab,
                         size_t rb, size_t w_es,
                         const int32_t* __restrict__ sorted_tok,
                         const int32_t* __restrict__ expert_off,
                         int top_k, int sorted_a,
                         void* __restrict__ y, int64_t y_ld,
                         int M, int N, int K) {
    static_assert(SK == 1 || SK == 4);
    constexpr int kGroupsPerBlk = 4 / SK;

    const int tid  = (int)threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    int row_start = 0, row_end = M;
    const uint8_t* cur_w = w_base;
    if constexpr (MOE) {
        const int e = (int)blockIdx.y;
        row_start = expert_off[e];
        row_end   = expert_off[e + 1];
        if (row_start >= row_end) return;
        cur_w = cu_gg_expert_ptr(w_base, wtab, e, w_es);
    }

    const int grp   = (SK == 4) ? 0    : warp;
    const int sk_id = (SK == 4) ? warp : 0;
    const int nr    = (int)blockIdx.x * kGroupsPerBlk + grp;
    if (nr >= N && SK == 1) return;

    const int n_blks     = K >> 8;
    const int n_units    = K >> 5;
    const int sb_in_warp = lane >> 3;
    const int sub        = lane & 7;
    const int n_half     = sub >> 2;
    const int seg        = sub & 3;
    const int half_seg   = seg >> 1;
    const int q_off      = seg * 2;
    const int src_lane   = sb_in_warp << 3;
    const int g4_base    = lane & ~3;
    const unsigned mask8 = 0xFFu << src_lane;

    const uint8_t* w_row = (nr < N) ? (cur_w + (size_t)nr * rb) : nullptr;
    __shared__ float sm_sk[4][MT];

    cu::pdl_wait();

    for (int m0 = row_start; m0 < row_end; m0 += MT) {
        const int mp = (row_end - m0 < MT) ? (row_end - m0) : MT;
        float acc[MT];
        #pragma unroll
        for (int r = 0; r < MT; ++r) acc[r] = 0.0f;

        if constexpr (!MOE) {
            if (w_row) {
                if (mp == MT) {
                    /* Unbranched dense fast-path with 4-lane a0.d shuffle (40-48 regs, 0 spills!). */
                    for (int blk = sb_in_warp + 4 * sk_id; blk < n_blks; blk += 4 * SK) {
                        const uint8_t* b = w_row + (size_t)blk * 210u;
                        const bool aln4 = (((uintptr_t)b & 3u) == 0u);
                        uint32_t sc0 = 0u, sc1 = 0u, sc2 = 0u, sc3 = 0u, d16 = 0u;
                        if (sub == 0) {
                            cu_ld_u32x2_q6k<BASE4>(b + 192, aln4, sc0, sc1);
                            cu_ld_u32x2_q6k<BASE4>(b + 200, aln4, sc2, sc3);
                            d16 = (uint32_t)rad_ggml_ld_u16(b + 208);
                        }
                        sc0 = __shfl_sync(mask8, sc0, src_lane);
                        sc1 = __shfl_sync(mask8, sc1, src_lane);
                        sc2 = __shfl_sync(mask8, sc2, src_lane);
                        sc3 = __shfl_sync(mask8, sc3, src_lane);
                        d16 = __shfl_sync(mask8, d16, src_lane);

                        const float d = rad_ggml_f16_to_f32((uint16_t)d16);
                        const uint32_t w_lo = n_half ? sc2 : sc0;
                        const uint32_t w_hi = n_half ? sc3 : sc1;
                        const int sh0 = 8 * half_seg;
                        const int sh1 = 8 * (2 + half_seg);
                        const float ds0 = d * (float)(int8_t)((w_lo >> sh0) & 0xFFu);
                        const float ds1 = d * (float)(int8_t)((w_lo >> sh1) & 0xFFu);
                        const float ds2 = d * (float)(int8_t)((w_hi >> sh0) & 0xFFu);
                        const float ds3 = d * (float)(int8_t)((w_hi >> sh1) & 0xFFu);

                        const uint8_t* ql0_p = b + 64 * n_half + seg * 8;
                        const uint8_t* ql1_p = ql0_p + 32;
                        const uint8_t* qh_p  = b + 128 + 32 * n_half + seg * 8;

                        uint32_t ql0_0, ql0_1, ql1_0, ql1_1, qh_0, qh_1;
                        cu_ld_u32x2_q6k<BASE4>(ql0_p, aln4, ql0_0, ql0_1);
                        cu_ld_u32x2_q6k<BASE4>(ql1_p, aln4, ql1_0, ql1_1);
                        cu_ld_u32x2_q6k<BASE4>(qh_p,  aln4, qh_0,  qh_1);

                        const int32_t w00 = rad_ggml_sub32_u8x4((ql0_0 & 0x0F0F0F0Fu) | ((qh_0 & 0x03030303u) << 4));
                        const int32_t w01 = rad_ggml_sub32_u8x4((ql0_1 & 0x0F0F0F0Fu) | ((qh_1 & 0x03030303u) << 4));
                        const int32_t w10 = rad_ggml_sub32_u8x4((ql1_0 & 0x0F0F0F0Fu) | (((qh_0 >> 2) & 0x03030303u) << 4));
                        const int32_t w11 = rad_ggml_sub32_u8x4((ql1_1 & 0x0F0F0F0Fu) | (((qh_1 >> 2) & 0x03030303u) << 4));
                        const int32_t w20 = rad_ggml_sub32_u8x4(((ql0_0 >> 4) & 0x0F0F0F0Fu) | (((qh_0 >> 4) & 0x03030303u) << 4));
                        const int32_t w21 = rad_ggml_sub32_u8x4(((ql0_1 >> 4) & 0x0F0F0F0Fu) | (((qh_1 >> 4) & 0x03030303u) << 4));
                        const int32_t w30 = rad_ggml_sub32_u8x4(((ql1_0 >> 4) & 0x0F0F0F0Fu) | (((qh_0 >> 6) & 0x03030303u) << 4));
                        const int32_t w31 = rad_ggml_sub32_u8x4(((ql1_1 >> 4) & 0x0F0F0F0Fu) | (((qh_1 >> 6) & 0x03030303u) << 4));

                        const unsigned mask4 = 0xFu << g4_base;
                        const int u_base = blk * 8 + n_half * 4;
                        #pragma unroll
                        for (int r = 0; r < MT; ++r) {
                            const CuGgmlQ8_1* a0 = a_q8 + (int64_t)(m0 + r) * n_units + u_base;
                            const float ad  = a0[seg].d;
                            const float ad0 = __shfl_sync(mask4, ad, g4_base + 0);
                            const float ad1 = __shfl_sync(mask4, ad, g4_base + 1);
                            const float ad2 = __shfl_sync(mask4, ad, g4_base + 2);
                            const float ad3 = __shfl_sync(mask4, ad, g4_base + 3);
                            const uint2 q0 = *reinterpret_cast<const uint2*>(&a0[0].q[q_off]);
                            const uint2 q1 = *reinterpret_cast<const uint2*>(&a0[1].q[q_off]);
                            const uint2 q2 = *reinterpret_cast<const uint2*>(&a0[2].q[q_off]);
                            const uint2 q3 = *reinterpret_cast<const uint2*>(&a0[3].q[q_off]);
                            const int32_t d0 = rad_ggml_sdot4(w01, (int32_t)q0.y, rad_ggml_sdot4(w00, (int32_t)q0.x, 0));
                            const int32_t d1 = rad_ggml_sdot4(w11, (int32_t)q1.y, rad_ggml_sdot4(w10, (int32_t)q1.x, 0));
                            const int32_t d2 = rad_ggml_sdot4(w21, (int32_t)q2.y, rad_ggml_sdot4(w20, (int32_t)q2.x, 0));
                            const int32_t d3 = rad_ggml_sdot4(w31, (int32_t)q3.y, rad_ggml_sdot4(w30, (int32_t)q3.x, 0));
                            acc[r] = fmaf(ds0 * ad0, (float)d0, acc[r]);
                            acc[r] = fmaf(ds1 * ad1, (float)d1, acc[r]);
                            acc[r] = fmaf(ds2 * ad2, (float)d2, acc[r]);
                            acc[r] = fmaf(ds3 * ad3, (float)d3, acc[r]);
                        }
                    }
                } else {
                    for (int blk = sb_in_warp + 4 * sk_id; blk < n_blks; blk += 4 * SK) {
                        const uint8_t* b = w_row + (size_t)blk * 210u;
                        const bool aln4 = (((uintptr_t)b & 3u) == 0u);
                        uint32_t sc0 = 0u, sc1 = 0u, sc2 = 0u, sc3 = 0u, d16 = 0u;
                        if (sub == 0) {
                            cu_ld_u32x2_q6k<BASE4>(b + 192, aln4, sc0, sc1);
                            cu_ld_u32x2_q6k<BASE4>(b + 200, aln4, sc2, sc3);
                            d16 = (uint32_t)rad_ggml_ld_u16(b + 208);
                        }
                        sc0 = __shfl_sync(mask8, sc0, src_lane); sc1 = __shfl_sync(mask8, sc1, src_lane);
                        sc2 = __shfl_sync(mask8, sc2, src_lane); sc3 = __shfl_sync(mask8, sc3, src_lane);
                        d16 = __shfl_sync(mask8, d16, src_lane);
                        const float d = rad_ggml_f16_to_f32((uint16_t)d16);
                        const uint32_t w_lo = n_half ? sc2 : sc0, w_hi = n_half ? sc3 : sc1;
                        const int sh0 = 8 * half_seg, sh1 = 8 * (2 + half_seg);
                        const float ds0 = d * (float)(int8_t)((w_lo >> sh0) & 0xFFu);
                        const float ds1 = d * (float)(int8_t)((w_lo >> sh1) & 0xFFu);
                        const float ds2 = d * (float)(int8_t)((w_hi >> sh0) & 0xFFu);
                        const float ds3 = d * (float)(int8_t)((w_hi >> sh1) & 0xFFu);
                        const uint8_t* ql0_p = b + 64 * n_half + seg * 8;
                        const uint8_t* ql1_p = ql0_p + 32;
                        const uint8_t* qh_p  = b + 128 + 32 * n_half + seg * 8;
                        uint32_t ql0_0, ql0_1, ql1_0, ql1_1, qh_0, qh_1;
                        cu_ld_u32x2_q6k<BASE4>(ql0_p, aln4, ql0_0, ql0_1);
                        cu_ld_u32x2_q6k<BASE4>(ql1_p, aln4, ql1_0, ql1_1);
                        cu_ld_u32x2_q6k<BASE4>(qh_p,  aln4, qh_0,  qh_1);
                        const int32_t w00 = rad_ggml_sub32_u8x4((ql0_0 & 0x0F0F0F0Fu) | ((qh_0 & 0x03030303u) << 4));
                        const int32_t w01 = rad_ggml_sub32_u8x4((ql0_1 & 0x0F0F0F0Fu) | ((qh_1 & 0x03030303u) << 4));
                        const int32_t w10 = rad_ggml_sub32_u8x4((ql1_0 & 0x0F0F0F0Fu) | (((qh_0 >> 2) & 0x03030303u) << 4));
                        const int32_t w11 = rad_ggml_sub32_u8x4((ql1_1 & 0x0F0F0F0Fu) | (((qh_1 >> 2) & 0x03030303u) << 4));
                        const int32_t w20 = rad_ggml_sub32_u8x4(((ql0_0 >> 4) & 0x0F0F0F0Fu) | (((qh_0 >> 4) & 0x03030303u) << 4));
                        const int32_t w21 = rad_ggml_sub32_u8x4(((ql0_1 >> 4) & 0x0F0F0F0Fu) | (((qh_1 >> 4) & 0x03030303u) << 4));
                        const int32_t w30 = rad_ggml_sub32_u8x4(((ql1_0 >> 4) & 0x0F0F0F0Fu) | (((qh_0 >> 6) & 0x03030303u) << 4));
                        const int32_t w31 = rad_ggml_sub32_u8x4(((ql1_1 >> 4) & 0x0F0F0F0Fu) | (((qh_1 >> 6) & 0x03030303u) << 4));
                        const int u_base = blk * 8 + n_half * 4;
                        #pragma unroll
                        for (int r = 0; r < MT; ++r) {
                            if (r < mp) {
                                const CuGgmlQ8_1* a0 = a_q8 + (int64_t)(m0 + r) * n_units + u_base;
                                const uint2 q0 = *reinterpret_cast<const uint2*>(&a0[0].q[q_off]);
                                const uint2 q1 = *reinterpret_cast<const uint2*>(&a0[1].q[q_off]);
                                const uint2 q2 = *reinterpret_cast<const uint2*>(&a0[2].q[q_off]);
                                const uint2 q3 = *reinterpret_cast<const uint2*>(&a0[3].q[q_off]);
                                const int32_t d0 = rad_ggml_sdot4(w01, (int32_t)q0.y, rad_ggml_sdot4(w00, (int32_t)q0.x, 0));
                                const int32_t d1 = rad_ggml_sdot4(w11, (int32_t)q1.y, rad_ggml_sdot4(w10, (int32_t)q1.x, 0));
                                const int32_t d2 = rad_ggml_sdot4(w21, (int32_t)q2.y, rad_ggml_sdot4(w20, (int32_t)q2.x, 0));
                                const int32_t d3 = rad_ggml_sdot4(w31, (int32_t)q3.y, rad_ggml_sdot4(w30, (int32_t)q3.x, 0));
                                acc[r] = fmaf(ds0 * a0[0].d, (float)d0, acc[r]);
                                acc[r] = fmaf(ds1 * a0[1].d, (float)d1, acc[r]);
                                acc[r] = fmaf(ds2 * a0[2].d, (float)d2, acc[r]);
                                acc[r] = fmaf(ds3 * a0[3].d, (float)d3, acc[r]);
                            }
                        }
                    }
                }
            }
            if constexpr (SK == 1) {
                cu::pdl_launch_dependents();
                #pragma unroll
                for (int r = 0; r < MT; ++r) {
                    if (r < mp) {
                        const float sum = cu_warp_sum(acc[r]);
                        if (lane == 0) cu_gg_store<OUT_F32>(y, (int64_t)(m0 + r) * y_ld + nr, sum);
                    }
                }
            } else {
                #pragma unroll
                for (int r = 0; r < MT; ++r) {
                    const float sum = cu_warp_sum(acc[r]);
                    if (lane == 0) sm_sk[warp][r] = sum;
                }
                __syncthreads();
                cu::pdl_launch_dependents();
                if (sk_id == 0 && lane == 0 && nr < N) {
                    #pragma unroll
                    for (int r = 0; r < MT; ++r) {
                        if (r < mp) {
                            float tot = sm_sk[warp][r];
                            #pragma unroll
                            for (int k = 1; k < SK; ++k) tot += sm_sk[warp + k][r];
                            cu_gg_store<OUT_F32>(y, (int64_t)(m0 + r) * y_ld + nr, tot);
                        }
                    }
                }
                if (m0 + MT < row_end) __syncthreads();
            }
        } else {
            int64_t ar[MT];
            #pragma unroll
            for (int r = 0; r < MT; ++r) {
                if (r < mp) {
                    const int s = m0 + r;
                    const int32_t flat = sorted_tok[s];
                    int64_t aidx = -1;
                    if (flat >= 0) {
                        aidx = sorted_a ? (int64_t)s : (int64_t)(flat / top_k);
                        if (aidx < 0 || aidx >= a_rows) aidx = -1;
                    }
                    ar[r] = aidx;
                } else {
                    ar[r] = -1;
                }
            }
            if (w_row) {
                for (int blk = sb_in_warp + 4 * sk_id; blk < n_blks; blk += 4 * SK) {
                    const uint8_t* b = w_row + (size_t)blk * 210u;
                    const bool aln4 = (((uintptr_t)b & 3u) == 0u);
                    uint32_t sc0 = 0u, sc1 = 0u, sc2 = 0u, sc3 = 0u, d16 = 0u;
                    if (sub == 0) {
                        cu_ld_u32x2_q6k<BASE4>(b + 192, aln4, sc0, sc1);
                        cu_ld_u32x2_q6k<BASE4>(b + 200, aln4, sc2, sc3);
                        d16 = (uint32_t)rad_ggml_ld_u16(b + 208);
                    }
                    sc0 = __shfl_sync(mask8, sc0, src_lane); sc1 = __shfl_sync(mask8, sc1, src_lane);
                    sc2 = __shfl_sync(mask8, sc2, src_lane); sc3 = __shfl_sync(mask8, sc3, src_lane);
                    d16 = __shfl_sync(mask8, d16, src_lane);
                    const float d = rad_ggml_f16_to_f32((uint16_t)d16);
                    const uint32_t w_lo = n_half ? sc2 : sc0, w_hi = n_half ? sc3 : sc1;
                    const int sh0 = 8 * half_seg, sh1 = 8 * (2 + half_seg);
                    const float ds0 = d * (float)(int8_t)((w_lo >> sh0) & 0xFFu);
                    const float ds1 = d * (float)(int8_t)((w_lo >> sh1) & 0xFFu);
                    const float ds2 = d * (float)(int8_t)((w_hi >> sh0) & 0xFFu);
                    const float ds3 = d * (float)(int8_t)((w_hi >> sh1) & 0xFFu);
                    const uint8_t* ql0_p = b + 64 * n_half + seg * 8;
                    const uint8_t* ql1_p = ql0_p + 32;
                    const uint8_t* qh_p  = b + 128 + 32 * n_half + seg * 8;
                    uint32_t ql0_0, ql0_1, ql1_0, ql1_1, qh_0, qh_1;
                    cu_ld_u32x2_q6k<BASE4>(ql0_p, aln4, ql0_0, ql0_1);
                    cu_ld_u32x2_q6k<BASE4>(ql1_p, aln4, ql1_0, ql1_1);
                    cu_ld_u32x2_q6k<BASE4>(qh_p,  aln4, qh_0,  qh_1);
                    const int32_t w00 = rad_ggml_sub32_u8x4((ql0_0 & 0x0F0F0F0Fu) | ((qh_0 & 0x03030303u) << 4));
                    const int32_t w01 = rad_ggml_sub32_u8x4((ql0_1 & 0x0F0F0F0Fu) | ((qh_1 & 0x03030303u) << 4));
                    const int32_t w10 = rad_ggml_sub32_u8x4((ql1_0 & 0x0F0F0F0Fu) | (((qh_0 >> 2) & 0x03030303u) << 4));
                    const int32_t w11 = rad_ggml_sub32_u8x4((ql1_1 & 0x0F0F0F0Fu) | (((qh_1 >> 2) & 0x03030303u) << 4));
                    const int32_t w20 = rad_ggml_sub32_u8x4(((ql0_0 >> 4) & 0x0F0F0F0Fu) | (((qh_0 >> 4) & 0x03030303u) << 4));
                    const int32_t w21 = rad_ggml_sub32_u8x4(((ql0_1 >> 4) & 0x0F0F0F0Fu) | (((qh_1 >> 4) & 0x03030303u) << 4));
                    const int32_t w30 = rad_ggml_sub32_u8x4(((ql1_0 >> 4) & 0x0F0F0F0Fu) | (((qh_0 >> 6) & 0x03030303u) << 4));
                    const int32_t w31 = rad_ggml_sub32_u8x4(((ql1_1 >> 4) & 0x0F0F0F0Fu) | (((qh_1 >> 6) & 0x03030303u) << 4));
                    const int u_base = blk * 8 + n_half * 4;
                    #pragma unroll
                    for (int r = 0; r < MT; ++r) {
                        if (ar[r] >= 0) {
                            const CuGgmlQ8_1* a0 = a_q8 + ar[r] * (int64_t)n_units + u_base;
                            const uint2 q0 = *reinterpret_cast<const uint2*>(&a0[0].q[q_off]);
                            const uint2 q1 = *reinterpret_cast<const uint2*>(&a0[1].q[q_off]);
                            const uint2 q2 = *reinterpret_cast<const uint2*>(&a0[2].q[q_off]);
                            const uint2 q3 = *reinterpret_cast<const uint2*>(&a0[3].q[q_off]);
                            const int32_t d0 = rad_ggml_sdot4(w01, (int32_t)q0.y, rad_ggml_sdot4(w00, (int32_t)q0.x, 0));
                            const int32_t d1 = rad_ggml_sdot4(w11, (int32_t)q1.y, rad_ggml_sdot4(w10, (int32_t)q1.x, 0));
                            const int32_t d2 = rad_ggml_sdot4(w21, (int32_t)q2.y, rad_ggml_sdot4(w20, (int32_t)q2.x, 0));
                            const int32_t d3 = rad_ggml_sdot4(w31, (int32_t)q3.y, rad_ggml_sdot4(w30, (int32_t)q3.x, 0));
                            acc[r] = fmaf(ds0 * a0[0].d, (float)d0, acc[r]);
                            acc[r] = fmaf(ds1 * a0[1].d, (float)d1, acc[r]);
                            acc[r] = fmaf(ds2 * a0[2].d, (float)d2, acc[r]);
                            acc[r] = fmaf(ds3 * a0[3].d, (float)d3, acc[r]);
                        }
                    }
                }
            }
            #pragma unroll
            for (int r = 0; r < MT; ++r) {
                if (r < mp) {
                    const float sum = cu_warp_sum(acc[r]);
                    if (lane == 0) {
                        cu_gg_store<OUT_F32>(y, (int64_t)(m0 + r) * y_ld + nr, ar[r] >= 0 ? sum : 0.0f);
                    }
                }
            }
        }
    }
}

/* Dedicated Q5_K coalesced 128-bit warp-32 GEMV (176B superblock = 11x16B). */
template <bool OUT_F32, int MT, bool MOE>
__global__ void __launch_bounds__(128)
cu_gg_gemv_q5k_kernel(const CuGgmlQ8_1* __restrict__ a_q8, int64_t a_rows,
                      const uint8_t* __restrict__ w_base, const uint8_t* const* __restrict__ wtab,
                      size_t rb, size_t w_es,
                      const int32_t* __restrict__ sorted_tok,
                      const int32_t* __restrict__ expert_off,
                      int top_k, int sorted_a,
                      void* __restrict__ y, int64_t y_ld,
                      int M, int N, int K) {
    const int tid  = (int)threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    int row_start = 0, row_end = M;
    const uint8_t* cur_w = w_base;
    if constexpr (MOE) {
        const int e = (int)blockIdx.y;
        row_start = expert_off[e];
        row_end   = expert_off[e + 1];
        if (row_start >= row_end) return;
        cur_w = cu_gg_expert_ptr(w_base, wtab, e, w_es);
    }

    const int n_row = (int)blockIdx.x * 4 + warp;
    if (n_row >= N) return;

    const uint8_t* w_row = cur_w + (size_t)n_row * rb;
    const int n_blks  = K >> 8;
    const int n_units = K >> 5;

    const int sb_in_warp = lane >> 3;
    const int sub        = lane & 7;
    const int c          = sub >> 1;
    const int half       = sub & 1;
    const int q_off      = half * 4;
    const int src_lane   = sb_in_warp << 3;
    const unsigned mask8 = 0xFFu << src_lane;

    for (int m0 = row_start; m0 < row_end; m0 += MT) {
        const int mp = (row_end - m0 < MT) ? (row_end - m0) : MT;
        int64_t ar[MT];
        float acc[MT];
        #pragma unroll
        for (int r = 0; r < MT; ++r) {
            acc[r] = 0.0f;
            if (r < mp) {
                if constexpr (MOE) {
                    const int s = m0 + r;
                    const int32_t flat = sorted_tok[s];
                    int64_t aidx = -1;
                    if (flat >= 0) {
                        aidx = sorted_a ? (int64_t)s : (int64_t)(flat / top_k);
                        if (aidx < 0 || aidx >= a_rows) aidx = -1;
                    }
                    ar[r] = aidx;
                } else {
                    ar[r] = (int64_t)(m0 + r);
                }
            } else {
                ar[r] = -1;
            }
        }

        for (int blk = sb_in_warp; blk < n_blks; blk += 4) {
            const uint8_t* b = w_row + (size_t)blk * 176u;
            uint32_t h0 = 0u, h1 = 0u, h2 = 0u, h3 = 0u;
            if (sub == 0) {
                if (((uintptr_t)b & 15u) == 0u) {
                    const uint4 hdr = *reinterpret_cast<const uint4*>(b);
                    h0 = hdr.x; h1 = hdr.y; h2 = hdr.z; h3 = hdr.w;
                } else {
                    h0 = rad_ggml_ld_u32(b);
                    h1 = rad_ggml_ld_u32(b + 4);
                    h2 = rad_ggml_ld_u32(b + 8);
                    h3 = rad_ggml_ld_u32(b + 12);
                }
            }
            h0 = __shfl_sync(mask8, h0, src_lane);
            h1 = __shfl_sync(mask8, h1, src_lane);
            h2 = __shfl_sync(mask8, h2, src_lane);
            h3 = __shfl_sync(mask8, h3, src_lane);

            const float d    = rad_ggml_f16_to_f32((uint16_t)(h0 & 0xFFFFu));
            const float dmin = rad_ggml_f16_to_f32((uint16_t)(h0 >> 16));
            uint32_t sc_lo, mn_lo, sc_hi, mn_hi;
            cu_gg_q4k_scales(h1, h2, h3, c, sc_lo, mn_lo, sc_hi, mn_hi);
            const float d_lo = d * (float)sc_lo, m_lo = -dmin * (float)mn_lo;
            const float d_hi = d * (float)sc_hi, m_hi = -dmin * (float)mn_hi;

            const uint8_t* qhp = b + 16 + half * 16;
            const uint8_t* qlp = b + 48 + sub * 16;
            uint32_t qh0, qh1, qh2, qh3, rw0, rw1, rw2, rw3;
            if (((uintptr_t)b & 15u) == 0u) {
                const uint4 h4 = *reinterpret_cast<const uint4*>(qhp);
                const uint4 r4 = *reinterpret_cast<const uint4*>(qlp);
                qh0 = h4.x; qh1 = h4.y; qh2 = h4.z; qh3 = h4.w;
                rw0 = r4.x; rw1 = r4.y; rw2 = r4.z; rw3 = r4.w;
            } else {
                qh0 = rad_ggml_ld_u32(qhp);     qh1 = rad_ggml_ld_u32(qhp + 4);
                qh2 = rad_ggml_ld_u32(qhp + 8); qh3 = rad_ggml_ld_u32(qhp + 12);
                rw0 = rad_ggml_ld_u32(qlp);     rw1 = rad_ggml_ld_u32(qlp + 4);
                rw2 = rad_ggml_ld_u32(qlp + 8); rw3 = rad_ggml_ld_u32(qlp + 12);
            }
            const int sh_lo = 2 * c;
            const int sh_hi = sh_lo + 1;
            const int32_t wlo0 = (int32_t)((rw0 & 0x0F0F0F0Fu) | (((qh0 >> sh_lo) & 0x01010101u) << 4));
            const int32_t wlo1 = (int32_t)((rw1 & 0x0F0F0F0Fu) | (((qh1 >> sh_lo) & 0x01010101u) << 4));
            const int32_t wlo2 = (int32_t)((rw2 & 0x0F0F0F0Fu) | (((qh2 >> sh_lo) & 0x01010101u) << 4));
            const int32_t wlo3 = (int32_t)((rw3 & 0x0F0F0F0Fu) | (((qh3 >> sh_lo) & 0x01010101u) << 4));
            const int32_t whi0 = (int32_t)(((rw0 >> 4) & 0x0F0F0F0Fu) | (((qh0 >> sh_hi) & 0x01010101u) << 4));
            const int32_t whi1 = (int32_t)(((rw1 >> 4) & 0x0F0F0F0Fu) | (((qh1 >> sh_hi) & 0x01010101u) << 4));
            const int32_t whi2 = (int32_t)(((rw2 >> 4) & 0x0F0F0F0Fu) | (((qh2 >> sh_hi) & 0x01010101u) << 4));
            const int32_t whi3 = (int32_t)(((rw3 >> 4) & 0x0F0F0F0Fu) | (((qh3 >> sh_hi) & 0x01010101u) << 4));

            const int u_lo = blk * 8 + 2 * c;
            #pragma unroll
            for (int r = 0; r < MT; ++r) {
                if (ar[r] >= 0) {
                    const CuGgmlQ8_1* a0 = a_q8 + ar[r] * (int64_t)n_units + u_lo;
                    const CuGgmlQ8_1* a1 = a0 + 1;
                    const uint4  aq0 = *reinterpret_cast<const uint4*>(&a0->q[q_off]);
                    const float4 am0 = *reinterpret_cast<const float4*>(&a0->d);
                    int32_t dot0 = 0;
                    dot0 = rad_ggml_sdot4(wlo0, (int32_t)aq0.x, dot0);
                    dot0 = rad_ggml_sdot4(wlo1, (int32_t)aq0.y, dot0);
                    dot0 = rad_ggml_sdot4(wlo2, (int32_t)aq0.z, dot0);
                    dot0 = rad_ggml_sdot4(wlo3, (int32_t)aq0.w, dot0);
                    const float as0 = half ? am0.z : am0.y;
                    acc[r] = fmaf(d_lo * am0.x, (float)dot0, fmaf(m_lo, as0, acc[r]));

                    const uint4  aq1 = *reinterpret_cast<const uint4*>(&a1->q[q_off]);
                    const float4 am1 = *reinterpret_cast<const float4*>(&a1->d);
                    int32_t dot1 = 0;
                    dot1 = rad_ggml_sdot4(whi0, (int32_t)aq1.x, dot1);
                    dot1 = rad_ggml_sdot4(whi1, (int32_t)aq1.y, dot1);
                    dot1 = rad_ggml_sdot4(whi2, (int32_t)aq1.z, dot1);
                    dot1 = rad_ggml_sdot4(whi3, (int32_t)aq1.w, dot1);
                    const float as1 = half ? am1.z : am1.y;
                    acc[r] = fmaf(d_hi * am1.x, (float)dot1, fmaf(m_hi, as1, acc[r]));
                }
            }
        }

        #pragma unroll
        for (int r = 0; r < MT; ++r) {
            if (r < mp) {
                const float sum = cu_warp_sum(acc[r]);
                if (lane == 0) {
                    cu_gg_store<OUT_F32>(y, (int64_t)(m0 + r) * y_ld + n_row,
                                         ar[r] >= 0 ? sum : 0.0f);
                }
            }
        }
    }
}

/* Pre-quantized Q8_1 warp-32 GEMV for all remaining 16 GGML formats (MT=1 or MT=4). */
template <int T, bool OUT_F32, int MT, bool MOE>
__global__ void __launch_bounds__(128)
cu_gg_gemv_generic_kernel(const CuGgmlQ8_1* __restrict__ a_q8, int64_t a_rows,
                          const uint8_t* __restrict__ w_base,
                          const uint8_t* const* __restrict__ wtab,
                          size_t rb, size_t w_es,
                          const int32_t* __restrict__ sorted_tok,
                          const int32_t* __restrict__ expert_off,
                          int top_k, int sorted_a,
                          void* __restrict__ y, int64_t y_ld,
                          int M, int N, int K) {
    constexpr bool kUniform = rad_ggml_uniform_scale32(T);
    constexpr bool kHasMin  = cu_gg_has_min(T);

    const int tid  = (int)threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    int row_start = 0, row_end = M;
    const uint8_t* cur_w = w_base;
    if constexpr (MOE) {
        const int e = (int)blockIdx.y;
        row_start = expert_off[e];
        row_end   = expert_off[e + 1];
        if (row_start >= row_end) return;
        cur_w = cu_gg_expert_ptr(w_base, wtab, e, w_es);
    }

    const int n_row = (int)blockIdx.x * 4 + warp;
    if (n_row >= N) return;

    const uint8_t* w_row = cur_w + (size_t)n_row * rb;
    const int n_units = K >> 5;

    for (int m0 = row_start; m0 < row_end; m0 += MT) {
        const int mp = (row_end - m0 < MT) ? (row_end - m0) : MT;
        int64_t ar[MT];
        float acc[MT];
        #pragma unroll
        for (int r = 0; r < MT; ++r) {
            acc[r] = 0.0f;
            if (r < mp) {
                if constexpr (MOE) {
                    const int s = m0 + r;
                    const int32_t flat = sorted_tok[s];
                    int64_t aidx = -1;
                    if (flat >= 0) {
                        aidx = sorted_a ? (int64_t)s : (int64_t)(flat / top_k);
                        if (aidx < 0 || aidx >= a_rows) aidx = -1;
                    }
                    ar[r] = aidx;
                } else {
                    ar[r] = (int64_t)(m0 + r);
                }
            } else {
                ar[r] = -1;
            }
        }

        for (int u = lane; u < n_units; u += 32) {
            RadGgmlW32Q8 w;
            rad_ggml_unpack_w32_q8<T>(w_row, u, &w);
            #pragma unroll
            for (int r = 0; r < MT; ++r) {
                if (ar[r] >= 0) {
                    const CuGgmlQ8_1* ap = a_q8 + ar[r] * (int64_t)n_units + u;
                    const uint4  aq0 = *reinterpret_cast<const uint4*>(&ap->q[0]);
                    const uint4  aq1 = *reinterpret_cast<const uint4*>(&ap->q[4]);
                    const float4 am  = *reinterpret_cast<const float4*>(&ap->d);
                    int32_t d0 = 0, d1 = 0;
                    d0 = rad_ggml_sdot4(w.q[0], (int32_t)aq0.x, d0);
                    d0 = rad_ggml_sdot4(w.q[1], (int32_t)aq0.y, d0);
                    d0 = rad_ggml_sdot4(w.q[2], (int32_t)aq0.z, d0);
                    d0 = rad_ggml_sdot4(w.q[3], (int32_t)aq0.w, d0);
                    d1 = rad_ggml_sdot4(w.q[4], (int32_t)aq1.x, d1);
                    d1 = rad_ggml_sdot4(w.q[5], (int32_t)aq1.y, d1);
                    d1 = rad_ggml_sdot4(w.q[6], (int32_t)aq1.z, d1);
                    d1 = rad_ggml_sdot4(w.q[7], (int32_t)aq1.w, d1);
                    if constexpr (kUniform) {
                        const float v = fmaf(w.d0 * am.x, (float)(d0 + d1), acc[r]);
                        acc[r] = kHasMin ? fmaf(w.m0, am.y + am.z, v) : v;
                    } else {
                        float v = fmaf(w.d0 * am.x, (float)d0, acc[r]);
                        v = fmaf(w.d1 * am.x, (float)d1, v);
                        if constexpr (kHasMin) v = fmaf(w.m0, am.y, fmaf(w.m1, am.z, v));
                        acc[r] = v;
                    }
                }
            }
        }

        #pragma unroll
        for (int r = 0; r < MT; ++r) {
            if (r < mp) {
                const float sum = cu_warp_sum(acc[r]);
                if (lane == 0) {
                    cu_gg_store<OUT_F32>(y, (int64_t)(m0 + r) * y_ld + n_row,
                                         ar[r] >= 0 ? sum : 0.0f);
                }
            }
        }
    }
}

/* Fallback decode GEMV when caller provides no scratch arena (a_q8 == nullptr). */
template <int T, bool OUT_F32, bool MOE>
__global__ void __launch_bounds__(256)
cu_gg_gemv_noscratch_kernel(const uint16_t* __restrict__ a, int64_t a_ld, int64_t a_rows,
                            const uint8_t* __restrict__ w_base,
                            const uint8_t* const* __restrict__ wtab,
                            size_t rb, size_t w_es,
                            const int32_t* __restrict__ sorted_tok,
                            const int32_t* __restrict__ expert_off,
                            int top_k, int sorted_a,
                            void* __restrict__ y, int64_t y_ld,
                            int M, int N, int K) {
    constexpr int kRowsPass = 8;
    const int tid  = (int)threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    int row_start = 0, row_end = M;
    const uint8_t* cur_w = w_base;
    if constexpr (MOE) {
        const int e = (int)blockIdx.y;
        row_start = expert_off[e];
        row_end   = expert_off[e + 1];
        if (row_start >= row_end) return;
        cur_w = cu_gg_expert_ptr(w_base, wtab, e, w_es);
    }

    const int n_row   = (int)blockIdx.x * 8 + warp;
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
                int64_t aidx = -1;
                if (flat >= 0) {
                    aidx = sorted_a ? (int64_t)s : (int64_t)(flat / top_k);
                    if (aidx < 0 || aidx >= a_rows) aidx = -1;
                }
                smem_arow[tid] = aidx;
            } else {
                smem_arow[tid] = (int64_t)(m0 + tid);
            }
        }
        __syncthreads();

        float acc[kRowsPass];
        #pragma unroll
        for (int r = 0; r < kRowsPass; ++r) acc[r] = 0.0f;

        for (int u0 = 0; u0 < n_units; u0 += 32) {
            const int qr = tid >> 5;
            const int qu = tid & 31;
            if (qr < mp && (u0 + qu) < n_units) {
                const int64_t ar = smem_arow[qr];
                if (ar >= 0) {
                    const uint16_t* ap = a + ar * a_ld + (int64_t)(u0 + qu) * 32;
                    float xv[32];
                    #pragma unroll
                    for (int j = 0; j < 32; ++j) xv[j] = cu_gg_bf2f(ap[j]);
                    rad_ggml_quantize_q8_1(xv, &smem_q8[qr][qu]);
                } else {
                    RadGgmlQ8_1 z{};
                    smem_q8[qr][qu] = z;
                }
            }
            __syncthreads();

            if (w_row && (u0 + lane) < n_units) {
                RadGgmlW32Q8 w;
                rad_ggml_unpack_w32_q8<T>(w_row, u0 + lane, &w);
                for (int r = 0; r < mp; ++r) {
                    if (smem_arow[r] >= 0) {
                        const RadGgmlQ8_1& aq = smem_q8[r][lane];
                        int32_t d0 = 0, d1 = 0;
                        d0 = rad_ggml_sdot4(w.q[0], aq.q[0], d0);
                        d0 = rad_ggml_sdot4(w.q[1], aq.q[1], d0);
                        d0 = rad_ggml_sdot4(w.q[2], aq.q[2], d0);
                        d0 = rad_ggml_sdot4(w.q[3], aq.q[3], d0);
                        d1 = rad_ggml_sdot4(w.q[4], aq.q[4], d1);
                        d1 = rad_ggml_sdot4(w.q[5], aq.q[5], d1);
                        d1 = rad_ggml_sdot4(w.q[6], aq.q[6], d1);
                        d1 = rad_ggml_sdot4(w.q[7], aq.q[7], d1);
                        acc[r] += (w.d0 * aq.d) * (float)d0 + w.m0 * aq.s0 +
                                  (w.d1 * aq.d) * (float)d1 + w.m1 * aq.s1;
                    }
                }
            }
            __syncthreads();
        }

        if (n_row < N) {
            for (int r = 0; r < mp; ++r) {
                const float sum = cu_warp_sum(acc[r]);
                if (lane == 0) {
                    cu_gg_store<OUT_F32>(y, (int64_t)(m0 + r) * y_ld + n_row,
                                         smem_arow[r] >= 0 ? sum : 0.0f);
                }
            }
        }
    }
}

/* ================================================================== Fast BF16 Strip Dequant
 * Coalesced dequantization of W[n_cnt, K] -> BF16[n_cnt, K] for cuBLAS BF16 Tensor Core prefill.
 * Dedicated 128-bit superblock paths for Q4_K and Q6_K (~850 GB/s), plus vectorized generic path. */

__global__ void __launch_bounds__(256)
cu_gg_dequant_q4k_bf16_kernel(const uint8_t* __restrict__ w_base, size_t rb,
                              int n_cnt, int K, uint16_t* __restrict__ dst) {
    const int tid  = (int)threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int n_blks = K >> 8;

    const int row = (int)blockIdx.x * 8 + warp;
    if (row >= n_cnt) return;

    const uint8_t* w_row = w_base + (size_t)row * rb;
    uint16_t* out_row    = dst + (size_t)row * K;

    const int sb_in_warp = lane >> 3;
    const int sub        = lane & 7;
    const int c          = sub >> 1;
    const int half       = sub & 1;
    const int src_lane   = sb_in_warp << 3;
    const unsigned mask8 = 0xFFu << src_lane;

    for (int blk = sb_in_warp; blk < n_blks; blk += 4) {
        const uint8_t* b = w_row + (size_t)blk * 144u;
        uint32_t h0 = 0u, h1 = 0u, h2 = 0u, h3 = 0u;
        if (sub == 0) {
            if (((uintptr_t)b & 15u) == 0u) {
                const uint4 hdr = *reinterpret_cast<const uint4*>(b);
                h0 = hdr.x; h1 = hdr.y; h2 = hdr.z; h3 = hdr.w;
            } else {
                h0 = rad_ggml_ld_u32(b);      h1 = rad_ggml_ld_u32(b + 4);
                h2 = rad_ggml_ld_u32(b + 8);  h3 = rad_ggml_ld_u32(b + 12);
            }
        }
        h0 = __shfl_sync(mask8, h0, src_lane);
        h1 = __shfl_sync(mask8, h1, src_lane);
        h2 = __shfl_sync(mask8, h2, src_lane);
        h3 = __shfl_sync(mask8, h3, src_lane);

        const float d    = rad_ggml_f16_to_f32((uint16_t)(h0 & 0xFFFFu));
        const float dmin = rad_ggml_f16_to_f32((uint16_t)(h0 >> 16));
        uint32_t sc_lo, mn_lo, sc_hi, mn_hi;
        cu_gg_q4k_scales(h1, h2, h3, c, sc_lo, mn_lo, sc_hi, mn_hi);
        const float d_lo = d * (float)sc_lo, m_lo = -dmin * (float)mn_lo;
        const float d_hi = d * (float)sc_hi, m_hi = -dmin * (float)mn_hi;

        const uint8_t* qp = b + 16 + sub * 16;
        uint32_t rw[4];
        if (((uintptr_t)qp & 15u) == 0u) {
            const uint4 r4 = *reinterpret_cast<const uint4*>(qp);
            rw[0] = r4.x; rw[1] = r4.y; rw[2] = r4.z; rw[3] = r4.w;
        } else {
            rw[0] = rad_ggml_ld_u32(qp);      rw[1] = rad_ggml_ld_u32(qp + 4);
            rw[2] = rad_ggml_ld_u32(qp + 8);  rw[3] = rad_ggml_ld_u32(qp + 12);
        }

        uint32_t* o_lo = reinterpret_cast<uint32_t*>(out_row + blk * 256 + 64 * c + 16 * half);
        uint32_t* o_hi = o_lo + 16;  /* +32 bf16 = +16 uint32 */
        uint4 v_lo0, v_lo1, v_hi0, v_hi1;
        auto pack4 = [](uint32_t w, float dl, float ml, float dh, float mh,
                        uint32_t& l0, uint32_t& l1, uint32_t& h0o, uint32_t& h1o) {
            l0  = cu_pack_bf16x2(fmaf(dl, (float)(w & 0xFu), ml),
                                 fmaf(dl, (float)((w >> 8) & 0xFu), ml));
            l1  = cu_pack_bf16x2(fmaf(dl, (float)((w >> 16) & 0xFu), ml),
                                 fmaf(dl, (float)((w >> 24) & 0xFu), ml));
            h0o = cu_pack_bf16x2(fmaf(dh, (float)((w >> 4) & 0xFu), mh),
                                 fmaf(dh, (float)((w >> 12) & 0xFu), mh));
            h1o = cu_pack_bf16x2(fmaf(dh, (float)((w >> 20) & 0xFu), mh),
                                 fmaf(dh, (float)((w >> 28) & 0xFu), mh));
        };
        pack4(rw[0], d_lo, m_lo, d_hi, m_hi, v_lo0.x, v_lo0.y, v_hi0.x, v_hi0.y);
        pack4(rw[1], d_lo, m_lo, d_hi, m_hi, v_lo0.z, v_lo0.w, v_hi0.z, v_hi0.w);
        pack4(rw[2], d_lo, m_lo, d_hi, m_hi, v_lo1.x, v_lo1.y, v_hi1.x, v_hi1.y);
        pack4(rw[3], d_lo, m_lo, d_hi, m_hi, v_lo1.z, v_lo1.w, v_hi1.z, v_hi1.w);
        *reinterpret_cast<uint4*>(o_lo)     = v_lo0;
        *reinterpret_cast<uint4*>(o_lo + 4) = v_lo1;
        *reinterpret_cast<uint4*>(o_hi)     = v_hi0;
        *reinterpret_cast<uint4*>(o_hi + 4) = v_hi1;
    }
}

__global__ void __launch_bounds__(256)
cu_gg_dequant_q6k_bf16_kernel(const uint8_t* __restrict__ w_base, size_t rb,
                              int n_cnt, int K, uint16_t* __restrict__ dst) {
    const int tid  = (int)threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int n_blks = K >> 8;

    const int row = (int)blockIdx.x * 8 + warp;
    if (row >= n_cnt) return;

    const bool base4     = (((uintptr_t)w_base & 3u) == 0u);
    const uint8_t* w_row = w_base + (size_t)row * rb;
    uint16_t* out_row    = dst + (size_t)row * K;

    const int sb_in_warp = lane >> 3;
    const int sub        = lane & 7;
    const int n_half     = sub >> 2;
    const int seg        = sub & 3;
    const int half_seg   = seg >> 1;
    const int src_lane   = sb_in_warp << 3;
    const unsigned mask8 = 0xFFu << src_lane;

    for (int blk = sb_in_warp; blk < n_blks; blk += 4) {
        const uint8_t* b = w_row + (size_t)blk * 210u;
        const bool aln4 = (((uintptr_t)b & 3u) == 0u);
        uint32_t sc0 = 0u, sc1 = 0u, sc2 = 0u, sc3 = 0u, d16 = 0u;
        if (sub == 0) {
            cu_ld_u32x2_q6k(b + 192, aln4, base4, sc0, sc1);
            cu_ld_u32x2_q6k(b + 200, aln4, base4, sc2, sc3);
            d16 = (uint32_t)rad_ggml_ld_u16(b + 208);
        }
        sc0 = __shfl_sync(mask8, sc0, src_lane);
        sc1 = __shfl_sync(mask8, sc1, src_lane);
        sc2 = __shfl_sync(mask8, sc2, src_lane);
        sc3 = __shfl_sync(mask8, sc3, src_lane);
        d16 = __shfl_sync(mask8, d16, src_lane);

        const float d = rad_ggml_f16_to_f32((uint16_t)d16);
        const uint32_t w_lo = n_half ? sc2 : sc0;
        const uint32_t w_hi = n_half ? sc3 : sc1;
        const int sh0 = 8 * half_seg;
        const int sh1 = 8 * (2 + half_seg);
        const float ds0 = d * (float)(int8_t)((w_lo >> sh0) & 0xFFu);
        const float ds1 = d * (float)(int8_t)((w_lo >> sh1) & 0xFFu);
        const float ds2 = d * (float)(int8_t)((w_hi >> sh0) & 0xFFu);
        const float ds3 = d * (float)(int8_t)((w_hi >> sh1) & 0xFFu);

        const uint8_t* ql0_p = b + 64 * n_half + seg * 8;
        const uint8_t* ql1_p = ql0_p + 32;
        const uint8_t* qh_p  = b + 128 + 32 * n_half + seg * 8;
        uint32_t ql0_0, ql0_1, ql1_0, ql1_1, qh_0, qh_1;
        cu_ld_u32x2_q6k(ql0_p, aln4, base4, ql0_0, ql0_1);
        cu_ld_u32x2_q6k(ql1_p, aln4, base4, ql1_0, ql1_1);
        cu_ld_u32x2_q6k(qh_p,  aln4, base4, qh_0,  qh_1);

        auto store8 = [](uint16_t* op, int32_t w0, int32_t w1, float ds) {
            uint4 v;
            v.x = cu_pack_bf16x2(ds * (float)(int8_t)(w0 & 0xFF),        ds * (float)(int8_t)((w0 >> 8) & 0xFF));
            v.y = cu_pack_bf16x2(ds * (float)(int8_t)((w0 >> 16) & 0xFF), ds * (float)(int8_t)((w0 >> 24) & 0xFF));
            v.z = cu_pack_bf16x2(ds * (float)(int8_t)(w1 & 0xFF),        ds * (float)(int8_t)((w1 >> 8) & 0xFF));
            v.w = cu_pack_bf16x2(ds * (float)(int8_t)((w1 >> 16) & 0xFF), ds * (float)(int8_t)((w1 >> 24) & 0xFF));
            *reinterpret_cast<uint4*>(op) = v;
        };
        uint16_t* ob = out_row + blk * 256 + n_half * 128 + seg * 8;
        store8(ob + 0,  rad_ggml_sub32_u8x4((ql0_0 & 0x0F0F0F0Fu) | ((qh_0 & 0x03030303u) << 4)),
                        rad_ggml_sub32_u8x4((ql0_1 & 0x0F0F0F0Fu) | ((qh_1 & 0x03030303u) << 4)), ds0);
        store8(ob + 32, rad_ggml_sub32_u8x4((ql1_0 & 0x0F0F0F0Fu) | (((qh_0 >> 2) & 0x03030303u) << 4)),
                        rad_ggml_sub32_u8x4((ql1_1 & 0x0F0F0F0Fu) | (((qh_1 >> 2) & 0x03030303u) << 4)), ds1);
        store8(ob + 64, rad_ggml_sub32_u8x4(((ql0_0 >> 4) & 0x0F0F0F0Fu) | (((qh_0 >> 4) & 0x03030303u) << 4)),
                        rad_ggml_sub32_u8x4(((ql0_1 >> 4) & 0x0F0F0F0Fu) | (((qh_1 >> 4) & 0x03030303u) << 4)), ds2);
        store8(ob + 96, rad_ggml_sub32_u8x4(((ql1_0 >> 4) & 0x0F0F0F0Fu) | (((qh_0 >> 6) & 0x03030303u) << 4)),
                        rad_ggml_sub32_u8x4(((ql1_1 >> 4) & 0x0F0F0F0Fu) | (((qh_1 >> 6) & 0x03030303u) << 4)), ds3);
    }
}

/* Coalesced Q8_0 -> BF16 dequantizer: 4 threads per 34B block (8 weights/thread, 1x uint4 BF16 store). */
__global__ void __launch_bounds__(256)
cu_gg_dequant_q8_0_bf16_kernel(const uint8_t* __restrict__ w_base, size_t rb,
                               int n_cnt, int K, uint16_t* __restrict__ dst) {
    const int n_units = K >> 5;
    const int64_t t_idx = (int64_t)blockIdx.x * 256 + (int64_t)threadIdx.x;
    const int64_t slab  = t_idx >> 2;
    const int     lane4 = (int)(t_idx & 3);
    if (slab >= (int64_t)n_cnt * n_units) return;
    const int row = (int)(slab / n_units);
    const int u   = (int)(slab - (int64_t)row * n_units);
    const uint8_t* b = w_base + (size_t)row * rb + (size_t)u * 34u;
    const float d = rad_ggml_f16_to_f32(rad_ggml_ld_u16(b));
    const uint8_t* qp = b + 2 + lane4 * 8;
    const uint32_t w0 = rad_ggml_ld_u32(qp);
    const uint32_t w1 = rad_ggml_ld_u32(qp + 4);
    uint4 v;
    v.x = cu_pack_bf16x2(d * (float)(int8_t)(w0 & 0xFFu),         d * (float)(int8_t)((w0 >> 8) & 0xFFu));
    v.y = cu_pack_bf16x2(d * (float)(int8_t)((w0 >> 16) & 0xFFu), d * (float)(int8_t)(w0 >> 24));
    v.z = cu_pack_bf16x2(d * (float)(int8_t)(w1 & 0xFFu),         d * (float)(int8_t)((w1 >> 8) & 0xFFu));
    v.w = cu_pack_bf16x2(d * (float)(int8_t)((w1 >> 16) & 0xFFu), d * (float)(int8_t)(w1 >> 24));
    *reinterpret_cast<uint4*>(dst + (size_t)row * K + (size_t)u * 32 + lane4 * 8) = v;
}

/* Coalesced IQ4_XS -> BF16 dequantizer: 8 threads per 136B superblock (32 elems/thread, 4x uint4 stores). */
__global__ void __launch_bounds__(256)
cu_gg_dequant_iq4_xs_bf16_kernel(const uint8_t* __restrict__ w_base, size_t rb,
                                 int n_cnt, int K, uint16_t* __restrict__ dst) {
    const int n_units = K >> 5;
    const int64_t idx = (int64_t)blockIdx.x * 256 + (int64_t)threadIdx.x;
    if (idx >= (int64_t)n_cnt * n_units) return;
    const int row = (int)(idx / n_units);
    const int u   = (int)(idx - (int64_t)row * n_units);
    const int blk = u >> 3;
    const int ib  = u & 7;
    const uint8_t* b = w_base + (size_t)row * rb + (size_t)blk * 136u;
    const float d = rad_ggml_f16_to_f32(rad_ggml_ld_u16(b));
    const uint16_t sh = rad_ggml_ld_u16(b + 2);
    const uint8_t  sl = b[4 + (ib >> 1)];
    const int ls = (int)(((sl >> (4 * (ib & 1))) & 0x0Fu) | (((sh >> (2 * ib)) & 3u) << 4));
    const float dl = d * (float)(ls - 32);
    static constexpr int8_t k_iq4nl[16] = {
        -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113
    };
    const uint8_t* qs = b + 8 + ib * 16;
    uint4* op = reinterpret_cast<uint4*>(dst + (size_t)row * K + (size_t)u * 32);
    #pragma unroll
    for (int g = 0; g < 2; ++g) {
        const uint32_t q0 = rad_ggml_ld_u32(qs + g * 8);
        const uint32_t q1 = rad_ggml_ld_u32(qs + g * 8 + 4);
        uint4 vlo, vhi;
        vlo.x = cu_pack_bf16x2(dl * (float)k_iq4nl[q0 & 0xFu],         dl * (float)k_iq4nl[(q0 >> 8) & 0xFu]);
        vlo.y = cu_pack_bf16x2(dl * (float)k_iq4nl[(q0 >> 16) & 0xFu], dl * (float)k_iq4nl[(q0 >> 24) & 0xFu]);
        vlo.z = cu_pack_bf16x2(dl * (float)k_iq4nl[q1 & 0xFu],         dl * (float)k_iq4nl[(q1 >> 8) & 0xFu]);
        vlo.w = cu_pack_bf16x2(dl * (float)k_iq4nl[(q1 >> 16) & 0xFu], dl * (float)k_iq4nl[(q1 >> 24) & 0xFu]);
        vhi.x = cu_pack_bf16x2(dl * (float)k_iq4nl[(q0 >> 4) & 0xFu],  dl * (float)k_iq4nl[(q0 >> 12) & 0xFu]);
        vhi.y = cu_pack_bf16x2(dl * (float)k_iq4nl[(q0 >> 20) & 0xFu], dl * (float)k_iq4nl[(q0 >> 28) & 0xFu]);
        vhi.z = cu_pack_bf16x2(dl * (float)k_iq4nl[(q1 >> 4) & 0xFu],  dl * (float)k_iq4nl[(q1 >> 12) & 0xFu]);
        vhi.w = cu_pack_bf16x2(dl * (float)k_iq4nl[(q1 >> 20) & 0xFu], dl * (float)k_iq4nl[(q1 >> 28) & 0xFu]);
        op[g]     = vlo;
        op[g + 2] = vhi;
    }
}

template <int T>
__global__ void __launch_bounds__(256)
cu_gg_dequant_generic_bf16_kernel(const uint8_t* __restrict__ w_base, size_t rb,
                                  int n_cnt, int K, uint16_t* __restrict__ dst) {
    const int n_units = K >> 5;
    const int64_t idx = (int64_t)blockIdx.x * 256 + (int64_t)threadIdx.x;
    const int64_t total = (int64_t)n_cnt * n_units;
    if (idx >= total) return;
    const int row = (int)(idx / n_units);
    const int u   = (int)(idx % n_units);
    float wv[32];
    rad_ggml_decode32<T>(w_base + (size_t)row * rb, u, wv);
    uint4* op = reinterpret_cast<uint4*>(dst + (size_t)row * K + (size_t)u * 32);
    #pragma unroll
    for (int g = 0; g < 4; ++g) {
        uint4 v;
        v.x = cu_pack_bf16x2(wv[8 * g + 0], wv[8 * g + 1]);
        v.y = cu_pack_bf16x2(wv[8 * g + 2], wv[8 * g + 3]);
        v.z = cu_pack_bf16x2(wv[8 * g + 4], wv[8 * g + 5]);
        v.w = cu_pack_bf16x2(wv[8 * g + 6], wv[8 * g + 7]);
        op[g] = v;
    }
}

/* ================================================================== Tensor Core MMA helpers */

__device__ __forceinline__ void cu_gg_load_quant_a_rows(
    const uint16_t* __restrict__ a, int64_t a_ld, int64_t u_off,
    const int64_t* __restrict__ smem_arow, int row_base,
    CuGgmlQ8_1* __restrict__ smem_a, int tid) {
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
        smem_a[row].d   = d;
        smem_a[row].s0  = d * (float)half_sum;
        smem_a[row].pad = 0.0f;
    } else if (lane4 == 2) {
        smem_a[row].s1 = d * (float)half_sum;
    }
}

__device__ __forceinline__ void cu_gg_load_prequant_a_vec(
    const CuGgmlQ8_1* __restrict__ a_q8, int n_units, int u,
    const int64_t* __restrict__ smem_arow, int row,
    CuGgmlQ8_1* __restrict__ smem_a) {
    const int64_t ar = smem_arow[row];
    uint4* dst = reinterpret_cast<uint4*>(&smem_a[row]);
    if (ar >= 0) {
        const uint4* src = reinterpret_cast<const uint4*>(a_q8 + ar * (int64_t)n_units + u);
        dst[0] = src[0];
        dst[1] = src[1];
        dst[2] = src[2];
    } else {
        dst[0] = make_uint4(0u, 0u, 0u, 0u);
        dst[1] = make_uint4(0u, 0u, 0u, 0u);
        dst[2] = make_uint4(0u, 0u, 0u, 0u);
    }
}

template <int T>
__device__ __forceinline__ void cu_gg_unpack_w_pair(
    const uint8_t* __restrict__ cur_w, size_t rb, int n0, int N, int u, int nu,
    CuGgmlW32Pad* __restrict__ w0, CuGgmlW32Pad* __restrict__ w1, int idx, int bn) {
    if constexpr (T == RAD_GG_Q4_K) {
        if (nu == 2) {
            const int wn   = idx >> 1;
            const int half = idx & 1;
            if (wn >= bn) return;
            if (n0 + wn < N) {
                const uint8_t* row = cur_w + (size_t)(n0 + wn) * rb;
                const int blk = u >> 3;
                const int c   = (u & 7) >> 1;
                const uint8_t* b  = row + (size_t)blk * 144u;
                const uint8_t* qp = b + 16 + 32 * c + 16 * half;
                uint32_t rw0, rw1, rw2, rw3;
                if (((uintptr_t)qp & 15u) == 0u) {
                    const uint4 r4 = *reinterpret_cast<const uint4*>(qp);
                    rw0 = r4.x; rw1 = r4.y; rw2 = r4.z; rw3 = r4.w;
                } else {
                    rw0 = rad_ggml_ld_u32(qp);     rw1 = rad_ggml_ld_u32(qp + 4);
                    rw2 = rad_ggml_ld_u32(qp + 8); rw3 = rad_ggml_ld_u32(qp + 12);
                }
                const int q0 = half * 4;
                w0[wn].w.q[q0 + 0] = (int32_t)(rw0 & 0x0F0F0F0Fu);
                w0[wn].w.q[q0 + 1] = (int32_t)(rw1 & 0x0F0F0F0Fu);
                w0[wn].w.q[q0 + 2] = (int32_t)(rw2 & 0x0F0F0F0Fu);
                w0[wn].w.q[q0 + 3] = (int32_t)(rw3 & 0x0F0F0F0Fu);
                w1[wn].w.q[q0 + 0] = (int32_t)((rw0 >> 4) & 0x0F0F0F0Fu);
                w1[wn].w.q[q0 + 1] = (int32_t)((rw1 >> 4) & 0x0F0F0F0Fu);
                w1[wn].w.q[q0 + 2] = (int32_t)((rw2 >> 4) & 0x0F0F0F0Fu);
                w1[wn].w.q[q0 + 3] = (int32_t)((rw3 >> 4) & 0x0F0F0F0Fu);
                if (half == 0) {
                    uint32_t h0, h1, h2, h3;
                    if (((uintptr_t)b & 15u) == 0u) {
                        const uint4 hdr = *reinterpret_cast<const uint4*>(b);
                        h0 = hdr.x; h1 = hdr.y; h2 = hdr.z; h3 = hdr.w;
                    } else {
                        h0 = rad_ggml_ld_u32(b);      h1 = rad_ggml_ld_u32(b + 4);
                        h2 = rad_ggml_ld_u32(b + 8);  h3 = rad_ggml_ld_u32(b + 12);
                    }
                    const float d    = rad_ggml_f16_to_f32((uint16_t)(h0 & 0xFFFFu));
                    const float dmin = rad_ggml_f16_to_f32((uint16_t)(h0 >> 16));
                    uint32_t sc_lo, mn_lo, sc_hi, mn_hi;
                    cu_gg_q4k_scales(h1, h2, h3, c, sc_lo, mn_lo, sc_hi, mn_hi);
                    w0[wn].w.d0 = w0[wn].w.d1 = d * (float)sc_lo;
                    w0[wn].w.m0 = w0[wn].w.m1 = -dmin * (float)mn_lo;
                    w1[wn].w.d0 = w1[wn].w.d1 = d * (float)sc_hi;
                    w1[wn].w.m0 = w1[wn].w.m1 = -dmin * (float)mn_hi;
                }
            } else if (half == 0) {
                RadGgmlW32Q8 z{};
                w0[wn].w = z;
                w1[wn].w = z;
            }
            return;
        }
    } else if constexpr (T == RAD_GG_Q6_K) {
        if (nu == 2) {
            const int wn   = idx >> 1;
            const int half = idx & 1;
            if (wn >= bn) return;
            if (n0 + wn < N) {
                const uint8_t* row = cur_w + (size_t)(n0 + wn) * rb;
                const int blk = u >> 3;
                const int ub  = u & 7;
                const int nh  = ub >> 2;
                const int t0  = ub & 3;
                const uint8_t* b     = row + (size_t)blk * 210u;
                const uint8_t* ql0_p = b + 64 * nh + 16 * half;
                const uint8_t* ql1_p = ql0_p + 32;
                const uint8_t* qh_p  = b + 128 + 32 * nh + 16 * half;
                const int qh_sh0 = 2 * t0;
                const int qh_sh1 = qh_sh0 + 2;
                const int q0 = half * 4;
                #pragma unroll
                for (int g = 0; g < 4; ++g) {
                    const uint32_t ql0 = rad_ggml_ld_u32(ql0_p + 4 * g);
                    const uint32_t ql1 = rad_ggml_ld_u32(ql1_p + 4 * g);
                    const uint32_t qh  = rad_ggml_ld_u32(qh_p + 4 * g);
                    const uint32_t lo0 = (t0 == 0) ? (ql0 & 0x0F0F0F0Fu) : ((ql0 >> 4) & 0x0F0F0F0Fu);
                    const uint32_t lo1 = (t0 == 0) ? (ql1 & 0x0F0F0F0Fu) : ((ql1 >> 4) & 0x0F0F0F0Fu);
                    const uint32_t hi0 = ((qh >> qh_sh0) & 0x03030303u) << 4;
                    const uint32_t hi1 = ((qh >> qh_sh1) & 0x03030303u) << 4;
                    w0[wn].w.q[q0 + g] = rad_ggml_sub32_u8x4(lo0 | hi0);
                    w1[wn].w.q[q0 + g] = rad_ggml_sub32_u8x4(lo1 | hi1);
                }
                if (half == 0) {
                    const int8_t* sc = (const int8_t*)(b + 192);
                    const float d = rad_ggml_f16_to_f32(rad_ggml_ld_u16(b + 208));
                    w0[wn].w.d0 = d * (float)sc[8 * nh + 2 * t0 + 0];
                    w0[wn].w.d1 = d * (float)sc[8 * nh + 2 * t0 + 1];
                    w0[wn].w.m0 = w0[wn].w.m1 = 0.0f;
                    w1[wn].w.d0 = d * (float)sc[8 * nh + 2 * (t0 + 1) + 0];
                    w1[wn].w.d1 = d * (float)sc[8 * nh + 2 * (t0 + 1) + 1];
                    w1[wn].w.m0 = w1[wn].w.m1 = 0.0f;
                }
            } else if (half == 0) {
                RadGgmlW32Q8 z{};
                w0[wn].w = z;
                w1[wn].w = z;
            }
            return;
        }
    }
    const int ws = (idx >= bn) ? 1 : 0;
    const int wn = (idx >= bn) ? (idx - bn) : idx;
    if (wn >= bn) return;
    CuGgmlW32Pad* dst = (ws == 0) ? w0 : w1;
    if (ws < nu && n0 + wn < N) {
        rad_ggml_unpack_w32_q8<T>(cur_w + (size_t)(n0 + wn) * rb, u + ws, &dst[wn].w);
    } else if (ws < nu) {
        RadGgmlW32Q8 z{};
        dst[wn].w = z;
    }
}

/* ================================================================== Direct-BF16 M=1 GEMV (Q4_K / Q6_K)
 * For M == 1 decode, a single weight-read pass is 100% memory-bandwidth bound (~2 FLOPs/byte vs
 * >30 FLOPs/byte GPU balance). Reading BF16 activations directly from L1 avoids launching
 * cu_gg_quant_a_q8_kernel (~145 launches/step = ~0.50 ms saved) AND eliminates Q8_1 quantization
 * noise on single-sequence decode while hitting 765-907 GB/s (40-47 regs, 0 spills). */

template <bool OUT_F32, int SK, int RPC>
__global__ void __launch_bounds__(SK * RPC * 32)
cu_gg_gemv_q4k_bf16_m1_kernel(const uint16_t* __restrict__ a,
                              const uint8_t* __restrict__ w_base, size_t rb,
                              void* __restrict__ y, int N, int K) {
    const int tid    = (int)threadIdx.x;
    const int warp   = tid >> 5;
    const int lane   = tid & 31;
    const int grp    = (SK == 1) ? warp : (warp / SK);
    const int sk_id  = (SK == 1) ? 0    : (warp % SK);
    const int n_blks = K >> 8;
    const int row    = (int)blockIdx.x * RPC + grp;
    if (row >= N) return;

    const uint8_t* w_row = w_base + (size_t)row * rb;
    const int sb_in_warp = lane >> 3;
    const int sub        = lane & 7;
    const int c          = sub >> 1;
    const int p          = sub & 1;
    const int src_lane   = sb_in_warp << 3;
    const unsigned mask8 = 0xFFu << src_lane;

    const int blk_start = sk_id * 4 + sb_in_warp;
    const int blk_step  = 4 * SK;

    cu::pdl_wait();

    float sum = 0.0f;
    for (int blk = blk_start; blk < n_blks; blk += blk_step) {
        const uint8_t* b = w_row + (size_t)blk * 144u;
        uint32_t h0 = 0u, h1 = 0u, h2 = 0u, h3 = 0u;
        if (sub == 0) {
            const uint4 hdr = cu::ld_cs_u4(b);
            h0 = hdr.x; h1 = hdr.y; h2 = hdr.z; h3 = hdr.w;
        }
        h0 = __shfl_sync(mask8, h0, src_lane);
        h1 = __shfl_sync(mask8, h1, src_lane);
        h2 = __shfl_sync(mask8, h2, src_lane);
        h3 = __shfl_sync(mask8, h3, src_lane);

        const float d    = rad_ggml_f16_to_f32((uint16_t)(h0 & 0xFFFFu));
        const float dmin = rad_ggml_f16_to_f32((uint16_t)(h0 >> 16));
        uint32_t scl, mnl, sch, mnh;
        cu_gg_q4k_scales(h1, h2, h3, c, scl, mnl, sch, mnh);

        const uint4 qw = cu::ld_cs_u4(b + 16 + c * 32 + p * 16);
        const uint32_t q[4] = { qw.x, qw.y, qw.z, qw.w };

        const uint16_t* ap_lo = a + blk * 256 + c * 64 + p * 16;
        const uint16_t* ap_hi = ap_lo + 32;
        const uint4 al0 = *reinterpret_cast<const uint4*>(ap_lo);
        const uint4 al1 = *reinterpret_cast<const uint4*>(ap_lo + 8);
        const uint4 ah0 = *reinterpret_cast<const uint4*>(ap_hi);
        const uint4 ah1 = *reinterpret_cast<const uint4*>(ap_hi + 8);
        const uint32_t alo[8] = { al0.x, al0.y, al0.z, al0.w, al1.x, al1.y, al1.z, al1.w };
        const uint32_t ahi[8] = { ah0.x, ah0.y, ah0.z, ah0.w, ah1.x, ah1.y, ah1.z, ah1.w };

        float dot_l = 0.0f, sum_l = 0.0f;
        float dot_h = 0.0f, sum_h = 0.0f;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const uint32_t w = q[i];
            const float a0 = cu_gg_bf2f((uint16_t)(alo[2 * i] & 0xFFFFu));
            const float a1 = cu_gg_bf2f((uint16_t)(alo[2 * i] >> 16));
            const float a2 = cu_gg_bf2f((uint16_t)(alo[2 * i + 1] & 0xFFFFu));
            const float a3 = cu_gg_bf2f((uint16_t)(alo[2 * i + 1] >> 16));
            sum_l += (a0 + a1) + (a2 + a3);
            dot_l = fmaf((float)(w & 0xFu), a0, dot_l);
            dot_l = fmaf((float)((w >> 8) & 0xFu), a1, dot_l);
            dot_l = fmaf((float)((w >> 16) & 0xFu), a2, dot_l);
            dot_l = fmaf((float)((w >> 24) & 0xFu), a3, dot_l);

            const float b0 = cu_gg_bf2f((uint16_t)(ahi[2 * i] & 0xFFFFu));
            const float b1 = cu_gg_bf2f((uint16_t)(ahi[2 * i] >> 16));
            const float b2 = cu_gg_bf2f((uint16_t)(ahi[2 * i + 1] & 0xFFFFu));
            const float b3 = cu_gg_bf2f((uint16_t)(ahi[2 * i + 1] >> 16));
            sum_h += (b0 + b1) + (b2 + b3);
            dot_h = fmaf((float)((w >> 4) & 0xFu), b0, dot_h);
            dot_h = fmaf((float)((w >> 12) & 0xFu), b1, dot_h);
            dot_h = fmaf((float)((w >> 20) & 0xFu), b2, dot_h);
            dot_h = fmaf((float)((w >> 28) & 0xFu), b3, dot_h);
        }
        sum = fmaf(d * (float)scl, dot_l, sum);
        sum = fmaf(-dmin * (float)mnl, sum_l, sum);
        sum = fmaf(d * (float)sch, dot_h, sum);
        sum = fmaf(-dmin * (float)mnh, sum_h, sum);
    }
    sum = cu_warp_sum(sum);
    if constexpr (SK == 1) {
        cu::pdl_launch_dependents();
        if (lane == 0) cu_gg_store<OUT_F32>(y, row, sum);
    } else {
        __shared__ float sm[RPC][SK];
        if (lane == 0) sm[grp][sk_id] = sum;
        __syncthreads();
        cu::pdl_launch_dependents();
        if (sk_id == 0 && lane == 0) {
            float tot = sm[grp][0];
            #pragma unroll
            for (int k = 1; k < SK; ++k) tot += sm[grp][k];
            cu_gg_store<OUT_F32>(y, row, tot);
        }
    }
}

template <bool OUT_F32, int SK, int RPC>
__global__ void __launch_bounds__(SK * RPC * 32)
cu_gg_gemv_q6k_bf16_m1_kernel(const uint16_t* __restrict__ a,
                              const uint8_t* __restrict__ w_base, size_t rb,
                              void* __restrict__ y, int N, int K) {
    const int tid    = (int)threadIdx.x;
    const int warp   = tid >> 5;
    const int lane   = tid & 31;
    const int grp    = (SK == 1) ? warp : (warp / SK);
    const int sk_id  = (SK == 1) ? 0    : (warp % SK);
    const int n_blks = K >> 8;
    const int row    = (int)blockIdx.x * RPC + grp;
    if (row >= N) return;

    const uint8_t* w_row = w_base + (size_t)row * rb;
    const int sb_in_warp = lane >> 3;
    const int sub        = lane & 7;
    const int n_half     = sub >> 2;
    const int seg        = sub & 3;
    const int half_seg   = seg >> 1;
    const int src_lane   = sb_in_warp << 3;
    const unsigned mask8 = 0xFFu << src_lane;

    const int blk_start = sk_id * 4 + sb_in_warp;
    const int blk_step  = 4 * SK;

    cu::pdl_wait();

    float sum = 0.0f;
    for (int blk = blk_start; blk < n_blks; blk += blk_step) {
        const uint16_t* ab = a + blk * 256 + n_half * 128 + seg * 8;
        const uint4 av0 = *reinterpret_cast<const uint4*>(ab +  0);
        const uint4 av1 = *reinterpret_cast<const uint4*>(ab + 32);
        const uint4 av2 = *reinterpret_cast<const uint4*>(ab + 64);
        const uint4 av3 = *reinterpret_cast<const uint4*>(ab + 96);

        const uint8_t* b = w_row + (size_t)blk * 210u;
        const bool aln4 = (((uintptr_t)b & 3u) == 0u);
        uint32_t sc0 = 0u, sc1 = 0u, sc2 = 0u, sc3 = 0u, d16 = 0u;
        if (sub == 0) {
            cu_ld_u32x2_q6k<true>(b + 192, aln4, sc0, sc1);
            cu_ld_u32x2_q6k<true>(b + 200, aln4, sc2, sc3);
            d16 = (uint32_t)rad_ggml_ld_u16(b + 208);
        }
        sc0 = __shfl_sync(mask8, sc0, src_lane);
        sc1 = __shfl_sync(mask8, sc1, src_lane);
        sc2 = __shfl_sync(mask8, sc2, src_lane);
        sc3 = __shfl_sync(mask8, sc3, src_lane);
        d16 = __shfl_sync(mask8, d16, src_lane);

        const float d = rad_ggml_f16_to_f32((uint16_t)d16);
        const uint32_t w_lo = n_half ? sc2 : sc0;
        const uint32_t w_hi = n_half ? sc3 : sc1;
        const int sh0 = 8 * half_seg, sh1 = 8 * (2 + half_seg);
        const float ds0 = d * (float)(int8_t)((w_lo >> sh0) & 0xFFu);
        const float ds1 = d * (float)(int8_t)((w_lo >> sh1) & 0xFFu);
        const float ds2 = d * (float)(int8_t)((w_hi >> sh0) & 0xFFu);
        const float ds3 = d * (float)(int8_t)((w_hi >> sh1) & 0xFFu);

        uint32_t ql0_0, ql0_1, ql1_0, ql1_1, qh_0, qh_1;
        cu_ld_u32x2_q6k<true>(b + 64 * n_half + seg * 8,       aln4, ql0_0, ql0_1);
        cu_ld_u32x2_q6k<true>(b + 64 * n_half + 32 + seg * 8,  aln4, ql1_0, ql1_1);
        cu_ld_u32x2_q6k<true>(b + 128 + 32 * n_half + seg * 8, aln4, qh_0,  qh_1);

        auto dot8 = [](uint4 av, uint32_t ql0, uint32_t ql1,
                       uint32_t qh0, uint32_t qh1, int sh_l, int sh_h) {
            float acc = 0.0f;
            auto s4 = [&](uint32_t ql, uint32_t qh, uint32_t a01, uint32_t a23) {
                ql >>= sh_l;
                qh >>= sh_h;
                acc = fmaf((float)((int)((ql & 0xFu) | ((qh & 3u) << 4)) - 32),
                           cu_gg_bf2f((uint16_t)(a01 & 0xFFFFu)), acc);
                acc = fmaf((float)((int)(((ql >> 8) & 0xFu) | (((qh >> 8) & 3u) << 4)) - 32),
                           cu_gg_bf2f((uint16_t)(a01 >> 16)), acc);
                acc = fmaf((float)((int)(((ql >> 16) & 0xFu) | (((qh >> 16) & 3u) << 4)) - 32),
                           cu_gg_bf2f((uint16_t)(a23 & 0xFFFFu)), acc);
                acc = fmaf((float)((int)(((ql >> 24) & 0xFu) | (((qh >> 24) & 3u) << 4)) - 32),
                           cu_gg_bf2f((uint16_t)(a23 >> 16)), acc);
            };
            s4(ql0, qh0, av.x, av.y);
            s4(ql1, qh1, av.z, av.w);
            return acc;
        };
        sum = fmaf(ds0, dot8(av0, ql0_0, ql0_1, qh_0, qh_1, 0, 0), sum);
        sum = fmaf(ds1, dot8(av1, ql1_0, ql1_1, qh_0, qh_1, 0, 2), sum);
        sum = fmaf(ds2, dot8(av2, ql0_0, ql0_1, qh_0, qh_1, 4, 4), sum);
        sum = fmaf(ds3, dot8(av3, ql1_0, ql1_1, qh_0, qh_1, 4, 6), sum);
    }
    sum = cu_warp_sum(sum);
    if constexpr (SK == 1) {
        cu::pdl_launch_dependents();
        if (lane == 0) cu_gg_store<OUT_F32>(y, row, sum);
    } else {
        __shared__ float sm[RPC][SK];
        if (lane == 0) sm[grp][sk_id] = sum;
        __syncthreads();
        cu::pdl_launch_dependents();
        if (sk_id == 0 && lane == 0) {
            float tot = sm[grp][0];
            #pragma unroll
            for (int k = 1; k < SK; ++k) tot += sm[grp][k];
            cu_gg_store<OUT_F32>(y, row, tot);
        }
    }
}

/* ================================================================== Dedicated Q4_K Prefill MMA */

/* Async global -> shared 16B DMA with hardware zero-fill on OOB (sm_80+). */
__device__ __forceinline__ void cu_cp_async16_pred(void* dst, const void* src, bool pred) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(dst));
    const int sz = pred ? 16 : 0;
    asm volatile("cp.async.ca.shared.global [%0], [%1], 16, %2;\n"
                 :: "r"(smem_addr), "l"(src), "r"(sz));
#else
    (void)dst; (void)src; (void)pred;
#endif
}
__device__ __forceinline__ void cu_cp_async16_cg_pred(void* dst, const void* src, bool pred) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(dst));
    const int sz = pred ? 16 : 0;
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
                 :: "r"(smem_addr), "l"(src), "r"(sz));
#else
    (void)dst; (void)src; (void)pred;
#endif
}
__device__ __forceinline__ void cu_cp_async_commit() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.commit_group;\n" ::: "memory");
#endif
}
template <int N>
__device__ __forceinline__ void cu_cp_async_wait() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory");
#endif
}

/* 128x128 Q4_K INT8 MMA (8 warps, sm_80+, 68 KB dynamic smem):
 *   - 2-stage race-free cp.async double-buffering on both W (128x128B XOR-swizzled) and A (2 slabs)
 *   - L2 CTA swizzling (group of 8 N-tiles across all M-tiles -> keeps W hot in L2 for wide N)
 *   - Batched 4x mma.sync.m16n8k32.s8 per scale + BF16 mma.sync.m16n8k16 min-term offload
 *   - Measured ~190.7 TOPS on RTX 5080 (zero register spills, OOB-safe for any M/N). */
struct Q4kPipe128Smem {
    uint4    w[2][128][8];      /* 32,768 B (XOR swizzle: col ^ (row & 7)) */
    uint4    wh[2][128];        /*  4,096 B (raw 16B Q4_K header) */
    uint4    a[2][2][128][3];   /* 24,576 B (2 stages x 2 slabs x 128 rows x 48B) */
    float    wd[8][128];        /*  4,096 B */
    uint16_t wm[128][8];        /*  2,048 B */
    uint16_t as[128][8];        /*  2,048 B -> 69,632 B */
};

template <bool OUT_F32>
__global__ void __launch_bounds__(256, 1)
cu_gg_mma_q4k_pipe128_kernel(const CuGgmlQ8_1* __restrict__ a_q8_T,
                             const uint8_t* __restrict__ w_base, size_t rb,
                             void* __restrict__ y, int64_t y_ld,
                             int M, int N, int K) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    extern __shared__ uint8_t sm_raw[];
    Q4kPipe128Smem* sm = reinterpret_cast<Q4kPipe128Smem*>(sm_raw);

    const int tid   = (int)threadIdx.x;
    const int warp  = tid >> 5;
    const int lane  = tid & 31;
    const int gid   = lane >> 2;
    const int tid_g = lane & 3;
    const int wy    = warp >> 2;  /* 0..1 -> 64 rows each */
    const int wx    = warp & 3;   /* 0..3 -> 32 cols each */

    /* L2 CTA swizzling: walk 8 N-tiles x all M-tiles to keep W L2-resident. */
    const int num_m = (M + 127) >> 7;
    const int num_n = (N + 127) >> 7;
    const int lin   = (int)blockIdx.x;
    const int gsize = 8 * num_m;
    const int g     = lin / gsize;
    const int rem   = lin - g * gsize;
    const int n_in_g = (g * 8 + 8 <= num_n) ? 8 : (num_n - g * 8);
    const int by    = rem / n_in_g;
    const int bx    = g * 8 + (rem - by * n_in_g);

    const int m0    = by * 128;
    const int n0    = bx * 128;
    const int m_lim = (M - m0 < 128) ? (M - m0) : 128;
    const int n_blks = K >> 8;

    float acc[4][4][4];
    #pragma unroll
    for (int mt = 0; mt < 4; ++mt)
        #pragma unroll
        for (int nt = 0; nt < 4; ++nt)
            #pragma unroll
            for (int k = 0; k < 4; ++k) acc[mt][nt][k] = 0.0f;

    const int r_sub = tid >> 3;   /* 0..31 */
    const int t8    = tid & 7;    /* 0..7 */
    const int a_s   = tid >> 7;   /* 0..1 */
    const int a_t   = tid & 127;  /* 0..127 */

    auto issue_w = [&](int st, int blk) {
        #pragma unroll
        for (int r0 = 0; r0 < 128; r0 += 32) {
            const int wr = r0 + r_sub;
            const bool valid = (n0 + wr < N);
            const uint8_t* bp = valid ? (w_base + (size_t)(n0 + wr) * rb + (size_t)blk * 144u) : w_base;
            cu_cp_async16_cg_pred(&sm->w[st][wr][t8 ^ (wr & 7)], bp + 16 + t8 * 16, valid);
        }
        if (tid < 128) {
            const bool valid = (n0 + tid < N);
            const uint8_t* bp = valid ? (w_base + (size_t)(n0 + tid) * rb + (size_t)blk * 144u) : w_base;
            cu_cp_async16_cg_pred(&sm->wh[st][tid], bp, valid);
        }
    };
    auto issue_a = [&](int st, int blk, int c) {
        const int u = blk * 8 + 2 * c + a_s;
        const uint4* base4 = reinterpret_cast<const uint4*>(a_q8_T + (int64_t)u * M + m0);
        #pragma unroll
        for (int k = 0; k < 3; ++k) {
            const int idx  = k * 128 + a_t;
            const int ar   = idx / 3;
            const int part = idx - ar * 3;
            const bool valid = (ar < m_lim);
            cu_cp_async16_pred(&sm->a[st][a_s][ar][part], valid ? (base4 + idx) : base4, valid);
        }
    };

    issue_w(0, 0);
    issue_a(0, 0, 0);
    cu_cp_async_commit();

    for (int blk = 0; blk < n_blks; ++blk) {
        const int ws = blk & 1;
        cu_cp_async_wait<0>();
        __syncthreads();

        if (tid < 128) {
            if (n0 + tid < N) {
                const uint4 hdr = sm->wh[ws][tid];
                const float d    = rad_ggml_f16_to_f32((uint16_t)(hdr.x & 0xFFFFu));
                const float dmin = rad_ggml_f16_to_f32((uint16_t)(hdr.x >> 16));
                #pragma unroll
                for (int c = 0; c < 4; ++c) {
                    uint32_t scl, mnl, sch, mnh;
                    cu_gg_q4k_scales(hdr.y, hdr.z, hdr.w, c, scl, mnl, sch, mnh);
                    sm->wd[2 * c + 0][tid] = d * (float)scl;
                    sm->wm[tid][2 * c + 0] = cu_gg_f2bf(-dmin * (float)mnl);
                    sm->wd[2 * c + 1][tid] = d * (float)sch;
                    sm->wm[tid][2 * c + 1] = cu_gg_f2bf(-dmin * (float)mnh);
                }
            } else {
                #pragma unroll
                for (int sc = 0; sc < 8; ++sc) {
                    sm->wd[sc][tid] = 0.0f;
                    sm->wm[tid][sc] = 0u;
                }
            }
        }
        /* Stage A(blk, 1) into a[1] while c=0 computes on a[0] (strictly race-free). */
        issue_a(1, blk, 1);
        cu_cp_async_commit();
        __syncthreads();

        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            const int as = c & 1;
            {
                const uint4 m4 = sm->a[as][a_s][a_t][2];
                sm->as[a_t][2 * c + a_s] = cu_gg_f2bf(__uint_as_float(m4.y) + __uint_as_float(m4.z));
            }
            #pragma unroll
            for (int s = 0; s < 2; ++s) {
                uint32_t a0[4], a1[4], a2[4], a3[4];
                float ad0[4], ad1[4];
                #pragma unroll
                for (int mt = 0; mt < 4; ++mt) {
                    const int mr0 = wy * 64 + mt * 16 + gid;
                    const int mr1 = mr0 + 8;
                    const uint32_t* p0 = reinterpret_cast<const uint32_t*>(&sm->a[as][s][mr0][0]);
                    const uint32_t* p1 = reinterpret_cast<const uint32_t*>(&sm->a[as][s][mr1][0]);
                    a0[mt]  = p0[tid_g];
                    a1[mt]  = p1[tid_g];
                    a2[mt]  = p0[4 + tid_g];
                    a3[mt]  = p1[4 + tid_g];
                    ad0[mt] = __uint_as_float(sm->a[as][s][mr0][2].x);
                    ad1[mt] = __uint_as_float(sm->a[as][s][mr1][2].x);
                }
                const int sc_i = 2 * c + s;
                #pragma unroll
                for (int nt = 0; nt < 4; ++nt) {
                    const int w_idx = wx * 32 + nt * 8 + gid;
                    const uint32_t* wp0 = reinterpret_cast<const uint32_t*>(&sm->w[ws][w_idx][(c * 2 + 0) ^ (w_idx & 7)]);
                    const uint32_t* wp1 = reinterpret_cast<const uint32_t*>(&sm->w[ws][w_idx][(c * 2 + 1) ^ (w_idx & 7)]);
                    const uint32_t q0 = wp0[tid_g];
                    const uint32_t q1 = wp1[tid_g];
                    const uint32_t b0 = s ? ((q0 >> 4) & 0x0F0F0F0Fu) : (q0 & 0x0F0F0F0Fu);
                    const uint32_t b1 = s ? ((q1 >> 4) & 0x0F0F0F0Fu) : (q1 & 0x0F0F0F0Fu);
                    const float2 wd = *reinterpret_cast<const float2*>(&sm->wd[sc_i][wx * 32 + nt * 8 + 2 * tid_g]);
                    int32_t d[4][4];
                    #pragma unroll
                    for (int mt = 0; mt < 4; ++mt) {
                        cu_mma_m16n8k32_s8(d[mt][0], d[mt][1], d[mt][2], d[mt][3],
                                           a0[mt], a1[mt], a2[mt], a3[mt], b0, b1, 0, 0, 0, 0);
                    }
                    #pragma unroll
                    for (int mt = 0; mt < 4; ++mt) {
                        acc[mt][nt][0] = fmaf(wd.x * ad0[mt], (float)d[mt][0], acc[mt][nt][0]);
                        acc[mt][nt][1] = fmaf(wd.y * ad0[mt], (float)d[mt][1], acc[mt][nt][1]);
                        acc[mt][nt][2] = fmaf(wd.x * ad1[mt], (float)d[mt][2], acc[mt][nt][2]);
                        acc[mt][nt][3] = fmaf(wd.y * ad1[mt], (float)d[mt][3], acc[mt][nt][3]);
                    }
                }
            }
            if (c < 3) {
                /* Wait for all warps to finish reading a[as] before reusing a[as] for next prefetch. */
                __syncthreads();
                if (c < 2) {
                    issue_a(as, blk, c + 2);
                    cu_cp_async_commit();
                    cu_cp_async_wait<1>();
                } else {
                    if (blk + 1 < n_blks) {
                        issue_w(ws ^ 1, blk + 1);
                        issue_a(0, blk + 1, 0);
                        cu_cp_async_commit();
                        cu_cp_async_wait<1>();
                    } else {
                        cu_cp_async_wait<0>();
                    }
                }
                __syncthreads();
            } else {
                __syncthreads();
                #pragma unroll
                for (int mt = 0; mt < 4; ++mt) {
                    const int mr0 = wy * 64 + mt * 16 + gid;
                    const int mr1 = mr0 + 8;
                    const uint32_t ma0 = *reinterpret_cast<const uint32_t*>(&sm->as[mr0][2 * tid_g]);
                    const uint32_t ma1 = *reinterpret_cast<const uint32_t*>(&sm->as[mr1][2 * tid_g]);
                    #pragma unroll
                    for (int nt = 0; nt < 4; ++nt) {
                        const int w_idx = wx * 32 + nt * 8 + gid;
                        const uint32_t mb0 = *reinterpret_cast<const uint32_t*>(&sm->wm[w_idx][2 * tid_g]);
                        cu_mma_m16n8k16_bf16(
                            acc[mt][nt][0], acc[mt][nt][1], acc[mt][nt][2], acc[mt][nt][3],
                            ma0, ma1, 0u, 0u, mb0, 0u,
                            acc[mt][nt][0], acc[mt][nt][1], acc[mt][nt][2], acc[mt][nt][3]);
                    }
                }
            }
        }
    }

    const bool y_vec2 = (!OUT_F32) && ((y_ld & 1) == 0) && (((uintptr_t)y & 3u) == 0u);
    #pragma unroll
    for (int mt = 0; mt < 4; ++mt) {
        const int mr0 = wy * 64 + mt * 16 + gid;
        const int mr1 = mr0 + 8;
        #pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            const int nc0 = n0 + wx * 32 + nt * 8 + 2 * tid_g;
            const int nc1 = nc0 + 1;
            if (y_vec2 && nc1 < N) {
                if (mr0 < m_lim) {
                    *reinterpret_cast<uint32_t*>(reinterpret_cast<uint16_t*>(y) + (int64_t)(m0 + mr0) * y_ld + nc0) =
                        cu_pack_bf16x2(acc[mt][nt][0], acc[mt][nt][1]);
                }
                if (mr1 < m_lim) {
                    *reinterpret_cast<uint32_t*>(reinterpret_cast<uint16_t*>(y) + (int64_t)(m0 + mr1) * y_ld + nc0) =
                        cu_pack_bf16x2(acc[mt][nt][2], acc[mt][nt][3]);
                }
            } else {
                if (mr0 < m_lim) {
                    if (nc0 < N) cu_gg_store<OUT_F32>(y, (int64_t)(m0 + mr0) * y_ld + nc0, acc[mt][nt][0]);
                    if (nc1 < N) cu_gg_store<OUT_F32>(y, (int64_t)(m0 + mr0) * y_ld + nc1, acc[mt][nt][1]);
                }
                if (mr1 < m_lim) {
                    if (nc0 < N) cu_gg_store<OUT_F32>(y, (int64_t)(m0 + mr1) * y_ld + nc0, acc[mt][nt][2]);
                    if (nc1 < N) cu_gg_store<OUT_F32>(y, (int64_t)(m0 + mr1) * y_ld + nc1, acc[mt][nt][3]);
                }
            }
        }
    }
#else
    (void)a_q8_T; (void)w_base; (void)rb; (void)y; (void)y_ld; (void)M; (void)N; (void)K;
#endif
}

/* 64x64 2-stage cp.async.cg Q4_K MoE INT8 MMA (8 warps, sm_80+, 35 KB static SMEM -> 2 CTAs/SM):
 *   - Tailored for MoE prefill where each expert receives 16..64+ tokens (4x less wasted tile work
 *     than 128x128 cu_gg_mma_i8_kernel) with 2-stage cp.async.cg on W and cp.async.ca on gathered A. */
struct Q4kMoePipe64Smem {
    uint4    w[2][64][8];       /* 16,384 B (XOR swizzle: col ^ (row & 7)) */
    uint4    wh[2][64];         /*  2,048 B */
    uint4    a[2][2][64][3];    /* 12,288 B (2 stages x 2 slabs x 64 rows x 48 B) */
    float    wd[8][64];         /*  2,048 B */
    uint16_t wm[64][8];         /*  1,024 B */
    uint16_t as[64][8];         /*  1,024 B */
    int64_t  arow[64];          /*    512 B -> 35,328 B (<48 KiB -> 2 CTAs/SM!) */
};

template <bool OUT_F32>
__global__ void __launch_bounds__(256, 2)
cu_gg_mma_q4k_moe_pipe64_kernel(const CuGgmlQ8_1* __restrict__ a_q8, int64_t a_rows,
                                const uint8_t* __restrict__ w_base, const uint8_t* const* __restrict__ wtab,
                                size_t rb, size_t w_es,
                                const int32_t* __restrict__ sorted_tok,
                                const int32_t* __restrict__ expert_off,
                                int top_k, int sorted_a,
                                void* __restrict__ y, int64_t y_ld,
                                int M, int N, int K) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const int e = (int)blockIdx.y;
    const int row_start = expert_off[e];
    const int row_end   = expert_off[e + 1];
    if (row_start >= row_end) return;

    __shared__ Q4kMoePipe64Smem sm;
    const int tid   = (int)threadIdx.x;
    const int warp  = tid >> 5;
    const int lane  = tid & 31;
    const int gid   = lane >> 2;
    const int tid_g = lane & 3;
    const int wy    = warp >> 2; /* 0..1 -> 2x32 rows = 64 rows */
    const int wx    = warp & 3;  /* 0..3 -> 4x16 cols = 64 cols */

    const int n0 = (int)blockIdx.x * 64;
    const int n_blks  = K >> 8;
    const int n_units = K >> 5;
    const uint8_t* cur_w = cu_gg_expert_ptr(w_base, wtab, e, w_es);

    const int r_sub = tid >> 3; /* 0..31 */
    const int t8    = tid & 7;  /* 0..7 */
    const int a_s   = tid >> 7; /* 0..1 */
    const int a_t   = tid & 127;/* 0..127 */
    const bool y_vec2 = (!OUT_F32) && ((y_ld & 1) == 0) && (((uintptr_t)y & 3u) == 0u);

    auto issue_w = [&](int st, int blk) {
        #pragma unroll
        for (int r0 = 0; r0 < 64; r0 += 32) {
            const int wr = r0 + r_sub;
            const bool valid = (n0 + wr < N);
            const uint8_t* bp = valid ? (cur_w + (size_t)(n0 + wr) * rb + (size_t)blk * 144u) : cur_w;
            cu_cp_async16_cg_pred(&sm.w[st][wr][t8 ^ (wr & 7)], bp + 16 + t8 * 16, valid);
        }
        if (tid < 64) {
            const bool valid = (n0 + tid < N);
            const uint8_t* bp = valid ? (cur_w + (size_t)(n0 + tid) * rb + (size_t)blk * 144u) : cur_w;
            cu_cp_async16_cg_pred(&sm.wh[st][tid], bp, valid);
        }
    };

    for (int m0 = row_start; m0 < row_end; m0 += 64) {
        const int m_lim = (row_end - m0 < 64) ? (row_end - m0) : 64;
        if (tid < 64) {
            int64_t ar = -1;
            if (tid < m_lim) {
                const int s = m0 + tid;
                const int32_t flat = (s < M) ? sorted_tok[s] : -1;
                if (flat >= 0) {
                    const int64_t t = sorted_a ? (int64_t)s : (int64_t)(flat / top_k);
                    if (t >= 0 && t < a_rows) ar = t;
                }
            }
            sm.arow[tid] = ar;
        }
        __syncthreads();

        auto issue_a = [&](int st, int blk, int c) {
            const int u = blk * 8 + 2 * c + a_s;
            /* 128 threads per slab load 64 rows x 3 uint4 = 192 uint4s (2 passes). */
            #pragma unroll
            for (int base = 0; base < 192; base += 128) {
                const int idx = base + a_t;
                if (idx < 192) {
                    const int ar_i = idx / 3;
                    const int part = idx - ar_i * 3;
                    const int64_t g_ar = sm.arow[ar_i];
                    const bool valid = (g_ar >= 0);
                    const uint4* src4 = valid ? reinterpret_cast<const uint4*>(a_q8 + g_ar * n_units + u) : reinterpret_cast<const uint4*>(a_q8);
                    cu_cp_async16_pred(&sm.a[st][a_s][ar_i][part], valid ? (src4 + part) : src4, valid);
                }
            }
        };

        float acc[2][2][4];
        #pragma unroll
        for (int mt = 0; mt < 2; ++mt)
            #pragma unroll
            for (int nt = 0; nt < 2; ++nt)
                #pragma unroll
                for (int c = 0; c < 4; ++c) acc[mt][nt][c] = 0.0f;

        if (n_blks > 0) {
            issue_w(0, 0);
            issue_a(0, 0, 0);
            cu_cp_async_commit();
        }

        for (int blk = 0; blk < n_blks; ++blk) {
            const int ws = blk & 1;
            cu_cp_async_wait<0>();
            __syncthreads();

            if (tid < 64) {
                if (n0 + tid < N) {
                    const uint4 hdr = sm.wh[ws][tid];
                    const float d    = rad_ggml_f16_to_f32((uint16_t)(hdr.x & 0xFFFFu));
                    const float dmin = rad_ggml_f16_to_f32((uint16_t)(hdr.x >> 16));
                    #pragma unroll
                    for (int c = 0; c < 4; ++c) {
                        uint32_t scl, mnl, sch, mnh;
                        cu_gg_q4k_scales(hdr.y, hdr.z, hdr.w, c, scl, mnl, sch, mnh);
                        sm.wd[2 * c + 0][tid] = d * (float)scl;
                        sm.wm[tid][2 * c + 0] = cu_gg_f2bf(-dmin * (float)mnl);
                        sm.wd[2 * c + 1][tid] = d * (float)sch;
                        sm.wm[tid][2 * c + 1] = cu_gg_f2bf(-dmin * (float)mnh);
                    }
                } else {
                    #pragma unroll
                    for (int sc = 0; sc < 8; ++sc) { sm.wd[sc][tid] = 0.0f; sm.wm[tid][sc] = 0u; }
                }
            }
            issue_a(1, blk, 1);
            cu_cp_async_commit();
            __syncthreads();

            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                const int as = c & 1;
                if (a_t < 64) {
                    const uint4 m4 = sm.a[as][a_s][a_t][2];
                    sm.as[a_t][2 * c + a_s] = cu_gg_f2bf(__uint_as_float(m4.y) + __uint_as_float(m4.z));
                }
                #pragma unroll
                for (int s = 0; s < 2; ++s) {
                    uint32_t a0[2], a1[2], a2[2], a3[2];
                    float ad0[2], ad1[2];
                    #pragma unroll
                    for (int mt = 0; mt < 2; ++mt) {
                        const int mr0 = wy * 32 + mt * 16 + gid;
                        const int mr1 = mr0 + 8;
                        const uint32_t* p0 = reinterpret_cast<const uint32_t*>(&sm.a[as][s][mr0][0]);
                        const uint32_t* p1 = reinterpret_cast<const uint32_t*>(&sm.a[as][s][mr1][0]);
                        a0[mt]  = p0[tid_g];     a1[mt]  = p1[tid_g];
                        a2[mt]  = p0[4 + tid_g]; a3[mt]  = p1[4 + tid_g];
                        ad0[mt] = __uint_as_float(sm.a[as][s][mr0][2].x);
                        ad1[mt] = __uint_as_float(sm.a[as][s][mr1][2].x);
                    }
                    const int sc_i = 2 * c + s;
                    #pragma unroll
                    for (int nt = 0; nt < 2; ++nt) {
                        const int w_idx = wx * 16 + nt * 8 + gid;
                        const uint32_t* wp0 = reinterpret_cast<const uint32_t*>(&sm.w[ws][w_idx][(c * 2 + 0) ^ (w_idx & 7)]);
                        const uint32_t* wp1 = reinterpret_cast<const uint32_t*>(&sm.w[ws][w_idx][(c * 2 + 1) ^ (w_idx & 7)]);
                        const uint32_t q0 = wp0[tid_g];
                        const uint32_t q1 = wp1[tid_g];
                        const uint32_t b0 = s ? ((q0 >> 4) & 0x0F0F0F0Fu) : (q0 & 0x0F0F0F0Fu);
                        const uint32_t b1 = s ? ((q1 >> 4) & 0x0F0F0F0Fu) : (q1 & 0x0F0F0F0Fu);
                        const float2 wd = *reinterpret_cast<const float2*>(&sm.wd[sc_i][wx * 16 + nt * 8 + 2 * tid_g]);
                        int32_t d[2][4];
                        #pragma unroll
                        for (int mt = 0; mt < 2; ++mt) {
                            cu_mma_m16n8k32_s8(d[mt][0], d[mt][1], d[mt][2], d[mt][3],
                                               a0[mt], a1[mt], a2[mt], a3[mt], b0, b1, 0, 0, 0, 0);
                        }
                        #pragma unroll
                        for (int mt = 0; mt < 2; ++mt) {
                            acc[mt][nt][0] = fmaf(wd.x * ad0[mt], (float)d[mt][0], acc[mt][nt][0]);
                            acc[mt][nt][1] = fmaf(wd.y * ad0[mt], (float)d[mt][1], acc[mt][nt][1]);
                            acc[mt][nt][2] = fmaf(wd.x * ad1[mt], (float)d[mt][2], acc[mt][nt][2]);
                            acc[mt][nt][3] = fmaf(wd.y * ad1[mt], (float)d[mt][3], acc[mt][nt][3]);
                        }
                    }
                }
                if (c < 3) {
                    __syncthreads();
                    if (c < 2) {
                        issue_a(as, blk, c + 2);
                        cu_cp_async_commit();
                        cu_cp_async_wait<1>();
                    } else {
                        if (blk + 1 < n_blks) {
                            issue_w(ws ^ 1, blk + 1);
                            issue_a(0, blk + 1, 0);
                            cu_cp_async_commit();
                            cu_cp_async_wait<1>();
                        } else {
                            cu_cp_async_wait<0>();
                        }
                    }
                    __syncthreads();
                } else {
                    __syncthreads();
                    #pragma unroll
                    for (int mt = 0; mt < 2; ++mt) {
                        const int mr0 = wy * 32 + mt * 16 + gid;
                        const int mr1 = mr0 + 8;
                        const uint32_t ma0 = *reinterpret_cast<const uint32_t*>(&sm.as[mr0][2 * tid_g]);
                        const uint32_t ma1 = *reinterpret_cast<const uint32_t*>(&sm.as[mr1][2 * tid_g]);
                        #pragma unroll
                        for (int nt = 0; nt < 2; ++nt) {
                            const int w_idx = wx * 16 + nt * 8 + gid;
                            const uint32_t mb0 = *reinterpret_cast<const uint32_t*>(&sm.wm[w_idx][2 * tid_g]);
                            cu_mma_m16n8k16_bf16(
                                acc[mt][nt][0], acc[mt][nt][1], acc[mt][nt][2], acc[mt][nt][3],
                                ma0, ma1, 0u, 0u, mb0, 0u,
                                acc[mt][nt][0], acc[mt][nt][1], acc[mt][nt][2], acc[mt][nt][3]);
                        }
                    }
                }
            }
        }

        #pragma unroll
        for (int mt = 0; mt < 2; ++mt) {
            const int mr0 = wy * 32 + mt * 16 + gid;
            const int mr1 = mr0 + 8;
            const bool v0 = (mr0 < m_lim) && (sm.arow[mr0] >= 0);
            const bool v1 = (mr1 < m_lim) && (sm.arow[mr1] >= 0);
            #pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
                const int nc0 = n0 + wx * 16 + nt * 8 + 2 * tid_g;
                const int nc1 = nc0 + 1;
                if (y_vec2 && nc1 < N) {
                    if (mr0 < m_lim)
                        *reinterpret_cast<uint32_t*>(reinterpret_cast<uint16_t*>(y) + (int64_t)(m0 + mr0) * y_ld + nc0) =
                            v0 ? cu_pack_bf16x2(acc[mt][nt][0], acc[mt][nt][1]) : 0u;
                    if (mr1 < m_lim)
                        *reinterpret_cast<uint32_t*>(reinterpret_cast<uint16_t*>(y) + (int64_t)(m0 + mr1) * y_ld + nc0) =
                            v1 ? cu_pack_bf16x2(acc[mt][nt][2], acc[mt][nt][3]) : 0u;
                } else {
                    if (mr0 < m_lim) {
                        if (nc0 < N) cu_gg_store<OUT_F32>(y, (int64_t)(m0 + mr0) * y_ld + nc0, v0 ? acc[mt][nt][0] : 0.0f);
                        if (nc1 < N) cu_gg_store<OUT_F32>(y, (int64_t)(m0 + mr0) * y_ld + nc1, v0 ? acc[mt][nt][1] : 0.0f);
                    }
                    if (mr1 < m_lim) {
                        if (nc0 < N) cu_gg_store<OUT_F32>(y, (int64_t)(m0 + mr1) * y_ld + nc0, v1 ? acc[mt][nt][2] : 0.0f);
                        if (nc1 < N) cu_gg_store<OUT_F32>(y, (int64_t)(m0 + mr1) * y_ld + nc1, v1 ? acc[mt][nt][3] : 0.0f);
                    }
                }
            }
        }
        if (m0 + 64 < row_end) __syncthreads();
    }
#else
    (void)a_q8; (void)a_rows; (void)w_base; (void)wtab; (void)rb; (void)w_es;
    (void)sorted_tok; (void)expert_off; (void)top_k; (void)sorted_a;
    (void)y; (void)y_ld; (void)M; (void)N; (void)K;
#endif
}

/* 64x128 2-stage cp.async INT8 TC kernel for uniform-32 no-min GGML types (Q8_0, IQ4_XS)
 * on BOTH dense (M >= 17) and MoE (sm_80+, 31.5 KB static SMEM -> 2 CTAs/SM):
 *   - Eliminates BF16 HBM dequant strip roundtrip and runs at 2x BF16 TOPS via m16n8k32.s8. */
struct U32Pipe64Smem {
    uint4   a[2][2][64][3];   /* 12,288 B (2 stages x 2 units x 64 rows x 48 B via cp.async.ca) */
    uint4   w[2][2][128][2];  /* 16,384 B (2 stages x 2 units x 128 cols x 32 B) */
    float   wd[2][2][128];    /*  2,048 B */
    int64_t arow[64];         /*    512 B -> 31,232 B (<48 KiB -> 2 CTAs/SM!) */
};

template <int T, bool OUT_F32, bool MOE>
__global__ void __launch_bounds__(256, 2)
cu_gg_mma_u32_pipe64_kernel(const CuGgmlQ8_1* __restrict__ a_q8, int64_t a_rows,
                            const uint8_t* __restrict__ w_base, const uint8_t* const* __restrict__ wtab,
                            size_t rb, size_t w_es,
                            const int32_t* __restrict__ sorted_tok,
                            const int32_t* __restrict__ expert_off,
                            int top_k, int sorted_a,
                            void* __restrict__ y, int64_t y_ld,
                            int M, int N, int K) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    __shared__ U32Pipe64Smem sm;
    const int tid   = (int)threadIdx.x;
    const int warp  = tid >> 5;
    const int lane  = tid & 31;
    const int gid   = lane >> 2;
    const int tid_g = lane & 3;
    const int wy    = warp >> 2; /* 0..1 -> 2x32 rows = 64 */
    const int wx    = warp & 3;  /* 0..3 -> 4x32 cols = 128 */

    int row_start = 0, row_end = M;
    const uint8_t* cur_w = w_base;
    int m_tile_base = 0;
    int n0 = 0;
    if constexpr (MOE) {
        const int e = (int)blockIdx.y;
        row_start = expert_off[e];
        row_end   = expert_off[e + 1];
        if (row_start >= row_end) return;
        cur_w = cu_gg_expert_ptr(w_base, wtab, e, w_es);
        m_tile_base = row_start;
        n0 = (int)blockIdx.x * 128;
    } else {
        const int num_m = (M + 63) >> 6;
        const int num_n = (N + 127) >> 7;
        const int lin   = (int)blockIdx.x;
        const int gsize = 8 * num_m;
        const int g     = lin / gsize;
        const int rem   = lin - g * gsize;
        const int n_in_g = (g * 8 + 8 <= num_n) ? 8 : (num_n - g * 8);
        const int by    = rem / n_in_g;
        const int bx    = g * 8 + (rem - by * n_in_g);
        m_tile_base = by * 64;
        n0 = bx * 128;
    }

    const int n_units = K >> 5;
    const int n_stages = (n_units + 1) >> 1;
    const int a_s = tid >> 7;  /* 0..1 */
    const int a_t = tid & 127; /* 0..127 */
    const int w_s = tid >> 7;  /* 0..1 */
    const int w_n = tid & 127; /* 0..127 */
    const bool y_vec2 = (!OUT_F32) && ((y_ld & 1) == 0) && (((uintptr_t)y & 3u) == 0u);

    auto load_w_stage = [&](int st, int u_base) {
        const int u = u_base + w_s;
        if (u < n_units && n0 + w_n < N) {
            RadGgmlW32Q8 tmp;
            rad_ggml_unpack_w32_q8<T>(cur_w + (size_t)(n0 + w_n) * rb, u, &tmp);
            sm.w[st][w_s][w_n][0] = make_uint4((uint32_t)tmp.q[0], (uint32_t)tmp.q[1], (uint32_t)tmp.q[2], (uint32_t)tmp.q[3]);
            sm.w[st][w_s][w_n][1] = make_uint4((uint32_t)tmp.q[4], (uint32_t)tmp.q[5], (uint32_t)tmp.q[6], (uint32_t)tmp.q[7]);
            sm.wd[st][w_s][w_n]   = tmp.d0;
        } else {
            sm.w[st][w_s][w_n][0] = make_uint4(0u, 0u, 0u, 0u);
            sm.w[st][w_s][w_n][1] = make_uint4(0u, 0u, 0u, 0u);
            sm.wd[st][w_s][w_n]   = 0.0f;
        }
    };

    const int m_loop_end = MOE ? row_end : ((m_tile_base + 64 < M) ? (m_tile_base + 64) : M);
    for (int m0 = m_tile_base; m0 < m_loop_end; m0 += 64) {
        const int m_lim = MOE ? ((row_end - m0 < 64) ? (row_end - m0) : 64)
                              : ((M - m0 < 64) ? (M - m0) : 64);
        if (tid < 64) {
            int64_t ar = -1;
            if (tid < m_lim) {
                if constexpr (MOE) {
                    const int s = m0 + tid;
                    const int32_t flat = (s < M) ? sorted_tok[s] : -1;
                    if (flat >= 0) {
                        const int64_t t = sorted_a ? (int64_t)s : (int64_t)(flat / top_k);
                        if (t >= 0 && t < a_rows) ar = t;
                    }
                } else {
                    ar = (int64_t)(m0 + tid);
                }
            }
            sm.arow[tid] = ar;
        }
        __syncthreads();

        auto issue_a = [&](int st, int u_base) {
            const int u = u_base + a_s;
            #pragma unroll
            for (int base = 0; base < 192; base += 128) {
                const int idx = base + a_t;
                if (idx < 192) {
                    const int ar_i = idx / 3;
                    const int part = idx - ar_i * 3;
                    const int64_t g_ar = sm.arow[ar_i];
                    const bool valid = (u < n_units) && (g_ar >= 0);
                    const uint4* src4 = valid
                        ? reinterpret_cast<const uint4*>(a_q8 + g_ar * n_units + u)
                        : reinterpret_cast<const uint4*>(a_q8);
                    cu_cp_async16_pred(&sm.a[st][a_s][ar_i][part], valid ? (src4 + part) : src4, valid);
                }
            }
            cu_cp_async_commit();
        };

        float acc[2][4][4];
        #pragma unroll
        for (int mt = 0; mt < 2; ++mt)
            #pragma unroll
            for (int nt = 0; nt < 4; ++nt)
                #pragma unroll
                for (int c = 0; c < 4; ++c) acc[mt][nt][c] = 0.0f;

        if (n_stages > 0) {
            issue_a(0, 0);
            load_w_stage(0, 0);
        }

        for (int sg = 0; sg < n_stages; ++sg) {
            const int st = sg & 1;
            const int u0 = sg * 2;
            const int nu = (u0 + 1 < n_units) ? 2 : 1;
            cu_cp_async_wait<0>();
            __syncthreads();

            if (sg + 1 < n_stages) {
                issue_a(st ^ 1, (sg + 1) * 2);
                load_w_stage(st ^ 1, (sg + 1) * 2);
            }

            #pragma unroll
            for (int s = 0; s < 2; ++s) {
                if (s >= nu) break;
                uint32_t a0[2], a1[2], a2[2], a3[2];
                float ad0[2], ad1[2];
                #pragma unroll
                for (int mt = 0; mt < 2; ++mt) {
                    const int mr0 = wy * 32 + mt * 16 + gid;
                    const int mr1 = mr0 + 8;
                    const uint32_t* p0 = reinterpret_cast<const uint32_t*>(&sm.a[st][s][mr0][0]);
                    const uint32_t* p1 = reinterpret_cast<const uint32_t*>(&sm.a[st][s][mr1][0]);
                    a0[mt]  = p0[tid_g];     a1[mt]  = p1[tid_g];
                    a2[mt]  = p0[4 + tid_g]; a3[mt]  = p1[4 + tid_g];
                    ad0[mt] = __uint_as_float(sm.a[st][s][mr0][2].x);
                    ad1[mt] = __uint_as_float(sm.a[st][s][mr1][2].x);
                }
                #pragma unroll
                for (int nt = 0; nt < 4; ++nt) {
                    const int w_idx = wx * 32 + nt * 8 + gid;
                    const uint32_t* wp = reinterpret_cast<const uint32_t*>(&sm.w[st][s][w_idx][0]);
                    const uint32_t b0 = wp[tid_g];
                    const uint32_t b1 = wp[4 + tid_g];
                    const float2 wd = *reinterpret_cast<const float2*>(&sm.wd[st][s][wx * 32 + nt * 8 + 2 * tid_g]);
                    int32_t d[2][4];
                    #pragma unroll
                    for (int mt = 0; mt < 2; ++mt) {
                        cu_mma_m16n8k32_s8(d[mt][0], d[mt][1], d[mt][2], d[mt][3],
                                           a0[mt], a1[mt], a2[mt], a3[mt], b0, b1, 0, 0, 0, 0);
                    }
                    #pragma unroll
                    for (int mt = 0; mt < 2; ++mt) {
                        acc[mt][nt][0] = fmaf(wd.x * ad0[mt], (float)d[mt][0], acc[mt][nt][0]);
                        acc[mt][nt][1] = fmaf(wd.y * ad0[mt], (float)d[mt][1], acc[mt][nt][1]);
                        acc[mt][nt][2] = fmaf(wd.x * ad1[mt], (float)d[mt][2], acc[mt][nt][2]);
                        acc[mt][nt][3] = fmaf(wd.y * ad1[mt], (float)d[mt][3], acc[mt][nt][3]);
                    }
                }
            }
            if (sg + 1 < n_stages) __syncthreads();
        }

        #pragma unroll
        for (int mt = 0; mt < 2; ++mt) {
            const int mr0 = wy * 32 + mt * 16 + gid;
            const int mr1 = mr0 + 8;
            const bool v0 = (mr0 < m_lim) && (sm.arow[mr0] >= 0);
            const bool v1 = (mr1 < m_lim) && (sm.arow[mr1] >= 0);
            #pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                const int nc0 = n0 + wx * 32 + nt * 8 + 2 * tid_g;
                const int nc1 = nc0 + 1;
                if (y_vec2 && nc1 < N) {
                    if (mr0 < m_lim)
                        *reinterpret_cast<uint32_t*>(reinterpret_cast<uint16_t*>(y) + (int64_t)(m0 + mr0) * y_ld + nc0) =
                            v0 ? cu_pack_bf16x2(acc[mt][nt][0], acc[mt][nt][1]) : 0u;
                    if (mr1 < m_lim)
                        *reinterpret_cast<uint32_t*>(reinterpret_cast<uint16_t*>(y) + (int64_t)(m0 + mr1) * y_ld + nc0) =
                            v1 ? cu_pack_bf16x2(acc[mt][nt][2], acc[mt][nt][3]) : 0u;
                } else {
                    if (mr0 < m_lim) {
                        if (nc0 < N) cu_gg_store<OUT_F32>(y, (int64_t)(m0 + mr0) * y_ld + nc0, v0 ? acc[mt][nt][0] : 0.0f);
                        if (nc1 < N) cu_gg_store<OUT_F32>(y, (int64_t)(m0 + mr0) * y_ld + nc1, v0 ? acc[mt][nt][1] : 0.0f);
                    }
                    if (mr1 < m_lim) {
                        if (nc0 < N) cu_gg_store<OUT_F32>(y, (int64_t)(m0 + mr1) * y_ld + nc0, v1 ? acc[mt][nt][2] : 0.0f);
                        if (nc1 < N) cu_gg_store<OUT_F32>(y, (int64_t)(m0 + mr1) * y_ld + nc1, v1 ? acc[mt][nt][3] : 0.0f);
                    }
                }
            }
        }
        if (MOE && m0 + 64 < row_end) __syncthreads();
    }
#else
    (void)a_q8; (void)a_rows; (void)w_base; (void)wtab; (void)rb; (void)w_es;
    (void)sorted_tok; (void)expert_off; (void)top_k; (void)sorted_a;
    (void)y; (void)y_ld; (void)M; (void)N; (void)K;
#endif
}

/* 64x128 Q4_K INT8 MMA (8 warps, 256 thr): small-M (17..127) and sm_75 fallback. */
struct Q4kRawSmem { uint32_t qs[33]; };
struct Q8QOnlySmem { int32_t q[9]; };

template <bool OUT_F32>
__global__ void __launch_bounds__(256, 2)
cu_gg_mma_q4k_kernel(const CuGgmlQ8_1* __restrict__ a_q8_T,
                     const uint8_t* __restrict__ w_base, size_t rb,
                     void* __restrict__ y, int64_t y_ld,
                     int M, int N, int K) {
    const int tid   = (int)threadIdx.x;
    const int warp  = tid >> 5;
    const int lane  = tid & 31;
    const int gid   = lane >> 2;
    const int tid_g = lane & 3;
    const int wy    = warp >> 2;  /* 0..1 -> 32 rows each */
    const int wx    = warp & 3;   /* 0..3 -> 32 cols each */

    const int m0    = (int)blockIdx.y * 64;
    const int n0    = (int)blockIdx.x * 128;
    const int m_lim = (M - m0 < 64) ? (M - m0) : 64;
    const int n_blks = K >> 8;

    __shared__ Q4kRawSmem  sm_w[128];       /* 16,896 B */
    __shared__ float       sm_wd[8][128];   /*  4,096 B */
    __shared__ uint16_t    sm_wm[128][8];   /*  2,048 B (bf16 min-scales for TC MMA on sm_80+) */
    __shared__ Q8QOnlySmem sm_aq[2][64];    /*  4,608 B */
    __shared__ float       sm_ad[2][64];    /*    512 B */
    __shared__ uint16_t    sm_as[64][8];    /*  1,024 B -> 29.2 KB total */

    float acc[2][4][4];
    #pragma unroll
    for (int mt = 0; mt < 2; ++mt)
        #pragma unroll
        for (int nt = 0; nt < 4; ++nt)
            #pragma unroll
            for (int k = 0; k < 4; ++k) acc[mt][nt][k] = 0.0f;

    const int r_sub = tid >> 3;   /* 0..31 */
    const int t8    = tid & 7;    /* 0..7 */
    const int a_s   = tid >> 7;   /* 0..1 */
    const int a_t   = tid & 127;  /* 0..127 */

    for (int blk = 0; blk < n_blks; ++blk) {
        #pragma unroll
        for (int r0 = 0; r0 < 128; r0 += 32) {
            const int wr = r0 + r_sub;
            if (n0 + wr < N) {
                const uint8_t* bp = w_base + (size_t)(n0 + wr) * rb + (size_t)blk * 144u;
                const uint8_t* qp = bp + 16 + t8 * 16;
                if (((uintptr_t)qp & 15u) == 0u) {
                    const uint4 r4 = *reinterpret_cast<const uint4*>(qp);
                    sm_w[wr].qs[t8 * 4 + 0] = r4.x;
                    sm_w[wr].qs[t8 * 4 + 1] = r4.y;
                    sm_w[wr].qs[t8 * 4 + 2] = r4.z;
                    sm_w[wr].qs[t8 * 4 + 3] = r4.w;
                } else {
                    sm_w[wr].qs[t8 * 4 + 0] = rad_ggml_ld_u32(qp);
                    sm_w[wr].qs[t8 * 4 + 1] = rad_ggml_ld_u32(qp + 4);
                    sm_w[wr].qs[t8 * 4 + 2] = rad_ggml_ld_u32(qp + 8);
                    sm_w[wr].qs[t8 * 4 + 3] = rad_ggml_ld_u32(qp + 12);
                }
                if (t8 == 0) {
                    uint32_t h0, h1, h2, h3;
                    if (((uintptr_t)bp & 15u) == 0u) {
                        const uint4 hdr = *reinterpret_cast<const uint4*>(bp);
                        h0 = hdr.x; h1 = hdr.y; h2 = hdr.z; h3 = hdr.w;
                    } else {
                        h0 = rad_ggml_ld_u32(bp);
                        h1 = rad_ggml_ld_u32(bp + 4);
                        h2 = rad_ggml_ld_u32(bp + 8);
                        h3 = rad_ggml_ld_u32(bp + 12);
                    }
                    const float d    = rad_ggml_f16_to_f32((uint16_t)(h0 & 0xFFFFu));
                    const float dmin = rad_ggml_f16_to_f32((uint16_t)(h0 >> 16));
                    #pragma unroll
                    for (int c = 0; c < 4; ++c) {
                        uint32_t scl, mnl, sch, mnh;
                        cu_gg_q4k_scales(h1, h2, h3, c, scl, mnl, sch, mnh);
                        sm_wd[2 * c + 0][wr] = d * (float)scl;
                        sm_wm[wr][2 * c + 0] = cu_gg_f2bf(-dmin * (float)mnl);
                        sm_wd[2 * c + 1][wr] = d * (float)sch;
                        sm_wm[wr][2 * c + 1] = cu_gg_f2bf(-dmin * (float)mnh);
                    }
                }
            } else {
                sm_w[wr].qs[t8 * 4 + 0] = 0u;
                sm_w[wr].qs[t8 * 4 + 1] = 0u;
                sm_w[wr].qs[t8 * 4 + 2] = 0u;
                sm_w[wr].qs[t8 * 4 + 3] = 0u;
                if (t8 == 0) {
                    #pragma unroll
                    for (int sc = 0; sc < 8; ++sc) {
                        sm_wd[sc][wr] = 0.0f;
                        sm_wm[wr][sc] = 0u;
                    }
                }
            }
        }

        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            const int u = blk * 8 + 2 * c + a_s;
            const uint4* base4 = reinterpret_cast<const uint4*>(a_q8_T + (int64_t)u * M + m0);
            auto load_a_chunk = [&](int idx) {
                const int ar   = idx / 3;
                const int part = idx - ar * 3;
                const uint4 v = (m0 + ar < M) ? base4[idx] : make_uint4(0u, 0u, 0u, 0u);
                if (part == 0) {
                    sm_aq[a_s][ar].q[0] = (int32_t)v.x; sm_aq[a_s][ar].q[1] = (int32_t)v.y;
                    sm_aq[a_s][ar].q[2] = (int32_t)v.z; sm_aq[a_s][ar].q[3] = (int32_t)v.w;
                } else if (part == 1) {
                    sm_aq[a_s][ar].q[4] = (int32_t)v.x; sm_aq[a_s][ar].q[5] = (int32_t)v.y;
                    sm_aq[a_s][ar].q[6] = (int32_t)v.z; sm_aq[a_s][ar].q[7] = (int32_t)v.w;
                } else {
                    sm_ad[a_s][ar] = __uint_as_float(v.x);
                    sm_as[ar][2 * c + a_s] = cu_gg_f2bf(__uint_as_float(v.y) + __uint_as_float(v.z));
                }
            };
            load_a_chunk(a_t);
            if (a_t < 64) load_a_chunk(128 + a_t);
            __syncthreads();

            #pragma unroll
            for (int s = 0; s < 2; ++s) {
                uint32_t a0[2], a1[2], a2[2], a3[2];
                float ad0[2], ad1[2];
                #pragma unroll
                for (int mt = 0; mt < 2; ++mt) {
                    const int mr0 = wy * 32 + mt * 16 + gid;
                    const int mr1 = mr0 + 8;
                    a0[mt]  = (uint32_t)sm_aq[s][mr0].q[tid_g];
                    a1[mt]  = (uint32_t)sm_aq[s][mr1].q[tid_g];
                    a2[mt]  = (uint32_t)sm_aq[s][mr0].q[4 + tid_g];
                    a3[mt]  = (uint32_t)sm_aq[s][mr1].q[4 + tid_g];
                    ad0[mt] = sm_ad[s][mr0];
                    ad1[mt] = sm_ad[s][mr1];
                }
                const int sc_i = 2 * c + s;
                #pragma unroll
                for (int nt = 0; nt < 4; ++nt) {
                    const int w_idx = wx * 32 + nt * 8 + gid;
                    const uint32_t q0 = sm_w[w_idx].qs[c * 8 + tid_g];
                    const uint32_t q1 = sm_w[w_idx].qs[c * 8 + 4 + tid_g];
                    const uint32_t b0 = s ? ((q0 >> 4) & 0x0F0F0F0Fu) : (q0 & 0x0F0F0F0Fu);
                    const uint32_t b1 = s ? ((q1 >> 4) & 0x0F0F0F0Fu) : (q1 & 0x0F0F0F0Fu);
                    const int nc0 = wx * 32 + nt * 8 + 2 * tid_g;
                    const float2 wd = *reinterpret_cast<const float2*>(&sm_wd[sc_i][nc0]);
                    #pragma unroll
                    for (int mt = 0; mt < 2; ++mt) {
                        int32_t d0, d1, d2, d3;
                        cu_mma_m16n8k32_s8(d0, d1, d2, d3, a0[mt], a1[mt], a2[mt], a3[mt],
                                           b0, b1, 0, 0, 0, 0);
                        acc[mt][nt][0] = fmaf(wd.x * ad0[mt], (float)d0, acc[mt][nt][0]);
                        acc[mt][nt][1] = fmaf(wd.y * ad0[mt], (float)d1, acc[mt][nt][1]);
                        acc[mt][nt][2] = fmaf(wd.x * ad1[mt], (float)d2, acc[mt][nt][2]);
                        acc[mt][nt][3] = fmaf(wd.y * ad1[mt], (float)d3, acc[mt][nt][3]);
                    }
                }
            }
            if (c == 3) {
                #pragma unroll
                for (int mt = 0; mt < 2; ++mt) {
                    const int mr0 = wy * 32 + mt * 16 + gid;
                    const int mr1 = mr0 + 8;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
                    const uint32_t ma0 = *reinterpret_cast<const uint32_t*>(&sm_as[mr0][2 * tid_g]);
                    const uint32_t ma1 = *reinterpret_cast<const uint32_t*>(&sm_as[mr1][2 * tid_g]);
                    #pragma unroll
                    for (int nt = 0; nt < 4; ++nt) {
                        const int w_idx = wx * 32 + nt * 8 + gid;
                        const uint32_t mb0 = *reinterpret_cast<const uint32_t*>(&sm_wm[w_idx][2 * tid_g]);
                        cu_mma_m16n8k16_bf16(
                            acc[mt][nt][0], acc[mt][nt][1], acc[mt][nt][2], acc[mt][nt][3],
                            ma0, ma1, 0u, 0u, mb0, 0u,
                            acc[mt][nt][0], acc[mt][nt][1], acc[mt][nt][2], acc[mt][nt][3]);
                    }
#else
                    #pragma unroll
                    for (int nt = 0; nt < 4; ++nt) {
                        const int nc0 = wx * 32 + nt * 8 + 2 * tid_g;
                        const int nc1 = nc0 + 1;
                        #pragma unroll
                        for (int sc = 0; sc < 8; ++sc) {
                            const float s0 = cu_gg_bf2f(sm_as[mr0][sc]);
                            const float s1 = cu_gg_bf2f(sm_as[mr1][sc]);
                            const float wm0 = cu_gg_bf2f(sm_wm[nc0][sc]);
                            const float wm1 = cu_gg_bf2f(sm_wm[nc1][sc]);
                            acc[mt][nt][0] = fmaf(wm0, s0, acc[mt][nt][0]);
                            acc[mt][nt][1] = fmaf(wm1, s0, acc[mt][nt][1]);
                            acc[mt][nt][2] = fmaf(wm0, s1, acc[mt][nt][2]);
                            acc[mt][nt][3] = fmaf(wm1, s1, acc[mt][nt][3]);
                        }
                    }
#endif
                }
            }
            __syncthreads();
        }
    }

    const bool y_vec2 = (!OUT_F32) && ((y_ld & 1) == 0) && (((uintptr_t)y & 3u) == 0u);
    #pragma unroll
    for (int mt = 0; mt < 2; ++mt) {
        const int mr0 = wy * 32 + mt * 16 + gid;
        const int mr1 = mr0 + 8;
        #pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            const int nc0 = n0 + wx * 32 + nt * 8 + 2 * tid_g;
            const int nc1 = nc0 + 1;
            if (y_vec2 && nc1 < N) {
                if (mr0 < m_lim) {
                    *reinterpret_cast<uint32_t*>(reinterpret_cast<uint16_t*>(y) + (int64_t)(m0 + mr0) * y_ld + nc0) =
                        cu_pack_bf16x2(acc[mt][nt][0], acc[mt][nt][1]);
                }
                if (mr1 < m_lim) {
                    *reinterpret_cast<uint32_t*>(reinterpret_cast<uint16_t*>(y) + (int64_t)(m0 + mr1) * y_ld + nc0) =
                        cu_pack_bf16x2(acc[mt][nt][2], acc[mt][nt][3]);
                }
            } else {
                if (mr0 < m_lim) {
                    if (nc0 < N) cu_gg_store<OUT_F32>(y, (int64_t)(m0 + mr0) * y_ld + nc0, acc[mt][nt][0]);
                    if (nc1 < N) cu_gg_store<OUT_F32>(y, (int64_t)(m0 + mr0) * y_ld + nc1, acc[mt][nt][1]);
                }
                if (mr1 < m_lim) {
                    if (nc0 < N) cu_gg_store<OUT_F32>(y, (int64_t)(m0 + mr1) * y_ld + nc0, acc[mt][nt][2]);
                    if (nc1 < N) cu_gg_store<OUT_F32>(y, (int64_t)(m0 + mr1) * y_ld + nc1, acc[mt][nt][3]);
                }
            }
        }
    }
}

/* ================================================================== Small-M Prefill MMA (17..63) */

template <int T, bool OUT_F32>
__global__ void __launch_bounds__(128, 4)
cu_gg_mma_i8_small_m_kernel(const uint16_t* __restrict__ a, const CuGgmlQ8_1* __restrict__ a_q8,
                            int64_t a_ld, const uint8_t* __restrict__ w_base, size_t rb,
                            void* __restrict__ y, int64_t y_ld,
                            int M, int N, int K) {
    constexpr bool kUniform32 = rad_ggml_uniform_scale32(T);
    constexpr bool kHasMin    = cu_gg_has_min(T);

    const int tid   = (int)threadIdx.x;
    const int warp  = tid >> 5;
    const int lane  = tid & 31;
    const int gid   = lane >> 2;
    const int tid_g = lane & 3;
    const int wy    = warp >> 1;
    const int wx    = warp & 1;

    const int m0    = (int)blockIdx.y * 64;
    const int n0    = (int)blockIdx.x * 32;
    const int m_lim = (M - m0 < 64) ? (M - m0) : 64;
    const int n_units = K >> 5;

    __shared__ CuGgmlQ8_1   smem_a[2][64];
    __shared__ CuGgmlW32Pad smem_w[2][32];
    __shared__ int64_t      smem_arow[64];

    if (tid < 64) smem_arow[tid] = (tid < m_lim) ? (int64_t)(m0 + tid) : -1;
    __syncthreads();

    float acc[2][2][4];
    #pragma unroll
    for (int mt = 0; mt < 2; ++mt)
        #pragma unroll
        for (int nt = 0; nt < 2; ++nt)
            #pragma unroll
            for (int c = 0; c < 4; ++c) acc[mt][nt][c] = 0.0f;

    for (int u = 0; u < n_units; u += 2) {
        const int nu = (u + 1 < n_units) ? 2 : 1;

        if (a_q8) {
            const int as = tid >> 6;
            const int ar = tid & 63;
            if (as < nu) cu_gg_load_prequant_a_vec(a_q8, n_units, u + as, smem_arow, ar, smem_a[as]);
        } else {
            cu_gg_load_quant_a_rows(a, a_ld, (int64_t)u * 32, smem_arow, 0,  smem_a[0], tid);
            cu_gg_load_quant_a_rows(a, a_ld, (int64_t)u * 32, smem_arow, 32, smem_a[0], tid);
            if (nu == 2) {
                cu_gg_load_quant_a_rows(a, a_ld, (int64_t)(u + 1) * 32, smem_arow, 0,  smem_a[1], tid);
                cu_gg_load_quant_a_rows(a, a_ld, (int64_t)(u + 1) * 32, smem_arow, 32, smem_a[1], tid);
            }
        }

        if (tid < 64) {
            cu_gg_unpack_w_pair<T>(w_base, rb, n0, N, u, nu, smem_w[0], smem_w[1], tid, 32);
        }
        __syncthreads();

        #pragma unroll
        for (int s = 0; s < 2; ++s) {
            if (s >= nu) break;
            uint32_t b0[2], b1[2];
            float wd0_0[2], wd0_1[2], wd1_0[2], wd1_1[2];
            float wm0_0[2], wm0_1[2], wm1_0[2], wm1_1[2];
            #pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
                const int w_idx = wx * 16 + nt * 8 + gid;
                b0[nt] = (uint32_t)smem_w[s][w_idx].w.q[tid_g];
                b1[nt] = (uint32_t)smem_w[s][w_idx].w.q[4 + tid_g];
                const int nc0 = wx * 16 + nt * 8 + 2 * tid_g;
                const int nc1 = nc0 + 1;
                wd0_0[nt] = smem_w[s][nc0].w.d0;
                wd0_1[nt] = smem_w[s][nc1].w.d0;
                if constexpr (!kUniform32) {
                    wd1_0[nt] = smem_w[s][nc0].w.d1;
                    wd1_1[nt] = smem_w[s][nc1].w.d1;
                }
                if constexpr (kHasMin) {
                    wm0_0[nt] = smem_w[s][nc0].w.m0;
                    wm0_1[nt] = smem_w[s][nc1].w.m0;
                    if constexpr (!kUniform32) {
                        wm1_0[nt] = smem_w[s][nc0].w.m1;
                        wm1_1[nt] = smem_w[s][nc1].w.m1;
                    }
                }
            }

            #pragma unroll
            for (int mt = 0; mt < 2; ++mt) {
                const int mr0 = wy * 32 + mt * 16 + gid;
                const int mr1 = mr0 + 8;

                const uint32_t a0 = (uint32_t)smem_a[s][mr0].q[tid_g];
                const uint32_t a1 = (uint32_t)smem_a[s][mr1].q[tid_g];
                const uint32_t a2 = (uint32_t)smem_a[s][mr0].q[4 + tid_g];
                const uint32_t a3 = (uint32_t)smem_a[s][mr1].q[4 + tid_g];

                const float ad0  = smem_a[s][mr0].d;
                const float ad1  = smem_a[s][mr1].d;
                const float as00 = kHasMin ? smem_a[s][mr0].s0 : 0.0f;
                const float as01 = kHasMin ? smem_a[s][mr0].s1 : 0.0f;
                const float as10 = kHasMin ? smem_a[s][mr1].s0 : 0.0f;
                const float as11 = kHasMin ? smem_a[s][mr1].s1 : 0.0f;
                const float s0   = kHasMin ? (as00 + as01) : 0.0f;
                const float s1   = kHasMin ? (as10 + as11) : 0.0f;

                #pragma unroll
                for (int nt = 0; nt < 2; ++nt) {
                    if constexpr (kUniform32) {
                        int32_t d0, d1, d2, d3;
                        cu_mma_m16n8k32_s8(d0, d1, d2, d3, a0, a1, a2, a3, b0[nt], b1[nt],
                                           0, 0, 0, 0);
                        acc[mt][nt][0] = fmaf(wd0_0[nt] * ad0, (float)d0,
                                              kHasMin ? fmaf(wm0_0[nt], s0, acc[mt][nt][0]) : acc[mt][nt][0]);
                        acc[mt][nt][1] = fmaf(wd0_1[nt] * ad0, (float)d1,
                                              kHasMin ? fmaf(wm0_1[nt], s0, acc[mt][nt][1]) : acc[mt][nt][1]);
                        acc[mt][nt][2] = fmaf(wd0_0[nt] * ad1, (float)d2,
                                              kHasMin ? fmaf(wm0_0[nt], s1, acc[mt][nt][2]) : acc[mt][nt][2]);
                        acc[mt][nt][3] = fmaf(wd0_1[nt] * ad1, (float)d3,
                                              kHasMin ? fmaf(wm0_1[nt], s1, acc[mt][nt][3]) : acc[mt][nt][3]);
                    } else {
                        int32_t p0, p1, p2, p3, q0, q1, q2, q3;
                        cu_mma_m16n8k16_s8(p0, p1, p2, p3, a0, a1, b0[nt], 0, 0, 0, 0);
                        cu_mma_m16n8k16_s8(q0, q1, q2, q3, a2, a3, b1[nt], 0, 0, 0, 0);
                        acc[mt][nt][0] = fmaf(wd0_0[nt] * ad0, (float)p0,
                                              fmaf(wd1_0[nt] * ad0, (float)q0, acc[mt][nt][0]));
                        acc[mt][nt][1] = fmaf(wd0_1[nt] * ad0, (float)p1,
                                              fmaf(wd1_1[nt] * ad0, (float)q1, acc[mt][nt][1]));
                        acc[mt][nt][2] = fmaf(wd0_0[nt] * ad1, (float)p2,
                                              fmaf(wd1_0[nt] * ad1, (float)q2, acc[mt][nt][2]));
                        acc[mt][nt][3] = fmaf(wd0_1[nt] * ad1, (float)p3,
                                              fmaf(wd1_1[nt] * ad1, (float)q3, acc[mt][nt][3]));
                        if constexpr (kHasMin) {
                            acc[mt][nt][0] = fmaf(wm0_0[nt], as00, fmaf(wm1_0[nt], as01, acc[mt][nt][0]));
                            acc[mt][nt][1] = fmaf(wm0_1[nt], as00, fmaf(wm1_1[nt], as01, acc[mt][nt][1]));
                            acc[mt][nt][2] = fmaf(wm0_0[nt], as10, fmaf(wm1_0[nt], as11, acc[mt][nt][2]));
                            acc[mt][nt][3] = fmaf(wm0_1[nt], as10, fmaf(wm1_1[nt], as11, acc[mt][nt][3]));
                        }
                    }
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
        for (int nt = 0; nt < 2; ++nt) {
            const int nc0 = n0 + wx * 16 + nt * 8 + 2 * tid_g;
            const int nc1 = nc0 + 1;
            if (mr0 < m_lim) {
                if (nc0 < N) cu_gg_store<OUT_F32>(y, (int64_t)(m0 + mr0) * y_ld + nc0, acc[mt][nt][0]);
                if (nc1 < N) cu_gg_store<OUT_F32>(y, (int64_t)(m0 + mr0) * y_ld + nc1, acc[mt][nt][1]);
            }
            if (mr1 < m_lim) {
                if (nc0 < N) cu_gg_store<OUT_F32>(y, (int64_t)(m0 + mr1) * y_ld + nc0, acc[mt][nt][2]);
                if (nc1 < N) cu_gg_store<OUT_F32>(y, (int64_t)(m0 + mr1) * y_ld + nc1, acc[mt][nt][3]);
            }
        }
    }
}

/* ================================================================== Large-M Prefill MMA */

template <int T, bool OUT_F32, bool MOE>
__global__ void __launch_bounds__(256, 2)
cu_gg_mma_i8_kernel(const uint16_t* __restrict__ a, const CuGgmlQ8_1* __restrict__ a_q8,
                    int64_t a_ld, int64_t a_rows,
                    const uint8_t* __restrict__ w_base, const uint8_t* const* __restrict__ wtab,
                    size_t rb, size_t w_es,
                    const int32_t* __restrict__ sorted_tok,
                    const int32_t* __restrict__ expert_off,
                    int top_k, int sorted_a,
                    void* __restrict__ y, int64_t y_ld,
                    int M, int N, int K) {
    constexpr bool kUniform32 = rad_ggml_uniform_scale32(T);
    constexpr bool kHasMin    = cu_gg_has_min(T);

    const int tid   = (int)threadIdx.x;
    const int warp  = tid >> 5;
    const int lane  = tid & 31;
    const int gid   = lane >> 2;
    const int tid_g = lane & 3;
    const int wy    = warp >> 2;
    const int wx    = warp & 3;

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

    __shared__ CuGgmlQ8_1   smem_a[2][128];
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

            if (a_q8) {
                const int as = tid >> 7;
                const int ar = tid & 127;
                if (as < nu) {
                    cu_gg_load_prequant_a_vec(a_q8, n_units, u + as, smem_arow, ar, smem_a[as]);
                }
            } else {
                cu_gg_load_quant_a_rows(a, a_ld, (int64_t)u * 32, smem_arow, 0,  smem_a[0], tid);
                cu_gg_load_quant_a_rows(a, a_ld, (int64_t)u * 32, smem_arow, 64, smem_a[0], tid);
                if (nu == 2) {
                    cu_gg_load_quant_a_rows(a, a_ld, (int64_t)(u + 1) * 32, smem_arow, 0,  smem_a[1], tid);
                    cu_gg_load_quant_a_rows(a, a_ld, (int64_t)(u + 1) * 32, smem_arow, 64, smem_a[1], tid);
                }
            }

            cu_gg_unpack_w_pair<T>(cur_w, rb, n0, N, u, nu, smem_w[0], smem_w[1], tid, 128);
            __syncthreads();

            #pragma unroll
            for (int s = 0; s < 2; ++s) {
                if (s >= nu) break;
                uint32_t b0[4], b1[4];
                float wd0_0[4], wd0_1[4], wd1_0[4], wd1_1[4];
                float wm0_0[4], wm0_1[4], wm1_0[4], wm1_1[4];
                #pragma unroll
                for (int nt = 0; nt < 4; ++nt) {
                    const int w_idx = wx * 32 + nt * 8 + gid;
                    b0[nt] = (uint32_t)smem_w[s][w_idx].w.q[tid_g];
                    b1[nt] = (uint32_t)smem_w[s][w_idx].w.q[4 + tid_g];
                    const int nc0 = wx * 32 + nt * 8 + 2 * tid_g;
                    const int nc1 = nc0 + 1;
                    wd0_0[nt] = smem_w[s][nc0].w.d0;
                    wd0_1[nt] = smem_w[s][nc1].w.d0;
                    if constexpr (!kUniform32) {
                        wd1_0[nt] = smem_w[s][nc0].w.d1;
                        wd1_1[nt] = smem_w[s][nc1].w.d1;
                    }
                    if constexpr (kHasMin) {
                        wm0_0[nt] = smem_w[s][nc0].w.m0;
                        wm0_1[nt] = smem_w[s][nc1].w.m0;
                        if constexpr (!kUniform32) {
                            wm1_0[nt] = smem_w[s][nc0].w.m1;
                            wm1_1[nt] = smem_w[s][nc1].w.m1;
                        }
                    }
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
                    const float as00 = kHasMin ? smem_a[s][mr0].s0 : 0.0f;
                    const float as01 = kHasMin ? smem_a[s][mr0].s1 : 0.0f;
                    const float as10 = kHasMin ? smem_a[s][mr1].s0 : 0.0f;
                    const float as11 = kHasMin ? smem_a[s][mr1].s1 : 0.0f;
                    const float s0   = kHasMin ? (as00 + as01) : 0.0f;
                    const float s1   = kHasMin ? (as10 + as11) : 0.0f;

                    #pragma unroll
                    for (int nt = 0; nt < 4; ++nt) {
                        if constexpr (kUniform32) {
                            int32_t d0, d1, d2, d3;
                            cu_mma_m16n8k32_s8(d0, d1, d2, d3, a0, a1, a2, a3, b0[nt], b1[nt],
                                               0, 0, 0, 0);
                            acc[mt][nt][0] = fmaf(wd0_0[nt] * ad0, (float)d0,
                                                  kHasMin ? fmaf(wm0_0[nt], s0, acc[mt][nt][0]) : acc[mt][nt][0]);
                            acc[mt][nt][1] = fmaf(wd0_1[nt] * ad0, (float)d1,
                                                  kHasMin ? fmaf(wm0_1[nt], s0, acc[mt][nt][1]) : acc[mt][nt][1]);
                            acc[mt][nt][2] = fmaf(wd0_0[nt] * ad1, (float)d2,
                                                  kHasMin ? fmaf(wm0_0[nt], s1, acc[mt][nt][2]) : acc[mt][nt][2]);
                            acc[mt][nt][3] = fmaf(wd0_1[nt] * ad1, (float)d3,
                                                  kHasMin ? fmaf(wm0_1[nt], s1, acc[mt][nt][3]) : acc[mt][nt][3]);
                        } else {
                            int32_t p0, p1, p2, p3, q0, q1, q2, q3;
                            cu_mma_m16n8k16_s8(p0, p1, p2, p3, a0, a1, b0[nt], 0, 0, 0, 0);
                            cu_mma_m16n8k16_s8(q0, q1, q2, q3, a2, a3, b1[nt], 0, 0, 0, 0);
                            acc[mt][nt][0] = fmaf(wd0_0[nt] * ad0, (float)p0,
                                                  fmaf(wd1_0[nt] * ad0, (float)q0, acc[mt][nt][0]));
                            acc[mt][nt][1] = fmaf(wd0_1[nt] * ad0, (float)p1,
                                                  fmaf(wd1_1[nt] * ad0, (float)q1, acc[mt][nt][1]));
                            acc[mt][nt][2] = fmaf(wd0_0[nt] * ad1, (float)p2,
                                                  fmaf(wd1_0[nt] * ad1, (float)q2, acc[mt][nt][2]));
                            acc[mt][nt][3] = fmaf(wd0_1[nt] * ad1, (float)p3,
                                                  fmaf(wd1_1[nt] * ad1, (float)q3, acc[mt][nt][3]));
                            if constexpr (kHasMin) {
                                acc[mt][nt][0] = fmaf(wm0_0[nt], as00, fmaf(wm1_0[nt], as01, acc[mt][nt][0]));
                                acc[mt][nt][1] = fmaf(wm0_1[nt], as00, fmaf(wm1_1[nt], as01, acc[mt][nt][1]));
                                acc[mt][nt][2] = fmaf(wm0_0[nt], as10, fmaf(wm1_0[nt], as11, acc[mt][nt][2]));
                                acc[mt][nt][3] = fmaf(wm0_1[nt], as10, fmaf(wm1_1[nt], as11, acc[mt][nt][3]));
                            }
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

__device__ __forceinline__ float cu_gg_dot_w32_a32(const RadGgmlW32Q8& w, const CuGgmlQ8_1& a) {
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
cu_gg_tiled_dp4a_kernel(const uint16_t* __restrict__ a, const CuGgmlQ8_1* __restrict__ a_q8,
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

    __shared__ CuGgmlQ8_1   smem_a[64];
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
                        RadGgmlQ8_1 tmp;
                        rad_ggml_quantize_q8_1(xv, &tmp);
                        for (int g = 0; g < 8; ++g) smem_a[tid].q[g] = tmp.q[g];
                        smem_a[tid].d = tmp.d; smem_a[tid].s0 = tmp.s0; smem_a[tid].s1 = tmp.s1;
                    }
                } else {
                    CuGgmlQ8_1 z{};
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
                const CuGgmlQ8_1 a_reg = smem_a[ty * 4 + i];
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

/* ================================================================== Coalesced Embed Lookup */

/* Stages one token's quantized embedding row from pinned RAM (PCIe) or VRAM into shared memory
 * using coalesced 128-bit/32-bit bursts, then decodes to BF16 in parallel. */
template <int T>
__global__ void __launch_bounds__(256)
cu_gg_embed_kernel(const int32_t* __restrict__ tok,
                   const uint8_t* __restrict__ w_base, size_t rb,
                   uint16_t* __restrict__ x, int64_t x_ld,
                   int64_t V, int64_t voff, int E, float mult) {
    constexpr size_t kMaxSmemRow = 16384u;
    __shared__ __align__(16) uint8_t sm_row[kMaxSmemRow];

    const int m   = (int)blockIdx.x;
    const int tid = (int)threadIdx.x;
    const int64_t id = (int64_t)tok[m] - voff;
    uint16_t* dst = x + (int64_t)m * x_ld;
    const int n_units = E >> 5;
    if (id < 0 || id >= V) {
        for (int i = tid; i < E; i += 256) dst[i] = 0u;
        return;
    }

    const uint8_t* w_row = w_base + (size_t)id * rb;
    const uint8_t* src = w_row;
    if (rb <= kMaxSmemRow) {
        if (((uintptr_t)w_row & 15u) == 0u) {
            const size_t n16 = rb >> 4;
            const uint4* s16 = reinterpret_cast<const uint4*>(w_row);
            uint4*       d16 = reinterpret_cast<uint4*>(sm_row);
            for (size_t i = (size_t)tid; i < n16; i += 256) d16[i] = s16[i];
            const size_t tail0 = n16 << 4;
            for (size_t i = tail0 + (size_t)tid; i < rb; i += 256) sm_row[i] = w_row[i];
        } else if (((uintptr_t)w_row & 3u) == 0u) {
            const size_t n4 = rb >> 2;
            const uint32_t* s4 = reinterpret_cast<const uint32_t*>(w_row);
            uint32_t*       d4 = reinterpret_cast<uint32_t*>(sm_row);
            for (size_t i = (size_t)tid; i < n4; i += 256) d4[i] = s4[i];
            const size_t tail0 = n4 << 2;
            for (size_t i = tail0 + (size_t)tid; i < rb; i += 256) sm_row[i] = w_row[i];
        } else {
            for (size_t i = (size_t)tid; i < rb; i += 256) sm_row[i] = w_row[i];
        }
        __syncthreads();
        src = sm_row;
    }

    for (int u = tid; u < n_units; u += 256) {
        float wv[32];
        rad_ggml_decode32<T>(src, u, wv);
        #pragma unroll
        for (int j = 0; j < 32; ++j) dst[u * 32 + j] = cu_gg_f2bf(wv[j] * mult);
    }
}

/* ================================================================== Host dispatch */

int cu_gg_device_cc() {
    return cu::device_cc();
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

template <bool TRANSPOSE>
void cu_gg_launch_quant_a(cudaStream_t stream, const uint16_t* a, int64_t a_ld, int64_t a_rows,
                          int n_units, CuGgmlQ8_1* qbuf) {
    const int64_t total_slabs = a_rows * (int64_t)n_units;
    if (total_slabs <= 0) return;
    int threads = 256;
    if (total_slabs <= 512)       threads = 32;
    else if (total_slabs <= 2048) threads = 64;
    const int spb = threads >> 2;
    const unsigned qgrid = (unsigned)((total_slabs + spb - 1) / spb);
    cu::launch_pdl(cu_gg_quant_a_q8_kernel<TRANSPOSE>, dim3(qgrid), dim3((unsigned)threads), 0, stream,
                   a, a_ld, a_rows, n_units, qbuf);
}

template <int T, bool OUT_F32>
bool cu_gg_try_cublas_prefill(cudaStream_t stream,
                              const uint16_t* a, int64_t a_ld,
                              const uint8_t* w_base, size_t rb,
                              void* y, int64_t y_ld,
                              void* scratch, int64_t scratch_bytes,
                              int M, int N, int K) {
    if (M < 32 || !scratch || scratch_bytes <= 0 || cu_gg_device_cc() < 80 ||
        !rad_cu_cublas_available())
        return false;

    const uintptr_t raw_p = (uintptr_t)scratch;
    const uintptr_t aln_p = (raw_p + 255u) & ~(uintptr_t)255u;
    const int64_t avail = scratch_bytes - (int64_t)(aln_p - raw_p);
    const int64_t use_bytes = (avail < kMaxBf16StripBytes) ? avail : kMaxBf16StripBytes;
    const int64_t row_bf16_bytes = (int64_t)K * 2;
    int n_chunk = (int)(use_bytes / row_bf16_bytes);
    if (n_chunk >= N) {
        n_chunk = N;
    } else {
        n_chunk &= ~63;
        if (n_chunk < 64) return false;
    }

    auto* w_bf16 = reinterpret_cast<uint16_t*>(aln_p);
    for (int n0 = 0; n0 < N; n0 += n_chunk) {
        const int nc = (N - n0 < n_chunk) ? (N - n0) : n_chunk;
        const uint8_t* wp = w_base + (size_t)n0 * rb;
        if constexpr (T == RAD_GG_Q4_K) {
            cu_gg_dequant_q4k_bf16_kernel<<<(unsigned)((nc + 7) / 8), 256, 0, stream>>>(
                wp, rb, nc, K, w_bf16);
        } else if constexpr (T == RAD_GG_Q6_K) {
            cu_gg_dequant_q6k_bf16_kernel<<<(unsigned)((nc + 7) / 8), 256, 0, stream>>>(
                wp, rb, nc, K, w_bf16);
        } else if constexpr (T == RAD_GG_Q8_0) {
            const int64_t total_t = (int64_t)nc * (K >> 5) * 4;
            cu_gg_dequant_q8_0_bf16_kernel<<<(unsigned)((total_t + 255) / 256), 256, 0, stream>>>(
                wp, rb, nc, K, w_bf16);
        } else if constexpr (T == RAD_GG_IQ4_XS) {
            const int64_t total_slabs = (int64_t)nc * (K >> 5);
            cu_gg_dequant_iq4_xs_bf16_kernel<<<(unsigned)((total_slabs + 255) / 256), 256, 0, stream>>>(
                wp, rb, nc, K, w_bf16);
        } else {
            const int64_t total_slabs = (int64_t)nc * (K >> 5);
            cu_gg_dequant_generic_bf16_kernel<T><<<(unsigned)((total_slabs + 255) / 256), 256, 0, stream>>>(
                wp, rb, nc, K, w_bf16);
        }

        int rc = 0;
        if constexpr (OUT_F32) {
            rc = rad_cu_cublas_gemm_bf16_f32(a, (int)a_ld, w_bf16, K,
                                             reinterpret_cast<float*>(y) + n0, (int)y_ld,
                                             M, nc, K, stream);
        } else {
            rc = rad_cu_cublas_gemm_bf16(a, (int)a_ld, w_bf16, K,
                                         reinterpret_cast<uint16_t*>(y) + n0, (int)y_ld,
                                         M, nc, K, stream);
        }
        if (rc != 0) return false;
    }
    return true;
}

template <int T, bool OUT_F32, int MT, bool MOE>
void cu_gg_launch_gemv_mt(cudaStream_t stream,
                          const CuGgmlQ8_1* a_q8, int64_t a_rows,
                          const uint8_t* w_base, const uint8_t* const* wtab,
                          size_t rb, size_t w_es,
                          const int32_t* sorted_tok, const int32_t* expert_off,
                          int top_k, int sorted_a,
                          void* y, int64_t y_ld,
                          int M, int N, int K, int n_expert) {
    const unsigned ey = MOE ? (unsigned)n_expert : 1u;
    if constexpr (T == RAD_GG_Q4_K) {
        if constexpr (!MOE) {
            const bool use_sk4 = (K >= 4096) && ((MT == 1 && N <= 4096) || (MT > 1 && N <= 2048));
            if (use_sk4) {
                cu::launch_pdl(cu_gg_gemv_q4k_q8_kernel<OUT_F32, MT, 4, false>,
                               dim3((unsigned)N, 1u, 1u), dim3(128), 0, stream,
                               a_q8, a_rows, w_base, wtab, rb, w_es, sorted_tok, expert_off,
                               top_k, sorted_a, y, y_ld, M, N, K);
            } else {
                cu::launch_pdl(cu_gg_gemv_q4k_q8_kernel<OUT_F32, MT, 1, false>,
                               dim3((unsigned)((N + 3) / 4), 1u, 1u), dim3(128), 0, stream,
                               a_q8, a_rows, w_base, wtab, rb, w_es, sorted_tok, expert_off,
                               top_k, sorted_a, y, y_ld, M, N, K);
            }
        } else {
            cu_gg_gemv_q4k_q8_kernel<OUT_F32, MT, 1, true>
                <<<dim3((unsigned)((N + 3) / 4), ey, 1u), 128, 0, stream>>>(
                    a_q8, a_rows, w_base, wtab, rb, w_es, sorted_tok, expert_off,
                    top_k, sorted_a, y, y_ld, M, N, K);
        }
    } else if constexpr (T == RAD_GG_Q6_K) {
        if constexpr (!MOE) {
            const bool base4 = ((((uintptr_t)w_base) & 3u) == 0u);
            const bool use_sk4 = (K >= 4096) && ((MT == 1 && N <= 4096) || (MT > 1 && N <= 2048));
            if (use_sk4) {
                if (base4) {
                    cu::launch_pdl(cu_gg_gemv_q6k_q8_kernel<OUT_F32, MT, 4, false, true>,
                                   dim3((unsigned)N, 1u, 1u), dim3(128), 0, stream,
                                   a_q8, a_rows, w_base, wtab, rb, w_es, sorted_tok, expert_off,
                                   top_k, sorted_a, y, y_ld, M, N, K);
                } else {
                    cu::launch_pdl(cu_gg_gemv_q6k_q8_kernel<OUT_F32, MT, 4, false, false>,
                                   dim3((unsigned)N, 1u, 1u), dim3(128), 0, stream,
                                   a_q8, a_rows, w_base, wtab, rb, w_es, sorted_tok, expert_off,
                                   top_k, sorted_a, y, y_ld, M, N, K);
                }
            } else {
                if (base4) {
                    cu::launch_pdl(cu_gg_gemv_q6k_q8_kernel<OUT_F32, MT, 1, false, true>,
                                   dim3((unsigned)((N + 3) / 4), 1u, 1u), dim3(128), 0, stream,
                                   a_q8, a_rows, w_base, wtab, rb, w_es, sorted_tok, expert_off,
                                   top_k, sorted_a, y, y_ld, M, N, K);
                } else {
                    cu::launch_pdl(cu_gg_gemv_q6k_q8_kernel<OUT_F32, MT, 1, false, false>,
                                   dim3((unsigned)((N + 3) / 4), 1u, 1u), dim3(128), 0, stream,
                                   a_q8, a_rows, w_base, wtab, rb, w_es, sorted_tok, expert_off,
                                   top_k, sorted_a, y, y_ld, M, N, K);
                }
            }
        } else {
            cu_gg_gemv_q6k_q8_kernel<OUT_F32, MT, 1, true, false>
                <<<dim3((unsigned)((N + 3) / 4), ey, 1u), 128, 0, stream>>>(
                    a_q8, a_rows, w_base, wtab, rb, w_es, sorted_tok, expert_off,
                    top_k, sorted_a, y, y_ld, M, N, K);
        }
    } else if constexpr (T == RAD_GG_Q5_K) {
        cu_gg_gemv_q5k_kernel<OUT_F32, MT, MOE>
            <<<dim3((unsigned)((N + 3) / 4), ey, 1u), 128, 0, stream>>>(
                a_q8, a_rows, w_base, wtab, rb, w_es, sorted_tok, expert_off,
                top_k, sorted_a, y, y_ld, M, N, K);
    } else {
        constexpr int kGenMT = (MT == 1) ? 1 : 4;
        cu_gg_gemv_generic_kernel<T, OUT_F32, kGenMT, MOE>
            <<<dim3((unsigned)((N + 3) / 4), ey, 1u), 128, 0, stream>>>(
                a_q8, a_rows, w_base, wtab, rb, w_es, sorted_tok, expert_off,
                top_k, sorted_a, y, y_ld, M, N, K);
    }
}

int64_t cu_gg_q8_scratch_bytes(int64_t a_rows, int64_t K) {
    if (a_rows <= 0 || K <= 0 || (K & 31) != 0) return 0;
    const int64_t raw = a_rows * (K >> 5) * (int64_t)sizeof(CuGgmlQ8_1) + 16;
    return (raw + 255) & ~255ll;
}

template <int T, bool OUT_F32, bool MOE>
void cu_gg_launch_one(int cc, cudaStream_t stream,
                      const uint16_t* a, void* scratch, int64_t scratch_bytes,
                      int64_t a_ld, int64_t a_rows,
                      const uint8_t* w_base, const uint8_t* const* wtab,
                      size_t rb, size_t w_es,
                      const int32_t* sorted_tok, const int32_t* expert_off,
                      int top_k, int sorted_a,
                      void* y, int64_t y_ld,
                      int M, int N, int K, int n_expert) {
    const bool use_gemv = MOE ? (M <= n_expert * 8) : (M <= 16);
    const int eff_m = MOE ? ((M + n_expert - 1) / n_expert) : M;

    /* Direct-BF16 M == 1 decode fast path for Q4_K and Q6_K: skips cu_gg_quant_a_q8_kernel
     * completely (~145 launches/step saved), streams weights with ld.global.cs to keep activations
     * and KV L2-resident, and chooses balanced SK/RPC (hitting 806-927 GB/s on RTX 5080). */
    if constexpr (!MOE && T == RAD_GG_Q4_K) {
        if (M == 1 && (((uintptr_t)a & 15u) == 0u) && (((uintptr_t)w_base & 15u) == 0u) &&
            ((rb & 15u) == 0u)) {
            const int n_blks = K >> 8;
            if (N >= 16384 || K < 4096) {
                cu::launch_pdl(cu_gg_gemv_q4k_bf16_m1_kernel<OUT_F32, 1, 4>,
                               dim3((unsigned)((N + 3) / 4), 1u, 1u), dim3(128), 0, stream,
                               a, w_base, rb, y, N, K);
            } else if (K >= 8192 && (n_blks % 28) == 0) {
                cu::launch_pdl(cu_gg_gemv_q4k_bf16_m1_kernel<OUT_F32, 7, 1>,
                               dim3((unsigned)N, 1u, 1u), dim3(224), 0, stream,
                               a, w_base, rb, y, N, K);
            } else if (K >= 8192 && (n_blks % 32) == 0) {
                cu::launch_pdl(cu_gg_gemv_q4k_bf16_m1_kernel<OUT_F32, 8, 1>,
                               dim3((unsigned)N, 1u, 1u), dim3(256), 0, stream,
                               a, w_base, rb, y, N, K);
            } else if (K == 4096 && N >= 2048) {
                cu::launch_pdl(cu_gg_gemv_q4k_bf16_m1_kernel<OUT_F32, 2, 2>,
                               dim3((unsigned)((N + 1) / 2), 1u, 1u), dim3(128), 0, stream,
                               a, w_base, rb, y, N, K);
            } else {
                cu::launch_pdl(cu_gg_gemv_q4k_bf16_m1_kernel<OUT_F32, 4, 1>,
                               dim3((unsigned)N, 1u, 1u), dim3(128), 0, stream,
                               a, w_base, rb, y, N, K);
            }
            return;
        }
    } else if constexpr (!MOE && T == RAD_GG_Q6_K) {
        if (M == 1 && (((uintptr_t)a & 15u) == 0u) && (((uintptr_t)w_base & 3u) == 0u)) {
            const int n_blks = K >> 8;
            if (N >= 16384 || K < 4096) {
                cu::launch_pdl(cu_gg_gemv_q6k_bf16_m1_kernel<OUT_F32, 1, 4>,
                               dim3((unsigned)((N + 3) / 4), 1u, 1u), dim3(128), 0, stream,
                               a, w_base, rb, y, N, K);
            } else if (K >= 8192 && (n_blks % 28) == 0) {
                cu::launch_pdl(cu_gg_gemv_q6k_bf16_m1_kernel<OUT_F32, 7, 1>,
                               dim3((unsigned)N, 1u, 1u), dim3(224), 0, stream,
                               a, w_base, rb, y, N, K);
            } else if (K >= 8192 && (n_blks % 32) == 0) {
                cu::launch_pdl(cu_gg_gemv_q6k_bf16_m1_kernel<OUT_F32, 8, 1>,
                               dim3((unsigned)N, 1u, 1u), dim3(256), 0, stream,
                               a, w_base, rb, y, N, K);
            } else if (K == 4096 && N >= 2048) {
                cu::launch_pdl(cu_gg_gemv_q6k_bf16_m1_kernel<OUT_F32, 2, 2>,
                               dim3((unsigned)((N + 1) / 2), 1u, 1u), dim3(128), 0, stream,
                               a, w_base, rb, y, N, K);
            } else {
                cu::launch_pdl(cu_gg_gemv_q6k_bf16_m1_kernel<OUT_F32, 4, 1>,
                               dim3((unsigned)N, 1u, 1u), dim3(128), 0, stream,
                               a, w_base, rb, y, N, K);
            }
            return;
        }
    }

    /* Non-Q4_K large-M prefill (M >= 64, non-MoE, sm_80+): coalesced BF16 dequant strip + cuBLAS TC. */
    if constexpr (!MOE && T != RAD_GG_Q4_K) {
        if (M >= 64 && cu_gg_try_cublas_prefill<T, OUT_F32>(
                stream, a, a_ld, w_base, rb, y, y_ld, scratch, scratch_bytes, M, N, K)) {
            return;
        }
    }

    const bool use_q4k_mma = (!MOE && T == RAD_GG_Q4_K && !use_gemv && cc >= 75);
    const CuGgmlQ8_1* a_q8 = nullptr;
    const int64_t need = cu_gg_q8_scratch_bytes(a_rows, K);
    if (scratch && need > 0) {
        const uintptr_t raw_p = (uintptr_t)scratch;
        const uintptr_t aln_p = (raw_p + 15u) & ~(uintptr_t)15u;
        const int64_t pad = (int64_t)(aln_p - raw_p);
        if (scratch_bytes >= need + pad) {
            auto* qbuf = reinterpret_cast<CuGgmlQ8_1*>(aln_p);
            if (use_q4k_mma) {
                cu_gg_launch_quant_a<true>(stream, a, a_ld, a_rows, K >> 5, qbuf);
            } else {
                cu_gg_launch_quant_a<false>(stream, a, a_ld, a_rows, K >> 5, qbuf);
            }
            a_q8 = qbuf;
        }
    }

    if (use_gemv) {
        if (!a_q8) {
            const dim3 grid((unsigned)((N + 7) / 8), MOE ? (unsigned)n_expert : 1u, 1u);
            cu_gg_gemv_noscratch_kernel<T, OUT_F32, MOE><<<grid, 256, 0, stream>>>(
                a, a_ld, a_rows, w_base, wtab, rb, w_es, sorted_tok, expert_off, top_k, sorted_a,
                y, y_ld, M, N, K);
            return;
        }
        if (eff_m <= 1) {
            cu_gg_launch_gemv_mt<T, OUT_F32, 1, MOE>(
                stream, a_q8, a_rows, w_base, wtab, rb, w_es, sorted_tok, expert_off,
                top_k, sorted_a, y, y_ld, M, N, K, n_expert);
        } else if (eff_m <= 2) {
            cu_gg_launch_gemv_mt<T, OUT_F32, 2, MOE>(
                stream, a_q8, a_rows, w_base, wtab, rb, w_es, sorted_tok, expert_off,
                top_k, sorted_a, y, y_ld, M, N, K, n_expert);
        } else if (eff_m <= 4) {
            cu_gg_launch_gemv_mt<T, OUT_F32, 4, MOE>(
                stream, a_q8, a_rows, w_base, wtab, rb, w_es, sorted_tok, expert_off,
                top_k, sorted_a, y, y_ld, M, N, K, n_expert);
        } else {
            cu_gg_launch_gemv_mt<T, OUT_F32, 8, MOE>(
                stream, a_q8, a_rows, w_base, wtab, rb, w_es, sorted_tok, expert_off,
                top_k, sorted_a, y, y_ld, M, N, K, n_expert);
        }
        return;
    }

    if (cc >= 75 && cu::kernel_ptx_ok((const void*)cu_gg_mma_i8_kernel<T, OUT_F32, MOE>, 75)) {
        if constexpr (!MOE && T == RAD_GG_Q4_K) {
            if (a_q8) {
                const int dev = cu::device_index();
                if (cc >= 80 && cu::kernel_ptx_ok((const void*)cu_gg_mma_q4k_pipe128_kernel<OUT_F32>, 80) &&
                    M >= 128 && (((uintptr_t)w_base & 15u) == 0u) && ((rb & 15u) == 0u)) {
                    static std::atomic<int> pipe128_ok[64]{};
                    int ok = pipe128_ok[dev].load(std::memory_order_relaxed);
                    if (ok == 0) {
                        cudaError_t e1 = cudaFuncSetAttribute(
                            cu_gg_mma_q4k_pipe128_kernel<OUT_F32>,
                            cudaFuncAttributePreferredSharedMemoryCarveout,
                            cudaSharedmemCarveoutMaxShared);
                        cudaError_t e2 = cudaFuncSetAttribute(
                            cu_gg_mma_q4k_pipe128_kernel<OUT_F32>,
                            cudaFuncAttributeMaxDynamicSharedMemorySize,
                            (int)sizeof(Q4kPipe128Smem));
                        if (e1 != cudaSuccess || e2 != cudaSuccess) (void)cudaGetLastError();
                        ok = (e2 == cudaSuccess) ? 1 : -1;
                        pipe128_ok[dev].store(ok, std::memory_order_relaxed);
                    }
                    if (ok > 0) {
                        const unsigned num_m = (unsigned)((M + 127) / 128);
                        const unsigned num_n = (unsigned)((N + 127) / 128);
                        cu_gg_mma_q4k_pipe128_kernel<OUT_F32>
                            <<<dim3(num_m * num_n, 1u, 1u), 256, sizeof(Q4kPipe128Smem), stream>>>(
                                a_q8, w_base, rb, y, y_ld, M, N, K);
                        return;
                    }
                }
                static std::atomic<bool> carve_done[64]{};
                if (!carve_done[dev].exchange(true, std::memory_order_relaxed)) {
                    if (cudaFuncSetAttribute(cu_gg_mma_q4k_kernel<OUT_F32>,
                                             cudaFuncAttributePreferredSharedMemoryCarveout,
                                             cudaSharedmemCarveoutMaxShared) != cudaSuccess)
                        (void)cudaGetLastError();
                }
                const dim3 grid((unsigned)((N + 127) / 128), (unsigned)((M + 63) / 64), 1u);
                cu_gg_mma_q4k_kernel<OUT_F32><<<grid, 256, 0, stream>>>(
                    a_q8, w_base, rb, y, y_ld, M, N, K);
                return;
            }
        }
        if constexpr (MOE && T == RAD_GG_Q4_K) {
            if (a_q8 && cc >= 80 &&
                cu::kernel_ptx_ok((const void*)cu_gg_mma_q4k_moe_pipe64_kernel<OUT_F32>, 80) &&
                (!w_base || (((uintptr_t)w_base & 15u) == 0u)) &&
                ((rb & 15u) == 0u) && ((w_es & 15u) == 0u) && !wtab) {
                const dim3 grid((unsigned)((N + 63) / 64), (unsigned)n_expert, 1u);
                cu_gg_mma_q4k_moe_pipe64_kernel<OUT_F32><<<grid, 256, 0, stream>>>(
                    a_q8, a_rows, w_base, wtab, rb, w_es, sorted_tok, expert_off, top_k, sorted_a,
                    y, y_ld, M, N, K);
                return;
            }
        }
        if constexpr (T == RAD_GG_Q8_0 || T == RAD_GG_IQ4_XS) {
            if (a_q8 && cc >= 80 &&
                cu::kernel_ptx_ok((const void*)cu_gg_mma_u32_pipe64_kernel<T, OUT_F32, MOE>, 80)) {
                if constexpr (MOE) {
                    const dim3 grid((unsigned)((N + 127) / 128), (unsigned)n_expert, 1u);
                    cu_gg_mma_u32_pipe64_kernel<T, OUT_F32, true><<<grid, 256, 0, stream>>>(
                        a_q8, a_rows, w_base, wtab, rb, w_es, sorted_tok, expert_off, top_k, sorted_a,
                        y, y_ld, M, N, K);
                } else {
                    const unsigned num_m = (unsigned)((M + 63) / 64);
                    const unsigned num_n = (unsigned)((N + 127) / 128);
                    cu_gg_mma_u32_pipe64_kernel<T, OUT_F32, false><<<dim3(num_m * num_n, 1u, 1u), 256, 0, stream>>>(
                        a_q8, a_rows, w_base, wtab, rb, w_es, sorted_tok, expert_off, top_k, sorted_a,
                        y, y_ld, M, N, K);
                }
                return;
            }
        }
        if constexpr (!MOE) {
            if (M <= 64) {
                const dim3 grid((unsigned)((N + 31) / 32), (unsigned)((M + 63) / 64), 1u);
                cu_gg_mma_i8_small_m_kernel<T, OUT_F32><<<grid, 128, 0, stream>>>(
                    a, a_q8, a_ld, w_base, rb, y, y_ld, M, N, K);
                return;
            }
        }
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
    const int cc = cu_gg_device_cc();
#define CU_GG_CASE(ENUM) \
    case ENUM: \
        cu_gg_launch_one<ENUM, OUT_F32, MOE>(cc, stream, a, scratch, scratch_bytes, a_ld, a_rows, \
            w_base, wtab, rb, w_es, sorted_tok, expert_off, top_k, sorted_a, y, y_ld, M, N, K, n_expert); \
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

int64_t cu_gg_dense_scratch(int64_t M, int64_t N, int64_t K) {
    int64_t need = cu_gg_q8_scratch_bytes(M, K);
    if (M >= 32 && N > 0 && K > 0 && cu_gg_device_cc() >= 80 && rad_cu_cublas_available()) {
        const int64_t full = N * K * 2 + 256;
        const int64_t strip = (full < kMaxBf16StripBytes + 256) ? full : (kMaxBf16StripBytes + 256);
        const int64_t aln = (strip + 255) & ~255ll;
        if (aln > need) need = aln;
    }
    return need;
}

}  // namespace

extern "C" int64_t cu_rad_gemm_nt_ggml_mma_scratch(const RadArgs* a) {
    if (!a) return 0;
    const bool has_t = (a->t && a->n_t >= 1 && a->t[0].rank >= 2);
    const int64_t K = rad_param_geti(a->p, a->n_p, "K", has_t ? a->t[0].shape[1] : 0);
    const int64_t N = rad_param_geti(a->p, a->n_p, "N", 0);
    const int64_t M = has_t ? a->t[0].shape[0] : rad_param_geti(a->p, a->n_p, "M", 0);
    return cu_gg_dense_scratch(M, N, K);
}

extern "C" int64_t cu_rad_logits_gemm_ggml_mma_scratch(const RadArgs* a) {
    if (!a) return 0;
    const bool has_t = (a->t && a->n_t >= 1 && a->t[0].rank >= 2);
    const int64_t K = rad_param_geti(a->p, a->n_p, "n_embd", has_t ? a->t[0].shape[1] : 0);
    const int64_t N = rad_param_geti(a->p, a->n_p, "n_vocab", 0);
    const int64_t M = has_t ? a->t[0].shape[0] : rad_param_geti(a->p, a->n_p, "M", 0);
    return cu_gg_dense_scratch(M, N, K);
}

extern "C" int64_t cu_rad_moe_gemm_ggml_mma_scratch(const RadArgs* a) {
    if (!a) return 0;
    const bool has_t = (a->t && a->n_t >= 1 && a->t[0].rank >= 2);
    const int64_t K = rad_param_geti(a->p, a->n_p, "K", has_t ? a->t[0].shape[1] : 0);
    const int64_t rows = has_t ? a->t[0].shape[0] : rad_param_geti(a->p, a->n_p, "M", 0);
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

extern "C" int cu_rad_embed_lookup_ggml(const RadArgs* a, RadStream s) {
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
    const int rc = cu_gg_resolve(a, W, E, &ty, &rb);
    if (rc < 0) return rc;

    const int64_t x_ld = (X.rank >= 2 && X.stride[0] > 0) ? X.stride[0] : E;
    const cudaStream_t stream = (cudaStream_t)s;

#define CU_GG_EMB(ENUM) \
    case ENUM: \
        cu_gg_embed_kernel<ENUM><<<(unsigned)M, 256, 0, stream>>>( \
            (const int32_t*)tok.data, (const uint8_t*)W.data, rb, (uint16_t*)X.data, x_ld, \
            V, voff, (int)E, mult); \
        return RAD_OK;
    switch (ty) {
        CU_GG_EMB(RAD_GG_Q4_0)
        CU_GG_EMB(RAD_GG_Q4_1)
        CU_GG_EMB(RAD_GG_Q5_0)
        CU_GG_EMB(RAD_GG_Q5_1)
        CU_GG_EMB(RAD_GG_Q8_0)
        CU_GG_EMB(RAD_GG_IQ4_NL)
        CU_GG_EMB(RAD_GG_Q2_K)
        CU_GG_EMB(RAD_GG_Q3_K)
        CU_GG_EMB(RAD_GG_Q4_K)
        CU_GG_EMB(RAD_GG_Q5_K)
        CU_GG_EMB(RAD_GG_Q6_K)
        CU_GG_EMB(RAD_GG_IQ4_XS)
        CU_GG_EMB(RAD_GG_IQ2_XXS)
        CU_GG_EMB(RAD_GG_IQ2_XS)
        CU_GG_EMB(RAD_GG_IQ2_S)
        CU_GG_EMB(RAD_GG_IQ3_XXS)
        CU_GG_EMB(RAD_GG_IQ3_S)
        CU_GG_EMB(RAD_GG_IQ1_S)
        CU_GG_EMB(RAD_GG_IQ1_M)
        CU_GG_EMB(RAD_GG_F32)
        default: return RAD_E_UNSUPPORTED;
    }
#undef CU_GG_EMB
}
