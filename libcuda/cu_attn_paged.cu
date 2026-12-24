// SPDX-License-Identifier: Apache-2.0
/* cu_attn_paged.cu -- Paged, dense, and SAM attention kernels for libcuda (sm_60..sm_120+).
 *
 * Implements:
 *   - attn_paged (bf16, i8, fp8_e4m3 KV; head_dim 64/128/256/512; GQA, causal, window, ragged):
 *       * Decode / verify (q_len <= 16): GQA-grouped Split-KV FlashDecoding (reads K/V once per
 *         KV head across all GQA query heads, 4 warps/block walking keys in parallel, dynamic
 *         Split-KV across all SMs, 100% CUDA-Graph safe via device-side seqused partitioning).
 *       * Prefill (q_len > 16, head_dim 64/128, sm_80+): BF16 Tensor Core FlashAttention-2
 *         (mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32, BM=64, BN=32, transposed sVT,
 *         zero-smem register-resident online softmax, full causal/window/ragged support).
 *       * Fallback (sm < 80 or head_dim 256/512 prefill): warp-32 online-softmax paged attention.
 *   - attn_dense (bf16; head_dim 64/72/128/256; query-tiled for non-causal 64/72, warp-per-row
 *                 for causal/general; window, window_right, block, causal_div, ragged)
 *   - sam_attn   (bf16; head_dim 64; windowed & global with linear-resampled rel_pos_h/rel_pos_w)
 */
#include "cu_args.h"
#include "cu_common.h"
#include "cu_pdl.h"
#include "cu_plugin.h"

#include <cuda_runtime.h>
#include <atomic>
#include <math.h>
#include <stdint.h>

namespace {

using namespace cu;

constexpr float kLog2e = 1.4426950408889634f;
[[maybe_unused]] constexpr float kLn2   = 0.6931471805599453f;

__device__ __forceinline__ float attn_exp2(float x) {
#if defined(__CUDA_ARCH__)
    float r;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x));
    return r;
#else
    return exp2f(x);
#endif
}

__device__ __forceinline__ float attn_exp(float x) {
    return attn_exp2(x * kLog2e);
}

__device__ __forceinline__ uint32_t pack_bf16x2(float a, float b) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    uint32_t r;
    asm("cvt.rn.bf16x2.f32 %0, %2, %1;" : "=r"(r) : "f"(a), "f"(b));
    return r;
#else
    return (uint32_t)f32_to_bf16(a) | ((uint32_t)f32_to_bf16(b) << 16);
#endif
}

enum KvForm {
    KV_BF16 = 0,
    KV_I8   = 1,
    KV_FP8  = 2,
};

template <int EPL>
__device__ __forceinline__ void ld_bf16_epl(const uint16_t* __restrict__ p, float* __restrict__ v) {
    if constexpr (EPL == 4) {
        if (((uintptr_t)p & 7u) == 0u) {
            const uint2 u = *reinterpret_cast<const uint2*>(p);
            v[0] = bf16_to_f32((uint16_t)(u.x & 0xffffu));
            v[1] = bf16_to_f32((uint16_t)(u.x >> 16));
            v[2] = bf16_to_f32((uint16_t)(u.y & 0xffffu));
            v[3] = bf16_to_f32((uint16_t)(u.y >> 16));
            return;
        }
    } else if constexpr (EPL == 8) {
        if (((uintptr_t)p & 15u) == 0u) {
            const uint4 u = *reinterpret_cast<const uint4*>(p);
            v[0] = bf16_to_f32((uint16_t)(u.x & 0xffffu));
            v[1] = bf16_to_f32((uint16_t)(u.x >> 16));
            v[2] = bf16_to_f32((uint16_t)(u.y & 0xffffu));
            v[3] = bf16_to_f32((uint16_t)(u.y >> 16));
            v[4] = bf16_to_f32((uint16_t)(u.z & 0xffffu));
            v[5] = bf16_to_f32((uint16_t)(u.z >> 16));
            v[6] = bf16_to_f32((uint16_t)(u.w & 0xffffu));
            v[7] = bf16_to_f32((uint16_t)(u.w >> 16));
            return;
        }
    }
    const uint32_t* q = reinterpret_cast<const uint32_t*>(p);
#pragma unroll
    for (int i = 0; i < EPL / 2; ++i) {
        const uint32_t w = q[i];
        v[2 * i]     = bf16_to_f32((uint16_t)(w & 0xffffu));
        v[2 * i + 1] = bf16_to_f32((uint16_t)(w >> 16));
    }
}

__device__ __forceinline__ void attn_e4m3x2_to_f32(uint16_t p, float& f0, float& f1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    uint32_t h2;
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h2) : "h"(p));
    f0 = f16_to_f32((uint16_t)(h2 & 0xFFFFu));
    f1 = f16_to_f32((uint16_t)(h2 >> 16));
#else
    f0 = e4m3_to_f32((uint8_t)(p & 0xFFu));
    f1 = e4m3_to_f32((uint8_t)(p >> 8));
#endif
}

template <int EPL, int FORM>
__device__ __forceinline__ void ld_kv_epl(const void* __restrict__ p, float sc, float* __restrict__ v) {
    if constexpr (FORM == KV_BF16) {
        ld_bf16_epl<EPL>(reinterpret_cast<const uint16_t*>(p), v);
        if (sc != 1.0f) {
#pragma unroll
            for (int i = 0; i < EPL; ++i) v[i] *= sc;
        }
    } else if constexpr (FORM == KV_I8) {
        if constexpr (EPL == 2) {
            const uint16_t u = *reinterpret_cast<const uint16_t*>(p);
            v[0] = (float)(int8_t)(u & 0xFFu) * sc;
            v[1] = (float)(int8_t)(u >> 8) * sc;
        } else {
            uint32_t w[EPL / 4];
            if constexpr (EPL == 16) {
                if (((uintptr_t)p & 15u) == 0u) {
                    const uint4 u = *reinterpret_cast<const uint4*>(p);
                    w[0] = u.x; w[1] = u.y; w[2] = u.z; w[3] = u.w;
                } else {
                    const uint32_t* q = reinterpret_cast<const uint32_t*>(p);
#pragma unroll
                    for (int i = 0; i < 4; ++i) w[i] = q[i];
                }
            } else if constexpr (EPL == 8) {
                if (((uintptr_t)p & 7u) == 0u) {
                    const uint2 u = *reinterpret_cast<const uint2*>(p);
                    w[0] = u.x; w[1] = u.y;
                } else {
                    const uint32_t* q = reinterpret_cast<const uint32_t*>(p);
                    w[0] = q[0]; w[1] = q[1];
                }
            } else {
                w[0] = *reinterpret_cast<const uint32_t*>(p);
            }
#pragma unroll
            for (int i = 0; i < EPL / 4; ++i) {
                const uint32_t u = w[i];
                v[4 * i + 0] = (float)(int8_t)((u >>  0) & 0xFFu) * sc;
                v[4 * i + 1] = (float)(int8_t)((u >>  8) & 0xFFu) * sc;
                v[4 * i + 2] = (float)(int8_t)((u >> 16) & 0xFFu) * sc;
                v[4 * i + 3] = (float)(int8_t)((u >> 24) & 0xFFu) * sc;
            }
        }
    } else {
        if constexpr (EPL == 2) {
            const uint16_t u = *reinterpret_cast<const uint16_t*>(p);
            attn_e4m3x2_to_f32(u, v[0], v[1]);
            if (sc != 1.0f) { v[0] *= sc; v[1] *= sc; }
        } else {
            uint32_t w[EPL / 4];
            if constexpr (EPL == 16) {
                if (((uintptr_t)p & 15u) == 0u) {
                    const uint4 u = *reinterpret_cast<const uint4*>(p);
                    w[0] = u.x; w[1] = u.y; w[2] = u.z; w[3] = u.w;
                } else {
                    const uint32_t* q = reinterpret_cast<const uint32_t*>(p);
#pragma unroll
                    for (int i = 0; i < 4; ++i) w[i] = q[i];
                }
            } else if constexpr (EPL == 8) {
                if (((uintptr_t)p & 7u) == 0u) {
                    const uint2 u = *reinterpret_cast<const uint2*>(p);
                    w[0] = u.x; w[1] = u.y;
                } else {
                    const uint32_t* q = reinterpret_cast<const uint32_t*>(p);
                    w[0] = q[0]; w[1] = q[1];
                }
            } else {
                w[0] = *reinterpret_cast<const uint32_t*>(p);
            }
#pragma unroll
            for (int i = 0; i < EPL / 4; ++i) {
                attn_e4m3x2_to_f32((uint16_t)(w[i] & 0xFFFFu), v[4 * i + 0], v[4 * i + 1]);
                attn_e4m3x2_to_f32((uint16_t)(w[i] >> 16),     v[4 * i + 2], v[4 * i + 3]);
            }
            if (sc != 1.0f) {
#pragma unroll
                for (int i = 0; i < EPL; ++i) v[i] *= sc;
            }
        }
    }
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

bool cu_attn_has_bf16_mma(const void* probe_kernel) {
    return device_cc() >= 80 && kernel_ptx_ok(probe_kernel, 80);
}

bool cu_attn_has_fp8_mma(const void* probe_kernel) {
    return device_cc() >= 89 && kernel_ptx_ok(probe_kernel, 89);
}

[[maybe_unused]] __device__ __forceinline__ void cu_mma_m16n8k32_e4m3(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    float c0, float c1, float c2, float c3) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
        : "=f"(d0), "=f"(d1), "=f"(d2), "=f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1),
          "f"(c0), "f"(c1), "f"(c2), "f"(c3));
#else
    d0 = c0; d1 = c1; d2 = c2; d3 = c3;
    (void)a0; (void)a1; (void)a2; (void)a3; (void)b0; (void)b1;
#endif
}

__device__ __forceinline__ uint16_t attn_pack_e4m3x2(float f0, float f1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    uint16_t r;
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(r) : "f"(f0), "f"(f1));
    return r;
#else
    (void)f0; (void)f1; return 0u;
#endif
}

[[maybe_unused]] __device__ __forceinline__ uint32_t attn_pack_e4m3x4(float f0, float f1, float f2, float f3) {
    return (uint32_t)attn_pack_e4m3x2(f0, f1) | ((uint32_t)attn_pack_e4m3x2(f2, f3) << 16);
}

[[maybe_unused]] __device__ __forceinline__ bool attn_has_e4m3_nan4(uint32_t w) {
    const uint32_t x = (~w) & 0x7F7F7F7Fu;
    return (((x - 0x01010101u) & (~x) & 0x80808080u) != 0u);
}

[[maybe_unused]] __device__ __forceinline__ int attn_fp8_v_perm(int k) {
    const int blk = k & ~31;
    const int kl  = k & 31;
    const int nt  = kl >> 3;
    const int tg  = (kl >> 1) & 3;
    const int p   = kl & 1;
    return blk | ((nt >> 1) << 4) | (tg << 2) | ((nt & 1) << 1) | p;
}

/* Inverse of attn_fp8_v_perm grouped by 4-byte word w (0..15) and byte sub (0..3):
 * attn_fp8_v_perm(attn_v_inv_perm_k(w, sub)) == (w << 2) | sub. */
[[maybe_unused]] __device__ __forceinline__ int attn_v_inv_perm_k(int w, int sub) {
    return ((w & 8) << 2) | ((w & 4) << 2) | ((w & 3) << 1) | ((sub & 2) << 2) | (sub & 1);
}

/* Bank-conflict-free 4-byte word column swizzle for sVT[HD][64]:
 *   - 0 conflicts on 32-lane STS.32 write across d = d_chunk + 0..31 at fixed w
 *   - 0 conflicts on 32-lane LDS.32 read across d = dt*8 + gid (0..7), w = base + tid_g (0..3) */
[[maybe_unused]] __device__ __forceinline__ int attn_svt_swz_w(int d, int w) {
    return w ^ (((d & 6) << 1) | ((d >> 3) & 3));
}

[[maybe_unused]] __device__ __forceinline__ void cu_mma_m16n8k32_s8(
    int32_t& d0, int32_t& d1, int32_t& d2, int32_t& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+r"(d0), "+r"(d1), "+r"(d2), "+r"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#else
    (void)d0; (void)d1; (void)d2; (void)d3; (void)a0; (void)a1; (void)a2; (void)a3; (void)b0; (void)b1;
#endif
}

[[maybe_unused]] __device__ __forceinline__ uint32_t attn_pack_s8x4(float f0, float f1, float f2, float f3) {
    /* Inputs are pre-scaled into [-127, 127] by 127.0f / absmax; __float2int_rn + PRMT packs in 7 ops. */
    const uint32_t i0 = (uint32_t)__float2int_rn(f0);
    const uint32_t i1 = (uint32_t)__float2int_rn(f1);
    const uint32_t i2 = (uint32_t)__float2int_rn(f2);
    const uint32_t i3 = (uint32_t)__float2int_rn(f3);
    return __byte_perm(__byte_perm(i0, i1, 0x0040u), __byte_perm(i2, i3, 0x0040u), 0x5410u);
}

/* ================================================================== 1. Split-KV FlashDecoding
 * Grid: (num_splits, n_groups, 1) where:
 *   - when GQA_T == gqa (grouped mode): n_groups = qrows * kv_heads; each block processes ALL
 *     GQA_T query heads sharing one kv_head simultaneously, reading each K/V token ONCE.
 *   - when GQA_T == 1 (general mode):   n_groups = qrows * q_heads; handles any arbitrary gqa.
 * Block: 128 threads = 4 warps; the 4 warps walk keys strided by 4 within [s_lo, s_hi), then
 * merge their 4 partial online-softmax states in shared memory.
 * When num_splits == 1, writes directly to O (zero scratch, zero combine launch). */
template <int EPL, int GQA_T, int FORM>
__global__ __launch_bounds__(128) void attn_paged_decode_splitkv_kernel(
    const uint16_t* __restrict__ q, const void* __restrict__ kv,
    const int32_t* __restrict__ bt, const int32_t* __restrict__ su,
    const float* __restrict__ kdes, const float* __restrict__ vdes,
    const int32_t* __restrict__ cus, const float* __restrict__ sinks, uint16_t* __restrict__ out,
    float* __restrict__ partials, int num_splits,
    int rows, int q_heads, int kv_heads, int gqa, int hd, int block_size,
    int causal, int window, float scale, int n_seq, int q_len, int64_t jcap,
    int64_t q_rs, int64_t q_hs, int64_t o_rs, int64_t o_hs,
    int64_t bt_rs, int64_t bt_cs, int64_t sb, int64_t sh, int64_t so) {
    constexpr int kHD = EPL * 32;
    const int grp_idx  = (int)blockIdx.x;
    const int split_id = (int)blockIdx.y;
    const int lane     = (int)threadIdx.x & 31;
    const int warp     = (int)threadIdx.x >> 5;

    int tok, h0, kh;
    if constexpr (GQA_T > 1) {
        const int h_groups = q_heads / GQA_T;
        tok = grp_idx / h_groups;
        h0  = (grp_idx % h_groups) * GQA_T;
        kh  = h0 / gqa;
    } else {
        tok = grp_idx / q_heads;
        h0  = grp_idx % q_heads;
        kh  = h0 / gqa;
    }
    if (tok >= rows) return;

    pdl_wait();

    int s = 0, i = 0, qlen = 0;
    if (cus) {
        while (s + 1 < n_seq && cus[s + 1] <= tok) ++s;
        const int lo = cus[s], hi = cus[s + 1];
        i = tok - lo;
        qlen = hi - lo;
    } else {
        s = tok / (q_len > 0 ? q_len : 1);
        i = tok - s * q_len;
        qlen = q_len;
    }
    if (s >= n_seq || qlen <= 0 || i < 0 || i >= qlen) return;

    const int64_t ctx = (int64_t)su[s];
    const int64_t pos = ctx - qlen + i;

    int64_t jlo = 0, jhi = ctx < jcap ? ctx : jcap;
    if (causal && pos + 1 < jhi) jhi = pos + 1;
    if (window > 0) {
        const int64_t lo = pos - window + 1;
        if (lo > jlo) jlo = lo;
        if (!causal) {
            const int64_t hi = pos + window;
            if (hi < jhi) jhi = hi;
        }
    }

    const int64_t part_stride = (int64_t)(kHD + 2);
    const int64_t total_keys  = (jhi > jlo) ? (jhi - jlo) : 0;
    const int64_t kps  = (total_keys + num_splits - 1) / num_splits;
    const int64_t s_lo = jlo + (int64_t)split_id * kps;
    const int64_t s_hi = (s_lo + kps < jhi) ? (s_lo + kps) : jhi;

    if (total_keys <= 0 || s_lo >= s_hi) {
        if (num_splits == 1) {
            pdl_launch_dependents();
            if (warp == 0) {
                #pragma unroll
                for (int g = 0; g < GQA_T; ++g) {
                    uint16_t* op = out + (int64_t)tok * o_rs + (int64_t)(h0 + g) * o_hs + lane * EPL;
                    #pragma unroll
                    for (int d = 0; d < EPL; ++d) op[d] = 0;
                }
            }
        } else {
            pdl_launch_dependents();
            if (warp == 0 && lane == 0) {
                #pragma unroll
                for (int g = 0; g < GQA_T; ++g) {
                    const int64_t unit_h = (int64_t)tok * q_heads + (h0 + g);
                    float* pp = partials + (unit_h * num_splits + split_id) * part_stride;
                    pp[kHD]     = -INFINITY;
                    pp[kHD + 1] = 0.0f;
                }
            }
        }
        return;
    }

    float qv[GQA_T][EPL];
    float acc[GQA_T][EPL];
    float m[GQA_T], l[GQA_T];
    #pragma unroll
    for (int g = 0; g < GQA_T; ++g) {
        ld_bf16_epl<EPL>(q + (int64_t)tok * q_rs + (int64_t)(h0 + g) * q_hs + lane * EPL, qv[g]);
        #pragma unroll
        for (int d = 0; d < EPL; ++d) acc[g][d] = 0.0f;
        m[g] = -INFINITY;
        l[g] = 0.0f;
    }

    const float kds = (FORM != KV_I8 && kdes) ? kdes[(int64_t)s * kv_heads + kh] : 1.0f;
    const float vds = (FORM != KV_I8 && vdes) ? vdes[(int64_t)s * kv_heads + kh] : 1.0f;
    const float scale_k = (FORM != KV_I8) ? (scale * kds) : scale;
    const int64_t bt_row = (int64_t)s * bt_rs;
    const int64_t kv_tok = (int64_t)kh * sh + lane * EPL;
    constexpr size_t kElemBytes = (FORM == KV_BF16) ? 2 : 1;
    const uint8_t* kv_bytes = reinterpret_cast<const uint8_t*>(kv);

    const bool bs_pow2 = (block_size > 0) && ((block_size & (block_size - 1)) == 0);
    const int bs_shift = bs_pow2 ? (__ffs(block_size) - 1) : 0;
    const int bs_mask  = block_size - 1;

    /* Fast path for BF16 KV with power-of-2 block_size and aligned 8B loads:
     * pre-scale Q by (scale_k * log2e), eliminate 64-bit integer divisions, and issue
     * 2-token unrolled K+V loads back-to-back (4x uint2 in flight -> ~710+ GB/s). */
    const bool fast_bf16 = (FORM == KV_BF16) && (EPL == 4) && bs_pow2 &&
                           (((uintptr_t)kv & 7u) == 0u) && (((sb | sh | so) & 3) == 0);
    if constexpr (FORM == KV_BF16 && EPL == 4) {
        if (fast_bf16) {
            const float scale2 = scale_k * kLog2e;
            #pragma unroll
            for (int g = 0; g < GQA_T; ++g) {
                #pragma unroll
                for (int d = 0; d < 4; ++d) qv[g][d] *= scale2;
            }
            const uint16_t* kv16 = reinterpret_cast<const uint16_t*>(kv);
            auto step_kv = [&](uint2 rk, uint2 rv) {
                const float k0 = bf16_to_f32((uint16_t)(rk.x & 0xffffu));
                const float k1 = bf16_to_f32((uint16_t)(rk.x >> 16));
                const float k2 = bf16_to_f32((uint16_t)(rk.y & 0xffffu));
                const float k3 = bf16_to_f32((uint16_t)(rk.y >> 16));
                const float v0 = bf16_to_f32((uint16_t)(rv.x & 0xffffu));
                const float v1 = bf16_to_f32((uint16_t)(rv.x >> 16));
                const float v2 = bf16_to_f32((uint16_t)(rv.y & 0xffffu));
                const float v3 = bf16_to_f32((uint16_t)(rv.y >> 16));
                #pragma unroll
                for (int g = 0; g < GQA_T; ++g) {
                    float dot = fmaf(qv[g][0], k0, fmaf(qv[g][1], k1,
                                fmaf(qv[g][2], k2, qv[g][3] * k3)));
                    dot = wave_sum(dot);
                    const float mn = dot > m[g] ? dot : m[g];
                    const float a  = (m[g] > -INFINITY) ? attn_exp2(m[g] - mn) : 0.0f;
                    const float p  = attn_exp2(dot - mn);
                    l[g] = fmaf(l[g], a, p);
                    m[g] = mn;
                    acc[g][0] = fmaf(p, v0, acc[g][0] * a);
                    acc[g][1] = fmaf(p, v1, acc[g][1] * a);
                    acc[g][2] = fmaf(p, v2, acc[g][2] * a);
                    acc[g][3] = fmaf(p, v3, acc[g][3] * a);
                }
            };
            int64_t j = s_lo + warp;
            for (; j + 4 < s_hi; j += 8) {
                const int blk0 = bt[bt_row + (j >> bs_shift) * bt_cs];
                const int blk1 = bt[bt_row + ((j + 4) >> bs_shift) * bt_cs];
                if (blk0 >= 0 && blk1 >= 0) {
                    const int64_t b0 = (int64_t)blk0 * sb + kv_tok + (j & bs_mask) * so;
                    const int64_t b1 = (int64_t)blk1 * sb + kv_tok + ((j + 4) & bs_mask) * so;
                    const uint2 rk0 = *reinterpret_cast<const uint2*>(kv16 + b0);
                    const uint2 rv0 = *reinterpret_cast<const uint2*>(kv16 + b0 + hd);
                    const uint2 rk1 = *reinterpret_cast<const uint2*>(kv16 + b1);
                    const uint2 rv1 = *reinterpret_cast<const uint2*>(kv16 + b1 + hd);
                    step_kv(rk0, rv0);
                    step_kv(rk1, rv1);
                } else {
                    if (blk0 >= 0) {
                        const int64_t b0 = (int64_t)blk0 * sb + kv_tok + (j & bs_mask) * so;
                        step_kv(*reinterpret_cast<const uint2*>(kv16 + b0),
                                *reinterpret_cast<const uint2*>(kv16 + b0 + hd));
                    }
                    if (blk1 >= 0) {
                        const int64_t b1 = (int64_t)blk1 * sb + kv_tok + ((j + 4) & bs_mask) * so;
                        step_kv(*reinterpret_cast<const uint2*>(kv16 + b1),
                                *reinterpret_cast<const uint2*>(kv16 + b1 + hd));
                    }
                }
            }
            for (; j < s_hi; j += 4) {
                const int blk0 = bt[bt_row + (j >> bs_shift) * bt_cs];
                if (blk0 < 0) continue;
                const int64_t b0 = (int64_t)blk0 * sb + kv_tok + (j & bs_mask) * so;
                step_kv(*reinterpret_cast<const uint2*>(kv16 + b0),
                        *reinterpret_cast<const uint2*>(kv16 + b0 + hd));
            }
            /* Convert log2-domain running max m[g] back to natural-log domain for merge/combine. */
            constexpr float kLn2 = 0.6931471805599453f;
            #pragma unroll
            for (int g = 0; g < GQA_T; ++g) {
                if (m[g] > -INFINITY) m[g] *= kLn2;
            }
        }
    }
    if (!(FORM == KV_BF16 && EPL == 4 && fast_bf16)) {
        const float scale2 = scale_k * kLog2e;
        #pragma unroll
        for (int g = 0; g < GQA_T; ++g) {
            #pragma unroll
            for (int d = 0; d < EPL; ++d) qv[g][d] *= scale2;
        }
        for (int64_t j = s_lo + warp; j < s_hi; j += 4) {
            const int64_t jb = bs_pow2 ? (j >> bs_shift) : (j / block_size);
            const int64_t jo = bs_pow2 ? (j & bs_mask)   : (j % block_size);
            const int blk = bt[bt_row + jb * bt_cs];
            if (blk < 0) continue;
            const int64_t base = (int64_t)blk * sb + kv_tok + jo * so;

            float ks = 1.0f, vs = 1.0f;
            if constexpr (FORM == KV_I8) {
                const int64_t row_base = base - lane * EPL;
                const uint32_t sw_pk = *reinterpret_cast<const uint32_t*>(kv_bytes + row_base + 2 * hd);
                ks = f16_to_f32((uint16_t)(sw_pk & 0xFFFFu));
                vs = f16_to_f32((uint16_t)(sw_pk >> 16));
            }

            float kvv[EPL], vv[EPL];
            ld_kv_epl<EPL, FORM>(kv_bytes + base * kElemBytes, 1.0f, kvv);
            ld_kv_epl<EPL, FORM>(kv_bytes + (base + hd) * kElemBytes, 1.0f, vv);

            #pragma unroll
            for (int g = 0; g < GQA_T; ++g) {
                float dot = 0.0f;
                #pragma unroll
                for (int d = 0; d < EPL; ++d) dot = fmaf(qv[g][d], kvv[d], dot);
                dot = wave_sum(dot);
                if constexpr (FORM == KV_I8) dot *= ks;

                const float mn = dot > m[g] ? dot : m[g];
                const float a  = (m[g] > -INFINITY) ? attn_exp2(m[g] - mn) : 0.0f;
                const float p  = attn_exp2(dot - mn);
                l[g] = fmaf(l[g], a, p);
                m[g] = mn;
                const float pv = (FORM == KV_I8) ? (p * vs) : p;
                #pragma unroll
                for (int d = 0; d < EPL; ++d) acc[g][d] = fmaf(pv, vv[d], acc[g][d] * a);
            }
        }
        constexpr float kLn2 = 0.6931471805599453f;
        #pragma unroll
        for (int g = 0; g < GQA_T; ++g) {
            if (m[g] > -INFINITY) m[g] *= kLn2;
        }
    }

    __shared__ float sm_acc[4][GQA_T][kHD];
    __shared__ float sm_m[4][GQA_T];
    __shared__ float sm_l[4][GQA_T];

    #pragma unroll
    for (int g = 0; g < GQA_T; ++g) {
        if (lane == 0) {
            sm_m[warp][g] = m[g];
            sm_l[warp][g] = l[g];
        }
        #pragma unroll
        for (int d = 0; d < EPL; ++d) sm_acc[warp][g][lane * EPL + d] = acc[g][d];
    }
    __syncthreads();

    pdl_launch_dependents();

    if (warp == 0) {
        #pragma unroll
        for (int g = 0; g < GQA_T; ++g) {
            float m_blk = sm_m[0][g];
            #pragma unroll
            for (int w = 1; w < 4; ++w) m_blk = fmaxf(m_blk, sm_m[w][g]);

            float l_tot = 0.0f;
            float out_v[EPL];
            #pragma unroll
            for (int d = 0; d < EPL; ++d) out_v[d] = 0.0f;

            if (m_blk > -INFINITY) {
                #pragma unroll
                for (int w = 0; w < 4; ++w) {
                    const float lw = sm_l[w][g];
                    if (lw > 0.0f) {
                        const float aw = attn_exp(sm_m[w][g] - m_blk);
                        l_tot = fmaf(aw, lw, l_tot);
                        #pragma unroll
                        for (int d = 0; d < EPL; ++d) {
                            out_v[d] = fmaf(aw, sm_acc[w][g][lane * EPL + d], out_v[d]);
                        }
                    }
                }
            }

            if (num_splits == 1) {
                if (sinks && m_blk > -INFINITY) {
                    const float sk = sinks[h0 + g];
                    const float m_new = (sk > m_blk) ? sk : m_blk;
                    const float a = attn_exp(m_blk - m_new);
                    l_tot = fmaf(l_tot, a, attn_exp(sk - m_new));
                    #pragma unroll
                    for (int d = 0; d < EPL; ++d) out_v[d] *= a;
                }
                const float inv = (l_tot > 0.0f) ? (vds / l_tot) : 0.0f;
                uint16_t* op = out + (int64_t)tok * o_rs + (int64_t)(h0 + g) * o_hs + lane * EPL;
                #pragma unroll
                for (int d = 0; d < EPL; ++d) op[d] = f32_to_bf16(out_v[d] * inv);
            } else {
                const int64_t unit_h = (int64_t)tok * q_heads + (h0 + g);
                float* pp = partials + (unit_h * num_splits + split_id) * part_stride;
                #pragma unroll
                for (int d = 0; d < EPL; ++d) pp[lane * EPL + d] = out_v[d] * vds;
                if (lane == 0) {
                    pp[kHD]     = m_blk;
                    pp[kHD + 1] = l_tot;
                }
            }
        }
    }
}

template <int EPL>
__global__ __launch_bounds__(32) void attn_paged_combine_kernel(
    const float* __restrict__ partials, const float* __restrict__ sinks, uint16_t* __restrict__ out,
    int num_splits, int q_heads, int64_t o_rs, int64_t o_hs) {
    constexpr int kHD = EPL * 32;
    const int64_t unit_h = (int64_t)blockIdx.x;
    const int lane = (int)threadIdx.x;
    const int tok = (int)(unit_h / q_heads);
    const int h   = (int)(unit_h % q_heads);
    const int64_t part_stride = (int64_t)(kHD + 2);
    const float* base = partials + unit_h * num_splits * part_stride;

    pdl_wait();

    float m_all = -INFINITY;
    for (int s = 0; s < num_splits; ++s) {
        const float ms = base[(int64_t)s * part_stride + kHD];
        if (ms > m_all) m_all = ms;
    }

    float l_all = 0.0f;
    float acc[EPL];
    #pragma unroll
    for (int d = 0; d < EPL; ++d) acc[d] = 0.0f;

    if (m_all > -INFINITY) {
        const float m_eff = (sinks && sinks[h] > m_all) ? sinks[h] : m_all;
        for (int s = 0; s < num_splits; ++s) {
            const float* pp = base + (int64_t)s * part_stride;
            const float ls = pp[kHD + 1];
            if (ls > 0.0f) {
                const float ms = pp[kHD];
                const float aw = attn_exp(ms - m_eff);
                l_all = fmaf(aw, ls, l_all);
                #pragma unroll
                for (int d = 0; d < EPL; ++d) acc[d] = fmaf(aw, pp[lane * EPL + d], acc[d]);
            }
        }
        if (sinks) l_all += attn_exp(sinks[h] - m_eff);
    }

    const float inv = (l_all > 0.0f) ? (1.0f / l_all) : 0.0f;
    pdl_launch_dependents();
    uint16_t* op = out + (int64_t)tok * o_rs + (int64_t)h * o_hs + lane * EPL;
    #pragma unroll
    for (int d = 0; d < EPL; ++d) op[d] = f32_to_bf16(acc[d] * inv);
}

/* ================================================================== 1b. TC Split-KV FlashDecoding
 * Tensor Core GQA-grouped Split-KV FlashDecoding for long-context decode (gqa >= 8, HD=128/256/512,
 * KV_I8 on sm_80+ and KV_FP8 on sm_89+):
 *   - Processes GQA_T in {8, 16} query heads in ONE M=16 MMA warp -> reads K/V strictly ONCE!
 *   - 2x2 warp grid (4 warps = 128 threads): wy = warp>>1 (2x32 keys), wx = warp&1 (2x HD/2 dims).
 *   - Reuses 0-conflict sK[64][HD+16] + swizzled sVT[HD][64] (4x4 in-reg byte transpose) and
 *     2-warp named barriers bar.sync (wy+1), 64; merges wy=0/1 inside dead sK/sVT at split end. */
template <int HD, int FORM>
struct TcDecSmem {
    union {
        struct {
            uint8_t sK[64][HD + 16];
            uint8_t sVT[HD][64];
        } kv;
        struct {
            float acc[16][HD];
            float m[16];
            float l[16];
        } merge;
    };
    union {
        int32_t i[2][16][36];
        float   f[2][16][36];
    } sSc;
    float   sKS[64];
    float   sVS[64];
    uint8_t sValid[64];
};

template <int HD, int FORM>
__global__ __launch_bounds__(128) void attn_paged_decode_tc_splitkv_kernel(
    const uint16_t* __restrict__ q, const void* __restrict__ kv,
    const int32_t* __restrict__ bt, const int32_t* __restrict__ su,
    const float* __restrict__ kdes, const float* __restrict__ vdes,
    const int32_t* __restrict__ cus, uint16_t* __restrict__ out,
    float* __restrict__ partials, int num_splits, int gqa_t,
    int rows, int q_heads, int kv_heads, int gqa, int block_size,
    int causal, int window, float scale, int n_seq, int q_len, int64_t jcap,
    int64_t q_rs, int64_t q_hs, int64_t o_rs, int64_t o_hs,
    int64_t bt_rs, int64_t bt_cs, int64_t sb, int64_t sh, int64_t so) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    if constexpr (FORM == KV_FP8) {
#if __CUDA_ARCH__ < 890
        return;
#endif
    }
    constexpr int kHalfD = HD / 2;
    constexpr int kKt    = kHalfD / 32; /* 2 (HD=128), 4 (HD=256), 8 (HD=512) */
    constexpr int kDt    = kHalfD / 8;  /* 8 (HD=128), 16 (HD=256), 32 (HD=512) */
    constexpr float kPScale = 448.0f;

    extern __shared__ uint8_t sm_raw[];
    TcDecSmem<HD, FORM>* sm = reinterpret_cast<TcDecSmem<HD, FORM>*>(sm_raw);

    const int grp_idx  = (int)blockIdx.x;
    const int split_id = (int)blockIdx.y;
    const int tid      = (int)threadIdx.x;
    const int warp     = tid >> 5;
    const int lane     = tid & 31;
    const int wy       = warp >> 1; /* 0..1 -> 2x32 keys */
    const int wx       = warp & 1;  /* 0..1 -> 2x HD/2 dims */
    const int d_base   = wx * kHalfD;
    const int gid      = lane >> 2; /* 0..7 */
    const int tid_g    = lane & 3;  /* 0..3 */

    const int h_groups = q_heads / gqa_t;
    const int tok = grp_idx / h_groups;
    const int h0  = (grp_idx % h_groups) * gqa_t;
    const int kh  = h0 / gqa;
    if (tok >= rows) return;

    pdl_wait();

    int s = 0, i = 0, qlen = 0;
    if (cus) {
        while (s + 1 < n_seq && cus[s + 1] <= tok) ++s;
        const int lo = cus[s], hi = cus[s + 1];
        i = tok - lo;
        qlen = hi - lo;
    } else {
        s = tok / (q_len > 0 ? q_len : 1);
        i = tok - s * q_len;
        qlen = q_len;
    }
    if (s >= n_seq || qlen <= 0 || i < 0 || i >= qlen) return;

    const int64_t ctx = (int64_t)su[s];
    const int64_t pos = ctx - qlen + i;

    int64_t jlo = 0, jhi = (ctx < jcap) ? ctx : jcap;
    if (causal && pos + 1 < jhi) jhi = pos + 1;
    if (window > 0) {
        const int64_t lo = pos - window + 1;
        if (lo > jlo) jlo = lo;
        if (!causal) {
            const int64_t hi = pos + window;
            if (hi < jhi) jhi = hi;
        }
    }

    const int64_t part_stride = (int64_t)(HD + 2);
    const int64_t total_keys  = (jhi > jlo) ? (jhi - jlo) : 0;
    const int64_t kps  = (total_keys + num_splits - 1) / num_splits;
    const int64_t s_lo = jlo + (int64_t)split_id * kps;
    const int64_t s_hi = (s_lo + kps < jhi) ? (s_lo + kps) : jhi;

    if (total_keys <= 0 || s_lo >= s_hi) {
        pdl_launch_dependents();
        if (num_splits == 1) {
            if (wy == 0) {
                if (gid < gqa_t) {
                    uint16_t* op = out + (int64_t)tok * o_rs + (int64_t)(h0 + gid) * o_hs + d_base;
#pragma unroll
                    for (int dt = 0; dt < kDt; ++dt) {
                        op[dt * 8 + 2 * tid_g + 0] = 0;
                        op[dt * 8 + 2 * tid_g + 1] = 0;
                    }
                }
                if (gid + 8 < gqa_t) {
                    uint16_t* op = out + (int64_t)tok * o_rs + (int64_t)(h0 + gid + 8) * o_hs + d_base;
#pragma unroll
                    for (int dt = 0; dt < kDt; ++dt) {
                        op[dt * 8 + 2 * tid_g + 0] = 0;
                        op[dt * 8 + 2 * tid_g + 1] = 0;
                    }
                }
            }
        } else {
            if (tid < gqa_t) {
                const int64_t unit_h = (int64_t)tok * q_heads + (h0 + tid);
                float* pp = partials + (unit_h * num_splits + split_id) * part_stride;
                pp[HD]     = -INFINITY;
                pp[HD + 1] = 0.0f;
            }
        }
        return;
    }

    /* Per-head Q quantization across full HD (exchange absmax across wx=0/1 via sm->sSc). */
    const bool valid_r0 = (gid < gqa_t);
    const bool valid_r1 = (gid + 8 < gqa_t);
    const uint16_t* qp0 = valid_r0 ? (q + (int64_t)tok * q_rs + (int64_t)(h0 + gid) * q_hs + d_base) : nullptr;
    const uint16_t* qp1 = valid_r1 ? (q + (int64_t)tok * q_rs + (int64_t)(h0 + gid + 8) * q_hs + d_base) : nullptr;

    float am0 = 0.0f, am1 = 0.0f;
#pragma unroll
    for (int kt = 0; kt < kKt; ++kt) {
        const int d0 = kt * 32 + 4 * tid_g;
        const int d1 = d0 + 16;
        if (qp0) {
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                am0 = fmaxf(am0, fabsf(bf16_to_f32(qp0[d0 + c])));
                am0 = fmaxf(am0, fabsf(bf16_to_f32(qp0[d1 + c])));
            }
        }
        if (qp1) {
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                am1 = fmaxf(am1, fabsf(bf16_to_f32(qp1[d0 + c])));
                am1 = fmaxf(am1, fabsf(bf16_to_f32(qp1[d1 + c])));
            }
        }
    }
    am0 = fmaxf(am0, __shfl_xor_sync(0xFFFFFFFFu, am0, 1));
    am0 = fmaxf(am0, __shfl_xor_sync(0xFFFFFFFFu, am0, 2));
    am1 = fmaxf(am1, __shfl_xor_sync(0xFFFFFFFFu, am1, 1));
    am1 = fmaxf(am1, __shfl_xor_sync(0xFFFFFFFFu, am1, 2));
    if (tid_g == 0) {
        sm->sSc.f[wy][gid][wx]     = am0;
        sm->sSc.f[wy][gid + 8][wx] = am1;
    }
    asm volatile("bar.sync %0, 64;" :: "r"(wy + 1) : "memory");
    am0 = fmaxf(sm->sSc.f[wy][gid][0], sm->sSc.f[wy][gid][1]);
    am1 = fmaxf(sm->sSc.f[wy][gid + 8][0], sm->sSc.f[wy][gid + 8][1]);
    constexpr float kQMax = (FORM == KV_I8) ? 127.0f : 448.0f;
    const float q_sc0 = (am0 > 0.0f) ? (am0 * (1.0f / kQMax)) : 1.0f;
    const float q_sc1 = (am1 > 0.0f) ? (am1 * (1.0f / kQMax)) : 1.0f;
    const float q_inv0 = 1.0f / q_sc0;
    const float q_inv1 = 1.0f / q_sc1;

    uint32_t q_frag[kKt][4];
#pragma unroll
    for (int kt = 0; kt < kKt; ++kt) {
        const int d0 = kt * 32 + 4 * tid_g;
        const int d1 = d0 + 16;
        if (qp0) {
            if constexpr (FORM == KV_I8) {
                q_frag[kt][0] = attn_pack_s8x4(
                    bf16_to_f32(qp0[d0 + 0]) * q_inv0, bf16_to_f32(qp0[d0 + 1]) * q_inv0,
                    bf16_to_f32(qp0[d0 + 2]) * q_inv0, bf16_to_f32(qp0[d0 + 3]) * q_inv0);
                q_frag[kt][2] = attn_pack_s8x4(
                    bf16_to_f32(qp0[d1 + 0]) * q_inv0, bf16_to_f32(qp0[d1 + 1]) * q_inv0,
                    bf16_to_f32(qp0[d1 + 2]) * q_inv0, bf16_to_f32(qp0[d1 + 3]) * q_inv0);
            } else {
                q_frag[kt][0] = attn_pack_e4m3x4(
                    bf16_to_f32(qp0[d0 + 0]) * q_inv0, bf16_to_f32(qp0[d0 + 1]) * q_inv0,
                    bf16_to_f32(qp0[d0 + 2]) * q_inv0, bf16_to_f32(qp0[d0 + 3]) * q_inv0);
                q_frag[kt][2] = attn_pack_e4m3x4(
                    bf16_to_f32(qp0[d1 + 0]) * q_inv0, bf16_to_f32(qp0[d1 + 1]) * q_inv0,
                    bf16_to_f32(qp0[d1 + 2]) * q_inv0, bf16_to_f32(qp0[d1 + 3]) * q_inv0);
            }
        } else {
            q_frag[kt][0] = 0u; q_frag[kt][2] = 0u;
        }
        if (qp1) {
            if constexpr (FORM == KV_I8) {
                q_frag[kt][1] = attn_pack_s8x4(
                    bf16_to_f32(qp1[d0 + 0]) * q_inv1, bf16_to_f32(qp1[d0 + 1]) * q_inv1,
                    bf16_to_f32(qp1[d0 + 2]) * q_inv1, bf16_to_f32(qp1[d0 + 3]) * q_inv1);
                q_frag[kt][3] = attn_pack_s8x4(
                    bf16_to_f32(qp1[d1 + 0]) * q_inv1, bf16_to_f32(qp1[d1 + 1]) * q_inv1,
                    bf16_to_f32(qp1[d1 + 2]) * q_inv1, bf16_to_f32(qp1[d1 + 3]) * q_inv1);
            } else {
                q_frag[kt][1] = attn_pack_e4m3x4(
                    bf16_to_f32(qp1[d0 + 0]) * q_inv1, bf16_to_f32(qp1[d0 + 1]) * q_inv1,
                    bf16_to_f32(qp1[d0 + 2]) * q_inv1, bf16_to_f32(qp1[d0 + 3]) * q_inv1);
                q_frag[kt][3] = attn_pack_e4m3x4(
                    bf16_to_f32(qp1[d1 + 0]) * q_inv1, bf16_to_f32(qp1[d1 + 1]) * q_inv1,
                    bf16_to_f32(qp1[d1 + 2]) * q_inv1, bf16_to_f32(qp1[d1 + 3]) * q_inv1);
            }
        } else {
            q_frag[kt][1] = 0u; q_frag[kt][3] = 0u;
        }
    }

    float acc[kDt][4];
#pragma unroll
    for (int dt = 0; dt < kDt; ++dt) {
        acc[dt][0] = 0.0f; acc[dt][1] = 0.0f;
        acc[dt][2] = 0.0f; acc[dt][3] = 0.0f;
    }
    float m0 = -INFINITY, l0 = 0.0f;
    float m1 = -INFINITY, l1 = 0.0f;

    const float kds = (FORM == KV_FP8 && kdes) ? kdes[(int64_t)s * kv_heads + kh] : 1.0f;
    const float vds = (FORM == KV_FP8 && vdes) ? vdes[(int64_t)s * kv_heads + kh] : 1.0f;
    const float scale_log2_r0 = (scale * kds) * q_sc0 * kLog2e;
    const float scale_log2_r1 = (scale * kds) * q_sc1 * kLog2e;
    const int64_t bt_row = (int64_t)s * bt_rs;
    const int64_t kv_h   = (int64_t)kh * sh;
    const uint8_t* kv_bytes = reinterpret_cast<const uint8_t*>(kv);
    const uint32_t ubs = (uint32_t)block_size;

    const int lane_k = lane >> 3;
    const int lane_d = lane & 7;
    const int k_src_lane = lane_k << 3;
    const uint32_t sel01 = 0x0040u + (uint32_t)lane_k * 0x0011u;

    for (int64_t j0 = s_lo; j0 < s_hi; j0 += 64) {
        /* 4 warps cooperatively load 64 keys (16 word-groups: 4 per warp) with 4x4 in-reg transpose. */
#pragma unroll
        for (int wp = 0; wp < 4; ++wp) {
            const int w = wp * 4 + warp;
            const int k = attn_v_inv_perm_k(w, lane_k);
            const int64_t j = j0 + k;
            int blk = -1, off_in_blk = 0;
            if (lane_d == 0 && j < s_hi) {
                const uint32_t uj = (uint32_t)j;
                const uint32_t bi = uj / ubs;
                off_in_blk = (int)(uj - bi * ubs);
                blk = bt[bt_row + (int64_t)bi * bt_cs];
            }
            blk        = __shfl_sync(0xFFFFFFFFu, blk, k_src_lane);
            off_in_blk = __shfl_sync(0xFFFFFFFFu, off_in_blk, k_src_lane);
            const int64_t row_base = (blk >= 0) ? ((int64_t)blk * sb + kv_h + (int64_t)off_in_blk * so) : 0;
            if (lane_d == 0) {
                sm->sValid[k] = (blk >= 0) ? 1u : 0u;
                if constexpr (FORM == KV_I8) {
                    if (blk >= 0) {
                        const uint32_t sw_pk = *reinterpret_cast<const uint32_t*>(kv_bytes + row_base + 2 * HD);
                        sm->sKS[k] = f16_to_f32((uint16_t)(sw_pk & 0xFFFFu));
                        sm->sVS[k] = f16_to_f32((uint16_t)(sw_pk >> 16));
                    } else {
                        sm->sKS[k] = 0.0f; sm->sVS[k] = 0.0f;
                    }
                }
            }
#pragma unroll
            for (int d_chunk = 0; d_chunk < HD; d_chunk += 32) {
                const int d4 = d_chunk + lane_d * 4;
                uint32_t kw = 0u, vw = 0u;
                if (blk >= 0) {
                    kw = *reinterpret_cast<const uint32_t*>(kv_bytes + row_base + d4);
                    vw = *reinterpret_cast<const uint32_t*>(kv_bytes + row_base + HD + d4);
                }
                *reinterpret_cast<uint32_t*>(&sm->kv.sK[k][d4]) = kw;
                const uint32_t v0 = __shfl_sync(0xFFFFFFFFu, vw, lane_d +  0);
                const uint32_t v1 = __shfl_sync(0xFFFFFFFFu, vw, lane_d +  8);
                const uint32_t v2 = __shfl_sync(0xFFFFFFFFu, vw, lane_d + 16);
                const uint32_t v3 = __shfl_sync(0xFFFFFFFFu, vw, lane_d + 24);
                const uint32_t vt = __byte_perm(__byte_perm(v0, v1, sel01),
                                                __byte_perm(v2, v3, sel01), 0x5410u);
                const int d_row = d_chunk + lane_d * 4 + lane_k;
                *reinterpret_cast<uint32_t*>(&sm->kv.sVT[d_row][attn_svt_swz_w(d_row, w) << 2]) = vt;
            }
        }
        __syncthreads();

        /* wy=0 processes keys 0..31, wy=1 processes keys 32..63 (each 4x m16n8k32 tiles). */
        const int k_base = wy * 32;
        if (j0 + k_base < s_hi) {
            union { int32_t i; float f; } sc[4][4];
#pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                if constexpr (FORM == KV_I8) {
                    sc[nt][0].i = 0; sc[nt][1].i = 0; sc[nt][2].i = 0; sc[nt][3].i = 0;
                } else {
                    sc[nt][0].f = 0.0f; sc[nt][1].f = 0.0f; sc[nt][2].f = 0.0f; sc[nt][3].f = 0.0f;
                }
            }
#pragma unroll
            for (int kt = 0; kt < kKt; ++kt) {
                const int d0 = d_base + kt * 32 + 4 * tid_g;
                const int d1 = d0 + 16;
#pragma unroll
                for (int nt = 0; nt < 4; ++nt) {
                    const int k_row = k_base + nt * 8 + gid;
                    const uint32_t kb0 = *reinterpret_cast<const uint32_t*>(&sm->kv.sK[k_row][d0]);
                    const uint32_t kb1 = *reinterpret_cast<const uint32_t*>(&sm->kv.sK[k_row][d1]);
                    if constexpr (FORM == KV_I8) {
                        cu_mma_m16n8k32_s8(sc[nt][0].i, sc[nt][1].i, sc[nt][2].i, sc[nt][3].i,
                                           q_frag[kt][0], q_frag[kt][1], q_frag[kt][2], q_frag[kt][3], kb0, kb1);
                    } else {
                        cu_mma_m16n8k32_e4m3(sc[nt][0].f, sc[nt][1].f, sc[nt][2].f, sc[nt][3].f,
                                             q_frag[kt][0], q_frag[kt][1], q_frag[kt][2], q_frag[kt][3], kb0, kb1,
                                             sc[nt][0].f, sc[nt][1].f, sc[nt][2].f, sc[nt][3].f);
                    }
                }
            }

            /* Reduce partial scores across wx=0 and wx=1 with 2-warp named barrier (wy+1). */
            if (wx == 0) {
#pragma unroll
                for (int nt = 0; nt < 4; ++nt) {
                    const int c0 = nt * 8 + 2 * tid_g;
                    if constexpr (FORM == KV_I8) {
                        *reinterpret_cast<int2*>(&sm->sSc.i[wy][gid][c0])     = make_int2(sc[nt][0].i, sc[nt][1].i);
                        *reinterpret_cast<int2*>(&sm->sSc.i[wy][gid + 8][c0]) = make_int2(sc[nt][2].i, sc[nt][3].i);
                    } else {
                        *reinterpret_cast<float2*>(&sm->sSc.f[wy][gid][c0])     = make_float2(sc[nt][0].f, sc[nt][1].f);
                        *reinterpret_cast<float2*>(&sm->sSc.f[wy][gid + 8][c0]) = make_float2(sc[nt][2].f, sc[nt][3].f);
                    }
                }
            }
            asm volatile("bar.sync %0, 64;" :: "r"(wy + 1) : "memory");
            if (wx == 1) {
#pragma unroll
                for (int nt = 0; nt < 4; ++nt) {
                    const int c0 = nt * 8 + 2 * tid_g;
                    if constexpr (FORM == KV_I8) {
                        const int2 p0 = *reinterpret_cast<const int2*>(&sm->sSc.i[wy][gid][c0]);
                        const int2 p1 = *reinterpret_cast<const int2*>(&sm->sSc.i[wy][gid + 8][c0]);
                        sc[nt][0].i += p0.x; sc[nt][1].i += p0.y;
                        sc[nt][2].i += p1.x; sc[nt][3].i += p1.y;
                        *reinterpret_cast<int2*>(&sm->sSc.i[wy][gid][c0])     = make_int2(sc[nt][0].i, sc[nt][1].i);
                        *reinterpret_cast<int2*>(&sm->sSc.i[wy][gid + 8][c0]) = make_int2(sc[nt][2].i, sc[nt][3].i);
                    } else {
                        const float2 p0 = *reinterpret_cast<const float2*>(&sm->sSc.f[wy][gid][c0]);
                        const float2 p1 = *reinterpret_cast<const float2*>(&sm->sSc.f[wy][gid + 8][c0]);
                        sc[nt][0].f += p0.x; sc[nt][1].f += p0.y;
                        sc[nt][2].f += p1.x; sc[nt][3].f += p1.y;
                        *reinterpret_cast<float2*>(&sm->sSc.f[wy][gid][c0])     = make_float2(sc[nt][0].f, sc[nt][1].f);
                        *reinterpret_cast<float2*>(&sm->sSc.f[wy][gid + 8][c0]) = make_float2(sc[nt][2].f, sc[nt][3].f);
                    }
                }
            }
            asm volatile("bar.sync %0, 64;" :: "r"(wy + 1) : "memory");
            if (wx == 0) {
#pragma unroll
                for (int nt = 0; nt < 4; ++nt) {
                    const int c0 = nt * 8 + 2 * tid_g;
                    if constexpr (FORM == KV_I8) {
                        const int2 p0 = *reinterpret_cast<const int2*>(&sm->sSc.i[wy][gid][c0]);
                        const int2 p1 = *reinterpret_cast<const int2*>(&sm->sSc.i[wy][gid + 8][c0]);
                        sc[nt][0].i = p0.x; sc[nt][1].i = p0.y; sc[nt][2].i = p1.x; sc[nt][3].i = p1.y;
                    } else {
                        const float2 p0 = *reinterpret_cast<const float2*>(&sm->sSc.f[wy][gid][c0]);
                        const float2 p1 = *reinterpret_cast<const float2*>(&sm->sSc.f[wy][gid + 8][c0]);
                        sc[nt][0].f = p0.x; sc[nt][1].f = p0.y; sc[nt][2].f = p1.x; sc[nt][3].f = p1.y;
                    }
                }
            }

            float tm0 = -INFINITY, tm1 = -INFINITY;
#pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                const int k0 = k_base + nt * 8 + 2 * tid_g;
                const bool v0 = (sm->sValid[k0] != 0u);
                const bool v1 = (sm->sValid[k0 + 1] != 0u);
                if constexpr (FORM == KV_I8) {
                    const float ks0 = sm->sKS[k0], ks1 = sm->sKS[k0 + 1];
                    sc[nt][0].f = v0 ? ((float)sc[nt][0].i * ks0 * scale_log2_r0) : -INFINITY;
                    sc[nt][1].f = v1 ? ((float)sc[nt][1].i * ks1 * scale_log2_r0) : -INFINITY;
                    sc[nt][2].f = v0 ? ((float)sc[nt][2].i * ks0 * scale_log2_r1) : -INFINITY;
                    sc[nt][3].f = v1 ? ((float)sc[nt][3].i * ks1 * scale_log2_r1) : -INFINITY;
                } else {
                    sc[nt][0].f = v0 ? (sc[nt][0].f * scale_log2_r0) : -INFINITY;
                    sc[nt][1].f = v1 ? (sc[nt][1].f * scale_log2_r0) : -INFINITY;
                    sc[nt][2].f = v0 ? (sc[nt][2].f * scale_log2_r1) : -INFINITY;
                    sc[nt][3].f = v1 ? (sc[nt][3].f * scale_log2_r1) : -INFINITY;
                }
                tm0 = fmaxf(tm0, fmaxf(sc[nt][0].f, sc[nt][1].f));
                tm1 = fmaxf(tm1, fmaxf(sc[nt][2].f, sc[nt][3].f));
            }
            tm0 = fmaxf(tm0, __shfl_xor_sync(0xFFFFFFFFu, tm0, 1));
            tm0 = fmaxf(tm0, __shfl_xor_sync(0xFFFFFFFFu, tm0, 2));
            tm1 = fmaxf(tm1, __shfl_xor_sync(0xFFFFFFFFu, tm1, 1));
            tm1 = fmaxf(tm1, __shfl_xor_sync(0xFFFFFFFFu, tm1, 2));

            const float nm0 = fmaxf(m0, tm0);
            const float nm1 = fmaxf(m1, tm1);
            const float a0  = (m0 > -INFINITY) ? ((nm0 > m0) ? attn_exp2(m0 - nm0) : 1.0f) : 0.0f;
            const float a1  = (m1 > -INFINITY) ? ((nm1 > m1) ? attn_exp2(m1 - nm1) : 1.0f) : 0.0f;
            if (a0 != 1.0f) {
#pragma unroll
                for (int dt = 0; dt < kDt; ++dt) { acc[dt][0] *= a0; acc[dt][1] *= a0; }
            }
            if (a1 != 1.0f) {
#pragma unroll
                for (int dt = 0; dt < kDt; ++dt) { acc[dt][2] *= a1; acc[dt][3] *= a1; }
            }

            float tl0 = 0.0f, tl1 = 0.0f;
            const int w0 = wy * 8 + tid_g;
            const int w1 = w0 + 4;
            if constexpr (FORM == KV_I8) {
                float pm0 = 0.0f, pm1 = 0.0f;
#pragma unroll
                for (int nt = 0; nt < 4; ++nt) {
                    const int k0 = k_base + nt * 8 + 2 * tid_g;
                    const float vs0 = sm->sVS[k0], vs1 = sm->sVS[k0 + 1];
                    const bool m00 = (sc[nt][0].f != -INFINITY), m01 = (sc[nt][1].f != -INFINITY);
                    const bool m10 = (sc[nt][2].f != -INFINITY), m11 = (sc[nt][3].f != -INFINITY);
                    const float p00 = m00 ? attn_exp2(sc[nt][0].f - nm0) : 0.0f;
                    const float p01 = m01 ? attn_exp2(sc[nt][1].f - nm0) : 0.0f;
                    const float p10 = m10 ? attn_exp2(sc[nt][2].f - nm1) : 0.0f;
                    const float p11 = m11 ? attn_exp2(sc[nt][3].f - nm1) : 0.0f;
                    tl0 += p00 + p01; tl1 += p10 + p11;
                    sc[nt][0].f = m00 ? (p00 * vs0) : 0.0f;
                    sc[nt][1].f = m01 ? (p01 * vs1) : 0.0f;
                    sc[nt][2].f = m10 ? (p10 * vs0) : 0.0f;
                    sc[nt][3].f = m11 ? (p11 * vs1) : 0.0f;
                    pm0 = fmaxf(pm0, fmaxf(fabsf(sc[nt][0].f), fabsf(sc[nt][1].f)));
                    pm1 = fmaxf(pm1, fmaxf(fabsf(sc[nt][2].f), fabsf(sc[nt][3].f)));
                }
                tl0 += __shfl_xor_sync(0xFFFFFFFFu, tl0, 1);
                tl0 += __shfl_xor_sync(0xFFFFFFFFu, tl0, 2);
                tl1 += __shfl_xor_sync(0xFFFFFFFFu, tl1, 1);
                tl1 += __shfl_xor_sync(0xFFFFFFFFu, tl1, 2);
                pm0 = fmaxf(pm0, __shfl_xor_sync(0xFFFFFFFFu, pm0, 1));
                pm0 = fmaxf(pm0, __shfl_xor_sync(0xFFFFFFFFu, pm0, 2));
                pm1 = fmaxf(pm1, __shfl_xor_sync(0xFFFFFFFFu, pm1, 1));
                pm1 = fmaxf(pm1, __shfl_xor_sync(0xFFFFFFFFu, pm1, 2));
                l0 = fmaf(l0, a0, tl0); l1 = fmaf(l1, a1, tl1);
                m0 = nm0; m1 = nm1;

                const float p_inv0 = (pm0 > 0.0f) ? (127.0f / pm0) : 0.0f;
                const float p_inv1 = (pm1 > 0.0f) ? (127.0f / pm1) : 0.0f;
                const float p_deq0 = pm0 * (1.0f / 127.0f);
                const float p_deq1 = pm1 * (1.0f / 127.0f);
                const uint32_t pr0 = attn_pack_s8x4(sc[0][0].f * p_inv0, sc[0][1].f * p_inv0,
                                                    sc[1][0].f * p_inv0, sc[1][1].f * p_inv0);
                const uint32_t pr1 = attn_pack_s8x4(sc[0][2].f * p_inv1, sc[0][3].f * p_inv1,
                                                    sc[1][2].f * p_inv1, sc[1][3].f * p_inv1);
                const uint32_t pr2 = attn_pack_s8x4(sc[2][0].f * p_inv0, sc[2][1].f * p_inv0,
                                                    sc[3][0].f * p_inv0, sc[3][1].f * p_inv0);
                const uint32_t pr3 = attn_pack_s8x4(sc[2][2].f * p_inv1, sc[2][3].f * p_inv1,
                                                    sc[3][2].f * p_inv1, sc[3][3].f * p_inv1);
#pragma unroll
                for (int dt = 0; dt < kDt; ++dt) {
                    const int d_row = d_base + dt * 8 + gid;
                    const uint32_t vb0 = *reinterpret_cast<const uint32_t*>(&sm->kv.sVT[d_row][attn_svt_swz_w(d_row, w0) << 2]);
                    const uint32_t vb1 = *reinterpret_cast<const uint32_t*>(&sm->kv.sVT[d_row][attn_svt_swz_w(d_row, w1) << 2]);
                    int32_t pv0 = 0, pv1 = 0, pv2 = 0, pv3 = 0;
                    cu_mma_m16n8k32_s8(pv0, pv1, pv2, pv3, pr0, pr1, pr2, pr3, vb0, vb1);
                    acc[dt][0] = fmaf((float)pv0, p_deq0, acc[dt][0]);
                    acc[dt][1] = fmaf((float)pv1, p_deq0, acc[dt][1]);
                    acc[dt][2] = fmaf((float)pv2, p_deq1, acc[dt][2]);
                    acc[dt][3] = fmaf((float)pv3, p_deq1, acc[dt][3]);
                }
            } else {
                float p0[8], p1[8];
#pragma unroll
                for (int nt = 0; nt < 4; ++nt) {
                    p0[2 * nt + 0] = (sc[nt][0].f != -INFINITY) ? attn_exp2(sc[nt][0].f - nm0) : 0.0f;
                    p0[2 * nt + 1] = (sc[nt][1].f != -INFINITY) ? attn_exp2(sc[nt][1].f - nm0) : 0.0f;
                    p1[2 * nt + 0] = (sc[nt][2].f != -INFINITY) ? attn_exp2(sc[nt][2].f - nm1) : 0.0f;
                    p1[2 * nt + 1] = (sc[nt][3].f != -INFINITY) ? attn_exp2(sc[nt][3].f - nm1) : 0.0f;
                    tl0 += p0[2 * nt + 0] + p0[2 * nt + 1];
                    tl1 += p1[2 * nt + 0] + p1[2 * nt + 1];
                }
                tl0 += __shfl_xor_sync(0xFFFFFFFFu, tl0, 1);
                tl0 += __shfl_xor_sync(0xFFFFFFFFu, tl0, 2);
                tl1 += __shfl_xor_sync(0xFFFFFFFFu, tl1, 1);
                tl1 += __shfl_xor_sync(0xFFFFFFFFu, tl1, 2);
                l0 = fmaf(l0, a0, tl0); l1 = fmaf(l1, a1, tl1);
                m0 = nm0; m1 = nm1;
                const uint32_t pr0 = attn_pack_e4m3x4(p0[0] * kPScale, p0[1] * kPScale, p0[2] * kPScale, p0[3] * kPScale);
                const uint32_t pr1 = attn_pack_e4m3x4(p1[0] * kPScale, p1[1] * kPScale, p1[2] * kPScale, p1[3] * kPScale);
                const uint32_t pr2 = attn_pack_e4m3x4(p0[4] * kPScale, p0[5] * kPScale, p0[6] * kPScale, p0[7] * kPScale);
                const uint32_t pr3 = attn_pack_e4m3x4(p1[4] * kPScale, p1[5] * kPScale, p1[6] * kPScale, p1[7] * kPScale);
#pragma unroll
                for (int dt = 0; dt < kDt; ++dt) {
                    const int d_row = d_base + dt * 8 + gid;
                    const uint32_t vb0 = *reinterpret_cast<const uint32_t*>(&sm->kv.sVT[d_row][attn_svt_swz_w(d_row, w0) << 2]);
                    const uint32_t vb1 = *reinterpret_cast<const uint32_t*>(&sm->kv.sVT[d_row][attn_svt_swz_w(d_row, w1) << 2]);
                    cu_mma_m16n8k32_e4m3(acc[dt][0], acc[dt][1], acc[dt][2], acc[dt][3],
                                         pr0, pr1, pr2, pr3, vb0, vb1,
                                         acc[dt][0], acc[dt][1], acc[dt][2], acc[dt][3]);
                }
            }
        }
        __syncthreads();
    }

    /* Merge wy=1 into wy=0 using the now-dead sK/sVT union, then write O or natural-log partials. */
    if (wy == 1) {
#pragma unroll
        for (int dt = 0; dt < kDt; ++dt) {
            sm->merge.acc[gid][d_base + dt * 8 + 2 * tid_g + 0]     = acc[dt][0];
            sm->merge.acc[gid][d_base + dt * 8 + 2 * tid_g + 1]     = acc[dt][1];
            sm->merge.acc[gid + 8][d_base + dt * 8 + 2 * tid_g + 0] = acc[dt][2];
            sm->merge.acc[gid + 8][d_base + dt * 8 + 2 * tid_g + 1] = acc[dt][3];
        }
        if (wx == 0 && tid_g == 0) {
            sm->merge.m[gid]     = m0;
            sm->merge.l[gid]     = l0;
            sm->merge.m[gid + 8] = m1;
            sm->merge.l[gid + 8] = l1;
        }
    }
    __syncthreads();
    pdl_launch_dependents();

    if (wy == 0) {
        const float om0 = sm->merge.m[gid],     ol0 = sm->merge.l[gid];
        const float om1 = sm->merge.m[gid + 8], ol1 = sm->merge.l[gid + 8];
        const float fm0 = fmaxf(m0, om0), fm1 = fmaxf(m1, om1);
        const float w0a = (m0  > -INFINITY) ? ((fm0 > m0)  ? attn_exp2(m0  - fm0) : 1.0f) : 0.0f;
        const float w0b = (om0 > -INFINITY) ? ((fm0 > om0) ? attn_exp2(om0 - fm0) : 1.0f) : 0.0f;
        const float w1a = (m1  > -INFINITY) ? ((fm1 > m1)  ? attn_exp2(m1  - fm1) : 1.0f) : 0.0f;
        const float w1b = (om1 > -INFINITY) ? ((fm1 > om1) ? attn_exp2(om1 - fm1) : 1.0f) : 0.0f;
        const float fl0 = l0 * w0a + ol0 * w0b;
        const float fl1 = l1 * w1a + ol1 * w1b;
        const float v_post = (FORM == KV_FP8) ? (vds / kPScale) : 1.0f;

        if (num_splits == 1) {
            const float inv0 = (fl0 > 0.0f) ? (v_post / fl0) : 0.0f;
            const float inv1 = (fl1 > 0.0f) ? (v_post / fl1) : 0.0f;
            if (valid_r0) {
                uint16_t* op = out + (int64_t)tok * o_rs + (int64_t)(h0 + gid) * o_hs + d_base;
#pragma unroll
                for (int dt = 0; dt < kDt; ++dt) {
                    const int c = d_base + dt * 8 + 2 * tid_g;
                    op[dt * 8 + 2 * tid_g + 0] = f32_to_bf16((acc[dt][0] * w0a + sm->merge.acc[gid][c + 0] * w0b) * inv0);
                    op[dt * 8 + 2 * tid_g + 1] = f32_to_bf16((acc[dt][1] * w0a + sm->merge.acc[gid][c + 1] * w0b) * inv0);
                }
            }
            if (valid_r1) {
                uint16_t* op = out + (int64_t)tok * o_rs + (int64_t)(h0 + gid + 8) * o_hs + d_base;
#pragma unroll
                for (int dt = 0; dt < kDt; ++dt) {
                    const int c = d_base + dt * 8 + 2 * tid_g;
                    op[dt * 8 + 2 * tid_g + 0] = f32_to_bf16((acc[dt][2] * w1a + sm->merge.acc[gid + 8][c + 0] * w1b) * inv1);
                    op[dt * 8 + 2 * tid_g + 1] = f32_to_bf16((acc[dt][3] * w1a + sm->merge.acc[gid + 8][c + 1] * w1b) * inv1);
                }
            }
        } else {
            if (valid_r0) {
                const int64_t unit_h = (int64_t)tok * q_heads + (h0 + gid);
                float* pp = partials + (unit_h * num_splits + split_id) * part_stride;
#pragma unroll
                for (int dt = 0; dt < kDt; ++dt) {
                    const int c = d_base + dt * 8 + 2 * tid_g;
                    pp[c + 0] = (acc[dt][0] * w0a + sm->merge.acc[gid][c + 0] * w0b) * v_post;
                    pp[c + 1] = (acc[dt][1] * w0a + sm->merge.acc[gid][c + 1] * w0b) * v_post;
                }
                if (wx == 0 && tid_g == 0) {
                    pp[HD]     = (fm0 > -INFINITY) ? (fm0 * kLn2) : -INFINITY;
                    pp[HD + 1] = fl0;
                }
            }
            if (valid_r1) {
                const int64_t unit_h = (int64_t)tok * q_heads + (h0 + gid + 8);
                float* pp = partials + (unit_h * num_splits + split_id) * part_stride;
#pragma unroll
                for (int dt = 0; dt < kDt; ++dt) {
                    const int c = d_base + dt * 8 + 2 * tid_g;
                    pp[c + 0] = (acc[dt][2] * w1a + sm->merge.acc[gid + 8][c + 0] * w1b) * v_post;
                    pp[c + 1] = (acc[dt][3] * w1a + sm->merge.acc[gid + 8][c + 1] * w1b) * v_post;
                }
                if (wx == 0 && tid_g == 0) {
                    pp[HD]     = (fm1 > -INFINITY) ? (fm1 * kLn2) : -INFINITY;
                    pp[HD + 1] = fl1;
                }
            }
        }
    }
#endif
}

/* ================================================================== 2. FlashAttention-2 Prefill
 * BF16 Tensor Core FlashAttention-2 (sm_80+, mma.sync.m16n8k16.f32.bf16.bf16.f32):
 *   - BM = 64 query rows (4 warps = 128 threads, 16 rows/warp), BN = 32 KV rows per tile.
 *   - Grid: (max_q_tiles, n_seq, q_heads).
 *   - Transposed sVT[HD][36] makes V loading conflict-free 32-bit loads.
 *   - Register-resident online softmax (2 XOR shuffles per row, 0 smem). */
template <int HD, int FORM>
__global__ __launch_bounds__(128, 2) void attn_paged_flash_prefill_kernel(
    const uint16_t* __restrict__ q, const void* __restrict__ kv,
    const int32_t* __restrict__ bt, const int32_t* __restrict__ su,
    const float* __restrict__ kdes, const float* __restrict__ vdes,
    const int32_t* __restrict__ cus, uint16_t* __restrict__ out,
    int rows, int q_heads, int kv_heads, int gqa, int block_size,
    int causal, int window, float scale, int n_seq, int q_len, int64_t jcap,
    int64_t q_rs, int64_t q_hs, int64_t o_rs, int64_t o_hs,
    int64_t bt_rs, int64_t bt_cs, int64_t sb, int64_t sh, int64_t so) {
    constexpr int kBM = 64;
    constexpr int kBN = 32;
    constexpr int kKt = HD / 16;  /* 4 for HD=64, 8 for HD=128 */
    constexpr int kDt = HD / 8;   /* 8 for HD=64, 16 for HD=128 */

    const int q_tile = (int)blockIdx.x;
    const int s      = (int)blockIdx.y;
    const int h      = (int)blockIdx.z;
    const int kh     = h / gqa;
    if (s >= n_seq || h >= q_heads) return;

    const int slo    = cus ? cus[s] : (s * q_len);
    const int shi    = cus ? cus[s + 1] : (slo + q_len);
    const int qlen_s = shi - slo;
    const int q0     = q_tile * kBM;
    if (qlen_s <= 0 || q0 >= qlen_s) return;

    const int tid   = (int)threadIdx.x;
    const int warp  = tid >> 5;
    const int lane  = tid & 31;
    const int gid   = lane >> 2;  /* 0..7 */
    const int tid_g = lane & 3;   /* 0..3 */

    const int64_t ctx = (int64_t)su[s];
    const int r0 = q0 + warp * 16 + gid;
    const int r1 = r0 + 8;
    const bool valid_r0 = (r0 < qlen_s) && (slo + r0 < rows);
    const bool valid_r1 = (r1 < qlen_s) && (slo + r1 < rows);
    const int64_t pos0 = ctx - qlen_s + r0;
    const int64_t pos1 = ctx - qlen_s + r1;

    const int q_end = (q0 + kBM < qlen_s) ? (q0 + kBM) : qlen_s;
    const int64_t blk_min_pos = ctx - qlen_s + q0;
    const int64_t blk_max_pos = ctx - qlen_s + (q_end - 1);

    int64_t blk_jlo = 0;
    int64_t blk_jhi = (ctx < jcap) ? ctx : jcap;
    if (causal && blk_max_pos + 1 < blk_jhi) blk_jhi = blk_max_pos + 1;
    if (window > 0) {
        const int64_t wlo = blk_min_pos - window + 1;
        if (wlo > blk_jlo) blk_jlo = wlo;
        if (!causal) {
            const int64_t whi = blk_max_pos + window;
            if (whi < blk_jhi) blk_jhi = whi;
        }
    }

    if (blk_jhi <= blk_jlo) {
        if (valid_r0) {
            uint16_t* op = out + (int64_t)(slo + r0) * o_rs + (int64_t)h * o_hs;
            #pragma unroll
            for (int dt = 0; dt < kDt; ++dt) {
                op[dt * 8 + 2 * tid_g + 0] = 0;
                op[dt * 8 + 2 * tid_g + 1] = 0;
            }
        }
        if (valid_r1) {
            uint16_t* op = out + (int64_t)(slo + r1) * o_rs + (int64_t)h * o_hs;
            #pragma unroll
            for (int dt = 0; dt < kDt; ++dt) {
                op[dt * 8 + 2 * tid_g + 0] = 0;
                op[dt * 8 + 2 * tid_g + 1] = 0;
            }
        }
        return;
    }

    /* Load warp's 16xHD Q tile into MMA A-fragment registers once. */
    uint32_t q_frag[kKt][4];
    const uint16_t* qp0 = valid_r0 ? (q + (int64_t)(slo + r0) * q_rs + (int64_t)h * q_hs) : nullptr;
    const uint16_t* qp1 = valid_r1 ? (q + (int64_t)(slo + r1) * q_rs + (int64_t)h * q_hs) : nullptr;
    #pragma unroll
    for (int kt = 0; kt < kKt; ++kt) {
        const int d0 = kt * 16 + 2 * tid_g;
        const int d1 = d0 + 8;
        q_frag[kt][0] = qp0 ? *reinterpret_cast<const uint32_t*>(qp0 + d0) : 0u;
        q_frag[kt][1] = qp1 ? *reinterpret_cast<const uint32_t*>(qp1 + d0) : 0u;
        q_frag[kt][2] = qp0 ? *reinterpret_cast<const uint32_t*>(qp0 + d1) : 0u;
        q_frag[kt][3] = qp1 ? *reinterpret_cast<const uint32_t*>(qp1 + d1) : 0u;
    }

    float acc[kDt][4];
    #pragma unroll
    for (int dt = 0; dt < kDt; ++dt) {
        acc[dt][0] = 0.0f; acc[dt][1] = 0.0f;
        acc[dt][2] = 0.0f; acc[dt][3] = 0.0f;
    }
    float m0 = -INFINITY, l0 = 0.0f;
    float m1 = -INFINITY, l1 = 0.0f;

    __shared__ __align__(16) uint16_t sK[kBN][HD + 8];
    __shared__ __align__(16) uint16_t sVT[HD][kBN + 2]; /* 34 u16 = 17 dwords (odd -> 0 bank conflicts) */
    __shared__ uint8_t sValid[kBN];

    const float kds = (FORM != KV_I8 && kdes) ? kdes[(int64_t)s * kv_heads + kh] : 1.0f;
    const float vds = (FORM != KV_I8 && vdes) ? vdes[(int64_t)s * kv_heads + kh] : 1.0f;
    const float scale_eff  = (FORM != KV_I8) ? (scale * kds) : scale;
    const float scale_log2 = scale_eff * kLog2e;
    const int64_t bt_row = (int64_t)s * bt_rs;
    const int64_t kv_h   = (int64_t)kh * sh;
    const uint8_t* kv_bytes = reinterpret_cast<const uint8_t*>(kv);

    constexpr int kTpk = HD / 8;         /* threads per key: 8 for HD=64, 16 for HD=128 */
    constexpr int kKpb = 128 / kTpk;     /* keys per load pass: 16 for HD=64, 8 for HD=128 */
    const int k_local = tid / kTpk;
    const int d8      = (tid % kTpk) * 8;
    const int k_src_lane = (lane / kTpk) * kTpk;
    const uint32_t ubs = (uint32_t)block_size;

    for (int64_t j0 = blk_jlo; j0 < blk_jhi; j0 += kBN) {
        /* Stage kBN keys of K into sK[k][d] and V transposed into sVT[d][k]. */
        bool local_all_valid = true;
        bool local_bad_v = false;
        #pragma unroll
        for (int kb = 0; kb < kBN; kb += kKpb) {
            const int k = kb + k_local;
            const int64_t j = j0 + k;
            int blk = -1;
            int off_in_blk = 0;
            if (d8 == 0 && j < blk_jhi) {
                const uint32_t uj = (uint32_t)j;
                const uint32_t bi = uj / ubs;
                off_in_blk = (int)(uj - bi * ubs);
                blk = bt[bt_row + (int64_t)bi * bt_cs];
            }
            blk        = __shfl_sync(0xFFFFFFFFu, blk, k_src_lane);
            off_in_blk = __shfl_sync(0xFFFFFFFFu, off_in_blk, k_src_lane);
            if (d8 == 0) sValid[k] = (blk >= 0) ? 1u : 0u;
            if (blk < 0) local_all_valid = false;

            if (blk >= 0) {
                const int64_t row_base = (int64_t)blk * sb + kv_h + (int64_t)off_in_blk * so;
                if constexpr (FORM == KV_BF16) {
                    const uint16_t* kp = reinterpret_cast<const uint16_t*>(kv_bytes) + row_base + d8;
                    const uint16_t* vp = kp + HD;
                    uint4 kv4 = *reinterpret_cast<const uint4*>(kp);
                    *reinterpret_cast<uint4*>(&sK[k][d8]) = kv4;
                    uint4 vv4 = *reinterpret_cast<const uint4*>(vp);
                    const uint32_t vw[4] = { vv4.x, vv4.y, vv4.z, vv4.w };
                    #pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        const uint16_t v0 = (uint16_t)(vw[i] & 0xFFFFu);
                        const uint16_t v1 = (uint16_t)(vw[i] >> 16);
                        if (((v0 & 0x7F80u) == 0x7F80u) || ((v1 & 0x7F80u) == 0x7F80u)) local_bad_v = true;
                        sVT[d8 + 2 * i + 0][k] = v0;
                        sVT[d8 + 2 * i + 1][k] = v1;
                    }
                } else if constexpr (FORM == KV_FP8) {
                    const uint2 ku = *reinterpret_cast<const uint2*>(kv_bytes + row_base + d8);
                    const uint2 vu = *reinterpret_cast<const uint2*>(kv_bytes + row_base + HD + d8);
                    const uint32_t kw[2] = { ku.x, ku.y }, vw[2] = { vu.x, vu.y };
                    #pragma unroll
                    for (int w = 0; w < 2; ++w) {
                        float f0, f1, f2, f3;
                        attn_e4m3x2_to_f32((uint16_t)(kw[w] & 0xFFFFu), f0, f1);
                        attn_e4m3x2_to_f32((uint16_t)(kw[w] >> 16),     f2, f3);
                        *reinterpret_cast<uint32_t*>(&sK[k][d8 + w * 4 + 0]) = pack_bf16x2(f0, f1);
                        *reinterpret_cast<uint32_t*>(&sK[k][d8 + w * 4 + 2]) = pack_bf16x2(f2, f3);
                        attn_e4m3x2_to_f32((uint16_t)(vw[w] & 0xFFFFu), f0, f1);
                        attn_e4m3x2_to_f32((uint16_t)(vw[w] >> 16),     f2, f3);
                        if (!isfinite(f0) || !isfinite(f1) || !isfinite(f2) || !isfinite(f3)) local_bad_v = true;
                        sVT[d8 + w * 4 + 0][k] = f32_to_bf16(f0);
                        sVT[d8 + w * 4 + 1][k] = f32_to_bf16(f1);
                        sVT[d8 + w * 4 + 2][k] = f32_to_bf16(f2);
                        sVT[d8 + w * 4 + 3][k] = f32_to_bf16(f3);
                    }
                } else {
                    const uint32_t sw_pk = *reinterpret_cast<const uint32_t*>(kv_bytes + row_base + 2 * HD);
                    const float ks = f16_to_f32((uint16_t)(sw_pk & 0xFFFFu));
                    const float vs = f16_to_f32((uint16_t)(sw_pk >> 16));
                    if (!isfinite(vs)) local_bad_v = true;
                    const uint32_t k0 = *reinterpret_cast<const uint32_t*>(kv_bytes + row_base + d8);
                    const uint32_t k1 = *reinterpret_cast<const uint32_t*>(kv_bytes + row_base + d8 + 4);
                    const uint32_t v0 = *reinterpret_cast<const uint32_t*>(kv_bytes + row_base + HD + d8);
                    const uint32_t v1 = *reinterpret_cast<const uint32_t*>(kv_bytes + row_base + HD + d8 + 4);
                    const uint32_t kw[2] = { k0, k1 }, vw[2] = { v0, v1 };
                    #pragma unroll
                    for (int w = 0; w < 2; ++w) {
                        *reinterpret_cast<uint32_t*>(&sK[k][d8 + w * 4 + 0]) = pack_bf16x2(
                            (float)(int8_t)((kw[w] >>  0) & 0xFFu) * ks,
                            (float)(int8_t)((kw[w] >>  8) & 0xFFu) * ks);
                        *reinterpret_cast<uint32_t*>(&sK[k][d8 + w * 4 + 2]) = pack_bf16x2(
                            (float)(int8_t)((kw[w] >> 16) & 0xFFu) * ks,
                            (float)(int8_t)((kw[w] >> 24) & 0xFFu) * ks);
                        #pragma unroll
                        for (int b = 0; b < 4; ++b)
                            sVT[d8 + w * 4 + b][k] = f32_to_bf16((float)(int8_t)((vw[w] >> (8 * b)) & 0xFFu) * vs);
                    }
                }
            } else {
                *reinterpret_cast<uint4*>(&sK[k][d8]) = make_uint4(0u, 0u, 0u, 0u);
                #pragma unroll
                for (int i = 0; i < 8; ++i) sVT[d8 + i][k] = 0;
            }
        }
        const bool tile_all_valid =
            __syncthreads_and(local_all_valid) &&
            (!causal || (j0 + kBN - 1 <= blk_min_pos)) &&
            (window <= 0 || (j0 >= blk_max_pos - window + 1 &&
                             (causal || j0 + kBN - 1 < blk_min_pos + window)));
        const bool bad_v = __syncthreads_or(local_bad_v) && !tile_all_valid;

        /* S = Q @ K^T (16x32 per warp = 4x m16n8 tiles). */
        float sc[4][4];
        #pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            sc[nt][0] = 0.0f; sc[nt][1] = 0.0f;
            sc[nt][2] = 0.0f; sc[nt][3] = 0.0f;
        }
        #pragma unroll
        for (int kt = 0; kt < kKt; ++kt) {
            const int d0 = kt * 16 + 2 * tid_g;
            const int d1 = d0 + 8;
            #pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                const int k_row = nt * 8 + gid;
                const uint32_t kb0 = *reinterpret_cast<const uint32_t*>(&sK[k_row][d0]);
                const uint32_t kb1 = *reinterpret_cast<const uint32_t*>(&sK[k_row][d1]);
                cu_mma_m16n8k16_bf16(
                    sc[nt][0], sc[nt][1], sc[nt][2], sc[nt][3],
                    q_frag[kt][0], q_frag[kt][1], q_frag[kt][2], q_frag[kt][3],
                    kb0, kb1,
                    sc[nt][0], sc[nt][1], sc[nt][2], sc[nt][3]);
            }
        }

        /* Apply log2-scale + fast interior / exact boundary causal/window/unmapped-block mask. */
        float tm0 = -INFINITY, tm1 = -INFINITY;
        if (tile_all_valid) {
            #pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                sc[nt][0] *= scale_log2;
                sc[nt][1] *= scale_log2;
                sc[nt][2] *= scale_log2;
                sc[nt][3] *= scale_log2;
                tm0 = fmaxf(tm0, fmaxf(sc[nt][0], sc[nt][1]));
                tm1 = fmaxf(tm1, fmaxf(sc[nt][2], sc[nt][3]));
            }
        } else {
            #pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                const int k0 = nt * 8 + 2 * tid_g;
                const int k1 = k0 + 1;
                const int64_t j_a = j0 + k0;
                const int64_t j_b = j0 + k1;
                const bool v_a = (sValid[k0] != 0u);
                const bool v_b = (sValid[k1] != 0u);

                auto ok_fn = [&](bool v, int64_t j, int64_t pos) -> bool {
                    if (!v) return false;
                    if (causal && j > pos) return false;
                    if (window > 0) {
                        if (j < pos - window + 1) return false;
                        if (!causal && j >= pos + window) return false;
                    }
                    return true;
                };
                sc[nt][0] = ok_fn(v_a, j_a, pos0) ? (sc[nt][0] * scale_log2) : -INFINITY;
                sc[nt][1] = ok_fn(v_b, j_b, pos0) ? (sc[nt][1] * scale_log2) : -INFINITY;
                sc[nt][2] = ok_fn(v_a, j_a, pos1) ? (sc[nt][2] * scale_log2) : -INFINITY;
                sc[nt][3] = ok_fn(v_b, j_b, pos1) ? (sc[nt][3] * scale_log2) : -INFINITY;

                tm0 = fmaxf(tm0, fmaxf(sc[nt][0], sc[nt][1]));
                tm1 = fmaxf(tm1, fmaxf(sc[nt][2], sc[nt][3]));
            }
        }

        /* 4-lane row max reduction (zero shared memory). */
        tm0 = fmaxf(tm0, __shfl_xor_sync(0xFFFFFFFFu, tm0, 1));
        tm0 = fmaxf(tm0, __shfl_xor_sync(0xFFFFFFFFu, tm0, 2));
        tm1 = fmaxf(tm1, __shfl_xor_sync(0xFFFFFFFFu, tm1, 1));
        tm1 = fmaxf(tm1, __shfl_xor_sync(0xFFFFFFFFu, tm1, 2));

        const float nm0 = fmaxf(m0, tm0);
        const float nm1 = fmaxf(m1, tm1);
        const float a0  = (m0 > -INFINITY) ? ((nm0 > m0) ? attn_exp2(m0 - nm0) : 1.0f) : 0.0f;
        const float a1  = (m1 > -INFINITY) ? ((nm1 > m1) ? attn_exp2(m1 - nm1) : 1.0f) : 0.0f;

        /* Rescale running O accumulator (skip when max unchanged). */
        if (a0 != 1.0f) {
            #pragma unroll
            for (int dt = 0; dt < kDt; ++dt) {
                acc[dt][0] *= a0;
                acc[dt][1] *= a0;
            }
        }
        if (a1 != 1.0f) {
            #pragma unroll
            for (int dt = 0; dt < kDt; ++dt) {
                acc[dt][2] *= a1;
                acc[dt][3] *= a1;
            }
        }

        /* Exponentiate P and reduce row sum across 4 lanes (1-inst hardware ex2.approx). */
        float tl0 = 0.0f, tl1 = 0.0f;
        uint32_t p_reg[2][4];
        if (tile_all_valid) {
            #pragma unroll
            for (int kp = 0; kp < 2; ++kp) {
                const int nt0 = 2 * kp;
                const int nt1 = nt0 + 1;
                const float p00 = attn_exp2(sc[nt0][0] - nm0);
                const float p01 = attn_exp2(sc[nt0][1] - nm0);
                const float p02 = attn_exp2(sc[nt0][2] - nm1);
                const float p03 = attn_exp2(sc[nt0][3] - nm1);
                const float p10 = attn_exp2(sc[nt1][0] - nm0);
                const float p11 = attn_exp2(sc[nt1][1] - nm0);
                const float p12 = attn_exp2(sc[nt1][2] - nm1);
                const float p13 = attn_exp2(sc[nt1][3] - nm1);
                tl0 += (p00 + p01) + (p10 + p11);
                tl1 += (p02 + p03) + (p12 + p13);
                p_reg[kp][0] = pack_bf16x2(p00, p01);
                p_reg[kp][1] = pack_bf16x2(p02, p03);
                p_reg[kp][2] = pack_bf16x2(p10, p11);
                p_reg[kp][3] = pack_bf16x2(p12, p13);
            }
        } else {
            #pragma unroll
            for (int kp = 0; kp < 2; ++kp) {
                const int nt0 = 2 * kp;
                const int nt1 = nt0 + 1;
                const float p00 = (sc[nt0][0] != -INFINITY) ? attn_exp2(sc[nt0][0] - nm0) : 0.0f;
                const float p01 = (sc[nt0][1] != -INFINITY) ? attn_exp2(sc[nt0][1] - nm0) : 0.0f;
                const float p02 = (sc[nt0][2] != -INFINITY) ? attn_exp2(sc[nt0][2] - nm1) : 0.0f;
                const float p03 = (sc[nt0][3] != -INFINITY) ? attn_exp2(sc[nt0][3] - nm1) : 0.0f;
                const float p10 = (sc[nt1][0] != -INFINITY) ? attn_exp2(sc[nt1][0] - nm0) : 0.0f;
                const float p11 = (sc[nt1][1] != -INFINITY) ? attn_exp2(sc[nt1][1] - nm0) : 0.0f;
                const float p12 = (sc[nt1][2] != -INFINITY) ? attn_exp2(sc[nt1][2] - nm1) : 0.0f;
                const float p13 = (sc[nt1][3] != -INFINITY) ? attn_exp2(sc[nt1][3] - nm1) : 0.0f;
                tl0 += (p00 + p01) + (p10 + p11);
                tl1 += (p02 + p03) + (p12 + p13);
                p_reg[kp][0] = pack_bf16x2(p00, p01);
                p_reg[kp][1] = pack_bf16x2(p02, p03);
                p_reg[kp][2] = pack_bf16x2(p10, p11);
                p_reg[kp][3] = pack_bf16x2(p12, p13);
            }
        }

        tl0 += __shfl_xor_sync(0xFFFFFFFFu, tl0, 1);
        tl0 += __shfl_xor_sync(0xFFFFFFFFu, tl0, 2);
        tl1 += __shfl_xor_sync(0xFFFFFFFFu, tl1, 1);
        tl1 += __shfl_xor_sync(0xFFFFFFFFu, tl1, 2);
        l0 = fmaf(l0, a0, tl0);
        l1 = fmaf(l1, a1, tl1);
        m0 = nm0;
        m1 = nm1;

        /* O += P @ V via Tensor Core MMA (guarded fallback only if masked tile has NaN/Inf V). */
        if (!bad_v) {
            #pragma unroll
            for (int kp = 0; kp < 2; ++kp) {
                const int k_off0 = kp * 16 + 2 * tid_g;
                const int k_off1 = k_off0 + 8;
                #pragma unroll
                for (int dt = 0; dt < kDt; ++dt) {
                    const int d_row = dt * 8 + gid;
                    const uint32_t vb0 = *reinterpret_cast<const uint32_t*>(&sVT[d_row][k_off0]);
                    const uint32_t vb1 = *reinterpret_cast<const uint32_t*>(&sVT[d_row][k_off1]);
                    cu_mma_m16n8k16_bf16(
                        acc[dt][0], acc[dt][1], acc[dt][2], acc[dt][3],
                        p_reg[kp][0], p_reg[kp][1], p_reg[kp][2], p_reg[kp][3],
                        vb0, vb1,
                        acc[dt][0], acc[dt][1], acc[dt][2], acc[dt][3]);
                }
            }
        } else {
            const int base_lane = gid * 4;
            auto ok_k = [&](int kk, int64_t pos) -> bool {
                if (sValid[kk] == 0u) return false;
                const int64_t j = j0 + kk;
                if (causal && j > pos) return false;
                if (window > 0) {
                    if (j < pos - window + 1) return false;
                    if (!causal && j >= pos + window) return false;
                }
                return true;
            };
            for (int kk = 0; kk < kBN; ++kk) {
                const int kp = kk >> 4;
                const int kl = kk & 15;
                const int src = base_lane + ((kl & 7) >> 1);
                const uint32_t pk0 = __shfl_sync(0xFFFFFFFFu, (kl < 8) ? p_reg[kp][0] : p_reg[kp][2], src);
                const uint32_t pk1 = __shfl_sync(0xFFFFFFFFu, (kl < 8) ? p_reg[kp][1] : p_reg[kp][3], src);
                const float pr0 = bf16_to_f32((uint16_t)((kl & 1) ? (pk0 >> 16) : (pk0 & 0xFFFFu)));
                const float pr1 = bf16_to_f32((uint16_t)((kl & 1) ? (pk1 >> 16) : (pk1 & 0xFFFFu)));
                const bool k0_ok = ok_k(kk, pos0);
                const bool k1_ok = ok_k(kk, pos1);
                if (k0_ok || k1_ok) {
                    #pragma unroll
                    for (int dt = 0; dt < kDt; ++dt) {
                        const int d0 = dt * 8 + 2 * tid_g;
                        const float vd0 = bf16_to_f32(sVT[d0][kk]);
                        const float vd1 = bf16_to_f32(sVT[d0 + 1][kk]);
                        if (k0_ok) { acc[dt][0] = fmaf(pr0, vd0, acc[dt][0]); acc[dt][1] = fmaf(pr0, vd1, acc[dt][1]); }
                        if (k1_ok) { acc[dt][2] = fmaf(pr1, vd0, acc[dt][2]); acc[dt][3] = fmaf(pr1, vd1, acc[dt][3]); }
                    }
                }
            }
        }
        __syncthreads();
    }

    const float inv0 = (l0 > 0.0f) ? (vds / l0) : 0.0f;
    const float inv1 = (l1 > 0.0f) ? (vds / l1) : 0.0f;
    if (valid_r0) {
        uint16_t* op = out + (int64_t)(slo + r0) * o_rs + (int64_t)h * o_hs;
        #pragma unroll
        for (int dt = 0; dt < kDt; ++dt) {
            op[dt * 8 + 2 * tid_g + 0] = f32_to_bf16(acc[dt][0] * inv0);
            op[dt * 8 + 2 * tid_g + 1] = f32_to_bf16(acc[dt][1] * inv0);
        }
    }
    if (valid_r1) {
        uint16_t* op = out + (int64_t)(slo + r1) * o_rs + (int64_t)h * o_hs;
        #pragma unroll
        for (int dt = 0; dt < kDt; ++dt) {
            op[dt * 8 + 2 * tid_g + 0] = f32_to_bf16(acc[dt][2] * inv1);
            op[dt * 8 + 2 * tid_g + 1] = f32_to_bf16(acc[dt][3] * inv1);
        }
    }
}

/* ================================================================== 2a. FP8 Tensor Core FA2 Prefill (sm_89+)
 * Native FP8 E4M3 Tensor Core FlashAttention-2 for KV_FP8 (sm_89+ Ada / Hopper / Blackwell):
 *   - Uses mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 for BOTH Q@K^T and P@V!
 *   - BM = 64 query rows (4 warps = 128 threads, 16 rows/warp), BN = 64 KV rows per tile (2x BF16!).
 *   - Zero K/V dequantization in inner loop (raw FP8 bytes copied to sK and k-permuted sVT!).
 *   - Q quantized per-row once at entry with exact dynamic scale folded into scale_log2.
 *   - P scaled by 448.0f into E4M3 with zero register shuffles via matching k-permutation on sVT. */
template <int HD>
__global__ __launch_bounds__(128, (HD >= 256 ? 2 : 3)) void attn_paged_flash_prefill_fp8_kernel(
    const uint16_t* __restrict__ q, const void* __restrict__ kv,
    const int32_t* __restrict__ bt, const int32_t* __restrict__ su,
    const float* __restrict__ kdes, const float* __restrict__ vdes,
    const int32_t* __restrict__ cus, uint16_t* __restrict__ out,
    int rows, int q_heads, int kv_heads, int gqa, int block_size,
    int causal, int window, float scale, int n_seq, int q_len, int64_t jcap,
    int64_t q_rs, int64_t q_hs, int64_t o_rs, int64_t o_hs,
    int64_t bt_rs, int64_t bt_cs, int64_t sb, int64_t sh, int64_t so) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    constexpr int kBM = 64;
    constexpr int kBN = 64;
    constexpr int kKt = HD / 32;  /* 2 for HD=64, 4 for HD=128, 8 for HD=256 */
    constexpr int kDt = HD / 8;   /* 8 for HD=64, 16 for HD=128, 32 for HD=256 */
    constexpr float kPScale = 448.0f;

    const int q_tile = (int)blockIdx.x;
    const int s      = (int)blockIdx.y;
    const int h      = (int)blockIdx.z;
    const int kh     = h / gqa;
    if (s >= n_seq || h >= q_heads) return;

    const int slo    = cus ? cus[s] : (s * q_len);
    const int shi    = cus ? cus[s + 1] : (slo + q_len);
    const int qlen_s = shi - slo;
    const int q0     = q_tile * kBM;
    if (qlen_s <= 0 || q0 >= qlen_s) return;

    const int tid   = (int)threadIdx.x;
    const int warp  = tid >> 5;
    const int lane  = tid & 31;
    const int gid   = lane >> 2;
    const int tid_g = lane & 3;

    const int64_t ctx = (int64_t)su[s];
    const int r0 = q0 + warp * 16 + gid;
    const int r1 = r0 + 8;
    const bool valid_r0 = (r0 < qlen_s) && (slo + r0 < rows);
    const bool valid_r1 = (r1 < qlen_s) && (slo + r1 < rows);
    const int64_t pos0 = ctx - qlen_s + r0;
    const int64_t pos1 = ctx - qlen_s + r1;

    const int q_end = (q0 + kBM < qlen_s) ? (q0 + kBM) : qlen_s;
    const int64_t blk_min_pos = ctx - qlen_s + q0;
    const int64_t blk_max_pos = ctx - qlen_s + (q_end - 1);

    int64_t blk_jlo = 0;
    int64_t blk_jhi = (ctx < jcap) ? ctx : jcap;
    if (causal && blk_max_pos + 1 < blk_jhi) blk_jhi = blk_max_pos + 1;
    if (window > 0) {
        const int64_t wlo = blk_min_pos - window + 1;
        if (wlo > blk_jlo) blk_jlo = wlo;
        if (!causal) {
            const int64_t whi = blk_max_pos + window;
            if (whi < blk_jhi) blk_jhi = whi;
        }
    }

    if (blk_jhi <= blk_jlo) {
        if (valid_r0) {
            uint16_t* op = out + (int64_t)(slo + r0) * o_rs + (int64_t)h * o_hs;
#pragma unroll
            for (int dt = 0; dt < kDt; ++dt) {
                op[dt * 8 + 2 * tid_g + 0] = 0;
                op[dt * 8 + 2 * tid_g + 1] = 0;
            }
        }
        if (valid_r1) {
            uint16_t* op = out + (int64_t)(slo + r1) * o_rs + (int64_t)h * o_hs;
#pragma unroll
            for (int dt = 0; dt < kDt; ++dt) {
                op[dt * 8 + 2 * tid_g + 0] = 0;
                op[dt * 8 + 2 * tid_g + 1] = 0;
            }
        }
        return;
    }

    /* 2-pass L1-cached per-row Q quantization into FP8 E4M3 MMA A-fragments (once per CTA). */
    const uint16_t* qp0 = valid_r0 ? (q + (int64_t)(slo + r0) * q_rs + (int64_t)h * q_hs) : nullptr;
    const uint16_t* qp1 = valid_r1 ? (q + (int64_t)(slo + r1) * q_rs + (int64_t)h * q_hs) : nullptr;
    float am0 = 0.0f, am1 = 0.0f;
#pragma unroll
    for (int kt = 0; kt < kKt; ++kt) {
        const int d0 = kt * 32 + 4 * tid_g;
        const int d1 = d0 + 16;
        if (qp0) {
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                am0 = fmaxf(am0, fabsf(bf16_to_f32(qp0[d0 + i])));
                am0 = fmaxf(am0, fabsf(bf16_to_f32(qp0[d1 + i])));
            }
        }
        if (qp1) {
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                am1 = fmaxf(am1, fabsf(bf16_to_f32(qp1[d0 + i])));
                am1 = fmaxf(am1, fabsf(bf16_to_f32(qp1[d1 + i])));
            }
        }
    }
    am0 = fmaxf(am0, __shfl_xor_sync(0xFFFFFFFFu, am0, 1));
    am0 = fmaxf(am0, __shfl_xor_sync(0xFFFFFFFFu, am0, 2));
    am1 = fmaxf(am1, __shfl_xor_sync(0xFFFFFFFFu, am1, 1));
    am1 = fmaxf(am1, __shfl_xor_sync(0xFFFFFFFFu, am1, 2));
    const float q_sc0 = (am0 > 0.0f) ? (am0 / 448.0f) : 1.0f;
    const float q_sc1 = (am1 > 0.0f) ? (am1 / 448.0f) : 1.0f;
    const float q_inv0 = 1.0f / q_sc0;
    const float q_inv1 = 1.0f / q_sc1;

    uint32_t q_frag[kKt][4];
#pragma unroll
    for (int kt = 0; kt < kKt; ++kt) {
        const int d0 = kt * 32 + 4 * tid_g;
        const int d1 = d0 + 16;
        if (qp0) {
            q_frag[kt][0] = attn_pack_e4m3x4(
                bf16_to_f32(qp0[d0 + 0]) * q_inv0, bf16_to_f32(qp0[d0 + 1]) * q_inv0,
                bf16_to_f32(qp0[d0 + 2]) * q_inv0, bf16_to_f32(qp0[d0 + 3]) * q_inv0);
            q_frag[kt][2] = attn_pack_e4m3x4(
                bf16_to_f32(qp0[d1 + 0]) * q_inv0, bf16_to_f32(qp0[d1 + 1]) * q_inv0,
                bf16_to_f32(qp0[d1 + 2]) * q_inv0, bf16_to_f32(qp0[d1 + 3]) * q_inv0);
        } else {
            q_frag[kt][0] = 0u; q_frag[kt][2] = 0u;
        }
        if (qp1) {
            q_frag[kt][1] = attn_pack_e4m3x4(
                bf16_to_f32(qp1[d0 + 0]) * q_inv1, bf16_to_f32(qp1[d0 + 1]) * q_inv1,
                bf16_to_f32(qp1[d0 + 2]) * q_inv1, bf16_to_f32(qp1[d0 + 3]) * q_inv1);
            q_frag[kt][3] = attn_pack_e4m3x4(
                bf16_to_f32(qp1[d1 + 0]) * q_inv1, bf16_to_f32(qp1[d1 + 1]) * q_inv1,
                bf16_to_f32(qp1[d1 + 2]) * q_inv1, bf16_to_f32(qp1[d1 + 3]) * q_inv1);
        } else {
            q_frag[kt][1] = 0u; q_frag[kt][3] = 0u;
        }
    }

    float acc[kDt][4];
#pragma unroll
    for (int dt = 0; dt < kDt; ++dt) {
        acc[dt][0] = 0.0f; acc[dt][1] = 0.0f;
        acc[dt][2] = 0.0f; acc[dt][3] = 0.0f;
    }
    float m0 = -INFINITY, l0 = 0.0f;
    float m1 = -INFINITY, l1 = 0.0f;

    __shared__ __align__(16) uint8_t sK[kBN][HD + 16];  /* +16B -> stride 4 mod 32 words -> 0 bank conflicts */
    __shared__ __align__(16) uint8_t sVT[HD][kBN];      /* swizzled via attn_svt_swz_w -> 0 R/W conflicts */
    __shared__ uint8_t sValid[kBN];

    const float kds = kdes ? kdes[(int64_t)s * kv_heads + kh] : 1.0f;
    const float vds = vdes ? vdes[(int64_t)s * kv_heads + kh] : 1.0f;
    const float scale_log2_r0 = (scale * kds) * q_sc0 * kLog2e;
    const float scale_log2_r1 = (scale * kds) * q_sc1 * kLog2e;
    const int64_t bt_row = (int64_t)s * bt_rs;
    const int64_t kv_h   = (int64_t)kh * sh;
    const uint8_t* kv_bytes = reinterpret_cast<const uint8_t*>(kv);

    const int lane_k = lane >> 3;          /* 0..3 -> 4 keys forming 1 packed sVT word */
    const int lane_d = lane & 7;           /* 0..7 -> 32B coalesced sector per key */
    const int k_src_lane = lane_k << 3;
    const uint32_t sel01 = 0x0040u + (uint32_t)lane_k * 0x0011u;
    const uint32_t ubs = (uint32_t)block_size;

    for (int64_t j0 = blk_jlo; j0 < blk_jhi; j0 += kBN) {
        bool local_all_valid = true;
        bool local_bad_v = false;
#pragma unroll
        for (int wp = 0; wp < 4; ++wp) {
            const int w = wp * 4 + warp;
            const int k = attn_v_inv_perm_k(w, lane_k);
            const int64_t j = j0 + k;
            int blk = -1;
            int off_in_blk = 0;
            if (lane_d == 0 && j < blk_jhi) {
                const uint32_t uj = (uint32_t)j;
                const uint32_t bi = uj / ubs;
                off_in_blk = (int)(uj - bi * ubs);
                blk = bt[bt_row + (int64_t)bi * bt_cs];
            }
            blk        = __shfl_sync(0xFFFFFFFFu, blk, k_src_lane);
            off_in_blk = __shfl_sync(0xFFFFFFFFu, off_in_blk, k_src_lane);
            if (lane_d == 0) sValid[k] = (blk >= 0) ? 1u : 0u;
            if (blk < 0) local_all_valid = false;
            const int64_t row_base = (blk >= 0) ? ((int64_t)blk * sb + kv_h + (int64_t)off_in_blk * so) : 0;

#pragma unroll
            for (int d_chunk = 0; d_chunk < HD; d_chunk += 32) {
                const int d4 = d_chunk + lane_d * 4;
                uint32_t kw = 0u, vw = 0u;
                if (blk >= 0) {
                    kw = *reinterpret_cast<const uint32_t*>(kv_bytes + row_base + d4);
                    vw = *reinterpret_cast<const uint32_t*>(kv_bytes + row_base + HD + d4);
                    if (attn_has_e4m3_nan4(vw)) local_bad_v = true;
                }
                *reinterpret_cast<uint32_t*>(&sK[k][d4]) = kw;
                const uint32_t v0 = __shfl_sync(0xFFFFFFFFu, vw, lane_d +  0);
                const uint32_t v1 = __shfl_sync(0xFFFFFFFFu, vw, lane_d +  8);
                const uint32_t v2 = __shfl_sync(0xFFFFFFFFu, vw, lane_d + 16);
                const uint32_t v3 = __shfl_sync(0xFFFFFFFFu, vw, lane_d + 24);
                const uint32_t vt = __byte_perm(__byte_perm(v0, v1, sel01),
                                                __byte_perm(v2, v3, sel01), 0x5410u);
                const int d_row = d_chunk + lane_d * 4 + lane_k;
                *reinterpret_cast<uint32_t*>(&sVT[d_row][attn_svt_swz_w(d_row, w) << 2]) = vt;
            }
        }
        const bool tile_all_valid =
            __syncthreads_and(local_all_valid) &&
            (!causal || (j0 + kBN - 1 <= blk_min_pos)) &&
            (window <= 0 || (j0 >= blk_max_pos - window + 1 &&
                             (causal || j0 + kBN - 1 < blk_min_pos + window)));
        const bool bad_v = __syncthreads_or(local_bad_v) && !tile_all_valid;

        /* S = Q @ K^T (16x64 per warp = 8x m16n8k32.e4m3 tiles). */
        float sc[8][4];
#pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            sc[nt][0] = 0.0f; sc[nt][1] = 0.0f;
            sc[nt][2] = 0.0f; sc[nt][3] = 0.0f;
        }
#pragma unroll
        for (int kt = 0; kt < kKt; ++kt) {
            const int d0 = kt * 32 + 4 * tid_g;
            const int d1 = d0 + 16;
#pragma unroll
            for (int nt = 0; nt < 8; ++nt) {
                const int k_row = nt * 8 + gid;
                const uint32_t kb0 = *reinterpret_cast<const uint32_t*>(&sK[k_row][d0]);
                const uint32_t kb1 = *reinterpret_cast<const uint32_t*>(&sK[k_row][d1]);
                cu_mma_m16n8k32_e4m3(
                    sc[nt][0], sc[nt][1], sc[nt][2], sc[nt][3],
                    q_frag[kt][0], q_frag[kt][1], q_frag[kt][2], q_frag[kt][3],
                    kb0, kb1,
                    sc[nt][0], sc[nt][1], sc[nt][2], sc[nt][3]);
            }
        }

        /* Apply log2-scale + mask and compute tile row max. */
        float tm0 = -INFINITY, tm1 = -INFINITY;
        if (tile_all_valid) {
#pragma unroll
            for (int nt = 0; nt < 8; ++nt) {
                sc[nt][0] *= scale_log2_r0;
                sc[nt][1] *= scale_log2_r0;
                sc[nt][2] *= scale_log2_r1;
                sc[nt][3] *= scale_log2_r1;
                tm0 = fmaxf(tm0, fmaxf(sc[nt][0], sc[nt][1]));
                tm1 = fmaxf(tm1, fmaxf(sc[nt][2], sc[nt][3]));
            }
        } else {
#pragma unroll
            for (int nt = 0; nt < 8; ++nt) {
                const int k0 = nt * 8 + 2 * tid_g;
                const int k1 = k0 + 1;
                const int64_t j_a = j0 + k0;
                const int64_t j_b = j0 + k1;
                const bool v_a = (sValid[k0] != 0u);
                const bool v_b = (sValid[k1] != 0u);
                auto ok_fn = [&](bool v, int64_t j, int64_t pos) -> bool {
                    if (!v) return false;
                    if (causal && j > pos) return false;
                    if (window > 0) {
                        if (j < pos - window + 1) return false;
                        if (!causal && j >= pos + window) return false;
                    }
                    return true;
                };
                sc[nt][0] = ok_fn(v_a, j_a, pos0) ? (sc[nt][0] * scale_log2_r0) : -INFINITY;
                sc[nt][1] = ok_fn(v_b, j_b, pos0) ? (sc[nt][1] * scale_log2_r0) : -INFINITY;
                sc[nt][2] = ok_fn(v_a, j_a, pos1) ? (sc[nt][2] * scale_log2_r1) : -INFINITY;
                sc[nt][3] = ok_fn(v_b, j_b, pos1) ? (sc[nt][3] * scale_log2_r1) : -INFINITY;
                tm0 = fmaxf(tm0, fmaxf(sc[nt][0], sc[nt][1]));
                tm1 = fmaxf(tm1, fmaxf(sc[nt][2], sc[nt][3]));
            }
        }

        tm0 = fmaxf(tm0, __shfl_xor_sync(0xFFFFFFFFu, tm0, 1));
        tm0 = fmaxf(tm0, __shfl_xor_sync(0xFFFFFFFFu, tm0, 2));
        tm1 = fmaxf(tm1, __shfl_xor_sync(0xFFFFFFFFu, tm1, 1));
        tm1 = fmaxf(tm1, __shfl_xor_sync(0xFFFFFFFFu, tm1, 2));

        const float nm0 = fmaxf(m0, tm0);
        const float nm1 = fmaxf(m1, tm1);
        const float a0  = (m0 > -INFINITY) ? ((nm0 > m0) ? attn_exp2(m0 - nm0) : 1.0f) : 0.0f;
        const float a1  = (m1 > -INFINITY) ? ((nm1 > m1) ? attn_exp2(m1 - nm1) : 1.0f) : 0.0f;

        if (a0 != 1.0f) {
#pragma unroll
            for (int dt = 0; dt < kDt; ++dt) { acc[dt][0] *= a0; acc[dt][1] *= a0; }
        }
        if (a1 != 1.0f) {
#pragma unroll
            for (int dt = 0; dt < kDt; ++dt) { acc[dt][2] *= a1; acc[dt][3] *= a1; }
        }

        /* Exponentiate P, reduce row sum, and pack directly into FP8 E4M3 MMA A-fragments
         * (zero register shuffles: sVT was written with the matching k-permutation!). */
        float tl0 = 0.0f, tl1 = 0.0f;
        uint32_t p_reg[2][4];
#pragma unroll
        for (int kp = 0; kp < 2; ++kp) {
            const int n0 = 4 * kp;
            float p0[8], p1[8];
#pragma unroll
            for (int q_i = 0; q_i < 4; ++q_i) {
                const int nt = n0 + q_i;
                if (tile_all_valid) {
                    p0[2 * q_i + 0] = attn_exp2(sc[nt][0] - nm0);
                    p0[2 * q_i + 1] = attn_exp2(sc[nt][1] - nm0);
                    p1[2 * q_i + 0] = attn_exp2(sc[nt][2] - nm1);
                    p1[2 * q_i + 1] = attn_exp2(sc[nt][3] - nm1);
                } else {
                    p0[2 * q_i + 0] = (sc[nt][0] != -INFINITY) ? attn_exp2(sc[nt][0] - nm0) : 0.0f;
                    p0[2 * q_i + 1] = (sc[nt][1] != -INFINITY) ? attn_exp2(sc[nt][1] - nm0) : 0.0f;
                    p1[2 * q_i + 0] = (sc[nt][2] != -INFINITY) ? attn_exp2(sc[nt][2] - nm1) : 0.0f;
                    p1[2 * q_i + 1] = (sc[nt][3] != -INFINITY) ? attn_exp2(sc[nt][3] - nm1) : 0.0f;
                }
                tl0 += p0[2 * q_i + 0] + p0[2 * q_i + 1];
                tl1 += p1[2 * q_i + 0] + p1[2 * q_i + 1];
            }
            p_reg[kp][0] = attn_pack_e4m3x4(p0[0] * kPScale, p0[1] * kPScale, p0[2] * kPScale, p0[3] * kPScale);
            p_reg[kp][1] = attn_pack_e4m3x4(p1[0] * kPScale, p1[1] * kPScale, p1[2] * kPScale, p1[3] * kPScale);
            p_reg[kp][2] = attn_pack_e4m3x4(p0[4] * kPScale, p0[5] * kPScale, p0[6] * kPScale, p0[7] * kPScale);
            p_reg[kp][3] = attn_pack_e4m3x4(p1[4] * kPScale, p1[5] * kPScale, p1[6] * kPScale, p1[7] * kPScale);
        }

        tl0 += __shfl_xor_sync(0xFFFFFFFFu, tl0, 1);
        tl0 += __shfl_xor_sync(0xFFFFFFFFu, tl0, 2);
        tl1 += __shfl_xor_sync(0xFFFFFFFFu, tl1, 1);
        tl1 += __shfl_xor_sync(0xFFFFFFFFu, tl1, 2);
        l0 = fmaf(l0, a0, tl0);
        l1 = fmaf(l1, a1, tl1);
        m0 = nm0;
        m1 = nm1;

        /* O += P @ V via FP8 Tensor Core MMA (guarded fallback only if masked tile has NaN V). */
        if (!bad_v) {
#pragma unroll
            for (int kp = 0; kp < 2; ++kp) {
                const int w0 = kp * 8 + tid_g;
                const int w1 = w0 + 4;
#pragma unroll
                for (int dt = 0; dt < kDt; ++dt) {
                    const int d_row = dt * 8 + gid;
                    const uint32_t vb0 = *reinterpret_cast<const uint32_t*>(&sVT[d_row][attn_svt_swz_w(d_row, w0) << 2]);
                    const uint32_t vb1 = *reinterpret_cast<const uint32_t*>(&sVT[d_row][attn_svt_swz_w(d_row, w1) << 2]);
                    cu_mma_m16n8k32_e4m3(
                        acc[dt][0], acc[dt][1], acc[dt][2], acc[dt][3],
                        p_reg[kp][0], p_reg[kp][1], p_reg[kp][2], p_reg[kp][3],
                        vb0, vb1,
                        acc[dt][0], acc[dt][1], acc[dt][2], acc[dt][3]);
                }
            }
        } else {
            const int base_lane = gid * 4;
            auto ok_k = [&](int kk, int64_t pos) -> bool {
                if (sValid[kk] == 0u) return false;
                const int64_t j = j0 + kk;
                if (causal && j > pos) return false;
                if (window > 0) {
                    if (j < pos - window + 1) return false;
                    if (!causal && j >= pos + window) return false;
                }
                return true;
            };
#pragma unroll
            for (int nt = 0; nt < 8; ++nt) {
                for (int kl = 0; kl < 8; ++kl) {
                    const int kk = nt * 8 + kl;
                    const int tg = kl >> 1;
                    const int p_odd = kl & 1;
                    const int src = base_lane + tg;
                    const float s_r0 = __shfl_sync(0xFFFFFFFFu, p_odd ? sc[nt][1] : sc[nt][0], src);
                    const float s_r1 = __shfl_sync(0xFFFFFFFFu, p_odd ? sc[nt][3] : sc[nt][2], src);
                    const bool k0_ok = ok_k(kk, pos0) && (s_r0 != -INFINITY);
                    const bool k1_ok = ok_k(kk, pos1) && (s_r1 != -INFINITY);
                    if (k0_ok || k1_ok) {
                        const float pr0 = k0_ok ? (attn_exp2(s_r0 - nm0) * kPScale) : 0.0f;
                        const float pr1 = k1_ok ? (attn_exp2(s_r1 - nm1) * kPScale) : 0.0f;
                        const int kperm = attn_fp8_v_perm(kk);
                        const int kw = kperm >> 2;
                        const int kb_byte = kperm & 3;
#pragma unroll
                        for (int dt = 0; dt < kDt; ++dt) {
                            const int d0 = dt * 8 + 2 * tid_g;
                            const int c0 = (attn_svt_swz_w(d0, kw) << 2) | kb_byte;
                            const int c1 = (attn_svt_swz_w(d0 + 1, kw) << 2) | kb_byte;
                            const uint16_t pair = (uint16_t)sVT[d0][c0] | ((uint16_t)sVT[d0 + 1][c1] << 8);
                            float vd0, vd1;
                            attn_e4m3x2_to_f32(pair, vd0, vd1);
                            if (k0_ok) { acc[dt][0] = fmaf(pr0, vd0, acc[dt][0]); acc[dt][1] = fmaf(pr0, vd1, acc[dt][1]); }
                            if (k1_ok) { acc[dt][2] = fmaf(pr1, vd0, acc[dt][2]); acc[dt][3] = fmaf(pr1, vd1, acc[dt][3]); }
                        }
                    }
                }
            }
        }
        __syncthreads();
    }

    const float inv0 = (l0 > 0.0f) ? (vds / (kPScale * l0)) : 0.0f;
    const float inv1 = (l1 > 0.0f) ? (vds / (kPScale * l1)) : 0.0f;
    if (valid_r0) {
        uint16_t* op = out + (int64_t)(slo + r0) * o_rs + (int64_t)h * o_hs;
#pragma unroll
        for (int dt = 0; dt < kDt; ++dt) {
            op[dt * 8 + 2 * tid_g + 0] = f32_to_bf16(acc[dt][0] * inv0);
            op[dt * 8 + 2 * tid_g + 1] = f32_to_bf16(acc[dt][1] * inv0);
        }
    }
    if (valid_r1) {
        uint16_t* op = out + (int64_t)(slo + r1) * o_rs + (int64_t)h * o_hs;
#pragma unroll
        for (int dt = 0; dt < kDt; ++dt) {
            op[dt * 8 + 2 * tid_g + 0] = f32_to_bf16(acc[dt][2] * inv1);
            op[dt * 8 + 2 * tid_g + 1] = f32_to_bf16(acc[dt][3] * inv1);
        }
    }
#endif
}

/* ================================================================== 2a-i8. INT8 TC FA2 Prefill (sm_80+)
 * Native INT8 Tensor Core FlashAttention-2 for KV_I8 (sm_80+ Ampere / Ada / Hopper / Blackwell):
 *   - Uses mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 for BOTH Q@K^T and P@V (2x BF16 peak!).
 *   - Zero K/V dequantization in inner loop (raw int8 bytes copied to sK and k-permuted sVT!).
 *   - Per-token V scale (vs) folded directly into P before 7-bit tile quantization (0..127), so
 *     masked NaN vs scales never enter the MMA (zero bad_v fallback, 0 B stack, 0 spills!).
 *   - Reversed dt/kp loop for P@V uses only 4 int32 accumulator regs instead of 4*kDt! */
template <int HD>
__global__ __launch_bounds__(128, (HD >= 256 ? 2 : 3)) void attn_paged_flash_prefill_i8_kernel(
    const uint16_t* __restrict__ q, const void* __restrict__ kv,
    const int32_t* __restrict__ bt, const int32_t* __restrict__ su,
    const int32_t* __restrict__ cus, uint16_t* __restrict__ out,
    int rows, int q_heads, int kv_heads, int gqa, int block_size,
    int causal, int window, float scale, int n_seq, int q_len, int64_t jcap,
    int64_t q_rs, int64_t q_hs, int64_t o_rs, int64_t o_hs,
    int64_t bt_rs, int64_t bt_cs, int64_t sb, int64_t sh, int64_t so) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    constexpr int kBM = 64;
    constexpr int kBN = 64;
    constexpr int kKt = HD / 32;  /* 2 (HD=64), 4 (HD=128), 8 (HD=256) */
    constexpr int kDt = HD / 8;   /* 8 (HD=64), 16 (HD=128), 32 (HD=256) */

    const int q_tile = (int)blockIdx.x;
    const int s      = (int)blockIdx.y;
    const int h      = (int)blockIdx.z;
    const int kh     = h / gqa;
    if (s >= n_seq || h >= q_heads) return;

    const int slo    = cus ? cus[s] : (s * q_len);
    const int shi    = cus ? cus[s + 1] : (slo + q_len);
    const int qlen_s = shi - slo;
    const int q0     = q_tile * kBM;
    if (qlen_s <= 0 || q0 >= qlen_s) return;

    const int tid   = (int)threadIdx.x;
    const int warp  = tid >> 5;
    const int lane  = tid & 31;
    const int gid   = lane >> 2;
    const int tid_g = lane & 3;

    const int64_t ctx = (int64_t)su[s];
    const int r0 = q0 + warp * 16 + gid;
    const int r1 = r0 + 8;
    const bool valid_r0 = (r0 < qlen_s) && (slo + r0 < rows);
    const bool valid_r1 = (r1 < qlen_s) && (slo + r1 < rows);
    const int64_t pos0 = ctx - qlen_s + r0;
    const int64_t pos1 = ctx - qlen_s + r1;

    const int q_end = (q0 + kBM < qlen_s) ? (q0 + kBM) : qlen_s;
    const int64_t blk_min_pos = ctx - qlen_s + q0;
    const int64_t blk_max_pos = ctx - qlen_s + (q_end - 1);

    int64_t blk_jlo = 0;
    int64_t blk_jhi = (ctx < jcap) ? ctx : jcap;
    if (causal && blk_max_pos + 1 < blk_jhi) blk_jhi = blk_max_pos + 1;
    if (window > 0) {
        const int64_t wlo = blk_min_pos - window + 1;
        if (wlo > blk_jlo) blk_jlo = wlo;
        if (!causal) {
            const int64_t whi = blk_max_pos + window;
            if (whi < blk_jhi) blk_jhi = whi;
        }
    }

    if (blk_jhi <= blk_jlo) {
        if (valid_r0) {
            uint16_t* op = out + (int64_t)(slo + r0) * o_rs + (int64_t)h * o_hs;
#pragma unroll
            for (int dt = 0; dt < kDt; ++dt) {
                op[dt * 8 + 2 * tid_g + 0] = 0;
                op[dt * 8 + 2 * tid_g + 1] = 0;
            }
        }
        if (valid_r1) {
            uint16_t* op = out + (int64_t)(slo + r1) * o_rs + (int64_t)h * o_hs;
#pragma unroll
            for (int dt = 0; dt < kDt; ++dt) {
                op[dt * 8 + 2 * tid_g + 0] = 0;
                op[dt * 8 + 2 * tid_g + 1] = 0;
            }
        }
        return;
    }

    /* 2-pass L1-cached per-row Q quantization to int8 [-127, 127]. */
    const uint16_t* qp0 = valid_r0 ? (q + (int64_t)(slo + r0) * q_rs + (int64_t)h * q_hs) : nullptr;
    const uint16_t* qp1 = valid_r1 ? (q + (int64_t)(slo + r1) * q_rs + (int64_t)h * q_hs) : nullptr;
    float am0 = 0.0f, am1 = 0.0f;
#pragma unroll
    for (int kt = 0; kt < kKt; ++kt) {
        const int d0 = kt * 32 + 4 * tid_g;
        const int d1 = d0 + 16;
        if (qp0) {
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                am0 = fmaxf(am0, fabsf(bf16_to_f32(qp0[d0 + i])));
                am0 = fmaxf(am0, fabsf(bf16_to_f32(qp0[d1 + i])));
            }
        }
        if (qp1) {
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                am1 = fmaxf(am1, fabsf(bf16_to_f32(qp1[d0 + i])));
                am1 = fmaxf(am1, fabsf(bf16_to_f32(qp1[d1 + i])));
            }
        }
    }
    am0 = fmaxf(am0, __shfl_xor_sync(0xFFFFFFFFu, am0, 1));
    am0 = fmaxf(am0, __shfl_xor_sync(0xFFFFFFFFu, am0, 2));
    am1 = fmaxf(am1, __shfl_xor_sync(0xFFFFFFFFu, am1, 1));
    am1 = fmaxf(am1, __shfl_xor_sync(0xFFFFFFFFu, am1, 2));
    const float q_sc0 = (am0 > 0.0f) ? (am0 * (1.0f / 127.0f)) : 1.0f;
    const float q_sc1 = (am1 > 0.0f) ? (am1 * (1.0f / 127.0f)) : 1.0f;
    const float q_inv0 = 1.0f / q_sc0;
    const float q_inv1 = 1.0f / q_sc1;

    uint32_t q_frag[kKt][4];
#pragma unroll
    for (int kt = 0; kt < kKt; ++kt) {
        const int d0 = kt * 32 + 4 * tid_g;
        const int d1 = d0 + 16;
        if (qp0) {
            q_frag[kt][0] = attn_pack_s8x4(
                bf16_to_f32(qp0[d0 + 0]) * q_inv0, bf16_to_f32(qp0[d0 + 1]) * q_inv0,
                bf16_to_f32(qp0[d0 + 2]) * q_inv0, bf16_to_f32(qp0[d0 + 3]) * q_inv0);
            q_frag[kt][2] = attn_pack_s8x4(
                bf16_to_f32(qp0[d1 + 0]) * q_inv0, bf16_to_f32(qp0[d1 + 1]) * q_inv0,
                bf16_to_f32(qp0[d1 + 2]) * q_inv0, bf16_to_f32(qp0[d1 + 3]) * q_inv0);
        } else {
            q_frag[kt][0] = 0u; q_frag[kt][2] = 0u;
        }
        if (qp1) {
            q_frag[kt][1] = attn_pack_s8x4(
                bf16_to_f32(qp1[d0 + 0]) * q_inv1, bf16_to_f32(qp1[d0 + 1]) * q_inv1,
                bf16_to_f32(qp1[d0 + 2]) * q_inv1, bf16_to_f32(qp1[d0 + 3]) * q_inv1);
            q_frag[kt][3] = attn_pack_s8x4(
                bf16_to_f32(qp1[d1 + 0]) * q_inv1, bf16_to_f32(qp1[d1 + 1]) * q_inv1,
                bf16_to_f32(qp1[d1 + 2]) * q_inv1, bf16_to_f32(qp1[d1 + 3]) * q_inv1);
        } else {
            q_frag[kt][1] = 0u; q_frag[kt][3] = 0u;
        }
    }

    float acc[kDt][4];
#pragma unroll
    for (int dt = 0; dt < kDt; ++dt) {
        acc[dt][0] = 0.0f; acc[dt][1] = 0.0f;
        acc[dt][2] = 0.0f; acc[dt][3] = 0.0f;
    }
    float m0 = -INFINITY, l0 = 0.0f;
    float m1 = -INFINITY, l1 = 0.0f;

    __shared__ __align__(16) uint8_t sK[kBN][HD + 16];  /* +16B -> stride 4 mod 32 words -> 0 bank conflicts */
    __shared__ __align__(16) uint8_t sVT[HD][kBN];      /* swizzled via attn_svt_swz_w -> 0 R/W conflicts */
    __shared__ float   sKS[kBN];
    __shared__ float   sVS[kBN];
    __shared__ uint8_t sValid[kBN];

    const float scale_log2_r0 = scale * q_sc0 * kLog2e;
    const float scale_log2_r1 = scale * q_sc1 * kLog2e;
    const int64_t bt_row = (int64_t)s * bt_rs;
    const int64_t kv_h   = (int64_t)kh * sh;
    const uint8_t* kv_bytes = reinterpret_cast<const uint8_t*>(kv);

    const int lane_k = lane >> 3;          /* 0..3 -> 4 keys forming 1 packed sVT word */
    const int lane_d = lane & 7;           /* 0..7 -> 32B coalesced sector per key */
    const int k_src_lane = lane_k << 3;
    const uint32_t sel01 = 0x0040u + (uint32_t)lane_k * 0x0011u;
    const uint32_t ubs = (uint32_t)block_size;

    for (int64_t j0 = blk_jlo; j0 < blk_jhi; j0 += kBN) {
        bool local_all_valid = true;
#pragma unroll
        for (int wp = 0; wp < 4; ++wp) {
            const int w = wp * 4 + warp;
            const int k = attn_v_inv_perm_k(w, lane_k);
            const int64_t j = j0 + k;
            int blk = -1;
            int off_in_blk = 0;
            if (lane_d == 0 && j < blk_jhi) {
                const uint32_t uj = (uint32_t)j;
                const uint32_t bi = uj / ubs;
                off_in_blk = (int)(uj - bi * ubs);
                blk = bt[bt_row + (int64_t)bi * bt_cs];
            }
            blk        = __shfl_sync(0xFFFFFFFFu, blk, k_src_lane);
            off_in_blk = __shfl_sync(0xFFFFFFFFu, off_in_blk, k_src_lane);
            if (blk < 0) local_all_valid = false;
            const int64_t row_base = (blk >= 0) ? ((int64_t)blk * sb + kv_h + (int64_t)off_in_blk * so) : 0;
            if (lane_d == 0) {
                if (blk >= 0) {
                    const uint32_t sw_pk = *reinterpret_cast<const uint32_t*>(kv_bytes + row_base + 2 * HD);
                    sKS[k] = f16_to_f32((uint16_t)(sw_pk & 0xFFFFu));
                    sVS[k] = f16_to_f32((uint16_t)(sw_pk >> 16));
                    sValid[k] = 1u;
                } else {
                    sKS[k] = 0.0f; sVS[k] = 0.0f; sValid[k] = 0u;
                }
            }

#pragma unroll
            for (int d_chunk = 0; d_chunk < HD; d_chunk += 32) {
                const int d4 = d_chunk + lane_d * 4;
                uint32_t kw = 0u, vw = 0u;
                if (blk >= 0) {
                    kw = *reinterpret_cast<const uint32_t*>(kv_bytes + row_base + d4);
                    vw = *reinterpret_cast<const uint32_t*>(kv_bytes + row_base + HD + d4);
                }
                *reinterpret_cast<uint32_t*>(&sK[k][d4]) = kw;
                const uint32_t v0 = __shfl_sync(0xFFFFFFFFu, vw, lane_d +  0);
                const uint32_t v1 = __shfl_sync(0xFFFFFFFFu, vw, lane_d +  8);
                const uint32_t v2 = __shfl_sync(0xFFFFFFFFu, vw, lane_d + 16);
                const uint32_t v3 = __shfl_sync(0xFFFFFFFFu, vw, lane_d + 24);
                const uint32_t vt = __byte_perm(__byte_perm(v0, v1, sel01),
                                                __byte_perm(v2, v3, sel01), 0x5410u);
                const int d_row = d_chunk + lane_d * 4 + lane_k;
                *reinterpret_cast<uint32_t*>(&sVT[d_row][attn_svt_swz_w(d_row, w) << 2]) = vt;
            }
        }
        const bool tile_all_valid =
            __syncthreads_and(local_all_valid) &&
            (!causal || (j0 + kBN - 1 <= blk_min_pos)) &&
            (window <= 0 || (j0 >= blk_max_pos - window + 1 &&
                             (causal || j0 + kBN - 1 < blk_min_pos + window)));

        /* S = Q_i8 @ K_i8^T (16x64 per warp = 8x m16n8k32.s8 tiles); union aliases int32/float -> -32 regs! */
        union { int32_t i; float f; } sc[8][4];
#pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            sc[nt][0].i = 0; sc[nt][1].i = 0;
            sc[nt][2].i = 0; sc[nt][3].i = 0;
        }
#pragma unroll
        for (int kt = 0; kt < kKt; ++kt) {
            const int d0 = kt * 32 + 4 * tid_g;
            const int d1 = d0 + 16;
#pragma unroll
            for (int nt = 0; nt < 8; ++nt) {
                const int k_row = nt * 8 + gid;
                const uint32_t kb0 = *reinterpret_cast<const uint32_t*>(&sK[k_row][d0]);
                const uint32_t kb1 = *reinterpret_cast<const uint32_t*>(&sK[k_row][d1]);
                cu_mma_m16n8k32_s8(
                    sc[nt][0].i, sc[nt][1].i, sc[nt][2].i, sc[nt][3].i,
                    q_frag[kt][0], q_frag[kt][1], q_frag[kt][2], q_frag[kt][3],
                    kb0, kb1);
            }
        }

        float tm0 = -INFINITY, tm1 = -INFINITY;
        if (tile_all_valid) {
#pragma unroll
            for (int nt = 0; nt < 8; ++nt) {
                const int k0 = nt * 8 + 2 * tid_g;
                const float ks0 = sKS[k0];
                const float ks1 = sKS[k0 + 1];
                sc[nt][0].f = (float)sc[nt][0].i * ks0 * scale_log2_r0;
                sc[nt][1].f = (float)sc[nt][1].i * ks1 * scale_log2_r0;
                sc[nt][2].f = (float)sc[nt][2].i * ks0 * scale_log2_r1;
                sc[nt][3].f = (float)sc[nt][3].i * ks1 * scale_log2_r1;
                tm0 = fmaxf(tm0, fmaxf(sc[nt][0].f, sc[nt][1].f));
                tm1 = fmaxf(tm1, fmaxf(sc[nt][2].f, sc[nt][3].f));
            }
        } else {
#pragma unroll
            for (int nt = 0; nt < 8; ++nt) {
                const int k0 = nt * 8 + 2 * tid_g;
                const int k1 = k0 + 1;
                const int64_t j_a = j0 + k0;
                const int64_t j_b = j0 + k1;
                const bool v_a = (sValid[k0] != 0u);
                const bool v_b = (sValid[k1] != 0u);
                const float ks0 = sKS[k0];
                const float ks1 = sKS[k1];
                auto ok_fn = [&](bool v, int64_t j, int64_t pos) -> bool {
                    if (!v) return false;
                    if (causal && j > pos) return false;
                    if (window > 0) {
                        if (j < pos - window + 1) return false;
                        if (!causal && j >= pos + window) return false;
                    }
                    return true;
                };
                sc[nt][0].f = ok_fn(v_a, j_a, pos0) ? ((float)sc[nt][0].i * ks0 * scale_log2_r0) : -INFINITY;
                sc[nt][1].f = ok_fn(v_b, j_b, pos0) ? ((float)sc[nt][1].i * ks1 * scale_log2_r0) : -INFINITY;
                sc[nt][2].f = ok_fn(v_a, j_a, pos1) ? ((float)sc[nt][2].i * ks0 * scale_log2_r1) : -INFINITY;
                sc[nt][3].f = ok_fn(v_b, j_b, pos1) ? ((float)sc[nt][3].i * ks1 * scale_log2_r1) : -INFINITY;
                tm0 = fmaxf(tm0, fmaxf(sc[nt][0].f, sc[nt][1].f));
                tm1 = fmaxf(tm1, fmaxf(sc[nt][2].f, sc[nt][3].f));
            }
        }

        tm0 = fmaxf(tm0, __shfl_xor_sync(0xFFFFFFFFu, tm0, 1));
        tm0 = fmaxf(tm0, __shfl_xor_sync(0xFFFFFFFFu, tm0, 2));
        tm1 = fmaxf(tm1, __shfl_xor_sync(0xFFFFFFFFu, tm1, 1));
        tm1 = fmaxf(tm1, __shfl_xor_sync(0xFFFFFFFFu, tm1, 2));

        const float nm0 = fmaxf(m0, tm0);
        const float nm1 = fmaxf(m1, tm1);
        const float a0  = (m0 > -INFINITY) ? ((nm0 > m0) ? attn_exp2(m0 - nm0) : 1.0f) : 0.0f;
        const float a1  = (m1 > -INFINITY) ? ((nm1 > m1) ? attn_exp2(m1 - nm1) : 1.0f) : 0.0f;

        if (a0 != 1.0f) {
#pragma unroll
            for (int dt = 0; dt < kDt; ++dt) { acc[dt][0] *= a0; acc[dt][1] *= a0; }
        }
        if (a1 != 1.0f) {
#pragma unroll
            for (int dt = 0; dt < kDt; ++dt) { acc[dt][2] *= a1; acc[dt][3] *= a1; }
        }

        /* Exponentiate P, fold per-token V scale (vs) into P in-place, and quantize to int8. */
        float tl0 = 0.0f, tl1 = 0.0f;
        float pm0 = 0.0f, pm1 = 0.0f;
#pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            const int k0 = nt * 8 + 2 * tid_g;
            const float vs0 = sVS[k0];
            const float vs1 = sVS[k0 + 1];
            float p00, p01, p10, p11;
            if (tile_all_valid) {
                p00 = attn_exp2(sc[nt][0].f - nm0); p01 = attn_exp2(sc[nt][1].f - nm0);
                p10 = attn_exp2(sc[nt][2].f - nm1); p11 = attn_exp2(sc[nt][3].f - nm1);
                tl0 += p00 + p01; tl1 += p10 + p11;
                sc[nt][0].f = p00 * vs0; sc[nt][1].f = p01 * vs1;
                sc[nt][2].f = p10 * vs0; sc[nt][3].f = p11 * vs1;
            } else {
                const bool m00 = (sc[nt][0].f != -INFINITY), m01 = (sc[nt][1].f != -INFINITY);
                const bool m10 = (sc[nt][2].f != -INFINITY), m11 = (sc[nt][3].f != -INFINITY);
                p00 = m00 ? attn_exp2(sc[nt][0].f - nm0) : 0.0f;
                p01 = m01 ? attn_exp2(sc[nt][1].f - nm0) : 0.0f;
                p10 = m10 ? attn_exp2(sc[nt][2].f - nm1) : 0.0f;
                p11 = m11 ? attn_exp2(sc[nt][3].f - nm1) : 0.0f;
                tl0 += p00 + p01; tl1 += p10 + p11;
                /* Guarded multiply: masked NaN vs never poisons sc or pm. */
                sc[nt][0].f = m00 ? (p00 * vs0) : 0.0f;
                sc[nt][1].f = m01 ? (p01 * vs1) : 0.0f;
                sc[nt][2].f = m10 ? (p10 * vs0) : 0.0f;
                sc[nt][3].f = m11 ? (p11 * vs1) : 0.0f;
            }
            pm0 = fmaxf(pm0, fmaxf(fabsf(sc[nt][0].f), fabsf(sc[nt][1].f)));
            pm1 = fmaxf(pm1, fmaxf(fabsf(sc[nt][2].f), fabsf(sc[nt][3].f)));
        }
        tl0 += __shfl_xor_sync(0xFFFFFFFFu, tl0, 1);
        tl0 += __shfl_xor_sync(0xFFFFFFFFu, tl0, 2);
        tl1 += __shfl_xor_sync(0xFFFFFFFFu, tl1, 1);
        tl1 += __shfl_xor_sync(0xFFFFFFFFu, tl1, 2);
        pm0 = fmaxf(pm0, __shfl_xor_sync(0xFFFFFFFFu, pm0, 1));
        pm0 = fmaxf(pm0, __shfl_xor_sync(0xFFFFFFFFu, pm0, 2));
        pm1 = fmaxf(pm1, __shfl_xor_sync(0xFFFFFFFFu, pm1, 1));
        pm1 = fmaxf(pm1, __shfl_xor_sync(0xFFFFFFFFu, pm1, 2));

        l0 = fmaf(l0, a0, tl0);
        l1 = fmaf(l1, a1, tl1);
        m0 = nm0; m1 = nm1;

        const float p_inv0 = (pm0 > 0.0f) ? (127.0f / pm0) : 0.0f;
        const float p_inv1 = (pm1 > 0.0f) ? (127.0f / pm1) : 0.0f;
        const float p_deq0 = pm0 * (1.0f / 127.0f);
        const float p_deq1 = pm1 * (1.0f / 127.0f);

        uint32_t p_reg[2][4];
#pragma unroll
        for (int kp = 0; kp < 2; ++kp) {
            const int n0 = 4 * kp;
            p_reg[kp][0] = attn_pack_s8x4(sc[n0+0][0].f * p_inv0, sc[n0+0][1].f * p_inv0,
                                          sc[n0+1][0].f * p_inv0, sc[n0+1][1].f * p_inv0);
            p_reg[kp][1] = attn_pack_s8x4(sc[n0+0][2].f * p_inv1, sc[n0+0][3].f * p_inv1,
                                          sc[n0+1][2].f * p_inv1, sc[n0+1][3].f * p_inv1);
            p_reg[kp][2] = attn_pack_s8x4(sc[n0+2][0].f * p_inv0, sc[n0+2][1].f * p_inv0,
                                          sc[n0+3][0].f * p_inv0, sc[n0+3][1].f * p_inv0);
            p_reg[kp][3] = attn_pack_s8x4(sc[n0+2][2].f * p_inv1, sc[n0+2][3].f * p_inv1,
                                          sc[n0+3][2].f * p_inv1, sc[n0+3][3].f * p_inv1);
        }

        /* O += P_i8 @ V_i8: outer dt, inner kp -> only 4 int32 regs, 0 bank conflicts! */
#pragma unroll
        for (int dt = 0; dt < kDt; ++dt) {
            const int d_row = dt * 8 + gid;
            int32_t pv0 = 0, pv1 = 0, pv2 = 0, pv3 = 0;
#pragma unroll
            for (int kp = 0; kp < 2; ++kp) {
                const int w0 = kp * 8 + tid_g;
                const int w1 = w0 + 4;
                const uint32_t vb0 = *reinterpret_cast<const uint32_t*>(&sVT[d_row][attn_svt_swz_w(d_row, w0) << 2]);
                const uint32_t vb1 = *reinterpret_cast<const uint32_t*>(&sVT[d_row][attn_svt_swz_w(d_row, w1) << 2]);
                cu_mma_m16n8k32_s8(pv0, pv1, pv2, pv3,
                                   p_reg[kp][0], p_reg[kp][1], p_reg[kp][2], p_reg[kp][3],
                                   vb0, vb1);
            }
            acc[dt][0] = fmaf((float)pv0, p_deq0, acc[dt][0]);
            acc[dt][1] = fmaf((float)pv1, p_deq0, acc[dt][1]);
            acc[dt][2] = fmaf((float)pv2, p_deq1, acc[dt][2]);
            acc[dt][3] = fmaf((float)pv3, p_deq1, acc[dt][3]);
        }
        __syncthreads();
    }

    const float inv0 = (l0 > 0.0f) ? (1.0f / l0) : 0.0f;
    const float inv1 = (l1 > 0.0f) ? (1.0f / l1) : 0.0f;
    if (valid_r0) {
        uint16_t* op = out + (int64_t)(slo + r0) * o_rs + (int64_t)h * o_hs;
#pragma unroll
        for (int dt = 0; dt < kDt; ++dt) {
            op[dt * 8 + 2 * tid_g + 0] = f32_to_bf16(acc[dt][0] * inv0);
            op[dt * 8 + 2 * tid_g + 1] = f32_to_bf16(acc[dt][1] * inv0);
        }
    }
    if (valid_r1) {
        uint16_t* op = out + (int64_t)(slo + r1) * o_rs + (int64_t)h * o_hs;
#pragma unroll
        for (int dt = 0; dt < kDt; ++dt) {
            op[dt * 8 + 2 * tid_g + 0] = f32_to_bf16(acc[dt][2] * inv1);
            op[dt * 8 + 2 * tid_g + 1] = f32_to_bf16(acc[dt][3] * inv1);
        }
    }
#endif
}

/* ================================================================== 2a-i8-512. INT8 TC FA2 Prefill (HD=512, sm_80+)
 * 4x2 warp grid (8 warps = 256 threads): kBM = 64 (4x16 Q rows), kBN = 64 (2x2 larger tiles = 4x AI!).
 * Both sK[64][516] and sVT[512][68] reside in dynamic SMEM simultaneously (84.8 KB <= 99 KB on sm_80+):
 *   - ZERO K/V dequantization, native m16n8k32.s8 for BOTH Q@K^T and P@V!
 *   - 4 barriers per 64 keys (3x fewer barriers/key than BF16 HD=512's 6 barriers per 32 keys!). */
struct I8Fa512Smem {
    uint8_t sK[64][512 + 16];  /* 33,792 B (stride 4 mod 32 words -> 0 bank conflicts) */
    uint8_t sVT[512][64];      /* 32,768 B (swizzled via attn_svt_swz_w -> 0 R/W conflicts) */
    int32_t sSc[4][16][64 + 8];/* 18,432 B (8B-aligned int2 -> peak SMEM bandwidth) */
    float   sKS[64];           /*    256 B */
    float   sVS[64];           /*    256 B */
    uint8_t sValid[64];        /*     64 B -> 85,568 B (83.6 KiB <= 99 KiB) */
};

__global__ __launch_bounds__(256, 1) void attn_paged_flash_prefill_i8_hd512_kernel(
    const uint16_t* __restrict__ q, const void* __restrict__ kv,
    const int32_t* __restrict__ bt, const int32_t* __restrict__ su,
    const int32_t* __restrict__ cus, uint16_t* __restrict__ out,
    int rows, int q_heads, int kv_heads, int gqa, int block_size,
    int causal, int window, float scale, int n_seq, int q_len, int64_t jcap,
    int64_t q_rs, int64_t q_hs, int64_t o_rs, int64_t o_hs,
    int64_t bt_rs, int64_t bt_cs, int64_t sb, int64_t sh, int64_t so) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    constexpr int kHD = 512;
    constexpr int kBM = 64;
    constexpr int kBN = 64;
    constexpr int kKt = 8;   /* 256 / 32 per wx half */
    constexpr int kDt = 32;  /* 256 / 8 per wx half */

    extern __shared__ uint8_t sm_raw[];
    I8Fa512Smem* sm = reinterpret_cast<I8Fa512Smem*>(sm_raw);

    const int q_tile = (int)blockIdx.x;
    const int s      = (int)blockIdx.y;
    const int h      = (int)blockIdx.z;
    const int kh     = h / gqa;
    if (s >= n_seq || h >= q_heads) return;

    const int slo    = cus ? cus[s] : (s * q_len);
    const int shi    = cus ? cus[s + 1] : (slo + q_len);
    const int qlen_s = shi - slo;
    const int q0     = q_tile * kBM;
    if (qlen_s <= 0 || q0 >= qlen_s) return;

    const int tid    = (int)threadIdx.x;
    const int warp   = tid >> 5;
    const int lane   = tid & 31;
    const int wy     = warp >> 1; /* 0..3 -> 4x16 Q rows */
    const int wx     = warp & 1;  /* 0..1 -> 2x256 D halves */
    const int d_base = wx * 256;
    const int gid    = lane >> 2;
    const int tid_g  = lane & 3;

    const int64_t ctx = (int64_t)su[s];
    const int r0 = q0 + wy * 16 + gid;
    const int r1 = r0 + 8;
    const bool valid_r0 = (r0 < qlen_s) && (slo + r0 < rows);
    const bool valid_r1 = (r1 < qlen_s) && (slo + r1 < rows);
    const int64_t pos0 = ctx - qlen_s + r0;
    const int64_t pos1 = ctx - qlen_s + r1;

    const int q_end = (q0 + kBM < qlen_s) ? (q0 + kBM) : qlen_s;
    const int64_t blk_min_pos = ctx - qlen_s + q0;
    const int64_t blk_max_pos = ctx - qlen_s + (q_end - 1);

    int64_t blk_jlo = 0;
    int64_t blk_jhi = (ctx < jcap) ? ctx : jcap;
    if (causal && blk_max_pos + 1 < blk_jhi) blk_jhi = blk_max_pos + 1;
    if (window > 0) {
        const int64_t wlo = blk_min_pos - window + 1;
        if (wlo > blk_jlo) blk_jlo = wlo;
        if (!causal) {
            const int64_t whi = blk_max_pos + window;
            if (whi < blk_jhi) blk_jhi = whi;
        }
    }

    if (blk_jhi <= blk_jlo) {
        if (valid_r0) {
            uint16_t* op = out + (int64_t)(slo + r0) * o_rs + (int64_t)h * o_hs + d_base;
#pragma unroll
            for (int dt = 0; dt < kDt; ++dt) {
                op[dt * 8 + 2 * tid_g + 0] = 0;
                op[dt * 8 + 2 * tid_g + 1] = 0;
            }
        }
        if (valid_r1) {
            uint16_t* op = out + (int64_t)(slo + r1) * o_rs + (int64_t)h * o_hs + d_base;
#pragma unroll
            for (int dt = 0; dt < kDt; ++dt) {
                op[dt * 8 + 2 * tid_g + 0] = 0;
                op[dt * 8 + 2 * tid_g + 1] = 0;
            }
        }
        return;
    }

    /* Per-row Q quantization across ALL 512 dims (share max between wx=0 and wx=1 via sm->sSc!). */
    const uint16_t* qp0 = valid_r0 ? (q + (int64_t)(slo + r0) * q_rs + (int64_t)h * q_hs + d_base) : nullptr;
    const uint16_t* qp1 = valid_r1 ? (q + (int64_t)(slo + r1) * q_rs + (int64_t)h * q_hs + d_base) : nullptr;
    float am0 = 0.0f, am1 = 0.0f;
#pragma unroll
    for (int kt = 0; kt < kKt; ++kt) {
        const int d0 = kt * 32 + 4 * tid_g;
        const int d1 = d0 + 16;
        if (qp0) {
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                am0 = fmaxf(am0, fabsf(bf16_to_f32(qp0[d0 + i])));
                am0 = fmaxf(am0, fabsf(bf16_to_f32(qp0[d1 + i])));
            }
        }
        if (qp1) {
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                am1 = fmaxf(am1, fabsf(bf16_to_f32(qp1[d0 + i])));
                am1 = fmaxf(am1, fabsf(bf16_to_f32(qp1[d1 + i])));
            }
        }
    }
    am0 = fmaxf(am0, __shfl_xor_sync(0xFFFFFFFFu, am0, 1));
    am0 = fmaxf(am0, __shfl_xor_sync(0xFFFFFFFFu, am0, 2));
    am1 = fmaxf(am1, __shfl_xor_sync(0xFFFFFFFFu, am1, 1));
    am1 = fmaxf(am1, __shfl_xor_sync(0xFFFFFFFFu, am1, 2));
    /* Exchange am0/am1 across wx=0 and wx=1 using sm->sSc[wy][row][wx] (reinterpreted as float). */
    if (tid_g == 0) {
        *reinterpret_cast<float*>(&sm->sSc[wy][gid][wx])     = am0;
        *reinterpret_cast<float*>(&sm->sSc[wy][gid + 8][wx]) = am1;
    }
    asm volatile("bar.sync %0, 64;" :: "r"(wy + 1) : "memory");
    am0 = fmaxf(*reinterpret_cast<const float*>(&sm->sSc[wy][gid][0]),
                *reinterpret_cast<const float*>(&sm->sSc[wy][gid][1]));
    am1 = fmaxf(*reinterpret_cast<const float*>(&sm->sSc[wy][gid + 8][0]),
                *reinterpret_cast<const float*>(&sm->sSc[wy][gid + 8][1]));
    const float q_sc0 = (am0 > 0.0f) ? (am0 * (1.0f / 127.0f)) : 1.0f;
    const float q_sc1 = (am1 > 0.0f) ? (am1 * (1.0f / 127.0f)) : 1.0f;
    const float q_inv0 = 1.0f / q_sc0;
    const float q_inv1 = 1.0f / q_sc1;

    uint32_t q_frag[kKt][4];
#pragma unroll
    for (int kt = 0; kt < kKt; ++kt) {
        const int d0 = kt * 32 + 4 * tid_g;
        const int d1 = d0 + 16;
        if (qp0) {
            q_frag[kt][0] = attn_pack_s8x4(
                bf16_to_f32(qp0[d0 + 0]) * q_inv0, bf16_to_f32(qp0[d0 + 1]) * q_inv0,
                bf16_to_f32(qp0[d0 + 2]) * q_inv0, bf16_to_f32(qp0[d0 + 3]) * q_inv0);
            q_frag[kt][2] = attn_pack_s8x4(
                bf16_to_f32(qp0[d1 + 0]) * q_inv0, bf16_to_f32(qp0[d1 + 1]) * q_inv0,
                bf16_to_f32(qp0[d1 + 2]) * q_inv0, bf16_to_f32(qp0[d1 + 3]) * q_inv0);
        } else {
            q_frag[kt][0] = 0u; q_frag[kt][2] = 0u;
        }
        if (qp1) {
            q_frag[kt][1] = attn_pack_s8x4(
                bf16_to_f32(qp1[d0 + 0]) * q_inv1, bf16_to_f32(qp1[d0 + 1]) * q_inv1,
                bf16_to_f32(qp1[d0 + 2]) * q_inv1, bf16_to_f32(qp1[d0 + 3]) * q_inv1);
            q_frag[kt][3] = attn_pack_s8x4(
                bf16_to_f32(qp1[d1 + 0]) * q_inv1, bf16_to_f32(qp1[d1 + 1]) * q_inv1,
                bf16_to_f32(qp1[d1 + 2]) * q_inv1, bf16_to_f32(qp1[d1 + 3]) * q_inv1);
        } else {
            q_frag[kt][1] = 0u; q_frag[kt][3] = 0u;
        }
    }

    float acc[kDt][4];
#pragma unroll
    for (int dt = 0; dt < kDt; ++dt) {
        acc[dt][0] = 0.0f; acc[dt][1] = 0.0f;
        acc[dt][2] = 0.0f; acc[dt][3] = 0.0f;
    }
    float m0 = -INFINITY, l0 = 0.0f;
    float m1 = -INFINITY, l1 = 0.0f;

    const float scale_log2_r0 = scale * q_sc0 * kLog2e;
    const float scale_log2_r1 = scale * q_sc1 * kLog2e;
    const int64_t bt_row = (int64_t)s * bt_rs;
    const int64_t kv_h   = (int64_t)kh * sh;
    const uint8_t* kv_bytes = reinterpret_cast<const uint8_t*>(kv);
    const uint32_t ubs = (uint32_t)block_size;

    const int lane_k = lane >> 3;          /* 0..3 -> 4 keys forming 1 packed sVT word */
    const int lane_d = lane & 7;           /* 0..7 -> 32B coalesced sector per key */
    const int k_src_lane = lane_k << 3;
    const uint32_t sel01 = 0x0040u + (uint32_t)lane_k * 0x0011u;

    for (int64_t j0 = blk_jlo; j0 < blk_jhi; j0 += kBN) {
        bool local_all_valid = true;
#pragma unroll
        for (int wp = 0; wp < 2; ++wp) {
            const int w = wp * 8 + warp;
            const int k = attn_v_inv_perm_k(w, lane_k);
            const int64_t j = j0 + k;
            int blk = -1, off_in_blk = 0;
            if (lane_d == 0 && j < blk_jhi) {
                const uint32_t uj = (uint32_t)j;
                const uint32_t bi = uj / ubs;
                off_in_blk = (int)(uj - bi * ubs);
                blk = bt[bt_row + (int64_t)bi * bt_cs];
            }
            blk        = __shfl_sync(0xFFFFFFFFu, blk, k_src_lane);
            off_in_blk = __shfl_sync(0xFFFFFFFFu, off_in_blk, k_src_lane);
            if (blk < 0) local_all_valid = false;
            const int64_t row_base = (blk >= 0) ? ((int64_t)blk * sb + kv_h + (int64_t)off_in_blk * so) : 0;
            if (lane_d == 0) {
                if (blk >= 0) {
                    const uint32_t sw_pk = *reinterpret_cast<const uint32_t*>(kv_bytes + row_base + 2 * kHD);
                    sm->sKS[k] = f16_to_f32((uint16_t)(sw_pk & 0xFFFFu));
                    sm->sVS[k] = f16_to_f32((uint16_t)(sw_pk >> 16));
                    sm->sValid[k] = 1u;
                } else {
                    sm->sKS[k] = 0.0f; sm->sVS[k] = 0.0f; sm->sValid[k] = 0u;
                }
            }

#pragma unroll
            for (int d_chunk = 0; d_chunk < kHD; d_chunk += 32) {
                const int d4 = d_chunk + lane_d * 4;
                uint32_t kw = 0u, vw = 0u;
                if (blk >= 0) {
                    kw = *reinterpret_cast<const uint32_t*>(kv_bytes + row_base + d4);
                    vw = *reinterpret_cast<const uint32_t*>(kv_bytes + row_base + kHD + d4);
                }
                *reinterpret_cast<uint32_t*>(&sm->sK[k][d4]) = kw;
                const uint32_t v0 = __shfl_sync(0xFFFFFFFFu, vw, lane_d +  0);
                const uint32_t v1 = __shfl_sync(0xFFFFFFFFu, vw, lane_d +  8);
                const uint32_t v2 = __shfl_sync(0xFFFFFFFFu, vw, lane_d + 16);
                const uint32_t v3 = __shfl_sync(0xFFFFFFFFu, vw, lane_d + 24);
                const uint32_t vt = __byte_perm(__byte_perm(v0, v1, sel01),
                                                __byte_perm(v2, v3, sel01), 0x5410u);
                const int d_row = d_chunk + lane_d * 4 + lane_k;
                *reinterpret_cast<uint32_t*>(&sm->sVT[d_row][attn_svt_swz_w(d_row, w) << 2]) = vt;
            }
        }
        const bool tile_all_valid =
            __syncthreads_and(local_all_valid) &&
            (!causal || (j0 + kBN - 1 <= blk_min_pos)) &&
            (window <= 0 || (j0 >= blk_max_pos - window + 1 &&
                             (causal || j0 + kBN - 1 < blk_min_pos + window)));

        /* Partial S = Q_half @ K_half^T (16x64 per warp); union aliases int32/float -> -32 regs! */
        union { int32_t i; float f; } sc[8][4];
#pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            sc[nt][0].i = 0; sc[nt][1].i = 0;
            sc[nt][2].i = 0; sc[nt][3].i = 0;
        }
#pragma unroll
        for (int kt = 0; kt < kKt; ++kt) {
            const int d0 = d_base + kt * 32 + 4 * tid_g;
            const int d1 = d0 + 16;
#pragma unroll
            for (int nt = 0; nt < 8; ++nt) {
                const int k_row = nt * 8 + gid;
                const uint32_t kb0 = *reinterpret_cast<const uint32_t*>(&sm->sK[k_row][d0]);
                const uint32_t kb1 = *reinterpret_cast<const uint32_t*>(&sm->sK[k_row][d1]);
                cu_mma_m16n8k32_s8(
                    sc[nt][0].i, sc[nt][1].i, sc[nt][2].i, sc[nt][3].i,
                    q_frag[kt][0], q_frag[kt][1], q_frag[kt][2], q_frag[kt][3],
                    kb0, kb1);
            }
        }

        /* Sum partial int32 scores across wx=0 and wx=1 using 2-warp named barrier (wy+1) & int2! */
        if (wx == 0) {
#pragma unroll
            for (int nt = 0; nt < 8; ++nt) {
                const int c0 = nt * 8 + 2 * tid_g;
                *reinterpret_cast<int2*>(&sm->sSc[wy][gid][c0])     = make_int2(sc[nt][0].i, sc[nt][1].i);
                *reinterpret_cast<int2*>(&sm->sSc[wy][gid + 8][c0]) = make_int2(sc[nt][2].i, sc[nt][3].i);
            }
        }
        asm volatile("bar.sync %0, 64;" :: "r"(wy + 1) : "memory");
        if (wx == 1) {
#pragma unroll
            for (int nt = 0; nt < 8; ++nt) {
                const int c0 = nt * 8 + 2 * tid_g;
                const int2 p0 = *reinterpret_cast<const int2*>(&sm->sSc[wy][gid][c0]);
                const int2 p1 = *reinterpret_cast<const int2*>(&sm->sSc[wy][gid + 8][c0]);
                sc[nt][0].i += p0.x; sc[nt][1].i += p0.y;
                sc[nt][2].i += p1.x; sc[nt][3].i += p1.y;
                *reinterpret_cast<int2*>(&sm->sSc[wy][gid][c0])     = make_int2(sc[nt][0].i, sc[nt][1].i);
                *reinterpret_cast<int2*>(&sm->sSc[wy][gid + 8][c0]) = make_int2(sc[nt][2].i, sc[nt][3].i);
            }
        }
        asm volatile("bar.sync %0, 64;" :: "r"(wy + 1) : "memory");
        if (wx == 0) {
#pragma unroll
            for (int nt = 0; nt < 8; ++nt) {
                const int c0 = nt * 8 + 2 * tid_g;
                const int2 p0 = *reinterpret_cast<const int2*>(&sm->sSc[wy][gid][c0]);
                const int2 p1 = *reinterpret_cast<const int2*>(&sm->sSc[wy][gid + 8][c0]);
                sc[nt][0].i = p0.x; sc[nt][1].i = p0.y;
                sc[nt][2].i = p1.x; sc[nt][3].i = p1.y;
            }
        }

        float tm0 = -INFINITY, tm1 = -INFINITY;
        if (tile_all_valid) {
#pragma unroll
            for (int nt = 0; nt < 8; ++nt) {
                const int k0 = nt * 8 + 2 * tid_g;
                const float ks0 = sm->sKS[k0];
                const float ks1 = sm->sKS[k0 + 1];
                sc[nt][0].f = (float)sc[nt][0].i * ks0 * scale_log2_r0;
                sc[nt][1].f = (float)sc[nt][1].i * ks1 * scale_log2_r0;
                sc[nt][2].f = (float)sc[nt][2].i * ks0 * scale_log2_r1;
                sc[nt][3].f = (float)sc[nt][3].i * ks1 * scale_log2_r1;
                tm0 = fmaxf(tm0, fmaxf(sc[nt][0].f, sc[nt][1].f));
                tm1 = fmaxf(tm1, fmaxf(sc[nt][2].f, sc[nt][3].f));
            }
        } else {
#pragma unroll
            for (int nt = 0; nt < 8; ++nt) {
                const int k0 = nt * 8 + 2 * tid_g;
                const int k1 = k0 + 1;
                const int64_t j_a = j0 + k0, j_b = j0 + k1;
                const bool v_a = (sm->sValid[k0] != 0u), v_b = (sm->sValid[k1] != 0u);
                const float ks0 = sm->sKS[k0], ks1 = sm->sKS[k1];
                auto ok_fn = [&](bool v, int64_t j, int64_t pos) -> bool {
                    if (!v) return false;
                    if (causal && j > pos) return false;
                    if (window > 0) {
                        if (j < pos - window + 1) return false;
                        if (!causal && j >= pos + window) return false;
                    }
                    return true;
                };
                sc[nt][0].f = ok_fn(v_a, j_a, pos0) ? ((float)sc[nt][0].i * ks0 * scale_log2_r0) : -INFINITY;
                sc[nt][1].f = ok_fn(v_b, j_b, pos0) ? ((float)sc[nt][1].i * ks1 * scale_log2_r0) : -INFINITY;
                sc[nt][2].f = ok_fn(v_a, j_a, pos1) ? ((float)sc[nt][2].i * ks0 * scale_log2_r1) : -INFINITY;
                sc[nt][3].f = ok_fn(v_b, j_b, pos1) ? ((float)sc[nt][3].i * ks1 * scale_log2_r1) : -INFINITY;
                tm0 = fmaxf(tm0, fmaxf(sc[nt][0].f, sc[nt][1].f));
                tm1 = fmaxf(tm1, fmaxf(sc[nt][2].f, sc[nt][3].f));
            }
        }

        tm0 = fmaxf(tm0, __shfl_xor_sync(0xFFFFFFFFu, tm0, 1));
        tm0 = fmaxf(tm0, __shfl_xor_sync(0xFFFFFFFFu, tm0, 2));
        tm1 = fmaxf(tm1, __shfl_xor_sync(0xFFFFFFFFu, tm1, 1));
        tm1 = fmaxf(tm1, __shfl_xor_sync(0xFFFFFFFFu, tm1, 2));

        const float nm0 = fmaxf(m0, tm0);
        const float nm1 = fmaxf(m1, tm1);
        const float a0  = (m0 > -INFINITY) ? ((nm0 > m0) ? attn_exp2(m0 - nm0) : 1.0f) : 0.0f;
        const float a1  = (m1 > -INFINITY) ? ((nm1 > m1) ? attn_exp2(m1 - nm1) : 1.0f) : 0.0f;

        if (a0 != 1.0f) {
#pragma unroll
            for (int dt = 0; dt < kDt; ++dt) { acc[dt][0] *= a0; acc[dt][1] *= a0; }
        }
        if (a1 != 1.0f) {
#pragma unroll
            for (int dt = 0; dt < kDt; ++dt) { acc[dt][2] *= a1; acc[dt][3] *= a1; }
        }

        float tl0 = 0.0f, tl1 = 0.0f;
        float pm0 = 0.0f, pm1 = 0.0f;
#pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            const int k0 = nt * 8 + 2 * tid_g;
            const float vs0 = sm->sVS[k0], vs1 = sm->sVS[k0 + 1];
            float p00, p01, p10, p11;
            if (tile_all_valid) {
                p00 = attn_exp2(sc[nt][0].f - nm0); p01 = attn_exp2(sc[nt][1].f - nm0);
                p10 = attn_exp2(sc[nt][2].f - nm1); p11 = attn_exp2(sc[nt][3].f - nm1);
                tl0 += p00 + p01; tl1 += p10 + p11;
                sc[nt][0].f = p00 * vs0; sc[nt][1].f = p01 * vs1;
                sc[nt][2].f = p10 * vs0; sc[nt][3].f = p11 * vs1;
            } else {
                const bool m00 = (sc[nt][0].f != -INFINITY), m01 = (sc[nt][1].f != -INFINITY);
                const bool m10 = (sc[nt][2].f != -INFINITY), m11 = (sc[nt][3].f != -INFINITY);
                p00 = m00 ? attn_exp2(sc[nt][0].f - nm0) : 0.0f;
                p01 = m01 ? attn_exp2(sc[nt][1].f - nm0) : 0.0f;
                p10 = m10 ? attn_exp2(sc[nt][2].f - nm1) : 0.0f;
                p11 = m11 ? attn_exp2(sc[nt][3].f - nm1) : 0.0f;
                tl0 += p00 + p01; tl1 += p10 + p11;
                sc[nt][0].f = m00 ? (p00 * vs0) : 0.0f;
                sc[nt][1].f = m01 ? (p01 * vs1) : 0.0f;
                sc[nt][2].f = m10 ? (p10 * vs0) : 0.0f;
                sc[nt][3].f = m11 ? (p11 * vs1) : 0.0f;
            }
            pm0 = fmaxf(pm0, fmaxf(fabsf(sc[nt][0].f), fabsf(sc[nt][1].f)));
            pm1 = fmaxf(pm1, fmaxf(fabsf(sc[nt][2].f), fabsf(sc[nt][3].f)));
        }
        tl0 += __shfl_xor_sync(0xFFFFFFFFu, tl0, 1);
        tl0 += __shfl_xor_sync(0xFFFFFFFFu, tl0, 2);
        tl1 += __shfl_xor_sync(0xFFFFFFFFu, tl1, 1);
        tl1 += __shfl_xor_sync(0xFFFFFFFFu, tl1, 2);
        pm0 = fmaxf(pm0, __shfl_xor_sync(0xFFFFFFFFu, pm0, 1));
        pm0 = fmaxf(pm0, __shfl_xor_sync(0xFFFFFFFFu, pm0, 2));
        pm1 = fmaxf(pm1, __shfl_xor_sync(0xFFFFFFFFu, pm1, 1));
        pm1 = fmaxf(pm1, __shfl_xor_sync(0xFFFFFFFFu, pm1, 2));

        l0 = fmaf(l0, a0, tl0);
        l1 = fmaf(l1, a1, tl1);
        m0 = nm0; m1 = nm1;

        const float p_inv0 = (pm0 > 0.0f) ? (127.0f / pm0) : 0.0f;
        const float p_inv1 = (pm1 > 0.0f) ? (127.0f / pm1) : 0.0f;
        const float p_deq0 = pm0 * (1.0f / 127.0f);
        const float p_deq1 = pm1 * (1.0f / 127.0f);

        uint32_t p_reg[2][4];
#pragma unroll
        for (int kp = 0; kp < 2; ++kp) {
            const int n0 = 4 * kp;
            p_reg[kp][0] = attn_pack_s8x4(sc[n0+0][0].f * p_inv0, sc[n0+0][1].f * p_inv0,
                                          sc[n0+1][0].f * p_inv0, sc[n0+1][1].f * p_inv0);
            p_reg[kp][1] = attn_pack_s8x4(sc[n0+0][2].f * p_inv1, sc[n0+0][3].f * p_inv1,
                                          sc[n0+1][2].f * p_inv1, sc[n0+1][3].f * p_inv1);
            p_reg[kp][2] = attn_pack_s8x4(sc[n0+2][0].f * p_inv0, sc[n0+2][1].f * p_inv0,
                                          sc[n0+3][0].f * p_inv0, sc[n0+3][1].f * p_inv0);
            p_reg[kp][3] = attn_pack_s8x4(sc[n0+2][2].f * p_inv1, sc[n0+2][3].f * p_inv1,
                                          sc[n0+3][2].f * p_inv1, sc[n0+3][3].f * p_inv1);
        }

        /* O += P_i8 @ V_i8 for this warp's 256-dim half (4 int32 regs, 0 bank conflicts!). */
#pragma unroll
        for (int dt = 0; dt < kDt; ++dt) {
            const int d_row = d_base + dt * 8 + gid;
            int32_t pv0 = 0, pv1 = 0, pv2 = 0, pv3 = 0;
#pragma unroll
            for (int kp = 0; kp < 2; ++kp) {
                const int w0 = kp * 8 + tid_g;
                const int w1 = w0 + 4;
                const uint32_t vb0 = *reinterpret_cast<const uint32_t*>(&sm->sVT[d_row][attn_svt_swz_w(d_row, w0) << 2]);
                const uint32_t vb1 = *reinterpret_cast<const uint32_t*>(&sm->sVT[d_row][attn_svt_swz_w(d_row, w1) << 2]);
                cu_mma_m16n8k32_s8(pv0, pv1, pv2, pv3,
                                   p_reg[kp][0], p_reg[kp][1], p_reg[kp][2], p_reg[kp][3],
                                   vb0, vb1);
            }
            acc[dt][0] = fmaf((float)pv0, p_deq0, acc[dt][0]);
            acc[dt][1] = fmaf((float)pv1, p_deq0, acc[dt][1]);
            acc[dt][2] = fmaf((float)pv2, p_deq1, acc[dt][2]);
            acc[dt][3] = fmaf((float)pv3, p_deq1, acc[dt][3]);
        }
        __syncthreads();
    }

    const float inv0 = (l0 > 0.0f) ? (1.0f / l0) : 0.0f;
    const float inv1 = (l1 > 0.0f) ? (1.0f / l1) : 0.0f;
    if (valid_r0) {
        uint16_t* op = out + (int64_t)(slo + r0) * o_rs + (int64_t)h * o_hs + d_base;
#pragma unroll
        for (int dt = 0; dt < kDt; ++dt) {
            op[dt * 8 + 2 * tid_g + 0] = f32_to_bf16(acc[dt][0] * inv0);
            op[dt * 8 + 2 * tid_g + 1] = f32_to_bf16(acc[dt][1] * inv0);
        }
    }
    if (valid_r1) {
        uint16_t* op = out + (int64_t)(slo + r1) * o_rs + (int64_t)h * o_hs + d_base;
#pragma unroll
        for (int dt = 0; dt < kDt; ++dt) {
            op[dt * 8 + 2 * tid_g + 0] = f32_to_bf16(acc[dt][2] * inv1);
            op[dt * 8 + 2 * tid_g + 1] = f32_to_bf16(acc[dt][3] * inv1);
        }
    }
#endif
}

/* ================================================================== 2a-fp8-512. FP8 TC FA2 Prefill (HD=512, sm_89+)
 * 4x2 warp grid (8 warps = 256 threads): kBM = 64 (4x16 Q rows), kBN = 64 (2x2 larger tiles = 4x AI!).
 * Zero-conflict sK[64][528] + swizzled sVT[512][64] + float2 sSc[4][16][72] = 85,056 B (83.1 KiB <= 99 KiB).
 * Uses m16n8k32.e4m3 for BOTH Q@K^T and P@V with 2-warp named barriers bar.sync (wy+1), 64 and NaN bad_v guard. */
struct Fp8Fa512Smem {
    uint8_t sK[64][512 + 16];   /* 33,792 B */
    uint8_t sVT[512][64];       /* 32,768 B (swizzled via attn_svt_swz_w -> 0 R/W conflicts) */
    float   sSc[4][16][64 + 8]; /* 18,432 B (8B-aligned float2 -> peak SMEM bandwidth) */
    uint8_t sValid[64];         /*     64 B -> 85,056 B (83.1 KiB <= 99 KiB) */
};

__global__ __launch_bounds__(256, 1) void attn_paged_flash_prefill_fp8_hd512_kernel(
    const uint16_t* __restrict__ q, const void* __restrict__ kv,
    const int32_t* __restrict__ bt, const int32_t* __restrict__ su,
    const float* __restrict__ kdes, const float* __restrict__ vdes,
    const int32_t* __restrict__ cus, uint16_t* __restrict__ out,
    int rows, int q_heads, int kv_heads, int gqa, int block_size,
    int causal, int window, float scale, int n_seq, int q_len, int64_t jcap,
    int64_t q_rs, int64_t q_hs, int64_t o_rs, int64_t o_hs,
    int64_t bt_rs, int64_t bt_cs, int64_t sb, int64_t sh, int64_t so) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    constexpr int kHD = 512;
    constexpr int kBM = 64;
    constexpr int kBN = 64;
    constexpr int kKt = 8;   /* 256 / 32 per wx half */
    constexpr int kDt = 32;  /* 256 / 8 per wx half */
    constexpr float kPScale = 448.0f;

    extern __shared__ uint8_t sm_raw[];
    Fp8Fa512Smem* sm = reinterpret_cast<Fp8Fa512Smem*>(sm_raw);

    const int q_tile = (int)blockIdx.x;
    const int s      = (int)blockIdx.y;
    const int h      = (int)blockIdx.z;
    const int kh     = h / gqa;
    if (s >= n_seq || h >= q_heads) return;

    const int slo    = cus ? cus[s] : (s * q_len);
    const int shi    = cus ? cus[s + 1] : (slo + q_len);
    const int qlen_s = shi - slo;
    const int q0     = q_tile * kBM;
    if (qlen_s <= 0 || q0 >= qlen_s) return;

    const int tid    = (int)threadIdx.x;
    const int warp   = tid >> 5;
    const int lane   = tid & 31;
    const int wy     = warp >> 1;
    const int wx     = warp & 1;
    const int d_base = wx * 256;
    const int gid    = lane >> 2;
    const int tid_g  = lane & 3;

    const int64_t ctx = (int64_t)su[s];
    const int r0 = q0 + wy * 16 + gid;
    const int r1 = r0 + 8;
    const bool valid_r0 = (r0 < qlen_s) && (slo + r0 < rows);
    const bool valid_r1 = (r1 < qlen_s) && (slo + r1 < rows);
    const int64_t pos0 = ctx - qlen_s + r0;
    const int64_t pos1 = ctx - qlen_s + r1;

    const int q_end = (q0 + kBM < qlen_s) ? (q0 + kBM) : qlen_s;
    const int64_t blk_min_pos = ctx - qlen_s + q0;
    const int64_t blk_max_pos = ctx - qlen_s + (q_end - 1);

    int64_t blk_jlo = 0;
    int64_t blk_jhi = (ctx < jcap) ? ctx : jcap;
    if (causal && blk_max_pos + 1 < blk_jhi) blk_jhi = blk_max_pos + 1;
    if (window > 0) {
        const int64_t wlo = blk_min_pos - window + 1;
        if (wlo > blk_jlo) blk_jlo = wlo;
        if (!causal) {
            const int64_t whi = blk_max_pos + window;
            if (whi < blk_jhi) blk_jhi = whi;
        }
    }

    if (blk_jhi <= blk_jlo) {
        if (valid_r0) {
            uint16_t* op = out + (int64_t)(slo + r0) * o_rs + (int64_t)h * o_hs + d_base;
#pragma unroll
            for (int dt = 0; dt < kDt; ++dt) {
                op[dt * 8 + 2 * tid_g + 0] = 0;
                op[dt * 8 + 2 * tid_g + 1] = 0;
            }
        }
        if (valid_r1) {
            uint16_t* op = out + (int64_t)(slo + r1) * o_rs + (int64_t)h * o_hs + d_base;
#pragma unroll
            for (int dt = 0; dt < kDt; ++dt) {
                op[dt * 8 + 2 * tid_g + 0] = 0;
                op[dt * 8 + 2 * tid_g + 1] = 0;
            }
        }
        return;
    }

    const uint16_t* qp0 = valid_r0 ? (q + (int64_t)(slo + r0) * q_rs + (int64_t)h * q_hs + d_base) : nullptr;
    const uint16_t* qp1 = valid_r1 ? (q + (int64_t)(slo + r1) * q_rs + (int64_t)h * q_hs + d_base) : nullptr;
    float am0 = 0.0f, am1 = 0.0f;
#pragma unroll
    for (int kt = 0; kt < kKt; ++kt) {
        const int d0 = kt * 32 + 4 * tid_g;
        const int d1 = d0 + 16;
        if (qp0) {
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                am0 = fmaxf(am0, fabsf(bf16_to_f32(qp0[d0 + i])));
                am0 = fmaxf(am0, fabsf(bf16_to_f32(qp0[d1 + i])));
            }
        }
        if (qp1) {
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                am1 = fmaxf(am1, fabsf(bf16_to_f32(qp1[d0 + i])));
                am1 = fmaxf(am1, fabsf(bf16_to_f32(qp1[d1 + i])));
            }
        }
    }
    am0 = fmaxf(am0, __shfl_xor_sync(0xFFFFFFFFu, am0, 1));
    am0 = fmaxf(am0, __shfl_xor_sync(0xFFFFFFFFu, am0, 2));
    am1 = fmaxf(am1, __shfl_xor_sync(0xFFFFFFFFu, am1, 1));
    am1 = fmaxf(am1, __shfl_xor_sync(0xFFFFFFFFu, am1, 2));
    if (tid_g == 0) {
        sm->sSc[wy][gid][wx]     = am0;
        sm->sSc[wy][gid + 8][wx] = am1;
    }
    asm volatile("bar.sync %0, 64;" :: "r"(wy + 1) : "memory");
    am0 = fmaxf(sm->sSc[wy][gid][0], sm->sSc[wy][gid][1]);
    am1 = fmaxf(sm->sSc[wy][gid + 8][0], sm->sSc[wy][gid + 8][1]);
    const float q_sc0 = (am0 > 0.0f) ? (am0 / 448.0f) : 1.0f;
    const float q_sc1 = (am1 > 0.0f) ? (am1 / 448.0f) : 1.0f;
    const float q_inv0 = 1.0f / q_sc0;
    const float q_inv1 = 1.0f / q_sc1;

    uint32_t q_frag[kKt][4];
#pragma unroll
    for (int kt = 0; kt < kKt; ++kt) {
        const int d0 = kt * 32 + 4 * tid_g;
        const int d1 = d0 + 16;
        if (qp0) {
            q_frag[kt][0] = attn_pack_e4m3x4(
                bf16_to_f32(qp0[d0 + 0]) * q_inv0, bf16_to_f32(qp0[d0 + 1]) * q_inv0,
                bf16_to_f32(qp0[d0 + 2]) * q_inv0, bf16_to_f32(qp0[d0 + 3]) * q_inv0);
            q_frag[kt][2] = attn_pack_e4m3x4(
                bf16_to_f32(qp0[d1 + 0]) * q_inv0, bf16_to_f32(qp0[d1 + 1]) * q_inv0,
                bf16_to_f32(qp0[d1 + 2]) * q_inv0, bf16_to_f32(qp0[d1 + 3]) * q_inv0);
        } else {
            q_frag[kt][0] = 0u; q_frag[kt][2] = 0u;
        }
        if (qp1) {
            q_frag[kt][1] = attn_pack_e4m3x4(
                bf16_to_f32(qp1[d0 + 0]) * q_inv1, bf16_to_f32(qp1[d0 + 1]) * q_inv1,
                bf16_to_f32(qp1[d0 + 2]) * q_inv1, bf16_to_f32(qp1[d0 + 3]) * q_inv1);
            q_frag[kt][3] = attn_pack_e4m3x4(
                bf16_to_f32(qp1[d1 + 0]) * q_inv1, bf16_to_f32(qp1[d1 + 1]) * q_inv1,
                bf16_to_f32(qp1[d1 + 2]) * q_inv1, bf16_to_f32(qp1[d1 + 3]) * q_inv1);
        } else {
            q_frag[kt][1] = 0u; q_frag[kt][3] = 0u;
        }
    }

    float acc[kDt][4];
#pragma unroll
    for (int dt = 0; dt < kDt; ++dt) {
        acc[dt][0] = 0.0f; acc[dt][1] = 0.0f;
        acc[dt][2] = 0.0f; acc[dt][3] = 0.0f;
    }
    float m0 = -INFINITY, l0 = 0.0f;
    float m1 = -INFINITY, l1 = 0.0f;

    const float kds = kdes ? kdes[(int64_t)s * kv_heads + kh] : 1.0f;
    const float vds = vdes ? vdes[(int64_t)s * kv_heads + kh] : 1.0f;
    const float scale_log2_r0 = (scale * kds) * q_sc0 * kLog2e;
    const float scale_log2_r1 = (scale * kds) * q_sc1 * kLog2e;
    const int64_t bt_row = (int64_t)s * bt_rs;
    const int64_t kv_h   = (int64_t)kh * sh;
    const uint8_t* kv_bytes = reinterpret_cast<const uint8_t*>(kv);
    const uint32_t ubs = (uint32_t)block_size;

    const int lane_k = lane >> 3;
    const int lane_d = lane & 7;
    const int k_src_lane = lane_k << 3;
    const uint32_t sel01 = 0x0040u + (uint32_t)lane_k * 0x0011u;

    for (int64_t j0 = blk_jlo; j0 < blk_jhi; j0 += kBN) {
        bool local_all_valid = true;
        bool local_bad_v = false;
#pragma unroll
        for (int wp = 0; wp < 2; ++wp) {
            const int w = wp * 8 + warp;
            const int k = attn_v_inv_perm_k(w, lane_k);
            const int64_t j = j0 + k;
            int blk = -1, off_in_blk = 0;
            if (lane_d == 0 && j < blk_jhi) {
                const uint32_t uj = (uint32_t)j;
                const uint32_t bi = uj / ubs;
                off_in_blk = (int)(uj - bi * ubs);
                blk = bt[bt_row + (int64_t)bi * bt_cs];
            }
            blk        = __shfl_sync(0xFFFFFFFFu, blk, k_src_lane);
            off_in_blk = __shfl_sync(0xFFFFFFFFu, off_in_blk, k_src_lane);
            if (lane_d == 0) sm->sValid[k] = (blk >= 0) ? 1u : 0u;
            if (blk < 0) local_all_valid = false;
            const int64_t row_base = (blk >= 0) ? ((int64_t)blk * sb + kv_h + (int64_t)off_in_blk * so) : 0;

#pragma unroll
            for (int d_chunk = 0; d_chunk < kHD; d_chunk += 32) {
                const int d4 = d_chunk + lane_d * 4;
                uint32_t kw = 0u, vw = 0u;
                if (blk >= 0) {
                    kw = *reinterpret_cast<const uint32_t*>(kv_bytes + row_base + d4);
                    vw = *reinterpret_cast<const uint32_t*>(kv_bytes + row_base + kHD + d4);
                    if (attn_has_e4m3_nan4(vw)) local_bad_v = true;
                }
                *reinterpret_cast<uint32_t*>(&sm->sK[k][d4]) = kw;
                const uint32_t v0 = __shfl_sync(0xFFFFFFFFu, vw, lane_d +  0);
                const uint32_t v1 = __shfl_sync(0xFFFFFFFFu, vw, lane_d +  8);
                const uint32_t v2 = __shfl_sync(0xFFFFFFFFu, vw, lane_d + 16);
                const uint32_t v3 = __shfl_sync(0xFFFFFFFFu, vw, lane_d + 24);
                const uint32_t vt = __byte_perm(__byte_perm(v0, v1, sel01),
                                                __byte_perm(v2, v3, sel01), 0x5410u);
                const int d_row = d_chunk + lane_d * 4 + lane_k;
                *reinterpret_cast<uint32_t*>(&sm->sVT[d_row][attn_svt_swz_w(d_row, w) << 2]) = vt;
            }
        }
        const bool tile_all_valid =
            __syncthreads_and(local_all_valid) &&
            (!causal || (j0 + kBN - 1 <= blk_min_pos)) &&
            (window <= 0 || (j0 >= blk_max_pos - window + 1 &&
                             (causal || j0 + kBN - 1 < blk_min_pos + window)));
        const bool bad_v = __syncthreads_or(local_bad_v) && !tile_all_valid;

        float sc[8][4];
#pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            sc[nt][0] = 0.0f; sc[nt][1] = 0.0f; sc[nt][2] = 0.0f; sc[nt][3] = 0.0f;
        }
#pragma unroll
        for (int kt = 0; kt < kKt; ++kt) {
            const int d0 = d_base + kt * 32 + 4 * tid_g;
            const int d1 = d0 + 16;
#pragma unroll
            for (int nt = 0; nt < 8; ++nt) {
                const int k_row = nt * 8 + gid;
                const uint32_t kb0 = *reinterpret_cast<const uint32_t*>(&sm->sK[k_row][d0]);
                const uint32_t kb1 = *reinterpret_cast<const uint32_t*>(&sm->sK[k_row][d1]);
                cu_mma_m16n8k32_e4m3(
                    sc[nt][0], sc[nt][1], sc[nt][2], sc[nt][3],
                    q_frag[kt][0], q_frag[kt][1], q_frag[kt][2], q_frag[kt][3],
                    kb0, kb1,
                    sc[nt][0], sc[nt][1], sc[nt][2], sc[nt][3]);
            }
        }

        if (wx == 0) {
#pragma unroll
            for (int nt = 0; nt < 8; ++nt) {
                const int c0 = nt * 8 + 2 * tid_g;
                *reinterpret_cast<float2*>(&sm->sSc[wy][gid][c0])     = make_float2(sc[nt][0], sc[nt][1]);
                *reinterpret_cast<float2*>(&sm->sSc[wy][gid + 8][c0]) = make_float2(sc[nt][2], sc[nt][3]);
            }
        }
        asm volatile("bar.sync %0, 64;" :: "r"(wy + 1) : "memory");
        if (wx == 1) {
#pragma unroll
            for (int nt = 0; nt < 8; ++nt) {
                const int c0 = nt * 8 + 2 * tid_g;
                const float2 p0 = *reinterpret_cast<const float2*>(&sm->sSc[wy][gid][c0]);
                const float2 p1 = *reinterpret_cast<const float2*>(&sm->sSc[wy][gid + 8][c0]);
                sc[nt][0] += p0.x; sc[nt][1] += p0.y;
                sc[nt][2] += p1.x; sc[nt][3] += p1.y;
                *reinterpret_cast<float2*>(&sm->sSc[wy][gid][c0])     = make_float2(sc[nt][0], sc[nt][1]);
                *reinterpret_cast<float2*>(&sm->sSc[wy][gid + 8][c0]) = make_float2(sc[nt][2], sc[nt][3]);
            }
        }
        asm volatile("bar.sync %0, 64;" :: "r"(wy + 1) : "memory");
        if (wx == 0) {
#pragma unroll
            for (int nt = 0; nt < 8; ++nt) {
                const int c0 = nt * 8 + 2 * tid_g;
                const float2 p0 = *reinterpret_cast<const float2*>(&sm->sSc[wy][gid][c0]);
                const float2 p1 = *reinterpret_cast<const float2*>(&sm->sSc[wy][gid + 8][c0]);
                sc[nt][0] = p0.x; sc[nt][1] = p0.y;
                sc[nt][2] = p1.x; sc[nt][3] = p1.y;
            }
        }

        float tm0 = -INFINITY, tm1 = -INFINITY;
        if (tile_all_valid) {
#pragma unroll
            for (int nt = 0; nt < 8; ++nt) {
                sc[nt][0] *= scale_log2_r0; sc[nt][1] *= scale_log2_r0;
                sc[nt][2] *= scale_log2_r1; sc[nt][3] *= scale_log2_r1;
                tm0 = fmaxf(tm0, fmaxf(sc[nt][0], sc[nt][1]));
                tm1 = fmaxf(tm1, fmaxf(sc[nt][2], sc[nt][3]));
            }
        } else {
#pragma unroll
            for (int nt = 0; nt < 8; ++nt) {
                const int k0 = nt * 8 + 2 * tid_g;
                const int k1 = k0 + 1;
                const int64_t j_a = j0 + k0, j_b = j0 + k1;
                const bool v_a = (sm->sValid[k0] != 0u), v_b = (sm->sValid[k1] != 0u);
                auto ok_fn = [&](bool v, int64_t j, int64_t pos) -> bool {
                    if (!v) return false;
                    if (causal && j > pos) return false;
                    if (window > 0) {
                        if (j < pos - window + 1) return false;
                        if (!causal && j >= pos + window) return false;
                    }
                    return true;
                };
                sc[nt][0] = ok_fn(v_a, j_a, pos0) ? (sc[nt][0] * scale_log2_r0) : -INFINITY;
                sc[nt][1] = ok_fn(v_b, j_b, pos0) ? (sc[nt][1] * scale_log2_r0) : -INFINITY;
                sc[nt][2] = ok_fn(v_a, j_a, pos1) ? (sc[nt][2] * scale_log2_r1) : -INFINITY;
                sc[nt][3] = ok_fn(v_b, j_b, pos1) ? (sc[nt][3] * scale_log2_r1) : -INFINITY;
                tm0 = fmaxf(tm0, fmaxf(sc[nt][0], sc[nt][1]));
                tm1 = fmaxf(tm1, fmaxf(sc[nt][2], sc[nt][3]));
            }
        }
        tm0 = fmaxf(tm0, __shfl_xor_sync(0xFFFFFFFFu, tm0, 1));
        tm0 = fmaxf(tm0, __shfl_xor_sync(0xFFFFFFFFu, tm0, 2));
        tm1 = fmaxf(tm1, __shfl_xor_sync(0xFFFFFFFFu, tm1, 1));
        tm1 = fmaxf(tm1, __shfl_xor_sync(0xFFFFFFFFu, tm1, 2));

        const float nm0 = fmaxf(m0, tm0);
        const float nm1 = fmaxf(m1, tm1);
        const float a0  = (m0 > -INFINITY) ? ((nm0 > m0) ? attn_exp2(m0 - nm0) : 1.0f) : 0.0f;
        const float a1  = (m1 > -INFINITY) ? ((nm1 > m1) ? attn_exp2(m1 - nm1) : 1.0f) : 0.0f;
        if (a0 != 1.0f) {
#pragma unroll
            for (int dt = 0; dt < kDt; ++dt) { acc[dt][0] *= a0; acc[dt][1] *= a0; }
        }
        if (a1 != 1.0f) {
#pragma unroll
            for (int dt = 0; dt < kDt; ++dt) { acc[dt][2] *= a1; acc[dt][3] *= a1; }
        }

        float tl0 = 0.0f, tl1 = 0.0f;
        uint32_t p_reg[2][4];
#pragma unroll
        for (int kp = 0; kp < 2; ++kp) {
            const int n0 = 4 * kp;
            float p0[8], p1[8];
#pragma unroll
            for (int q_i = 0; q_i < 4; ++q_i) {
                const int nt = n0 + q_i;
                if (tile_all_valid) {
                    p0[2 * q_i + 0] = attn_exp2(sc[nt][0] - nm0);
                    p0[2 * q_i + 1] = attn_exp2(sc[nt][1] - nm0);
                    p1[2 * q_i + 0] = attn_exp2(sc[nt][2] - nm1);
                    p1[2 * q_i + 1] = attn_exp2(sc[nt][3] - nm1);
                } else {
                    p0[2 * q_i + 0] = (sc[nt][0] != -INFINITY) ? attn_exp2(sc[nt][0] - nm0) : 0.0f;
                    p0[2 * q_i + 1] = (sc[nt][1] != -INFINITY) ? attn_exp2(sc[nt][1] - nm0) : 0.0f;
                    p1[2 * q_i + 0] = (sc[nt][2] != -INFINITY) ? attn_exp2(sc[nt][2] - nm1) : 0.0f;
                    p1[2 * q_i + 1] = (sc[nt][3] != -INFINITY) ? attn_exp2(sc[nt][3] - nm1) : 0.0f;
                }
                tl0 += p0[2 * q_i + 0] + p0[2 * q_i + 1];
                tl1 += p1[2 * q_i + 0] + p1[2 * q_i + 1];
            }
            p_reg[kp][0] = attn_pack_e4m3x4(p0[0] * kPScale, p0[1] * kPScale, p0[2] * kPScale, p0[3] * kPScale);
            p_reg[kp][1] = attn_pack_e4m3x4(p1[0] * kPScale, p1[1] * kPScale, p1[2] * kPScale, p1[3] * kPScale);
            p_reg[kp][2] = attn_pack_e4m3x4(p0[4] * kPScale, p0[5] * kPScale, p0[6] * kPScale, p0[7] * kPScale);
            p_reg[kp][3] = attn_pack_e4m3x4(p1[4] * kPScale, p1[5] * kPScale, p1[6] * kPScale, p1[7] * kPScale);
        }
        tl0 += __shfl_xor_sync(0xFFFFFFFFu, tl0, 1);
        tl0 += __shfl_xor_sync(0xFFFFFFFFu, tl0, 2);
        tl1 += __shfl_xor_sync(0xFFFFFFFFu, tl1, 1);
        tl1 += __shfl_xor_sync(0xFFFFFFFFu, tl1, 2);
        l0 = fmaf(l0, a0, tl0);
        l1 = fmaf(l1, a1, tl1);
        m0 = nm0; m1 = nm1;

        if (!bad_v) {
#pragma unroll
            for (int kp = 0; kp < 2; ++kp) {
                const int w0 = kp * 8 + tid_g;
                const int w1 = w0 + 4;
#pragma unroll
                for (int dt = 0; dt < kDt; ++dt) {
                    const int d_row = d_base + dt * 8 + gid;
                    const uint32_t vb0 = *reinterpret_cast<const uint32_t*>(&sm->sVT[d_row][attn_svt_swz_w(d_row, w0) << 2]);
                    const uint32_t vb1 = *reinterpret_cast<const uint32_t*>(&sm->sVT[d_row][attn_svt_swz_w(d_row, w1) << 2]);
                    cu_mma_m16n8k32_e4m3(
                        acc[dt][0], acc[dt][1], acc[dt][2], acc[dt][3],
                        p_reg[kp][0], p_reg[kp][1], p_reg[kp][2], p_reg[kp][3],
                        vb0, vb1,
                        acc[dt][0], acc[dt][1], acc[dt][2], acc[dt][3]);
                }
            }
        } else {
            const int base_lane = gid * 4;
            auto ok_k = [&](int kk, int64_t pos) -> bool {
                if (sm->sValid[kk] == 0u) return false;
                const int64_t j = j0 + kk;
                if (causal && j > pos) return false;
                if (window > 0) {
                    if (j < pos - window + 1) return false;
                    if (!causal && j >= pos + window) return false;
                }
                return true;
            };
#pragma unroll
            for (int nt = 0; nt < 8; ++nt) {
                for (int kl = 0; kl < 8; ++kl) {
                    const int kk = nt * 8 + kl;
                    const int tg = kl >> 1;
                    const int p_odd = kl & 1;
                    const int src = base_lane + tg;
                    const float s_r0 = __shfl_sync(0xFFFFFFFFu, p_odd ? sc[nt][1] : sc[nt][0], src);
                    const float s_r1 = __shfl_sync(0xFFFFFFFFu, p_odd ? sc[nt][3] : sc[nt][2], src);
                    const bool k0_ok = ok_k(kk, pos0) && (s_r0 != -INFINITY);
                    const bool k1_ok = ok_k(kk, pos1) && (s_r1 != -INFINITY);
                    if (k0_ok || k1_ok) {
                        const float pr0 = k0_ok ? (attn_exp2(s_r0 - nm0) * kPScale) : 0.0f;
                        const float pr1 = k1_ok ? (attn_exp2(s_r1 - nm1) * kPScale) : 0.0f;
                        const int kperm = attn_fp8_v_perm(kk);
                        const int kw = kperm >> 2;
                        const int kb_byte = kperm & 3;
#pragma unroll
                        for (int dt = 0; dt < kDt; ++dt) {
                            const int d0 = d_base + dt * 8 + 2 * tid_g;
                            const int c0 = (attn_svt_swz_w(d0, kw) << 2) | kb_byte;
                            const int c1 = (attn_svt_swz_w(d0 + 1, kw) << 2) | kb_byte;
                            const uint16_t pair = (uint16_t)sm->sVT[d0][c0] | ((uint16_t)sm->sVT[d0 + 1][c1] << 8);
                            float vd0, vd1;
                            attn_e4m3x2_to_f32(pair, vd0, vd1);
                            if (k0_ok) { acc[dt][0] = fmaf(pr0, vd0, acc[dt][0]); acc[dt][1] = fmaf(pr0, vd1, acc[dt][1]); }
                            if (k1_ok) { acc[dt][2] = fmaf(pr1, vd0, acc[dt][2]); acc[dt][3] = fmaf(pr1, vd1, acc[dt][3]); }
                        }
                    }
                }
            }
        }
        __syncthreads();
    }

    const float inv0 = (l0 > 0.0f) ? (vds / (kPScale * l0)) : 0.0f;
    const float inv1 = (l1 > 0.0f) ? (vds / (kPScale * l1)) : 0.0f;
    if (valid_r0) {
        uint16_t* op = out + (int64_t)(slo + r0) * o_rs + (int64_t)h * o_hs + d_base;
#pragma unroll
        for (int dt = 0; dt < kDt; ++dt) {
            op[dt * 8 + 2 * tid_g + 0] = f32_to_bf16(acc[dt][0] * inv0);
            op[dt * 8 + 2 * tid_g + 1] = f32_to_bf16(acc[dt][1] * inv0);
        }
    }
    if (valid_r1) {
        uint16_t* op = out + (int64_t)(slo + r1) * o_rs + (int64_t)h * o_hs + d_base;
#pragma unroll
        for (int dt = 0; dt < kDt; ++dt) {
            op[dt * 8 + 2 * tid_g + 0] = f32_to_bf16(acc[dt][2] * inv1);
            op[dt * 8 + 2 * tid_g + 1] = f32_to_bf16(acc[dt][3] * inv1);
        }
    }
#endif
}

/* ================================================================== 2a-bf16-512. 8-warp BF16 FA2 (HD=512, sm_80+)
 * 4x2 warp grid (8 warps = 256 threads): kBM = 64 (2x old 4-warp kernel), kBN = 32.
 * Coexisting sK[32][520] (33.3 KB) + sVT[512][34] (34.8 KB) + sSc[4][16][36] (9.2 KB) = 77.3 KB <= 99 KB:
 *   - Eliminates mid-loop K->V overwrite barrier (single-pass K+V load!).
 *   - Uses 2-warp named barriers bar.sync (wy+1), 64 + float2 score exchange. */
struct Bf16Fa512Smem {
    uint16_t sK[32][512 + 8];   /* 33,280 B */
    uint16_t sVT[512][32 + 2];  /* 34,816 B (odd dwords -> 0 bank conflicts on u32 LDS) */
    float    sSc[4][16][32 + 4];/*  9,216 B (8B-aligned float2) */
    uint8_t  sValid[32];        /*     32 B -> 77,344 B (75.5 KiB <= 99 KiB) */
};

__global__ __launch_bounds__(256, 1) void attn_paged_flash_prefill_bf16_hd512_kernel(
    const uint16_t* __restrict__ q, const void* __restrict__ kv,
    const int32_t* __restrict__ bt, const int32_t* __restrict__ su,
    const float* __restrict__ kdes, const float* __restrict__ vdes,
    const int32_t* __restrict__ cus, uint16_t* __restrict__ out,
    int rows, int q_heads, int kv_heads, int gqa, int block_size,
    int causal, int window, float scale, int n_seq, int q_len, int64_t jcap,
    int64_t q_rs, int64_t q_hs, int64_t o_rs, int64_t o_hs,
    int64_t bt_rs, int64_t bt_cs, int64_t sb, int64_t sh, int64_t so) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    constexpr int kHD = 512;
    constexpr int kBM = 64;
    constexpr int kBN = 32;
    constexpr int kKt = 16; /* 256 / 16 */
    constexpr int kDt = 32; /* 256 / 8 */

    extern __shared__ uint8_t sm_raw[];
    Bf16Fa512Smem* sm = reinterpret_cast<Bf16Fa512Smem*>(sm_raw);

    const int q_tile = (int)blockIdx.x;
    const int s      = (int)blockIdx.y;
    const int h      = (int)blockIdx.z;
    const int kh     = h / gqa;
    if (s >= n_seq || h >= q_heads) return;

    const int slo    = cus ? cus[s] : (s * q_len);
    const int shi    = cus ? cus[s + 1] : (slo + q_len);
    const int qlen_s = shi - slo;
    const int q0     = q_tile * kBM;
    if (qlen_s <= 0 || q0 >= qlen_s) return;

    const int tid    = (int)threadIdx.x;
    const int warp   = tid >> 5;
    const int lane   = tid & 31;
    const int wy     = warp >> 1;
    const int wx     = warp & 1;
    const int d_base = wx * 256;
    const int gid    = lane >> 2;
    const int tid_g  = lane & 3;

    const int64_t ctx = (int64_t)su[s];
    const int r0 = q0 + wy * 16 + gid;
    const int r1 = r0 + 8;
    const bool valid_r0 = (r0 < qlen_s) && (slo + r0 < rows);
    const bool valid_r1 = (r1 < qlen_s) && (slo + r1 < rows);
    const int64_t pos0 = ctx - qlen_s + r0;
    const int64_t pos1 = ctx - qlen_s + r1;

    const int q_end = (q0 + kBM < qlen_s) ? (q0 + kBM) : qlen_s;
    const int64_t blk_min_pos = ctx - qlen_s + q0;
    const int64_t blk_max_pos = ctx - qlen_s + (q_end - 1);

    int64_t blk_jlo = 0;
    int64_t blk_jhi = (ctx < jcap) ? ctx : jcap;
    if (causal && blk_max_pos + 1 < blk_jhi) blk_jhi = blk_max_pos + 1;
    if (window > 0) {
        const int64_t wlo = blk_min_pos - window + 1;
        if (wlo > blk_jlo) blk_jlo = wlo;
        if (!causal) {
            const int64_t whi = blk_max_pos + window;
            if (whi < blk_jhi) blk_jhi = whi;
        }
    }

    if (blk_jhi <= blk_jlo) {
        if (valid_r0) {
            uint16_t* op = out + (int64_t)(slo + r0) * o_rs + (int64_t)h * o_hs + d_base;
#pragma unroll
            for (int dt = 0; dt < kDt; ++dt) {
                op[dt * 8 + 2 * tid_g + 0] = 0;
                op[dt * 8 + 2 * tid_g + 1] = 0;
            }
        }
        if (valid_r1) {
            uint16_t* op = out + (int64_t)(slo + r1) * o_rs + (int64_t)h * o_hs + d_base;
#pragma unroll
            for (int dt = 0; dt < kDt; ++dt) {
                op[dt * 8 + 2 * tid_g + 0] = 0;
                op[dt * 8 + 2 * tid_g + 1] = 0;
            }
        }
        return;
    }

    uint32_t q_frag[kKt][4];
    const uint16_t* qp0 = valid_r0 ? (q + (int64_t)(slo + r0) * q_rs + (int64_t)h * q_hs + d_base) : nullptr;
    const uint16_t* qp1 = valid_r1 ? (q + (int64_t)(slo + r1) * q_rs + (int64_t)h * q_hs + d_base) : nullptr;
#pragma unroll
    for (int kt = 0; kt < kKt; ++kt) {
        const int d0 = kt * 16 + 2 * tid_g;
        const int d1 = d0 + 8;
        q_frag[kt][0] = qp0 ? *reinterpret_cast<const uint32_t*>(qp0 + d0) : 0u;
        q_frag[kt][1] = qp1 ? *reinterpret_cast<const uint32_t*>(qp1 + d0) : 0u;
        q_frag[kt][2] = qp0 ? *reinterpret_cast<const uint32_t*>(qp0 + d1) : 0u;
        q_frag[kt][3] = qp1 ? *reinterpret_cast<const uint32_t*>(qp1 + d1) : 0u;
    }

    float acc[kDt][4];
#pragma unroll
    for (int dt = 0; dt < kDt; ++dt) {
        acc[dt][0] = 0.0f; acc[dt][1] = 0.0f;
        acc[dt][2] = 0.0f; acc[dt][3] = 0.0f;
    }
    float m0 = -INFINITY, l0 = 0.0f;
    float m1 = -INFINITY, l1 = 0.0f;

    const float kds = kdes ? kdes[(int64_t)s * kv_heads + kh] : 1.0f;
    const float vds = vdes ? vdes[(int64_t)s * kv_heads + kh] : 1.0f;
    const float scale_log2 = (scale * kds) * kLog2e;
    const int64_t bt_row = (int64_t)s * bt_rs;
    const int64_t kv_h   = (int64_t)kh * sh;
    const uint16_t* kv_u16 = reinterpret_cast<const uint16_t*>(kv);
    const uint32_t ubs = (uint32_t)block_size;

    const int k_local = wy;                    /* 4 keys per pass (2 warps/key) */
    const int d8      = wx * 256 + lane * 8;   /* 0..504 step 8 */

    for (int64_t j0 = blk_jlo; j0 < blk_jhi; j0 += kBN) {
        bool local_all_valid = true;
        bool local_bad_v = false;
#pragma unroll
        for (int kb = 0; kb < kBN; kb += 4) {
            const int k = kb + k_local;
            const int64_t j = j0 + k;
            int blk = -1, off_in_blk = 0;
            if (lane == 0 && j < blk_jhi) {
                const uint32_t uj = (uint32_t)j;
                const uint32_t bi = uj / ubs;
                off_in_blk = (int)(uj - bi * ubs);
                blk = bt[bt_row + (int64_t)bi * bt_cs];
            }
            blk        = __shfl_sync(0xFFFFFFFFu, blk, 0);
            off_in_blk = __shfl_sync(0xFFFFFFFFu, off_in_blk, 0);
            if (d8 == 0) sm->sValid[k] = (blk >= 0) ? 1u : 0u;
            if (blk < 0) local_all_valid = false;

            if (blk >= 0) {
                const int64_t row_base = (int64_t)blk * sb + kv_h + (int64_t)off_in_blk * so;
                *reinterpret_cast<uint4*>(&sm->sK[k][d8]) = *reinterpret_cast<const uint4*>(kv_u16 + row_base + d8);
                const uint4 vv4 = *reinterpret_cast<const uint4*>(kv_u16 + row_base + kHD + d8);
                const uint32_t vw[4] = { vv4.x, vv4.y, vv4.z, vv4.w };
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const uint16_t v0 = (uint16_t)(vw[i] & 0xFFFFu);
                    const uint16_t v1 = (uint16_t)(vw[i] >> 16);
                    if (((v0 & 0x7F80u) == 0x7F80u) || ((v1 & 0x7F80u) == 0x7F80u)) local_bad_v = true;
                    sm->sVT[d8 + 2 * i + 0][k] = v0;
                    sm->sVT[d8 + 2 * i + 1][k] = v1;
                }
            } else {
                *reinterpret_cast<uint4*>(&sm->sK[k][d8]) = make_uint4(0u, 0u, 0u, 0u);
#pragma unroll
                for (int i = 0; i < 8; ++i) sm->sVT[d8 + i][k] = 0;
            }
        }
        const bool tile_all_valid =
            __syncthreads_and(local_all_valid) &&
            (!causal || (j0 + kBN - 1 <= blk_min_pos)) &&
            (window <= 0 || (j0 >= blk_max_pos - window + 1 &&
                             (causal || j0 + kBN - 1 < blk_min_pos + window)));
        const bool bad_v = __syncthreads_or(local_bad_v) && !tile_all_valid;

        float sc[4][4];
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            sc[nt][0] = 0.0f; sc[nt][1] = 0.0f; sc[nt][2] = 0.0f; sc[nt][3] = 0.0f;
        }
#pragma unroll
        for (int kt = 0; kt < kKt; ++kt) {
            const int d0 = d_base + kt * 16 + 2 * tid_g;
            const int d1 = d0 + 8;
#pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                const int k_row = nt * 8 + gid;
                const uint32_t kb0 = *reinterpret_cast<const uint32_t*>(&sm->sK[k_row][d0]);
                const uint32_t kb1 = *reinterpret_cast<const uint32_t*>(&sm->sK[k_row][d1]);
                cu_mma_m16n8k16_bf16(
                    sc[nt][0], sc[nt][1], sc[nt][2], sc[nt][3],
                    q_frag[kt][0], q_frag[kt][1], q_frag[kt][2], q_frag[kt][3],
                    kb0, kb1,
                    sc[nt][0], sc[nt][1], sc[nt][2], sc[nt][3]);
            }
        }

        if (wx == 0) {
#pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                const int c0 = nt * 8 + 2 * tid_g;
                *reinterpret_cast<float2*>(&sm->sSc[wy][gid][c0])     = make_float2(sc[nt][0], sc[nt][1]);
                *reinterpret_cast<float2*>(&sm->sSc[wy][gid + 8][c0]) = make_float2(sc[nt][2], sc[nt][3]);
            }
        }
        asm volatile("bar.sync %0, 64;" :: "r"(wy + 1) : "memory");
        if (wx == 1) {
#pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                const int c0 = nt * 8 + 2 * tid_g;
                const float2 p0 = *reinterpret_cast<const float2*>(&sm->sSc[wy][gid][c0]);
                const float2 p1 = *reinterpret_cast<const float2*>(&sm->sSc[wy][gid + 8][c0]);
                sc[nt][0] += p0.x; sc[nt][1] += p0.y;
                sc[nt][2] += p1.x; sc[nt][3] += p1.y;
                *reinterpret_cast<float2*>(&sm->sSc[wy][gid][c0])     = make_float2(sc[nt][0], sc[nt][1]);
                *reinterpret_cast<float2*>(&sm->sSc[wy][gid + 8][c0]) = make_float2(sc[nt][2], sc[nt][3]);
            }
        }
        asm volatile("bar.sync %0, 64;" :: "r"(wy + 1) : "memory");
        if (wx == 0) {
#pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                const int c0 = nt * 8 + 2 * tid_g;
                const float2 p0 = *reinterpret_cast<const float2*>(&sm->sSc[wy][gid][c0]);
                const float2 p1 = *reinterpret_cast<const float2*>(&sm->sSc[wy][gid + 8][c0]);
                sc[nt][0] = p0.x; sc[nt][1] = p0.y;
                sc[nt][2] = p1.x; sc[nt][3] = p1.y;
            }
        }

        float tm0 = -INFINITY, tm1 = -INFINITY;
        if (tile_all_valid) {
#pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                sc[nt][0] *= scale_log2; sc[nt][1] *= scale_log2;
                sc[nt][2] *= scale_log2; sc[nt][3] *= scale_log2;
                tm0 = fmaxf(tm0, fmaxf(sc[nt][0], sc[nt][1]));
                tm1 = fmaxf(tm1, fmaxf(sc[nt][2], sc[nt][3]));
            }
        } else {
#pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                const int k0 = nt * 8 + 2 * tid_g;
                const int k1 = k0 + 1;
                const int64_t j_a = j0 + k0, j_b = j0 + k1;
                const bool v_a = (sm->sValid[k0] != 0u), v_b = (sm->sValid[k1] != 0u);
                auto ok_fn = [&](bool v, int64_t j, int64_t pos) -> bool {
                    if (!v) return false;
                    if (causal && j > pos) return false;
                    if (window > 0) {
                        if (j < pos - window + 1) return false;
                        if (!causal && j >= pos + window) return false;
                    }
                    return true;
                };
                sc[nt][0] = ok_fn(v_a, j_a, pos0) ? (sc[nt][0] * scale_log2) : -INFINITY;
                sc[nt][1] = ok_fn(v_b, j_b, pos0) ? (sc[nt][1] * scale_log2) : -INFINITY;
                sc[nt][2] = ok_fn(v_a, j_a, pos1) ? (sc[nt][2] * scale_log2) : -INFINITY;
                sc[nt][3] = ok_fn(v_b, j_b, pos1) ? (sc[nt][3] * scale_log2) : -INFINITY;
                tm0 = fmaxf(tm0, fmaxf(sc[nt][0], sc[nt][1]));
                tm1 = fmaxf(tm1, fmaxf(sc[nt][2], sc[nt][3]));
            }
        }
        tm0 = fmaxf(tm0, __shfl_xor_sync(0xFFFFFFFFu, tm0, 1));
        tm0 = fmaxf(tm0, __shfl_xor_sync(0xFFFFFFFFu, tm0, 2));
        tm1 = fmaxf(tm1, __shfl_xor_sync(0xFFFFFFFFu, tm1, 1));
        tm1 = fmaxf(tm1, __shfl_xor_sync(0xFFFFFFFFu, tm1, 2));

        const float nm0 = fmaxf(m0, tm0);
        const float nm1 = fmaxf(m1, tm1);
        const float a0  = (m0 > -INFINITY) ? ((nm0 > m0) ? attn_exp2(m0 - nm0) : 1.0f) : 0.0f;
        const float a1  = (m1 > -INFINITY) ? ((nm1 > m1) ? attn_exp2(m1 - nm1) : 1.0f) : 0.0f;
        if (a0 != 1.0f) {
#pragma unroll
            for (int dt = 0; dt < kDt; ++dt) { acc[dt][0] *= a0; acc[dt][1] *= a0; }
        }
        if (a1 != 1.0f) {
#pragma unroll
            for (int dt = 0; dt < kDt; ++dt) { acc[dt][2] *= a1; acc[dt][3] *= a1; }
        }

        float tl0 = 0.0f, tl1 = 0.0f;
        uint32_t p_reg[2][4];
#pragma unroll
        for (int kp = 0; kp < 2; ++kp) {
            const int nt0 = 2 * kp, nt1 = nt0 + 1;
            const float p00 = (tile_all_valid || sc[nt0][0] != -INFINITY) ? attn_exp2(sc[nt0][0] - nm0) : 0.0f;
            const float p01 = (tile_all_valid || sc[nt0][1] != -INFINITY) ? attn_exp2(sc[nt0][1] - nm0) : 0.0f;
            const float p02 = (tile_all_valid || sc[nt0][2] != -INFINITY) ? attn_exp2(sc[nt0][2] - nm1) : 0.0f;
            const float p03 = (tile_all_valid || sc[nt0][3] != -INFINITY) ? attn_exp2(sc[nt0][3] - nm1) : 0.0f;
            const float p10 = (tile_all_valid || sc[nt1][0] != -INFINITY) ? attn_exp2(sc[nt1][0] - nm0) : 0.0f;
            const float p11 = (tile_all_valid || sc[nt1][1] != -INFINITY) ? attn_exp2(sc[nt1][1] - nm0) : 0.0f;
            const float p12 = (tile_all_valid || sc[nt1][2] != -INFINITY) ? attn_exp2(sc[nt1][2] - nm1) : 0.0f;
            const float p13 = (tile_all_valid || sc[nt1][3] != -INFINITY) ? attn_exp2(sc[nt1][3] - nm1) : 0.0f;
            tl0 += (p00 + p01) + (p10 + p11);
            tl1 += (p02 + p03) + (p12 + p13);
            p_reg[kp][0] = pack_bf16x2(p00, p01); p_reg[kp][1] = pack_bf16x2(p02, p03);
            p_reg[kp][2] = pack_bf16x2(p10, p11); p_reg[kp][3] = pack_bf16x2(p12, p13);
        }
        tl0 += __shfl_xor_sync(0xFFFFFFFFu, tl0, 1);
        tl0 += __shfl_xor_sync(0xFFFFFFFFu, tl0, 2);
        tl1 += __shfl_xor_sync(0xFFFFFFFFu, tl1, 1);
        tl1 += __shfl_xor_sync(0xFFFFFFFFu, tl1, 2);
        l0 = fmaf(l0, a0, tl0);
        l1 = fmaf(l1, a1, tl1);
        m0 = nm0; m1 = nm1;

        if (!bad_v) {
#pragma unroll
            for (int kp = 0; kp < 2; ++kp) {
                const int k_off0 = kp * 16 + 2 * tid_g;
                const int k_off1 = k_off0 + 8;
#pragma unroll
                for (int dt = 0; dt < kDt; ++dt) {
                    const int d_row = d_base + dt * 8 + gid;
                    const uint32_t vb0 = *reinterpret_cast<const uint32_t*>(&sm->sVT[d_row][k_off0]);
                    const uint32_t vb1 = *reinterpret_cast<const uint32_t*>(&sm->sVT[d_row][k_off1]);
                    cu_mma_m16n8k16_bf16(
                        acc[dt][0], acc[dt][1], acc[dt][2], acc[dt][3],
                        p_reg[kp][0], p_reg[kp][1], p_reg[kp][2], p_reg[kp][3],
                        vb0, vb1,
                        acc[dt][0], acc[dt][1], acc[dt][2], acc[dt][3]);
                }
            }
        } else {
            const int base_lane = gid * 4;
            auto ok_k = [&](int kk, int64_t pos) -> bool {
                if (sm->sValid[kk] == 0u) return false;
                const int64_t j = j0 + kk;
                if (causal && j > pos) return false;
                if (window > 0) {
                    if (j < pos - window + 1) return false;
                    if (!causal && j >= pos + window) return false;
                }
                return true;
            };
            for (int kk = 0; kk < kBN; ++kk) {
                const int kp = kk >> 4;
                const int kl = kk & 15;
                const int src = base_lane + ((kl & 7) >> 1);
                const uint32_t pk0 = __shfl_sync(0xFFFFFFFFu, (kl < 8) ? p_reg[kp][0] : p_reg[kp][2], src);
                const uint32_t pk1 = __shfl_sync(0xFFFFFFFFu, (kl < 8) ? p_reg[kp][1] : p_reg[kp][3], src);
                const float pr0 = bf16_to_f32((uint16_t)((kl & 1) ? (pk0 >> 16) : (pk0 & 0xFFFFu)));
                const float pr1 = bf16_to_f32((uint16_t)((kl & 1) ? (pk1 >> 16) : (pk1 & 0xFFFFu)));
                const bool k0_ok = ok_k(kk, pos0);
                const bool k1_ok = ok_k(kk, pos1);
                if (k0_ok || k1_ok) {
#pragma unroll
                    for (int dt = 0; dt < kDt; ++dt) {
                        const int d0 = d_base + dt * 8 + 2 * tid_g;
                        const float vd0 = bf16_to_f32(sm->sVT[d0][kk]);
                        const float vd1 = bf16_to_f32(sm->sVT[d0 + 1][kk]);
                        if (k0_ok) { acc[dt][0] = fmaf(pr0, vd0, acc[dt][0]); acc[dt][1] = fmaf(pr0, vd1, acc[dt][1]); }
                        if (k1_ok) { acc[dt][2] = fmaf(pr1, vd0, acc[dt][2]); acc[dt][3] = fmaf(pr1, vd1, acc[dt][3]); }
                    }
                }
            }
        }
        __syncthreads();
    }

    const float inv0 = (l0 > 0.0f) ? (vds / l0) : 0.0f;
    const float inv1 = (l1 > 0.0f) ? (vds / l1) : 0.0f;
    if (valid_r0) {
        uint16_t* op = out + (int64_t)(slo + r0) * o_rs + (int64_t)h * o_hs + d_base;
#pragma unroll
        for (int dt = 0; dt < kDt; ++dt) {
            op[dt * 8 + 2 * tid_g + 0] = f32_to_bf16(acc[dt][0] * inv0);
            op[dt * 8 + 2 * tid_g + 1] = f32_to_bf16(acc[dt][1] * inv0);
        }
    }
    if (valid_r1) {
        uint16_t* op = out + (int64_t)(slo + r1) * o_rs + (int64_t)h * o_hs + d_base;
#pragma unroll
        for (int dt = 0; dt < kDt; ++dt) {
            op[dt * 8 + 2 * tid_g + 0] = f32_to_bf16(acc[dt][2] * inv1);
            op[dt * 8 + 2 * tid_g + 1] = f32_to_bf16(acc[dt][3] * inv1);
        }
    }
#endif
}

/* ================================================================== 2b. FA2 Prefill (HD=512)
 * 2x2 warp grid (4 warps = 128 threads): wy = warp>>1 (2x16 Q rows -> kBM=32),
 * wx = warp&1 (2x256 D halves -> 512 dims with identical register budget to HD=256).
 * sK and sVT share a 34.8 KB union (+ 4 KB sSc = 39.2 KB total static SMEM < 48 KB). */
template <int FORM>
__global__ __launch_bounds__(128) void attn_paged_flash_prefill_hd512_kernel(
    const uint16_t* __restrict__ q, const void* __restrict__ kv,
    const int32_t* __restrict__ bt, const int32_t* __restrict__ su,
    const float* __restrict__ kdes, const float* __restrict__ vdes,
    const int32_t* __restrict__ cus, uint16_t* __restrict__ out,
    int rows, int q_heads, int kv_heads, int gqa, int block_size,
    int causal, int window, float scale, int n_seq, int q_len, int64_t jcap,
    int64_t q_rs, int64_t q_hs, int64_t o_rs, int64_t o_hs,
    int64_t bt_rs, int64_t bt_cs, int64_t sb, int64_t sh, int64_t so) {
    constexpr int kHD = 512;
    constexpr int kBM = 32;
    constexpr int kBN = 32;
    constexpr int kKt = 16; /* 256 / 16 */
    constexpr int kDt = 32; /* 256 / 8 */

    const int q_tile = (int)blockIdx.x;
    const int s      = (int)blockIdx.y;
    const int h      = (int)blockIdx.z;
    const int kh     = h / gqa;
    if (s >= n_seq || h >= q_heads) return;

    const int slo    = cus ? cus[s] : (s * q_len);
    const int shi    = cus ? cus[s + 1] : (slo + q_len);
    const int qlen_s = shi - slo;
    const int q0     = q_tile * kBM;
    if (qlen_s <= 0 || q0 >= qlen_s) return;

    const int tid    = (int)threadIdx.x;
    const int warp   = tid >> 5;
    const int lane   = tid & 31;
    const int wy     = warp >> 1; /* 0..1 */
    const int wx     = warp & 1;  /* 0..1 */
    const int d_base = wx * 256;
    const int gid    = lane >> 2; /* 0..7 */
    const int tid_g  = lane & 3;  /* 0..3 */

    const int64_t ctx = (int64_t)su[s];
    const int r0 = q0 + wy * 16 + gid;
    const int r1 = r0 + 8;
    const bool valid_r0 = (r0 < qlen_s) && (slo + r0 < rows);
    const bool valid_r1 = (r1 < qlen_s) && (slo + r1 < rows);
    const int64_t pos0 = ctx - qlen_s + r0;
    const int64_t pos1 = ctx - qlen_s + r1;

    const int q_end = (q0 + kBM < qlen_s) ? (q0 + kBM) : qlen_s;
    const int64_t blk_min_pos = ctx - qlen_s + q0;
    const int64_t blk_max_pos = ctx - qlen_s + (q_end - 1);

    int64_t blk_jlo = 0;
    int64_t blk_jhi = (ctx < jcap) ? ctx : jcap;
    if (causal && blk_max_pos + 1 < blk_jhi) blk_jhi = blk_max_pos + 1;
    if (window > 0) {
        const int64_t wlo = blk_min_pos - window + 1;
        if (wlo > blk_jlo) blk_jlo = wlo;
        if (!causal) {
            const int64_t whi = blk_max_pos + window;
            if (whi < blk_jhi) blk_jhi = whi;
        }
    }

    if (blk_jhi <= blk_jlo) {
        if (valid_r0) {
            uint16_t* op = out + (int64_t)(slo + r0) * o_rs + (int64_t)h * o_hs + d_base;
            #pragma unroll
            for (int dt = 0; dt < kDt; ++dt) {
                op[dt * 8 + 2 * tid_g + 0] = 0;
                op[dt * 8 + 2 * tid_g + 1] = 0;
            }
        }
        if (valid_r1) {
            uint16_t* op = out + (int64_t)(slo + r1) * o_rs + (int64_t)h * o_hs + d_base;
            #pragma unroll
            for (int dt = 0; dt < kDt; ++dt) {
                op[dt * 8 + 2 * tid_g + 0] = 0;
                op[dt * 8 + 2 * tid_g + 1] = 0;
            }
        }
        return;
    }

    uint32_t q_frag[kKt][4];
    const uint16_t* qp0 = valid_r0 ? (q + (int64_t)(slo + r0) * q_rs + (int64_t)h * q_hs + d_base) : nullptr;
    const uint16_t* qp1 = valid_r1 ? (q + (int64_t)(slo + r1) * q_rs + (int64_t)h * q_hs + d_base) : nullptr;
    #pragma unroll
    for (int kt = 0; kt < kKt; ++kt) {
        const int d0 = kt * 16 + 2 * tid_g;
        const int d1 = d0 + 8;
        q_frag[kt][0] = qp0 ? *reinterpret_cast<const uint32_t*>(qp0 + d0) : 0u;
        q_frag[kt][1] = qp1 ? *reinterpret_cast<const uint32_t*>(qp1 + d0) : 0u;
        q_frag[kt][2] = qp0 ? *reinterpret_cast<const uint32_t*>(qp0 + d1) : 0u;
        q_frag[kt][3] = qp1 ? *reinterpret_cast<const uint32_t*>(qp1 + d1) : 0u;
    }

    float acc[kDt][4];
    #pragma unroll
    for (int dt = 0; dt < kDt; ++dt) {
        acc[dt][0] = 0.0f; acc[dt][1] = 0.0f;
        acc[dt][2] = 0.0f; acc[dt][3] = 0.0f;
    }
    float m0 = -INFINITY, l0 = 0.0f;
    float m1 = -INFINITY, l1 = 0.0f;

    __shared__ __align__(16) union {
        uint16_t sK[kBN][kHD + 8];
        uint16_t sVT[kHD][kBN + 2];
    } sm;
    __shared__ float sSc[2][2][16][kBN]; /* 8 KB: single-barrier partial-score exchange */
    __shared__ int32_t sBlk[kBN];
    __shared__ int32_t sOff[kBN];
    __shared__ uint8_t sValid[kBN];

    const float kds = (FORM != KV_I8 && kdes) ? kdes[(int64_t)s * kv_heads + kh] : 1.0f;
    const float vds = (FORM != KV_I8 && vdes) ? vdes[(int64_t)s * kv_heads + kh] : 1.0f;
    const float scale_eff  = (FORM != KV_I8) ? (scale * kds) : scale;
    const float scale_log2 = scale_eff * kLog2e;
    const int64_t bt_row = (int64_t)s * bt_rs;
    const int64_t kv_h   = (int64_t)kh * sh;
    const uint8_t* kv_bytes = reinterpret_cast<const uint8_t*>(kv);
    const uint32_t ubs = (uint32_t)block_size;

    const int k_local = tid >> 6;         /* 0..1 (2 keys per pass) */
    const int d8      = (tid & 63) * 8;   /* 0..504 step 8 */

    for (int64_t j0 = blk_jlo; j0 < blk_jhi; j0 += kBN) {
        bool local_all_valid = true;
        if (tid < kBN) {
            const int64_t j = j0 + tid;
            int blk = -1, off = 0;
            if (j < blk_jhi) {
                const uint32_t uj = (uint32_t)j;
                const uint32_t bi = uj / ubs;
                off = (int)(uj - bi * ubs);
                blk = bt[bt_row + (int64_t)bi * bt_cs];
            }
            sBlk[tid]   = blk;
            sOff[tid]   = off;
            sValid[tid] = (blk >= 0) ? 1u : 0u;
            if (blk < 0) local_all_valid = false;
        }
        const bool tile_all_valid =
            __syncthreads_and(local_all_valid) &&
            (!causal || (j0 + kBN - 1 <= blk_min_pos)) &&
            (window <= 0 || (j0 >= blk_max_pos - window + 1 &&
                             (causal || j0 + kBN - 1 < blk_min_pos + window)));

        /* Pass 1: stage K[32][512] into sm.sK. */
        #pragma unroll
        for (int kb = 0; kb < kBN; kb += 2) {
            const int k = kb + k_local;
            const int blk = sBlk[k];
            if (blk >= 0) {
                const int64_t row_base = (int64_t)blk * sb + kv_h + (int64_t)sOff[k] * so;
                if constexpr (FORM == KV_BF16) {
                    const uint16_t* kp = reinterpret_cast<const uint16_t*>(kv_bytes) + row_base + d8;
                    *reinterpret_cast<uint4*>(&sm.sK[k][d8]) = *reinterpret_cast<const uint4*>(kp);
                } else if constexpr (FORM == KV_FP8) {
                    const uint2 ku = *reinterpret_cast<const uint2*>(kv_bytes + row_base + d8);
                    const uint32_t kw[2] = { ku.x, ku.y };
                    #pragma unroll
                    for (int w = 0; w < 2; ++w) {
                        float f0, f1, f2, f3;
                        attn_e4m3x2_to_f32((uint16_t)(kw[w] & 0xFFFFu), f0, f1);
                        attn_e4m3x2_to_f32((uint16_t)(kw[w] >> 16),     f2, f3);
                        *reinterpret_cast<uint32_t*>(&sm.sK[k][d8 + w * 4 + 0]) = pack_bf16x2(f0, f1);
                        *reinterpret_cast<uint32_t*>(&sm.sK[k][d8 + w * 4 + 2]) = pack_bf16x2(f2, f3);
                    }
                } else {
                    const uint32_t sw_pk = *reinterpret_cast<const uint32_t*>(kv_bytes + row_base + 2 * kHD);
                    const float ks = f16_to_f32((uint16_t)(sw_pk & 0xFFFFu));
                    const uint32_t k0 = *reinterpret_cast<const uint32_t*>(kv_bytes + row_base + d8);
                    const uint32_t k1 = *reinterpret_cast<const uint32_t*>(kv_bytes + row_base + d8 + 4);
                    const uint32_t kw[2] = { k0, k1 };
                    #pragma unroll
                    for (int w = 0; w < 2; ++w) {
                        *reinterpret_cast<uint32_t*>(&sm.sK[k][d8 + w * 4 + 0]) = pack_bf16x2(
                            (float)(int8_t)((kw[w] >>  0) & 0xFFu) * ks,
                            (float)(int8_t)((kw[w] >>  8) & 0xFFu) * ks);
                        *reinterpret_cast<uint32_t*>(&sm.sK[k][d8 + w * 4 + 2]) = pack_bf16x2(
                            (float)(int8_t)((kw[w] >> 16) & 0xFFu) * ks,
                            (float)(int8_t)((kw[w] >> 24) & 0xFFu) * ks);
                    }
                }
            } else {
                *reinterpret_cast<uint4*>(&sm.sK[k][d8]) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        __syncthreads();

        /* Partial S = Q_half @ K_half^T (16x32 per warp). */
        float sc[4][4];
        #pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            sc[nt][0] = 0.0f; sc[nt][1] = 0.0f;
            sc[nt][2] = 0.0f; sc[nt][3] = 0.0f;
        }
        #pragma unroll
        for (int kt = 0; kt < kKt; ++kt) {
            const int d0 = d_base + kt * 16 + 2 * tid_g;
            const int d1 = d0 + 8;
            #pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                const int k_row = nt * 8 + gid;
                const uint32_t kb0 = *reinterpret_cast<const uint32_t*>(&sm.sK[k_row][d0]);
                const uint32_t kb1 = *reinterpret_cast<const uint32_t*>(&sm.sK[k_row][d1]);
                cu_mma_m16n8k16_bf16(
                    sc[nt][0], sc[nt][1], sc[nt][2], sc[nt][3],
                    q_frag[kt][0], q_frag[kt][1], q_frag[kt][2], q_frag[kt][3],
                    kb0, kb1,
                    sc[nt][0], sc[nt][1], sc[nt][2], sc[nt][3]);
            }
        }

        /* Combine partial scores across wx=0 and wx=1 in ONE barrier via sSc[wy][wx][16][32]. */
        #pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            const int c0 = nt * 8 + 2 * tid_g;
            sSc[wy][wx][gid][c0 + 0]     = sc[nt][0];
            sSc[wy][wx][gid][c0 + 1]     = sc[nt][1];
            sSc[wy][wx][gid + 8][c0 + 0] = sc[nt][2];
            sSc[wy][wx][gid + 8][c0 + 1] = sc[nt][3];
        }
        __syncthreads();
        {
            const int other = wx ^ 1;
            #pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                const int c0 = nt * 8 + 2 * tid_g;
                sc[nt][0] += sSc[wy][other][gid][c0 + 0];
                sc[nt][1] += sSc[wy][other][gid][c0 + 1];
                sc[nt][2] += sSc[wy][other][gid + 8][c0 + 0];
                sc[nt][3] += sSc[wy][other][gid + 8][c0 + 1];
            }
        }

        /* Apply log2-scale + mask + online softmax (identical on both wx=0 and wx=1). */
        float tm0 = -INFINITY, tm1 = -INFINITY;
        if (tile_all_valid) {
            #pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                sc[nt][0] *= scale_log2; sc[nt][1] *= scale_log2;
                sc[nt][2] *= scale_log2; sc[nt][3] *= scale_log2;
                tm0 = fmaxf(tm0, fmaxf(sc[nt][0], sc[nt][1]));
                tm1 = fmaxf(tm1, fmaxf(sc[nt][2], sc[nt][3]));
            }
        } else {
            #pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                const int k0 = nt * 8 + 2 * tid_g;
                const int k1 = k0 + 1;
                const int64_t j_a = j0 + k0, j_b = j0 + k1;
                const bool v_a = (sValid[k0] != 0u), v_b = (sValid[k1] != 0u);
                auto ok_fn = [&](bool v, int64_t j, int64_t pos) -> bool {
                    if (!v) return false;
                    if (causal && j > pos) return false;
                    if (window > 0) {
                        if (j < pos - window + 1) return false;
                        if (!causal && j >= pos + window) return false;
                    }
                    return true;
                };
                sc[nt][0] = ok_fn(v_a, j_a, pos0) ? (sc[nt][0] * scale_log2) : -INFINITY;
                sc[nt][1] = ok_fn(v_b, j_b, pos0) ? (sc[nt][1] * scale_log2) : -INFINITY;
                sc[nt][2] = ok_fn(v_a, j_a, pos1) ? (sc[nt][2] * scale_log2) : -INFINITY;
                sc[nt][3] = ok_fn(v_b, j_b, pos1) ? (sc[nt][3] * scale_log2) : -INFINITY;
                tm0 = fmaxf(tm0, fmaxf(sc[nt][0], sc[nt][1]));
                tm1 = fmaxf(tm1, fmaxf(sc[nt][2], sc[nt][3]));
            }
        }
        tm0 = fmaxf(tm0, __shfl_xor_sync(0xFFFFFFFFu, tm0, 1));
        tm0 = fmaxf(tm0, __shfl_xor_sync(0xFFFFFFFFu, tm0, 2));
        tm1 = fmaxf(tm1, __shfl_xor_sync(0xFFFFFFFFu, tm1, 1));
        tm1 = fmaxf(tm1, __shfl_xor_sync(0xFFFFFFFFu, tm1, 2));

        const float nm0 = fmaxf(m0, tm0);
        const float nm1 = fmaxf(m1, tm1);
        const float a0  = (m0 > -INFINITY) ? ((nm0 > m0) ? attn_exp2(m0 - nm0) : 1.0f) : 0.0f;
        const float a1  = (m1 > -INFINITY) ? ((nm1 > m1) ? attn_exp2(m1 - nm1) : 1.0f) : 0.0f;

        if (a0 != 1.0f) {
            #pragma unroll
            for (int dt = 0; dt < kDt; ++dt) { acc[dt][0] *= a0; acc[dt][1] *= a0; }
        }
        if (a1 != 1.0f) {
            #pragma unroll
            for (int dt = 0; dt < kDt; ++dt) { acc[dt][2] *= a1; acc[dt][3] *= a1; }
        }

        float tl0 = 0.0f, tl1 = 0.0f;
        uint32_t p_reg[2][4];
        if (tile_all_valid) {
            #pragma unroll
            for (int kp = 0; kp < 2; ++kp) {
                const int nt0 = 2 * kp, nt1 = nt0 + 1;
                const float p00 = attn_exp2(sc[nt0][0] - nm0), p01 = attn_exp2(sc[nt0][1] - nm0);
                const float p02 = attn_exp2(sc[nt0][2] - nm1), p03 = attn_exp2(sc[nt0][3] - nm1);
                const float p10 = attn_exp2(sc[nt1][0] - nm0), p11 = attn_exp2(sc[nt1][1] - nm0);
                const float p12 = attn_exp2(sc[nt1][2] - nm1), p13 = attn_exp2(sc[nt1][3] - nm1);
                tl0 += (p00 + p01) + (p10 + p11);
                tl1 += (p02 + p03) + (p12 + p13);
                p_reg[kp][0] = pack_bf16x2(p00, p01); p_reg[kp][1] = pack_bf16x2(p02, p03);
                p_reg[kp][2] = pack_bf16x2(p10, p11); p_reg[kp][3] = pack_bf16x2(p12, p13);
            }
        } else {
            #pragma unroll
            for (int kp = 0; kp < 2; ++kp) {
                const int nt0 = 2 * kp, nt1 = nt0 + 1;
                const float p00 = (sc[nt0][0] != -INFINITY) ? attn_exp2(sc[nt0][0] - nm0) : 0.0f;
                const float p01 = (sc[nt0][1] != -INFINITY) ? attn_exp2(sc[nt0][1] - nm0) : 0.0f;
                const float p02 = (sc[nt0][2] != -INFINITY) ? attn_exp2(sc[nt0][2] - nm1) : 0.0f;
                const float p03 = (sc[nt0][3] != -INFINITY) ? attn_exp2(sc[nt0][3] - nm1) : 0.0f;
                const float p10 = (sc[nt1][0] != -INFINITY) ? attn_exp2(sc[nt1][0] - nm0) : 0.0f;
                const float p11 = (sc[nt1][1] != -INFINITY) ? attn_exp2(sc[nt1][1] - nm0) : 0.0f;
                const float p12 = (sc[nt1][2] != -INFINITY) ? attn_exp2(sc[nt1][2] - nm1) : 0.0f;
                const float p13 = (sc[nt1][3] != -INFINITY) ? attn_exp2(sc[nt1][3] - nm1) : 0.0f;
                tl0 += (p00 + p01) + (p10 + p11);
                tl1 += (p02 + p03) + (p12 + p13);
                p_reg[kp][0] = pack_bf16x2(p00, p01); p_reg[kp][1] = pack_bf16x2(p02, p03);
                p_reg[kp][2] = pack_bf16x2(p10, p11); p_reg[kp][3] = pack_bf16x2(p12, p13);
            }
        }
        tl0 += __shfl_xor_sync(0xFFFFFFFFu, tl0, 1);
        tl0 += __shfl_xor_sync(0xFFFFFFFFu, tl0, 2);
        tl1 += __shfl_xor_sync(0xFFFFFFFFu, tl1, 1);
        tl1 += __shfl_xor_sync(0xFFFFFFFFu, tl1, 2);
        l0 = fmaf(l0, a0, tl0);
        l1 = fmaf(l1, a1, tl1);
        m0 = nm0; m1 = nm1;

        /* Pass 2: overwrite sm union with V transposed into sm.sVT[512][34]. */
        __syncthreads();
        bool local_bad_v = false;
        #pragma unroll
        for (int kb = 0; kb < kBN; kb += 2) {
            const int k = kb + k_local;
            const int blk = sBlk[k];
            if (blk >= 0) {
                const int64_t row_base = (int64_t)blk * sb + kv_h + (int64_t)sOff[k] * so;
                if constexpr (FORM == KV_BF16) {
                    const uint16_t* vp = reinterpret_cast<const uint16_t*>(kv_bytes) + row_base + kHD + d8;
                    const uint4 vv4 = *reinterpret_cast<const uint4*>(vp);
                    const uint32_t vw[4] = { vv4.x, vv4.y, vv4.z, vv4.w };
                    #pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        const uint16_t v0 = (uint16_t)(vw[i] & 0xFFFFu);
                        const uint16_t v1 = (uint16_t)(vw[i] >> 16);
                        if (((v0 & 0x7F80u) == 0x7F80u) || ((v1 & 0x7F80u) == 0x7F80u)) local_bad_v = true;
                        sm.sVT[d8 + 2 * i + 0][k] = v0;
                        sm.sVT[d8 + 2 * i + 1][k] = v1;
                    }
                } else if constexpr (FORM == KV_FP8) {
                    const uint2 vu = *reinterpret_cast<const uint2*>(kv_bytes + row_base + kHD + d8);
                    const uint32_t vw[2] = { vu.x, vu.y };
                    #pragma unroll
                    for (int w = 0; w < 2; ++w) {
                        float f0, f1, f2, f3;
                        attn_e4m3x2_to_f32((uint16_t)(vw[w] & 0xFFFFu), f0, f1);
                        attn_e4m3x2_to_f32((uint16_t)(vw[w] >> 16),     f2, f3);
                        if (!isfinite(f0) || !isfinite(f1) || !isfinite(f2) || !isfinite(f3)) local_bad_v = true;
                        sm.sVT[d8 + w * 4 + 0][k] = f32_to_bf16(f0);
                        sm.sVT[d8 + w * 4 + 1][k] = f32_to_bf16(f1);
                        sm.sVT[d8 + w * 4 + 2][k] = f32_to_bf16(f2);
                        sm.sVT[d8 + w * 4 + 3][k] = f32_to_bf16(f3);
                    }
                } else {
                    const uint32_t sw_pk = *reinterpret_cast<const uint32_t*>(kv_bytes + row_base + 2 * kHD);
                    const float vs = f16_to_f32((uint16_t)(sw_pk >> 16));
                    if (!isfinite(vs)) local_bad_v = true;
                    const uint32_t v0 = *reinterpret_cast<const uint32_t*>(kv_bytes + row_base + kHD + d8);
                    const uint32_t v1 = *reinterpret_cast<const uint32_t*>(kv_bytes + row_base + kHD + d8 + 4);
                    const uint32_t vw[2] = { v0, v1 };
                    #pragma unroll
                    for (int w = 0; w < 2; ++w)
                        #pragma unroll
                        for (int b = 0; b < 4; ++b)
                            sm.sVT[d8 + w * 4 + b][k] = f32_to_bf16((float)(int8_t)((vw[w] >> (8 * b)) & 0xFFu) * vs);
                }
            } else {
                #pragma unroll
                for (int i = 0; i < 8; ++i) sm.sVT[d8 + i][k] = 0;
            }
        }
        const bool bad_v = __syncthreads_or(local_bad_v) && !tile_all_valid;

        /* O_half += P @ V_half via Tensor Core MMA (guarded fallback only if masked tile has NaN/Inf V). */
        if (!bad_v) {
            #pragma unroll
            for (int kp = 0; kp < 2; ++kp) {
                const int k_off0 = kp * 16 + 2 * tid_g;
                const int k_off1 = k_off0 + 8;
                #pragma unroll
                for (int dt = 0; dt < kDt; ++dt) {
                    const int d_row = d_base + dt * 8 + gid;
                    const uint32_t vb0 = *reinterpret_cast<const uint32_t*>(&sm.sVT[d_row][k_off0]);
                    const uint32_t vb1 = *reinterpret_cast<const uint32_t*>(&sm.sVT[d_row][k_off1]);
                    cu_mma_m16n8k16_bf16(
                        acc[dt][0], acc[dt][1], acc[dt][2], acc[dt][3],
                        p_reg[kp][0], p_reg[kp][1], p_reg[kp][2], p_reg[kp][3],
                        vb0, vb1,
                        acc[dt][0], acc[dt][1], acc[dt][2], acc[dt][3]);
                }
            }
        } else {
            const int base_lane = gid * 4;
            auto ok_k = [&](int kk, int64_t pos) -> bool {
                if (sValid[kk] == 0u) return false;
                const int64_t j = j0 + kk;
                if (causal && j > pos) return false;
                if (window > 0) {
                    if (j < pos - window + 1) return false;
                    if (!causal && j >= pos + window) return false;
                }
                return true;
            };
            for (int kk = 0; kk < kBN; ++kk) {
                const int kp = kk >> 4;
                const int kl = kk & 15;
                const int src = base_lane + ((kl & 7) >> 1);
                const uint32_t pk0 = __shfl_sync(0xFFFFFFFFu, (kl < 8) ? p_reg[kp][0] : p_reg[kp][2], src);
                const uint32_t pk1 = __shfl_sync(0xFFFFFFFFu, (kl < 8) ? p_reg[kp][1] : p_reg[kp][3], src);
                const float pr0 = bf16_to_f32((uint16_t)((kl & 1) ? (pk0 >> 16) : (pk0 & 0xFFFFu)));
                const float pr1 = bf16_to_f32((uint16_t)((kl & 1) ? (pk1 >> 16) : (pk1 & 0xFFFFu)));
                const bool k0_ok = ok_k(kk, pos0);
                const bool k1_ok = ok_k(kk, pos1);
                if (k0_ok || k1_ok) {
                    #pragma unroll
                    for (int dt = 0; dt < kDt; ++dt) {
                        const int d0 = d_base + dt * 8 + 2 * tid_g;
                        const float vd0 = bf16_to_f32(sm.sVT[d0][kk]);
                        const float vd1 = bf16_to_f32(sm.sVT[d0 + 1][kk]);
                        if (k0_ok) { acc[dt][0] = fmaf(pr0, vd0, acc[dt][0]); acc[dt][1] = fmaf(pr0, vd1, acc[dt][1]); }
                        if (k1_ok) { acc[dt][2] = fmaf(pr1, vd0, acc[dt][2]); acc[dt][3] = fmaf(pr1, vd1, acc[dt][3]); }
                    }
                }
            }
        }
        __syncthreads();
    }

    const float inv0 = (l0 > 0.0f) ? (vds / l0) : 0.0f;
    const float inv1 = (l1 > 0.0f) ? (vds / l1) : 0.0f;
    if (valid_r0) {
        uint16_t* op = out + (int64_t)(slo + r0) * o_rs + (int64_t)h * o_hs + d_base;
        #pragma unroll
        for (int dt = 0; dt < kDt; ++dt) {
            op[dt * 8 + 2 * tid_g + 0] = f32_to_bf16(acc[dt][0] * inv0);
            op[dt * 8 + 2 * tid_g + 1] = f32_to_bf16(acc[dt][1] * inv0);
        }
    }
    if (valid_r1) {
        uint16_t* op = out + (int64_t)(slo + r1) * o_rs + (int64_t)h * o_hs + d_base;
        #pragma unroll
        for (int dt = 0; dt < kDt; ++dt) {
            op[dt * 8 + 2 * tid_g + 0] = f32_to_bf16(acc[dt][2] * inv1);
            op[dt * 8 + 2 * tid_g + 1] = f32_to_bf16(acc[dt][3] * inv1);
        }
    }
}

/* ================================================================== 3. General Fallback
 * One warp (32 lanes) handles one (query row, query head); 8 warps = 256 threads per block.
 * Used on sm < 80 prefill or head_dim 256/512 prefill. */
template <int EPL, int FORM>
__global__ __launch_bounds__(256) void attn_paged_kernel(
    const uint16_t* __restrict__ q, const void* __restrict__ kv,
    const int32_t* __restrict__ bt, const int32_t* __restrict__ su,
    const float* __restrict__ kdes, const float* __restrict__ vdes,
    const int32_t* __restrict__ cus, uint16_t* __restrict__ out,
    int rows, int q_heads, int kv_heads, int gqa, int hd, int block_size,
    int causal, int window, float scale, int n_seq, int q_len, int64_t jcap,
    int64_t q_rs, int64_t q_hs, int64_t o_rs, int64_t o_hs,
    int64_t bt_rs, int64_t bt_cs, int64_t sb, int64_t sh, int64_t so) {
    const int lane = (int)threadIdx.x & 31;
    const int wave = (int)threadIdx.x >> 5;
    const int unit = (int)blockIdx.x * 8 + wave;
    if (unit >= rows * q_heads) return;

    const int tok = unit / q_heads;
    const int h   = unit % q_heads;
    const int kh  = h / gqa;

    int s = 0, i = 0, qlen = 0;
    if (cus) {
        while (s + 1 < n_seq && cus[s + 1] <= tok) ++s;
        const int lo = cus[s], hi = cus[s + 1];
        i = tok - lo;
        qlen = hi - lo;
    } else {
        s = tok / (q_len > 0 ? q_len : 1);
        i = tok - s * q_len;
        qlen = q_len;
    }
    if (s >= n_seq || qlen <= 0 || i < 0 || i >= qlen) return;

    const int64_t ctx = (int64_t)su[s];
    const int64_t pos = ctx - qlen + i;

    int64_t jlo = 0, jhi = ctx < jcap ? ctx : jcap;
    if (causal && pos + 1 < jhi) jhi = pos + 1;
    if (window > 0) {
        const int64_t lo = pos - window + 1;
        if (lo > jlo) jlo = lo;
        if (!causal) {
            const int64_t hi = pos + window;
            if (hi < jhi) jhi = hi;
        }
    }

    uint16_t* op = out + (int64_t)tok * o_rs + (int64_t)h * o_hs + lane * EPL;
    if (jhi <= jlo) {
#pragma unroll
        for (int d = 0; d < EPL; ++d) op[d] = 0;
        return;
    }

    float qv[EPL];
    ld_bf16_epl<EPL>(q + (int64_t)tok * q_rs + (int64_t)h * q_hs + lane * EPL, qv);

    float acc[EPL];
#pragma unroll
    for (int d = 0; d < EPL; ++d) acc[d] = 0.0f;

    float m = -INFINITY, l = 0.0f;
    const float kds = (FORM != KV_I8 && kdes) ? kdes[(int64_t)s * kv_heads + kh] : 1.0f;
    const float vds = (FORM != KV_I8 && vdes) ? vdes[(int64_t)s * kv_heads + kh] : 1.0f;
    const int64_t bt_row = (int64_t)s * bt_rs;
    const int64_t kv_tok = (int64_t)kh * sh + lane * EPL;
    constexpr size_t kElemBytes = (FORM == KV_BF16) ? 2 : 1;
    const uint8_t* kv_bytes = reinterpret_cast<const uint8_t*>(kv);

    for (int64_t j = jlo; j < jhi; ++j) {
        const int blk = bt[bt_row + (j / block_size) * bt_cs];
        if (blk < 0) continue;
        const int64_t base = (int64_t)blk * sb + kv_tok + (j % block_size) * so;

        float ks = kds, vs = vds;
        if constexpr (FORM == KV_I8) {
            const int64_t row_base = base - lane * EPL;
            const uint16_t* sw = reinterpret_cast<const uint16_t*>(kv_bytes + row_base + 2 * hd);
            ks = f16_to_f32(sw[0]);
            vs = f16_to_f32(sw[1]);
        }

        float kvv[EPL];
        ld_kv_epl<EPL, FORM>(kv_bytes + base * kElemBytes, ks, kvv);
        float dot = 0.0f;
#pragma unroll
        for (int d = 0; d < EPL; ++d) dot += qv[d] * kvv[d];
        dot = wave_sum(dot) * scale;

        const float mn = dot > m ? dot : m;
        const float a = attn_exp(m - mn);
        const float p = attn_exp(dot - mn);
        l = l * a + p;
        m = mn;

        ld_kv_epl<EPL, FORM>(kv_bytes + (base + hd) * kElemBytes, vs, kvv);
#pragma unroll
        for (int d = 0; d < EPL; ++d) acc[d] = acc[d] * a + p * kvv[d];
    }

    const float inv = l > 0.0f ? (1.0f / l) : 0.0f;
#pragma unroll
    for (int d = 0; d < EPL; ++d) op[d] = f32_to_bf16(acc[d] * inv);
}

/* Extended paged attention kernel for sink (prefill), speculative tree verification, and
 * shared anchor window attention. MODE: 0 = SINK, 1 = TREE, 2 = ANCHOR_WINDOW. */
template <int EPL, int FORM, int MODE>
__global__ __launch_bounds__(256) void attn_paged_ext_kernel(
    const uint16_t* __restrict__ q, const void* __restrict__ kv,
    const int32_t* __restrict__ bt, const int32_t* __restrict__ su,
    const float* __restrict__ kdes, const float* __restrict__ vdes,
    const int32_t* __restrict__ cus, const float* __restrict__ sinks,
    const int32_t* __restrict__ tpar, uint16_t* __restrict__ out,
    int rows, int q_heads, int kv_heads, int gqa, int hd, int block_size,
    int causal, int window, float scale, int n_seq, int q_len, int64_t jcap,
    int64_t q_rs, int64_t q_hs, int64_t o_rs, int64_t o_hs,
    int64_t bt_rs, int64_t bt_cs, int64_t sb, int64_t sh, int64_t so) {
    const int lane = (int)threadIdx.x & 31;
    const int wave = (int)threadIdx.x >> 5;
    const int unit = (int)blockIdx.x * 8 + wave;
    pdl_wait();
    if (unit >= rows * q_heads) {
        pdl_launch_dependents();
        return;
    }

    const int tok = unit / q_heads;
    const int h   = unit % q_heads;
    const int kh  = h / gqa;

    int s = 0, i = 0, qlen = 0;
    if (cus) {
        while (s + 1 < n_seq && cus[s + 1] <= tok) ++s;
        const int lo = cus[s], hi = cus[s + 1];
        i = tok - lo;
        qlen = hi - lo;
    } else {
        s = tok / (q_len > 0 ? q_len : 1);
        i = tok - s * q_len;
        qlen = q_len;
    }
    if (s >= n_seq || qlen <= 0 || i < 0 || i >= qlen) {
        pdl_launch_dependents();
        return;
    }

    const int64_t ctx  = (int64_t)su[s];
    const int64_t base = ctx - qlen;
    const int64_t pos  = base + i;

    bool tree = false;
    uint64_t tmask = 0;
    int64_t tdep = 0;
    if constexpr (MODE == 1) {
        if (tpar) {
            const int first = tok - i;
            int pj = tpar[tok];
            if (pj != -2 && i < 64) {
                tree = true;
                tmask = 1ull << i;
                for (int at = i; pj >= 0 && pj < at; ) {
                    tmask |= 1ull << pj;
                    ++tdep;
                    at = pj;
                    pj = tpar[first + pj];
                }
            }
        }
    }

    const int64_t mask_pos = (MODE == 2) ? base : pos;
    const int64_t wpos = (MODE == 2) ? base : (tree ? (base + tdep) : pos);

    int64_t jlo = 0, jhi = (ctx < jcap) ? ctx : jcap;
    if (causal && mask_pos + 1 < jhi) jhi = mask_pos + 1;
    if (window > 0) {
        const int64_t lo = wpos - window + 1;
        if (lo > jlo) jlo = lo;
        if (MODE != 2 && !causal) {
            const int64_t hi = wpos + window;
            if (hi < jhi) jhi = hi;
        }
    }

    uint16_t* op = out + (int64_t)tok * o_rs + (int64_t)h * o_hs + lane * EPL;
    if (jhi <= jlo) {
#pragma unroll
        for (int d = 0; d < EPL; ++d) op[d] = 0;
        pdl_launch_dependents();
        return;
    }

    float qv[EPL];
    ld_bf16_epl<EPL>(q + (int64_t)tok * q_rs + (int64_t)h * q_hs + lane * EPL, qv);

    float acc[EPL];
#pragma unroll
    for (int d = 0; d < EPL; ++d) acc[d] = 0.0f;

    float m = -INFINITY, l = 0.0f;
    const float kds = (FORM != KV_I8 && kdes) ? kdes[(int64_t)s * kv_heads + kh] : 1.0f;
    const float vds = (FORM != KV_I8 && vdes) ? vdes[(int64_t)s * kv_heads + kh] : 1.0f;
    const int64_t bt_row = (int64_t)s * bt_rs;
    const int64_t kv_tok = (int64_t)kh * sh + lane * EPL;
    constexpr size_t kElemBytes = (FORM == KV_BF16) ? 2 : 1;
    const uint8_t* kv_bytes = reinterpret_cast<const uint8_t*>(kv);

    for (int64_t j = jlo; j < jhi; ++j) {
        if constexpr (MODE == 1) {
            if (tree && j >= base && !((tmask >> (j - base)) & 1ull)) continue;
        }
        const int blk = bt[bt_row + (j / block_size) * bt_cs];
        if (blk < 0) continue;
        const int64_t kbase = (int64_t)blk * sb + kv_tok + (j % block_size) * so;

        float ks = kds, vs = vds;
        if constexpr (FORM == KV_I8) {
            const int64_t row_base = kbase - lane * EPL;
            const uint16_t* sw = reinterpret_cast<const uint16_t*>(kv_bytes + row_base + 2 * hd);
            ks = f16_to_f32(sw[0]);
            vs = f16_to_f32(sw[1]);
        }

        float kvv[EPL];
        ld_kv_epl<EPL, FORM>(kv_bytes + kbase * kElemBytes, ks, kvv);
        float dot = 0.0f;
#pragma unroll
        for (int d = 0; d < EPL; ++d) dot += qv[d] * kvv[d];
        dot = wave_sum(dot) * scale;

        const float mn = dot > m ? dot : m;
        const float a = attn_exp(m - mn);
        const float p = attn_exp(dot - mn);
        l = l * a + p;
        m = mn;

        ld_kv_epl<EPL, FORM>(kv_bytes + (kbase + hd) * kElemBytes, vs, kvv);
#pragma unroll
        for (int d = 0; d < EPL; ++d) acc[d] = acc[d] * a + p * kvv[d];
    }

    if constexpr (MODE == 0) {
        if (sinks && m > -INFINITY) {
            const float sk = sinks[h];
            const float mn = (sk > m) ? sk : m;
            const float a = attn_exp(m - mn);
            l = l * a + attn_exp(sk - mn);
#pragma unroll
            for (int d = 0; d < EPL; ++d) acc[d] *= a;
        }
    }

    const float inv = l > 0.0f ? (1.0f / l) : 0.0f;
    pdl_launch_dependents();
#pragma unroll
    for (int d = 0; d < EPL; ++d) op[d] = f32_to_bf16(acc[d] * inv);
}

/* Dispatch helper for GQA Split-KV decode. */
template <int EPL, int FORM>
void launch_splitkv_epl(cudaStream_t cs,
                        const uint16_t* q, const void* kv, const int32_t* bt, const int32_t* su,
                        const float* kdes, const float* vdes, const int32_t* cus,
                        const float* sinks, uint16_t* out,
                        float* partials, int num_splits,
                        int qrows, int qh, int kvh, int gqa, int hd, int bs,
                        int causal, int window, float scale, int n_seq, int q_len, int64_t jcap,
                        int64_t q_rs, int64_t q_hs, int64_t o_rs, int64_t o_hs,
                        int64_t bt_rs, int64_t bt_cs, int64_t sb, int64_t sh, int64_t so) {
    const dim3 g_qh ((unsigned)(qrows * qh), (unsigned)num_splits, 1u);
    bool launched = false;
    if constexpr (EPL <= 4) {
        if ((gqa % 8) == 0) {
            const dim3 g_g8((unsigned)(qrows * (qh / 8)), (unsigned)num_splits, 1u);
            launch_pdl(attn_paged_decode_splitkv_kernel<EPL, 8, FORM>, g_g8, dim3(128), 0, cs,
                       q, kv, bt, su, kdes, vdes, cus, sinks, out, partials, num_splits,
                       qrows, qh, kvh, gqa, hd, bs, causal, window, scale, n_seq, q_len, jcap,
                       q_rs, q_hs, o_rs, o_hs, bt_rs, bt_cs, sb, sh, so);
            launched = true;
        }
    }
    if (!launched && (gqa % 4) == 0) {
        const dim3 g_g4((unsigned)(qrows * (qh / 4)), (unsigned)num_splits, 1u);
        launch_pdl(attn_paged_decode_splitkv_kernel<EPL, 4, FORM>, g_g4, dim3(128), 0, cs,
                   q, kv, bt, su, kdes, vdes, cus, sinks, out, partials, num_splits,
                   qrows, qh, kvh, gqa, hd, bs, causal, window, scale, n_seq, q_len, jcap,
                   q_rs, q_hs, o_rs, o_hs, bt_rs, bt_cs, sb, sh, so);
        launched = true;
    } else if (!launched && (gqa % 2) == 0) {
        const dim3 g_g2((unsigned)(qrows * (qh / 2)), (unsigned)num_splits, 1u);
        launch_pdl(attn_paged_decode_splitkv_kernel<EPL, 2, FORM>, g_g2, dim3(128), 0, cs,
                   q, kv, bt, su, kdes, vdes, cus, sinks, out, partials, num_splits,
                   qrows, qh, kvh, gqa, hd, bs, causal, window, scale, n_seq, q_len, jcap,
                   q_rs, q_hs, o_rs, o_hs, bt_rs, bt_cs, sb, sh, so);
        launched = true;
    }
    if (!launched) {
        launch_pdl(attn_paged_decode_splitkv_kernel<EPL, 1, FORM>, g_qh, dim3(128), 0, cs,
                   q, kv, bt, su, kdes, vdes, cus, sinks, out, partials, num_splits,
                   qrows, qh, kvh, gqa, hd, bs, causal, window, scale, n_seq, q_len, jcap,
                   q_rs, q_hs, o_rs, o_hs, bt_rs, bt_cs, sb, sh, so);
    }
    if (num_splits > 1) {
        launch_pdl(attn_paged_combine_kernel<EPL>, dim3((unsigned)(qrows * qh)), dim3(32), 0, cs,
                   partials, sinks, out, num_splits, qh, o_rs, o_hs);
    }
}

template <int FORM>
int launch_attn_paged(const RadArgs* a, RadStream stream) {
    if (!a || !a->t || a->n_t < 8) return RAD_E_INVAL;
    const RadTensor* Q    = cu_opt(a, 0);
    const RadTensor* KV   = cu_opt(a, 1);
    const RadTensor* BT   = cu_opt(a, 2);
    const RadTensor* SU   = cu_opt(a, 3);
    const RadTensor* KDES = cu_opt(a, 4);
    const RadTensor* VDES = cu_opt(a, 5);
    const RadTensor* CUS  = cu_opt(a, 6);
    const RadTensor* O    = cu_opt(a, 7);
    if (!Q || !KV || !BT || !SU || !O) return RAD_E_INVAL;
    if (Q->dtype != RAD_BF16 || O->dtype != RAD_BF16) return RAD_E_DTYPE;

    if constexpr (FORM == KV_BF16) {
        if (KV->dtype != RAD_BF16) return RAD_E_DTYPE;
    } else if constexpr (FORM == KV_I8) {
        if (KV->dtype != RAD_I8) return RAD_E_DTYPE;
    } else {
        if (KV->dtype != RAD_F8E4M3) return RAD_E_DTYPE;
    }
    if (BT->dtype != RAD_I32 || SU->dtype != RAD_I32) return RAD_E_DTYPE;
    if constexpr (FORM == KV_FP8) {
        if (KDES && KDES->dtype != RAD_F32) return RAD_E_DTYPE;
        if (VDES && VDES->dtype != RAD_F32) return RAD_E_DTYPE;
    }
    if (CUS && CUS->dtype != RAD_I32 && CUS->dtype != RAD_U32) return RAD_E_DTYPE;

    const int64_t hd = cu_geti_or(a, "head_dim", Q->rank >= 3 ? Q->shape[Q->rank - 1] : 0);
    const int64_t gqa = cu_geti_or(a, "gqa", 1);
    const int64_t bs = cu_geti_or(a, "block_size", KV->rank == 4 ? KV->shape[2] : 0);
    const int causal = (int)cu_geti_or(a, "causal", 1);
    const int window = (int)cu_geti_or(a, "window", 0);
    if (gqa <= 0 || bs <= 0 || window < 0) return RAD_E_SHAPE;
    if (hd != 64 && hd != 128 && hd != 256 && hd != 512)
        return RAD_E_UNSUPPORTED;

    if (KV->rank != 4 || KV->stride[3] != 1) return RAD_E_STRIDE;
    const int64_t kvh = KV->shape[1];
    if (kvh <= 0 || KV->shape[2] != bs) return RAD_E_SHAPE;
    if constexpr (FORM == KV_I8) {
        if (KV->shape[3] != 2 * hd + 4) return RAD_E_SHAPE;
    } else {
        if (KV->shape[3] < 2 * hd) return RAD_E_SHAPE;
    }

    const int64_t qh = gqa * kvh;
    int64_t qrows = 0, qh_t = 0, q_hs = 0, q_rs = 0;
    int64_t orows = 0, oh_t = 0, o_hs = 0, o_rs = 0;
    if (!cu_plane3(Q, hd, &qrows, &qh_t, &q_hs, &q_rs) ||
        !cu_plane3(O, hd, &orows, &oh_t, &o_hs, &o_rs))
        return RAD_E_SHAPE;
    if (qh_t != qh || oh_t != qh || qrows <= 0 || orows != qrows) return RAD_E_SHAPE;
    if ((q_hs | q_rs | o_hs | o_rs) & 1) return RAD_E_STRIDE;

    const int64_t n_seq = cu_numel(SU);
    if (n_seq <= 0) return RAD_E_SHAPE;
    if (!CUS && (qrows % n_seq) != 0) return RAD_E_SHAPE;
    if (CUS && cu_numel(CUS) != n_seq + 1) return RAD_E_SHAPE;
    const int64_t q_len = CUS ? 0 : (qrows / n_seq);

    const int64_t max_blocks = BT->rank >= 2 ? BT->shape[BT->rank - 1] : (cu_numel(BT) / n_seq);
    const int64_t bt_rs = BT->rank >= 2 ? BT->stride[BT->rank - 2] : max_blocks;
    const int64_t bt_cs = BT->rank >= 2 ? BT->stride[BT->rank - 1] : 1;
    const int64_t jcap = max_blocks * bs;
    const float scale = (float)rad_args_getf_or(a, "scale", 1.0 / sqrt((double)hd));
    cudaStream_t cs = (cudaStream_t)stream;

    const int64_t avg_qlen = CUS ? ((qrows + n_seq - 1) / n_seq) : q_len;
    const bool is_decode = (avg_qlen <= 16) && (qrows <= 64);

    const bool kv_align = (FORM == KV_BF16)
        ? ((((uintptr_t)KV->data & 15u) == 0u) && (((KV->stride[0] | KV->stride[1] | KV->stride[2]) & 7) == 0))
        : (FORM == KV_FP8)
            ? ((((uintptr_t)KV->data & 7u) == 0u) && (((KV->stride[0] | KV->stride[1] | KV->stride[2]) & 7) == 0))
            : ((((uintptr_t)KV->data & 3u) == 0u) && (((KV->stride[0] | KV->stride[1] | KV->stride[2]) & 3) == 0));

    /* Path 1: GQA-grouped Split-KV FlashDecoding for decode / speculative verify. */
    if (is_decode) {
        const int max_s = (qrows <= 16) ? 64 : 32;
        /* Path 1a: Tensor Core GQA-grouped Split-KV FlashDecoding (gqa >= 8, HD=128/256/512, KV_I8/FP8). */
        if constexpr (FORM == KV_I8 || FORM == KV_FP8) {
            const bool tc_ok = (FORM == KV_I8)
                ? cu_attn_has_bf16_mma((const void*)attn_paged_decode_tc_splitkv_kernel<128, KV_I8>)
                : cu_attn_has_fp8_mma((const void*)attn_paged_decode_tc_splitkv_kernel<128, KV_FP8>);
            if (tc_ok && (gqa % 4) == 0 && (hd == 128 || hd == 256 || hd == 512) &&
                kv_align && (((uintptr_t)Q->data & 3u) == 0u) && max_blocks >= 8) {
                const int gqa_t_tc = ((gqa % 16) == 0) ? 16 : (((gqa % 8) == 0) ? 8 : 4);
                const int64_t base_blocks = qrows * (qh / gqa_t_tc);
                const int64_t target_blocks = (int64_t)device_sms() * 2;
                const int64_t split_goal = target_blocks > 128 ? target_blocks : 128;
                int splits = 1;
                const int64_t blk_splits = (max_blocks > 0) ? ((max_blocks + 3) / 4) : 1;
                const int cap = (blk_splits > max_s) ? max_s : (int)(blk_splits > 0 ? blk_splits : 1);
                while (splits < cap && base_blocks * splits < split_goal) splits *= 2;
                if (splits > max_s) splits = max_s;
                while (splits > 1) {
                    const int64_t need = qrows * qh * (int64_t)splits * (hd + 2) * (int64_t)sizeof(float);
                    if (a->scratch && a->scratch_bytes >= need) break;
                    splits /= 2;
                }
                float* partials = (splits > 1) ? reinterpret_cast<float*>(a->scratch) : nullptr;
                const dim3 grid((unsigned)(qrows * (qh / gqa_t_tc)), (unsigned)splits, 1u);
                const int dev = device_index();
                bool launched_tc = false;
#define CU_TC_DEC(H_VAL, EPL_VAL)                                                                       \
                do {                                                                                    \
                    static std::atomic<int> s_tc_dec_smem[64]{};                                        \
                    const int smem_b = (int)sizeof(TcDecSmem<H_VAL, FORM>);                             \
                    int st_dec = (dev >= 0 && dev < 64) ? s_tc_dec_smem[dev].load(std::memory_order_acquire) : -1; \
                    if (dev >= 0 && dev < 64 && st_dec == 0) {                                          \
                        cudaFuncSetAttribute(attn_paged_decode_tc_splitkv_kernel<H_VAL, FORM>,          \
                                             cudaFuncAttributePreferredSharedMemoryCarveout,            \
                                             cudaSharedmemCarveoutMaxShared);                           \
                        cudaError_t e = cudaFuncSetAttribute(                                           \
                            attn_paged_decode_tc_splitkv_kernel<H_VAL, FORM>,                           \
                            cudaFuncAttributeMaxDynamicSharedMemorySize, smem_b);                       \
                        if (e != cudaSuccess) (void)cudaGetLastError();                                 \
                        st_dec = (e == cudaSuccess) ? 1 : -1;                                           \
                        s_tc_dec_smem[dev].store(st_dec, std::memory_order_release);                    \
                    }                                                                                   \
                    if (st_dec > 0) {                                                                   \
                        launch_pdl(attn_paged_decode_tc_splitkv_kernel<H_VAL, FORM>, grid, dim3(128),   \
                                   (size_t)smem_b, cs,                                                  \
                                   (const uint16_t*)Q->data, KV->data, (const int32_t*)BT->data,        \
                                   (const int32_t*)SU->data, KDES ? (const float*)KDES->data : nullptr, \
                                   VDES ? (const float*)VDES->data : nullptr,                           \
                                   CUS ? (const int32_t*)CUS->data : nullptr, (uint16_t*)O->data,       \
                                   partials, splits, gqa_t_tc, (int)qrows, (int)qh, (int)kvh, (int)gqa, \
                                   (int)bs, causal, window, scale, (int)n_seq, (int)q_len, jcap,        \
                                   q_rs, q_hs, o_rs, o_hs, bt_rs, bt_cs,                                \
                                   KV->stride[0], KV->stride[1], KV->stride[2]);                        \
                        if (splits > 1) {                                                               \
                            launch_pdl(attn_paged_combine_kernel<EPL_VAL>, dim3((unsigned)(qrows * qh)),\
                                       dim3(32), 0, cs, partials, nullptr, (uint16_t*)O->data, splits,  \
                                       (int)qh, o_rs, o_hs);                                            \
                        }                                                                               \
                        launched_tc = true;                                                             \
                    }                                                                                   \
                } while (0)
                if (hd == 128)      CU_TC_DEC(128, 4);
                else if (hd == 256) CU_TC_DEC(256, 8);
                else                CU_TC_DEC(512, 16);
#undef CU_TC_DEC
                if (launched_tc) return cudaGetLastError() == cudaSuccess ? RAD_OK : RAD_E_DEVICE;
            }
        }

        int gqa_t = 1;
        if (hd <= 128 && (gqa % 8) == 0) gqa_t = 8;
        else if ((gqa % 4) == 0)         gqa_t = 4;
        else if ((gqa % 2) == 0)         gqa_t = 2;
        const int64_t base_blocks = qrows * (qh / gqa_t);
        const int64_t target_blocks = (int64_t)device_sms() * 4;
        const int64_t split_goal = target_blocks > 128 ? target_blocks : 128;
        int splits = 1;
        const int64_t blk_splits = (max_blocks > 0) ? ((max_blocks + 3) / 4) : 1;
        const int cap = (blk_splits > max_s) ? max_s : (int)(blk_splits > 0 ? blk_splits : 1);
        while (splits < cap && base_blocks * splits < split_goal) splits *= 2;
        if (splits > max_s) splits = max_s;
        while (splits > 1) {
            const int64_t need = qrows * qh * (int64_t)splits * (hd + 2) * (int64_t)sizeof(float);
            if (a->scratch && a->scratch_bytes >= need) break;
            splits /= 2;
        }
        float* partials = (splits > 1) ? reinterpret_cast<float*>(a->scratch) : nullptr;
#define CU_SPLIT(EPL)                                                                               \
        launch_splitkv_epl<EPL, FORM>(                                                              \
            cs, (const uint16_t*)Q->data, KV->data, (const int32_t*)BT->data,                       \
            (const int32_t*)SU->data, KDES ? (const float*)KDES->data : nullptr,                    \
            VDES ? (const float*)VDES->data : nullptr, CUS ? (const int32_t*)CUS->data : nullptr,   \
            nullptr, (uint16_t*)O->data, partials, splits, (int)qrows, (int)qh, (int)kvh, (int)gqa, \
            (int)hd, (int)bs, causal, window, scale, (int)n_seq, (int)q_len, jcap,                  \
            q_rs, q_hs, o_rs, o_hs, bt_rs, bt_cs, KV->stride[0], KV->stride[1], KV->stride[2])
        if (hd == 64)       CU_SPLIT(2);
        else if (hd == 128) CU_SPLIT(4);
        else if (hd == 256) CU_SPLIT(8);
        else                CU_SPLIT(16);
#undef CU_SPLIT
        return cudaGetLastError() == cudaSuccess ? RAD_OK : RAD_E_DEVICE;
    }

    /* Path 2a: Native FP8 E4M3 Tensor Core FlashAttention-2 prefill (sm_89+, KV_FP8, HD 64/128/256/512). */
    if constexpr (FORM == KV_FP8) {
        if (cu_attn_has_fp8_mma((const void*)attn_paged_flash_prefill_fp8_kernel<128>) &&
            (hd == 64 || hd == 128 || hd == 256 || hd == 512) && kv_align &&
            (((uintptr_t)Q->data & 3u) == 0u)) {
            const int64_t max_q = CUS ? qrows : q_len;
            const unsigned max_tiles = (unsigned)((max_q + 63) / 64);
            const dim3 grid(max_tiles, (unsigned)n_seq, (unsigned)qh);
            if (hd == 512) {
                static std::atomic<int> s_fp8_512_smem[64]{};
                const int dev = device_index();
                int st = (dev >= 0 && dev < 64) ? s_fp8_512_smem[dev].load(std::memory_order_acquire) : -1;
                if (dev >= 0 && dev < 64 && st == 0) {
                    cudaFuncSetAttribute(attn_paged_flash_prefill_fp8_hd512_kernel,
                                         cudaFuncAttributePreferredSharedMemoryCarveout,
                                         cudaSharedmemCarveoutMaxShared);
                    cudaError_t e = cudaFuncSetAttribute(attn_paged_flash_prefill_fp8_hd512_kernel,
                                                         cudaFuncAttributeMaxDynamicSharedMemorySize,
                                                         (int)sizeof(Fp8Fa512Smem));
                    if (e != cudaSuccess) (void)cudaGetLastError();
                    st = (e == cudaSuccess) ? 1 : -1;
                    s_fp8_512_smem[dev].store(st, std::memory_order_release);
                }
                if (st > 0) {
                    attn_paged_flash_prefill_fp8_hd512_kernel<<<grid, 256, sizeof(Fp8Fa512Smem), cs>>>(
                        (const uint16_t*)Q->data, KV->data, (const int32_t*)BT->data,
                        (const int32_t*)SU->data, KDES ? (const float*)KDES->data : nullptr,
                        VDES ? (const float*)VDES->data : nullptr, CUS ? (const int32_t*)CUS->data : nullptr,
                        (uint16_t*)O->data, (int)qrows, (int)qh, (int)kvh, (int)gqa, (int)bs,
                        causal, window, scale, (int)n_seq, (int)q_len, jcap,
                        q_rs, q_hs, o_rs, o_hs, bt_rs, bt_cs, KV->stride[0], KV->stride[1], KV->stride[2]);
                    return cudaGetLastError() == cudaSuccess ? RAD_OK : RAD_E_DEVICE;
                }
            } else if (hd == 64) {
                attn_paged_flash_prefill_fp8_kernel<64><<<grid, 128, 0, cs>>>(
                    (const uint16_t*)Q->data, KV->data, (const int32_t*)BT->data,
                    (const int32_t*)SU->data, KDES ? (const float*)KDES->data : nullptr,
                    VDES ? (const float*)VDES->data : nullptr, CUS ? (const int32_t*)CUS->data : nullptr,
                    (uint16_t*)O->data, (int)qrows, (int)qh, (int)kvh, (int)gqa, (int)bs,
                    causal, window, scale, (int)n_seq, (int)q_len, jcap,
                    q_rs, q_hs, o_rs, o_hs, bt_rs, bt_cs, KV->stride[0], KV->stride[1], KV->stride[2]);
            } else if (hd == 128) {
                attn_paged_flash_prefill_fp8_kernel<128><<<grid, 128, 0, cs>>>(
                    (const uint16_t*)Q->data, KV->data, (const int32_t*)BT->data,
                    (const int32_t*)SU->data, KDES ? (const float*)KDES->data : nullptr,
                    VDES ? (const float*)VDES->data : nullptr, CUS ? (const int32_t*)CUS->data : nullptr,
                    (uint16_t*)O->data, (int)qrows, (int)qh, (int)kvh, (int)gqa, (int)bs,
                    causal, window, scale, (int)n_seq, (int)q_len, jcap,
                    q_rs, q_hs, o_rs, o_hs, bt_rs, bt_cs, KV->stride[0], KV->stride[1], KV->stride[2]);
            } else {
                static std::atomic<int> s_fp8_256_carve[64]{};
                const int dev = device_index();
                if (dev >= 0 && dev < 64 && !s_fp8_256_carve[dev].load(std::memory_order_acquire)) {
                    cudaFuncSetAttribute(attn_paged_flash_prefill_fp8_kernel<256>,
                                         cudaFuncAttributePreferredSharedMemoryCarveout,
                                         cudaSharedmemCarveoutMaxShared);
                    (void)cudaGetLastError();
                    s_fp8_256_carve[dev].store(1, std::memory_order_release);
                }
                attn_paged_flash_prefill_fp8_kernel<256><<<grid, 128, 0, cs>>>(
                    (const uint16_t*)Q->data, KV->data, (const int32_t*)BT->data,
                    (const int32_t*)SU->data, KDES ? (const float*)KDES->data : nullptr,
                    VDES ? (const float*)VDES->data : nullptr, CUS ? (const int32_t*)CUS->data : nullptr,
                    (uint16_t*)O->data, (int)qrows, (int)qh, (int)kvh, (int)gqa, (int)bs,
                    causal, window, scale, (int)n_seq, (int)q_len, jcap,
                    q_rs, q_hs, o_rs, o_hs, bt_rs, bt_cs, KV->stride[0], KV->stride[1], KV->stride[2]);
            }
            return cudaGetLastError() == cudaSuccess ? RAD_OK : RAD_E_DEVICE;
        }
    }

    /* Path 2a-i8: Native INT8 Tensor Core FlashAttention-2 prefill (sm_80+, KV_I8, HD 64/128/256/512). */
    if constexpr (FORM == KV_I8) {
        if (cu_attn_has_bf16_mma((const void*)attn_paged_flash_prefill_i8_kernel<128>) &&
            (hd == 64 || hd == 128 || hd == 256 || hd == 512) && kv_align &&
            (((uintptr_t)Q->data & 3u) == 0u)) {
            const int64_t max_q = CUS ? qrows : q_len;
            const unsigned max_tiles = (unsigned)((max_q + 63) / 64);
            const dim3 grid(max_tiles, (unsigned)n_seq, (unsigned)qh);
            if (hd == 512) {
                static std::atomic<int> s_i8_512_smem[64]{};
                const int dev = device_index();
                int st = (dev >= 0 && dev < 64) ? s_i8_512_smem[dev].load(std::memory_order_acquire) : -1;
                if (dev >= 0 && dev < 64 && st == 0) {
                    cudaFuncSetAttribute(attn_paged_flash_prefill_i8_hd512_kernel,
                                         cudaFuncAttributePreferredSharedMemoryCarveout,
                                         cudaSharedmemCarveoutMaxShared);
                    cudaError_t e = cudaFuncSetAttribute(attn_paged_flash_prefill_i8_hd512_kernel,
                                                         cudaFuncAttributeMaxDynamicSharedMemorySize,
                                                         (int)sizeof(I8Fa512Smem));
                    if (e != cudaSuccess) (void)cudaGetLastError();
                    st = (e == cudaSuccess) ? 1 : -1;
                    s_i8_512_smem[dev].store(st, std::memory_order_release);
                }
                if (st > 0) {
                    attn_paged_flash_prefill_i8_hd512_kernel<<<grid, 256, sizeof(I8Fa512Smem), cs>>>(
                        (const uint16_t*)Q->data, KV->data, (const int32_t*)BT->data,
                        (const int32_t*)SU->data, CUS ? (const int32_t*)CUS->data : nullptr,
                        (uint16_t*)O->data, (int)qrows, (int)qh, (int)kvh, (int)gqa, (int)bs,
                        causal, window, scale, (int)n_seq, (int)q_len, jcap,
                        q_rs, q_hs, o_rs, o_hs, bt_rs, bt_cs, KV->stride[0], KV->stride[1], KV->stride[2]);
                    return cudaGetLastError() == cudaSuccess ? RAD_OK : RAD_E_DEVICE;
                }
            } else if (hd == 256) {
                static std::atomic<int> s_i8_256_carve[64]{};
                const int dev = device_index();
                if (dev >= 0 && dev < 64 && !s_i8_256_carve[dev].load(std::memory_order_acquire)) {
                    cudaFuncSetAttribute(attn_paged_flash_prefill_i8_kernel<256>,
                                         cudaFuncAttributePreferredSharedMemoryCarveout,
                                         cudaSharedmemCarveoutMaxShared);
                    (void)cudaGetLastError();
                    s_i8_256_carve[dev].store(1, std::memory_order_release);
                }
                attn_paged_flash_prefill_i8_kernel<256><<<grid, 128, 0, cs>>>(
                    (const uint16_t*)Q->data, KV->data, (const int32_t*)BT->data,
                    (const int32_t*)SU->data, CUS ? (const int32_t*)CUS->data : nullptr,
                    (uint16_t*)O->data, (int)qrows, (int)qh, (int)kvh, (int)gqa, (int)bs,
                    causal, window, scale, (int)n_seq, (int)q_len, jcap,
                    q_rs, q_hs, o_rs, o_hs, bt_rs, bt_cs, KV->stride[0], KV->stride[1], KV->stride[2]);
                return cudaGetLastError() == cudaSuccess ? RAD_OK : RAD_E_DEVICE;
            } else if (hd == 128) {
                attn_paged_flash_prefill_i8_kernel<128><<<grid, 128, 0, cs>>>(
                    (const uint16_t*)Q->data, KV->data, (const int32_t*)BT->data,
                    (const int32_t*)SU->data, CUS ? (const int32_t*)CUS->data : nullptr,
                    (uint16_t*)O->data, (int)qrows, (int)qh, (int)kvh, (int)gqa, (int)bs,
                    causal, window, scale, (int)n_seq, (int)q_len, jcap,
                    q_rs, q_hs, o_rs, o_hs, bt_rs, bt_cs, KV->stride[0], KV->stride[1], KV->stride[2]);
                return cudaGetLastError() == cudaSuccess ? RAD_OK : RAD_E_DEVICE;
            } else {
                attn_paged_flash_prefill_i8_kernel<64><<<grid, 128, 0, cs>>>(
                    (const uint16_t*)Q->data, KV->data, (const int32_t*)BT->data,
                    (const int32_t*)SU->data, CUS ? (const int32_t*)CUS->data : nullptr,
                    (uint16_t*)O->data, (int)qrows, (int)qh, (int)kvh, (int)gqa, (int)bs,
                    causal, window, scale, (int)n_seq, (int)q_len, jcap,
                    q_rs, q_hs, o_rs, o_hs, bt_rs, bt_cs, KV->stride[0], KV->stride[1], KV->stride[2]);
                return cudaGetLastError() == cudaSuccess ? RAD_OK : RAD_E_DEVICE;
            }
        }
    }

    /* Path 2: BF16 Tensor Core FlashAttention-2 prefill (sm_80+, head_dim 64/128/256/512). */
    if (cu_attn_has_bf16_mma((const void*)attn_paged_flash_prefill_kernel<128, FORM>) &&
        (hd == 64 || hd == 128 || hd == 256 || hd == 512) && kv_align &&
        (((uintptr_t)Q->data & 3u) == 0u)) {
        const int64_t max_q = CUS ? qrows : q_len;
        if (hd == 512) {
            if constexpr (FORM == KV_BF16) {
                static std::atomic<int> s_bf_512_8w[64]{};
                const int dev = device_index();
                int st = (dev >= 0 && dev < 64) ? s_bf_512_8w[dev].load(std::memory_order_acquire) : -1;
                if (dev >= 0 && dev < 64 && st == 0) {
                    cudaFuncSetAttribute(attn_paged_flash_prefill_bf16_hd512_kernel,
                                         cudaFuncAttributePreferredSharedMemoryCarveout,
                                         cudaSharedmemCarveoutMaxShared);
                    cudaError_t e = cudaFuncSetAttribute(attn_paged_flash_prefill_bf16_hd512_kernel,
                                                         cudaFuncAttributeMaxDynamicSharedMemorySize,
                                                         (int)sizeof(Bf16Fa512Smem));
                    if (e != cudaSuccess) (void)cudaGetLastError();
                    st = (e == cudaSuccess) ? 1 : -1;
                    s_bf_512_8w[dev].store(st, std::memory_order_release);
                }
                if (st > 0) {
                    const unsigned max_tiles = (unsigned)((max_q + 63) / 64);
                    const dim3 grid(max_tiles, (unsigned)n_seq, (unsigned)qh);
                    attn_paged_flash_prefill_bf16_hd512_kernel<<<grid, 256, sizeof(Bf16Fa512Smem), cs>>>(
                        (const uint16_t*)Q->data, KV->data, (const int32_t*)BT->data,
                        (const int32_t*)SU->data, KDES ? (const float*)KDES->data : nullptr,
                        VDES ? (const float*)VDES->data : nullptr, CUS ? (const int32_t*)CUS->data : nullptr,
                        (uint16_t*)O->data, (int)qrows, (int)qh, (int)kvh, (int)gqa, (int)bs,
                        causal, window, scale, (int)n_seq, (int)q_len, jcap,
                        q_rs, q_hs, o_rs, o_hs, bt_rs, bt_cs, KV->stride[0], KV->stride[1], KV->stride[2]);
                    return cudaGetLastError() == cudaSuccess ? RAD_OK : RAD_E_DEVICE;
                }
            }
            const unsigned max_tiles = (unsigned)((max_q + 31) / 32);
            const dim3 grid(max_tiles, (unsigned)n_seq, (unsigned)qh);
            attn_paged_flash_prefill_hd512_kernel<FORM><<<grid, 128, 0, cs>>>(
                (const uint16_t*)Q->data, KV->data, (const int32_t*)BT->data,
                (const int32_t*)SU->data, KDES ? (const float*)KDES->data : nullptr,
                VDES ? (const float*)VDES->data : nullptr, CUS ? (const int32_t*)CUS->data : nullptr,
                (uint16_t*)O->data, (int)qrows, (int)qh, (int)kvh, (int)gqa, (int)bs,
                causal, window, scale, (int)n_seq, (int)q_len, jcap,
                q_rs, q_hs, o_rs, o_hs, bt_rs, bt_cs, KV->stride[0], KV->stride[1], KV->stride[2]);
            return cudaGetLastError() == cudaSuccess ? RAD_OK : RAD_E_DEVICE;
        }
        const unsigned max_tiles = (unsigned)((max_q + 63) / 64);
        const dim3 grid(max_tiles, (unsigned)n_seq, (unsigned)qh);
        if (hd == 64) {
            attn_paged_flash_prefill_kernel<64, FORM><<<grid, 128, 0, cs>>>(
                (const uint16_t*)Q->data, KV->data, (const int32_t*)BT->data,
                (const int32_t*)SU->data, KDES ? (const float*)KDES->data : nullptr,
                VDES ? (const float*)VDES->data : nullptr, CUS ? (const int32_t*)CUS->data : nullptr,
                (uint16_t*)O->data, (int)qrows, (int)qh, (int)kvh, (int)gqa, (int)bs,
                causal, window, scale, (int)n_seq, (int)q_len, jcap,
                q_rs, q_hs, o_rs, o_hs, bt_rs, bt_cs, KV->stride[0], KV->stride[1], KV->stride[2]);
        } else if (hd == 128) {
            attn_paged_flash_prefill_kernel<128, FORM><<<grid, 128, 0, cs>>>(
                (const uint16_t*)Q->data, KV->data, (const int32_t*)BT->data,
                (const int32_t*)SU->data, KDES ? (const float*)KDES->data : nullptr,
                VDES ? (const float*)VDES->data : nullptr, CUS ? (const int32_t*)CUS->data : nullptr,
                (uint16_t*)O->data, (int)qrows, (int)qh, (int)kvh, (int)gqa, (int)bs,
                causal, window, scale, (int)n_seq, (int)q_len, jcap,
                q_rs, q_hs, o_rs, o_hs, bt_rs, bt_cs, KV->stride[0], KV->stride[1], KV->stride[2]);
        } else {
            attn_paged_flash_prefill_kernel<256, FORM><<<grid, 128, 0, cs>>>(
                (const uint16_t*)Q->data, KV->data, (const int32_t*)BT->data,
                (const int32_t*)SU->data, KDES ? (const float*)KDES->data : nullptr,
                VDES ? (const float*)VDES->data : nullptr, CUS ? (const int32_t*)CUS->data : nullptr,
                (uint16_t*)O->data, (int)qrows, (int)qh, (int)kvh, (int)gqa, (int)bs,
                causal, window, scale, (int)n_seq, (int)q_len, jcap,
                q_rs, q_hs, o_rs, o_hs, bt_rs, bt_cs, KV->stride[0], KV->stride[1], KV->stride[2]);
        }
        return cudaGetLastError() == cudaSuccess ? RAD_OK : RAD_E_DEVICE;
    }

    /* Path 3: General warp-32 fallback (sm < 80 prefill or head_dim 256/512 prefill). */
    const int64_t units = qrows * qh;
    const unsigned grid = (unsigned)((units + 7) / 8);

#define CU_AP(EPL)                                                                                  \
    attn_paged_kernel<EPL, FORM><<<grid, 256, 0, cs>>>(                                             \
        (const uint16_t*)Q->data, KV->data, (const int32_t*)BT->data, (const int32_t*)SU->data,     \
        KDES ? (const float*)KDES->data : nullptr, VDES ? (const float*)VDES->data : nullptr,       \
        CUS ? (const int32_t*)CUS->data : nullptr, (uint16_t*)O->data, (int)qrows, (int)qh,         \
        (int)kvh, (int)gqa, (int)hd, (int)bs, causal, window, scale, (int)n_seq, (int)q_len, jcap,  \
        q_rs, q_hs, o_rs, o_hs, bt_rs, bt_cs, KV->stride[0], KV->stride[1], KV->stride[2])

    if (hd == 64)       CU_AP(2);
    else if (hd == 128) CU_AP(4);
    else if (hd == 256) CU_AP(8);
    else                CU_AP(16);
#undef CU_AP
    return cudaGetLastError() == cudaSuccess ? RAD_OK : RAD_E_DEVICE;
}

/* Extended launcher for attn_paged_sink (MODE=0), attn_paged_tree/qrow_tree (MODE=1), and
 * attn_paged_anchor_window (MODE=2). */
template <int FORM, int MODE>
int launch_attn_paged_ext(const RadArgs* a, RadStream stream) {
    const int need_t = (MODE == 2) ? 8 : 9;
    if (!a || !a->t || a->n_t < need_t) return RAD_E_INVAL;
    const RadTensor* Q     = cu_opt(a, 0);
    const RadTensor* KV    = cu_opt(a, 1);
    const RadTensor* BT    = cu_opt(a, 2);
    const RadTensor* SU    = cu_opt(a, 3);
    const RadTensor* KDES  = cu_opt(a, 4);
    const RadTensor* VDES  = cu_opt(a, 5);
    const RadTensor* CUS   = cu_opt(a, 6);
    const RadTensor* SINKS = (MODE == 0) ? cu_opt(a, 7) : nullptr;
    const RadTensor* O     = (MODE == 0) ? cu_opt(a, 8) : cu_opt(a, 7);
    const RadTensor* TPAR  = (MODE == 1) ? cu_opt(a, 8) : nullptr;
    if (!Q || !KV || !BT || !SU || !O) return RAD_E_INVAL;
    if constexpr (MODE == 0) { if (!SINKS) return RAD_E_INVAL; }
    if constexpr (MODE == 1) { if (!TPAR) return RAD_E_INVAL; }
    if (Q->dtype != RAD_BF16 || O->dtype != RAD_BF16) return RAD_E_DTYPE;

    if constexpr (FORM == KV_BF16) {
        if (KV->dtype != RAD_BF16) return RAD_E_DTYPE;
    } else if constexpr (FORM == KV_I8) {
        if (KV->dtype != RAD_I8) return RAD_E_DTYPE;
    } else {
        if (KV->dtype != RAD_F8E4M3) return RAD_E_DTYPE;
    }
    if (BT->dtype != RAD_I32 || SU->dtype != RAD_I32) return RAD_E_DTYPE;
    if constexpr (FORM == KV_FP8) {
        if (KDES && KDES->dtype != RAD_F32) return RAD_E_DTYPE;
        if (VDES && VDES->dtype != RAD_F32) return RAD_E_DTYPE;
    }
    if (CUS && CUS->dtype != RAD_I32 && CUS->dtype != RAD_U32) return RAD_E_DTYPE;
    if (SINKS && (SINKS->dtype != RAD_F32 || !cu_contig(SINKS))) return RAD_E_DTYPE;
    if (TPAR && (TPAR->dtype != RAD_I32 || !cu_contig(TPAR))) return RAD_E_DTYPE;

    const int64_t hd = cu_geti_or(a, "head_dim", Q->rank >= 3 ? Q->shape[Q->rank - 1] : 0);
    const int64_t gqa = cu_geti_or(a, "gqa", 1);
    const int64_t bs = cu_geti_or(a, "block_size", KV->rank == 4 ? KV->shape[2] : 0);
    const int causal = (int)cu_geti_or(a, "causal", 1);
    const int window = (int)cu_geti_or(a, "window", 0);
    if (gqa <= 0 || bs <= 0 || window < 0) return RAD_E_SHAPE;
    if constexpr (MODE == 2) { if (window <= 0) return RAD_E_SHAPE; }
    if (hd != 64 && hd != 128 && hd != 256 && hd != 512) return RAD_E_UNSUPPORTED;

    if (KV->rank != 4 || KV->stride[3] != 1) return RAD_E_STRIDE;
    const int64_t kvh = KV->shape[1];
    if (kvh <= 0 || KV->shape[2] != bs) return RAD_E_SHAPE;
    if constexpr (FORM == KV_I8) {
        if (KV->shape[3] != 2 * hd + 4) return RAD_E_SHAPE;
    } else {
        if (KV->shape[3] < 2 * hd) return RAD_E_SHAPE;
    }

    const int64_t qh = gqa * kvh;
    if (SINKS && cu_numel(SINKS) != qh) return RAD_E_SHAPE;
    int64_t qrows = 0, qh_t = 0, q_hs = 0, q_rs = 0;
    int64_t orows = 0, oh_t = 0, o_hs = 0, o_rs = 0;
    if (!cu_plane3(Q, hd, &qrows, &qh_t, &q_hs, &q_rs) ||
        !cu_plane3(O, hd, &orows, &oh_t, &o_hs, &o_rs))
        return RAD_E_SHAPE;
    if (qh_t != qh || oh_t != qh || qrows <= 0 || orows != qrows) return RAD_E_SHAPE;
    if ((q_hs | q_rs | o_hs | o_rs) & 1) return RAD_E_STRIDE;
    if (TPAR && cu_numel(TPAR) < qrows) return RAD_E_SHAPE;

    const int64_t n_seq = cu_numel(SU);
    if (n_seq <= 0) return RAD_E_SHAPE;
    if (!CUS && (qrows % n_seq) != 0) return RAD_E_SHAPE;
    if (CUS && cu_numel(CUS) != n_seq + 1) return RAD_E_SHAPE;
    const int64_t q_len = CUS ? 0 : (qrows / n_seq);

    const int64_t max_blocks = BT->rank >= 2 ? BT->shape[BT->rank - 1] : (cu_numel(BT) / n_seq);
    const int64_t bt_rs = BT->rank >= 2 ? BT->stride[BT->rank - 2] : max_blocks;
    const int64_t bt_cs = BT->rank >= 2 ? BT->stride[BT->rank - 1] : 1;
    const int64_t jcap = max_blocks * bs;
    const float scale = (float)rad_args_getf_or(a, "scale", 1.0 / sqrt((double)hd));
    cudaStream_t cs = (cudaStream_t)stream;

    /* For attn_paged_sink decode, run the fast GQA Split-KV FlashDecoding path with sinks folded in! */
    if constexpr (MODE == 0) {
        const int64_t avg_qlen = CUS ? ((qrows + n_seq - 1) / n_seq) : q_len;
        if (avg_qlen <= 16 && qrows <= 64) {
            const int max_s = (qrows <= 16) ? 64 : 32;
            int gqa_t = 1;
            if (hd <= 128 && (gqa % 8) == 0) gqa_t = 8;
            else if ((gqa % 4) == 0)         gqa_t = 4;
            else if ((gqa % 2) == 0)         gqa_t = 2;
            const int64_t base_blocks = qrows * (qh / gqa_t);
            const int64_t target_blocks = (int64_t)device_sms() * 4;
            const int64_t split_goal = target_blocks > 128 ? target_blocks : 128;
            int splits = 1;
            const int64_t blk_splits = (max_blocks > 0) ? ((max_blocks + 3) / 4) : 1;
            const int cap = (blk_splits > max_s) ? max_s : (int)(blk_splits > 0 ? blk_splits : 1);
            while (splits < cap && base_blocks * splits < split_goal) splits *= 2;
            if (splits > max_s) splits = max_s;
            while (splits > 1) {
                const int64_t need = qrows * qh * (int64_t)splits * (hd + 2) * (int64_t)sizeof(float);
                if (a->scratch && a->scratch_bytes >= need) break;
                splits /= 2;
            }
            float* partials = (splits > 1) ? reinterpret_cast<float*>(a->scratch) : nullptr;
#define CU_SPLIT_SINK(EPL)                                                                          \
            launch_splitkv_epl<EPL, FORM>(                                                          \
                cs, (const uint16_t*)Q->data, KV->data, (const int32_t*)BT->data,                   \
                (const int32_t*)SU->data, KDES ? (const float*)KDES->data : nullptr,                \
                VDES ? (const float*)VDES->data : nullptr, CUS ? (const int32_t*)CUS->data : nullptr,\
                (const float*)SINKS->data, (uint16_t*)O->data, partials, splits, (int)qrows,        \
                (int)qh, (int)kvh, (int)gqa, (int)hd, (int)bs, causal, window, scale, (int)n_seq,   \
                (int)q_len, jcap, q_rs, q_hs, o_rs, o_hs, bt_rs, bt_cs,                             \
                KV->stride[0], KV->stride[1], KV->stride[2])
            if (hd == 64)       CU_SPLIT_SINK(2);
            else if (hd == 128) CU_SPLIT_SINK(4);
            else if (hd == 256) CU_SPLIT_SINK(8);
            else                CU_SPLIT_SINK(16);
#undef CU_SPLIT_SINK
            return cudaGetLastError() == cudaSuccess ? RAD_OK : RAD_E_DEVICE;
        }
    }

    const int64_t units = qrows * qh;
    const unsigned grid = (unsigned)((units + 7) / 8);
#define CU_AP_EXT(EPL)                                                                              \
    launch_pdl(attn_paged_ext_kernel<EPL, FORM, MODE>, dim3(grid), dim3(256), 0, cs,                \
               (const uint16_t*)Q->data, KV->data, (const int32_t*)BT->data,                        \
               (const int32_t*)SU->data, KDES ? (const float*)KDES->data : nullptr,                 \
               VDES ? (const float*)VDES->data : nullptr, CUS ? (const int32_t*)CUS->data : nullptr,\
               SINKS ? (const float*)SINKS->data : nullptr,                                         \
               TPAR ? (const int32_t*)TPAR->data : nullptr,                                         \
               (uint16_t*)O->data, (int)qrows, (int)qh, (int)kvh, (int)gqa, (int)hd, (int)bs,       \
               causal, window, scale, (int)n_seq, (int)q_len, jcap, q_rs, q_hs, o_rs, o_hs,         \
               bt_rs, bt_cs, KV->stride[0], KV->stride[1], KV->stride[2])
    if (hd == 64)       CU_AP_EXT(2);
    else if (hd == 128) CU_AP_EXT(4);
    else if (hd == 256) CU_AP_EXT(8);
    else                CU_AP_EXT(16);
#undef CU_AP_EXT
    return cudaGetLastError() == cudaSuccess ? RAD_OK : RAD_E_DEVICE;
}

/* ================================================================== attn_dense
 * Query-tiled non-causal (HD=64 or 72: one thread per query row, whole head in registers)
 * and warp-per-row general/causal (HD=64, 128, 256). */
template <int HD>
__global__ __launch_bounds__(128) void attn_dense_qtile_kernel(
    const uint16_t* __restrict__ Q, const uint16_t* __restrict__ K, const uint16_t* __restrict__ V,
    const int32_t* __restrict__ cus, uint16_t* __restrict__ O,
    int rows, int qh, int gqa, int window, int wright, int block, float scale, int n_seq,
    int64_t q_hs, int64_t q_ts, int64_t k_hs, int64_t k_ts,
    int64_t v_hs, int64_t v_ts, int64_t o_hs, int64_t o_ts) {
    const int unit = (int)blockIdx.x * 128 + (int)threadIdx.x;
    if (unit >= rows * qh) return;

    const int tok = unit / qh;
    const int h   = unit % qh;
    const int kh  = h / gqa;

    int slo = 0, shi = rows;
    if (cus) {
        int s = 0;
        while (s + 1 < n_seq && cus[s + 1] <= tok) ++s;
        slo = cus[s];
        shi = cus[s + 1];
    }
    const int i = tok - slo;
    int jlo = slo, jhi = shi;
    if (block > 0) {
        const int b0 = slo + (i / block) * block;
        const int b1 = b0 + block;
        if (b0 > jlo) jlo = b0;
        if (b1 < jhi) jhi = b1;
    }
    if (window > 0) {
        const int w0 = tok - window + 1;
        if (w0 > jlo) jlo = w0;
        const int wr = wright > 0 ? wright : window;
        const int w1 = tok + wr;
        if (w1 < jhi) jhi = w1;
    }

    uint16_t* op = O + (int64_t)tok * o_ts + (int64_t)h * o_hs;
    if (jhi <= jlo) {
#pragma unroll
        for (int d = 0; d < HD; ++d) op[d] = 0;
        return;
    }

    float qv[HD], acc[HD];
    const uint16_t* qp = Q + (int64_t)tok * q_ts + (int64_t)h * q_hs;
#pragma unroll
    for (int d = 0; d < HD; ++d) {
        qv[d] = bf16_to_f32(qp[d]);
        acc[d] = 0.0f;
    }

    float m = -INFINITY, l = 0.0f;
    for (int j = jlo; j < jhi; ++j) {
        const uint16_t* kp = K + (int64_t)j * k_ts + (int64_t)kh * k_hs;
        float dot = 0.0f;
#pragma unroll
        for (int d = 0; d < HD; ++d) dot += qv[d] * bf16_to_f32(kp[d]);
        dot *= scale;
        const float mn = dot > m ? dot : m;
        const float a = attn_exp(m - mn);
        const float p = attn_exp(dot - mn);
        l = l * a + p;
        m = mn;
        const uint16_t* vp = V + (int64_t)j * v_ts + (int64_t)kh * v_hs;
#pragma unroll
        for (int d = 0; d < HD; ++d) acc[d] = acc[d] * a + p * bf16_to_f32(vp[d]);
    }

    const float inv = l > 0.0f ? (1.0f / l) : 0.0f;
#pragma unroll
    for (int d = 0; d < HD; ++d) op[d] = f32_to_bf16(acc[d] * inv);
}

template <int EPL>
__global__ __launch_bounds__(256) void attn_dense_wave_kernel(
    const uint16_t* __restrict__ Q, const uint16_t* __restrict__ K, const uint16_t* __restrict__ V,
    const int32_t* __restrict__ cus, uint16_t* __restrict__ O,
    int rows, int qh, int gqa, int causal, int window, int wright, int block, int cdiv,
    float scale, int n_seq,
    int64_t q_hs, int64_t q_ts, int64_t k_hs, int64_t k_ts,
    int64_t v_hs, int64_t v_ts, int64_t o_hs, int64_t o_ts) {
    const int lane = (int)threadIdx.x & 31;
    const int wave = (int)threadIdx.x >> 5;
    const int unit = (int)blockIdx.x * 8 + wave;
    if (unit >= rows * qh) return;

    const int tok = unit / qh;
    const int h   = unit % qh;
    const int kh  = h / gqa;

    int slo = 0, shi = rows;
    if (cus) {
        int s = 0;
        while (s + 1 < n_seq && cus[s + 1] <= tok) ++s;
        slo = cus[s];
        shi = cus[s + 1];
    }
    const int i = tok - slo;
    int jlo = slo, jhi = shi;
    if (causal) {
        const int ci = (cdiv > 1) ? ((i / cdiv + 1) * cdiv - 1) : i;
        const int chi = slo + ci + 1;
        if (chi < jhi) jhi = chi;
    }
    if (block > 0) {
        const int b0 = slo + (i / block) * block;
        const int b1 = b0 + block;
        if (b0 > jlo) jlo = b0;
        if (b1 < jhi) jhi = b1;
    }
    if (window > 0) {
        const int w0 = tok - window + 1;
        if (w0 > jlo) jlo = w0;
        if (!causal) {
            const int wr = wright > 0 ? wright : window;
            const int w1 = tok + wr;
            if (w1 < jhi) jhi = w1;
        }
    }

    uint16_t* op = O + (int64_t)tok * o_ts + (int64_t)h * o_hs + lane * EPL;
    if (jhi <= jlo) {
#pragma unroll
        for (int d = 0; d < EPL; ++d) op[d] = 0;
        return;
    }

    float qv[EPL], acc[EPL];
    ld_bf16_epl<EPL>(Q + (int64_t)tok * q_ts + (int64_t)h * q_hs + lane * EPL, qv);
#pragma unroll
    for (int d = 0; d < EPL; ++d) acc[d] = 0.0f;

    float m = -INFINITY, l = 0.0f;
    for (int j = jlo; j < jhi; ++j) {
        float kv[EPL];
        ld_bf16_epl<EPL>(K + (int64_t)j * k_ts + (int64_t)kh * k_hs + lane * EPL, kv);
        float dot = 0.0f;
#pragma unroll
        for (int d = 0; d < EPL; ++d) dot += qv[d] * kv[d];
        dot = wave_sum(dot) * scale;
        const float mn = dot > m ? dot : m;
        const float a = attn_exp(m - mn);
        const float p = attn_exp(dot - mn);
        l = l * a + p;
        m = mn;
        ld_bf16_epl<EPL>(V + (int64_t)j * v_ts + (int64_t)kh * v_hs + lane * EPL, kv);
#pragma unroll
        for (int d = 0; d < EPL; ++d) acc[d] = acc[d] * a + p * kv[d];
    }

    const float inv = l > 0.0f ? (1.0f / l) : 0.0f;
#pragma unroll
    for (int d = 0; d < EPL; ++d) op[d] = f32_to_bf16(acc[d] * inv);
}

/* ================================================================== sam_attn (HD=64) */
template <int HD>
__device__ __forceinline__ float sam_tab_dot(const uint16_t* __restrict__ tab, int rows, int want,
                                             int d, const float* __restrict__ qf) {
    if (rows == want) {
        const uint16_t* rp = tab + (int64_t)d * HD;
        float s = 0.0f;
#pragma unroll
        for (int i = 0; i < HD; ++i) s += qf[i] * bf16_to_f32(rp[i]);
        return s;
    }
    const double span = (double)rows / (double)want;
    double src = ((double)d + 0.5) * span - 0.5;
    if (src < 0.0) src = 0.0;
    if (src > (double)(rows - 1)) src = (double)(rows - 1);
    const int i0 = (int)src;
    const int i1 = i0 + 1 < rows ? i0 + 1 : i0;
    const float f = (float)(src - (double)i0);
    const uint16_t* a = tab + (int64_t)i0 * HD;
    const uint16_t* b = tab + (int64_t)i1 * HD;
    float s = 0.0f;
#pragma unroll
    for (int i = 0; i < HD; ++i) {
        const float av = bf16_to_f32(a[i]);
        const float bv = bf16_to_f32(b[i]);
        s += qf[i] * (av + (bv - av) * f);
    }
    return s;
}

__global__ __launch_bounds__(128) void sam_attn_kernel(
    const uint16_t* __restrict__ Q, const uint16_t* __restrict__ K, const uint16_t* __restrict__ V,
    const int32_t* __restrict__ cus, uint16_t* __restrict__ O,
    const uint16_t* __restrict__ RH, const uint16_t* __restrict__ RW,
    int rh_rows, int rw_rows, int q_ld, int k_ld, int v_ld, int o_ld,
    int orows, int nh, int gh, int gw, int th, int tw, int ntx, int ntiles, int chunks,
    float scale) {
    constexpr int HD = 64;
    const int b = (int)blockIdx.x;
    const int chunk = b % chunks;
    const int t1 = b / chunks;
    const int tile = t1 % ntiles;
    const int t2 = t1 / ntiles;
    const int h = t2 % nh;
    const int seg = t2 / nh;

    const int seg_lo = cus ? cus[seg] : 0;
    const int seg_hi = cus ? cus[seg + 1] : (gh * gw);
    const int q_in_tile = chunk * 128 + (int)threadIdx.x;
    const int ty = tile / ntx;
    const int tx = tile % ntx;
    const int r0 = ty * th, c0 = tx * tw;
    const int rh_tile = (r0 + th <= gh) ? th : (gh - r0);
    const int rw_tile = (c0 + tw <= gw) ? tw : (gw - c0);
    const int nq = rh_tile * rw_tile;
    if (q_in_tile >= nq) return;

    const int qr = q_in_tile / rw_tile;
    const int qc = q_in_tile % rw_tile;
    const int gr = r0 + qr;
    const int gc = c0 + qc;
    const int qrow = seg_lo + gr * gw + gc;

    if (seg_hi - seg_lo != gh * gw || qrow < 0 || qrow >= orows) {
        if (qrow >= 0 && qrow < orows) {
            uint16_t* op = O + (int64_t)qrow * o_ld + (int64_t)h * HD;
            for (int d = 0; d < HD; ++d) op[d] = (uint16_t)0x7fc0u;
        }
        return;
    }

    float qf[HD], acc[HD];
    const uint16_t* qp = Q + (int64_t)qrow * q_ld + (int64_t)h * HD;
#pragma unroll
    for (int d = 0; d < HD; ++d) {
        qf[d] = bf16_to_f32(qp[d]);
        acc[d] = 0.0f;
    }

    const int want_h = 2 * th - 1;
    const int want_w = 2 * tw - 1;
    float rw_dots[64];
    if (rw_tile <= 64) {
        for (int kc = 0; kc < rw_tile; ++kc) {
            rw_dots[kc] = sam_tab_dot<HD>(RW, rw_rows, want_w, qc - kc + (tw - 1), qf);
        }
    }

    float m = -INFINITY, l = 0.0f;
    for (int kr = 0; kr < rh_tile; ++kr) {
        const float rh_dot = sam_tab_dot<HD>(RH, rh_rows, want_h, qr - kr + (th - 1), qf);
        const int gkr = r0 + kr;
        for (int kc = 0; kc < rw_tile; ++kc) {
            const float rw_dot = (rw_tile <= 64)
                ? rw_dots[kc]
                : sam_tab_dot<HD>(RW, rw_rows, want_w, qc - kc + (tw - 1), qf);
            const int krow = seg_lo + gkr * gw + (c0 + kc);
            const uint16_t* kp = K + (int64_t)krow * k_ld + (int64_t)h * HD;
            float dot = 0.0f;
#pragma unroll
            for (int d = 0; d < HD; ++d) dot += qf[d] * bf16_to_f32(kp[d]);
            const float s = dot * scale + rh_dot + rw_dot;
            const float mn = s > m ? s : m;
            const float a = attn_exp(m - mn);
            const float p = attn_exp(s - mn);
            l = l * a + p;
            m = mn;
            const uint16_t* vp = V + (int64_t)krow * v_ld + (int64_t)h * HD;
#pragma unroll
            for (int d = 0; d < HD; ++d) acc[d] = acc[d] * a + p * bf16_to_f32(vp[d]);
        }
    }

    const float inv = l > 0.0f ? (1.0f / l) : 0.0f;
    uint16_t* op = O + (int64_t)qrow * o_ld + (int64_t)h * HD;
#pragma unroll
    for (int d = 0; d < HD; ++d) op[d] = f32_to_bf16(acc[d] * inv);
}

}  // namespace

extern "C" int64_t cu_rad_attn_paged_scratch(const RadArgs* a) {
    if (!a) return 0;
    const RadTensor* Q  = (a->t && a->n_t >= 1) ? &a->t[0] : nullptr;
    const RadTensor* KV = (a->t && a->n_t >= 2) ? &a->t[1] : nullptr;
    const int64_t hd  = cu_geti_or(a, "head_dim", (Q && Q->rank >= 3) ? Q->shape[Q->rank - 1] : 128);
    const int64_t gqa = cu_geti_or(a, "gqa", 1);
    const int64_t kvh = (KV && KV->rank >= 2) ? KV->shape[1] : 0;
    const int64_t qh  = cu_geti_or(a, "n_head", (kvh > 0 && gqa > 0) ? (gqa * kvh) : 32);
    int64_t qrows = (Q && Q->rank >= 1) ? Q->shape[0] : 0;
    if (qrows <= 0) {
        const int64_t max_seqs = cu_geti_or(a, "max_seqs", 4);
        const int64_t q_len    = cu_geti_or(a, "q_len", 1);
        qrows = max_seqs * (q_len > 0 ? q_len : 1);
    }
    if (qrows > 64) qrows = 64;
    if (qrows <= 0 || qh <= 0 || hd <= 0) return 0;
    const int64_t max_splits = (qrows <= 16) ? 64ll : 32ll;
    const int64_t raw = qrows * qh * max_splits * (hd + 2) * (int64_t)sizeof(float);
    return (raw + 255) & ~255ll;
}

static int launch_attn_paged_dyn(const RadArgs* a, RadStream stream) {
    if (!a || !a->t || a->n_t < 2) return RAD_E_INVAL;
    const uint32_t dt = a->t[1].dtype;
    if (dt == RAD_BF16)   return launch_attn_paged<KV_BF16>(a, stream);
    if (dt == RAD_I8)     return launch_attn_paged<KV_I8>(a, stream);
    if (dt == RAD_F8E4M3) return launch_attn_paged<KV_FP8>(a, stream);
    return RAD_E_DTYPE;
}

extern "C" int cu_rad_attn_paged_bf16(const RadArgs* a, RadStream stream) {
    return launch_attn_paged_dyn(a, stream);
}

extern "C" int cu_rad_attn_paged_i8(const RadArgs* a, RadStream stream) {
    return launch_attn_paged_dyn(a, stream);
}

extern "C" int cu_rad_attn_paged_fp8(const RadArgs* a, RadStream stream) {
    return launch_attn_paged_dyn(a, stream);
}

static int launch_attn_paged_ext_dyn(const RadArgs* a, RadStream stream, int mode) {
    if (!a || !a->t || a->n_t < 2) return RAD_E_INVAL;
    const uint32_t dt = a->t[1].dtype;
    if (mode == 0) {
        if (dt == RAD_BF16)   return launch_attn_paged_ext<KV_BF16, 0>(a, stream);
        if (dt == RAD_I8)     return launch_attn_paged_ext<KV_I8,   0>(a, stream);
        if (dt == RAD_F8E4M3) return launch_attn_paged_ext<KV_FP8,  0>(a, stream);
    } else if (mode == 1) {
        if (dt == RAD_BF16)   return launch_attn_paged_ext<KV_BF16, 1>(a, stream);
        if (dt == RAD_I8)     return launch_attn_paged_ext<KV_I8,   1>(a, stream);
        if (dt == RAD_F8E4M3) return launch_attn_paged_ext<KV_FP8,  1>(a, stream);
    } else {
        if (dt == RAD_BF16)   return launch_attn_paged_ext<KV_BF16, 2>(a, stream);
        if (dt == RAD_I8)     return launch_attn_paged_ext<KV_I8,   2>(a, stream);
        if (dt == RAD_F8E4M3) return launch_attn_paged_ext<KV_FP8,  2>(a, stream);
    }
    return RAD_E_DTYPE;
}

extern "C" int cu_rad_attn_paged_sink_bf16(const RadArgs* a, RadStream stream) {
    return launch_attn_paged_ext_dyn(a, stream, 0);
}
extern "C" int cu_rad_attn_paged_sink_i8(const RadArgs* a, RadStream stream) {
    return launch_attn_paged_ext_dyn(a, stream, 0);
}
extern "C" int cu_rad_attn_paged_sink_fp8(const RadArgs* a, RadStream stream) {
    return launch_attn_paged_ext_dyn(a, stream, 0);
}

extern "C" int cu_rad_attn_paged_tree_bf16(const RadArgs* a, RadStream stream) {
    return launch_attn_paged_ext_dyn(a, stream, 1);
}
extern "C" int cu_rad_attn_paged_tree_i8(const RadArgs* a, RadStream stream) {
    return launch_attn_paged_ext_dyn(a, stream, 1);
}
extern "C" int cu_rad_attn_paged_tree_fp8(const RadArgs* a, RadStream stream) {
    return launch_attn_paged_ext_dyn(a, stream, 1);
}

extern "C" int cu_rad_attn_paged_anchor_window_bf16(const RadArgs* a, RadStream stream) {
    return launch_attn_paged_ext_dyn(a, stream, 2);
}
extern "C" int cu_rad_attn_paged_anchor_window_i8(const RadArgs* a, RadStream stream) {
    return launch_attn_paged_ext_dyn(a, stream, 2);
}
extern "C" int cu_rad_attn_paged_anchor_window_fp8(const RadArgs* a, RadStream stream) {
    return launch_attn_paged_ext_dyn(a, stream, 2);
}

extern "C" int cu_rad_attn_dense_bf16(const RadArgs* a, RadStream stream) {
    if (!a || !a->t || a->n_t < 5) return RAD_E_INVAL;
    const RadTensor* Q  = cu_opt(a, 0);
    const RadTensor* K  = cu_opt(a, 1);
    const RadTensor* V  = cu_opt(a, 2);
    const RadTensor* CU = cu_opt(a, 3);
    const RadTensor* O  = cu_opt(a, 4);
    if (!Q || !K || !V || !O) return RAD_E_INVAL;
    if (Q->dtype != RAD_BF16 || K->dtype != RAD_BF16 || V->dtype != RAD_BF16 ||
        O->dtype != RAD_BF16)
        return RAD_E_DTYPE;

    const int64_t hd = cu_geti_or(a, "head_dim", Q->rank >= 3 ? Q->shape[Q->rank - 1] : 0);
    const int64_t gqa = cu_geti_or(a, "gqa", 1);
    const int causal = (int)cu_geti_or(a, "causal", 0);
    const int window = (int)cu_geti_or(a, "window", 0);
    const int wright = (int)cu_geti_or(a, "window_right", 0);
    const int block = (int)cu_geti_or(a, "block", 0);
    const int cdiv = (int)cu_geti_or(a, "causal_div", 1);
    if (gqa <= 0) return RAD_E_SHAPE;

    int64_t qrows = 0, qh = 0, q_hs = 0, q_ts = 0;
    int64_t krows = 0, kvh = 0, k_hs = 0, k_ts = 0;
    int64_t vrows = 0, vh = 0, v_hs = 0, v_ts = 0;
    int64_t orows = 0, oh = 0, o_hs = 0, o_ts = 0;
    if (!cu_plane3(Q, hd, &qrows, &qh, &q_hs, &q_ts) ||
        !cu_plane3(K, hd, &krows, &kvh, &k_hs, &k_ts) ||
        !cu_plane3(V, hd, &vrows, &vh, &v_hs, &v_ts) ||
        !cu_plane3(O, hd, &orows, &oh, &o_hs, &o_ts))
        return RAD_E_SHAPE;
    if (qrows <= 0 || krows != qrows || vrows != qrows || orows != qrows) return RAD_E_SHAPE;
    if (qh != gqa * kvh || vh != kvh || oh != qh) return RAD_E_SHAPE;

    int64_t n_seq = 1;
    if (CU) {
        if (CU->dtype != RAD_I32 && CU->dtype != RAD_U32) return RAD_E_DTYPE;
        if (CU->rank < 1 || CU->stride[CU->rank - 1] != 1) return RAD_E_STRIDE;
        const int64_t n = CU->shape[CU->rank - 1];
        if (n < 2) return RAD_E_SHAPE;
        n_seq = n - 1;
    }

    const float scale = (float)rad_args_getf_or(a, "scale", 1.0 / sqrt((double)hd));
    const int64_t units = qrows * qh;
    cudaStream_t cs = (cudaStream_t)stream;

    if (!causal && (hd == 64 || hd == 72)) {
        const unsigned grid = (unsigned)((units + 127) / 128);
        if (hd == 64)
            attn_dense_qtile_kernel<64><<<grid, 128, 0, cs>>>(
                (const uint16_t*)Q->data, (const uint16_t*)K->data, (const uint16_t*)V->data,
                CU ? (const int32_t*)CU->data : nullptr, (uint16_t*)O->data,
                (int)qrows, (int)qh, (int)gqa, window, wright, block, scale, (int)n_seq,
                q_hs, q_ts, k_hs, k_ts, v_hs, v_ts, o_hs, o_ts);
        else
            attn_dense_qtile_kernel<72><<<grid, 128, 0, cs>>>(
                (const uint16_t*)Q->data, (const uint16_t*)K->data, (const uint16_t*)V->data,
                CU ? (const int32_t*)CU->data : nullptr, (uint16_t*)O->data,
                (int)qrows, (int)qh, (int)gqa, window, wright, block, scale, (int)n_seq,
                q_hs, q_ts, k_hs, k_ts, v_hs, v_ts, o_hs, o_ts);
        return cudaGetLastError() == cudaSuccess ? RAD_OK : RAD_E_DEVICE;
    }

    if (hd != 64 && hd != 128 && hd != 256) return RAD_E_UNSUPPORTED;
    if ((q_hs | q_ts | k_hs | k_ts | v_hs | v_ts | o_hs | o_ts) & 1) return RAD_E_STRIDE;

    const unsigned grid = (unsigned)((units + 7) / 8);
#define CU_AD(EPL)                                                                                  \
    attn_dense_wave_kernel<EPL><<<grid, 256, 0, cs>>>(                                              \
        (const uint16_t*)Q->data, (const uint16_t*)K->data, (const uint16_t*)V->data,               \
        CU ? (const int32_t*)CU->data : nullptr, (uint16_t*)O->data,                                \
        (int)qrows, (int)qh, (int)gqa, causal, window, wright, block, cdiv, scale, (int)n_seq,      \
        q_hs, q_ts, k_hs, k_ts, v_hs, v_ts, o_hs, o_ts)
    if (hd == 64)       CU_AD(2);
    else if (hd == 128) CU_AD(4);
    else                CU_AD(8);
#undef CU_AD
    return cudaGetLastError() == cudaSuccess ? RAD_OK : RAD_E_DEVICE;
}

extern "C" int cu_rad_sam_attn_bf16(const RadArgs* a, RadStream stream) {
    if (!a || !a->t || a->n_t < 7) return RAD_E_INVAL;
    const RadTensor* Q  = cu_opt(a, 0);
    const RadTensor* K  = cu_opt(a, 1);
    const RadTensor* V  = cu_opt(a, 2);
    const RadTensor* CU = cu_opt(a, 3);
    const RadTensor* O  = cu_opt(a, 4);
    const RadTensor* RH = cu_opt(a, 5);
    const RadTensor* RW = cu_opt(a, 6);
    if (!Q || !K || !V || !O || !RH || !RW) return RAD_E_INVAL;
    if (Q->dtype != RAD_BF16 || K->dtype != RAD_BF16 || V->dtype != RAD_BF16 ||
        O->dtype != RAD_BF16 || RH->dtype != RAD_BF16 || RW->dtype != RAD_BF16)
        return RAD_E_DTYPE;

    const int64_t hd  = cu_geti_or(a, "head_dim", 64);
    const int64_t nh  = cu_geti_or(a, "n_head", 0);
    const int64_t gh  = cu_geti_or(a, "grid_h", 0);
    const int64_t gw  = cu_geti_or(a, "grid_w", 0);
    const int64_t win = cu_geti_or(a, "window", 0);
    if (hd != 64) return RAD_E_UNSUPPORTED;
    if (nh < 1 || gh < 1 || gw < 1 || win < 0) return RAD_E_SHAPE;

    int64_t qrows = 0, qh = 0, q_hs = 0, q_ts = 0;
    int64_t krows = 0, kh = 0, k_hs = 0, k_ts = 0;
    int64_t vrows = 0, vh = 0, v_hs = 0, v_ts = 0;
    int64_t orows = 0, oh = 0, o_hs = 0, o_ts = 0;
    if (!cu_plane3(Q, hd, &qrows, &qh, &q_hs, &q_ts) ||
        !cu_plane3(K, hd, &krows, &kh, &k_hs, &k_ts) ||
        !cu_plane3(V, hd, &vrows, &vh, &v_hs, &v_ts) ||
        !cu_plane3(O, hd, &orows, &oh, &o_hs, &o_ts))
        return RAD_E_SHAPE;
    if (qh != nh || kh != nh || vh != nh || oh != nh) return RAD_E_SHAPE;
    if (q_hs != hd || k_hs != hd || v_hs != hd || o_hs != hd) return RAD_E_STRIDE;
    if (qrows <= 0 || krows != qrows || vrows != qrows || orows != qrows) return RAD_E_SHAPE;

    const int64_t rh_rows = RH->rank >= 2 ? RH->shape[RH->rank - 2] : (cu_numel(RH) / hd);
    const int64_t rw_rows = RW->rank >= 2 ? RW->shape[RW->rank - 2] : (cu_numel(RW) / hd);
    int64_t rh_p = 0, rw_p = 0;
    if (!cu_row_pitch(RH, hd, rh_rows, &rh_p) || !cu_row_pitch(RW, hd, rw_rows, &rw_p))
        return RAD_E_STRIDE;
    if (rh_p != hd || rw_p != hd || rh_rows < 1 || rw_rows < 1) return RAD_E_STRIDE;

    const int64_t R = gh * gw;
    int64_t nseq = 1;
    if (CU) {
        if (CU->dtype != RAD_I32 && CU->dtype != RAD_U32) return RAD_E_DTYPE;
        const int64_t n = CU->shape[CU->rank - 1];
        if (n < 2) return RAD_E_SHAPE;
        nseq = n - 1;
        if (qrows != nseq * R) return RAD_E_SHAPE;
    } else if (qrows != R) {
        return RAD_E_SHAPE;
    }

    const float scale = (float)rad_args_getf_or(a, "scale", 1.0 / sqrt((double)hd));
    const int64_t th = win > 0 ? win : gh;
    const int64_t tw = win > 0 ? win : gw;
    const int64_t ntx = (gw + tw - 1) / tw;
    const int64_t nty = (gh + th - 1) / th;
    const int64_t ntiles = ntx * nty;
    const int64_t chunks = (th * tw + 127) / 128;
    const int64_t blocks = nseq * nh * ntiles * chunks;
    if (blocks <= 0 || blocks > 0x7fffffffLL) return RAD_E_SHAPE;

    sam_attn_kernel<<<(unsigned)blocks, 128, 0, (cudaStream_t)stream>>>(
        (const uint16_t*)Q->data, (const uint16_t*)K->data, (const uint16_t*)V->data,
        CU ? (const int32_t*)CU->data : nullptr, (uint16_t*)O->data,
        (const uint16_t*)RH->data, (const uint16_t*)RW->data,
        (int)rh_rows, (int)rw_rows, (int)q_ts, (int)k_ts, (int)v_ts, (int)o_ts,
        (int)qrows, (int)nh, (int)gh, (int)gw, (int)th, (int)tw, (int)ntx, (int)ntiles,
        (int)chunks, scale);
    return cudaGetLastError() == cudaSuccess ? RAD_OK : RAD_E_DEVICE;
}
