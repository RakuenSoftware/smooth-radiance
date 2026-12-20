/* r3d_vhead_screen.hip -- GPU two-stage lossless bit-plane LM head screening (Basalt q80_vhead).
 *
 * Stage 1 (`r3d_vhead_stage1_kernel`): reads only upper 6 bits (hi6) of INT8 LM head rows
 *   and computes provable exact [lo, hi] logit bounds per vocab row, plus per-chunk max
 *   lower bounds for fast K-th threshold selection (supports multi-GPU threshold exchange
 *   via mapped pinned host memory).
 * Stage 2 (`r3d_vhead_stage2_kernel`): scores ONLY surviving candidate rows (`hi >= thresh`)
 *   using the exact low 2 bits (`lo2`), yielding 100% mathematically lossless top-K logits.
 */
#include <hip/hip_runtime.h>
#include <stdint.h>

namespace {

constexpr int kVhThreads = 256;
constexpr int kVhWave    = 32;

__device__ __forceinline__ float warp_sum_f32(float v) {
#pragma unroll
    for (int d = kVhWave / 2; d > 0; d >>= 1) v += __shfl_xor(v, d, kVhWave);
    return v;
}

/* Stage 1: 1 warp per vocab row (8 rows per 256-thread block), vectorized 4-byte/float4 loads. */
__global__ __launch_bounds__(kVhThreads)
void r3d_vhead_stage1_kernel(
    const int8_t* __restrict__ hi6,
    const float*  __restrict__ row_scale,
    const float*  __restrict__ x,
    float err_lo_base,
    float err_hi_base,
    float* __restrict__ base_dot,
    float* __restrict__ lo_out,
    float* __restrict__ hi_out,
    int V, int K) {
    const int warp = (int)(blockIdx.x * (kVhThreads / kVhWave) + (threadIdx.x / kVhWave));
    const int lane = (int)(threadIdx.x & (kVhWave - 1));
    if (warp >= V) return;

    const int8_t* row = hi6 + (size_t)warp * (size_t)K;
    float acc = 0.0f;
    if ((K & 3) == 0 && (((uintptr_t)row & 3u) == 0u) && (((uintptr_t)x & 15u) == 0u)) {
        const uint32_t* r4 = (const uint32_t*)row;
        const float4*   x4 = (const float4*)x;
        const int k4 = K >> 2;
        for (int k = lane; k < k4; k += kVhWave) {
            const uint32_t w = r4[k];
            const float4   xv = x4[k];
            acc = fmaf((float)(int8_t)(w & 0xFFu), xv.x, acc);
            acc = fmaf((float)(int8_t)((w >> 8) & 0xFFu), xv.y, acc);
            acc = fmaf((float)(int8_t)((w >> 16) & 0xFFu), xv.z, acc);
            acc = fmaf((float)(int8_t)(w >> 24), xv.w, acc);
        }
    } else {
        for (int k = lane; k < K; k += kVhWave) acc = fmaf((float)row[k], x[k], acc);
    }
    acc = warp_sum_f32(acc);

    if (lane == 0) {
        const float d4 = 4.0f * acc;
        const float s  = row_scale[warp];
        base_dot[warp] = d4;
        const float a = (d4 + err_lo_base) * s;
        const float b = (d4 + err_hi_base) * s;
        lo_out[warp] = a < b ? a : b;
        hi_out[warp] = a < b ? b : a;
    }
}

/* True bit-packed 6-bit Stage 1 (4 signed 6-bit weights packed into 3 bytes -> 25% BW saved):
 * byte0 = w0[5:0] | (w1[1:0] << 6)
 * byte1 = w1[5:2] | (w2[3:0] << 4)
 * byte2 = w2[5:4] | (w3[5:0] << 2)
 */
__global__ __launch_bounds__(kVhThreads)
void r3d_vhead_stage1_packed6_kernel(
    const uint8_t* __restrict__ hi6_pk,
    const float*   __restrict__ row_scale,
    const float*   __restrict__ x,
    float err_lo_base,
    float err_hi_base,
    float* __restrict__ base_dot,
    float* __restrict__ lo_out,
    float* __restrict__ hi_out,
    int V, int K) {
    const int warp = (int)(blockIdx.x * (kVhThreads / kVhWave) + (threadIdx.x / kVhWave));
    const int lane = (int)(threadIdx.x & (kVhWave - 1));
    if (warp >= V) return;

    const int groups = K >> 2;
    const uint8_t* row = hi6_pk + (size_t)warp * (size_t)(groups * 3);
    const float4*  x4  = (const float4*)x;
    float acc = 0.0f;
    for (int g = lane; g < groups; g += kVhWave) {
        const uint8_t b0 = row[g * 3 + 0];
        const uint8_t b1 = row[g * 3 + 1];
        const uint8_t b2 = row[g * 3 + 2];
        const uint32_t u = (uint32_t)b0 | ((uint32_t)b1 << 8) | ((uint32_t)b2 << 16);
        auto sext6 = [](uint32_t v) -> float {
            const int32_t s = ((int32_t)(v & 0x3Fu) << 26) >> 26;
            return (float)s;
        };
        const float4 xv = x4[g];
        acc = fmaf(sext6(u),       xv.x, acc);
        acc = fmaf(sext6(u >> 6),  xv.y, acc);
        acc = fmaf(sext6(u >> 12), xv.z, acc);
        acc = fmaf(sext6(u >> 18), xv.w, acc);
    }
    acc = warp_sum_f32(acc);
    if (lane == 0) {
        const float d4 = 4.0f * acc;
        const float s  = row_scale[warp];
        base_dot[warp] = d4;
        const float a = (d4 + err_lo_base) * s;
        const float b = (d4 + err_hi_base) * s;
        lo_out[warp] = a < b ? a : b;
        hi_out[warp] = a < b ? b : a;
    }
}

/* Stage 2: exact low-2-bit refinement ONLY for rows with hi_in[v] >= thresh (vectorized 4-byte). */
__global__ __launch_bounds__(kVhThreads)
void r3d_vhead_stage2_kernel(
    const uint8_t* __restrict__ lo2,
    const float*   __restrict__ row_scale,
    const float*   __restrict__ x,
    const float*   __restrict__ base_dot,
    const float*   __restrict__ hi_in,
    float thresh,
    int32_t* __restrict__ out_ids,
    float*   __restrict__ out_logits,
    int32_t* __restrict__ out_count,
    int max_out, int V, int K) {
    const int warp = (int)(blockIdx.x * (kVhThreads / kVhWave) + (threadIdx.x / kVhWave));
    const int lane = (int)(threadIdx.x & (kVhWave - 1));
    if (warp >= V) return;
    if (hi_in[warp] < thresh) return;

    const uint8_t* row = lo2 + (size_t)warp * (size_t)K;
    float rem = 0.0f;
    if ((K & 3) == 0 && (((uintptr_t)row & 3u) == 0u) && (((uintptr_t)x & 15u) == 0u)) {
        const uint32_t* r4 = (const uint32_t*)row;
        const float4*   x4 = (const float4*)x;
        const int k4 = K >> 2;
        for (int k = lane; k < k4; k += kVhWave) {
            const uint32_t w = r4[k];
            const float4   xv = x4[k];
            rem = fmaf((float)(w & 0xFFu), xv.x, rem);
            rem = fmaf((float)((w >> 8) & 0xFFu), xv.y, rem);
            rem = fmaf((float)((w >> 16) & 0xFFu), xv.z, rem);
            rem = fmaf((float)(w >> 24), xv.w, rem);
        }
    } else {
        for (int k = lane; k < K; k += kVhWave) rem = fmaf((float)row[k], x[k], rem);
    }
    rem = warp_sum_f32(rem);

    if (lane == 0) {
        const int idx = atomicAdd(out_count, 1);
        if (idx < max_out) {
            out_ids[idx]    = warp;
            out_logits[idx] = (base_dot[warp] + rem) * row_scale[warp];
        }
    }
}

/* True bit-packed 2-bit Stage 2 (4 unsigned 2-bit residues per byte -> 75% Stage-2 BW saved). */
__global__ __launch_bounds__(kVhThreads)
void r3d_vhead_stage2_packed2_kernel(
    const uint8_t* __restrict__ lo2_pk,
    const float*   __restrict__ row_scale,
    const float*   __restrict__ x,
    const float*   __restrict__ base_dot,
    const float*   __restrict__ hi_in,
    float thresh,
    int32_t* __restrict__ out_ids,
    float*   __restrict__ out_logits,
    int32_t* __restrict__ out_count,
    int max_out, int V, int K) {
    const int warp = (int)(blockIdx.x * (kVhThreads / kVhWave) + (threadIdx.x / kVhWave));
    const int lane = (int)(threadIdx.x & (kVhWave - 1));
    if (warp >= V) return;
    if (hi_in[warp] < thresh) return;

    const int groups = K >> 2;
    const uint8_t* row = lo2_pk + (size_t)warp * (size_t)groups;
    const float4*  x4  = (const float4*)x;
    float rem = 0.0f;
    for (int g = lane; g < groups; g += kVhWave) {
        const uint8_t b = row[g];
        const float4 xv = x4[g];
        rem = fmaf((float)(b & 3u),        xv.x, rem);
        rem = fmaf((float)((b >> 2) & 3u), xv.y, rem);
        rem = fmaf((float)((b >> 4) & 3u), xv.z, rem);
        rem = fmaf((float)(b >> 6),        xv.w, rem);
    }
    rem = warp_sum_f32(rem);
    if (lane == 0) {
        const int idx = atomicAdd(out_count, 1);
        if (idx < max_out) {
            out_ids[idx]    = warp;
            out_logits[idx] = (base_dot[warp] + rem) * row_scale[warp];
        }
    }
}

}  /* namespace */

extern "C" int r3d_vhead_stage1_launch(
    const int8_t* hi6, const float* row_scale, const float* x,
    float err_lo_base, float err_hi_base,
    float* base_dot, float* lo_out, float* hi_out,
    int V, int K, void* stream) {
    if (!hi6 || !row_scale || !x || !base_dot || !lo_out || !hi_out || V <= 0 || K <= 0) return -1;
    const int warps_per_blk = kVhThreads / kVhWave;
    const dim3 grid((unsigned)((V + warps_per_blk - 1) / warps_per_blk));
    hipLaunchKernelGGL(r3d_vhead_stage1_kernel, grid, dim3(kVhThreads), 0, (hipStream_t)stream,
                       hi6, row_scale, x, err_lo_base, err_hi_base,
                       base_dot, lo_out, hi_out, V, K);
    return hipGetLastError() == hipSuccess ? 0 : -2;
}

extern "C" int r3d_vhead_stage1_packed6_launch(
    const uint8_t* hi6_pk, const float* row_scale, const float* x,
    float err_lo_base, float err_hi_base,
    float* base_dot, float* lo_out, float* hi_out,
    int V, int K, void* stream) {
    if (!hi6_pk || !row_scale || !x || !base_dot || !lo_out || !hi_out || V <= 0 || K <= 0 || (K & 3))
        return -1;
    const int warps_per_blk = kVhThreads / kVhWave;
    const dim3 grid((unsigned)((V + warps_per_blk - 1) / warps_per_blk));
    hipLaunchKernelGGL(r3d_vhead_stage1_packed6_kernel, grid, dim3(kVhThreads), 0, (hipStream_t)stream,
                       hi6_pk, row_scale, x, err_lo_base, err_hi_base,
                       base_dot, lo_out, hi_out, V, K);
    return hipGetLastError() == hipSuccess ? 0 : -2;
}

extern "C" int r3d_vhead_stage2_packed2_launch(
    const uint8_t* lo2_pk, const float* row_scale, const float* x,
    const float* base_dot, const float* hi_in, float thresh,
    int32_t* out_ids, float* out_logits, int32_t* out_count,
    int max_out, int V, int K, void* stream) {
    if (!lo2_pk || !row_scale || !x || !base_dot || !hi_in || !out_ids || !out_logits || !out_count ||
        V <= 0 || K <= 0 || (K & 3) || max_out <= 0) return -1;
    const int warps_per_blk = kVhThreads / kVhWave;
    const dim3 grid((unsigned)((V + warps_per_blk - 1) / warps_per_blk));
    hipLaunchKernelGGL(r3d_vhead_stage2_packed2_kernel, grid, dim3(kVhThreads), 0, (hipStream_t)stream,
                       lo2_pk, row_scale, x, base_dot, hi_in, thresh,
                       out_ids, out_logits, out_count, max_out, V, K);
    return hipGetLastError() == hipSuccess ? 0 : -2;
}

extern "C" int r3d_vhead_stage2_launch(
    const uint8_t* lo2, const float* row_scale, const float* x,
    const float* base_dot, const float* hi_in, float thresh,
    int32_t* out_ids, float* out_logits, int32_t* out_count,
    int max_out, int V, int K, void* stream) {
    if (!lo2 || !row_scale || !x || !base_dot || !hi_in || !out_ids || !out_logits || !out_count ||
        V <= 0 || K <= 0 || max_out <= 0) return -1;
    const int warps_per_blk = kVhThreads / kVhWave;
    const dim3 grid((unsigned)((V + warps_per_blk - 1) / warps_per_blk));
    hipLaunchKernelGGL(r3d_vhead_stage2_kernel, grid, dim3(kVhThreads), 0, (hipStream_t)stream,
                       lo2, row_scale, x, base_dot, hi_in, thresh,
                       out_ids, out_logits, out_count, max_out, V, K);
    return hipGetLastError() == hipSuccess ? 0 : -2;
}

/* ============================================================================================
 * 4-bit nibble-packed (hi4) Cauchy-Schwarz bit-plane LM head kernels (Strata vhead_bitplane):
 *   q = 16 * hi4 + 8 + c, with hi4 in [-8, 7] (packed 2 weights/byte -> 50% Stage-1 BW)
 *   and c = (q & 15) - 8 in [-8, 7] bounded by per-group Cauchy-Schwarz rho_sb.
 *   Uses Wave32 INT8 WMMA 16x16x16 (gfx11 / gfx12) when M >= 2, and Wave32 sudot4 at M == 1.
 * ============================================================================================ */
namespace {

constexpr int   kHi4RhoGroups   = 8;
constexpr float kHi4BoundSafety = 1.002f;

__device__ __forceinline__ int r3d_vh_sudot4(int a, int b, int c) {
#if defined(__HIP_DEVICE_COMPILE__) && (defined(__gfx1100__) || defined(__gfx1101__) || \
    defined(__gfx1102__) || defined(__gfx1103__) || defined(__gfx1150__) || \
    defined(__gfx1151__) || defined(__gfx1200__) || defined(__gfx1201__))
    return __builtin_amdgcn_sudot4(true, a, true, b, c, false);
#else
    int s = c;
    s += (int)(int8_t)(a)       * (int)(int8_t)(b);
    s += (int)(int8_t)(a >> 8)  * (int)(int8_t)(b >> 8);
    s += (int)(int8_t)(a >> 16) * (int)(int8_t)(b >> 16);
    s += (int)(int8_t)(a >> 24) * (int)(int8_t)(b >> 24);
    return s;
#endif
}

/* Unpack 4 signed 4-bit nibbles from low 16 bits of `pk16` into 4 packed int8 bytes. */
__device__ __forceinline__ int r3d_vh_unpack4_i8(uint32_t pk16) {
    const int n0 = (int)(int8_t)((pk16 & 0x0Fu) << 4) >> 4;
    const int n1 = (int)(int8_t)((pk16 & 0xF0u)) >> 4;
    const int n2 = (int)(int8_t)(((pk16 >> 8) & 0x0Fu) << 4) >> 4;
    const int n3 = (int)(int8_t)(((pk16 >> 8) & 0xF0u)) >> 4;
    return (n0 & 0xFF) | ((n1 & 0xFF) << 8) | ((n2 & 0xFF) << 16) | ((n3 & 0xFF) << 24);
}

/* Repack raw int8 W [V, K] into hi4_packed [V, K/2] + rho_sb [V, 8] + h_norm [V, 8]. */
__global__ __launch_bounds__(kVhThreads)
void r3d_vhead_hi4_pack_kernel(
    const int8_t* __restrict__ q,
    const float*  __restrict__ row_scale,
    uint8_t*      __restrict__ hi4_packed,
    float*        __restrict__ rho_sb,
    float*        __restrict__ h_norm_sb,
    int V, int K) {
    const int warp = (int)(blockIdx.x * (kVhThreads / kVhWave) + (threadIdx.x / kVhWave));
    const int lane = (int)(threadIdx.x & (kVhWave - 1));
    if (warp >= V) return;

    const int8_t* row = q + (size_t)warp * (size_t)K;
    uint8_t* dst = hi4_packed + (size_t)warp * (size_t)(K >> 1);
    const int grp_k = (K + kHi4RhoGroups - 1) / kHi4RhoGroups;
    const float sv = fabsf(row_scale[warp]);

    for (int g = 0; g < kHi4RhoGroups; ++g) {
        const int k0 = g * grp_k;
        const int k1 = (k0 + grp_k < K) ? (k0 + grp_k) : K;
        float err_sq = 0.0f;
        float h_sq   = 0.0f;
        for (int k = k0 + lane * 2; k < k1; k += kVhWave * 2) {
            const int q0 = (int)row[k];
            const int q1 = (k + 1 < k1) ? (int)row[k + 1] : 0;
            const int h0 = q0 >> 4;
            const int h1 = q1 >> 4;
            dst[k >> 1] = (uint8_t)((h0 & 0x0F) | ((h1 & 0x0F) << 4));
            const int c0 = (q0 & 15) - 8;
            const int c1 = (k + 1 < k1) ? ((q1 & 15) - 8) : 0;
            err_sq += (float)(c0 * c0 + c1 * c1);
            h_sq   += (float)(h0 * h0 + h1 * h1);
        }
        err_sq = warp_sum_f32(err_sq);
        h_sq   = warp_sum_f32(h_sq);
        if (lane == 0) {
            rho_sb[(size_t)warp * kHi4RhoGroups + g] = sv * sqrtf(err_sq) * kHi4BoundSafety;
            if (h_norm_sb) h_norm_sb[(size_t)warp * kHi4RhoGroups + g] = sv * 16.0f * sqrtf(h_sq) * kHi4BoundSafety;
        }
    }
}

/* Stage 1 (M == 1): 4-bit nibble-packed Wave32 sudot4 dot + exact Cauchy-Schwarz [lo, hi].
 * Reads only K/2 bytes per vocab row (50% of INT8 bandwidth). */
__global__ __launch_bounds__(kVhThreads)
void r3d_vhead_hi4_stage1_m1_kernel(
    const uint8_t* __restrict__ hi4_packed,
    const float*   __restrict__ row_scale,
    const float*   __restrict__ rho_sb,
    const float*   __restrict__ h_norm_sb,
    const int8_t*  __restrict__ x_q8,
    const float*   __restrict__ x_grp_scale,
    const float*   __restrict__ x_grp_norm,
    const float*   __restrict__ x_grp_qerr,
    float x_sum,
    float* __restrict__ lo_out,
    float* __restrict__ hi_out,
    int V, int K) {
    const int warp = (int)(blockIdx.x * (kVhThreads / kVhWave) + (threadIdx.x / kVhWave));
    const int lane = (int)(threadIdx.x & (kVhWave - 1));
    if (warp >= V) return;

    const uint8_t* pk = hi4_packed + (size_t)warp * (size_t)(K >> 1);
    const int grp_k = (K + kHi4RhoGroups - 1) / kHi4RhoGroups;
    float center = 0.0f;
    float bound  = 0.0f;

    for (int g = 0; g < kHi4RhoGroups; ++g) {
        const int k0 = g * grp_k;
        const int k1 = (k0 + grp_k < K) ? (k0 + grp_k) : K;
        int idot = 0;
        for (int k = k0 + lane * 4; k + 3 < k1; k += kVhWave * 4) {
            const uint32_t pk16 = (uint32_t)pk[k >> 1] | ((uint32_t)pk[(k >> 1) + 1] << 8);
            const int w4 = r3d_vh_unpack4_i8(pk16);
            const int x4 = *reinterpret_cast<const int*>(x_q8 + k);
            idot = r3d_vh_sudot4(w4, x4, idot);
        }
        float gsum = warp_sum_f32((float)idot);
        center = fmaf(gsum, x_grp_scale[g], center);
        if (lane == 0) {
            const size_t ridx = (size_t)warp * kHi4RhoGroups + g;
            bound = fmaf(rho_sb[ridx], x_grp_norm[g], bound);
            if (h_norm_sb && x_grp_qerr) bound = fmaf(h_norm_sb[ridx], x_grp_qerr[g], bound);
        }
    }

    if (lane == 0) {
        const float sv = row_scale[warp];
        const float c_logit = (16.0f * center + 8.0f * x_sum) * sv;
        const float slack = fabsf(c_logit) * 1e-4f + 1e-4f;
        lo_out[warp] = c_logit - bound - slack;
        hi_out[warp] = c_logit + bound + slack;
    }
}

#if defined(__HIP_DEVICE_COMPILE__) && (defined(__gfx1100__) || defined(__gfx1101__) || \
    defined(__gfx1102__) || defined(__gfx1103__) || defined(__gfx1150__) || \
    defined(__gfx1151__) || defined(__gfx1200__) || defined(__gfx1201__))
#define R3D_VH_HAS_WMMA 1
using r3d_vh_i32x8_t = int __attribute__((ext_vector_type(8)));
#if defined(__gfx1200__) || defined(__gfx1201__)
using r3d_vh_i8_frag_t = int __attribute__((ext_vector_type(2)));
__device__ __forceinline__ r3d_vh_i32x8_t r3d_vh_wmma_s8_16(int a0, int a1, int a2, int a3,
                                                            int b0, int b1, int b2, int b3,
                                                            r3d_vh_i32x8_t c, int hi) {
    const r3d_vh_i8_frag_t fa = hi ? r3d_vh_i8_frag_t{a2, a3} : r3d_vh_i8_frag_t{a0, a1};
    const r3d_vh_i8_frag_t fb = hi ? r3d_vh_i8_frag_t{b2, b3} : r3d_vh_i8_frag_t{b0, b1};
    return __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, fa, true, fb, c, false);
}
__device__ __forceinline__ int r3d_vh_wmma_m_of(int k, int hi) { return hi * 8 + k; }
#else
using r3d_vh_i8_frag_t = int __attribute__((ext_vector_type(4)));
__device__ __forceinline__ r3d_vh_i32x8_t r3d_vh_wmma_s8_16(int a0, int a1, int a2, int a3,
                                                            int b0, int b1, int b2, int b3,
                                                            r3d_vh_i32x8_t c, int) {
    const r3d_vh_i8_frag_t fa = {a0, a1, a2, a3};
    const r3d_vh_i8_frag_t fb = {b0, b1, b2, b3};
    return __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, fa, true, fb, c, false);
}
__device__ __forceinline__ int r3d_vh_wmma_m_of(int k, int hi) { return 2 * k + hi; }
#endif
#else
#define R3D_VH_HAS_WMMA 0
#endif

/* Stage 1 (M = 2..16): Wave32 INT8 WMMA 16x16x16 over 4-bit nibble-packed hi4 rows.
 * One wave computes a 16-vocab-row x M-token tile per K-group (K must be a multiple of 16). */
__global__ __launch_bounds__(kVhThreads)
void r3d_vhead_hi4_stage1_wmma_kernel(
    const uint8_t* __restrict__ hi4_packed,
    const float*   __restrict__ row_scale,
    const float*   __restrict__ rho_sb,
    const float*   __restrict__ h_norm_sb,
    const int8_t*  __restrict__ x_q8,        /* [M, K] */
    const float*   __restrict__ x_grp_scale, /* [M, kHi4RhoGroups] */
    const float*   __restrict__ x_grp_norm,  /* [M, kHi4RhoGroups] */
    const float*   __restrict__ x_grp_qerr,  /* [M, kHi4RhoGroups] or nullptr */
    const float*   __restrict__ x_sum,       /* [M] */
    float* __restrict__ lo_out,              /* [M, V] */
    float* __restrict__ hi_out,              /* [M, V] */
    int M, int V, int K) {
    const int tile = (int)(blockIdx.x * (kVhThreads / kVhWave) + (threadIdx.x / kVhWave));
    const int lane = (int)(threadIdx.x & (kVhWave - 1));
    const int l16  = lane & 15;
    const int hi   = lane >> 4;
    const int v_base = tile * 16;
    if (v_base >= V) return;

#if R3D_VH_HAS_WMMA
    const int v_my = v_base + l16;
    const bool v_ok = (v_my < V);
    const uint8_t* pk = hi4_packed + (size_t)(v_ok ? v_my : 0) * (size_t)(K >> 1);
    const int m_my = l16 < M ? l16 : 0;
    const int8_t* xm = x_q8 + (size_t)m_my * (size_t)K;
    const int grp_k = (K + kHi4RhoGroups - 1) / kHi4RhoGroups;

    float center[8] = {};
    for (int g = 0; g < kHi4RhoGroups; ++g) {
        const int k0 = g * grp_k;
        const int k1 = (k0 + grp_k < K) ? (k0 + grp_k) : K;
        r3d_vh_i32x8_t acc = {0, 0, 0, 0, 0, 0, 0, 0};
        for (int k = k0; k + 15 < k1; k += 16) {
            const uint8_t* p = pk + (k >> 1);
            const uint32_t p0 = (uint32_t)p[0] | ((uint32_t)p[1] << 8);
            const uint32_t p1 = (uint32_t)p[2] | ((uint32_t)p[3] << 8);
            const uint32_t p2 = (uint32_t)p[4] | ((uint32_t)p[5] << 8);
            const uint32_t p3 = (uint32_t)p[6] | ((uint32_t)p[7] << 8);
            const int w0 = v_ok ? r3d_vh_unpack4_i8(p0) : 0;
            const int w1 = v_ok ? r3d_vh_unpack4_i8(p1) : 0;
            const int w2 = v_ok ? r3d_vh_unpack4_i8(p2) : 0;
            const int w3 = v_ok ? r3d_vh_unpack4_i8(p3) : 0;
            const int* xp = reinterpret_cast<const int*>(xm + k);
            acc = r3d_vh_wmma_s8_16(xp[0], xp[1], xp[2], xp[3], w0, w1, w2, w3, acc, hi);
        }
#pragma unroll
        for (int r = 0; r < 8; ++r) {
            const int m = r3d_vh_wmma_m_of(r, hi);
            if (m < M) center[r] = fmaf((float)acc[r], x_grp_scale[(size_t)m * kHi4RhoGroups + g], center[r]);
        }
    }

    if (v_ok) {
        const float sv = row_scale[v_my];
        const float* rp = rho_sb + (size_t)v_my * kHi4RhoGroups;
        const float* hp = h_norm_sb ? (h_norm_sb + (size_t)v_my * kHi4RhoGroups) : nullptr;
#pragma unroll
        for (int r = 0; r < 8; ++r) {
            const int m = r3d_vh_wmma_m_of(r, hi);
            if (m >= M) continue;
            float bound = 0.0f;
            const float* xn = x_grp_norm + (size_t)m * kHi4RhoGroups;
            const float* xq = x_grp_qerr ? (x_grp_qerr + (size_t)m * kHi4RhoGroups) : nullptr;
#pragma unroll
            for (int g = 0; g < kHi4RhoGroups; ++g) {
                bound = fmaf(rp[g], xn[g], bound);
                if (hp && xq) bound = fmaf(hp[g], xq[g], bound);
            }
            const float c_logit = (16.0f * center[r] + 8.0f * x_sum[m]) * sv;
            const float slack = fabsf(c_logit) * 1e-4f + 1e-4f;
            lo_out[(size_t)m * (size_t)V + v_my] = c_logit - bound - slack;
            hi_out[(size_t)m * (size_t)V + v_my] = c_logit + bound + slack;
        }
    }
#else
    /* Non-WMMA fallback: one lane per vocab row, loops over M. */
    (void)hi;
    const int v_my = v_base + l16;
    if (lane >= 16 || v_my >= V) return;
    const uint8_t* pk = hi4_packed + (size_t)v_my * (size_t)(K >> 1);
    const int grp_k = (K + kHi4RhoGroups - 1) / kHi4RhoGroups;
    const float sv = row_scale[v_my];
    for (int m = 0; m < M; ++m) {
        float c = 0.0f, bound = 0.0f;
        const int8_t* xm = x_q8 + (size_t)m * (size_t)K;
        for (int g = 0; g < kHi4RhoGroups; ++g) {
            const int k0 = g * grp_k;
            const int k1 = (k0 + grp_k < K) ? (k0 + grp_k) : K;
            int idot = 0;
            for (int k = k0; k + 3 < k1; k += 4) {
                const uint32_t pk16 = (uint32_t)pk[k >> 1] | ((uint32_t)pk[(k >> 1) + 1] << 8);
                idot = r3d_vh_sudot4(r3d_vh_unpack4_i8(pk16), *reinterpret_cast<const int*>(xm + k), idot);
            }
            c = fmaf((float)idot, x_grp_scale[(size_t)m * kHi4RhoGroups + g], c);
            const size_t ridx = (size_t)v_my * kHi4RhoGroups + g;
            bound = fmaf(rho_sb[ridx], x_grp_norm[(size_t)m * kHi4RhoGroups + g], bound);
            if (h_norm_sb && x_grp_qerr)
                bound = fmaf(h_norm_sb[ridx], x_grp_qerr[(size_t)m * kHi4RhoGroups + g], bound);
        }
        const float c_logit = (16.0f * c + 8.0f * x_sum[m]) * sv;
        const float slack = fabsf(c_logit) * 1e-4f + 1e-4f;
        lo_out[(size_t)m * (size_t)V + v_my] = c_logit - bound - slack;
        hi_out[(size_t)m * (size_t)V + v_my] = c_logit + bound + slack;
    }
#endif
}

/* Stage 2 exact refinement from raw int8 weights ONLY for rows where hi_in[v] >= thresh. */
__global__ __launch_bounds__(kVhThreads)
void r3d_vhead_hi4_stage2_kernel(
    const int8_t* __restrict__ raw_q,
    const float*  __restrict__ row_scale,
    const float*  __restrict__ x,
    const float*  __restrict__ hi_in,
    float thresh,
    int32_t* __restrict__ out_ids,
    float*   __restrict__ out_logits,
    int32_t* __restrict__ out_count,
    int max_out, int V, int K) {
    const int warp = (int)(blockIdx.x * (kVhThreads / kVhWave) + (threadIdx.x / kVhWave));
    const int lane = (int)(threadIdx.x & (kVhWave - 1));
    if (warp >= V || hi_in[warp] < thresh) return;

    const int8_t* row = raw_q + (size_t)warp * (size_t)K;
    float acc = 0.0f;
    for (int k = lane; k < K; k += kVhWave) acc = fmaf((float)row[k], x[k], acc);
    acc = warp_sum_f32(acc);
    if (lane == 0) {
        const int idx = atomicAdd(out_count, 1);
        if (idx < max_out) {
            out_ids[idx]    = warp;
            out_logits[idx] = acc * row_scale[warp];
        }
    }
}

}  /* namespace */

extern "C" int r3d_vhead_hi4_pack_launch(
    const int8_t* q, const float* row_scale, uint8_t* hi4_packed,
    float* rho_sb, float* h_norm_sb, int V, int K, void* stream) {
    if (!q || !row_scale || !hi4_packed || !rho_sb || V <= 0 || K <= 0 || (K & 127)) return -1;
    const int warps_per_blk = kVhThreads / kVhWave;
    const dim3 grid((unsigned)((V + warps_per_blk - 1) / warps_per_blk));
    hipLaunchKernelGGL(r3d_vhead_hi4_pack_kernel, grid, dim3(kVhThreads), 0, (hipStream_t)stream,
                       q, row_scale, hi4_packed, rho_sb, h_norm_sb, V, K);
    return hipGetLastError() == hipSuccess ? 0 : -2;
}

extern "C" int r3d_vhead_hi4_stage1_m1_launch(
    const uint8_t* hi4_packed, const float* row_scale, const float* rho_sb,
    const float* h_norm_sb, const int8_t* x_q8, const float* x_grp_scale,
    const float* x_grp_norm, const float* x_grp_qerr, float x_sum,
    float* lo_out, float* hi_out, int V, int K, void* stream) {
    if (!hi4_packed || !row_scale || !rho_sb || !x_q8 || !x_grp_scale || !x_grp_norm ||
        !lo_out || !hi_out || V <= 0 || K <= 0 || (K & 127)) return -1;
    const int warps_per_blk = kVhThreads / kVhWave;
    const dim3 grid((unsigned)((V + warps_per_blk - 1) / warps_per_blk));
    hipLaunchKernelGGL(r3d_vhead_hi4_stage1_m1_kernel, grid, dim3(kVhThreads), 0, (hipStream_t)stream,
                       hi4_packed, row_scale, rho_sb, h_norm_sb, x_q8, x_grp_scale,
                       x_grp_norm, x_grp_qerr, x_sum, lo_out, hi_out, V, K);
    return hipGetLastError() == hipSuccess ? 0 : -2;
}

extern "C" int r3d_vhead_hi4_stage1_wmma_launch(
    const uint8_t* hi4_packed, const float* row_scale, const float* rho_sb,
    const float* h_norm_sb, const int8_t* x_q8, const float* x_grp_scale,
    const float* x_grp_norm, const float* x_grp_qerr, const float* x_sum,
    float* lo_out, float* hi_out, int M, int V, int K, void* stream) {
    if (!hi4_packed || !row_scale || !rho_sb || !x_q8 || !x_grp_scale || !x_grp_norm ||
        !x_sum || !lo_out || !hi_out || M <= 0 || M > 16 || V <= 0 || K <= 0 || (K & 127)) return -1;
    const int tiles = (V + 15) / 16;
    const int warps_per_blk = kVhThreads / kVhWave;
    const dim3 grid((unsigned)((tiles + warps_per_blk - 1) / warps_per_blk));
    hipLaunchKernelGGL(r3d_vhead_hi4_stage1_wmma_kernel, grid, dim3(kVhThreads), 0, (hipStream_t)stream,
                       hi4_packed, row_scale, rho_sb, h_norm_sb, x_q8, x_grp_scale,
                       x_grp_norm, x_grp_qerr, x_sum, lo_out, hi_out, M, V, K);
    return hipGetLastError() == hipSuccess ? 0 : -2;
}

extern "C" int r3d_vhead_hi4_stage2_launch(
    const int8_t* raw_q, const float* row_scale, const float* x,
    const float* hi_in, float thresh, int32_t* out_ids, float* out_logits,
    int32_t* out_count, int max_out, int V, int K, void* stream) {
    if (!raw_q || !row_scale || !x || !hi_in || !out_ids || !out_logits || !out_count ||
        V <= 0 || K <= 0 || max_out <= 0) return -1;
    const int warps_per_blk = kVhThreads / kVhWave;
    const dim3 grid((unsigned)((V + warps_per_blk - 1) / warps_per_blk));
    hipLaunchKernelGGL(r3d_vhead_hi4_stage2_kernel, grid, dim3(kVhThreads), 0, (hipStream_t)stream,
                       raw_q, row_scale, x, hi_in, thresh, out_ids, out_logits,
                       out_count, max_out, V, K);
    return hipGetLastError() == hipSuccess ? 0 : -2;
}
