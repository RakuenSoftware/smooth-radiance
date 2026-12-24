/* cdna_common.h -- device primitives for AMD CDNA1 (gfx908, Instinct MI100, Wave64).
 *
 * All kernels in libcdna execute at wavefront size 64.
 *   - Within-row lane exchanges (mask < 16) use DPP row_xmask (0x160 | mask).
 *   - Cross-row lane exchanges (mask 16 or 32) use ds_bpermute.
 *   - Matrix core operations use CDNA1's native 16x16x16 f16/i8 and 16x16x8 bf16 MFMA instructions.
 *   - Dot helpers use v_dot2_f32_f16 and v_dot4_i32_i8.
 */
#ifndef CDNA_COMMON_H
#define CDNA_COMMON_H

#include <hip/hip_runtime.h>
#include <stdint.h>
#include "cdna_codecs.h"

#if defined(__HIP_DEVICE_COMPILE__)
#  if defined(__AMDGCN_WAVEFRONT_SIZE) && __AMDGCN_WAVEFRONT_SIZE != 64
#    error "libcdna must be compiled in wave64 mode (CDNA / gfx908)"
#  endif
#endif

#if defined(__HIP_DEVICE_COMPILE__)
#  define CDNA_WAVES(n) __attribute__((amdgpu_waves_per_eu(n, n)))
#else
#  define CDNA_WAVES(n)
#endif

namespace {

enum : int { kWave = 64 };

using v2half  = _Float16 [[clang::ext_vector_type(2)]];
using v4half  = _Float16 [[clang::ext_vector_type(4)]];
using v2short = short    [[clang::ext_vector_type(2)]];
using v4short = short    [[clang::ext_vector_type(4)]];
using v4float = float    [[clang::ext_vector_type(4)]];
using v4int   = int      [[clang::ext_vector_type(4)]];

/* ---- CDNA1 MFMA 16x16wrappers --------------------------------------------------------------
 *
 * Hardware layout on Wave64 (r = lane & 15, g = lane >> 4 in 0..3):
 *   A fragment: row m = r, columns k = 4*g + e (e = 0..3)   [for 16x16x8bf16: k = 2*g + e, e = 0..1]
 *   B fragment: col n = r, columns k = 4*g + e (e = 0..3)   [for 16x16x8bf16: k = 2*g + e, e = 0..1]
 *   C/D accum : col n = r, rows    m = 4*g + e (e = 0..3)
 */
__device__ __forceinline__ v4float mfma_f16(v4half a, v4half b, v4float c)
{
#if defined(__HIP_DEVICE_COMPILE__)
    return __builtin_amdgcn_mfma_f32_16x16x16f16(a, b, c, 0, 0, 0);
#else
    (void)a; (void)b; return c;
#endif
}

__device__ __forceinline__ v4float mfma_bf16(v2short a, v2short b, v4float c)
{
#if defined(__HIP_DEVICE_COMPILE__)
#  if defined(__gfx942__)
    /* CDNA3 (gfx942) replaces 16x16x8bf16 with 16x16x16bf16_1k; zeroing lanes 2..3 is exact. */
    const v4short a4 = { a[0], a[1], (short)0, (short)0 };
    const v4short b4 = { b[0], b[1], (short)0, (short)0 };
    return __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(a4, b4, c, 0, 0, 0);
#  else
    return __builtin_amdgcn_mfma_f32_16x16x8bf16(a, b, c, 0, 0, 0);
#  endif
#else
    (void)a; (void)b; return c;
#endif
}

__device__ __forceinline__ v4int mfma_i8(int a, int b, v4int c)
{
#if defined(__HIP_DEVICE_COMPILE__)
#  if defined(__gfx942__)
    /* CDNA3 (gfx942) replaces 16x16x16i8 with 16x16x32_i8; zeroing high 4 bytes is exact. */
    return __builtin_amdgcn_mfma_i32_16x16x32_i8((long)(uint32_t)a, (long)(uint32_t)b, c, 0, 0, 0);
#  else
    return __builtin_amdgcn_mfma_i32_16x16x16i8(a, b, c, 0, 0, 0);
#  endif
#else
    (void)a; (void)b; return c;
#endif
}

/* ---- pack / widen helpers for dot2_f16x2 and sdot4 ------------------------------------------ */

__device__ __forceinline__ uint32_t f16x2_pack(float a, float b)
{
#if defined(__HIP_DEVICE_COMPILE__)
    uint32_t r;
    asm("v_cvt_pkrtz_f16_f32 %0, %1, %2" : "=v"(r) : "v"(a), "v"(b));
    return r;
#else
    return (uint32_t)f32_to_f16(a) | ((uint32_t)f32_to_f16(b) << 16);
#endif
}

__device__ __forceinline__ uint32_t bf16x2_to_f16x2(uint32_t pair)
{
    const float a = bf16_to_f32((uint16_t)(pair & 0xffffU));
    const float b = bf16_to_f32((uint16_t)(pair >> 16));
    return f16x2_pack(a, b);
}

/* The f16 pass of a bf16 GEMM (cdna_vocab_bf16's gemm_mfma_kernel, gemm_nt_bias_t128_kernel): the
 * f16 MFMA runs at twice the bf16 rate on CDNA1, and bf16 -> f16 is exact for |x| in [2^-17, 65504]
 * (f16 keeps 11 significant bits, 8 of them down into the subnormals at 2^-17); below that it
 * truncates by at most 2^-24. Per row of a and of b the kernel tracks the largest exponent it read
 * (two packed bf16 exponent fields a word, the halves' u16 max), and a block whose rows leave
 * [2^-10, 2^16) -- an overflow, a row so small that 2^-24 is not negligible beside it, or inf/nan --
 * is recomputed with the bf16 MFMA. */
using u16x2 = unsigned short __attribute__((ext_vector_type(2)));
__device__ __forceinline__ uint32_t emax_pk(uint32_t m, uint32_t e)
{
    return __builtin_bit_cast(uint32_t, __builtin_elementwise_max(__builtin_bit_cast(u16x2, m),
                                                                  __builtin_bit_cast(u16x2, e)));
}
__device__ __forceinline__ uint32_t emax8(uint32_t m, uint4 v)
{
    constexpr uint32_t kE = 0x7f807f80u;               /* both halves' exponent fields */
    return emax_pk(emax_pk(emax_pk(emax_pk(m, v.x & kE), v.y & kE), v.z & kE), v.w & kE);
}
__device__ __forceinline__ bool erange_bad(uint32_t m)
{
    const uint32_t hi = m >> 16, lo = m & 0xffffu;
    const uint32_t e = (hi > lo ? hi : lo) >> 7;       /* biased exponent of the row's max |x| */
    return e >= 127u + 16u || (e != 0u && e < 127u - 10u);
}

/* f32_to_bf16's bits (round to nearest even, NaN quieted with sign and payload kept) without its
 * NaN branch: in epilogues unrolled over a lane's 64 accumulators the branch became exec-mask
 * control flow (and, with other per-element branches, thrashed the instruction cache). */
__device__ __forceinline__ uint16_t f32_to_bf16_nb(float f)
{
    const uint32_t u = __builtin_bit_cast(uint32_t, f);
    const uint32_t rn = (u + 0x7fffu + ((u >> 16) & 1u)) >> 16;
    const uint32_t qn = (u >> 16) | 0x0040u;
    return (uint16_t)((u & 0x7fffffffu) > 0x7f800000u ? qn : rn);
}

__device__ __forceinline__ uint4 bf16x8_to_f16x8(uint4 w)
{
    return make_uint4(bf16x2_to_f16x2(w.x), bf16x2_to_f16x2(w.y), bf16x2_to_f16x2(w.z),
                      bf16x2_to_f16x2(w.w));
}

__device__ __forceinline__ uint32_t i8x2_to_f16x2(uint32_t pair)
{
#if defined(__HIP_DEVICE_COMPILE__)
    const int32_t s = (int32_t)pair;
    const float a = (float)((s << 24) >> 24);
    const float b = (float)((s << 16) >> 24);
    return f16x2_pack(a, b);
#else
    const int8_t a = (int8_t)(pair & 0xffU);
    const int8_t b = (int8_t)((pair >> 8) & 0xffU);
    return f16x2_pack((float)a, (float)b);
#endif
}

__device__ __forceinline__ uint32_t u4x2_sub_z_to_f16x2(uint32_t byte, int z)
{
    const int c0 = (int)(byte & 0x0fU) - z;
    const int c1 = (int)((byte >> 4) & 0x0fU) - z;
    return f16x2_pack((float)c0, (float)c1);
}

__device__ __forceinline__ float dot2_f16x2(uint32_t a, uint32_t b, float c)
{
#if defined(__HIP_DEVICE_COMPILE__)
    v2half va, vb;
    __builtin_memcpy(&va, &a, 4);
    __builtin_memcpy(&vb, &b, 4);
    return __builtin_amdgcn_fdot2(va, vb, c, false);
#else
    const float a0 = f16_to_f32((uint16_t)(a & 0xffffU));
    const float a1 = f16_to_f32((uint16_t)(a >> 16));
    const float b0 = f16_to_f32((uint16_t)(b & 0xffffU));
    const float b1 = f16_to_f32((uint16_t)(b >> 16));
    return c + a0 * b0 + a1 * b1;
#endif
}

__device__ __forceinline__ int32_t sdot4_i8(uint32_t a, uint32_t b, int32_t c)
{
#if defined(__HIP_DEVICE_COMPILE__)
    return __builtin_amdgcn_sdot4((int)a, (int)b, c, false);
#else
    int32_t s = c;
    for (int i = 0; i < 4; ++i) {
        const int8_t ai = (int8_t)((a >> (i * 8)) & 0xffU);
        const int8_t bi = (int8_t)((b >> (i * 8)) & 0xffU);
        s += (int32_t)ai * (int32_t)bi;
    }
    return s;
#endif
}

/* ---- Wave64 lane exchanges (DPP quad_perm / row_ror inside 16-lane rows, ds_bpermute across rows) ----
 *
 * Note: GFX9 (CDNA1 / gfx908) supports quad_perm (0x00..0xff) and row_ror (0x121..0x12f),
 * whereas row_xmask (0x160..0x16f) was introduced in GFX10.
 *   - N == 1: quad_perm:[1,0,3,2] = 0xb1 (swap adjacent lanes)
 *   - N == 2: quad_perm:[2,3,0,1] = 0x4e (swap pairs inside a quad)
 *   - N == 8: row_ror:8           = 0x128 (rotate 16-lane row by 8 == XOR 8)
 *   - N == 4, 16, 32: ds_bpermute (or ds_swizzle_b32 for N == 4: xor mask 4 = 0x101f)
 */

template <int N>
__device__ __forceinline__ uint32_t cdna_xor_lane_u32(uint32_t v)
{
    static_assert(N == 1 || N == 2 || N == 4 || N == 8 || N == 16 || N == 32, "bad xor mask");
#if defined(__HIP_DEVICE_COMPILE__)
    if constexpr (N == 1)
        return (uint32_t)__builtin_amdgcn_update_dpp(0, (int)v, 0xb1, 0xf, 0xf, true);
    else if constexpr (N == 2)
        return (uint32_t)__builtin_amdgcn_update_dpp(0, (int)v, 0x4e, 0xf, 0xf, true);
    else if constexpr (N == 8)
        return (uint32_t)__builtin_amdgcn_update_dpp(0, (int)v, 0x128, 0xf, 0xf, true);
    else if constexpr (N == 4)
        return (uint32_t)__builtin_amdgcn_ds_swizzle((int)v, 0x101f);
    else if constexpr (N == 16)
        return (uint32_t)__builtin_amdgcn_ds_swizzle((int)v, 0x401f);
    else
        return (uint32_t)__builtin_amdgcn_ds_bpermute(
            (int)(((threadIdx.x & 63u) ^ 32u) << 2), (int)v);
#else
    return v;
#endif
}

template <int N>
__device__ __forceinline__ float cdna_xor_lane(float v)
{
    return __uint_as_float(cdna_xor_lane_u32<N>(__float_as_uint(v)));
}

template <int N>
__device__ __forceinline__ int32_t cdna_xor_lane_i32(int32_t v)
{
    return (int32_t)cdna_xor_lane_u32<N>((uint32_t)v);
}

__device__ __forceinline__ float wave_sum(float v)
{
#if defined(__HIP_DEVICE_COMPILE__)
    v += cdna_xor_lane<32>(v);
    v += cdna_xor_lane<16>(v);
    v += cdna_xor_lane<8>(v);
    v += cdna_xor_lane<4>(v);
    v += cdna_xor_lane<2>(v);
    v += cdna_xor_lane<1>(v);
#endif
    return v;
}

__device__ __forceinline__ float wave_max(float v)
{
#if defined(__HIP_DEVICE_COMPILE__)
    v = fmaxf(v, cdna_xor_lane<32>(v));
    v = fmaxf(v, cdna_xor_lane<16>(v));
    v = fmaxf(v, cdna_xor_lane<8>(v));
    v = fmaxf(v, cdna_xor_lane<4>(v));
    v = fmaxf(v, cdna_xor_lane<2>(v));
    v = fmaxf(v, cdna_xor_lane<1>(v));
#endif
    return v;
}

template <int W>
__device__ __forceinline__ float cdna_xor_sum(float v)
{
    static_assert(W >= 1 && W <= 64 && (W & (W - 1)) == 0, "W must be a power of two in 1..64");
    if constexpr (W >= 64) v += cdna_xor_lane<32>(v);
    if constexpr (W >= 32) v += cdna_xor_lane<16>(v);
    if constexpr (W >= 16) v += cdna_xor_lane<8>(v);
    if constexpr (W >= 8)  v += cdna_xor_lane<4>(v);
    if constexpr (W >= 4)  v += cdna_xor_lane<2>(v);
    if constexpr (W >= 2)  v += cdna_xor_lane<1>(v);
    return v;
}

template <int W>
__device__ __forceinline__ float cdna_xor_max(float v)
{
    static_assert(W >= 1 && W <= 64 && (W & (W - 1)) == 0, "W must be a power of two in 1..64");
    if constexpr (W >= 64) v = fmaxf(v, cdna_xor_lane<32>(v));
    if constexpr (W >= 32) v = fmaxf(v, cdna_xor_lane<16>(v));
    if constexpr (W >= 16) v = fmaxf(v, cdna_xor_lane<8>(v));
    if constexpr (W >= 8)  v = fmaxf(v, cdna_xor_lane<4>(v));
    if constexpr (W >= 4)  v = fmaxf(v, cdna_xor_lane<2>(v));
    if constexpr (W >= 2)  v = fmaxf(v, cdna_xor_lane<1>(v));
    return v;
}

/* ---- block reductions over NTHREADS (a multiple of 64, up to 1024) -------------------------- */

template <int NTHREADS>
__device__ __forceinline__ float block_sum(float v, float* smem)
{
    static_assert(NTHREADS % kWave == 0 && NTHREADS <= 1024, "bad block size");
    constexpr int kWaves = NTHREADS / kWave;
    v = wave_sum(v);
    if constexpr (kWaves == 1) return v;
    const int lane = threadIdx.x & (kWave - 1);
    const int wid  = threadIdx.x / kWave;
    if (lane == 0) smem[wid] = v;
    __syncthreads();
    float s = (threadIdx.x < kWaves) ? smem[threadIdx.x] : 0.0f;
    if (wid == 0) {
        s = cdna_xor_sum<kWaves>(s);
        if (lane == 0) smem[0] = s;
    }
    __syncthreads();
    const float r = smem[0];
    /* A back-to-back call reuses smem: no wave may overwrite smem[0] until every wave has read it. */
    __syncthreads();
    return r;
}

template <int NTHREADS>
__device__ __forceinline__ float block_max(float v, float* smem)
{
    static_assert(NTHREADS % kWave == 0 && NTHREADS <= 1024, "bad block size");
    constexpr int kWaves = NTHREADS / kWave;
    v = wave_max(v);
    if constexpr (kWaves == 1) return v;
    const int lane = threadIdx.x & (kWave - 1);
    const int wid  = threadIdx.x / kWave;
    if (lane == 0) smem[wid] = v;
    __syncthreads();
    float s = (threadIdx.x < kWaves) ? smem[threadIdx.x] : -INFINITY;
    if (wid == 0) {
        s = cdna_xor_max<kWaves>(s);
        if (lane == 0) smem[0] = s;
    }
    __syncthreads();
    const float r = smem[0];
    /* A back-to-back call reuses smem: no wave may overwrite smem[0] until every wave has read it. */
    __syncthreads();
    return r;
}

}  // namespace

#endif /* CDNA_COMMON_H */
