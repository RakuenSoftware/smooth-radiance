/* r3d_mla_wmma_ozaki.h -- Ozaki kF16x2 3-pass FP16 WMMA primitives for RDNA3 (gfx11) and
 * RDNA4 (gfx12) MLA latent attention (ported from Strata mla_latent_attn_wmma.inc).
 *
 * Representation (kF16x2):
 *   Every FP32 MLA latent value x is decomposed into two FP16 numbers:
 *     hi = fp16(x)
 *     lo = fp16((x - fp32(hi)) * 2048.0f)
 *   stored in two planes per row [hi[576] | lo[576]] (2304 B/row == FP32 footprint).
 *   Dot products use 3 FP16 matrix passes:
 *     a . b  ~=  (a_hi . b_hi) + (a_hi . b_lo + a_lo . b_hi) * (1.0f / 2048.0f)
 *   dropping only the ~2^-22 relative lo*lo term for FP32-class accuracy on RDNA3/4 FP16 WMMA.
 */
#pragma once

#include <cmath>
#include <cstdint>
#include <cstring>
#if defined(__CUDACC__)
#  include <cuda_fp16.h>
#endif

namespace rad::mla_ozaki {

static constexpr int   kLatentDim  = 512;
static constexpr int   kRopeDim    = 64;
static constexpr int   kTotalDim   = kLatentDim + kRopeDim; /* 576 */
static constexpr int   kSmemStride = kTotalDim + 8;         /* 584 halves: avoids LDS bank conflicts */
static constexpr float kLoScale    = 2048.0f;
static constexpr float kInvLoScale = 1.0f / 2048.0f;

/* Portable exact IEEE-754 f32 <-> f16 (round-to-nearest-even) for host & device tests. */
#if defined(__HIPCC__) || defined(__CUDACC__)
#  define RAD_OZ_HD __host__ __device__ __forceinline__
#else
#  define RAD_OZ_HD static inline
#endif

RAD_OZ_HD uint16_t f32_to_f16(float x) {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__AMDGCN__)
    const _Float16 h = static_cast<_Float16>(x);
    return __builtin_bit_cast(uint16_t, h);
#elif defined(__CUDA_ARCH__)
    return __half_as_ushort(__float2half(x));
#else
    uint32_t u;
    std::memcpy(&u, &x, 4);
    const uint32_t sign = (u >> 16) & 0x8000u;
    int32_t exp = (int32_t)((u >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = u & 0x007FFFFFu;
    if (exp <= 0) {
        if (exp < -10) return (uint16_t)sign;
        mant |= 0x00800000u;
        const uint32_t shift = (uint32_t)(14 - exp);
        const uint32_t round_bit = 1u << (shift - 1);
        const uint32_t lsb = (mant >> shift) & 1u;
        const uint32_t rem = mant & ((1u << shift) - 1u);
        uint32_t res = mant >> shift;
        if (rem > round_bit || (rem == round_bit && lsb)) ++res;
        return (uint16_t)(sign | res);
    }
    if (exp >= 31) {
        if ((u & 0x7FFFFFFFu) > 0x7F800000u) return (uint16_t)(sign | 0x7E00u);
        return (uint16_t)(sign | 0x7C00u);
    }
    const uint32_t lsb = (mant >> 13) & 1u;
    const uint32_t rem = mant & 0x1FFFu;
    uint32_t res = ((uint32_t)exp << 10) | (mant >> 13);
    if (rem > 0x1000u || (rem == 0x1000u && lsb)) ++res;
    return (uint16_t)(sign | res);
#endif
}

RAD_OZ_HD float f16_to_f32(uint16_t h) {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__AMDGCN__)
    return static_cast<float>(__builtin_bit_cast(_Float16, h));
#elif defined(__CUDA_ARCH__)
    return __half2float(__ushort_as_half(h));
#else
    const uint32_t s = (uint32_t)(h & 0x8000u) << 16;
    uint32_t e = (h >> 10) & 0x1Fu, m = h & 0x3FFu, bits;
    if (e == 0x1Fu) bits = s | 0x7F800000u | (m << 13);
    else if (e != 0u) bits = s | ((e + 112u) << 23) | (m << 13);
    else if (m == 0u) bits = s;
    else { e = 113u; while (!(m & 0x400u)) { m <<= 1; --e; } bits = s | (e << 23) | ((m & 0x3FFu) << 13); }
    float f;
    std::memcpy(&f, &bits, 4);
    return f;
#endif
}

RAD_OZ_HD void split_f16x2(float x, uint16_t& hi, uint16_t& lo) {
    hi = f32_to_f16(x);
    const float rem = (x - f16_to_f32(hi)) * kLoScale;
    lo = f32_to_f16(rem);
}

RAD_OZ_HD float reconstruct_f16x2(uint16_t hi, uint16_t lo) {
    return f16_to_f32(hi) + f16_to_f32(lo) * kInvLoScale;
}

/* Pack an FP32 row [dim] into [hi[dim] | lo[dim]] two-plane kF16x2 layout. */
RAD_OZ_HD void pack_row_f16x2(const float* src, uint16_t* dst_hi, uint16_t* dst_lo, int dim) {
    for (int i = 0; i < dim; ++i) split_f16x2(src[i], dst_hi[i], dst_lo[i]);
}

/* Reference 3-pass Ozaki dot product matching RDNA3/4 WMMA 3-pass accumulation:
 *   acc_hh = sum(a_hi * b_hi)
 *   acc_hl = sum(a_hi * b_lo + a_lo * b_hi)
 *   out    = acc_hh + acc_hl * (1/2048) */
RAD_OZ_HD float dot_3pass_ref(const uint16_t* a_hi, const uint16_t* a_lo,
                              const uint16_t* b_hi, const uint16_t* b_lo, int dim) {
    float hh = 0.0f, hl = 0.0f;
    for (int i = 0; i < dim; ++i) {
        const float ah = f16_to_f32(a_hi[i]);
        const float al = f16_to_f32(a_lo[i]);
        const float bh = f16_to_f32(b_hi[i]);
        const float bl = f16_to_f32(b_lo[i]);
        hh += ah * bh;
        hl += ah * bl + al * bh;
    }
    return hh + hl * kInvLoScale;
}

/* Device-side RDNA3/4 FP16 16x16x16 3-pass WMMA helper (compiles on gfx11* and gfx12*). */
#if defined(__HIP_DEVICE_COMPILE__) && defined(__AMDGCN__) && (defined(__GFX11__) || defined(__GFX12__))
__device__ __forceinline__ _Float16 u16_to_f16(uint16_t h) {
    return __builtin_bit_cast(_Float16, h);
}
#if defined(__GFX12__)
typedef _Float16 OzakiFrag __attribute__((ext_vector_type(8)));
#else
typedef _Float16 OzakiFrag __attribute__((ext_vector_type(16)));
#endif
typedef float OzakiAcc __attribute__((ext_vector_type(8)));

__device__ __forceinline__ OzakiAcc wmma_f16_step(const OzakiFrag& a, const OzakiFrag& b,
                                                  const OzakiAcc& c) {
#if defined(__GFX12__)
    return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a, b, c);
#else
    return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, c);
#endif
}

__device__ __forceinline__ void wmma_ozaki_3pass(const OzakiFrag& a_hi, const OzakiFrag& a_lo,
                                                 const OzakiFrag& b_hi, const OzakiFrag& b_lo,
                                                 OzakiAcc& acc_hh, OzakiAcc& acc_hl) {
    acc_hh = wmma_f16_step(a_hi, b_hi, acc_hh);
    acc_hl = wmma_f16_step(a_hi, b_lo, acc_hl);
    acc_hl = wmma_f16_step(a_lo, b_hi, acc_hl);
}

__device__ __forceinline__ OzakiAcc wmma_ozaki_combine(const OzakiAcc& acc_hh,
                                                       const OzakiAcc& acc_hl) {
    OzakiAcc out;
#pragma unroll
    for (int i = 0; i < 8; ++i) out[i] = acc_hh[i] + acc_hl[i] * kInvLoScale;
    return out;
}
#endif

}  // namespace rad::mla_ozaki
