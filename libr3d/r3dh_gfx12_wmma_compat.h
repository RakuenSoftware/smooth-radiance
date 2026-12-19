/* r3dh_gfx12_wmma_compat.h -- RDNA3 (gfx11) drop-in compatibility layer for gfx12 wave32
 * 16x16x16 BF16/FP8 WMMA fragments and accumulators.
 *
 * gfx12 fragment layout (probed on hardware in libr4d/r4d_gdn_wmma.h & r4d_fp8_wmma.h):
 *   A/B (8 elems/lane) : idx = lane%16, k = 8*(e>>2) + 4*(lane>>4) + (e&3)
 *   C/D (8 f32/lane)   : n   = lane%16, m = 8*(lane>>4) + e
 *
 * gfx11 fragment layout (libr3d / libhalo):
 *   A/B (16 elems/lane): idx = lane%16, k = e (replicated across both wave halves)
 *   C/D (8 f32/lane)   : n   = lane%16, m = 2*e + (lane>>4)
 *
 * Reordering A/B via 4 permlanex16 ops and C/D via 4 permlanex16 ops each direction lets
 * libr4d's NemoChonk/Mistral-5 kernels run bit-identically on gfx11 hardware BF16 WMMA.
 */
#pragma once
#include <hip/hip_runtime.h>
#include <cstdint>

__device__ __forceinline__ uint32_t r3dh_g12_swap16_u32(uint32_t v) {
    return (uint32_t)__builtin_amdgcn_permlanex16((int)v, (int)v, 0x76543210u, 0xFEDCBA98u, false, false);
}
__device__ __forceinline__ float r3dh_g12_swap16_f32(float v) {
    return __uint_as_float(r3dh_g12_swap16_u32(__float_as_uint(v)));
}

template <typename V8S, typename V8F>
__device__ __forceinline__ V8F r3dh_wmma_bf16_g12_compat(V8S a8, V8S b8, V8F c12) {
    typedef short    v16s_g11  __attribute__((ext_vector_type(16)));
    typedef float    v8f_g11   __attribute__((ext_vector_type(8)));
    typedef uint32_t u32x4_g11 __attribute__((ext_vector_type(4)));
    typedef uint32_t u32x8_g11 __attribute__((ext_vector_type(8)));
    const bool hi = ((threadIdx.x & 31u) >= 16u);

    /* Unpack gfx12 two-runs-of-four {0..3, 8..11} / {4..7, 12..15} into contiguous {0..15}. */
    const u32x4_g11 au = __builtin_bit_cast(u32x4_g11, a8);
    const u32x4_g11 ao = { r3dh_g12_swap16_u32(au[0]), r3dh_g12_swap16_u32(au[1]),
                           r3dh_g12_swap16_u32(au[2]), r3dh_g12_swap16_u32(au[3]) };
    const u32x8_g11 a16u = hi
        ? (u32x8_g11){ ao[0], ao[1], au[0], au[1], ao[2], ao[3], au[2], au[3] }
        : (u32x8_g11){ au[0], au[1], ao[0], ao[1], au[2], au[3], ao[2], ao[3] };

    const u32x4_g11 bu = __builtin_bit_cast(u32x4_g11, b8);
    const u32x4_g11 bo = { r3dh_g12_swap16_u32(bu[0]), r3dh_g12_swap16_u32(bu[1]),
                           r3dh_g12_swap16_u32(bu[2]), r3dh_g12_swap16_u32(bu[3]) };
    const u32x8_g11 b16u = hi
        ? (u32x8_g11){ bo[0], bo[1], bu[0], bu[1], bo[2], bo[3], bu[2], bu[3] }
        : (u32x8_g11){ bu[0], bu[1], bo[0], bo[1], bu[2], bu[3], bo[2], bo[3] };

    /* gfx12 c12 -> gfx11 c11 */
    const float cs0 = r3dh_g12_swap16_f32(hi ? c12[0] : c12[1]);
    const float cs1 = r3dh_g12_swap16_f32(hi ? c12[2] : c12[3]);
    const float cs2 = r3dh_g12_swap16_f32(hi ? c12[4] : c12[5]);
    const float cs3 = r3dh_g12_swap16_f32(hi ? c12[6] : c12[7]);
    const v8f_g11 c11 = hi
        ? (v8f_g11){ cs0, cs1, cs2, cs3, c12[1], c12[3], c12[5], c12[7] }
        : (v8f_g11){ c12[0], c12[2], c12[4], c12[6], cs0, cs1, cs2, cs3 };

    const v8f_g11 d11 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(
        __builtin_bit_cast(v16s_g11, a16u),
        __builtin_bit_cast(v16s_g11, b16u),
        c11);

    /* gfx11 d11 -> gfx12 d12 */
    const float ds0 = r3dh_g12_swap16_f32(hi ? d11[0] : d11[4]);
    const float ds1 = r3dh_g12_swap16_f32(hi ? d11[1] : d11[5]);
    const float ds2 = r3dh_g12_swap16_f32(hi ? d11[2] : d11[6]);
    const float ds3 = r3dh_g12_swap16_f32(hi ? d11[3] : d11[7]);
    const v8f_g11 d12 = hi
        ? (v8f_g11){ ds0, d11[4], ds1, d11[5], ds2, d11[6], ds3, d11[7] }
        : (v8f_g11){ d11[0], ds0, d11[1], ds1, d11[2], ds2, d11[3], ds3 };
    return __builtin_bit_cast(V8F, d12);
}

/* Software E4M3 -> f32 (exact on all finite E4M3 codes, including subnormals). */
__device__ __forceinline__ float r3dh_g12_e4m3_to_f32(uint8_t c) {
    const uint32_t sign = (uint32_t)(c & 0x80u) << 24;
    const uint32_t exp  = (c >> 3) & 0x0Fu;
    const uint32_t mant = c & 0x07u;
    if (exp == 0u) {
        if (mant == 0u) return __uint_as_float(sign);
        const float v = (float)mant * (1.0f / 512.0f);
        return sign ? -v : v;
    }
    if (exp == 15u && mant == 7u) return __uint_as_float(sign | 0x7FC00000u);
    return __uint_as_float(sign | ((exp + 120u) << 23) | (mant << 20));
}

__device__ __forceinline__ uint32_t r3dh_g12_e4m3x2_to_bf16x2(uint32_t pair) {
    const uint32_t a = __float_as_uint(r3dh_g12_e4m3_to_f32((uint8_t)(pair & 0xffu)));
    const uint32_t b = __float_as_uint(r3dh_g12_e4m3_to_f32((uint8_t)((pair >> 8) & 0xffu)));
    return __builtin_amdgcn_perm(b, a, 0x07060302u);
}
