/* kv_k8v4_fp.h -- Asymmetric micro-scaled K8V4 KV cache codec:
 *   - Keys:   FP8 E4M3FN with group-128 UE8M0 power-of-two scales (preserves RoPE/QK logit accuracy)
 *   - Values: NVFP4 E2M1 with group-16 UE4M3 scales (4.5 bits/elem -> +33% context vs FP8/I8)
 * Plus high-mantissa 16-bit profile metadata (K=BF16, V=FP16)
 * (ported from Neroued/ninfer include/ninfer/kv_cache_format.h & k8v4/launch.cu, Apache-2.0).
 */
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>

namespace rad::kv_k8v4_fp {

static constexpr int kKeyGroup = 128;
static constexpr int kValGroup = 16;

/* Exact NVFP4 E2M1 8 non-negative magnitudes (sign bit in bit 3). */
static constexpr float kE2M1Mag[8] = { 0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f };

/* Portable exact FP8 E4M3FN encode/decode (bias=7, max finite = 448.0, no Inf). */
inline float e4m3fn_to_f32(uint8_t u) {
    const uint32_t s = (uint32_t)(u & 0x80u) << 24;
    const uint32_t e = (u >> 3) & 0x0Fu;
    const uint32_t m = u & 0x07u;
    if (e == 0x0Fu && m == 0x07u) return 0.0f;  /* NaN -> 0 */
    float val;
    if (e == 0) {
        val = std::ldexp((float)m, -9);
    } else {
        val = std::ldexp(1.0f + (float)m * 0.125f, (int)e - 7);
    }
    return s ? -val : val;
}

inline uint8_t f32_to_e4m3fn(float x) {
    const uint8_t sign = x < 0.0f ? 0x80u : 0x00u;
    float ax = std::fabs(x);
    if (!(ax > 0.0f)) return sign;
    if (ax >= 448.0f) return (uint8_t)(sign | 0x7Eu);
    int exp_unb = 0;
    const float frac = std::frexp(ax, &exp_unb); /* ax = frac * 2^exp_unb, frac in [0.5, 1) */
    const int e_real = exp_unb - 1;
    if (e_real < -6) {
        /* Subnormal: step = 2^-9 */
        int m = (int)std::nearbyint(std::ldexp(ax, 9));
        if (m >= 8) return (uint8_t)(sign | 0x08u);
        return (uint8_t)(sign | (uint8_t)std::clamp(m, 0, 7));
    }
    int e = e_real + 7;
    int m = (int)std::nearbyint((frac * 2.0f - 1.0f) * 8.0f);
    if (m >= 8) { m = 0; ++e; }
    if (e >= 15 && m >= 7) { e = 15; m = 6; } /* clamp to 448.0 */
    return (uint8_t)(sign | ((uint8_t)e << 3) | (uint8_t)m);
}

/* UE8M0 power-of-two ceiling scale: returns exponent byte `e8` such that 2^(e8 - 127) >= v. */
inline uint8_t f32_to_ue8m0_ceil(float v) {
    if (!(v > 0.0f)) return 0u;
    int e = 0;
    const float frac = std::frexp(v, &e);
    int exp2 = (frac > 0.5f) ? e : (e - 1);
    return (uint8_t)std::clamp(exp2 + 127, 0, 254);
}

inline float ue8m0_to_f32(uint8_t e8) {
    if (e8 == 0) return 0.0f;
    return std::ldexp(1.0f, (int)e8 - 127);
}

/* Encode/decode 1 E2M1 nibble [0..15]. */
inline uint8_t f32_to_e2m1(float x) {
    const uint8_t sign = x < 0.0f ? 8u : 0u;
    const float ax = std::fabs(x);
    uint8_t best = 0;
    float best_d = std::fabs(ax - kE2M1Mag[0]);
    for (uint8_t i = 1; i < 8; ++i) {
        const float d = std::fabs(ax - kE2M1Mag[i]);
        if (d < best_d) { best_d = d; best = i; }
    }
    return (uint8_t)(sign | best);
}

inline float e2m1_to_f32(uint8_t nib) {
    const float m = kE2M1Mag[nib & 7u];
    return (nib & 8u) ? -m : m;
}

/* Byte footprint per token-head for micro-scaled K8V4 vs symmetric FP8. */
inline int row_bytes(int head_dim) {
    const int k_bytes = head_dim + (head_dim + kKeyGroup - 1) / kKeyGroup;
    const int v_bytes = (head_dim / 2) + (head_dim + kValGroup - 1) / kValGroup;
    return k_bytes + v_bytes;
}

/* Pack one K vector [head_dim] -> FP8 E4M3FN codes + UE8M0 group-128 scales. */
inline void pack_key_fp8_g128(const float* k_in, int head_dim, uint8_t* k_codes, uint8_t* k_ue8m0) {
    const int ng = head_dim / kKeyGroup;
    for (int g = 0; g < ng; ++g) {
        const float* p = k_in + g * kKeyGroup;
        float amax = 0.0f;
        for (int i = 0; i < kKeyGroup; ++i) amax = std::fmax(amax, std::fabs(p[i]));
        const uint8_t e8 = f32_to_ue8m0_ceil(amax / 448.0f);
        k_ue8m0[g] = e8;
        const float sc = ue8m0_to_f32(e8);
        const float inv = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
        for (int i = 0; i < kKeyGroup; ++i) k_codes[g * kKeyGroup + i] = f32_to_e4m3fn(p[i] * inv);
    }
}

inline void unpack_key_fp8_g128(const uint8_t* k_codes, const uint8_t* k_ue8m0, int head_dim,
                                float* k_out) {
    const int ng = head_dim / kKeyGroup;
    for (int g = 0; g < ng; ++g) {
        const float sc = ue8m0_to_f32(k_ue8m0[g]);
        for (int i = 0; i < kKeyGroup; ++i)
            k_out[g * kKeyGroup + i] = e4m3fn_to_f32(k_codes[g * kKeyGroup + i]) * sc;
    }
}

/* Pack one V vector [head_dim] -> NVFP4 E2M1 nibble pairs + UE4M3 (non-negative E4M3FN) group-16 scales. */
inline void pack_val_fp4_g16(const float* v_in, int head_dim, uint8_t* v_nib, uint8_t* v_ue4m3) {
    const int ng = head_dim / kValGroup;
    for (int g = 0; g < ng; ++g) {
        const float* p = v_in + g * kValGroup;
        float amax = 0.0f;
        for (int i = 0; i < kValGroup; ++i) amax = std::fmax(amax, std::fabs(p[i]));
        const uint8_t s8 = f32_to_e4m3fn(amax / 6.0f) & 0x7Fu;
        v_ue4m3[g] = s8;
        const float sc = e4m3fn_to_f32(s8);
        const float inv = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
        for (int i = 0; i < kValGroup; i += 2) {
            const uint8_t lo = f32_to_e2m1(p[i] * inv);
            const uint8_t hi = f32_to_e2m1(p[i + 1] * inv);
            v_nib[(g * kValGroup + i) / 2] = (uint8_t)(lo | (hi << 4));
        }
    }
}

inline void unpack_val_fp4_g16(const uint8_t* v_nib, const uint8_t* v_ue4m3, int head_dim,
                               float* v_out) {
    const int ng = head_dim / kValGroup;
    for (int g = 0; g < ng; ++g) {
        const float sc = e4m3fn_to_f32(v_ue4m3[g] & 0x7Fu);
        for (int i = 0; i < kValGroup; i += 2) {
            const uint8_t byte = v_nib[(g * kValGroup + i) / 2];
            v_out[g * kValGroup + i + 0] = e2m1_to_f32(byte & 0x0Fu) * sc;
            v_out[g * kValGroup + i + 1] = e2m1_to_f32(byte >> 4) * sc;
        }
    }
}

}  // namespace rad::kv_k8v4_fp
