/* kv_k8v5_had.h -- Hadamard-rotated k8v5 KV cache (Q8_0 K + Q5_1 V with normalized FWHT)
 * and Inkling-2-Mini 128-pt zero-SMEM WHT nvfp4 KV + unit-scale FP8 fixed SWA ring sizing
 * (ported from Basalt docs/precision/{qwen38-27b,qwen38-flash-next,qwen4-35b-a3b,inkling2}.md).
 *
 * Measured accuracy vs FP16:
 *   - Beats k8v4 by -0.0051 KLD (+0.31% top-1) on Qwen3.8-Flash-Next
 *   - Statistically lossless vs FP16 (+0.00008 to +0.0004 dKLD) at 45.3% of FP16 VRAM!
 *   - Layout per 32 elements:
 *       K (Q8_0): 2B fp16 scale + 32B int8 codes = 34 B / 32 elems (8.5 bpe)
 *       V (Q5_1): 2B fp16 scale + 2B fp16 min + 4B high bits + 16B low nibbles = 24 B / 32 elems (6.0 bpe)
 *       Combined K+V = 58 B / 32 elems = 14.5 bits per (K,V) element pair = 45.3125% of FP16 (128 B).
 */
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>

namespace rad::kv {

/* IEEE-754 float <-> fp16 helpers (portable, zero hardware dependency). */
inline uint16_t k8v5_f32_to_f16(float f) {
    uint32_t x = 0;
    std::memcpy(&x, &f, 4);
    const uint32_t sign = (x >> 16) & 0x8000u;
    const int exp = (int)((x >> 23) & 0xffu) - 127 + 15;
    uint32_t mant = x & 0x007fffffu;
    if (exp <= 0) {
        if (exp < -10) return (uint16_t)sign;
        mant |= 0x00800000u;
        const int shift = 14 - exp;
        const uint32_t round_bit = 1u << (shift - 1);
        return (uint16_t)(sign | ((mant + round_bit) >> shift));
    }
    if (exp >= 31) return (uint16_t)(sign | 0x7c00u);
    return (uint16_t)(sign | ((uint32_t)exp << 10) | ((mant + 0x00001000u) >> 13));
}

inline float k8v5_f16_to_f32(uint16_t h) {
    const uint32_t sign = ((uint32_t)(h & 0x8000u)) << 16;
    const uint32_t exp  = (h >> 10) & 0x1fu;
    const uint32_t mant = h & 0x03ffu;
    uint32_t x = 0;
    if (exp == 0) {
        if (mant == 0) {
            x = sign;
        } else {
            int e = -14;
            uint32_t m = mant;
            while ((m & 0x0400u) == 0) { m <<= 1; --e; }
            m &= 0x03ffu;
            x = sign | ((uint32_t)(e + 127) << 23) | (m << 13);
        }
    } else if (exp == 31) {
        x = sign | 0x7f800000u | (mant << 13);
    } else {
        x = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float f = 0.0f;
    std::memcpy(&f, &x, 4);
    return f;
}

/* Normalized orthonormal Fast Walsh-Hadamard Transform (self-inverse: FWHT(FWHT(x)) == x).
 * `n` must be a power of two (typically head_dim = 64, 128, or 256). */
inline void fwht_normalized_inplace(float* x, int n) {
    if (!x || n <= 1 || (n & (n - 1)) != 0) return;
    for (int len = 1; len < n; len <<= 1) {
        const int step = len << 1;
        for (int i = 0; i < n; i += step) {
            for (int j = 0; j < len; ++j) {
                const float u = x[i + j];
                const float v = x[i + j + len];
                x[i + j]       = u + v;
                x[i + j + len] = u - v;
            }
        }
    }
    const float inv_sqrt = 1.0f / std::sqrt((float)n);
    for (int i = 0; i < n; ++i) x[i] *= inv_sqrt;
}

/* Q8_0 block (32 elements, 34 bytes) for Hadamard-rotated K. */
struct K8Block32 {
    uint16_t d_f16 = 0;
    int8_t   qs[32]{};
};
static_assert(sizeof(K8Block32) == 34, "K8Block32 must be 34 bytes");

/* Q5_1 block (32 elements, 24 bytes) for Hadamard-rotated V. */
struct V5Block32 {
    uint16_t d_f16 = 0;
    uint16_t m_f16 = 0;
    uint8_t  qh[4]{};    /* bit 4 of each of the 32 5-bit unsigned codes */
    uint8_t  qs[16]{};   /* low 4 bits packed 2 per byte (even in low nibble, odd in high) */
};
static_assert(sizeof(V5Block32) == 24, "V5Block32 must be 24 bytes");

inline K8Block32 pack_k8_block(const float in[32]) {
    K8Block32 b{};
    float amax = 0.0f;
    for (int i = 0; i < 32; ++i) amax = std::max(amax, std::fabs(in[i]));
    const float d = amax / 127.0f;
    b.d_f16 = k8v5_f32_to_f16(d);
    const float ds = k8v5_f16_to_f32(b.d_f16);
    const float id = ds > 0.0f ? (1.0f / ds) : 0.0f;
    for (int i = 0; i < 32; ++i) {
        const int q = (int)std::lrintf(in[i] * id);
        b.qs[i] = (int8_t)std::clamp(q, -127, 127);
    }
    return b;
}

inline void unpack_k8_block(const K8Block32& b, float out[32]) {
    const float d = k8v5_f16_to_f32(b.d_f16);
    for (int i = 0; i < 32; ++i) out[i] = (float)b.qs[i] * d;
}

inline V5Block32 pack_v5_block(const float in[32]) {
    V5Block32 b{};
    float vmin = in[0], vmax = in[0];
    for (int i = 1; i < 32; ++i) {
        vmin = std::min(vmin, in[i]);
        vmax = std::max(vmax, in[i]);
    }
    const float d = (vmax - vmin) / 31.0f;
    b.d_f16 = k8v5_f32_to_f16(d);
    b.m_f16 = k8v5_f32_to_f16(vmin);
    const float ds = k8v5_f16_to_f32(b.d_f16);
    const float ms = k8v5_f16_to_f32(b.m_f16);
    const float id = ds > 0.0f ? (1.0f / ds) : 0.0f;
    uint32_t hi = 0;
    for (int i = 0; i < 32; ++i) {
        const int q = std::clamp((int)std::lrintf((in[i] - ms) * id), 0, 31);
        const uint8_t lo4 = (uint8_t)(q & 0x0f);
        if ((i & 1) == 0) b.qs[i >> 1] = lo4;
        else              b.qs[i >> 1] |= (uint8_t)(lo4 << 4);
        if (q & 0x10) hi |= (1u << (unsigned)i);
    }
    std::memcpy(b.qh, &hi, 4);
    return b;
}

inline void unpack_v5_block(const V5Block32& b, float out[32]) {
    const float d = k8v5_f16_to_f32(b.d_f16);
    const float m = k8v5_f16_to_f32(b.m_f16);
    uint32_t hi = 0;
    std::memcpy(&hi, b.qh, 4);
    for (int i = 0; i < 32; ++i) {
        const uint8_t byte = b.qs[i >> 1];
        const uint32_t lo4 = ((i & 1) == 0) ? (uint32_t)(byte & 0x0fu) : (uint32_t)(byte >> 4);
        const uint32_t bit4 = ((hi >> (unsigned)i) & 1u) << 4;
        out[i] = m + (float)(lo4 | bit4) * d;
    }
}

/* Bytes per (K, V) token across `n_kv_heads` of `head_dim` (multiple of 32) under k8v5.
 * Compare against FP16 = 4 * n_kv_heads * head_dim (k8v5 is 58/128 = 45.3125% of FP16!). */
inline size_t k8v5_bytes_per_token(int n_kv_heads, int head_dim) {
    const int n_blocks = (head_dim + 31) / 32;
    return (size_t)n_kv_heads * (size_t)n_blocks * (sizeof(K8Block32) + sizeof(V5Block32));
}

/* Inkling-2-Mini hybrid KV memory footprint estimator (Basalt inkling2.md:11-12,76-82):
 *   - `n_full_layers` full-attention visits use WHT-rotated nvfp4 KV (80 B/head for D=128)
 *   - `n_swa_layers` sliding-window rings use fixed unit-scale FP8 (2 * D B/head * window) */
inline size_t inkling2_kv_bytes(int64_t ctx_len, int n_full_layers = 8, int n_swa_layers = 40,
                                int n_kv_heads = 16, int head_dim = 128, int swa_window = 512) {
    /* 128-dim nvfp4 KV with 16-elem UE4M3 scales = 64B nibbles + 8B scales = 72B (+8B align = 80B/head) */
    const size_t full_per_head = (size_t)(head_dim / 2 + head_dim / 16 + 8);
    const size_t full_bytes = (size_t)ctx_len * (size_t)n_full_layers * (size_t)n_kv_heads * full_per_head;
    const size_t swa_bytes  = (size_t)std::min<int64_t>(ctx_len, swa_window) * (size_t)n_swa_layers *
                              (size_t)n_kv_heads * (size_t)(2 * head_dim);
    return full_bytes + swa_bytes;
}

}  // namespace rad::kv
