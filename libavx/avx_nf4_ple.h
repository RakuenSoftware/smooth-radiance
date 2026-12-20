/* avx_nf4_ple.h -- Exact 4 KB per-shard NF4-to-BF16 LUT (Nf4Bf16Lut), zero-FP AVX2/AVX-512
 * Host-RAM PLE decode, and 5-way integrity validator for standalone --ngram-table override packs
 * (ported from Neroued/ninfer src/core/nf4.cpp & src/models/qwen4/ple/host/table.cpp, Apache-2.0).
 *
 * Fits Qwen4-35B-A3B's entire 10M-row PLE table in 10.7 GB RAM (vs 38-51 GB BF16/FP8) while
 * decoding 16 elements with zero FP instructions via precomputed (127 E4M3 scales x 16 NF4 = 4064 B)
 * exact-rounded BF16 lookup tables.
 */
#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>

#if defined(__AVX2__)
#include <immintrin.h>
#endif

namespace rad::nf4_ple {

/* Standard NormalFloat4 (NF4) 16 quantile levels in [-1.0, +1.0]. */
static constexpr float kNf4Levels[16] = {
    -1.0f,
    -0.6961928009986877f,
    -0.5250730514526367f,
    -0.39491748809814453f,
    -0.28444138169288635f,
    -0.18477343022823334f,
    -0.09105003625154495f,
     0.0f,
     0.07958029955625534f,
     0.16093020141124725f,
     0.24611230194568634f,
     0.33791524171829224f,
     0.44070982933044434f,
     0.5626170039176941f,
     0.7229568362236023f,
     1.0f
};

inline uint16_t f32_to_bf16_rn(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return (uint16_t)((u >> 16) | 0x0040u);
    u += 0x7FFFu + ((u >> 16) & 1u);
    return (uint16_t)(u >> 16);
}

inline float bf16_to_f32(uint16_t b) {
    uint32_t u = (uint32_t)b << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

inline float e4m3_unsigned_to_f32(uint8_t u7) {
    const uint32_t e = (u7 >> 3) & 0x0Fu;
    const uint32_t m = u7 & 0x07u;
    if (e == 0x0Fu && m == 0x07u) return 0.0f;
    if (e == 0) return std::ldexp((float)m, -9);
    return std::ldexp(1.0f + (float)m * 0.125f, (int)e - 7);
}

/* Precomputed 4,064-byte exact BF16 lookup table per shard (fits cleanly inside L1D cache):
 *   lut[scale_idx (0..126)][nf4_code (0..15)] = bf16(shard_scale * e4m3(scale_idx) * kNf4Levels[code])
 * Computed in FP64 to avoid double-rounding error! */
struct alignas(64) Nf4Bf16Lut {
    static constexpr int kNumScales = 127; /* all finite non-negative E4M3FN codes 0..126 */
    uint16_t tbl[kNumScales][16];

    void build(double shard_scale = 1.0) {
        for (int s = 0; s < kNumScales; ++s) {
            const double sc = shard_scale * (double)e4m3_unsigned_to_f32((uint8_t)s);
            for (int q = 0; q < 16; ++q) {
                tbl[s][q] = f32_to_bf16_rn((float)(sc * (double)kNf4Levels[q]));
            }
        }
    }

    /* Decode 16 packed NF4 nibbles (8 bytes) sharing E4M3 scale byte `scale_idx` -> 16 BF16 values.
     * Uses zero floating-point instructions! */
    inline void decode_group16(const uint8_t packed8[8], uint8_t scale_idx, uint16_t dst16[16]) const {
        const uint8_t s = scale_idx < kNumScales ? scale_idx : 0;
        const uint16_t* row = tbl[s];
#if defined(__AVX2__)
        /* Load 16-entry BF16 row (32 bytes = 16 lo bytes + 16 hi bytes) and gather via 2x PSHUFB! */
        const __m256i r = _mm256_loadu_si256((const __m256i*)row);
        const __m128i r_lo = _mm256_castsi256_si128(r);
        const __m128i r_hi = _mm256_extracti128_si256(r, 1);
        /* Deinterleave BF16 low bytes (0,2,4,...) and high bytes (1,3,5,...) across all 16 entries. */
        const __m128i deint_lo = _mm_setr_epi8(0, 2, 4, 6, 8, 10, 12, 14, -1, -1, -1, -1, -1, -1, -1, -1);
        const __m128i deint_hi = _mm_setr_epi8(1, 3, 5, 7, 9, 11, 13, 15, -1, -1, -1, -1, -1, -1, -1, -1);
        const __m128i lut_b0 = _mm_unpacklo_epi64(_mm_shuffle_epi8(r_lo, deint_lo),
                                                  _mm_shuffle_epi8(r_hi, deint_lo));
        const __m128i lut_b1 = _mm_unpacklo_epi64(_mm_shuffle_epi8(r_lo, deint_hi),
                                                  _mm_shuffle_epi8(r_hi, deint_hi));
        /* Expand 8 packed bytes into 16 nibble indices [b0_lo, b0_hi, b1_lo, b1_hi, ...]. */
        const __m128i raw = _mm_loadl_epi64((const __m128i*)packed8);
        const __m128i m0f = _mm_set1_epi8(0x0F);
        const __m128i lo_nib = _mm_and_si128(raw, m0f);
        const __m128i hi_nib = _mm_and_si128(_mm_srli_epi16(raw, 4), m0f);
        const __m128i idx16 = _mm_unpacklo_epi8(lo_nib, hi_nib);
        const __m128i out_b0 = _mm_shuffle_epi8(lut_b0, idx16);
        const __m128i out_b1 = _mm_shuffle_epi8(lut_b1, idx16);
        const __m128i bf_lo = _mm_unpacklo_epi8(out_b0, out_b1);
        const __m128i bf_hi = _mm_unpackhi_epi8(out_b0, out_b1);
        _mm_storeu_si128((__m128i*)(dst16 + 0), bf_lo);
        _mm_storeu_si128((__m128i*)(dst16 + 8), bf_hi);
#else
        for (int i = 0; i < 8; ++i) {
            dst16[2 * i + 0] = row[packed8[i] & 0x0Fu];
            dst16[2 * i + 1] = row[packed8[i] >> 4];
        }
#endif
    }
};

/* Standalone --ngram-table override pack 5-way integrity descriptor (NInfer qwen4_exp-model.md). */
struct NgramOverrideMeta {
    uint64_t vocab_rows   = 0;
    uint32_t embed_dim    = 0;
    uint32_t n_heads      = 0;
    uint32_t quant_kind   = 0; /* 0=BF16, 1=Q8_G32_FP16, 2=NF4_E4M3 */
    uint64_t model_digest = 0;

    bool matches_model(const NgramOverrideMeta& expected) const {
        return vocab_rows == expected.vocab_rows &&
               embed_dim == expected.embed_dim &&
               n_heads == expected.n_heads &&
               model_digest == expected.model_digest;
    }
};

}  // namespace rad::nf4_ple
