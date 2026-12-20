/* avx_ggml_simd.h -- direct integer x86 SIMD (AVX2 / AVX-512 BW + runtime AVX-512 VNNI)
 * quantized GGUF dot products (single-row & 4-row shared-activation dot_*_x4) and bit-exact
 * AVX2 Q8_0 / Q8_K activation quantizers (ported from Strata engine/src/quant/x86/).
 *
 * Included by libavx/avx_ggml.cpp when AVX_LEVEL >= 2 (AVX2 + FMA + F16C) and standalone tests.
 * Never assumes AVX-512 VNNI at compile time (safe under libavx's AVX_LEVEL=2 and AVX_LEVEL=3
 * flag sets); optionally dispatches AVX-512 VNNI via __attribute__((target("avx512vnni")))
 * when __builtin_cpu_supports("avx512vnni") is true at runtime.
 */
#pragma once

#include <cmath>
#include <cstdint>
#include <cstring>

#if defined(__AVX2__)
#include <immintrin.h>

namespace rad_ggml_avx {

struct alignas(32) BlockQ8_0 {
    alignas(32) int8_t qs[32];
    float d;
};

struct alignas(32) BlockQ8_K {
    alignas(32) int8_t qs[256];
    int16_t bsums[16];
    float d;
};

static inline uint16_t ld_u16(const uint8_t* p) {
    uint16_t v;
    std::memcpy(&v, p, sizeof v);
    return v;
}

static inline uint32_t ld_u32(const uint8_t* p) {
    uint32_t v;
    std::memcpy(&v, p, sizeof v);
    return v;
}

static inline float f16_to_f32(uint16_t h) {
#if defined(__F16C__)
    return _cvtsh_ss(h);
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

/* Horizontal sum of 8 x int32 in __m256i. */
static inline int32_t hsum_i32_256(__m256i v) {
    __m128i lo = _mm256_castsi256_si128(v);
    __m128i hi = _mm256_extracti128_si256(v, 1);
    __m128i s = _mm_add_epi32(lo, hi);
    s = _mm_add_epi32(s, _mm_shuffle_epi32(s, _MM_SHUFFLE(1, 0, 3, 2)));
    s = _mm_add_epi32(s, _mm_shuffle_epi32(s, _MM_SHUFFLE(2, 3, 0, 1)));
    return _mm_cvtsi128_si32(s);
}

/* Signed x Signed 32-byte dot product via sign-trick VPMADDUBSW + VPMADDWD (exact, AVX2). */
static inline __m256i dot_i8_i8_256(__m256i a, __m256i b) {
    const __m256i au = _mm256_sign_epi8(a, a);
    const __m256i bs = _mm256_sign_epi8(b, a);
    const __m256i p16 = _mm256_maddubs_epi16(au, bs);
    return _mm256_madd_epi16(p16, _mm256_set1_epi16(1));
}

/* Unsigned [0..127] x Signed 32-byte dot product via VPMADDUBSW + VPMADDWD (exact, AVX2). */
static inline __m256i dot_u8_i8_256(__m256i u, __m256i s) {
    const __m256i p16 = _mm256_maddubs_epi16(u, s);
    return _mm256_madd_epi16(p16, _mm256_set1_epi16(1));
}

static inline void k4_scale_min(int j, const uint8_t* q, uint8_t* sc, uint8_t* mn) {
    if (j < 4) {
        *sc = q[j] & 63u;
        *mn = q[j + 4] & 63u;
    } else {
        *sc = (uint8_t)((q[j + 4] & 0xFu) | ((q[j - 4] >> 6) << 4));
        *mn = (uint8_t)((q[j + 4] >> 4)   | ((q[j - 0] >> 6) << 4));
    }
}

/* ================================================================== Quantizers (AVX2) */

/* Quantize float[K] (K multiple of 32) into Q8_0 blocks (32 elems/block). */
static inline void quantize_q8_0_avx2(const float* __restrict__ x, BlockQ8_0* __restrict__ y,
                                      int64_t K) {
    const int64_t nb = K >> 5;
    const __m256 sign_mask = _mm256_set1_ps(-0.0f);
    for (int64_t i = 0; i < nb; ++i) {
        const float* xp = x + i * 32;
        __m256 v0 = _mm256_loadu_ps(xp + 0);
        __m256 v1 = _mm256_loadu_ps(xp + 8);
        __m256 v2 = _mm256_loadu_ps(xp + 16);
        __m256 v3 = _mm256_loadu_ps(xp + 24);
        __m256 m01 = _mm256_max_ps(_mm256_andnot_ps(sign_mask, v0),
                                   _mm256_andnot_ps(sign_mask, v1));
        __m256 m23 = _mm256_max_ps(_mm256_andnot_ps(sign_mask, v2),
                                   _mm256_andnot_ps(sign_mask, v3));
        __m256 m = _mm256_max_ps(m01, m23);
        __m128 mh = _mm_max_ps(_mm256_castps256_ps128(m), _mm256_extractf128_ps(m, 1));
        mh = _mm_max_ps(mh, _mm_movehl_ps(mh, mh));
        mh = _mm_max_ss(mh, _mm_shuffle_ps(mh, mh, 1));
        const float amax = _mm_cvtss_f32(mh);
        const float d = amax / 127.0f;
        const float id = amax > 0.0f ? 127.0f / amax : 0.0f;
        y[i].d = d;
        const __m256 vid = _mm256_set1_ps(id);
        __m256i q0 = _mm256_cvtps_epi32(_mm256_round_ps(_mm256_mul_ps(v0, vid),
                                        _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC));
        __m256i q1 = _mm256_cvtps_epi32(_mm256_round_ps(_mm256_mul_ps(v1, vid),
                                        _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC));
        __m256i q2 = _mm256_cvtps_epi32(_mm256_round_ps(_mm256_mul_ps(v2, vid),
                                        _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC));
        __m256i q3 = _mm256_cvtps_epi32(_mm256_round_ps(_mm256_mul_ps(v3, vid),
                                        _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC));
        __m256i p01 = _mm256_packs_epi32(q0, q1);
        __m256i p23 = _mm256_packs_epi32(q2, q3);
        p01 = _mm256_permute4x64_epi64(p01, _MM_SHUFFLE(3, 1, 2, 0));
        p23 = _mm256_permute4x64_epi64(p23, _MM_SHUFFLE(3, 1, 2, 0));
        __m256i b = _mm256_packs_epi16(p01, p23);
        b = _mm256_permute4x64_epi64(b, _MM_SHUFFLE(3, 1, 2, 0));
        _mm256_store_si256((__m256i*)y[i].qs, b);
    }
}

/* Bit-exact AVX2 Q8_K quantizer (Strata q8k_avx2.inc):
 * 4-way unrolled amax + exact first-occurrence sign scan + _mm256_sad_epu8(p8 ^ 0x80, 0) - 2048
 * for exact 16-byte signed bsums. */
static inline void quantize_q8_K_avx2(const float* __restrict__ x, BlockQ8_K* __restrict__ y,
                                      int64_t K) {
    const int64_t nb = K >> 8;
    const __m256 sign_mask = _mm256_set1_ps(-0.0f);
    const __m256i bias80 = _mm256_set1_epi8((char)0x80);
    const __m256i zzero = _mm256_setzero_si256();
    for (int64_t i = 0; i < nb; ++i) {
        const float* xp = x + i * 256;
        __m256 m0 = _mm256_setzero_ps(), m1 = _mm256_setzero_ps();
        __m256 m2 = _mm256_setzero_ps(), m3 = _mm256_setzero_ps();
        for (int j = 0; j < 256; j += 32) {
            m0 = _mm256_max_ps(m0, _mm256_andnot_ps(sign_mask, _mm256_loadu_ps(xp + j + 0)));
            m1 = _mm256_max_ps(m1, _mm256_andnot_ps(sign_mask, _mm256_loadu_ps(xp + j + 8)));
            m2 = _mm256_max_ps(m2, _mm256_andnot_ps(sign_mask, _mm256_loadu_ps(xp + j + 16)));
            m3 = _mm256_max_ps(m3, _mm256_andnot_ps(sign_mask, _mm256_loadu_ps(xp + j + 24)));
        }
        __m256 mm = _mm256_max_ps(_mm256_max_ps(m0, m1), _mm256_max_ps(m2, m3));
        __m128 mh = _mm_max_ps(_mm256_castps256_ps128(mm), _mm256_extractf128_ps(mm, 1));
        mh = _mm_max_ps(mh, _mm_movehl_ps(mh, mh));
        mh = _mm_max_ss(mh, _mm_shuffle_ps(mh, mh, 1));
        const float amax = _mm_cvtss_f32(mh);
        if (amax == 0.0f) {
            y[i].d = 0.0f;
            std::memset(y[i].qs, 0, sizeof y[i].qs);
            std::memset(y[i].bsums, 0, sizeof y[i].bsums);
            continue;
        }
        /* Find first occurrence sign matching ggml's quantize_row_q8_K_ref (amax -> -127). */
        float signed_max = amax;
        const __m256 vamax = _mm256_set1_ps(amax);
        for (int j = 0; j < 256; j += 8) {
            __m256 v = _mm256_loadu_ps(xp + j);
            int mask = _mm256_movemask_ps(_mm256_cmp_ps(_mm256_andnot_ps(sign_mask, v), vamax, _CMP_EQ_OQ));
            if (mask) {
                const int idx = j + __builtin_ctz((unsigned)mask);
                signed_max = xp[idx];
                break;
            }
        }
        const float iscale = -127.0f / signed_max;
        const float d = 1.0f / iscale;
        y[i].d = d;
        const __m256 vis = _mm256_set1_ps(iscale);
        for (int j = 0; j < 256; j += 32) {
            __m256i q0 = _mm256_cvtps_epi32(_mm256_round_ps(_mm256_mul_ps(_mm256_loadu_ps(xp + j + 0), vis),
                                            _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC));
            __m256i q1 = _mm256_cvtps_epi32(_mm256_round_ps(_mm256_mul_ps(_mm256_loadu_ps(xp + j + 8), vis),
                                            _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC));
            __m256i q2 = _mm256_cvtps_epi32(_mm256_round_ps(_mm256_mul_ps(_mm256_loadu_ps(xp + j + 16), vis),
                                            _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC));
            __m256i q3 = _mm256_cvtps_epi32(_mm256_round_ps(_mm256_mul_ps(_mm256_loadu_ps(xp + j + 24), vis),
                                            _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC));
            __m256i p01 = _mm256_permute4x64_epi64(_mm256_packs_epi32(q0, q1), _MM_SHUFFLE(3, 1, 2, 0));
            __m256i p23 = _mm256_permute4x64_epi64(_mm256_packs_epi32(q2, q3), _MM_SHUFFLE(3, 1, 2, 0));
            __m256i p8 = _mm256_permute4x64_epi64(_mm256_packs_epi16(p01, p23), _MM_SHUFFLE(3, 1, 2, 0));
            _mm256_store_si256((__m256i*)(y[i].qs + j), p8);
            /* Exact 16-byte signed sums via SAD on (p8 ^ 0x80) - 2048. */
            __m256i u8 = _mm256_xor_si256(p8, bias80);
            __m256i sad = _mm256_sad_epu8(u8, zzero);
            alignas(32) uint64_t sv[4];
            _mm256_store_si256((__m256i*)sv, sad);
            y[i].bsums[(j >> 4) + 0] = (int16_t)((int64_t)(sv[0] + sv[1]) - 2048);
            y[i].bsums[(j >> 4) + 1] = (int16_t)((int64_t)(sv[2] + sv[3]) - 2048);
        }
    }
}

/* ================================================================== 4-row & 1-row SIMD dots */

static inline void dot_q8_0_x4_avx2(const uint8_t* w0, const uint8_t* w1,
                                    const uint8_t* w2, const uint8_t* w3,
                                    const BlockQ8_0* __restrict__ x, int64_t K, float out[4]) {
    const int64_t nb = K >> 5;
    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
    for (int64_t i = 0; i < nb; ++i) {
        const __m256i xq = _mm256_load_si256((const __m256i*)x[i].qs);
        const float xd = x[i].d;
        const uint8_t* b0 = w0 + i * 34;
        const uint8_t* b1 = w1 + i * 34;
        const uint8_t* b2 = w2 + i * 34;
        const uint8_t* b3 = w3 + i * 34;
        s0 += (f16_to_f32(ld_u16(b0)) * xd) * (float)hsum_i32_256(dot_i8_i8_256(_mm256_loadu_si256((const __m256i*)(b0 + 2)), xq));
        s1 += (f16_to_f32(ld_u16(b1)) * xd) * (float)hsum_i32_256(dot_i8_i8_256(_mm256_loadu_si256((const __m256i*)(b1 + 2)), xq));
        s2 += (f16_to_f32(ld_u16(b2)) * xd) * (float)hsum_i32_256(dot_i8_i8_256(_mm256_loadu_si256((const __m256i*)(b2 + 2)), xq));
        s3 += (f16_to_f32(ld_u16(b3)) * xd) * (float)hsum_i32_256(dot_i8_i8_256(_mm256_loadu_si256((const __m256i*)(b3 + 2)), xq));
    }
    out[0] = s0; out[1] = s1; out[2] = s2; out[3] = s3;
}

static inline float dot_q8_0_avx2(const uint8_t* w, const BlockQ8_0* __restrict__ x, int64_t K) {
    const int64_t nb = K >> 5;
    float sum = 0.0f;
    for (int64_t i = 0; i < nb; ++i) {
        const uint8_t* b = w + i * 34;
        const __m256i wq = _mm256_loadu_si256((const __m256i*)(b + 2));
        const __m256i xq = _mm256_load_si256((const __m256i*)x[i].qs);
        sum += (f16_to_f32(ld_u16(b)) * x[i].d) * (float)hsum_i32_256(dot_i8_i8_256(wq, xq));
    }
    return sum;
}

static inline __m256i unpack_q4_0_32(const uint8_t* qs, __m256i m0f, __m256i m8) {
    const __m128i raw = _mm_loadu_si128((const __m128i*)qs);
    const __m128i lo = _mm_and_si128(raw, _mm256_castsi256_si128(m0f));
    const __m128i hi = _mm_and_si128(_mm_srli_epi16(raw, 4), _mm256_castsi256_si128(m0f));
    return _mm256_sub_epi8(_mm256_set_m128i(hi, lo), m8);
}

static inline void dot_q4_0_x4_avx2(const uint8_t* w0, const uint8_t* w1,
                                    const uint8_t* w2, const uint8_t* w3,
                                    const BlockQ8_0* __restrict__ x, int64_t K, float out[4]) {
    const int64_t nb = K >> 5;
    const __m256i m0f = _mm256_set1_epi8(0x0F);
    const __m256i m8 = _mm256_set1_epi8(8);
    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
    for (int64_t i = 0; i < nb; ++i) {
        const __m256i xq = _mm256_load_si256((const __m256i*)x[i].qs);
        const float xd = x[i].d;
        const uint8_t* b0 = w0 + i * 18;
        const uint8_t* b1 = w1 + i * 18;
        const uint8_t* b2 = w2 + i * 18;
        const uint8_t* b3 = w3 + i * 18;
        s0 += (f16_to_f32(ld_u16(b0)) * xd) * (float)hsum_i32_256(dot_i8_i8_256(unpack_q4_0_32(b0 + 2, m0f, m8), xq));
        s1 += (f16_to_f32(ld_u16(b1)) * xd) * (float)hsum_i32_256(dot_i8_i8_256(unpack_q4_0_32(b1 + 2, m0f, m8), xq));
        s2 += (f16_to_f32(ld_u16(b2)) * xd) * (float)hsum_i32_256(dot_i8_i8_256(unpack_q4_0_32(b2 + 2, m0f, m8), xq));
        s3 += (f16_to_f32(ld_u16(b3)) * xd) * (float)hsum_i32_256(dot_i8_i8_256(unpack_q4_0_32(b3 + 2, m0f, m8), xq));
    }
    out[0] = s0; out[1] = s1; out[2] = s2; out[3] = s3;
}

static inline float dot_q4_0_avx2(const uint8_t* w, const BlockQ8_0* __restrict__ x, int64_t K) {
    const int64_t nb = K >> 5;
    const __m256i m0f = _mm256_set1_epi8(0x0F);
    const __m256i m8 = _mm256_set1_epi8(8);
    float sum = 0.0f;
    for (int64_t i = 0; i < nb; ++i) {
        const uint8_t* b = w + i * 18;
        const __m256i xq = _mm256_load_si256((const __m256i*)x[i].qs);
        sum += (f16_to_f32(ld_u16(b)) * x[i].d) *
               (float)hsum_i32_256(dot_i8_i8_256(unpack_q4_0_32(b + 2, m0f, m8), xq));
    }
    return sum;
}

/* IQ4_NL / IQ4_XS 16-entry LUT via single _mm256_shuffle_epi8 (PSHUFB). */
static inline __m256i iq4_lut_vec() {
    static const int8_t tbl[16] = { -127, -104, -83, -65, -49, -35, -22, -10,
                                     1, 13, 25, 38, 53, 69, 89, 113 };
    return _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i*)tbl));
}

static inline __m256i unpack_iq4_32(const uint8_t* qs, __m256i lut, __m128i m0f128) {
    const __m128i raw = _mm_loadu_si128((const __m128i*)qs);
    const __m128i lo = _mm_and_si128(raw, m0f128);
    const __m128i hi = _mm_and_si128(_mm_srli_epi16(raw, 4), m0f128);
    return _mm256_shuffle_epi8(lut, _mm256_set_m128i(hi, lo));
}

static inline void dot_iq4_nl_x4_avx2(const uint8_t* w0, const uint8_t* w1,
                                      const uint8_t* w2, const uint8_t* w3,
                                      const BlockQ8_0* __restrict__ x, int64_t K, float out[4]) {
    const int64_t nb = K >> 5;
    const __m256i lut = iq4_lut_vec();
    const __m128i m0f = _mm_set1_epi8(0x0F);
    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
    for (int64_t i = 0; i < nb; ++i) {
        const __m256i xq = _mm256_load_si256((const __m256i*)x[i].qs);
        const float xd = x[i].d;
        const uint8_t* b0 = w0 + i * 18;
        const uint8_t* b1 = w1 + i * 18;
        const uint8_t* b2 = w2 + i * 18;
        const uint8_t* b3 = w3 + i * 18;
        s0 += (f16_to_f32(ld_u16(b0)) * xd) * (float)hsum_i32_256(dot_i8_i8_256(unpack_iq4_32(b0 + 2, lut, m0f), xq));
        s1 += (f16_to_f32(ld_u16(b1)) * xd) * (float)hsum_i32_256(dot_i8_i8_256(unpack_iq4_32(b1 + 2, lut, m0f), xq));
        s2 += (f16_to_f32(ld_u16(b2)) * xd) * (float)hsum_i32_256(dot_i8_i8_256(unpack_iq4_32(b2 + 2, lut, m0f), xq));
        s3 += (f16_to_f32(ld_u16(b3)) * xd) * (float)hsum_i32_256(dot_i8_i8_256(unpack_iq4_32(b3 + 2, lut, m0f), xq));
    }
    out[0] = s0; out[1] = s1; out[2] = s2; out[3] = s3;
}

static inline float dot_iq4_nl_avx2(const uint8_t* w, const BlockQ8_0* __restrict__ x, int64_t K) {
    const int64_t nb = K >> 5;
    const __m256i lut = iq4_lut_vec();
    const __m128i m0f = _mm_set1_epi8(0x0F);
    float sum = 0.0f;
    for (int64_t i = 0; i < nb; ++i) {
        const uint8_t* b = w + i * 18;
        const __m256i xq = _mm256_load_si256((const __m256i*)x[i].qs);
        sum += (f16_to_f32(ld_u16(b)) * x[i].d) *
               (float)hsum_i32_256(dot_i8_i8_256(unpack_iq4_32(b + 2, lut, m0f), xq));
    }
    return sum;
}

static inline float dot_q4_K_block_avx2(const uint8_t* b, const BlockQ8_K& xb, __m256i m0f) {
    const float d = f16_to_f32(ld_u16(b)) * xb.d;
    const float dmin = f16_to_f32(ld_u16(b + 2)) * xb.d;
    const uint8_t* sc_p = b + 4;
    const uint8_t* q = b + 16;
    int32_t sum_sc = 0, sum_mn = 0;
    for (int j = 0; j < 4; ++j) {
        uint8_t s0, m0, s1, m1;
        k4_scale_min(2 * j + 0, sc_p, &s0, &m0);
        k4_scale_min(2 * j + 1, sc_p, &s1, &m1);
        sum_mn += (int32_t)m0 * (xb.bsums[4 * j + 0] + xb.bsums[4 * j + 1]) +
                  (int32_t)m1 * (xb.bsums[4 * j + 2] + xb.bsums[4 * j + 3]);
        const __m256i qraw = _mm256_loadu_si256((const __m256i*)(q + 32 * j));
        const __m256i qlo = _mm256_and_si256(qraw, m0f);
        const __m256i qhi = _mm256_and_si256(_mm256_srli_epi16(qraw, 4), m0f);
        const __m256i x0 = _mm256_load_si256((const __m256i*)(xb.qs + 64 * j));
        const __m256i x1 = _mm256_load_si256((const __m256i*)(xb.qs + 64 * j + 32));
        sum_sc += (int32_t)s0 * hsum_i32_256(dot_u8_i8_256(qlo, x0)) +
                  (int32_t)s1 * hsum_i32_256(dot_u8_i8_256(qhi, x1));
    }
    return d * (float)sum_sc - dmin * (float)sum_mn;
}

static inline void dot_q4_K_x4_avx2(const uint8_t* w0, const uint8_t* w1,
                                    const uint8_t* w2, const uint8_t* w3,
                                    const BlockQ8_K* __restrict__ x, int64_t K, float out[4]) {
    const int64_t nb = K >> 8;
    const __m256i m0f = _mm256_set1_epi8(0x0F);
    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
    for (int64_t i = 0; i < nb; ++i) {
        s0 += dot_q4_K_block_avx2(w0 + i * 144, x[i], m0f);
        s1 += dot_q4_K_block_avx2(w1 + i * 144, x[i], m0f);
        s2 += dot_q4_K_block_avx2(w2 + i * 144, x[i], m0f);
        s3 += dot_q4_K_block_avx2(w3 + i * 144, x[i], m0f);
    }
    out[0] = s0; out[1] = s1; out[2] = s2; out[3] = s3;
}

static inline float dot_q4_K_avx2(const uint8_t* w, const BlockQ8_K* __restrict__ x, int64_t K) {
    const int64_t nb = K >> 8;
    const __m256i m0f = _mm256_set1_epi8(0x0F);
    float sum = 0.0f;
    for (int64_t i = 0; i < nb; ++i) sum += dot_q4_K_block_avx2(w + i * 144, x[i], m0f);
    return sum;
}

static inline float dot_q5_K_block_avx2(const uint8_t* b, const BlockQ8_K& xb, __m256i m0f) {
    const float d = f16_to_f32(ld_u16(b)) * xb.d;
    const float dmin = f16_to_f32(ld_u16(b + 2)) * xb.d;
    const uint8_t* sc_p = b + 4;
    const __m256i qh_raw = _mm256_loadu_si256((const __m256i*)(b + 16));
    const uint8_t* ql = b + 48;
    const __m256i m01 = _mm256_set1_epi8(0x01);
    int32_t sum_sc = 0, sum_mn = 0;
    for (int j = 0; j < 4; ++j) {
        uint8_t s0, m0, s1, m1;
        k4_scale_min(2 * j + 0, sc_p, &s0, &m0);
        k4_scale_min(2 * j + 1, sc_p, &s1, &m1);
        sum_mn += (int32_t)m0 * (xb.bsums[4 * j + 0] + xb.bsums[4 * j + 1]) +
                  (int32_t)m1 * (xb.bsums[4 * j + 2] + xb.bsums[4 * j + 3]);
        const __m256i qraw = _mm256_loadu_si256((const __m256i*)(ql + 32 * j));
        const __m256i h0 = _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qh_raw, 2 * j), m01), 4);
        const __m256i h1 = _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qh_raw, 2 * j + 1), m01), 4);
        const __m256i qlo = _mm256_or_si256(_mm256_and_si256(qraw, m0f), h0);
        const __m256i qhi = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(qraw, 4), m0f), h1);
        const __m256i x0 = _mm256_load_si256((const __m256i*)(xb.qs + 64 * j));
        const __m256i x1 = _mm256_load_si256((const __m256i*)(xb.qs + 64 * j + 32));
        sum_sc += (int32_t)s0 * hsum_i32_256(dot_u8_i8_256(qlo, x0)) +
                  (int32_t)s1 * hsum_i32_256(dot_u8_i8_256(qhi, x1));
    }
    return d * (float)sum_sc - dmin * (float)sum_mn;
}

static inline void dot_q5_K_x4_avx2(const uint8_t* w0, const uint8_t* w1,
                                    const uint8_t* w2, const uint8_t* w3,
                                    const BlockQ8_K* __restrict__ x, int64_t K, float out[4]) {
    const int64_t nb = K >> 8;
    const __m256i m0f = _mm256_set1_epi8(0x0F);
    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
    for (int64_t i = 0; i < nb; ++i) {
        s0 += dot_q5_K_block_avx2(w0 + i * 176, x[i], m0f);
        s1 += dot_q5_K_block_avx2(w1 + i * 176, x[i], m0f);
        s2 += dot_q5_K_block_avx2(w2 + i * 176, x[i], m0f);
        s3 += dot_q5_K_block_avx2(w3 + i * 176, x[i], m0f);
    }
    out[0] = s0; out[1] = s1; out[2] = s2; out[3] = s3;
}

static inline float dot_q5_K_avx2(const uint8_t* w, const BlockQ8_K* __restrict__ x, int64_t K) {
    const int64_t nb = K >> 8;
    const __m256i m0f = _mm256_set1_epi8(0x0F);
    float sum = 0.0f;
    for (int64_t i = 0; i < nb; ++i) sum += dot_q5_K_block_avx2(w + i * 176, x[i], m0f);
    return sum;
}

static inline float dot_q6_K_block_avx2(const uint8_t* b, const BlockQ8_K& xb, __m256i m0f,
                                        __m256i m03, __m256i m32) {
    const uint8_t* ql = b;
    const uint8_t* qh = b + 128;
    const int8_t*  sc = (const int8_t*)(b + 192);
    const float d = f16_to_f32(ld_u16(b + 208)) * xb.d;
    int32_t sumi = 0;
    for (int n = 0; n < 2; ++n) {
        const __m256i ql0 = _mm256_loadu_si256((const __m256i*)(ql + 64 * n));
        const __m256i ql1 = _mm256_loadu_si256((const __m256i*)(ql + 64 * n + 32));
        const __m256i qhv = _mm256_loadu_si256((const __m256i*)(qh + 32 * n));
        const __m256i q0 = _mm256_sub_epi8(_mm256_or_si256(_mm256_and_si256(ql0, m0f),
                                           _mm256_slli_epi16(_mm256_and_si256(qhv, m03), 4)), m32);
        const __m256i q1 = _mm256_sub_epi8(_mm256_or_si256(_mm256_and_si256(ql1, m0f),
                                           _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qhv, 2), m03), 4)), m32);
        const __m256i q2 = _mm256_sub_epi8(_mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(ql0, 4), m0f),
                                           _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qhv, 4), m03), 4)), m32);
        const __m256i q3 = _mm256_sub_epi8(_mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(ql1, 4), m0f),
                                           _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qhv, 6), m03), 4)), m32);
        const __m256i qs[4] = { q0, q1, q2, q3 };
        for (int t = 0; t < 4; ++t) {
            const __m256i xq = _mm256_load_si256((const __m256i*)(xb.qs + 128 * n + 32 * t));
            const __m256i p = dot_i8_i8_256(qs[t], xq);
            const __m128i lo = _mm256_castsi256_si128(p);
            const __m128i hi = _mm256_extracti128_si256(p, 1);
            __m128i sl = _mm_add_epi32(lo, _mm_shuffle_epi32(lo, _MM_SHUFFLE(1, 0, 3, 2)));
            sl = _mm_add_epi32(sl, _mm_shuffle_epi32(sl, _MM_SHUFFLE(2, 3, 0, 1)));
            __m128i sh = _mm_add_epi32(hi, _mm_shuffle_epi32(hi, _MM_SHUFFLE(1, 0, 3, 2)));
            sh = _mm_add_epi32(sh, _mm_shuffle_epi32(sh, _MM_SHUFFLE(2, 3, 0, 1)));
            sumi += (int32_t)sc[8 * n + 2 * t + 0] * _mm_cvtsi128_si32(sl) +
                    (int32_t)sc[8 * n + 2 * t + 1] * _mm_cvtsi128_si32(sh);
        }
    }
    return d * (float)sumi;
}

static inline void dot_q6_K_x4_avx2(const uint8_t* w0, const uint8_t* w1,
                                    const uint8_t* w2, const uint8_t* w3,
                                    const BlockQ8_K* __restrict__ x, int64_t K, float out[4]) {
    const int64_t nb = K >> 8;
    const __m256i m0f = _mm256_set1_epi8(0x0F);
    const __m256i m03 = _mm256_set1_epi8(0x03);
    const __m256i m32 = _mm256_set1_epi8(32);
    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
    for (int64_t i = 0; i < nb; ++i) {
        s0 += dot_q6_K_block_avx2(w0 + i * 210, x[i], m0f, m03, m32);
        s1 += dot_q6_K_block_avx2(w1 + i * 210, x[i], m0f, m03, m32);
        s2 += dot_q6_K_block_avx2(w2 + i * 210, x[i], m0f, m03, m32);
        s3 += dot_q6_K_block_avx2(w3 + i * 210, x[i], m0f, m03, m32);
    }
    out[0] = s0; out[1] = s1; out[2] = s2; out[3] = s3;
}

static inline float dot_q6_K_avx2(const uint8_t* w, const BlockQ8_K* __restrict__ x, int64_t K) {
    const int64_t nb = K >> 8;
    const __m256i m0f = _mm256_set1_epi8(0x0F);
    const __m256i m03 = _mm256_set1_epi8(0x03);
    const __m256i m32 = _mm256_set1_epi8(32);
    float sum = 0.0f;
    for (int64_t i = 0; i < nb; ++i) sum += dot_q6_K_block_avx2(w + i * 210, x[i], m0f, m03, m32);
    return sum;
}

static inline float dot_iq4_xs_block_avx2(const uint8_t* b, const BlockQ8_K& xb, __m256i lut,
                                          __m128i m0f) {
    const float d = f16_to_f32(ld_u16(b)) * xb.d;
    const uint16_t sh = ld_u16(b + 2);
    const uint8_t* sl = b + 4;
    const uint8_t* qs = b + 8;
    int32_t sumi = 0;
    for (int u = 0; u < 8; ++u) {
        const int ls = (int)(((sl[u >> 1] >> (4 * (u & 1))) & 0xFu) | (((sh >> (2 * u)) & 3u) << 4)) - 32;
        const __m256i wq = unpack_iq4_32(qs + 16 * u, lut, m0f);
        const __m256i xq = _mm256_load_si256((const __m256i*)(xb.qs + 32 * u));
        sumi += ls * hsum_i32_256(dot_i8_i8_256(wq, xq));
    }
    return d * (float)sumi;
}

static inline void dot_iq4_xs_x4_avx2(const uint8_t* w0, const uint8_t* w1,
                                      const uint8_t* w2, const uint8_t* w3,
                                      const BlockQ8_K* __restrict__ x, int64_t K, float out[4]) {
    const int64_t nb = K >> 8;
    const __m256i lut = iq4_lut_vec();
    const __m128i m0f = _mm_set1_epi8(0x0F);
    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
    for (int64_t i = 0; i < nb; ++i) {
        s0 += dot_iq4_xs_block_avx2(w0 + i * 136, x[i], lut, m0f);
        s1 += dot_iq4_xs_block_avx2(w1 + i * 136, x[i], lut, m0f);
        s2 += dot_iq4_xs_block_avx2(w2 + i * 136, x[i], lut, m0f);
        s3 += dot_iq4_xs_block_avx2(w3 + i * 136, x[i], lut, m0f);
    }
    out[0] = s0; out[1] = s1; out[2] = s2; out[3] = s3;
}

static inline float dot_iq4_xs_avx2(const uint8_t* w, const BlockQ8_K* __restrict__ x, int64_t K) {
    const int64_t nb = K >> 8;
    const __m256i lut = iq4_lut_vec();
    const __m128i m0f = _mm_set1_epi8(0x0F);
    float sum = 0.0f;
    for (int64_t i = 0; i < nb; ++i) sum += dot_iq4_xs_block_avx2(w + i * 136, x[i], lut, m0f);
    return sum;
}

}  // namespace rad_ggml_avx
#endif  // __AVX2__
