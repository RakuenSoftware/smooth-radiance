// SPDX-License-Identifier: Apache-2.0
/* libxpu/xpu_common.h -- Shared SYCL helpers, exact IEEE/BF16/F16/FP8/FP4 conversions, and
 * ABI-52 argument/stride utilities for Intel XPU (SYCL / Level Zero / oneMKL). */
#pragma once

#include <sycl/sycl.hpp>

#include <cmath>
#include <cstdint>
#include <cstring>

#include "rad_abi.h"

namespace xpu {

inline sycl::queue* stream_queue(RadStream stream) {
    return reinterpret_cast<sycl::queue*>(stream);
}

/* ================================================================== exact scalar conversions
 * Pure bit manipulation so host, HIP, CUDA, and Intel XPU round bit-for-bit identically. */

inline float bf2f(uint16_t h) {
    const uint32_t u = (uint32_t)h << 16;
    return __builtin_bit_cast(float, u);
}

inline uint16_t f2bf(float f) {
    const uint32_t u = __builtin_bit_cast(uint32_t, f);
    if ((u & 0x7fffffffu) > 0x7f800000u) return (uint16_t)((u >> 16) | 0x0040u);
    return (uint16_t)((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}

inline float h2f(uint16_t h) {
    const uint32_t s = (uint32_t)(h >> 15) << 31;
    const uint32_t e = (uint32_t)(h >> 10) & 0x1fu;
    uint32_t m = (uint32_t)h & 0x3ffu;
    if (e == 0u) {
        if (m == 0u) return __builtin_bit_cast(float, s);
        int sh = 0;
        while (!(m & 0x400u)) { m <<= 1; ++sh; }
        m &= 0x3ffu;
        return __builtin_bit_cast(float, s | ((uint32_t)(127 - 15 - sh + 1) << 23) | (m << 13));
    }
    if (e == 0x1fu) return __builtin_bit_cast(float, s | 0x7f800000u | (m << 13));
    return __builtin_bit_cast(float, s | ((e - 15u + 127u) << 23) | (m << 13));
}

inline uint16_t f2h(float f) {
    const uint32_t u = __builtin_bit_cast(uint32_t, f);
    const uint32_t s = (u >> 16) & 0x8000u;
    const uint32_t a = u & 0x7fffffffu;
    if (a >= 0x7f800000u)
        return (uint16_t)(s | 0x7c00u | (a > 0x7f800000u ? ((a >> 13) & 0x3ffu) | 0x200u : 0u));
    if (a >= 0x477ff000u) return (uint16_t)(s | 0x7bffu);
    if (a < 0x33000000u) return (uint16_t)s;
    const int e = (int)(a >> 23) - 127;
    uint32_t m = a & 0x7fffffu;
    if (e < -14) {
        const int sh = -14 - e + 13;
        m |= 0x800000u;
        const uint32_t lo = m & ((1u << sh) - 1u), half = 1u << (sh - 1);
        uint32_t q = m >> sh;
        if (lo > half || (lo == half && (q & 1u))) ++q;
        return (uint16_t)(s | q);
    }
    uint32_t q = m >> 13, he = (uint32_t)(e + 15);
    const uint32_t lo = m & 0x1fffu;
    if (lo > 0x1000u || (lo == 0x1000u && (q & 1u))) ++q;
    if (q == 0x400u) { q = 0; ++he; }
    return (uint16_t)(s | (he << 10) | q);
}

/* OCP FP8 E4M3FN -> float (exact). */
inline float e4m3_to_f(uint8_t b) {
    const uint32_t s = (uint32_t)(b & 0x80u) << 24;
    const uint32_t e = (b >> 3) & 0xfu;
    uint32_t m = b & 0x7u;
    if (e == 0u) {
        if (m == 0u) return __builtin_bit_cast(float, s);
        int sh = 0;
        while (!(m & 0x8u)) { m <<= 1; ++sh; }
        m &= 0x7u;
        return __builtin_bit_cast(float, s | ((uint32_t)(127 - 6 - sh - 1) << 23) | (m << 20));
    }
    if (e == 0xfu && m == 0x7u) return __builtin_bit_cast(float, s | 0x7fc00000u);
    return __builtin_bit_cast(float, s | ((e + 120u) << 23) | (m << 20));
}

/* float -> OCP FP8 E4M3FN (saturating RTNE, max 448.0). */
inline uint8_t f_to_e4m3(float x) {
    const uint32_t u = __builtin_bit_cast(uint32_t, x);
    const uint32_t sign = (u >> 24) & 0x80u;
    const uint32_t ax = u & 0x7fffffffu;
    if (ax > 0x7f800000u) return (uint8_t)(sign | 0x7fu);
    if (ax >= 0x43e00000u) return (uint8_t)(sign | 0x7eu); /* >= 448.0 -> sat 448 */
    const int exp = (int)(ax >> 23) - 127;
    const uint32_t mant = ax & 0x7fffffu;
    if (exp < -9) return (uint8_t)sign;
    if (exp < -6) {
        const int shift = -6 - exp + 20;
        const uint32_t full = 0x800000u | mant;
        uint32_t q = full >> shift;
        const uint32_t rem = full & ((1u << shift) - 1u);
        const uint32_t half = 1u << (shift - 1);
        if (rem > half || (rem == half && (q & 1u))) ++q;
        return (uint8_t)(sign | q);
    }
    uint32_t e4 = (uint32_t)(exp + 7);
    uint32_t m3 = mant >> 20;
    const uint32_t rem = mant & 0xfffffu;
    if (rem > 0x80000u || (rem == 0x80000u && (m3 & 1u))) {
        ++m3;
        if (m3 == 8u) { m3 = 0u; ++e4; }
    }
    if (e4 > 15u || (e4 == 15u && m3 == 7u)) return (uint8_t)(sign | 0x7eu);
    return (uint8_t)(sign | (e4 << 3) | m3);
}

inline float fp4_to_f(uint8_t nib) {
    static constexpr float kTab[16] = {
        0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
        -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
    };
    return kTab[nib & 0xfu];
}

inline float e8m0_to_f(uint8_t e) {
    if (e == 0u) return __builtin_bit_cast(float, 0x00400000u);
    if (e == 255u) return 0.0f;
    return __builtin_bit_cast(float, (uint32_t)e << 23);
}

inline float ld_scale_any(const void* p, int64_t idx, uint32_t dt) {
    if (dt == RAD_F32)  return reinterpret_cast<const float*>(p)[idx];
    if (dt == RAD_BF16) return bf2f(reinterpret_cast<const uint16_t*>(p)[idx]);
    if (dt == RAD_F16)  return h2f(reinterpret_cast<const uint16_t*>(p)[idx]);
    if (dt == RAD_U8 || dt == RAD_I8 || dt == RAD_E8M0) return e8m0_to_f(reinterpret_cast<const uint8_t*>(p)[idx]);
    return reinterpret_cast<const float*>(p)[idx];
}

inline float ld_any(const void* p, int64_t idx, uint32_t dt) {
    if (dt == RAD_BF16) return bf2f(reinterpret_cast<const uint16_t*>(p)[idx]);
    if (dt == RAD_F16)  return h2f(reinterpret_cast<const uint16_t*>(p)[idx]);
    if (dt == RAD_F32)  return reinterpret_cast<const float*>(p)[idx];
    if (dt == RAD_I8)   return (float)reinterpret_cast<const int8_t*>(p)[idx];
    if (dt == RAD_U8 || dt == RAD_F8E4M3) return e4m3_to_f(reinterpret_cast<const uint8_t*>(p)[idx]);
    return 0.0f;
}

inline void st_any(void* p, int64_t idx, float v, uint32_t dt) {
    if (dt == RAD_BF16) reinterpret_cast<uint16_t*>(p)[idx] = f2bf(v);
    else if (dt == RAD_F16) reinterpret_cast<uint16_t*>(p)[idx] = f2h(v);
    else if (dt == RAD_F32) reinterpret_cast<float*>(p)[idx] = v;
}

inline float act_silu(float x) { return x / (1.0f + sycl::exp(-x)); }
inline float act_sigmoid(float x) { return 1.0f / (1.0f + sycl::exp(-x)); }
inline float act_gelu(float x) { return 0.5f * x * (1.0f + sycl::erf(x * 0.7071067811865475f)); }
inline float act_gelu_tanh(float x) {
    const float c = 0.7978845608028654f * (x + 0.044715f * x * x * x);
    return 0.5f * x * (1.0f + sycl::tanh(c));
}

/* ================================================================== ABI-52 arg helpers */

inline const RadTensor* opt(const RadArgs* a, int idx) {
    if (!a || !a->t || idx < 0 || idx >= a->n_t) return nullptr;
    return a->t[idx].data ? &a->t[idx] : nullptr;
}

inline const RadParam* find_param(const RadArgs* a, const char* key) {
    if (!a || !a->p || !key) return nullptr;
    for (int i = 0; i < a->n_p; ++i) {
        if (a->p[i].key && std::strcmp(a->p[i].key, key) == 0) return &a->p[i];
    }
    return nullptr;
}

inline int64_t geti_or(const RadArgs* a, const char* key, int64_t def) {
    const RadParam* p = find_param(a, key);
    return (p && p->kind == RAD_P_INT) ? p->ival : def;
}

inline double getf_or(const RadArgs* a, const char* key, double def) {
    const RadParam* p = find_param(a, key);
    if (!p) return def;
    if (p->kind == RAD_P_F64) return p->dval;
    if (p->kind == RAD_P_INT) return (double)p->ival;
    return def;
}

inline const char* gets(const RadArgs* a, const char* key) {
    const RadParam* p = find_param(a, key);
    return (p && p->kind == RAD_P_STR) ? p->sval : nullptr;
}

inline int64_t numel(const RadTensor* t) {
    if (!t || t->rank == 0) return 0;
    int64_t n = 1;
    for (uint32_t d = 0; d < t->rank; ++d) n *= t->shape[d];
    return n;
}

inline int64_t rows_pitch(const RadTensor* t, int64_t cols, int64_t* out_rows) {
    if (!t || t->rank == 0 || cols <= 0) return -1;
    if (t->stride[t->rank - 1] != 1) return -1;
    if (t->rank == 1) {
        if (t->shape[0] < cols || (t->shape[0] % cols) != 0) return -1;
        if (out_rows) *out_rows = t->shape[0] / cols;
        return cols;
    }
    if (t->shape[t->rank - 1] == cols) {
        int64_t rows = 1;
        for (uint32_t d = 0; d + 1 < t->rank; ++d) rows *= t->shape[d];
        const int64_t pitch = t->stride[t->rank - 2];
        if (pitch < cols) return -1;
        for (uint32_t d = 0; d + 2 < t->rank; ++d) {
            if (t->shape[d] > 1 && t->stride[d] != t->shape[d + 1] * t->stride[d + 1]) return -1;
        }
        if (out_rows) *out_rows = rows;
        return pitch;
    }
    /* Flattened inner dimensions: check contiguous and divisible by cols. */
    int64_t total = 1;
    for (uint32_t d = 0; d < t->rank; ++d) total *= t->shape[d];
    if (total % cols != 0) return -1;
    int64_t exp_str = 1;
    for (int d = (int)t->rank - 1; d >= 0; --d) {
        if (t->shape[d] > 1 && t->stride[d] != exp_str) return -1;
        exp_str *= t->shape[d];
    }
    if (out_rows) *out_rows = total / cols;
    return cols;
}

inline bool plane3(const RadTensor* t, int64_t hd, int64_t* rows, int64_t* heads, int64_t* hs,
                   int64_t* rs) {
    if (!t || t->rank < 2 || hd <= 0 || t->stride[t->rank - 1] != 1) return false;
    if (t->rank == 2) {
        if (t->shape[1] % hd != 0) return false;
        *rows  = t->shape[0];
        *heads = t->shape[1] / hd;
        *hs    = hd;
        *rs    = t->stride[0];
        return *rows > 0 && *heads > 0;
    }
    if (t->shape[t->rank - 1] != hd) return false;
    *heads = t->shape[t->rank - 2];
    *hs    = t->stride[t->rank - 2];
    int64_t r = 1;
    for (uint32_t d = 0; d + 2 < t->rank; ++d) r *= t->shape[d];
    *rows = r;
    *rs   = t->stride[t->rank - 3];
    return *rows > 0 && *heads > 0;
}

inline bool gdn_state_strides(const RadTensor* S, int64_t Hv, int64_t* st_slot, int64_t* st_head) {
    if (!S || S->rank < 3 || S->stride[S->rank - 1] != 1) return false;
    if (S->rank == 3) {
        *st_head = S->stride[0];
        *st_slot = Hv * (*st_head);
        return true;
    }
    if (S->rank == 4) {
        *st_slot = S->stride[0];
        *st_head = S->stride[1];
        return true;
    }
    return false;
}

}  // namespace xpu
