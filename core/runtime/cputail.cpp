/* cputail.cpp -- the CPU tail's host half: Ctx::ct_* and the worker pool. See cputail.h. */
#include "ctx.h"
#include "cputail_state.h"
#include "cputail_balance.h"
#include "rad_internal.h"
#include "rad_plugin.h"
#include "wtab.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <climits>
#include <cmath>
#include <cpuid.h>
#include <cstdlib>
#include <cstring>
#include <immintrin.h>
#include <x86intrin.h>   /* _mm_monitorx / _mm_mwaitx: clang declares them here, not in immintrin.h */
#include <linux/futex.h>
#include <fstream>
#include <mutex>
#include <pthread.h>
#include <sched.h>
#include <string>
#include <sys/syscall.h>
#include <unistd.h>
#include <unordered_map>

#if !(defined(RAD_HAVE_HIP) && RAD_HAVE_HIP) && \
    !(defined(RAD_HAVE_CUDA) && RAD_HAVE_CUDA) && \
    !(defined(RAD_HAVE_XPU) && RAD_HAVE_XPU)
extern "C" int rad_ct_wall_clock_khz(int) { return 100000; }
extern "C" int rad_ct_post_launch(int32_t*, int32_t*, int32_t*, int, int, void* const*,
                                  const int8_t*, const float*, int, int, int, int, int, int,
                                  rad::CtBox*, const uint32_t*, rad::CtCtl*, int, int, int, int,
                                  int, float, int, int, void*) {
    return -1;
}
extern "C" int rad_ct_merge_launch(rad::CtCtl*, const uint32_t*, const uint16_t*, uint16_t*, int,
                                   int, rad::CtStats*, const rad::CtBox*, float*,
                                   unsigned long long, int, void*) {
    return -1;
}
#endif

namespace rad {

namespace {

constexpr int kGuChunk = 32;     /* gate_up weight rows an item */
constexpr int kDnChunk = 64;     /* down weight rows an item */
constexpr uint32_t kNapCycles = 20000;   /* MWAITX timer, TSC cycles (~4 us) */

int env_int(const char* k, int dflt) {
    const char* v = std::getenv(k);
    return v && *v ? std::atoi(v) : dflt;
}

bool ct_have_mwaitx() {
    static const bool have = [] {
        unsigned a, b, c, d;
        return __get_cpuid(0x80000001u, &a, &b, &c, &d) && ((c >> 29) & 1u);
    }();
    return have;
}
__attribute__((target("mwaitx"))) void ct_arm(const volatile void* line) {
    _mm_monitorx(const_cast<void*>(line), 0, 0);
}
__attribute__((target("mwaitx"))) void ct_nap() { _mm_mwaitx(2, 0, kNapCycles); }

/* Intel's form of the same nap (WAITPKG: Tremont, Alder Lake and later): UMONITOR on the line,
 * UMWAIT in C0.2 until a store there or the TSC deadline. */
bool ct_have_waitpkg() {
    static const bool have = [] {
        unsigned a, b, c, d;
        return __get_cpuid_count(7, 0, &a, &b, &c, &d) && ((c >> 5) & 1u);
    }();
    return have;
}
__attribute__((target("waitpkg"))) void ct_arm_u(const volatile void* line) {
    _umonitor(const_cast<void*>(line));
}
__attribute__((target("waitpkg"))) void ct_nap_u() { (void)_umwait(0, __rdtsc() + kNapCycles); }

void futex_wait(std::atomic<uint32_t>* w, uint32_t v, long ms) {
    timespec ts{ ms / 1000, (ms % 1000) * 1000000L };
    syscall(SYS_futex, (uint32_t*)w, FUTEX_WAIT_PRIVATE, v, &ts, nullptr, 0);
}
void futex_wake_all(std::atomic<uint32_t>* w) {
    syscall(SYS_futex, (uint32_t*)w, FUTEX_WAKE_PRIVATE, INT_MAX, nullptr, nullptr, 0);
}

/* Waits until done() or *stop; spins a while, then naps with MWAITX on `line` (a store there wakes
 * it). Every ~1 ms of naps it asks idle(), which may block the thread on a futex (and must return
 * promptly once work can come); the handoff stays a spin while steps are in flight. */
template <class Done, class Idle>
bool ct_wait(const volatile void* line, Done done, Idle idle, const std::atomic<bool>& stop) {
    if (stop.load(std::memory_order_acquire)) return false;
    for (int i = 0; i < 4000; ++i) {
        if (done()) return true;
        _mm_pause();
    }
    if (stop.load(std::memory_order_acquire)) return false;
    const int nap = ct_have_mwaitx() ? 1 : ct_have_waitpkg() ? 2 : 0;
    for (uint32_t k = 1;; ++k) {
        if (nap) {
            if (nap == 1) ct_arm(line); else ct_arm_u(line);
            if (done()) return true;
            if (stop.load(std::memory_order_acquire)) return false;
            if (nap == 1) ct_nap(); else ct_nap_u();
        } else {
            _mm_pause();
        }
        if (done()) return true;
        if (stop.load(std::memory_order_acquire)) return false;
        if ((k & 255u) == 0) {
            idle();
            if (stop.load(std::memory_order_acquire)) return false;
            if (done()) return true;
        }
    }
}

inline float bfr(float f) { return rad_bf16_to_f32(rad_f32_to_bf16(f)); }

void fwht128(float* v) {
    for (int h = 1; h < 128; h <<= 1)
        for (int i = 0; i < 128; i += 2 * h)
            for (int j = i; j < i + h; ++j) {
                const float a = v[j], b = v[j + h];
                v[j] = a + b;
                v[j + h] = a - b;
            }
}

/* Vectorized AVX2 128-element FWHT + amax + int8 quantization in one register-friendly pass. */
__attribute__((target("avx2,fma"))) void fwht128_quant_avx2(float* v, int8_t* q, float* out_sc) {
    /* h = 1, 2, 4 inside 8-float YMM lanes (exact (a+b, a-b) butterfly). */
    for (int i = 0; i < 128; i += 8) {
        __m256 x = _mm256_loadu_ps(v + i);
        /* h = 1: pairs (0,1), (2,3), (4,5), (6,7) */
        __m256 a1 = _mm256_moveldup_ps(x); /* [x0,x0,x2,x2,x4,x4,x6,x6] */
        __m256 b1 = _mm256_movehdup_ps(x); /* [x1,x1,x3,x3,x5,x5,x7,x7] */
        x = _mm256_blend_ps(_mm256_add_ps(a1, b1), _mm256_sub_ps(a1, b1), 0xAA);
        /* h = 2: pairs (0..1, 2..3) and (4..5, 6..7) */
        __m256 a2 = _mm256_shuffle_ps(x, x, 0x44); /* [0,1,0,1 | 4,5,4,5] */
        __m256 b2 = _mm256_shuffle_ps(x, x, 0xEE); /* [2,3,2,3 | 6,7,6,7] */
        x = _mm256_blend_ps(_mm256_add_ps(a2, b2), _mm256_sub_ps(a2, b2), 0xCC);
        /* h = 4: low 128 vs high 128 */
        __m128 lo = _mm256_castps256_ps128(x);
        __m128 hi = _mm256_extractf128_ps(x, 1);
        x = _mm256_insertf128_ps(_mm256_castps128_ps256(_mm_add_ps(lo, hi)), _mm_sub_ps(lo, hi), 1);
        _mm256_storeu_ps(v + i, x);
    }
    /* h = 8, 16, 32, 64 across 8-float YMM blocks. */
    for (int h = 8; h < 128; h <<= 1) {
        for (int i = 0; i < 128; i += 2 * h) {
            for (int j = i; j < i + h; j += 8) {
                __m256 a = _mm256_loadu_ps(v + j);
                __m256 b = _mm256_loadu_ps(v + j + h);
                _mm256_storeu_ps(v + j,     _mm256_add_ps(a, b));
                _mm256_storeu_ps(v + j + h, _mm256_sub_ps(a, b));
            }
        }
    }
    /* Vectorized amax over 128 floats. */
    const __m256 sign_mask = _mm256_set1_ps(-0.0f);
    __m256 vmax = _mm256_setzero_ps();
    for (int i = 0; i < 128; i += 8)
        vmax = _mm256_max_ps(vmax, _mm256_andnot_ps(sign_mask, _mm256_loadu_ps(v + i)));
    __m128 m4 = _mm_max_ps(_mm256_castps256_ps128(vmax), _mm256_extractf128_ps(vmax, 1));
    m4 = _mm_max_ps(m4, _mm_movehl_ps(m4, m4));
    m4 = _mm_max_ss(m4, _mm_shuffle_ps(m4, m4, 1));
    const float amax = _mm_cvtss_f32(m4);
    const float sc = amax > 0.f ? amax * (1.0f / 127.0f) : 1.0f;
    *out_sc = sc;
    const __m256 vinv = _mm256_set1_ps(1.0f / sc);
    const __m256 vhi  = _mm256_set1_ps(127.0f);
    const __m256 vlo  = _mm256_set1_ps(-127.0f);
    for (int i = 0; i < 128; i += 8) {
        __m256 c = _mm256_mul_ps(_mm256_loadu_ps(v + i), vinv);
        c = _mm256_min_ps(vhi, _mm256_max_ps(vlo, c));
        __m256i ci = _mm256_cvtps_epi32(_mm256_round_ps(c, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC));
        alignas(32) int32_t tmp[8];
        _mm256_store_si256((__m256i*)tmp, ci);
        for (int k = 0; k < 8; ++k) q[i + k] = (int8_t)tmp[k];
    }
}

/* Signed activation codes and per-lane 128*sum(a) bias for each 128-element block (n % 128 == 0).
 * Biasing weights to unsigned (w ^ 0x80) and subtracting this per-lane bias avoids int8_t(-128)
 * negation overflow when a < 0 and w == -128 (clamp=full). */
__attribute__((target("avx512f,avx512bw,avx512vnni"))) void prep_row(const int8_t* q, int n,
                                                                     int8_t* dst_q,
                                                                     int32_t* bias) {
    const __m512i z = _mm512_setzero_si512();
    const __m512i c128 = _mm512_set1_epi8((char)0x80);
    for (int i = 0; i < n; i += 128) {
        const __m512i a0 = _mm512_loadu_si512((const void*)(q + i));
        const __m512i a1 = _mm512_loadu_si512((const void*)(q + i + 64));
        _mm512_storeu_si512((void*)(dst_q + i), a0);
        _mm512_storeu_si512((void*)(dst_q + i + 64), a1);
        __m512i bsum = _mm512_dpbusd_epi32(z, c128, a0);
        bsum = _mm512_dpbusd_epi32(bsum, c128, a1);
        _mm512_storeu_si512((void*)(bias + (i / 128) * 16), bsum);
    }
}

/* out[r] = sum over nb 128-blocks of dot(a_r, w) * asc_r[b >> ash] * wsc[b], for R rows. The int8
 * product uses unsigned-biased weights (w ^ 0x80) against signed a_r (VNNI u8 x s8) minus the
 * precomputed per-lane 128*sum(a_r), exact across the full [-128, 127] x [-128, 127] range. */
template <int R>
__attribute__((target("avx512f,avx512bw,avx512vnni"))) inline void dot_rows(
    const int8_t* w, const uint16_t* ws, int nb, const int8_t* const* aq,
    const int32_t* const* abias, const float* const* asc, int ash, float* out) {
    __m512 f[R];
    for (int r = 0; r < R; ++r) f[r] = _mm512_setzero_ps();
    const __m512i z = _mm512_setzero_si512();
    const __m512i c80 = _mm512_set1_epi8((char)0x80);
    for (int b = 0; b < nb; ++b) {
        const __m512i w0 = _mm512_xor_si512(_mm512_loadu_si512((const void*)(w + b * 128)), c80);
        const __m512i w1 = _mm512_xor_si512(_mm512_loadu_si512((const void*)(w + b * 128 + 64)), c80);
        const float wsc = rad_bf16_to_f32(ws[b]);
        for (int r = 0; r < R; ++r) {
            const __m512i a0 = _mm512_loadu_si512((const void*)(aq[r] + b * 128));
            const __m512i a1 = _mm512_loadu_si512((const void*)(aq[r] + b * 128 + 64));
            const __m512i bs = _mm512_loadu_si512((const void*)(abias[r] + b * 16));
            __m512i acc = _mm512_dpbusd_epi32(z, w0, a0);
            acc = _mm512_dpbusd_epi32(acc, w1, a1);
            acc = _mm512_sub_epi32(acc, bs);
            f[r] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(acc), _mm512_set1_ps(asc[r][b >> ash] * wsc),
                                   f[r]);
        }
    }
    for (int r = 0; r < R; ++r) out[r] = _mm512_reduce_add_ps(f[r]);
}

/* dot_rows over any number of rows, four at a time. */
__attribute__((target("avx512f,avx512bw,avx512vnni"))) void dot_any(
    const int8_t* w, const uint16_t* ws, int nb, const int8_t* const* aq,
    const int32_t* const* abias, const float* const* asc, int ash, int nr, float* out) {
    int r = 0;
    for (; r + 4 <= nr; r += 4) dot_rows<4>(w, ws, nb, aq + r, abias + r, asc + r, ash, out + r);
    switch (nr - r) {
    case 3: dot_rows<3>(w, ws, nb, aq + r, abias + r, asc + r, ash, out + r); break;
    case 2: dot_rows<2>(w, ws, nb, aq + r, abias + r, asc + r, ash, out + r); break;
    case 1: dot_rows<1>(w, ws, nb, aq + r, abias + r, asc + r, ash, out + r); break;
    default: break;
    }
}

/* The same three on AVX-VNNI (VEX-encoded VPDPBUSD at 256 bits: Intel Alder Lake and later client
 * parts, Arrow Lake, Sierra Forest, and Zen 5 without AVX-512), for hosts without AVX-512 VNNI. A
 * 128-block is four 32-byte loads; its per-lane bias is 8 lanes, kept in the first half of the same
 * 16-lane slot so the buffers keep one layout. The arithmetic is the same exact u8 x s8 trick. */
__attribute__((target("avx2,fma,avxvnni"))) void prep_row_256(const int8_t* q, int n,
                                                              int8_t* dst_q, int32_t* bias) {
    const __m256i c128 = _mm256_set1_epi8((char)0x80);
    for (int i = 0; i < n; i += 128) {
        __m256i bsum = _mm256_setzero_si256();
        for (int k = 0; k < 4; ++k) {
            const __m256i a = _mm256_loadu_si256((const __m256i*)(q + i + 32 * k));
            _mm256_storeu_si256((__m256i*)(dst_q + i + 32 * k), a);
            bsum = _mm256_dpbusd_avx_epi32(bsum, c128, a);
        }
        _mm256_storeu_si256((__m256i*)(bias + (i / 128) * 16), bsum);
    }
}

__attribute__((target("avx2,fma"))) inline float hsum_256(__m256 v) {
    __m128 s = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
    s = _mm_add_ps(s, _mm_movehl_ps(s, s));
    s = _mm_add_ss(s, _mm_movehdup_ps(s));
    return _mm_cvtss_f32(s);
}

template <int R>
__attribute__((target("avx2,fma,avxvnni"))) inline void dot_rows_256(
    const int8_t* w, const uint16_t* ws, int nb, const int8_t* const* aq,
    const int32_t* const* abias, const float* const* asc, int ash, float* out) {
    __m256 f[R];
    for (int r = 0; r < R; ++r) f[r] = _mm256_setzero_ps();
    const __m256i c80 = _mm256_set1_epi8((char)0x80);
    for (int b = 0; b < nb; ++b) {
        __m256i wv[4];
        for (int k = 0; k < 4; ++k)
            wv[k] = _mm256_xor_si256(_mm256_loadu_si256((const __m256i*)(w + b * 128 + 32 * k)), c80);
        const float wsc = rad_bf16_to_f32(ws[b]);
        for (int r = 0; r < R; ++r) {
            __m256i acc = _mm256_setzero_si256();
            for (int k = 0; k < 4; ++k)
                acc = _mm256_dpbusd_avx_epi32(
                    acc, wv[k], _mm256_loadu_si256((const __m256i*)(aq[r] + b * 128 + 32 * k)));
            acc = _mm256_sub_epi32(acc, _mm256_loadu_si256((const __m256i*)(abias[r] + b * 16)));
            f[r] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(acc), _mm256_set1_ps(asc[r][b >> ash] * wsc),
                                   f[r]);
        }
    }
    for (int r = 0; r < R; ++r) out[r] = hsum_256(f[r]);
}

__attribute__((target("avx2,fma,avxvnni"))) void dot_any_256(
    const int8_t* w, const uint16_t* ws, int nb, const int8_t* const* aq,
    const int32_t* const* abias, const float* const* asc, int ash, int nr, float* out) {
    int r = 0;
    for (; r + 4 <= nr; r += 4) dot_rows_256<4>(w, ws, nb, aq + r, abias + r, asc + r, ash, out + r);
    switch (nr - r) {
    case 3: dot_rows_256<3>(w, ws, nb, aq + r, abias + r, asc + r, ash, out + r); break;
    case 2: dot_rows_256<2>(w, ws, nb, aq + r, abias + r, asc + r, ash, out + r); break;
    case 1: dot_rows_256<1>(w, ws, nb, aq + r, abias + r, asc + r, ash, out + r); break;
    default: break;
    }
}

/* Exact signed int8 x int8 dot product on plain AVX2+FMA (Zen 2/3, Skylake, CI runners without
 * AVX-VNNI). Widens 16 bytes at a time via vpmovsxbw + vpmaddwd, so all [-128, 127]^2 products are
 * exact with zero saturation and no bias subtraction required. */
__attribute__((target("avx2,fma"))) void prep_row_avx2(const int8_t* q, int n,
                                                       int8_t* dst_q, int32_t* bias) {
    std::memcpy(dst_q, q, (size_t)n);
    std::memset(bias, 0, (size_t)((n / 128) * 16) * sizeof(int32_t));
}

template <int R>
__attribute__((target("avx2,fma"))) inline void dot_rows_avx2(
    const int8_t* w, const uint16_t* ws, int nb, const int8_t* const* aq,
    const int32_t* const* /*abias*/, const float* const* asc, int ash, float* out) {
    __m256 f[R];
    for (int r = 0; r < R; ++r) f[r] = _mm256_setzero_ps();
    for (int b = 0; b < nb; ++b) {
        __m256i w16[8];
        for (int k = 0; k < 8; ++k)
            w16[k] = _mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i*)(w + b * 128 + 16 * k)));
        const float wsc = rad_bf16_to_f32(ws[b]);
        for (int r = 0; r < R; ++r) {
            __m256i acc = _mm256_setzero_si256();
            for (int k = 0; k < 8; ++k) {
                const __m256i a16 =
                    _mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i*)(aq[r] + b * 128 + 16 * k)));
                acc = _mm256_add_epi32(acc, _mm256_madd_epi16(w16[k], a16));
            }
            f[r] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(acc), _mm256_set1_ps(asc[r][b >> ash] * wsc),
                                   f[r]);
        }
    }
    for (int r = 0; r < R; ++r) out[r] = hsum_256(f[r]);
}

__attribute__((target("avx2,fma"))) void dot_any_avx2(
    const int8_t* w, const uint16_t* ws, int nb, const int8_t* const* aq,
    const int32_t* const* abias, const float* const* asc, int ash, int nr, float* out) {
    int r = 0;
    for (; r + 4 <= nr; r += 4) dot_rows_avx2<4>(w, ws, nb, aq + r, abias + r, asc + r, ash, out + r);
    switch (nr - r) {
    case 3: dot_rows_avx2<3>(w, ws, nb, aq + r, abias + r, asc + r, ash, out + r); break;
    case 2: dot_rows_avx2<2>(w, ws, nb, aq + r, abias + r, asc + r, ash, out + r); break;
    case 1: dot_rows_avx2<1>(w, ws, nb, aq + r, abias + r, asc + r, ash, out + r); break;
    default: break;
    }
}

/* The kernels the host runs (ct_isa(): 3=AVX-512 VNNI, 2=AVX-VNNI, 1=AVX2+FMA). */
inline void prep_sel(int isa, const int8_t* q, int n, int8_t* dst_q, int32_t* bias) {
    if (isa >= 3) prep_row(q, n, dst_q, bias);
    else if (isa == 2) prep_row_256(q, n, dst_q, bias);
    else prep_row_avx2(q, n, dst_q, bias);
}
inline void dot_sel(int isa, const int8_t* w, const uint16_t* ws, int nb, const int8_t* const* aq,
                    const int32_t* const* abias, const float* const* asc, int ash, int nr,
                    float* out) {
    if (isa >= 3) dot_any(w, ws, nb, aq, abias, asc, ash, nr, out);
    else if (isa == 2) dot_any_256(w, ws, nb, aq, abias, asc, ash, nr, out);
    else dot_any_avx2(w, ws, nb, aq, abias, asc, ash, nr, out);
}

/* ================================================================ MXFP4 / MXFP8 AVX2+FMA kernels */

inline float ct_e8m0_to_f32(uint8_t e) {
    const uint32_t u = (e == 255u) ? 0x7fc00000u : (e ? ((uint32_t)e << 23) : 0x00200000u);
    float f;
    std::memcpy(&f, &u, sizeof f);
    return f;
}

inline const float* ct_e4m3_lut() {
    static const struct Lut {
        float t[256];
        Lut() {
            for (int i = 0; i < 256; ++i) {
                const uint32_t s = (i & 0x80) ? 0x80000000u : 0u;
                const uint32_t e = (uint32_t)((i >> 3) & 0x0f);
                const uint32_t m = (uint32_t)(i & 0x07);
                uint32_t u = 0;
                if (e == 0u) {
                    float v = (float)m * (1.0f / 512.0f);
                    if (s) v = -v;
                    t[i] = v;
                    continue;
                } else if (e == 15u && m == 7u) {
                    u = 0x7fc00000u;
                } else {
                    u = s | ((e + 120u) << 23) | (m << 20);
                }
                std::memcpy(&t[i], &u, sizeof(float));
            }
        }
    } lut;
    return lut.t;
}

inline float ct_ue8m0_ceil(float raw) {
    if (raw < 1.17549435e-38f) raw = 1.17549435e-38f;
    uint32_t bits;
    std::memcpy(&bits, &raw, sizeof bits);
    uint32_t e = (bits + 0x7fffffu) & 0x7f800000u;
    if (e > 0x7f000000u) e = 0x7f000000u;
    float f;
    std::memcpy(&f, &e, sizeof f);
    return f;
}

inline float ct_quant_dequant_e4m3_host(float x, float sc, float inv) {
    float c = x * inv;
    if (c > 448.0f) c = 448.0f;
    if (c < -448.0f) c = -448.0f;
    const float ac = std::fabs(c);
    const float sgn = c < 0.0f ? -1.0f : 1.0f;
    if (ac < 1.0f / 1024.0f) return 0.0f;
    if (ac < 1.0f / 64.0f) {
        const float q = std::nearbyint(ac * 512.0f) * (1.0f / 512.0f);
        return sgn * q * sc;
    }
    uint32_t bits;
    std::memcpy(&bits, &ac, sizeof bits);
    const uint32_t rounded = (bits + 0x7ffffu + ((bits >> 20) & 1u)) & 0xfff00000u;
    float q;
    std::memcpy(&q, &rounded, sizeof q);
    return sgn * q * sc;
}

inline void ct_decode_e4m3_act(const uint8_t* aq, const float* as, int n_embd, int a_group,
                               float* dst) {
    const float* lut = ct_e4m3_lut();
    const int n_groups = n_embd / a_group;
    for (int g = 0; g < n_groups; ++g) {
        const float sc = as[g];
        const int base = g * a_group;
        for (int i = 0; i < a_group; ++i)
            dst[base + i] = lut[aq[base + i]] * sc;
    }
}

/* AVX2+FMA MXFP4 dot product: 32 E2M1 nibbles (16 B) + 1 E8M0 scale per group against pre-scaled
 * f32 activations. Uses 1-cycle vpshufb 2x signed int8 LUT {0,1,2,3,4,6,8,12,0,-1,-2,-3,-4,-6,-8,-12}
 * and folds the 0.5 factor into the per-32 E8M0 scale. */
template <int R>
__attribute__((target("avx2,fma"))) inline void dot_mx4_rows_avx2(
    const uint8_t* w, const uint8_t* ws, int ng, const float* const* af, float* out) {
    const __m128i lut2x = _mm_setr_epi8(0, 1, 2, 3, 4, 6, 8, 12,
                                        0, -1, -2, -3, -4, -6, -8, -12);
    const __m128i mask0f = _mm_set1_epi8(0x0f);
    __m256 acc[R];
    for (int r = 0; r < R; ++r) acc[r] = _mm256_setzero_ps();
    for (int g = 0; g < ng; ++g) {
        if (g + 8 < ng) _mm_prefetch((const char*)(w + (size_t)g * 16 + 128), _MM_HINT_T0);
        const __m128i raw = _mm_loadu_si128((const __m128i*)(w + (size_t)g * 16));
        const __m128i lo  = _mm_and_si128(raw, mask0f);
        const __m128i hi  = _mm_and_si128(_mm_srli_epi16(raw, 4), mask0f);
        const __m128i q0  = _mm_shuffle_epi8(lut2x, _mm_unpacklo_epi8(lo, hi));
        const __m128i q1  = _mm_shuffle_epi8(lut2x, _mm_unpackhi_epi8(lo, hi));
        const __m256 w0 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q0));
        const __m256 w1 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(q0, 8)));
        const __m256 w2 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q1));
        const __m256 w3 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(q1, 8)));
        const __m256 sc = _mm256_set1_ps(0.5f * ct_e8m0_to_f32(ws[g]));
        const int off = g * 32;
        for (int r = 0; r < R; ++r) {
            const float* ap = af[r] + off;
            __m256 b = _mm256_mul_ps(w0, _mm256_loadu_ps(ap));
            b = _mm256_fmadd_ps(w1, _mm256_loadu_ps(ap + 8), b);
            b = _mm256_fmadd_ps(w2, _mm256_loadu_ps(ap + 16), b);
            b = _mm256_fmadd_ps(w3, _mm256_loadu_ps(ap + 24), b);
            acc[r] = _mm256_fmadd_ps(b, sc, acc[r]);
        }
    }
    for (int r = 0; r < R; ++r) out[r] = hsum_256(acc[r]);
}

__attribute__((target("avx2,fma"))) void dot_mx4_any_avx2(
    const uint8_t* w, const uint8_t* ws, int ng, const float* const* af, int nr, float* out) {
    int r = 0;
    for (; r + 4 <= nr; r += 4) dot_mx4_rows_avx2<4>(w, ws, ng, af + r, out + r);
    switch (nr - r) {
    case 3: dot_mx4_rows_avx2<3>(w, ws, ng, af + r, out + r); break;
    case 2: dot_mx4_rows_avx2<2>(w, ws, ng, af + r, out + r); break;
    case 1: dot_mx4_rows_avx2<1>(w, ws, ng, af + r, out + r); break;
    default: break;
    }
}

/* AVX2+FMA MXFP8 dot product: 32 E4M3 bytes + 1 E8M0 scale per group against pre-scaled f32
 * activations. Pure AVX2 bit-twiddle E4M3 -> F32 (handles normals + subnormals, no gather). */
__attribute__((target("avx2,fma"))) inline __m256 ct_e4m3_8_to_f32_avx2(__m128i b8) {
    const __m256i x    = _mm256_cvtepu8_epi32(b8);
    const __m256i sign = _mm256_slli_epi32(_mm256_and_si256(x, _mm256_set1_epi32(0x80)), 24);
    const __m256i abs7 = _mm256_and_si256(x, _mm256_set1_epi32(0x7f));
    const __m256i exp4 = _mm256_srli_epi32(abs7, 3);
    const __m256i norm_bits = _mm256_or_si256(
        sign, _mm256_slli_epi32(_mm256_add_epi32(abs7, _mm256_set1_epi32(120 << 3)), 20));
    const __m256i is_sub = _mm256_cmpeq_epi32(exp4, _mm256_setzero_si256());
    const __m256 norm_f = _mm256_castsi256_ps(norm_bits);
    const __m256 sub_mag = _mm256_mul_ps(_mm256_cvtepi32_ps(abs7), _mm256_set1_ps(1.0f / 512.0f));
    const __m256 sub_f = _mm256_or_ps(_mm256_castsi256_ps(sign), sub_mag);
    return _mm256_blendv_ps(norm_f, sub_f, _mm256_castsi256_ps(is_sub));
}

template <int R>
__attribute__((target("avx2,fma"))) inline void dot_mx8_rows_avx2(
    const uint8_t* w, const uint8_t* ws, int ng, const float* const* af, float* out) {
    __m256 acc[R];
    for (int r = 0; r < R; ++r) acc[r] = _mm256_setzero_ps();
    for (int g = 0; g < ng; ++g) {
        const uint8_t* wp = w + (size_t)g * 32;
        if (g + 4 < ng) _mm_prefetch((const char*)(wp + 128), _MM_HINT_T0);
        const __m256 w0 = ct_e4m3_8_to_f32_avx2(_mm_loadl_epi64((const __m128i*)(wp + 0)));
        const __m256 w1 = ct_e4m3_8_to_f32_avx2(_mm_loadl_epi64((const __m128i*)(wp + 8)));
        const __m256 w2 = ct_e4m3_8_to_f32_avx2(_mm_loadl_epi64((const __m128i*)(wp + 16)));
        const __m256 w3 = ct_e4m3_8_to_f32_avx2(_mm_loadl_epi64((const __m128i*)(wp + 24)));
        const __m256 sc = _mm256_set1_ps(ct_e8m0_to_f32(ws[g]));
        const int off = g * 32;
        for (int r = 0; r < R; ++r) {
            const float* ap = af[r] + off;
            __m256 b = _mm256_mul_ps(w0, _mm256_loadu_ps(ap));
            b = _mm256_fmadd_ps(w1, _mm256_loadu_ps(ap + 8), b);
            b = _mm256_fmadd_ps(w2, _mm256_loadu_ps(ap + 16), b);
            b = _mm256_fmadd_ps(w3, _mm256_loadu_ps(ap + 24), b);
            acc[r] = _mm256_fmadd_ps(b, sc, acc[r]);
        }
    }
    for (int r = 0; r < R; ++r) out[r] = hsum_256(acc[r]);
}

__attribute__((target("avx2,fma"))) void dot_mx8_any_avx2(
    const uint8_t* w, const uint8_t* ws, int ng, const float* const* af, int nr, float* out) {
    int r = 0;
    for (; r + 4 <= nr; r += 4) dot_mx8_rows_avx2<4>(w, ws, ng, af + r, out + r);
    switch (nr - r) {
    case 3: dot_mx8_rows_avx2<3>(w, ws, ng, af + r, out + r); break;
    case 2: dot_mx8_rows_avx2<2>(w, ws, ng, af + r, out + r); break;
    case 1: dot_mx8_rows_avx2<1>(w, ws, ng, af + r, out + r); break;
    default: break;
    }
}

/* 4-output-row simultaneous AVX2+FMA MXFP4 dot product for R=1 (single-token decode):
 * loads 32 activation floats ONCE from L1 and drives 4 independent weight streams + software
 * prefetch to saturate quad-channel DDR4 bandwidth. */
__attribute__((target("avx2,fma"), always_inline)) inline __m256 ct_mx4_step_avx2(
    const uint8_t* wp, uint8_t sbyte, __m128i lut2x, __m128i mask0f,
    __m256 a0, __m256 a1, __m256 a2, __m256 a3, __m256 acc) {
    const __m128i raw = _mm_loadu_si128((const __m128i*)wp);
    const __m128i lo  = _mm_and_si128(raw, mask0f);
    const __m128i hi  = _mm_and_si128(_mm_srli_epi16(raw, 4), mask0f);
    const __m128i q0  = _mm_shuffle_epi8(lut2x, _mm_unpacklo_epi8(lo, hi));
    const __m128i q1  = _mm_shuffle_epi8(lut2x, _mm_unpackhi_epi8(lo, hi));
    const __m256 f0 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q0));
    const __m256 f1 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(q0, 8)));
    const __m256 f2 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q1));
    const __m256 f3 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(q1, 8)));
    const __m256 sc = _mm256_set1_ps(0.5f * ct_e8m0_to_f32(sbyte));
    __m256 b = _mm256_mul_ps(f0, a0);
    b = _mm256_fmadd_ps(f1, a1, b);
    b = _mm256_fmadd_ps(f2, a2, b);
    b = _mm256_fmadd_ps(f3, a3, b);
    return _mm256_fmadd_ps(b, sc, acc);
}

__attribute__((target("avx2,fma"))) inline void dot_mx4_4cols_r1_avx2(
    const uint8_t* w0, const uint8_t* ws0,
    const uint8_t* w1, const uint8_t* ws1,
    const uint8_t* w2, const uint8_t* ws2,
    const uint8_t* w3, const uint8_t* ws3,
    int ng, const float* af, float out4[4]) {
    const __m128i lut2x = _mm_setr_epi8(0, 1, 2, 3, 4, 6, 8, 12,
                                        0, -1, -2, -3, -4, -6, -8, -12);
    const __m128i mask0f = _mm_set1_epi8(0x0f);
    __m256 acc0 = _mm256_setzero_ps();
    __m256 acc1 = _mm256_setzero_ps();
    __m256 acc2 = _mm256_setzero_ps();
    __m256 acc3 = _mm256_setzero_ps();
    for (int g = 0; g < ng; ++g) {
        const size_t goff = (size_t)g * 16;
        if (g + 8 < ng) {
            _mm_prefetch((const char*)(w0 + goff + 128), _MM_HINT_T0);
            _mm_prefetch((const char*)(w1 + goff + 128), _MM_HINT_T0);
            _mm_prefetch((const char*)(w2 + goff + 128), _MM_HINT_T0);
            _mm_prefetch((const char*)(w3 + goff + 128), _MM_HINT_T0);
        }
        const float* ap = af + g * 32;
        const __m256 a0 = _mm256_loadu_ps(ap);
        const __m256 a1 = _mm256_loadu_ps(ap + 8);
        const __m256 a2 = _mm256_loadu_ps(ap + 16);
        const __m256 a3 = _mm256_loadu_ps(ap + 24);
        acc0 = ct_mx4_step_avx2(w0 + goff, ws0[g], lut2x, mask0f, a0, a1, a2, a3, acc0);
        acc1 = ct_mx4_step_avx2(w1 + goff, ws1[g], lut2x, mask0f, a0, a1, a2, a3, acc1);
        acc2 = ct_mx4_step_avx2(w2 + goff, ws2[g], lut2x, mask0f, a0, a1, a2, a3, acc2);
        acc3 = ct_mx4_step_avx2(w3 + goff, ws3[g], lut2x, mask0f, a0, a1, a2, a3, acc3);
    }
    out4[0] = hsum_256(acc0);
    out4[1] = hsum_256(acc1);
    out4[2] = hsum_256(acc2);
    out4[3] = hsum_256(acc3);
}

__attribute__((target("avx2,fma"), always_inline)) inline __m256 ct_mx8_step_avx2(
    const uint8_t* wp, uint8_t sbyte,
    __m256 a0, __m256 a1, __m256 a2, __m256 a3, __m256 acc) {
    const __m256 f0 = ct_e4m3_8_to_f32_avx2(_mm_loadl_epi64((const __m128i*)(wp + 0)));
    const __m256 f1 = ct_e4m3_8_to_f32_avx2(_mm_loadl_epi64((const __m128i*)(wp + 8)));
    const __m256 f2 = ct_e4m3_8_to_f32_avx2(_mm_loadl_epi64((const __m128i*)(wp + 16)));
    const __m256 f3 = ct_e4m3_8_to_f32_avx2(_mm_loadl_epi64((const __m128i*)(wp + 24)));
    const __m256 sc = _mm256_set1_ps(ct_e8m0_to_f32(sbyte));
    __m256 b = _mm256_mul_ps(f0, a0);
    b = _mm256_fmadd_ps(f1, a1, b);
    b = _mm256_fmadd_ps(f2, a2, b);
    b = _mm256_fmadd_ps(f3, a3, b);
    return _mm256_fmadd_ps(b, sc, acc);
}

/* 4-output-row simultaneous AVX2+FMA MXFP8 dot product for R=1. */
__attribute__((target("avx2,fma"))) inline void dot_mx8_4cols_r1_avx2(
    const uint8_t* w0, const uint8_t* ws0,
    const uint8_t* w1, const uint8_t* ws1,
    const uint8_t* w2, const uint8_t* ws2,
    const uint8_t* w3, const uint8_t* ws3,
    int ng, const float* af, float out4[4]) {
    __m256 acc0 = _mm256_setzero_ps();
    __m256 acc1 = _mm256_setzero_ps();
    __m256 acc2 = _mm256_setzero_ps();
    __m256 acc3 = _mm256_setzero_ps();
    for (int g = 0; g < ng; ++g) {
        const size_t goff = (size_t)g * 32;
        if (g + 4 < ng) {
            _mm_prefetch((const char*)(w0 + goff + 128), _MM_HINT_T0);
            _mm_prefetch((const char*)(w1 + goff + 128), _MM_HINT_T0);
            _mm_prefetch((const char*)(w2 + goff + 128), _MM_HINT_T0);
            _mm_prefetch((const char*)(w3 + goff + 128), _MM_HINT_T0);
        }
        const float* ap = af + g * 32;
        const __m256 a0 = _mm256_loadu_ps(ap);
        const __m256 a1 = _mm256_loadu_ps(ap + 8);
        const __m256 a2 = _mm256_loadu_ps(ap + 16);
        const __m256 a3 = _mm256_loadu_ps(ap + 24);
        acc0 = ct_mx8_step_avx2(w0 + goff, ws0[g], a0, a1, a2, a3, acc0);
        acc1 = ct_mx8_step_avx2(w1 + goff, ws1[g], a0, a1, a2, a3, acc1);
        acc2 = ct_mx8_step_avx2(w2 + goff, ws2[g], a0, a1, a2, a3, acc2);
        acc3 = ct_mx8_step_avx2(w3 + goff, ws3[g], a0, a1, a2, a3, acc3);
    }
    out4[0] = hsum_256(acc0);
    out4[1] = hsum_256(acc1);
    out4[2] = hsum_256(acc2);
    out4[3] = hsum_256(acc3);
}

struct CtGroupRegistry {
    std::mutex mu;
    std::unordered_map<const void*, std::weak_ptr<std::atomic<int>>> map;
};
CtGroupRegistry& ct_groups() {
    static auto* reg = new CtGroupRegistry();
    return *reg;
}

}  // namespace

int ct_isa() {
    static const int isa = [] {
        const bool v512 = __builtin_cpu_supports("avx512f") && __builtin_cpu_supports("avx512bw") &&
                          __builtin_cpu_supports("avx512vnni");
        const bool avx2_fma = __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma");
        unsigned a0 = 0, b0 = 0, c0 = 0, d0 = 0;
        const bool has_7_1 = __get_cpuid_count(7, 0, &a0, &b0, &c0, &d0) && a0 >= 1u;
        unsigned a = 0, b = 0, c = 0, d = 0;
        const bool v256 = avx2_fma &&
                          has_7_1 && __get_cpuid_count(7, 1, &a, &b, &c, &d) && ((a >> 4) & 1u);
        const char* want = std::getenv("RADIANCE_CPU_TAIL_ISA");
        if (want && std::strcmp(want, "avx2fma") == 0) return avx2_fma ? 1 : 0;
        if (want && std::strcmp(want, "avx2") == 0) return v256 ? 2 : (avx2_fma ? 1 : 0);
        if (want && std::strcmp(want, "avx512") == 0) return v512 ? 3 : 0;
        return v512 ? 3 : v256 ? 2 : avx2_fma ? 1 : 0;
    }();
    return isa;
}

std::vector<int> ct_parse_cpulist(const std::string& s) {
    std::vector<int> out;
    size_t i = 0;
    while (i < s.size()) {
        while (i < s.size() && (s[i] == ',' || s[i] == ' ' || s[i] == '\n')) ++i;
        if (i >= s.size() || s[i] < '0' || s[i] > '9') break;
        long lo = 0;
        while (i < s.size() && s[i] >= '0' && s[i] <= '9') lo = lo * 10 + (s[i++] - '0');
        long hi = lo;
        if (i < s.size() && s[i] == '-') {
            ++i;
            hi = 0;
            while (i < s.size() && s[i] >= '0' && s[i] <= '9') hi = hi * 10 + (s[i++] - '0');
        }
        if (hi < lo || hi >= CPU_SETSIZE) break;
        for (long c = lo; c <= hi; ++c) out.push_back((int)c);
    }
    return out;
}

int ct_worker_cpu_list(const std::vector<int>& cpus, int rank, int nthr, int id) {
    if (rank < 0 || nthr <= 0 || id < 0 || id >= nthr) return -1;
    const int64_t k = (int64_t)rank * nthr + id;
    return k < (int64_t)cpus.size() ? cpus[(size_t)k] : -1;
}

namespace {
/* A hybrid Intel host lists its core types under /sys/devices/cpu_core (P) and cpu_atom (E). The
 * tail's workers go on one type (RADIANCE_CPU_TAIL_CORES=e, the default, or p), the engine's own
 * host threads keep the other; empty on a host with one core type. */
std::vector<int> ct_hybrid_cpus() {
    auto rd = [](const char* p) {
        std::ifstream f(p);
        std::string s;
        std::getline(f, s);
        return ct_parse_cpulist(s);
    };
    const std::vector<int> pc = rd("/sys/devices/cpu_core/cpus");
    const std::vector<int> ec = rd("/sys/devices/cpu_atom/cpus");
    if (pc.empty() || ec.empty()) return {};
    const char* want = std::getenv("RADIANCE_CPU_TAIL_CORES");
    return want && (want[0] == 'p' || want[0] == 'P') ? pc : ec;
}
}  // namespace

int ct_worker_cpu(int rank, int nthr, int id, int base, int ncpus) {
    if (rank < 0 || nthr <= 0 || id < 0 || id >= nthr) return -1;
    int64_t cpu;
    if (base >= 0) {
        cpu = (int64_t)base + (int64_t)rank * nthr + id;
    } else if (nthr <= 8) {
        /* Rank r's workers on the top cores of CCD r (cpus 8r .. 8r+7), leaving the bottom ones. */
        cpu = (int64_t)rank * 8 + (8 - nthr) + id;
    } else {
        /* Beyond 8 threads per rank, stride by `nthr` so ranks never go negative or overlap. */
        cpu = (int64_t)rank * nthr + id;
    }
    if (cpu < 0 || cpu >= CPU_SETSIZE) return -1;
    if (ncpus > 0 && cpu >= ncpus) return -1;
    return (int)cpu;
}

unsigned long long ct_watchdog_ticks(int watchdog_ms, int wall_khz, unsigned long long* eff_khz) {
    const unsigned long long khz = wall_khz > 0 ? (unsigned long long)wall_khz : 100000ull;
    const unsigned long long ms = (unsigned long long)std::clamp(watchdog_ms, 1, 5000);
    if (eff_khz) *eff_khz = khz;
    return ms * khz;
}

std::shared_ptr<std::atomic<int>> ct_group_dead_acquire(const void* key) {
    if (!key) return std::make_shared<std::atomic<int>>(0);
    auto& g = ct_groups();
    std::lock_guard<std::mutex> lk(g.mu);
    auto& wp = g.map[key];
    if (auto sp = wp.lock()) return sp;
    auto sp = std::make_shared<std::atomic<int>>(0);
    wp = sp;
    return sp;
}

void ct_group_dead_release(const void* key, std::shared_ptr<std::atomic<int>>& sp) {
    if (!key) { sp.reset(); return; }
    auto& g = ct_groups();
    std::lock_guard<std::mutex> lk(g.mu);
    sp.reset();
    auto it = g.map.find(key);
    if (it != g.map.end() && it->second.expired()) g.map.erase(it);
}

void ct_stop_workers(CtState& x) {
    x.stop.store(true, std::memory_order_seq_cst);
    x.kick.fetch_add(1, std::memory_order_seq_cst);
    futex_wake_all(&x.kick);
    /* Thread 0 sets `go_stop`, increments `go`, and wakes helper threads before returning so
     * helpers cannot deadlock at a barrier on an in-flight layer or stall for 1 s in futex_wait. */
    for (auto& t : x.thr)
        if (t.joinable()) t.join();
    x.thr.clear();
}

/* The pool's main loop; `id` 0 waits for the mailbox. */
void ct_worker(CtState& x, int id) {
    char nm[16];
    std::snprintf(nm, sizeof nm, "rad-ct%d.%d", x.rank, id);
    pthread_setname_np(pthread_self(), nm);
    {
        const int base = env_int("RADIANCE_CPU_TAIL_CPU0", -1);
        const long ncpu_l = sysconf(_SC_NPROCESSORS_ONLN);
        const int ncpus = ncpu_l > 0 ? (int)std::min<long>(ncpu_l, INT_MAX) : 0;
        static const std::vector<int> hybrid = ct_hybrid_cpus();
        static const std::vector<std::vector<int>> l3_groups = ct_discover_l3_groups(ncpus > 0 ? ncpus : 256);
        bool pinned_multi = false;
        if (base < 0 && hybrid.empty() && l3_groups.size() >= 2 && ncpus > 0) {
            std::vector<int> allowed;
            allowed.reserve((size_t)ncpus);
            for (int c = 0; c < ncpus; ++c) allowed.push_back(c);
            const auto plan = ct_plan_l3_worker_groups(x.nthr, 0, l3_groups, allowed);
            if ((size_t)id < plan.size() && !plan[(size_t)id].empty()) {
                cpu_set_t s;
                CPU_ZERO(&s);
                for (int c : plan[(size_t)id]) {
                    if (c >= 0 && c < CPU_SETSIZE) CPU_SET(c, &s);
                }
                pthread_setaffinity_np(pthread_self(), sizeof s, &s);
                pinned_multi = true;
            }
        }
        if (!pinned_multi) {
            const int cpu = base < 0 && !hybrid.empty()
                                ? ct_worker_cpu_list(hybrid, x.rank, x.nthr, id)
                                : ct_worker_cpu(x.rank, x.nthr, id, base, ncpus);
            if (cpu >= 0) {
                cpu_set_t s;
                CPU_ZERO(&s);
                CPU_SET(cpu, &s);
                pthread_setaffinity_np(pthread_self(), sizeof s, &s);
            }
        }
    }
    uint32_t last = 0;
    const int isa = ct_isa();
    auto wake_helpers_stop = [&] {
        x.go_stop.store(true, std::memory_order_release);
        x.go.fetch_add(1, std::memory_order_seq_cst);
        futex_wake_all(&x.go);
    };
    for (;;) {
        uint32_t seq = 0;
        uint64_t t0 = 0;
        if (id == 0) {
            if (x.stop.load(std::memory_order_acquire)) { wake_helpers_stop(); return; }
            CtBox* b = x.box;
            auto load_seq = [&] { return __atomic_load_n(&b->seq, __ATOMIC_ACQUIRE); };
            auto idle = [&] {
                if (!x.eng_idle.load(std::memory_order_acquire)) return;
                const uint64_t since = x.idle_since_ns.load(std::memory_order_acquire);
                const uint64_t now = rad_mono_ns();
                if (now < since || now - since < x.idle_ns) return;
                /* Asleep until a step is issued; the 1 s timeout only re-checks the mailbox. */
                x.t0_sleeping.store(1);
                bool slept = false;
                for (;;) {
                    const uint32_t k = x.kick.load();
                    if (!x.eng_idle.load() || load_seq() != last || x.stop.load()) break;
                    slept = true;
                    futex_wait(&x.kick, k, 1000);
                }
                x.t0_sleeping.store(0);
                if (slept) {
                    ++x.t0_sleeps;
                    if (load_seq() != last) ++x.t0_late;
                }
            };
            if (x.last_expert_hint != 0 && x.last_expert_hint_bytes > 0 && load_seq() == last) {
                /* Zen-5 safe volatile prefetch of next expert's weights while waiting on mailbox;
                 * polls live `b->seq != last` every 4 KiB so arrival aborts immediately. */
                (void)ct_prefetch_until_seq(reinterpret_cast<const void*>(x.last_expert_hint),
                                            std::min<size_t>(x.last_expert_hint_bytes, 65536u),
                                            &b->seq, last);
                x.last_expert_hint = 0;
            }
            if (!ct_wait(&b->seq, [&] { return load_seq() != last; }, idle, x.stop)) {
                wake_helpers_stop();
                return;
            }
            if (x.stop.load(std::memory_order_acquire)) { wake_helpers_stop(); return; }
            t0 = rad_mono_ns();
            seq = load_seq();
            /* The layer's work. */
            x.n_jobs = std::clamp<int>((int)b->n_jobs, 0, kCtMaxJobs);
            x.rows = std::clamp<int>((int)b->rows, 0, kCtMaxRows);
            x.top_k = b->top_k; x.layer = b->layer;
            x.n_embd = std::clamp<int>((int)b->n_embd, 0, kCtMaxEmbd);
            x.kind = b->kind;
            x.relu2_limit = b->relu2_limit > 0.f ? b->relu2_limit : 16.0f;
            x.relu2_round = b->relu2_round;
            x.ue8m0 = b->ue8m0;
            x.a_group = (b->a_group == 32) ? 32 : (b->a_group == 256 ? 256 : 128);
            const CtLayer& L = x.layers[(size_t)std::clamp(x.layer, 0, kCtMaxLayers - 1)];
            x.wq[0] = L.wq[0]; x.wq[1] = L.wq[1]; x.wmax = L.wmax;
            const bool is_mx = (x.kind == kCtKindMxFp4Relu2 || x.kind == kCtKindMxFp8Relu2);
            int ti = 0, ia = 0, ic = 0;
            for (int j = 0; j < x.n_jobs; ++j) {
                x.jobs[j] = b->jobs[j];
                const CtJob& jb = x.jobs[j];
                x.job_ti[j] = ti;
                x.item0[0][j] = ia;
                x.item0[2][j] = ic;
                const int64_t up_rows = is_mx ? x.wq[jb.cls & 1] : (2 * x.wq[jb.cls & 1]);
                ia += is_mx ? (int)((up_rows + kGuChunk - 1) / kGuChunk)
                            : (int)ct_tail_item_count(up_rows, kGuChunk, 2);
                const int dn_chunk = is_mx ? 16 : kDnChunk;
                ic += is_mx ? ((x.n_embd + dn_chunk - 1) / dn_chunk)
                            : (int)ct_tail_item_count(x.n_embd, dn_chunk, 2);
                for (int i = 0; i < jb.n && ti < kCtMaxSlots; ++i) {
                    const int row = jb.row0 + i;
                    if (row < 0 || row >= kCtMaxSlots) continue;
                    x.ti_row[ti] = row;
                    x.ti_job[ti] = j;
                    x.ti_tok[ti] = std::clamp(b->slot[row] / std::max(1, x.top_k), 0,
                                              std::max(0, x.rows - 1));
                    ++ti;
                }
            }
            x.job_ti[x.n_jobs] = ti;
            x.item0[0][x.n_jobs] = ia;
            x.item0[2][x.n_jobs] = ic;
            x.n_tail = ti;
            /* The activation rows, once. */
            const int nas = x.n_embd / x.a_group;
            if (is_mx) {
                for (int r = 0; r < x.rows; ++r) {
                    ct_decode_e4m3_act((const uint8_t*)(b->aq + (size_t)r * x.n_embd),
                                       b->as + (size_t)r * nas, x.n_embd, x.a_group,
                                       x.a_f32.data() + (size_t)r * kCtMaxEmbd);
                }
            } else {
                for (int r = 0; r < x.rows; ++r) {
                    prep_sel(isa, b->aq + (size_t)r * x.n_embd, x.n_embd,
                             x.a_q.data() + (size_t)r * kCtMaxEmbd,
                             x.a_bias.data() + (size_t)r * (kCtMaxEmbd / 8));
                    for (int s = 0; s < nas; ++s)
                        x.a_sc[(size_t)r * (kCtMaxEmbd / 128) + s] = b->as[(size_t)r * nas + s];
                }
            }
            x.n_items[0] = ia; x.n_items[1] = ti; x.n_items[2] = ic;
            for (int p = 0; p < 3; ++p) x.base[p] = x.items[p].v.load(std::memory_order_relaxed);
            /* Apply online ABBA hybrid P+E worker count for this layer (CtHybridTuner). */
            x.active_nthr = std::clamp(x.hybrid_tuner.active_workers(), 1, x.nthr);
            x.bar_base = x.bar.load(std::memory_order_relaxed);
            /* The test hook: one late answer, which the merge must survive. */
            if (x.stall_layer >= 0 && !x.stalled && x.rank == 0 && x.layer == x.stall_layer &&
                x.n_layers >= x.stall_after) {
                x.stalled = true;
                RAD_WARN("rank %d: cpu tail TEST STALL (RADIANCE_CPU_TAIL_TEST_STALL): the workers "
                         "sleep %d ms at layer %d, mailbox %u", x.rank, x.stall_ms, x.layer, seq);
                std::this_thread::sleep_for(std::chrono::milliseconds(x.stall_ms));
            }
            x.last_go_ns.store(rad_mono_ns(), std::memory_order_release);
            x.go.store(seq, std::memory_order_seq_cst);
            if (x.sleepers.load(std::memory_order_seq_cst) > 0) futex_wake_all(&x.go);
        } else {
            auto idle = [&] {
                const uint64_t now = rad_mono_ns();
                const uint64_t last_go = x.last_go_ns.load(std::memory_order_acquire);
                if (now < last_go || now - last_go < x.idle_ns) return;
                x.sleepers.fetch_add(1, std::memory_order_seq_cst);
                while (x.go.load(std::memory_order_seq_cst) == last)
                    futex_wait(&x.go, last, 1000);
                x.sleepers.fetch_sub(1, std::memory_order_seq_cst);
            };
            if (!ct_wait(&x.go, [&] { return x.go.load(std::memory_order_acquire) != last; }, idle,
                         x.go_stop))
                return;
            if (x.go_stop.load(std::memory_order_acquire)) return;
            seq = x.go.load(std::memory_order_acquire);
        }
        last = seq;
        const int n_thr = x.active_nthr;
        /* Helpers beyond the ABBA-chosen active worker count stay parked until the next layer. */
        if (id >= n_thr) continue;
        uint64_t bar_cur = x.bar_base;
        auto barrier = [&] {
            bar_cur += (uint64_t)n_thr;
            x.bar.fetch_add(1, std::memory_order_acq_rel);
            while (x.bar.load(std::memory_order_acquire) < bar_cur) _mm_pause();
        };
        const int64_t wmax = x.wmax;
        const int n_embd = x.n_embd;
        const int ash = x.a_group == 256 ? 1 : 0;
        const bool is_mx = (x.kind == kCtKindMxFp4Relu2 || x.kind == kCtKindMxFp8Relu2);
        const bool is_mx8 = (x.kind == kCtKindMxFp8Relu2);

        if (is_mx) {
            /* Fused Phase A+B (MXFP4/MXFP8): statically partitioned 32-column groups across all
             * n_thr threads (ZERO atomic contention, ZERO gbuf DRAM traffic, ZERO Phase B barrier).
             * Each 32-col group computes up-proj -> relu2_clamped -> per-32 E4M3/UE8M0 quant-dequant
             * directly in L1 registers and writes q_f32[ti][b0..b0+31]. */
            const int ng_in = n_embd / 32;
            const int64_t row_bytes_1 = is_mx8 ? n_embd : (n_embd / 2);
            const float limit = x.relu2_limit;
            const float inv_limit = 1.0f / limit;
            const int r2_round = x.relu2_round;
            const int ue8m0 = x.ue8m0;
            const int64_t tot_a = x.n_items[0];
            const int64_t a_lo = (tot_a * id) / n_thr;
            const int64_t a_hi = (tot_a * (id + 1)) / n_thr;
            int j_a = 0;
            for (int64_t k = a_lo; k < a_hi; ++k) {
                while (j_a + 1 < x.n_jobs && x.item0[0][j_a + 1] <= k) ++j_a;
                const CtJob& jb = x.jobs[j_a];
                const int64_t n0 = (k - x.item0[0][j_a]) * 32;
                const int nr = x.job_ti[j_a + 1] - x.job_ti[j_a];
                const float* af[kCtMaxSlots];
                for (int r = 0; r < nr; ++r) {
                    const int t = x.ti_tok[x.job_ti[j_a] + r];
                    af[r] = x.a_f32.data() + (size_t)t * kCtMaxEmbd;
                }
                const uint8_t* W = (const uint8_t*)(uintptr_t)jb.gu;
                const uint8_t* S = (const uint8_t*)(uintptr_t)jb.gus;
                if (nr == 1) {
                    float vals[32];
                    float am = 0.0f;
                    for (int c = 0; c < 32; c += 4) {
                        const int64_t n = n0 + c;
                        float out4[4];
                        if (is_mx8)
                            dot_mx8_4cols_r1_avx2(
                                W + (n + 0) * row_bytes_1, S + (n + 0) * ng_in,
                                W + (n + 1) * row_bytes_1, S + (n + 1) * ng_in,
                                W + (n + 2) * row_bytes_1, S + (n + 2) * ng_in,
                                W + (n + 3) * row_bytes_1, S + (n + 3) * ng_in,
                                ng_in, af[0], out4);
                        else
                            dot_mx4_4cols_r1_avx2(
                                W + (n + 0) * row_bytes_1, S + (n + 0) * ng_in,
                                W + (n + 1) * row_bytes_1, S + (n + 1) * ng_in,
                                W + (n + 2) * row_bytes_1, S + (n + 2) * ng_in,
                                W + (n + 3) * row_bytes_1, S + (n + 3) * ng_in,
                                ng_in, af[0], out4);
                        for (int q = 0; q < 4; ++q) {
                            const float v = bfr(out4[q]);
                            float rv = 0.0f;
                            if (v > 0.0f) {
                                float tv = limit * std::tanh(v * inv_limit);
                                if (r2_round) tv = bfr(tv);
                                rv = tv * tv;
                            }
                            vals[c + q] = rv;
                            if (rv > am) am = rv;
                        }
                    }
                    const float raw_sc = am > 0.0f ? am * (1.0f / 448.0f) : 1.0f;
                    const float sc = (ue8m0 && am > 0.0f) ? ct_ue8m0_ceil(raw_sc) : raw_sc;
                    const float inv = 1.0f / sc;
                    float* dst = x.q_f32.data() + (size_t)x.job_ti[j_a] * kCtMaxFf + n0;
                    for (int i = 0; i < 32; ++i)
                        dst[i] = ct_quant_dequant_e4m3_host(vals[i], sc, inv);
                } else {
                    float vals[kCtMaxRows][32];
                    float am[kCtMaxRows];
                    for (int r = 0; r < nr; ++r) am[r] = 0.0f;
                    float out[kCtMaxSlots];
                    for (int c = 0; c < 32; ++c) {
                        const int64_t n = n0 + c;
                        if (is_mx8)
                            dot_mx8_any_avx2(W + n * row_bytes_1, S + n * ng_in, ng_in, af, nr, out);
                        else
                            dot_mx4_any_avx2(W + n * row_bytes_1, S + n * ng_in, ng_in, af, nr, out);
                        for (int r = 0; r < nr; ++r) {
                            const float v = bfr(out[r]);
                            float rv = 0.0f;
                            if (v > 0.0f) {
                                float tv = limit * std::tanh(v * inv_limit);
                                if (r2_round) tv = bfr(tv);
                                rv = tv * tv;
                            }
                            vals[r][c] = rv;
                            if (rv > am[r]) am[r] = rv;
                        }
                    }
                    for (int r = 0; r < nr; ++r) {
                        const float raw_sc = am[r] > 0.0f ? am[r] * (1.0f / 448.0f) : 1.0f;
                        const float sc = (ue8m0 && am[r] > 0.0f) ? ct_ue8m0_ceil(raw_sc) : raw_sc;
                        const float inv = 1.0f / sc;
                        float* dst = x.q_f32.data() + (size_t)(x.job_ti[j_a] + r) * kCtMaxFf + n0;
                        for (int i = 0; i < 32; ++i)
                            dst[i] = ct_quant_dequant_e4m3_host(vals[r][i], sc, inv);
                    }
                }
            }
            barrier();

            /* Phase C (MXFP4/MXFP8): down-proj statically partitioned across all n_thr threads,
             * 4 output rows simultaneously for R=1. */
            const int64_t tot_c = x.n_items[2];
            const int64_t c_lo = (tot_c * id) / n_thr;
            const int64_t c_hi = (tot_c * (id + 1)) / n_thr;
            int j_c = 0;
            for (int64_t k = c_lo; k < c_hi; ++k) {
                while (j_c + 1 < x.n_jobs && x.item0[2][j_c + 1] <= k) ++j_c;
                const CtJob& jb = x.jobs[j_c];
                const int64_t fc = x.wq[jb.cls & 1];
                const int ng_ff = (int)(fc / 32);
                const int64_t row_bytes_2 = is_mx8 ? fc : (fc / 2);
                const int64_t n0 = (k - x.item0[2][j_c]) * 16;
                const int64_t n1 = std::min<int64_t>(n0 + 16, n_embd);
                const int nr = x.job_ti[j_c + 1] - x.job_ti[j_c];
                const float* af[kCtMaxSlots];
                for (int r = 0; r < nr; ++r)
                    af[r] = x.q_f32.data() + (size_t)(x.job_ti[j_c] + r) * kCtMaxFf;
                const uint8_t* W = (const uint8_t*)(uintptr_t)jb.dn;
                const uint8_t* S = (const uint8_t*)(uintptr_t)jb.dns;
                if (nr == 1) {
                    uint16_t* dst = x.plane + (size_t)x.ti_row[x.job_ti[j_c]] * n_embd;
                    int64_t n = n0;
                    for (; n + 4 <= n1; n += 4) {
                        float out4[4];
                        if (is_mx8)
                            dot_mx8_4cols_r1_avx2(
                                W + (n + 0) * row_bytes_2, S + (n + 0) * ng_ff,
                                W + (n + 1) * row_bytes_2, S + (n + 1) * ng_ff,
                                W + (n + 2) * row_bytes_2, S + (n + 2) * ng_ff,
                                W + (n + 3) * row_bytes_2, S + (n + 3) * ng_ff,
                                ng_ff, af[0], out4);
                        else
                            dot_mx4_4cols_r1_avx2(
                                W + (n + 0) * row_bytes_2, S + (n + 0) * ng_ff,
                                W + (n + 1) * row_bytes_2, S + (n + 1) * ng_ff,
                                W + (n + 2) * row_bytes_2, S + (n + 2) * ng_ff,
                                W + (n + 3) * row_bytes_2, S + (n + 3) * ng_ff,
                                ng_ff, af[0], out4);
                        dst[n + 0] = rad_f32_to_bf16(out4[0]);
                        dst[n + 1] = rad_f32_to_bf16(out4[1]);
                        dst[n + 2] = rad_f32_to_bf16(out4[2]);
                        dst[n + 3] = rad_f32_to_bf16(out4[3]);
                    }
                    for (; n < n1; ++n) {
                        float o1 = 0.0f;
                        if (is_mx8) dot_mx8_any_avx2(W + n * row_bytes_2, S + n * ng_ff, ng_ff, af, 1, &o1);
                        else        dot_mx4_any_avx2(W + n * row_bytes_2, S + n * ng_ff, ng_ff, af, 1, &o1);
                        dst[n] = rad_f32_to_bf16(o1);
                    }
                } else {
                    float out[kCtMaxSlots];
                    for (int64_t n = n0; n < n1; ++n) {
                        if (is_mx8)
                            dot_mx8_any_avx2(W + n * row_bytes_2, S + n * ng_ff, ng_ff, af, nr, out);
                        else
                            dot_mx4_any_avx2(W + n * row_bytes_2, S + n * ng_ff, ng_ff, af, nr, out);
                        for (int r = 0; r < nr; ++r)
                            x.plane[(size_t)x.ti_row[x.job_ti[j_c] + r] * n_embd + n] = rad_f32_to_bf16(out[r]);
                    }
                }
            }
            barrier();
        } else {
        /* Phase A: gate_up, items of kGuChunk weight rows of one job. */
        for (;;) {
            const int64_t k = (int64_t)(x.items[0].v.fetch_add(1, std::memory_order_relaxed) - x.base[0]);
            if (k >= x.n_items[0]) break;
            int j = 0;
            while (j + 1 < x.n_jobs && x.item0[0][j + 1] <= k) ++j;
            const CtJob& jb = x.jobs[j];
            const int64_t fc = x.wq[jb.cls & 1];
            const CtRowSlice sl = ct_tail_item_slice(2 * fc, kGuChunk, 2, k - x.item0[0][j]);
            const int64_t n0 = sl.row0;
            const int64_t n1 = sl.row1;
            const int nr = x.job_ti[j + 1] - x.job_ti[j];
            const int8_t* aq[kCtMaxSlots];
            const int32_t* abias[kCtMaxSlots];
            const float* asc[kCtMaxSlots];
            for (int r = 0; r < nr; ++r) {
                const int t = x.ti_tok[x.job_ti[j] + r];
                aq[r] = x.a_q.data() + (size_t)t * kCtMaxEmbd;
                abias[r] = x.a_bias.data() + (size_t)t * (kCtMaxEmbd / 8);
                asc[r] = x.a_sc.data() + (size_t)t * (kCtMaxEmbd / 128);
            }
            const int8_t* W = (const int8_t*)(uintptr_t)jb.gu;
            const uint16_t* S = (const uint16_t*)(uintptr_t)jb.gus;
            const int nb = n_embd / 128;
            float out[kCtMaxSlots];
            for (int64_t n = n0; n < n1; ++n) {
                dot_sel(isa, W + n * n_embd, S + n * nb, nb, aq, abias, asc, ash, nr, out);
                const int64_t col = (n / fc) * wmax + (n % fc);
                for (int r = 0; r < nr; ++r)
                    x.gbuf[(size_t)(x.job_ti[j] + r) * (2 * kCtMaxFf) + col] = bfr(out[r]);
            }
        }
        barrier();

        /* Phase B: per tail row, silu(gate) * up, the rotation and the int8 quantiser. */
        for (;;) {
            const int64_t ti = (int64_t)(x.items[1].v.fetch_add(1, std::memory_order_relaxed) - x.base[1]);
            if (ti >= x.n_items[1]) break;
            const int64_t fc = x.wq[x.jobs[x.ti_job[ti]].cls & 1];
            const float* g = x.gbuf.data() + (size_t)ti * (2 * kCtMaxFf);
            float v[kCtMaxFf];
            for (int64_t i = 0; i < fc; ++i) {
                const float gt = g[i], up = g[wmax + i];
                v[i] = bfr(gt / (1.0f + std::exp(-gt)) * up);
            }
            int8_t q[kCtMaxFf];
            for (int64_t b0 = 0; b0 < fc; b0 += 128) {
                if (isa >= 1) {
                    fwht128_quant_avx2(v + b0, q + b0,
                                       &x.q_sc[(size_t)ti * (kCtMaxFf / 128) + b0 / 128]);
                } else {
                    fwht128(v + b0);
                    float amax = 0.f;
                    for (int i = 0; i < 128; ++i) amax = std::max(amax, std::fabs(v[b0 + i]));
                    const float sc = amax > 0.f ? amax * (1.0f / 127.0f) : 1.0f;
                    const float inv = 1.0f / sc;
                    for (int i = 0; i < 128; ++i) {
                        float c = v[b0 + i] * inv;
                        c = c > 127.f ? 127.f : (c < -127.f ? -127.f : c);
                        q[b0 + i] = (int8_t)std::nearbyint(c);
                    }
                    x.q_sc[(size_t)ti * (kCtMaxFf / 128) + b0 / 128] = sc;
                }
            }
            prep_sel(isa, q, (int)fc, x.q_q.data() + (size_t)ti * kCtMaxFf,
                     x.q_bias.data() + (size_t)ti * (kCtMaxFf / 8));
        }
        barrier();

        /* Phase C: down, items of kDnChunk weight rows of one job, bf16 rows into the plane. */
        for (;;) {
            const int64_t k = (int64_t)(x.items[2].v.fetch_add(1, std::memory_order_relaxed) - x.base[2]);
            if (k >= x.n_items[2]) break;
            int j = 0;
            while (j + 1 < x.n_jobs && x.item0[2][j + 1] <= k) ++j;
            const CtJob& jb = x.jobs[j];
            const int64_t fc = x.wq[jb.cls & 1];
            const int nb = (int)(fc / 128);
            const CtRowSlice sl = ct_tail_item_slice(n_embd, kDnChunk, 2, k - x.item0[2][j]);
            const int64_t n0 = sl.row0;
            const int64_t n1 = sl.row1;
            const int nr = x.job_ti[j + 1] - x.job_ti[j];
            const int8_t* aq[kCtMaxSlots];
            const int32_t* abias[kCtMaxSlots];
            const float* asc[kCtMaxSlots];
            for (int r = 0; r < nr; ++r) {
                const int ti = x.job_ti[j] + r;
                aq[r] = x.q_q.data() + (size_t)ti * kCtMaxFf;
                abias[r] = x.q_bias.data() + (size_t)ti * (kCtMaxFf / 8);
                asc[r] = x.q_sc.data() + (size_t)ti * (kCtMaxFf / 128);
            }
            const int8_t* W = (const int8_t*)(uintptr_t)jb.dn;
            const uint16_t* S = (const uint16_t*)(uintptr_t)jb.dns;
            float out[kCtMaxSlots];
            for (int64_t n = n0; n < n1; ++n) {
                dot_sel(isa, W + n * fc, S + n * nb, nb, aq, abias, asc, 0, nr, out);
                for (int r = 0; r < nr; ++r)
                    x.plane[(size_t)x.ti_row[x.job_ti[j] + r] * n_embd + n] = rad_f32_to_bf16(out[r]);
            }
        }
        barrier();
        }

        if (id == 0) {
            _mm_sfence();
            __atomic_store_n(x.done, seq, __ATOMIC_RELEASE);
            const uint64_t t1 = rad_mono_ns();
            ++x.n_layers;
            x.n_jobs_tot += (uint64_t)x.n_jobs;
            x.n_rows_tot += (uint64_t)x.n_tail;
            uint64_t layer_bytes = 0;
            for (int j = 0; j < x.n_jobs; ++j) {
                const int64_t fc = x.wq[x.jobs[j].cls & 1];
                if (x.kind == kCtKindMxFp4Relu2)
                    layer_bytes += (uint64_t)(2 * fc * n_embd) * 17 / 32;
                else if (x.kind == kCtKindMxFp8Relu2)
                    layer_bytes += (uint64_t)(2 * fc * n_embd) * 33 / 32;
                else
                    layer_bytes += (uint64_t)(2 * fc * n_embd + (int64_t)n_embd * fc) * 33 / 32;
            }
            x.bytes_tot += layer_bytes;
            const double layer_us = (double)(t1 - t0) * 1e-3;
            x.busy_us += layer_us;
            x.hybrid_tuner.observe(layer_us);
            if (x.n_jobs > 0) {
                const uint64_t p0 = x.jobs[0].gu;
                for (int pi = 0; pi < x.pools.n; ++pi) {
                    if (p0 >= x.pools.lo[pi] && p0 < x.pools.hi[pi]) {
                        x.last_expert_hint = p0;
                        x.last_expert_hint_bytes = (size_t)std::min<uint64_t>(
                            x.pools.hi[pi] - p0, 65536ull);
                        break;
                    }
                }
            }
            if (x.dynamic_split && x.done) {
                const int reg = ct_regime_for_rows(x.rows);
                /* Per-format PCIe share cap (Strata NVFP4.md:64-70): 4-bit FP4 blobs are ~1.8x
                 * larger than 2-bit packs, so cap share to 0.25 unless overridden. Use measured
                 * CPU-tail bandwidth when available instead of a hardcoded 24 GB/s constant. */
                if (x.kind == kCtKindMxFp4Relu2 && x.n_layers == 1 &&
                    !std::getenv("RADIANCE_CPU_TAIL_SHARE_MAX")) {
                    const double meas_gbps = x.busy_us > 0.0
                        ? std::clamp((double)x.bytes_tot / (x.busy_us * 1e3), 8.0, 128.0)
                        : 24.0;
                    x.split.configure_bw(meas_gbps, 0.25, true,
                                         env_int("RADIANCE_CPU_TAIL_FAST_LINK", 0) != 0);
                }
                const uint32_t q16 = x.split.observe_bw(reg, layer_bytes, layer_us);
                __atomic_store_n(&x.done[1 + reg], q16, __ATOMIC_RELAXED);
            }
            if (t1 - x.last_log_ns > 20000000000ull) {
                x.last_log_ns = t1;
                const double rel = x.hst->sum_r2 > 0 ? std::sqrt(x.hst->sum_d2 / x.hst->sum_r2) : 0;
                RAD_INFO("rank %d: cpu tail: %llu layers, %.2f experts and %.2f rows a layer, "
                         "%.1f us a layer, %.1f GB/s; merge timeouts %llu; idle sleeps %llu, "
                         "late wakes %llu%s",
                         x.rank, (unsigned long long)x.n_layers,
                         (double)x.n_jobs_tot / (double)x.n_layers,
                         (double)x.n_rows_tot / (double)x.n_layers, x.busy_us / (double)x.n_layers,
                         x.busy_us > 0 ? (double)x.bytes_tot / (x.busy_us * 1e3) : 0.0,
                         (unsigned long long)x.hst->timeouts, (unsigned long long)x.t0_sleeps,
                         (unsigned long long)x.t0_late, "");
                if (x.check)
                    RAD_INFO("rank %d: cpu tail check: %llu rows against the card, rel l2 %.3e, "
                             "max abs %.3e", x.rank, (unsigned long long)x.hst->checked_rows, rel,
                             x.hst->max_abs);
            }
        }
    }
}

void Ctx::ct_open(const uint64_t* lo, const uint64_t* hi, int n) {
    if (ct_ || device_is_host()) return;
#if !(defined(RAD_HAVE_HIP) && RAD_HAVE_HIP) && \
    !(defined(RAD_HAVE_CUDA) && RAD_HAVE_CUDA) && \
    !(defined(RAD_HAVE_XPU) && RAD_HAVE_XPU)
    /* The post/merge kernels are HIP-only. */
    (void)lo; (void)hi; (void)n;
#else
    if (ct_isa() == 0) {
        RAD_WARN("rank %d: cpu tail off: the host lacks AVX2+FMA", rank_);
        return;
    }
    RAD_INFO("rank %d: cpu tail: %s kernels", rank_,
             ct_isa() == 3 ? "AVX-512 VNNI + AVX2/FMA"
             : ct_isa() == 2 ? "AVX-VNNI + AVX2/FMA"
                             : "AVX2 + FMA (MXFP4/MXFP8)");
    auto x = std::make_unique<CtState>();
    x->rank = rank_;
    const long ncpu_on = sysconf(_SC_NPROCESSORS_ONLN);
    int dflt_thr = (ncpu_on >= 64) ? 16 : (ncpu_on >= 32) ? 14 : 7;
    /* Clamp default worker count to Linux cgroup v2 CPU quota (leaving 1 core for the main/AQL
     * thread so spinning MWAITX workers never starve host dispatch under container quotas). */
    {
        int quota_cpus = 0;
        if (FILE* f = std::fopen("/sys/fs/cgroup/cpu.max", "r")) {
            char cbuf[128] = {};
            const size_t got = std::fread(cbuf, 1, sizeof(cbuf) - 1, f);
            cbuf[got] = '\0';
            std::fclose(f);
            quota_cpus = ct_parse_cgroup_cpu_max(cbuf);
        }
        if (quota_cpus > 0) dflt_thr = ct_clamp_threads_for_quota(dflt_thr, quota_cpus);
    }
    x->nthr = std::clamp(env_int("RADIANCE_CPU_TAIL_THREADS", dflt_thr), 1, 32);
    /* Only enable ABBA P+E hybrid worker tuning on actual hybrid CPUs (e.g. Intel P+E); on
     * symmetric CPUs, variable per-layer expert counts trick the tuner into parking workers. */
    const bool is_hybrid_cpu = !ct_hybrid_cpus().empty();
    if (is_hybrid_cpu && !std::getenv("RADIANCE_CPU_TAIL_THREADS") && x->nthr >= 4) {
        x->hybrid_tuner.init(x->nthr, std::max(2, x->nthr - x->nthr / 4), 8);
    } else {
        x->hybrid_tuner.init(x->nthr, x->nthr, 1);
    }
    x->cap = std::clamp(env_int("RADIANCE_CPU_TAIL_MAX", kCtMaxJobs), 0, kCtMaxJobs);
    const bool user_fixed_cap = std::getenv("RADIANCE_CPU_TAIL_MAX") != nullptr;
    /* Closed-form bandwidth split (Strata PcieAuto): opt-in via RADIANCE_CPU_TAIL_DYNAMIC=1. */
    x->dynamic_split = env_int("RADIANCE_CPU_TAIL_DYNAMIC", 0) != 0;
    if (x->dynamic_split) {
        const char* elink = std::getenv("RADIANCE_CPU_TAIL_LINK_GBPS");
        const char* emax  = std::getenv("RADIANCE_CPU_TAIL_SHARE_MAX");
        const double link_gbps = (elink && *elink) ? std::atof(elink) : 24.0;
        const double share_max = (emax && *emax) ? std::atof(emax) : CtSplitController::kPcieCeilingDefault;
        const bool fast_link   = env_int("RADIANCE_CPU_TAIL_FAST_LINK", 0) != 0;
        x->split.configure_bw(link_gbps, share_max, true, fast_link);
    }
    (void)user_fixed_cap;
    x->check = env_int("RADIANCE_CPU_TAIL_CHECK", 0) != 0;
    x->idle_ns = (uint64_t)std::max(1, env_int("RADIANCE_CPU_TAIL_IDLE_MS", 50)) * 1000000ull;
    x->stall_layer = env_int("RADIANCE_CPU_TAIL_TEST_STALL", -1);
    x->stall_after = (uint64_t)std::max(0, env_int("RADIANCE_CPU_TAIL_TEST_STALL_AFTER", 20000));
    const int watchdog_ms = env_int("RADIANCE_CPU_TAIL_WATCHDOG_MS", 2000);
    x->max_timeouts = std::max(1, env_int("RADIANCE_CPU_TAIL_MAX_TIMEOUTS", 3));
    for (int i = 0; i < n && x->pools.n < kCtMaxPools; ++i) {
        if (hi[i] <= lo[i]) continue;
        x->pools.lo[x->pools.n] = lo[i];
        x->pools.hi[x->pools.n] = hi[i];
        ++x->pools.n;
    }
    if (x->pools.n == 0) return;
    if (rad_dev_set(device_) < 0) return;
    x->limit = ct_watchdog_ticks(watchdog_ms, rad_ct_wall_clock_khz(device_), &x->wall_khz);
    x->box   = (CtBox*)rad_dev_alloc((int64_t)sizeof(CtBox), RAD_MEM_HOST_PINNED);
    x->done  = (uint32_t*)rad_dev_alloc(64, RAD_MEM_HOST_PINNED);
    x->plane = (uint16_t*)rad_dev_alloc((int64_t)kCtMaxSlots * kCtMaxEmbd * 2, RAD_MEM_HOST_PINNED);
    x->maps  = (void**)rad_dev_alloc((int64_t)kCtMaxLayers * kCtMaxNe * 4 * 8, RAD_MEM_HOST_PINNED);
    x->hst   = (CtStats*)rad_dev_alloc((int64_t)sizeof(CtStats), RAD_MEM_HOST_PINNED);
    x->ctl   = (CtCtl*)rad_dev_alloc((int64_t)sizeof(CtCtl), RAD_MEM_DEVICE);
    const int64_t fb_cols = std::max<int64_t>(2 * kCtFbFf, kCtMaxFf);
    x->fb    = (float*)rad_dev_alloc((int64_t)kCtMaxSlots * fb_cols * 4, RAD_MEM_DEVICE);
    const bool ok = x->box && x->done && x->plane && x->maps && x->hst && x->ctl && x->fb &&
                    rad_dev_device_ptr(x->box) == (void*)x->box &&
                    rad_dev_device_ptr((void*)(uintptr_t)x->pools.lo[0]) ==
                        (void*)(uintptr_t)x->pools.lo[0] &&
                    rad_memset_async(x->ctl, 0, sizeof(CtCtl), stream_) >= 0 &&
                    rad_stream_sync(stream_) >= 0;
    if (!ok) {
        RAD_WARN("rank %d: cpu tail off: no pinned memory for it, or the card does not address "
                 "the host pool at its host address", rank_);
        ct_free(*x);
        return;
    }
    std::memset((void*)x->box, 0, sizeof(CtBox));
    x->box->pools = x->pools;
    std::memset(x->done, 0, 64);
    if (x->dynamic_split) {
        for (int r = 0; r < CtSplitController::kRegimes; ++r)
            x->done[1 + r] = x->split.share_q16(r);
    }
    std::memset(x->plane, 0, (size_t)kCtMaxSlots * kCtMaxEmbd * 2);
    std::memset((void*)x->maps, 0, (size_t)kCtMaxLayers * kCtMaxNe * 4 * 8);
    std::memset((void*)x->hst, 0, sizeof(CtStats));
    x->layers.resize(kCtMaxLayers);
    x->a_q.assign((size_t)kCtMaxRows * kCtMaxEmbd, 0);
    x->a_bias.assign((size_t)kCtMaxRows * (kCtMaxEmbd / 8), 0);
    x->a_sc.assign((size_t)kCtMaxRows * (kCtMaxEmbd / 128), 0.f);
    x->gbuf.assign((size_t)kCtMaxSlots * 2 * kCtMaxFf, 0.f);
    x->q_q.assign((size_t)kCtMaxSlots * kCtMaxFf, 0);
    x->q_bias.assign((size_t)kCtMaxSlots * (kCtMaxFf / 8), 0);
    x->q_sc.assign((size_t)kCtMaxSlots * (kCtMaxFf / 128), 0.f);
    x->a_f32.assign((size_t)kCtMaxRows * kCtMaxEmbd, 0.f);
    x->q_f32.assign((size_t)kCtMaxSlots * kCtMaxFf, 0.f);
    x->last_log_ns = rad_mono_ns();
    x->group_key = registry_;
    x->group_dead = ct_group_dead_acquire(x->group_key);
    CtState* xs = x.get();
    RAD_INFO("rank %d: cpu tail armed (int8 rotated experts): %d workers once a layer binds, at "
             "most %d experts a layer%s, %d pool range(s), "
             "workers block after %llu ms idle, watchdog %llu ms (%llu kHz wall clock) then the "
             "card recomputes, off after %d timeouts%s",
             rank_, xs->nthr, xs->cap, xs->check ? ", CHECK mode (the card computes them too)" : "",
             xs->pools.n, (unsigned long long)(xs->idle_ns / 1000000ull),
             xs->limit / xs->wall_khz, xs->wall_khz, xs->max_timeouts,
             xs->stall_layer >= 0 ? fmt(", TEST STALL armed at layer %d after %llu layers",
                                        xs->stall_layer, (unsigned long long)xs->stall_after).c_str()
                                  : "");
    ct_ = std::move(x);
#endif
}

void Ctx::ct_free(CtState& x) {
    for (void* p : { (void*)x.box, (void*)x.done, (void*)x.plane, (void*)x.maps, (void*)x.hst })
        if (p) rad_dev_free(p, RAD_MEM_HOST_PINNED);
    if (x.ctl) rad_dev_free(x.ctl, RAD_MEM_DEVICE);
    if (x.fb) rad_dev_free(x.fb, RAD_MEM_DEVICE);
}

void Ctx::ct_close() {
    if (!ct_) return;
    CtState& x = *ct_;
    if (stream_) rad_stream_sync(stream_);
    if (lane1_) rad_stream_sync(lane1_);
    ct_stop_workers(x);
    {
        const double rel = x.hst->sum_r2 > 0 ? std::sqrt(x.hst->sum_d2 / x.hst->sum_r2) : 0;
        RAD_INFO("rank %d: cpu tail: %llu layers, %.2f experts a layer, %.1f us a layer, %.1f GB/s, merge "
                 "timeouts %llu; check rows %llu rel l2 %.3e max abs %.3e", x.rank,
                 (unsigned long long)x.n_layers,
                 x.n_layers ? (double)x.n_jobs_tot / (double)x.n_layers : 0.0,
                 x.n_layers ? x.busy_us / (double)x.n_layers : 0.0,
                 x.busy_us > 0 ? (double)x.bytes_tot / (x.busy_us * 1e3) : 0.0,
                 (unsigned long long)x.hst->timeouts,
                 (unsigned long long)x.hst->checked_rows, rel, x.hst->max_abs);
    }
    ct_group_dead_release(x.group_key, x.group_dead);
    ct_free(x);
    ct_.reset();
}

/* The layer's map from expert place to its four table entries; false until every table is bound.
 * Host memory only, so it may run inside a recorded pass. */
bool Ctx::ct_bind(int layer, const RadCpuTail& d) {
    CtState& x = *ct_;
    void** map = x.maps + (size_t)layer * kCtMaxNe * 4;
    bool all = true;
    for (int64_t e = 0; e < d.n_reg; ++e) {
        void** ent[4] = {};
        const int64_t fc = d.wq[e & 1];
        bool usable = fc > 0 && d.n_embd > 0 && program_ != nullptr;
        for (int k = 0; k < 4 && usable; ++k) {
            const rad_weight w = d.parts[e * 4 + k];
            if (!w || (size_t)w >= wmemb_head_.size() || wmemb_head_[w] < 0 ||
                (size_t)w >= program_->weights.size()) {
                usable = false;
                break;
            }
            const WeightInfo& wi = program_->weights[(size_t)w];
            const bool is_mx4 = (d.kind == kCtKindMxFp4Relu2);
            const bool is_mx8 = (d.kind == kCtKindMxFp8Relu2);
            bool dt_ok = false;
            int64_t want_b = 0;
            if (is_mx4 || is_mx8) {
                const uint32_t w_dt = is_mx8 ? (uint32_t)RAD_F8E4M3 : (uint32_t)RAD_FP4E2M1;
                dt_ok = (k == 0 || k == 2)
                            ? (wi.decl.dtype == w_dt)
                            : (wi.decl.dtype == (uint32_t)RAD_E8M0 || wi.decl.dtype == (uint32_t)RAD_U8);
                const int64_t b_w1 = is_mx8 ? (fc * d.n_embd) : (fc * (d.n_embd / 2));
                const int64_t b_w2 = is_mx8 ? (d.n_embd * fc) : (d.n_embd * (fc / 2));
                want_b = (k == 0) ? b_w1
                       : (k == 1) ? (fc * (d.n_embd / 32))
                       : (k == 2) ? b_w2
                                  : (d.n_embd * (fc / 32));
            } else {
                const uint32_t want_dt = (k == 0 || k == 2) ? (uint32_t)RAD_I8 : (uint32_t)RAD_BF16;
                dt_ok = (wi.decl.dtype == want_dt);
                want_b = (k == 0) ? (2 * fc * d.n_embd)
                       : (k == 1) ? (2 * fc * (d.n_embd / 128) * 2)
                       : (k == 2) ? (d.n_embd * fc)
                                  : (d.n_embd * (fc / 128) * 2);
            }
            const int64_t got_b = wi.stored_bytes > 0 ? wi.stored_bytes : wi.logical_bytes;
            if (!wi.layout_tag.empty() || !dt_ok || got_b != want_b) {
                usable = false;
                break;
            }
            /* A weight may belong to more than one table (e.g. plain moe_gemm_q and fused
             * moe_gemm_q_relu2_fp8); refresh every table it lives in and point ent[k] at the
             * first checked table's device slot. */
            std::vector<int32_t>& sl = x.layers[(size_t)layer].slots;
            bool found_ent = false;
            for (int mi = wmemb_head_[w]; mi >= 0; mi = wmemb_[(size_t)mi].next) {
                const WMemb& m = wmemb_[(size_t)mi];
                const WeightTable& t = wtabs_[(size_t)m.slot];
                if (!t.dev || !t.checked) continue;
                if (!found_ent) {
                    ent[k] = (void**)t.dev + m.entry;
                    found_ent = true;
                }
                if (std::find(sl.begin(), sl.end(), m.slot) == sl.end())
                    sl.push_back(m.slot);
            }
            if (!found_ent) { all = false; usable = false; break; }
        }
        for (int k = 0; k < 4; ++k)
            __atomic_store_n(&map[e * 4 + k], usable ? (void*)ent[k] : nullptr, __ATOMIC_RELAXED);
    }
    return all;
}

/* table_refresh's patch walk for ct_post, which runs ahead of the GEMM that owns the table: an
 * entry that has no pointer yet (a file-tier unit the stager has not staged) is written null, so
 * ct_post leaves that expert on the card, instead of failing the step; and the pending entries stay
 * pending, so the GEMM's own refresh after the stager patches them again. */
int Ctx::ct_refresh_live(WeightTable& t) {
    if (!t.checked || !t.dev) return RAD_OK;
    WtabBatch b;
    const size_t slot = (size_t)(&t - wtabs_.data());
    auto one = [&](int64_t e) -> int {
        if (e < 0 || e >= t.n) return RAD_OK;
        void* p = resolve_weight((rad_weight)(t.first + e));   /* null: not staged yet */
        for (uint32_t i = 0; i < b.patch.n; ++i)
            if (b.slot[i] == slot && b.ent[i] == e) { b.patch.val[i] = p; return RAD_OK; }
        if (t.cur[(size_t)e] == p) return RAD_OK;
        const uint32_t k = b.patch.n;
        b.patch.dst[k] = static_cast<void**>(t.dev) + e;
        b.patch.val[k] = p;
        b.slot[k] = slot;
        b.ent[k] = e;
        if (++b.patch.n == (uint32_t)kWtabPatch) RAD_TRY(wtab_dispatch(b));
        return RAD_OK;
    };
    if (t.full) {
        for (int64_t e = 0; e < t.n; ++e) RAD_TRY(one(e));
    } else {
        for (int32_t e : t.pend) RAD_TRY(one(e));
    }
    return wtab_dispatch(b);
}

/* One weight table brought up to the mover's residency ahead of the post, recorded on a tape as a
 * kTapeCtTable step (the play refreshes the same table again). */
int Ctx::ct_refresh_slot(int32_t slot) {
    if (slot < 0 || (size_t)slot >= wtabs_.size()) return RAD_OK;
    WeightTable& t = wtabs_[(size_t)slot];
    const bool static_ready = !residency_ && t.checked && !t.full && t.pend.empty();
    if (rec_ && !static_ready) {
        tape_cut();
        TapeStep st;
        st.kind = kTapeCtTable;
        st.lane = (uint8_t)lane_;
        st.opd = 1;
        st.a = slot;
        st.b = 0;
        rec_->steps.push_back(st);
        tape_pause(true);
    }
    int rc = RAD_OK;
    if (t.full || !t.pend.empty()) rc = ct_refresh_live(t);
    if (rec_ && !static_ready) tape_pause(false);
    return rc;
}

int Ctx::ct_post(const RadCpuTail* d) {
    if (!ct_ || !d) return 0;
    CtState& x = *ct_;
    const bool is_mx = (d->kind == kCtKindMxFp4Relu2 || d->kind == kCtKindMxFp8Relu2);
    if (!is_mx && ct_isa() < 1) return 0;
    const bool ag_ok = is_mx ? (d->a_group == 32 || d->a_group == 128)
                             : (d->a_group == 128 || d->a_group == 256);
    const bool fb_ok = is_mx ? (d->n_embd <= kCtMaxEmbd && d->wmax <= kCtMaxFf)
                             : (d->n_embd <= kCtFbEmbd && d->wmax <= kCtFbFf);
    if (d->layer < 0 || d->layer >= kCtMaxLayers || d->rows <= 0 || d->rows > kCtMaxRows ||
        d->rows * d->top_k > kCtMaxSlots || d->n_reg <= 0 || d->n_reg > kCtMaxNe ||
        d->n_embd > kCtMaxEmbd || d->n_embd % 128 || !ag_ok ||
        d->n_embd % d->a_group ||
        d->wmax > kCtMaxFf || d->wq[0] % 128 || d->wq[1] % 128 || !d->parts ||
        !fb_ok || d->wq[0] > d->wmax || d->wq[1] > d->wmax)
        return 0;   /* outside what the merge's fallback serves: the layer stays on the card */
    CtLayer& L = x.layers[(size_t)d->layer];
    if (!L.seen) {
        L.wq[0] = d->wq[0]; L.wq[1] = d->wq[1]; L.wmax = d->wmax; L.kind = d->kind;
        L.seen = true;
    }
    if (!L.bound) {
        L.slots.clear();
        L.bound = ct_bind(d->layer, *d);
        if (!L.bound) {
            /* Before the GEMMs' first issue: the pass stays on the card, and no recording of it is
             * kept (the next issue refreshes and posts; see ct_unready_). */
            ct_unready_ = true;
            return 0;
        }
        if (!x.started) {
            x.started = true;
            CtState* xs = &x;
            for (int i = 0; i < xs->nthr; ++i) xs->thr.emplace_back([xs, i] { ct_worker(*xs, i); });
            RAD_INFO("rank %d: cpu tail: %d workers started at layer %d", rank_, xs->nthr,
                     d->layer);
        }
    }
    /* The card's entries as the mover has them now, not as the last pass left them (an expert
     * promoted out of the pool since may have its old slot refilled): a table is otherwise
     * refreshed only at its GEMM's issue, after this post. A host step on a tape (kTapeCtTable).
     * A file-tier entry not staged yet reads null: that expert stays on the card. */
    for (int32_t slot : L.slots) RAD_TRY(ct_refresh_slot(slot));
    int32_t* eoff = (int32_t*)buf_ptr(d->eoff);
    int32_t* sorted = (int32_t*)buf_ptr(d->sorted);
    int32_t* inv = d->inv ? (int32_t*)buf_ptr(d->inv) : nullptr;
    const char* aq = (const char*)buf_ptr(d->aq);
    const char* as = (const char*)buf_ptr(d->as);
    if (!eoff || !sorted || !aq || !as) return 0;
    const int64_t n_as = d->n_embd / d->a_group;
    if (rad_ct_post_launch(eoff, sorted, inv, (int)(d->rows * d->top_k), (int)d->n_reg,
                           (void* const*)(x.maps + (size_t)d->layer * kCtMaxNe * 4),
                           (const int8_t*)(aq + d->r0 * d->n_embd),
                           (const float*)(as + d->r0 * n_as * 4), (int)d->rows, (int)d->n_embd,
                           (int)n_as, (int)d->top_k, x.cap, x.check, x.box, x.done, x.ctl, d->layer,
                           (int)d->wq[0], (int)d->wq[1], (int)d->wmax, d->kind, d->relu2_limit,
                           d->relu2_round, d->ue8m0, (void*)cur_stream()))
        return RAD_E_DEVICE;
    return 1;
}

int Ctx::ct_merge(rad_buf edn, int64_t n_embd) {
    if (!ct_) return RAD_OK;
    CtState& x = *ct_;
    uint16_t* y = (uint16_t*)buf_ptr(edn);
    if (!y) return RAD_E_INVAL;
    if (rad_ct_merge_launch(x.ctl, x.done, x.plane, y, (int)n_embd, x.check, x.hst, x.box, x.fb,
                            x.limit, x.max_timeouts, (void*)cur_stream()))
        return RAD_E_DEVICE;
    return RAD_OK;
}

void Ctx::ct_kick() {
    CtState& x = *ct_;
    x.eng_idle.store(0);
    x.kick.fetch_add(1);
    if (x.t0_sleeping.load()) futex_wake_all(&x.kick);
}

void Ctx::ct_idle() {
    if (!ct_) return;
    CtState& x = *ct_;
    if (!x.eng_idle.load()) {
        x.idle_since_ns.store(rad_mono_ns());
        x.eng_idle.store(1);
    }
}

/* Reconciles this rank's `hst->dead` with its engine's shared `group_dead` so sibling TP ranks of
 * the same engine stay on the same path without poisoning unrelated engines in a fleet process.
 * Returns true once when a peer rank switched off first and this rank must write `ctl->dead`. */
bool ct_poll_dead(CtState& x) {
    auto* gdead = x.group_dead.get();
    if (!x.dead_told && __atomic_load_n(&x.hst->dead, __ATOMIC_ACQUIRE)) {
        x.dead_told = true;
        const unsigned long long t = __atomic_load_n(&x.hst->timeouts, __ATOMIC_RELAXED);
        RAD_ERR("rank %d: cpu tail: %llu merge timeouts; the tail is off for this engine "
                "(pure GPU path, requests unaffected)", x.rank, t);
        if (gdead) gdead->store(1, std::memory_order_release);
        return false;
    }
    if (!x.dead_told && gdead && gdead->load(std::memory_order_acquire)) {
        x.dead_told = true;
        return true;
    }
    return false;
}

/* After a step's collect: one WARN per merge that ran past the watchdog (the card recomputed its
 * jobs, the output is correct), one ERR when the tail switched itself off. */
void Ctx::ct_poll() {
    if (!ct_) return;
    CtState& x = *ct_;
    /* A step was just collected, so the one issued behind it is starting on the card: keep the
     * mailbox watched (a kick at issue alone can be older than idle_ns when the step ahead of it
     * ran long, e.g. a prefill chunk). */
    ct_kick();
    const unsigned long long t = __atomic_load_n(&x.hst->timeouts, __ATOMIC_ACQUIRE);
    if (t != x.told_timeouts) {
        RAD_WARN("rank %d: cpu tail: the merge at layer %d waited %.0f ms for the CPU workers (watchdog "
                 "%llu ms); the card recomputed its %u CPU experts, the step's output is unaffected "
                 "(event %llu of %d before the tail switches off%s)",
                 rank_, x.hst->err_layer, (double)x.hst->wait_ticks / (double)x.wall_khz,
                 x.limit / x.wall_khz,
                 x.hst->fallback_jobs, t, x.max_timeouts,
                 t - x.told_timeouts > 1 ? fmt("; %llu events since the last step",
                                               t - x.told_timeouts).c_str() : "");
        x.told_timeouts = t;
    }
    if (ct_poll_dead(x)) {
        if (rad_memset_async(&x.ctl->dead, 1, sizeof(uint32_t), stream_) < 0)
            RAD_ERR("rank %d: cpu tail: could not switch this rank off with the other (memset failed)", rank_);
        else
            RAD_ERR("rank %d: cpu tail: another rank switched its tail off; this rank is off too for "
                    "this engine (pure GPU path, requests unaffected)", rank_);
    }
}

}  /* namespace rad */
