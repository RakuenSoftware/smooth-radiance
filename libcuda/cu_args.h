// SPDX-License-Identifier: Apache-2.0
/* cu_args.h -- pure host argument, stride, and tensor-view helpers for libcuda.
 *
 * Includes zero CUDA headers so host declaration units (cu_rows.cpp, cu_shapes.cpp, cu_layout.cpp)
 * compile cleanly anywhere against abi/ alone.
 */
#ifndef CU_ARGS_H
#define CU_ARGS_H

#include "rad_abi.h"
#include "rad_plugin.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>

static inline long long cu_geti_or(const RadArgs* a, const char* k, long long dflt) {
    return rad_args_geti_or(a, k, dflt);
}

static inline double cu_getf(const RadArgs* a, const char* k, double dflt) {
    return rad_args_getf_or(a, k, dflt);
}

static inline int cu_contig(const RadTensor* t) {
    return t && rad_tensor_is_contiguous(t);
}

static inline const char* cu_gets(const RadArgs* a, const char* k) {
    return rad_args_gets(a, k);
}

static inline const RadTensor* cu_opt(const RadArgs* a, int i) { return rad_arg_in(a, i); }
static inline const void* cu_p(const RadTensor* t) { return t ? t->data : nullptr; }
static inline void* cu_wp(const RadTensor* t) { return t ? t->data : nullptr; }
static inline long long cu_dim(const RadTensor* t, int i) {
    if (!t || i < 0 || (uint32_t)i >= t->rank) return 0;
    return t->shape[i];
}
static inline long long cu_numel(const RadTensor* t) { return rad_tensor_numel(t); }
static inline int cu_is_bf16(const RadTensor* t) { return t && t->dtype == RAD_BF16; }
static inline int cu_aligned(const void* p, uintptr_t align) {
    return p && (((uintptr_t)p & (align - 1u)) == 0);
}

static inline long long cu_row_pitch(const RadTensor* t) {
    if (!t || t->rank == 0) return -1;
    if (t->rank == 1) return 1;
    long long acc = 1;
    for (int i = (int)t->rank - 1; i >= 1; --i) {
        if (t->shape[i] != 1 && t->stride[i] != acc) return -1;
        acc *= t->shape[i];
    }
    return t->stride[0];
}

static inline int cu_row_pitch(const RadTensor* t, int64_t cols, int64_t rows, int64_t* out_pitch) {
    if (!t || t->rank < 1 || cols <= 0 || rows <= 0) return 0;
    const long long nel = rad_tensor_numel(t);
    if (nel < rows * cols) return 0;
    if (t->rank == 1) {
        if (t->stride[0] != 1) return 0;
        *out_pitch = cols;
        return 1;
    }
    if (t->stride[t->rank - 1] != 1) return 0;
    if (t->shape[t->rank - 1] == cols) {
        const int64_t p = t->stride[t->rank - 2];
        if (p < cols) return 0;
        *out_pitch = p;
        return 1;
    }
    if (rad_tensor_is_contiguous(t)) {
        *out_pitch = cols;
        return 1;
    }
    long long trail = 1;
    for (int i = 1; i < (int)t->rank; ++i) trail *= t->shape[i];
    if (trail == cols) {
        const long long p = cu_row_pitch(t);
        if (p >= cols) {
            *out_pitch = (int64_t)p;
            return 1;
        }
    }
    return 0;
}

static inline long long cu_rows_pitch(const RadTensor* t, long long n, long long* rows) {
    if (!t || t->rank < 1 || n <= 0) return -1;
    const long long nel = rad_tensor_numel(t);
    if (nel % n) return -1;
    *rows = nel / n;
    if (t->rank == 1) return n;
    if (t->shape[t->rank - 1] == n) {
        if (t->stride[t->rank - 1] != 1) return -1;
        return t->rank >= 2 ? t->stride[t->rank - 2] : n;
    }
    if (rad_tensor_is_contiguous(t)) return n;
    long long trail = 1;
    for (int i = 1; i < (int)t->rank; ++i) trail *= t->shape[i];
    return trail == n ? cu_row_pitch(t) : -1;
}

static inline int64_t cu_rows_pitch(const RadTensor* t, int64_t n, int64_t* rows) {
    long long r = 0;
    const long long ld = cu_rows_pitch(t, (long long)n, &r);
    if (ld < 0) return -1;
    *rows = (int64_t)r;
    return (int64_t)ld;
}

static inline long long cu_pitch_rows(const RadTensor* t, long long n) {
    if (!t || t->rank < 1 || n <= 0) return -1;
    if (t->shape[t->rank - 1] != n) return rad_tensor_is_contiguous(t) ? n : -1;
    if (t->stride[t->rank - 1] != 1) return -1;
    if (t->rank == 1) return n;
    for (int i = (int)t->rank - 2; i >= 1; --i)
        if (t->stride[i - 1] != t->shape[i] * t->stride[i]) return -1;
    return t->stride[t->rank - 2];
}

static inline int cu_view3(const RadTensor* t, long long width, long long* tokens,
                           long long* heads) {
    if (!t || t->rank < 1 || width <= 0) return 0;
    int r0 = 0;
    while ((int)t->rank - r0 > 3 && t->shape[r0] == 1) ++r0;
    const int rk = (int)t->rank - r0;
    const long long n = t->shape[r0];
    if (n <= 0) return 0;
    if (rk == 1) {
        if (t->stride[r0] != 1 || n % width != 0) return 0;
        *tokens = 1;
        *heads  = n / width;
        return *heads > 0;
    }
    if (rk == 2) {
        const long long w = t->shape[r0 + 1];
        if (w <= 0 || w % width != 0 || t->stride[r0 + 1] != 1 || t->stride[r0] != w) return 0;
        *tokens = n;
        *heads  = w / width;
        return 1;
    }
    if (rk != 3) return 0;
    const long long h = t->shape[r0 + 1];
    if (h <= 0 || t->shape[r0 + 2] != width) return 0;
    if (t->stride[r0 + 2] != 1 || t->stride[r0 + 1] != width || t->stride[r0] != h * width)
        return 0;
    *tokens = n;
    *heads  = h;
    return 1;
}

static inline int cu_view2(const RadTensor* t, long long* tokens, long long* width) {
    if (!t || t->rank < 1) return 0;
    int r0 = 0;
    while (r0 < (int)t->rank - 1 && t->shape[r0] == 1) ++r0;
    const int rk = (int)t->rank - r0;
    if (rk == 1) {
        if (t->stride[r0] != 1 || t->shape[r0] <= 0) return 0;
        *tokens = 1;
        *width  = t->shape[r0];
        return 1;
    }
    if (rk != 2) return 0;
    const long long n = t->shape[r0], w = t->shape[r0 + 1];
    if (n <= 0 || w <= 0 || t->stride[r0 + 1] != 1 || t->stride[r0] != w) return 0;
    *tokens = n;
    *width  = w;
    return 1;
}

static inline int cu_plane3(const RadTensor* t, long long width, long long* tokens,
                            long long* heads, long long* hstride, long long* tstride) {
    if (!t || t->rank < 1 || width <= 0) return 0;
    int r0 = 0;
    while ((int)t->rank - r0 > 3 && t->shape[r0] == 1) ++r0;
    const int rk = (int)t->rank - r0;
    const int last = (int)t->rank - 1;
    if (rk == 1) {
        const long long w = t->shape[last];
        if (w <= 0 || w % width != 0 || t->stride[last] != 1) return 0;
        *tokens  = 1;
        *heads   = w / width;
        *hstride = width;
        *tstride = w;
        return 1;
    }
    if (rk == 2) {
        const long long n = t->shape[r0], w = t->shape[last];
        if (n <= 0 || w <= 0 || w % width != 0 || t->stride[last] != 1 || t->stride[r0] < w)
            return 0;
        *tokens  = n;
        *heads   = w / width;
        *hstride = width;
        *tstride = t->stride[r0];
        return 1;
    }
    if (rk != 3) return 0;
    const long long n = t->shape[r0], h = t->shape[r0 + 1];
    if (n <= 0 || h <= 0 || t->shape[last] != width || t->stride[last] != 1) return 0;
    if (t->stride[r0 + 1] < width || t->stride[r0] < h * width) return 0;
    *tokens  = n;
    *heads   = h;
    *hstride = t->stride[r0 + 1];
    *tstride = t->stride[r0];
    return 1;
}

static inline int cu_plane3(const RadTensor* t, int64_t width, int64_t* tokens,
                            int64_t* heads, int64_t* hstride, int64_t* tstride) {
    long long tok = 0, hd = 0, hs = 0, ts = 0;
    if (!cu_plane3(t, (long long)width, &tok, &hd, &hs, &ts)) return 0;
    *tokens  = (int64_t)tok;
    *heads   = (int64_t)hd;
    *hstride = (int64_t)hs;
    *tstride = (int64_t)ts;
    return 1;
}

/* int8 lm_head row stride (matches r4d.i8lm.r128 / r2d_lm_row.h). */
namespace cu_lm {
constexpr long long kScaleGroup = 128;
static inline long long row_used(long long K) { return K + 2 * (K / kScaleGroup); }
static inline long long row_bytes(long long K) { return (row_used(K) + 15) & ~(long long)15; }
}  // namespace cu_lm

#endif /* CU_ARGS_H */
