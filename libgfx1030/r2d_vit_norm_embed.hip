/* Derived from libr4d/r4d_vit_bf16.hip by the libr2d rename transform (2026-10-26),
 * then ported to gfx1151; see libr2d/README.md. */
// r2d_vit_norm_embed.hip -- the vision tower's non-fragment ops, gfx1151: layer norm with bias,
// the learned-grid position embedding and its antialiased form.
//
// These three are plain block-reduction and per-row kernels in libr4d as well: no WMMA fragment is
// involved, so the port is the rename plus the shared helpers (bf16_to_f32, f32_to_bf16,
// r2d_wave_sum).
// Only the header changed. The tower's GEMM (libr4d's gemm_nt_bias / vit_gemm) is NOT here: it is a
// gfx12 fragment body and belongs to its own unit.
#include "r2d.h"
#include "r2d_args.h"
#include "r2d_emit.h"
#include "r2d_common.h"
#include "r2d_gdn_wmma.h"

#include <cstdint>

namespace {

constexpr int kThr = 256;

template <uint32_t NW>
__device__ __forceinline__ float block_sum(float v, float* lds) {
    v = r2d_wave_sum(v);
    const uint32_t lane = threadIdx.x & 31u, wave = threadIdx.x >> 5;
    if (lane == 0) lds[wave] = v;
    __syncthreads();
    float s = 0.0f;
#pragma unroll
    for (uint32_t w = 0; w < NW; ++w) s += lds[w];
    __syncthreads();
    return s;
}

template <bool F32>
__device__ __forceinline__ float ldw(const void* p, uint32_t i) {
    return F32 ? ((const float*)p)[i] : bf16_to_f32(((const unsigned short*)p)[i]);
}

// ---------------------------------------------------------------------------- layernorm
// ref_layernorm: y = (x - mean) * rsqrt(var + eps) * w + b, biased variance, two passes (mean, then
// squared deviations); one-pass E[x^2] - E[x]^2 cancels badly when the mean is large relative to
// the spread. One block per row. `TX` is the row's element: bf16, or f32 for a residual stream kept
// in f32 (a video decoder's), read as it is; the output is bf16 either way.
__device__ __forceinline__ float ldx(const unsigned short* p, uint32_t i) { return bf16_to_f32(p[i]); }
__device__ __forceinline__ float ldx(const float* p, uint32_t i) { return p[i]; }

template <bool WF32, typename TX>
__global__ __launch_bounds__(kThr) void layernorm_kernel(
    const TX* __restrict__ x, const void* __restrict__ w, const void* __restrict__ b,
    unsigned short* __restrict__ y, uint32_t n, float eps, uint32_t x_ld, uint32_t y_ld) {
    __shared__ float lds[kThr / 32];
    const uint32_t m = blockIdx.x;
    const TX* __restrict__ xr = x + (size_t)m * x_ld;
    unsigned short* __restrict__ yr = y + (size_t)m * y_ld;
    float s = 0.0f;
    for (uint32_t i = threadIdx.x; i < n; i += kThr) s += ldx(xr, i);
    const float mean = block_sum<kThr / 32>(s, lds) / (float)n;
    float ss = 0.0f;
    for (uint32_t i = threadIdx.x; i < n; i += kThr) {
        const float d = ldx(xr, i) - mean;
        ss += d * d;
    }
    const float r = rsqrtf(block_sum<kThr / 32>(ss, lds) / (float)n + eps);
    for (uint32_t i = threadIdx.x; i < n; i += kThr) {
        float v = (ldx(xr, i) - mean) * r * ldw<WF32>(w, i);
        if (b) v += ldw<WF32>(b, i);
        yr[i] = f32_to_bf16(v);
    }
}

// ---------------------------------------------------------------------------- grid_embed
// ref_grid_embed: a side x side table resampled bilinearly to row m's grid (corners aligned, edge
// taps clamped), four taps summed in f32 in libref's order, rounded, added to x and rounded again.
// `crd` is [4, planes]: row, column, grid height, grid width.
template <bool TF32>
__global__ __launch_bounds__(kThr) void grid_embed_kernel(
    unsigned short* __restrict__ x, const void* __restrict__ tab, const int32_t* __restrict__ crd,
    uint32_t n, int side, uint32_t x_ld, uint32_t plane) {
    const uint32_t m = blockIdx.x;
    const int g[4] = { crd[m], crd[plane + m], crd[2 * plane + m], crd[3 * plane + m] };
    int th[2], tw[2];
    float wh[2], ww[2];
    auto axis = [&](int idx, int size, int* t, float* wt) {
        const float src = (float)idx * (float)(side - 1) / (float)(size - 1 > 1 ? size - 1 : 1);
        const float fl = floorf(src);
#pragma unroll
        for (int k = 0; k < 2; ++k) {
            const int tap = (int)fl + k;
            t[k] = tap < 0 ? 0 : (tap > side - 1 ? side - 1 : tap);
            const float d = fabsf(src - fl - (float)k);
            wt[k] = 1.0f - d > 0.0f ? 1.0f - d : 0.0f;
        }
    };
    axis(g[0], g[2], th, wh);
    axis(g[1], g[3], tw, ww);
    unsigned short* __restrict__ xr = x + (size_t)m * x_ld;
    for (uint32_t i = threadIdx.x; i < n; i += kThr) {
        float acc = 0.0f;
#pragma unroll
        for (int ki = 0; ki < 2; ++ki)
#pragma unroll
            for (int kj = 0; kj < 2; ++kj)
                acc += ldw<TF32>(tab, (uint32_t)(th[ki] * side + tw[kj]) * n + i) *
                       (wh[ki] * ww[kj]);
        const float pe = bf16_to_f32(f32_to_bf16(acc));
        xr[i] = f32_to_bf16(bf16_to_f32(xr[i]) + pe);
    }
}

// ---------------------------------------------------------------------------- grid_embed_aa
// ref_grid_embed_aa: torch's antialiased half-pixel bilinear resample (SigLIP2's position table).
// Thread 0 builds the row's two tap lists (at most `side` each) in LDS; threads then take channels,
// summing taps in libref's order (columns within a row, then rows), rounded once before the add.
__device__ __forceinline__ int aa_taps(int at, int size, int side, float* w, int* lo) {
    size = size < 1 ? 1 : size;
    at = at < 0 ? 0 : (at >= size ? size - 1 : at);
    const float scale = (float)side / (float)size;
    const float support = scale > 1.0f ? scale : 1.0f, inv = 1.0f / support;
    const float center = scale * ((float)at + 0.5f);
    int a = (int)(center - support + 0.5f), b = (int)(center + support + 0.5f);
    a = a < 0 ? 0 : a;
    b = b > side ? side : b;
    float total = 0.0f;
    for (int j = a; j < b; ++j) {
        const float d = fabsf(((float)j - center + 0.5f) * inv);
        w[j - a] = d < 1.0f ? 1.0f - d : 0.0f;
        total += w[j - a];
    }
    for (int j = a; j < b; ++j) w[j - a] = total != 0.0f ? w[j - a] / total : 0.0f;
    *lo = a;
    return b > a ? b - a : 0;
}

template <bool TF32>
__global__ __launch_bounds__(kThr) void grid_embed_aa_kernel(
    unsigned short* __restrict__ x, const void* __restrict__ tab, const int32_t* __restrict__ crd,
    uint32_t n, int side, uint32_t x_ld, uint32_t plane) {
    extern __shared__ float aa_w[];           // [2 * side]: the row taps, then the column taps
    __shared__ int aa_span[4];                // h0, nh, w0, nw
    const uint32_t m = blockIdx.x;
    if (threadIdx.x == 0) {
        aa_span[1] = aa_taps(crd[m], crd[2 * plane + m], side, aa_w, &aa_span[0]);
        aa_span[3] = aa_taps(crd[plane + m], crd[3 * plane + m], side, aa_w + side, &aa_span[2]);
    }
    __syncthreads();
    const int h0 = aa_span[0], nh = aa_span[1], w0 = aa_span[2], nw = aa_span[3];
    unsigned short* __restrict__ xr = x + (size_t)m * x_ld;
    for (uint32_t i = threadIdx.x; i < n; i += kThr) {
        float acc = 0.0f;
        for (int y = 0; y < nh; ++y) {
            float row = 0.0f;
            for (int c = 0; c < nw; ++c)
                row += ldw<TF32>(tab, (uint32_t)((h0 + y) * side + w0 + c) * n + i) * aa_w[side + c];
            acc += row * aa_w[y];
        }
        const float pe = bf16_to_f32(f32_to_bf16(acc));
        xr[i] = f32_to_bf16(bf16_to_f32(xr[i]) + pe);
    }
}


// ---------------------------------------------------------------------------- grid_embed_cpe
// ref_grid_embed_cpe: RADIO's cropped position embedding, torch's half-pixel bilinear without
// antialias onto a square of the grid's larger side, cropped to the grid. Two taps an axis, the
// row blended first as libref does; rounded once before the add.
__device__ __forceinline__ void cpe_taps(int at, int d, int side, int* t, float* w) {
    d = d < 1 ? 1 : d;
    at = at < 0 ? 0 : (at >= d ? d - 1 : at);
    float src = (float)side / (float)d * ((float)at + 0.5f) - 0.5f;
    src = src < 0.0f ? 0.0f : src;
    int i0 = (int)src;
    i0 = i0 > side - 1 ? side - 1 : i0;
    t[0] = i0;
    t[1] = i0 < side - 1 ? i0 + 1 : i0;
    w[1] = src - (float)i0;
    w[0] = 1.0f - w[1];
}

// SQUARE: grid_embed_cpe's target, the square of the grid's larger side; otherwise
// grid_embed_hw's, each axis onto the grid's own extent (Inkling 2).
template <bool TF32, bool SQUARE = true>
__global__ __launch_bounds__(kThr) void grid_embed_cpe_kernel(
    unsigned short* __restrict__ x, const void* __restrict__ tab, const int32_t* __restrict__ crd,
    uint32_t n, int side, uint32_t x_ld, uint32_t plane, const unsigned short* __restrict__ pre,
    int npre) {
    const uint32_t m = blockIdx.x;
    const int g[4] = { crd[m], crd[plane + m], crd[2 * plane + m], crd[3 * plane + m] };
    unsigned short* __restrict__ xr = x + (size_t)m * x_ld;
    if (g[0] < 0) {
        // A row ahead of its segment's patches: the learned bf16 row its column names.
        if (!pre || npre <= 0) return;
        const int k = g[1] < 0 ? 0 : (g[1] >= npre ? npre - 1 : g[1]);
        for (uint32_t i = threadIdx.x; i < n; i += kThr)
            xr[i] = f32_to_bf16(bf2f(xr[i]) + bf2f(pre[(size_t)k * n + i]));
        return;
    }
    const int d = g[2] > g[3] ? g[2] : g[3];
    int th[2], tw[2];
    float wh[2], ww[2];
    cpe_taps(g[0], SQUARE ? d : g[2], side, th, wh);
    cpe_taps(g[1], SQUARE ? d : g[3], side, tw, ww);
    for (uint32_t i = threadIdx.x; i < n; i += kThr) {
        const float r0 = ww[0] * ldw<TF32>(tab, (uint32_t)(th[0] * side + tw[0]) * n + i) +
                         ww[1] * ldw<TF32>(tab, (uint32_t)(th[0] * side + tw[1]) * n + i);
        const float r1 = ww[0] * ldw<TF32>(tab, (uint32_t)(th[1] * side + tw[0]) * n + i) +
                         ww[1] * ldw<TF32>(tab, (uint32_t)(th[1] * side + tw[1]) * n + i);
        const float pe = bf2f(f32_to_bf16(wh[0] * r0 + wh[1] * r1));
        xr[i] = f32_to_bf16(bf2f(xr[i]) + pe);
    }
}

}  // namespace

// ============================================================== the plugin ABI entry points

/* ------------------------------------------------------------------ layernorm */
enum { LN_X = 0, LN_W, LN_B, LN_Y };

extern "C" int r2d_rad_layernorm(const RadArgs* a, RadStream stream) {
    const RadTensor* x = r2d_opt(a, LN_X);
    const RadTensor* w = r2d_opt(a, LN_W);
    const RadTensor* b = r2d_opt(a, LN_B);
    const RadTensor* y = r2d_opt(a, LN_Y);
    if (!x || !w || !y) return R2D_NO(RAD_E_INVAL);
    /* The row bf16 or f32, the output bf16. */
    if ((x->dtype != RAD_BF16 && x->dtype != RAD_F32) || y->dtype != RAD_BF16)
        return R2D_NO(RAD_E_DTYPE);
    /* Gain and bias share one dtype, f32 or bf16. */
    if (w->dtype != RAD_F32 && w->dtype != RAD_BF16) return R2D_NO(RAD_E_DTYPE);
    if (b && b->dtype != w->dtype) return R2D_NO(RAD_E_DTYPE);
    if (!r2d_contig(w) || (b && !r2d_contig(b))) return R2D_NO(RAD_E_STRIDE);

    const long long n = r2d_geti_or(a, "n", r2d_dim(w, (int)w->rank - 1));
    if (n <= 0 || r2d_numel(w) < n || (b && r2d_numel(b) < n)) return R2D_NO(RAD_E_SHAPE);
    long long M = 0, My = 0;
    const long long x_ld = r2d_rows_pitch(x, n, &M);
    const long long y_ld = r2d_rows_pitch(y, n, &My);
    if (x_ld < 0 || y_ld < 0) return R2D_NO(RAD_E_STRIDE);
    if (M <= 0 || My < M) return R2D_NO(RAD_E_SHAPE);
    const float eps = (float)r2d_getf(a, "eps", 1e-5);
#define R2D_LN(WF, TX)                                                                              \
    return R2D_EMIT(stream, (layernorm_kernel<WF, TX>), dim3((uint32_t)M), dim3(kThr), 0,          \
                    (const TX*)r2d_p(x), r2d_p(w), r2d_p(b), (unsigned short*)r2d_wp(y),           \
                    (uint32_t)n, eps, (uint32_t)x_ld, (uint32_t)y_ld)
    if (x->dtype == RAD_F32) {
        if (w->dtype == RAD_F32) R2D_LN(true, float);
        R2D_LN(false, float);
    }
    if (w->dtype == RAD_F32) R2D_LN(true, unsigned short);
    R2D_LN(false, unsigned short);
#undef R2D_LN
}

/* ------------------------------------------------------------------ grid_embed */
enum { GE_X = 0, GE_TAB, GE_CRD };

extern "C" int r2d_rad_grid_embed(const RadArgs* a, RadStream stream) {
    const RadTensor* x   = r2d_opt(a, GE_X);
    const RadTensor* tab = r2d_opt(a, GE_TAB);
    const RadTensor* crd = r2d_opt(a, GE_CRD);
    if (!x || !tab || !crd) return R2D_NO(RAD_E_INVAL);
    if (x->dtype != RAD_BF16 || crd->dtype != RAD_I32) return R2D_NO(RAD_E_DTYPE);
    if (tab->dtype != RAD_BF16 && tab->dtype != RAD_F32) return R2D_NO(RAD_E_DTYPE);
    if (!r2d_contig(tab)) return R2D_NO(RAD_E_STRIDE);
    const long long n = r2d_geti_or(a, "n", r2d_dim(tab, (int)tab->rank - 1));
    const long long side = r2d_geti_or(a, "side", 0);
    if (n <= 0 || side <= 0 || r2d_numel(tab) < side * side * n) return R2D_NO(RAD_E_SHAPE);
    long long M = 0;
    const long long x_ld = r2d_rows_pitch(x, n, &M);
    if (x_ld < 0) return R2D_NO(RAD_E_STRIDE);
    /* Four planes of coordinates, dense: [4, planes] with planes >= M. */
    if (crd->rank != 2 || crd->shape[0] < 4 || crd->shape[1] < M || !r2d_contig(crd))
        return R2D_NO(RAD_E_SHAPE);
    if (M <= 0) return R2D_NO(RAD_E_SHAPE);
    const uint32_t plane = (uint32_t)crd->shape[1];
    if (tab->dtype == RAD_F32)
        return R2D_EMIT(stream, grid_embed_kernel<true>, dim3((uint32_t)M), dim3(kThr), 0,
                        (unsigned short*)r2d_wp(x), r2d_p(tab), (const int32_t*)r2d_p(crd),
                        (uint32_t)n, (int)side, (uint32_t)x_ld, plane);
    return R2D_EMIT(stream, grid_embed_kernel<false>, dim3((uint32_t)M), dim3(kThr), 0,
                    (unsigned short*)r2d_wp(x), r2d_p(tab), (const int32_t*)r2d_p(crd),
                    (uint32_t)n, (int)side, (uint32_t)x_ld, plane);
}

/* grid_embed_aa: grid_embed's operands and checks, the antialiased resample. */
extern "C" int r2d_rad_grid_embed_aa(const RadArgs* a, RadStream stream) {
    const RadTensor* x   = r2d_opt(a, GE_X);
    const RadTensor* tab = r2d_opt(a, GE_TAB);
    const RadTensor* crd = r2d_opt(a, GE_CRD);
    if (!x || !tab || !crd) return R2D_NO(RAD_E_INVAL);
    if (x->dtype != RAD_BF16 || crd->dtype != RAD_I32) return R2D_NO(RAD_E_DTYPE);
    if (tab->dtype != RAD_BF16 && tab->dtype != RAD_F32) return R2D_NO(RAD_E_DTYPE);
    if (!r2d_contig(tab)) return R2D_NO(RAD_E_STRIDE);
    const long long n = r2d_geti_or(a, "n", r2d_dim(tab, (int)tab->rank - 1));
    const long long side = r2d_geti_or(a, "side", 0);
    if (n <= 0 || side <= 0 || side > 1024 || r2d_numel(tab) < side * side * n)
        return R2D_NO(RAD_E_SHAPE);
    long long M = 0;
    const long long x_ld = r2d_rows_pitch(x, n, &M);
    if (x_ld < 0) return R2D_NO(RAD_E_STRIDE);
    if (crd->rank != 2 || crd->shape[0] < 4 || crd->shape[1] < M || !r2d_contig(crd))
        return R2D_NO(RAD_E_SHAPE);
    if (M <= 0) return R2D_NO(RAD_E_SHAPE);
    const uint32_t plane = (uint32_t)crd->shape[1];
    const size_t lds = (size_t)(2 * side) * sizeof(float);
    if (tab->dtype == RAD_F32)
        return R2D_EMIT(stream, grid_embed_aa_kernel<true>, dim3((uint32_t)M), dim3(kThr), lds,
                        (unsigned short*)r2d_wp(x), r2d_p(tab), (const int32_t*)r2d_p(crd),
                        (uint32_t)n, (int)side, (uint32_t)x_ld, plane);
    return R2D_EMIT(stream, grid_embed_aa_kernel<false>, dim3((uint32_t)M), dim3(kThr), lds,
                    (unsigned short*)r2d_wp(x), r2d_p(tab), (const int32_t*)r2d_p(crd),
                    (uint32_t)n, (int)side, (uint32_t)x_ld, plane);
}

/* grid_embed_cpe and grid_embed_hw: grid_embed's operands and checks; SQUARE picks RADIO's cropped
 * resample, otherwise Inkling 2's per-axis one. */
template <bool SQUARE>
static int grid_embed_bilinear(const RadArgs* a, RadStream stream) {
    const RadTensor* x   = r2d_opt(a, GE_X);
    const RadTensor* tab = r2d_opt(a, GE_TAB);
    const RadTensor* crd = r2d_opt(a, GE_CRD);
    if (!x || !tab || !crd) return R2D_NO(RAD_E_INVAL);
    if (x->dtype != RAD_BF16 || crd->dtype != RAD_I32) return R2D_NO(RAD_E_DTYPE);
    if (tab->dtype != RAD_BF16 && tab->dtype != RAD_F32) return R2D_NO(RAD_E_DTYPE);
    if (!r2d_contig(tab)) return R2D_NO(RAD_E_STRIDE);
    const long long n = r2d_geti_or(a, "n", r2d_dim(tab, (int)tab->rank - 1));
    const long long side = r2d_geti_or(a, "side", 0);
    if (n <= 0 || side <= 0 || r2d_numel(tab) < side * side * n) return R2D_NO(RAD_E_SHAPE);
    long long M = 0;
    const long long x_ld = r2d_rows_pitch(x, n, &M);
    if (x_ld < 0) return R2D_NO(RAD_E_STRIDE);
    if (crd->rank != 2 || crd->shape[0] < 4 || crd->shape[1] < M || !r2d_contig(crd))
        return R2D_NO(RAD_E_SHAPE);
    if (M <= 0) return R2D_NO(RAD_E_SHAPE);
    const uint32_t plane = (uint32_t)crd->shape[1];
    /* The prefix rows: bf16, contiguous, n_prefix rows of n. */
    const long long npre = r2d_geti_or(a, "n_prefix", 0);
    const RadTensor* pre = npre > 0 ? r2d_opt(a, 3) : nullptr;
    if (npre > 0 && (!pre || pre->dtype != RAD_BF16 || !r2d_contig(pre) ||
                     r2d_numel(pre) < npre * n))
        return R2D_NO(pre && pre->dtype != RAD_BF16 ? RAD_E_DTYPE : RAD_E_SHAPE);
    const unsigned short* pp = pre ? (const unsigned short*)r2d_p(pre) : nullptr;
    if (tab->dtype == RAD_F32)
        return R2D_EMIT(stream, (grid_embed_cpe_kernel<true, SQUARE>), dim3((uint32_t)M), dim3(kThr), 0,
                        (unsigned short*)r2d_wp(x), r2d_p(tab), (const int32_t*)r2d_p(crd),
                        (uint32_t)n, (int)side, (uint32_t)x_ld, plane, pp, (int)npre);
    return R2D_EMIT(stream, (grid_embed_cpe_kernel<false, SQUARE>), dim3((uint32_t)M), dim3(kThr), 0,
                    (unsigned short*)r2d_wp(x), r2d_p(tab), (const int32_t*)r2d_p(crd),
                    (uint32_t)n, (int)side, (uint32_t)x_ld, plane, pp, (int)npre);
}

extern "C" int r2d_rad_grid_embed_cpe(const RadArgs* a, RadStream stream) {
    return grid_embed_bilinear<true>(a, stream);
}

extern "C" int r2d_rad_grid_embed_hw(const RadArgs* a, RadStream stream) {
    return grid_embed_bilinear<false>(a, stream);
}
