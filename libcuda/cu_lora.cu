// SPDX-License-Identifier: Apache-2.0
/* cu_lora.cu -- Native CUDA PDL2 runtime LoRA kernels (lora_shrink, lora_expand, lora_expand_mm).
 *
 *   lora_shrink:    t[m, j] = (r_scale[s, j] *) sum_k x(m, k) * A[s, j, k]      s = slot[m] in [0, S)
 *   lora_expand:    y[m, n] = y[m, n] + scale[s, n] * sum_j t[m, j] * B[s, n, j]
 *   lora_expand_mm: same as lora_expand with t[m, j] rounded to bf16 before multiply
 *
 * Base rows (slot outside [0, S)) are never read or written, preserving -0.0f bit-for-bit.
 * Supports all float (bf16/f16/f32) and coded (fp8_e4m3/fp8_e5m2/i8 + a_scale) activations.
 */
#include "cu_args.h"
#include "cu_common.h"
#include "cu_pdl.h"
#include "cu_plugin.h"
#include "rad_host_common.h"

#include <cuda_runtime.h>
#include <stdint.h>
#include <cstring>

namespace {

using namespace cu;

enum { kBF16 = 0, kF16 = 1, kF32 = 2, kE4M3 = 3, kE5M2 = 4, kI8 = 5 };
constexpr int kWave    = 32;
constexpr int kThreads = 256;
constexpr int kWaves   = kThreads / kWave;

struct CuShrinkArgs {
    const void*     x;      int64_t x_rs, x_cs;
    const float*    xs;     int64_t xs_rs, xs_cs; int xs_grp; int xs_per_row;
    const int32_t*  slot;   int64_t slot_st;
    const uint16_t* la;     int64_t la_s0, la_s1, la_s2;
    const float*    rs;     int64_t rs_rs, rs_cs;
    float*          t;      int64_t t_rs, t_cs;
    int64_t         M, K;
    int             R, S;
};

struct CuExpandArgs {
    const float*    t;      int64_t t_rs, t_cs;
    const int32_t*  slot;   int64_t slot_st;
    const uint16_t* lb;     int64_t lb_s0, lb_s1, lb_s2;
    const float*    sc;     int64_t sc_rs, sc_cs;
    void*           y;      int64_t y_rs, y_cs;
    int64_t         N, ntiles;
    int             R, S;
};

__device__ __forceinline__ float cu_e5m2_to_f32(uint8_t b) {
    const unsigned s = ((unsigned)b & 0x80u) << 24;
    const unsigned e = ((unsigned)b >> 2) & 0x1fu;
    unsigned m = (unsigned)b & 0x03u;
    if (e == 0u) {
        if (m == 0u) return __uint_as_float(s);
        int sh = 0;
        while (!(m & 0x04u)) { m <<= 1; ++sh; }
        m &= 0x03u;
        return __uint_as_float(s | ((unsigned)(127 - 15 - sh + 1) << 23) | (m << 21));
    }
    if (e == 31u) return __uint_as_float(s | 0x7f800000u | (m << 21));
    return __uint_as_float(s | ((e - 15u + 127u) << 23) | (m << 21));
}

template <int XDT>
__device__ __forceinline__ float cu_ld_x(const void* x, int64_t off) {
    if constexpr (XDT == kBF16)      return bf16_to_f32(((const uint16_t*)x)[off]);
    else if constexpr (XDT == kF16)  return f16_to_f32(((const uint16_t*)x)[off]);
    else if constexpr (XDT == kF32)  return ((const float*)x)[off];
    else if constexpr (XDT == kE4M3) return e4m3_to_f32(((const uint8_t*)x)[off]);
    else if constexpr (XDT == kE5M2) return cu_e5m2_to_f32(((const uint8_t*)x)[off]);
    else                             return (float)((const int8_t*)x)[off];
}

template <int XDT>
__global__ __launch_bounds__(kThreads) void cu_lora_shrink_kernel(CuShrinkArgs A) {
    const int64_t unit = (int64_t)blockIdx.x * kWaves + (int64_t)(threadIdx.x >> 5);
    const int lane = (int)(threadIdx.x & 31);
    pdl_wait();
    if (unit < A.M * A.R) {
        const int64_t m = unit / A.R;
        const int j = (int)(unit - m * A.R);
        const int s = A.slot[m * A.slot_st];
        if (s >= 0 && s < A.S) {
            const int64_t x0 = m * A.x_rs;
            const uint16_t* arow = A.la + (int64_t)s * A.la_s0 + (int64_t)j * A.la_s1;
            const float* xs_row = A.xs ? (A.xs + m * A.xs_rs) : nullptr;
            float acc = 0.0f;
            for (int64_t k = lane; k < A.K; k += kWave) {
                float xv = cu_ld_x<XDT>(A.x, x0 + k * A.x_cs);
                if (xs_row) {
                    const int64_t g = A.xs_per_row ? 0 : (k / A.xs_grp);
                    xv = xv * xs_row[g * A.xs_cs];
                }
                acc = fmaf(xv, bf16_to_f32(arow[k * A.la_s2]), acc);
            }
            acc = wave_sum(acc);
            if (lane == 0) {
                if (A.rs) acc *= A.rs[(int64_t)s * A.rs_rs + (int64_t)j * A.rs_cs];
                A.t[m * A.t_rs + (int64_t)j * A.t_cs] = acc;
            }
        }
    }
    pdl_launch_dependents();
}

template <int YDT, bool BF16_T>
__global__ __launch_bounds__(kThreads) void cu_lora_expand_kernel(CuExpandArgs A) {
    const int64_t b = (int64_t)blockIdx.x;
    const int64_t m = b / A.ntiles;
    const int64_t n = (b - m * A.ntiles) * kThreads + (int64_t)threadIdx.x;
    pdl_wait();
    if (n < A.N) {
        const int s = A.slot[m * A.slot_st];
        if (s >= 0 && s < A.S) {
            const float* trow = A.t + m * A.t_rs;
            const uint16_t* brow = A.lb + (int64_t)s * A.lb_s0 + n * A.lb_s1;
            float acc = 0.0f;
            for (int j = 0; j < A.R; ++j) {
                float tv = trow[(int64_t)j * A.t_cs];
                if constexpr (BF16_T) tv = bf16_to_f32(f32_to_bf16(tv));
                acc += tv * bf16_to_f32(brow[(int64_t)j * A.lb_s2]);
            }
            const float d = A.sc[(int64_t)s * A.sc_rs + n * A.sc_cs] * acc;
            const int64_t o = m * A.y_rs + n * A.y_cs;
            if constexpr (YDT == kBF16) {
                uint16_t* y = (uint16_t*)A.y + o;
                *y = f32_to_bf16(bf16_to_f32(*y) + d);
            } else if constexpr (YDT == kF16) {
                uint16_t* y = (uint16_t*)A.y + o;
                *y = f32_to_f16(f16_to_f32(*y) + d);
            } else {
                float* y = (float*)A.y + o;
                *y = *y + d;
            }
        }
    }
    pdl_launch_dependents();
}

const RadTensor* cu_present(const RadArgs* a, int i) {
    const RadTensor* t = cu_opt(a, i);
    return t && t->data && t->dtype != RAD_DT_INVALID ? t : nullptr;
}

void cu_as_mat(const RadTensor* t, int64_t cols, int64_t* rs, int64_t* cs) {
    *rs = t->rank < 2 ? cols : rad_host::row_stride(t, cols);
    *cs = t->rank < 2 ? 1 : t->stride[t->rank - 1];
}

bool cu_slot_stride(const RadTensor* t, int64_t* st) {
    if (t->rank == 1) { *st = t->stride[0]; return true; }
    int64_t acc = 1;
    for (int i = (int)t->rank - 1; i >= 0; --i) {
        if (t->shape[i] != 1 && t->stride[i] != acc) return false;
        acc *= t->shape[i];
    }
    *st = 1;
    return true;
}

bool cu_dtype_agrees(const RadArgs* a, uint32_t dt) {
    const char* d = cu_gets(a, "dtype");
    if (!d) return true;
    if (!std::strcmp(d, "bf16")) return dt == RAD_BF16;
    if (!std::strcmp(d, "f16"))  return dt == RAD_F16;
    if (!std::strcmp(d, "f32"))  return dt == RAD_F32;
    return false;
}

int cu_lora_expand_common(const RadArgs* a, RadStream stream, bool bf16_t) {
    if (!a || a->n_t < 5) return RAD_E_INVAL;
    const RadTensor *T = cu_present(a, 0), *SL = cu_present(a, 1), *LB = cu_present(a, 2);
    const RadTensor *SC = cu_present(a, 3), *Y = cu_present(a, 4);
    if (!T || !SL || !LB || !SC || !Y) return RAD_E_INVAL;
    const int64_t N = cu_geti_or(a, "N", 0), R = cu_geti_or(a, "R", 0), S = cu_geti_or(a, "S", 0);
    if (N <= 0 || R <= 0 || S <= 0 || R > (1 << 16) || S > (1 << 20)) return RAD_E_SHAPE;
    int ydt;
    switch (Y->dtype) {
        case RAD_BF16: ydt = kBF16; break;
        case RAD_F16:  ydt = kF16;  break;
        case RAD_F32:  ydt = kF32;  break;
        default:       return RAD_E_DTYPE;
    }
    if (!cu_dtype_agrees(a, Y->dtype)) return RAD_E_DTYPE;
    if (T->dtype != RAD_F32 || SC->dtype != RAD_F32 || LB->dtype != RAD_BF16 ||
        SL->dtype != RAD_I32)
        return RAD_E_DTYPE;

    const int64_t M = rad_host::band_rows(rad_host::numel(Y) / N, cu_geti_or(a, "M", 0));
    if (M <= 0) return RAD_E_SHAPE;
    if (rad_host::numel(T) < M * R || rad_host::numel(SL) < M ||
        rad_host::numel(LB) < S * N * R || rad_host::numel(SC) < S * N || M > 0x7fffffff)
        return RAD_E_SHAPE;

    CuExpandArgs P{};
    P.t = (const float*)T->data;
    cu_as_mat(T, R, &P.t_rs, &P.t_cs);
    P.slot = (const int32_t*)SL->data;
    if (!cu_slot_stride(SL, &P.slot_st)) return RAD_E_STRIDE;
    P.lb = (const uint16_t*)LB->data;
    if (LB->rank == 3) {
        P.lb_s0 = LB->stride[0]; P.lb_s1 = LB->stride[1]; P.lb_s2 = LB->stride[2];
    } else {
        P.lb_s0 = N * R; P.lb_s1 = R; P.lb_s2 = 1;
    }
    P.sc = (const float*)SC->data;
    P.sc_rs = SC->rank >= 2 ? SC->stride[SC->rank - 2] : N;
    P.sc_cs = SC->rank >= 2 ? SC->stride[SC->rank - 1] : 1;
    P.y = Y->data;
    cu_as_mat(Y, N, &P.y_rs, &P.y_cs);
    P.N = N; P.ntiles = (N + kThreads - 1) / kThreads; P.R = (int)R; P.S = (int)S;
    if (M * P.ntiles > 0x7fffffff) return RAD_E_SHAPE;

    const dim3 grid((unsigned)(M * P.ntiles));
    const cudaStream_t cs = (cudaStream_t)stream;
    if (bf16_t) {
        if (ydt == kBF16)     launch_pdl(cu_lora_expand_kernel<kBF16, true>, grid, dim3(kThreads), 0, cs, P);
        else if (ydt == kF16) launch_pdl(cu_lora_expand_kernel<kF16,  true>, grid, dim3(kThreads), 0, cs, P);
        else                  launch_pdl(cu_lora_expand_kernel<kF32,  true>, grid, dim3(kThreads), 0, cs, P);
    } else {
        if (ydt == kBF16)     launch_pdl(cu_lora_expand_kernel<kBF16, false>, grid, dim3(kThreads), 0, cs, P);
        else if (ydt == kF16) launch_pdl(cu_lora_expand_kernel<kF16,  false>, grid, dim3(kThreads), 0, cs, P);
        else                  launch_pdl(cu_lora_expand_kernel<kF32,  false>, grid, dim3(kThreads), 0, cs, P);
    }
    return cudaGetLastError() == cudaSuccess ? RAD_OK : RAD_E_DEVICE;
}

}  // namespace

extern "C" int cu_rad_lora_shrink(const RadArgs* a, RadStream stream) {
    if (!a || a->n_t < 5) return RAD_E_INVAL;
    const RadTensor *X  = cu_present(a, 0);
    const RadTensor *XS = cu_present(a, 1);
    const RadTensor *SL = cu_present(a, 2);
    const RadTensor *LA = cu_present(a, 3);
    const RadTensor *T  = cu_present(a, 4);
    const RadTensor *RS = a->n_t >= 6 ? cu_present(a, 5) : nullptr;
    if (!X || !SL || !LA || !T) return RAD_E_INVAL;

    const int64_t K = cu_geti_or(a, "K", 0);
    const int64_t R = cu_geti_or(a, "R", 0);
    const int64_t S = cu_geti_or(a, "S", 0);
    if (K <= 0 || R <= 0 || S <= 0 || R > (1 << 16) || S > (1 << 20)) return RAD_E_SHAPE;

    int xdt;
    bool coded = false;
    switch (X->dtype) {
        case RAD_BF16:   xdt = kBF16; break;
        case RAD_F16:    xdt = kF16;  break;
        case RAD_F32:    xdt = kF32;  break;
        case RAD_F8E4M3: xdt = kE4M3; coded = true; break;
        case RAD_F8E5M2: xdt = kE5M2; coded = true; break;
        case RAD_I8:     xdt = kI8;   coded = true; break;
        default:         return RAD_E_DTYPE;
    }
    if (coded && !XS) return RAD_E_INVAL;
    if (T->dtype != RAD_F32 || LA->dtype != RAD_BF16 || SL->dtype != RAD_I32)
        return RAD_E_DTYPE;
    if (XS && XS->dtype != RAD_F32) return RAD_E_DTYPE;
    if (RS && RS->dtype != RAD_F32) return RAD_E_DTYPE;

    const int64_t M = rad_host::band_rows(rad_host::numel(T) / R, cu_geti_or(a, "M", 0));
    if (M <= 0) return RAD_E_SHAPE;
    if (rad_host::numel(X) < M * K || rad_host::numel(SL) < M ||
        rad_host::numel(LA) < S * R * K || M > 0x7fffffff)
        return RAD_E_SHAPE;
    if (RS && rad_host::numel(RS) < S * R) return RAD_E_SHAPE;

    CuShrinkArgs P{};
    P.x = X->data;
    cu_as_mat(X, K, &P.x_rs, &P.x_cs);
    if (XS) {
        const int64_t nxs = rad_host::numel(XS);
        const int64_t ng = (XS->rank >= 2) ? XS->shape[XS->rank - 1] : (nxs / M);
        if (ng <= 0 || nxs < M * ng) return RAD_E_SHAPE;
        const int64_t gp = cu_geti_or(a, "group", 0);
        const int64_t grp = (ng == 1) ? K : ((K + ng - 1) / ng);
        if (gp > 0 && (K + gp - 1) / gp != ng) return RAD_E_SHAPE;
        P.xs = (const float*)XS->data;
        cu_as_mat(XS, ng, &P.xs_rs, &P.xs_cs);
        P.xs_grp = (int)grp;
        P.xs_per_row = (ng == 1) ? 1 : 0;
    }
    P.slot = (const int32_t*)SL->data;
    if (!cu_slot_stride(SL, &P.slot_st)) return RAD_E_STRIDE;
    P.la = (const uint16_t*)LA->data;
    if (LA->rank == 3) {
        P.la_s0 = LA->stride[0]; P.la_s1 = LA->stride[1]; P.la_s2 = LA->stride[2];
    } else {
        P.la_s0 = R * K; P.la_s1 = K; P.la_s2 = 1;
    }
    if (RS) {
        P.rs = (const float*)RS->data;
        P.rs_rs = RS->rank >= 2 ? RS->stride[RS->rank - 2] : R;
        P.rs_cs = RS->rank >= 2 ? RS->stride[RS->rank - 1] : 1;
    }
    P.t = (float*)T->data;
    cu_as_mat(T, R, &P.t_rs, &P.t_cs);
    P.M = M; P.K = K; P.R = (int)R; P.S = (int)S;

    const int64_t units = M * R;
    const int64_t blocks = (units + kWaves - 1) / kWaves;
    if (blocks > 0x7fffffff) return RAD_E_SHAPE;
    const dim3 grid((unsigned)blocks);
    const cudaStream_t cs = (cudaStream_t)stream;
    switch (xdt) {
        case kBF16: launch_pdl(cu_lora_shrink_kernel<kBF16>, grid, dim3(kThreads), 0, cs, P); break;
        case kF16:  launch_pdl(cu_lora_shrink_kernel<kF16>,  grid, dim3(kThreads), 0, cs, P); break;
        case kF32:  launch_pdl(cu_lora_shrink_kernel<kF32>,  grid, dim3(kThreads), 0, cs, P); break;
        case kE4M3: launch_pdl(cu_lora_shrink_kernel<kE4M3>, grid, dim3(kThreads), 0, cs, P); break;
        case kE5M2: launch_pdl(cu_lora_shrink_kernel<kE5M2>, grid, dim3(kThreads), 0, cs, P); break;
        default:    launch_pdl(cu_lora_shrink_kernel<kI8>,   grid, dim3(kThreads), 0, cs, P); break;
    }
    return cudaGetLastError() == cudaSuccess ? RAD_OK : RAD_E_DEVICE;
}

extern "C" int cu_rad_lora_expand(const RadArgs* a, RadStream stream) {
    return cu_lora_expand_common(a, stream, false);
}

extern "C" int cu_rad_lora_expand_mm(const RadArgs* a, RadStream stream) {
    return cu_lora_expand_common(a, stream, true);
}
