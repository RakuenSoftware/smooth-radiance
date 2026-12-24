// SPDX-License-Identifier: Apache-2.0
/* cu_quant_had.cu -- Rotated int8 (i8g) and FP8 (E4M3) activation quantizers for libcuda.
 *
 * Implements:
 *   - had_quant_act_i8g       (group 128 or 256, unnormalized FWHT128)
 *   - rmsnorm_had_quant_i8g   (optional residual add, GemmaRMSNorm w+wadd, optional bf16 out)
 *   - gated_had_quant_i8g     (silu/sigmoid over packed [M, 2n], optional bf16 out)
 *   - gate_had_quant_i8g      (silu/sigmoid over strided gate & x, optional bf16 out)
 *   - quant_act_fp8           (group 128 E4M3)
 *   - rmsnorm_quant_fp8       (group 128 E4M3 + GemmaRMSNorm)
 *   - gated_quant_fp8         (silu/sigmoid over packed [M, 2n], group 128 E4M3, optional bf16 out)
 *
 * Numeric contract: matches libref bit-for-bit on FWHT128 butterfly order and int8/fp8 rounding.
 */
#include "cu_args.h"
#include "cu_common.h"
#include "cu_pdl.h"
#include "cu_plugin.h"

#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

namespace {

using namespace cu;

constexpr int kHad = 128;
constexpr int kThr = 128;      /* 4 warps per block */
constexpr int kNormThr = 512;  /* 16 warps per block for RMSNorm */

__device__ __forceinline__ void ld_bf4(const uint16_t* p, float v[4]) {
    const uint32_t w0 = *reinterpret_cast<const uint32_t*>(p);
    const uint32_t w1 = *reinterpret_cast<const uint32_t*>(p + 2);
    v[0] = bf16_to_f32((uint16_t)(w0 & 0xffffu));
    v[1] = bf16_to_f32((uint16_t)(w0 >> 16));
    v[2] = bf16_to_f32((uint16_t)(w1 & 0xffffu));
    v[3] = bf16_to_f32((uint16_t)(w1 >> 16));
}

__device__ __forceinline__ void ld_bf4_unaligned(const uint16_t* p, float v[4]) {
#pragma unroll
    for (int j = 0; j < 4; ++j) v[j] = bf16_to_f32(p[j]);
}

__device__ __forceinline__ void st_bf4(uint16_t* p, const uint16_t h[4]) {
    *reinterpret_cast<uint32_t*>(p)     = (uint32_t)h[0] | ((uint32_t)h[1] << 16);
    *reinterpret_cast<uint32_t*>(p + 2) = (uint32_t)h[2] | ((uint32_t)h[3] << 16);
}

template <int SUB>
__device__ __forceinline__ void quant_group_i8(const float v[SUB][4], int8_t* __restrict__ q,
                                               float* __restrict__ s, const int64_t c0[SUB],
                                               int lane) {
    float m = 0.0f;
#pragma unroll
    for (int b = 0; b < SUB; ++b)
#pragma unroll
        for (int j = 0; j < 4; ++j) m = fmaxf(m, fabsf(v[b][j]));
    m = wave_max(m);
    const float sc = m > 0.0f ? m * (1.0f / 127.0f) : 1.0f;
    const float inv = 1.0f / sc;
    if (lane == 0) *s = sc;
#pragma unroll
    for (int b = 0; b < SUB; ++b) {
        uint32_t pk = 0u;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int c = (int)rintf(fminf(fmaxf(v[b][j] * inv, -127.0f), 127.0f));
            pk |= (uint32_t)(c & 0xff) << (8 * j);
        }
        *reinterpret_cast<uint32_t*>(q + c0[b]) = pk;
    }
}

template <int SUB>
__global__ __launch_bounds__(kThr) void quant_act_i8g_kernel(
    const uint16_t* __restrict__ x, int8_t* __restrict__ q, float* __restrict__ s,
    int nkb, int xp, int qp, int sp, int64_t work) {
    const int lane = (int)threadIdx.x & 31;
    const int wave = (int)threadIdx.x >> 5;
    const int64_t idx = (int64_t)blockIdx.x * 4 + wave;
    if (idx >= work) return;
    pdl_wait();

    const int64_t row = idx / nkb;
    const int g = (int)(idx % nkb);
    float v[SUB][4];
    int64_t c0[SUB];
#pragma unroll
    for (int b = 0; b < SUB; ++b) {
        const int col = (g * SUB + b) * kHad + lane * 4;
        c0[b] = row * qp + col;
        ld_bf4(x + row * xp + col, v[b]);
    }
    quant_group_i8<SUB>(v, q, s + row * sp + g, c0, lane);
    pdl_launch_dependents();
}

template <int SUB>
__global__ __launch_bounds__(kThr) void had_quant_act_kernel(
    const uint16_t* __restrict__ x, int8_t* __restrict__ q, float* __restrict__ s,
    int nkb, int xp, int qp, int sp, int64_t work) {
    const int lane = (int)threadIdx.x & 31;
    const int wave = (int)threadIdx.x >> 5;
    const int64_t idx = (int64_t)blockIdx.x * 4 + wave;
    if (idx >= work) return;
    pdl_wait();

    const int64_t row = idx / nkb;
    const int g = (int)(idx % nkb);
    float v[SUB][4];
    int64_t c0[SUB];
#pragma unroll
    for (int b = 0; b < SUB; ++b) {
        const int col = (g * SUB + b) * kHad + lane * 4;
        c0[b] = row * qp + col;
        ld_bf4(x + row * xp + col, v[b]);
        fwht128_lane4(v[b], lane);
    }
    quant_group_i8<SUB>(v, q, s + row * sp + g, c0, lane);
    pdl_launch_dependents();
}

template <bool WF32, bool RES, bool WOUT, int SUB>
__global__ __launch_bounds__(kNormThr) void rmsnorm_had_quant_kernel(
    const uint16_t* __restrict__ x, uint16_t* __restrict__ res, const void* __restrict__ w,
    uint16_t* __restrict__ ob, int8_t* __restrict__ q, float* __restrict__ s,
    int n, int nkb, float eps, float wadd, int xp, int rp, int yp, int qp, int sp) {
    constexpr int kNW = kNormThr / 32;
    __shared__ float red[kNW];

    const int lane = (int)threadIdx.x & 31;
    const int wave = (int)threadIdx.x >> 5;
    const int row  = (int)blockIdx.x;
    pdl_wait();

    const uint16_t* xr = x + (int64_t)row * xp;
    uint16_t* rr = RES ? (res + (int64_t)row * rp) : nullptr;
    const uint16_t* nr = RES ? rr : xr;

    float ss = 0.0f;
    for (int g = wave; g < nkb; g += kNW) {
#pragma unroll
        for (int b = 0; b < SUB; ++b) {
            const int col = (g * SUB + b) * kHad + lane * 4;
            float v[4];
            ld_bf4(xr + col, v);
            if constexpr (RES) {
                float rv[4];
                ld_bf4(rr + col, rv);
                uint16_t h[4];
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const float sum = v[j] + rv[j];
                    h[j] = f32_to_bf16(sum);
                    v[j] = bf16_to_f32(h[j]);
                }
                st_bf4(rr + col, h);
            }
#pragma unroll
            for (int j = 0; j < 4; ++j) ss += v[j] * v[j];
        }
    }
    ss = wave_sum(ss);
    if (lane == 0) red[wave] = ss;
    __syncthreads();

    float total = 0.0f;
    if (wave == 0) {
        total = lane < kNW ? red[lane] : 0.0f;
        total = wave_sum(total);
        if (lane == 0) red[0] = rsqrtf(total / (float)n + eps);
    }
    __syncthreads();
    const float inv_rms = red[0];

    uint16_t* yr = WOUT ? (ob + (int64_t)row * yp) : nullptr;
    for (int g = wave; g < nkb; g += kNW) {
        float v[SUB][4];
        int64_t c0[SUB];
#pragma unroll
        for (int b = 0; b < SUB; ++b) {
            const int col = (g * SUB + b) * kHad + lane * 4;
            c0[b] = (int64_t)row * qp + col;
            ld_bf4(nr + col, v[b]);
            float gw[4];
            if constexpr (WF32) {
                const float* wf = reinterpret_cast<const float*>(w) + col;
#pragma unroll
                for (int j = 0; j < 4; ++j) gw[j] = wf[j] + wadd;
            } else {
                ld_bf4_unaligned(reinterpret_cast<const uint16_t*>(w) + col, gw);
#pragma unroll
                for (int j = 0; j < 4; ++j) gw[j] += wadd;
            }
            uint16_t h[4];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float yv = (v[b][j] * inv_rms) * gw[j];
                h[j] = f32_to_bf16(yv);
                v[b][j] = bf16_to_f32(h[j]);
            }
            if constexpr (WOUT) st_bf4(yr + col, h);
            fwht128_lane4(v[b], lane);
        }
        quant_group_i8<SUB>(v, q, s + (int64_t)row * sp + g, c0, lane);
    }
    pdl_launch_dependents();
}

/* ACT == 0: silu, ACT == 1: sigmoid */
template <int ACT, bool WOUT, int SUB>
__global__ __launch_bounds__(kThr) void gated_had_quant_kernel(
    const uint16_t* __restrict__ gu, uint16_t* __restrict__ ob, int8_t* __restrict__ q,
    float* __restrict__ s, int n, int nkb, int gp, int yp, int qp, int sp, int64_t work) {
    const int lane = (int)threadIdx.x & 31;
    const int wave = (int)threadIdx.x >> 5;
    const int64_t idx = (int64_t)blockIdx.x * 4 + wave;
    if (idx >= work) return;

    const int64_t row = idx / nkb;
    const int g = (int)(idx % nkb);
    float v[SUB][4];
    int64_t c0[SUB];
#pragma unroll
    for (int b = 0; b < SUB; ++b) {
        const int col = (g * SUB + b) * kHad + lane * 4;
        c0[b] = row * qp + col;
        float ga[4], up[4];
        ld_bf4(gu + row * gp + col, ga);
        ld_bf4(gu + row * gp + n + col, up);
        uint16_t h[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float sig = 1.0f / (1.0f + expf(-ga[j]));
            const float act = (ACT == 0) ? (ga[j] * sig) : sig;
            h[j] = f32_to_bf16(act * up[j]);
            v[b][j] = bf16_to_f32(h[j]);
        }
        if constexpr (WOUT) st_bf4(ob + row * yp + col, h);
        fwht128_lane4(v[b], lane);
    }
    quant_group_i8<SUB>(v, q, s + row * sp + g, c0, lane);
}

template <int ACT, bool WOUT, int SUB>
__global__ __launch_bounds__(kThr) void gate_had_quant_kernel(
    const uint16_t* __restrict__ gate, const uint16_t* __restrict__ x, uint16_t* __restrict__ ob,
    int8_t* __restrict__ q, float* __restrict__ s, int nkb, int gp, int xp, int yp, int qp,
    int sp, int64_t work) {
    const int lane = (int)threadIdx.x & 31;
    const int wave = (int)threadIdx.x >> 5;
    const int64_t idx = (int64_t)blockIdx.x * 4 + wave;
    if (idx >= work) return;

    const int64_t row = idx / nkb;
    const int g = (int)(idx % nkb);
    float v[SUB][4];
    int64_t c0[SUB];
#pragma unroll
    for (int b = 0; b < SUB; ++b) {
        const int col = (g * SUB + b) * kHad + lane * 4;
        c0[b] = row * qp + col;
        float ga[4], xv[4];
        ld_bf4(gate + row * gp + col, ga);
        ld_bf4(x + row * xp + col, xv);
        uint16_t h[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float sig = 1.0f / (1.0f + expf(-ga[j]));
            /* gate_had_quant narrows the activation to bf16 before multiplying (matching libref). */
            const float act = bf16_to_f32(f32_to_bf16((ACT == 0) ? (ga[j] * sig) : sig));
            h[j] = f32_to_bf16(act * xv[j]);
            v[b][j] = bf16_to_f32(h[j]);
        }
        if constexpr (WOUT) st_bf4(ob + row * yp + col, h);
        fwht128_lane4(v[b], lane);
    }
    quant_group_i8<SUB>(v, q, s + row * sp + g, c0, lane);
}

/* ================================================================== FP8 E4M3 group-128 quantizers */
__device__ __forceinline__ uint32_t pack_e4m3x4(float v0, float v1, float v2, float v3) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    uint16_t lo, hi;
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(lo) : "f"(v0), "f"(v1));
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(hi) : "f"(v2), "f"(v3));
    return (uint32_t)lo | ((uint32_t)hi << 16);
#else
    return (f32_to_e4m3(v0) & 0xffu) | ((f32_to_e4m3(v1) & 0xffu) << 8) |
           ((f32_to_e4m3(v2) & 0xffu) << 16) | ((f32_to_e4m3(v3) & 0xffu) << 24);
#endif
}

__global__ __launch_bounds__(kThr) void quant_act_fp8_kernel(
    const uint16_t* __restrict__ x, uint8_t* __restrict__ q, float* __restrict__ s,
    int nkb, int xp, int qp, int sp, int64_t work) {
    const int lane = (int)threadIdx.x & 31;
    const int wave = (int)threadIdx.x >> 5;
    const int64_t idx = (int64_t)blockIdx.x * 4 + wave;
    if (idx >= work) return;
    pdl_wait();

    const int64_t row = idx / nkb;
    const int g = (int)(idx % nkb);
    const int col = g * 128 + lane * 4;
    float v[4];
    ld_bf4(x + row * xp + col, v);
    float m = fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3])));
    m = wave_max(m);
    const float sc = m > 0.0f ? m * (1.0f / 448.0f) : 1.0f;
    const float inv = 1.0f / sc;
    if (lane == 0) s[row * sp + g] = sc;
    *reinterpret_cast<uint32_t*>(q + row * qp + col) =
        pack_e4m3x4(v[0] * inv, v[1] * inv, v[2] * inv, v[3] * inv);
    pdl_launch_dependents();
}

template <int ACT, bool WOUT>
__global__ __launch_bounds__(kThr) void gated_quant_fp8_kernel(
    const uint16_t* __restrict__ gu, uint16_t* __restrict__ ob, uint8_t* __restrict__ q,
    float* __restrict__ s, int n, int nkb, int gp, int yp, int qp, int sp, int64_t work) {
    const int lane = (int)threadIdx.x & 31;
    const int wave = (int)threadIdx.x >> 5;
    const int64_t idx = (int64_t)blockIdx.x * 4 + wave;
    if (idx >= work) return;
    pdl_wait();

    const int64_t row = idx / nkb;
    const int g = (int)(idx % nkb);
    const int col = g * 128 + lane * 4;
    float ga[4], up[4], v[4];
    ld_bf4(gu + row * gp + col, ga);
    ld_bf4(gu + row * gp + n + col, up);
    uint16_t h[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        float act;
        if constexpr (ACT == 2) {
            const float x = ga[j];
            act = 0.5f * x * (1.0f + tanhf(0.7978845608028654f * (x + 0.044715f * x * x * x)));
        } else {
            const float sig = 1.0f / (1.0f + expf(-ga[j]));
            act = (ACT == 0) ? (ga[j] * sig) : sig;
        }
        h[j] = f32_to_bf16(act * up[j]);
        v[j] = bf16_to_f32(h[j]);
    }
    if constexpr (WOUT) st_bf4(ob + row * yp + col, h);
    float m = fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3])));
    m = wave_max(m);
    const float sc = m > 0.0f ? m * (1.0f / 448.0f) : 1.0f;
    const float inv = 1.0f / sc;
    if (lane == 0) s[row * sp + g] = sc;
    *reinterpret_cast<uint32_t*>(q + row * qp + col) =
        pack_e4m3x4(v[0] * inv, v[1] * inv, v[2] * inv, v[3] * inv);
    pdl_launch_dependents();
}

template <bool WF32, bool RES, bool WOUT>
__global__ __launch_bounds__(kNormThr) void rmsnorm_quant_fp8_kernel(
    const uint16_t* __restrict__ x, uint16_t* __restrict__ res, const void* __restrict__ w,
    uint16_t* __restrict__ ob, uint8_t* __restrict__ q, float* __restrict__ s,
    int n, int nkb, float eps, float wadd, int xp, int rp, int yp, int qp, int sp) {
    constexpr int kNW = kNormThr / 32;
    __shared__ float red[kNW];
    const int lane = (int)threadIdx.x & 31;
    const int wave = (int)threadIdx.x >> 5;
    const int row  = (int)blockIdx.x;
    pdl_wait();

    const uint16_t* xr = x + (int64_t)row * xp;
    uint16_t* rr = RES ? (res + (int64_t)row * rp) : nullptr;
    const uint16_t* nr = RES ? rr : xr;

    float ss = 0.0f;
    for (int g = wave; g < nkb; g += kNW) {
        const int col = g * 128 + lane * 4;
        float v[4];
        ld_bf4(xr + col, v);
        if constexpr (RES) {
            float rv[4];
            ld_bf4(rr + col, rv);
            uint16_t h[4];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                h[j] = f32_to_bf16(v[j] + rv[j]);
                v[j] = bf16_to_f32(h[j]);
            }
            st_bf4(rr + col, h);
        }
#pragma unroll
        for (int j = 0; j < 4; ++j) ss += v[j] * v[j];
    }
    ss = wave_sum(ss);
    if (lane == 0) red[wave] = ss;
    __syncthreads();
    if (wave == 0) {
        float tot = lane < kNW ? red[lane] : 0.0f;
        tot = wave_sum(tot);
        if (lane == 0) red[0] = rsqrtf(tot / (float)n + eps);
    }
    __syncthreads();
    const float inv_rms = red[0];

    uint16_t* yr = WOUT ? (ob + (int64_t)row * yp) : nullptr;
    for (int g = wave; g < nkb; g += kNW) {
        const int col = g * 128 + lane * 4;
        float v[4], gw[4];
        ld_bf4(nr + col, v);
        if constexpr (WF32) {
            const float* wf = reinterpret_cast<const float*>(w) + col;
#pragma unroll
            for (int j = 0; j < 4; ++j) gw[j] = wf[j] + wadd;
        } else {
            ld_bf4_unaligned(reinterpret_cast<const uint16_t*>(w) + col, gw);
#pragma unroll
            for (int j = 0; j < 4; ++j) gw[j] += wadd;
        }
        uint16_t h[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            h[j] = f32_to_bf16((v[j] * inv_rms) * gw[j]);
            v[j] = bf16_to_f32(h[j]);
        }
        if constexpr (WOUT) st_bf4(yr + col, h);
        float m = fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3])));
        m = wave_max(m);
        const float sc = m > 0.0f ? m * (1.0f / 448.0f) : 1.0f;
        const float inv = 1.0f / sc;
        if (lane == 0) s[(int64_t)row * sp + g] = sc;
        *reinterpret_cast<uint32_t*>(q + (int64_t)row * qp + col) =
            pack_e4m3x4(v[0] * inv, v[1] * inv, v[2] * inv, v[3] * inv);
    }
    pdl_launch_dependents();
}

/* ================================================================== host validation helpers */
struct QPlan {
    int sub;
    int64_t nkb;
    int64_t qp;
    int64_t sp;
};

int q_plan_i8(const RadArgs* a, int64_t n, int64_t rows, const RadTensor* Q, const RadTensor* S,
              QPlan* out) {
    if (!Q || !S) return RAD_E_INVAL;
    if (Q->dtype != RAD_I8 || S->dtype != RAD_F32) return RAD_E_DTYPE;
    const int64_t grp = cu_geti_or(a, "group", 256);
    if (grp != 128 && grp != 256) return RAD_E_UNSUPPORTED;
    if (n <= 0 || (n % grp) != 0 || rows <= 0) return RAD_E_SHAPE;
    const int64_t nkb = n / grp;
    int64_t qp = 0, sp = 0;
    if (!cu_row_pitch(Q, n, rows, &qp) || !cu_row_pitch(S, nkb, rows, &sp)) return RAD_E_STRIDE;
    if (((uintptr_t)Q->data & 3u) != 0 || (qp & 3) != 0) return RAD_E_STRIDE;
    out->sub = (int)(grp / 128);
    out->nkb = nkb;
    out->qp = qp;
    out->sp = sp;
    return RAD_OK;
}

int q_bf16_plane(const RadTensor* t, int64_t cols, int64_t rows, int64_t* pitch) {
    if (t->dtype != RAD_BF16) return RAD_E_DTYPE;
    if (!cu_row_pitch(t, cols, rows, pitch)) return RAD_E_STRIDE;
    if (((uintptr_t)t->data & 3u) != 0 || (*pitch & 1) != 0) return RAD_E_STRIDE;
    return RAD_OK;
}

int q_act(const RadArgs* a, int dflt) {
    const char* s = cu_gets(a, "act");
    if (!s) return dflt;
    if (std::strcmp(s, "silu") == 0) return 0;
    if (std::strcmp(s, "sigmoid") == 0) return 1;
    if (std::strcmp(s, "gelu_tanh") == 0) return 2;
    return -1;
}

bool q_dtype_bf16(const RadArgs* a) {
    const char* s = cu_gets(a, "dtype");
    return !s || std::strcmp(s, "bf16") == 0;
}

}  // namespace

extern "C" int cu_rad_quant_act_i8g(const RadArgs* a, RadStream stream) {
    if (!a) return RAD_E_INVAL;
    const RadTensor* X = cu_opt(a, 0);
    const RadTensor* Q = cu_opt(a, 1);
    const RadTensor* S = cu_opt(a, 2);
    if (!X || !q_dtype_bf16(a)) return RAD_E_INVAL;
    const int64_t n = cu_geti_or(a, "n", 0);
    if (n <= 0 || cu_numel(X) % n) return RAD_E_SHAPE;
    const int64_t rows = cu_numel(X) / n;

    QPlan pl;
    int rc = q_plan_i8(a, n, rows, Q, S, &pl);
    if (rc != RAD_OK) return rc;
    int64_t xp = 0;
    if ((rc = q_bf16_plane(X, n, rows, &xp)) != RAD_OK) return rc;

    const int64_t work = rows * pl.nkb;
    const unsigned grid = (unsigned)((work + 3) / 4);
    cudaStream_t cs = (cudaStream_t)stream;
    if (pl.sub == 1)
        launch_pdl(quant_act_i8g_kernel<1>, dim3(grid), dim3(kThr), 0, cs,
                   (const uint16_t*)X->data, (int8_t*)Q->data, (float*)S->data,
                   (int)pl.nkb, (int)xp, (int)pl.qp, (int)pl.sp, work);
    else
        launch_pdl(quant_act_i8g_kernel<2>, dim3(grid), dim3(kThr), 0, cs,
                   (const uint16_t*)X->data, (int8_t*)Q->data, (float*)S->data,
                   (int)pl.nkb, (int)xp, (int)pl.qp, (int)pl.sp, work);
    return cudaGetLastError() == cudaSuccess ? RAD_OK : RAD_E_DEVICE;
}

extern "C" int cu_rad_had_quant_act_i8g(const RadArgs* a, RadStream stream) {
    if (!a) return RAD_E_INVAL;
    const RadTensor* X = cu_opt(a, 0);
    const RadTensor* Q = cu_opt(a, 1);
    const RadTensor* S = cu_opt(a, 2);
    if (!X || !q_dtype_bf16(a)) return RAD_E_INVAL;
    const int64_t n = cu_geti_or(a, "n", 0);
    if (n <= 0 || cu_numel(X) % n) return RAD_E_SHAPE;
    const int64_t rows = cu_numel(X) / n;

    QPlan pl;
    int rc = q_plan_i8(a, n, rows, Q, S, &pl);
    if (rc != RAD_OK) return rc;
    int64_t xp = 0;
    if ((rc = q_bf16_plane(X, n, rows, &xp)) != RAD_OK) return rc;

    const int64_t work = rows * pl.nkb;
    const unsigned grid = (unsigned)((work + 3) / 4);
    cudaStream_t cs = (cudaStream_t)stream;
    if (pl.sub == 1)
        launch_pdl(had_quant_act_kernel<1>, dim3(grid), dim3(kThr), 0, cs,
                   (const uint16_t*)X->data, (int8_t*)Q->data, (float*)S->data,
                   (int)pl.nkb, (int)xp, (int)pl.qp, (int)pl.sp, work);
    else
        launch_pdl(had_quant_act_kernel<2>, dim3(grid), dim3(kThr), 0, cs,
                   (const uint16_t*)X->data, (int8_t*)Q->data, (float*)S->data,
                   (int)pl.nkb, (int)xp, (int)pl.qp, (int)pl.sp, work);
    return cudaGetLastError() == cudaSuccess ? RAD_OK : RAD_E_DEVICE;
}

extern "C" int cu_rad_rmsnorm_had_quant_i8g(const RadArgs* a, RadStream stream) {
    if (!a) return RAD_E_INVAL;
    const RadTensor* X  = cu_opt(a, 0);
    const RadTensor* R  = cu_opt(a, 1);
    const RadTensor* W  = cu_opt(a, 2);
    const RadTensor* Q  = cu_opt(a, 3);
    const RadTensor* S  = cu_opt(a, 4);
    const RadTensor* OB = cu_opt(a, 5);
    if (!X || !W || !q_dtype_bf16(a)) return RAD_E_INVAL;
    const int64_t n = cu_geti_or(a, "n", 0);
    if (n <= 0 || cu_numel(X) % n) return RAD_E_SHAPE;
    const int64_t rows = cu_numel(X) / n;

    QPlan pl;
    int rc = q_plan_i8(a, n, rows, Q, S, &pl);
    if (rc != RAD_OK) return rc;
    int64_t xp = 0, rp = 0, yp = 0;
    if ((rc = q_bf16_plane(X, n, rows, &xp)) != RAD_OK) return rc;
    if (R && (rc = q_bf16_plane(R, n, rows, &rp)) != RAD_OK) return rc;
    if (OB && (rc = q_bf16_plane(OB, n, rows, &yp)) != RAD_OK) return rc;
    if (W->dtype != RAD_F32 && W->dtype != RAD_BF16) return RAD_E_DTYPE;
    if (cu_numel(W) < n || W->rank < 1 || W->stride[W->rank - 1] != 1) return RAD_E_STRIDE;

    const float eps = (float)rad_args_getf_or(a, "eps", 1e-6);
    const float wadd = (float)rad_args_getf_or(a, "wadd", 0.0);
    const bool wf32 = W->dtype == RAD_F32;
    cudaStream_t cs = (cudaStream_t)stream;

#define CU_NORM(WF, RS, WO, SUB)                                                                    \
    launch_pdl(rmsnorm_had_quant_kernel<WF, RS, WO, SUB>, dim3((unsigned)rows), dim3(kNormThr),     \
               0, cs, (const uint16_t*)X->data, R ? (uint16_t*)R->data : nullptr, W->data,          \
               OB ? (uint16_t*)OB->data : nullptr, (int8_t*)Q->data, (float*)S->data, (int)n,       \
               (int)pl.nkb, eps, wadd, (int)xp, (int)rp, (int)yp, (int)pl.qp, (int)pl.sp)
#define CU_NORM_SUB(SUB)                                                                            \
    do {                                                                                            \
        if (wf32) {                                                                                 \
            if (R && OB) CU_NORM(true, true, true, SUB);                                            \
            else if (R)  CU_NORM(true, true, false, SUB);                                           \
            else if (OB) CU_NORM(true, false, true, SUB);                                           \
            else         CU_NORM(true, false, false, SUB);                                          \
        } else {                                                                                    \
            if (R && OB) CU_NORM(false, true, true, SUB);                                           \
            else if (R)  CU_NORM(false, true, false, SUB);                                          \
            else if (OB) CU_NORM(false, false, true, SUB);                                          \
            else         CU_NORM(false, false, false, SUB);                                         \
        }                                                                                           \
    } while (0)
    if (pl.sub == 1) CU_NORM_SUB(1);
    else             CU_NORM_SUB(2);
#undef CU_NORM_SUB
#undef CU_NORM
    return cudaGetLastError() == cudaSuccess ? RAD_OK : RAD_E_DEVICE;
}

extern "C" int cu_rad_gated_had_quant_i8g(const RadArgs* a, RadStream stream) {
    if (!a) return RAD_E_INVAL;
    const RadTensor* GU = cu_opt(a, 0);
    const RadTensor* Q  = cu_opt(a, 1);
    const RadTensor* S  = cu_opt(a, 2);
    const RadTensor* OB = cu_opt(a, 3);
    if (!GU || !q_dtype_bf16(a)) return RAD_E_INVAL;
    const int act = q_act(a, 0);
    if (act < 0 || act > 1) return RAD_E_UNSUPPORTED;

    const int64_t n = cu_geti_or(a, "n", 0);
    if (n <= 0 || cu_numel(GU) % (2 * n)) return RAD_E_SHAPE;
    const int64_t rows = cu_numel(GU) / (2 * n);

    QPlan pl;
    int rc = q_plan_i8(a, n, rows, Q, S, &pl);
    if (rc != RAD_OK) return rc;
    int64_t gp = 0, yp = 0;
    if ((rc = q_bf16_plane(GU, 2 * n, rows, &gp)) != RAD_OK) return rc;
    if (OB && (rc = q_bf16_plane(OB, n, rows, &yp)) != RAD_OK) return rc;

    const int64_t work = rows * pl.nkb;
    const unsigned grid = (unsigned)((work + 3) / 4);
    cudaStream_t cs = (cudaStream_t)stream;
#define CU_GATED(A, WO, SUB)                                                                        \
    gated_had_quant_kernel<A, WO, SUB><<<grid, kThr, 0, cs>>>(                                      \
        (const uint16_t*)GU->data, OB ? (uint16_t*)OB->data : nullptr, (int8_t*)Q->data,            \
        (float*)S->data, (int)n, (int)pl.nkb, (int)gp, (int)yp, (int)pl.qp, (int)pl.sp, work)
#define CU_GATED_SUB(SUB)                                                                           \
    do {                                                                                            \
        if (act == 0) { if (OB) CU_GATED(0, true, SUB); else CU_GATED(0, false, SUB); }             \
        else          { if (OB) CU_GATED(1, true, SUB); else CU_GATED(1, false, SUB); }             \
    } while (0)
    if (pl.sub == 1) CU_GATED_SUB(1);
    else             CU_GATED_SUB(2);
#undef CU_GATED_SUB
#undef CU_GATED
    return cudaGetLastError() == cudaSuccess ? RAD_OK : RAD_E_DEVICE;
}

extern "C" int cu_rad_gate_had_quant_i8g(const RadArgs* a, RadStream stream) {
    if (!a) return RAD_E_INVAL;
    const RadTensor* G  = cu_opt(a, 0);
    const RadTensor* X  = cu_opt(a, 1);
    const RadTensor* Q  = cu_opt(a, 2);
    const RadTensor* S  = cu_opt(a, 3);
    const RadTensor* OB = cu_opt(a, 4);
    if (!G || !X || !q_dtype_bf16(a)) return RAD_E_INVAL;
    const int act = q_act(a, 1);
    if (act < 0 || act > 1) return RAD_E_UNSUPPORTED;
    if (cu_geti_or(a, "x_groups", 1) != 1) return RAD_E_UNSUPPORTED;

    const int64_t n = cu_geti_or(a, "n", 0);
    if (n <= 0 || cu_numel(X) % n) return RAD_E_SHAPE;
    const int64_t rows = cu_numel(X) / n;

    QPlan pl;
    int rc = q_plan_i8(a, n, rows, Q, S, &pl);
    if (rc != RAD_OK) return rc;
    int64_t gp = 0, xp = 0, yp = 0;
    if ((rc = q_bf16_plane(G, n, rows, &gp)) != RAD_OK) return rc;
    if ((rc = q_bf16_plane(X, n, rows, &xp)) != RAD_OK) return rc;
    if (OB && (rc = q_bf16_plane(OB, n, rows, &yp)) != RAD_OK) return rc;

    const int64_t work = rows * pl.nkb;
    const unsigned grid = (unsigned)((work + 3) / 4);
    cudaStream_t cs = (cudaStream_t)stream;
#define CU_GATE(A, WO, SUB)                                                                         \
    gate_had_quant_kernel<A, WO, SUB><<<grid, kThr, 0, cs>>>(                                       \
        (const uint16_t*)G->data, (const uint16_t*)X->data, OB ? (uint16_t*)OB->data : nullptr,     \
        (int8_t*)Q->data, (float*)S->data, (int)pl.nkb, (int)gp, (int)xp, (int)yp, (int)pl.qp,      \
        (int)pl.sp, work)
#define CU_GATE_SUB(SUB)                                                                            \
    do {                                                                                            \
        if (act == 0) { if (OB) CU_GATE(0, true, SUB); else CU_GATE(0, false, SUB); }               \
        else          { if (OB) CU_GATE(1, true, SUB); else CU_GATE(1, false, SUB); }               \
    } while (0)
    if (pl.sub == 1) CU_GATE_SUB(1);
    else             CU_GATE_SUB(2);
#undef CU_GATE_SUB
#undef CU_GATE
    return cudaGetLastError() == cudaSuccess ? RAD_OK : RAD_E_DEVICE;
}

extern "C" int cu_rad_quant_act_fp8(const RadArgs* a, RadStream stream) {
    if (!a) return RAD_E_INVAL;
    const RadTensor* X = cu_opt(a, 0);
    const RadTensor* Q = cu_opt(a, 1);
    const RadTensor* S = cu_opt(a, 2);
    if (!X || !Q || !S || !q_dtype_bf16(a)) return RAD_E_INVAL;
    if (Q->dtype != RAD_F8E4M3 || S->dtype != RAD_F32) return RAD_E_DTYPE;
    const int64_t grp = cu_geti_or(a, "group", 128);
    const int64_t n = cu_geti_or(a, "n", 0);
    if (grp != 128 || n <= 0 || (n % 128) != 0 || cu_numel(X) % n) return RAD_E_SHAPE;
    const int64_t rows = cu_numel(X) / n;
    const int64_t nkb = n / 128;
    int64_t xp = 0, qp = 0, sp = 0;
    int rc = q_bf16_plane(X, n, rows, &xp);
    if (rc != RAD_OK) return rc;
    if (!cu_row_pitch(Q, n, rows, &qp) || !cu_row_pitch(S, nkb, rows, &sp)) return RAD_E_STRIDE;
    if (((uintptr_t)Q->data & 3u) != 0 || (qp & 3) != 0) return RAD_E_STRIDE;

    const int64_t work = rows * nkb;
    const unsigned grid = (unsigned)((work + 3) / 4);
    launch_pdl(quant_act_fp8_kernel, dim3(grid), dim3(kThr), 0, (cudaStream_t)stream,
               (const uint16_t*)X->data, (uint8_t*)Q->data, (float*)S->data,
               (int)nkb, (int)xp, (int)qp, (int)sp, work);
    return cudaGetLastError() == cudaSuccess ? RAD_OK : RAD_E_DEVICE;
}

extern "C" int cu_rad_gated_quant_fp8(const RadArgs* a, RadStream stream) {
    if (!a) return RAD_E_INVAL;
    const RadTensor* GU = cu_opt(a, 0);
    const RadTensor* Q  = cu_opt(a, 1);
    const RadTensor* S  = cu_opt(a, 2);
    const RadTensor* OB = cu_opt(a, 3);
    if (!GU || !Q || !S || !q_dtype_bf16(a)) return RAD_E_INVAL;
    if (Q->dtype != RAD_F8E4M3 || S->dtype != RAD_F32) return RAD_E_DTYPE;
    const int act = q_act(a, 0);
    if (act < 0) return RAD_E_UNSUPPORTED;
    const int64_t grp = cu_geti_or(a, "group", 128);
    const int64_t n = cu_geti_or(a, "n", 0);
    if (grp != 128 || n <= 0 || (n % 128) != 0 || cu_numel(GU) % (2 * n)) return RAD_E_SHAPE;
    const int64_t rows = cu_numel(GU) / (2 * n);
    const int64_t nkb = n / 128;
    int64_t gp = 0, yp = 0, qp = 0, sp = 0;
    int rc = q_bf16_plane(GU, 2 * n, rows, &gp);
    if (rc != RAD_OK) return rc;
    if (OB && (rc = q_bf16_plane(OB, n, rows, &yp)) != RAD_OK) return rc;
    if (!cu_row_pitch(Q, n, rows, &qp) || !cu_row_pitch(S, nkb, rows, &sp)) return RAD_E_STRIDE;
    if (((uintptr_t)Q->data & 3u) != 0 || (qp & 3) != 0) return RAD_E_STRIDE;

    const int64_t work = rows * nkb;
    const unsigned grid = (unsigned)((work + 3) / 4);
    cudaStream_t cs = (cudaStream_t)stream;
#define CU_GQFP8(A, WO)                                                                             \
    launch_pdl(gated_quant_fp8_kernel<A, WO>, dim3(grid), dim3(kThr), 0, cs,                        \
               (const uint16_t*)GU->data, OB ? (uint16_t*)OB->data : nullptr, (uint8_t*)Q->data,    \
               (float*)S->data, (int)n, (int)nkb, (int)gp, (int)yp, (int)qp, (int)sp, work)
    if (act == 0)      { if (OB) CU_GQFP8(0, true); else CU_GQFP8(0, false); }
    else if (act == 1) { if (OB) CU_GQFP8(1, true); else CU_GQFP8(1, false); }
    else               { if (OB) CU_GQFP8(2, true); else CU_GQFP8(2, false); }
#undef CU_GQFP8
    return cudaGetLastError() == cudaSuccess ? RAD_OK : RAD_E_DEVICE;
}

extern "C" int cu_rad_rmsnorm_quant_fp8(const RadArgs* a, RadStream stream) {
    if (!a) return RAD_E_INVAL;
    const RadTensor* X  = cu_opt(a, 0);
    const RadTensor* R  = cu_opt(a, 1);
    const RadTensor* W  = cu_opt(a, 2);
    const RadTensor* Q  = cu_opt(a, 3);
    const RadTensor* S  = cu_opt(a, 4);
    const RadTensor* OB = cu_opt(a, 5);
    if (!X || !W || !Q || !S || !q_dtype_bf16(a)) return RAD_E_INVAL;
    if (Q->dtype != RAD_F8E4M3 || S->dtype != RAD_F32) return RAD_E_DTYPE;
    const int64_t grp = cu_geti_or(a, "group", 128);
    const int64_t n = cu_geti_or(a, "n", 0);
    if (grp != 128 || n <= 0 || (n % 128) != 0 || cu_numel(X) % n) return RAD_E_SHAPE;
    const int64_t rows = cu_numel(X) / n;
    const int64_t nkb = n / 128;
    int64_t xp = 0, rp = 0, yp = 0, qp = 0, sp = 0;
    int rc = q_bf16_plane(X, n, rows, &xp);
    if (rc != RAD_OK) return rc;
    if (R && (rc = q_bf16_plane(R, n, rows, &rp)) != RAD_OK) return rc;
    if (OB && (rc = q_bf16_plane(OB, n, rows, &yp)) != RAD_OK) return rc;
    if (!cu_row_pitch(Q, n, rows, &qp) || !cu_row_pitch(S, nkb, rows, &sp)) return RAD_E_STRIDE;
    if (((uintptr_t)Q->data & 3u) != 0 || (qp & 3) != 0) return RAD_E_STRIDE;
    if (W->dtype != RAD_F32 && W->dtype != RAD_BF16) return RAD_E_DTYPE;
    if (cu_numel(W) < n || W->rank < 1 || W->stride[W->rank - 1] != 1) return RAD_E_STRIDE;

    const float eps = (float)rad_args_getf_or(a, "eps", 1e-6);
    const float wadd = (float)rad_args_getf_or(a, "wadd", 0.0);
    const bool wf32 = W->dtype == RAD_F32;
    cudaStream_t cs = (cudaStream_t)stream;

#define CU_NFP8(WF, RS, WO)                                                                         \
    launch_pdl(rmsnorm_quant_fp8_kernel<WF, RS, WO>, dim3((unsigned)rows), dim3(kNormThr), 0, cs,   \
               (const uint16_t*)X->data, R ? (uint16_t*)R->data : nullptr, W->data,                 \
               OB ? (uint16_t*)OB->data : nullptr, (uint8_t*)Q->data, (float*)S->data, (int)n,      \
               (int)nkb, eps, wadd, (int)xp, (int)rp, (int)yp, (int)qp, (int)sp)
    if (wf32) {
        if (R && OB) CU_NFP8(true, true, true);
        else if (R)  CU_NFP8(true, true, false);
        else if (OB) CU_NFP8(true, false, true);
        else         CU_NFP8(true, false, false);
    } else {
        if (R && OB) CU_NFP8(false, true, true);
        else if (R)  CU_NFP8(false, true, false);
        else if (OB) CU_NFP8(false, false, true);
        else         CU_NFP8(false, false, false);
    }
#undef CU_NFP8
    return cudaGetLastError() == cudaSuccess ? RAD_OK : RAD_E_DEVICE;
}

/* ================================================================== gelu_mul_quant_i8g & rmsnorm_quant_i8g (PDL2) */
namespace {

template <bool WOUT>
__global__ __launch_bounds__(kThr) void gelu_mul_quant_i8g_kernel(
    const uint16_t* __restrict__ gu, uint16_t* __restrict__ ob, int8_t* __restrict__ q,
    float* __restrict__ s, int n, int nkb, int gp, int yp, int qp, int sp, int64_t work) {
    const int lane = (int)threadIdx.x & 31;
    const int wave = (int)threadIdx.x >> 5;
    const int64_t idx = (int64_t)blockIdx.x * 4 + wave;
    pdl_wait();
    if (idx < work) {
        const int64_t row = idx / nkb;
        const int g = (int)(idx % nkb);
        const int col = g * kHad + lane * 4;
        float ga[4], up[4], v[1][4];
        ld_bf4(gu + row * gp + col, ga);
        ld_bf4(gu + row * gp + n + col, up);
        uint16_t h[4];
        constexpr float k0 = 0.7978845608028654f;
        constexpr float k1 = 0.044715f;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float x = ga[j];
            const float gelu = 0.5f * x * (1.0f + tanhf(k0 * (x + k1 * x * x * x)));
            h[j] = f32_to_bf16(gelu * up[j]);
            v[0][j] = bf16_to_f32(h[j]);
        }
        if constexpr (WOUT) st_bf4(ob + row * yp + col, h);
        int64_t c0[1] = { row * qp + col };
        quant_group_i8<1>(v, q, s + row * sp + g, c0, lane);
    }
    pdl_launch_dependents();
}

template <bool WF32, bool RES, bool POST, bool SCL, bool WOUT>
__global__ __launch_bounds__(kNormThr) void rmsnorm_quant_i8g_kernel(
    const uint16_t* __restrict__ x, uint16_t* __restrict__ res, const void* __restrict__ w,
    const void* __restrict__ wp, const void* __restrict__ sc, int sc_f32,
    uint16_t* __restrict__ ob, int8_t* __restrict__ q, float* __restrict__ s,
    int n, int nkb, float eps, float wadd, int xp, int rp, int yp, int qp, int sp) {
    constexpr int kNW = kNormThr / 32;
    __shared__ float red[kNW];
    const int tid = (int)threadIdx.x;
    const int lane = tid & 31;
    const int wave = tid >> 5;
    const int row = (int)blockIdx.x;

    pdl_wait();
    const uint16_t* xr = x + (int64_t)row * xp;
    uint16_t* rr = RES ? (res + (int64_t)row * rp) : nullptr;
    const int n4 = n >> 2;

    float s1 = 0.0f;
    if constexpr (POST) {
        float ss1 = 0.0f;
        for (int i4 = tid; i4 < n4; i4 += kNormThr) {
            float v[4];
            ld_bf4(xr + i4 * 4, v);
#pragma unroll
            for (int j = 0; j < 4; ++j) ss1 += v[j] * v[j];
        }
        ss1 = wave_sum(ss1);
        if (lane == 0) red[wave] = ss1;
        __syncthreads();
        if (wave == 0) {
            float t = lane < kNW ? red[lane] : 0.0f;
            t = wave_sum(t);
            if (lane == 0) red[0] = rsqrtf(t / (float)n + eps);
        }
        __syncthreads();
        s1 = red[0];
    }

    const float sv = SCL ? (sc_f32 ? reinterpret_cast<const float*>(sc)[0]
                                   : bf16_to_f32(reinterpret_cast<const uint16_t*>(sc)[0]))
                         : 1.0f;

    float ss = 0.0f;
    for (int i4 = tid; i4 < n4; i4 += kNormThr) {
        const int col = i4 * 4;
        float v[4];
        ld_bf4(xr + col, v);
        if constexpr (RES) {
            if constexpr (POST) {
                float gp[4];
                if constexpr (WF32) {
                    const float* wf = reinterpret_cast<const float*>(wp) + col;
#pragma unroll
                    for (int j = 0; j < 4; ++j) gp[j] = wf[j] + wadd;
                } else {
                    ld_bf4_unaligned(reinterpret_cast<const uint16_t*>(wp) + col, gp);
#pragma unroll
                    for (int j = 0; j < 4; ++j) gp[j] += wadd;
                }
#pragma unroll
                for (int j = 0; j < 4; ++j) v[j] = bf16_to_f32(f32_to_bf16((v[j] * s1) * gp[j]));
            }
            float rv[4];
            ld_bf4(rr + col, rv);
            uint16_t h[4];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                float sum = bf16_to_f32(f32_to_bf16(rv[j] + v[j]));
                if constexpr (SCL) sum = bf16_to_f32(f32_to_bf16(sum * sv));
                h[j] = f32_to_bf16(sum);
                v[j] = bf16_to_f32(h[j]);
            }
            st_bf4(rr + col, h);
        }
#pragma unroll
        for (int j = 0; j < 4; ++j) ss += v[j] * v[j];
    }
    ss = wave_sum(ss);
    if (lane == 0) red[wave] = ss;
    __syncthreads();
    if (wave == 0) {
        float t = lane < kNW ? red[lane] : 0.0f;
        t = wave_sum(t);
        if (lane == 0) red[0] = rsqrtf(t / (float)n + eps);
    }
    __syncthreads();
    const float inv_rms = red[0];

    const uint16_t* nr = RES ? rr : xr;
    uint16_t* yr = WOUT ? (ob + (int64_t)row * yp) : nullptr;
    for (int g = wave; g < nkb; g += kNW) {
        const int col = g * kHad + lane * 4;
        float v[1][4], gw[4];
        ld_bf4(nr + col, v[0]);
        if constexpr (WF32) {
            const float* wf = reinterpret_cast<const float*>(w) + col;
#pragma unroll
            for (int j = 0; j < 4; ++j) gw[j] = wf[j] + wadd;
        } else {
            ld_bf4_unaligned(reinterpret_cast<const uint16_t*>(w) + col, gw);
#pragma unroll
            for (int j = 0; j < 4; ++j) gw[j] += wadd;
        }
        uint16_t h[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            h[j] = f32_to_bf16((v[0][j] * inv_rms) * gw[j]);
            v[0][j] = bf16_to_f32(h[j]);
        }
        if constexpr (WOUT) st_bf4(yr + col, h);
        int64_t c0[1] = { (int64_t)row * qp + col };
        quant_group_i8<1>(v, q, s + (int64_t)row * sp + g, c0, lane);
    }
    pdl_launch_dependents();
}

}  // namespace

extern "C" int cu_rad_gelu_mul_quant_i8g(const RadArgs* a, RadStream stream) {
    if (!a) return RAD_E_INVAL;
    const RadTensor* GU = cu_opt(a, 0);
    const RadTensor* Q  = cu_opt(a, 1);
    const RadTensor* S  = cu_opt(a, 2);
    const RadTensor* OB = cu_opt(a, 3);
    if (!GU || !Q || !S || !q_dtype_bf16(a)) return RAD_E_INVAL;
    if (Q->dtype != RAD_I8 || S->dtype != RAD_F32) return RAD_E_DTYPE;
    const int64_t n = cu_geti_or(a, "n", Q->rank >= 2 ? Q->shape[Q->rank - 1] : 0);
    if (n <= 0 || (n % 128) != 0 || cu_numel(GU) % (2 * n)) return RAD_E_SHAPE;
    const int64_t rows = cu_numel(GU) / (2 * n);
    const int64_t nkb = n / 128;
    int64_t gp = 0, yp = 0, qp = 0, sp = 0;
    int rc = q_bf16_plane(GU, 2 * n, rows, &gp);
    if (rc != RAD_OK) return rc;
    if (OB && (rc = q_bf16_plane(OB, n, rows, &yp)) != RAD_OK) return rc;
    if (!cu_row_pitch(Q, n, rows, &qp) || !cu_row_pitch(S, nkb, rows, &sp)) return RAD_E_STRIDE;
    if (((uintptr_t)Q->data & 3u) != 0 || (qp & 3) != 0) return RAD_E_STRIDE;
    const int64_t work = rows * nkb;
    const unsigned grid = (unsigned)((work + 3) / 4);
    cudaStream_t cs = (cudaStream_t)stream;
    if (OB)
        launch_pdl(gelu_mul_quant_i8g_kernel<true>, dim3(grid), dim3(kThr), 0, cs,
                   (const uint16_t*)GU->data, (uint16_t*)OB->data, (int8_t*)Q->data,
                   (float*)S->data, (int)n, (int)nkb, (int)gp, (int)yp, (int)qp, (int)sp, work);
    else
        launch_pdl(gelu_mul_quant_i8g_kernel<false>, dim3(grid), dim3(kThr), 0, cs,
                   (const uint16_t*)GU->data, nullptr, (int8_t*)Q->data,
                   (float*)S->data, (int)n, (int)nkb, (int)gp, 0, (int)qp, (int)sp, work);
    return cudaGetLastError() == cudaSuccess ? RAD_OK : RAD_E_DEVICE;
}

extern "C" int cu_rad_rmsnorm_quant_i8g(const RadArgs* a, RadStream stream) {
    if (!a) return RAD_E_INVAL;
    const RadTensor* X  = cu_opt(a, 0);
    const RadTensor* R  = cu_opt(a, 1);
    const RadTensor* W  = cu_opt(a, 2);
    const RadTensor* Q  = cu_opt(a, 3);
    const RadTensor* S  = cu_opt(a, 4);
    const RadTensor* OB = cu_opt(a, 5);
    const RadTensor* WP = cu_opt(a, 6);
    const RadTensor* SC = cu_opt(a, 7);
    if (!X || !W || !Q || !S || !q_dtype_bf16(a)) return RAD_E_INVAL;
    if ((WP || SC) && !R) return RAD_E_INVAL;
    if (Q->dtype != RAD_I8 || S->dtype != RAD_F32) return RAD_E_DTYPE;
    const int64_t n = cu_geti_or(a, "n", X->rank >= 2 ? X->shape[X->rank - 1] : 0);
    if (n <= 0 || (n % 128) != 0 || cu_numel(X) % n) return RAD_E_SHAPE;
    const int64_t rows = cu_numel(X) / n;
    const int64_t nkb = n / 128;
    int64_t xp = 0, rp = 0, yp = 0, qp = 0, sp = 0;
    int rc = q_bf16_plane(X, n, rows, &xp);
    if (rc != RAD_OK) return rc;
    if (R && (rc = q_bf16_plane(R, n, rows, &rp)) != RAD_OK) return rc;
    if (OB && (rc = q_bf16_plane(OB, n, rows, &yp)) != RAD_OK) return rc;
    if (!cu_row_pitch(Q, n, rows, &qp) || !cu_row_pitch(S, nkb, rows, &sp)) return RAD_E_STRIDE;
    if (((uintptr_t)Q->data & 3u) != 0 || (qp & 3) != 0) return RAD_E_STRIDE;
    if (W->dtype != RAD_F32 && W->dtype != RAD_BF16) return RAD_E_DTYPE;
    if (cu_numel(W) < n || W->rank < 1 || W->stride[W->rank - 1] != 1) return RAD_E_STRIDE;
    if (WP && (WP->dtype != W->dtype || cu_numel(WP) < n || WP->rank < 1 || WP->stride[WP->rank - 1] != 1))
        return RAD_E_SHAPE;
    if (SC && ((SC->dtype != RAD_F32 && SC->dtype != RAD_BF16) || cu_numel(SC) < 1))
        return RAD_E_SHAPE;

    const float eps = (float)rad_args_getf_or(a, "eps", 1e-6);
    const float wadd = (float)rad_args_getf_or(a, "wadd", 0.0);
    const bool wf32 = W->dtype == RAD_F32;
    const int sc_f32 = (SC && SC->dtype == RAD_F32) ? 1 : 0;
    const cudaStream_t cs = (cudaStream_t)stream;

#define CU_RQ8G(WF, RS, PO, SC_, WO)                                                                \
    launch_pdl(rmsnorm_quant_i8g_kernel<WF, RS, PO, SC_, WO>, dim3((unsigned)rows), dim3(kNormThr), \
               0, cs, (const uint16_t*)X->data, R ? (uint16_t*)R->data : nullptr, W->data,          \
               WP ? WP->data : nullptr, SC ? SC->data : nullptr, sc_f32,                            \
               OB ? (uint16_t*)OB->data : nullptr, (int8_t*)Q->data, (float*)S->data,               \
               (int)n, (int)nkb, eps, wadd, (int)xp, (int)rp, (int)yp, (int)qp, (int)sp)
#define CU_RQ8G_WO(WF, RS, PO, SC_) do { if (OB) CU_RQ8G(WF, RS, PO, SC_, true); else CU_RQ8G(WF, RS, PO, SC_, false); } while (0)
#define CU_RQ8G_SC(WF, RS, PO) do { if (SC) CU_RQ8G_WO(WF, RS, PO, true); else CU_RQ8G_WO(WF, RS, PO, false); } while (0)
#define CU_RQ8G_PO(WF, RS) do { if (WP) CU_RQ8G_SC(WF, RS, true); else CU_RQ8G_SC(WF, RS, false); } while (0)
#define CU_RQ8G_RS(WF) do { if (R) CU_RQ8G_PO(WF, true); else CU_RQ8G_WO(WF, false, false, false); } while (0)
    if (wf32) CU_RQ8G_RS(true);
    else      CU_RQ8G_RS(false);
#undef CU_RQ8G_RS
#undef CU_RQ8G_PO
#undef CU_RQ8G_SC
#undef CU_RQ8G_WO
#undef CU_RQ8G
    return cudaGetLastError() == cudaSuccess ? RAD_OK : RAD_E_DEVICE;
}
