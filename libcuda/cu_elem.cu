// SPDX-License-Identifier: Apache-2.0
/* cu_elem.cu -- CUDA-native PDL-enabled hot transformer elementwise/norm/rope/kv_store kernels.
 *
 * Replaces non-PDL libgeneric launches on the critical decode path (177+ launches/step on
 * Llama-3.1-8B) so every kernel in the decode CUDA Graph overlaps cleanly via Blackwell PDL
 * (griddepcontrol.wait / griddepcontrol.launch_dependents) while keeping exact FP32 math and
 * 128-bit vectorized memory throughput.
 */
#include "cu_args.h"
#include "cu_common.h"
#include "cu_pdl.h"
#include "cu_plugin.h"
#include "rad_yarn.h"

#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>
#include <cstdlib>
#include <cstring>

namespace {

using namespace cu;

__device__ __forceinline__ uint32_t pack_bf16x2_rn(float a, float b) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    uint32_t r;
    asm("cvt.rn.bf16x2.f32 %0, %2, %1;" : "=r"(r) : "f"(a), "f"(b));
    return r;
#else
    return (uint32_t)f32_to_bf16(a) | ((uint32_t)f32_to_bf16(b) << 16);
#endif
}

template <int NW>
__device__ __forceinline__ float cu_block_sum(float v, float* sm) {
    v = wave_sum(v);
    const int lane = (int)threadIdx.x & 31;
    const int warp = (int)threadIdx.x >> 5;
    if (lane == 0) sm[warp] = v;
    __syncthreads();
    float s = 0.0f;
#pragma unroll
    for (int w = 0; w < NW; ++w) s += sm[w];
    return s;
}

/* ================================================================== add_rmsnorm (bf16)
 * x[m, i] = bf16(x[m, i] + a[m, i]); y[m, i] = bf16(x[m, i] * rsqrt(mean(x^2)+eps) * (w[i]+wadd) * mult)
 * Single-pass register-cached path for n <= 8192 (pre-loads constant weight `w` BEFORE pdl_wait()
 * and keeps x+a in registers -> 0 second-pass reads of x!). General 2-pass fallback for n > 8192. */
template <bool WF32, int MAX_G>
__global__ __launch_bounds__(256) void cu_add_rmsnorm_reg_kernel(
    uint16_t* __restrict__ x, const uint16_t* __restrict__ a, const void* __restrict__ w,
    uint16_t* __restrict__ y, uint32_t n, float eps, float wadd, float mult,
    uint32_t x_ld, uint32_t a_ld, uint32_t y_ld) {
    __shared__ float sm[8];
    const uint32_t m = blockIdx.x;
    const uint32_t tid = threadIdx.x;
    const uint32_t n8 = n >> 3;

    /* Basalt PDL2: pre-load constant norm weights into registers BEFORE pdl_wait()! */
    float gw[MAX_G][8];
#pragma unroll
    for (int k = 0; k < MAX_G; ++k) {
        const uint32_t g = tid + (uint32_t)k * 256u;
        if (g < n8) {
            if constexpr (WF32) {
                const float4 w0 = reinterpret_cast<const float4*>(w)[2 * g + 0];
                const float4 w1 = reinterpret_cast<const float4*>(w)[2 * g + 1];
                gw[k][0] = w0.x + wadd; gw[k][1] = w0.y + wadd;
                gw[k][2] = w0.z + wadd; gw[k][3] = w0.w + wadd;
                gw[k][4] = w1.x + wadd; gw[k][5] = w1.y + wadd;
                gw[k][6] = w1.z + wadd; gw[k][7] = w1.w + wadd;
            } else {
                const uint4 w4 = reinterpret_cast<const uint4*>(w)[g];
                const uint32_t dw[4] = { w4.x, w4.y, w4.z, w4.w };
#pragma unroll
                for (int q = 0; q < 4; ++q) {
                    gw[k][2 * q + 0] = bf16_to_f32((uint16_t)(dw[q] & 0xFFFFu)) + wadd;
                    gw[k][2 * q + 1] = bf16_to_f32((uint16_t)(dw[q] >> 16)) + wadd;
                }
            }
        }
    }

    pdl_wait();

    uint4* __restrict__ x4       = reinterpret_cast<uint4*>(x + (size_t)m * x_ld);
    const uint4* __restrict__ a4 = reinterpret_cast<const uint4*>(a + (size_t)m * a_ld);
    uint4* __restrict__ y4       = reinterpret_cast<uint4*>(y + (size_t)m * y_ld);

    float xv[MAX_G][8];
    float ss = 0.0f;
#pragma unroll
    for (int k = 0; k < MAX_G; ++k) {
        const uint32_t g = tid + (uint32_t)k * 256u;
        if (g < n8) {
            const uint4 vx = x4[g];
            const uint4 va = a4[g];
            const uint32_t dx[4] = { vx.x, vx.y, vx.z, vx.w };
            const uint32_t da[4] = { va.x, va.y, va.z, va.w };
            uint32_t dr[4];
#pragma unroll
            for (int q = 0; q < 4; ++q) {
                const float s0 = bf16_to_f32((uint16_t)(dx[q] & 0xFFFFu)) +
                                 bf16_to_f32((uint16_t)(da[q] & 0xFFFFu));
                const float s1 = bf16_to_f32((uint16_t)(dx[q] >> 16)) +
                                 bf16_to_f32((uint16_t)(da[q] >> 16));
                const uint32_t pk = pack_bf16x2_rn(s0, s1);
                dr[q] = pk;
                const float r0 = bf16_to_f32((uint16_t)(pk & 0xFFFFu));
                const float r1 = bf16_to_f32((uint16_t)(pk >> 16));
                xv[k][2 * q + 0] = r0;
                xv[k][2 * q + 1] = r1;
                ss = fmaf(r0, r0, fmaf(r1, r1, ss));
            }
            x4[g] = make_uint4(dr[0], dr[1], dr[2], dr[3]);
        }
    }

    ss = cu_block_sum<8>(ss, sm);
    const float sc = rsqrtf(ss / (float)n + eps) * mult;

    pdl_launch_dependents();

#pragma unroll
    for (int k = 0; k < MAX_G; ++k) {
        const uint32_t g = tid + (uint32_t)k * 256u;
        if (g < n8) {
            uint32_t dy[4];
#pragma unroll
            for (int q = 0; q < 4; ++q) {
                dy[q] = pack_bf16x2_rn(xv[k][2 * q + 0] * sc * gw[k][2 * q + 0],
                                       xv[k][2 * q + 1] * sc * gw[k][2 * q + 1]);
            }
            y4[g] = make_uint4(dy[0], dy[1], dy[2], dy[3]);
        }
    }
}

template <bool WF32, int THR, bool VEC8>
__global__ __launch_bounds__(THR) void cu_add_rmsnorm_kernel(
    uint16_t* __restrict__ x, const uint16_t* __restrict__ a, const void* __restrict__ w,
    uint16_t* __restrict__ y, uint32_t n, float eps, float wadd, float mult,
    uint32_t x_ld, uint32_t a_ld, uint32_t y_ld) {
    constexpr int NW = THR / 32;
    __shared__ float sm[NW];
    const uint32_t m = blockIdx.x;
    uint16_t* __restrict__ xr       = x + (size_t)m * x_ld;
    const uint16_t* __restrict__ ar = a + (size_t)m * a_ld;
    uint16_t* __restrict__ yr       = y + (size_t)m * y_ld;

    pdl_wait();

    float ss = 0.0f;
    if constexpr (VEC8) {
        const uint32_t n8 = n >> 3;
        uint4* __restrict__ x4       = reinterpret_cast<uint4*>(xr);
        const uint4* __restrict__ a4 = reinterpret_cast<const uint4*>(ar);
        for (uint32_t g = threadIdx.x; g < n8; g += THR) {
            const uint4 vx = x4[g];
            const uint4 va = a4[g];
            const uint32_t dx[4] = { vx.x, vx.y, vx.z, vx.w };
            const uint32_t da[4] = { va.x, va.y, va.z, va.w };
            uint32_t dr[4];
#pragma unroll
            for (int q = 0; q < 4; ++q) {
                const float s0 = bf16_to_f32((uint16_t)(dx[q] & 0xFFFFu)) +
                                 bf16_to_f32((uint16_t)(da[q] & 0xFFFFu));
                const float s1 = bf16_to_f32((uint16_t)(dx[q] >> 16)) +
                                 bf16_to_f32((uint16_t)(da[q] >> 16));
                const uint32_t pk = pack_bf16x2_rn(s0, s1);
                dr[q] = pk;
                const float r0 = bf16_to_f32((uint16_t)(pk & 0xFFFFu));
                const float r1 = bf16_to_f32((uint16_t)(pk >> 16));
                ss += r0 * r0 + r1 * r1;
            }
            x4[g] = make_uint4(dr[0], dr[1], dr[2], dr[3]);
        }
    } else {
        for (uint32_t i = threadIdx.x; i < n; i += THR) {
            const uint16_t h = f32_to_bf16(bf16_to_f32(xr[i]) + bf16_to_f32(ar[i]));
            xr[i] = h;
            const float v = bf16_to_f32(h);
            ss += v * v;
        }
    }

    ss = cu_block_sum<NW>(ss, sm);
    const float sc = rsqrtf(ss / (float)n + eps) * mult;

    pdl_launch_dependents();

    if constexpr (VEC8) {
        const uint32_t n8 = n >> 3;
        const uint4* __restrict__ x4 = reinterpret_cast<const uint4*>(xr);
        uint4* __restrict__ y4       = reinterpret_cast<uint4*>(yr);
        for (uint32_t g = threadIdx.x; g < n8; g += THR) {
            const uint4 vx = x4[g];
            const uint32_t dx[4] = { vx.x, vx.y, vx.z, vx.w };
            float gv[8];
            if constexpr (WF32) {
                const float4 w0 = reinterpret_cast<const float4*>(w)[2 * g + 0];
                const float4 w1 = reinterpret_cast<const float4*>(w)[2 * g + 1];
                gv[0] = w0.x; gv[1] = w0.y; gv[2] = w0.z; gv[3] = w0.w;
                gv[4] = w1.x; gv[5] = w1.y; gv[6] = w1.z; gv[7] = w1.w;
            } else {
                const uint4 w4 = reinterpret_cast<const uint4*>(w)[g];
                const uint32_t dw[4] = { w4.x, w4.y, w4.z, w4.w };
#pragma unroll
                for (int q = 0; q < 4; ++q) {
                    gv[2 * q + 0] = bf16_to_f32((uint16_t)(dw[q] & 0xFFFFu));
                    gv[2 * q + 1] = bf16_to_f32((uint16_t)(dw[q] >> 16));
                }
            }
            uint32_t dy[4];
#pragma unroll
            for (int q = 0; q < 4; ++q) {
                const float x0 = bf16_to_f32((uint16_t)(dx[q] & 0xFFFFu));
                const float x1 = bf16_to_f32((uint16_t)(dx[q] >> 16));
                dy[q] = pack_bf16x2_rn(x0 * sc * (gv[2 * q + 0] + wadd),
                                       x1 * sc * (gv[2 * q + 1] + wadd));
            }
            y4[g] = make_uint4(dy[0], dy[1], dy[2], dy[3]);
        }
    } else {
        for (uint32_t i = threadIdx.x; i < n; i += THR) {
            const float g = WF32 ? reinterpret_cast<const float*>(w)[i]
                                 : bf16_to_f32(reinterpret_cast<const uint16_t*>(w)[i]);
            yr[i] = f32_to_bf16(bf16_to_f32(xr[i]) * sc * (g + wadd));
        }
    }
}

/* ================================================================== rmsnorm (bf16 / f32 input) */
template <bool WF32, int THR, bool VEC8, typename TX>
__global__ __launch_bounds__(THR) void cu_rmsnorm_kernel(
    const TX* __restrict__ x, const void* __restrict__ w, uint16_t* __restrict__ y,
    uint32_t n, float eps, float wadd, float mult, uint32_t x_ld, uint32_t y_ld) {
    constexpr int NW = THR / 32;
    __shared__ float sm[NW];
    const uint32_t m = blockIdx.x;
    const TX* __restrict__ xr = x + (size_t)m * x_ld;
    uint16_t* __restrict__ yr = y + (size_t)m * y_ld;

    pdl_wait();

    float ss = 0.0f;
    if constexpr (VEC8 && sizeof(TX) == 2) {
        const uint32_t n8 = n >> 3;
        const uint4* __restrict__ x4 = reinterpret_cast<const uint4*>(xr);
        for (uint32_t g = threadIdx.x; g < n8; g += THR) {
            const uint4 vx = x4[g];
            const uint32_t dx[4] = { vx.x, vx.y, vx.z, vx.w };
#pragma unroll
            for (int q = 0; q < 4; ++q) {
                const float r0 = bf16_to_f32((uint16_t)(dx[q] & 0xFFFFu));
                const float r1 = bf16_to_f32((uint16_t)(dx[q] >> 16));
                ss += r0 * r0 + r1 * r1;
            }
        }
    } else {
        for (uint32_t i = threadIdx.x; i < n; i += THR) {
            const float v = (sizeof(TX) == 2) ? bf16_to_f32((uint16_t)xr[i]) : (float)xr[i];
            ss += v * v;
        }
    }

    ss = cu_block_sum<NW>(ss, sm);
    const float sc = rsqrtf(ss / (float)n + eps) * mult;

    pdl_launch_dependents();

    if constexpr (VEC8 && sizeof(TX) == 2) {
        const uint32_t n8 = n >> 3;
        const uint4* __restrict__ x4 = reinterpret_cast<const uint4*>(xr);
        uint4* __restrict__ y4       = reinterpret_cast<uint4*>(yr);
        for (uint32_t g = threadIdx.x; g < n8; g += THR) {
            const uint4 vx = x4[g];
            const uint32_t dx[4] = { vx.x, vx.y, vx.z, vx.w };
            float gv[8];
            if (!w) {
#pragma unroll
                for (int i = 0; i < 8; ++i) gv[i] = 1.0f;
            } else if constexpr (WF32) {
                const float4 w0 = reinterpret_cast<const float4*>(w)[2 * g + 0];
                const float4 w1 = reinterpret_cast<const float4*>(w)[2 * g + 1];
                gv[0] = w0.x; gv[1] = w0.y; gv[2] = w0.z; gv[3] = w0.w;
                gv[4] = w1.x; gv[5] = w1.y; gv[6] = w1.z; gv[7] = w1.w;
            } else {
                const uint4 w4 = reinterpret_cast<const uint4*>(w)[g];
                const uint32_t dw[4] = { w4.x, w4.y, w4.z, w4.w };
#pragma unroll
                for (int q = 0; q < 4; ++q) {
                    gv[2 * q + 0] = bf16_to_f32((uint16_t)(dw[q] & 0xFFFFu));
                    gv[2 * q + 1] = bf16_to_f32((uint16_t)(dw[q] >> 16));
                }
            }
            uint32_t dy[4];
#pragma unroll
            for (int q = 0; q < 4; ++q) {
                const float x0 = bf16_to_f32((uint16_t)(dx[q] & 0xFFFFu));
                const float x1 = bf16_to_f32((uint16_t)(dx[q] >> 16));
                dy[q] = pack_bf16x2_rn(x0 * sc * (gv[2 * q + 0] + wadd),
                                       x1 * sc * (gv[2 * q + 1] + wadd));
            }
            y4[g] = make_uint4(dy[0], dy[1], dy[2], dy[3]);
        }
    } else {
        for (uint32_t i = threadIdx.x; i < n; i += THR) {
            const float xv = (sizeof(TX) == 2) ? bf16_to_f32((uint16_t)xr[i]) : (float)xr[i];
            const float g = !w ? 1.0f
                               : (WF32 ? reinterpret_cast<const float*>(w)[i]
                                       : bf16_to_f32(reinterpret_cast<const uint16_t*>(w)[i]));
            yr[i] = f32_to_bf16(xv * sc * (g + wadd));
        }
    }
}

/* ================================================================== silu_mul (bf16)
 * Fused [M, 2n] gate_up -> [M, n] y = silu(gate) * up. */
template <bool VEC8>
__global__ __launch_bounds__(256) void cu_silu_mul_kernel(
    const uint16_t* __restrict__ gu, uint16_t* __restrict__ y,
    uint32_t n, uint32_t gu_ld, uint32_t y_ld) {
    const uint32_t m = blockIdx.x;
    const uint16_t* __restrict__ gr = gu + (size_t)m * gu_ld;
    const uint16_t* __restrict__ ur = gr + n;
    uint16_t* __restrict__ yr       = y + (size_t)m * y_ld;

    pdl_wait();

    if constexpr (VEC8) {
        const uint32_t n8 = n >> 3;
        const uint32_t g  = blockIdx.y * 256u + threadIdx.x;
        if (g < n8) {
            const uint4 vg = reinterpret_cast<const uint4*>(gr)[g];
            const uint4 vu = reinterpret_cast<const uint4*>(ur)[g];
            const uint32_t dg[4] = { vg.x, vg.y, vg.z, vg.w };
            const uint32_t du[4] = { vu.x, vu.y, vu.z, vu.w };
            uint32_t dy[4];
#pragma unroll
            for (int q = 0; q < 4; ++q) {
                const float g0 = bf16_to_f32((uint16_t)(dg[q] & 0xFFFFu));
                const float g1 = bf16_to_f32((uint16_t)(dg[q] >> 16));
                const float u0 = bf16_to_f32((uint16_t)(du[q] & 0xFFFFu));
                const float u1 = bf16_to_f32((uint16_t)(du[q] >> 16));
                const float r0 = (g0 / (1.0f + expf(-g0))) * u0;
                const float r1 = (g1 / (1.0f + expf(-g1))) * u1;
                dy[q] = pack_bf16x2_rn(r0, r1);
            }
            pdl_launch_dependents();
            reinterpret_cast<uint4*>(yr)[g] = make_uint4(dy[0], dy[1], dy[2], dy[3]);
            return;
        }
        pdl_launch_dependents();
    } else {
        const uint32_t base = blockIdx.y * 256u + threadIdx.x;
        pdl_launch_dependents();
        if (base < n) {
            const float gv = bf16_to_f32(gr[base]);
            const float uv = bf16_to_f32(ur[base]);
            yr[base] = f32_to_bf16((gv / (1.0f + expf(-gv))) * uv);
        }
    }
}

/* ================================================================== rope (bf16)
 * One thread per (token, pair) computes powf + sincosf ONCE and rotates all Q+K heads! */
__device__ __forceinline__ int cu_rope_comp(int mode, uint32_t i, const int* sec, int n_sec,
                                            uint32_t* j) {
    *j = i;
    if (mode == 3) {
        if (i % 3 == 1 && (int)i < 3 * sec[1]) return 1;
        if (i % 3 == 2 && (int)i < 3 * sec[2]) return 2;
        return 0;
    }
    int c = 0, start = 0;
    while (c + 1 < n_sec && (int)i >= start + sec[c]) { start += sec[c]; ++c; }
    *j = i - (uint32_t)start;
    return c;
}

/* Fast parallel-over-heads RoPE kernel for decode/small-M (M <= 32):
 * One thread per (token, head, pair) saturates all SMs even at M=1..4! */
__global__ __launch_bounds__(256) void cu_rope_decode_kernel(
    uint16_t* __restrict__ qkv, const int32_t* __restrict__ pos, uint32_t M,
    uint32_t head_dim, uint32_t n_rope_heads, uint32_t rot, uint32_t nfreq, int den, int gptj,
    float theta, float rscale, uint32_t row_pitch,
    int mode, int s0, int s1, int s2, int n_sec, uint32_t plane,
    RadYarn yarn, RadLlama3 l3, uint32_t rot_off, int inverse) {
    const uint32_t half = rot >> 1;
    const uint32_t h_half = n_rope_heads * half;
    const uint32_t total = M * h_half;
    const uint32_t idx = blockIdx.x * 256u + threadIdx.x;

    /* Precompute frequency invariant BEFORE pdl_wait(). */
    const uint32_t m = (idx < total) ? (idx / h_half) : 0u;
    const uint32_t rem = (idx < total) ? (idx - m * h_half) : 0u;
    const uint32_t h = rem / half;
    const uint32_t i = rem - h * half;
    const int sec[3] = { s0, s1, s2 };
    float inv = 0.0f;
    int comp = 0;
    if (idx < total) {
        inv = 1.0f / powf(theta, (float)(2u * i) / (float)den);
        if (plane) {
            uint32_t j = i;
            comp = cu_rope_comp(mode, i, sec, n_sec, &j);
            if (mode == 4) inv = 1.0f / powf(theta, (float)(2u * j) / (float)(2 * sec[comp]));
        }
        inv = yarn.frequency(inv, (int)i);
        inv = l3.frequency(inv);
        if (i >= nfreq) inv = 0.0f;
    }

    pdl_wait();

    if (idx < total) {
        const float div = (rscale != 0.0f) ? rscale : 1.0f;
        const float p = plane ? ((float)pos[(size_t)comp * plane + m] / div)
                              : ((float)pos[m] / div);
        float c, s;
        sincosf(p * inv, &s, &c);
        if (yarn.factor != 0.0f) { c *= yarn.magnitude; s *= yarn.magnitude; }
        if (inverse) s = -s;

        const uint32_t i0 = gptj ? (2u * i) : i;
        const uint32_t i1 = gptj ? (2u * i + 1u) : (i + half);
        uint16_t* __restrict__ hd = qkv + (size_t)m * row_pitch + (size_t)h * head_dim + rot_off;
        const float x0 = bf16_to_f32(hd[i0]);
        const float x1 = bf16_to_f32(hd[i1]);
        hd[i0] = f32_to_bf16(x0 * c - x1 * s);
        hd[i1] = f32_to_bf16(x0 * s + x1 * c);
    }
    pdl_launch_dependents();
}

__global__ __launch_bounds__(256) void cu_rope_kernel(
    uint16_t* __restrict__ qkv, const int32_t* __restrict__ pos, uint32_t M,
    uint32_t head_dim, uint32_t n_rope_heads, uint32_t rot, uint32_t nfreq, int den, int gptj,
    float theta, float rscale, uint32_t row_pitch,
    int mode, int s0, int s1, int s2, int n_sec, uint32_t plane,
    RadYarn yarn, RadLlama3 l3, uint32_t rot_off, int inverse) {
    const uint32_t half = rot >> 1;
    const uint32_t total = M * half;
    const uint32_t idx = blockIdx.x * 256u + threadIdx.x;

    /* Precompute frequency invariant BEFORE pdl_wait() (depends only on constants & threadIdx). */
    const uint32_t m = (idx < total) ? (idx / half) : 0u;
    const uint32_t i = (idx < total) ? (idx - m * half) : 0u;
    const int sec[3] = { s0, s1, s2 };
    float inv = 0.0f;
    int comp = 0;
    if (idx < total) {
        inv = 1.0f / powf(theta, (float)(2u * i) / (float)den);
        if (plane) {
            uint32_t j = i;
            comp = cu_rope_comp(mode, i, sec, n_sec, &j);
            if (mode == 4) inv = 1.0f / powf(theta, (float)(2u * j) / (float)(2 * sec[comp]));
        }
        inv = yarn.frequency(inv, (int)i);
        inv = l3.frequency(inv);
        if (i >= nfreq) inv = 0.0f;
    }

    pdl_wait();

    if (idx < total) {
        const float div = (rscale != 0.0f) ? rscale : 1.0f;
        const float p = plane ? ((float)pos[(size_t)comp * plane + m] / div)
                              : ((float)pos[m] / div);
        float c, s;
        sincosf(p * inv, &s, &c);
        if (yarn.factor != 0.0f) { c *= yarn.magnitude; s *= yarn.magnitude; }
        if (inverse) s = -s;

        const uint32_t i0 = gptj ? (2u * i) : i;
        const uint32_t i1 = gptj ? (2u * i + 1u) : (i + half);
        uint16_t* __restrict__ row = qkv + (size_t)m * row_pitch + rot_off;
        for (uint32_t h = 0; h < n_rope_heads; ++h) {
            uint16_t* __restrict__ hd = row + (size_t)h * head_dim;
            const float x0 = bf16_to_f32(hd[i0]);
            const float x1 = bf16_to_f32(hd[i1]);
            hd[i0] = f32_to_bf16(x0 * c - x1 * s);
            hd[i1] = f32_to_bf16(x0 * s + x1 * c);
        }
    }
    pdl_launch_dependents();
}

/* ================================================================== kv_store (bf16) */
template <bool VEC8>
__global__ __launch_bounds__(256) void cu_kv_store_bf16_kernel(
    const uint16_t* __restrict__ k, const uint16_t* __restrict__ v,
    const int32_t* __restrict__ slot, uint16_t* __restrict__ kv,
    uint32_t head_dim, uint32_t kv_heads, uint32_t block_size, uint32_t n_blocks,
    uint32_t k_ld, uint32_t v_ld) {
    const uint32_t t = blockIdx.x;

    pdl_wait();

    const int32_t s = slot[t];
    if (s >= 0 && (uint32_t)s / block_size < n_blocks) {
        const uint32_t blk = (uint32_t)s / block_size;
        const uint32_t off = (uint32_t)s - blk * block_size;
        const size_t slot_base = ((size_t)blk * kv_heads * block_size + (size_t)off) * 2u * head_dim;
        const size_t head_step = (size_t)block_size * 2u * head_dim;
        if constexpr (VEC8) {
            const uint32_t hd8 = head_dim >> 3;
            const uint32_t tot8 = kv_heads * hd8;
            const uint4* __restrict__ kr4 = reinterpret_cast<const uint4*>(k + (size_t)t * k_ld);
            const uint4* __restrict__ vr4 = reinterpret_cast<const uint4*>(v + (size_t)t * v_ld);
            for (uint32_t j = threadIdx.x; j < tot8; j += 256u) {
                const uint32_t h = j / hd8;
                const uint32_t d8 = j - h * hd8;
                uint16_t* __restrict__ c = kv + slot_base + (size_t)h * head_step;
                reinterpret_cast<uint4*>(c)[d8]              = kr4[j];
                reinterpret_cast<uint4*>(c + head_dim)[d8]   = vr4[j];
            }
        } else {
            const uint32_t tot = kv_heads * head_dim;
            for (uint32_t j = threadIdx.x; j < tot; j += 256u) {
                const uint32_t h = j / head_dim;
                const uint32_t d = j - h * head_dim;
                uint16_t* __restrict__ c = kv + slot_base + (size_t)h * head_step;
                c[d]            = k[(size_t)t * k_ld + j];
                c[head_dim + d] = v[(size_t)t * v_ld + j];
            }
        }
    }
    pdl_launch_dependents();
}

}  // namespace

extern "C" int cu_rad_add_rmsnorm(const RadArgs* a, RadStream stream) {
    if (!a || a->n_t < 4) return RAD_E_INVAL;
    const RadTensor *x = &a->t[0], *ad = &a->t[1], *w = &a->t[2], *y = &a->t[3];
    if (!x->data || !ad->data || !w->data || !y->data) return RAD_E_INVAL;
    if (x->dtype != RAD_BF16 || ad->dtype != RAD_BF16 || y->dtype != RAD_BF16) return RAD_E_DTYPE;
    if (w->dtype != RAD_F32 && w->dtype != RAD_BF16) return RAD_E_DTYPE;
    if (!cu_contig(w)) return RAD_E_STRIDE;

    const int64_t n = cu_geti_or(a, "n", cu_dim(w, (int)w->rank - 1));
    if (n <= 0 || cu_numel(w) < n) return RAD_E_SHAPE;
    int64_t M = 0, Ma = 0, My = 0;
    const int64_t x_ld = cu_rows_pitch(x, n, &M);
    const int64_t a_ld = cu_rows_pitch(ad, n, &Ma);
    const int64_t y_ld = cu_rows_pitch(y, n, &My);
    if (x_ld < 0 || a_ld < 0 || y_ld < 0) return RAD_E_STRIDE;
    if (M <= 0 || Ma < M || My < M) return RAD_E_SHAPE;

    const float eps  = (float)cu_getf(a, "eps", 1e-6);
    const float wadd = (float)cu_getf(a, "wadd", 0.0);
    const float mult = (float)cu_getf(a, "mult", 1.0);
    const bool w_f32 = (w->dtype == RAD_F32);
    const bool vec8 = ((n & 7) == 0) && ((x_ld & 7) == 0) && ((a_ld & 7) == 0) && ((y_ld & 7) == 0) &&
                      ((((uintptr_t)x->data | (uintptr_t)ad->data | (uintptr_t)w->data |
                         (uintptr_t)y->data) & 15u) == 0u);
    const cudaStream_t cs = (cudaStream_t)stream;
    const dim3 grid((unsigned)M);

    if (vec8 && n <= 4096) {
        if (w_f32)
            launch_pdl(cu_add_rmsnorm_reg_kernel<true, 2>, grid, dim3(256), 0, cs,
                       (uint16_t*)x->data, (const uint16_t*)ad->data, w->data, (uint16_t*)y->data,
                       (uint32_t)n, eps, wadd, mult, (uint32_t)x_ld, (uint32_t)a_ld, (uint32_t)y_ld);
        else
            launch_pdl(cu_add_rmsnorm_reg_kernel<false, 2>, grid, dim3(256), 0, cs,
                       (uint16_t*)x->data, (const uint16_t*)ad->data, w->data, (uint16_t*)y->data,
                       (uint32_t)n, eps, wadd, mult, (uint32_t)x_ld, (uint32_t)a_ld, (uint32_t)y_ld);
        return cudaGetLastError() == cudaSuccess ? RAD_OK : RAD_E_DEVICE;
    }
    if (vec8 && n <= 8192) {
        if (w_f32)
            launch_pdl(cu_add_rmsnorm_reg_kernel<true, 4>, grid, dim3(256), 0, cs,
                       (uint16_t*)x->data, (const uint16_t*)ad->data, w->data, (uint16_t*)y->data,
                       (uint32_t)n, eps, wadd, mult, (uint32_t)x_ld, (uint32_t)a_ld, (uint32_t)y_ld);
        else
            launch_pdl(cu_add_rmsnorm_reg_kernel<false, 4>, grid, dim3(256), 0, cs,
                       (uint16_t*)x->data, (const uint16_t*)ad->data, w->data, (uint16_t*)y->data,
                       (uint32_t)n, eps, wadd, mult, (uint32_t)x_ld, (uint32_t)a_ld, (uint32_t)y_ld);
        return cudaGetLastError() == cudaSuccess ? RAD_OK : RAD_E_DEVICE;
    }

#define LAUNCH_AR(WF, T, V8) \
    launch_pdl(cu_add_rmsnorm_kernel<WF, T, V8>, grid, dim3(T), 0, cs, \
               (uint16_t*)x->data, (const uint16_t*)ad->data, w->data, (uint16_t*)y->data, \
               (uint32_t)n, eps, wadd, mult, (uint32_t)x_ld, (uint32_t)a_ld, (uint32_t)y_ld)
    if (n >= 2048) {
        if (w_f32) { if (vec8) LAUNCH_AR(true, 256, true);  else LAUNCH_AR(true, 256, false); }
        else       { if (vec8) LAUNCH_AR(false, 256, true); else LAUNCH_AR(false, 256, false); }
    } else {
        if (w_f32) { if (vec8) LAUNCH_AR(true, 128, true);  else LAUNCH_AR(true, 128, false); }
        else       { if (vec8) LAUNCH_AR(false, 128, true); else LAUNCH_AR(false, 128, false); }
    }
#undef LAUNCH_AR
    return cudaGetLastError() == cudaSuccess ? RAD_OK : RAD_E_DEVICE;
}


extern "C" int cu_rad_rmsnorm(const RadArgs* a, RadStream stream) {
    if (!a || a->n_t < 3) return RAD_E_INVAL;
    const RadTensor *x = cu_opt(a, 0), *w = cu_opt(a, 1), *y = cu_opt(a, 2);
    if (!x || !y) return RAD_E_INVAL;
    if ((x->dtype != RAD_BF16 && x->dtype != RAD_F32) || y->dtype != RAD_BF16) return RAD_E_DTYPE;
    const bool x_f32 = (x->dtype == RAD_F32);
    if (!w && x_f32) return RAD_E_DTYPE;
    if (!w && cu_getf(a, "wadd", 0.0) != 0.0) return RAD_E_INVAL;
    if (w && (!cu_contig(w) || (w->dtype != RAD_F32 && w->dtype != RAD_BF16)))
        return (!cu_contig(w)) ? RAD_E_STRIDE : RAD_E_DTYPE;

    const RadTensor* ref_t = w ? w : y;
    const int64_t n = cu_geti_or(a, "n", cu_dim(ref_t, (int)ref_t->rank - 1));
    if (n <= 0 || (w && cu_numel(w) < n)) return RAD_E_SHAPE;
    int64_t M = 0, My = 0;
    const int64_t x_ld = cu_rows_pitch(x, n, &M);
    const int64_t y_ld = cu_rows_pitch(y, n, &My);
    if (x_ld < 0 || y_ld < 0) return RAD_E_STRIDE;
    if (M <= 0 || My < M) return RAD_E_SHAPE;

    const float eps  = (float)cu_getf(a, "eps", 1e-6);
    const float wadd = (float)cu_getf(a, "wadd", 0.0);
    const float mult = (float)cu_getf(a, "mult", 1.0);
    const bool w_f32 = w ? (w->dtype == RAD_F32) : false;
    const cudaStream_t cs = (cudaStream_t)stream;
    const dim3 grid((unsigned)M);

    if (x_f32) {
        if (w_f32)
            launch_pdl(cu_rmsnorm_kernel<true, 256, false, float>, grid, dim3(256), 0, cs,
                       (const float*)x->data, w->data, (uint16_t*)y->data,
                       (uint32_t)n, eps, wadd, mult, (uint32_t)x_ld, (uint32_t)y_ld);
        else
            launch_pdl(cu_rmsnorm_kernel<false, 256, false, float>, grid, dim3(256), 0, cs,
                       (const float*)x->data, w->data, (uint16_t*)y->data,
                       (uint32_t)n, eps, wadd, mult, (uint32_t)x_ld, (uint32_t)y_ld);
    } else {
        const bool vec8 = ((n & 7) == 0) && ((x_ld & 7) == 0) && ((y_ld & 7) == 0) &&
                          ((((uintptr_t)x->data | (uintptr_t)y->data |
                             (w ? (uintptr_t)w->data : 0u)) & 15u) == 0u);
#define LAUNCH_RN(WF, T, V8) \
    launch_pdl(cu_rmsnorm_kernel<WF, T, V8, uint16_t>, grid, dim3(T), 0, cs, \
               (const uint16_t*)x->data, w ? w->data : nullptr, (uint16_t*)y->data, \
               (uint32_t)n, eps, wadd, mult, (uint32_t)x_ld, (uint32_t)y_ld)
        if (n >= 2048) {
            if (w_f32) { if (vec8) LAUNCH_RN(true, 256, true);  else LAUNCH_RN(true, 256, false); }
            else       { if (vec8) LAUNCH_RN(false, 256, true); else LAUNCH_RN(false, 256, false); }
        } else {
            if (w_f32) { if (vec8) LAUNCH_RN(true, 128, true);  else LAUNCH_RN(true, 128, false); }
            else       { if (vec8) LAUNCH_RN(false, 128, true); else LAUNCH_RN(false, 128, false); }
        }
#undef LAUNCH_RN
    }
    return cudaGetLastError() == cudaSuccess ? RAD_OK : RAD_E_DEVICE;
}


extern "C" int cu_rad_silu_mul(const RadArgs* a, RadStream stream) {
    if (!a || a->n_t < 2) return RAD_E_INVAL;
    const RadTensor *gu = &a->t[0], *y = &a->t[1];
    if (!gu->data || !y->data) return RAD_E_INVAL;
    if (gu->dtype != RAD_BF16 || y->dtype != RAD_BF16) return RAD_E_DTYPE;

    const int64_t n = cu_geti_or(a, "n", cu_dim(y, (int)y->rank - 1));
    if (n <= 0) return RAD_E_SHAPE;
    int64_t M = 0, Mg = 0;
    const int64_t y_ld  = cu_rows_pitch(y, n, &M);
    const int64_t gu_ld = cu_rows_pitch(gu, 2 * n, &Mg);
    if (y_ld < 0 || gu_ld < 0) return RAD_E_STRIDE;
    if (M <= 0 || Mg < M) return RAD_E_SHAPE;

    const bool vec8 = ((n & 7) == 0) && ((gu_ld & 7) == 0) && ((y_ld & 7) == 0) &&
                      ((((uintptr_t)gu->data | (uintptr_t)y->data) & 15u) == 0u);
    const cudaStream_t cs = (cudaStream_t)stream;
    if (vec8) {
        const uint32_t n8 = (uint32_t)(n >> 3);
        const dim3 grid((unsigned)M, (n8 + 255u) / 256u);
        launch_pdl(cu_silu_mul_kernel<true>, grid, dim3(256), 0, cs,
                   (const uint16_t*)gu->data, (uint16_t*)y->data,
                   (uint32_t)n, (uint32_t)gu_ld, (uint32_t)y_ld);
    } else {
        const dim3 grid((unsigned)M, ((uint32_t)n + 255u) / 256u);
        launch_pdl(cu_silu_mul_kernel<false>, grid, dim3(256), 0, cs,
                   (const uint16_t*)gu->data, (uint16_t*)y->data,
                   (uint32_t)n, (uint32_t)gu_ld, (uint32_t)y_ld);
    }
    return cudaGetLastError() == cudaSuccess ? RAD_OK : RAD_E_DEVICE;
}


extern "C" int cu_rad_rope(const RadArgs* a, RadStream stream) {
    if (!a || a->n_t < 2) return RAD_E_INVAL;
    const RadTensor *qkv = &a->t[0], *pos = &a->t[1];
    if (!qkv->data || !pos->data) return RAD_E_INVAL;
    if (qkv->dtype != RAD_BF16 || (pos->dtype != RAD_I32 && pos->dtype != RAD_U32))
        return RAD_E_DTYPE;

    const int64_t head_dim  = cu_geti_or(a, "head_dim", 0);
    const int64_t n_head    = cu_geti_or(a, "n_head", 0);
    const int64_t n_head_kv = cu_geti_or(a, "n_head_kv", 0);
    const int64_t rot       = cu_geti_or(a, "rotary_dim", head_dim);
    if (head_dim <= 0 || n_head <= 0) return RAD_E_SHAPE;
    if (rot <= 0 || rot > head_dim || (rot & 1)) return RAD_E_SHAPE;

    const char* lad = cu_gets(a, "ladder");
    int64_t den = rot;
    if (lad) {
        if (!std::strcmp(lad, "head")) den = head_dim;
        else if (std::strcmp(lad, "rotary")) return RAD_E_UNSUPPORTED;
    }

    const char* mode = cu_gets(a, "mode");
    int gptj = 0, mc = 0;
    if (mode) {
        if (!std::strcmp(mode, "gptj")) gptj = 1;
        else if (!std::strcmp(mode, "mrope")) mc = 2;
        else if (!std::strcmp(mode, "imrope")) mc = 3;
        else if (!std::strcmp(mode, "imrope_gptj")) { mc = 3; gptj = 1; }
        else if (!std::strcmp(mode, "axial")) mc = 4;
        else if (std::strcmp(mode, "neox")) return RAD_E_SCHEMA;
    }

    int sec[3] = { 0, 0, 0 }, n_sec = 0;
    for (const char* v = cu_gets(a, "sections"); v && *v;) {
        char* e = nullptr;
        const long x = std::strtol(v, &e, 10);
        if (e == v) break;
        if (x <= 0 || n_sec >= 3) return RAD_E_SHAPE;
        sec[n_sec++] = (int)x;
        v = e;
    }

    const int64_t row = (n_head + 2 * n_head_kv) * head_dim;
    int64_t M = 0;
    const int64_t pitch = cu_rows_pitch(qkv, row, &M);
    if (pitch < 0) return RAD_E_STRIDE;

    const bool multi = pos->rank >= 2;
    const int64_t Mp = multi ? pos->shape[1] : cu_numel(pos);
    if (Mp <= 0 || M < Mp) return RAD_E_SHAPE;
    int plane = 0;
    if (multi) {
        if (!mc || n_sec == 0) return RAD_E_SHAPE;
        if (pos->shape[0] < (mc == 3 ? 3 : n_sec)) return RAD_E_SHAPE;
        if (mc == 3 && n_sec != 3) return RAD_E_SHAPE;
        if (mc != 3) {
            int tot = 0;
            for (int c = 0; c < n_sec; ++c) tot += sec[c];
            if (tot != (int)(rot / 2)) return RAD_E_SHAPE;
        }
        plane = (int)(pos->stride[0] >= pos->shape[1] ? pos->stride[0] : pos->shape[1]);
    }

    const float theta  = (float)cu_getf(a, "theta", 10000.0);
    const float rscale = (float)cu_getf(a, "scale", 1.0);
    const RadYarn yarn = rad_yarn_args(a);
    if (!rad_yarn_valid(yarn)) return RAD_E_INVAL;
    if (yarn.factor != 0.0f && (mc == 4 || rscale != 1.0f)) return RAD_E_UNSUPPORTED;
    const RadLlama3 l3 = rad_llama3_args(a);
    if (!rad_llama3_valid(l3) || (l3.factor != 0.0f && yarn.factor != 0.0f))
        return RAD_E_INVAL;
    if (l3.factor != 0.0f && (mc == 4 || multi)) return RAD_E_UNSUPPORTED;

    const int64_t rot_off = cu_geti_or(a, "rotary_offset", 0);
    const int64_t inverse = cu_geti_or(a, "inverse", 0);
    if (inverse != 0 && inverse != 1) return RAD_E_INVAL;
    if (rot_off < 0 || rot_off + rot > head_dim) return RAD_E_SHAPE;
    if (den == head_dim && rot < head_dim && rot_off != 0) return RAD_E_SHAPE;

    int64_t rot_l = rot, nfreq = rot / 2;
    if (den == head_dim && rot < head_dim && !multi && !gptj && mc == 0) rot_l = head_dim;

    if (Mp <= 32) {
        const uint32_t total = (uint32_t)(Mp * (n_head + n_head_kv) * (rot_l / 2));
        const dim3 grid((total + 255u) / 256u);
        launch_pdl(cu_rope_decode_kernel, grid, dim3(256), 0, (cudaStream_t)stream,
                   (uint16_t*)qkv->data, (const int32_t*)pos->data, (uint32_t)Mp,
                   (uint32_t)head_dim, (uint32_t)(n_head + n_head_kv), (uint32_t)rot_l,
                   (uint32_t)nfreq, (int)den, gptj, theta, rscale, (uint32_t)pitch,
                   mc, sec[0], sec[1], sec[2], n_sec, (uint32_t)plane,
                   yarn, l3, (uint32_t)rot_off, (int)inverse);
    } else {
        const uint32_t total = (uint32_t)(Mp * (rot_l / 2));
        const dim3 grid((total + 255u) / 256u);
        launch_pdl(cu_rope_kernel, grid, dim3(256), 0, (cudaStream_t)stream,
                   (uint16_t*)qkv->data, (const int32_t*)pos->data, (uint32_t)Mp,
                   (uint32_t)head_dim, (uint32_t)(n_head + n_head_kv), (uint32_t)rot_l,
                   (uint32_t)nfreq, (int)den, gptj, theta, rscale, (uint32_t)pitch,
                   mc, sec[0], sec[1], sec[2], n_sec, (uint32_t)plane,
                   yarn, l3, (uint32_t)rot_off, (int)inverse);
    }
    return cudaGetLastError() == cudaSuccess ? RAD_OK : RAD_E_DEVICE;
}


extern "C" int cu_rad_kv_store_bf16(const RadArgs* a, RadStream stream) {
    if (!a || a->n_t < 4) return RAD_E_INVAL;
    const RadTensor *k = &a->t[0], *v = &a->t[1], *sm = &a->t[2], *kv = &a->t[3];
    if (!k->data || !v->data || !sm->data || !kv->data) return RAD_E_INVAL;
    if (k->dtype != RAD_BF16 || v->dtype != RAD_BF16 || kv->dtype != RAD_BF16 ||
        (sm->dtype != RAD_I32 && sm->dtype != RAD_U32))
        return RAD_E_DTYPE;
    if (!cu_contig(sm) || !cu_contig(kv)) return RAD_E_STRIDE;

    const int64_t head_dim   = cu_geti_or(a, "head_dim", cu_dim(k, (int)k->rank - 1));
    const int64_t block_size = cu_geti_or(a, "block_size", 0);
    const int64_t kv_heads   = cu_geti_or(a, "n_head_kv", kv->rank == 4 ? kv->shape[1] : 0);
    if (head_dim <= 0 || block_size <= 0 || kv_heads <= 0) return RAD_E_SHAPE;
    if (kv->rank != 4 || kv->shape[1] != kv_heads || kv->shape[2] != block_size ||
        kv->shape[3] != 2 * head_dim)
        return RAD_E_SHAPE;

    const int64_t n_blocks = kv->shape[0];
    const int64_t lane = kv_heads * head_dim;
    int64_t Mk = 0, Mv = 0;
    const int64_t k_ld = cu_rows_pitch(k, lane, &Mk);
    const int64_t v_ld = cu_rows_pitch(v, lane, &Mv);
    if (k_ld < 0 || v_ld < 0) return RAD_E_STRIDE;
    const int64_t T = cu_numel(sm);
    if (T <= 0 || Mk < T || Mv < T) return RAD_E_SHAPE;

    const bool vec8 = ((head_dim & 7) == 0) && ((k_ld & 7) == 0) && ((v_ld & 7) == 0) &&
                      ((((uintptr_t)k->data | (uintptr_t)v->data | (uintptr_t)kv->data) & 15u) == 0u);
    const cudaStream_t cs = (cudaStream_t)stream;
    if (vec8) {
        launch_pdl(cu_kv_store_bf16_kernel<true>, dim3((unsigned)T), dim3(256), 0, cs,
                   (const uint16_t*)k->data, (const uint16_t*)v->data, (const int32_t*)sm->data,
                   (uint16_t*)kv->data, (uint32_t)head_dim, (uint32_t)kv_heads,
                   (uint32_t)block_size, (uint32_t)n_blocks, (uint32_t)k_ld, (uint32_t)v_ld);
    } else {
        launch_pdl(cu_kv_store_bf16_kernel<false>, dim3((unsigned)T), dim3(256), 0, cs,
                   (const uint16_t*)k->data, (const uint16_t*)v->data, (const int32_t*)sm->data,
                   (uint16_t*)kv->data, (uint32_t)head_dim, (uint32_t)kv_heads,
                   (uint32_t)block_size, (uint32_t)n_blocks, (uint32_t)k_ld, (uint32_t)v_ld);
    }
    return cudaGetLastError() == cudaSuccess ? RAD_OK : RAD_E_DEVICE;
}


/* ================================================================== 6. qk_norm_rope (PDL)
 * Parallel 1-warp-per-head-per-token kernel (grid = (n_norm, M), block = 32):
 * Launches (nh + nkv [+ nkv]) blocks even at M=1 (vs libgeneric's 1 block at M=1).
 * Matches libref bit-for-bit: RMSNorm -> bf16 round -> RoPE (skipped for V heads). */
namespace {

template <int MODE, bool WF32, bool POS_F32>
__global__ __launch_bounds__(32) void cu_qk_norm_rope_kernel(
    uint16_t* __restrict__ qkv, const void* __restrict__ pos, const void* __restrict__ qw,
    const void* __restrict__ kw, uint32_t head_dim, uint32_t n_head, uint32_t n_head_kv,
    uint32_t rot, int v_norm, float theta, float eps, float rscale, float wadd, uint32_t ld) {
    constexpr int kMaxE = 16; /* up to head_dim = 512 (32 * 16) */
    const uint32_t m    = blockIdx.x;
    const uint32_t hh   = blockIdx.y;
    const uint32_t lane = threadIdx.x;
    const uint32_t n_rope = n_head + n_head_kv;
    const uint32_t n_norm = n_rope + (v_norm ? n_head_kv : 0);
    if (hh >= n_norm) return;

    pdl_wait();

    uint16_t* h = qkv + (size_t)m * ld + (size_t)hh * head_dim;
    const int E = (int)(head_dim >> 5);
    float x[kMaxE];
    float ss = 0.0f;

    auto at = [&](int j) -> uint32_t {
        return MODE == 1 ? (64u * (uint32_t)(j >> 1) + 2u * lane + (uint32_t)(j & 1))
                         : (lane + 32u * (uint32_t)j);
    };

#pragma unroll
    for (int j = 0; j < kMaxE; ++j) {
        if (j < E) {
            x[j] = bf16_to_f32(h[at(j)]);
            ss += x[j] * x[j];
        }
    }
    ss = wave_sum(ss);
    const float sc = rsqrtf(ss / (float)head_dim + eps);
    const bool is_v = hh >= n_rope;
    const void* w = hh < n_head ? qw : kw;

#pragma unroll
    for (int j = 0; j < kMaxE; ++j) {
        if (j < E) {
            float g = 1.0f;
            if (!is_v && w) {
                const uint32_t idx = at(j);
                g = (WF32 ? reinterpret_cast<const float*>(w)[idx]
                          : bf16_to_f32(reinterpret_cast<const uint16_t*>(w)[idx])) + wadd;
            }
            x[j] = bf16_to_f32(f32_to_bf16(x[j] * sc * g));
        }
    }

    if (!is_v && rot > 0) {
        const float div = rscale != 0.0f ? rscale : 1.0f;
        const float p = (POS_F32 ? reinterpret_cast<const float*>(pos)[m]
                                 : (float)reinterpret_cast<const int32_t*>(pos)[m]) / div;
        const float neg_log2_step = -log2f(theta) * (2.0f / (float)rot);
        const uint32_t half = rot >> 1;
        if constexpr (MODE == 1) {
#pragma unroll
            for (int j = 0; j < kMaxE; j += 2) {
                const uint32_t i = at(j) >> 1;
                if (j < E && i < half) {
                    const float inv = exp2f(neg_log2_step * (float)i);
                    float sn, cs;
                    sincosf(p * inv, &sn, &cs);
                    const float x0 = x[j], x1 = x[j + 1];
                    x[j]     = x0 * cs - x1 * sn;
                    x[j + 1] = x0 * sn + x1 * cs;
                }
            }
        } else {
            const int hj = (int)(half >> 5);
#pragma unroll
            for (int j = 0; j < kMaxE / 2; ++j) {
                if (j < hj) {
                    const uint32_t i = lane + 32u * (uint32_t)j;
                    const float inv = exp2f(neg_log2_step * (float)i);
                    float sn, cs;
                    sincosf(p * inv, &sn, &cs);
                    const float x0 = x[j], x1 = x[j + hj];
                    x[j]      = x0 * cs - x1 * sn;
                    x[j + hj] = x0 * sn + x1 * cs;
                }
            }
        }
    }

#pragma unroll
    for (int j = 0; j < kMaxE; ++j) {
        if (j < E) h[at(j)] = f32_to_bf16(x[j]);
    }
    pdl_launch_dependents();
}

/* ================================================================== 7. norm_add_norm (PDL)
 * Post-norm of `a` (w0) -> round bf16 -> residual add into `x` (inout) -> pre-norm of `x` (w1) -> `y`.
 * Vectorized 128-bit uint4 path when aligned and n%8==0; exact scalar fallback otherwise. */
__global__ __launch_bounds__(256) void cu_norm_add_norm_vec8_kernel(
    const uint16_t* __restrict__ a, const float* __restrict__ w0, uint16_t* __restrict__ x,
    const float* __restrict__ w1, uint16_t* __restrict__ y,
    int n, float eps, int a_ld, int x_ld, int y_ld) {
    constexpr int kMaxV = 3; /* up to 256 * 3 * 8 = 6144 elements */
    __shared__ float s_red[8];

    const int tid  = (int)threadIdx.x;
    const int lane = tid & 31;
    const int wave = tid >> 5;
    const int m    = (int)blockIdx.x;
    const int nv   = n >> 3;

    pdl_wait();

    const uint4* ar  = reinterpret_cast<const uint4*>(a + (size_t)m * a_ld);
    uint4*       xr  = reinterpret_cast<uint4*>(x + (size_t)m * x_ld);
    uint4*       yr  = reinterpret_cast<uint4*>(y + (size_t)m * y_ld);
    const float4* w0p = reinterpret_cast<const float4*>(w0);
    const float4* w1p = reinterpret_cast<const float4*>(w1);

    float av[kMaxV][8], xv[kMaxV][8], wa[kMaxV][8], wy[kMaxV][8];
    float ss = 0.0f;
#pragma unroll
    for (int k = 0; k < kMaxV; ++k) {
        const int vi = tid + k * 256;
        if (vi < nv) {
            const uint4 va = ar[vi];
            const uint4 vx = xr[vi];
            const uint32_t ua[4] = { va.x, va.y, va.z, va.w };
            const uint32_t ux[4] = { vx.x, vx.y, vx.z, vx.w };
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                av[k][2 * j + 0] = bf16_to_f32((uint16_t)(ua[j] & 0xFFFFu));
                av[k][2 * j + 1] = bf16_to_f32((uint16_t)(ua[j] >> 16));
                xv[k][2 * j + 0] = bf16_to_f32((uint16_t)(ux[j] & 0xFFFFu));
                xv[k][2 * j + 1] = bf16_to_f32((uint16_t)(ux[j] >> 16));
            }
            const float4 fa0 = w0p[2 * vi + 0], fa1 = w0p[2 * vi + 1];
            const float4 fy0 = w1p[2 * vi + 0], fy1 = w1p[2 * vi + 1];
            wa[k][0] = fa0.x; wa[k][1] = fa0.y; wa[k][2] = fa0.z; wa[k][3] = fa0.w;
            wa[k][4] = fa1.x; wa[k][5] = fa1.y; wa[k][6] = fa1.z; wa[k][7] = fa1.w;
            wy[k][0] = fy0.x; wy[k][1] = fy0.y; wy[k][2] = fy0.z; wy[k][3] = fy0.w;
            wy[k][4] = fy1.x; wy[k][5] = fy1.y; wy[k][6] = fy1.z; wy[k][7] = fy1.w;
#pragma unroll
            for (int j = 0; j < 8; ++j) ss += av[k][j] * av[k][j];
        }
    }
    ss = wave_sum(ss);
    if (lane == 0) s_red[wave] = ss;
    __syncthreads();
    if (wave == 0) {
        float t = lane < 8 ? s_red[lane] : 0.0f;
        t = wave_sum(t);
        if (lane == 0) s_red[0] = rsqrtf(t / (float)n + eps);
    }
    __syncthreads();
    const float sa = s_red[0];

    ss = 0.0f;
#pragma unroll
    for (int k = 0; k < kMaxV; ++k) {
        const int vi = tid + k * 256;
        if (vi < nv) {
            uint32_t out_x[4];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float t0 = bf16_to_f32(f32_to_bf16((av[k][2 * j + 0] * sa) * wa[k][2 * j + 0]));
                const float t1 = bf16_to_f32(f32_to_bf16((av[k][2 * j + 1] * sa) * wa[k][2 * j + 1]));
                const uint16_t h0 = f32_to_bf16(xv[k][2 * j + 0] + t0);
                const uint16_t h1 = f32_to_bf16(xv[k][2 * j + 1] + t1);
                xv[k][2 * j + 0] = bf16_to_f32(h0);
                xv[k][2 * j + 1] = bf16_to_f32(h1);
                ss += xv[k][2 * j + 0] * xv[k][2 * j + 0] + xv[k][2 * j + 1] * xv[k][2 * j + 1];
                out_x[j] = (uint32_t)h0 | ((uint32_t)h1 << 16);
            }
            xr[vi] = make_uint4(out_x[0], out_x[1], out_x[2], out_x[3]);
        }
    }
    ss = wave_sum(ss);
    if (lane == 0) s_red[wave] = ss;
    __syncthreads();
    if (wave == 0) {
        float t = lane < 8 ? s_red[lane] : 0.0f;
        t = wave_sum(t);
        if (lane == 0) s_red[0] = rsqrtf(t / (float)n + eps);
    }
    __syncthreads();
    const float sx = s_red[0];

#pragma unroll
    for (int k = 0; k < kMaxV; ++k) {
        const int vi = tid + k * 256;
        if (vi < nv) {
            uint32_t out_y[4];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const uint16_t h0 = f32_to_bf16((xv[k][2 * j + 0] * sx) * wy[k][2 * j + 0]);
                const uint16_t h1 = f32_to_bf16((xv[k][2 * j + 1] * sx) * wy[k][2 * j + 1]);
                out_y[j] = (uint32_t)h0 | ((uint32_t)h1 << 16);
            }
            yr[vi] = make_uint4(out_y[0], out_y[1], out_y[2], out_y[3]);
        }
    }
    pdl_launch_dependents();
}

__global__ __launch_bounds__(256) void cu_norm_add_norm_scalar_kernel(
    const uint16_t* __restrict__ a, const float* __restrict__ w0, uint16_t* __restrict__ x,
    const float* __restrict__ w1, uint16_t* __restrict__ y,
    int n, float eps, int a_ld, int x_ld, int y_ld) {
    __shared__ float s_red[8];
    const int tid  = (int)threadIdx.x;
    const int lane = tid & 31;
    const int wave = tid >> 5;
    const int m    = (int)blockIdx.x;

    pdl_wait();
    const uint16_t* ar = a + (size_t)m * a_ld;
    uint16_t*       xr = x + (size_t)m * x_ld;
    uint16_t*       yr = y + (size_t)m * y_ld;

    float ss = 0.0f;
    for (int i = tid; i < n; i += 256) {
        const float v = bf16_to_f32(ar[i]);
        ss += v * v;
    }
    ss = wave_sum(ss);
    if (lane == 0) s_red[wave] = ss;
    __syncthreads();
    if (wave == 0) {
        float t = lane < 8 ? s_red[lane] : 0.0f;
        t = wave_sum(t);
        if (lane == 0) s_red[0] = rsqrtf(t / (float)n + eps);
    }
    __syncthreads();
    const float sa = s_red[0];

    ss = 0.0f;
    for (int i = tid; i < n; i += 256) {
        const float t = bf16_to_f32(f32_to_bf16((bf16_to_f32(ar[i]) * sa) * w0[i]));
        const uint16_t hx = f32_to_bf16(bf16_to_f32(xr[i]) + t);
        xr[i] = hx;
        const float xv = bf16_to_f32(hx);
        ss += xv * xv;
    }
    ss = wave_sum(ss);
    if (lane == 0) s_red[wave] = ss;
    __syncthreads();
    if (wave == 0) {
        float t = lane < 8 ? s_red[lane] : 0.0f;
        t = wave_sum(t);
        if (lane == 0) s_red[0] = rsqrtf(t / (float)n + eps);
    }
    __syncthreads();
    const float sx = s_red[0];

    for (int i = tid; i < n; i += 256) {
        yr[i] = f32_to_bf16((bf16_to_f32(xr[i]) * sx) * w1[i]);
    }
    pdl_launch_dependents();
}

/* ================================================================== 8. act_mul (PDL) */
template <int ACT>
__device__ __forceinline__ float cu_act_of(float g) {
    if constexpr (ACT == 0) return g / (1.0f + expf(-g));
    if constexpr (ACT == 1) return 0.5f * g * (1.0f + erff(g * 0.70710678118654752f));
    if constexpr (ACT == 3) return 1.0f / (1.0f + expf(-g));
    if constexpr (ACT == 4) {
        const float k = bf16_to_f32(f32_to_bf16(1.702f));
        return 1.0f / (1.0f + expf(-bf16_to_f32(f32_to_bf16(g * k))));
    }
    if constexpr (ACT == 5) return fmaxf(g, 0.0f);
    return 0.5f * g * (1.0f + tanhf(0.7978845608028654f * (g + 0.044715f * g * g * g)));
}

template <int ACT, bool VEC8>
__global__ __launch_bounds__(256) void cu_act_mul_kernel(
    const uint16_t* __restrict__ a, const uint16_t* __restrict__ b, uint16_t* __restrict__ y,
    uint32_t n, uint32_t a_ld, uint32_t b_ld, uint32_t y_ld, uint32_t M) {
    pdl_wait();
    if constexpr (VEC8) {
        const uint32_t vi = blockIdx.x * 256u + threadIdx.x;
        const uint32_t nv = n >> 3;
        if (vi < nv) {
            for (uint32_t m = blockIdx.y; m < M; m += gridDim.y) {
                const uint4 va = reinterpret_cast<const uint4*>(a + (size_t)m * a_ld)[vi];
                const uint4 vb = reinterpret_cast<const uint4*>(b + (size_t)m * b_ld)[vi];
                const uint32_t ua[4] = { va.x, va.y, va.z, va.w };
                const uint32_t ub[4] = { vb.x, vb.y, vb.z, vb.w };
                uint32_t uy[4];
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const float g0 = bf16_to_f32(f32_to_bf16(cu_act_of<ACT>(bf16_to_f32((uint16_t)(ua[j] & 0xFFFFu)))));
                    const float g1 = bf16_to_f32(f32_to_bf16(cu_act_of<ACT>(bf16_to_f32((uint16_t)(ua[j] >> 16)))));
                    const uint16_t h0 = f32_to_bf16(g0 * bf16_to_f32((uint16_t)(ub[j] & 0xFFFFu)));
                    const uint16_t h1 = f32_to_bf16(g1 * bf16_to_f32((uint16_t)(ub[j] >> 16)));
                    uy[j] = (uint32_t)h0 | ((uint32_t)h1 << 16);
                }
                reinterpret_cast<uint4*>(y + (size_t)m * y_ld)[vi] = make_uint4(uy[0], uy[1], uy[2], uy[3]);
            }
        }
    } else {
        const uint32_t i = blockIdx.x * 256u + threadIdx.x;
        if (i < n) {
            for (uint32_t m = blockIdx.y; m < M; m += gridDim.y) {
                const float g = bf16_to_f32(f32_to_bf16(cu_act_of<ACT>(bf16_to_f32(a[(size_t)m * a_ld + i]))));
                y[(size_t)m * y_ld + i] = f32_to_bf16(g * bf16_to_f32(b[(size_t)m * b_ld + i]));
            }
        }
    }
    pdl_launch_dependents();
}

/* ================================================================== 9. add (PDL) */
template <bool VEC8, bool HAS_DIV>
__global__ __launch_bounds__(256) void cu_add_bf16_kernel(
    const uint16_t* __restrict__ a, const uint16_t* __restrict__ b, uint16_t* __restrict__ y,
    uint32_t n, uint32_t a_ld, int b_ld, uint32_t y_ld, uint32_t M, float div) {
    pdl_wait();
    if constexpr (VEC8) {
        const uint32_t vi = blockIdx.x * 256u + threadIdx.x;
        const uint32_t nv = n >> 3;
        if (vi < nv) {
            for (uint32_t m = blockIdx.y; m < M; m += gridDim.y) {
                const uint4 va = reinterpret_cast<const uint4*>(a + (size_t)m * a_ld)[vi];
                const uint4 vb = reinterpret_cast<const uint4*>(b + (b_ld > 0 ? (size_t)m * (uint32_t)b_ld : 0u))[vi];
                const uint32_t ua[4] = { va.x, va.y, va.z, va.w };
                const uint32_t ub[4] = { vb.x, vb.y, vb.z, vb.w };
                uint32_t uy[4];
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    uint16_t h0 = f32_to_bf16(bf16_to_f32((uint16_t)(ua[j] & 0xFFFFu)) + bf16_to_f32((uint16_t)(ub[j] & 0xFFFFu)));
                    uint16_t h1 = f32_to_bf16(bf16_to_f32((uint16_t)(ua[j] >> 16)) + bf16_to_f32((uint16_t)(ub[j] >> 16)));
                    if constexpr (HAS_DIV) {
                        h0 = f32_to_bf16(bf16_to_f32(h0) / div);
                        h1 = f32_to_bf16(bf16_to_f32(h1) / div);
                    }
                    uy[j] = (uint32_t)h0 | ((uint32_t)h1 << 16);
                }
                reinterpret_cast<uint4*>(y + (size_t)m * y_ld)[vi] = make_uint4(uy[0], uy[1], uy[2], uy[3]);
            }
        }
    } else {
        const uint32_t i = blockIdx.x * 256u + threadIdx.x;
        if (i < n) {
            for (uint32_t m = blockIdx.y; m < M; m += gridDim.y) {
                const size_t bi = b_ld > 0 ? (size_t)m * (uint32_t)b_ld + i : (size_t)i;
                uint16_t h = f32_to_bf16(bf16_to_f32(a[(size_t)m * a_ld + i]) + bf16_to_f32(b[bi]));
                if constexpr (HAS_DIV) h = f32_to_bf16(bf16_to_f32(h) / div);
                y[(size_t)m * y_ld + i] = h;
            }
        }
    }
    pdl_launch_dependents();
}

/* ================================================================== 10. mul_weight (PDL) */
template <bool WF32, bool SCALAR_W, bool VEC8>
__global__ __launch_bounds__(256) void cu_mul_weight_bf16_kernel(
    const uint16_t* __restrict__ x, const void* __restrict__ w, uint16_t* __restrict__ y,
    uint32_t n, uint32_t x_ld, uint32_t y_ld, uint32_t M) {
    pdl_wait();
    const float sw = SCALAR_W ? (WF32 ? reinterpret_cast<const float*>(w)[0]
                                      : bf16_to_f32(reinterpret_cast<const uint16_t*>(w)[0]))
                              : 1.0f;
    if constexpr (VEC8) {
        const uint32_t vi = blockIdx.x * 256u + threadIdx.x;
        const uint32_t nv = n >> 3;
        if (vi < nv) {
            float wv[8];
            if constexpr (!SCALAR_W) {
                if constexpr (WF32) {
                    const float4 f0 = reinterpret_cast<const float4*>(w)[2 * vi + 0];
                    const float4 f1 = reinterpret_cast<const float4*>(w)[2 * vi + 1];
                    wv[0] = f0.x; wv[1] = f0.y; wv[2] = f0.z; wv[3] = f0.w;
                    wv[4] = f1.x; wv[5] = f1.y; wv[6] = f1.z; wv[7] = f1.w;
                } else {
                    const uint4 vw = reinterpret_cast<const uint4*>(w)[vi];
                    const uint32_t uw[4] = { vw.x, vw.y, vw.z, vw.w };
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        wv[2 * j + 0] = bf16_to_f32((uint16_t)(uw[j] & 0xFFFFu));
                        wv[2 * j + 1] = bf16_to_f32((uint16_t)(uw[j] >> 16));
                    }
                }
            }
            for (uint32_t m = blockIdx.y; m < M; m += gridDim.y) {
                const uint4 vx = reinterpret_cast<const uint4*>(x + (size_t)m * x_ld)[vi];
                const uint32_t ux[4] = { vx.x, vx.y, vx.z, vx.w };
                uint32_t uy[4];
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const float w0 = SCALAR_W ? sw : wv[2 * j + 0];
                    const float w1 = SCALAR_W ? sw : wv[2 * j + 1];
                    const uint16_t h0 = f32_to_bf16(bf16_to_f32((uint16_t)(ux[j] & 0xFFFFu)) * w0);
                    const uint16_t h1 = f32_to_bf16(bf16_to_f32((uint16_t)(ux[j] >> 16)) * w1);
                    uy[j] = (uint32_t)h0 | ((uint32_t)h1 << 16);
                }
                reinterpret_cast<uint4*>(y + (size_t)m * y_ld)[vi] = make_uint4(uy[0], uy[1], uy[2], uy[3]);
            }
        }
    } else {
        const uint32_t i = blockIdx.x * 256u + threadIdx.x;
        if (i < n) {
            const float wi = SCALAR_W ? sw : (WF32 ? reinterpret_cast<const float*>(w)[i]
                                                   : bf16_to_f32(reinterpret_cast<const uint16_t*>(w)[i]));
            for (uint32_t m = blockIdx.y; m < M; m += gridDim.y) {
                y[(size_t)m * y_ld + i] = f32_to_bf16(bf16_to_f32(x[(size_t)m * x_ld + i]) * wi);
            }
        }
    }
    pdl_launch_dependents();
}

}  // namespace

extern "C" int cu_rad_qk_norm_rope(const RadArgs* a, RadStream stream) {
    if (!a) return RAD_E_INVAL;
    const RadTensor* qkv = cu_opt(a, 0);
    const RadTensor* pos = cu_opt(a, 1);
    const RadTensor* qw  = cu_opt(a, 2);
    const RadTensor* kw  = cu_opt(a, 3);
    if (!qkv || !cu_is_bf16(qkv)) return RAD_E_DTYPE;

    const RadTensor* w0 = qw ? qw : kw;
    if (w0 && ((w0->dtype != RAD_BF16 && w0->dtype != RAD_F32) ||
               (qw && kw && kw->dtype != qw->dtype)))
        return RAD_E_DTYPE;
    if ((qw && !cu_contig(qw)) || (kw && !cu_contig(kw))) return RAD_E_STRIDE;

    const int64_t hd  = cu_geti_or(a, "head_dim", 0);
    const int64_t nh  = cu_geti_or(a, "n_head", 0);
    const int64_t nkv = cu_geti_or(a, "n_head_kv", 0);
    const int64_t rot = cu_geti_or(a, "rotary_dim", hd);
    if (hd <= 0 || hd > 512 || (hd % 32) != 0 || nh <= 0 || nkv <= 0) return RAD_E_SHAPE;
    if ((qw && cu_numel(qw) < hd) || (kw && cu_numel(kw) < hd)) return RAD_E_SHAPE;
    if (rot < 0 || rot > hd || (rot & 1)) return RAD_E_SHAPE;

    const char* mode = cu_gets(a, "mode");
    int md = 0;
    if (mode && std::strcmp(mode, "gptj") == 0) md = 1;
    else if (mode && std::strcmp(mode, "neox") != 0) return RAD_E_UNSUPPORTED;
    if (md == 0 && rot > 0 && ((rot / 2) % 32) != 0) return RAD_E_SHAPE;
    if (md == 1 && (hd % 64) != 0) return RAD_E_SHAPE;

    if (rot > 0 && !pos) return RAD_E_INVAL;
    if (pos && pos->dtype != RAD_I32 && pos->dtype != RAD_F32) return RAD_E_DTYPE;
    if (pos && (pos->rank == 2 ? pos->stride[1] != 1 : !cu_contig(pos))) return RAD_E_STRIDE;
    if (pos && pos->rank >= 2 && pos->shape[0] != 1 && pos->shape[pos->rank - 1] != 1)
        return RAD_E_SHAPE;

    const int64_t width = (nh + 2 * nkv) * hd;
    int64_t Mq = 0;
    const int64_t ld = cu_rows_pitch(qkv, width, &Mq);
    if (ld < 0) return RAD_E_STRIDE;
    const int64_t M = pos ? cu_numel(pos) : Mq;
    if (M <= 0) return RAD_OK;
    if (Mq < M) return RAD_E_SHAPE;

    const int v_norm = (int)cu_geti_or(a, "v_norm", 0);
    const float theta  = (float)rad_args_getf_or(a, "theta", 10000.0);
    const float eps    = (float)rad_args_getf_or(a, "eps", 1e-6);
    const float rscale = (float)rad_args_getf_or(a, "scale", 1.0);
    const float wadd   = (float)rad_args_getf_or(a, "wadd", 0.0);
    const bool wf32    = w0 && w0->dtype == RAD_F32;
    const bool pf32    = pos && pos->dtype == RAD_F32;
    const uint32_t n_norm = (uint32_t)(nh + nkv + (v_norm ? nkv : 0));
    if (n_norm > 65535u) return RAD_E_SHAPE;

    const dim3 grid((unsigned)M, n_norm);
    const cudaStream_t cs = (cudaStream_t)stream;
#define CU_QNR(MD, WF, PF)                                                                          \
    launch_pdl(cu_qk_norm_rope_kernel<MD, WF, PF>, grid, dim3(32), 0, cs,                           \
               (uint16_t*)qkv->data, pos ? pos->data : nullptr, qw ? qw->data : nullptr,            \
               kw ? kw->data : nullptr, (uint32_t)hd, (uint32_t)nh, (uint32_t)nkv, (uint32_t)rot,   \
               v_norm, theta, eps, rscale, wadd, (uint32_t)ld)
    if (md == 0) {
        if (wf32) { if (pf32) CU_QNR(0, true, true); else CU_QNR(0, true, false); }
        else      { if (pf32) CU_QNR(0, false, true); else CU_QNR(0, false, false); }
    } else {
        if (wf32) { if (pf32) CU_QNR(1, true, true); else CU_QNR(1, true, false); }
        else      { if (pf32) CU_QNR(1, false, true); else CU_QNR(1, false, false); }
    }
#undef CU_QNR
    return cudaGetLastError() == cudaSuccess ? RAD_OK : RAD_E_DEVICE;
}

extern "C" int cu_rad_norm_add_norm(const RadArgs* a, RadStream stream) {
    if (!a || a->n_t < 5) return RAD_E_INVAL;
    const RadTensor* A  = cu_opt(a, 0);
    const RadTensor* Wa = cu_opt(a, 1);
    const RadTensor* X  = cu_opt(a, 2);
    const RadTensor* Wy = cu_opt(a, 3);
    const RadTensor* Y  = cu_opt(a, 4);
    if (!A || !Wa || !X || !Wy || !Y) return RAD_E_INVAL;
    if (!cu_is_bf16(A) || !cu_is_bf16(X) || !cu_is_bf16(Y) ||
        Wa->dtype != RAD_F32 || Wy->dtype != RAD_F32)
        return RAD_E_DTYPE;

    const int64_t n = cu_geti_or(a, "n", 0);
    const float eps = (float)rad_args_getf_or(a, "eps", 1e-6);
    if (n <= 0 || n > 6144) return RAD_E_SHAPE;
    if (cu_numel(Wa) != n || cu_numel(Wy) != n || !cu_contig(Wa) || !cu_contig(Wy))
        return RAD_E_SHAPE;

    int64_t Ma = 0, Mx = 0, My = 0;
    const int64_t a_ld = cu_rows_pitch(A, n, &Ma);
    const int64_t x_ld = cu_rows_pitch(X, n, &Mx);
    const int64_t y_ld = cu_rows_pitch(Y, n, &My);
    if (a_ld < 0 || x_ld < 0 || y_ld < 0) return RAD_E_STRIDE;
    const int64_t M = Mx;
    if (M <= 0) return RAD_OK;
    if (Ma < M || My < M) return RAD_E_SHAPE;

    const bool vec8 = ((n & 7) == 0) && ((a_ld & 7) == 0) && ((x_ld & 7) == 0) && ((y_ld & 7) == 0) &&
                      ((((uintptr_t)A->data | (uintptr_t)X->data | (uintptr_t)Y->data |
                         (uintptr_t)Wa->data | (uintptr_t)Wy->data) & 15u) == 0u);
    const cudaStream_t cs = (cudaStream_t)stream;
    if (vec8) {
        launch_pdl(cu_norm_add_norm_vec8_kernel, dim3((unsigned)M), dim3(256), 0, cs,
                   (const uint16_t*)A->data, (const float*)Wa->data, (uint16_t*)X->data,
                   (const float*)Wy->data, (uint16_t*)Y->data, (int)n, eps,
                   (int)a_ld, (int)x_ld, (int)y_ld);
    } else {
        launch_pdl(cu_norm_add_norm_scalar_kernel, dim3((unsigned)M), dim3(256), 0, cs,
                   (const uint16_t*)A->data, (const float*)Wa->data, (uint16_t*)X->data,
                   (const float*)Wy->data, (uint16_t*)Y->data, (int)n, eps,
                   (int)a_ld, (int)x_ld, (int)y_ld);
    }
    return cudaGetLastError() == cudaSuccess ? RAD_OK : RAD_E_DEVICE;
}

extern "C" int cu_rad_act_mul(const RadArgs* a, RadStream stream) {
    if (!a || a->n_t < 3) return RAD_E_INVAL;
    const RadTensor* A = cu_opt(a, 0);
    const RadTensor* B = cu_opt(a, 1);
    const RadTensor* Y = cu_opt(a, 2);
    if (!A || !B || !Y) return RAD_E_INVAL;
    if (!cu_is_bf16(A) || !cu_is_bf16(B) || !cu_is_bf16(Y)) return RAD_E_DTYPE;

    const char* act = cu_gets(a, "act");
    int ai = -1;
    if (act && std::strcmp(act, "silu") == 0) ai = 0;
    else if (act && std::strcmp(act, "gelu") == 0) ai = 1;
    else if (act && std::strcmp(act, "gelu_tanh") == 0) ai = 2;
    else if (act && std::strcmp(act, "sigmoid") == 0) ai = 3;
    else if (act && std::strcmp(act, "quick_gelu") == 0) ai = 4;
    else if (act && std::strcmp(act, "relu") == 0) ai = 5;
    if (ai < 0) return RAD_E_UNSUPPORTED;

    const int64_t n = cu_geti_or(a, "n", cu_dim(Y, (int)Y->rank - 1));
    if (n <= 0) return RAD_E_SHAPE;
    int64_t M = 0, Ma = 0, Mb = 0;
    const int64_t y_ld = cu_rows_pitch(Y, n, &M);
    const int64_t a_ld = cu_rows_pitch(A, n, &Ma);
    const int64_t b_ld = cu_rows_pitch(B, n, &Mb);
    if (y_ld < 0 || a_ld < 0 || b_ld < 0) return RAD_E_STRIDE;
    if (M <= 0) return RAD_OK;
    if (Ma < M || Mb < M) return RAD_E_SHAPE;

    const bool vec8 = ((n & 7) == 0) && ((a_ld & 7) == 0) && ((b_ld & 7) == 0) && ((y_ld & 7) == 0) &&
                      ((((uintptr_t)A->data | (uintptr_t)B->data | (uintptr_t)Y->data) & 15u) == 0u);
    const unsigned gx = (unsigned)(vec8 ? (((n >> 3) + 255) / 256) : ((n + 255) / 256));
    const unsigned gy = (unsigned)(M < 65535 ? M : 65535);
    const cudaStream_t cs = (cudaStream_t)stream;
#define CU_ACTM(ACT_ID)                                                                             \
    do {                                                                                            \
        if (vec8) launch_pdl(cu_act_mul_kernel<ACT_ID, true>, dim3(gx, gy), dim3(256), 0, cs,       \
                             (const uint16_t*)A->data, (const uint16_t*)B->data, (uint16_t*)Y->data,\
                             (uint32_t)n, (uint32_t)a_ld, (uint32_t)b_ld, (uint32_t)y_ld, (uint32_t)M); \
        else      launch_pdl(cu_act_mul_kernel<ACT_ID, false>, dim3(gx, gy), dim3(256), 0, cs,      \
                             (const uint16_t*)A->data, (const uint16_t*)B->data, (uint16_t*)Y->data,\
                             (uint32_t)n, (uint32_t)a_ld, (uint32_t)b_ld, (uint32_t)y_ld, (uint32_t)M); \
    } while (0)
    switch (ai) {
        case 0: CU_ACTM(0); break;
        case 1: CU_ACTM(1); break;
        case 2: CU_ACTM(2); break;
        case 3: CU_ACTM(3); break;
        case 4: CU_ACTM(4); break;
        default: CU_ACTM(5); break;
    }
#undef CU_ACTM
    return cudaGetLastError() == cudaSuccess ? RAD_OK : RAD_E_DEVICE;
}

extern "C" int cu_rad_add(const RadArgs* a, RadStream stream) {
    if (!a || a->n_t < 3) return RAD_E_INVAL;
    const RadTensor* A = cu_opt(a, 0);
    const RadTensor* B = cu_opt(a, 1);
    const RadTensor* Y = cu_opt(a, 2);
    if (!A || !B || !Y) return RAD_E_INVAL;
    if (!cu_is_bf16(A) || !cu_is_bf16(B) || !cu_is_bf16(Y)) return RAD_E_DTYPE;

    const int64_t n = cu_geti_or(a, "n", cu_dim(Y, (int)Y->rank - 1));
    if (n <= 0) return RAD_E_SHAPE;
    int64_t M = 0, Ma = 0, Mb = 0;
    const int64_t y_ld = cu_rows_pitch(Y, n, &M);
    const int64_t a_ld = cu_rows_pitch(A, n, &Ma);
    if (y_ld < 0 || a_ld < 0) return RAD_E_STRIDE;
    if (M <= 0) return RAD_OK;
    if (Ma < M) return RAD_E_SHAPE;

    int64_t b_ld = 0;
    if (cu_numel(B) == n && cu_contig(B)) {
        b_ld = 0; /* row broadcast */
    } else {
        b_ld = cu_rows_pitch(B, n, &Mb);
        if (b_ld < 0) return RAD_E_STRIDE;
        if (Mb < M) return RAD_E_SHAPE;
    }

    const float div = (float)rad_args_getf_or(a, "div", 1.0);
    const bool has_div = (div != 1.0f);
    const bool vec8 = ((n & 7) == 0) && ((a_ld & 7) == 0) && ((b_ld & 7) == 0) && ((y_ld & 7) == 0) &&
                      ((((uintptr_t)A->data | (uintptr_t)B->data | (uintptr_t)Y->data) & 15u) == 0u);
    const unsigned gx = (unsigned)(vec8 ? (((n >> 3) + 255) / 256) : ((n + 255) / 256));
    const unsigned gy = (unsigned)(M < 65535 ? M : 65535);
    const cudaStream_t cs = (cudaStream_t)stream;
    if (vec8) {
        if (has_div)
            launch_pdl(cu_add_bf16_kernel<true, true>, dim3(gx, gy), dim3(256), 0, cs,
                       (const uint16_t*)A->data, (const uint16_t*)B->data, (uint16_t*)Y->data,
                       (uint32_t)n, (uint32_t)a_ld, (int)b_ld, (uint32_t)y_ld, (uint32_t)M, div);
        else
            launch_pdl(cu_add_bf16_kernel<true, false>, dim3(gx, gy), dim3(256), 0, cs,
                       (const uint16_t*)A->data, (const uint16_t*)B->data, (uint16_t*)Y->data,
                       (uint32_t)n, (uint32_t)a_ld, (int)b_ld, (uint32_t)y_ld, (uint32_t)M, div);
    } else {
        if (has_div)
            launch_pdl(cu_add_bf16_kernel<false, true>, dim3(gx, gy), dim3(256), 0, cs,
                       (const uint16_t*)A->data, (const uint16_t*)B->data, (uint16_t*)Y->data,
                       (uint32_t)n, (uint32_t)a_ld, (int)b_ld, (uint32_t)y_ld, (uint32_t)M, div);
        else
            launch_pdl(cu_add_bf16_kernel<false, false>, dim3(gx, gy), dim3(256), 0, cs,
                       (const uint16_t*)A->data, (const uint16_t*)B->data, (uint16_t*)Y->data,
                       (uint32_t)n, (uint32_t)a_ld, (int)b_ld, (uint32_t)y_ld, (uint32_t)M, div);
    }
    return cudaGetLastError() == cudaSuccess ? RAD_OK : RAD_E_DEVICE;
}

extern "C" int cu_rad_mul_weight(const RadArgs* a, RadStream stream) {
    if (!a || a->n_t < 3) return RAD_E_INVAL;
    const RadTensor* X = cu_opt(a, 0);
    const RadTensor* W = cu_opt(a, 1);
    const RadTensor* Y = cu_opt(a, 2);
    if (!X || !W || !Y) return RAD_E_INVAL;
    if (!cu_is_bf16(X) || !cu_is_bf16(Y) || (W->dtype != RAD_BF16 && W->dtype != RAD_F32))
        return RAD_E_DTYPE;

    const int64_t n = cu_geti_or(a, "n", cu_dim(Y, (int)Y->rank - 1));
    if (n <= 0) return RAD_E_SHAPE;
    int64_t M = 0, Mx = 0;
    const int64_t y_ld = cu_rows_pitch(Y, n, &M);
    const int64_t x_ld = cu_rows_pitch(X, n, &Mx);
    if (y_ld < 0 || x_ld < 0) return RAD_E_STRIDE;
    if (M <= 0) return RAD_OK;
    if (Mx < M) return RAD_E_SHAPE;

    bool scalar_w = false;
    if (cu_numel(W) == 1) scalar_w = true;
    else if (cu_numel(W) != n || !cu_contig(W)) return RAD_E_SHAPE;

    const bool wf32 = (W->dtype == RAD_F32);
    const bool w_al = scalar_w || (((uintptr_t)W->data & 15u) == 0u);
    const bool vec8 = w_al && ((n & 7) == 0) && ((x_ld & 7) == 0) && ((y_ld & 7) == 0) &&
                      ((((uintptr_t)X->data | (uintptr_t)Y->data) & 15u) == 0u);
    const unsigned gx = (unsigned)(vec8 ? (((n >> 3) + 255) / 256) : ((n + 255) / 256));
    const unsigned gy = (unsigned)(M < 65535 ? M : 65535);
    const cudaStream_t cs = (cudaStream_t)stream;
#define CU_MW(WF, SC, V8)                                                                           \
    launch_pdl(cu_mul_weight_bf16_kernel<WF, SC, V8>, dim3(gx, gy), dim3(256), 0, cs,               \
               (const uint16_t*)X->data, W->data, (uint16_t*)Y->data,                               \
               (uint32_t)n, (uint32_t)x_ld, (uint32_t)y_ld, (uint32_t)M)
    if (vec8) {
        if (wf32) { if (scalar_w) CU_MW(true, true, true);  else CU_MW(true, false, true); }
        else      { if (scalar_w) CU_MW(false, true, true); else CU_MW(false, false, true); }
    } else {
        if (wf32) { if (scalar_w) CU_MW(true, true, false);  else CU_MW(true, false, false); }
        else      { if (scalar_w) CU_MW(false, true, false); else CU_MW(false, false, false); }
    }
#undef CU_MW
    return cudaGetLastError() == cudaSuccess ? RAD_OK : RAD_E_DEVICE;
}

/* ================================================================== 11. kv_store_i8 / fp8 (PDL)
 * Fast PDL quantized paged KV scatter:
 *   - i8:  1 block (up to 512 threads, or 1 warp per head for <=256) per (token, kv_head);
 *          matches libref bit-for-bit (f16 scale clamped at 515.0, int8 codes rounded vs f16 scale).
 *   - fp8: 128-bit vectorized loads + HW cvt.rn.satfinite.e4m3x2.f32 on sm_89+. */
namespace {

__global__ __launch_bounds__(512) void cu_kv_store_i8_kernel(
    const uint16_t* __restrict__ k, const uint16_t* __restrict__ v,
    const int32_t* __restrict__ slot, uint8_t* __restrict__ kv,
    uint32_t head_dim, uint32_t kv_heads, uint32_t block_size, uint32_t n_blocks,
    uint32_t k_ld, uint32_t v_ld) {
    __shared__ float s_km[16], s_vm[16];
    const uint32_t t = blockIdx.x;
    const uint32_t h = blockIdx.y;
    const uint32_t d = threadIdx.x;
    pdl_wait();

    const int32_t s = slot[t];
    if (s < 0 || (uint32_t)s / block_size >= n_blocks) {
        pdl_launch_dependents();
        return;
    }

    const bool in = d < head_dim;
    const float kf = in ? bf16_to_f32(k[(size_t)t * k_ld + (size_t)h * head_dim + d]) : 0.0f;
    const float vf = in ? bf16_to_f32(v[(size_t)t * v_ld + (size_t)h * head_dim + d]) : 0.0f;
    float km = wave_max(fabsf(kf));
    float vm = wave_max(fabsf(vf));
    const uint32_t nw = blockDim.x >> 5;
    if ((d & 31u) == 0u) { s_km[d >> 5] = km; s_vm[d >> 5] = vm; }
    __syncthreads();
    if (d < 32u) {
        float k_all = d < nw ? s_km[d] : 0.0f;
        float v_all = d < nw ? s_vm[d] : 0.0f;
        k_all = wave_max(k_all);
        v_all = wave_max(v_all);
        if (d == 0u) { s_km[0] = k_all; s_vm[0] = v_all; }
    }
    __syncthreads();
    km = s_km[0];
    vm = s_vm[0];

    const uint16_t k16 = f32_to_f16(fminf(km / 127.0f, 515.0f));
    const uint16_t v16 = f32_to_f16(fminf(vm / 127.0f, 515.0f));
    const float ksc = f16_to_f32(k16);
    const float vsc = f16_to_f32(v16);
    if (in) {
        const uint32_t blk = (uint32_t)s / block_size;
        const uint32_t off = (uint32_t)s - blk * block_size;
        const size_t row = 2u * (size_t)head_dim + 4u;
        uint8_t* dst = kv + (((size_t)blk * kv_heads + h) * block_size + off) * row;
        const float kr = ksc > 0.0f ? rintf(kf / ksc) : 0.0f;
        const float vr = vsc > 0.0f ? rintf(vf / vsc) : 0.0f;
        dst[d]            = (uint8_t)(int8_t)(int)fminf(fmaxf(kr, -127.0f), 127.0f);
        dst[head_dim + d] = (uint8_t)(int8_t)(int)fminf(fmaxf(vr, -127.0f), 127.0f);
        if (d == 0u) {
            *reinterpret_cast<uint16_t*>(dst + 2 * head_dim)     = k16;
            *reinterpret_cast<uint16_t*>(dst + 2 * head_dim + 2) = v16;
        }
    }
    pdl_launch_dependents();
}

__device__ __forceinline__ uint32_t kv_pack_e4m3x4(float v0, float v1, float v2, float v3) {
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

template <bool VEC4>
__global__ __launch_bounds__(256) void cu_kv_store_fp8_kernel(
    const uint16_t* __restrict__ k, const uint16_t* __restrict__ v,
    const int32_t* __restrict__ slot, uint8_t* __restrict__ kv,
    uint32_t head_dim, uint32_t kv_heads, uint32_t block_size, uint32_t n_blocks,
    uint32_t k_ld, uint32_t v_ld, float inv_ks, float inv_vs) {
    pdl_wait();
    const uint32_t t = blockIdx.x;
    const int32_t s = slot[t];
    if (s < 0) { pdl_launch_dependents(); return; }
    const uint32_t blk = (uint32_t)s / block_size;
    const uint32_t off = (uint32_t)s - blk * block_size;
    if (blk >= n_blocks) { pdl_launch_dependents(); return; }

    if constexpr (VEC4) {
        const uint32_t hd4 = head_dim >> 2;
        const uint32_t tot4 = kv_heads * hd4;
        const uint2* kr = reinterpret_cast<const uint2*>(k + (size_t)t * k_ld);
        const uint2* vr = reinterpret_cast<const uint2*>(v + (size_t)t * v_ld);
        for (uint32_t idx = threadIdx.x; idx < tot4; idx += 256u) {
            const uint32_t h = idx / hd4;
            const uint32_t d4 = idx - h * hd4;
            const uint2 kv2 = kr[idx], vv2 = vr[idx];
            const size_t base = (((size_t)blk * kv_heads + h) * block_size + off) * (2u * head_dim);
            *reinterpret_cast<uint32_t*>(kv + base + d4 * 4u) = kv_pack_e4m3x4(
                bf16_to_f32((uint16_t)(kv2.x & 0xFFFFu)) * inv_ks,
                bf16_to_f32((uint16_t)(kv2.x >> 16)) * inv_ks,
                bf16_to_f32((uint16_t)(kv2.y & 0xFFFFu)) * inv_ks,
                bf16_to_f32((uint16_t)(kv2.y >> 16)) * inv_ks);
            *reinterpret_cast<uint32_t*>(kv + base + head_dim + d4 * 4u) = kv_pack_e4m3x4(
                bf16_to_f32((uint16_t)(vv2.x & 0xFFFFu)) * inv_vs,
                bf16_to_f32((uint16_t)(vv2.x >> 16)) * inv_vs,
                bf16_to_f32((uint16_t)(vv2.y & 0xFFFFu)) * inv_vs,
                bf16_to_f32((uint16_t)(vv2.y >> 16)) * inv_vs);
        }
    } else {
        const uint32_t lane = kv_heads * head_dim;
        const uint16_t* kr = k + (size_t)t * k_ld;
        const uint16_t* vr = v + (size_t)t * v_ld;
        for (uint32_t idx = threadIdx.x; idx < lane; idx += 256u) {
            const uint32_t h = idx / head_dim;
            const uint32_t d = idx - h * head_dim;
            const size_t base = (((size_t)blk * kv_heads + h) * block_size + off) * (2u * head_dim);
            kv[base + d]            = f32_to_e4m3(bf16_to_f32(kr[idx]) * inv_ks);
            kv[base + head_dim + d] = f32_to_e4m3(bf16_to_f32(vr[idx]) * inv_vs);
        }
    }
    pdl_launch_dependents();
}

}  // namespace

extern "C" int cu_rad_kv_store_i8(const RadArgs* a, RadStream stream) {
    if (!a || a->n_t < 4) return RAD_E_INVAL;
    if (cu_geti_or(a, "rope_dim", 0) > 0) return RAD_E_UNSUPPORTED;
    const RadTensor* k  = cu_opt(a, 0);
    const RadTensor* v  = cu_opt(a, 1);
    const RadTensor* sm = cu_opt(a, 2);
    const RadTensor* kv = cu_opt(a, 3);
    if (!k || !v || !sm || !kv) return RAD_E_INVAL;
    if (!cu_is_bf16(k) || !cu_is_bf16(v) || kv->dtype != RAD_I8 ||
        (sm->dtype != RAD_I32 && sm->dtype != RAD_U32))
        return RAD_E_DTYPE;
    if (!cu_contig(sm) || !cu_contig(kv)) return RAD_E_STRIDE;

    const int64_t head_dim   = cu_geti_or(a, "head_dim", cu_dim(k, (int)k->rank - 1));
    const int64_t block_size = cu_geti_or(a, "block_size", 0);
    const int64_t kv_heads   = cu_geti_or(a, "n_head_kv", kv->rank == 4 ? kv->shape[1] : 0);
    if (head_dim <= 0 || head_dim > 512 || block_size <= 0 || kv_heads <= 0) return RAD_E_SHAPE;
    if (kv->rank != 4 || kv->shape[1] != kv_heads || kv->shape[2] != block_size ||
        kv->shape[3] != 2 * head_dim + 4)
        return RAD_E_SHAPE;

    const int64_t n_blocks = kv->shape[0];
    const int64_t lane = kv_heads * head_dim;
    int64_t Mk = 0, Mv = 0;
    const int64_t k_ld = cu_rows_pitch(k, lane, &Mk);
    const int64_t v_ld = cu_rows_pitch(v, lane, &Mv);
    if (k_ld < 0 || v_ld < 0) return RAD_E_STRIDE;
    const int64_t T = cu_numel(sm);
    if (T <= 0 || Mk < T || Mv < T) return RAD_E_SHAPE;

    unsigned thr = 32u;
    while (thr < (unsigned)head_dim) thr <<= 1;
    if (thr > 512u) thr = 512u;
    launch_pdl(cu_kv_store_i8_kernel, dim3((unsigned)T, (unsigned)kv_heads), dim3(thr), 0,
               (cudaStream_t)stream, (const uint16_t*)k->data, (const uint16_t*)v->data,
               (const int32_t*)sm->data, (uint8_t*)kv->data, (uint32_t)head_dim,
               (uint32_t)kv_heads, (uint32_t)block_size, (uint32_t)n_blocks,
               (uint32_t)k_ld, (uint32_t)v_ld);
    return cudaGetLastError() == cudaSuccess ? RAD_OK : RAD_E_DEVICE;
}

extern "C" int cu_rad_kv_store_fp8(const RadArgs* a, RadStream stream) {
    if (!a || a->n_t < 4) return RAD_E_INVAL;
    const RadTensor* k  = cu_opt(a, 0);
    const RadTensor* v  = cu_opt(a, 1);
    const RadTensor* sm = cu_opt(a, 2);
    const RadTensor* kv = cu_opt(a, 3);
    if (!k || !v || !sm || !kv) return RAD_E_INVAL;
    if (!cu_is_bf16(k) || !cu_is_bf16(v) || kv->dtype != RAD_F8E4M3 ||
        (sm->dtype != RAD_I32 && sm->dtype != RAD_U32))
        return RAD_E_DTYPE;
    if (!cu_contig(sm) || !cu_contig(kv)) return RAD_E_STRIDE;

    const int64_t head_dim   = cu_geti_or(a, "head_dim", cu_dim(k, (int)k->rank - 1));
    const int64_t block_size = cu_geti_or(a, "block_size", 0);
    const int64_t kv_heads   = cu_geti_or(a, "n_head_kv", kv->rank == 4 ? kv->shape[1] : 0);
    if (head_dim <= 0 || block_size <= 0 || kv_heads <= 0) return RAD_E_SHAPE;
    if (kv->rank != 4 || kv->shape[1] != kv_heads || kv->shape[2] != block_size ||
        kv->shape[3] != 2 * head_dim)
        return RAD_E_SHAPE;

    const int64_t n_blocks = kv->shape[0];
    const int64_t lane = kv_heads * head_dim;
    int64_t Mk = 0, Mv = 0;
    const int64_t k_ld = cu_rows_pitch(k, lane, &Mk);
    const int64_t v_ld = cu_rows_pitch(v, lane, &Mv);
    if (k_ld < 0 || v_ld < 0) return RAD_E_STRIDE;
    const int64_t T = cu_numel(sm);
    if (T <= 0 || Mk < T || Mv < T) return RAD_E_SHAPE;

    const float k_scale = (float)rad_args_getf_or(a, "k_scale", 1.0);
    const float v_scale = (float)rad_args_getf_or(a, "v_scale", 1.0);
    const float inv_ks = (k_scale > 0.0f) ? (1.0f / k_scale) : 1.0f;
    const float inv_vs = (v_scale > 0.0f) ? (1.0f / v_scale) : 1.0f;

    const bool vec4 = ((head_dim & 3) == 0) && ((k_ld & 3) == 0) && ((v_ld & 3) == 0) &&
                      ((((uintptr_t)k->data | (uintptr_t)v->data) & 7u) == 0u) &&
                      (((uintptr_t)kv->data & 3u) == 0u);
    const cudaStream_t cs = (cudaStream_t)stream;
    if (vec4)
        launch_pdl(cu_kv_store_fp8_kernel<true>, dim3((unsigned)T), dim3(256), 0, cs,
                   (const uint16_t*)k->data, (const uint16_t*)v->data, (const int32_t*)sm->data,
                   (uint8_t*)kv->data, (uint32_t)head_dim, (uint32_t)kv_heads,
                   (uint32_t)block_size, (uint32_t)n_blocks, (uint32_t)k_ld, (uint32_t)v_ld,
                   inv_ks, inv_vs);
    else
        launch_pdl(cu_kv_store_fp8_kernel<false>, dim3((unsigned)T), dim3(256), 0, cs,
                   (const uint16_t*)k->data, (const uint16_t*)v->data, (const int32_t*)sm->data,
                   (uint8_t*)kv->data, (uint32_t)head_dim, (uint32_t)kv_heads,
                   (uint32_t)block_size, (uint32_t)n_blocks, (uint32_t)k_ld, (uint32_t)v_ld,
                   inv_ks, inv_vs);
    return cudaGetLastError() == cudaSuccess ? RAD_OK : RAD_E_DEVICE;
}

/* ================================================================== 11. qkv_norm_rope[_kv_store] (PDL)
 * Fused per-head Q/K RMSNorm + optional V unit-gain RMSNorm (or V-from-raw-K) + NeoX RoPE
 * (rotary or proportional head ladder) + optional paged KV cache store (bf16 / i8 / fp8_e4m3).
 * 1 warp (32 threads) per (token, head) -> high SM parallelism at decode M=1..16, PDL-chained,
 * byte-identical to standalone norm + rope + kv_store. */
namespace {

template <int KV>
__device__ __forceinline__ void cu_qkv_put_kv(
    void* __restrict__ kvc, size_t off, size_t soff,
    const uint16_t* vals, int E, uint32_t lane, float inv) {
    if constexpr (KV == 2) {
        uint16_t* dst = reinterpret_cast<uint16_t*>(kvc) + off;
#pragma unroll
        for (int j = 0; j < 16; ++j)
            if (j < E) dst[lane + 32u * (uint32_t)j] = vals[j];
    } else if constexpr (KV == 1) {
        uint8_t* dst = reinterpret_cast<uint8_t*>(kvc) + off;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
#pragma unroll
        for (int j = 0; j < 16; j += 2) {
            if (j + 1 < E) {
                const float f0 = bf16_to_f32(vals[j]) * inv;
                const float f1 = bf16_to_f32(vals[j + 1]) * inv;
                uint16_t pk;
                asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(pk) : "f"(f0), "f"(f1));
                dst[lane + 32u * (uint32_t)j]       = (uint8_t)(pk & 0xFFu);
                dst[lane + 32u * (uint32_t)(j + 1)] = (uint8_t)(pk >> 8);
            } else if (j < E) {
                const float f0 = bf16_to_f32(vals[j]) * inv;
                uint16_t pk;
                asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(pk) : "f"(f0), "f"(0.0f));
                dst[lane + 32u * (uint32_t)j] = (uint8_t)(pk & 0xFFu);
            }
        }
#else
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            if (j < E) {
                const float f = fminf(fmaxf(bf16_to_f32(vals[j]) * inv, -448.0f), 448.0f);
                dst[lane + 32u * (uint32_t)j] = f32_to_e4m3(f);
            }
        }
#endif
    } else if constexpr (KV == 3) {
        float am = 0.0f;
#pragma unroll
        for (int j = 0; j < 16; ++j)
            if (j < E) am = fmaxf(am, fabsf(bf16_to_f32(vals[j])));
        am = wave_max(am);
        const uint16_t s16 = f32_to_f16(fminf(am / 127.0f, 515.0f));
        const float sc = f16_to_f32(s16);
        uint8_t* dst = reinterpret_cast<uint8_t*>(kvc) + off;
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            if (j < E) {
                const float r = sc > 0.0f ? rintf(bf16_to_f32(vals[j]) / sc) : 0.0f;
                dst[lane + 32u * (uint32_t)j] = (uint8_t)(int8_t)(int)fminf(fmaxf(r, -127.0f), 127.0f);
            }
        }
        if (lane == 0u) *reinterpret_cast<uint16_t*>(reinterpret_cast<uint8_t*>(kvc) + soff) = s16;
    }
}

template <bool WF32, bool VK, int KV>
__global__ __launch_bounds__(32) void cu_qkv_norm_rope_kv_kernel(
    uint16_t* __restrict__ q, uint16_t* __restrict__ k, uint16_t* __restrict__ v,
    const int32_t* __restrict__ pos, const void* __restrict__ qw, const void* __restrict__ kw,
    uint32_t hd, uint32_t nq, uint32_t nkv, uint32_t q_ld, uint32_t k_ld, uint32_t v_ld,
    float eps, float wadd, uint32_t rot_l, uint32_t nfreq, int den, float theta, float rscale,
    uint32_t n_pos, uint32_t m_rows, const int32_t* __restrict__ slot, void* __restrict__ kvc,
    uint32_t n_slot, uint32_t block_size, uint32_t n_blocks, float k_inv, float v_inv,
    uint32_t vnorm) {
    constexpr int kMaxE = 16;
    __shared__ uint16_t s_nb[512];

    const uint32_t m    = blockIdx.x;
    const uint32_t hh   = blockIdx.y;
    const uint32_t lane = threadIdx.x;
    if (m >= m_rows) return;

    pdl_wait();

    const int E = (int)(hd >> 5);
    const size_t row_stride = (KV == 3) ? (size_t)(2u * hd + 4u) : (size_t)(2u * hd);
    size_t base = 0;
    bool put = false;
    if constexpr (KV != 0) {
        if (m < n_slot) {
            const int32_t sl = slot[m];
            if (sl >= 0) {
                const uint32_t blk = (uint32_t)sl / block_size;
                const uint32_t off = (uint32_t)sl - blk * block_size;
                if (blk < n_blocks) {
                    put = true;
                    base = ((size_t)blk * nkv * block_size + (size_t)off) * row_stride;
                }
            }
        }
    }
    const size_t head_step = (size_t)block_size * row_stride;

    /* Separate V head (when !VK and either vnorm or KV store is active). */
    if (hh >= nq + nkv) {
        const uint32_t h = hh - nq - nkv;
        uint16_t* vp = v + (size_t)m * v_ld + (size_t)h * hd;
        uint16_t vout[kMaxE];
        if (vnorm) {
            float xv[kMaxE], ss = 0.0f;
#pragma unroll
            for (int j = 0; j < kMaxE; ++j) {
                if (j < E) {
                    xv[j] = bf16_to_f32(vp[lane + 32u * (uint32_t)j]);
                    ss += xv[j] * xv[j];
                }
            }
            const float sv = rsqrtf(wave_sum(ss) / (float)hd + eps);
#pragma unroll
            for (int j = 0; j < kMaxE; ++j) {
                if (j < E) {
                    vout[j] = f32_to_bf16(xv[j] * sv);
                    vp[lane + 32u * (uint32_t)j] = vout[j];
                }
            }
        } else if constexpr (KV != 0) {
#pragma unroll
            for (int j = 0; j < kMaxE; ++j)
                if (j < E) vout[j] = vp[lane + 32u * (uint32_t)j];
        }
        if constexpr (KV != 0) {
            if (put) {
                const size_t r0 = base + (size_t)h * head_step;
                cu_qkv_put_kv<KV>(kvc, r0 + hd, r0 + 2u * hd + 2u, vout, E, lane, v_inv);
            }
        }
        pdl_launch_dependents();
        return;
    }

    const bool isq = hh < nq;
    const uint32_t h = isq ? hh : (hh - nq);
    uint16_t* xp = isq ? (q + (size_t)m * q_ld + (size_t)h * hd)
                       : (k + (size_t)m * k_ld + (size_t)h * hd);
    const void* w = isq ? qw : kw;

    float x[kMaxE], ss = 0.0f;
#pragma unroll
    for (int j = 0; j < kMaxE; ++j) {
        if (j < E) {
            x[j] = bf16_to_f32(xp[lane + 32u * (uint32_t)j]);
            ss += x[j] * x[j];
        }
    }
    const float sc = rsqrtf(wave_sum(ss) / (float)hd + eps);

    uint16_t vout[kMaxE];
    if constexpr (VK) {
        if (!isq) {
            uint16_t* vo = v + (size_t)m * v_ld + (size_t)h * hd;
#pragma unroll
            for (int j = 0; j < kMaxE; ++j) {
                if (j < E) {
                    vout[j] = f32_to_bf16(x[j] * sc);
                    vo[lane + 32u * (uint32_t)j] = vout[j];
                }
            }
        }
    }

    uint16_t nb[kMaxE];
#pragma unroll
    for (int j = 0; j < kMaxE; ++j) {
        if (j < E) {
            const uint32_t idx = lane + 32u * (uint32_t)j;
            const float g = (WF32 ? reinterpret_cast<const float*>(w)[idx]
                                  : bf16_to_f32(reinterpret_cast<const uint16_t*>(w)[idx])) + wadd;
            nb[j] = f32_to_bf16(x[j] * sc * g);
        }
    }

    uint16_t outv[kMaxE];
    if (m < n_pos && rot_l > 0u) {
        const float div = rscale != 0.0f ? rscale : 1.0f;
        const float p0  = (float)pos[m] / div;
        const float neg_log2_step = -log2f(theta) * (2.0f / (float)den);
        const uint32_t half = rot_l >> 1;
        if ((rot_l & 63u) == 0u) {
            const int hj = (int)(half >> 5);
#pragma unroll
            for (int j = 0; j < kMaxE; ++j)
                if (j < E) outv[j] = nb[j];
#pragma unroll
            for (int j = 0; j < kMaxE / 2; ++j) {
                if (j < hj) {
                    const uint32_t i = lane + 32u * (uint32_t)j;
                    const float inv = (i < nfreq) ? exp2f(neg_log2_step * (float)i) : 0.0f;
                    float sn, cs;
                    sincosf(p0 * inv, &sn, &cs);
                    const float x0 = bf16_to_f32(nb[j]);
                    const float x1 = bf16_to_f32(nb[j + hj]);
                    outv[j]      = f32_to_bf16(x0 * cs - x1 * sn);
                    outv[j + hj] = f32_to_bf16(x0 * sn + x1 * cs);
                }
            }
        } else {
#pragma unroll
            for (int j = 0; j < kMaxE; ++j)
                if (j < E) s_nb[lane + 32u * (uint32_t)j] = nb[j];
            __syncwarp();
            for (uint32_t i = lane; i < half; i += 32u) {
                const float inv = (i < nfreq) ? exp2f(neg_log2_step * (float)i) : 0.0f;
                float sn, cs;
                sincosf(p0 * inv, &sn, &cs);
                const float x0 = bf16_to_f32(s_nb[i]);
                const float x1 = bf16_to_f32(s_nb[i + half]);
                s_nb[i]        = f32_to_bf16(x0 * cs - x1 * sn);
                s_nb[i + half] = f32_to_bf16(x0 * sn + x1 * cs);
            }
            __syncwarp();
#pragma unroll
            for (int j = 0; j < kMaxE; ++j)
                if (j < E) outv[j] = s_nb[lane + 32u * (uint32_t)j];
        }
    } else {
#pragma unroll
        for (int j = 0; j < kMaxE; ++j)
            if (j < E) outv[j] = nb[j];
    }

#pragma unroll
    for (int j = 0; j < kMaxE; ++j)
        if (j < E) xp[lane + 32u * (uint32_t)j] = outv[j];

    if constexpr (KV != 0) {
        if (!isq && put) {
            const size_t r0 = base + (size_t)h * head_step;
            cu_qkv_put_kv<KV>(kvc, r0, r0 + 2u * hd, outv, E, lane, k_inv);
            if constexpr (VK) {
                cu_qkv_put_kv<KV>(kvc, r0 + hd, r0 + 2u * hd + 2u, vout, E, lane, v_inv);
            }
        }
    }
    pdl_launch_dependents();
}

static int cu_qkv_norm_rope_launch(const RadArgs* a, RadStream stream, bool store) {
    if (!a) return RAD_E_INVAL;
    const RadTensor* q  = cu_opt(a, 0);
    const RadTensor* k  = cu_opt(a, 1);
    const RadTensor* v  = cu_opt(a, 2);
    const RadTensor* ps = cu_opt(a, 3);
    const RadTensor* qw = cu_opt(a, 4);
    const RadTensor* kw = cu_opt(a, 5);
    if (!q || !k || !v || !ps || !qw || !kw) return RAD_E_INVAL;
    if (!cu_is_bf16(q) || !cu_is_bf16(k) || !cu_is_bf16(v)) return RAD_E_DTYPE;
    if (ps->dtype != RAD_I32 || ps->rank != 1 || !cu_contig(ps)) return RAD_E_SHAPE;
    if (qw->dtype != kw->dtype || (qw->dtype != RAD_BF16 && qw->dtype != RAD_F32)) return RAD_E_DTYPE;
    if (!cu_contig(qw) || !cu_contig(kw)) return RAD_E_STRIDE;

    const int64_t hd  = cu_geti_or(a, "head_dim", 0);
    const int64_t nq  = cu_geti_or(a, "n_head", 0);
    const int64_t nkv = cu_geti_or(a, "n_head_kv", 0);
    const int64_t rot = cu_geti_or(a, "rotary_dim", hd);
    const int64_t vk  = cu_geti_or(a, "v_from_k", 0);
    const int64_t vn  = cu_geti_or(a, "v_norm", 1);
    if (hd <= 0 || hd > 512 || (hd % 32) != 0) return RAD_E_SHAPE;
    if (vk && !vn) return RAD_E_INVAL;
    if (nq < 0 || nkv <= 0 || rot < 0 || rot > hd || (rot & 1)) return RAD_E_SHAPE;
    if (cu_numel(qw) != hd || cu_numel(kw) != hd) return RAD_E_SHAPE;

    const char* mode = cu_gets(a, "mode");
    if (mode && std::strcmp(mode, "neox") != 0) return RAD_E_UNSUPPORTED;
    if (rad_args_getf_or(a, "yarn_factor", 0.0) != 0.0) return RAD_E_UNSUPPORTED;
    const char* lad = cu_gets(a, "ladder");
    int64_t den = rot;
    if (lad) {
        if (std::strcmp(lad, "head") == 0) den = hd;
        else if (std::strcmp(lad, "rotary") != 0) return RAD_E_UNSUPPORTED;
    }
    const int64_t nfreq = rot / 2;
    const int64_t rot_l = (den == hd && rot < hd) ? hd : rot;

    int64_t M = 0, Mk = 0, Mv = 0;
    const int64_t q_ld = nq ? cu_rows_pitch(q, nq * hd, &M) : 0;
    const int64_t k_ld = cu_rows_pitch(k, nkv * hd, &Mk);
    const int64_t v_ld = cu_rows_pitch(v, nkv * hd, &Mv);
    if (q_ld < 0 || k_ld < 0 || v_ld < 0) return RAD_E_STRIDE;
    if (!nq) M = Mk;
    const int64_t Mp = cu_numel(ps);
    if (Mp <= 0 || M < Mp || Mk != M || Mv != M) return RAD_E_SHAPE;

    int kvw = 0;
    const RadTensor* sm = nullptr;
    const RadTensor* kv = nullptr;
    int64_t bs = 0, nblk = 0, nslot = 0;
    float kinv = 1.0f, vinv = 1.0f;
    if (store) {
        sm = cu_opt(a, 6);
        kv = cu_opt(a, 7);
        if (!sm || !kv) return RAD_E_INVAL;
        if ((sm->dtype != RAD_I32 && sm->dtype != RAD_U32) || !cu_contig(sm) || !cu_contig(kv))
            return RAD_E_STRIDE;
        bs = cu_geti_or(a, "block_size", 0);
        if (bs <= 0 || kv->rank != 4 || kv->shape[1] != nkv || kv->shape[2] != bs ||
            kv->shape[3] != (kv->dtype == RAD_I8 ? 2 * hd + 4 : 2 * hd))
            return RAD_E_SHAPE;
        nblk  = kv->shape[0];
        nslot = cu_numel(sm);
        if (nslot <= 0 || nslot > M) return RAD_E_SHAPE;
        if (kv->dtype == RAD_F8E4M3) {
            const double ks = rad_args_getf_or(a, "k_scale", 1.0);
            const double vs = rad_args_getf_or(a, "v_scale", 1.0);
            if (!(ks > 0.0) || !(vs > 0.0)) return RAD_E_INVAL;
            kinv = 1.0f / (float)ks;
            vinv = 1.0f / (float)vs;
            kvw = 1;
        } else if (kv->dtype == RAD_BF16) {
            kvw = 2;
        } else if (kv->dtype == RAD_I8) {
            kvw = 3;
        } else {
            return RAD_E_DTYPE;
        }
    }

    const float eps   = (float)rad_args_getf_or(a, "eps", 1e-6);
    const float wadd  = (float)rad_args_getf_or(a, "wadd", 0.0);
    const float theta = (float)rad_args_getf_or(a, "theta", 10000.0);
    const float rsc   = (float)rad_args_getf_or(a, "scale", 1.0);
    const uint32_t heads = (uint32_t)(nq + nkv + ((vk || (!vn && !store)) ? 0 : nkv));
    if (heads > 65535u) return RAD_E_SHAPE;

    const dim3 grid((unsigned)M, heads);
    const cudaStream_t cs = (cudaStream_t)stream;
#define CU_QKV_L(WF, VK, KV)                                                                        \
    launch_pdl(cu_qkv_norm_rope_kv_kernel<WF, VK, KV>, grid, dim3(32), 0, cs,                       \
               (uint16_t*)q->data, (uint16_t*)k->data, (uint16_t*)v->data,                          \
               (const int32_t*)ps->data, qw->data, kw->data, (uint32_t)hd, (uint32_t)nq,            \
               (uint32_t)nkv, (uint32_t)q_ld, (uint32_t)k_ld, (uint32_t)v_ld, eps, wadd,            \
               (uint32_t)rot_l, (uint32_t)nfreq, (int)den, theta, rsc, (uint32_t)Mp, (uint32_t)M,   \
               sm ? (const int32_t*)sm->data : nullptr, kv ? kv->data : nullptr, (uint32_t)nslot,   \
               (uint32_t)bs, (uint32_t)nblk, kinv, vinv, (uint32_t)(vn ? 1 : 0))
#define CU_QKV_KV(WF, VK)                                                                           \
    do { if (kvw == 1) CU_QKV_L(WF, VK, 1); else if (kvw == 2) CU_QKV_L(WF, VK, 2);                 \
         else if (kvw == 3) CU_QKV_L(WF, VK, 3); else CU_QKV_L(WF, VK, 0); } while (0)
    if (qw->dtype == RAD_F32) {
        if (vk) CU_QKV_KV(true, true);
        else    CU_QKV_KV(true, false);
    } else {
        if (vk) CU_QKV_KV(false, true);
        else    CU_QKV_KV(false, false);
    }
#undef CU_QKV_KV
#undef CU_QKV_L
    return cudaGetLastError() == cudaSuccess ? RAD_OK : RAD_E_DEVICE;
}

/* ================================================================== embed_lookup (bf16)
 * Coalesced 128-bit (uint4 = 8 bf16) burst gather from VRAM or pinned host memory over PCIe,
 * 1 block (256 threads) per token, PDL-enabled. */
template <bool VEC8>
__global__ __launch_bounds__(256) void cu_embed_lookup_bf16_kernel(
    const int32_t* __restrict__ tok, const uint16_t* __restrict__ wte, uint16_t* __restrict__ x,
    uint32_t n_embd, int32_t n_vocab, int32_t vocab_off, uint32_t x_ld, float mult) {
    pdl_wait();
    const uint32_t m = blockIdx.x;
    const int32_t id = tok[m] - vocab_off;
    uint16_t* __restrict__ dst = x + (size_t)m * x_ld;

    if constexpr (VEC8) {
        const uint32_t n8 = n_embd >> 3;
        uint4* __restrict__ dst4 = reinterpret_cast<uint4*>(dst);
        if (id < 0 || id >= n_vocab) {
            const uint4 z = make_uint4(0u, 0u, 0u, 0u);
            for (uint32_t i = threadIdx.x; i < n8; i += 256u) dst4[i] = z;
        } else {
            const uint4* __restrict__ src4 =
                reinterpret_cast<const uint4*>(wte + (size_t)id * n_embd);
            if (mult == 1.0f) {
                for (uint32_t i = threadIdx.x; i < n8; i += 256u) dst4[i] = src4[i];
            } else {
                for (uint32_t i = threadIdx.x; i < n8; i += 256u) {
                    const uint4 v = src4[i];
                    const uint32_t s0 = pack_bf16x2_rn(
                        bf16_to_f32((uint16_t)(v.x & 0xFFFFu)) * mult,
                        bf16_to_f32((uint16_t)(v.x >> 16)) * mult);
                    const uint32_t s1 = pack_bf16x2_rn(
                        bf16_to_f32((uint16_t)(v.y & 0xFFFFu)) * mult,
                        bf16_to_f32((uint16_t)(v.y >> 16)) * mult);
                    const uint32_t s2 = pack_bf16x2_rn(
                        bf16_to_f32((uint16_t)(v.z & 0xFFFFu)) * mult,
                        bf16_to_f32((uint16_t)(v.z >> 16)) * mult);
                    const uint32_t s3 = pack_bf16x2_rn(
                        bf16_to_f32((uint16_t)(v.w & 0xFFFFu)) * mult,
                        bf16_to_f32((uint16_t)(v.w >> 16)) * mult);
                    dst4[i] = make_uint4(s0, s1, s2, s3);
                }
            }
        }
    } else {
        if (id < 0 || id >= n_vocab) {
            for (uint32_t i = threadIdx.x; i < n_embd; i += 256u) dst[i] = 0;
        } else {
            const uint16_t* __restrict__ src = wte + (size_t)id * n_embd;
            if (mult == 1.0f) {
                for (uint32_t i = threadIdx.x; i < n_embd; i += 256u) dst[i] = src[i];
            } else {
                for (uint32_t i = threadIdx.x; i < n_embd; i += 256u)
                    dst[i] = f32_to_bf16(bf16_to_f32(src[i]) * mult);
            }
        }
    }
    pdl_launch_dependents();
}

}  // namespace

extern "C" int cu_rad_qkv_norm_rope(const RadArgs* a, RadStream stream) {
    return cu_qkv_norm_rope_launch(a, stream, false);
}

extern "C" int cu_rad_qkv_norm_rope_kv_store(const RadArgs* a, RadStream stream) {
    return cu_qkv_norm_rope_launch(a, stream, true);
}

extern "C" int cu_rad_embed_lookup_bf16(const RadArgs* a, RadStream stream) {
    const RadTensor* tok = cu_opt(a, 0);
    const RadTensor* wte = cu_opt(a, 1);
    const RadTensor* x   = cu_opt(a, 2);
    if (!tok || !wte || !x) return RAD_E_INVAL;
    if (tok->dtype != RAD_I32 || wte->dtype != RAD_BF16 || x->dtype != RAD_BF16)
        return RAD_E_DTYPE;
    if (!cu_contig(tok) || !cu_contig(wte)) return RAD_E_STRIDE;
    const long long n_embd  = cu_geti_or(a, "n_embd", cu_dim(wte, (int)wte->rank - 1));
    const long long n_vocab = cu_geti_or(a, "n_vocab", cu_dim(wte, (int)wte->rank - 2));
    const long long voff    = cu_geti_or(a, "vocab_offset", 0);
    if (n_embd <= 0 || n_vocab <= 0 || voff < 0 || cu_numel(wte) < n_vocab * n_embd)
        return RAD_E_SHAPE;
    long long M = 0;
    const long long x_ld = cu_rows_pitch(x, n_embd, &M);
    if (x_ld < 0) return RAD_E_STRIDE;
    if (M <= 0 || cu_numel(tok) < M) return RAD_E_SHAPE;
    const float mult = (float)rad_args_getf_or(a, "mult", 1.0);
    const bool vec8 = ((n_embd & 7) == 0) && ((x_ld & 7) == 0) &&
                      cu_aligned(wte->data, 16) && cu_aligned(x->data, 16);
    const cudaStream_t cs = reinterpret_cast<cudaStream_t>(stream);
    if (vec8) {
        launch_pdl(cu_embed_lookup_bf16_kernel<true>, dim3((unsigned)M), dim3(256), 0, cs,
                   static_cast<const int32_t*>(tok->data), static_cast<const uint16_t*>(wte->data),
                   static_cast<uint16_t*>(x->data), (uint32_t)n_embd, (int32_t)n_vocab,
                   (int32_t)voff, (uint32_t)x_ld, mult);
    } else {
        launch_pdl(cu_embed_lookup_bf16_kernel<false>, dim3((unsigned)M), dim3(256), 0, cs,
                   static_cast<const int32_t*>(tok->data), static_cast<const uint16_t*>(wte->data),
                   static_cast<uint16_t*>(x->data), (uint32_t)n_embd, (int32_t)n_vocab,
                   (int32_t)voff, (uint32_t)x_ld, mult);
    }
    return cudaGetLastError() == cudaSuccess ? RAD_OK : RAD_E_DEVICE;
}

/* ================================================================== logit_softcap, swiglu_oss, qk_norm_rope_gate (PDL2) */
namespace {

template <typename T>
__global__ __launch_bounds__(256) void cu_logit_softcap_kernel(
    const T* __restrict__ x, T* __restrict__ y, uint32_t n, float cap, float inv_cap,
    uint32_t x_ld, uint32_t y_ld) {
    const uint32_t m = blockIdx.x;
    const uint32_t stride = gridDim.y * 256u;
    const uint32_t i0 = blockIdx.y * 256u + threadIdx.x;
    pdl_wait();
    const T* xr = x + (size_t)m * x_ld;
    T*       yr = y + (size_t)m * y_ld;
    for (uint32_t i = i0; i < n; i += stride) {
        if constexpr (sizeof(T) == 2) {
            const float v = bf16_to_f32(xr[i]);
            yr[i] = f32_to_bf16(cap * tanhf(v * inv_cap));
        } else {
            yr[i] = cap * tanhf(xr[i] * inv_cap);
        }
    }
    pdl_launch_dependents();
}

__global__ __launch_bounds__(256) void cu_swiglu_oss_kernel(
    const uint16_t* __restrict__ gu, uint16_t* __restrict__ y,
    int64_t gp, int64_t yp, int n, float alpha, float limit, int64_t rows) {
    const int i = (int)blockIdx.y * 256 + (int)threadIdx.x;
    pdl_wait();
    if (i < n) {
        for (int64_t r = (int64_t)blockIdx.x; r < rows; r += (int64_t)gridDim.x) {
            const float g = fminf(bf16_to_f32(gu[r * gp + i]), limit);
            const float u = fminf(fmaxf(bf16_to_f32(gu[r * gp + n + i]), -limit), limit);
            y[r * yp + i] = f32_to_bf16((g / (1.0f + expf(-alpha * g))) * (u + 1.0f));
        }
    }
    pdl_launch_dependents();
}

struct CuQkKvStore {
    const uint16_t* v;
    const int32_t*  slot;
    void*           cache;
    int             v_pitch, block_size, n_blocks;
    float           k_inv, v_inv;
};

enum { CU_QKG_KV_NONE = 0, CU_QKG_KV_BF16 = 1, CU_QKG_KV_I8 = 2, CU_QKG_KV_FP8 = 3 };

template <int HD, int KV>
__global__ __launch_bounds__(256) void cu_qk_norm_rope_gate_kernel(
    const uint16_t* __restrict__ QG, const uint16_t* __restrict__ K,
    uint16_t* __restrict__ QO, uint16_t* __restrict__ KO, uint16_t* __restrict__ GO,
    const void* __restrict__ WQ, const void* __restrict__ WK,
    const void* __restrict__ CS, const void* __restrict__ POS,
    int64_t cs_rows, int nq, int nkv, int rot, float eps, float wadd,
    int qg_pitch, int k_pitch, int cs_f32, int pos_i64, int w_f32, CuQkKvStore kvs) {
    __shared__ float lds[8];
    const int tok = (int)blockIdx.x, h = (int)blockIdx.y;
    const int t = (int)threadIdx.x;
    pdl_wait();

    const int64_t p = pos_i64 ? reinterpret_cast<const int64_t*>(POS)[tok]
                              : (int64_t)reinterpret_cast<const int32_t*>(POS)[tok];
    const int half = rot >> 1;
    const bool isk = h >= nq;
    const int lh = isk ? (h - nq) : h;
    const uint16_t* in = isk ? (K + (size_t)tok * k_pitch + (size_t)lh * HD)
                             : (QG + (size_t)tok * qg_pitch + (size_t)lh * 2 * HD);
    const void* w = isk ? WK : WQ;
    uint16_t* out = isk ? (KO + ((size_t)tok * nkv + lh) * HD)
                        : (QO + ((size_t)tok * nq + lh) * HD);

    auto gain = [&](int i) -> float {
        return w_f32 ? reinterpret_cast<const float*>(w)[i]
                     : bf16_to_f32(reinterpret_cast<const uint16_t*>(w)[i]);
    };
    auto normed = [&](float v, float g, float inv) -> float {
        return bf16_to_f32(f32_to_bf16(v * inv * (g + wadd)));
    };

    const int tc = t < HD ? t : (HD - 1);
    const bool rl = t < rot, first = t < half;
    const int pt = rl ? (first ? t + half : t - half) : tc;
    const int ci = rl ? (first ? t : t - half) : 0;
    const int64_t pc = p < 0 ? 0 : (p < cs_rows ? p : (cs_rows - 1));
    const size_t co = (size_t)pc * rot;

    const float vt = bf16_to_f32(in[tc]), gt = gain(tc);
    const float vp = bf16_to_f32(in[pt]), gp = gain(pt);
    const float c = cs_f32 ? reinterpret_cast<const float*>(CS)[co + ci]
                           : bf16_to_f32(reinterpret_cast<const uint16_t*>(CS)[co + ci]);
    const float s = cs_f32 ? reinterpret_cast<const float*>(CS)[co + half + ci]
                           : bf16_to_f32(reinterpret_cast<const uint16_t*>(CS)[co + half + ci]);

    float ss = (t < HD) ? (vt * vt) : 0.0f;
    ss = wave_sum(ss);
    if ((t & 31) == 0) lds[t >> 5] = ss;
    __syncthreads();
    float sum = 0.0f;
#pragma unroll
    for (int wv = 0; wv < 8; ++wv) sum += lds[wv];
    const float inv = rsqrtf(sum / (float)HD + eps);

    float res = 0.0f;
    if (t < HD) {
        res = normed(vt, gt, inv);
        if (rl) {
            const float xp = normed(vp, gp, inv);
            res = first ? (res * c - xp * s) : (xp * s + res * c);
        }
    }
    __syncthreads();
    const uint16_t res_bf = f32_to_bf16(res);
    if (t < HD) {
        out[t] = res_bf;
        if (!isk && GO) GO[((size_t)tok * nq + lh) * HD + t] = in[HD + t];
    }

    if constexpr (KV == CU_QKG_KV_I8) {
        if (isk) {
            __shared__ float s_m[2][8];
            const bool in_h = t < HD;
            const float kf = in_h ? bf16_to_f32(res_bf) : 0.0f;
            const float vf = in_h ? bf16_to_f32(kvs.v[(size_t)tok * kvs.v_pitch + (size_t)lh * HD + t]) : 0.0f;
            float km = wave_max(fabsf(kf)), vm = wave_max(fabsf(vf));
            if ((t & 31) == 0) { s_m[0][t >> 5] = km; s_m[1][t >> 5] = vm; }
            __syncthreads();
            km = 0.0f; vm = 0.0f;
#pragma unroll
            for (int wv = 0; wv < 8; ++wv) {
                km = fmaxf(km, s_m[0][wv]);
                vm = fmaxf(vm, s_m[1][wv]);
            }
            const int32_t sl = kvs.slot[tok];
            if (in_h && sl >= 0 && (uint32_t)sl / (uint32_t)kvs.block_size < (uint32_t)kvs.n_blocks) {
                const uint32_t blk = (uint32_t)sl / (uint32_t)kvs.block_size;
                const uint32_t off = (uint32_t)sl % (uint32_t)kvs.block_size;
                const size_t rowb = (size_t)(2 * HD + 4);
                const uint16_t k16 = f32_to_f16(fminf(km / 127.0f, 515.0f));
                const uint16_t v16 = f32_to_f16(fminf(vm / 127.0f, 515.0f));
                const float ksc = f16_to_f32(k16), vsc = f16_to_f32(v16);
                const float kr = ksc > 0.0f ? rintf(kf / ksc) : 0.0f;
                const float vr = vsc > 0.0f ? rintf(vf / vsc) : 0.0f;
                uint8_t* c_dst = reinterpret_cast<uint8_t*>(kvs.cache) +
                                 (((size_t)blk * nkv + lh) * kvs.block_size + off) * rowb;
                c_dst[t]      = (uint8_t)(int8_t)(int)fminf(fmaxf(kr, -127.0f), 127.0f);
                c_dst[HD + t] = (uint8_t)(int8_t)(int)fminf(fmaxf(vr, -127.0f), 127.0f);
                if (t == 0) {
                    *reinterpret_cast<uint16_t*>(c_dst + 2 * HD)     = k16;
                    *reinterpret_cast<uint16_t*>(c_dst + 2 * HD + 2) = v16;
                }
            }
        }
    } else if constexpr (KV == CU_QKG_KV_BF16 || KV == CU_QKG_KV_FP8) {
        if (isk && t < HD) {
            const int32_t sl = kvs.slot[tok];
            if (sl >= 0 && (uint32_t)sl / (uint32_t)kvs.block_size < (uint32_t)kvs.n_blocks) {
                const uint32_t blk = (uint32_t)sl / (uint32_t)kvs.block_size;
                const uint32_t off = (uint32_t)sl % (uint32_t)kvs.block_size;
                const size_t rowb = (size_t)(2 * HD);
                const size_t at = (((size_t)blk * nkv + lh) * kvs.block_size + off) * rowb;
                const uint16_t vb = kvs.v[(size_t)tok * kvs.v_pitch + (size_t)lh * HD + t];
                if constexpr (KV == CU_QKG_KV_BF16) {
                    uint16_t* c_dst = reinterpret_cast<uint16_t*>(kvs.cache) + at;
                    c_dst[t]      = res_bf;
                    c_dst[HD + t] = vb;
                } else {
                    uint8_t* c_dst = reinterpret_cast<uint8_t*>(kvs.cache) + at;
                    const float kf = bf16_to_f32(res_bf) * kvs.k_inv;
                    const float vf = bf16_to_f32(vb) * kvs.v_inv;
                    c_dst[t]      = f32_to_e4m3(fminf(fmaxf(kf, -448.0f), 448.0f));
                    c_dst[HD + t] = f32_to_e4m3(fminf(fmaxf(vf, -448.0f), 448.0f));
                }
            }
        }
    }
    pdl_launch_dependents();
}

template <int KVF>
int cu_qkg_body(const RadArgs* a, RadStream stream, const CuQkKvStore& kvs) {
    const RadTensor* qg = cu_opt(a, 0);
    const RadTensor* k  = cu_opt(a, 1);
    const RadTensor* cs = cu_opt(a, 2);
    const RadTensor* po = cu_opt(a, 3);
    const RadTensor* wq = cu_opt(a, 4);
    const RadTensor* wk = cu_opt(a, 5);
    const RadTensor* qo = cu_opt(a, 6);
    const RadTensor* ko = cu_opt(a, 7);
    const RadTensor* go = cu_opt(a, 8);
    if (!k || !cs || !po || !wk || !ko) return RAD_E_INVAL;
    if (!cu_contig(cs) || !cu_contig(po) || !cu_contig(wk) || !cu_contig(ko)) return RAD_E_STRIDE;
    if (go && !cu_contig(go)) return RAD_E_STRIDE;

    const int64_t hd  = cu_geti_or(a, "head_dim", 0);
    const int64_t nq  = cu_geti_or(a, "n_head", 0);
    const int64_t nkv = cu_geti_or(a, "n_head_kv", 0);
    const int64_t rot = cu_geti_or(a, "rot", 0);
    if (nq < 0 || nkv < 1) return RAD_E_SHAPE;
    if (nq >= 1 && (!qg || !wq || !qo)) return RAD_E_INVAL;
    if (qg && (!cu_contig(wq) || !cu_contig(qo))) return RAD_E_STRIDE;
    if (hd != 64 && hd != 128 && hd != 256) return RAD_E_SHAPE;
    if (rot < 2 || (rot & 1) || rot > hd) return RAD_E_SHAPE;

    int64_t Mq = 0, Mk = 0;
    const int64_t qg_pitch = qg ? cu_rows_pitch(qg, nq * 2 * hd, &Mq) : 0;
    const int64_t k_pitch  = cu_rows_pitch(k, nkv * hd, &Mk);
    if ((qg && qg_pitch < 0) || k_pitch < 0) return RAD_E_STRIDE;
    const int64_t M = qg ? Mq : Mk;
    if (M < 1 || Mk < M) return RAD_E_SHAPE;

    const int64_t cs_rows = cu_numel(cs) / rot;
    if (cs_rows < 1 || (cu_numel(cs) % rot) != 0) return RAD_E_SHAPE;
    if (wq && wq->dtype != wk->dtype) return RAD_E_DTYPE;
    if (wk->dtype != RAD_F32 && wk->dtype != RAD_BF16) return RAD_E_DTYPE;

    const float eps  = (float)rad_args_getf_or(a, "eps", 1e-6);
    const float wadd = (float)rad_args_getf_or(a, "wadd", 0.0);
    const int cs_f32  = (cs->dtype == RAD_F32) ? 1 : 0;
    const int pos_i64 = (po->dtype == RAD_I64) ? 1 : 0;
    const int w_f32   = (wk->dtype == RAD_F32) ? 1 : 0;
    const int nh      = (int)(nq + nkv);
    const cudaStream_t st = reinterpret_cast<cudaStream_t>(stream);
    const dim3 grid((unsigned)M, (unsigned)nh);

#define CU_QKG_L(H)                                                                                 \
    launch_pdl(cu_qk_norm_rope_gate_kernel<H, KVF>, grid, dim3(256), 0, st,                         \
               qg ? (const uint16_t*)qg->data : nullptr, (const uint16_t*)k->data,                  \
               qo ? (uint16_t*)qo->data : nullptr, (uint16_t*)ko->data,                             \
               go ? (uint16_t*)go->data : nullptr, wq ? wq->data : nullptr, wk->data,               \
               cs->data, po->data, cs_rows, (int)nq, (int)nkv, (int)rot, eps, wadd,                 \
               (int)qg_pitch, (int)k_pitch, cs_f32, pos_i64, w_f32, kvs)
    if (hd == 64)       CU_QKG_L(64);
    else if (hd == 128) CU_QKG_L(128);
    else                CU_QKG_L(256);
#undef CU_QKG_L
    return cudaGetLastError() == cudaSuccess ? RAD_OK : RAD_E_DEVICE;
}

}  // namespace

extern "C" int cu_rad_logit_softcap(const RadArgs* a, RadStream stream) {
    const RadTensor* x = cu_opt(a, 0);
    const RadTensor* y = cu_opt(a, 1);
    if (!x || !y) return RAD_E_INVAL;
    const bool is_bf16 = (x->dtype == RAD_BF16 && y->dtype == RAD_BF16);
    const bool is_f32  = (x->dtype == RAD_F32  && y->dtype == RAD_F32);
    if (!is_bf16 && !is_f32) return RAD_E_DTYPE;
    const float cap = (float)rad_args_getf_or(a, "cap", 30.0);
    if (!(cap > 0.0f)) return RAD_E_INVAL;
    const int64_t n = cu_geti_or(a, "n", cu_dim(y, (int)y->rank - 1));
    if (n <= 0) return RAD_E_SHAPE;
    int64_t Mx = 0, My = 0;
    const int64_t x_ld = cu_rows_pitch(x, n, &Mx);
    const int64_t y_ld = cu_rows_pitch(y, n, &My);
    if (x_ld < 0 || y_ld < 0) return RAD_E_STRIDE;
    if (Mx <= 0 || My < Mx) return RAD_E_SHAPE;
    const unsigned bpr = (unsigned)((n + 255) / 256 < 64 ? (n + 255) / 256 : 64);
    const dim3 grid((unsigned)Mx, bpr > 0 ? bpr : 1u);
    const cudaStream_t st = reinterpret_cast<cudaStream_t>(stream);
    if (is_bf16)
        launch_pdl(cu_logit_softcap_kernel<uint16_t>, grid, dim3(256), 0, st,
                   (const uint16_t*)x->data, (uint16_t*)y->data, (uint32_t)n, cap, 1.0f / cap,
                   (uint32_t)x_ld, (uint32_t)y_ld);
    else
        launch_pdl(cu_logit_softcap_kernel<float>, grid, dim3(256), 0, st,
                   (const float*)x->data, (float*)y->data, (uint32_t)n, cap, 1.0f / cap,
                   (uint32_t)x_ld, (uint32_t)y_ld);
    return cudaGetLastError() == cudaSuccess ? RAD_OK : RAD_E_DEVICE;
}

extern "C" int cu_rad_swiglu_oss(const RadArgs* a, RadStream stream) {
    if (!a || a->n_t < 2) return RAD_E_INVAL;
    const RadTensor* gu = cu_opt(a, 0);
    const RadTensor* y  = cu_opt(a, 1);
    if (!gu || !y) return RAD_E_INVAL;
    if (gu->dtype != RAD_BF16 || y->dtype != RAD_BF16) return RAD_E_DTYPE;
    const int64_t n = cu_geti_or(a, "n", cu_dim(y, (int)y->rank - 1));
    const float alpha = (float)rad_args_getf_or(a, "alpha", 0.0);
    const float limit = (float)rad_args_getf_or(a, "limit", 0.0);
    if (n <= 0 || !isfinite(alpha) || alpha <= 0.0f || !isfinite(limit) || limit <= 0.0f)
        return RAD_E_SHAPE;
    int64_t Mg = 0, My = 0;
    const int64_t gp = cu_rows_pitch(gu, 2 * n, &Mg);
    const int64_t yp = cu_rows_pitch(y, n, &My);
    if (gp < 0 || yp < 0) return RAD_E_STRIDE;
    if (My <= 0 || Mg < My) return RAD_E_SHAPE;
    const unsigned gx = (unsigned)(My < 1024 ? My : 1024);
    const unsigned gy = (unsigned)((n + 255) / 256);
    if (gy > 65535u) return RAD_E_SHAPE;
    const cudaStream_t st = reinterpret_cast<cudaStream_t>(stream);
    launch_pdl(cu_swiglu_oss_kernel, dim3(gx, gy), dim3(256), 0, st,
               (const uint16_t*)gu->data, (uint16_t*)y->data, gp, yp, (int)n, alpha, limit, My);
    return cudaGetLastError() == cudaSuccess ? RAD_OK : RAD_E_DEVICE;
}

extern "C" int cu_rad_qk_norm_rope_gate(const RadArgs* a, RadStream stream) {
    return cu_qkg_body<CU_QKG_KV_NONE>(a, stream, CuQkKvStore{});
}

extern "C" int cu_rad_qk_norm_rope_gate_kv_store(const RadArgs* a, RadStream stream) {
    const RadTensor* k  = cu_opt(a, 1);
    const RadTensor* qg = cu_opt(a, 0);
    const RadTensor* v  = cu_opt(a, 9);
    const RadTensor* sm = cu_opt(a, 10);
    const RadTensor* kv = cu_opt(a, 11);
    if (!k || !v || !sm || !kv) return RAD_E_INVAL;
    const char* kvd = cu_gets(a, "kv_dtype");
    const uint32_t want = kvd ? rad_dtype_parse(kvd) : (uint32_t)RAD_DT_INVALID;
    if (v->dtype != RAD_BF16 || sm->dtype != RAD_I32 || kv->dtype != want ||
        (kv->dtype != RAD_F8E4M3 && kv->dtype != RAD_BF16 && kv->dtype != RAD_I8))
        return RAD_E_DTYPE;
    if (!cu_contig(sm) || !cu_contig(kv)) return RAD_E_STRIDE;
    const bool i8 = kv->dtype == RAD_I8;
    const int64_t hd  = cu_geti_or(a, "head_dim", 0);
    const int64_t nkv = cu_geti_or(a, "n_head_kv", 0);
    const int64_t bs  = cu_geti_or(a, "block_size", 0);
    if (hd <= 0 || nkv <= 0 || bs <= 0) return RAD_E_SHAPE;
    if (kv->rank != 4 || kv->shape[1] != nkv || kv->shape[2] != bs ||
        kv->shape[3] != (i8 ? 2 * hd + 4 : 2 * hd))
        return RAD_E_SHAPE;
    const int64_t M = qg ? qg->shape[0] : k->shape[0];
    int64_t Mv = 0;
    const int64_t v_ld = cu_rows_pitch(v, nkv * hd, &Mv);
    if (v_ld < 0) return RAD_E_STRIDE;
    if (Mv < M || cu_numel(sm) != M) return RAD_E_SHAPE;
    const double ks = rad_args_getf_or(a, "k_scale", 1.0);
    const double vs = rad_args_getf_or(a, "v_scale", 1.0);
    if (!(ks > 0.0) || !(vs > 0.0)) return RAD_E_INVAL;
    CuQkKvStore kvs{};
    kvs.v          = (const uint16_t*)v->data;
    kvs.slot       = (const int32_t*)sm->data;
    kvs.cache      = kv->data;
    kvs.v_pitch    = (int)v_ld;
    kvs.block_size = (int)bs;
    kvs.n_blocks   = (int)kv->shape[0];
    kvs.k_inv      = 1.0f / (float)ks;
    kvs.v_inv      = 1.0f / (float)vs;
    if (i8) return cu_qkg_body<CU_QKG_KV_I8>(a, stream, kvs);
    return kv->dtype == RAD_BF16 ? cu_qkg_body<CU_QKG_KV_BF16>(a, stream, kvs)
                                 : cu_qkg_body<CU_QKG_KV_FP8>(a, stream, kvs);
}

/* Probe used by rad_plugin_open() to verify this binary contains a runnable cubin or JIT-able
 * PTX image for the active NVIDIA GPU (prevents silent accept + mid-inference crash). */
extern "C" int cu_probe_device_image(void) {
    return cu::kernel_ptx_ok((const void*)cu_add_bf16_kernel<false, false>, 0) ? 1 : 0;
}
