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
