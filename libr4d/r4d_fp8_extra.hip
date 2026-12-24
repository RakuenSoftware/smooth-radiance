// SPDX-License-Identifier: Apache-2.0
/* r4d_fp8_extra.hip -- RDNA4 (gfx12) Wave32 kernels for missing FP8/MXFP8/NVFP4 GEMM & MoE rows:
 *   - gemm_nt_q  : fp8a8f32, mxfp8a8, nvfp4a8  (Wave32 decode M<=16 + LDS-tiled prefill M>16)
 *   - moe_gemm_q : fp8a8, fp8a8f32, mxfp8a8    (Wave32 per-expert row-reusing GEMM)
 */
#include "r4d.h"
#include "r4d_args.h"
#include "r4d_plugin.h"

#include <cstdint>
#include <cstring>

namespace {

enum R4dExtraFmt : int {
    FMT_FP8A8F32 = 0,
    FMT_MXFP8A8  = 1,
    FMT_NVFP4A8  = 2,
};

__device__ __forceinline__ float r4d_ex_bf2f(uint16_t b) {
    return __uint_as_float((uint32_t)b << 16);
}

__device__ __forceinline__ float r4d_ex_f162f(uint16_t h) {
    _Float16 v;
    __builtin_memcpy(&v, &h, 2);
    return (float)v;
}

__device__ __forceinline__ uint16_t r4d_ex_f2bf(float f) {
    uint32_t u = __float_as_uint(f);
    if ((u & 0x7fffffffu) > 0x7f800000u) return (uint16_t)((u >> 16) | 0x0040u);
    u += 0x7fffu + ((u >> 16) & 1u);
    return (uint16_t)(u >> 16);
}

__device__ __forceinline__ float r4d_ex_e4m3_to_f32(uint8_t c) {
    const uint32_t s = (uint32_t)(c & 0x80u) << 24;
    const uint32_t a = (uint32_t)(c & 0x7fu);
    if (a == 0x7fu) return __uint_as_float(s | 0x7fc00000u);
    const uint32_t ex = a >> 3;
    const uint32_t mn = a & 7u;
    if (ex == 0u) return __uint_as_float(__float_as_uint((float)mn * (1.0f / 512.0f)) | s);
    return __uint_as_float(s | ((ex + 120u) << 23) | (mn << 20));
}

__device__ __forceinline__ float r4d_ex_e8m0_to_f32(uint8_t e) {
    if (e == 0xffu) return __uint_as_float(0x7fc00000u);
    if (e == 0x00u) return __uint_as_float(0x00400000u);
    return __uint_as_float((uint32_t)e << 23);
}

__device__ __forceinline__ float r4d_ex_fp4_to_f32(uint8_t nib) {
    static constexpr float kLut[16] = {
         0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
        -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f,
    };
    return kLut[nib & 0x0fu];
}

__device__ __forceinline__ float r4d_ex_load_scale(const uint8_t* base, int64_t idx, int sdt) {
    if (sdt == 0) return r4d_ex_bf2f(((const uint16_t*)base)[idx]);
    if (sdt == 1) return r4d_ex_f162f(((const uint16_t*)base)[idx]);
    if (sdt == 2) return ((const float*)base)[idx];
    return r4d_ex_e8m0_to_f32(base[idx]);
}

__device__ __forceinline__ float r4d_ex_wave32_sum(float v) {
    v += __shfl_xor(v, 16, 32);
    v += __shfl_xor(v, 8, 32);
    v += __shfl_xor(v, 4, 32);
    v += __shfl_xor(v, 2, 32);
    v += __shfl_xor(v, 1, 32);
    return v;
}

/* ================================================================== gemm_nt_q */

template <int FMT>
__global__ void __launch_bounds__(256)
r4d_ex_gemv_kernel(const uint8_t* __restrict__ A, const uint8_t* __restrict__ AS,
                   int as_is_e8, int a_group, int64_t a_ld, int64_t as_ld,
                   const uint8_t* __restrict__ B, int64_t b_ld,
                   const uint8_t* __restrict__ BS, int64_t bs_ld, int bs_dt,
                   uint16_t* __restrict__ Y, int64_t y_ld,
                   int M, int N, int K) {
    const int warp = (int)threadIdx.x >> 5;
    const int lane = (int)threadIdx.x & 31;
    const int n = (int)blockIdx.x * 8 + warp;
    if (n >= N) return;

    const uint8_t* brow = B + (size_t)n * (size_t)b_ld;
    const int n_units = K >> 5;

    for (int m0 = 0; m0 < M; m0 += 8) {
        const int cnt = (M - m0 < 8) ? (M - m0) : 8;
        float acc[8] = { 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f };

        for (int u = lane; u < n_units; u += 32) {
            const int k0 = u << 5;
            const int ag_idx = (a_group == 32) ? u : (u >> 2);
            float wv[32];

            if constexpr (FMT == FMT_FP8A8F32) {
                const int kb = u >> 2;
                const float sw = r4d_ex_load_scale(BS + (size_t)(n >> 7) * (size_t)bs_ld, kb, bs_dt);
                const uint8_t* bp = brow + k0;
                #pragma unroll
                for (int j = 0; j < 32; ++j) wv[j] = r4d_ex_e4m3_to_f32(bp[j]) * sw;
            } else if constexpr (FMT == FMT_MXFP8A8) {
                const float sw = r4d_ex_e8m0_to_f32(BS[(size_t)n * (size_t)bs_ld + (size_t)u]);
                const uint8_t* bp = brow + k0;
                #pragma unroll
                for (int j = 0; j < 32; ++j) wv[j] = r4d_ex_e4m3_to_f32(bp[j]) * sw;
            } else { /* FMT_NVFP4A8: 2 blocks of 16 per 32-elem unit */
                const float sw0 = r4d_ex_load_scale(BS + (size_t)n * (size_t)bs_ld, 2 * u,     bs_dt);
                const float sw1 = r4d_ex_load_scale(BS + (size_t)n * (size_t)bs_ld, 2 * u + 1, bs_dt);
                const uint8_t* bp = brow + (u << 4);
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const uint8_t pk = bp[j];
                    wv[2 * j]     = r4d_ex_fp4_to_f32(pk & 0x0fu) * sw0;
                    wv[2 * j + 1] = r4d_ex_fp4_to_f32(pk >> 4)    * sw0;
                }
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const uint8_t pk = bp[8 + j];
                    wv[16 + 2 * j]     = r4d_ex_fp4_to_f32(pk & 0x0fu) * sw1;
                    wv[16 + 2 * j + 1] = r4d_ex_fp4_to_f32(pk >> 4)    * sw1;
                }
            }

            for (int r = 0; r < cnt; ++r) {
                const int mr = m0 + r;
                const uint8_t* ap = A + (int64_t)mr * a_ld + k0;
                const float sa = as_is_e8
                    ? r4d_ex_e8m0_to_f32(AS[(int64_t)mr * as_ld + ag_idx])
                    : ((const float*)AS)[(int64_t)mr * as_ld + ag_idx];
                float s = 0.0f;
                #pragma unroll
                for (int j = 0; j < 32; ++j) s += r4d_ex_e4m3_to_f32(ap[j]) * wv[j];
                acc[r] += s * sa;
            }
        }

        for (int r = 0; r < cnt; ++r) {
            const float sum = r4d_ex_wave32_sum(acc[r]);
            if (lane == 0) Y[(int64_t)(m0 + r) * y_ld + n] = r4d_ex_f2bf(sum);
        }
    }
}

template <int FMT>
__global__ void __launch_bounds__(256)
r4d_ex_tiled_kernel(const uint8_t* __restrict__ A, const uint8_t* __restrict__ AS,
                    int as_is_e8, int a_group, int64_t a_ld, int64_t as_ld,
                    const uint8_t* __restrict__ B, int64_t b_ld,
                    const uint8_t* __restrict__ BS, int64_t bs_ld, int bs_dt,
                    uint16_t* __restrict__ Y, int64_t y_ld,
                    int M, int N, int K) {
    const int tid = (int)threadIdx.x;
    const int ty  = tid >> 4;
    const int tx  = tid & 15;
    const int m0  = (int)blockIdx.y * 64;
    const int n0  = (int)blockIdx.x * 64;
    const int n_units = K >> 5;

    __shared__ float smem_a[64][33];
    __shared__ float smem_w[64][33];

    float acc[4][4];
    #pragma unroll
    for (int i = 0; i < 4; ++i)
        #pragma unroll
        for (int j = 0; j < 4; ++j) acc[i][j] = 0.0f;

    for (int u = 0; u < n_units; ++u) {
        const int k0 = u << 5;
        const int ag_idx = (a_group == 32) ? u : (u >> 2);
        if (tid < 64) {
            const int nc = n0 + tid;
            if (nc < N) {
                const uint8_t* brow = B + (size_t)nc * (size_t)b_ld;
                if constexpr (FMT == FMT_FP8A8F32) {
                    const float sw = r4d_ex_load_scale(BS + (size_t)(nc >> 7) * (size_t)bs_ld, u >> 2, bs_dt);
                    const uint8_t* bp = brow + k0;
                    #pragma unroll
                    for (int k = 0; k < 32; ++k) smem_w[tid][k] = r4d_ex_e4m3_to_f32(bp[k]) * sw;
                } else if constexpr (FMT == FMT_MXFP8A8) {
                    const float sw = r4d_ex_e8m0_to_f32(BS[(size_t)nc * (size_t)bs_ld + (size_t)u]);
                    const uint8_t* bp = brow + k0;
                    #pragma unroll
                    for (int k = 0; k < 32; ++k) smem_w[tid][k] = r4d_ex_e4m3_to_f32(bp[k]) * sw;
                } else {
                    const float sw0 = r4d_ex_load_scale(BS + (size_t)nc * (size_t)bs_ld, 2 * u,     bs_dt);
                    const float sw1 = r4d_ex_load_scale(BS + (size_t)nc * (size_t)bs_ld, 2 * u + 1, bs_dt);
                    const uint8_t* bp = brow + (u << 4);
                    #pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        const uint8_t pk = bp[j];
                        smem_w[tid][2 * j]     = r4d_ex_fp4_to_f32(pk & 0x0fu) * sw0;
                        smem_w[tid][2 * j + 1] = r4d_ex_fp4_to_f32(pk >> 4)    * sw0;
                    }
                    #pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        const uint8_t pk = bp[8 + j];
                        smem_w[tid][16 + 2 * j]     = r4d_ex_fp4_to_f32(pk & 0x0fu) * sw1;
                        smem_w[tid][16 + 2 * j + 1] = r4d_ex_fp4_to_f32(pk >> 4)    * sw1;
                    }
                }
            } else {
                #pragma unroll
                for (int k = 0; k < 32; ++k) smem_w[tid][k] = 0.0f;
            }
        }
        for (int idx = tid; idx < 64 * 32; idx += 256) {
            const int mr = idx >> 5;
            const int kk = idx & 31;
            const int gm = m0 + mr;
            if (gm < M) {
                const float sa = as_is_e8
                    ? r4d_ex_e8m0_to_f32(AS[(int64_t)gm * as_ld + ag_idx])
                    : ((const float*)AS)[(int64_t)gm * as_ld + ag_idx];
                smem_a[mr][kk] = r4d_ex_e4m3_to_f32(A[(int64_t)gm * a_ld + k0 + kk]) * sa;
            } else {
                smem_a[mr][kk] = 0.0f;
            }
        }
        __syncthreads();

        for (int k = 0; k < 32; ++k) {
            float av[4], wv[4];
            #pragma unroll
            for (int i = 0; i < 4; ++i) av[i] = smem_a[ty * 4 + i][k];
            #pragma unroll
            for (int j = 0; j < 4; ++j) wv[j] = smem_w[tx * 4 + j][k];
            #pragma unroll
            for (int i = 0; i < 4; ++i)
                #pragma unroll
                for (int j = 0; j < 4; ++j)
                    acc[i][j] += av[i] * wv[j];
        }
        __syncthreads();
    }

    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int gm = m0 + ty * 4 + i;
        if (gm >= M) continue;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int gn = n0 + tx * 4 + j;
            if (gn < N) Y[(int64_t)gm * y_ld + gn] = r4d_ex_f2bf(acc[i][j]);
        }
    }
}

int parse_sdt(const RadTensor* t, int* sdt, int* eb) {
    if (!t) return RAD_E_INVAL;
    if (t->dtype == RAD_BF16) { *sdt = 0; *eb = 2; return RAD_OK; }
    if (t->dtype == RAD_F16)  { *sdt = 1; *eb = 2; return RAD_OK; }
    if (t->dtype == RAD_F32)  { *sdt = 2; *eb = 4; return RAD_OK; }
    if (t->dtype == RAD_E8M0 || t->dtype == RAD_U8) { *sdt = 3; *eb = 1; return RAD_OK; }
    return RAD_E_DTYPE;
}

template <int FMT>
int r4d_ex_gemm_dispatch(const RadArgs* a, RadStream s) {
    if (!a || a->n_t < 5) return RAD_E_INVAL;
    const RadTensor* A  = r4d_opt(a, 0);
    const RadTensor* AS = r4d_opt(a, 1);
    const RadTensor* B  = r4d_opt(a, 2);
    const RadTensor* BS = r4d_opt(a, 3);
    const RadTensor* Y  = r4d_opt(a, 4);
    const RadTensor* ASUM = r4d_opt(a, 5);
    if (!A || !AS || !B || !BS || !Y || !A->data || !AS->data || !B->data || !BS->data || !Y->data)
        return RAD_E_INVAL;
    if (ASUM && ASUM->data) return RAD_E_DTYPE;

    const bool as_is_e8 = (FMT == FMT_MXFP8A8) && (AS->dtype == RAD_E8M0 || AS->dtype == RAD_U8);
    if (A->dtype != RAD_F8E4M3 || (AS->dtype != RAD_F32 && !as_is_e8) || Y->dtype != RAD_BF16)
        return RAD_E_DTYPE;
    if constexpr (FMT == FMT_NVFP4A8) {
        if (B->dtype != RAD_FP4E2M1 && B->dtype != RAD_U8) return RAD_E_DTYPE;
    } else {
        if (B->dtype != RAD_F8E4M3 && B->dtype != RAD_U8) return RAD_E_DTYPE;
    }

    int bs_dt = 0, bs_eb = 1;
    if (parse_sdt(BS, &bs_dt, &bs_eb) != RAD_OK) return RAD_E_DTYPE;
    if constexpr (FMT == FMT_MXFP8A8) {
        if (bs_dt != 3) return RAD_E_DTYPE;
    }

    const int64_t M = A->rank >= 2 ? A->shape[0] : 0;
    const int64_t N = rad_param_geti(a->p, a->n_p, "N", B->rank >= 2 ? B->shape[0] : 0);
    const int64_t K = rad_param_geti(a->p, a->n_p, "K", A->rank >= 2 ? A->shape[1] : 0);
    if (M <= 0) return RAD_OK;
    if (N <= 0 || K <= 0 || (K % 128) != 0) return RAD_E_SHAPE;

    const int a_group = (FMT == FMT_MXFP8A8 && AS->rank >= 2 && AS->shape[AS->rank - 1] == K / 32)
                        ? 32 : 128;
    const int64_t a_ld  = (A->rank >= 2 && A->stride[0] > 0) ? A->stride[0] : K;
    const int64_t as_ld = (AS->rank >= 2 && AS->stride[0] > 0) ? AS->stride[0] : (K / a_group);
    const int64_t y_ld  = (Y->rank >= 2 && Y->stride[0] > 0) ? Y->stride[0] : N;
    int64_t b_ld = (B->rank >= 2 && B->stride[0] > 0) ? B->stride[0] : ((FMT == FMT_NVFP4A8) ? (K / 2) : K);
    if constexpr (FMT == FMT_NVFP4A8) {
        if (B->dtype == RAD_FP4E2M1 && b_ld >= K) b_ld /= 2;
    }
    const int64_t bs_cols = (FMT == FMT_FP8A8F32) ? (K / 128)
                          : (FMT == FMT_MXFP8A8)  ? (K / 32)
                          : (K / 16);
    const int64_t bs_ld_elems = (BS->rank >= 2 && BS->stride[0] > 0) ? BS->stride[0] : bs_cols;
    const int64_t bs_ld_bytes = bs_ld_elems * bs_eb;

    const hipStream_t hs = (hipStream_t)s;
    if (M <= 16) {
        const dim3 grid((unsigned)((N + 7) / 8), 1u, 1u);
        r4d_ex_gemv_kernel<FMT><<<grid, 256, 0, hs>>>(
            (const uint8_t*)A->data, (const uint8_t*)AS->data, as_is_e8 ? 1 : 0, a_group,
            a_ld, as_ld, (const uint8_t*)B->data, b_ld, (const uint8_t*)BS->data, bs_ld_bytes,
            bs_dt, (uint16_t*)Y->data, y_ld, (int)M, (int)N, (int)K);
    } else {
        const dim3 grid((unsigned)((N + 63) / 64), (unsigned)((M + 63) / 64), 1u);
        r4d_ex_tiled_kernel<FMT><<<grid, 256, 0, hs>>>(
            (const uint8_t*)A->data, (const uint8_t*)AS->data, as_is_e8 ? 1 : 0, a_group,
            a_ld, as_ld, (const uint8_t*)B->data, b_ld, (const uint8_t*)BS->data, bs_ld_bytes,
            bs_dt, (uint16_t*)Y->data, y_ld, (int)M, (int)N, (int)K);
    }
    return hipGetLastError() == hipSuccess ? RAD_OK : RAD_E_DEVICE;
}

/* ================================================================== moe_gemm_q (fp8a8 / fp8a8f32 / mxfp8a8) */

struct R4dMoeTab {
    const uint8_t*        base;
    const uint8_t* const* tab;
    int64_t               exp_stride;
    int64_t               row_stride;
    int64_t               N;
    int64_t               K;
};

__device__ __forceinline__ const uint8_t* r4d_moe_ptr(const R4dMoeTab& t, int h) {
    return t.tab ? t.tab[h] : (t.base + (size_t)h * (size_t)t.exp_stride);
}

template <int FMT, bool A_SORTED>
__global__ void __launch_bounds__(256)
r4d_ex_moe_kernel(const uint8_t* __restrict__ A, const uint8_t* __restrict__ AS,
                  int as_is_e8, int a_group, int64_t a_ld, int64_t as_ld, int64_t a_rows,
                  R4dMoeTab w0, R4dMoeTab s0, int sdt0,
                  R4dMoeTab w1, R4dMoeTab s1, int sdt1,
                  const int32_t* __restrict__ sorted_tok,
                  const int32_t* __restrict__ expert_off,
                  int top_k, uint16_t* __restrict__ Y, int64_t y_ld, int64_t N_out) {
    const int e = (int)blockIdx.y;
    const int row_start = expert_off[e];
    const int row_end   = expert_off[e + 1];
    if (row_start >= row_end) return;

    const int warp = (int)threadIdx.x >> 5;
    const int lane = (int)threadIdx.x & 31;
    const int n = (int)blockIdx.x * 8 + warp;

    const bool odd = (e & 1) != 0;
    const int  h   = e >> 1;
    const R4dMoeTab wt = odd ? w1 : w0;
    const R4dMoeTab st = odd ? s1 : s0;
    const int      sdt = odd ? sdt1 : sdt0;

    if (n >= N_out) return;
    if (n >= wt.N) {
        if (lane == 0) {
            for (int r = row_start; r < row_end; ++r)
                Y[(int64_t)r * y_ld + n] = 0u;
        }
        return;
    }

    const uint8_t* w_exp = r4d_moe_ptr(wt, h);
    const uint8_t* s_exp = r4d_moe_ptr(st, h);
    const uint8_t* wrow  = w_exp + (size_t)n * (size_t)wt.row_stride;
    const int64_t  K     = wt.K;
    const int      n_units = (int)(K >> 5);

    for (int r0 = row_start; r0 < row_end; r0 += 8) {
        const int cnt = (row_end - r0 < 8) ? (row_end - r0) : 8;
        int64_t arow[8];
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            if (i < cnt) {
                const int s = r0 + i;
                const int32_t flat = sorted_tok[s];
                int64_t ar = -1;
                if (flat >= 0) {
                    ar = A_SORTED ? (int64_t)s : (int64_t)(flat / top_k);
                    if (ar < 0 || ar >= a_rows) ar = -1;
                }
                arow[i] = ar;
            } else {
                arow[i] = -1;
            }
        }

        float acc[8] = { 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f };
        for (int u = lane; u < n_units; u += 32) {
            const int k0 = u << 5;
            const int ag_idx = (a_group == 32) ? u : (u >> 2);
            const float sw = (FMT == FMT_MXFP8A8)
                ? r4d_ex_e8m0_to_f32((s_exp + (size_t)n * (size_t)st.row_stride)[u])
                : r4d_ex_load_scale(s_exp + (size_t)(n >> 7) * (size_t)st.row_stride, u >> 2, sdt);
            const uint8_t* wp = wrow + k0;
            float wv[32];
            #pragma unroll
            for (int j = 0; j < 32; ++j) wv[j] = r4d_ex_e4m3_to_f32(wp[j]) * sw;
            for (int i = 0; i < cnt; ++i) {
                if (arow[i] < 0) continue;
                const uint8_t* ap = A + arow[i] * a_ld + k0;
                const float sa = as_is_e8
                    ? r4d_ex_e8m0_to_f32(AS[arow[i] * as_ld + ag_idx])
                    : ((const float*)AS)[arow[i] * as_ld + ag_idx];
                float s = 0.0f;
                #pragma unroll
                for (int j = 0; j < 32; ++j) s += r4d_ex_e4m3_to_f32(ap[j]) * wv[j];
                acc[i] += s * sa;
            }
        }

        for (int i = 0; i < cnt; ++i) {
            const float sum = r4d_ex_wave32_sum(acc[i]);
            if (lane == 0) {
                Y[(int64_t)(r0 + i) * y_ld + n] = (arow[i] >= 0) ? r4d_ex_f2bf(sum) : 0u;
            }
        }
    }
}

int build_r4d_moe_tab(const RadTensor* t, int eb, int64_t n_exp, int64_t rows, int64_t cols,
                      R4dMoeTab* out) {
    if (!t || !t->data) return RAD_E_INVAL;
    const int64_t row_bytes = cols * eb;
    out->N = rows;
    out->K = cols;
    if (t->rank == 3 && t->stride[0] == 0) {
        out->base = nullptr;
        out->tab = (const uint8_t* const*)t->data;
        out->exp_stride = 0;
        out->row_stride = row_bytes;
        return RAD_OK;
    }
    if (t->rank == 3) {
        if (t->shape[0] < n_exp || t->shape[1] < rows) return RAD_E_SHAPE;
        const int64_t rs = t->stride[1] * eb;
        const int64_t es = t->stride[0] * eb;
        out->base = (const uint8_t*)t->data;
        out->tab = nullptr;
        out->row_stride = (rs >= row_bytes) ? rs : row_bytes;
        out->exp_stride = (es >= rows * out->row_stride) ? es : (rows * out->row_stride);
        return RAD_OK;
    }
    return RAD_E_SHAPE;
}

template <int FMT>
int r4d_ex_moe_dispatch(const RadArgs* a, RadStream s) {
    if (!a || a->n_t < 9) return RAD_E_INVAL;
    const RadTensor* A   = r4d_opt(a, 0);
    const RadTensor* AS  = r4d_opt(a, 1);
    const RadTensor* W0  = r4d_opt(a, 2);
    const RadTensor* WS0 = r4d_opt(a, 3);
    const RadTensor* ST  = r4d_opt(a, 4);
    const RadTensor* OF  = r4d_opt(a, 5);
    const RadTensor* W1  = r4d_opt(a, 6);
    const RadTensor* WS1 = r4d_opt(a, 7);
    const RadTensor* Y   = r4d_opt(a, 8);
    if (!A || !AS || !W0 || !WS0 || !ST || !OF || !Y) return RAD_E_INVAL;
    if (!A->data || !AS->data || !W0->data || !WS0->data || !ST->data || !OF->data || !Y->data)
        return RAD_E_INVAL;
    if (A->dtype != RAD_F8E4M3 || (W0->dtype != RAD_F8E4M3 && W0->dtype != RAD_U8) ||
        ST->dtype != RAD_I32 || OF->dtype != RAD_I32 || Y->dtype != RAD_BF16)
        return RAD_E_DTYPE;

    const bool as_is_e8 = (FMT == FMT_MXFP8A8) && (AS->dtype == RAD_E8M0 || AS->dtype == RAD_U8);
    if (AS->dtype != RAD_F32 && !as_is_e8) return RAD_E_DTYPE;

    const char* ord = rad_param_gets(a->p, a->n_p, "a_order", nullptr);
    const bool a_sorted = ord && std::strcmp(ord, "sorted") == 0;
    if (ord && !a_sorted && std::strcmp(ord, "token") != 0) return RAD_E_UNSUPPORTED;

    const int64_t N_even = rad_param_geti(a->p, a->n_p, "N", W0->rank >= 3 ? W0->shape[1] : 0);
    const int64_t K_even = rad_param_geti(a->p, a->n_p, "K", W0->rank >= 3 ? W0->shape[2] : 0);
    const int64_t N_odd  = rad_param_geti(a->p, a->n_p, "N_odd", N_even);
    const int64_t K_odd  = rad_param_geti(a->p, a->n_p, "K_odd", K_even);
    const int64_t ne     = rad_param_geti(a->p, a->n_p, "n_expert", 0);
    const int64_t top_k  = rad_param_geti(a->p, a->n_p, "top_k", 0);
    if (N_even < 1 || N_odd < 1 || K_even < 128 || K_odd < 128 ||
        (K_even % 128) != 0 || (K_odd % 128) != 0 || ne < 1 || ne > 65536 || top_k < 1)
        return RAD_E_SHAPE;

    const int64_t N_out = (N_even > N_odd) ? N_even : N_odd;
    const int64_t K_max = (K_even > K_odd) ? K_even : K_odd;
    const int a_group = (FMT == FMT_MXFP8A8 && AS->rank >= 2 && AS->shape[AS->rank - 1] == K_max / 32)
                        ? 32 : 128;

    const int64_t T = Y->rank >= 2 ? Y->shape[0] : 0;
    const int64_t a_rows = A->rank >= 2 ? A->shape[0] : 0;
    const int64_t y_ld  = (Y->rank >= 2 && Y->stride[0] > 0) ? Y->stride[0] : N_out;
    const int64_t a_ld  = (A->rank >= 2 && A->stride[0] > 0) ? A->stride[0] : K_max;
    const int64_t as_ld = (AS->rank >= 2 && AS->stride[0] > 0) ? AS->stride[0] : (K_max / a_group);
    if (T < 1 || a_rows < 1 || y_ld < N_out || a_ld < K_max || as_ld < K_max / a_group)
        return RAD_E_SHAPE;

    const int64_t n_even = (ne + 1) / 2;
    const int64_t n_odd  = ne / 2;
    R4dMoeTab w0{}, s0{}, w1{}, s1{};
    int sdt0 = 0, eb0 = 1, sdt1 = 0, eb1 = 1;
    if (parse_sdt(WS0, &sdt0, &eb0) != RAD_OK) return RAD_E_DTYPE;
    const int64_t s_rows_e = (FMT == FMT_MXFP8A8) ? N_even : ((N_even + 127) / 128);
    const int64_t s_cols_e = (FMT == FMT_MXFP8A8) ? (K_even / 32) : (K_even / 128);
    if (build_r4d_moe_tab(W0, 1, n_even, N_even, K_even, &w0) != RAD_OK) return RAD_E_SHAPE;
    if (build_r4d_moe_tab(WS0, eb0, n_even, s_rows_e, s_cols_e, &s0) != RAD_OK) return RAD_E_SHAPE;

    if (n_odd > 0) {
        if (!W1 || !WS1 || !W1->data || !WS1->data) return RAD_E_INVAL;
        if (parse_sdt(WS1, &sdt1, &eb1) != RAD_OK) return RAD_E_DTYPE;
        const int64_t s_rows_o = (FMT == FMT_MXFP8A8) ? N_odd : ((N_odd + 127) / 128);
        const int64_t s_cols_o = (FMT == FMT_MXFP8A8) ? (K_odd / 32) : (K_odd / 128);
        if (build_r4d_moe_tab(W1, 1, n_odd, N_odd, K_odd, &w1) != RAD_OK) return RAD_E_SHAPE;
        if (build_r4d_moe_tab(WS1, eb1, n_odd, s_rows_o, s_cols_o, &s1) != RAD_OK) return RAD_E_SHAPE;
    } else {
        w1 = w0; s1 = s0; sdt1 = sdt0;
    }

    const dim3 grid((unsigned)((N_out + 7) / 8), (unsigned)ne, 1u);
    const hipStream_t hs = (hipStream_t)s;
    if (a_sorted) {
        r4d_ex_moe_kernel<FMT, true><<<grid, 256, 0, hs>>>(
            (const uint8_t*)A->data, (const uint8_t*)AS->data, as_is_e8 ? 1 : 0, a_group,
            a_ld, as_ld, a_rows, w0, s0, sdt0, w1, s1, sdt1,
            (const int32_t*)ST->data, (const int32_t*)OF->data, (int)top_k,
            (uint16_t*)Y->data, y_ld, N_out);
    } else {
        r4d_ex_moe_kernel<FMT, false><<<grid, 256, 0, hs>>>(
            (const uint8_t*)A->data, (const uint8_t*)AS->data, as_is_e8 ? 1 : 0, a_group,
            a_ld, as_ld, a_rows, w0, s0, sdt0, w1, s1, sdt1,
            (const int32_t*)ST->data, (const int32_t*)OF->data, (int)top_k,
            (uint16_t*)Y->data, y_ld, N_out);
    }
    return hipGetLastError() == hipSuccess ? RAD_OK : RAD_E_DEVICE;
}

}  // namespace

extern "C" int r4d_rad_gemm_nt_q_fp8a8f32(const RadArgs* a, RadStream s) {
    return r4d_ex_gemm_dispatch<FMT_FP8A8F32>(a, s);
}

extern "C" int r4d_rad_gemm_nt_q_mxfp8a8(const RadArgs* a, RadStream s) {
    return r4d_ex_gemm_dispatch<FMT_MXFP8A8>(a, s);
}

extern "C" int r4d_rad_gemm_nt_q_nvfp4a8(const RadArgs* a, RadStream s) {
    return r4d_ex_gemm_dispatch<FMT_NVFP4A8>(a, s);
}

extern "C" int r4d_rad_moe_gemm_fp8a8_extra(const RadArgs* a, RadStream s) {
    return r4d_ex_moe_dispatch<FMT_FP8A8F32>(a, s);
}

extern "C" int r4d_rad_moe_gemm_mxfp8a8_extra(const RadArgs* a, RadStream s) {
    return r4d_ex_moe_dispatch<FMT_MXFP8A8>(a, s);
}
