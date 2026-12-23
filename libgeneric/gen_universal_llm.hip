// SPDX-License-Identifier: Apache-2.0
/* gen_universal_llm.hip -- Hardware-neutral universal LLM fallback kernels for libgeneric.
 *
 * Compiled for EVERY AMD HIP target (wave32 RDNA1/2/3/4 and wave64 Vega/CDNA1/2/3) and EVERY
 * NVIDIA CUDA target (sm_60..sm_120 + PTX JIT) via libgeneric/CMakeLists.txt.
 *
 * Because libgeneric exports rad_plugin_generic() -> 1, the plugin loader always ranks it AFTER
 * every chip-specific kernel library (libr4d, libr3d, libhalo, libgfx1030, libr2d, libv20,
 * libcdna, libcuda) and BEFORE libref. Therefore:
 *   - Tuned cards keep 100% of their native chip-specific kernels with zero overhead.
 *   - Any supported AMD or NVIDIA GPU without a dedicated chip kernel for an op (e.g. RDNA1,
 *     CDNA2/3, Vega, unlisted/future SMs via PTX JIT, or unusual head_dim/quant combinations)
 *     still serves complete BF16, F16, FP8, INT8, MXFP4, AWQ/GPTQ, MoE, and GDN models on GPU.
 *
 * Numeric contract: IEEE FP32 accumulation with RTNE narrowing matching libref bit-for-bit;
 * 1D grids everywhere so grid.y/grid.z never overflow 65535; wave-uniform 32-lane sub-warp
 * collectives so AMD wave32, AMD wave64, and NVIDIA sm_70+ ITS all execute safely.
 */
#include "gen_common.h"
#include "gen_plugin.h"
#include "rad_gdn_anchor.h"

#include <hip/hip_runtime.h>
#include <math.h>
#include <stdint.h>
#include <cstring>

namespace {

constexpr int kTileBM  = 64;
constexpr int kTileBN  = 64;
constexpr int kTileBK  = 16;
constexpr int kTileThr = 256;
constexpr int kSubThr  = 128; /* 4 x 32-lane sub-warps */

__device__ __forceinline__ float u_e2m1_to_f32(uint32_t nib) {
    static constexpr float kLut[16] = {
         0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
        -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f,
    };
    return kLut[nib & 0xfu];
}

__device__ __forceinline__ float u_ue8m0_to_f32(uint8_t e) {
    if (e == 255u) return __uint_as_float(0x7fc00000u);
    if (e == 0u) return 0x1p-127f;
    return __uint_as_float((uint32_t)e << 23);
}

__device__ __forceinline__ float u_ld_scale_dt(const void* p, int64_t idx, uint32_t dt) {
    if (!p) return 1.0f;
    if (dt == RAD_F32)  return reinterpret_cast<const float*>(p)[idx];
    if (dt == RAD_BF16) return gen_bf2f(reinterpret_cast<const uint16_t*>(p)[idx]);
    if (dt == RAD_F16)  return gen_h_bits_to_f(reinterpret_cast<const uint16_t*>(p)[idx]);
    if (dt == RAD_E8M0 || dt == RAD_U8) return u_ue8m0_to_f32(reinterpret_cast<const uint8_t*>(p)[idx]);
    return 1.0f;
}

__device__ __forceinline__ float u_round_up_pow2(float x) {
    if (!(x > 0.0f)) return 1.0f;
    uint32_t u = __float_as_uint(x);
    if ((u & 0x7fffffu) != 0u) u = (u & 0xff800000u) + 0x00800000u;
    return __uint_as_float(u);
}

/* ================================================================== 1. gemm_nt (bf16 / f16) & logits_gemm */
template <bool IS_F16, bool OUT_F32>
__global__ __launch_bounds__(kTileThr) void gen_gemm_nt_tile64_kernel(
    const uint16_t* __restrict__ A, int64_t lda,
    const uint16_t* __restrict__ W, int64_t ldw,
    void* __restrict__ C, int64_t ldc,
    int M, int N, int K, int tiles_n) {
    __shared__ float As[kTileBK][kTileBM];
    __shared__ float Ws[kTileBK][kTileBN];

    const int tid = (int)threadIdx.x;
    const int tx  = tid & 15;
    const int ty  = tid >> 4;
    const int tile = (int)blockIdx.x;
    const int m0  = (tile / tiles_n) * kTileBM;
    const int n0  = (tile % tiles_n) * kTileBN;

    float acc[4][4];
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
        for (int j = 0; j < 4; ++j) acc[i][j] = 0.0f;

    for (int k0 = 0; k0 < K; k0 += kTileBK) {
#pragma unroll
        for (int q = 0; q < (kTileBM * kTileBK) / kTileThr; ++q) {
            const int e  = tid + kTileThr * q;
            const int r  = e / kTileBK;
            const int kk = e % kTileBK;
            const int gm = m0 + r;
            const int gn = n0 + r;
            const int gk = k0 + kk;
            float av = 0.0f, wv = 0.0f;
            if (gm < M && gk < K) {
                const uint16_t bits = A[(int64_t)gm * lda + gk];
                av = IS_F16 ? gen_h_bits_to_f(bits) : gen_bf2f(bits);
            }
            if (gn < N && gk < K) {
                const uint16_t bits = W[(int64_t)gn * ldw + gk];
                wv = IS_F16 ? gen_h_bits_to_f(bits) : gen_bf2f(bits);
            }
            As[kk][r] = av;
            Ws[kk][r] = wv;
        }
        __syncthreads();
#pragma unroll
        for (int kk = 0; kk < kTileBK; ++kk) {
            float a[4], w[4];
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                a[i] = As[kk][ty + 16 * i];
                w[i] = Ws[kk][tx + 16 * i];
            }
#pragma unroll
            for (int i = 0; i < 4; ++i)
#pragma unroll
                for (int j = 0; j < 4; ++j)
                    acc[i][j] += a[i] * w[j];
        }
        __syncthreads();
    }

#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int gm = m0 + ty + 16 * i;
        if (gm >= M) continue;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int gn = n0 + tx + 16 * j;
            if (gn >= N) continue;
            if constexpr (OUT_F32) {
                reinterpret_cast<float*>(C)[(int64_t)gm * ldc + gn] = acc[i][j];
            } else if constexpr (IS_F16) {
                reinterpret_cast<uint16_t*>(C)[(int64_t)gm * ldc + gn] = gen_f2h_bits(acc[i][j]);
            } else {
                reinterpret_cast<uint16_t*>(C)[(int64_t)gm * ldc + gn] = gen_f2bf(acc[i][j]);
            }
        }
    }
}

/* ================================================================== 2. gemm_nt_q (all quant formats)
 * 4 x 32-lane sub-warps per block (128 threads); each 32-lane sub-warp computes one output
 * element Y[m, n] with exact per-group fold order (sub * a_scale) * b_scale matching libref. */
enum {
    GQ_I8A8   = 0,
    GQ_FP8A8  = 1,
    GQ_MXFP4  = 2,
    GQ_W4A16  = 3,
    GQ_W4A8I8 = 4,
};

template <int MODE>
__global__ __launch_bounds__(kSubThr) void gen_gemm_nt_q_kernel(
    const void* __restrict__ A, uint32_t a_dt, const void* __restrict__ AS, uint32_t as_dt, int a_grp,
    const void* __restrict__ B, const void* __restrict__ BS, uint32_t bs_dt, int bs_rblk,
    uint16_t* __restrict__ Y, int M, int N, int K, int G,
    int64_t a_ld, int64_t b_ld, int64_t y_ld, int64_t as_ld, int64_t bs_ld) {
    const int tid  = (int)threadIdx.x;
    const int sw   = tid >> 5;
    const int lane = tid & 31;
    const int64_t idx = (int64_t)blockIdx.x * 4 + sw;
    const int64_t total = (int64_t)M * (int64_t)N;
    if (idx >= total) return;

    const int m = (int)(idx / N);
    const int n = (int)(idx - (int64_t)m * N);
    const int ngrp = K / G;
    float acc = 0.0f;

    if constexpr (MODE == GQ_I8A8) {
        const int8_t* arow = reinterpret_cast<const int8_t*>(A) + (int64_t)m * a_ld;
        const int8_t* brow = reinterpret_cast<const int8_t*>(B) + (int64_t)n * b_ld;
        for (int g = 0; g < ngrp; ++g) {
            const int k0 = g * G;
            float sub = 0.0f;
            for (int kk = lane; kk < G; kk += 32)
                sub += (float)((int32_t)arow[k0 + kk] * (int32_t)brow[k0 + kk]);
            sub = gen_wave_sum32(sub);
            if (lane == 0) {
                const float sa = AS ? u_ld_scale_dt(AS, (int64_t)m * as_ld + (k0 / a_grp), as_dt) : 1.0f;
                const float sb = u_ld_scale_dt(BS, (int64_t)(n / bs_rblk) * bs_ld + g, bs_dt);
                acc += (sub * sa) * sb;
            }
        }
    } else if constexpr (MODE == GQ_FP8A8) {
        const uint8_t* arow = reinterpret_cast<const uint8_t*>(A) + (int64_t)m * a_ld;
        const uint8_t* brow = reinterpret_cast<const uint8_t*>(B) + (int64_t)n * b_ld;
        for (int g = 0; g < ngrp; ++g) {
            const int k0 = g * G;
            float sub = 0.0f;
            for (int kk = lane; kk < G; kk += 32)
                sub += gen_e4m3_to_f32(arow[k0 + kk]) * gen_e4m3_to_f32(brow[k0 + kk]);
            sub = gen_wave_sum32(sub);
            if (lane == 0) {
                const float sa = AS ? u_ld_scale_dt(AS, (int64_t)m * as_ld + (k0 / a_grp), as_dt) : 1.0f;
                const float sb = u_ld_scale_dt(BS, (int64_t)(n / bs_rblk) * bs_ld + g, bs_dt);
                acc += (sub * sa) * sb;
            }
        }
    } else if constexpr (MODE == GQ_MXFP4) {
        const uint8_t* brow = reinterpret_cast<const uint8_t*>(B) + (int64_t)n * b_ld;
        const uint8_t* bsrow = reinterpret_cast<const uint8_t*>(BS) + (int64_t)n * bs_ld;
        const bool a_fp8 = (a_dt == RAD_F8E4M3);
        for (int g = 0; g < ngrp; ++g) {
            const int k0 = g * 32;
            const int k  = k0 + lane;
            const uint8_t pk = brow[k >> 1];
            const float bv = u_e2m1_to_f32((k & 1) ? (pk >> 4) : (pk & 0xfu));
            const float av = a_fp8
                ? gen_e4m3_to_f32(reinterpret_cast<const uint8_t*>(A)[(int64_t)m * a_ld + k])
                : gen_bf2f(reinterpret_cast<const uint16_t*>(A)[(int64_t)m * a_ld + k]);
            float sub = gen_wave_sum32(av * bv);
            if (lane == 0) {
                const float sa = AS ? u_ld_scale_dt(AS, (int64_t)m * as_ld + (k0 / a_grp), as_dt) : 1.0f;
                const float sb = u_ue8m0_to_f32(bsrow[g]);
                acc += (sub * sa) * sb;
            }
        }
    } else if constexpr (MODE == GQ_W4A16) {
        const uint16_t* arow  = reinterpret_cast<const uint16_t*>(A) + (int64_t)m * a_ld;
        const uint8_t*  brow  = reinterpret_cast<const uint8_t*>(B) + (int64_t)n * b_ld;
        const uint32_t* bsrow = reinterpret_cast<const uint32_t*>(BS) + (int64_t)n * bs_ld;
        const bool a_bf16 = (a_dt == RAD_BF16);
        for (int g = 0; g < ngrp; ++g) {
            const uint32_t sz = bsrow[g];
            const float sb = gen_h_bits_to_f((uint16_t)(sz & 0xffffu));
            const float zf = (float)(sz >> 16);
            const int k0 = g * 128;
            float sub = 0.0f;
            for (int kk = lane; kk < 128; kk += 32) {
                const int k = k0 + kk;
                const uint8_t pk = brow[k >> 1];
                const float wv = (float)((k & 1) ? (pk >> 4) : (pk & 0xfu)) - zf;
                const float av = a_bf16
                    ? gen_h_bits_to_f(gen_f2h_bits(gen_bf2f(arow[k])))
                    : gen_h_bits_to_f(arow[k]);
                sub += av * wv;
            }
            sub = gen_wave_sum32(sub);
            if (lane == 0) acc += sub * sb;
        }
    } else if constexpr (MODE == GQ_W4A8I8) {
        const int8_t*   arow  = reinterpret_cast<const int8_t*>(A) + (int64_t)m * a_ld;
        const uint8_t*  brow  = reinterpret_cast<const uint8_t*>(B) + (int64_t)n * b_ld;
        const uint32_t* bsrow = reinterpret_cast<const uint32_t*>(BS) + (int64_t)n * bs_ld;
        for (int g = 0; g < ngrp; ++g) {
            const uint32_t sz = bsrow[g];
            const float sb = gen_h_bits_to_f((uint16_t)(sz & 0xffffu));
            const int32_t zv = (int32_t)(sz >> 16);
            const int k0 = g * 128;
            float sub = 0.0f;
            for (int kk = lane; kk < 128; kk += 32) {
                const int k = k0 + kk;
                const uint8_t pk = brow[k >> 1];
                const int32_t wq = (int32_t)((k & 1) ? (pk >> 4) : (pk & 0xfu)) - zv;
                sub += (float)((int32_t)arow[k] * wq);
            }
            sub = gen_wave_sum32(sub);
            if (lane == 0) {
                const float sa = AS ? u_ld_scale_dt(AS, (int64_t)m * as_ld + g, as_dt) : 1.0f;
                acc += (sub * sa) * sb;
            }
        }
    }

    if (lane == 0) Y[(int64_t)m * y_ld + n] = gen_f2bf(acc);
}

/* ================================================================== 3. attn_paged (bf16/i8/fp8)
 * 1D grid of (qrows * qh) blocks, 128 threads/block (4 x 32-lane sub-warps).
 * Supports ANY head_dim <= 512, ANY gqa >= 1, ANY block_size >= 1, causal/non-causal, sliding
 * window, optional cu_seqlens, optional k_descale/v_descale. */
enum {
    GKV_BF16 = 0,
    GKV_I8   = 1,
    GKV_FP8  = 2,
};

template <int FORM>
__global__ __launch_bounds__(kSubThr) void gen_attn_paged_kernel(
    const uint16_t* __restrict__ Q, const void* __restrict__ KV,
    const int32_t* __restrict__ BT, const int32_t* __restrict__ SU,
    const float* __restrict__ KDES, const float* __restrict__ VDES,
    const int32_t* __restrict__ CUS, uint16_t* __restrict__ O,
    int qrows, int qh, int kvh, int gqa, int hd, int bs,
    int causal, int window, float scale, int n_seq, int q_len, int64_t jcap,
    int64_t q_rs, int64_t q_hs, int64_t o_rs, int64_t o_hs,
    int64_t bt_rs, int64_t bt_cs, int64_t kv_sb, int64_t kv_sh, int64_t kv_so) {
    __shared__ float sQ[512];
    __shared__ float sO[512];
    __shared__ float sRed[4];

    const int tid  = (int)threadIdx.x;
    const int sw   = tid >> 5;
    const int lane = tid & 31;
    const int bidx = (int)blockIdx.x;
    const int tok  = bidx / qh;
    const int h    = bidx - tok * qh;
    if (tok >= qrows) return;

    int s = 0, ql = q_len, qi = 0;
    if (CUS) {
        for (int ss = 0; ss < n_seq; ++ss) {
            const int beg = CUS[ss], end = CUS[ss + 1];
            if (tok >= beg && tok < end) { s = ss; ql = end - beg; qi = tok - beg; break; }
        }
    } else {
        s  = tok / q_len;
        qi = tok - s * q_len;
    }

    const int kh  = h / gqa;
    const int ctx = SU[s];
    const int pos = ctx - ql + qi;
    int64_t hi = ctx < jcap ? (int64_t)ctx : jcap;
    if (causal) {
        const int64_t lim = (int64_t)pos + 1;
        if (lim < hi) hi = lim;
    }
    int64_t lo = 0;
    if (window > 0) {
        const int64_t wlo = (int64_t)pos - window + 1;
        if (wlo > lo) lo = wlo;
        if (!causal) {
            const int64_t whi = (int64_t)pos + window;
            if (whi < hi) hi = whi;
        }
    }

    const float kds = (FORM != GKV_I8 && KDES) ? KDES[(int64_t)s * kvh + kh] : 1.0f;
    const float vds = (FORM != GKV_I8 && VDES) ? VDES[(int64_t)s * kvh + kh] : 1.0f;

    const uint16_t* qrow = Q + (int64_t)tok * q_rs + (int64_t)h * q_hs;
    for (int d = tid; d < hd; d += kSubThr) {
        sQ[d] = gen_bf2f(qrow[d]) * scale;
        sO[d] = 0.0f;
    }
    __syncthreads();

    float m_run = -INFINITY;
    float l_run = 0.0f;

    for (int64_t j = lo; j < hi; ++j) {
        const int32_t blk = BT[(int64_t)s * bt_rs + (j / bs) * bt_cs];
        if (blk < 0) continue;
        const int64_t slot_off = (int64_t)blk * kv_sb + (int64_t)kh * kv_sh + (j % bs) * kv_so;

        float k_sc = kds, v_sc = vds;
        if constexpr (FORM == GKV_I8) {
            const uint8_t* p = reinterpret_cast<const uint8_t*>(KV) + slot_off;
            const uint16_t kh16 = (uint16_t)p[2 * hd] | ((uint16_t)p[2 * hd + 1] << 8);
            const uint16_t vh16 = (uint16_t)p[2 * hd + 2] | ((uint16_t)p[2 * hd + 3] << 8);
            k_sc = gen_h_bits_to_f(kh16);
            v_sc = gen_h_bits_to_f(vh16);
        }

        float psum = 0.0f;
        for (int d = tid; d < hd; d += kSubThr) {
            float kv_val;
            if constexpr (FORM == GKV_BF16) {
                kv_val = gen_bf2f(reinterpret_cast<const uint16_t*>(KV)[slot_off + d]) * k_sc;
            } else if constexpr (FORM == GKV_I8) {
                kv_val = (float)reinterpret_cast<const int8_t*>(KV)[slot_off + d] * k_sc;
            } else {
                kv_val = gen_e4m3_to_f32(reinterpret_cast<const uint8_t*>(KV)[slot_off + d]) * k_sc;
            }
            psum += sQ[d] * kv_val;
        }
        psum = gen_wave_sum32(psum);
        if (lane == 0) sRed[sw] = psum;
        __syncthreads();
        const float score = (sRed[0] + sRed[1]) + (sRed[2] + sRed[3]);

        const float m_new = fmaxf(m_run, score);
        const float alpha = (m_run == -INFINITY) ? 0.0f : expf(m_run - m_new);
        const float w     = expf(score - m_new);
        l_run = l_run * alpha + w;
        m_run = m_new;

        for (int d = tid; d < hd; d += kSubThr) {
            float vv;
            if constexpr (FORM == GKV_BF16) {
                vv = gen_bf2f(reinterpret_cast<const uint16_t*>(KV)[slot_off + hd + d]) * v_sc;
            } else if constexpr (FORM == GKV_I8) {
                vv = (float)reinterpret_cast<const int8_t*>(KV)[slot_off + hd + d] * v_sc;
            } else {
                vv = gen_e4m3_to_f32(reinterpret_cast<const uint8_t*>(KV)[slot_off + hd + d]) * v_sc;
            }
            sO[d] = sO[d] * alpha + w * vv;
        }
        __syncthreads();
    }

    const float inv_l = (l_run > 0.0f) ? (1.0f / l_run) : 0.0f;
    uint16_t* orow = O + (int64_t)tok * o_rs + (int64_t)h * o_hs;
    for (int d = tid; d < hd; d += kSubThr)
        orow[d] = gen_f2bf(sO[d] * inv_l);
}

/* ================================================================== 4. moe_gemm (bf16) & moe_gemm_q */
__device__ __forceinline__ int find_expert_for_row(const int32_t* __restrict__ off, int ne, int r) {
    int lo = 0, hi = ne;
    while (lo + 1 < hi) {
        const int mid = (lo + hi) >> 1;
        if (off[mid] <= r) lo = mid;
        else               hi = mid;
    }
    return (r >= off[lo] && r < off[lo + 1]) ? lo : -1;
}

__global__ __launch_bounds__(kSubThr) void gen_moe_gemm_bf16_kernel(
    const uint16_t* __restrict__ A, const uint16_t* __restrict__ W,
    const int32_t* __restrict__ sorted_tok, const int32_t* __restrict__ expert_off,
    uint16_t* __restrict__ Y, int T, int AR, int N, int K, int n_expert, int top_k, int sorted_a,
    int64_t a_ld, int64_t w_es, int64_t w_rs, int64_t y_ld) {
    const int tid  = (int)threadIdx.x;
    const int sw   = tid >> 5;
    const int lane = tid & 31;
    const int64_t idx = (int64_t)blockIdx.x * 4 + sw;
    if (idx >= (int64_t)T * N) return;

    const int row = (int)(idx / N);
    const int col = (int)(idx - (int64_t)row * N);
    const int e   = find_expert_for_row(expert_off, n_expert, row);
    int tok = -1;
    if (e >= 0) {
        const int flat = sorted_tok[row];
        if (flat >= 0) {
            const int t = sorted_a ? row : (flat / top_k);
            if (t >= 0 && t < AR) tok = t;
        }
    }
    float acc = 0.0f;
    if (tok >= 0) {
        const uint16_t* arow = A + (int64_t)tok * a_ld;
        const uint16_t* wrow = W + (int64_t)e * w_es + (int64_t)col * w_rs;
        for (int k = lane; k < K; k += 32)
            acc += gen_bf2f(arow[k]) * gen_bf2f(wrow[k]);
        acc = gen_wave_sum32(acc);
    }
    if (lane == 0) Y[(int64_t)row * y_ld + col] = (tok >= 0) ? gen_f2bf(acc) : 0;
}

template <int MODE>
__global__ __launch_bounds__(kSubThr) void gen_moe_gemm_q_kernel(
    const void* __restrict__ A, uint32_t a_dt, const void* __restrict__ AS, uint32_t as_dt, int a_grp,
    const void* __restrict__ W0, const void* __restrict__ WS0, uint32_t ws0_dt,
    const void* __restrict__ W1, const void* __restrict__ WS1, uint32_t ws1_dt,
    const int32_t* __restrict__ sorted_tok, const int32_t* __restrict__ expert_off,
    uint16_t* __restrict__ Y, int T, int AR, int N, int N0, int N1, int K0, int K1,
    int parts, int w_grp, int n_expert, int top_k, int sorted_a,
    int64_t a_ld, int64_t as_ld, int64_t w0_es, int64_t w0_rs, int64_t ws0_es, int64_t ws0_rs,
    int64_t w1_es, int64_t w1_rs, int64_t ws1_es, int64_t ws1_rs, int64_t y_ld) {
    const int tid  = (int)threadIdx.x;
    const int sw   = tid >> 5;
    const int lane = tid & 31;
    const int64_t idx = (int64_t)blockIdx.x * 4 + sw;
    if (idx >= (int64_t)T * N) return;

    const int row = (int)(idx / N);
    const int col = (int)(idx - (int64_t)row * N);
    const int e   = find_expert_for_row(expert_off, n_expert, row);
    int tok = -1, wr_idx = -1, ke = 0;
    const void* W = nullptr;
    const void* WS = nullptr;
    uint32_t wdt = RAD_F32;
    int64_t wes = 0, wrs = 0, wses = 0, wsrs = 0;
    int ix = 0;

    if (e >= 0) {
        const int flat = sorted_tok[row];
        if (flat >= 0) {
            const int t = sorted_a ? row : (flat / top_k);
            if (t >= 0 && t < AR) {
                const int odd = e & 1;
                ix  = e >> 1;
                const int ne = odd ? N1 : N0;
                ke  = odd ? K1 : K0;
                const int fy = N / parts;
                const int fc = ne / parts;
                const int pp = col / fy;
                const int jj = col - pp * fy;
                if (jj < fc) {
                    tok = t;
                    wr_idx = pp * fc + jj;
                    W    = odd ? W1  : W0;
                    WS   = odd ? WS1 : WS0;
                    wdt  = odd ? ws1_dt : ws0_dt;
                    wes  = odd ? w1_es  : w0_es;
                    wrs  = odd ? w1_rs  : w0_rs;
                    wses = odd ? ws1_es : ws0_es;
                    wsrs = odd ? ws1_rs : ws0_rs;
                }
            }
        }
    }

    float acc = 0.0f;
    if (tok >= 0) {
        const int ngrp = ke / w_grp;
        for (int g = 0; g < ngrp; ++g) {
            const int k0 = g * w_grp;
            float sub = 0.0f;
            if constexpr (MODE == GQ_I8A8) {
                const int8_t* arow = reinterpret_cast<const int8_t*>(A) + (int64_t)tok * a_ld + k0;
                const int8_t* wrow = reinterpret_cast<const int8_t*>(W) + (int64_t)ix * wes + (int64_t)wr_idx * wrs + k0;
                for (int kk = lane; kk < w_grp; kk += 32)
                    sub += (float)((int32_t)arow[kk] * (int32_t)wrow[kk]);
            } else if constexpr (MODE == GQ_FP8A8) {
                const uint8_t* arow = reinterpret_cast<const uint8_t*>(A) + (int64_t)tok * a_ld + k0;
                const uint8_t* wrow = reinterpret_cast<const uint8_t*>(W) + (int64_t)ix * wes + (int64_t)wr_idx * wrs + k0;
                for (int kk = lane; kk < w_grp; kk += 32)
                    sub += gen_e4m3_to_f32(arow[kk]) * gen_e4m3_to_f32(wrow[kk]);
            } else if constexpr (MODE == GQ_MXFP4) {
                const uint8_t* wrow = reinterpret_cast<const uint8_t*>(W) + (int64_t)ix * wes + (int64_t)wr_idx * wrs;
                const int k = k0 + lane;
                const uint8_t pk = wrow[k >> 1];
                const float wv = u_e2m1_to_f32((k & 1) ? (pk >> 4) : (pk & 0xfu));
                const float av = (a_dt == RAD_F8E4M3)
                    ? gen_e4m3_to_f32(reinterpret_cast<const uint8_t*>(A)[(int64_t)tok * a_ld + k])
                    : gen_bf2f(reinterpret_cast<const uint16_t*>(A)[(int64_t)tok * a_ld + k]);
                sub = av * wv;
            }
            sub = gen_wave_sum32(sub);
            if (lane == 0) {
                const float sa = AS ? u_ld_scale_dt(AS, (int64_t)tok * as_ld + (k0 / a_grp), as_dt) : 1.0f;
                float sb = 1.0f;
                if constexpr (MODE == GQ_MXFP4) {
                    if (WS) sb = u_ue8m0_to_f32(reinterpret_cast<const uint8_t*>(WS)[(int64_t)ix * wses + (int64_t)wr_idx * wsrs + g]);
                } else {
                    sb = u_ld_scale_dt(WS, (int64_t)ix * wses + (int64_t)wr_idx * wsrs + g, wdt);
                }
                acc += (sub * sa) * sb;
            }
        }
    }
    if (lane == 0) Y[(int64_t)row * y_ld + col] = (tok >= 0) ? gen_f2bf(acc) : 0;
}

/* ================================================================== 5. FP8 activation quantizers */
__global__ __launch_bounds__(kSubThr) void gen_quant_act_fp8_kernel(
    const uint16_t* __restrict__ X, uint8_t* __restrict__ Q, float* __restrict__ S,
    int M, int N, int G, int nkb, int ue8m0, int64_t x_ld, int64_t q_ld, int64_t s_ld) {
    const int tid  = (int)threadIdx.x;
    const int sw   = tid >> 5;
    const int lane = tid & 31;
    const int64_t work = (int64_t)blockIdx.x * 4 + sw;
    if (work >= (int64_t)M * nkb) return;

    const int row = (int)(work / nkb);
    const int g   = (int)(work - (int64_t)row * nkb);
    const int c0  = g * G;
    const uint16_t* xr = X + (int64_t)row * x_ld + c0;
    uint8_t*        qr = Q + (int64_t)row * q_ld + c0;

    float amax = 0.0f;
    for (int i = lane; i < G && c0 + i < N; i += 32)
        amax = fmaxf(amax, fabsf(gen_bf2f(xr[i])));
    amax = gen_wave_max32(amax);
    float sc = amax > 0.0f ? amax * (1.0f / 448.0f) : 1.0f;
    if (ue8m0) sc = u_round_up_pow2(sc);
    const float inv = 1.0f / sc;
    if (lane == 0) S[(int64_t)row * s_ld + g] = sc;
    for (int i = lane; i < G && c0 + i < N; i += 32)
        qr[i] = (uint8_t)gen_f32_to_e4m3(fminf(fmaxf(gen_bf2f(xr[i]) * inv, -448.0f), 448.0f));
}

__global__ __launch_bounds__(256) void gen_rmsnorm_quant_fp8_kernel(
    const uint16_t* __restrict__ X, uint16_t* __restrict__ R,
    const void* __restrict__ W, int w_f32, uint16_t* __restrict__ Y,
    uint8_t* __restrict__ Q, float* __restrict__ S,
    int M, int N, int G, int nkb, float eps, float wadd,
    int64_t x_ld, int64_t r_ld, int64_t y_ld, int64_t q_ld, int64_t s_ld) {
    __shared__ float sRed[8];
    const int row = (int)blockIdx.x;
    if (row >= M) return;
    const int tid  = (int)threadIdx.x;
    const int sw   = tid >> 5;
    const int lane = tid & 31;

    const uint16_t* xr = X + (int64_t)row * x_ld;
    uint16_t*       rr = R ? (R + (int64_t)row * r_ld) : nullptr;
    uint16_t*       yr = Y ? (Y + (int64_t)row * y_ld) : nullptr;
    uint8_t*        qr = Q + (int64_t)row * q_ld;

    float ss = 0.0f;
    for (int i = tid; i < N; i += 256) {
        float v = gen_bf2f(xr[i]);
        if (rr) {
            const uint16_t rb = gen_f2bf(v + gen_bf2f(rr[i]));
            rr[i] = rb;
            v = gen_bf2f(rb);
        }
        ss += v * v;
    }
    ss = gen_wave_sum32(ss);
    if (lane == 0) sRed[sw] = ss;
    __syncthreads();
    float tot = 0.0f;
#pragma unroll
    for (int w = 0; w < 8; ++w) tot += sRed[w];
    const float inv_rms = rsqrtf(tot / (float)N + eps);

    for (int g = sw; g < nkb; g += 8) {
        const int c0 = g * G;
        float amax = 0.0f;
        for (int i = lane; i < G && c0 + i < N; i += 32) {
            const int col = c0 + i;
            const float v = rr ? gen_bf2f(rr[col]) : gen_bf2f(xr[col]);
            const float gw = (w_f32 ? reinterpret_cast<const float*>(W)[col]
                                    : gen_bf2f(reinterpret_cast<const uint16_t*>(W)[col])) + wadd;
            const uint16_t b = gen_f2bf((v * inv_rms) * gw);
            if (yr) yr[col] = b;
            amax = fmaxf(amax, fabsf(gen_bf2f(b)));
        }
        amax = gen_wave_max32(amax);
        const float sc = amax > 0.0f ? amax * (1.0f / 448.0f) : 1.0f;
        const float inv = 1.0f / sc;
        if (lane == 0) S[(int64_t)row * s_ld + g] = sc;
        for (int i = lane; i < G && c0 + i < N; i += 32) {
            const int col = c0 + i;
            const float v = rr ? gen_bf2f(rr[col]) : gen_bf2f(xr[col]);
            const float gw = (w_f32 ? reinterpret_cast<const float*>(W)[col]
                                    : gen_bf2f(reinterpret_cast<const uint16_t*>(W)[col])) + wadd;
            const float bv = gen_bf2f(gen_f2bf((v * inv_rms) * gw));
            qr[col] = (uint8_t)gen_f32_to_e4m3(fminf(fmaxf(bv * inv, -448.0f), 448.0f));
        }
    }
}

__device__ __forceinline__ float u_gated_prod(float gv, float uv, int mode, float gcap, float ucap) {
    if (mode == 2) {
        if (gcap > 0.0f) gv = fminf(fmaxf(gv, -gcap), gcap);
        if (ucap > 0.0f) uv = fminf(fmaxf(uv, -ucap), ucap);
        return (gv / (1.0f + expf(-gv))) * uv;
    }
    const float a = (mode == 1) ? (1.0f / (1.0f + expf(-gv))) : (gv / (1.0f + expf(-gv)));
    return a * uv;
}

__global__ __launch_bounds__(kSubThr) void gen_gated_quant_fp8_kernel(
    const uint16_t* __restrict__ GU, uint16_t* __restrict__ Y,
    uint8_t* __restrict__ Q, float* __restrict__ S,
    int M, int N, int G, int nkb, int mode, int ue8m0, float gcap, float ucap,
    int64_t gu_ld, int64_t y_ld, int64_t q_ld, int64_t s_ld) {
    const int tid  = (int)threadIdx.x;
    const int sw   = tid >> 5;
    const int lane = tid & 31;
    const int64_t work = (int64_t)blockIdx.x * 4 + sw;
    if (work >= (int64_t)M * nkb) return;

    const int row = (int)(work / nkb);
    const int g   = (int)(work - (int64_t)row * nkb);
    const int c0  = g * G;
    const uint16_t* gr = GU + (int64_t)row * gu_ld;
    uint16_t*       yr = Y ? (Y + (int64_t)row * y_ld) : nullptr;
    uint8_t*        qr = Q + (int64_t)row * q_ld;

    float amax = 0.0f;
    for (int i = lane; i < G && c0 + i < N; i += 32) {
        const int col = c0 + i;
        const float p = u_gated_prod(gen_bf2f(gr[col]), gen_bf2f(gr[N + col]), mode, gcap, ucap);
        const uint16_t b = gen_f2bf(p);
        if (yr) yr[col] = b;
        amax = fmaxf(amax, fabsf(gen_bf2f(b)));
    }
    amax = gen_wave_max32(amax);
    float sc = amax > 0.0f ? amax * (1.0f / 448.0f) : 1.0f;
    if (ue8m0) sc = u_round_up_pow2(sc);
    const float inv = 1.0f / sc;
    if (lane == 0) S[(int64_t)row * s_ld + g] = sc;
    for (int i = lane; i < G && c0 + i < N; i += 32) {
        const int col = c0 + i;
        const float p = u_gated_prod(gen_bf2f(gr[col]), gen_bf2f(gr[N + col]), mode, gcap, ucap);
        const float bv = gen_bf2f(gen_f2bf(p));
        qr[col] = (uint8_t)gen_f32_to_e4m3(fminf(fmaxf(bv * inv, -448.0f), 448.0f));
    }
}

/* ================================================================== 6. GDN (kkt_solve, chunk_scan, recurrent) */
constexpr int kGdnK     = 128;
constexpr int kGdnV     = 128;
constexpr int kGdnC     = 64;
constexpr int kRecFstr  = 648;
constexpr int kRecVb    = 512;
constexpr int kRecGb    = 640;
constexpr int kRecRec   = 16;
constexpr int kRecMark  = 10368;

__device__ __forceinline__ float u_ld_f_or_bf(const void* p, int64_t idx, int is_bf16) {
    return is_bf16 ? gen_bf2f(reinterpret_cast<const uint16_t*>(p)[idx])
                   : reinterpret_cast<const float*>(p)[idx];
}

template <int SDT>
__device__ __forceinline__ float u_ld_st(const void* p, int64_t idx) {
    return SDT ? gen_h_bits_to_f(reinterpret_cast<const uint16_t*>(p)[idx])
               : reinterpret_cast<const float*>(p)[idx];
}

template <int SDT>
__device__ __forceinline__ void u_st_st(void* p, int64_t idx, float v) {
    if constexpr (SDT) reinterpret_cast<uint16_t*>(p)[idx] = gen_f2h_bits(v);
    else               reinterpret_cast<float*>(p)[idx] = v;
}

__global__ __launch_bounds__(128) void gen_gdn_kkt_solve_kernel(
    const uint16_t* __restrict__ K, const float* __restrict__ Beta, const float* __restrict__ G,
    uint16_t* __restrict__ A, const int32_t* __restrict__ cu, int N, int Hv, int Hg, int nchunk_ub) {
    __shared__ uint16_t sK[kGdnC][kGdnK];
    __shared__ float sG[kGdnC];
    __shared__ float sB[kGdnC];
    __shared__ float sA[kGdnC][kGdnC + 1];

    const int tid  = (int)threadIdx.x;
    const int bidx = (int)blockIdx.x;
    const int h    = bidx / nchunk_ub;
    const int cidx = bidx - h * nchunk_ub;
    if (h >= Hv) return;
    const int hk = h / (Hv / Hg);

    int seq = -1, bos = 0, L = 0, acc_c = 0;
    for (int n = 0; n < N; ++n) {
        const int s0 = cu[n], s1 = cu[n + 1];
        const int nc = (s1 - s0 + kGdnC - 1) / kGdnC;
        if (cidx < acc_c + nc) {
            seq = n;
            bos = s0 + (cidx - acc_c) * kGdnC;
            L   = (s1 - bos) < kGdnC ? (s1 - bos) : kGdnC;
            break;
        }
        acc_c += nc;
    }
    if (seq < 0 || L <= 0) return;

    if (tid < L) {
        sG[tid] = G[(int64_t)(bos + tid) * Hv + h];
        sB[tid] = Beta[(int64_t)(bos + tid) * Hv + h];
    }
    for (int idx = tid; idx < L * kGdnK; idx += 128) {
        const int r = idx / kGdnK, c = idx - r * kGdnK;
        sK[r][c] = K[((int64_t)(bos + r) * Hg + hk) * kGdnK + c];
    }
    __syncthreads();

    for (int idx = tid; idx < kGdnC * kGdnC; idx += 128) {
        const int i = idx >> 6, j = idx & 63;
        float v = 0.0f;
        if (i < L && j < i) {
            float dot = 0.0f;
            for (int d = 0; d < kGdnK; ++d) dot += gen_bf2f(sK[i][d]) * gen_bf2f(sK[j][d]);
            v = sB[i] * expf(sG[i] - sG[j]) * dot;
        }
        sA[i][j] = (i == j && i < L) ? 1.0f : v;
    }
    __syncthreads();

    /* Exact forward substitution in FP32 to invert (I + M). */
    for (int i = 1; i < L; ++i) {
        if (tid < i) {
            float sum = -sA[i][tid];
            for (int m = tid + 1; m < i; ++m) sum -= sA[i][m] * sA[m][tid];
            sA[i][tid] = sum;
        }
        __syncthreads();
    }

    for (int idx = tid; idx < L * kGdnC; idx += 128) {
        const int i = idx >> 6, j = idx & 63;
        A[((int64_t)(bos + i) * Hv + h) * kGdnC + j] = (j <= i) ? gen_f2bf(sA[i][j]) : 0;
    }
}

template <int SDT>
__global__ __launch_bounds__(128) void gen_gdn_chunk_scan_kernel(
    const uint16_t* __restrict__ Q, const uint16_t* __restrict__ K,
    const uint16_t* __restrict__ V, const uint16_t* __restrict__ A,
    const float* __restrict__ G, const float* __restrict__ Beta,
    const void* __restrict__ H0, const int32_t* __restrict__ cu,
    uint16_t* __restrict__ O, void* __restrict__ Ht,
    const int32_t* __restrict__ sidx, int64_t sidx_str, int N, int Hv, int Hg,
    float scale, int64_t st_slot, int64_t st_head) {
    /* Static SMEM: sK (16 KiB) + sA (8 KiB) + sP (16 KiB) + sG/sB (0.5 KiB) = 40.5 KiB <= 48 KiB. */
    __shared__ uint16_t sK[kGdnC][kGdnK];
    __shared__ uint16_t sA[kGdnC][kGdnC];
    __shared__ float    sP[kGdnC][kGdnC];
    __shared__ float    sG[kGdnC];
    __shared__ float    sB[kGdnC];

    const int tid  = (int)threadIdx.x; /* V row: 0..127 */
    const int bidx = (int)blockIdx.x;
    const int s    = bidx / Hv;
    const int h    = bidx - s * Hv;
    if (s >= N) return;
    const int hk = h / (Hv / Hg);

    const int s0 = cu[s], s1 = cu[s + 1];
    const int slot = sidx ? sidx[(int64_t)s * sidx_str] : s;
    if (slot < 0) return;
    const int64_t soff = (int64_t)slot * st_slot + (int64_t)h * st_head + (int64_t)tid * kGdnK;

    /* State layout is [slot, Hv, V=128, K=128]: thread tid holds row V=tid across K=0..127. */
    float H[kGdnK];
    if (H0) {
        for (int k = 0; k < kGdnK; ++k) H[k] = u_ld_st<SDT>(H0, soff + k);
    } else {
        for (int k = 0; k < kGdnK; ++k) H[k] = 0.0f;
    }

    for (int bos = s0; bos < s1; bos += kGdnC) {
        const int L = (s1 - bos) < kGdnC ? (s1 - bos) : kGdnC;
        if (tid < L) {
            sG[tid] = G[(int64_t)(bos + tid) * Hv + h];
            sB[tid] = Beta[(int64_t)(bos + tid) * Hv + h];
        }
        for (int idx = tid; idx < L * kGdnK; idx += 128) {
            const int j = idx / kGdnK, d = idx - j * kGdnK;
            sK[j][d] = K[((int64_t)(bos + j) * Hg + hk) * kGdnK + d];
        }
        for (int idx = tid; idx < L * kGdnC; idx += 128) {
            const int r = idx >> 6, c = idx & 63;
            sA[r][c] = A[((int64_t)(bos + r) * Hv + h) * kGdnC + c];
        }
        __syncthreads();

        /* 1) W[j, v] = beta[j] * (V[j, v] - exp(g[j]) * dot(K[j], H[v])). */
        float vp[kGdnC];
        for (int j = 0; j < L; ++j) {
            float u = 0.0f;
            for (int k = 0; k < kGdnK; ++k) u += gen_bf2f(sK[j][k]) * H[k];
            const float vj = gen_bf2f(V[((int64_t)(bos + j) * Hv + h) * kGdnV + tid]);
            vp[j] = sB[j] * (vj - expf(sG[j]) * u);
        }

        /* 2) Vp = A @ W in-place backwards (A is lower triangular [L, 64]). */
        for (int i = L - 1; i >= 0; --i) {
            float acc = 0.0f;
            for (int j = 0; j <= i; ++j) acc += gen_bf2f(sA[i][j]) * vp[j];
            vp[i] = acc;
        }

        /* 3) Collaborative P[i][j] = scale * exp(g[i] - g[j]) * dot(Q[i], K[j]) for j <= i. */
        for (int idx = tid; idx < L * L; idx += 128) {
            const int i = idx / L, j = idx - i * L;
            if (j <= i) {
                const uint16_t* qi = Q + ((int64_t)(bos + i) * Hg + hk) * kGdnK;
                float dot = 0.0f;
                for (int d = 0; d < kGdnK; ++d) dot += gen_bf2f(qi[d]) * gen_bf2f(sK[j][d]);
                sP[i][j] = scale * expf(sG[i] - sG[j]) * dot;
            } else {
                sP[i][j] = 0.0f;
            }
        }
        __syncthreads();

        /* 4) O[i, v] = scale * exp(g[i]) * dot(Q[i], H[v]) + sum_{j<=i} P[i][j] * Vp[j, v]. */
        for (int i = 0; i < L; ++i) {
            const uint16_t* qi = Q + ((int64_t)(bos + i) * Hg + hk) * kGdnK;
            float qs = 0.0f;
            for (int k = 0; k < kGdnK; ++k) qs += gen_bf2f(qi[k]) * H[k];
            float outv = scale * expf(sG[i]) * qs;
            for (int j = 0; j <= i; ++j) outv += sP[i][j] * vp[j];
            O[((int64_t)(bos + i) * Hv + h) * kGdnV + tid] = gen_f2bf(outv);
        }

        /* 5) Update state: H[v, k] = exp(g_last) * H[v, k] + sum_j Vp[j, v] * exp(g_last - g[j]) * K[j, k]. */
        const float glast = sG[L - 1];
        const float decay = expf(glast);
        for (int k = 0; k < kGdnK; ++k) H[k] *= decay;
        for (int j = 0; j < L; ++j) {
            const float vp_gs = vp[j] * expf(glast - sG[j]);
            for (int k = 0; k < kGdnK; ++k) H[k] += vp_gs * gen_bf2f(sK[j][k]);
        }
        __syncthreads();
    }

    if (Ht) {
        for (int k = 0; k < kGdnK; ++k) u_st_st<SDT>(Ht, soff + k, H[k]);
    }
}

template <int SDT>
__global__ __launch_bounds__(128) void gen_gdn_recurrent_kernel(
    const uint16_t* __restrict__ Q, int64_t q_hs, int64_t q_ts,
    const uint16_t* __restrict__ K, int64_t k_hs, int64_t k_ts,
    const uint16_t* __restrict__ V, int64_t v_hs, int64_t v_ts,
    const void* __restrict__ A, int64_t a_p, const void* __restrict__ B, int64_t b_p,
    const void* __restrict__ AL, int64_t al_s, const void* __restrict__ DT, int64_t dt_s, int dt_flags,
    void* __restrict__ S, int64_t st_slot, int64_t st_head,
    const int32_t* __restrict__ sidx, int sw, int64_t sidx_p, int anchor,
    const int32_t* __restrict__ num_acc, const int32_t* __restrict__ cu,
    const void* __restrict__ Z, int64_t z_hs, int64_t z_ts,
    const void* __restrict__ NW, int64_t nw_s,
    uint16_t* __restrict__ O, int64_t o_hs, int64_t o_ts,
    uint8_t* __restrict__ OQ, int64_t oq_ld, float* __restrict__ OS, int64_t os_ld,
    int N, int Hg, int Hv, float scale, float l2eps, float neps, float spthr, int dact) {
    __shared__ float sQ[kGdnK];
    __shared__ float sK[kGdnK];
    __shared__ float sO[kGdnV];
    __shared__ float sRed[4];

    const int tid  = (int)threadIdx.x; /* V row: 0..127 */
    const int widx = tid >> 5;
    const int lane = tid & 31;
    const int bidx = (int)blockIdx.x;
    const int s    = bidx / Hv;
    const int h    = bidx - s * Hv;
    if (s >= N) return;
    const int hk = h / (Hv / Hg);

    const int t0   = cu[s];
    const int t1   = cu[s + 1];
    const int qlen = t1 - t0;
    if (qlen <= 0 && !anchor) return;
    if (anchor && qlen > kRecRec) return;

    const int na = num_acc ? num_acc[s] : 1;
    const int rd = na > 0 ? (na - 1) : 0;
    int init_slot = sidx ? sidx[(int64_t)s * sidx_p + (rd < sw ? rd : (sw - 1))] : s;
    int acol[6] = { 0, 0, 0, 0, 0, 0 };
    if (anchor) {
        if (na > kRecRec) return;
        int pad = 0;
        for (int c = 0; c < 6; ++c) {
            acol[c] = sidx ? sidx[(int64_t)s * sidx_p + c] : -1;
            pad |= (acol[c] < 0);
        }
        if (pad) return;
        const int64_t mark_off = (int64_t)acol[4] * st_slot + (int64_t)h * st_head + kRecMark;
        const int mv = (int)(u_ld_st<SDT>(S, mark_off) + 0.5f);
        init_slot = acol[(mv >= 1 && mv <= 3) ? (3 - (mv - 1)) : 2];
    }
    if (init_slot < 0) return;

    /* State layout is [slot, Hv, V=128, K=128]: thread tid owns row V=tid across K=0..127. */
    float H[kGdnK];
    const int64_t init_off = (int64_t)init_slot * st_slot + (int64_t)h * st_head + (int64_t)tid * kGdnK;
    for (int k = 0; k < kGdnK; ++k) H[k] = u_ld_st<SDT>(S, init_off + k);

    /* Anchor replay: replay accepted delta records from acol[4], commit to acol[2], stamp markers. */
    if (anchor) {
        const int64_t fb = (int64_t)acol[4] * st_slot + (int64_t)h * st_head;
        const int agi = tid >> 5;
        for (int r = 0; r < na; ++r) {
            const int64_t f = fb + (int64_t)r * kRecFstr;
            const float dec = expf(u_ld_st<SDT>(S, f + kRecGb + 2 * agi));
            const float bt  = u_ld_st<SDT>(S, f + kRecGb + 2 * agi + 1);
            const float ve  = u_ld_st<SDT>(S, f + kRecVb + tid);
            float sk2 = 0.0f;
            for (int k = 0; k < kGdnK; ++k) {
                H[k] *= dec;
                sk2 += H[k] * u_ld_st<SDT>(S, f + (int64_t)agi * kGdnK + k);
            }
            const float au = bt * (ve - sk2);
            for (int k = 0; k < kGdnK; ++k) H[k] += au * u_ld_st<SDT>(S, f + (int64_t)agi * kGdnK + k);
        }
        __syncthreads();
        const int64_t ap = (int64_t)acol[2] * st_slot + (int64_t)h * st_head + (int64_t)tid * kGdnK;
        for (int k = 0; k < kGdnK; ++k) u_st_st<SDT>(S, ap + k, H[k]);
        __syncthreads();
        if (tid == 0) {
            for (int c = 0; c < 3; ++c)
                u_st_st<SDT>(S, (int64_t)acol[c + 3] * st_slot + (int64_t)h * st_head + kRecMark,
                             (float)(c + 1));
        }
        __syncthreads();
    }

    const bool dup_f = anchor && (acol[3] != acol[4] || acol[5] != acol[4]);
    const float al   = AL ? u_ld_f_or_bf(AL, (int64_t)h * al_s, (dt_flags >> 3) & 1) : 0.0f;
    const float dt   = DT ? u_ld_f_or_bf(DT, (int64_t)h * dt_s, (dt_flags >> 4) & 1) : 0.0f;
    const float dec0 = -expf(al);

    for (int t = t0; t < t1; ++t) {
        const int step = t - t0;
        const float qraw = gen_bf2f(Q[(int64_t)t * q_ts + (int64_t)hk * q_hs + tid]);
        const float kraw = gen_bf2f(K[(int64_t)t * k_ts + (int64_t)hk * k_hs + tid]);
        float q2 = gen_wave_sum32(qraw * qraw);
        float k2 = gen_wave_sum32(kraw * kraw);
        if (lane == 0) sRed[widx] = q2;
        __syncthreads();
        const float qinv = rsqrtf((sRed[0] + sRed[1]) + (sRed[2] + sRed[3]) + l2eps) * scale;
        __syncthreads();
        if (lane == 0) sRed[widx] = k2;
        __syncthreads();
        const float kinv = rsqrtf((sRed[0] + sRed[1]) + (sRed[2] + sRed[3]) + l2eps);
        sQ[tid] = qraw * qinv;
        sK[tid] = kraw * kinv;
        __syncthreads();

        const float av = u_ld_f_or_bf(A, (int64_t)t * a_p + h, (dt_flags >> 0) & 1);
        const float bv = u_ld_f_or_bf(B, (int64_t)t * b_p + h, (dt_flags >> 5) & 1);
        const float x_sp  = av + dt;
        const float sp    = (x_sp > spthr) ? x_sp : log1pf(expf(x_sp));
        const float gv    = dec0 * sp;
        const float decay = expf(gv);
        const float beta  = 1.0f / (1.0f + expf(-bv));
        const float vv    = gen_bf2f(V[(int64_t)t * v_ts + (int64_t)h * v_hs + tid]);

        /* Record anchor factors into acol[3..5]. */
        if (anchor) {
            for (int c = 0; c < 3; ++c) {
                if (c != 1 && !dup_f) continue;
                const int64_t f = (int64_t)acol[c + 3] * st_slot + (int64_t)h * st_head +
                                  (int64_t)step * kRecFstr;
                for (int agi = 0; agi < 4; ++agi)
                    u_st_st<SDT>(S, f + (int64_t)agi * kGdnK + tid, sK[tid]);
                u_st_st<SDT>(S, f + kRecVb + tid, vv);
                if (tid < 4) {
                    u_st_st<SDT>(S, f + kRecGb + 2 * tid, gv);
                    u_st_st<SDT>(S, f + kRecGb + 2 * tid + 1, beta);
                }
            }
        }

        float hk_v = 0.0f;
        for (int k = 0; k < kGdnK; ++k) {
            H[k] *= decay;
            hk_v += H[k] * sK[k];
        }
        const float delta = (vv - hk_v) * beta;
        float ov = 0.0f;
        for (int k = 0; k < kGdnK; ++k) {
            H[k] += sK[k] * delta;
            ov += H[k] * sQ[k];
        }

        /* Gated RMSNorm epilogue over the 128-wide V head. */
        float o2 = gen_wave_sum32(ov * ov);
        if (lane == 0) sRed[widx] = o2;
        __syncthreads();
        const float oinv = rsqrtf(((sRed[0] + sRed[1]) + (sRed[2] + sRed[3])) * (1.0f / 128.0f) + neps);
        float r = ov * oinv;
        if (NW) r *= u_ld_f_or_bf(NW, (int64_t)tid * nw_s, (dt_flags >> 2) & 1);
        if (Z) {
            const float zv = u_ld_f_or_bf(Z, (int64_t)t * z_ts + (int64_t)h * z_hs + tid, (dt_flags >> 1) & 1);
            r *= dact ? (1.0f / (1.0f + expf(-zv))) : (zv / (1.0f + expf(-zv)));
        }
        const uint16_t ob = gen_f2bf(r);
        O[(int64_t)t * o_ts + (int64_t)h * o_hs + tid] = ob;
        sO[tid] = gen_bf2f(ob);
        __syncthreads();

        if (OQ && OS) {
            float amax = gen_wave_max32(fabsf(sO[tid]));
            if (lane == 0) sRed[widx] = amax;
            __syncthreads();
            const float m  = fmaxf(fmaxf(sRed[0], sRed[1]), fmaxf(sRed[2], sRed[3]));
            const float sc = m > 0.0f ? m * (1.0f / 448.0f) : 1.0f;
            if (tid == 0) OS[(int64_t)t * os_ld + h] = sc;
            OQ[(int64_t)t * oq_ld + (int64_t)h * kGdnV + tid] =
                (uint8_t)gen_f32_to_e4m3(fminf(fmaxf(sO[tid] / sc, -448.0f), 448.0f));
        }

        if (!anchor) {
            const int dst_slot = sidx ? sidx[(int64_t)s * sidx_p + (step < sw ? step : (sw - 1))] : s;
            if (dst_slot >= 0) {
                const int64_t dst_off =
                    (int64_t)dst_slot * st_slot + (int64_t)h * st_head + (int64_t)tid * kGdnK;
                for (int k = 0; k < kGdnK; ++k) u_st_st<SDT>(S, dst_off + k, H[k]);
            }
        }
        __syncthreads();
    }
}

/* ================================================================== host helpers */
bool u_plane3(const RadTensor* t, int64_t hd, int64_t* rows, int64_t* heads, int64_t* hs, int64_t* rs) {
    if (!t || t->rank < 2 || hd <= 0) return false;
    if (t->stride[t->rank - 1] != 1) return false;
    if (t->rank == 2) {
        if (t->shape[1] % hd) return false;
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
    *rs   = (t->rank == 3) ? t->stride[0] : (t->stride[t->rank - 3]);
    return *rows > 0 && *heads > 0;
}

bool u_gdn_state_strides(const RadTensor* S, int64_t K, int64_t Hv, int64_t* st_slot, int64_t* st_head) {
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

}  // namespace

/* ================================================================== ABI entry points */

extern "C" int gen_rad_gemm_nt_bf16(const RadArgs* a, RadStream stream) {
    const RadTensor *A = gen_opt(a, 0), *W = gen_opt(a, 1), *Y = gen_opt(a, 2);
    if (!A || !W || !Y) return GEN_NO(RAD_E_INVAL);
    const bool f16 = (A->dtype == RAD_F16 && W->dtype == RAD_F16 && Y->dtype == RAD_F16);
    const bool bf16 = (A->dtype == RAD_BF16 && W->dtype == RAD_BF16 && Y->dtype == RAD_BF16);
    if (!f16 && !bf16) return GEN_NO(RAD_E_DTYPE);

    const int64_t K = gen_geti_or(a, "K", W->rank >= 2 ? W->shape[W->rank - 1] : 0);
    const int64_t N = gen_geti_or(a, "N", W->rank >= 2 ? W->shape[W->rank - 2] : 0);
    if (K <= 0 || N <= 0 || gen_numel(W) < N * K) return GEN_NO(RAD_E_SHAPE);
    long long M = 0, Ma = 0, Mw = 0;
    const long long ldc = gen_rows_pitch(Y, N, &M);
    const long long lda = gen_rows_pitch(A, K, &Ma);
    const long long ldw = gen_rows_pitch(W, K, &Mw);
    if (ldc < 0 || lda < 0 || ldw < 0) return GEN_NO(RAD_E_STRIDE);
    if (M <= 0 || Ma < M || Mw < N) return GEN_NO(RAD_E_SHAPE);

    const int64_t tiles_n = (N + kTileBN - 1) / kTileBN;
    const int64_t tiles   = tiles_n * ((M + kTileBM - 1) / kTileBM);
    if (tiles > 0x7fffffffll) return GEN_NO(RAD_E_SHAPE);
    if (f16)
        return gen_emit(stream, gen_gemm_nt_tile64_kernel<true, false>, dim3((unsigned)tiles),
                        dim3(kTileThr), 0, (const uint16_t*)A->data, (int64_t)lda,
                        (const uint16_t*)W->data, (int64_t)ldw, (void*)Y->data, (int64_t)ldc,
                        (int)M, (int)N, (int)K, (int)tiles_n);
    return gen_emit(stream, gen_gemm_nt_tile64_kernel<false, false>, dim3((unsigned)tiles),
                    dim3(kTileThr), 0, (const uint16_t*)A->data, (int64_t)lda,
                    (const uint16_t*)W->data, (int64_t)ldw, (void*)Y->data, (int64_t)ldc,
                    (int)M, (int)N, (int)K, (int)tiles_n);
}

extern "C" int gen_rad_logits_gemm_bf16(const RadArgs* a, RadStream stream) {
    const RadTensor *A = gen_opt(a, 0), *W = gen_opt(a, 1), *Y = gen_opt(a, 2);
    if (!A || !W || !Y) return GEN_NO(RAD_E_INVAL);
    if (A->dtype != RAD_BF16 || W->dtype != RAD_BF16 || Y->dtype != RAD_F32) return GEN_NO(RAD_E_DTYPE);

    const int64_t K = gen_geti_or(a, "n_embd", W->rank >= 2 ? W->shape[W->rank - 1] : 0);
    const int64_t N = gen_geti_or(a, "n_vocab", W->rank >= 2 ? W->shape[W->rank - 2] : 0);
    if (K <= 0 || N <= 0 || gen_numel(W) < N * K) return GEN_NO(RAD_E_SHAPE);
    long long M = 0, Ma = 0, Mw = 0;
    const long long ldc = gen_rows_pitch(Y, N, &M);
    const long long lda = gen_rows_pitch(A, K, &Ma);
    const long long ldw = gen_rows_pitch(W, K, &Mw);
    if (ldc < 0 || lda < 0 || ldw < 0) return GEN_NO(RAD_E_STRIDE);
    if (M <= 0 || Ma < M || Mw < N) return GEN_NO(RAD_E_SHAPE);

    const int64_t tiles_n = (N + kTileBN - 1) / kTileBN;
    const int64_t tiles   = tiles_n * ((M + kTileBM - 1) / kTileBM);
    if (tiles > 0x7fffffffll) return GEN_NO(RAD_E_SHAPE);
    return gen_emit(stream, gen_gemm_nt_tile64_kernel<false, true>, dim3((unsigned)tiles),
                    dim3(kTileThr), 0, (const uint16_t*)A->data, (int64_t)lda,
                    (const uint16_t*)W->data, (int64_t)ldw, (void*)Y->data, (int64_t)ldc,
                    (int)M, (int)N, (int)K, (int)tiles_n);
}

static int launch_gen_gemm_nt_q(const RadArgs* a, RadStream stream, int mode) {
    if (!a || !a->t || a->n_t < 5) return GEN_NO(RAD_E_INVAL);
    const RadTensor *A = gen_opt(a, 0), *AS = gen_opt(a, 1), *B = gen_opt(a, 2),
                    *BS = gen_opt(a, 3), *Y = gen_opt(a, 4);
    if (!A || !B || !Y) return GEN_NO(RAD_E_INVAL);
    if (gen_opt(a, 5) || gen_opt(a, 6)) return GEN_NO(RAD_E_UNSUPPORTED);
    if (Y->dtype != RAD_BF16) return GEN_NO(RAD_E_DTYPE);
    if (AS && AS->dtype != RAD_F32 && AS->dtype != RAD_E8M0 && AS->dtype != RAD_U8)
        return GEN_NO(RAD_E_DTYPE);
    const uint32_t as_dt = AS ? AS->dtype : RAD_F32;
    const size_t as_eb = (as_dt == RAD_F32) ? 4 : 1;

    int64_t G = gen_geti_or(a, "group", mode == GQ_MXFP4 ? 32 : 128);
    const int64_t K = gen_geti_or(a, "K", B->rank >= 2 ? B->shape[B->rank - 1] : 0);
    const int64_t N = gen_geti_or(a, "N", B->rank >= 2 ? B->shape[B->rank - 2] : 0);
    if (mode == GQ_FP8A8 && BS && (BS->dtype == RAD_E8M0 || BS->dtype == RAD_U8)) {
        const int64_t bs_cols = BS->rank >= 2 ? BS->shape[BS->rank - 1] : 0;
        if (bs_cols > 0 && K > 0 && (K % bs_cols) == 0) G = K / bs_cols;
        else G = 32;
    }
    if (G <= 0 || K <= 0 || N <= 0 || (K % G) != 0) return GEN_NO(RAD_E_SHAPE);

    long long M = 0;
    const long long y_ld = gen_rows_pitch(Y, N, &M);
    if (y_ld < 0 || M <= 0) return GEN_NO(RAD_E_STRIDE);

    const int64_t pb1 = gen_geti_or(a, "pb1", 0), pb2 = gen_geti_or(a, "pb2", 0);
    const int64_t e1 = pb1 > 0 ? (pb1 < N ? pb1 : N) : N;
    const int64_t e2 = pb2 > 0 ? (pb2 < N ? (pb2 > e1 ? pb2 : e1) : N) : N;
    const int64_t bound[4] = { 0, e1, e2, N };
    const int64_t parts = e2 < N ? 3 : (e1 < N ? 2 : 1);

    const int64_t ng = K / G;
    long long Ma = 0, Mas = 0, Mb = 0, Mbs = 0;
    const long long a_ld = gen_rows_pitch(A, parts * K, &Ma);
    if (a_ld < 0 || Ma < M) return GEN_NO(RAD_E_STRIDE);

    int a_grp = (int)G;
    int64_t as_part = ng;
    long long as_ld = ng;
    if (AS) {
        const int64_t as_cols = AS->rank >= 2 ? AS->shape[AS->rank - 1] : (gen_numel(AS) / M);
        if (as_cols <= 0 || (as_cols % parts) != 0) return GEN_NO(RAD_E_SHAPE);
        as_part = as_cols / parts;
        if ((K % as_part) != 0) return GEN_NO(RAD_E_SHAPE);
        a_grp = (int)(K / as_part);
        as_ld = gen_rows_pitch(AS, as_cols, &Mas);
        if (as_ld < 0 || Mas < M) return GEN_NO(RAD_E_STRIDE);
    }

    const bool packed4 = (mode == GQ_MXFP4 || mode == GQ_W4A16 || mode == GQ_W4A8I8);
    const int64_t b_ld = packed4 ? (K / 2) : gen_rows_pitch(B, K, &Mb);
    if (b_ld < 0 || (!packed4 && Mb < N)) return GEN_NO(RAD_E_STRIDE);

    int bs_rblk = 1;
    uint32_t bs_dt = BS ? BS->dtype : RAD_F32;
    long long bs_ld = ng;
    if (BS) {
        const int64_t bs_rows = BS->rank >= 2 ? BS->shape[BS->rank - 2] : (gen_numel(BS) / ng);
        if (bs_rows <= 0) return GEN_NO(RAD_E_SHAPE);
        bs_rblk = (int)((N + bs_rows - 1) / bs_rows);
        if (bs_rblk < 1) bs_rblk = 1;
        bs_ld = gen_rows_pitch(BS, ng, &Mbs);
        if (bs_ld < 0 || Mbs < bs_rows) return GEN_NO(RAD_E_STRIDE);
    }

    const size_t a_eb = (A->dtype == RAD_BF16 || A->dtype == RAD_F16) ? 2 : 1;
    const size_t b_eb = 1;
    const size_t bs_eb = (bs_dt == RAD_F32 || bs_dt == RAD_U32) ? 4 :
                         (bs_dt == RAD_BF16 || bs_dt == RAD_F16) ? 2 : 1;

    for (int p = 0; p < 3; ++p) {
        const int64_t n0 = bound[p], n1 = bound[p + 1];
        if (n1 <= n0) continue;
        const int64_t pn = n1 - n0;
        const void* a_ptr  = reinterpret_cast<const uint8_t*>(A->data) + (size_t)p * K * a_eb;
        const void* as_ptr = AS ? (reinterpret_cast<const uint8_t*>(AS->data) + (size_t)p * as_part * as_eb) : nullptr;
        const void* b_ptr  = reinterpret_cast<const uint8_t*>(B->data) + (size_t)n0 * b_ld * b_eb;
        const void* bs_ptr = BS ? (reinterpret_cast<const uint8_t*>(BS->data) + (size_t)(n0 / bs_rblk) * bs_ld * bs_eb) : nullptr;
        uint16_t*   y_ptr  = reinterpret_cast<uint16_t*>(Y->data) + (size_t)n0;
        const int64_t grid_n = ((int64_t)M * pn + 3) / 4;
        if (grid_n > 0x7fffffffll) return GEN_NO(RAD_E_SHAPE);
        int rc = RAD_OK;
        if (mode == GQ_I8A8)
            rc = GEN_EMIT(stream, gen_gemm_nt_q_kernel<GQ_I8A8>, dim3((unsigned)grid_n), dim3(kSubThr), 0,
                          a_ptr, A->dtype, as_ptr, as_dt, a_grp, b_ptr, bs_ptr, bs_dt, bs_rblk, y_ptr,
                          (int)M, (int)pn, (int)K, (int)G, (int64_t)a_ld, b_ld, (int64_t)y_ld, (int64_t)as_ld, (int64_t)bs_ld);
        else if (mode == GQ_FP8A8)
            rc = GEN_EMIT(stream, gen_gemm_nt_q_kernel<GQ_FP8A8>, dim3((unsigned)grid_n), dim3(kSubThr), 0,
                          a_ptr, A->dtype, as_ptr, as_dt, a_grp, b_ptr, bs_ptr, bs_dt, bs_rblk, y_ptr,
                          (int)M, (int)pn, (int)K, (int)G, (int64_t)a_ld, b_ld, (int64_t)y_ld, (int64_t)as_ld, (int64_t)bs_ld);
        else if (mode == GQ_MXFP4)
            rc = GEN_EMIT(stream, gen_gemm_nt_q_kernel<GQ_MXFP4>, dim3((unsigned)grid_n), dim3(kSubThr), 0,
                          a_ptr, A->dtype, as_ptr, as_dt, a_grp, b_ptr, bs_ptr, bs_dt, 1, y_ptr,
                          (int)M, (int)pn, (int)K, 32, (int64_t)a_ld, b_ld, (int64_t)y_ld, (int64_t)as_ld, (int64_t)bs_ld);
        else if (mode == GQ_W4A16)
            rc = GEN_EMIT(stream, gen_gemm_nt_q_kernel<GQ_W4A16>, dim3((unsigned)grid_n), dim3(kSubThr), 0,
                          a_ptr, A->dtype, as_ptr, as_dt, 128, b_ptr, bs_ptr, bs_dt, 1, y_ptr,
                          (int)M, (int)pn, (int)K, 128, (int64_t)a_ld, b_ld, (int64_t)y_ld, (int64_t)as_ld, (int64_t)bs_ld);
        else
            rc = GEN_EMIT(stream, gen_gemm_nt_q_kernel<GQ_W4A8I8>, dim3((unsigned)grid_n), dim3(kSubThr), 0,
                          a_ptr, A->dtype, as_ptr, as_dt, 128, b_ptr, bs_ptr, bs_dt, 1, y_ptr,
                          (int)M, (int)pn, (int)K, 128, (int64_t)a_ld, b_ld, (int64_t)y_ld, (int64_t)as_ld, (int64_t)bs_ld);
        if (rc != RAD_OK) return rc;
    }
    return RAD_OK;
}

extern "C" int gen_rad_gemm_nt_q_i8a8(const RadArgs* a, RadStream s)     { return launch_gen_gemm_nt_q(a, s, GQ_I8A8); }
extern "C" int gen_rad_gemm_nt_q_fp8a8(const RadArgs* a, RadStream s)    { return launch_gen_gemm_nt_q(a, s, GQ_FP8A8); }
extern "C" int gen_rad_gemm_nt_q_mxfp4a8(const RadArgs* a, RadStream s)  { return launch_gen_gemm_nt_q(a, s, GQ_MXFP4); }
extern "C" int gen_rad_gemm_nt_q_w4a16(const RadArgs* a, RadStream s)    { return launch_gen_gemm_nt_q(a, s, GQ_W4A16); }
extern "C" int gen_rad_gemm_nt_q_w4a8i8(const RadArgs* a, RadStream s)   { return launch_gen_gemm_nt_q(a, s, GQ_W4A8I8); }

extern "C" int gen_rad_attn_paged(const RadArgs* a, RadStream stream) {
    if (!a || !a->t || a->n_t < 8) return GEN_NO(RAD_E_INVAL);
    const RadTensor *Q = gen_opt(a, 0), *KV = gen_opt(a, 1), *BT = gen_opt(a, 2),
                    *SU = gen_opt(a, 3), *KDES = gen_opt(a, 4), *VDES = gen_opt(a, 5),
                    *CUS = gen_opt(a, 6), *O = gen_opt(a, 7);
    if (!Q || !KV || !BT || !SU || !O) return GEN_NO(RAD_E_INVAL);
    if (Q->dtype != RAD_BF16 || O->dtype != RAD_BF16 || BT->dtype != RAD_I32 || SU->dtype != RAD_I32)
        return GEN_NO(RAD_E_DTYPE);

    int form = -1;
    if (KV->dtype == RAD_BF16)       form = GKV_BF16;
    else if (KV->dtype == RAD_I8)    form = GKV_I8;
    else if (KV->dtype == RAD_F8E4M3) form = GKV_FP8;
    else return GEN_NO(RAD_E_DTYPE);

    const int64_t hd = gen_geti_or(a, "head_dim", Q->rank >= 3 ? Q->shape[Q->rank - 1] : 0);
    const int64_t gqa = gen_geti_or(a, "gqa", 1);
    const int64_t bs = gen_geti_or(a, "block_size", KV->rank == 4 ? KV->shape[2] : 0);
    const int causal = (int)gen_geti_or(a, "causal", 1);
    const int window = (int)gen_geti_or(a, "window", 0);
    if (hd <= 0 || hd > 512 || gqa <= 0 || bs <= 0 || window < 0) return GEN_NO(RAD_E_SHAPE);
    if (KV->rank != 4 || KV->stride[3] != 1 || KV->shape[2] != bs) return GEN_NO(RAD_E_STRIDE);

    const int64_t kvh = KV->shape[1];
    const int64_t qh  = gqa * kvh;
    if (kvh <= 0) return GEN_NO(RAD_E_SHAPE);
    if (form == GKV_I8 && KV->shape[3] != 2 * hd + 4) return GEN_NO(RAD_E_SHAPE);
    if (form != GKV_I8 && KV->shape[3] < 2 * hd) return GEN_NO(RAD_E_SHAPE);

    int64_t qrows = 0, qh_t = 0, q_hs = 0, q_rs = 0;
    int64_t orows = 0, oh_t = 0, o_hs = 0, o_rs = 0;
    if (!u_plane3(Q, hd, &qrows, &qh_t, &q_hs, &q_rs) || !u_plane3(O, hd, &orows, &oh_t, &o_hs, &o_rs))
        return GEN_NO(RAD_E_SHAPE);
    if (qh_t != qh || oh_t != qh || qrows <= 0 || orows != qrows) return GEN_NO(RAD_E_SHAPE);

    const int64_t n_seq = gen_numel(SU);
    if (n_seq <= 0 || (!CUS && (qrows % n_seq) != 0) || (CUS && gen_numel(CUS) != n_seq + 1))
        return GEN_NO(RAD_E_SHAPE);
    const int64_t q_len = CUS ? 0 : (qrows / n_seq);
    const int64_t max_blocks = BT->rank >= 2 ? BT->shape[BT->rank - 1] : (gen_numel(BT) / n_seq);
    const int64_t bt_rs = BT->rank >= 2 ? BT->stride[BT->rank - 2] : max_blocks;
    const int64_t bt_cs = BT->rank >= 2 ? BT->stride[BT->rank - 1] : 1;
    const int64_t jcap  = max_blocks * bs;
    const float scale   = (float)gen_getf(a, "scale", 1.0 / sqrt((double)hd));
    const int64_t grid_n = qrows * qh;
    if (grid_n > 0x7fffffffll) return GEN_NO(RAD_E_SHAPE);

#define GEN_AP(F) \
    GEN_EMIT(stream, gen_attn_paged_kernel<F>, dim3((unsigned)grid_n), dim3(kSubThr), 0, \
             (const uint16_t*)Q->data, KV->data, (const int32_t*)BT->data, (const int32_t*)SU->data, \
             KDES ? (const float*)KDES->data : nullptr, VDES ? (const float*)VDES->data : nullptr, \
             CUS ? (const int32_t*)CUS->data : nullptr, (uint16_t*)O->data, \
             (int)qrows, (int)qh, (int)kvh, (int)gqa, (int)hd, (int)bs, causal, window, scale, \
             (int)n_seq, (int)q_len, jcap, q_rs, q_hs, o_rs, o_hs, bt_rs, bt_cs, \
             KV->stride[0], KV->stride[1], KV->stride[2])
    if (form == GKV_BF16) return GEN_AP(GKV_BF16);
    if (form == GKV_I8)   return GEN_AP(GKV_I8);
    return GEN_AP(GKV_FP8);
#undef GEN_AP
}

extern "C" int gen_rad_moe_gemm_bf16(const RadArgs* a, RadStream stream) {
    if (!a || !a->t || a->n_t < 5) return GEN_NO(RAD_E_INVAL);
    const RadTensor *A = gen_opt(a, 0), *W = gen_opt(a, 1), *ST = gen_opt(a, 2),
                    *OFF = gen_opt(a, 3), *Y = gen_opt(a, 4);
    if (!A || !W || !ST || !OFF || !Y) return GEN_NO(RAD_E_INVAL);
    if (A->dtype != RAD_BF16 || W->dtype != RAD_BF16 || Y->dtype != RAD_BF16 ||
        ST->dtype != RAD_I32 || OFF->dtype != RAD_I32) return GEN_NO(RAD_E_DTYPE);

    const char* ord = gen_gets(a, "a_order");
    const int sorted_a = (ord && std::strcmp(ord, "sorted") == 0) ? 1 : 0;
    if (ord && !sorted_a && std::strcmp(ord, "token") != 0) return GEN_NO(RAD_E_UNSUPPORTED);

    const int64_t N = gen_geti_or(a, "N", W->rank >= 3 ? W->shape[1] : 0);
    const int64_t K = gen_geti_or(a, "K", W->rank >= 3 ? W->shape[2] : 0);
    const int64_t n_expert = gen_geti_or(a, "n_expert", W->rank >= 3 ? W->shape[0] : 0);
    const int64_t top_k    = gen_geti_or(a, "top_k", 1);
    if (N <= 0 || K <= 0 || n_expert <= 0 || top_k <= 0 || W->rank < 3 || W->stride[2] != 1)
        return GEN_NO(RAD_E_SHAPE);

    long long T = 0, AR = 0;
    const long long y_ld = gen_rows_pitch(Y, N, &T);
    const long long a_ld = gen_rows_pitch(A, K, &AR);
    if (y_ld < 0 || a_ld < 0 || T <= 0 || AR <= 0) return GEN_NO(RAD_E_STRIDE);

    const int64_t grid_n = (T * N + 3) / 4;
    if (grid_n > 0x7fffffffll) return GEN_NO(RAD_E_SHAPE);
    return GEN_EMIT(stream, gen_moe_gemm_bf16_kernel, dim3((unsigned)grid_n), dim3(kSubThr), 0,
                    (const uint16_t*)A->data, (const uint16_t*)W->data,
                    (const int32_t*)ST->data, (const int32_t*)OFF->data, (uint16_t*)Y->data,
                    (int)T, (int)AR, (int)N, (int)K, (int)n_expert, (int)top_k, sorted_a,
                    (int64_t)a_ld, W->stride[0], W->stride[1], (int64_t)y_ld);
}

static int launch_gen_moe_gemm_q(const RadArgs* a, RadStream stream, int mode) {
    if (!a || !a->t || a->n_t < 9) return GEN_NO(RAD_E_INVAL);
    const RadTensor *A = gen_opt(a, 0), *AS = gen_opt(a, 1), *W0 = gen_opt(a, 2),
                    *WS0 = gen_opt(a, 3), *ST = gen_opt(a, 4), *OFF = gen_opt(a, 5),
                    *W1 = gen_opt(a, 6), *WS1 = gen_opt(a, 7), *Y = gen_opt(a, 8);
    if (!A || !W0 || !ST || !OFF || !W1 || !Y) return GEN_NO(RAD_E_INVAL);
    if (Y->dtype != RAD_BF16 || ST->dtype != RAD_I32 || OFF->dtype != RAD_I32) return GEN_NO(RAD_E_DTYPE);

    const char* ord = gen_gets(a, "a_order");
    const int sorted_a = (ord && std::strcmp(ord, "sorted") == 0) ? 1 : 0;
    if (ord && !sorted_a && std::strcmp(ord, "token") != 0) return GEN_NO(RAD_E_UNSUPPORTED);

    const int64_t N0 = gen_geti_or(a, "N", W0->rank >= 3 ? W0->shape[1] : 0);
    const int64_t K0 = gen_geti_or(a, "K", W0->rank >= 3 ? W0->shape[2] : 0);
    const int64_t N1 = gen_geti_or(a, "N_odd", N0);
    const int64_t K1 = gen_geti_or(a, "K_odd", K0);
    const int64_t parts    = gen_geti_or(a, "parts", 1);
    const int64_t n_expert = gen_geti_or(a, "n_expert", 0);
    const int64_t top_k    = gen_geti_or(a, "top_k", 1);
    int64_t w_grp    = gen_geti_or(a, "group", mode == GQ_MXFP4 ? 32 : 128);
    int64_t a_grp    = gen_geti_or(a, "a_group", w_grp);
    if (mode == GQ_FP8A8 && WS0 && (WS0->dtype == RAD_E8M0 || WS0->dtype == RAD_U8)) {
        const int64_t ws_cols = WS0->rank >= 3 ? WS0->shape[2] : 0;
        if (ws_cols > 0 && K0 > 0 && (K0 % ws_cols) == 0) w_grp = K0 / ws_cols;
        else w_grp = 32;
    }
    if (N0 <= 0 || K0 <= 0 || N1 <= 0 || K1 <= 0 || parts <= 0 || n_expert <= 0 || top_k <= 0 ||
        w_grp <= 0 || a_grp <= 0 || (K0 % w_grp) != 0 || (K1 % w_grp) != 0)
        return GEN_NO(RAD_E_SHAPE);

    const int64_t N = N0 > N1 ? N0 : N1;
    const int64_t K = K0 > K1 ? K0 : K1;
    long long T = 0, AR = 0, Mas = 0;
    const long long y_ld  = gen_rows_pitch(Y, N, &T);
    const long long a_ld  = gen_rows_pitch(A, K, &AR);
    if (AS && AR > 0) {
        const int64_t as_cols = AS->rank >= 2 ? AS->shape[AS->rank - 1] : (gen_numel(AS) / AR);
        if (as_cols > 0 && (K % as_cols) == 0) a_grp = K / as_cols;
    }
    const long long as_ld = AS ? gen_rows_pitch(AS, K / a_grp, &Mas) : (K / a_grp);
    if (y_ld < 0 || a_ld < 0 || as_ld < 0 || T <= 0 || AR <= 0) return GEN_NO(RAD_E_STRIDE);

    int64_t w0_es = 0, w0_rs = 0, w1_es = 0, w1_rs = 0;
    if (mode == GQ_MXFP4) {
        w0_rs = K0 / 2; w0_es = N0 * w0_rs;
        w1_rs = K1 / 2; w1_es = N1 * w1_rs;
    } else {
        if (W0->rank < 3 || W0->stride[2] != 1 || W1->rank < 3 || W1->stride[2] != 1)
            return GEN_NO(RAD_E_STRIDE);
        w0_es = W0->stride[0]; w0_rs = W0->stride[1];
        w1_es = W1->stride[0]; w1_rs = W1->stride[1];
    }
    int64_t ws0_es = 0, ws0_rs = 0, ws1_es = 0, ws1_rs = 0;
    if (WS0) { if (WS0->rank < 3 || WS0->stride[2] != 1) return GEN_NO(RAD_E_STRIDE); ws0_es = WS0->stride[0]; ws0_rs = WS0->stride[1]; }
    if (WS1) { if (WS1->rank < 3 || WS1->stride[2] != 1) return GEN_NO(RAD_E_STRIDE); ws1_es = WS1->stride[0]; ws1_rs = WS1->stride[1]; }

    if (AS && AS->dtype != RAD_F32 && AS->dtype != RAD_E8M0 && AS->dtype != RAD_U8)
        return GEN_NO(RAD_E_DTYPE);
    const uint32_t as_dt = AS ? AS->dtype : RAD_F32;
    const int64_t grid_n = (T * N + 3) / 4;
    if (grid_n > 0x7fffffffll) return GEN_NO(RAD_E_SHAPE);
#define GEN_MQ(MD) \
    GEN_EMIT(stream, gen_moe_gemm_q_kernel<MD>, dim3((unsigned)grid_n), dim3(kSubThr), 0, \
             A->data, A->dtype, AS ? AS->data : nullptr, as_dt, (int)a_grp, \
             W0->data, WS0 ? WS0->data : nullptr, WS0 ? WS0->dtype : RAD_F32, \
             W1->data, WS1 ? WS1->data : nullptr, WS1 ? WS1->dtype : RAD_F32, \
             (const int32_t*)ST->data, (const int32_t*)OFF->data, (uint16_t*)Y->data, \
             (int)T, (int)AR, (int)N, (int)N0, (int)N1, (int)K0, (int)K1, \
             (int)parts, (int)w_grp, (int)n_expert, (int)top_k, sorted_a, \
             (int64_t)a_ld, (int64_t)as_ld, w0_es, w0_rs, ws0_es, ws0_rs, w1_es, w1_rs, ws1_es, ws1_rs, (int64_t)y_ld)
    if (mode == GQ_I8A8)  return GEN_MQ(GQ_I8A8);
    if (mode == GQ_FP8A8) return GEN_MQ(GQ_FP8A8);
    return GEN_MQ(GQ_MXFP4);
#undef GEN_MQ
}

extern "C" int gen_rad_moe_gemm_q_i8a8(const RadArgs* a, RadStream s)    { return launch_gen_moe_gemm_q(a, s, GQ_I8A8); }
extern "C" int gen_rad_moe_gemm_q_fp8a8(const RadArgs* a, RadStream s)   { return launch_gen_moe_gemm_q(a, s, GQ_FP8A8); }
extern "C" int gen_rad_moe_gemm_q_mxfp4a8(const RadArgs* a, RadStream s) { return launch_gen_moe_gemm_q(a, s, GQ_MXFP4); }

extern "C" int gen_rad_quant_act_fp8(const RadArgs* a, RadStream stream) {
    const RadTensor *X = gen_opt(a, 0), *Q = gen_opt(a, 1), *S = gen_opt(a, 2);
    if (!X || !Q || !S) return GEN_NO(RAD_E_INVAL);
    if (X->dtype != RAD_BF16 || Q->dtype != RAD_F8E4M3 || S->dtype != RAD_F32) return GEN_NO(RAD_E_DTYPE);
    const int64_t n = gen_geti_or(a, "n", X->shape[X->rank - 1]);
    const int64_t G = gen_geti_or(a, "group", 128);
    const int ue8m0 = (int)gen_geti_or(a, "ue8m0", 0);
    if (n <= 0 || G <= 0) return GEN_NO(RAD_E_SHAPE);
    const int64_t nkb = (n + G - 1) / G;
    long long M = 0, Mq = 0, Ms = 0;
    const long long x_ld = gen_rows_pitch(X, n, &M);
    const long long q_ld = gen_rows_pitch(Q, n, &Mq);
    const long long s_ld = gen_rows_pitch(S, nkb, &Ms);
    if (x_ld < 0 || q_ld < 0 || s_ld < 0 || M <= 0 || Mq < M || Ms < M) return GEN_NO(RAD_E_STRIDE);
    const int64_t grid_n = (M * nkb + 3) / 4;
    if (grid_n > 0x7fffffffll) return GEN_NO(RAD_E_SHAPE);
    return GEN_EMIT(stream, gen_quant_act_fp8_kernel, dim3((unsigned)grid_n), dim3(kSubThr), 0,
                    (const uint16_t*)X->data, (uint8_t*)Q->data, (float*)S->data,
                    (int)M, (int)n, (int)G, (int)nkb, ue8m0, (int64_t)x_ld, (int64_t)q_ld, (int64_t)s_ld);
}

extern "C" int gen_rad_rmsnorm_quant_fp8(const RadArgs* a, RadStream stream) {
    const RadTensor *X = gen_opt(a, 0), *R = gen_opt(a, 1), *W = gen_opt(a, 2),
                    *Q = gen_opt(a, 3), *S = gen_opt(a, 4), *Y = gen_opt(a, 5);
    if (!X || !W || !Q || !S) return GEN_NO(RAD_E_INVAL);
    if (X->dtype != RAD_BF16 || (W->dtype != RAD_F32 && W->dtype != RAD_BF16) ||
        Q->dtype != RAD_F8E4M3 || S->dtype != RAD_F32 ||
        (R && R->dtype != RAD_BF16) || (Y && Y->dtype != RAD_BF16))
        return GEN_NO(RAD_E_DTYPE);
    const int64_t n = gen_geti_or(a, "n", X->shape[X->rank - 1]);
    const int64_t G = gen_geti_or(a, "group", 128);
    if (n <= 0 || G <= 0) return GEN_NO(RAD_E_SHAPE);
    const int64_t nkb = (n + G - 1) / G;
    long long M = 0, Mr = 0, My = 0, Mq = 0, Ms = 0;
    const long long x_ld = gen_rows_pitch(X, n, &M);
    const long long r_ld = R ? gen_rows_pitch(R, n, &Mr) : 0;
    const long long y_ld = Y ? gen_rows_pitch(Y, n, &My) : 0;
    const long long q_ld = gen_rows_pitch(Q, n, &Mq);
    const long long s_ld = gen_rows_pitch(S, nkb, &Ms);
    if (x_ld < 0 || r_ld < 0 || y_ld < 0 || q_ld < 0 || s_ld < 0 || M <= 0 ||
        (R && Mr < M) || (Y && My < M) || Mq < M || Ms < M || M > 0x7fffffffll)
        return GEN_NO(RAD_E_STRIDE);
    const float eps  = (float)gen_getf(a, "eps", 1e-6);
    const float wadd = (float)gen_getf(a, "wadd", 0.0);
    return GEN_EMIT(stream, gen_rmsnorm_quant_fp8_kernel, dim3((unsigned)M), dim3(256), 0,
                    (const uint16_t*)X->data, R ? (uint16_t*)R->data : nullptr,
                    W->data, (int)(W->dtype == RAD_F32), Y ? (uint16_t*)Y->data : nullptr,
                    (uint8_t*)Q->data, (float*)S->data,
                    (int)M, (int)n, (int)G, (int)nkb, eps, wadd,
                    (int64_t)x_ld, (int64_t)r_ld, (int64_t)y_ld, (int64_t)q_ld, (int64_t)s_ld);
}

extern "C" int gen_rad_gated_quant_fp8(const RadArgs* a, RadStream stream) {
    const RadTensor *GU = gen_opt(a, 0), *Q = gen_opt(a, 1), *S = gen_opt(a, 2), *Y = gen_opt(a, 3);
    if (!GU || !Q || !S) return GEN_NO(RAD_E_INVAL);
    if (GU->dtype != RAD_BF16 || Q->dtype != RAD_F8E4M3 || S->dtype != RAD_F32 ||
        (Y && Y->dtype != RAD_BF16))
        return GEN_NO(RAD_E_DTYPE);
    const int64_t n = gen_geti_or(a, "n", Q->shape[Q->rank - 1]);
    const int64_t G = gen_geti_or(a, "group", 128);
    if (n <= 0 || G <= 0) return GEN_NO(RAD_E_SHAPE);
    const int64_t nkb = (n + G - 1) / G;
    const char* acts = gen_gets(a, "act");
    int mode = 0;
    if (acts && *acts) {
        if (!std::strcmp(acts, "silu")) mode = 0;
        else if (!std::strcmp(acts, "sigmoid")) mode = 1;
        else if (!std::strcmp(acts, "situ")) mode = 2;
        else return GEN_NO(RAD_E_UNSUPPORTED);
    }
    const int ue8m0  = (int)gen_geti_or(a, "ue8m0", 0);
    const float gcap = (float)gen_getf(a, "gate_cap", 0.0);
    const float ucap = (float)gen_getf(a, "up_cap", 0.0);
    long long M = 0, My = 0, Mq = 0, Ms = 0;
    const long long gu_ld = gen_rows_pitch(GU, 2 * n, &M);
    const long long y_ld  = Y ? gen_rows_pitch(Y, n, &My) : 0;
    const long long q_ld  = gen_rows_pitch(Q, n, &Mq);
    const long long s_ld  = gen_rows_pitch(S, nkb, &Ms);
    if (gu_ld < 0 || y_ld < 0 || q_ld < 0 || s_ld < 0 || M <= 0 ||
        (Y && My < M) || Mq < M || Ms < M)
        return GEN_NO(RAD_E_STRIDE);
    const int64_t grid_n = (M * nkb + 3) / 4;
    if (grid_n > 0x7fffffffll) return GEN_NO(RAD_E_SHAPE);
    return GEN_EMIT(stream, gen_gated_quant_fp8_kernel, dim3((unsigned)grid_n), dim3(kSubThr), 0,
                    (const uint16_t*)GU->data, Y ? (uint16_t*)Y->data : nullptr,
                    (uint8_t*)Q->data, (float*)S->data,
                    (int)M, (int)n, (int)G, (int)nkb, mode, ue8m0, gcap, ucap,
                    (int64_t)gu_ld, (int64_t)y_ld, (int64_t)q_ld, (int64_t)s_ld);
}

extern "C" int gen_rad_gdn_kkt_solve(const RadArgs* a, RadStream stream) {
    if (!a || !a->t || a->n_t < 5) return GEN_NO(RAD_E_INVAL);
    const RadTensor *k = gen_opt(a, 0), *bt = gen_opt(a, 1), *g = gen_opt(a, 2),
                    *cu = gen_opt(a, 3), *A = gen_opt(a, 4);
    if (!k || !bt || !g || !cu || !A) return GEN_NO(RAD_E_INVAL);
    if (k->dtype != RAD_BF16 || A->dtype != RAD_BF16 || bt->dtype != RAD_F32 || g->dtype != RAD_F32 ||
        cu->dtype != RAD_I32) return GEN_NO(RAD_E_DTYPE);
    if (gen_geti_or(a, "head_k", kGdnK) != kGdnK || gen_geti_or(a, "chunk", kGdnC) != kGdnC)
        return GEN_NO(RAD_E_UNSUPPORTED);
    const int N = (int)(cu->shape[cu->rank - 1] - 1);
    int64_t T = 0, Hg = 0, hs = 0, ts = 0;
    if (N <= 0 || !u_plane3(k, kGdnK, &T, &Hg, &hs, &ts)) return GEN_NO(RAD_E_SHAPE);
    const int64_t Hv = gen_numel(bt) / T;
    if (Hv <= 0 || (Hv % Hg) != 0) return GEN_NO(RAD_E_SHAPE);
    const int nchunk_ub = (int)((T + kGdnC - 1) / kGdnC) + N;
    const int64_t grid_n = (int64_t)Hv * nchunk_ub;
    if (grid_n > 0x7fffffffll) return GEN_NO(RAD_E_SHAPE);
    return GEN_EMIT(stream, gen_gdn_kkt_solve_kernel, dim3((unsigned)grid_n), dim3(128), 0,
                    (const uint16_t*)k->data, (const float*)bt->data, (const float*)g->data,
                    (uint16_t*)A->data, (const int32_t*)cu->data, N, (int)Hv, (int)Hg, nchunk_ub);
}

extern "C" int gen_rad_gdn_chunk_scan(const RadArgs* a, RadStream stream) {
    if (!a || !a->t || a->n_t < 9) return GEN_NO(RAD_E_INVAL);
    const RadTensor *q = gen_opt(a, 0), *k = gen_opt(a, 1), *v = gen_opt(a, 2),
                    *A = gen_opt(a, 3), *g = gen_opt(a, 4), *bt = gen_opt(a, 5),
                    *h0 = gen_opt(a, 6), *cu = gen_opt(a, 7), *o = gen_opt(a, 8),
                    *ht = gen_opt(a, 9), *sidx = gen_opt(a, 10);
    if (!q || !k || !v || !A || !g || !bt || !cu || !o) return GEN_NO(RAD_E_INVAL);
    if (q->dtype != RAD_BF16 || k->dtype != RAD_BF16 || v->dtype != RAD_BF16 ||
        A->dtype != RAD_BF16 || o->dtype != RAD_BF16 || g->dtype != RAD_F32 || bt->dtype != RAD_F32)
        return GEN_NO(RAD_E_DTYPE);
    if (gen_geti_or(a, "head_k", kGdnK) != kGdnK || gen_geti_or(a, "head_v", kGdnV) != kGdnV ||
        gen_geti_or(a, "chunk", kGdnC) != kGdnC)
        return GEN_NO(RAD_E_UNSUPPORTED);
    const int N = (int)(cu->shape[cu->rank - 1] - 1);
    int64_t T = 0, Hg = 0, hs = 0, ts = 0;
    if (N <= 0 || !u_plane3(q, kGdnK, &T, &Hg, &hs, &ts)) return GEN_NO(RAD_E_SHAPE);
    const int64_t Hv = gen_numel(bt) / T;
    if (Hv <= 0 || (Hv % Hg) != 0) return GEN_NO(RAD_E_SHAPE);

    const uint32_t st_dt = h0 ? h0->dtype : (ht ? ht->dtype : RAD_F32);
    if (st_dt != RAD_F32 && st_dt != RAD_F16) return GEN_NO(RAD_E_DTYPE);
    int64_t st_slot = Hv * kGdnV * kGdnK, st_head = kGdnV * kGdnK;
    if (h0 && !u_gdn_state_strides(h0, kGdnK, Hv, &st_slot, &st_head)) return GEN_NO(RAD_E_STRIDE);
    if (ht && !u_gdn_state_strides(ht, kGdnK, Hv, &st_slot, &st_head)) return GEN_NO(RAD_E_STRIDE);
    const int64_t sidx_str = sidx ? sidx->stride[0] : 1;
    const float scale = (float)gen_getf(a, "scale", 1.0);
    const int64_t grid_n = (int64_t)N * Hv;
    if (grid_n > 0x7fffffffll) return GEN_NO(RAD_E_SHAPE);
    if (st_dt == RAD_F16)
        return GEN_EMIT(stream, gen_gdn_chunk_scan_kernel<1>, dim3((unsigned)grid_n), dim3(128), 0,
                        (const uint16_t*)q->data, (const uint16_t*)k->data, (const uint16_t*)v->data,
                        (const uint16_t*)A->data, (const float*)g->data, (const float*)bt->data,
                        h0 ? h0->data : nullptr, (const int32_t*)cu->data, (uint16_t*)o->data,
                        ht ? ht->data : nullptr, sidx ? (const int32_t*)sidx->data : nullptr,
                        sidx_str, N, (int)Hv, (int)Hg, scale, st_slot, st_head);
    return GEN_EMIT(stream, gen_gdn_chunk_scan_kernel<0>, dim3((unsigned)grid_n), dim3(128), 0,
                    (const uint16_t*)q->data, (const uint16_t*)k->data, (const uint16_t*)v->data,
                    (const uint16_t*)A->data, (const float*)g->data, (const float*)bt->data,
                    h0 ? h0->data : nullptr, (const int32_t*)cu->data, (uint16_t*)o->data,
                    ht ? ht->data : nullptr, sidx ? (const int32_t*)sidx->data : nullptr,
                    sidx_str, N, (int)Hv, (int)Hg, scale, st_slot, st_head);
}

extern "C" int gen_rad_gdn_recurrent_update(const RadArgs* a, RadStream stream) {
    if (!a || !a->t || a->n_t < 14) return GEN_NO(RAD_E_INVAL);
    const RadTensor *Q = gen_opt(a, 0), *K = gen_opt(a, 1), *V = gen_opt(a, 2),
                    *AV = gen_opt(a, 3), *BV = gen_opt(a, 4), *AL = gen_opt(a, 5),
                    *DT = gen_opt(a, 6), *S = gen_opt(a, 7), *SI = gen_opt(a, 8),
                    *NA = gen_opt(a, 9), *CU = gen_opt(a, 10), *Z = gen_opt(a, 11),
                    *NW = gen_opt(a, 12), *O = gen_opt(a, 13),
                    *OQ = gen_opt(a, 14), *OS = gen_opt(a, 15);
    if (!Q || !K || !V || !AV || !BV || !AL || !DT || !S || !SI || !CU || !Z || !NW || !O)
        return GEN_NO(RAD_E_INVAL);
    if (Q->dtype != RAD_BF16 || K->dtype != RAD_BF16 || V->dtype != RAD_BF16 || O->dtype != RAD_BF16)
        return GEN_NO(RAD_E_DTYPE);
    const char* sf = gen_gets(a, "state_form");
    const int anchor = (sf && std::strcmp(sf, "anchor") == 0) ? 1 : 0;

    int64_t T = 0, Hg = 0, q_hs = 0, q_ts = 0, Tk = 0, Hk = 0, k_hs = 0, k_ts = 0;
    int64_t Tv = 0, Hv = 0, v_hs = 0, v_ts = 0, To = 0, Ho = 0, o_hs = 0, o_ts = 0;
    if (!u_plane3(Q, kGdnK, &T, &Hg, &q_hs, &q_ts) ||
        !u_plane3(K, kGdnK, &Tk, &Hk, &k_hs, &k_ts) ||
        !u_plane3(V, kGdnV, &Tv, &Hv, &v_hs, &v_ts) ||
        !u_plane3(O, kGdnV, &To, &Ho, &o_hs, &o_ts))
        return GEN_NO(RAD_E_SHAPE);
    if (Tk != T || Tv != T || To != T || Hk != Hg || Ho != Hv || (Hv % Hg) != 0)
        return GEN_NO(RAD_E_SHAPE);

    const int N = (int)(CU->shape[CU->rank - 1] - 1);
    if (N <= 0) return GEN_NO(RAD_E_SHAPE);
    auto fl = [](const RadTensor* t, int bit) {
        const int bf = t && t->dtype == RAD_BF16;
        return (!t || t->dtype == RAD_F32 || bf) ? (bf << bit) : -1;
    };
    const int dt_flags = fl(AV, 0) | fl(Z, 1) | fl(NW, 2) | fl(AL, 3) | fl(DT, 4) | fl(BV, 5);
    if (dt_flags < 0) return GEN_NO(RAD_E_DTYPE);

    int dact = 0;
    if (const char* acts = gen_gets(a, "act")) {
        if (!std::strcmp(acts, "silu")) dact = 0;
        else if (!std::strcmp(acts, "sigmoid")) dact = 1;
        else return GEN_NO(RAD_E_UNSUPPORTED);
    }

    long long Ma = 0, Mb = 0;
    const long long a_p = gen_rows_pitch(AV, Hv, &Ma);
    const long long b_p = gen_rows_pitch(BV, Hv, &Mb);
    if (a_p < 0 || b_p < 0 || Ma < T || Mb < T) return GEN_NO(RAD_E_STRIDE);

    int64_t z_hs = 0, z_ts = 0;
    if (Z->rank == 2) { z_ts = Z->stride[0]; z_hs = kGdnV; }
    else {
        int64_t Tz = 0, Hz = 0;
        if (!u_plane3(Z, kGdnV, &Tz, &Hz, &z_hs, &z_ts) || Tz != T || Hz != Hv) return GEN_NO(RAD_E_SHAPE);
    }

    const uint32_t st_dt = S->dtype;
    if (st_dt != RAD_F32 && st_dt != RAD_F16) return GEN_NO(RAD_E_DTYPE);
    int64_t st_slot = 0, st_head = 0;
    if (!u_gdn_state_strides(S, kGdnK, Hv, &st_slot, &st_head)) return GEN_NO(RAD_E_STRIDE);

    const int sw = (int)(SI->rank >= 2 ? SI->shape[SI->rank - 1] : 1);
    const int64_t sidx_p = SI->rank >= 2 ? SI->stride[SI->rank - 2] : SI->stride[0];
    if (anchor && sw < 6) return GEN_NO(RAD_E_SHAPE);

    long long oq_ld = 0, os_ld = 0, Moq = 0, Mos = 0;
    if (OQ && OS) {
        oq_ld = gen_rows_pitch(OQ, Hv * kGdnV, &Moq);
        os_ld = gen_rows_pitch(OS, Hv, &Mos);
        if (oq_ld < 0 || os_ld < 0 || Moq < T || Mos < T) return GEN_NO(RAD_E_STRIDE);
    }

    const float fscale = (float)gen_getf(a, "scale", 1.0);
    const float l2eps  = (float)gen_getf(a, "l2_eps", 1e-6);
    const float neps   = (float)gen_getf(a, "eps", 1e-6);
    const float spthr  = (float)gen_getf(a, "softplus_thr", 20.0);
    const int64_t grid_n = (int64_t)N * Hv;
    if (grid_n > 0x7fffffffll) return GEN_NO(RAD_E_SHAPE);
#define GEN_REC(SD) \
    GEN_EMIT(stream, gen_gdn_recurrent_kernel<SD>, dim3((unsigned)grid_n), dim3(128), 0, \
             (const uint16_t*)Q->data, q_hs, q_ts, (const uint16_t*)K->data, k_hs, k_ts, \
             (const uint16_t*)V->data, v_hs, v_ts, AV->data, (int64_t)a_p, BV->data, (int64_t)b_p, \
             AL->data, AL->stride[AL->rank - 1], DT->data, DT->stride[DT->rank - 1], dt_flags, \
             S->data, st_slot, st_head, (const int32_t*)SI->data, sw, sidx_p, anchor, \
             NA ? (const int32_t*)NA->data : nullptr, (const int32_t*)CU->data, \
             Z->data, z_hs, z_ts, NW->data, NW->stride[NW->rank - 1], \
             (uint16_t*)O->data, o_hs, o_ts, OQ ? (uint8_t*)OQ->data : nullptr, (int64_t)oq_ld, \
             OS ? (float*)OS->data : nullptr, (int64_t)os_ld, N, (int)Hg, (int)Hv, \
             fscale, l2eps, neps, spthr, dact)
    if (st_dt == RAD_F16) return GEN_REC(1);
    return GEN_REC(0);
#undef GEN_REC
}

#if defined(__CUDACC__)
extern "C" int gen_probe_cuda_device_image(void) {
    int n = 0;
    if (cudaGetDeviceCount(&n) != cudaSuccess || n <= 0) {
        (void)cudaGetLastError();
        return 0;
    }
    cudaFuncAttributes fa{};
    if (cudaFuncGetAttributes(&fa, (const void*)gen_gemm_nt_tile64_kernel<false, false>) != cudaSuccess) {
        (void)cudaGetLastError();
        return 0;
    }
    return 1;
}
#endif
