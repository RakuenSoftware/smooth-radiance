/* Derived from libr4d/r4d_gemm_iqr.hip by the libr2d rename transform (2026-11-17), then ported
 * to gfx1151; see libr2d/README.md. */
// r2d_gemm_iqr.hip -- gemm_nt_q over IQR weights (r2d_iqr.h), decoded from their codes where they
// are read; memory holds a B-bit weight in B bits. Two rows, as libr4d's:
//
//   gemm_iqr_nt_m64   M <= 64 (decode and speculative verify)
//   gemm_iqr_tiled    any M (prefill)
//
// Both run one launcher. At one token (two for 2- and 3-bit codes) a GEMV, libr4d's unchanged: a
// block a 16-row tile, its waves across K, each lane's decoded values one sudot4 against the
// activation -- no matrix instruction, so it ports as it is. Above, the 16-token tile, libr4d's
// iqr_m16_kernel moved to gfx11's fragments (r2d_wmma.h): each 128-K unit is decoded once, written
// row by row into the wave's LDS tile and read back as eight A fragments (a lane's sixteen
// consecutive k of row lane & 15, one 16-byte read); the activation's B fragment is a lane's token's
// sixteen consecutive bytes, read from global memory where the M x K activation sits in L2; and
// accumulator slot t is weight row 2t + (lane >> 4) of token lane & 15. A block serves up to four
// token tiles (64 tokens) against its decoded unit, and grid.y takes further groups of 64 tokens,
// so the prefill row is the same kernel over more groups: each group decodes the weight again,
// which at a 2048-token chunk is 32 decodes a unit -- the cost libr4d's int8 prefill tile avoids
// by decoding into a scratch plane once. Not ported (yet): that tile, the 16 < M <= 64 narrow tile
// and the gated fold; libr2d's minimal IQR-V4 port serves the computed trellis under one f32 scale
// a row (r2d_iqr.h's R2D_IQR_FORMS), the trunk form of IQR-V4.
//
// Every product is the one libr4d's tiles compute from the same int8 values (the unit's int32 sums
// biased so one fma folds them, flushed every kRbFlush units, the waves' partials summed through LDS
// in ascending order): the output is the product within f32 rounding.

#include "r2d.h"
#include "r2d_args.h"
#include "r2d_chain.h"
#include "r2d_common.h"
#include "r2d_emit.h"
#include "r2d_fp8_wmma.h"
#include "r2d_fwht.h"
#include "r2d_iqr.h"
#include "r2d_iqr_dec.h"
#include "r2d_plugin.h"   /* r2d_rad_gated_had_quant_i8g, the gated form's second launch */
#include "r2d_q8.h"

#include <hip/hip_runtime.h>
#include <algorithm>
#include <cstdio>

namespace {

using namespace r2d_fp8;
using namespace r2d_iqr;
using namespace r2d_iqr_dev;

typedef int v4i_t __attribute__((ext_vector_type(4)));
typedef int v8i_t __attribute__((ext_vector_type(8)));
typedef float v8f_t __attribute__((ext_vector_type(8)));

constexpr uint32_t kWave = 32, kBlock = 128, kFK = 256;
/* The biased fold under one scale a row (libr4d's r4d_gemm_8a8_prefill.h): a unit's int32 sums
 * start at 0x4B400000, so a slot read as an f32 is 12582912 plus its sum and one fma folds it;
 * 12582912 times the folded factors leaves every kRbFlush units and at the store. */
constexpr int kRbBias = 0x4B400000;
constexpr float kRbBiasF = 12582912.0f;
constexpr uint32_t kRbFlush = 8;

__device__ __forceinline__ float pick(bool c, float x, float y) { return c ? x : y; }
/* Sixteen values a lane, each summed over the wave (libr4d's red16): lane l ends with the wave's
 * sum of value red16_row(l). */
__device__ __forceinline__ float red16(float (&a)[16], uint32_t lane) {
    const bool l1 = lane & 1u, l2 = lane & 2u, l4 = lane & 4u, l8 = lane & 8u;
    float b[8], c[4], d[2];
#pragma unroll
    for (uint32_t q = 0; q < 16; ++q) a[q] = r2d_dpp_xor_add<0x161>(a[q]);
#pragma unroll
    for (uint32_t j = 0; j < 8; ++j) b[j] = r2d_dpp_xor_add<0x162>(pick(l1, a[8 + j], a[j]));
#pragma unroll
    for (uint32_t j = 0; j < 4; ++j) c[j] = r2d_dpp_xor_add<0x164>(pick(l2, b[4 + j], b[j]));
#pragma unroll
    for (uint32_t j = 0; j < 2; ++j) d[j] = r2d_dpp_xor_add<0x168>(pick(l4, c[2 + j], c[j]));
    const float v = pick(l8, d[1], d[0]);
    return v + __shfl_xor(v, 16, 32);
}
__device__ __forceinline__ uint32_t red16_row(uint32_t lane) {
    return (lane & 1u) << 3 | (lane & 2u) << 1 | (lane & 4u) >> 1 | (lane & 8u) >> 3;
}

/* ---- the GEMV: one token, or two at 2 and 3 bits (libr4d's iqr_gemv_kernel, its computed
 * trellis under one f32 scale a row: each value's masked hash dotted with its column's activation
 * byte in every byte lane sums the value's bytes and multiplies in one instruction). */
template <class F, uint32_t MT, uint32_t KW>
__device__ __forceinline__
void iqr_gemv_body(Ctx c0, const int8_t* __restrict__ X, const float* __restrict__ XS,
                   uint16_t* __restrict__ Y, uint32_t N, uint32_t x_ld, uint32_t xs_ld,
                   uint32_t rt) {
    using D = Dec<F, true>;
    static_assert((D::MAD || F::KIND == kTable) && F::LRB == 0 &&
                      (F::SC == kRowF32 || F::SC == kBf16),
                  "computed trellis or IQR-V1 table under a row scale or bf16 per-(row,128) scale");
    constexpr bool ROWF = F::SC == kRowF32;
    __shared__ __attribute__((aligned(16))) int8_t s_tab[D::kTab];
    __shared__ float s_red[KW][16 * MT];
    const uint32_t tid = threadIdx.x, lane = tid & (kWave - 1);
    const uint32_t wave = __builtin_amdgcn_readfirstlane(tid / kWave);
    Ctx c = c0;
    if constexpr (!D::MAD) {
        c.tab = s_tab;
        D::stage(s_tab, c, tid, KW * kWave);
        __syncthreads();
    }

    float acc[16][MT];
#pragma unroll
    for (uint32_t q = 0; q < 16; ++q)
#pragma unroll
        for (uint32_t m = 0; m < MT; ++m) acc[q][m] = 0.0f;
    float fsum[MT];
#pragma unroll
    for (uint32_t m = 0; m < MT; ++m) fsum[m] = 0.0f;
    uint32_t nflush = 0;

    typename D::Raw cur = D::fetch(c, rt, wave, lane, wave < c.nkb), nxt;
    for (uint32_t kb = wave; kb < c.nkb; kb += KW) {
        if (kb + KW < c.nkb) nxt = D::fetch(c, rt, kb + KW, lane, true);
        uint32_t xv[MT];
        float as[MT];
#pragma unroll
        for (uint32_t m = 0; m < MT; ++m) {
            xv[m] = *(const uint32_t*)(X + (size_t)m * x_ld + kb * kBlock + 4u * lane);
            as[m] = XS[(size_t)m * xs_ld + kb];
        }
        if constexpr (!D::MAD) {
            uint32_t w[16];
            D::rows(cur, c, 1.0f, w);
            const uint16_t* sp = (const uint16_t*)c.S + ((size_t)rt * c.nkb + kb) * 16u;
#pragma unroll
            for (uint32_t m = 0; m < MT; ++m) {
                const float asm_ = as[m];
#pragma unroll
                for (uint32_t q = 0; q < 16; ++q) {
                    const int d = __builtin_amdgcn_sdot4((int)w[q], (int)xv[m], 0, false);
                    acc[q][m] = fmaf((float)d, bscale(sp[q]) * asm_, acc[q][m]);
                }
            }
            cur = nxt;
            continue;
        } else {
        uint32_t h[16][4];
        D::hashes(cur, c, h);
        if constexpr (!ROWF) {
            /* A bf16 scale a (row, 128) (libr4d's UNS form): each row's sum folded with its own
             * scale, the activation's bias sum taken off in the dot. */
            const uint16_t* sp = (const uint16_t*)c.S + ((size_t)rt * c.nkb + kb) * 16u;
            float wsq[16];
#pragma unroll
            for (uint32_t q = 0; q < 16; ++q) wsq[q] = bscale(sp[q]);
#pragma unroll
            for (uint32_t m = 0; m < MT; ++m) {
                uint32_t xs[4];
#pragma unroll
                for (uint32_t e = 0; e < 4; ++e) xs[e] = __builtin_amdgcn_perm(0u, xv[m], e * 0x01010101u);
                const int xsum = r2d_sudot4<true, false>((int)xv[m], 0x7E7E7E7E, 0);
                const float asm_ = as[m];
#pragma unroll
                for (uint32_t q = 0; q < 16; ++q) {
                    int d = -xsum;
#pragma unroll
                    for (uint32_t e = 0; e < 4; ++e)
                        d = r2d_sdot4_u7((int)h[q][e], (int)xs[e], d);
                    acc[q][m] = fmaf((float)d, wsq[q] * asm_, acc[q][m]);
                }
            }
            cur = nxt;
            continue;
        }
        const float fs = fold_f32<F>(c, 0u, kb);
#pragma unroll
        for (uint32_t m = 0; m < MT; ++m) {
            uint32_t xs[4];
#pragma unroll
            for (uint32_t e = 0; e < 4; ++e) xs[e] = __builtin_amdgcn_perm(0u, xv[m], e * 0x01010101u);
            const float s = fs * as[m];
            fsum[m] += s;
            const int b0 = kRbBias - r2d_sudot4<true, false>((int)xv[m], 0x7E7E7E7E, 0);
#pragma unroll
            for (uint32_t q = 0; q < 16; ++q) {
                int d = b0;
#pragma unroll
                for (uint32_t e = 0; e < 4; ++e)
                    d = r2d_sdot4_u7((int)h[q][e], (int)xs[e], d);
                acc[q][m] = fmaf(__int_as_float(d), s, acc[q][m]);
            }
        }
        if (++nflush == kRbFlush) {
#pragma unroll
            for (uint32_t m = 0; m < MT; ++m) {
#pragma unroll
                for (uint32_t q = 0; q < 16; ++q) acc[q][m] = fmaf(-kRbBiasF, fsum[m], acc[q][m]);
                fsum[m] = 0.0f;
            }
            nflush = 0;
        }
        }
        cur = nxt;
    }
    float rv[MT];
#pragma unroll
    for (uint32_t m = 0; m < MT; ++m) {
        float a16[16];
#pragma unroll
        for (uint32_t q = 0; q < 16; ++q) a16[q] = fmaf(-kRbBiasF, fsum[m], acc[q][m]);
        rv[m] = red16(a16, lane);
    }
    if (lane < 16u) {
#pragma unroll
        for (uint32_t m = 0; m < MT; ++m) s_red[wave][lane * MT + m] = rv[m];
    }
    __syncthreads();
    if (tid < 16u * MT) {
        const uint32_t q = red16_row(tid / MT), m = tid % MT;
        float v = 0.0f;
#pragma unroll
        for (uint32_t w = 0; w < KW; ++w) v += s_red[w][tid];
        v *= row_scale<F>(c, rt * 16u + q);
        Y[(size_t)m * N + rt * 16u + q] = f32_to_bf16(v);
    }
}

template <class F, uint32_t MT, uint32_t KW, class CH>
__global__ __launch_bounds__(KW * kWave)
void iqr_gemv_kernel(Ctx c0, const int8_t* __restrict__ X, const float* __restrict__ XS,
                     uint16_t* __restrict__ Y, uint32_t N, uint32_t x_ld, uint32_t xs_ld) {
    if (CH::on) r2d_chain_wait();
    iqr_gemv_body<F, MT, KW>(c0, X, XS, Y, N, x_ld, xs_ld, blockIdx.x);
    if (CH::on) r2d_chain_done();
}

constexpr uint32_t kIqrMultiMax = 5;
struct IqrMultiSlices {
    Ctx           c[kIqrMultiMax];
    const int8_t* x[kIqrMultiMax];
    const float*  xs[kIqrMultiMax];
    uint16_t*     y[kIqrMultiMax];
    uint32_t      N[kIqrMultiMax], x_ld[kIqrMultiMax], xs_ld[kIqrMultiMax], end[kIqrMultiMax];
    uint32_t      n;
};

template <class F, uint32_t MT, uint32_t KW, class CH>
__global__ __launch_bounds__(KW * kWave)
void iqr_gemv_multi_kernel(IqrMultiSlices S) {
    if (CH::on) r2d_chain_wait();
    const uint32_t b = blockIdx.x;
    uint32_t s = 0, beg = 0;
    while (s + 1u < S.n && b >= S.end[s]) beg = S.end[s++];
    iqr_gemv_body<F, MT, KW>(S.c[s], S.x[s], S.xs[s], S.y[s], S.N[s], S.x_ld[s], S.xs_ld[s],
                             b - beg);
    if (CH::on) r2d_chain_done();
}

/* ---- the token tiles: a block a 16-row weight tile and up to four 16-token tiles (grid.y the
 * groups of 64 tokens), its KW waves across K. */
template <class F, uint32_t KW, uint32_t NT, class CH>
__global__ __launch_bounds__(KW * kWave)
void iqr_tile_kernel(Ctx c0, const int8_t* __restrict__ X, const float* __restrict__ XS,
                     uint16_t* __restrict__ Y, uint32_t N, uint32_t M, uint32_t x_ld,
                     uint32_t xs_ld) {
    if (CH::on) r2d_chain_wait();
    using D = Dec<F>;
    static_assert((D::MAD || F::KIND == kTable) && F::LRB == 0 &&
                      (F::SC == kRowF32 || F::SC == kBf16),
                  "computed trellis or IQR-V1 table under a row scale or bf16 per-(row,128) scale");
    /* Under one f32 scale a row a unit's sums start biased and one fma folds them (BIAS); a bf16
     * scale a (row, 128) folds each converted sum with its row's scale. */
    constexpr bool BIAS = F::SC == kRowF32;
    __shared__ __attribute__((aligned(16))) int8_t s_tab[D::kTab];
    __shared__ __attribute__((aligned(16))) uint8_t s_tr[KW * kTrBytes];
    __shared__ float s_red[KW][NT][8u * kWave];
    const uint32_t tid = threadIdx.x, lane = tid & (kWave - 1);
    const uint32_t wave = __builtin_amdgcn_readfirstlane(tid / kWave);
    Ctx c = c0;
    if constexpr (!D::MAD) {
        c.tab = s_tab;
        D::stage(s_tab, c, tid, KW * kWave);
        __syncthreads();
    }
    uint8_t* const tr = s_tr + wave * kTrBytes;
    const uint32_t rt = blockIdx.x, row0 = rt * 16u;
    const uint32_t m0 = blockIdx.y * 16u * NT;
    const uint32_t mg = M - m0 < 16u * NT ? M - m0 : 16u * NT;
    /* Token tile j is the group's tokens 16 j .. 16 j + 15; native non-DPP sdot4 over 8x4
     * (2 weight rows lr, lr + 8 x 4 tokens lc*4 + q per lane). */
    const uint32_t lr = lane & 7u, lc = lane >> 3;
    uint32_t tok[NT][4];
    const int8_t* xrow[NT][4];
#pragma unroll
    for (uint32_t j = 0; j < NT; ++j) {
#pragma unroll
        for (uint32_t q = 0; q < 4u; ++q) {
            const uint32_t tj = j * 16u + lc * 4u + q;
            tok[j][q] = m0 + (tj < mg ? tj : mg - 1u);
            xrow[j][q] = X + (size_t)tok[j][q] * x_ld;
        }
    }
    float out[NT][2][4];
    float corr[NT][4];
#pragma unroll
    for (uint32_t j = 0; j < NT; ++j) {
#pragma unroll
        for (uint32_t q = 0; q < 4u; ++q) {
            out[j][0][q] = 0.0f;
            out[j][1][q] = 0.0f;
            corr[j][q] = 0.0f;
        }
    }
    uint32_t nflush = 0;
    typename D::Raw cur = D::fetch(c, rt, wave, lane, wave < c.nkb), nxt;
    for (uint32_t kb = wave; kb < c.nkb; kb += KW) {
        if (kb + KW < c.nkb) nxt = D::fetch(c, rt, kb + KW, lane, true);
        uint32_t w[16];
        D::rows(cur, c, 1.0f, w);
        /* the unit through the wave's LDS tile: row q's four bytes of each lane, then each lane's
         * rows lr and lr + 8u sixteen bytes per k step */
#pragma unroll
        for (uint32_t q = 0; q < 16; ++q) *(uint32_t*)(tr + q * kTrPitch + 4u * lane) = w[q];
        __builtin_amdgcn_fence(__ATOMIC_RELEASE, "wavefront", "local");
        __builtin_amdgcn_wave_barrier();
        __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "wavefront", "local");
        const uint8_t* const wr0 = tr + lr * kTrPitch;
        const uint8_t* const wr1 = tr + (lr + 8u) * kTrPitch;
        const float sbw = BIAS ? fold_f32<F>(c, row0, kb) : 0.0f;
        float wsr0 = 0.0f, wsr1 = 0.0f; /* !BIAS: the lane's two rows' (row, block) scales */
        if constexpr (!BIAS) {
            wsr0 = fold_f32<F>(c, row0 + lr, kb);
            wsr1 = fold_f32<F>(c, row0 + lr + 8u, kb);
        }
#pragma unroll
        for (uint32_t j = 0; j < NT; ++j) {
            if (j * 16u < mg) {
                int raw[2][4];
#pragma unroll
                for (uint32_t q = 0; q < 4u; ++q) {
                    raw[0][q] = BIAS ? kRbBias : 0;
                    raw[1][q] = BIAS ? kRbBias : 0;
                }
#pragma unroll
                for (uint32_t ks = 0; ks < 8u; ++ks) {
                    const uint4 w0 = *(const uint4*)(wr0 + ks * 16u);
                    const uint4 w1 = *(const uint4*)(wr1 + ks * 16u);
                    const uint32_t koff = kb * kBlock + ks * 16u;
#pragma unroll
                    for (uint32_t q = 0; q < 4u; ++q) {
                        const uint4 xv = *(const uint4*)(xrow[j][q] + koff);
                        raw[0][q] = __builtin_amdgcn_sdot4((int)w0.x, (int)xv.x, raw[0][q], false);
                        raw[0][q] = __builtin_amdgcn_sdot4((int)w0.y, (int)xv.y, raw[0][q], false);
                        raw[0][q] = __builtin_amdgcn_sdot4((int)w0.z, (int)xv.z, raw[0][q], false);
                        raw[0][q] = __builtin_amdgcn_sdot4((int)w0.w, (int)xv.w, raw[0][q], false);
                        raw[1][q] = __builtin_amdgcn_sdot4((int)w1.x, (int)xv.x, raw[1][q], false);
                        raw[1][q] = __builtin_amdgcn_sdot4((int)w1.y, (int)xv.y, raw[1][q], false);
                        raw[1][q] = __builtin_amdgcn_sdot4((int)w1.z, (int)xv.z, raw[1][q], false);
                        raw[1][q] = __builtin_amdgcn_sdot4((int)w1.w, (int)xv.w, raw[1][q], false);
                    }
                }
#pragma unroll
                for (uint32_t q = 0; q < 4u; ++q) {
                    const float as = XS[(size_t)tok[j][q] * xs_ld + kb];
                    if constexpr (BIAS) {
                        const float sb = sbw * as;
                        corr[j][q] += sb;
                        out[j][0][q] = __builtin_fmaf(__int_as_float(raw[0][q]), sb, out[j][0][q]);
                        out[j][1][q] = __builtin_fmaf(__int_as_float(raw[1][q]), sb, out[j][1][q]);
                    } else {
                        out[j][0][q] = __builtin_fmaf((float)raw[0][q], wsr0 * as, out[j][0][q]);
                        out[j][1][q] = __builtin_fmaf((float)raw[1][q], wsr1 * as, out[j][1][q]);
                    }
                }
            }
        }
        __builtin_amdgcn_fence(__ATOMIC_RELEASE, "wavefront", "local");
        __builtin_amdgcn_wave_barrier();
        __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "wavefront", "local");
        if (BIAS && ++nflush == kRbFlush) {
#pragma unroll
            for (uint32_t j = 0; j < NT; ++j) {
#pragma unroll
                for (uint32_t q = 0; q < 4u; ++q) {
                    out[j][0][q] = __builtin_fmaf(-kRbBiasF, corr[j][q], out[j][0][q]);
                    out[j][1][q] = __builtin_fmaf(-kRbBiasF, corr[j][q], out[j][1][q]);
                    corr[j][q] = 0.0f;
                }
            }
            nflush = 0;
        }
        cur = nxt;
    }
#pragma unroll
    for (uint32_t j = 0; j < NT; ++j) {
#pragma unroll
        for (uint32_t q = 0; q < 4u; ++q) {
            s_red[wave][j][q * kWave + lane] = __builtin_fmaf(-kRbBiasF, corr[j][q], out[j][0][q]);
            s_red[wave][j][(4u + q) * kWave + lane] =
                __builtin_fmaf(-kRbBiasF, corr[j][q], out[j][1][q]);
        }
    }
    __syncthreads();
    if (wave == 0) {
        const float rs0 = row_scale<F>(c, row0 + lr);
        const float rs1 = row_scale<F>(c, row0 + lr + 8u);
#pragma unroll
        for (uint32_t j = 0; j < NT; ++j) {
#pragma unroll
            for (uint32_t q = 0; q < 4u; ++q) {
                const uint32_t tj = j * 16u + lc * 4u + q;
                if (tj >= mg) continue;
                uint16_t* yr = Y + (size_t)(m0 + tj) * N + row0;
                float a0 = 0.0f, a1 = 0.0f;
#pragma unroll
                for (uint32_t w = 0; w < KW; ++w) {
                    a0 += s_red[w][j][q * kWave + lane];
                    a1 += s_red[w][j][(4u + q) * kWave + lane];
                }
                yr[lr] = f32_to_bf16(a0 * rs0);
                yr[lr + 8u] = f32_to_bf16(a1 * rs1);
            }
        }
    }
    if (CH::on) r2d_chain_done();
}

/* ---- Pass 1: decode all IQR weight units once into row-major int8 scratch [N, K] ------------- */
template <class F>
__global__ __launch_bounds__(256)
void iqr_decode_to_i8_kernel(Ctx c, int8_t* __restrict__ W_out, uint32_t K, uint32_t nunits,
                             uint32_t rt0) {
    using D = Dec<F>;
    __shared__ __attribute__((aligned(16))) int8_t s_tab[D::kTab];
    if constexpr (!D::MAD) {
        c.tab = s_tab;
        D::stage(s_tab, c, threadIdx.x, 256u);
        __syncthreads();
    }
    const uint32_t wave = threadIdx.x >> 5, lane = threadIdx.x & (kWave - 1u);
    const uint32_t uid = blockIdx.x * 8u + wave;
    if (uid >= nunits) return;
    const uint32_t rt_local = uid / c.nkb, rt = rt0 + rt_local, kb = uid % c.nkb;
    const typename D::Raw raw = D::fetch(c, rt, kb, lane, true);
    uint32_t w[16];
    D::rows(raw, c, 1.0f, w);
    int8_t* dst = W_out + (size_t)(rt_local * 16u) * K + kb * kBlock + 4u * lane;
#pragma unroll
    for (uint32_t q = 0; q < 16u; ++q) *(uint32_t*)(dst + (size_t)q * K) = w[q];
}

/* ---- Pass 2: full-rate non-DPP v_dot4c_i32_i8 prefill GEMM (64x128x64, 8 waves/SIMD) --------- */
typedef unsigned int iqr_v2u __attribute__((ext_vector_type(2)));
typedef __attribute__((address_space(1))) const r2d_u32x4* iqr_g4u;
typedef __attribute__((address_space(1))) const iqr_v2u*  iqr_g2u;
typedef __attribute__((address_space(1))) iqr_v2u*        iqr_g2uw;

static inline uint32_t iqr_pf_sk(uint32_t M, uint32_t ns, uint32_t nkb) {
    const uint32_t base_blocks = (ns / 128u) * ((M + 63u) / 64u);
    if (base_blocks >= 48u || nkb < 4u) return 1u;
    uint32_t sk = (64u + base_blocks - 1u) / base_blocks;
    if (sk > 8u) sk = 8u;
    if (sk > nkb / 2u) sk = nkb / 2u;
    return sk < 2u ? 1u : sk;
}

template <class F, bool SPLIT = false>
__global__ __launch_bounds__(256) __attribute__((amdgpu_waves_per_eu(4, 8)))
void iqr_pf_dot4_kernel(Ctx c, const int8_t* __restrict__ X, const float* __restrict__ XS,
                        const int8_t* __restrict__ W_i8, uint16_t* __restrict__ Y,
                        uint32_t M, uint32_t K, uint32_t N, uint32_t x_ld, uint32_t xs_ld,
                        uint32_t n_off, float* __restrict__ partial = nullptr, uint32_t sk = 1u,
                        uint32_t ns = 0u) {
    constexpr bool ROWF = F::SC == kRowF32;
    __shared__ __attribute__((aligned(16))) uint32_t sA[16][64];
    __shared__ __attribute__((aligned(16))) uint32_t sW[16][128];
    __shared__ float sS[64];

    const uint32_t tid = threadIdx.x, wave = tid >> 5, lane = tid & 31u;
    const uint32_t wm = wave >> 2, wn = wave & 3u;
    const uint32_t lm = lane >> 2, ln = lane & 3u;

    constexpr uint32_t kGroupM = 8u;
    const uint32_t per = kGroupM * gridDim.x, lin = blockIdx.y * gridDim.x + blockIdx.x;
    const uint32_t first = (lin / per) * kGroupM, rr = lin % per;
    const uint32_t gm = min((uint32_t)gridDim.y - first, kGroupM);
    const uint32_t m0 = (first + (rr % gm)) * 64u;
    const uint32_t n0 = (rr / gm) * 128u;

    const uint32_t ks = SPLIT ? blockIdx.z : 0u;
    const uint32_t g0 = SPLIT ? ((ks * c.nkb) / sk) : 0u;
    const uint32_t g1 = SPLIT ? (((ks + 1u) * c.nkb) / sk) : c.nkb;
    const uint32_t kt0 = g0 * 2u, kt1 = g1 * 2u;

    const uint32_t ar = tid >> 2, ag = tid & 3u;
    const uint32_t agr = m0 + ar < M ? m0 + ar : M - 1u;
    const int8_t* ap = X + (size_t)agr * x_ld + ag * 16u + (size_t)g0 * 128u;
    const uint32_t asw_col = ar ^ (ag << 3);

    const uint32_t wc0 = tid, wr0 = wc0 >> 2, wg0 = wc0 & 3u;
    const uint32_t wc1 = tid + 256u, wr1 = wc1 >> 2, wg1 = wc1 & 3u;
    const int8_t* wp0 = W_i8 + (size_t)(n0 + wr0) * K + wg0 * 16u + (size_t)g0 * 128u;
    const int8_t* wp1 = W_i8 + (size_t)(n0 + wr1) * K + wg1 * 16u + (size_t)g0 * 128u;
    const uint32_t wsw_col0 = wr0 ^ (wg0 << 3), wsw_row0 = wg0 * 4u;
    const uint32_t wsw_col1 = wr1 ^ (wg1 << 3), wsw_row1 = wg1 * 4u;

    const float* sp = XS + (size_t)(tid < 64u ? (m0 + tid < M ? m0 + tid : M - 1u) : 0u) * xs_ld;
    const uint32_t ncol0 = n_off + n0 + wn * 32u + ln * 4u;
    const uint32_t ncol1 = ncol0 + 16u;
    const uint16_t* wsp0 = ROWF ? nullptr
                                : ((const uint16_t*)c.S + ((size_t)(ncol0 >> 4) * c.nkb * 16u + ln * 4u));
    const uint16_t* wsp1 = ROWF ? nullptr : (wsp0 + (size_t)c.nkb * 16u);

    float acc[4][8];
    int tmp[4][8];
    float corr[4];
#pragma unroll
    for (int im = 0; im < 4; ++im) {
        corr[im] = 0.0f;
#pragma unroll
        for (int in = 0; in < 8; ++in) {
            acc[im][in] = 0.0f;
            tmp[im][in] = ROWF ? kRbBias : 0;
        }
    }

    r2d_u32x4 ra  = *(iqr_g4u)ap;
    r2d_u32x4 rw0 = *(iqr_g4u)wp0;
    r2d_u32x4 rw1 = *(iqr_g4u)wp1;
    float rs = (tid < 64u) ? sp[g0] : 0.0f;
    iqr_v2u rws0 = ROWF ? iqr_v2u{ 0u, 0u } : *(iqr_g2u)(wsp0 + (size_t)g0 * 16u);
    iqr_v2u rws1 = ROWF ? iqr_v2u{ 0u, 0u } : *(iqr_g2u)(wsp1 + (size_t)g0 * 16u);

    const uint32_t a_col0 = wm * 32u + lm * 4u;
    const uint32_t w_col0 = wn * 32u + ln * 4u;
    const uint32_t w_col1 = w_col0 + 16u;

    uint32_t nflush = 0u;
    for (uint32_t kt = kt0; kt < kt1; ++kt) {
        lds_barrier();
#pragma unroll
        for (int t = 0; t < 4; ++t) {
            sA[ag * 4u + (uint32_t)t][asw_col] = ra[t];
            sW[wsw_row0 + (uint32_t)t][wsw_col0] = rw0[t];
            sW[wsw_row1 + (uint32_t)t][wsw_col1] = rw1[t];
        }
        if ((kt & 1u) == 0u && tid < 64u) sS[tid] = rs;
        lds_barrier();

        if (kt + 1u < kt1) {
            ap  += 64;
            wp0 += 64;
            wp1 += 64;
            ra  = *(iqr_g4u)ap;
            rw0 = *(iqr_g4u)wp0;
            rw1 = *(iqr_g4u)wp1;
            if (((kt + 1u) & 1u) == 0u && tid < 64u) rs = sp[(kt + 1u) >> 1];
        }

#pragma unroll 1
        for (uint32_t kg = 0u; kg < 4u; ++kg) {
            const uint32_t sw = kg << 3;
            const uint32_t* pa  = &sA[kg * 4u][a_col0 ^ sw];
            const uint32_t* pw0 = &sW[kg * 4u][w_col0 ^ sw];
            const uint32_t* pw1 = &sW[kg * 4u][w_col1 ^ sw];
#pragma unroll 2
            for (int t = 0; t < 4; ++t) {
                const r2d_u32x4 a4 = *(const r2d_u32x4*)(pa  + t * 64);
                const r2d_u32x4 w0 = *(const r2d_u32x4*)(pw0 + t * 128);
                const r2d_u32x4 w1 = *(const r2d_u32x4*)(pw1 + t * 128);
#pragma unroll
                for (int im = 0; im < 4; ++im) {
#pragma unroll
                    for (int in = 0; in < 4; ++in) {
                        tmp[im][in]     = r2d_sdot4((int)a4[im], (int)w0[in], tmp[im][in]);
                        tmp[im][in + 4] = r2d_sdot4((int)a4[im], (int)w1[in], tmp[im][in + 4]);
                    }
                }
            }
        }

        if (kt & 1u) {
            const uint32_t g = kt >> 1;
            if constexpr (ROWF) {
                const float sbw = fold_f32<F>(c, 0u, g);
#pragma unroll
                for (int im = 0; im < 4; ++im) {
                    const float sb = sbw * sS[a_col0 + (uint32_t)im];
                    corr[im] += sb;
#pragma unroll
                    for (int in = 0; in < 8; ++in) {
                        acc[im][in] = __builtin_fmaf(__int_as_float(tmp[im][in]), sb, acc[im][in]);
                        tmp[im][in] = kRbBias;
                    }
                }
                if (++nflush == kRbFlush) {
#pragma unroll
                    for (int im = 0; im < 4; ++im) {
#pragma unroll
                        for (int in = 0; in < 8; ++in)
                            acc[im][in] = __builtin_fmaf(-kRbBiasF, corr[im], acc[im][in]);
                        corr[im] = 0.0f;
                    }
                    nflush = 0u;
                }
            } else {
                float ws[8];
                ws[0] = __uint_as_float(rws0[0] << 16);
                ws[1] = __uint_as_float(rws0[0] & 0xFFFF0000u);
                ws[2] = __uint_as_float(rws0[1] << 16);
                ws[3] = __uint_as_float(rws0[1] & 0xFFFF0000u);
                ws[4] = __uint_as_float(rws1[0] << 16);
                ws[5] = __uint_as_float(rws1[0] & 0xFFFF0000u);
                ws[6] = __uint_as_float(rws1[1] << 16);
                ws[7] = __uint_as_float(rws1[1] & 0xFFFF0000u);
                if (kt + 1u < kt1) {
                    const uint32_t gnext = (kt + 1u) >> 1;
                    rws0 = *(iqr_g2u)(wsp0 + (size_t)gnext * 16u);
                    rws1 = *(iqr_g2u)(wsp1 + (size_t)gnext * 16u);
                }
#pragma unroll
                for (int im = 0; im < 4; ++im) {
                    const float as = sS[a_col0 + (uint32_t)im];
#pragma unroll
                    for (int in = 0; in < 8; ++in) {
                        acc[im][in] = __builtin_fmaf((float)tmp[im][in], as * ws[in], acc[im][in]);
                        tmp[im][in] = 0;
                    }
                }
            }
        }
    }

    const uint32_t mbase = m0 + wm * 32u + lm * 4u;
    if constexpr (SPLIT) {
        const uint32_t lc0 = n0 + wn * 32u + ln * 4u, lc1 = lc0 + 16u;
        for (int im = 0; im < 4; ++im) {
            const uint32_t m = mbase + (uint32_t)im;
            if (m < M) {
                float* pp = partial + (((size_t)ks * M + m) * ns);
                float v[8];
#pragma unroll
                for (int in = 0; in < 8; ++in)
                    v[in] = ROWF ? __builtin_fmaf(-kRbBiasF, corr[im], acc[im][in]) : acc[im][in];
                *(float4*)(pp + lc0) = make_float4(v[0], v[1], v[2], v[3]);
                *(float4*)(pp + lc1) = make_float4(v[4], v[5], v[6], v[7]);
            }
        }
        return;
    }

    float rsc[8];
    if constexpr (ROWF) {
        const float* rbase = (const float*)c.S;
        const r2d_u32x4 v0 = *(iqr_g4u)(rbase + ncol0);
        const r2d_u32x4 v1 = *(iqr_g4u)(rbase + ncol1);
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            rsc[k]     = __uint_as_float(v0[k]);
            rsc[k + 4] = __uint_as_float(v1[k]);
        }
    }

    if (m0 + wm * 32u + 32u <= M) {
#pragma unroll
        for (int im = 0; im < 4; ++im) {
            uint16_t* rp = Y + (size_t)(mbase + (uint32_t)im) * N;
            float v[8];
#pragma unroll
            for (int in = 0; in < 8; ++in)
                v[in] = ROWF ? __builtin_fmaf(-kRbBiasF, corr[im], acc[im][in]) * rsc[in]
                             : acc[im][in];
            *(iqr_g2uw)(rp + ncol0) = iqr_v2u{ bf16x2_rne(v[0], v[1]), bf16x2_rne(v[2], v[3]) };
            *(iqr_g2uw)(rp + ncol1) = iqr_v2u{ bf16x2_rne(v[4], v[5]), bf16x2_rne(v[6], v[7]) };
        }
    } else {
#pragma unroll
        for (int im = 0; im < 4; ++im) {
            const uint32_t m = mbase + (uint32_t)im;
            if (m < M) {
                uint16_t* rp = Y + (size_t)m * N;
                float v[8];
#pragma unroll
                for (int in = 0; in < 8; ++in)
                    v[in] = ROWF ? __builtin_fmaf(-kRbBiasF, corr[im], acc[im][in]) * rsc[in]
                                 : acc[im][in];
                *(iqr_g2uw)(rp + ncol0) = iqr_v2u{ bf16x2_rne(v[0], v[1]), bf16x2_rne(v[2], v[3]) };
                *(iqr_g2uw)(rp + ncol1) = iqr_v2u{ bf16x2_rne(v[4], v[5]), bf16x2_rne(v[6], v[7]) };
            }
        }
    }
}

template <class F>
__global__ __launch_bounds__(256)
void iqr_pf_splitk_reduce_kernel(Ctx c, const float* __restrict__ partial, uint16_t* __restrict__ Y,
                                 uint32_t M, uint32_t N, uint32_t ns, uint32_t n_off,
                                 uint32_t sk) {
    constexpr bool ROWF = F::SC == kRowF32;
    const uint32_t c0 = (blockIdx.x * blockDim.x + threadIdx.x) * 4u;
    const uint32_t m = blockIdx.y;
    if (c0 >= ns || m >= M) return;

    float4 s = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    for (uint32_t ks = 0u; ks < sk; ++ks) {
        const float4 p = *(const float4*)(partial + ((size_t)ks * M + m) * ns + c0);
        s.x += p.x; s.y += p.y; s.z += p.z; s.w += p.w;
    }
    if constexpr (ROWF) {
        const float4 r = *(const float4*)((const float*)c.S + n_off + c0);
        s.x *= r.x; s.y *= r.y; s.z *= r.z; s.w *= r.w;
    }
    *(iqr_g2uw)(Y + (size_t)m * N + n_off + c0) =
        iqr_v2u{ bf16x2_rne(s.x, s.y), bf16x2_rne(s.z, s.w) };
}

template <class F>
__global__ __launch_bounds__(128)
void iqr_pf_splitk_reduce_gated_kernel(Ctx c, const float* __restrict__ partial,
                                       uint8_t* __restrict__ q, float* __restrict__ s_out,
                                       uint16_t* __restrict__ yb, uint32_t M, uint32_t n,
                                       uint32_t sk, uint32_t yb_ld, uint32_t q_ld, uint32_t s_ld) {
    constexpr bool ROWF = F::SC == kRowF32;
    const uint32_t wave = threadIdx.x >> 5, lane = threadIdx.x & 31u;
    const uint32_t g = blockIdx.x * 4u + wave;
    const uint32_t m = blockIdx.y;
    const uint32_t n_groups = n / 128u;
    if (g >= n_groups || m >= M) return;

    const uint32_t c0 = g * 128u + lane * 4u;
    const uint32_t N = 2u * n;
    float4 sg = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 su = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    for (uint32_t ks = 0u; ks < sk; ++ks) {
        const float* base = partial + ((size_t)ks * M + m) * N;
        const float4 pg = *(const float4*)(base + c0);
        const float4 pu = *(const float4*)(base + n + c0);
        sg.x += pg.x; sg.y += pg.y; sg.z += pg.z; sg.w += pg.w;
        su.x += pu.x; su.y += pu.y; su.z += pu.z; su.w += pu.w;
    }
    if constexpr (ROWF) {
        const float4 rg = *(const float4*)((const float*)c.S + c0);
        const float4 ru = *(const float4*)((const float*)c.S + n + c0);
        sg.x *= rg.x; sg.y *= rg.y; sg.z *= rg.z; sg.w *= rg.w;
        su.x *= ru.x; su.y *= ru.y; su.z *= ru.z; su.w *= ru.w;
    }
    const uint16_t gb[4] = { f32_to_bf16(sg.x), f32_to_bf16(sg.y), f32_to_bf16(sg.z), f32_to_bf16(sg.w) };
    const uint16_t ub[4] = { f32_to_bf16(su.x), f32_to_bf16(su.y), f32_to_bf16(su.z), f32_to_bf16(su.w) };

    float v[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const float gv = __uint_as_float((uint32_t)gb[j] << 16);
        const float uv = __uint_as_float((uint32_t)ub[j] << 16);
        const float a = gv / (1.0f + __expf(-gv));
        const float prod = a * uv;
        const uint16_t h = (uint16_t)((__float_as_uint(prod) + 0x8000u) >> 16);
        if (yb) yb[(size_t)m * yb_ld + c0 + (uint32_t)j] = h;
        v[j] = __uint_as_float((uint32_t)h << 16);
    }
    r2d_fwht_wave<128>(v, (int)lane);
    float mx = fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3])));
    mx = r2d_wave_max(mx);
    const float sc = mx > 0.0f ? mx * (1.0f / q8_top<true>()) : 1.0f;
    if (lane == 0u) s_out[(size_t)m * s_ld + g] = sc;
    const uint32_t pk = q8_pack4<true>(v[0], v[1], v[2], v[3], 1.0f / sc);
    *(uint32_t*)(q + (size_t)m * q_ld + c0) = pk;
}

struct Operands {
    const RadTensor *a, *as, *b, *bs, *y;
    void* scratch;
    long long scratch_bytes;
    long long M, N, K, nkb, a_ld, sa_ld;
    uint32_t word;
    bool chain;   /* the chained forms (r2d_chain.h): the engine resolved the row with chain = 1 */
};

int operands(const RadArgs* a, Operands* g) {
    g->a = r2d_opt(a, 0);
    g->as = r2d_opt(a, 1);
    g->b = r2d_opt(a, 2);
    g->bs = r2d_opt(a, 3);
    g->y = r2d_opt(a, 4);
    g->scratch = a->scratch;
    g->scratch_bytes = a->scratch_bytes;
    g->chain = r2d_geti_or(a, "chain", 0) != 0;   /* used at decode heights (launch_form) */
    if (!g->a || !g->as || !g->b || !g->bs || !g->y) return R2D_NO(RAD_E_INVAL);
    if (!is_weight_dtype(g->b->dtype) || !is_scale_dtype(g->bs->dtype)) return R2D_NO(RAD_E_DTYPE);
    g->word = g->b->dtype & kWordMask;
    if ((g->bs->dtype & kWordMask) != g->word) return R2D_NO(RAD_E_DTYPE);
    if (g->a->dtype != RAD_I8 || g->as->dtype != RAD_F32 || g->y->dtype != RAD_BF16)
        return R2D_NO(RAD_E_DTYPE);
    if (g->b->rank != 2 || g->y->rank < 2 || g->a->rank < 2 || g->as->rank != 2)
        return R2D_NO(RAD_E_SHAPE);
    g->M = g->y->shape[0];
    if (g->M < 1 || r2d_numel(g->y) % g->M) return R2D_NO(RAD_E_SHAPE);
    g->N = r2d_numel(g->y) / g->M;
    g->K = g->b->shape[1];
    if (g->b->shape[0] != g->N || g->N % 16 || g->K % kFK) return R2D_NO(RAD_E_SHAPE);
    g->nkb = g->K / kBlock;
    if (g->a->shape[0] != g->M || r2d_numel(g->a) != g->M * g->K) return R2D_NO(RAD_E_SHAPE);
    if (g->as->shape[0] != g->M || g->as->shape[1] != g->nkb) return R2D_NO(RAD_E_SHAPE);
    g->a_ld = r2d_row_pitch(g->a);
    g->sa_ld = r2d_row_pitch(g->as);
    if (g->a_ld < 0 || g->sa_ld < 0 || r2d_row_pitch(g->y) != g->N) return R2D_NO(RAD_E_STRIDE);
    if (!r2d_aligned(g->a->data, 16) || !r2d_aligned(g->b->data, 256)) return R2D_NO(RAD_E_ALIGN);
    if (g->a_ld % 16) return R2D_NO(RAD_E_ALIGN);   /* the B fragment's 16-byte reads */
    const Form f = form(g->word);
    if (is_trellis(f.kind) && g->N % ((long long)1 << f.lrun)) return R2D_NO(RAD_E_SHAPE);
    return RAD_OK;
}

Ctx ctx_of(const Operands& g) {
    Ctx c{};
    c.W = (const uint8_t*)g.b->data;
    c.S = (const uint8_t*)g.bs->data;
    c.N = (uint32_t)g.N;
    c.nkb = (uint32_t)g.nkb;
    const Form f = form(g.word);
    c.run_tiles = is_trellis(f.kind) ? (1u << f.lrun) / 16u : 1u;
    return c;
}

/* libr4d's measurement: the GEMV wins at one token on every width and at two on 2- and 3-bit
 * codes; from there the tile. */
template <class F>
constexpr uint32_t gemv_max() { return 8u; }

struct GatedOut {
    uint8_t* q = nullptr;
    float* sc = nullptr;
    uint16_t* yb = nullptr;
    uint32_t yb_ld = 0, q_ld = 0, s_ld = 0;
};

template <class F>
int launch_form(const Operands& g, RadStream stream, const GatedOut* gout = nullptr,
                bool* fused_done = nullptr) {
    const uint32_t N = (uint32_t)g.N, M = (uint32_t)g.M;
    const Ctx c = ctx_of(g);
    const int8_t* x = (const int8_t*)g.a->data;
    const float* xs = (const float*)g.as->data;
    uint16_t* y = (uint16_t*)g.y->data;
    const uint32_t a_ld = (uint32_t)g.a_ld, sa_ld = (uint32_t)g.sa_ld;
    int rc = RAD_E_SHAPE;
    /* Four waves a tile where the tiles alone nearly fill the card, eight on narrow weights.
     * (The T8 sweep raised this threshold to N >= 12288 for the 96-CU card and measured 1 % in
     * the per-op profile, so it is not kept: what limits these rows is the trellis decode, not
     * the wave count.) */
    const bool wide = N >= 2048u;
    Operands gc = g;
    gc.chain = g.chain && M <= 64u;   /* r2d_chain.h's decode heights */
    if (M >= 64u && (N % 128u) == 0u && g.K >= kFK && (g.K % kFK) == 0 && !g.chain &&
        g.scratch && g.scratch_bytes >= (long long)align256(128LL * g.K)) {
        const uint32_t n_cap = (uint32_t)(((64ull << 20) / (size_t)g.K) & ~127ull);
        const uint32_t n_buf = (uint32_t)((((size_t)g.scratch_bytes) / (size_t)g.K) & ~127ull);
        const uint32_t n_chunk = std::min(N, std::min(n_cap, n_buf));
        if (n_chunk >= 128u) {
            int8_t* w_i8 = (int8_t*)g.scratch;
            const long long w_bytes = align256((long long)n_chunk * g.K);
            float* partial = (float*)((char*)g.scratch + w_bytes);
            const long long p_avail = g.scratch_bytes > w_bytes ? g.scratch_bytes - w_bytes : 0;
            for (uint32_t n0 = 0u; n0 < N; n0 += n_chunk) {
                const uint32_t ns = std::min(n_chunk, N - n0);
                const uint32_t nunits = (ns / 16u) * c.nkb;
                rc = R2D_EMIT(stream, (iqr_decode_to_i8_kernel<F>), dim3((nunits + 7u) / 8u),
                              dim3(256), 0, c, w_i8, (uint32_t)g.K, nunits, n0 / 16u);
                if (rc != RAD_OK) break;
                uint32_t sk = iqr_pf_sk(M, ns, c.nkb);
                if (sk > 1u && p_avail < align256((long long)sk * M * ns * (long long)sizeof(float)))
                    sk = 1u;
                if (sk > 1u) {
                    const dim3 pgrid(ns / 128u, (M + 63u) / 64u, sk);
                    rc = R2D_EMIT(stream, (iqr_pf_dot4_kernel<F, true>), pgrid, dim3(256), 0, c, x,
                                  xs, w_i8, y, M, (uint32_t)g.K, N, a_ld, sa_ld, n0, partial, sk,
                                  ns);
                    if (rc != RAD_OK) break;
                    if (gout && n_chunk == N) {
                        const uint32_t n_half = N / 2u;
                        const dim3 rgrid(((n_half / 128u) + 3u) / 4u, M);
                        rc = R2D_EMIT(stream, (iqr_pf_splitk_reduce_gated_kernel<F>), rgrid,
                                      dim3(128), 0, c, partial, gout->q, gout->sc, gout->yb, M,
                                      n_half, sk, gout->yb_ld, gout->q_ld, gout->s_ld);
                        if (rc == RAD_OK && hipGetLastError() == hipSuccess) {
                            if (fused_done) *fused_done = true;
                            return RAD_OK;
                        }
                        return R2D_NO(RAD_E_DEVICE);
                    } else {
                        const dim3 rgrid(((ns / 4u) + 255u) / 256u, M);
                        rc = R2D_EMIT(stream, (iqr_pf_splitk_reduce_kernel<F>), rgrid, dim3(256), 0,
                                      c, partial, y, M, N, ns, n0, sk);
                        if (rc != RAD_OK) break;
                    }
                } else {
                    const dim3 pgrid(ns / 128u, (M + 63u) / 64u);
                    rc = R2D_EMIT(stream, (iqr_pf_dot4_kernel<F, false>), pgrid, dim3(256), 0, c, x,
                                  xs, w_i8, y, M, (uint32_t)g.K, N, a_ld, sa_ld, n0, nullptr, 1u,
                                  0u);
                    if (rc != RAD_OK) break;
                }
            }
            return rc == RAD_OK && hipGetLastError() == hipSuccess ? RAD_OK : R2D_NO(RAD_E_DEVICE);
        }
    }
    if (M <= gemv_max<F>()) {
#define R2D_IQR_GV(mt_, kw_)                                                                     \
        rc = gc.chain                                                                              \
           ? R2D_EMIT(stream, (iqr_gemv_kernel<F, mt_, kw_, r4dchain>), dim3(N / 16u),           \
                       dim3(kw_ * kWave), 0, c, x, xs, y, N, a_ld, sa_ld)                         \
           : R2D_EMIT(stream, (iqr_gemv_kernel<F, mt_, kw_, R2dUnchained>), dim3(N / 16u),      \
                       dim3(kw_ * kWave), 0, c, x, xs, y, N, a_ld, sa_ld)
        switch (M) {
            case 1u: if (wide) R2D_IQR_GV(1u, 4u); else R2D_IQR_GV(1u, 8u); break;
            case 2u: if (wide) R2D_IQR_GV(2u, 4u); else R2D_IQR_GV(2u, 8u); break;
            case 3u: if (wide) R2D_IQR_GV(3u, 4u); else R2D_IQR_GV(3u, 8u); break;
            case 4u: if (wide) R2D_IQR_GV(4u, 4u); else R2D_IQR_GV(4u, 8u); break;
            case 5u: if (wide) R2D_IQR_GV(5u, 4u); else R2D_IQR_GV(5u, 8u); break;
            case 6u: if (wide) R2D_IQR_GV(6u, 4u); else R2D_IQR_GV(6u, 8u); break;
            case 7u: if (wide) R2D_IQR_GV(7u, 4u); else R2D_IQR_GV(7u, 8u); break;
            default: if (wide) R2D_IQR_GV(8u, 4u); else R2D_IQR_GV(8u, 8u); break;
        }
#undef R2D_IQR_GV
    } else {
        /* Eight 16-token tiles a block where the row takes them: one decoded weight unit then
         * serves 128 tokens, so a 2048-token prefill chunk is 16 groups of 128 instead of 32 of
         * 64. Measured on the 27B: -6 % on the prefill IQR rows, much less than the halved
         * decode count suggests, so the LDS/WMMA path, not the decode, is most of their time.
         * Shares and cuts are as they were, so each output's sum keeps its order. */
        uint32_t nt = (M + 15u) / 16u;
        if (nt > 8u) nt = 8u;
        /* Eight waves of eight token tiles is 8 x (8 x 8 x 32 f32 + 2.3 KiB) = 84 KiB of LDS,
         * over the 64 KiB a workgroup has: the narrow rows keep four tiles. */
        if (!wide && nt > 4u) nt = 4u;
        const dim3 grid(N / 16u, (M + 16u * nt - 1u) / (16u * nt));
#define R2D_IQR_T(kw_, nt_)                                                                      \
        rc = gc.chain                                                                              \
           ? R2D_EMIT(stream, (iqr_tile_kernel<F, kw_, nt_, r4dchain>), grid, dim3(kw_ * kWave),  \
                       0, c, x, xs, y, N, M, a_ld, sa_ld)                                         \
           : R2D_EMIT(stream, (iqr_tile_kernel<F, kw_, nt_, R2dUnchained>), grid,               \
                       dim3(kw_ * kWave), 0, c, x, xs, y, N, M, a_ld, sa_ld)
#define R2D_IQR_TK(nt_) do { if (wide) R2D_IQR_T(4u, nt_); else R2D_IQR_T(8u, nt_); } while (0)
        switch (nt) {
            case 1u: R2D_IQR_TK(1u); break;
            case 2u: R2D_IQR_TK(2u); break;
            case 3u: R2D_IQR_TK(3u); break;
            case 4u: R2D_IQR_TK(4u); break;
            /* The 128-token groups run on the four-wave row only (nt is clamped to 4 when the
             * row is narrow): eight waves of eight tiles would not fit LDS, so instantiating
             * that pair would fail the link, and no geometry asks for it. */
            case 5u: R2D_IQR_T(4u, 5u); break;
            case 6u: R2D_IQR_T(4u, 6u); break;
            case 7u: R2D_IQR_T(4u, 7u); break;
            default: R2D_IQR_T(4u, 8u); break;
        }
#undef R2D_IQR_TK
#undef R2D_IQR_T
    }
    return rc == RAD_OK && hipGetLastError() == hipSuccess ? RAD_OK : R2D_NO(RAD_E_DEVICE);
}

int iqr_launch(const RadArgs* a, RadStream stream, const GatedOut* gout = nullptr,
               bool* fused_done = nullptr) {
    Operands g{};
    int rc = operands(a, &g);
    if (rc != RAD_OK) return rc;
    const uint32_t kw = kernel_word(g.word);
#define R2D_IQR_F(k, b, lv, l, lrb, sc)                                                          \
    if (kw == FormT<k, b, lv, l, lrb, sc>::word())                                                \
        return launch_form<FormT<k, b, lv, l, lrb, sc>>(g, stream, gout, fused_done);
    R2D_IQR_FORMS(R2D_IQR_F)
#undef R2D_IQR_F
    return R2D_NO(RAD_E_UNSUPPORTED);
}

template <class F>
int launch_multi_form(const IqrMultiSlices& S, uint32_t total_blocks, uint32_t M, bool chain,
                      RadStream stream) {
    int rc = RAD_E_SHAPE;
    const bool wide = total_blocks >= 128u;
#define R2D_IQR_MGV(mt_, kw_)                                                                    \
    rc = chain                                                                                   \
       ? R2D_EMIT(stream, (iqr_gemv_multi_kernel<F, mt_, kw_, r4dchain>), dim3(total_blocks),    \
                   dim3(kw_ * kWave), 0, S)                                                      \
       : R2D_EMIT(stream, (iqr_gemv_multi_kernel<F, mt_, kw_, R2dUnchained>), dim3(total_blocks),\
                   dim3(kw_ * kWave), 0, S)
    switch (M) {
        case 1u: if (wide) R2D_IQR_MGV(1u, 4u); else R2D_IQR_MGV(1u, 8u); break;
        case 2u: if (wide) R2D_IQR_MGV(2u, 4u); else R2D_IQR_MGV(2u, 8u); break;
        case 3u: if (wide) R2D_IQR_MGV(3u, 4u); else R2D_IQR_MGV(3u, 8u); break;
        case 4u: if (wide) R2D_IQR_MGV(4u, 4u); else R2D_IQR_MGV(4u, 8u); break;
        case 5u: if (wide) R2D_IQR_MGV(5u, 4u); else R2D_IQR_MGV(5u, 8u); break;
        case 6u: if (wide) R2D_IQR_MGV(6u, 4u); else R2D_IQR_MGV(6u, 8u); break;
        case 7u: if (wide) R2D_IQR_MGV(7u, 4u); else R2D_IQR_MGV(7u, 8u); break;
        default: if (wide) R2D_IQR_MGV(8u, 4u); else R2D_IQR_MGV(8u, 8u); break;
    }
#undef R2D_IQR_MGV
    return rc == RAD_OK && hipGetLastError() == hipSuccess ? RAD_OK : R2D_NO(RAD_E_DEVICE);
}

int iqr_multi_form(uint32_t kw, const IqrMultiSlices& S, uint32_t total_blocks, uint32_t M,
                   bool chain, RadStream stream) {
#define R2D_IQR_F(k, b, lv, l, lrb, sc)                                                          \
    if (kw == FormT<k, b, lv, l, lrb, sc>::word())                                                \
        return launch_multi_form<FormT<k, b, lv, l, lrb, sc>>(S, total_blocks, M, chain, stream);
    R2D_IQR_FORMS(R2D_IQR_F)
#undef R2D_IQR_F
    return R2D_NO(RAD_E_UNSUPPORTED);
}

enum { QM_A = 0, QM_B = 6, QM_Y = 16, QM_NIN = 3 };

int multi_launch(const RadArgs* a, RadStream stream) {
    static const char* const kN[kIqrMultiMax]   = { "N0", "N1", "N2", "N3", "N4" };
    static const char* const kSrc[kIqrMultiMax] = { "src0", "src1", "src2", "src3", "src4" };
    if (!a || !a->t) return R2D_NO(RAD_E_INVAL);
    if (r2d_geti_or(a, "group", 0) != (long long)kBlock) return R2D_NO(RAD_E_SHAPE);
    RadTensor sub_t[kIqrMultiMax][5];
    RadArgs   sub_a[kIqrMultiMax];
    Operands  op[kIqrMultiMax]{};
    uint32_t  kw[kIqrMultiMax]{};
    uint32_t  n_slices = 0;
    long long M = -1, K = -1;
    for (uint32_t i = 0; i < kIqrMultiMax; ++i) {
        const long long Ni = r2d_geti_or(a, kN[i], 0);
        if (Ni <= 0) break;
        const long long src = r2d_geti_or(a, kSrc[i], 0);
        if (src < 0 || src >= QM_NIN) return R2D_NO(RAD_E_SHAPE);
        const int at[5] = { QM_A + 2 * (int)src, QM_A + 2 * (int)src + 1, QM_B + 2 * (int)i,
                            QM_B + 2 * (int)i + 1, QM_Y + (int)i };
        for (int k = 0; k < 5; ++k) {
            const RadTensor* x = r2d_opt(a, at[k]);
            if (!x) return R2D_NO(RAD_E_INVAL);
            sub_t[i][k] = *x;
        }
        sub_a[i] = *a;
        sub_a[i].t = sub_t[i];
        sub_a[i].n_t = 5;
        sub_a[i].scratch = nullptr;
        sub_a[i].scratch_bytes = 0;
        const int rc = operands(&sub_a[i], &op[i]);
        if (rc != RAD_OK) return rc;
        if (op[i].N != Ni) return R2D_NO(RAD_E_SHAPE);
        if ((M >= 0 && op[i].M != M) || (K >= 0 && op[i].K != K)) return R2D_NO(RAD_E_SHAPE);
        M = op[i].M;
        K = op[i].K;
        kw[i] = kernel_word(op[i].word);
        n_slices = i + 1;
    }
    if (n_slices == 0 || M < 1 || M > 8) return R2D_NO(RAD_E_SHAPE);
    const bool chain = r2d_geti_or(a, "chain", 0) != 0;
    bool done[kIqrMultiMax]{};
    uint32_t n_groups = 0;
    for (uint32_t i = 0; i < n_slices; ++i) {
        if (done[i]) continue;
        ++n_groups;
        for (uint32_t j = i; j < n_slices; ++j)
            if (kw[j] == kw[i]) done[j] = true;
    }
    std::memset(done, 0, sizeof done);
    for (uint32_t i = 0; i < n_slices; ++i) {
        if (done[i]) continue;
        IqrMultiSlices S{};
        uint32_t blocks = 0;
        uint32_t last_j = i;
        for (uint32_t j = i; j < n_slices; ++j) {
            if (kw[j] != kw[i]) continue;
            done[j] = true;
            last_j = j;
            const uint32_t s = S.n++;
            S.c[s] = ctx_of(op[j]);
            S.x[s] = (const int8_t*)op[j].a->data;
            S.xs[s] = (const float*)op[j].as->data;
            S.y[s] = (uint16_t*)op[j].y->data;
            S.N[s] = (uint32_t)op[j].N;
            S.x_ld[s] = (uint32_t)op[j].a_ld;
            S.xs_ld[s] = (uint32_t)op[j].sa_ld;
            blocks += (uint32_t)(op[j].N / 16);
            S.end[s] = blocks;
        }
        int rc = RAD_OK;
        if (S.n >= 2u) {
            rc = iqr_multi_form(kw[i], S, blocks, (uint32_t)M, chain && n_groups == 1u, stream);
        } else {
            if (!chain || n_groups > 1u) op[last_j].chain = false;
            rc = iqr_launch(&sub_a[last_j], stream);
        }
        if (rc != RAD_OK) return rc;
    }
    return RAD_OK;
}

/* gemm_nt_q_gated at i8a8h over an IQR [2n, K] gate_up plane: [0] a [1] a_scale [2] b [3] b_scale
 * [4] q [5] scale [6] out_bf16. The GEMM into the op's scratch ([M, 2n] bf16), then
 * gated_had_quant_i8g over it: the pair the op is defined as (libr4d folds the quantiser into the
 * GEMM's epilogue, saving the launch and the [M, 2n] round trip). */
int gated_launch(const RadArgs* a, RadStream stream) {
    const RadTensor* q = r2d_opt(a, 4);
    const RadTensor* sc = r2d_opt(a, 5);
    const RadTensor* yb = r2d_opt(a, 6);
    const RadTensor* b = r2d_opt(a, 2);
    const RadTensor* x = r2d_opt(a, 0);
    if (!q || !sc || !b || !x || b->rank != 2 || x->rank < 2) return R2D_NO(RAD_E_INVAL);
    const long long M = x->shape[0], N = b->shape[0];
    if (M < 1 || N % 256) return R2D_NO(RAD_E_SHAPE);
    if (!a->scratch || a->scratch_bytes < align256(M * N * 2)) return R2D_NO(RAD_E_SCRATCH);
    RadTensor y{};
    y.data = a->scratch;
    y.dtype = RAD_BF16;
    y.rank = 2;
    y.shape[0] = M;
    y.shape[1] = N;
    y.stride[0] = N;
    y.stride[1] = 1;
    RadTensor t[5] = { a->t[0], a->t[1], a->t[2], a->t[3], y };
    const long long ybytes = align256(M * N * 2);
    RadArgs g = *a;
    g.t = t;
    g.n_t = 5;
    g.scratch = (char*)a->scratch + ybytes;
    g.scratch_bytes = a->scratch_bytes > ybytes ? a->scratch_bytes - ybytes : 0;
    const char* act_s = r2d_gets(a, "act");
    const bool is_silu = !act_s || !std::strcmp(act_s, "silu");
    const long long grp = r2d_geti_or(a, "group", 128);
    if (is_silu && grp == 128 && r2d_contig(q) && r2d_contig(sc) && (!yb || r2d_contig(yb))) {
        GatedOut gout{};
        gout.q = (uint8_t*)q->data;
        gout.sc = (float*)sc->data;
        gout.yb = yb ? (uint16_t*)yb->data : nullptr;
        gout.yb_ld = (uint32_t)(N / 2);
        gout.q_ld = (uint32_t)(N / 2);
        gout.s_ld = (uint32_t)(N / 256);
        bool fused_done = false;
        int rc = iqr_launch(&g, stream, &gout, &fused_done);
        if (rc != RAD_OK) return rc;
        if (fused_done) return RAD_OK;
    } else {
        int rc = iqr_launch(&g, stream);
        if (rc != RAD_OK) return rc;
    }
    RadTensor u[4] = { y, *q, *sc, RadTensor{} };
    if (yb) u[3] = *yb;
    RadArgs h = *a;
    h.t = u;
    h.n_t = yb ? 4 : 3;
    h.scratch = nullptr;
    h.scratch_bytes = 0;
    return r2d_rad_gated_had_quant_i8g(&h, stream);
}

}  // namespace

extern "C" int r2d_rad_gemm_iqr_gated(const RadArgs* a, RadStream s) { return gated_launch(a, s); }
extern "C" int64_t r2d_rad_gemm_iqr_scratch(const RadArgs* a);
extern "C" int64_t r2d_rad_gemm_iqr_gated_scratch(const RadArgs* a) {
    const long long M = r2d_geti_or(a, "M", 0), N = r2d_geti_or(a, "N", 0);
    if (M < 1 || N < 2) return 0;
    return (int64_t)align256(M * N * 2) + r2d_rad_gemm_iqr_scratch(a);
}
extern "C" int r2d_rad_gemm_iqr_m64(const RadArgs* a, RadStream s) { return iqr_launch(a, s); }
extern "C" int r2d_rad_gemm_iqr_multi(const RadArgs* a, RadStream s) { return multi_launch(a, s); }
extern "C" int r2d_rad_gemm_iqr_tiled(const RadArgs* a, RadStream s) { return iqr_launch(a, s); }
extern "C" int64_t r2d_rad_gemm_iqr_scratch(const RadArgs* a) {
    const long long M = r2d_geti_or(a, "M", 0);
    const long long N = r2d_geti_or(a, "N", 0);
    const long long K = r2d_geti_or(a, "K", 0);
    if (M < 64 || N < 128 || (N % 128) || K < kFK || (K % kFK)) return 0;
    const size_t w_need = std::min((size_t)N * (size_t)K, (size_t)(64ull << 20));
    const uint32_t ns_max = (uint32_t)std::min<size_t>((size_t)N, (w_need / (size_t)K) & ~127ull);
    const uint32_t sk = iqr_pf_sk((uint32_t)M, ns_max, (uint32_t)(K / kBlock));
    const size_t p_need = sk > 1u ? (size_t)sk * (size_t)M * (size_t)ns_max * sizeof(float) : 0u;
    return (int64_t)(align256((long long)w_need) + align256((long long)p_need));
}
