// SPDX-License-Identifier: Apache-2.0
/* gen_lora_shrink.hip -- lora_shrink, hardware-neutral:
 *
 *     t[m, j] = (r_scale[s, j] *) sum_k x(m, k) * A[s, j, k]      s = slot[m] in [0, S)
 *
 * Matches libref/ref_lora.cpp semantics across bf16/f16/f32/fp8_e4m3/fp8_e5m2/i8 activations,
 * optional per-row/per-group f32 a_scale, and optional f32 r_scale. Base rows (slot outside
 * [0, S)) are never written.
 */
#include <hip/hip_runtime.h>

#include <cstdint>
#include <cstring>

#include "gen_common.h"
#include "rad_host_common.h"

#pragma clang fp contract(off)

namespace gen_lora_sh {

enum { kBF16 = 0, kF16 = 1, kF32 = 2, kE4M3 = 3, kE5M2 = 4, kI8 = 5 };
enum { kWave = 32, kThreads = 256, kWaves = kThreads / kWave };

struct ShrinkArgs {
    const void*     x;      long long x_rs, x_cs;
    const float*    xs;     long long xs_rs, xs_cs; int xs_grp; int xs_per_row;
    const int32_t*  slot;   long long slot_st;
    const uint16_t* la;     long long la_s0, la_s1, la_s2;
    const float*    rs;     long long rs_rs, rs_cs;
    float*          t;      long long t_rs, t_cs;
    long long       M, K;
    int             R, S;
};

__device__ inline float h2f(uint16_t h) {
    const unsigned s = (unsigned)(h >> 15) << 31;
    const unsigned e = ((unsigned)h >> 10) & 0x1fu;
    unsigned m = (unsigned)h & 0x3ffu, u;
    if (e == 0u) {
        if (m == 0u) {
            u = s;
        } else {
            int sh = 0;
            while (!(m & 0x400u)) { m <<= 1; ++sh; }
            m &= 0x3ffu;
            u = s | ((unsigned)(127 - 15 - sh + 1) << 23) | (m << 13);
        }
    } else if (e == 0x1fu) {
        u = s | 0x7f800000u | (m << 13);
    } else {
        u = s | ((e - 15u + 127u) << 23) | (m << 13);
    }
    return __uint_as_float(u);
}

__device__ inline float e5m2_to_f32(uint8_t b) {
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
__device__ inline float ld_x(const void* x, long long off) {
    if constexpr (XDT == kBF16)      return gen_bf2f(((const uint16_t*)x)[off]);
    else if constexpr (XDT == kF16)  return h2f(((const uint16_t*)x)[off]);
    else if constexpr (XDT == kF32)  return ((const float*)x)[off];
    else if constexpr (XDT == kE4M3) return gen_e4m3_to_f32(((const uint8_t*)x)[off]);
    else if constexpr (XDT == kE5M2) return e5m2_to_f32(((const uint8_t*)x)[off]);
    else                             return (float)((const int8_t*)x)[off];
}

/* One 32-lane warp computes one output element (m, j) with fixed xor butterfly reduction. */
template <int XDT>
__global__ __launch_bounds__(kThreads) void shrink_kernel(ShrinkArgs A) {
    const long long unit = (long long)blockIdx.x * kWaves + (long long)(threadIdx.x / kWave);
    const int lane = (int)(threadIdx.x & (kWave - 1));
    if (unit >= A.M * A.R) return;
    const long long m = unit / A.R;
    const int j = (int)(unit - m * A.R);
    const int s = A.slot[m * A.slot_st];
    if (s < 0 || s >= A.S) return;

    const long long x0 = m * A.x_rs;
    const uint16_t* arow = A.la + (long long)s * A.la_s0 + (long long)j * A.la_s1;
    const float* xs_row = A.xs ? (A.xs + m * A.xs_rs) : nullptr;

    float acc = 0.0f;
    for (long long k = lane; k < A.K; k += kWave) {
        float xv = ld_x<XDT>(A.x, x0 + k * A.x_cs);
        if (xs_row) {
            const long long g = A.xs_per_row ? 0 : (k / A.xs_grp);
            xv = xv * xs_row[g * A.xs_cs];
        }
        acc += xv * gen_bf2f(arow[k * A.la_s2]);
    }
    acc = gen_wave_sum32(acc);
    if (lane == 0) {
        if (A.rs) acc *= A.rs[(long long)s * A.rs_rs + (long long)j * A.rs_cs];
        A.t[m * A.t_rs + (long long)j * A.t_cs] = acc;
    }
}

const RadTensor* present(const RadArgs* a, int i) {
    const RadTensor* t = gen_opt(a, i);
    return t && t->data && t->dtype != RAD_DT_INVALID ? t : nullptr;
}

void as_mat(const RadTensor* t, int64_t cols, long long* rs, long long* cs) {
    *rs = t->rank < 2 ? cols : rad_host::row_stride(t, cols);
    *cs = t->rank < 2 ? 1 : t->stride[t->rank - 1];
}

bool slot_stride(const RadTensor* t, long long* st) {
    if (t->rank == 1) { *st = t->stride[0]; return true; }
    long long acc = 1;
    for (int i = (int)t->rank - 1; i >= 0; --i) {
        if (t->shape[i] != 1 && t->stride[i] != acc) return false;
        acc *= t->shape[i];
    }
    *st = 1;
    return true;
}

}  // namespace gen_lora_sh

/* operands: a, a_scale?, slot, lora_a, t, r_scale? */
extern "C" int gen_rad_lora_shrink(const RadArgs* a, RadStream stream) {
    using namespace gen_lora_sh;
    if (!a || a->n_t < 5) return GEN_NO(RAD_E_INVAL);
    const RadTensor *X  = present(a, 0);
    const RadTensor *XS = present(a, 1);
    const RadTensor *SL = present(a, 2);
    const RadTensor *LA = present(a, 3);
    const RadTensor *T  = present(a, 4);
    const RadTensor *RS = a->n_t >= 6 ? present(a, 5) : nullptr;
    if (!X || !SL || !LA || !T) return GEN_NO(RAD_E_INVAL);

    const long long K = gen_geti_or(a, "K", 0);
    const long long R = gen_geti_or(a, "R", 0);
    const long long S = gen_geti_or(a, "S", 0);
    if (K <= 0 || R <= 0 || S <= 0 || R > (1 << 16) || S > (1 << 20)) return GEN_NO(RAD_E_SHAPE);

    int xdt;
    bool coded = false;
    switch (X->dtype) {
        case RAD_BF16:   xdt = kBF16; break;
        case RAD_F16:    xdt = kF16;  break;
        case RAD_F32:    xdt = kF32;  break;
        case RAD_F8E4M3: xdt = kE4M3; coded = true; break;
        case RAD_F8E5M2: xdt = kE5M2; coded = true; break;
        case RAD_I8:     xdt = kI8;   coded = true; break;
        default:         return GEN_NO(RAD_E_DTYPE);
    }
    if (coded && !XS) return GEN_NO(RAD_E_INVAL);
    if (T->dtype != RAD_F32 || LA->dtype != RAD_BF16 || SL->dtype != RAD_I32)
        return GEN_NO(RAD_E_DTYPE);
    if (XS && XS->dtype != RAD_F32) return GEN_NO(RAD_E_DTYPE);
    if (RS && RS->dtype != RAD_F32) return GEN_NO(RAD_E_DTYPE);

    const long long M = rad_host::band_rows(rad_host::numel(T) / R, gen_geti_or(a, "M", 0));
    if (M <= 0) return GEN_NO(RAD_E_SHAPE);
    if (rad_host::numel(X) < M * K || rad_host::numel(SL) < M ||
        rad_host::numel(LA) < S * R * K || M > 0x7fffffff)
        return GEN_NO(RAD_E_SHAPE);
    if (RS && rad_host::numel(RS) < S * R) return GEN_NO(RAD_E_SHAPE);

    ShrinkArgs P{};
    P.x = X->data;
    as_mat(X, K, &P.x_rs, &P.x_cs);
    if (XS) {
        const long long nxs = rad_host::numel(XS);
        const long long ng = (XS->rank >= 2) ? XS->shape[XS->rank - 1] : (nxs / M);
        if (ng <= 0 || nxs < M * ng) return GEN_NO(RAD_E_SHAPE);
        const long long gp = gen_geti_or(a, "group", 0);
        const long long grp = (ng == 1) ? K : ((K + ng - 1) / ng);
        if (gp > 0 && (K + gp - 1) / gp != ng) return GEN_NO(RAD_E_SHAPE);
        P.xs = (const float*)XS->data;
        as_mat(XS, ng, &P.xs_rs, &P.xs_cs);
        P.xs_grp = (int)grp;
        P.xs_per_row = (ng == 1) ? 1 : 0;
    }
    P.slot = (const int32_t*)SL->data;
    if (!slot_stride(SL, &P.slot_st)) return GEN_NO(RAD_E_STRIDE);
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
    as_mat(T, R, &P.t_rs, &P.t_cs);
    P.M = M; P.K = K; P.R = (int)R; P.S = (int)S;

    const long long units = M * R;
    const long long blocks = (units + kWaves - 1) / kWaves;
    if (blocks > 0x7fffffff) return GEN_NO(RAD_E_SHAPE);
    const dim3 grid((unsigned)blocks);
    hipStream_t s = (hipStream_t)stream;
    switch (xdt) {
        case kBF16: GEN_KLAUNCH(GEN_KNAME(shrink_kernel<kBF16>), grid, dim3(kThreads), s, P); break;
        case kF16:  GEN_KLAUNCH(GEN_KNAME(shrink_kernel<kF16>),  grid, dim3(kThreads), s, P); break;
        case kF32:  GEN_KLAUNCH(GEN_KNAME(shrink_kernel<kF32>),  grid, dim3(kThreads), s, P); break;
        case kE4M3: GEN_KLAUNCH(GEN_KNAME(shrink_kernel<kE4M3>), grid, dim3(kThreads), s, P); break;
        case kE5M2: GEN_KLAUNCH(GEN_KNAME(shrink_kernel<kE5M2>), grid, dim3(kThreads), s, P); break;
        default:    GEN_KLAUNCH(GEN_KNAME(shrink_kernel<kI8>),   grid, dim3(kThreads), s, P); break;
    }
    return hipGetLastError() == hipSuccess ? RAD_OK : GEN_NO(RAD_E_DEVICE);
}
