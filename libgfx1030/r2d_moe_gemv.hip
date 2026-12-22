/* moe_gemm_w4a8i8's single-row-run decode form for the w4nl64a8i8h plane: a GEMV.
 *
 * At decode every expert's run is a row or a few (a row a token, T <= 4 top_k here), so the
 * (run tile, column group) WMMA form of r2d_moe_gemm_q.hip stages a 16-row tile for one live
 * row. Here a block is (128 output columns, first sorted row of an expert's run): eight waves,
 * a wave a 16-column tile walking K a 128-wide block at a time with the next block's codes and
 * scales in flight. Lane l holds K 4l..4l+3 of each of the tile's sixteen rows: its nibbles
 * become f16 levels by a byte permute of the w4nl table and dot the run's activation (staged in
 * LDS once a block) by v_dot2_f32_f16; the sixteen columns' sums close by halving across the
 * lanes, a 64-wide scale group's apart from the other's.
 *
 * Every level is a multiple of 1/8 and every code |a| <= 127, so a scale group's sum is exact in
 * f32 whatever the order. The WMMA form stages the operands at 2^-8 each (kMoeF16Fix); here the
 * product is taken at 1 and scaled by 2^-16, and folded as that form folds (raw * ws per group,
 * summed, times the activation's scale, added in K order). On a Flash-Next layer at one token
 * the two agree in all but one of 23 040 outputs, which differs by one bf16 ulp. */
#include "r2d.h"
#include "r2d_args.h"
#include "r2d_chain.h"
#include "r2d_common.h"
#include "r2d_emit.h"
#include "r2d_fp8_wmma.h"
#include "r2d_wmma.h"

#include <hip/hip_runtime.h>
#include <cstdint>
#include <cstring>

namespace {

constexpr uint32_t kWave = 32, kWaves = 8, kRows = 4, kMaxK = 4096;

struct Route {
    const int8_t* A;
    const float* As;
    const int32_t* sorted;
    const int32_t* off;
    uint16_t* Y;
    uint32_t T, N, n_expert, top_k, a_ld, as_ld, y_ld, a_group, a_sorted, parts, cshift, agsh;
};
/* One class of experts: entry e of the weight and scale tables (a pointer array where the
 * stride is 0, else a stacked plane), `w_ld` bytes a weight row, `s_ld` an E4M3 scale a row and
 * 64 of K. */
struct Cls {
    const void* const* w;
    const void* const* s;
    uint64_t w_s0, s_s0;
    uint32_t n, k, w_ld, s_ld;
};
/* The w4nl magnitudes as f16: high bytes in v[0..1], low bytes in v[2..3], a nibble's low three
 * bits the index and its bit 3 the sign. */
struct Lv { uint32_t v[4]; };

__device__ __forceinline__ const uint8_t* tab_at(const void* const* t, uint64_t s0, uint32_t i) {
    return s0 == 0 ? (const uint8_t*)t[i] : (const uint8_t*)t + (size_t)i * s0;
}
/* Field by field: indexing a Cls[4] by the expert's class would put all four in scratch. */
__device__ __forceinline__ Cls pick(const Cls& c0, const Cls& c1, const Cls& c2, const Cls& c3,
                                    uint32_t ex, uint32_t cshift) {
    const uint32_t cls = ex & ((1u << cshift) - 1u);
    Cls c;
    c.w    = cls == 0u ? c0.w    : cls == 1u ? c1.w    : cls == 2u ? c2.w    : c3.w;
    c.s    = cls == 0u ? c0.s    : cls == 1u ? c1.s    : cls == 2u ? c2.s    : c3.s;
    c.w_s0 = cls == 0u ? c0.w_s0 : cls == 1u ? c1.w_s0 : cls == 2u ? c2.w_s0 : c3.w_s0;
    c.s_s0 = cls == 0u ? c0.s_s0 : cls == 1u ? c1.s_s0 : cls == 2u ? c2.s_s0 : c3.s_s0;
    c.n    = cls == 0u ? c0.n    : cls == 1u ? c1.n    : cls == 2u ? c2.n    : c3.n;
    c.k    = cls == 0u ? c0.k    : cls == 1u ? c1.k    : cls == 2u ? c2.k    : c3.k;
    c.w_ld = cls == 0u ? c0.w_ld : cls == 1u ? c1.w_ld : cls == 2u ? c2.w_ld : c3.w_ld;
    c.s_ld = cls == 0u ? c0.s_ld : cls == 1u ? c1.s_ld : cls == 2u ? c2.s_ld : c3.s_ld;
    return c;
}
__device__ __forceinline__ uint32_t expert_of(const int32_t* off, uint32_t n_expert, uint32_t i) {
    uint32_t lo = 0, hi = n_expert;
    while (hi - lo > 1u) {
        const uint32_t mid = (lo + hi) / 2u;
        if ((uint32_t)off[mid] <= i) lo = mid; else hi = mid;
    }
    return lo;
}

/* The lane-xor exchange in registers: DPP within a row of 16, permlanex16 across the rows. */
template <uint32_t M>
__device__ __forceinline__ float xor_lane(float x) {
    const int i = __float_as_int(x);
    if constexpr (M == 16u)
        return __int_as_float(__builtin_amdgcn_permlanex16(i, i, 0x76543210u, 0xFEDCBA98u, false, false));
    else
        return __int_as_float(__builtin_amdgcn_update_dpp(i, i, 0x160 | (int)M, 0xF, 0xF, false));
}
/* Halve the lanes' N values by xor mask M: each lane keeps the half its bit M selects. */
template <uint32_t N, uint32_t M>
__device__ __forceinline__ void halve(float (&v)[16], uint32_t lane) {
    const bool hi = (lane & M) != 0u;
#pragma unroll
    for (uint32_t i = 0; i < N / 2u; ++i) {
        const float a = v[i], b = v[i + N / 2u];
        v[i] = (hi ? b : a) + xor_lane<M>(hi ? a : b);
    }
}

template <uint32_t M>
__device__ __forceinline__ int32_t xor_lane_i32(int32_t x) {
    if constexpr (M == 16u)
        return __builtin_amdgcn_permlanex16(x, x, 0x76543210u, 0xFEDCBA98u, false, false);
    else
        return __builtin_amdgcn_update_dpp(x, x, 0x160 | (int)M, 0xF, 0xF, false);
}
template <uint32_t N, uint32_t M>
__device__ __forceinline__ void halve_i32(int32_t (&v)[16], uint32_t lane) {
    const bool hi = (lane & M) != 0u;
#pragma unroll
    for (uint32_t i = 0; i < N / 2u; ++i) {
        const int32_t a = v[i], b = v[i + N / 2u];
        v[i] = (hi ? b : a) + xor_lane_i32<M>(hi ? a : b);
    }
}

typedef _Float16 h2 __attribute__((ext_vector_type(2)));

__device__ __forceinline__ void levels(uint32_t nib, const Lv& t, h2& l01, h2& l23) {
    const uint32_t m = nib & 0x07070707u;
    const uint32_t hb = __builtin_amdgcn_perm(t.v[1], t.v[0], m) | ((nib << 4) & 0x80808080u);
    const uint32_t lb = __builtin_amdgcn_perm(t.v[3], t.v[2], m);
    l01 = __builtin_bit_cast(h2, __builtin_amdgcn_perm(hb, lb, 0x05010400u));
    l23 = __builtin_bit_cast(h2, __builtin_amdgcn_perm(hb, lb, 0x07030602u));
}

/* Shared GEMV prologue: locates the expert run, fast-skips narrow-class padding blocks,
 * stages the run's int8 activations and scales into LDS, and returns true if this wave is live. */
__device__ __forceinline__ bool moe_gemv_prologue(
    const Route& R, const Cls& c0, const Cls& c1, const Cls& c2, const Cls& c3,
    int8_t* sa, float* ss, uint32_t& y, uint32_t& n0, uint32_t& ex, uint32_t& cnt,
    Cls& c, uint32_t& wn0, uint32_t& nsc, int32_t (&srow)[kRows]) {
    const uint32_t tid = threadIdx.x, lane = tid & (kWave - 1u);
    y = blockIdx.y;
    n0 = blockIdx.x * (16u * kWaves) + (tid / kWave) * 16u;
    if (y < (uint32_t)R.off[0]) return false;
    const uint32_t live = (uint32_t)R.off[R.n_expert];
    if (y >= live) {
        if (y == live && n0 < R.N)
            for (uint32_t i = live + (lane >> 4); i < R.T; i += 2u) R.Y[(size_t)i * R.y_ld + n0 + (lane & 15u)] = 0;
        return false;
    }
    ex = (uint32_t)__builtin_amdgcn_readfirstlane((int)expert_of(R.off, R.n_expert, y));
    const uint32_t r0 = (uint32_t)__builtin_amdgcn_readfirstlane(R.off[ex]);
    const uint32_t r1 = (uint32_t)__builtin_amdgcn_readfirstlane(R.off[ex + 1u]);
    if (((y - r0) & (kRows - 1u)) != 0u) return false;
    const uint32_t rem = r1 - y;
    cnt = rem < kRows ? rem : kRows;
    c = pick(c0, c1, c2, c3, ex, R.cshift);
    const uint32_t fy = R.N / R.parts, fc = c.n / R.parts;
    const uint32_t bn0 = blockIdx.x * (16u * kWaves);
    if (bn0 < R.N && (bn0 % fy) >= fc && (bn0 % fy) + 16u * kWaves <= fy) {
        if (n0 < R.N)
            for (uint32_t i = y + (lane >> 4); i < y + cnt; i += 2u)
                R.Y[(size_t)i * R.y_ld + n0 + (lane & 15u)] = 0;
        return false;
    }
#pragma unroll
    for (uint32_t r = 0; r < kRows; ++r) {
        if (r < cnt) {
            const int32_t f = R.sorted[y + r];
            srow[r] = (f < 0) ? -1 : (R.a_sorted ? (int32_t)(y + r) : (int32_t)((uint32_t)f / R.top_k));
        } else {
            srow[r] = -1;
        }
    }
    const uint32_t K = c.k;
    nsc = (K + R.a_group - 1u) >> R.agsh >> 7;
    for (uint32_t i = tid; i < cnt * (K / 16u); i += kWaves * kWave) {
        const uint32_t r = i / (K / 16u), o = i % (K / 16u);
        const int32_t sr = srow[r];
        uint4 v = make_uint4(0u, 0u, 0u, 0u);
        if (sr >= 0)
            v = *(const uint4*)(R.A + (size_t)sr * R.a_ld + o * 16u);
        *(uint4*)(sa + r * K + o * 16u) = v;
    }
    for (uint32_t i = tid; i < cnt * nsc; i += kWaves * kWave) {
        const uint32_t r = i / nsc, j = i % nsc;
        const int32_t sr = srow[r];
        ss[i] = sr >= 0 ? R.As[(size_t)sr * R.as_ld + j] : 0.f;
    }
    __syncthreads();
    if (n0 >= R.N) return false;
    const uint32_t part = n0 / fy, j0 = n0 - part * fy;
    if (j0 >= fc) {
        for (uint32_t i = y + (lane >> 4); i < y + cnt; i += 2u) R.Y[(size_t)i * R.y_ld + n0 + (lane & 15u)] = 0;
        return false;
    }
    wn0 = part * fc + j0;
    return true;
}

/* Block (x, y): columns 128x.., sorted row y, which serves only where it opens its expert's
 * run; the block at y == live zeroes the rows past the live ones. */
__device__ __forceinline__ void w4nl_gemv_body(const Route& R, const Cls& c0, const Cls& c1,
                                               const Cls& c2, const Cls& c3, const Lv& lv) {
    __shared__ __attribute__((aligned(16))) int8_t sa[kRows * kMaxK];
    __shared__ float ss[kRows * (kMaxK / 128)];
    uint32_t y, n0, ex, cnt, wn0, nsc;
    Cls c;
    int32_t srow[kRows];
    if (!moe_gemv_prologue(R, c0, c1, c2, c3, sa, ss, y, n0, ex, cnt, c, wn0, nsc, srow)) return;
    const uint32_t lane = threadIdx.x & (kWave - 1u), K = c.k;
    /* After four halving steps lanes 0-15 hold the first scale group's sums and lane l, l ^ 16
     * one column's pair. */
    const uint32_t col = ((lane >> 3) & 1u) * 8u + ((lane >> 2) & 1u) * 4u + ((lane >> 1) & 1u) * 2u + (lane & 1u);
    const uint8_t* w = tab_at(c.w, c.w_s0, ex >> R.cshift);
    const uint8_t* s = tab_at(c.s, c.s_s0, ex >> R.cshift);
    const uint8_t* wl = w + (size_t)wn0 * c.w_ld + (lane >> 1) * 4u;
    const uint8_t* sl = s + (size_t)(wn0 + col) * c.s_ld;
    const uint32_t nkb = K / 128u;
    auto fetch = [&](uint32_t kb, uint32_t (&d)[16]) {
#pragma unroll
        for (uint32_t q = 0; q < 16; ++q) d[q] = *(const uint32_t*)(wl + (size_t)q * c.w_ld + kb * 64u);
    };
    /* the scales' E4M3 times kW4G64Scale * kMoeF16Fix (2^-13 * 2^16), as the WMMA form folds */
    auto scale = [&](uint32_t kb, float& w0, float& w1) {
        w0 = r2d_fp8::e4m3(sl[2u * kb]) * 8.0f;
        w1 = r2d_fp8::e4m3(sl[2u * kb + 1u]) * 8.0f;
    };
    float acc[kRows];
#pragma unroll
    for (uint32_t r = 0; r < kRows; ++r) acc[r] = 0.f;
    uint32_t cur[16];
    fetch(0, cur);
    float ws0, ws1;
    scale(0, ws0, ws1);
    for (uint32_t kb = 0; kb < nkb; ++kb) {
        uint32_t nxt[16];
        float wn0s = 0.f, wn1s = 0.f;
        if (kb + 1u < nkb) {
            fetch(kb + 1u, nxt);
            scale(kb + 1u, wn0s, wn1s);
        }
        h2 l01[16], l23[16];
#pragma unroll
        for (uint32_t q = 0; q < 16; ++q)
            levels((lane & 1u) ? (cur[q] >> 4) & 0x0F0F0F0Fu : cur[q] & 0x0F0F0F0Fu, lv, l01[q], l23[q]);
#pragma unroll
        for (uint32_t r = 0; r < kRows; ++r) {
            if (srow[r] < 0) continue;
            const int32_t av = *(const int32_t*)(sa + r * K + kb * 128u + 4u * lane);
            const h2 a01 = { (_Float16)(float)((av << 24) >> 24), (_Float16)(float)((av << 16) >> 24) };
            const h2 a23 = { (_Float16)(float)((av << 8) >> 24), (_Float16)(float)(av >> 24) };
            float v[16];
#pragma unroll
            for (uint32_t q = 0; q < 16; ++q)
                v[q] = __builtin_amdgcn_fdot2(l23[q], a23, __builtin_amdgcn_fdot2(l01[q], a01, 0.0f, false), false);
            halve<16, 8>(v, lane); halve<8, 4>(v, lane); halve<4, 2>(v, lane); halve<2, 1>(v, lane);
            const float o = xor_lane<16>(v[0]);
            const float raw0 = ((lane & 16u) ? o : v[0]) * 0x1p-16f, raw1 = ((lane & 16u) ? v[0] : o) * 0x1p-16f;
            float t = raw0 * ws0;
            t += raw1 * ws1;
            acc[r] += t * ss[r * nsc + (kb >> R.agsh)];
        }
        if (kb + 1u < nkb) {
#pragma unroll
            for (uint32_t q = 0; q < 16; ++q) cur[q] = nxt[q];
            ws0 = wn0s;
            ws1 = wn1s;
        }
    }
    if (lane >= 16u) return;
#pragma unroll
    for (uint32_t r = 0; r < kRows; ++r)
        if (r < cnt) R.Y[(size_t)(y + r) * R.y_ld + n0 + col] = r2d::f32_to_bf16(acc[r]);
}

/* Native v_dot4_i32_i8 GEMV for i8a8 / i8a8h: 32 lanes x 4 bytes = 128-wide K block per pass. */
__device__ __forceinline__ void i8a8_gemv_body(const Route& R, const Cls& c0, const Cls& c1,
                                               const Cls& c2, const Cls& c3) {
    __shared__ __attribute__((aligned(16))) int8_t sa[kRows * kMaxK];
    __shared__ float ss[kRows * (kMaxK / 128)];
    uint32_t y, n0, ex, cnt, wn0, nsc;
    Cls c;
    int32_t srow[kRows];
    if (!moe_gemv_prologue(R, c0, c1, c2, c3, sa, ss, y, n0, ex, cnt, c, wn0, nsc, srow)) return;
    const uint32_t lane = threadIdx.x & (kWave - 1u), K = c.k, col = lane & 15u;
    const uint8_t* w = tab_at(c.w, c.w_s0, ex >> R.cshift);
    const uint16_t* s = (const uint16_t*)tab_at(c.s, c.s_s0, ex >> R.cshift);
    const uint8_t* wl = w + (size_t)wn0 * c.w_ld + lane * 4u;
    const uint16_t* sl = s + (size_t)(wn0 + col) * c.s_ld;
    const uint32_t nkb = K / 128u;
    auto fetch = [&](uint32_t kb, uint32_t (&d)[16]) {
#pragma unroll
        for (uint32_t q = 0; q < 16; ++q) d[q] = *(const uint32_t*)(wl + (size_t)q * c.w_ld + kb * 128u);
    };
    float acc[kRows];
#pragma unroll
    for (uint32_t r = 0; r < kRows; ++r) acc[r] = 0.f;
    uint32_t cur[16];
    fetch(0, cur);
    float ws = r2d_fp8::bscale(sl[0]);
    for (uint32_t kb = 0; kb < nkb; ++kb) {
        uint32_t nxt[16];
        float wn = 0.f;
        if (kb + 1u < nkb) {
            fetch(kb + 1u, nxt);
            wn = r2d_fp8::bscale(sl[kb + 1u]);
        }
#pragma unroll
        for (uint32_t r = 0; r < kRows; ++r) {
            if (srow[r] < 0) continue;
            const int32_t av = *(const int32_t*)(sa + r * K + kb * 128u + 4u * lane);
            int32_t v[16];
#pragma unroll
            for (uint32_t q = 0; q < 16; ++q) v[q] = r2d_sdot4((int)cur[q], av, 0);
            halve_i32<16, 8>(v, lane); halve_i32<8, 4>(v, lane); halve_i32<4, 2>(v, lane); halve_i32<2, 1>(v, lane);
            const int32_t sum = v[0] + xor_lane_i32<16>(v[0]);
            acc[r] += (float)sum * ws * ss[r * nsc + (kb >> R.agsh)];
        }
        if (kb + 1u < nkb) {
#pragma unroll
            for (uint32_t q = 0; q < 16; ++q) cur[q] = nxt[q];
            ws = wn;
        }
    }
    if (lane >= 16u) return;
#pragma unroll
    for (uint32_t r = 0; r < kRows; ++r)
        if (r < cnt) R.Y[(size_t)(y + r) * R.y_ld + n0 + col] = r2d::f32_to_bf16(acc[r]);
}

template <class CH>
__global__ __launch_bounds__(kWaves * kWave) void moe_w4nl_gemv_kernel(
    Route R, Cls c0, Cls c1, Cls c2, Cls c3, Lv lv) {
    if (CH::on) r2d_chain_wait();
    w4nl_gemv_body(R, c0, c1, c2, c3, lv);
    if (CH::on) r2d_chain_done();
}

template <class CH>
__global__ __launch_bounds__(kWaves * kWave) void moe_i8a8_gemv_kernel(
    Route R, Cls c0, Cls c1, Cls c2, Cls c3) {
    if (CH::on) r2d_chain_wait();
    i8a8_gemv_body(R, c0, c1, c2, c3);
    if (CH::on) r2d_chain_done();
}

/* A weight-table operand: rank 3 [entries, rows, cols]; `bits` the element width. */
int tab_of(const RadTensor* t, uint32_t dtype, int bits, long long cnt, long long rows, long long cols,
           const void* const** tp, uint64_t* s0, long long* ld) {
    if (!t || t->rank != 3) return RAD_E_UNSUPPORTED;
    if (cnt > 0 && !t->data) return RAD_E_UNSUPPORTED;
    if (t->dtype != dtype) return RAD_E_UNSUPPORTED;
    if (t->shape[0] < cnt || t->shape[1] < rows || t->shape[2] < cols) return RAD_E_UNSUPPORTED;
    if (t->stride[2] != 1) return RAD_E_UNSUPPORTED;
    *tp = (const void* const*)t->data;
    *s0 = (uint64_t)((t->stride[0] * (int64_t)bits) / 8);
    *ld = t->stride[1];
    return RAD_OK;
}

/* The f16 magnitudes of the w4nl table (r2d_args.h's kW4nlTable, its second half the first
 * negated), each a multiple of 1/8 so that the sums stay exact. */
bool lv_of(Lv* out) {
    Lv t{};
    for (int i = 0; i < 8; ++i) {
        const float m = kW4nlTable[i];
        if (kW4nlTable[i + 8] != -m || !(m > 0.0f) || m * 8.0f != (float)(int)(m * 8.0f)) return false;
        const _Float16 h = (_Float16)m;
        if ((float)h != m) return false;
        const uint16_t b = __builtin_bit_cast(uint16_t, h);
        t.v[i / 4] |= (uint32_t)(b >> 8) << (8 * (i % 4));
        t.v[2 + i / 4] |= (uint32_t)(b & 0xFFu) << (8 * (i % 4));
    }
    *out = t;
    return true;
}

}  // namespace

/* Shared host setup for the GEMV decode forms (w4nl64a8i8h and i8a8/i8a8h, 2 or 4 classes). */
static int moe_gemv_setup(const RadArgs* a, int ncls, bool is_i8, Route* R, Cls (&cl)[4]) {
    if (ncls != 2 && ncls != 4) return RAD_E_UNSUPPORTED;
    const RadTensor *A = r2d_opt(a, 0), *As = r2d_opt(a, 1), *sorted = r2d_opt(a, 4),
                    *off = r2d_opt(a, 5), *Y = r2d_opt(a, ncls == 4 ? 12 : 8);
    const RadTensor* Wc[4]  = { r2d_opt(a, 2), r2d_opt(a, 6),
                                ncls == 4 ? r2d_opt(a, 8) : nullptr,
                                ncls == 4 ? r2d_opt(a, 10) : nullptr };
    const RadTensor* Wsc[4] = { r2d_opt(a, 3), r2d_opt(a, 7),
                                ncls == 4 ? r2d_opt(a, 9) : nullptr,
                                ncls == 4 ? r2d_opt(a, 11) : nullptr };
    if (!A || !As || !sorted || !off || !Y) return RAD_E_UNSUPPORTED;
    for (int q = 0; q < ncls; ++q)
        if (!Wc[q] || !Wsc[q]) return RAD_E_UNSUPPORTED;
    static const char* const kNk[4][2] = { { "N", "K" }, { "N_1", "K_1" }, { "N_2", "K_2" }, { "N_3", "K_3" } };
    long long Nc[4]{}, Kc[4]{};
    Nc[0] = r2d_geti_or(a, "N", 0);
    Kc[0] = r2d_geti_or(a, "K", 0);
    for (int q = 1; q < ncls; ++q) {
        Nc[q] = r2d_geti_or(a, ncls == 4 ? kNk[q][0] : "N_odd", Nc[0]);
        Kc[q] = r2d_geti_or(a, ncls == 4 ? kNk[q][1] : "K_odd", Kc[0]);
    }
    const long long parts = r2d_geti_or(a, "parts", 1);
    const long long n_expert = r2d_geti_or(a, "n_expert", 0), top_k = r2d_geti_or(a, "top_k", 0);
    const long long a_group = r2d_geti_or(a, "a_group", 128);
    if (parts <= 0 || r2d_geti_or(a, "group", 128) != 128) return RAD_E_UNSUPPORTED;
    if (n_expert <= 0 || top_k <= 0 || (a_group != 128 && a_group != 256)) return RAD_E_UNSUPPORTED;
    long long N = 0, K = 0;
    for (int q = 0; q < ncls; ++q) {
        if (Nc[q] <= 0 || Kc[q] <= 0 || Nc[q] % (16 * parts) || Kc[q] % 128 || Kc[q] % a_group)
            return RAD_E_UNSUPPORTED;
        N = Nc[q] > N ? Nc[q] : N;
        K = Kc[q] > K ? Kc[q] : K;
    }
    if (N % parts || K > (long long)kMaxK) return RAD_E_UNSUPPORTED;
    if (A->dtype != (uint32_t)RAD_I8 || As->dtype != (uint32_t)RAD_F32 || Y->dtype != (uint32_t)RAD_BF16 ||
        sorted->dtype != (uint32_t)RAD_I32 || off->dtype != (uint32_t)RAD_I32)
        return RAD_E_UNSUPPORTED;
    long long T = 0, M = 0, Ms = 0;
    const long long y_ld = r2d_rows_pitch(Y, N, &T);
    const long long a_ld = r2d_rows_pitch(A, K, &M);
    const long long as_ld = r2d_rows_pitch(As, K / a_group, &Ms);
    if (y_ld < 0 || T <= 0 || a_ld < 0 || a_ld % 16 || M <= 0 || as_ld < 0 || Ms < M) return RAD_E_UNSUPPORTED;
    /* every expert's run is processed in chunks of kRows rows; allow up to 2*T <= 3*n_expert */
    if (2 * T > 3 * n_expert && T > (long long)kRows * top_k) return RAD_E_UNSUPPORTED;
    if (r2d_numel(sorted) < T || r2d_numel(off) < n_expert + 1) return RAD_E_UNSUPPORTED;
    const char* ord = r2d_gets(a, "a_order");
    const bool a_sorted = ord && !std::strcmp(ord, "sorted");
    if (ord && !a_sorted && std::strcmp(ord, "token")) return RAD_E_UNSUPPORTED;
    if (M < (a_sorted ? T : (T + top_k - 1) / top_k) || !r2d_aligned(A->data, 16)) return RAD_E_UNSUPPORTED;
    for (int q = 0; q < ncls; ++q) {
        const long long cnt = (n_expert + ncls - 1 - q) / ncls;
        long long wld = 0, sld = 0;
        if (is_i8) {
            if (tab_of(Wc[q], (uint32_t)RAD_I8, 8, cnt, Nc[q], Kc[q], &cl[q].w, &cl[q].w_s0, &wld) != RAD_OK ||
                tab_of(Wsc[q], (uint32_t)RAD_BF16, 16, cnt, Nc[q], Kc[q] / 128, &cl[q].s, &cl[q].s_s0, &sld) != RAD_OK ||
                wld % 4)
                return RAD_E_UNSUPPORTED;
            cl[q].w_ld = (uint32_t)wld;
            cl[q].s_ld = (uint32_t)sld;
        } else {
            if (tab_of(Wc[q], (uint32_t)R2D_DT_MOEW4, 4, cnt, Nc[q], Kc[q], &cl[q].w, &cl[q].w_s0, &wld) != RAD_OK ||
                tab_of(Wsc[q], (uint32_t)RAD_F8E4M3, 8, cnt, Nc[q], Kc[q] / 64, &cl[q].s, &cl[q].s_s0, &sld) != RAD_OK ||
                wld % 2)
                return RAD_E_UNSUPPORTED;
            cl[q].w_ld = (uint32_t)(wld / 2);
            cl[q].s_ld = (uint32_t)(Kc[q] / 64);
        }
        cl[q].n = (uint32_t)Nc[q];
        cl[q].k = (uint32_t)Kc[q];
    }
    R->A = (const int8_t*)A->data;
    R->As = (const float*)As->data;
    R->sorted = (const int32_t*)sorted->data;
    R->off = (const int32_t*)off->data;
    R->Y = (uint16_t*)Y->data;
    R->T = (uint32_t)T;
    R->N = (uint32_t)N;
    R->n_expert = (uint32_t)n_expert;
    R->top_k = (uint32_t)top_k;
    R->a_ld = (uint32_t)a_ld;
    R->as_ld = (uint32_t)as_ld;
    R->y_ld = (uint32_t)y_ld;
    R->a_group = (uint32_t)a_group;
    R->a_sorted = a_sorted ? 1u : 0u;
    R->parts = (uint32_t)parts;
    R->cshift = (ncls == 4) ? 2u : 1u;
    R->agsh = (a_group == 256) ? 1u : 0u;
    return RAD_OK;
}

int r2d_moe_w4nl_gemv(const RadArgs* a, RadStream stream, bool chain, int ncls) {
    const char* wdt = r2d_gets(a, "dtype");
    if (!wdt || std::strcmp(wdt, "w4nl64a8i8h")) return RAD_E_UNSUPPORTED;
    Lv lv;
    if (!lv_of(&lv)) return RAD_E_UNSUPPORTED;
    Route R{};
    Cls cl[4]{};
    const int s = moe_gemv_setup(a, ncls, false, &R, cl);
    if (s != RAD_OK) return s;
    const dim3 grid((unsigned)((R.N + 16 * kWaves - 1) / (16 * kWaves)), (unsigned)R.T), block(kWaves * kWave);
    const int rc = chain ? R2D_EMIT(stream, moe_w4nl_gemv_kernel<r4dchain>, grid, block, 0, R, cl[0], cl[1], cl[2], cl[3], lv)
                         : R2D_EMIT(stream, moe_w4nl_gemv_kernel<R2dUnchained>, grid, block, 0, R, cl[0], cl[1], cl[2], cl[3], lv);
    if (rc != RAD_OK) return rc;
    return hipGetLastError() == hipSuccess ? RAD_OK : R2D_NO(RAD_E_DEVICE);
}

int r2d_moe_i8a8_gemv(const RadArgs* a, RadStream stream, bool chain, int ncls) {
    const char* wdt = r2d_gets(a, "dtype");
    if (!wdt || (std::strcmp(wdt, "i8a8") && std::strcmp(wdt, "i8a8h"))) return RAD_E_UNSUPPORTED;
    Route R{};
    Cls cl[4]{};
    const int s = moe_gemv_setup(a, ncls, true, &R, cl);
    if (s != RAD_OK) return s;
    const dim3 grid((unsigned)((R.N + 16 * kWaves - 1) / (16 * kWaves)), (unsigned)R.T), block(kWaves * kWave);
    const int rc = chain ? R2D_EMIT(stream, moe_i8a8_gemv_kernel<r4dchain>, grid, block, 0, R, cl[0], cl[1], cl[2], cl[3])
                         : R2D_EMIT(stream, moe_i8a8_gemv_kernel<R2dUnchained>, grid, block, 0, R, cl[0], cl[1], cl[2], cl[3]);
    if (rc != RAD_OK) return rc;
    return hipGetLastError() == hipSuccess ? RAD_OK : R2D_NO(RAD_E_DEVICE);
}
