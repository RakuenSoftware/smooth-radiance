// SPDX-License-Identifier: Apache-2.0
/* cdna_moe_q.hip -- Wave64 native `moe_gemm_q` kernels for AMD CDNA1/2/3 (gfx908/gfx90a/gfx942).
 *
 * Serves grouped quantised MoE GEMM across:
 *   - fp8a8 / fp8a8f32 : FP8 E4M3 activations (f32 scale per 128 K) x FP8 E4M3 weights
 *                        (bf16/f16/f32 scale per 128x128 block) -> bf16 y
 *   - mxfp8a8          : FP8 E4M3 activations (f32 or e8m0 scale per 32/128 K) x FP8 E4M3 weights
 *                        (e8m0 scale per 32 K) -> bf16 y
 *   - mxfp4a8          : FP8 E4M3 activations (f32 or e8m0 scale per 32/128 K) x FP4 E2M1 weights
 *                        (e8m0 scale per 32 K) -> bf16 y
 *   - i8a8 / i8a8h     : INT8 activations (f32 scale per 128/256 K) x INT8 weights
 *                        (bf16/f16/f32 scale per (row, 128 K)) -> bf16 y
 *
 * Supports both pointer-table (`stride[0] == 0`) and stacked 3D expert tensors, parity even/odd
 * tables (W0/WS0, W1/WS1), `a_order` in {"token", "sorted"}, and requires zero scratch memory.
 *
 * Grid: 4 wave64s (256 threads) per block, 1 wave64 per output row n = blockIdx.x * 4 + warp,
 * blockIdx.y = expert e. Inactive experts exit on the first instruction. Each active wave loads
 * weight row n once per pass of up to 8 sorted activation rows, accumulating in FP32 with
 * Wave64 butterfly reduction (`wave_sum`).
 */
#include "cdna_plugin.h"
#include "cdna_common.h"
#include "cdna_codecs.h"
#include "cdna_args.h"

#include <cstdint>
#include <cstring>

namespace {

enum CdnaMoeQKind : int {
    MOE_FP8A8   = 0,
    MOE_MXFP8A8 = 1,
    MOE_MXFP4A8 = 2,
    MOE_I8A8    = 3,
};

struct MoeTab {
    const uint8_t*       base;
    const uint8_t* const* tab;
    int64_t              exp_stride; /* bytes between stacked experts (0 if tab != nullptr) */
    int64_t              row_stride; /* bytes between rows inside one expert */
    int64_t              N;
    int64_t              K;
};

__device__ __forceinline__ const uint8_t* moe_tab_ptr(const MoeTab& t, int h) {
    return t.tab ? t.tab[h] : (t.base + (size_t)h * (size_t)t.exp_stride);
}

__device__ __forceinline__ float load_scale_val(const uint8_t* base, int64_t idx, int sdt) {
    if (sdt == 0) return bf16_to_f32(((const uint16_t*)base)[idx]);
    if (sdt == 1) return f16_to_f32(((const uint16_t*)base)[idx]);
    if (sdt == 2) return ((const float*)base)[idx];
    /* sdt == 3: OCP E8M0 */
    const uint8_t e = base[idx];
    if (e == 0xffu) return __uint_as_float(0x7fc00000u);
    if (e == 0x00u) return __uint_as_float(0x00400000u);
    return __uint_as_float((uint32_t)e << 23);
}

__device__ __forceinline__ float decode_fp4_e2m1(uint8_t nib) {
    static constexpr float kLut[16] = {
         0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
        -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f,
    };
    return kLut[nib & 0x0fu];
}

template <int KIND, bool A_SORTED>
__global__ void __launch_bounds__(256)
cdna_moe_q_kernel(const uint8_t* __restrict__ A, const uint8_t* __restrict__ AS,
                  int as_is_e8, int a_group, int64_t a_ld, int64_t as_ld, int64_t a_rows,
                  MoeTab w0, MoeTab s0, int sdt0,
                  MoeTab w1, MoeTab s1, int sdt1,
                  const int32_t* __restrict__ sorted_tok,
                  const int32_t* __restrict__ expert_off,
                  int top_k, uint16_t* __restrict__ Y, int64_t y_ld, int64_t N_out) {
    const int e = (int)blockIdx.y;
    const int row_start = expert_off[e];
    const int row_end   = expert_off[e + 1];
    if (row_start >= row_end) return;

    const int warp = (int)threadIdx.x >> 6;  /* 0..3 */
    const int lane = (int)threadIdx.x & 63;
    const int n = (int)blockIdx.x * 4 + warp;

    const bool odd = (e & 1) != 0;
    const int  h   = e >> 1;
    const MoeTab wt = odd ? w1 : w0;
    const MoeTab st = odd ? s1 : s0;
    const int   sdt = odd ? sdt1 : sdt0;

    if (n >= N_out) return;
    if (n >= wt.N) {
        if (lane == 0) {
            for (int r = row_start; r < row_end; ++r)
                Y[(int64_t)r * y_ld + n] = 0u;
        }
        return;
    }

    const uint8_t* w_exp = moe_tab_ptr(wt, h);
    const uint8_t* s_exp = moe_tab_ptr(st, h);
    const int64_t  K     = wt.K;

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

        if constexpr (KIND == MOE_FP8A8) {
            const uint8_t* wrow = w_exp + (size_t)n * (size_t)wt.row_stride;
            const uint8_t* srow = s_exp + (size_t)(n >> 7) * (size_t)st.row_stride;
            const int nkb = (int)(K >> 7);
            for (int b = 0; b < nkb; ++b) {
                const float sw = load_scale_val(srow, b, sdt);
                const int k0 = (b << 7) + lane * 2;
                const float wv0 = e4m3_to_f32(wrow[k0]);
                const float wv1 = e4m3_to_f32(wrow[k0 + 1]);
                for (int i = 0; i < cnt; ++i) {
                    if (arow[i] < 0) continue;
                    const uint8_t* ap = A + arow[i] * a_ld + k0;
                    const float sa = ((const float*)AS)[arow[i] * as_ld + b];
                    const float d = e4m3_to_f32(ap[0]) * wv0 + e4m3_to_f32(ap[1]) * wv1;
                    acc[i] += d * (sw * sa);
                }
            }
        } else if constexpr (KIND == MOE_MXFP8A8) {
            const uint8_t* wrow = w_exp + (size_t)n * (size_t)wt.row_stride;
            const uint8_t* srow = s_exp + (size_t)n * (size_t)st.row_stride;
            const int n_mx = (int)(K >> 5);
            for (int u = lane; u < n_mx; u += 64) {
                const float sw = load_scale_val(srow, u, 3);
                const int k0 = u << 5;
                const int ag_idx = (a_group == 32) ? u : (u >> 2);
                const uint8_t* wp = wrow + k0;
                float wv[32];
                #pragma unroll
                for (int j = 0; j < 32; ++j) wv[j] = e4m3_to_f32(wp[j]);
                for (int i = 0; i < cnt; ++i) {
                    if (arow[i] < 0) continue;
                    const uint8_t* ap = A + arow[i] * a_ld + k0;
                    const float sa = as_is_e8
                        ? load_scale_val(AS + arow[i] * as_ld, ag_idx, 3)
                        : ((const float*)AS)[arow[i] * as_ld + ag_idx];
                    float s = 0.0f;
                    #pragma unroll
                    for (int j = 0; j < 32; ++j) s += e4m3_to_f32(ap[j]) * wv[j];
                    acc[i] += s * (sw * sa);
                }
            }
        } else if constexpr (KIND == MOE_MXFP4A8) {
            const uint8_t* wrow = w_exp + (size_t)n * (size_t)wt.row_stride;
            const uint8_t* srow = s_exp + (size_t)n * (size_t)st.row_stride;
            const int n_mx = (int)(K >> 5);
            for (int u = lane; u < n_mx; u += 64) {
                const float sw = load_scale_val(srow, u, 3);
                const int k0 = u << 5;
                const int ag_idx = (a_group == 32) ? u : (u >> 2);
                const uint8_t* wp = wrow + (u << 4);
                float wv[32];
                #pragma unroll
                for (int j = 0; j < 16; ++j) {
                    const uint8_t pk = wp[j];
                    wv[2 * j]     = decode_fp4_e2m1(pk & 0x0fu);
                    wv[2 * j + 1] = decode_fp4_e2m1(pk >> 4);
                }
                for (int i = 0; i < cnt; ++i) {
                    if (arow[i] < 0) continue;
                    const uint8_t* ap = A + arow[i] * a_ld + k0;
                    const float sa = as_is_e8
                        ? load_scale_val(AS + arow[i] * as_ld, ag_idx, 3)
                        : ((const float*)AS)[arow[i] * as_ld + ag_idx];
                    float s = 0.0f;
                    #pragma unroll
                    for (int j = 0; j < 32; ++j) s += e4m3_to_f32(ap[j]) * wv[j];
                    acc[i] += s * (sw * sa);
                }
            }
        } else { /* MOE_I8A8 */
            const int8_t*  wrow = (const int8_t*)(w_exp + (size_t)n * (size_t)wt.row_stride);
            const uint8_t* srow = s_exp + (size_t)n * (size_t)st.row_stride;
            const int nkb = (int)(K >> 7);
            const int ag_shift = (a_group == 256) ? 1 : 0;
            for (int b = 0; b < nkb; ++b) {
                const float sw = load_scale_val(srow, b, sdt);
                const int k0 = (b << 7) + lane * 2;
                const int32_t w0v = (int32_t)wrow[k0];
                const int32_t w1v = (int32_t)wrow[k0 + 1];
                for (int i = 0; i < cnt; ++i) {
                    if (arow[i] < 0) continue;
                    const int8_t* ap = (const int8_t*)(A + arow[i] * a_ld + k0);
                    const float sa = ((const float*)AS)[arow[i] * as_ld + (b >> ag_shift)];
                    const int32_t d = (int32_t)ap[0] * w0v + (int32_t)ap[1] * w1v;
                    acc[i] += (float)d * (sw * sa);
                }
            }
        }

        for (int i = 0; i < cnt; ++i) {
            const float sum = wave_sum(acc[i]);
            if (lane == 0) {
                Y[(int64_t)(r0 + i) * y_ld + n] = (arow[i] >= 0) ? f32_to_bf16(sum) : 0u;
            }
        }
    }
}

int parse_scale_dt(const RadTensor* t, int* sdt_out, int* elem_bytes_out) {
    if (!t) return RAD_E_INVAL;
    if (t->dtype == RAD_BF16) { *sdt_out = 0; *elem_bytes_out = 2; return RAD_OK; }
    if (t->dtype == RAD_F16)  { *sdt_out = 1; *elem_bytes_out = 2; return RAD_OK; }
    if (t->dtype == RAD_F32)  { *sdt_out = 2; *elem_bytes_out = 4; return RAD_OK; }
    if (t->dtype == RAD_E8M0 || t->dtype == RAD_U8) { *sdt_out = 3; *elem_bytes_out = 1; return RAD_OK; }
    return RAD_E_DTYPE;
}

int build_moe_tab(const RadTensor* t, int elem_bytes, int64_t n_exp, int64_t rows, int64_t cols,
                  bool is_4bit, MoeTab* out) {
    if (!t || !t->data) return RAD_E_INVAL;
    const int64_t row_bytes = is_4bit ? ((cols + 1) / 2) : (cols * elem_bytes);
    out->N = rows;
    out->K = cols;
    if (t->rank == 3 && t->stride[0] == 0) {
        out->base       = nullptr;
        out->tab        = (const uint8_t* const*)t->data;
        out->exp_stride = 0;
        out->row_stride = row_bytes;
        return RAD_OK;
    }
    if (t->rank == 3) {
        if (t->shape[0] < n_exp || t->shape[1] < rows) return RAD_E_SHAPE;
        const int64_t rs = is_4bit
            ? (t->dtype == RAD_FP4E2M1 ? (t->stride[1] / 2) : t->stride[1])
            : (t->stride[1] * elem_bytes);
        const int64_t es = is_4bit
            ? (t->dtype == RAD_FP4E2M1 ? (t->stride[0] / 2) : t->stride[0])
            : (t->stride[0] * elem_bytes);
        out->base       = (const uint8_t*)t->data;
        out->tab        = nullptr;
        out->row_stride = (rs >= row_bytes) ? rs : row_bytes;
        out->exp_stride = (es >= rows * out->row_stride) ? es : (rows * out->row_stride);
        return RAD_OK;
    }
    return RAD_E_SHAPE;
}

int cdna_moe_q_dispatch(const RadArgs* a, RadStream stream, int kind) {
    if (!a || a->n_t < 9) return RAD_E_INVAL;
    const RadTensor* A   = cdna_opt(a, 0);
    const RadTensor* AS  = cdna_opt(a, 1);
    const RadTensor* W0  = cdna_opt(a, 2);
    const RadTensor* WS0 = cdna_opt(a, 3);
    const RadTensor* ST  = cdna_opt(a, 4);
    const RadTensor* OF  = cdna_opt(a, 5);
    const RadTensor* W1  = cdna_opt(a, 6);
    const RadTensor* WS1 = cdna_opt(a, 7);
    const RadTensor* Y   = cdna_opt(a, 8);
    if (!A || !AS || !W0 || !WS0 || !ST || !OF || !Y) return RAD_E_INVAL;
    if (!A->data || !AS->data || !W0->data || !WS0->data || !ST->data || !OF->data || !Y->data)
        return RAD_E_INVAL;
    if (ST->dtype != RAD_I32 || OF->dtype != RAD_I32 || Y->dtype != RAD_BF16) return RAD_E_DTYPE;

    const bool as_is_e8 = (kind == MOE_MXFP8A8 || kind == MOE_MXFP4A8) &&
                          (AS->dtype == RAD_E8M0 || AS->dtype == RAD_U8);
    if (AS->dtype != RAD_F32 && !as_is_e8) return RAD_E_DTYPE;

    if (kind == MOE_FP8A8 || kind == MOE_MXFP8A8) {
        if (A->dtype != RAD_F8E4M3 || (W0->dtype != RAD_F8E4M3 && W0->dtype != RAD_U8))
            return RAD_E_DTYPE;
    } else if (kind == MOE_MXFP4A8) {
        if (A->dtype != RAD_F8E4M3 || (W0->dtype != RAD_FP4E2M1 && W0->dtype != RAD_U8))
            return RAD_E_DTYPE;
    } else {
        if (A->dtype != RAD_I8 || W0->dtype != RAD_I8) return RAD_E_DTYPE;
    }

    const char* ord = cdna_gets(a, "a_order");
    const bool a_sorted = ord && std::strcmp(ord, "sorted") == 0;
    if (ord && !a_sorted && std::strcmp(ord, "token") != 0) return RAD_E_UNSUPPORTED;

    const int64_t N_even = cdna_geti_or(a, "N", W0->rank >= 3 ? W0->shape[1] : 0);
    const int64_t K_even = cdna_geti_or(a, "K", W0->rank >= 3 ? W0->shape[2] : 0);
    const int64_t N_odd  = cdna_geti_or(a, "N_odd", N_even);
    const int64_t K_odd  = cdna_geti_or(a, "K_odd", K_even);
    const int64_t ne     = cdna_geti_or(a, "n_expert", 0);
    const int64_t top_k  = cdna_geti_or(a, "top_k", 0);
    int64_t a_group      = cdna_geti_or(a, "a_group", 128);
    if (N_even < 1 || N_odd < 1 || K_even < 128 || K_odd < 128 ||
        (K_even % 128) != 0 || (K_odd % 128) != 0 || ne < 1 || ne > 65536 || top_k < 1)
        return RAD_E_SHAPE;

    const int64_t N_out = (N_even > N_odd) ? N_even : N_odd;
    const int64_t K_max = (K_even > K_odd) ? K_even : K_odd;
    if ((kind == MOE_MXFP8A8 || kind == MOE_MXFP4A8) && AS->rank >= 2 &&
        AS->shape[AS->rank - 1] == K_max / 32) {
        a_group = 32;
    }
    if (kind == MOE_I8A8 && a_group != 128 && a_group != 256) return RAD_E_SHAPE;
    if (kind == MOE_I8A8 && a_group == 256 && ((K_even % 256) != 0 || (K_odd % 256) != 0))
        return RAD_E_SHAPE;

    const int64_t T = Y->rank >= 2 ? Y->shape[0] : 0;
    const int64_t a_rows = A->rank >= 2 ? A->shape[0] : 0;
    const int64_t y_ld = (Y->rank >= 2 && Y->stride[0] > 0) ? Y->stride[0] : N_out;
    const int64_t a_ld = (A->rank >= 2 && A->stride[0] > 0) ? A->stride[0] : K_max;
    const int64_t as_ld = (AS->rank >= 2 && AS->stride[0] > 0) ? AS->stride[0] : (K_max / a_group);
    if (T < 1 || a_rows < 1 || y_ld < N_out || a_ld < K_max || as_ld < K_max / a_group)
        return RAD_E_SHAPE;

    const int64_t n_even = (ne + 1) / 2;
    const int64_t n_odd  = ne / 2;

    MoeTab w0{}, s0{}, w1{}, s1{};
    int sdt0 = 0, eb0 = 1, sdt1 = 0, eb1 = 1;
    int rc = parse_scale_dt(WS0, &sdt0, &eb0);
    if (rc != RAD_OK) return rc;
    const bool is_4bit = (kind == MOE_MXFP4A8);
    const int64_t s_rows_e = (kind == MOE_FP8A8) ? ((N_even + 127) / 128) : N_even;
    const int64_t s_cols_e = (kind == MOE_MXFP8A8 || kind == MOE_MXFP4A8) ? (K_even / 32) : (K_even / 128);
    rc = build_moe_tab(W0, 1, n_even, N_even, K_even, is_4bit, &w0);
    if (rc != RAD_OK) return rc;
    rc = build_moe_tab(WS0, eb0, n_even, s_rows_e, s_cols_e, false, &s0);
    if (rc != RAD_OK) return rc;

    if (n_odd > 0) {
        if (!W1 || !WS1 || !W1->data || !WS1->data) return RAD_E_INVAL;
        rc = parse_scale_dt(WS1, &sdt1, &eb1);
        if (rc != RAD_OK) return rc;
        const int64_t s_rows_o = (kind == MOE_FP8A8) ? ((N_odd + 127) / 128) : N_odd;
        const int64_t s_cols_o = (kind == MOE_MXFP8A8 || kind == MOE_MXFP4A8) ? (K_odd / 32) : (K_odd / 128);
        rc = build_moe_tab(W1, 1, n_odd, N_odd, K_odd, is_4bit, &w1);
        if (rc != RAD_OK) return rc;
        rc = build_moe_tab(WS1, eb1, n_odd, s_rows_o, s_cols_o, false, &s1);
        if (rc != RAD_OK) return rc;
    } else {
        w1 = w0; s1 = s0; sdt1 = sdt0;
    }

    const dim3 grid((unsigned)((N_out + 3) / 4), (unsigned)ne, 1u);
    const hipStream_t hs = (hipStream_t)stream;

#define LAUNCH_MOE(KND) \
    do { \
        if (a_sorted) { \
            cdna_moe_q_kernel<KND, true><<<grid, 256, 0, hs>>>( \
                (const uint8_t*)A->data, (const uint8_t*)AS->data, as_is_e8 ? 1 : 0, (int)a_group, \
                a_ld, as_ld, a_rows, w0, s0, sdt0, w1, s1, sdt1, \
                (const int32_t*)ST->data, (const int32_t*)OF->data, (int)top_k, \
                (uint16_t*)Y->data, y_ld, N_out); \
        } else { \
            cdna_moe_q_kernel<KND, false><<<grid, 256, 0, hs>>>( \
                (const uint8_t*)A->data, (const uint8_t*)AS->data, as_is_e8 ? 1 : 0, (int)a_group, \
                a_ld, as_ld, a_rows, w0, s0, sdt0, w1, s1, sdt1, \
                (const int32_t*)ST->data, (const int32_t*)OF->data, (int)top_k, \
                (uint16_t*)Y->data, y_ld, N_out); \
        } \
    } while (0)

    if (kind == MOE_FP8A8)        LAUNCH_MOE(MOE_FP8A8);
    else if (kind == MOE_MXFP8A8) LAUNCH_MOE(MOE_MXFP8A8);
    else if (kind == MOE_MXFP4A8) LAUNCH_MOE(MOE_MXFP4A8);
    else                          LAUNCH_MOE(MOE_I8A8);
#undef LAUNCH_MOE

    return hipGetLastError() == hipSuccess ? RAD_OK : RAD_E_DEVICE;
}

}  // namespace

extern "C" int cdna_rad_moe_gemm_fp8a8(const RadArgs* a, RadStream s) {
    return cdna_moe_q_dispatch(a, s, MOE_FP8A8);
}

extern "C" int cdna_rad_moe_gemm_mxfp8a8(const RadArgs* a, RadStream s) {
    return cdna_moe_q_dispatch(a, s, MOE_MXFP8A8);
}

extern "C" int cdna_rad_moe_gemm_mxfp4a8(const RadArgs* a, RadStream s) {
    return cdna_moe_q_dispatch(a, s, MOE_MXFP4A8);
}

extern "C" int cdna_rad_moe_gemm_i8a8(const RadArgs* a, RadStream s) {
    return cdna_moe_q_dispatch(a, s, MOE_I8A8);
}
