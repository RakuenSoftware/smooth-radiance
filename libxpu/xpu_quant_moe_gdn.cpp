// SPDX-License-Identifier: Apache-2.0
/* libxpu/xpu_quant_moe_gdn.cpp -- FP8/I8/Hadamard activation quantizers, MoE GEMM/scatter/gather,
 * and Gated DeltaNet (GDN kkt_solve, chunk_scan, recurrent_update) on Intel XPU SYCL. */
#include "xpu_common.h"
#include "xpu_plugin.h"

#include <cmath>
#include <cstdint>
#include <cstring>

namespace {

using namespace xpu;

constexpr int kGdnK    = 128;
constexpr int kGdnV    = 128;
constexpr int kGdnC    = 64;
constexpr int kRecFstr = 648;
constexpr int kRecVb   = 512;
constexpr int kRecGb   = 640;
constexpr int kRecRec  = 16;
constexpr int kRecMark = 10368;

inline float fp8_scale_from_amax(float amax, int ue8m0) {
    float sc = amax > 0.0f ? (amax * (1.0f / 448.0f)) : 1.0f;
    if (ue8m0) {
        const uint32_t u = __builtin_bit_cast(uint32_t, sc);
        const uint32_t exp_up = ((u & 0x007fffffu) != 0u) ? ((u >> 23) + 1u) : (u >> 23);
        const uint32_t clamped = exp_up > 254u ? 254u : (exp_up < 1u ? 1u : exp_up);
        sc = __builtin_bit_cast(float, clamped << 23);
    }
    return sc;
}

inline float gdn_ld_f_or_bf(const void* p, int64_t idx, int is_bf16) {
    return is_bf16 ? bf2f(reinterpret_cast<const uint16_t*>(p)[idx])
                   : reinterpret_cast<const float*>(p)[idx];
}

template <int SDT>
inline float gdn_ld_st(const void* p, int64_t idx) {
    return SDT ? h2f(reinterpret_cast<const uint16_t*>(p)[idx])
               : reinterpret_cast<const float*>(p)[idx];
}

template <int SDT>
inline void gdn_st_st(void* p, int64_t idx, float v) {
    if constexpr (SDT) reinterpret_cast<uint16_t*>(p)[idx] = f2h(v);
    else               reinterpret_cast<float*>(p)[idx] = v;
}

/* 128-point unnormalized Walsh-Hadamard transform in SLM (matches libref had_i8g_row). */
inline void fwht128_slm(float* sBuf, int tid, sycl::group<1> grp) {
    for (int step = 1; step < 128; step <<= 1) {
        sycl::group_barrier(grp);
        const int partner = tid ^ step;
        const float a = sBuf[tid];
        const float b = sBuf[partner];
        sycl::group_barrier(grp);
        sBuf[tid] = (tid < partner) ? (a + b) : (b - a);
    }
    sycl::group_barrier(grp);
}

enum XpuMoeQ : int {
    XMQ_I8    = 0,
    XMQ_FP8   = 1,
    XMQ_MXFP4 = 2,
};

template <int MODE>
int launch_moe_gemm_q(const RadArgs* a, RadStream stream) {
    auto* q = stream_queue(stream);
    if (!q || !a || !a->t || a->n_t < 9) return RAD_E_INVAL;
    const RadTensor *A = opt(a, 0), *AS = opt(a, 1), *W0 = opt(a, 2),
                    *WS0 = opt(a, 3), *ST = opt(a, 4), *OFF = opt(a, 5),
                    *W1 = opt(a, 6), *WS1 = opt(a, 7), *Y = opt(a, 8);
    if (!A || !W0 || !ST || !OFF || !W1 || !Y) return RAD_E_INVAL;
    if (Y->dtype != RAD_BF16 || ST->dtype != RAD_I32 || OFF->dtype != RAD_I32) return RAD_E_DTYPE;

    const char* ord = gets(a, "a_order");
    const int sorted_a = (ord && std::strcmp(ord, "sorted") == 0) ? 1 : 0;
    const int64_t N0 = geti_or(a, "N", W0->rank >= 3 ? W0->shape[1] : 0);
    const int64_t K0 = geti_or(a, "K", W0->rank >= 3 ? W0->shape[2] : 0);
    const int64_t N1 = geti_or(a, "N_odd", N0);
    const int64_t K1 = geti_or(a, "K_odd", K0);
    const int64_t n_expert = geti_or(a, "n_expert", 0);
    const int64_t top_k = geti_or(a, "top_k", 1);
    const int64_t w_grp = geti_or(a, "group", MODE == XMQ_MXFP4 ? 32 : 128);
    const int64_t a_grp = geti_or(a, "a_group", w_grp);
    if (N0 <= 0 || K0 <= 0 || N1 <= 0 || K1 <= 0 || n_expert <= 0 || top_k <= 0 ||
        w_grp <= 0 || a_grp <= 0 || (K0 % w_grp) != 0 || (K1 % w_grp) != 0)
        return RAD_E_SHAPE;

    const int64_t N = N0 > N1 ? N0 : N1;
    const int64_t K = K0 > K1 ? K0 : K1;
    int64_t T = 0, AR = 0, Mas = 0;
    const int64_t y_ld = rows_pitch(Y, N, &T);
    const int64_t a_ld = rows_pitch(A, K, &AR);
    const int64_t as_ld = AS ? rows_pitch(AS, K / a_grp, &Mas) : (K / a_grp);
    if (y_ld < 0 || a_ld < 0 || as_ld < 0 || T <= 0 || AR <= 0) return RAD_E_STRIDE;

    const int64_t w0_rs = (MODE == XMQ_MXFP4) ? (K0 / 2) : (W0->rank >= 3 ? W0->stride[1] : K0);
    const int64_t w0_es = (W0->rank >= 3) ? W0->stride[0] : (N0 * w0_rs);
    const int64_t w1_rs = (MODE == XMQ_MXFP4) ? (K1 / 2) : (W1->rank >= 3 ? W1->stride[1] : K1);
    const int64_t w1_es = (W1->rank >= 3) ? W1->stride[0] : (N1 * w1_rs);
    const int64_t ws0_es = (WS0 && WS0->rank >= 3) ? WS0->stride[0] : (N0 * (K0 / w_grp));
    const int64_t ws0_rs = (WS0 && WS0->rank >= 3) ? WS0->stride[1] : (K0 / w_grp);
    const int64_t ws1_es = (WS1 && WS1->rank >= 3) ? WS1->stride[0] : (N1 * (K1 / w_grp));
    const int64_t ws1_rs = (WS1 && WS1->rank >= 3) ? WS1->stride[1] : (K1 / w_grp);
    const uint32_t a_dt = A->dtype;
    const uint32_t ws_dt = WS0 ? WS0->dtype : RAD_F32;

    const void *ap = A->data, *w0p = W0->data, *w1p = W1->data;
    const void *ws0p = WS0 ? WS0->data : nullptr, *ws1p = WS1 ? WS1->data : nullptr;
    const float* asp = AS ? reinterpret_cast<const float*>(AS->data) : nullptr;
    const auto* stp = reinterpret_cast<const int32_t*>(ST->data);
    const auto* offp = reinterpret_cast<const int32_t*>(OFF->data);
    auto* yp = reinterpret_cast<uint16_t*>(Y->data);

    constexpr int kGrp = 16;
    constexpr int kOutPerWg = 8;
    constexpr int kWg = kGrp * kOutPerWg;
    const int64_t total_out = T * N;
    const size_t nwg = (size_t)((total_out + kOutPerWg - 1) / kOutPerWg);
    try {
        q->submit([&](sycl::handler& h) {
            sycl::local_accessor<float, 1> smem(sycl::range<1>(kWg), h);
            h.parallel_for(sycl::nd_range<1>(nwg * kWg, kWg), [=](sycl::nd_item<1> it) {
                const int wg = (int)it.get_group_linear_id();
                const int lid = (int)it.get_local_linear_id();
                const int r_in_wg = lid / kGrp;
                const int lane = lid - r_in_wg * kGrp;
                const int64_t idx = (int64_t)wg * kOutPerWg + r_in_wg;
                float acc = 0.0f;
                int row = 0, n = 0;
                bool valid = false;
                if (idx < total_out) {
                    row = (int)(idx / N);
                    n = (int)(idx - (int64_t)row * N);
                    const int stv = stp[row];
                    if (stv >= 0) {
                        int lo = 0, hi = (int)n_expert;
                        while (lo + 1 < hi) {
                            const int mid = (lo + hi) >> 1;
                            if (offp[mid] <= row) lo = mid;
                            else hi = mid;
                        }
                        if (row >= offp[lo] && row < offp[lo + 1]) {
                            const int odd = lo & 1;
                            const int e_half = lo >> 1;
                            const int64_t Ne = odd ? N1 : N0;
                            const int64_t Ke = odd ? K1 : K0;
                            const int a_row = sorted_a ? row : (stv / (int)top_k);
                            if (n < Ne && a_row >= 0 && a_row < (int)AR) {
                                valid = true;
                                const void* wp = odd ? w1p : w0p;
                                const void* wsp = odd ? ws1p : ws0p;
                                const int64_t wes = odd ? w1_es : w0_es;
                                const int64_t wrs = odd ? w1_rs : w0_rs;
                                const int64_t wses = odd ? ws1_es : ws0_es;
                                const int64_t wsrs = odd ? ws1_rs : ws0_rs;
                                const int ng = (int)(Ke / w_grp);
                                const int64_t w_off = (int64_t)e_half * wes + (int64_t)n * wrs;
                                const int64_t ws_off = (int64_t)e_half * wses + (int64_t)n * wsrs;
                                if constexpr (MODE == XMQ_I8) {
                                    const auto* ar = reinterpret_cast<const int8_t*>(ap) + (int64_t)a_row * a_ld;
                                    const auto* br = reinterpret_cast<const int8_t*>(wp) + w_off;
                                    for (int g = 0; g < ng; ++g) {
                                        const int k0 = g * (int)w_grp;
                                        int32_t isum = 0;
                                        for (int i = lane; i < (int)w_grp; i += kGrp)
                                            isum += (int32_t)ar[k0 + i] * (int32_t)br[k0 + i];
                                        const float sca = asp ? asp[(int64_t)a_row * as_ld + (k0 / (int)a_grp)] : 1.0f;
                                        const float scb = wsp ? ld_scale_any(wsp, ws_off + g, ws_dt) : 1.0f;
                                        acc += (float)isum * (sca * scb);
                                    }
                                } else if constexpr (MODE == XMQ_FP8) {
                                    const auto* br = reinterpret_cast<const uint8_t*>(wp) + w_off;
                                    for (int g = 0; g < ng; ++g) {
                                        const int k0 = g * (int)w_grp;
                                        float fsum = 0.0f;
                                        if (a_dt == RAD_BF16) {
                                            const auto* ar = reinterpret_cast<const uint16_t*>(ap) + (int64_t)a_row * a_ld;
                                            for (int i = lane; i < (int)w_grp; i += kGrp)
                                                fsum += bf2f(ar[k0 + i]) * e4m3_to_f(br[k0 + i]);
                                        } else {
                                            const auto* ar = reinterpret_cast<const uint8_t*>(ap) + (int64_t)a_row * a_ld;
                                            for (int i = lane; i < (int)w_grp; i += kGrp)
                                                fsum += e4m3_to_f(ar[k0 + i]) * e4m3_to_f(br[k0 + i]);
                                        }
                                        const float sca = asp ? asp[(int64_t)a_row * as_ld + (k0 / (int)a_grp)] : 1.0f;
                                        const float scb = wsp ? ld_scale_any(wsp, ws_off + g, ws_dt) : 1.0f;
                                        acc += fsum * (sca * scb);
                                    }
                                } else {
                                    const auto* ar = reinterpret_cast<const uint8_t*>(ap) + (int64_t)a_row * a_ld;
                                    const auto* br = reinterpret_cast<const uint8_t*>(wp) + w_off;
                                    for (int g = 0; g < ng; ++g) {
                                        const int k0 = g * (int)w_grp;
                                        float fsum = 0.0f;
                                        for (int i = lane; i < (int)w_grp; i += kGrp) {
                                            const int k = k0 + i;
                                            const uint8_t pk = br[k >> 1];
                                            const uint8_t nib = (k & 1) ? (pk >> 4) : (pk & 0xfu);
                                            const float av = (a_dt == RAD_BF16)
                                                                 ? bf2f(reinterpret_cast<const uint16_t*>(ap)[(int64_t)a_row * a_ld + k])
                                                                 : e4m3_to_f(ar[k]);
                                            fsum += av * fp4_to_f(nib);
                                        }
                                        const float sca = asp ? asp[(int64_t)a_row * as_ld + (k0 / (int)a_grp)] : 1.0f;
                                        const float scb = wsp ? ld_scale_any(wsp, ws_off + g, ws_dt) : 1.0f;
                                        acc += fsum * (sca * scb);
                                    }
                                }
                            }
                        }
                    }
                }
                smem[lid] = acc;
                sycl::group_barrier(it.get_group());
                if (lane == 0 && idx < total_out) {
                    float sum = 0.0f;
                    if (valid) {
                        const int base = r_in_wg * kGrp;
                        for (int i = 0; i < kGrp; ++i) sum += smem[base + i];
                    }
                    yp[(int64_t)row * y_ld + n] = f2bf(sum);
                }
            });
        });
        return RAD_OK;
    } catch (...) {
        return RAD_E_DEVICE;
    }
}

}  // namespace

/* ================================================================== FP8 quantizers */
extern "C" int xpu_rad_quant_act_fp8(const RadArgs* a, RadStream stream) {
    auto* q = stream_queue(stream);
    const RadTensor *X = opt(a, 0), *Q = opt(a, 1), *S = opt(a, 2);
    if (!q || !X || !Q || !S) return RAD_E_INVAL;
    if (X->dtype != RAD_BF16 || Q->dtype != RAD_F8E4M3 || S->dtype != RAD_F32) return RAD_E_DTYPE;
    const int64_t n = geti_or(a, "n", X->shape[X->rank - 1]);
    const int64_t G = geti_or(a, "group", 128);
    const int ue8m0 = (int)geti_or(a, "ue8m0", 0);
    if (n <= 0 || G <= 0) return RAD_E_SHAPE;
    const int64_t nkb = (n + G - 1) / G;
    int64_t M = 0, Mq = 0, Ms = 0;
    const int64_t x_ld = rows_pitch(X, n, &M);
    const int64_t q_ld = rows_pitch(Q, n, &Mq);
    const int64_t s_ld = rows_pitch(S, nkb, &Ms);
    if (x_ld < 0 || q_ld < 0 || s_ld < 0 || M <= 0 || Mq < M || Ms < M) return RAD_E_STRIDE;

    const auto* xp = reinterpret_cast<const uint16_t*>(X->data);
    auto* qp = reinterpret_cast<uint8_t*>(Q->data);
    auto* sp = reinterpret_cast<float*>(S->data);
    constexpr int kWg = 64;
    const size_t nwg = (size_t)M * (size_t)nkb;
    try {
        q->submit([&](sycl::handler& h) {
            sycl::local_accessor<float, 1> sMax(sycl::range<1>(kWg), h);
            h.parallel_for(sycl::nd_range<1>(nwg * kWg, kWg), [=](sycl::nd_item<1> it) {
                const int bidx = (int)it.get_group_linear_id();
                const int tid = (int)it.get_local_linear_id();
                const int m = bidx / (int)nkb;
                const int kb = bidx - m * (int)nkb;
                const int k0 = kb * (int)G;
                const int len = (k0 + (int)G <= (int)n) ? (int)G : ((int)n - k0);
                float mx = 0.0f;
                for (int i = tid; i < len; i += kWg) {
                    const float v = sycl::fabs(bf2f(xp[(int64_t)m * x_ld + k0 + i]));
                    if (v > mx) mx = v;
                }
                sMax[tid] = mx;
                sycl::group_barrier(it.get_group());
                for (int s = kWg >> 1; s > 0; s >>= 1) {
                    if (tid < s && sMax[tid + s] > sMax[tid]) sMax[tid] = sMax[tid + s];
                    sycl::group_barrier(it.get_group());
                }
                const float sc = fp8_scale_from_amax(sMax[0], ue8m0);
                const float inv = 1.0f / sc;
                if (tid == 0) sp[(int64_t)m * s_ld + kb] = sc;
                for (int i = tid; i < len; i += kWg) {
                    const float v = bf2f(xp[(int64_t)m * x_ld + k0 + i]) * inv;
                    qp[(int64_t)m * q_ld + k0 + i] = f_to_e4m3(sycl::fmin(sycl::fmax(v, -448.0f), 448.0f));
                }
            });
        });
        return RAD_OK;
    } catch (...) {
        return RAD_E_DEVICE;
    }
}

extern "C" int xpu_rad_rmsnorm_quant_fp8(const RadArgs* a, RadStream stream) {
    auto* q = stream_queue(stream);
    if (!q || !a || a->n_t < 5) return RAD_E_INVAL;
    const RadTensor *X = opt(a, 0), *RES = opt(a, 1), *W = opt(a, 2),
                    *Q = opt(a, 3), *S = opt(a, 4), *OB = opt(a, 5);
    if (!X || !W || !Q || !S) return RAD_E_INVAL;
    if (X->dtype != RAD_BF16 || Q->dtype != RAD_F8E4M3 || S->dtype != RAD_F32) return RAD_E_DTYPE;
    if (RES && RES->dtype != RAD_BF16) return RAD_E_DTYPE;
    if (OB && OB->dtype != RAD_BF16) return RAD_E_DTYPE;
    const int64_t n = geti_or(a, "n", W->shape[W->rank - 1]);
    const int64_t G = geti_or(a, "group", 128);
    const int ue8m0 = (int)geti_or(a, "ue8m0", 0);
    const float eps = (float)getf_or(a, "eps", 1e-6);
    const float wadd = (float)getf_or(a, "wadd", 0.0);
    if (n <= 0 || G <= 0) return RAD_E_SHAPE;
    const int64_t nkb = (n + G - 1) / G;
    int64_t M = 0, Mr = 0, Mq = 0, Ms = 0, Mob = 0;
    const int64_t x_ld = rows_pitch(X, n, &M);
    const int64_t r_ld = RES ? rows_pitch(RES, n, &Mr) : 0;
    const int64_t q_ld = rows_pitch(Q, n, &Mq);
    const int64_t s_ld = rows_pitch(S, nkb, &Ms);
    const int64_t ob_ld = OB ? rows_pitch(OB, n, &Mob) : 0;
    if (x_ld < 0 || r_ld < 0 || q_ld < 0 || s_ld < 0 || ob_ld < 0 || M <= 0 ||
        (RES && Mr < M) || Mq < M || Ms < M || (OB && Mob < M)) return RAD_E_STRIDE;

    const bool wf32 = (W->dtype == RAD_F32);
    const auto* xp = reinterpret_cast<const uint16_t*>(X->data);
    auto* resp = RES ? reinterpret_cast<uint16_t*>(RES->data) : nullptr;
    const void* wp = W->data;
    auto* qp = reinterpret_cast<uint8_t*>(Q->data);
    auto* sp = reinterpret_cast<float*>(S->data);
    auto* obp = OB ? reinterpret_cast<uint16_t*>(OB->data) : nullptr;
    constexpr int kWg = 256;
    try {
        q->submit([&](sycl::handler& h) {
            sycl::local_accessor<float, 1> sRed(sycl::range<1>(kWg), h);
            h.parallel_for(sycl::nd_range<1>((size_t)M * kWg, kWg), [=](sycl::nd_item<1> it) {
                const int m = (int)it.get_group_linear_id();
                const int tid = (int)it.get_local_linear_id();
                float ss = 0.0f;
                for (int i = tid; i < (int)n; i += kWg) {
                    float v = bf2f(xp[(int64_t)m * x_ld + i]);
                    if (resp) {
                        const uint16_t sb = f2bf(v + bf2f(resp[(int64_t)m * r_ld + i]));
                        resp[(int64_t)m * r_ld + i] = sb;
                        v = bf2f(sb);
                    }
                    ss += v * v;
                }
                sRed[tid] = ss;
                sycl::group_barrier(it.get_group());
                for (int s = kWg >> 1; s > 0; s >>= 1) {
                    if (tid < s) sRed[tid] += sRed[tid + s];
                    sycl::group_barrier(it.get_group());
                }
                const float rsc = sycl::rsqrt(sRed[0] / (float)n + eps);
                sycl::group_barrier(it.get_group());
                for (int kb = 0; kb < (int)nkb; ++kb) {
                    const int k0 = kb * (int)G;
                    const int len = (k0 + (int)G <= (int)n) ? (int)G : ((int)n - k0);
                    float mx = 0.0f;
                    for (int i = tid; i < len; i += kWg) {
                        const int c = k0 + i;
                        const float srcv = resp ? bf2f(resp[(int64_t)m * r_ld + c])
                                                : bf2f(xp[(int64_t)m * x_ld + c]);
                        const float g = (wf32 ? reinterpret_cast<const float*>(wp)[c]
                                              : bf2f(reinterpret_cast<const uint16_t*>(wp)[c])) + wadd;
                        const uint16_t yb = f2bf((srcv * rsc) * g);
                        if (obp) obp[(int64_t)m * ob_ld + c] = yb;
                        const float yv = bf2f(yb);
                        if (sycl::fabs(yv) > mx) mx = sycl::fabs(yv);
                    }
                    sRed[tid] = mx;
                    sycl::group_barrier(it.get_group());
                    for (int s = kWg >> 1; s > 0; s >>= 1) {
                        if (tid < s && sRed[tid + s] > sRed[tid]) sRed[tid] = sRed[tid + s];
                        sycl::group_barrier(it.get_group());
                    }
                    const float sc = fp8_scale_from_amax(sRed[0], ue8m0);
                    const float inv = 1.0f / sc;
                    if (tid == 0) sp[(int64_t)m * s_ld + kb] = sc;
                    for (int i = tid; i < len; i += kWg) {
                        const int c = k0 + i;
                        const float srcv = resp ? bf2f(resp[(int64_t)m * r_ld + c])
                                                : bf2f(xp[(int64_t)m * x_ld + c]);
                        const float g = (wf32 ? reinterpret_cast<const float*>(wp)[c]
                                              : bf2f(reinterpret_cast<const uint16_t*>(wp)[c])) + wadd;
                        const float yv = bf2f(f2bf((srcv * rsc) * g)) * inv;
                        qp[(int64_t)m * q_ld + c] = f_to_e4m3(sycl::fmin(sycl::fmax(yv, -448.0f), 448.0f));
                    }
                    sycl::group_barrier(it.get_group());
                }
            });
        });
        return RAD_OK;
    } catch (...) {
        return RAD_E_DEVICE;
    }
}

extern "C" int xpu_rad_gated_quant_fp8(const RadArgs* a, RadStream stream) {
    auto* q = stream_queue(stream);
    if (!q || !a || a->n_t < 3) return RAD_E_INVAL;
    const RadTensor *GU = opt(a, 0), *Q = opt(a, 1), *S = opt(a, 2), *Y = opt(a, 3);
    if (!GU || !Q || !S) return RAD_E_INVAL;
    if (GU->dtype != RAD_BF16 || Q->dtype != RAD_F8E4M3 || S->dtype != RAD_F32) return RAD_E_DTYPE;
    if (Y && Y->dtype != RAD_BF16) return RAD_E_DTYPE;
    const int64_t n = geti_or(a, "n", Q->shape[Q->rank - 1]);
    const int64_t G = geti_or(a, "group", 128);
    const int ue8m0 = (int)geti_or(a, "ue8m0", 0);
    const float gcap = (float)getf_or(a, "gate_cap", 0.0);
    const float ucap = (float)getf_or(a, "up_cap", 0.0);
    const char* acts = gets(a, "act");
    int mode = 0;
    if (acts && *acts) {
        if (std::strcmp(acts, "silu") == 0) mode = 0;
        else if (std::strcmp(acts, "sigmoid") == 0) mode = 1;
        else if (std::strcmp(acts, "situ") == 0) mode = 2;
        else return RAD_E_UNSUPPORTED;
    }
    if (n <= 0 || G <= 0) return RAD_E_SHAPE;
    const int64_t nkb = (n + G - 1) / G;
    int64_t M = 0, My = 0, Mq = 0, Ms = 0;
    const int64_t gu_ld = rows_pitch(GU, 2 * n, &M);
    const int64_t y_ld = Y ? rows_pitch(Y, n, &My) : 0;
    const int64_t q_ld = rows_pitch(Q, n, &Mq);
    const int64_t s_ld = rows_pitch(S, nkb, &Ms);
    if (gu_ld < 0 || y_ld < 0 || q_ld < 0 || s_ld < 0 || M <= 0 || (Y && My < M) || Mq < M || Ms < M)
        return RAD_E_STRIDE;

    const auto* gup = reinterpret_cast<const uint16_t*>(GU->data);
    auto* yp = Y ? reinterpret_cast<uint16_t*>(Y->data) : nullptr;
    auto* qp = reinterpret_cast<uint8_t*>(Q->data);
    auto* sp = reinterpret_cast<float*>(S->data);
    constexpr int kWg = 64;
    const size_t nwg = (size_t)M * (size_t)nkb;
    try {
        q->submit([&](sycl::handler& h) {
            sycl::local_accessor<float, 1> sMax(sycl::range<1>(kWg), h);
            h.parallel_for(sycl::nd_range<1>(nwg * kWg, kWg), [=](sycl::nd_item<1> it) {
                const int bidx = (int)it.get_group_linear_id();
                const int tid = (int)it.get_local_linear_id();
                const int m = bidx / (int)nkb;
                const int kb = bidx - m * (int)nkb;
                const int k0 = kb * (int)G;
                const int len = (k0 + (int)G <= (int)n) ? (int)G : ((int)n - k0);
                auto eval_gu = [&](int c) -> float {
                    float g = bf2f(gup[(int64_t)m * gu_ld + c]);
                    float u = bf2f(gup[(int64_t)m * gu_ld + n + c]);
                    if (gcap > 0.0f) g = sycl::fmin(g, gcap);
                    if (ucap > 0.0f) u = sycl::fmin(sycl::fmax(u, -ucap), ucap);
                    float ga = 0.0f;
                    if (mode == 0) ga = act_silu(g);
                    else if (mode == 1) ga = act_sigmoid(g);
                    else ga = act_silu(g) * (u + 1.0f);
                    return (mode == 2) ? bf2f(f2bf(ga)) : bf2f(f2bf(bf2f(f2bf(ga)) * u));
                };
                float mx = 0.0f;
                for (int i = tid; i < len; i += kWg) {
                    const float v = eval_gu(k0 + i);
                    if (yp) yp[(int64_t)m * y_ld + k0 + i] = f2bf(v);
                    if (sycl::fabs(v) > mx) mx = sycl::fabs(v);
                }
                sMax[tid] = mx;
                sycl::group_barrier(it.get_group());
                for (int s = kWg >> 1; s > 0; s >>= 1) {
                    if (tid < s && sMax[tid + s] > sMax[tid]) sMax[tid] = sMax[tid + s];
                    sycl::group_barrier(it.get_group());
                }
                const float sc = fp8_scale_from_amax(sMax[0], ue8m0);
                const float inv = 1.0f / sc;
                if (tid == 0) sp[(int64_t)m * s_ld + kb] = sc;
                for (int i = tid; i < len; i += kWg) {
                    const float v = eval_gu(k0 + i) * inv;
                    qp[(int64_t)m * q_ld + k0 + i] = f_to_e4m3(sycl::fmin(sycl::fmax(v, -448.0f), 448.0f));
                }
            });
        });
        return RAD_OK;
    } catch (...) {
        return RAD_E_DEVICE;
    }
}

/* ================================================================== INT8 & Hadamard quantizers */
extern "C" int xpu_rad_quant_act_i8g(const RadArgs* a, RadStream stream) {
    auto* q = stream_queue(stream);
    const RadTensor *X = opt(a, 0), *Q = opt(a, 1), *S = opt(a, 2);
    if (!q || !X || !Q || !S) return RAD_E_INVAL;
    if (X->dtype != RAD_BF16 || Q->dtype != RAD_I8 || S->dtype != RAD_F32) return RAD_E_DTYPE;
    const int64_t n = geti_or(a, "n", X->shape[X->rank - 1]);
    const int64_t G = geti_or(a, "group", 128);
    if (n <= 0 || G <= 0 || (n % G) != 0) return RAD_E_SHAPE;
    const int64_t ng = n / G;
    int64_t M = 0, Mq = 0, Ms = 0;
    const int64_t x_ld = rows_pitch(X, n, &M);
    const int64_t q_ld = rows_pitch(Q, n, &Mq);
    const int64_t s_ld = rows_pitch(S, ng, &Ms);
    if (x_ld < 0 || q_ld < 0 || s_ld < 0 || M <= 0 || Mq < M || Ms < M) return RAD_E_STRIDE;

    const auto* xp = reinterpret_cast<const uint16_t*>(X->data);
    auto* qp = reinterpret_cast<int8_t*>(Q->data);
    auto* sp = reinterpret_cast<float*>(S->data);
    constexpr int kWg = 64;
    const size_t nwg = (size_t)M * (size_t)ng;
    try {
        q->submit([&](sycl::handler& h) {
            sycl::local_accessor<float, 1> sMax(sycl::range<1>(kWg), h);
            h.parallel_for(sycl::nd_range<1>(nwg * kWg, kWg), [=](sycl::nd_item<1> it) {
                const int bidx = (int)it.get_group_linear_id();
                const int tid = (int)it.get_local_linear_id();
                const int m = bidx / (int)ng;
                const int g = bidx - m * (int)ng;
                const int k0 = g * (int)G;
                float mx = 0.0f;
                for (int i = tid; i < (int)G; i += kWg) {
                    const float v = sycl::fabs(bf2f(xp[(int64_t)m * x_ld + k0 + i]));
                    if (v > mx) mx = v;
                }
                sMax[tid] = mx;
                sycl::group_barrier(it.get_group());
                for (int s = kWg >> 1; s > 0; s >>= 1) {
                    if (tid < s && sMax[tid + s] > sMax[tid]) sMax[tid] = sMax[tid + s];
                    sycl::group_barrier(it.get_group());
                }
                const float sc = sMax[0] > 0.0f ? (sMax[0] / 127.0f) : 1.0f;
                const float inv = sMax[0] > 0.0f ? (1.0f / sc) : 0.0f;
                if (tid == 0) sp[(int64_t)m * s_ld + g] = sc;
                for (int i = tid; i < (int)G; i += kWg) {
                    const float qv = sycl::rint(bf2f(xp[(int64_t)m * x_ld + k0 + i]) * inv);
                    qp[(int64_t)m * q_ld + k0 + i] = (int8_t)(int)sycl::fmin(sycl::fmax(qv, -127.0f), 127.0f);
                }
            });
        });
        return RAD_OK;
    } catch (...) {
        return RAD_E_DEVICE;
    }
}

extern "C" int xpu_rad_had_quant_act_i8g(const RadArgs* a, RadStream stream) {
    auto* q = stream_queue(stream);
    const RadTensor *X = opt(a, 0), *Q = opt(a, 1), *S = opt(a, 2);
    if (!q || !X || !Q || !S) return RAD_E_INVAL;
    if (X->dtype != RAD_BF16 || Q->dtype != RAD_I8 || S->dtype != RAD_F32) return RAD_E_DTYPE;
    const int64_t n = geti_or(a, "n", X->shape[X->rank - 1]);
    const int64_t G = geti_or(a, "group", 128);
    if (n <= 0 || (n % 128) != 0 || (G != 128 && G != 256) || (n % G) != 0) return RAD_E_SHAPE;
    const int64_t ng = n / G;
    const int nsub = (int)(G / 128);
    int64_t M = 0, Mq = 0, Ms = 0;
    const int64_t x_ld = rows_pitch(X, n, &M);
    const int64_t q_ld = rows_pitch(Q, n, &Mq);
    const int64_t s_ld = rows_pitch(S, ng, &Ms);
    if (x_ld < 0 || q_ld < 0 || s_ld < 0 || M <= 0 || Mq < M || Ms < M) return RAD_E_STRIDE;

    const auto* xp = reinterpret_cast<const uint16_t*>(X->data);
    auto* qp = reinterpret_cast<int8_t*>(Q->data);
    auto* sp = reinterpret_cast<float*>(S->data);
    constexpr int kWg = 128;
    const size_t nwg = (size_t)M * (size_t)ng;
    try {
        q->submit([&](sycl::handler& h) {
            sycl::local_accessor<float, 1> sBuf(sycl::range<1>(256), h);
            sycl::local_accessor<float, 1> sMax(sycl::range<1>(kWg), h);
            h.parallel_for(sycl::nd_range<1>(nwg * kWg, kWg), [=](sycl::nd_item<1> it) {
                const int bidx = (int)it.get_group_linear_id();
                const int tid = (int)it.get_local_linear_id();
                const int m = bidx / (int)ng;
                const int g = bidx - m * (int)ng;
                const int k0 = g * (int)G;
                float mx = 0.0f;
                for (int sub = 0; sub < nsub; ++sub) {
                    float* sb = &sBuf[sub * 128];
                    sb[tid] = bf2f(xp[(int64_t)m * x_ld + k0 + sub * 128 + tid]);
                    fwht128_slm(sb, tid, it.get_group());
                    const float av = sycl::fabs(sb[tid]);
                    if (av > mx) mx = av;
                }
                sMax[tid] = mx;
                sycl::group_barrier(it.get_group());
                for (int s = kWg >> 1; s > 0; s >>= 1) {
                    if (tid < s && sMax[tid + s] > sMax[tid]) sMax[tid] = sMax[tid + s];
                    sycl::group_barrier(it.get_group());
                }
                const float sc = sMax[0] > 0.0f ? (sMax[0] / 127.0f) : 1.0f;
                const float inv = sMax[0] > 0.0f ? (1.0f / sc) : 0.0f;
                if (tid == 0) sp[(int64_t)m * s_ld + g] = sc;
                for (int sub = 0; sub < nsub; ++sub) {
                    const float qv = sycl::rint(sBuf[sub * 128 + tid] * inv);
                    qp[(int64_t)m * q_ld + k0 + sub * 128 + tid] =
                        (int8_t)(int)sycl::fmin(sycl::fmax(qv, -127.0f), 127.0f);
                }
            });
        });
        return RAD_OK;
    } catch (...) {
        return RAD_E_DEVICE;
    }
}

extern "C" int xpu_rad_rmsnorm_had_quant_i8g(const RadArgs* a, RadStream stream) {
    auto* q = stream_queue(stream);
    if (!q || !a || a->n_t < 5) return RAD_E_INVAL;
    const RadTensor *X = opt(a, 0), *RES = opt(a, 1), *W = opt(a, 2),
                    *Q = opt(a, 3), *S = opt(a, 4), *OB = opt(a, 5);
    if (!X || !W || !Q || !S) return RAD_E_INVAL;
    if (X->dtype != RAD_BF16 || Q->dtype != RAD_I8 || S->dtype != RAD_F32) return RAD_E_DTYPE;
    if (RES && RES->dtype != RAD_BF16) return RAD_E_DTYPE;
    if (OB && OB->dtype != RAD_BF16) return RAD_E_DTYPE;
    const int64_t n = geti_or(a, "n", W->shape[W->rank - 1]);
    const int64_t G = geti_or(a, "group", 128);
    const float eps = (float)getf_or(a, "eps", 1e-6);
    const float wadd = (float)getf_or(a, "wadd", 0.0);
    if (n <= 0 || (n % 128) != 0 || (G != 128 && G != 256) || (n % G) != 0) return RAD_E_SHAPE;
    const int64_t ng = n / G;
    const int nsub = (int)(G / 128);
    int64_t M = 0, Mr = 0, Mq = 0, Ms = 0, Mob = 0;
    const int64_t x_ld = rows_pitch(X, n, &M);
    const int64_t r_ld = RES ? rows_pitch(RES, n, &Mr) : 0;
    const int64_t q_ld = rows_pitch(Q, n, &Mq);
    const int64_t s_ld = rows_pitch(S, ng, &Ms);
    const int64_t ob_ld = OB ? rows_pitch(OB, n, &Mob) : 0;
    if (x_ld < 0 || r_ld < 0 || q_ld < 0 || s_ld < 0 || ob_ld < 0 || M <= 0 ||
        (RES && Mr < M) || Mq < M || Ms < M || (OB && Mob < M)) return RAD_E_STRIDE;

    const bool wf32 = (W->dtype == RAD_F32);
    const auto* xp = reinterpret_cast<const uint16_t*>(X->data);
    auto* resp = RES ? reinterpret_cast<uint16_t*>(RES->data) : nullptr;
    const void* wp = W->data;
    auto* qp = reinterpret_cast<int8_t*>(Q->data);
    auto* sp = reinterpret_cast<float*>(S->data);
    auto* obp = OB ? reinterpret_cast<uint16_t*>(OB->data) : nullptr;
    constexpr int kWg = 128;
    try {
        q->submit([&](sycl::handler& h) {
            sycl::local_accessor<float, 1> sBuf(sycl::range<1>(256), h);
            sycl::local_accessor<float, 1> sRed(sycl::range<1>(kWg), h);
            h.parallel_for(sycl::nd_range<1>((size_t)M * kWg, kWg), [=](sycl::nd_item<1> it) {
                const int m = (int)it.get_group_linear_id();
                const int tid = (int)it.get_local_linear_id();
                float ss = 0.0f;
                for (int i = tid; i < (int)n; i += kWg) {
                    float v = bf2f(xp[(int64_t)m * x_ld + i]);
                    if (resp) {
                        const uint16_t sb = f2bf(v + bf2f(resp[(int64_t)m * r_ld + i]));
                        resp[(int64_t)m * r_ld + i] = sb;
                        v = bf2f(sb);
                    }
                    ss += v * v;
                }
                sRed[tid] = ss;
                sycl::group_barrier(it.get_group());
                for (int s = kWg >> 1; s > 0; s >>= 1) {
                    if (tid < s) sRed[tid] += sRed[tid + s];
                    sycl::group_barrier(it.get_group());
                }
                const float rsc = sycl::rsqrt(sRed[0] / (float)n + eps);
                sycl::group_barrier(it.get_group());
                for (int g = 0; g < (int)ng; ++g) {
                    const int k0 = g * (int)G;
                    float mx = 0.0f;
                    for (int sub = 0; sub < nsub; ++sub) {
                        const int c = k0 + sub * 128 + tid;
                        const float srcv = resp ? bf2f(resp[(int64_t)m * r_ld + c])
                                                : bf2f(xp[(int64_t)m * x_ld + c]);
                        const float wv = (wf32 ? reinterpret_cast<const float*>(wp)[c]
                                               : bf2f(reinterpret_cast<const uint16_t*>(wp)[c])) + wadd;
                        const uint16_t yb = f2bf((srcv * rsc) * wv);
                        if (obp) obp[(int64_t)m * ob_ld + c] = yb;
                        float* sb = &sBuf[sub * 128];
                        sb[tid] = bf2f(yb);
                        fwht128_slm(sb, tid, it.get_group());
                        const float av = sycl::fabs(sb[tid]);
                        if (av > mx) mx = av;
                    }
                    sRed[tid] = mx;
                    sycl::group_barrier(it.get_group());
                    for (int s = kWg >> 1; s > 0; s >>= 1) {
                        if (tid < s && sRed[tid + s] > sRed[tid]) sRed[tid] = sRed[tid + s];
                        sycl::group_barrier(it.get_group());
                    }
                    const float sc = sRed[0] > 0.0f ? (sRed[0] / 127.0f) : 1.0f;
                    const float inv = sRed[0] > 0.0f ? (1.0f / sc) : 0.0f;
                    if (tid == 0) sp[(int64_t)m * s_ld + g] = sc;
                    for (int sub = 0; sub < nsub; ++sub) {
                        const float qv = sycl::rint(sBuf[sub * 128 + tid] * inv);
                        qp[(int64_t)m * q_ld + k0 + sub * 128 + tid] =
                            (int8_t)(int)sycl::fmin(sycl::fmax(qv, -127.0f), 127.0f);
                    }
                    sycl::group_barrier(it.get_group());
                }
            });
        });
        return RAD_OK;
    } catch (...) {
        return RAD_E_DEVICE;
    }
}

extern "C" int xpu_rad_gated_had_quant_i8g(const RadArgs* a, RadStream stream) {
    auto* q = stream_queue(stream);
    if (!q || !a || a->n_t < 3) return RAD_E_INVAL;
    const RadTensor *GU = opt(a, 0), *Q = opt(a, 1), *S = opt(a, 2), *OB = opt(a, 3);
    if (!GU || !Q || !S) return RAD_E_INVAL;
    if (GU->dtype != RAD_BF16 || Q->dtype != RAD_I8 || S->dtype != RAD_F32) return RAD_E_DTYPE;
    if (OB && OB->dtype != RAD_BF16) return RAD_E_DTYPE;
    const int64_t n = geti_or(a, "n", Q->shape[Q->rank - 1]);
    const int64_t G = geti_or(a, "group", 128);
    const float gcap = (float)getf_or(a, "gate_cap", 0.0);
    const float ucap = (float)getf_or(a, "up_cap", 0.0);
    if (n <= 0 || (n % 128) != 0 || (G != 128 && G != 256) || (n % G) != 0) return RAD_E_SHAPE;
    const char* acts = gets(a, "act");
    int act_mode = 0;
    if (acts && *acts) {
        if (std::strcmp(acts, "silu") == 0) act_mode = 0;
        else if (std::strcmp(acts, "sigmoid") == 0) act_mode = 1;
        else if (std::strcmp(acts, "situ") == 0) act_mode = 2;
        else if (std::strcmp(acts, "gelu_tanh") == 0) act_mode = 3;
        else if (std::strcmp(acts, "gelu") == 0) act_mode = 4;
        else return RAD_E_UNSUPPORTED;
    }

    const int64_t ng = n / G;
    const int nsub = (int)(G / 128);
    int64_t M = 0, Mq = 0, Ms = 0, Mob = 0;
    const int64_t gu_ld = rows_pitch(GU, 2 * n, &M);
    const int64_t q_ld = rows_pitch(Q, n, &Mq);
    const int64_t s_ld = rows_pitch(S, ng, &Ms);
    const int64_t ob_ld = OB ? rows_pitch(OB, n, &Mob) : 0;
    if (gu_ld < 0 || q_ld < 0 || s_ld < 0 || ob_ld < 0 || M <= 0 || Mq < M || Ms < M ||
        (OB && Mob < M)) return RAD_E_STRIDE;

    const auto* gup = reinterpret_cast<const uint16_t*>(GU->data);
    auto* qp = reinterpret_cast<int8_t*>(Q->data);
    auto* sp = reinterpret_cast<float*>(S->data);
    auto* obp = OB ? reinterpret_cast<uint16_t*>(OB->data) : nullptr;
    constexpr int kWg = 128;
    const size_t nwg = (size_t)M * (size_t)ng;
    try {
        q->submit([&](sycl::handler& h) {
            sycl::local_accessor<float, 1> sBuf(sycl::range<1>(256), h);
            sycl::local_accessor<float, 1> sMax(sycl::range<1>(kWg), h);
            h.parallel_for(sycl::nd_range<1>(nwg * kWg, kWg), [=](sycl::nd_item<1> it) {
                const int bidx = (int)it.get_group_linear_id();
                const int tid = (int)it.get_local_linear_id();
                const int m = bidx / (int)ng;
                const int g = bidx - m * (int)ng;
                const int k0 = g * (int)G;
                float mx = 0.0f;
                for (int sub = 0; sub < nsub; ++sub) {
                    const int c = k0 + sub * 128 + tid;
                    float gv = bf2f(gup[(int64_t)m * gu_ld + c]);
                    float uv = bf2f(gup[(int64_t)m * gu_ld + n + c]);
                    if (gcap > 0.0f) gv = sycl::fmin(gv, gcap);
                    if (ucap > 0.0f) uv = sycl::fmin(sycl::fmax(uv, -ucap), ucap);
                    float prod = 0.0f;
                    if (act_mode == 0) prod = act_silu(gv) * uv;
                    else if (act_mode == 1) prod = act_sigmoid(gv) * uv;
                    else if (act_mode == 2) prod = act_silu(gv) * (uv + 1.0f);
                    else if (act_mode == 3) prod = act_gelu_tanh(gv) * uv;
                    else prod = act_gelu(gv) * uv;
                    const uint16_t pb = f2bf(prod);
                    if (obp) obp[(int64_t)m * ob_ld + c] = pb;
                    float* sb = &sBuf[sub * 128];
                    sb[tid] = bf2f(pb);
                    fwht128_slm(sb, tid, it.get_group());
                    const float av = sycl::fabs(sb[tid]);
                    if (av > mx) mx = av;
                }
                sMax[tid] = mx;
                sycl::group_barrier(it.get_group());
                for (int s = kWg >> 1; s > 0; s >>= 1) {
                    if (tid < s && sMax[tid + s] > sMax[tid]) sMax[tid] = sMax[tid + s];
                    sycl::group_barrier(it.get_group());
                }
                const float sc = sMax[0] > 0.0f ? (sMax[0] / 127.0f) : 1.0f;
                const float inv = sMax[0] > 0.0f ? (1.0f / sc) : 0.0f;
                if (tid == 0) sp[(int64_t)m * s_ld + g] = sc;
                for (int sub = 0; sub < nsub; ++sub) {
                    const float qv = sycl::rint(sBuf[sub * 128 + tid] * inv);
                    qp[(int64_t)m * q_ld + k0 + sub * 128 + tid] =
                        (int8_t)(int)sycl::fmin(sycl::fmax(qv, -127.0f), 127.0f);
                }
            });
        });
        return RAD_OK;
    } catch (...) {
        return RAD_E_DEVICE;
    }
}

/* ================================================================== MoE GEMM, scatter & gather */
extern "C" int xpu_rad_moe_gemm_bf16(const RadArgs* a, RadStream stream) {
    auto* q = stream_queue(stream);
    if (!q || !a || !a->t || a->n_t < 5) return RAD_E_INVAL;
    const RadTensor *A = opt(a, 0), *W = opt(a, 1), *ST = opt(a, 2),
                    *OFF = opt(a, 3), *Y = opt(a, 4);
    if (!A || !W || !ST || !OFF || !Y) return RAD_E_INVAL;
    if (A->dtype != RAD_BF16 || W->dtype != RAD_BF16 || Y->dtype != RAD_BF16 ||
        ST->dtype != RAD_I32 || OFF->dtype != RAD_I32)
        return RAD_E_DTYPE;

    const char* ord = gets(a, "a_order");
    const int sorted_a = (ord && std::strcmp(ord, "sorted") == 0) ? 1 : 0;
    const int64_t N = geti_or(a, "N", W->rank >= 3 ? W->shape[1] : 0);
    const int64_t K = geti_or(a, "K", W->rank >= 3 ? W->shape[2] : 0);
    const int64_t n_expert = geti_or(a, "n_expert", W->rank >= 3 ? W->shape[0] : 0);
    const int64_t top_k = geti_or(a, "top_k", 1);
    if (N <= 0 || K <= 0 || n_expert <= 0 || top_k <= 0 || W->rank < 3 || W->stride[2] != 1)
        return RAD_E_SHAPE;

    int64_t T = 0, AR = 0;
    const int64_t y_ld = rows_pitch(Y, N, &T);
    const int64_t a_ld = rows_pitch(A, K, &AR);
    if (y_ld < 0 || a_ld < 0 || T <= 0 || AR <= 0) return RAD_E_STRIDE;

    const auto *ap = reinterpret_cast<const uint16_t*>(A->data),
               *wp = reinterpret_cast<const uint16_t*>(W->data);
    const auto *stp = reinterpret_cast<const int32_t*>(ST->data),
               *offp = reinterpret_cast<const int32_t*>(OFF->data);
    auto* yp = reinterpret_cast<uint16_t*>(Y->data);
    const int64_t w_es = W->stride[0], w_rs = W->stride[1];

    constexpr int kGrp = 16;
    constexpr int kOutPerWg = 8;
    constexpr int kWg = kGrp * kOutPerWg;
    const int64_t total_out = T * N;
    const size_t nwg = (size_t)((total_out + kOutPerWg - 1) / kOutPerWg);
    try {
        q->submit([&](sycl::handler& h) {
            sycl::local_accessor<float, 1> smem(sycl::range<1>(kWg), h);
            h.parallel_for(sycl::nd_range<1>(nwg * kWg, kWg), [=](sycl::nd_item<1> it) {
                const int wg = (int)it.get_group_linear_id();
                const int lid = (int)it.get_local_linear_id();
                const int r_in_wg = lid / kGrp;
                const int lane = lid - r_in_wg * kGrp;
                const int64_t idx = (int64_t)wg * kOutPerWg + r_in_wg;
                float acc = 0.0f;
                int row = 0, n = 0;
                bool valid = false;
                if (idx < total_out) {
                    row = (int)(idx / N);
                    n = (int)(idx - (int64_t)row * N);
                    const int stv = stp[row];
                    if (stv >= 0) {
                        int lo = 0, hi = (int)n_expert;
                        while (lo + 1 < hi) {
                            const int mid = (lo + hi) >> 1;
                            if (offp[mid] <= row) lo = mid;
                            else hi = mid;
                        }
                        if (row >= offp[lo] && row < offp[lo + 1]) {
                            const int a_row = sorted_a ? row : (stv / (int)top_k);
                            if (a_row >= 0 && a_row < (int)AR) {
                                valid = true;
                                const uint16_t* ar = ap + (int64_t)a_row * a_ld;
                                const uint16_t* wr = wp + (int64_t)lo * w_es + (int64_t)n * w_rs;
                                for (int k = lane; k < (int)K; k += kGrp)
                                    acc += bf2f(ar[k]) * bf2f(wr[k]);
                            }
                        }
                    }
                }
                smem[lid] = acc;
                sycl::group_barrier(it.get_group());
                if (lane == 0 && idx < total_out) {
                    float sum = 0.0f;
                    if (valid) {
                        const int base = r_in_wg * kGrp;
                        for (int i = 0; i < kGrp; ++i) sum += smem[base + i];
                    }
                    yp[(int64_t)row * y_ld + n] = f2bf(sum);
                }
            });
        });
        return RAD_OK;
    } catch (...) {
        return RAD_E_DEVICE;
    }
}

extern "C" int xpu_rad_moe_gemm_q_i8(const RadArgs* a, RadStream s)    { return launch_moe_gemm_q<XMQ_I8>(a, s); }
extern "C" int xpu_rad_moe_gemm_q_fp8(const RadArgs* a, RadStream s)   { return launch_moe_gemm_q<XMQ_FP8>(a, s); }
extern "C" int xpu_rad_moe_gemm_q_mxfp4(const RadArgs* a, RadStream s) { return launch_moe_gemm_q<XMQ_MXFP4>(a, s); }

extern "C" int xpu_rad_moe_scatter(const RadArgs* a, RadStream stream) {
    auto* q = stream_queue(stream);
    if (!q || !a || a->n_t < 4) return RAD_E_INVAL;
    const RadTensor *EID = opt(a, 0), *ST = opt(a, 1), *OFF = opt(a, 2), *CNT = opt(a, 3);
    if (!EID || !ST || !OFF || !CNT) return RAD_E_INVAL;
    const int64_t M = geti_or(a, "M", EID->shape[0]);
    const int64_t n_expert = geti_or(a, "n_expert", CNT->shape[0]);
    const int64_t top_k = geti_or(a, "top_k", EID->rank >= 2 ? EID->shape[1] : 1);
    const int64_t expert_base = geti_or(a, "expert_base", 0);
    const int64_t total = M * top_k;
    if (M <= 0 || n_expert <= 0 || n_expert > 512 || top_k <= 0) return RAD_E_SHAPE;

    const auto* eidp = reinterpret_cast<const int32_t*>(EID->data);
    auto* stp = reinterpret_cast<int32_t*>(ST->data);
    auto* offp = reinterpret_cast<int32_t*>(OFF->data);
    auto* cntp = reinterpret_cast<int32_t*>(CNT->data);
    try {
        q->single_task([=]() {
            int32_t counts[512];
            int32_t curs[512];
            for (int e = 0; e < (int)n_expert; ++e) counts[e] = 0;
            for (int64_t idx = 0; idx < total; ++idx) {
                const int32_t e = eidp[idx] - (int32_t)expert_base;
                if (e >= 0 && e < (int32_t)n_expert) ++counts[e];
            }
            int32_t acc = 0;
            for (int e = 0; e < (int)n_expert; ++e) {
                offp[e] = acc;
                curs[e] = acc;
                cntp[e] = counts[e];
                acc += counts[e];
            }
            offp[n_expert] = acc;
            for (int64_t idx = 0; idx < total; ++idx) {
                const int32_t e = eidp[idx] - (int32_t)expert_base;
                if (e >= 0 && e < (int32_t)n_expert) stp[curs[e]++] = (int32_t)idx;
            }
            for (int64_t i = acc; i < total; ++i) stp[i] = -1;
        });
        return RAD_OK;
    } catch (...) {
        return RAD_E_DEVICE;
    }
}

extern "C" int xpu_rad_moe_gather(const RadArgs* a, RadStream stream) {
    auto* q = stream_queue(stream);
    if (!q || !a || a->n_t < 6) return RAD_E_INVAL;
    const RadTensor *YE = opt(a, 0), *EW = opt(a, 1), *ST = opt(a, 2),
                    *SH = opt(a, 3), *SG = opt(a, 4), *Y = opt(a, 5);
    if (!YE || !EW || !ST || !Y) return RAD_E_INVAL;
    if (YE->dtype != RAD_BF16 || Y->dtype != RAD_BF16 || ST->dtype != RAD_I32) return RAD_E_DTYPE;

    const int64_t n = geti_or(a, "n", Y->shape[Y->rank - 1]);
    const int64_t top_k = geti_or(a, "top_k", 1);
    int64_t M = 0, Mye = 0, Msh = 0;
    const int64_t y_ld = rows_pitch(Y, n, &M);
    const int64_t ye_ld = rows_pitch(YE, n, &Mye);
    const int64_t sh_ld = SH ? rows_pitch(SH, n, &Msh) : 0;
    const int64_t total = M * top_k;
    if (n <= 0 || top_k <= 0 || y_ld < 0 || ye_ld < 0 || sh_ld < 0 || M <= 0 || Mye < total)
        return RAD_E_STRIDE;

    const bool ew_f32 = (EW->dtype == RAD_F32);
    const bool sg_f32 = SG ? (SG->dtype == RAD_F32) : true;
    const auto* yep = reinterpret_cast<const uint16_t*>(YE->data);
    const void* ewp = EW->data;
    const auto* stp = reinterpret_cast<const int32_t*>(ST->data);
    const auto* shp = SH ? reinterpret_cast<const uint16_t*>(SH->data) : nullptr;
    const void* sgp = SG ? SG->data : nullptr;
    auto* yp = reinterpret_cast<uint16_t*>(Y->data);
    try {
        q->parallel_for(sycl::range<2>((size_t)M, (size_t)n), [=](sycl::id<2> id) {
            const int m = (int)id[0], c = (int)id[1];
            /* Sum in ascending slot order [0..top_k-1] for bit-exact reproducibility. */
            float sum = 0.0f;
            for (int slot = 0; slot < (int)top_k; ++slot) {
                const int target = m * (int)top_k + slot;
                int row = -1;
                for (int r = 0; r < (int)total; ++r) {
                    if (stp[r] == target) { row = r; break; }
                }
                if (row >= 0) {
                    const float w = ew_f32 ? reinterpret_cast<const float*>(ewp)[target]
                                           : bf2f(reinterpret_cast<const uint16_t*>(ewp)[target]);
                    sum += bf2f(yep[(int64_t)row * ye_ld + c]) * w;
                }
            }
            if (shp) {
                float sv = bf2f(shp[(int64_t)m * sh_ld + c]);
                if (sgp) {
                    const float gv = sg_f32 ? reinterpret_cast<const float*>(sgp)[m]
                                            : bf2f(reinterpret_cast<const uint16_t*>(sgp)[m]);
                    sv *= act_sigmoid(gv);
                }
                sum += sv;
            }
            yp[(int64_t)m * y_ld + c] = f2bf(sum);
        });
        return RAD_OK;
    } catch (...) {
        return RAD_E_DEVICE;
    }
}

/* ================================================================== GDN (kkt_solve, chunk_scan, recurrent) */
extern "C" int xpu_rad_gdn_kkt_solve(const RadArgs* a, RadStream stream) {
    auto* q = stream_queue(stream);
    if (!q || !a || !a->t || a->n_t < 5) return RAD_E_INVAL;
    const RadTensor *k = opt(a, 0), *bt = opt(a, 1), *g = opt(a, 2),
                    *cu = opt(a, 3), *A = opt(a, 4);
    if (!k || !bt || !g || !cu || !A) return RAD_E_INVAL;
    if (k->dtype != RAD_BF16 || A->dtype != RAD_BF16 || bt->dtype != RAD_F32 ||
        g->dtype != RAD_F32 || cu->dtype != RAD_I32)
        return RAD_E_DTYPE;
    if (geti_or(a, "head_k", kGdnK) != kGdnK || geti_or(a, "chunk", kGdnC) != kGdnC)
        return RAD_E_UNSUPPORTED;

    const int N = (int)(cu->shape[cu->rank - 1] - 1);
    int64_t T = 0, Hg = 0, hs = 0, ts = 0;
    if (N <= 0 || !plane3(k, kGdnK, &T, &Hg, &hs, &ts)) return RAD_E_SHAPE;
    const int64_t Hv = numel(bt) / T;
    if (Hv <= 0 || (Hv % Hg) != 0) return RAD_E_SHAPE;
    const int nchunk_ub = (int)((T + kGdnC - 1) / kGdnC) + N;
    const size_t nwg = (size_t)Hv * (size_t)nchunk_ub;

    const auto* kp = reinterpret_cast<const uint16_t*>(k->data);
    const auto* btp = reinterpret_cast<const float*>(bt->data);
    const auto* gp = reinterpret_cast<const float*>(g->data);
    const auto* cup = reinterpret_cast<const int32_t*>(cu->data);
    auto* ap = reinterpret_cast<uint16_t*>(A->data);

    constexpr int kWg = 128;
    try {
        q->submit([&](sycl::handler& h) {
            sycl::local_accessor<uint16_t, 2> sK(sycl::range<2>(kGdnC, kGdnK), h);
            sycl::local_accessor<float, 1> sG(sycl::range<1>(kGdnC), h);
            sycl::local_accessor<float, 1> sB(sycl::range<1>(kGdnC), h);
            sycl::local_accessor<float, 2> sA(sycl::range<2>(kGdnC, kGdnC), h);
            h.parallel_for(sycl::nd_range<1>(nwg * kWg, kWg), [=](sycl::nd_item<1> it) {
                const int bidx = (int)it.get_group_linear_id();
                const int tid = (int)it.get_local_linear_id();
                const int hh = bidx / nchunk_ub;
                const int cidx = bidx - hh * nchunk_ub;
                if (hh >= (int)Hv) return;
                const int hk = hh / (int)(Hv / Hg);

                int seq = -1, bos = 0, L = 0, acc_c = 0;
                for (int n = 0; n < N; ++n) {
                    const int s0 = cup[n], s1 = cup[n + 1];
                    const int nc = (s1 - s0 + kGdnC - 1) / kGdnC;
                    if (cidx < acc_c + nc) {
                        seq = n;
                        bos = s0 + (cidx - acc_c) * kGdnC;
                        L = (s1 - bos) < kGdnC ? (s1 - bos) : kGdnC;
                        break;
                    }
                    acc_c += nc;
                }
                if (seq < 0 || L <= 0) return;

                if (tid < L) {
                    sG[tid] = gp[(int64_t)(bos + tid) * Hv + hh];
                    sB[tid] = btp[(int64_t)(bos + tid) * Hv + hh];
                }
                for (int idx = tid; idx < L * kGdnK; idx += kWg) {
                    const int r = idx / kGdnK, c = idx - r * kGdnK;
                    sK[r][c] = kp[((int64_t)(bos + r) * Hg + hk) * kGdnK + c];
                }
                sycl::group_barrier(it.get_group());

                for (int idx = tid; idx < kGdnC * kGdnC; idx += kWg) {
                    const int i = idx >> 6, j = idx & 63;
                    float v = 0.0f;
                    if (i < L && j < i) {
                        float dot = 0.0f;
                        for (int d = 0; d < kGdnK; ++d) dot += bf2f(sK[i][d]) * bf2f(sK[j][d]);
                        v = sB[i] * sycl::exp(sG[i] - sG[j]) * dot;
                    }
                    sA[i][j] = (i == j && i < L) ? 1.0f : v;
                }
                sycl::group_barrier(it.get_group());

                for (int i = 1; i < L; ++i) {
                    if (tid < i) {
                        float sum = -sA[i][tid];
                        for (int m = tid + 1; m < i; ++m) sum -= sA[i][m] * sA[m][tid];
                        sA[i][tid] = sum;
                    }
                    sycl::group_barrier(it.get_group());
                }

                for (int idx = tid; idx < L * kGdnC; idx += kWg) {
                    const int i = idx >> 6, j = idx & 63;
                    ap[((int64_t)(bos + i) * Hv + hh) * kGdnC + j] = (j <= i) ? f2bf(sA[i][j]) : 0;
                }
            });
        });
        return RAD_OK;
    } catch (...) {
        return RAD_E_DEVICE;
    }
}

template <int SDT>
static int launch_gdn_chunk_scan(sycl::queue& q, const uint16_t* Q, const uint16_t* K,
                                 const uint16_t* V, const uint16_t* A, const float* G,
                                 const float* Beta, const void* H0, const int32_t* cu,
                                 uint16_t* O, void* Ht, const int32_t* sidx, int64_t sidx_str,
                                 int N, int Hv, int Hg, float scale, int64_t st_slot, int64_t st_head) {
    constexpr int kWg = 128;
    const size_t nwg = (size_t)N * (size_t)Hv;
    try {
        q.submit([&](sycl::handler& h) {
            sycl::local_accessor<uint16_t, 2> sK(sycl::range<2>(kGdnC, kGdnK), h);
            sycl::local_accessor<uint16_t, 2> sA(sycl::range<2>(kGdnC, kGdnC), h);
            sycl::local_accessor<float, 2> sP(sycl::range<2>(kGdnC, kGdnC), h);
            sycl::local_accessor<float, 1> sG(sycl::range<1>(kGdnC), h);
            sycl::local_accessor<float, 1> sB(sycl::range<1>(kGdnC), h);
            h.parallel_for(sycl::nd_range<1>(nwg * kWg, kWg), [=](sycl::nd_item<1> it) {
                const int bidx = (int)it.get_group_linear_id();
                const int tid = (int)it.get_local_linear_id();
                const int s = bidx / Hv;
                const int hh = bidx - s * Hv;
                if (s >= N) return;
                const int hk = hh / (Hv / Hg);

                const int s0 = cu[s], s1 = cu[s + 1];
                const int slot = sidx ? sidx[(int64_t)s * sidx_str] : s;
                if (slot < 0) return;
                const int64_t soff = (int64_t)slot * st_slot + (int64_t)hh * st_head + (int64_t)tid * kGdnK;

                float H[kGdnK];
                if (H0) {
                    for (int k = 0; k < kGdnK; ++k) H[k] = gdn_ld_st<SDT>(H0, soff + k);
                } else {
                    for (int k = 0; k < kGdnK; ++k) H[k] = 0.0f;
                }

                for (int bos = s0; bos < s1; bos += kGdnC) {
                    const int L = (s1 - bos) < kGdnC ? (s1 - bos) : kGdnC;
                    if (tid < L) {
                        sG[tid] = G[(int64_t)(bos + tid) * Hv + hh];
                        sB[tid] = Beta[(int64_t)(bos + tid) * Hv + hh];
                    }
                    for (int idx = tid; idx < L * kGdnK; idx += kWg) {
                        const int j = idx / kGdnK, d = idx - j * kGdnK;
                        sK[j][d] = K[((int64_t)(bos + j) * Hg + hk) * kGdnK + d];
                    }
                    for (int idx = tid; idx < L * kGdnC; idx += kWg) {
                        const int r = idx >> 6, c = idx & 63;
                        sA[r][c] = A[((int64_t)(bos + r) * Hv + hh) * kGdnC + c];
                    }
                    sycl::group_barrier(it.get_group());

                    float vp[kGdnC];
                    for (int j = 0; j < L; ++j) {
                        float u = 0.0f;
                        for (int k = 0; k < kGdnK; ++k) u += bf2f(sK[j][k]) * H[k];
                        const float vj = bf2f(V[((int64_t)(bos + j) * Hv + hh) * kGdnV + tid]);
                        vp[j] = sB[j] * (vj - sycl::exp(sG[j]) * u);
                    }
                    for (int i = L - 1; i >= 0; --i) {
                        float acc = 0.0f;
                        for (int j = 0; j <= i; ++j) acc += bf2f(sA[i][j]) * vp[j];
                        vp[i] = acc;
                    }
                    for (int idx = tid; idx < L * L; idx += kWg) {
                        const int i = idx / L, j = idx - i * L;
                        if (j <= i) {
                            const uint16_t* qi = Q + ((int64_t)(bos + i) * Hg + hk) * kGdnK;
                            float dot = 0.0f;
                            for (int d = 0; d < kGdnK; ++d) dot += bf2f(qi[d]) * bf2f(sK[j][d]);
                            sP[i][j] = scale * sycl::exp(sG[i] - sG[j]) * dot;
                        } else {
                            sP[i][j] = 0.0f;
                        }
                    }
                    sycl::group_barrier(it.get_group());

                    for (int i = 0; i < L; ++i) {
                        const uint16_t* qi = Q + ((int64_t)(bos + i) * Hg + hk) * kGdnK;
                        float qs = 0.0f;
                        for (int k = 0; k < kGdnK; ++k) qs += bf2f(qi[k]) * H[k];
                        float outv = scale * sycl::exp(sG[i]) * qs;
                        for (int j = 0; j <= i; ++j) outv += sP[i][j] * vp[j];
                        O[((int64_t)(bos + i) * Hv + hh) * kGdnV + tid] = f2bf(outv);
                    }

                    const float glast = sG[L - 1];
                    const float decay = sycl::exp(glast);
                    for (int k = 0; k < kGdnK; ++k) H[k] *= decay;
                    for (int j = 0; j < L; ++j) {
                        const float vp_gs = vp[j] * sycl::exp(glast - sG[j]);
                        for (int k = 0; k < kGdnK; ++k) H[k] += vp_gs * bf2f(sK[j][k]);
                    }
                    sycl::group_barrier(it.get_group());
                }

                if (Ht) {
                    for (int k = 0; k < kGdnK; ++k) gdn_st_st<SDT>(Ht, soff + k, H[k]);
                }
            });
        });
        return RAD_OK;
    } catch (...) {
        return RAD_E_DEVICE;
    }
}

extern "C" int xpu_rad_gdn_chunk_scan(const RadArgs* a, RadStream stream) {
    auto* q = stream_queue(stream);
    if (!q || !a || !a->t || a->n_t < 9) return RAD_E_INVAL;
    const RadTensor *Q = opt(a, 0), *K = opt(a, 1), *V = opt(a, 2),
                    *A = opt(a, 3), *G = opt(a, 4), *BT = opt(a, 5),
                    *H0 = opt(a, 6), *CU = opt(a, 7), *O = opt(a, 8),
                    *HT = opt(a, 9), *SI = opt(a, 10);
    if (!Q || !K || !V || !A || !G || !BT || !CU || !O) return RAD_E_INVAL;
    if (Q->dtype != RAD_BF16 || K->dtype != RAD_BF16 || V->dtype != RAD_BF16 ||
        A->dtype != RAD_BF16 || O->dtype != RAD_BF16 || G->dtype != RAD_F32 || BT->dtype != RAD_F32)
        return RAD_E_DTYPE;
    if (geti_or(a, "head_k", kGdnK) != kGdnK || geti_or(a, "head_v", kGdnV) != kGdnV ||
        geti_or(a, "chunk", kGdnC) != kGdnC)
        return RAD_E_UNSUPPORTED;

    const int N = (int)(CU->shape[CU->rank - 1] - 1);
    int64_t T = 0, Hg = 0, hs = 0, ts = 0;
    if (N <= 0 || !plane3(Q, kGdnK, &T, &Hg, &hs, &ts)) return RAD_E_SHAPE;
    const int64_t Hv = numel(BT) / T;
    if (Hv <= 0 || (Hv % Hg) != 0) return RAD_E_SHAPE;

    const uint32_t st_dt = H0 ? H0->dtype : (HT ? HT->dtype : RAD_F32);
    if (st_dt != RAD_F32 && st_dt != RAD_F16) return RAD_E_DTYPE;
    int64_t st_slot = Hv * kGdnV * kGdnK, st_head = kGdnV * kGdnK;
    if (H0 && !gdn_state_strides(H0, Hv, &st_slot, &st_head)) return RAD_E_STRIDE;
    if (HT && !gdn_state_strides(HT, Hv, &st_slot, &st_head)) return RAD_E_STRIDE;

    const int64_t sidx_str = SI ? SI->stride[0] : 1;
    const float scale = (float)getf_or(a, "scale", 1.0);
    if (st_dt == RAD_F16)
        return launch_gdn_chunk_scan<1>(*q, (const uint16_t*)Q->data, (const uint16_t*)K->data,
                                        (const uint16_t*)V->data, (const uint16_t*)A->data,
                                        (const float*)G->data, (const float*)BT->data,
                                        H0 ? H0->data : nullptr, (const int32_t*)CU->data,
                                        (uint16_t*)O->data, HT ? HT->data : nullptr,
                                        SI ? (const int32_t*)SI->data : nullptr, sidx_str,
                                        N, (int)Hv, (int)Hg, scale, st_slot, st_head);
    return launch_gdn_chunk_scan<0>(*q, (const uint16_t*)Q->data, (const uint16_t*)K->data,
                                    (const uint16_t*)V->data, (const uint16_t*)A->data,
                                    (const float*)G->data, (const float*)BT->data,
                                    H0 ? H0->data : nullptr, (const int32_t*)CU->data,
                                    (uint16_t*)O->data, HT ? HT->data : nullptr,
                                    SI ? (const int32_t*)SI->data : nullptr, sidx_str,
                                    N, (int)Hv, (int)Hg, scale, st_slot, st_head);
}

template <int SDT>
static int launch_gdn_recurrent(
    sycl::queue& q, const uint16_t* Q, int64_t q_hs, int64_t q_ts,
    const uint16_t* K, int64_t k_hs, int64_t k_ts,
    const uint16_t* V, int64_t v_hs, int64_t v_ts,
    const void* A, int64_t a_p, const void* B, int64_t b_p,
    const void* AL, int64_t al_s, const void* DT, int64_t dt_s, int dt_flags,
    void* S, int64_t st_slot, int64_t st_head,
    const int32_t* sidx, int sw, int64_t sidx_p, int anchor,
    const int32_t* num_acc, const int32_t* cu,
    const void* Z, int64_t z_hs, int64_t z_ts,
    const void* NW, int64_t nw_s,
    uint16_t* O, int64_t o_hs, int64_t o_ts,
    uint8_t* OQ, int64_t oq_ld, float* OS, int64_t os_ld,
    int N, int Hg, int Hv, float scale, float l2eps, float neps, float spthr, int dact) {
    constexpr int kWg = 128;
    const size_t nwg = (size_t)N * (size_t)Hv;
    try {
        q.submit([&](sycl::handler& h) {
            sycl::local_accessor<float, 1> sQ(sycl::range<1>(kGdnK), h);
            sycl::local_accessor<float, 1> sK(sycl::range<1>(kGdnK), h);
            sycl::local_accessor<float, 1> sO(sycl::range<1>(kGdnV), h);
            sycl::local_accessor<float, 1> sRed(sycl::range<1>(kWg), h);
            h.parallel_for(sycl::nd_range<1>(nwg * kWg, kWg), [=](sycl::nd_item<1> it) {
                const int bidx = (int)it.get_group_linear_id();
                const int tid = (int)it.get_local_linear_id();
                const int s = bidx / Hv;
                const int hh = bidx - s * Hv;
                if (s >= N) return;
                const int hk = hh / (Hv / Hg);

                const int t0 = cu[s], t1 = cu[s + 1];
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
                    const int64_t mark_off = (int64_t)acol[4] * st_slot + (int64_t)hh * st_head + kRecMark;
                    const int mv = (int)(gdn_ld_st<SDT>(S, mark_off) + 0.5f);
                    init_slot = acol[(mv >= 1 && mv <= 3) ? (3 - (mv - 1)) : 2];
                }
                if (init_slot < 0) return;

                float H[kGdnK];
                const int64_t init_off = (int64_t)init_slot * st_slot + (int64_t)hh * st_head + (int64_t)tid * kGdnK;
                for (int k = 0; k < kGdnK; ++k) H[k] = gdn_ld_st<SDT>(S, init_off + k);

                if (anchor) {
                    const int64_t fb = (int64_t)acol[4] * st_slot + (int64_t)hh * st_head;
                    const int agi = tid >> 5;
                    for (int r = 0; r < na; ++r) {
                        const int64_t f = fb + (int64_t)r * kRecFstr;
                        const float dec = sycl::exp(gdn_ld_st<SDT>(S, f + kRecGb + 2 * agi));
                        const float bt = gdn_ld_st<SDT>(S, f + kRecGb + 2 * agi + 1);
                        const float ve = gdn_ld_st<SDT>(S, f + kRecVb + tid);
                        float sk2 = 0.0f;
                        for (int k = 0; k < kGdnK; ++k) {
                            H[k] *= dec;
                            sk2 += H[k] * gdn_ld_st<SDT>(S, f + (int64_t)agi * kGdnK + k);
                        }
                        const float au = bt * (ve - sk2);
                        for (int k = 0; k < kGdnK; ++k) H[k] += au * gdn_ld_st<SDT>(S, f + (int64_t)agi * kGdnK + k);
                    }
                    sycl::group_barrier(it.get_group());
                    const int64_t ap = (int64_t)acol[2] * st_slot + (int64_t)hh * st_head + (int64_t)tid * kGdnK;
                    for (int k = 0; k < kGdnK; ++k) gdn_st_st<SDT>(S, ap + k, H[k]);
                    sycl::group_barrier(it.get_group());
                    if (tid == 0) {
                        for (int c = 0; c < 3; ++c)
                            gdn_st_st<SDT>(S, (int64_t)acol[c + 3] * st_slot + (int64_t)hh * st_head + kRecMark,
                                           (float)(c + 1));
                    }
                    sycl::group_barrier(it.get_group());
                }

                const bool dup_f = anchor && (acol[3] != acol[4] || acol[5] != acol[4]);
                const float al = AL ? gdn_ld_f_or_bf(AL, (int64_t)hh * al_s, (dt_flags >> 3) & 1) : 0.0f;
                const float dt = DT ? gdn_ld_f_or_bf(DT, (int64_t)hh * dt_s, (dt_flags >> 4) & 1) : 0.0f;
                const float dec0 = -sycl::exp(al);

                for (int t = t0; t < t1; ++t) {
                    const int step = t - t0;
                    const float qraw = bf2f(Q[(int64_t)t * q_ts + (int64_t)hk * q_hs + tid]);
                    const float kraw = bf2f(K[(int64_t)t * k_ts + (int64_t)hk * k_hs + tid]);
                    sRed[tid] = qraw * qraw;
                    sycl::group_barrier(it.get_group());
                    for (int st = kWg >> 1; st > 0; st >>= 1) {
                        if (tid < st) sRed[tid] += sRed[tid + st];
                        sycl::group_barrier(it.get_group());
                    }
                    const float qinv = sycl::rsqrt(sRed[0] + l2eps) * scale;
                    sycl::group_barrier(it.get_group());
                    sRed[tid] = kraw * kraw;
                    sycl::group_barrier(it.get_group());
                    for (int st = kWg >> 1; st > 0; st >>= 1) {
                        if (tid < st) sRed[tid] += sRed[tid + st];
                        sycl::group_barrier(it.get_group());
                    }
                    const float kinv = sycl::rsqrt(sRed[0] + l2eps);
                    sQ[tid] = qraw * qinv;
                    sK[tid] = kraw * kinv;
                    sycl::group_barrier(it.get_group());

                    const float av = gdn_ld_f_or_bf(A, (int64_t)t * a_p + hh, (dt_flags >> 0) & 1);
                    const float bv = gdn_ld_f_or_bf(B, (int64_t)t * b_p + hh, (dt_flags >> 5) & 1);
                    const float x_sp = av + dt;
                    const float sp = (x_sp > spthr) ? x_sp : sycl::log1p(sycl::exp(x_sp));
                    const float gv = dec0 * sp;
                    const float decay = sycl::exp(gv);
                    const float beta = 1.0f / (1.0f + sycl::exp(-bv));
                    const float vv = bf2f(V[(int64_t)t * v_ts + (int64_t)hh * v_hs + tid]);

                    if (anchor) {
                        for (int c = 0; c < 3; ++c) {
                            if (c != 1 && !dup_f) continue;
                            const int64_t f = (int64_t)acol[c + 3] * st_slot + (int64_t)hh * st_head +
                                              (int64_t)step * kRecFstr;
                            for (int agi = 0; agi < 4; ++agi)
                                gdn_st_st<SDT>(S, f + (int64_t)agi * kGdnK + tid, sK[tid]);
                            gdn_st_st<SDT>(S, f + kRecVb + tid, vv);
                            if (tid < 4) {
                                gdn_st_st<SDT>(S, f + kRecGb + 2 * tid, gv);
                                gdn_st_st<SDT>(S, f + kRecGb + 2 * tid + 1, beta);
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

                    sRed[tid] = ov * ov;
                    sycl::group_barrier(it.get_group());
                    for (int st = kWg >> 1; st > 0; st >>= 1) {
                        if (tid < st) sRed[tid] += sRed[tid + st];
                        sycl::group_barrier(it.get_group());
                    }
                    const float oinv = sycl::rsqrt(sRed[0] * (1.0f / 128.0f) + neps);
                    float r = ov * oinv;
                    if (NW) r *= gdn_ld_f_or_bf(NW, (int64_t)tid * nw_s, (dt_flags >> 2) & 1);
                    if (Z) {
                        const float zv = gdn_ld_f_or_bf(Z, (int64_t)t * z_ts + (int64_t)hh * z_hs + tid,
                                                        (dt_flags >> 1) & 1);
                        r *= dact ? act_sigmoid(zv) : act_silu(zv);
                    }
                    const uint16_t ob = f2bf(r);
                    O[(int64_t)t * o_ts + (int64_t)hh * o_hs + tid] = ob;
                    sO[tid] = bf2f(ob);
                    sycl::group_barrier(it.get_group());

                    if (OQ && OS) {
                        sRed[tid] = sycl::fabs(sO[tid]);
                        sycl::group_barrier(it.get_group());
                        for (int st = kWg >> 1; st > 0; st >>= 1) {
                            if (tid < st && sRed[tid + st] > sRed[tid]) sRed[tid] = sRed[tid + st];
                            sycl::group_barrier(it.get_group());
                        }
                        const float sc = sRed[0] > 0.0f ? (sRed[0] * (1.0f / 448.0f)) : 1.0f;
                        if (tid == 0) OS[(int64_t)t * os_ld + hh] = sc;
                        OQ[(int64_t)t * oq_ld + (int64_t)hh * kGdnV + tid] =
                            f_to_e4m3(sycl::fmin(sycl::fmax(sO[tid] / sc, -448.0f), 448.0f));
                    }

                    if (!anchor) {
                        const int dst_slot = sidx ? sidx[(int64_t)s * sidx_p + (step < sw ? step : (sw - 1))] : s;
                        if (dst_slot >= 0) {
                            const int64_t dst_off =
                                (int64_t)dst_slot * st_slot + (int64_t)hh * st_head + (int64_t)tid * kGdnK;
                            for (int k = 0; k < kGdnK; ++k) gdn_st_st<SDT>(S, dst_off + k, H[k]);
                        }
                    }
                    sycl::group_barrier(it.get_group());
                }
            });
        });
        return RAD_OK;
    } catch (...) {
        return RAD_E_DEVICE;
    }
}

extern "C" int xpu_rad_gdn_recurrent_update(const RadArgs* a, RadStream stream) {
    auto* q = stream_queue(stream);
    if (!q || !a || !a->t || a->n_t < 14) return RAD_E_INVAL;
    const RadTensor *Q = opt(a, 0), *K = opt(a, 1), *V = opt(a, 2),
                    *AV = opt(a, 3), *BV = opt(a, 4), *AL = opt(a, 5),
                    *DT = opt(a, 6), *S = opt(a, 7), *SI = opt(a, 8),
                    *NA = opt(a, 9), *CU = opt(a, 10), *Z = opt(a, 11),
                    *NW = opt(a, 12), *O = opt(a, 13),
                    *OQ = opt(a, 14), *OS = opt(a, 15);
    if (!Q || !K || !V || !AV || !BV || !AL || !DT || !S || !SI || !CU || !Z || !NW || !O)
        return RAD_E_INVAL;
    if (Q->dtype != RAD_BF16 || K->dtype != RAD_BF16 || V->dtype != RAD_BF16 || O->dtype != RAD_BF16)
        return RAD_E_DTYPE;

    const char* sf = gets(a, "state_form");
    const int anchor = (sf && std::strcmp(sf, "anchor") == 0) ? 1 : 0;
    int64_t T = 0, Hg = 0, q_hs = 0, q_ts = 0, Tk = 0, Hk = 0, k_hs = 0, k_ts = 0;
    int64_t Tv = 0, Hv = 0, v_hs = 0, v_ts = 0, To = 0, Ho = 0, o_hs = 0, o_ts = 0;
    if (!plane3(Q, kGdnK, &T, &Hg, &q_hs, &q_ts) || !plane3(K, kGdnK, &Tk, &Hk, &k_hs, &k_ts) ||
        !plane3(V, kGdnV, &Tv, &Hv, &v_hs, &v_ts) || !plane3(O, kGdnV, &To, &Ho, &o_hs, &o_ts))
        return RAD_E_SHAPE;
    if (Tk != T || Tv != T || To != T || Hk != Hg || Ho != Hv || (Hv % Hg) != 0) return RAD_E_SHAPE;

    const int N = (int)(CU->shape[CU->rank - 1] - 1);
    if (N <= 0) return RAD_E_SHAPE;
    auto fl = [](const RadTensor* t, int bit) {
        const int bf = t && t->dtype == RAD_BF16;
        return (!t || t->dtype == RAD_F32 || bf) ? (bf << bit) : -1;
    };
    const int dt_flags = fl(AV, 0) | fl(Z, 1) | fl(NW, 2) | fl(AL, 3) | fl(DT, 4) | fl(BV, 5);
    if (dt_flags < 0) return RAD_E_DTYPE;

    int dact = 0;
    if (const char* acts = gets(a, "act")) {
        if (std::strcmp(acts, "silu") == 0) dact = 0;
        else if (std::strcmp(acts, "sigmoid") == 0) dact = 1;
        else return RAD_E_UNSUPPORTED;
    }

    int64_t Ma = 0, Mb = 0;
    const int64_t a_p = rows_pitch(AV, Hv, &Ma);
    const int64_t b_p = rows_pitch(BV, Hv, &Mb);
    if (a_p < 0 || b_p < 0 || Ma < T || Mb < T) return RAD_E_STRIDE;

    int64_t z_hs = 0, z_ts = 0;
    if (Z->rank == 2) { z_ts = Z->stride[0]; z_hs = kGdnV; }
    else {
        int64_t Tz = 0, Hz = 0;
        if (!plane3(Z, kGdnV, &Tz, &Hz, &z_hs, &z_ts) || Tz != T || Hz != Hv) return RAD_E_SHAPE;
    }

    const uint32_t st_dt = S->dtype;
    if (st_dt != RAD_F32 && st_dt != RAD_F16) return RAD_E_DTYPE;
    int64_t st_slot = 0, st_head = 0;
    if (!gdn_state_strides(S, Hv, &st_slot, &st_head)) return RAD_E_STRIDE;

    const int sw = (int)(SI->rank >= 2 ? SI->shape[SI->rank - 1] : 1);
    const int64_t sidx_p = SI->rank >= 2 ? SI->stride[SI->rank - 2] : SI->stride[0];
    if (anchor && sw < 6) return RAD_E_SHAPE;

    int64_t oq_ld = 0, os_ld = 0, Moq = 0, Mos = 0;
    if (OQ && OS) {
        oq_ld = rows_pitch(OQ, Hv * kGdnV, &Moq);
        os_ld = rows_pitch(OS, Hv, &Mos);
        if (oq_ld < 0 || os_ld < 0 || Moq < T || Mos < T) return RAD_E_STRIDE;
    }

    const float fscale = (float)getf_or(a, "scale", 1.0);
    const float l2eps = (float)getf_or(a, "l2_eps", 1e-6);
    const float neps = (float)getf_or(a, "eps", 1e-6);
    const float spthr = (float)getf_or(a, "softplus_thr", 20.0);
    if (st_dt == RAD_F16)
        return launch_gdn_recurrent<1>(*q, (const uint16_t*)Q->data, q_hs, q_ts,
                                       (const uint16_t*)K->data, k_hs, k_ts,
                                       (const uint16_t*)V->data, v_hs, v_ts,
                                       AV->data, a_p, BV->data, b_p,
                                       AL->data, AL->stride[AL->rank - 1],
                                       DT->data, DT->stride[DT->rank - 1], dt_flags,
                                       S->data, st_slot, st_head, (const int32_t*)SI->data, sw, sidx_p,
                                       anchor, NA ? (const int32_t*)NA->data : nullptr,
                                       (const int32_t*)CU->data, Z->data, z_hs, z_ts,
                                       NW->data, NW->stride[NW->rank - 1],
                                       (uint16_t*)O->data, o_hs, o_ts,
                                       OQ ? (uint8_t*)OQ->data : nullptr, oq_ld,
                                       OS ? (float*)OS->data : nullptr, os_ld,
                                       N, (int)Hg, (int)Hv, fscale, l2eps, neps, spthr, dact);
    return launch_gdn_recurrent<0>(*q, (const uint16_t*)Q->data, q_hs, q_ts,
                                   (const uint16_t*)K->data, k_hs, k_ts,
                                   (const uint16_t*)V->data, v_hs, v_ts,
                                   AV->data, a_p, BV->data, b_p,
                                   AL->data, AL->stride[AL->rank - 1],
                                   DT->data, DT->stride[DT->rank - 1], dt_flags,
                                   S->data, st_slot, st_head, (const int32_t*)SI->data, sw, sidx_p,
                                   anchor, NA ? (const int32_t*)NA->data : nullptr,
                                   (const int32_t*)CU->data, Z->data, z_hs, z_ts,
                                   NW->data, NW->stride[NW->rank - 1],
                                   (uint16_t*)O->data, o_hs, o_ts,
                                   OQ ? (uint8_t*)OQ->data : nullptr, oq_ld,
                                   OS ? (float*)OS->data : nullptr, os_ld,
                                   N, (int)Hg, (int)Hv, fscale, l2eps, neps, spthr, dact);
}
