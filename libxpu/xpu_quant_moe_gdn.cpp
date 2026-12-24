// SPDX-License-Identifier: Apache-2.0
/* libxpu/xpu_quant_moe_gdn.cpp -- High-throughput FP8/I8/Hadamard quantizers, MoE GEMM,
 * parallel GPU MoE scatter/gather/router_topk, and Gated DeltaNet (gdn_conv_update,
 * gdn_gated_rmsnorm, gdn_kkt_solve, gdn_chunk_scan, gdn_recurrent_update) on Intel XPU SYCL.
 *
 * Adapted from vllm-project/vllm-xpu-kernels (Apache-2.0):
 *   - PackedBytes<N> uint32_t FP8/I8 stores + hardware reductions (csrc/quantization/utils.h)
 *   - Parallel GPU expert histogram/rank scatter (csrc/moe/remap_hidden_states.cpp)
 *   - SIMD16 vectorized MoeGather with branchless all_valid path (csrc/moe/moe_gather.cpp)
 *   - 2x32-bit sub-group argmax router_topk avoiding Xe 64-bit SG hang (csrc/moe/moe_topk_funcs.h)
 *   - Causal conv1d rolling speculative window update (csrc/xpu/gdn_attn/causal_conv1d.hpp)
 * Modified for smooth-radiance: pure C++20/SYCL, exact ABI-52 contracts, zero PyTorch dependency. */
#include "xpu_common.h"
#include "xpu_plugin.h"
#include "xpu_vllm_infra.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <vector>

extern "C" int xpu_launch_moe_gemm_xmx_bf16(
    sycl::queue& q, const uint16_t* A, const uint16_t* W,
    const int32_t* stp, const int32_t* offp, uint16_t* Y,
    int T, int N, int K, int n_expert, int top_k, int sorted_a,
    int64_t a_ld, int64_t w_es, int64_t w_rs, int64_t y_ld);
extern "C" int xpu_launch_moe_gemm_q_xmx(
    sycl::queue& q, int mode, const void* A, uint32_t a_dt,
    const void* AS, uint32_t as_dt, int a_grp,
    const void* W0, const void* WS0, const void* W1, const void* WS1, uint32_t ws_dt,
    const int32_t* stp, const int32_t* offp, uint16_t* Y,
    int T, int AR, int N0, int K0, int N1, int K1, int w_grp,
    int n_expert, int top_k, int sorted_a,
    int64_t a_ld, int64_t as_ld, int64_t w0_es, int64_t w0_rs, int64_t ws0_es, int64_t ws0_rs,
    int64_t w1_es, int64_t w1_rs, int64_t ws1_es, int64_t ws1_rs, int64_t y_ld);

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
constexpr int kConvHistMax = 16;

inline bool is_aligned16(const void* p) { return (reinterpret_cast<uintptr_t>(p) & 15u) == 0u; }
inline bool is_aligned8(const void* p)  { return (reinterpret_cast<uintptr_t>(p) & 7u) == 0u; }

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

inline void st_fp8_scale(void* sp, int64_t idx, float sc, bool s_e8m0) {
    if (s_e8m0) {
        const uint32_t u = __builtin_bit_cast(uint32_t, sc);
        const uint32_t exp_up = ((u & 0x007fffffu) != 0u) ? ((u >> 23) + 1u) : (u >> 23);
        const uint32_t clamped = exp_up > 254u ? 254u : (exp_up < 1u ? 1u : exp_up);
        reinterpret_cast<uint8_t*>(sp)[idx] = (uint8_t)clamped;
    } else {
        reinterpret_cast<float*>(sp)[idx] = sc;
    }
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

/* Reusable tiny device scratch buffer for MoE scatter/gather inverse maps and protect LUT. */
struct MoeScratch {
    std::mutex mu;
    int32_t*   inv_map = nullptr;
    size_t     inv_cap = 0;
    int32_t*   place_buf = nullptr;
    size_t     place_cap = 0;

    int32_t* ensure_inv(sycl::queue& q, size_t n) {
        std::lock_guard<std::mutex> lk(mu);
        try {
            if (n > inv_cap) {
                if (inv_map) sycl::free(inv_map, q);
                inv_map = sycl::malloc_device<int32_t>(n, q);
                inv_cap = inv_map ? n : 0;
            }
            return inv_map;
        } catch (...) {
            return nullptr;
        }
    }

    int32_t* ensure_place(sycl::queue& q, size_t n) {
        std::lock_guard<std::mutex> lk(mu);
        try {
            if (n > place_cap) {
                if (place_buf) sycl::free(place_buf, q);
                place_buf = sycl::malloc_device<int32_t>(n, q);
                place_cap = place_buf ? n : 0;
            }
            return place_buf;
        } catch (...) {
            return nullptr;
        }
    }
};

MoeScratch& moe_scratch() {
    static MoeScratch* s = new MoeScratch();
    return *s;
}

static bool parse_protect_places(const char* s, int64_t n, std::vector<int32_t>& place) {
    std::vector<int64_t> prot;
    for (const char* c = s ? s : ""; *c;) {
        char* end = nullptr;
        const long long v = std::strtoll(c, &end, 10);
        if (end == c || v < 0 || v >= n || (!prot.empty() && v <= prot.back())) return false;
        prot.push_back(v);
        c = end;
        if (*c == ',') ++c;
        else if (*c) return false;
    }
    place.assign((size_t)n, 0);
    int32_t next = 0;
    for (int64_t e = 0; e < n; ++e)
        if (!std::binary_search(prot.begin(), prot.end(), e)) place[(size_t)e] = next++;
    for (size_t j = 0; j < prot.size(); ++j) place[(size_t)prot[j]] = next++;
    return true;
}

enum XpuMoeQ : int {
    XMQ_I8    = 0,
    XMQ_FP8   = 1,
    XMQ_MXFP4 = 2,
};

/* Vectorized subgroup-reduced MoE quantized GEMM (zero SLM barriers in K-loop). */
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
    int64_t w_grp = geti_or(a, "group", MODE == XMQ_MXFP4 ? 32 : 128);
    int64_t a_grp = geti_or(a, "a_group", w_grp);
    if (MODE == XMQ_FP8 && WS0 && (WS0->dtype == RAD_E8M0 || WS0->dtype == RAD_U8)) {
        const int64_t ws_cols = WS0->rank >= 3 ? WS0->shape[2] : 0;
        if (ws_cols > 0 && K0 > 0 && (K0 % ws_cols) == 0) w_grp = K0 / ws_cols;
        else w_grp = 32;
    }
    if (N0 <= 0 || K0 <= 0 || N1 <= 0 || K1 <= 0 || n_expert <= 0 || top_k <= 0 ||
        w_grp <= 0 || a_grp <= 0 || (K0 % w_grp) != 0 || (K1 % w_grp) != 0)
        return RAD_E_SHAPE;

    const int64_t N = N0 > N1 ? N0 : N1;
    const int64_t K = K0 > K1 ? K0 : K1;
    int64_t T = 0, AR = 0, Mas = 0;
    const int64_t y_ld = rows_pitch(Y, N, &T);
    const int64_t a_ld = rows_pitch(A, K, &AR);
    if (AS && AR > 0) {
        const int64_t as_cols = AS->rank >= 2 ? AS->shape[AS->rank - 1] : (numel(AS) / AR);
        if (as_cols > 0 && (K % as_cols) == 0) a_grp = K / as_cols;
    }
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
    const uint32_t as_dt = AS ? AS->dtype : RAD_F32;
    if (AS && as_dt != RAD_F32 && as_dt != RAD_E8M0 && as_dt != RAD_U8) return RAD_E_DTYPE;
    const uint32_t ws_dt = WS0 ? WS0->dtype : RAD_F32;

    const void *ap = A->data, *w0p = W0->data, *w1p = W1->data;
    const void *ws0p = WS0 ? WS0->data : nullptr, *ws1p = WS1 ? WS1->data : nullptr;
    const void* asp = AS ? AS->data : nullptr;
    const auto* stp = reinterpret_cast<const int32_t*>(ST->data);
    const auto* offp = reinterpret_cast<const int32_t*>(OFF->data);
    auto* yp = reinterpret_cast<uint16_t*>(Y->data);

    if (T >= 16 && dev_caps(*q).has_xmx && N0 == N1 && K0 == K1 && (K0 % 16) == 0 && (w_grp % 16) == 0) {
        const int rc = xpu_launch_moe_gemm_q_xmx(
            *q, MODE, ap, a_dt, asp, as_dt, (int)a_grp,
            w0p, ws0p, w1p, ws1p, ws_dt, stp, offp, yp,
            (int)T, (int)AR, (int)N0, (int)K0, (int)N1, (int)K1, (int)w_grp,
            (int)n_expert, (int)top_k, sorted_a,
            a_ld, as_ld, w0_es, w0_rs, ws0_es, ws0_rs,
            w1_es, w1_rs, ws1_es, ws1_rs, y_ld);
        if (rc == RAD_OK) return RAD_OK;
    }

    constexpr int kSg = 16;
    constexpr int kOutPerWg = 8;
    constexpr int kWg = kSg * kOutPerWg;
    const int64_t total_out = T * N;
    const size_t nwg = (size_t)((total_out + kOutPerWg - 1) / kOutPerWg);
    try {
        sycl_submit_1d(*q, nwg * kWg, kWg, [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(kSg)]] {
            auto sg = it.get_sub_group();
            const int r_in_wg = (int)sg.get_group_linear_id();
            const int lane = (int)sg.get_local_linear_id();
            const int64_t idx = (int64_t)it.get_group_linear_id() * kOutPerWg + r_in_wg;
            if (idx >= total_out) return;
            const int row = (int)(idx / N);
            const int n = (int)(idx - (int64_t)row * N);
            const int stv = stp[row];
            float acc = 0.0f;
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
                                for (int i = lane; i < (int)w_grp; i += kSg)
                                    isum += (int32_t)ar[k0 + i] * (int32_t)br[k0 + i];
                                const float sca = asp ? ld_scale_any(asp, (int64_t)a_row * as_ld + (k0 / (int)a_grp), as_dt) : 1.0f;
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
                                    for (int i = lane; i < (int)w_grp; i += kSg)
                                        fsum += bf2f(ar[k0 + i]) * e4m3_to_f(br[k0 + i]);
                                } else {
                                    const auto* ar = reinterpret_cast<const uint8_t*>(ap) + (int64_t)a_row * a_ld;
                                    for (int i = lane; i < (int)w_grp; i += kSg)
                                        fsum += e4m3_to_f(ar[k0 + i]) * e4m3_to_f(br[k0 + i]);
                                }
                                const float sca = asp ? ld_scale_any(asp, (int64_t)a_row * as_ld + (k0 / (int)a_grp), as_dt) : 1.0f;
                                const float scb = wsp ? ld_scale_any(wsp, ws_off + g, ws_dt) : 1.0f;
                                acc += fsum * (sca * scb);
                            }
                        } else {
                            const auto* ar = reinterpret_cast<const uint8_t*>(ap) + (int64_t)a_row * a_ld;
                            const auto* br = reinterpret_cast<const uint8_t*>(wp) + w_off;
                            for (int g = 0; g < ng; ++g) {
                                const int k0 = g * (int)w_grp;
                                float fsum = 0.0f;
                                for (int i = lane; i < (int)w_grp; i += kSg) {
                                    const int k = k0 + i;
                                    const uint8_t pk = br[k >> 1];
                                    const uint8_t nib = (k & 1) ? (pk >> 4) : (pk & 0xfu);
                                    const float av = (a_dt == RAD_BF16)
                                                         ? bf2f(reinterpret_cast<const uint16_t*>(ap)[(int64_t)a_row * a_ld + k])
                                                         : e4m3_to_f(ar[k]);
                                    fsum += av * fp4_to_f(nib);
                                }
                                const float sca = asp ? ld_scale_any(asp, (int64_t)a_row * as_ld + (k0 / (int)a_grp), as_dt) : 1.0f;
                                const float scb = wsp ? ld_scale_any(wsp, ws_off + g, ws_dt) : 1.0f;
                                acc += fsum * (sca * scb);
                            }
                        }
                    }
                }
            }
            const float sum = sycl::reduce_over_group(sg, acc, sycl::plus<float>());
            if (lane == 0) yp[(int64_t)row * y_ld + n] = f2bf(sum);
        });
        return RAD_OK;
    } catch (...) {
        return RAD_E_DEVICE;
    }
}

}  // namespace

/* ================================================================== FP8 quantizers
 * Vectorized 16B loads + PackedBytes<8> uint32_t FP8 stores + hardware sub-group/group
 * reductions (adapted from vllm-xpu-kernels csrc/quantization/utils.h & fp8_quant.cpp). */
extern "C" int xpu_rad_quant_act_fp8(const RadArgs* a, RadStream stream) {
    auto* q = stream_queue(stream);
    const RadTensor *X = opt(a, 0), *Q = opt(a, 1), *S = opt(a, 2);
    if (!q || !X || !Q || !S) return RAD_E_INVAL;
    if (X->dtype != RAD_BF16 || Q->dtype != RAD_F8E4M3 ||
        (S->dtype != RAD_F32 && S->dtype != RAD_E8M0 && S->dtype != RAD_U8))
        return RAD_E_DTYPE;
    const bool s_e8m0 = (S->dtype == RAD_E8M0 || S->dtype == RAD_U8);
    const int64_t n = geti_or(a, "n", X->shape[X->rank - 1]);
    const int64_t G = geti_or(a, "group", 128);
    const int ue8m0 = s_e8m0 ? 1 : (int)geti_or(a, "ue8m0", 0);
    if (n <= 0 || G <= 0) return RAD_E_SHAPE;
    const int64_t nkb = (n + G - 1) / G;
    int64_t M = 0, Mq = 0, Ms = 0;
    const int64_t x_ld = rows_pitch(X, n, &M);
    const int64_t q_ld = rows_pitch(Q, n, &Mq);
    const int64_t s_ld = rows_pitch(S, nkb, &Ms);
    if (x_ld < 0 || q_ld < 0 || s_ld < 0 || M <= 0 || Mq < M || Ms < M) return RAD_E_STRIDE;

    const auto* xp = reinterpret_cast<const uint16_t*>(X->data);
    auto* qp = reinterpret_cast<uint8_t*>(Q->data);
    void* sp = S->data;
    try {
        /* Fast path: G==128 (or multiple of 8), 16B BF16 load + PackedBytes<8> store, 1 SG16/group! */
        if (G == 128 && (n % 128 == 0) && (x_ld % 8 == 0) && (q_ld % 8 == 0) &&
            is_aligned16(xp) && is_aligned8(qp)) {
            constexpr int kSg = 16;
            constexpr int kGrpsPerWg = 8;
            constexpr int kWg = kSg * kGrpsPerWg;
            const int64_t total_g = M * nkb;
            const size_t nwg = (size_t)((total_g + kGrpsPerWg - 1) / kGrpsPerWg);
            sycl_submit_1d(*q, nwg * kWg, kWg,
                           [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(kSg)]] {
                auto sg = it.get_sub_group();
                const int lane = (int)sg.get_local_linear_id();
                const int64_t gidx = (int64_t)it.get_group_linear_id() * kGrpsPerWg +
                                     (int)sg.get_group_linear_id();
                if (gidx >= total_g) return;
                const int m = (int)(gidx / nkb);
                const int kb = (int)(gidx - (int64_t)m * nkb);
                const int c0 = kb * 128 + lane * 8;
                const vec_n_t<uint16_t, 8> vx =
                    *reinterpret_cast<const vec_n_t<uint16_t, 8>*>(xp + (int64_t)m * x_ld + c0);
                float vals[8];
                float mx = 0.0f;
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    vals[j] = bf2f(vx.val[j]);
                    const float av = sycl::fabs(vals[j]);
                    if (av > mx) mx = av;
                }
                mx = sycl::reduce_over_group(sg, mx, sycl::maximum<float>());
                const float sc = fp8_scale_from_amax(mx, ue8m0);
                const float inv = 1.0f / sc;
                if (lane == 0) st_fp8_scale(sp, (int64_t)m * s_ld + kb, sc, s_e8m0);
                PackedBytes<8> pk;
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const float v = vals[j] * inv;
                    pk.set(j, f_to_e4m3(sycl::fmin(sycl::fmax(v, -448.0f), 448.0f)));
                }
                pk.store(qp + (int64_t)m * q_ld + c0);
            });
            return RAD_OK;
        }

        constexpr int kWg = 64;
        const size_t nwg = (size_t)M * (size_t)nkb;
        sycl_submit_1d(*q, nwg * kWg, kWg, [=](sycl::nd_item<1> it) {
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
            mx = sycl::reduce_over_group(it.get_group(), mx, sycl::maximum<float>());
            const float sc = fp8_scale_from_amax(mx, ue8m0);
            const float inv = 1.0f / sc;
            if (tid == 0) st_fp8_scale(sp, (int64_t)m * s_ld + kb, sc, s_e8m0);
            for (int i = tid; i < len; i += kWg) {
                const float v = bf2f(xp[(int64_t)m * x_ld + k0 + i]) * inv;
                qp[(int64_t)m * q_ld + k0 + i] = f_to_e4m3(sycl::fmin(sycl::fmax(v, -448.0f), 448.0f));
            }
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
    if (X->dtype != RAD_BF16 || Q->dtype != RAD_F8E4M3 ||
        (S->dtype != RAD_F32 && S->dtype != RAD_E8M0 && S->dtype != RAD_U8))
        return RAD_E_DTYPE;
    const bool s_e8m0 = (S->dtype == RAD_E8M0 || S->dtype == RAD_U8);
    if (RES && RES->dtype != RAD_BF16) return RAD_E_DTYPE;
    if (OB && OB->dtype != RAD_BF16) return RAD_E_DTYPE;
    const int64_t n = geti_or(a, "n", W->shape[W->rank - 1]);
    const int64_t G = geti_or(a, "group", 128);
    const int ue8m0 = s_e8m0 ? 1 : (int)geti_or(a, "ue8m0", 0);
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
    void* sp = S->data;
    auto* obp = OB ? reinterpret_cast<uint16_t*>(OB->data) : nullptr;
    try {
        /* Fast path: G==128, n%128==0, 1 SG16 owns each 128-element group (16x8B),
         * single WG reduces RMS over row, then each SG quantizes its groups in registers
         * with PackedBytes<8> stores (zero per-group WG barriers!). */
        if (G == 128 && (n % 128 == 0) && (x_ld % 8 == 0) && (q_ld % 8 == 0) &&
            (!resp || (r_ld % 8 == 0 && is_aligned16(resp))) &&
            (!obp || (ob_ld % 8 == 0 && is_aligned16(obp))) &&
            is_aligned16(xp) && is_aligned8(qp)) {
            constexpr int kSg = 16;
            const int wg = std::min(dev_caps(*q).max_wg_size, std::max(kSg, std::min(256, (int)nkb * kSg)));
            const int nsg = wg / kSg;
            sycl_submit_1d(*q, (size_t)M * (size_t)wg, (size_t)wg,
                           [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(kSg)]] {
                auto sg = it.get_sub_group();
                const int m = (int)it.get_group_linear_id();
                const int sg_id = (int)sg.get_group_linear_id();
                const int lane = (int)sg.get_local_linear_id();
                float ss = 0.0f;
                for (int kb = sg_id; kb < (int)nkb; kb += nsg) {
                    const int c0 = kb * 128 + lane * 8;
                    vec_n_t<uint16_t, 8> vx =
                        *reinterpret_cast<const vec_n_t<uint16_t, 8>*>(xp + (int64_t)m * x_ld + c0);
                    if (resp) {
                        const vec_n_t<uint16_t, 8> vr =
                            *reinterpret_cast<const vec_n_t<uint16_t, 8>*>(resp + (int64_t)m * r_ld + c0);
#pragma unroll
                        for (int j = 0; j < 8; ++j) {
                            const uint16_t sb = f2bf(bf2f(vx.val[j]) + bf2f(vr.val[j]));
                            vx.val[j] = sb;
                            const float fv = bf2f(sb);
                            ss += fv * fv;
                        }
                        *reinterpret_cast<vec_n_t<uint16_t, 8>*>(resp + (int64_t)m * r_ld + c0) = vx;
                    } else {
#pragma unroll
                        for (int j = 0; j < 8; ++j) {
                            const float fv = bf2f(vx.val[j]);
                            ss += fv * fv;
                        }
                    }
                }
                ss = sycl::reduce_over_group(it.get_group(), ss, sycl::plus<float>());
                const float rsc = sycl::rsqrt(ss / (float)n + eps);
                for (int kb = sg_id; kb < (int)nkb; kb += nsg) {
                    const int c0 = kb * 128 + lane * 8;
                    const vec_n_t<uint16_t, 8> src =
                        *reinterpret_cast<const vec_n_t<uint16_t, 8>*>(
                            (resp ? (resp + (int64_t)m * r_ld) : (xp + (int64_t)m * x_ld)) + c0);
                    vec_n_t<uint16_t, 8> yb;
                    float yv[8];
                    float mx = 0.0f;
#pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        const int c = c0 + j;
                        const float g = (wf32 ? reinterpret_cast<const float*>(wp)[c]
                                              : bf2f(reinterpret_cast<const uint16_t*>(wp)[c])) + wadd;
                        yb.val[j] = f2bf((bf2f(src.val[j]) * rsc) * g);
                        yv[j] = bf2f(yb.val[j]);
                        const float av = sycl::fabs(yv[j]);
                        if (av > mx) mx = av;
                    }
                    if (obp) *reinterpret_cast<vec_n_t<uint16_t, 8>*>(obp + (int64_t)m * ob_ld + c0) = yb;
                    mx = sycl::reduce_over_group(sg, mx, sycl::maximum<float>());
                    const float sc = fp8_scale_from_amax(mx, ue8m0);
                    const float inv = 1.0f / sc;
                    if (lane == 0) st_fp8_scale(sp, (int64_t)m * s_ld + kb, sc, s_e8m0);
                    PackedBytes<8> pk;
#pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        const float v = yv[j] * inv;
                        pk.set(j, f_to_e4m3(sycl::fmin(sycl::fmax(v, -448.0f), 448.0f)));
                    }
                    pk.store(qp + (int64_t)m * q_ld + c0);
                }
            });
            return RAD_OK;
        }

        constexpr int kWg = 256;
        sycl_submit_1d(*q, (size_t)M * kWg, kWg, [=](sycl::nd_item<1> it) {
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
            ss = sycl::reduce_over_group(it.get_group(), ss, sycl::plus<float>());
            const float rsc = sycl::rsqrt(ss / (float)n + eps);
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
                    const float yv = sycl::fabs(bf2f(yb));
                    if (yv > mx) mx = yv;
                }
                mx = sycl::reduce_over_group(it.get_group(), mx, sycl::maximum<float>());
                const float sc = fp8_scale_from_amax(mx, ue8m0);
                const float inv = 1.0f / sc;
                if (tid == 0) st_fp8_scale(sp, (int64_t)m * s_ld + kb, sc, s_e8m0);
                for (int i = tid; i < len; i += kWg) {
                    const int c = k0 + i;
                    const float srcv = resp ? bf2f(resp[(int64_t)m * r_ld + c])
                                            : bf2f(xp[(int64_t)m * x_ld + c]);
                    const float g = (wf32 ? reinterpret_cast<const float*>(wp)[c]
                                          : bf2f(reinterpret_cast<const uint16_t*>(wp)[c])) + wadd;
                    const float yv = bf2f(f2bf((srcv * rsc) * g)) * inv;
                    qp[(int64_t)m * q_ld + c] = f_to_e4m3(sycl::fmin(sycl::fmax(yv, -448.0f), 448.0f));
                }
            }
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
    if (GU->dtype != RAD_BF16 || Q->dtype != RAD_F8E4M3 ||
        (S->dtype != RAD_F32 && S->dtype != RAD_E8M0 && S->dtype != RAD_U8))
        return RAD_E_DTYPE;
    const bool s_e8m0 = (S->dtype == RAD_E8M0 || S->dtype == RAD_U8);
    if (Y && Y->dtype != RAD_BF16) return RAD_E_DTYPE;
    const int64_t n = geti_or(a, "n", Q->shape[Q->rank - 1]);
    const int64_t G = geti_or(a, "group", 128);
    const int ue8m0 = s_e8m0 ? 1 : (int)geti_or(a, "ue8m0", 0);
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
    void* sp = S->data;
    try {
        /* Fast path: G==128, single-pass register-cached gated_quant_fp8 with PackedBytes<8>! */
        if (G == 128 && (n % 128 == 0) && (gu_ld % 8 == 0) && (q_ld % 8 == 0) &&
            (!yp || (y_ld % 8 == 0 && is_aligned16(yp))) && is_aligned16(gup) && is_aligned8(qp)) {
            constexpr int kSg = 16;
            constexpr int kGrpsPerWg = 8;
            constexpr int kWg = kSg * kGrpsPerWg;
            const int64_t total_g = M * nkb;
            const size_t nwg = (size_t)((total_g + kGrpsPerWg - 1) / kGrpsPerWg);
            sycl_submit_1d(*q, nwg * kWg, kWg,
                           [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(kSg)]] {
                auto sg = it.get_sub_group();
                const int lane = (int)sg.get_local_linear_id();
                const int64_t gidx = (int64_t)it.get_group_linear_id() * kGrpsPerWg +
                                     (int)sg.get_group_linear_id();
                if (gidx >= total_g) return;
                const int m = (int)(gidx / nkb);
                const int kb = (int)(gidx - (int64_t)m * nkb);
                const int c0 = kb * 128 + lane * 8;
                const vec_n_t<uint16_t, 8> vg =
                    *reinterpret_cast<const vec_n_t<uint16_t, 8>*>(gup + (int64_t)m * gu_ld + c0);
                const vec_n_t<uint16_t, 8> vu =
                    *reinterpret_cast<const vec_n_t<uint16_t, 8>*>(gup + (int64_t)m * gu_ld + n + c0);
                vec_n_t<uint16_t, 8> vy;
                float vals[8];
                float mx = 0.0f;
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    float g = bf2f(vg.val[j]);
                    float u = bf2f(vu.val[j]);
                    if (gcap > 0.0f) g = sycl::fmin(g, gcap);
                    if (ucap > 0.0f) u = sycl::fmin(sycl::fmax(u, -ucap), ucap);
                    float ga = 0.0f;
                    if (mode == 0) ga = act_silu(g);
                    else if (mode == 1) ga = act_sigmoid(g);
                    else ga = act_silu(g) * (u + 1.0f);
                    const uint16_t hb = (mode == 2) ? f2bf(ga) : f2bf(bf2f(f2bf(ga)) * u);
                    vy.val[j] = hb;
                    vals[j] = bf2f(hb);
                    const float av = sycl::fabs(vals[j]);
                    if (av > mx) mx = av;
                }
                if (yp) *reinterpret_cast<vec_n_t<uint16_t, 8>*>(yp + (int64_t)m * y_ld + c0) = vy;
                mx = sycl::reduce_over_group(sg, mx, sycl::maximum<float>());
                const float sc = fp8_scale_from_amax(mx, ue8m0);
                const float inv = 1.0f / sc;
                if (lane == 0) st_fp8_scale(sp, (int64_t)m * s_ld + kb, sc, s_e8m0);
                PackedBytes<8> pk;
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const float v = vals[j] * inv;
                    pk.set(j, f_to_e4m3(sycl::fmin(sycl::fmax(v, -448.0f), 448.0f)));
                }
                pk.store(qp + (int64_t)m * q_ld + c0);
            });
            return RAD_OK;
        }

        constexpr int kWg = 64;
        const size_t nwg = (size_t)M * (size_t)nkb;
        sycl_submit_1d(*q, nwg * kWg, kWg, [=](sycl::nd_item<1> it) {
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
            mx = sycl::reduce_over_group(it.get_group(), mx, sycl::maximum<float>());
            const float sc = fp8_scale_from_amax(mx, ue8m0);
            const float inv = 1.0f / sc;
            if (tid == 0) st_fp8_scale(sp, (int64_t)m * s_ld + kb, sc, s_e8m0);
            for (int i = tid; i < len; i += kWg) {
                const float v = eval_gu(k0 + i) * inv;
                qp[(int64_t)m * q_ld + k0 + i] = f_to_e4m3(sycl::fmin(sycl::fmax(v, -448.0f), 448.0f));
            }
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
    try {
        if (G == 128 && (x_ld % 8 == 0) && (q_ld % 8 == 0) && is_aligned16(xp) && is_aligned8(qp)) {
            constexpr int kSg = 16;
            constexpr int kGrpsPerWg = 8;
            constexpr int kWg = kSg * kGrpsPerWg;
            const int64_t total_g = M * ng;
            const size_t nwg = (size_t)((total_g + kGrpsPerWg - 1) / kGrpsPerWg);
            sycl_submit_1d(*q, nwg * kWg, kWg,
                           [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(kSg)]] {
                auto sg = it.get_sub_group();
                const int lane = (int)sg.get_local_linear_id();
                const int64_t gidx = (int64_t)it.get_group_linear_id() * kGrpsPerWg +
                                     (int)sg.get_group_linear_id();
                if (gidx >= total_g) return;
                const int m = (int)(gidx / ng);
                const int g = (int)(gidx - (int64_t)m * ng);
                const int c0 = g * 128 + lane * 8;
                const vec_n_t<uint16_t, 8> vx =
                    *reinterpret_cast<const vec_n_t<uint16_t, 8>*>(xp + (int64_t)m * x_ld + c0);
                float vals[8];
                float mx = 0.0f;
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    vals[j] = bf2f(vx.val[j]);
                    const float av = sycl::fabs(vals[j]);
                    if (av > mx) mx = av;
                }
                mx = sycl::reduce_over_group(sg, mx, sycl::maximum<float>());
                const float sc = mx > 0.0f ? (mx / 127.0f) : 1.0f;
                const float inv = mx > 0.0f ? (1.0f / sc) : 0.0f;
                if (lane == 0) sp[(int64_t)m * s_ld + g] = sc;
                PackedBytes<8> pk;
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const float qv = sycl::rint(vals[j] * inv);
                    pk.set(j, (uint8_t)(int8_t)(int)sycl::fmin(sycl::fmax(qv, -127.0f), 127.0f));
                }
                pk.store(qp + (int64_t)m * q_ld + c0);
            });
            return RAD_OK;
        }
        constexpr int kWg = 64;
        const size_t nwg = (size_t)M * (size_t)ng;
        sycl_submit_1d(*q, nwg * kWg, kWg, [=](sycl::nd_item<1> it) {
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
            mx = sycl::reduce_over_group(it.get_group(), mx, sycl::maximum<float>());
            const float sc = mx > 0.0f ? (mx / 127.0f) : 1.0f;
            const float inv = mx > 0.0f ? (1.0f / sc) : 0.0f;
            if (tid == 0) sp[(int64_t)m * s_ld + g] = sc;
            for (int i = tid; i < (int)G; i += kWg) {
                const float qv = sycl::rint(bf2f(xp[(int64_t)m * x_ld + k0 + i]) * inv);
                qp[(int64_t)m * q_ld + k0 + i] = (int8_t)(int)sycl::fmin(sycl::fmax(qv, -127.0f), 127.0f);
            }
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
                mx = sycl::reduce_over_group(it.get_group(), mx, sycl::maximum<float>());
                const float sc = mx > 0.0f ? (mx / 127.0f) : 1.0f;
                const float inv = mx > 0.0f ? (1.0f / sc) : 0.0f;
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
                ss = sycl::reduce_over_group(it.get_group(), ss, sycl::plus<float>());
                const float rsc = sycl::rsqrt(ss / (float)n + eps);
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
                    mx = sycl::reduce_over_group(it.get_group(), mx, sycl::maximum<float>());
                    const float sc = mx > 0.0f ? (mx / 127.0f) : 1.0f;
                    const float inv = mx > 0.0f ? (1.0f / sc) : 0.0f;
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
                mx = sycl::reduce_over_group(it.get_group(), mx, sycl::maximum<float>());
                const float sc = mx > 0.0f ? (mx / 127.0f) : 1.0f;
                const float inv = mx > 0.0f ? (1.0f / sc) : 0.0f;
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

/* ================================================================== router_topk
 * Softmax + exact tie-broken top-k using vLLM's 2x32-bit sub-group reduction
 * (vllm-xpu-kernels csrc/moe/moe_topk_funcs.h), avoiding Intel Xe 64-bit SG hang. */
extern "C" int xpu_rad_router_topk(const RadArgs* a, RadStream stream) {
    auto* q = stream_queue(stream);
    if (!q || !a || a->n_t < 3) return RAD_E_INVAL;
    const RadTensor *LG = opt(a, 0), *IDS = opt(a, 1), *W = opt(a, 2);
    if (!LG || !IDS || !W) return RAD_E_INVAL;
    if ((LG->dtype != RAD_BF16 && LG->dtype != RAD_F32 && LG->dtype != RAD_F16) ||
        IDS->dtype != RAD_I32 || W->dtype != LG->dtype)
        return RAD_E_DTYPE;

    const int64_t n_expert = geti_or(a, "n_expert", LG->rank >= 2 ? LG->shape[LG->rank - 1] : 0);
    const int64_t top_k = geti_or(a, "top_k", 1);
    const int norm = (int)geti_or(a, "norm", 0);
    if (n_expert <= 0 || n_expert > 1024 || top_k <= 0 || top_k > n_expert || top_k > 32)
        return RAD_E_SHAPE;

    int64_t M = 0, Mi = 0, Mw = 0;
    const int64_t lg_ld = rows_pitch(LG, n_expert, &M);
    const int64_t id_ld = rows_pitch(IDS, top_k, &Mi);
    const int64_t w_ld  = rows_pitch(W, top_k, &Mw);
    if (lg_ld < 0 || id_ld < 0 || w_ld < 0 || M <= 0 || Mi < M || Mw < M) return RAD_E_STRIDE;

    const uint32_t dt = LG->dtype;
    const void* lgp = LG->data;
    auto* idp = reinterpret_cast<int32_t*>(IDS->data);
    void* wp = W->data;

    /* 1 sub-group of 16 lanes per token row; 8 rows per work-group (128 threads). */
    constexpr int kSg = 16;
    constexpr int kRowsPerWg = 8;
    constexpr int kWg = kSg * kRowsPerWg;
    const size_t nwg = (size_t)((M + kRowsPerWg - 1) / kRowsPerWg);
    try {
        sycl_submit_1d(*q, nwg * kWg, kWg,
                       [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(kSg)]] {
            auto sg = it.get_sub_group();
            const int lane = (int)sg.get_local_linear_id();
            const int m = (int)it.get_group_linear_id() * kRowsPerWg + (int)sg.get_group_linear_id();
            if (m >= (int)M) return;

            float mx = -1e38f;
            for (int e = lane; e < (int)n_expert; e += kSg) {
                const float v = ld_any(lgp, (int64_t)m * lg_ld + e, dt);
                if (v > mx) mx = v;
            }
            mx = sycl::reduce_over_group(sg, mx, sycl::maximum<float>());

            float sum = 0.0f;
            for (int e = lane; e < (int)n_expert; e += kSg) {
                const float v = ld_any(lgp, (int64_t)m * lg_ld + e, dt);
                sum += sycl::exp(v - mx);
            }
            sum = sycl::reduce_over_group(sg, sum, sycl::plus<float>());
            const float inv = sum > 0.0f ? (1.0f / sum) : 0.0f;

            /* Exact iterative top-k matching ref_router_topk's tie-break (smaller index wins). */
            float prev_v = 1e38f;
            int prev_i = -1;
            float w_kept[32];
            int i_kept[32];
            float wsum = 0.0f;
            int kept = 0;
            for (int r = 0; r < (int)top_k; ++r) {
                float best_v = -1e38f;
                int best_i = 0x7fffffff;
                for (int e = lane; e < (int)n_expert; e += kSg) {
                    const float v = ld_any(lgp, (int64_t)m * lg_ld + e, dt);
                    const bool eligible = (r == 0) || (v < prev_v) || (v == prev_v && e > prev_i);
                    if (eligible && (v > best_v || (v == best_v && e < best_i))) {
                        best_v = v;
                        best_i = e;
                    }
                }
                /* 2x32-bit reduction (vllm moe_topk_funcs.h) — never 64-bit reduce_over_group! */
                const float win_v = sycl::reduce_over_group(sg, best_v, sycl::maximum<float>());
                const int cand_i = (best_v == win_v) ? best_i : 0x7fffffff;
                const int win_i = sycl::reduce_over_group(sg, cand_i, sycl::minimum<int>());
                if (win_i >= (int)n_expert) break;
                prev_v = win_v;
                prev_i = win_i;
                const float p = sycl::exp(win_v - mx) * inv;
                w_kept[kept] = p;
                i_kept[kept] = win_i;
                wsum += p;
                ++kept;
            }
            if (lane == 0) {
                const float renorm = (norm && wsum > 0.0f) ? (1.0f / wsum) : 1.0f;
                for (int r = 0; r < kept; ++r) {
                    idp[(int64_t)m * id_ld + r] = i_kept[r];
                    st_any(wp, (int64_t)m * w_ld + r, w_kept[r] * renorm, dt);
                }
            }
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

    /* Engage XMX DPAS Grouped MoE GEMM on Arc / PVC / Xe2 / Xe3 hardware. */
    if (dev_caps(*q).has_xmx && T >= 16 && (K % 16 == 0)) {
        const int rc = xpu_launch_moe_gemm_xmx_bf16(
            *q, ap, wp, stp, offp, yp, (int)T, (int)N, (int)K,
            (int)n_expert, (int)top_k, sorted_a, a_ld, w_es, w_rs, y_ld);
        if (rc == RAD_OK) return RAD_OK;
    }

    constexpr int kSg = 16;
    constexpr int kOutPerWg = 8;
    constexpr int kWg = kSg * kOutPerWg;
    const int64_t total_out = T * N;
    const size_t nwg = (size_t)((total_out + kOutPerWg - 1) / kOutPerWg);
    try {
        sycl_submit_1d(*q, nwg * kWg, kWg, [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(kSg)]] {
            auto sg = it.get_sub_group();
            const int r_in_wg = (int)sg.get_group_linear_id();
            const int lane = (int)sg.get_local_linear_id();
            const int64_t idx = (int64_t)it.get_group_linear_id() * kOutPerWg + r_in_wg;
            if (idx >= total_out) return;
            const int row = (int)(idx / N);
            const int n = (int)(idx - (int64_t)row * N);
            const int stv = stp[row];
            float acc = 0.0f;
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
                        const uint16_t* ar = ap + (int64_t)a_row * a_ld;
                        const uint16_t* wr = wp + (int64_t)lo * w_es + (int64_t)n * w_rs;
                        for (int k = lane; k < (int)K; k += kSg) acc += bf2f(ar[k]) * bf2f(wr[k]);
                    }
                }
            }
            const float sum = sycl::reduce_over_group(sg, acc, sycl::plus<float>());
            if (lane == 0) yp[(int64_t)row * y_ld + n] = f2bf(sum);
        });
        return RAD_OK;
    } catch (...) {
        return RAD_E_DEVICE;
    }
}

extern "C" int xpu_rad_moe_gemm_q_i8(const RadArgs* a, RadStream s)    { return launch_moe_gemm_q<XMQ_I8>(a, s); }
extern "C" int xpu_rad_moe_gemm_q_fp8(const RadArgs* a, RadStream s)   { return launch_moe_gemm_q<XMQ_FP8>(a, s); }
extern "C" int xpu_rad_moe_gemm_q_mxfp4(const RadArgs* a, RadStream s) { return launch_moe_gemm_q<XMQ_MXFP4>(a, s); }

/* Parallel GPU MoE stable counting-sort scatter (adapted from vllm-xpu-kernels
 * csrc/moe/remap_hidden_states.cpp: parallel SLM histogram + exclusive_scan_over_group +
 * parallel stable slot ranking — replaces previous serial single_task!). */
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

    const char* prot_s = gets(a, "protect");
    const int32_t* place_dev = nullptr;
    if (prot_s && *prot_s) {
        std::vector<int32_t> place_h;
        if (!parse_protect_places(prot_s, n_expert, place_h)) return RAD_E_SHAPE;
        int32_t* pb = moe_scratch().ensure_place(*q, (size_t)n_expert);
        if (!pb) return RAD_E_NOMEM;
        q->memcpy(pb, place_h.data(), (size_t)n_expert * sizeof(int32_t));
        place_dev = pb;
    }

    const auto* eidp = reinterpret_cast<const int32_t*>(EID->data);
    auto* stp = reinterpret_cast<int32_t*>(ST->data);
    auto* offp = reinterpret_cast<int32_t*>(OFF->data);
    auto* cntp = reinterpret_cast<int32_t*>(CNT->data);
    const int ne = (int)n_expert;
    const int tot = (int)total;
    const int ebase = (int)expert_base;
    try {
        /* Phase 1: Single work-group parallel SLM histogram + exclusive_scan_over_group. */
        constexpr int kWg = 256;
        q->submit([&](sycl::handler& h) {
            sycl::local_accessor<int32_t, 1> sCnt(sycl::range<1>(512), h);
            h.parallel_for(sycl::nd_range<1>(kWg, kWg), [=](sycl::nd_item<1> it) {
                const int tid = (int)it.get_local_linear_id();
                for (int e = tid; e < ne; e += kWg) sCnt[e] = 0;
                sycl::group_barrier(it.get_group());

                for (int i = tid; i < tot; i += kWg) {
                    const int raw = eidp[i] - ebase;
                    if (raw >= 0 && raw < ne) {
                        const int e = place_dev ? place_dev[raw] : raw;
                        sycl::atomic_ref<int32_t, sycl::memory_order::relaxed,
                                         sycl::memory_scope::work_group,
                                         sycl::access::address_space::local_space>(sCnt[e])
                            .fetch_add(1);
                    }
                }
                sycl::group_barrier(it.get_group());

                /* Parallel prefix scan over sCnt[0..ne) (vllm expert_prefix_scan). */
                const int per = (ne + kWg - 1) / kWg;
                const int b0 = sycl::min(ne, tid * per);
                const int b1 = sycl::min(ne, b0 + per);
                int32_t chunk_sum = 0;
                for (int e = b0; e < b1; ++e) {
                    const int32_t c = sCnt[e];
                    cntp[e] = c;
                    chunk_sum += c;
                }
                int32_t run = sycl::exclusive_scan_over_group(
                    it.get_group(), chunk_sum, sycl::plus<int32_t>());
                for (int e = b0; e < b1; ++e) {
                    const int32_t c = sCnt[e];
                    offp[e] = run;
                    run += c;
                }
                if (tid == kWg - 1) offp[ne] = run;
            });
        });

        /* Phase 2: Parallel stable slot scatter — each work-group handles a block of experts or
         * each slot computes its exact stable rank when total <= 1024 (vllm LocalCount). */
        if (tot <= 1024) {
            const size_t global = (size_t)((tot + kWg - 1) / kWg) * kWg;
            sycl_submit_1d(*q, global, kWg, [=](sycl::nd_item<1> it) {
                const int p = (int)it.get_global_linear_id();
                if (p >= tot) return;
                const int valid_total = offp[ne];
                if (p >= valid_total) stp[p] = -1;
                const int raw = eidp[p] - ebase;
                if (raw < 0 || raw >= ne) return;
                const int e = place_dev ? place_dev[raw] : raw;
                int rank = 0;
                for (int i = 0; i < p; ++i) {
                    const int ri = eidp[i] - ebase;
                    if (ri == raw) ++rank;
                }
                stp[offp[e] + rank] = p;
            });
        } else {
            /* Large batch: 1 thread per expert scans its own slots stably in parallel! */
            const size_t global = (size_t)((ne + 63) / 64) * 64;
            sycl_submit_1d(*q, global, 64, [=](sycl::nd_item<1> it) {
                const int e = (int)it.get_global_linear_id();
                if (e == 0) {
                    for (int i = offp[ne]; i < tot; ++i) stp[i] = -1;
                }
                if (e >= ne) return;
                int cur = offp[e];
                const int end = offp[e + 1];
                if (cur >= end) return;
                for (int i = 0; i < tot && cur < end; ++i) {
                    const int raw = eidp[i] - ebase;
                    if (raw >= 0 && raw < ne) {
                        const int pe = place_dev ? place_dev[raw] : raw;
                        if (pe == e) stp[cur++] = i;
                    }
                }
            });
        }
        return RAD_OK;
    } catch (...) {
        return RAD_E_DEVICE;
    }
}

/* SIMD16 vectorized MoE Gather (adapted from vllm-xpu-kernels csrc/moe/moe_gather.cpp):
 *  Phase 1: O(total) parallel inverse map inv_map[sorted_tok[r]] = r (eliminates old O(M^2*n) scan!)
 *  Phase 2: 16-byte vectorized vec_n_t<uint16_t, 8> SIMD16 gather with branchless all_valid loop! */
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
    if (n <= 0 || top_k <= 0 || top_k > 64 || y_ld < 0 || ye_ld < 0 || sh_ld < 0 ||
        M <= 0 || Mye < total)
        return RAD_E_STRIDE;

    const bool ew_f32 = (EW->dtype == RAD_F32);
    const bool sg_f32 = SG ? (SG->dtype == RAD_F32) : true;
    const auto* yep = reinterpret_cast<const uint16_t*>(YE->data);
    const void* ewp = EW->data;
    const auto* stp = reinterpret_cast<const int32_t*>(ST->data);
    const auto* shp = SH ? reinterpret_cast<const uint16_t*>(SH->data) : nullptr;
    const void* sgp = SG ? SG->data : nullptr;
    auto* yp = reinterpret_cast<uint16_t*>(Y->data);
    const int tot = (int)total;
    const int tk = (int)top_k;
    try {
        const bool can_vec8 = (n % 8 == 0) && (y_ld % 8 == 0) && (ye_ld % 8 == 0) &&
                              (!shp || (sh_ld % 8 == 0 && is_aligned16(shp))) &&
                              is_aligned16(yep) && is_aligned16(yp);

        /* Fast single-launch path for decode / small batches (tot <= 64): eliminates 2x inv_map
         * launch floors (~20 us) by resolving rows[k] directly in registers in 1 kernel! */
        if (can_vec8 && tot <= 64) {
            const int nv = (int)(n / 8);
            const int64_t yv_ld = y_ld / 8, yev_ld = ye_ld / 8, shv_ld = sh_ld / 8;
            const auto* yev = reinterpret_cast<const vec_n_t<uint16_t, 8>*>(yep);
            const auto* shv = shp ? reinterpret_cast<const vec_n_t<uint16_t, 8>*>(shp) : nullptr;
            auto* yv = reinterpret_cast<vec_n_t<uint16_t, 8>*>(yp);
            const int wg = std::min(dev_caps(*q).max_wg_size, std::max(16, ((nv + 15) / 16) * 16));
            sycl_submit_1d(*q, (size_t)M * (size_t)wg, (size_t)wg,
                           [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
                const int m = (int)it.get_group_linear_id();
                const int tid = (int)it.get_local_linear_id();
                const int base = m * tk;
                int rows[64];
                float ws[64];
                for (int k = 0; k < tk; ++k) {
                    rows[k] = -1;
                    ws[k] = ew_f32 ? reinterpret_cast<const float*>(ewp)[base + k]
                                   : bf2f(reinterpret_cast<const uint16_t*>(ewp)[base + k]);
                }
                for (int r = 0; r < tot; ++r) {
                    const int s = stp[r];
                    if (s >= base && s < base + tk) rows[s - base] = r;
                }
                bool all_valid = true;
                for (int k = 0; k < tk; ++k) all_valid &= (rows[k] >= 0);
                const float sg_scale = (shv && sgp)
                    ? act_sigmoid(sg_f32 ? reinterpret_cast<const float*>(sgp)[m]
                                         : bf2f(reinterpret_cast<const uint16_t*>(sgp)[m]))
                    : 1.0f;

                for (int c = tid; c < nv; c += wg) {
                    float acc[8] = { 0, 0, 0, 0, 0, 0, 0, 0 };
                    if (all_valid) {
                        for (int k = 0; k < tk; ++k) {
                            const vec_n_t<uint16_t, 8> v = yev[(int64_t)rows[k] * yev_ld + c];
                            const float w = ws[k];
#pragma unroll
                            for (int j = 0; j < 8; ++j) acc[j] += bf2f(v.val[j]) * w;
                        }
                    } else {
                        for (int k = 0; k < tk; ++k) {
                            if (rows[k] < 0) continue;
                            const vec_n_t<uint16_t, 8> v = yev[(int64_t)rows[k] * yev_ld + c];
                            const float w = ws[k];
#pragma unroll
                            for (int j = 0; j < 8; ++j) acc[j] += bf2f(v.val[j]) * w;
                        }
                    }
                    if (shv) {
                        const vec_n_t<uint16_t, 8> sv = shv[(int64_t)m * shv_ld + c];
#pragma unroll
                        for (int j = 0; j < 8; ++j) acc[j] += bf2f(sv.val[j]) * sg_scale;
                    }
                    vec_n_t<uint16_t, 8> out;
#pragma unroll
                    for (int j = 0; j < 8; ++j) out.val[j] = f2bf(acc[j]);
                    yv[(int64_t)m * yv_ld + c] = out;
                }
            });
            return RAD_OK;
        }

        int32_t* inv_map = moe_scratch().ensure_inv(*q, (size_t)total);
        if (!inv_map) return RAD_E_NOMEM;

        /* Phase 1: Initialize inv_map to -1 and invert sorted_tok in O(total). */
        constexpr size_t kInitWg = 256;
        const size_t init_g = (size_t)((tot + (int)kInitWg - 1) / (int)kInitWg) * kInitWg;
        sycl_submit_1d(*q, init_g, kInitWg, [=](sycl::nd_item<1> it) {
            const int r = (int)it.get_global_linear_id();
            if (r < tot) inv_map[r] = -1;
        });
        sycl_submit_1d(*q, init_g, kInitWg, [=](sycl::nd_item<1> it) {
            const int r = (int)it.get_global_linear_id();
            if (r < tot) {
                const int slot = stp[r];
                if (slot >= 0 && slot < tot) inv_map[slot] = r;
            }
        });

        /* Phase 2: Vectorized 16B SIMD16 MoeGather (vllm-xpu-kernels moe_gather.cpp). */
        if (can_vec8) {
            const int nv = (int)(n / 8);
            const int64_t yv_ld = y_ld / 8, yev_ld = ye_ld / 8, shv_ld = sh_ld / 8;
            const auto* yev = reinterpret_cast<const vec_n_t<uint16_t, 8>*>(yep);
            const auto* shv = shp ? reinterpret_cast<const vec_n_t<uint16_t, 8>*>(shp) : nullptr;
            auto* yv = reinterpret_cast<vec_n_t<uint16_t, 8>*>(yp);
            const int wg = std::min(dev_caps(*q).max_wg_size, std::max(16, ((nv + 15) / 16) * 16));
            sycl_submit_1d(*q, (size_t)M * (size_t)wg, (size_t)wg,
                           [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
                const int m = (int)it.get_group_linear_id();
                const int tid = (int)it.get_local_linear_id();
                int rows[64];
                float ws[64];
                bool all_valid = true;
                for (int k = 0; k < tk; ++k) {
                    const int slot = m * tk + k;
                    rows[k] = inv_map[slot];
                    ws[k] = ew_f32 ? reinterpret_cast<const float*>(ewp)[slot]
                                   : bf2f(reinterpret_cast<const uint16_t*>(ewp)[slot]);
                    all_valid &= (rows[k] >= 0);
                }
                const float sg_scale = (shv && sgp)
                    ? act_sigmoid(sg_f32 ? reinterpret_cast<const float*>(sgp)[m]
                                         : bf2f(reinterpret_cast<const uint16_t*>(sgp)[m]))
                    : 1.0f;

                for (int c = tid; c < nv; c += wg) {
                    float acc[8] = { 0, 0, 0, 0, 0, 0, 0, 0 };
                    if (all_valid) {
                        for (int k = 0; k < tk; ++k) {
                            const vec_n_t<uint16_t, 8> v = yev[(int64_t)rows[k] * yev_ld + c];
                            const float w = ws[k];
#pragma unroll
                            for (int j = 0; j < 8; ++j) acc[j] += bf2f(v.val[j]) * w;
                        }
                    } else {
                        for (int k = 0; k < tk; ++k) {
                            if (rows[k] < 0) continue;
                            const vec_n_t<uint16_t, 8> v = yev[(int64_t)rows[k] * yev_ld + c];
                            const float w = ws[k];
#pragma unroll
                            for (int j = 0; j < 8; ++j) acc[j] += bf2f(v.val[j]) * w;
                        }
                    }
                    if (shv) {
                        const vec_n_t<uint16_t, 8> sv = shv[(int64_t)m * shv_ld + c];
#pragma unroll
                        for (int j = 0; j < 8; ++j) acc[j] += bf2f(sv.val[j]) * sg_scale;
                    }
                    vec_n_t<uint16_t, 8> out;
#pragma unroll
                    for (int j = 0; j < 8; ++j) out.val[j] = f2bf(acc[j]);
                    yv[(int64_t)m * yv_ld + c] = out;
                }
            });
            return RAD_OK;
        }

        sycl_submit(*q, sycl::range<2>((size_t)M, (size_t)n), [=](sycl::id<2> id) {
            const int m = (int)id[0], c = (int)id[1];
            float sum = 0.0f;
            for (int slot = 0; slot < tk; ++slot) {
                const int target = m * tk + slot;
                const int row = inv_map[target];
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

/* ================================================================== GDN (conv_update, gated_rmsnorm,
 * kkt_solve, chunk_scan, recurrent_update) */

/* gdn_conv_update: rolling-window causal depthwise conv1d + SiLU (adapted from vllm-xpu-kernels
 * csrc/xpu/gdn_attn/causal_conv1d.hpp, matching ref_gdn_conv_update speculative rollback contract). */
extern "C" int xpu_rad_gdn_conv_update(const RadArgs* a, RadStream stream) {
    auto* q = stream_queue(stream);
    if (!q || !a || !a->t || a->n_t < 10) return RAD_E_INVAL;
    const RadTensor *X = opt(a, 0), *W = opt(a, 1), *B = opt(a, 2), *CS = opt(a, 3),
                    *SI = opt(a, 4), *NA = opt(a, 5), *CU = opt(a, 6),
                    *Q = opt(a, 7), *K = opt(a, 8), *V = opt(a, 9);
    if (!X || !W || !CS || !CU || !Q || !K || !V) return RAD_E_INVAL;
    if (CU->dtype != RAD_I32) return RAD_E_DTYPE;

    const int64_t head_k = geti_or(a, "head_k", 0);
    const int64_t head_v = geti_or(a, "head_v", 0);
    const int64_t width = geti_or(a, "conv_width", 0);
    if (head_k <= 0 || head_v <= 0 || width <= 0 || width - 1 > kConvHistMax) return RAD_E_SHAPE;

    const int64_t N = numel(CU) - 1;
    if (N <= 0) return RAD_E_SHAPE;
    const int64_t T = Q->rank >= 3 ? Q->shape[0] : (numel(Q) / (head_k * (Q->rank >= 2 ? Q->shape[1] : 1)));
    if (T <= 0) return RAD_E_SHAPE;
    const int64_t Hg = numel(Q) / (T * head_k);
    const int64_t Hv = numel(V) / (T * head_v);
    if (Hg <= 0 || Hv <= 0 || (Hv % Hg) != 0) return RAD_E_SHAPE;
    const int64_t conv_dim = 2 * Hg * head_k + Hv * head_v;
    if (numel(W) < conv_dim * width) return RAD_E_SHAPE;

    const int64_t x_s0 = X->rank >= 2 ? X->stride[X->rank - 2] : conv_dim;
    const int64_t x_s1 = X->stride[X->rank - 1];
    const int64_t w_s0 = W->rank >= 2 ? W->stride[W->rank - 2] : width;
    const int64_t w_s1 = W->stride[W->rank - 1];
    const int64_t b_s  = B ? B->stride[B->rank - 1] : 1;
    const int64_t state_len = CS->rank >= 3 ? CS->shape[CS->rank - 1] : (width > 1 ? width - 1 : 1);
    const int64_t cs_s0 = CS->rank >= 3 ? CS->stride[CS->rank - 3] : (conv_dim * state_len);
    const int64_t cs_s1 = CS->rank >= 3 ? CS->stride[CS->rank - 2] : state_len;
    const int64_t cs_s2 = CS->rank >= 3 ? CS->stride[CS->rank - 1] : 1;
    const int64_t q_s0 = Q->rank >= 3 ? Q->stride[Q->rank - 3] : (Hg * head_k);
    const int64_t q_s1 = Q->rank >= 3 ? Q->stride[Q->rank - 2] : head_k;
    const int64_t q_s2 = Q->stride[Q->rank - 1];
    const int64_t k_s0 = K->rank >= 3 ? K->stride[K->rank - 3] : (Hg * head_k);
    const int64_t k_s1 = K->rank >= 3 ? K->stride[K->rank - 2] : head_k;
    const int64_t k_s2 = K->stride[K->rank - 1];
    const int64_t v_s0 = V->rank >= 3 ? V->stride[V->rank - 3] : (Hv * head_v);
    const int64_t v_s1 = V->rank >= 3 ? V->stride[V->rank - 2] : head_v;
    const int64_t v_s2 = V->stride[V->rank - 1];

    const uint32_t xdt = X->dtype, wdt = W->dtype, bdt = B ? B->dtype : RAD_F32;
    const uint32_t csdt = CS->dtype, qdt = Q->dtype, kdt = K->dtype, vdt = V->dtype;
    const void *xp = X->data, *wp = W->data, *bp = B ? B->data : nullptr;
    void *csp = CS->data, *qp = Q->data, *kp = K->data, *vp = V->data;
    const auto* sip = SI ? reinterpret_cast<const int32_t*>(SI->data) : nullptr;
    const auto* nap = NA ? reinterpret_cast<const int32_t*>(NA->data) : nullptr;
    const auto* cup = reinterpret_cast<const int32_t*>(CU->data);

    const int64_t total_nc = N * conv_dim;
    constexpr size_t kWg = 256;
    const size_t global = (size_t)((total_nc + (int64_t)kWg - 1) / (int64_t)kWg) * kWg;
    try {
        sycl_submit_1d(*q, global, kWg, [=](sycl::nd_item<1> it) {
            const int64_t nc = (int64_t)it.get_global_linear_id();
            if (nc >= total_nc) return;
            const int64_t n = nc / conv_dim;
            const int64_t c = nc - n * conv_dim;
            const int64_t bos = cup[n];
            const int64_t slen = cup[n + 1] - bos;
            if (slen <= 0) return;
            const int64_t slot = sip ? (int64_t)sip[n] : n;
            if (slot < 0) return;
            const int64_t off = nap ? ((int64_t)nap[n] - 1) : 0;
            if (off < 0) return;

            float hist[kConvHistMax];
            float wt[kConvHistMax + 1];
            for (int64_t i = 0; i < width - 1; ++i)
                hist[i] = ld_any(csp, slot * cs_s0 + c * cs_s1 + (off + i) * cs_s2, csdt);
            for (int64_t j = 0; j < width; ++j)
                wt[j] = ld_any(wp, c * w_s0 + j * w_s1, wdt);
            const float bs = bp ? ld_any(bp, c * b_s, bdt) : 0.0f;

            const int64_t q_end = Hg * head_k;
            const int64_t k_end = 2 * q_end;
            for (int64_t t = 0; t < slen; ++t) {
                float acc = bs;
                for (int64_t j = 0; j < width; ++j) {
                    const int64_t src = t - (width - 1) + j;
                    const float val = (src >= 0) ? ld_any(xp, (bos + src) * x_s0 + c * x_s1, xdt)
                                                 : hist[src + width - 1];
                    acc += val * wt[j];
                }
                const float outv = act_silu(acc);
                if (c < q_end) {
                    const int64_t oh = c / head_k, od = c - oh * head_k;
                    st_any(qp, (bos + t) * q_s0 + oh * q_s1 + od * q_s2, outv, qdt);
                } else if (c < k_end) {
                    const int64_t cc = c - q_end;
                    const int64_t oh = cc / head_k, od = cc - oh * head_k;
                    st_any(kp, (bos + t) * k_s0 + oh * k_s1 + od * k_s2, outv, kdt);
                } else {
                    const int64_t cc = c - k_end;
                    const int64_t oh = cc / head_v, od = cc - oh * head_v;
                    st_any(vp, (bos + t) * v_s0 + oh * v_s1 + od * v_s2, outv, vdt);
                }
            }
            if (width > 1) {
                for (int64_t i = 0; i + 1 < width - 1; ++i)
                    st_any(csp, slot * cs_s0 + c * cs_s1 + i * cs_s2, hist[i + 1], csdt);
                for (int64_t t = 0; t < slen; ++t)
                    st_any(csp, slot * cs_s0 + c * cs_s1 + (t + width - 2) * cs_s2,
                           ld_any(xp, (bos + t) * x_s0 + c * x_s1, xdt), csdt);
            }
        });
        return RAD_OK;
    } catch (...) {
        return RAD_E_DEVICE;
    }
}

/* gdn_gated_rmsnorm: o = x * rsqrt(mean(x^2) + eps) * w * act(z) with hardware sub-group reduction. */
extern "C" int xpu_rad_gdn_gated_rmsnorm(const RadArgs* a, RadStream stream) {
    auto* q = stream_queue(stream);
    if (!q || !a || a->n_t < 4) return RAD_E_INVAL;
    const RadTensor *X = opt(a, 0), *Z = opt(a, 1), *W = opt(a, 2), *O = opt(a, 3);
    if (!X || !Z || !W || !O) return RAD_E_INVAL;
    const int64_t ch = geti_or(a, "channels", W->rank ? W->shape[W->rank - 1] : 0);
    const float eps = (float)getf_or(a, "eps", 1e-6);
    const char* acts = gets(a, "act");
    int act_id = 0;
    if (acts && *acts) {
        if (std::strcmp(acts, "silu") == 0) act_id = 0;
        else if (std::strcmp(acts, "sigmoid") == 0) act_id = 1;
        else return RAD_E_INVAL;
    }
    if (ch <= 0) return RAD_E_SHAPE;
    const int64_t rows = numel(X) / ch;
    if (rows <= 0 || numel(O) < rows * ch || numel(Z) < rows * ch || numel(W) < ch)
        return RAD_E_SHAPE;

    /* Handle rank-2 column-sliced Z views [tokens, heads*ch] cleanly (matches ref_gdn_gated_rmsnorm). */
    int64_t x_rs = ch, z_rs = ch, z_hs = ch, z_heads = 1, o_rs = ch;
    if (X->rank >= 2 && X->shape[X->rank - 1] == ch) x_rs = X->stride[X->rank - 2];
    if (O->rank >= 2 && O->shape[O->rank - 1] == ch) o_rs = O->stride[O->rank - 2];
    if (Z->rank == 2 && Z->shape[1] != ch && (Z->shape[1] % ch) == 0) {
        z_heads = Z->shape[1] / ch;
        z_rs = Z->stride[0];
        z_hs = ch * Z->stride[1];
    } else if (Z->rank >= 2 && Z->shape[Z->rank - 1] == ch) {
        z_heads = 1;
        z_rs = Z->stride[Z->rank - 2];
        z_hs = 0;
    }
    const int64_t xs = X->stride[X->rank - 1];
    const int64_t zs = Z->stride[Z->rank - 1];
    const int64_t ws = W->stride[W->rank - 1];
    const int64_t os = O->stride[O->rank - 1];
    const uint32_t xdt = X->dtype, zdt = Z->dtype, wdt = W->dtype, odt = O->dtype;
    const void *xp = X->data, *zp = Z->data, *wp = W->data;
    void* op = O->data;

    constexpr int kWg = 64;
    try {
        sycl_submit_1d(*q, (size_t)rows * kWg, kWg, [=](sycl::nd_item<1> it) {
            const int64_t r = (int64_t)it.get_group_linear_id();
            const int tid = (int)it.get_local_linear_id();
            const int64_t xb = r * x_rs;
            const int64_t ob = r * o_rs;
            const int64_t zb = (z_heads > 1) ? ((r / z_heads) * z_rs + (r % z_heads) * z_hs) : (r * z_rs);
            float ss = 0.0f;
            for (int64_t i = tid; i < ch; i += kWg) {
                const float u = ld_any(xp, xb + i * xs, xdt);
                ss += u * u;
            }
            ss = sycl::reduce_over_group(it.get_group(), ss, sycl::plus<float>());
            const float sc = sycl::rsqrt(ss / (float)ch + eps);
            for (int64_t i = tid; i < ch; i += kWg) {
                const float xv = ld_any(xp, xb + i * xs, xdt);
                const float zv = ld_any(zp, zb + i * zs, zdt);
                const float wv = ld_any(wp, i * ws, wdt);
                const float av = act_id ? act_sigmoid(zv) : act_silu(zv);
                st_any(op, ob + i * os, xv * sc * wv * av, odt);
            }
        });
        return RAD_OK;
    } catch (...) {
        return RAD_E_DEVICE;
    }
}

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

/* Optimized GDN recurrent_update: replaces all 4 manual 7-barrier SLM reduction loops with
 * hardware sycl::reduce_over_group (saves 28 work-group barriers per token step!). */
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
            h.parallel_for(sycl::nd_range<1>(nwg * kWg, kWg), [=](sycl::nd_item<1> it) {
                const int bidx = (int)it.get_group_linear_id();
                const int tid = (int)it.get_local_linear_id();
                const int s = bidx / Hv;
                const int hh = bidx - s * Hv;
                if (s >= N) return;
                const int hk = hh / (Hv / Hg);
                const auto grp = it.get_group();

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
                    sycl::group_barrier(grp);
                    const int64_t ap = (int64_t)acol[2] * st_slot + (int64_t)hh * st_head + (int64_t)tid * kGdnK;
                    for (int k = 0; k < kGdnK; ++k) gdn_st_st<SDT>(S, ap + k, H[k]);
                    sycl::group_barrier(grp);
                    if (tid == 0) {
                        for (int c = 0; c < 3; ++c)
                            gdn_st_st<SDT>(S, (int64_t)acol[c + 3] * st_slot + (int64_t)hh * st_head + kRecMark,
                                           (float)(c + 1));
                    }
                    sycl::group_barrier(grp);
                }

                const bool dup_f = anchor && (acol[3] != acol[4] || acol[5] != acol[4]);
                const float al = AL ? gdn_ld_f_or_bf(AL, (int64_t)hh * al_s, (dt_flags >> 3) & 1) : 0.0f;
                const float dt = DT ? gdn_ld_f_or_bf(DT, (int64_t)hh * dt_s, (dt_flags >> 4) & 1) : 0.0f;
                const float dec0 = -sycl::exp(al);

                for (int t = t0; t < t1; ++t) {
                    const int step = t - t0;
                    const float qraw = bf2f(Q[(int64_t)t * q_ts + (int64_t)hk * q_hs + tid]);
                    const float kraw = bf2f(K[(int64_t)t * k_ts + (int64_t)hk * k_hs + tid]);
                    const float qss = sycl::reduce_over_group(grp, qraw * qraw, sycl::plus<float>());
                    const float kss = sycl::reduce_over_group(grp, kraw * kraw, sycl::plus<float>());
                    sQ[tid] = qraw * (sycl::rsqrt(qss + l2eps) * scale);
                    sK[tid] = kraw * sycl::rsqrt(kss + l2eps);
                    sycl::group_barrier(grp);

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

                    const float oss = sycl::reduce_over_group(grp, ov * ov, sycl::plus<float>());
                    const float oinv = sycl::rsqrt(oss * (1.0f / 128.0f) + neps);
                    float r = ov * oinv;
                    if (NW) r *= gdn_ld_f_or_bf(NW, (int64_t)tid * nw_s, (dt_flags >> 2) & 1);
                    if (Z) {
                        const float zv = gdn_ld_f_or_bf(Z, (int64_t)t * z_ts + (int64_t)hh * z_hs + tid,
                                                        (dt_flags >> 1) & 1);
                        r *= dact ? act_sigmoid(zv) : act_silu(zv);
                    }
                    const uint16_t ob = f2bf(r);
                    O[(int64_t)t * o_ts + (int64_t)hh * o_hs + tid] = ob;
                    const float of = bf2f(ob);

                    if (OQ && OS) {
                        const float amax = sycl::reduce_over_group(grp, sycl::fabs(of), sycl::maximum<float>());
                        const float sc = amax > 0.0f ? (amax * (1.0f / 448.0f)) : 1.0f;
                        if (tid == 0) OS[(int64_t)t * os_ld + hh] = sc;
                        OQ[(int64_t)t * oq_ld + (int64_t)hh * kGdnV + tid] =
                            f_to_e4m3(sycl::fmin(sycl::fmax(of / sc, -448.0f), 448.0f));
                    }

                    if (!anchor) {
                        const int dst_slot = sidx ? sidx[(int64_t)s * sidx_p + (step < sw ? step : (sw - 1))] : s;
                        if (dst_slot >= 0) {
                            const int64_t dst_off =
                                (int64_t)dst_slot * st_slot + (int64_t)hh * st_head + (int64_t)tid * kGdnK;
                            for (int k = 0; k < kGdnK; ++k) gdn_st_st<SDT>(S, dst_off + k, H[k]);
                        }
                    }
                    sycl::group_barrier(grp);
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

/* ================================================================== quant_act_i8 */
extern "C" int xpu_rad_quant_act_i8(const RadArgs* a, RadStream stream) {
    auto* q = stream_queue(stream);
    if (!q || !a || !a->t || a->n_t < 3) return RAD_E_INVAL;
    const RadTensor *X = opt(a, 0), *Q = opt(a, 1), *S = opt(a, 2);
    const RadTensor* AS = (a->n_t > 3) ? opt(a, 3) : nullptr;
    if (!X || !Q || !S) return RAD_E_INVAL;
    if ((X->dtype != RAD_BF16 && X->dtype != RAD_F16 && X->dtype != RAD_F32) ||
        Q->dtype != RAD_I8 || S->dtype != RAD_F32)
        return RAD_E_DTYPE;
    if (AS && AS->dtype != RAD_F32) return RAD_E_DTYPE;

    const int64_t n = geti_or(a, "n", 0);
    if (n <= 0 || (n % 16) != 0) return RAD_E_SHAPE;
    int64_t M = 0, Mq = 0;
    const int64_t x_ld = rows_pitch(X, n, &M);
    const int64_t q_ld = rows_pitch(Q, n, &Mq);
    if (x_ld < 0 || q_ld < 0 || M <= 0 || Mq < M || numel(S) < M) return RAD_E_STRIDE;

    const int64_t g = AS ? geti_or(a, "group", 0) : 0;
    const int64_t mpad = ((M + 15) / 16) * 16;
    if (AS && (g <= 0 || (n % g) != 0 || numel(AS) < (n / g) * mpad)) return RAD_E_SHAPE;

    const uint32_t xdt = X->dtype;
    const void* xp = X->data;
    auto* qp = reinterpret_cast<int8_t*>(Q->data);
    auto* sp = reinterpret_cast<float*>(S->data);
    auto* asp = AS ? reinterpret_cast<float*>(AS->data) : nullptr;
    const int ng = AS ? (int)(n / g) : 0;
    const int gi_w = (int)g;

    constexpr int kWg = 256;
    try {
        sycl_submit_1d(*q, (size_t)M * kWg, kWg, [=](sycl::nd_item<1> it) {
            const int m = (int)it.get_group_linear_id();
            const int tid = (int)it.get_local_linear_id();
            const auto grp = it.get_group();

            float amax = 0.0f;
            for (int i = tid; i < (int)n; i += kWg) {
                const float v = sycl::fabs(ld_any(xp, (int64_t)m * x_ld + i, xdt));
                if (v > amax) amax = v;
            }
            amax = sycl::reduce_over_group(grp, amax, sycl::maximum<float>());
            const float num = (amax > 1e-8f) ? amax : 1e-8f;
            /* IEEE-754 exact FP32 division (corrects SPIR-V default 2.5-ULP hardware fdiv). */
            float sc = num / 127.0f;
            sc += sycl::fma(-sc, 127.0f, num) / 127.0f;
            float inv = 1.0f / sc;
            inv += sycl::fma(-inv, sc, 1.0f) / sc;
            if (tid == 0) sp[m] = sc;

            int8_t* qr = qp + (int64_t)m * q_ld;
            for (int i = tid; i < (int)n; i += kWg) {
                const float xval = ld_any(xp, (int64_t)m * x_ld + i, xdt);
                const float r = sycl::rint(xval * inv);
                const float cl = (r != r) ? 0.0f : sycl::fmin(sycl::fmax(r, -128.0f), 127.0f);
                const int step_pos = (i & ~12) | ((i & 4) << 1) | ((i & 8) >> 1);
                qr[step_pos] = (int8_t)(int)cl;
            }
            if (asp) {
                sycl::group_barrier(grp);
                for (int gi = tid; gi < ng; gi += kWg) {
                    int32_t sum = 0;
                    const int base = gi * gi_w;
                    for (int i = 0; i < gi_w; ++i) sum += (int32_t)qr[base + i];
                    asp[(int64_t)gi * mpad + m] = (float)sum;
                }
            }
        });
        return RAD_OK;
    } catch (...) {
        return RAD_E_DEVICE;
    }
}

/* ================================================================== row_topk
 * Exact per-row descending top-R using vLLM 2x32-bit group reduction (zero SLM, ties to lower col). */
extern "C" int xpu_rad_row_topk(const RadArgs* a, RadStream stream) {
    auto* q = stream_queue(stream);
    if (!q || !a || !a->t || a->n_t < 3) return RAD_E_INVAL;
    const RadTensor *X = opt(a, 0), *IDX = opt(a, 1), *VAL = opt(a, 2);
    const RadTensor* PAIRS = (a->n_t > 3) ? opt(a, 3) : nullptr;
    if (!X || !IDX || !VAL) return RAD_E_INVAL;
    if ((X->dtype != RAD_BF16 && X->dtype != RAD_F32 && X->dtype != RAD_F16) ||
        IDX->dtype != RAD_I32 || (VAL->dtype != RAD_F32 && VAL->dtype != RAD_BF16))
        return RAD_E_DTYPE;

    const int64_t N = geti_or(a, "N", X->rank >= 2 ? X->shape[X->rank - 1] : 0);
    const int64_t R = geti_or(a, "R", 1);
    const int64_t voff = geti_or(a, "vocab_off", 0);
    if (N <= 0 || R <= 0 || R > 64) return RAD_E_SHAPE;
    int64_t M = 0, Mi = 0, Mv = 0;
    const int64_t x_ld = rows_pitch(X, N, &M);
    const int64_t i_ld = rows_pitch(IDX, R, &Mi);
    const int64_t v_ld = rows_pitch(VAL, R, &Mv);
    if (x_ld < 0 || i_ld < 0 || v_ld < 0 || M <= 0 || Mi < M || Mv < M) return RAD_E_STRIDE;
    if (PAIRS && (PAIRS->dtype != RAD_F32 || numel(PAIRS) < M * R * 2)) return RAD_E_SHAPE;

    const uint32_t xdt = X->dtype, vdt = VAL->dtype;
    const void* xp = X->data;
    auto* idp = reinterpret_cast<int32_t*>(IDX->data);
    void* valp = VAL->data;
    auto* prp = PAIRS ? reinterpret_cast<uint32_t*>(PAIRS->data) : nullptr;

    constexpr int kWg = 128;
    try {
        sycl_submit_1d(*q, (size_t)M * kWg, kWg, [=](sycl::nd_item<1> it) {
            const int m = (int)it.get_group_linear_id();
            const int tid = (int)it.get_local_linear_id();
            const auto grp = it.get_group();
            float prev_v = INFINITY;
            int32_t prev_i = -1;
            const uint32_t neg_inf_bits = 0xff800000u;

            for (int r = 0; r < (int)R; ++r) {
                float best_v = -INFINITY;
                int32_t best_i = (int32_t)N;
                for (int i = tid; i < (int)N; i += kWg) {
                    const float v = ld_any(xp, (int64_t)m * x_ld + i, xdt);
                    if (sycl::isnan(v)) continue;
                    if (r > 0 && (v > prev_v || (v == prev_v && i <= prev_i))) continue;
                    if (best_i >= (int32_t)N || v > best_v || (v == best_v && i < best_i)) {
                        best_v = v;
                        best_i = i;
                    }
                }
                const int any_valid = sycl::reduce_over_group(grp, best_i < (int32_t)N ? 1 : 0, sycl::maximum<int>());
                const float win_v = sycl::reduce_over_group(grp, best_i < (int32_t)N ? best_v : -INFINITY, sycl::maximum<float>());
                const int32_t cand_i = (best_i < (int32_t)N && best_v == win_v) ? best_i : (int32_t)N;
                const int32_t win_i = sycl::reduce_over_group(grp, cand_i, sycl::minimum<int32_t>());
                prev_v = win_v;
                prev_i = any_valid ? win_i : (int32_t)N;
                if (tid == 0) {
                    const bool ok = (prev_i < (int32_t)N);
                    const int32_t out_id = ok ? (int32_t)(prev_i + voff) : -1;
                    const float out_v = ok ? prev_v : -INFINITY;
                    idp[(int64_t)m * i_ld + r] = out_id;
                    st_any(valp, (int64_t)m * v_ld + r, out_v, vdt);
                    if (prp) {
                        const int64_t po = ((int64_t)m * R + r) * 2;
                        prp[po]     = static_cast<uint32_t>(out_id);
                        prp[po + 1] = ok ? __builtin_bit_cast(uint32_t, out_v) : neg_inf_bits;
                    }
                }
            }
        });
        return RAD_OK;
    } catch (...) {
        return RAD_E_DEVICE;
    }
}

/* ================================================================== router_topk_scatter & router_gemm_topk_scatter */
extern "C" int xpu_rad_router_topk_scatter(const RadArgs* a, RadStream s) {
    if (!a || !a->t || a->n_t < 6) return RAD_E_INVAL;
    const int64_t ne = geti_or(a, "n_expert", 0);
    const int64_t nl = geti_or(a, "n_local", ne);
    const int64_t k  = geti_or(a, "top_k", 1);
    if (ne <= 0 || k <= 0 || k > ne || nl <= 0 || nl > ne) return RAD_E_SHAPE;

    const char* dts = gets(a, "dtype");
    const RadParam rp[] = {
        RAD_INT("n_expert", ne),
        RAD_INT("top_k",    k),
        RAD_INT("norm",     geti_or(a, "norm", 0)),
        RAD_STR("dtype",    dts ? dts : "bf16"),
    };
    const RadArgs ra{ a->t, 3, rp, 4, nullptr, 0, nullptr, a->rank, a->world_size };
    const int rc = xpu_rad_router_topk(&ra, s);
    if (rc != RAD_OK) return rc;

    const RadTensor t2[] = { a->t[1], a->t[3], a->t[4], a->t[5] };
    const char* prot = gets(a, "protect");
    const RadParam sp[] = {
        RAD_INT("n_expert",    nl),
        RAD_INT("top_k",       k),
        RAD_INT("expert_base", geti_or(a, "expert_base", 0)),
        RAD_STR("protect",     prot),
    };
    const RadArgs sa{ t2, 4, sp, 4, nullptr, 0, nullptr, a->rank, a->world_size };
    return xpu_rad_moe_scatter(&sa, s);
}

extern "C" int xpu_rad_router_gemm_topk_scatter(const RadArgs* a, RadStream s) {
    if (!a || !a->t || a->n_t < 9) return RAD_E_INVAL;
    const bool gate_b = (a->n_t > 2 && a->t[2].data != nullptr);
    const bool gate   = (a->n_t > 9 && a->t[9].data != nullptr);
    if (gate_b != gate) return RAD_E_INVAL;
    for (int i : { 0, 1, 3, 4, 5, 6, 7, 8 }) {
        if (!a->t[i].data) return RAD_E_INVAL;
    }
    const int64_t ne = geti_or(a, "n_expert", 0);
    const int64_t nl = geti_or(a, "n_local", ne);
    const int64_t k  = geti_or(a, "top_k", 1);
    const int64_t K  = geti_or(a, "K", 0);
    if (ne <= 0 || k <= 0 || k > ne || nl <= 0 || nl > ne || K <= 0) return RAD_E_SHAPE;
    const char* dts = gets(a, "dtype");
    const char* dt = dts ? dts : "bf16";

    const RadTensor g3[] = { a->t[0], a->t[1], a->t[3] };
    const RadParam  gp[] = { RAD_INT("N", ne), RAD_INT("K", K), RAD_STR("dtype", dt) };
    const RadArgs   ga{ g3, 3, gp, 3, nullptr, 0, nullptr, a->rank, a->world_size };
    const int gc = xpu_rad_gemm_nt(&ga, s);
    if (gc != RAD_OK) return gc;

    if (gate) {
        const RadTensor p3[] = { a->t[0], a->t[2], a->t[9] };
        const RadParam  pp[] = { RAD_INT("N", 1), RAD_INT("K", K), RAD_STR("dtype", dt) };
        const RadArgs   pa{ p3, 3, pp, 3, nullptr, 0, nullptr, a->rank, a->world_size };
        const int pc = xpu_rad_gemm_nt(&pa, s);
        if (pc != RAD_OK) return pc;
    }

    const RadTensor t6[] = { a->t[3], a->t[4], a->t[5], a->t[6], a->t[7], a->t[8] };
    const RadArgs   fa{ t6, 6, a->p, a->n_p, nullptr, 0, nullptr, a->rank, a->world_size };
    return xpu_rad_router_topk_scatter(&fa, s);
}

/* ================================================================== router_sigmoid_topk / group_topk */
static int launch_router_sigmoid_xpu(const RadArgs* a, RadStream stream, bool grouped) {
    auto* q = stream_queue(stream);
    if (!q || !a || !a->t || a->n_t < 4) return RAD_E_INVAL;
    const RadTensor *L = opt(a, 0), *B = opt(a, 1), *IDS = opt(a, 2), *W = opt(a, 3);
    if (!L || !B || !IDS || !W) return RAD_E_INVAL;
    if ((L->dtype != RAD_BF16 && L->dtype != RAD_F16 && L->dtype != RAD_F32) ||
        B->dtype != RAD_F32 || IDS->dtype != RAD_I32 ||
        (W->dtype != RAD_BF16 && W->dtype != RAD_F16 && W->dtype != RAD_F32))
        return RAD_E_DTYPE;

    const int64_t ne = geti_or(a, "n_expert", L->shape[L->rank - 1]);
    const int64_t k  = geti_or(a, "top_k", 1);
    const int64_t ng = grouped ? geti_or(a, "n_group", 0) : 1;
    const int64_t kg = grouped ? geti_or(a, "topk_group", 0) : 1;
    const bool norm  = geti_or(a, "norm", 0) != 0;
    const float rscale = (float)getf_or(a, "route_scale", 1.0);
    if (ne < 1 || ne > 512 || k < 1 || k > 32 || !std::isfinite(rscale) || !(rscale > 0.0f) ||
        numel(B) < ne)
        return RAD_E_SHAPE;
    if (grouped) {
        if (ng < 1 || (ne % ng) != 0 || (ne / ng) < 2 || kg < 1 || kg > ng || k > kg * (ne / ng))
            return RAD_E_SHAPE;
    } else if (k > ne) {
        return RAD_E_SHAPE;
    }
    int64_t M = 0, Mi = 0, Mw = 0;
    const int64_t l_ld = rows_pitch(L, ne, &M);
    const int64_t i_ld = rows_pitch(IDS, k, &Mi);
    const int64_t w_ld = rows_pitch(W, k, &Mw);
    if (l_ld < 0 || i_ld < 0 || w_ld < 0 || M <= 0 || Mi < M || Mw < M) return RAD_E_STRIDE;

    const void* lp = L->data;
    const auto* bp = reinterpret_cast<const float*>(B->data);
    auto* idsp = reinterpret_cast<int32_t*>(IDS->data);
    void* wp = W->data;
    const uint32_t ldt = L->dtype, wdt = W->dtype;
    const int gsz = grouped ? (int)(ne / ng) : (int)ne;
    try {
        q->parallel_for(sycl::range<1>((size_t)M), [=](sycl::id<1> id) {
            const int64_t m = (int64_t)id[0];
            float scores[512];
            float select[512];
            bool  keep[512];
            for (int e = 0; e < (int)ne; ++e) {
                const float sc = act_sigmoid(ld_any(lp, m * l_ld + e, ldt));
                scores[e] = sc;
                select[e] = sc + bp[e];
                keep[e]   = !grouped;
            }
            if (grouped) {
                float gscore[512];
                for (int gi = 0; gi < (int)ng; ++gi) {
                    float t0 = -INFINITY, t1 = -INFINITY;
                    for (int e = gi * gsz; e < (gi + 1) * gsz; ++e) {
                        const float v = select[e];
                        if (v > t0) { t1 = t0; t0 = v; }
                        else if (v > t1) { t1 = v; }
                    }
                    gscore[gi] = t0 + t1;
                }
                for (int j = 0; j < (int)kg; ++j) {
                    int best = -1;
                    for (int gi = 0; gi < (int)ng; ++gi) {
                        if (gscore[gi] > -INFINITY && (best < 0 || gscore[gi] > gscore[best]))
                            best = gi;
                    }
                    if (best < 0) break;
                    for (int e = best * gsz; e < (best + 1) * gsz; ++e) keep[e] = true;
                    gscore[best] = -INFINITY;
                }
            }
            int32_t chosen_i[32];
            float   chosen_s[32];
            float sum = 0.0f;
            for (int j = 0; j < (int)k; ++j) {
                int best = -1;
                for (int e = 0; e < (int)ne; ++e) {
                    if (keep[e] && select[e] > -INFINITY &&
                        (best < 0 || select[e] > select[best]))
                        best = e;
                }
                if (best < 0) {
                    chosen_i[j] = 0;
                    chosen_s[j] = 0.0f;
                } else {
                    chosen_i[j] = best;
                    chosen_s[j] = scores[best];
                    sum += scores[best];
                    select[best] = -INFINITY;
                }
            }
            const float mul = norm ? (rscale / (sum + 1e-20f)) : rscale;
            for (int j = 0; j < (int)k; ++j) {
                idsp[m * i_ld + j] = chosen_i[j];
                st_any(wp, m * w_ld + j, chosen_s[j] * mul, wdt);
            }
        });
        return RAD_OK;
    } catch (...) {
        return RAD_E_DEVICE;
    }
}

extern "C" int xpu_rad_router_sigmoid_topk(const RadArgs* a, RadStream s) {
    return launch_router_sigmoid_xpu(a, s, false);
}

extern "C" int xpu_rad_router_sigmoid_group_topk(const RadArgs* a, RadStream s) {
    return launch_router_sigmoid_xpu(a, s, true);
}

/* ================================================================== moe_bias_add */
extern "C" int xpu_rad_moe_bias_add(const RadArgs* a, RadStream stream) {
    auto* q = stream_queue(stream);
    if (!q || !a || !a->t || a->n_t < 3) return RAD_E_INVAL;
    const RadTensor *Y = opt(a, 0), *B = opt(a, 1), *OFF = opt(a, 2);
    if (!Y || !B || !OFF) return RAD_E_INVAL;
    if ((Y->dtype != RAD_BF16 && Y->dtype != RAD_F16 && Y->dtype != RAD_F32) ||
        (B->dtype != RAD_BF16 && B->dtype != RAD_F16 && B->dtype != RAD_F32) ||
        OFF->dtype != RAD_I32)
        return RAD_E_DTYPE;
    const int64_t N  = geti_or(a, "N", Y->shape[Y->rank - 1]);
    const int64_t ne = geti_or(a, "n_expert", B->rank >= 2 ? B->shape[0] : 0);
    if (N <= 0 || ne <= 0 || numel(OFF) < ne + 1) return RAD_E_SHAPE;
    int64_t T = 0, Mb = 0;
    const int64_t y_ld = rows_pitch(Y, N, &T);
    const int64_t b_ld = rows_pitch(B, N, &Mb);
    if (y_ld < 0 || b_ld < 0 || T <= 0 || Mb < ne) return RAD_E_STRIDE;

    void* yp = Y->data;
    const void* bp = B->data;
    const auto* offp = reinterpret_cast<const int32_t*>(OFF->data);
    const uint32_t ydt = Y->dtype, bdt = B->dtype;
    const int64_t total = T * N;
    constexpr size_t kWg = 128;
    const size_t global = (size_t)((total + (int64_t)kWg - 1) / (int64_t)kWg) * kWg;
    try {
        sycl_submit_1d(*q, global, kWg, [=](sycl::nd_item<1> it) {
            const int64_t gid = (int64_t)it.get_global_linear_id();
            if (gid >= total) return;
            const int64_t r = gid / N;
            const int64_t c = gid - r * N;
            int lo = 0, hi = (int)ne;
            while (lo + 1 < hi) {
                const int mid = (lo + hi) >> 1;
                if (offp[mid] <= r) lo = mid;
                else hi = mid;
            }
            if (r >= offp[lo] && r < offp[lo + 1]) {
                const int64_t yidx = r * y_ld + c;
                st_any(yp, yidx, ld_any(yp, yidx, ydt) + ld_any(bp, (int64_t)lo * b_ld + c, bdt), ydt);
            }
        });
        return RAD_OK;
    } catch (...) {
        return RAD_E_DEVICE;
    }
}

/* ================================================================== gdn_conv_prep */
extern "C" int xpu_rad_gdn_conv_prep(const RadArgs* a, RadStream stream) {
    auto* q = stream_queue(stream);
    if (!q || !a || !a->t || a->n_t < 16) return RAD_E_INVAL;
    const RadTensor *x = opt(a, 0), *w = opt(a, 1), *bias = opt(a, 2),
                    *A_log = opt(a, 3), *dt_bias = opt(a, 4), *cs = opt(a, 5),
                    *cu = opt(a, 6), *ta = opt(a, 7), *tb = opt(a, 8),
                    *sidx = opt(a, 9), *hini = opt(a, 10),
                    *qt = opt(a, 11), *kt = opt(a, 12), *vt = opt(a, 13),
                    *gt = opt(a, 14), *betat = opt(a, 15);
    if (!x || !w || !cu || !qt || !kt || !vt || !gt || !betat) return RAD_E_INVAL;
    if ((ta != nullptr) != (tb != nullptr)) return RAD_E_INVAL;

    const int64_t K = geti_or(a, "head_k", 0);
    const int64_t V = geti_or(a, "head_v", 0);
    const int64_t chunk = geti_or(a, "chunk", 64);
    const int64_t width = geti_or(a, "conv_width", 0);
    const float l2eps = (float)getf_or(a, "l2_eps", 1e-6);
    const float spthr = (float)getf_or(a, "softplus_thr", 20.0);
    if (K <= 0 || V <= 0 || chunk <= 0 || width <= 0 || width - 1 > kConvHistMax) return RAD_E_SHAPE;

    const int64_t N = numel(cu) - 1;
    if (N <= 0) return RAD_E_SHAPE;
    const int64_t T = qt->rank >= 1 ? qt->shape[0] : 0;
    const int64_t Hg = qt->rank >= 2 ? qt->shape[1] : 0;
    const int64_t H  = vt->rank >= 2 ? vt->shape[1] : 0;
    if (T <= 0 || Hg <= 0 || H <= 0 || (H % Hg) != 0) return RAD_E_SHAPE;
    const int64_t conv_dim = 2 * Hg * K + H * V;
    if (numel(w) < conv_dim * width) return RAD_E_SHAPE;

    const int64_t x_rs = x->rank >= 2 ? x->stride[x->rank - 2] : (conv_dim + (ta ? 0 : 2 * H));
    const int64_t w_rs = w->rank >= 2 ? w->stride[w->rank - 2] : width;
    const int64_t q_rs = qt->rank >= 3 ? qt->stride[0] : Hg * K;
    const int64_t q_hs = qt->rank >= 3 ? qt->stride[1] : K;
    const int64_t k_rs = kt->rank >= 3 ? kt->stride[0] : Hg * K;
    const int64_t k_hs = kt->rank >= 3 ? kt->stride[1] : K;
    const int64_t v_rs = vt->rank >= 3 ? vt->stride[0] : H * V;
    const int64_t v_hs = vt->rank >= 3 ? vt->stride[1] : V;
    const int64_t g_rs = gt->rank >= 2 ? gt->stride[0] : H;
    const int64_t b_rs = betat->rank >= 2 ? betat->stride[0] : H;
    const int64_t ta_rs = (ta && ta->rank >= 2) ? ta->stride[0] : H;
    const int64_t tb_rs = (tb && tb->rank >= 2) ? tb->stride[0] : H;
    const int64_t cs_ss = (cs && cs->data && cs->rank >= 3) ? cs->stride[0] : (conv_dim * (width - 1));
    const int64_t cs_cs = (cs && cs->data && cs->rank >= 3) ? cs->stride[1] : (width - 1);

    const void *xp = x->data, *wp = w->data, *bp = bias ? bias->data : nullptr;
    const void *ap = A_log ? A_log->data : nullptr, *dtp = dt_bias ? dt_bias->data : nullptr;
    const void *tap = ta ? ta->data : nullptr, *tbp = tb ? tb->data : nullptr;
    void *csp = (cs && cs->data) ? cs->data : nullptr;
    const auto* cup = reinterpret_cast<const int32_t*>(cu->data);
    const auto* sidxp = sidx ? reinterpret_cast<const int32_t*>(sidx->data) : nullptr;
    const auto* hinip = hini ? reinterpret_cast<const int32_t*>(hini->data) : nullptr;
    void *qp = qt->data, *kp = kt->data, *vp = vt->data, *gp = gt->data, *betap = betat->data;
    const uint32_t xdt = x->dtype, wdt = w->dtype, bdt = bias ? bias->dtype : RAD_F32;
    const uint32_t adt = A_log ? A_log->dtype : RAD_F32, dtdt = dt_bias ? dt_bias->dtype : RAD_F32;
    const uint32_t csdt = (cs && cs->data) ? cs->dtype : xdt;
    const uint32_t tadt = ta ? ta->dtype : xdt, tbdt = tb ? tb->dtype : xdt;
    const uint32_t qdt = qt->dtype, kdt = kt->dtype, vdt = vt->dtype;
    const uint32_t gdt = gt->dtype, betadt = betat->dtype;

    try {
        /* Phase 1 + Phase 4: depthwise causal conv1d + SiLU into q/k/v, then update conv_state. */
        const int64_t total_nc = N * conv_dim;
        constexpr size_t kWg1 = 128;
        const size_t g1 = (size_t)((total_nc + (int64_t)kWg1 - 1) / (int64_t)kWg1) * kWg1;
        sycl_submit_1d(*q, g1, kWg1, [=](sycl::nd_item<1> it) {
            const int64_t nc = (int64_t)it.get_global_linear_id();
            if (nc >= total_nc) return;
            const int64_t n = nc / conv_dim;
            const int64_t c = nc - n * conv_dim;
            const int64_t bos = cup[n];
            const int64_t slen = cup[n + 1] - bos;
            if (slen <= 0) return;
            const int64_t slot = sidxp ? (int64_t)sidxp[n] : n;
            const bool warm = !hinip || (hinip[n] != 0);
            const int64_t hist_len = width - 1;

            float hist[kConvHistMax];
            for (int64_t i = 0; i < hist_len; ++i) {
                hist[i] = (warm && csp && slot >= 0) ? ld_any(csp, slot * cs_ss + c * cs_cs + i, csdt) : 0.0f;
            }
            float wt[kConvHistMax + 1];
            for (int64_t j = 0; j < width; ++j) wt[j] = ld_any(wp, c * w_rs + j, wdt);
            const float bv = bp ? ld_any(bp, c, bdt) : 0.0f;

            const int64_t q_end = Hg * K;
            const int64_t k_end = 2 * Hg * K;
            for (int64_t t = 0; t < slen; ++t) {
                float acc = bv;
                for (int64_t j = 0; j < width; ++j) {
                    const int64_t src = t - (width - 1 - j);
                    const float xv = (src < 0) ? hist[src + hist_len]
                                               : ld_any(xp, (bos + src) * x_rs + c, xdt);
                    acc += wt[j] * xv;
                }
                const float out_v = act_silu(acc);
                const int64_t tok = bos + t;
                if (c < q_end) {
                    const int64_t h = c / K, d = c - h * K;
                    st_any(qp, tok * q_rs + h * q_hs + d, out_v, qdt);
                } else if (c < k_end) {
                    const int64_t cc = c - q_end;
                    const int64_t h = cc / K, d = cc - h * K;
                    st_any(kp, tok * k_rs + h * k_hs + d, out_v, kdt);
                } else {
                    const int64_t cc = c - k_end;
                    const int64_t h = cc / V, d = cc - h * V;
                    st_any(vp, tok * v_rs + h * v_hs + d, out_v, vdt);
                }
            }
            if (csp && slot >= 0) {
                for (int64_t i = 0; i < hist_len; ++i) {
                    const int64_t src = slen - hist_len + i;
                    const float nv = (src < 0) ? hist[src + hist_len]
                                               : ld_any(xp, (bos + src) * x_rs + c, xdt);
                    st_any(csp, slot * cs_ss + c * cs_cs + i, nv, csdt);
                }
            }
        });

        /* Phase 2: L2 norm over each Q and K head. */
        const int64_t total_qh = T * Hg * 2;
        constexpr size_t kWg2 = 64;
        sycl_submit_1d(*q, (size_t)total_qh * kWg2, kWg2, [=](sycl::nd_item<1> it) {
            const int64_t gid = (int64_t)it.get_group_linear_id();
            const int tid = (int)it.get_local_linear_id();
            const int64_t which = gid / (T * Hg);
            const int64_t rem   = gid - which * (T * Hg);
            const int64_t t = rem / Hg;
            const int64_t h = rem - t * Hg;
            if (t < cup[0] || t >= cup[N]) return;
            void* zp = which ? kp : qp;
            const uint32_t zdt = which ? kdt : qdt;
            const int64_t base = t * (which ? k_rs : q_rs) + h * (which ? k_hs : q_hs);
            float ss = 0.0f;
            for (int d = tid; d < (int)K; d += (int)kWg2) {
                const float u = ld_any(zp, base + d, zdt);
                ss += u * u;
            }
            ss = sycl::reduce_over_group(it.get_group(), ss, sycl::plus<float>());
            const float inv = sycl::rsqrt(ss + l2eps);
            for (int d = tid; d < (int)K; d += (int)kWg2) {
                st_any(zp, base + d, ld_any(zp, base + d, zdt) * inv, zdt);
            }
        });

        /* Phase 3: per-chunk gate cumsum + sigmoid beta. */
        const int64_t total_nh = N * H;
        constexpr size_t kWg3 = 64;
        const size_t g3 = (size_t)((total_nh + (int64_t)kWg3 - 1) / (int64_t)kWg3) * kWg3;
        sycl_submit_1d(*q, g3, kWg3, [=](sycl::nd_item<1> it) {
            const int64_t nh = (int64_t)it.get_global_linear_id();
            if (nh >= total_nh) return;
            const int64_t n = nh / H;
            const int64_t h = nh - n * H;
            const int64_t bos = cup[n];
            const int64_t slen = cup[n + 1] - bos;
            const float neg_exp_a = -sycl::exp(ap ? ld_any(ap, h, adt) : 0.0f);
            const float dtb = dtp ? ld_any(dtp, h, dtdt) : 0.0f;
            float run = 0.0f;
            for (int64_t t = 0; t < slen; ++t) {
                if ((t % chunk) == 0) run = 0.0f;
                const float av = tap ? ld_any(tap, (bos + t) * ta_rs + h, tadt)
                                     : ld_any(xp, (bos + t) * x_rs + conv_dim + h, xdt);
                const float bv = tbp ? ld_any(tbp, (bos + t) * tb_rs + h, tbdt)
                                     : ld_any(xp, (bos + t) * x_rs + conv_dim + H + h, xdt);
                const float sp_in = av + dtb;
                const float sp = sp_in > spthr ? sp_in : sycl::log1p(sycl::exp(sp_in));
                run += neg_exp_a * sp;
                st_any(gp, (bos + t) * g_rs + h, run, gdt);
                st_any(betap, (bos + t) * b_rs + h, act_sigmoid(bv), betadt);
            }
        });
        return RAD_OK;
    } catch (...) {
        return RAD_E_DEVICE;
    }
}

/* ================================================================== gdn_conv_recurrent_update
 * Reusable device staging for q/k/v followed by xpu_rad_gdn_conv_update + xpu_rad_gdn_recurrent_update
 * on the same in-order SYCL stream (zero host sync). */
struct GdnStageBuf {
    std::mutex mu;
    uint8_t*   buf = nullptr;
    size_t     cap = 0;
    uint8_t* ensure(sycl::queue& q, size_t bytes) {
        std::lock_guard<std::mutex> lk(mu);
        try {
            if (bytes > cap) {
                if (buf) sycl::free(buf, q);
                buf = sycl::malloc_device<uint8_t>(bytes, q);
                cap = buf ? bytes : 0;
            }
            return buf;
        } catch (...) {
            return nullptr;
        }
    }
};

static GdnStageBuf& gdn_stage_buf() {
    static GdnStageBuf* s = new GdnStageBuf();
    return *s;
}

extern "C" int xpu_rad_gdn_conv_recurrent_update(const RadArgs* a, RadStream stream) {
    auto* q = stream_queue(stream);
    if (!q || !a || !a->t || a->n_t < 16) return RAD_E_INVAL;
    const RadTensor *x = opt(a, 0), *o = opt(a, 15);
    if (!x || !o || o->rank != 3 || x->rank < 2) return RAD_E_SHAPE;
    const int64_t K = geti_or(a, "head_k", 0), V = geti_or(a, "head_v", 0);
    const int64_t T = o->shape[0], Hv = o->shape[1];
    if (K <= 0 || V <= 0 || T <= 0 || Hv <= 0 || o->shape[2] != V) return RAD_E_SHAPE;
    const int64_t conv_dim = x->shape[x->rank - 1];
    if (conv_dim <= Hv * V || (conv_dim - Hv * V) % (2 * K)) return RAD_E_SHAPE;
    const int64_t Hg = (conv_dim - Hv * V) / (2 * K);

    const size_t eb = (x->dtype == RAD_F32) ? 4u : 2u;
    const size_t q_bytes = (size_t)(T * Hg * K) * eb;
    const size_t v_bytes = (size_t)(T * Hv * V) * eb;
    const size_t q_al = (q_bytes + 63u) & ~63u;
    const size_t total = q_al * 2u + v_bytes;
    uint8_t* base = gdn_stage_buf().ensure(*q, total);
    if (!base) return RAD_E_NOMEM;

    auto mk3 = [&](uint8_t* p, int64_t h, int64_t w) {
        RadTensor t{};
        t.data = p; t.dtype = x->dtype; t.rank = 3;
        t.shape[0] = T; t.shape[1] = h; t.shape[2] = w;
        t.stride[0] = h * w; t.stride[1] = w; t.stride[2] = 1;
        return t;
    };
    const RadTensor tq = mk3(base, Hg, K);
    const RadTensor tk = mk3(base + q_al, Hg, K);
    const RadTensor tv = mk3(base + 2u * q_al, Hv, V);

    RadTensor ct[10] = { a->t[0], a->t[1], a->t[2], a->t[3], a->t[4],
                         a->t[11], a->t[12], tq, tk, tv };
    RadArgs ca = *a;
    ca.t = ct; ca.n_t = 10;
    const int rc = xpu_rad_gdn_conv_update(&ca, stream);
    if (rc != RAD_OK) return rc;

    RadTensor rt[16] = { tq, tk, tv, a->t[5], a->t[6], a->t[7], a->t[8], a->t[9], a->t[10],
                         a->t[11], a->t[12], a->t[13], a->t[14], a->t[15],
                         a->n_t > 16 ? a->t[16] : RadTensor{},
                         a->n_t > 17 ? a->t[17] : RadTensor{} };
    RadArgs ra = *a;
    ra.t = rt; ra.n_t = 16;
    return xpu_rad_gdn_recurrent_update(&ra, stream);
}
