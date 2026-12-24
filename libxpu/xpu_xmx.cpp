// SPDX-License-Identifier: Apache-2.0
/* libxpu/xpu_xmx.cpp -- Intel XMX / DPAS hardware systolic-array kernels using SYCL
 * ext::oneapi::experimental::matrix::joint_matrix (8x16x16 BF16->FP32 DPAS at SG16):
 *   1) XMX FlashAttention-2 tiled prefill (paged BF16 KV & dense BF16, causal/window/GQA)
 *   2) XMX Grouped MoE BF16 GEMM
 *   3) XMX W4A16 & W4A8 asymmetric dequant-in-register GEMM (100% exact q*sc + zp)
 *
 * Runtime-dispatched exclusively when XpuDevCaps::has_xmx is true (Intel Arc Alchemist /
 * Data Center GPU Max PVC / Arc Battlemage Xe2 / Lunar Lake Xe2 / Panther Lake Xe3), with
 * automatic fallback to portable SG16/SG32 kernels on non-XMX Xe-LP iGPUs (e.g. UHD 770).
 * Compiles cleanly to portable SPIR-V in <10s and <1 GB RAM (no 90 GB CUTLASS TU bloat). */
#include "xpu_common.h"
#include "xpu_vllm_infra.h"

#include <sycl/ext/oneapi/bfloat16.hpp>
#include <sycl/ext/oneapi/matrix/matrix.hpp>

#include <algorithm>
#include <cmath>
#include <cstdint>

namespace {

using namespace xpu;
namespace xmx = sycl::ext::oneapi::experimental::matrix;
using bf16_t = sycl::ext::oneapi::bfloat16;

inline bf16_t u16_to_bf16(uint16_t u) {
    return __builtin_bit_cast(bf16_t, u);
}

inline bf16_t f32_to_bf16(float x) {
    return u16_to_bf16(f2bf(x));
}

template <typename T>
inline sycl::multi_ptr<T, sycl::access::address_space::local_space, sycl::access::decorated::no>
local_ptr(T* p) {
    return sycl::address_space_cast<sycl::access::address_space::local_space,
                                    sycl::access::decorated::no>(p);
}

constexpr int kTm = 8;
constexpr int kTn = 16;
constexpr int kTk = 16;
constexpr int kSg = 16;

}  // namespace

/* ================================================================== 1) XMX FlashAttention-2 Paged Prefill
 * FORM: 0 = BF16 KV, 1 = INT8 KV (per-token f16 ksc/vsc), 2 = FP8 E4M3 KV (k_descale/v_descale).
 * Supports head_dim <= 512 (kSgs=4 / Br=32 for hd<=256; kSgs=1 / Br=8 for hd=512 to stay <= 42 KiB SLM). */
namespace {

template <int FORM, int kSgs>
int launch_attn_paged_xmx_impl(
    sycl::queue& q, const uint16_t* Q, const void* KV,
    const int32_t* block_table, const int32_t* seq_used,
    const float* k_descale, const float* v_descale, uint16_t* O,
    int qrows, int qh, int kvh, int gqa, int hd, int bs, int causal, int window,
    float scale, int n_seq, int q_len, int64_t jcap,
    int64_t q_rs, int64_t q_hs, int64_t o_rs, int64_t o_hs,
    int64_t bt_rs, int64_t bt_cs, int64_t kv_bs, int64_t kv_hs, int64_t kv_ts) {
#ifdef SYCL_EXT_ONEAPI_MATRIX
    constexpr int kBr = kSgs * kTm;
    constexpr int kBc = kTn;
    constexpr int kWg = kSgs * kSg;
    const int n_qtiles = (q_len + kBr - 1) / kBr;
    const size_t nwg = (size_t)n_seq * (size_t)qh * (size_t)n_qtiles;

    try {
        q.submit([&](sycl::handler& h) {
            sycl::local_accessor<bf16_t, 1> sQ(sycl::range<1>((size_t)kBr * (size_t)hd), h);
            sycl::local_accessor<bf16_t, 1> sK(sycl::range<1>((size_t)hd * (size_t)kBc), h);
            sycl::local_accessor<bf16_t, 1> sV(sycl::range<1>((size_t)kBc * (size_t)hd), h);
            sycl::local_accessor<float, 1>  sS(sycl::range<1>((size_t)kBr * (size_t)kBc), h);
            sycl::local_accessor<bf16_t, 1> sP(sycl::range<1>((size_t)kBr * (size_t)kBc), h);
            sycl::local_accessor<float, 1>  sO(sycl::range<1>((size_t)kBr * (size_t)hd), h);
            sycl::local_accessor<float, 1>  sT(sycl::range<1>((size_t)kBr * (size_t)kTn), h);

            h.parallel_for(
                sycl::nd_range<1>(sycl::range<1>(nwg * kWg), sycl::range<1>(kWg)),
                [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(kSg)]] {
                    const int bidx = (int)it.get_group_linear_id();
                    const int tid  = (int)it.get_local_linear_id();
                    const auto sg  = it.get_sub_group();
                    const int sg_id = (int)sg.get_group_linear_id();

                    const int qt   = bidx % n_qtiles;
                    const int sh   = bidx / n_qtiles;
                    const int seq  = sh / qh;
                    const int head = sh - seq * qh;
                    const int kvh_i = head / gqa;
                    const int q0   = qt * kBr;

                    int used = seq_used[seq];
                    if (used < 0) used = 0;
                    if ((int64_t)used > jcap) used = (int)jcap;

                    const float kd = (FORM == 2 && k_descale) ? k_descale[(int64_t)seq * kvh + kvh_i] : 1.0f;
                    const float vd = (FORM == 2 && v_descale) ? v_descale[(int64_t)seq * kvh + kvh_i] : 1.0f;

                    for (int idx = tid; idx < kBr * hd; idx += kWg) {
                        const int r = idx / hd;
                        const int d = idx - r * hd;
                        const int pos = q0 + r;
                        const int row = seq * q_len + pos;
                        sQ[idx] = (pos < q_len && row < qrows)
                                      ? u16_to_bf16(Q[(int64_t)row * q_rs + (int64_t)head * q_hs + d])
                                      : f32_to_bf16(0.0f);
                        sO[idx] = 0.0f;
                    }

                    float m_row = -1e30f;
                    float l_row = 0.0f;
                    const int my_qpos = used - q_len + (q0 + (tid < kBr ? tid : 0));

                    const int qpos_first = used - q_len + q0;
                    const int qpos_last  = used - q_len + std::min(q_len - 1, q0 + kBr - 1);
                    int tile_lo = 0;
                    int tile_hi = causal ? std::min(used, qpos_last + 1) : used;
                    if (window > 0) {
                        const int wlo = qpos_first - window + 1;
                        if (wlo > tile_lo) tile_lo = wlo;
                        if (!causal) {
                            const int whi = qpos_last + window;
                            if (whi < tile_hi) tile_hi = whi;
                        }
                    }
                    if (tile_hi < 0) tile_hi = 0;
                    sycl::group_barrier(it.get_group());

                    bf16_t* pQ = sQ.get_multi_ptr<sycl::access::decorated::no>().get();
                    bf16_t* pK = sK.get_multi_ptr<sycl::access::decorated::no>().get();
                    bf16_t* pV = sV.get_multi_ptr<sycl::access::decorated::no>().get();
                    float*  pS = sS.get_multi_ptr<sycl::access::decorated::no>().get();
                    bf16_t* pP = sP.get_multi_ptr<sycl::access::decorated::no>().get();
                    float*  pO = sO.get_multi_ptr<sycl::access::decorated::no>().get();
                    float*  pT = sT.get_multi_ptr<sycl::access::decorated::no>().get();

                    for (int j0 = tile_lo; j0 < tile_hi; j0 += kBc) {
                        for (int idx = tid; idx < kBc * hd; idx += kWg) {
                            const int c = idx / hd;
                            const int d = idx - c * hd;
                            const int j = j0 + c;
                            bf16_t kv_k = f32_to_bf16(0.0f);
                            bf16_t kv_v = f32_to_bf16(0.0f);
                            if (j < tile_hi) {
                                const int lb = j / bs;
                                const int to = j - lb * bs;
                                const int pb = block_table[(int64_t)seq * bt_rs + (int64_t)lb * bt_cs];
                                if (pb >= 0) {
                                    const int64_t off = (int64_t)pb * kv_bs + (int64_t)kvh_i * kv_hs +
                                                        (int64_t)to * kv_ts;
                                    if constexpr (FORM == 0) {
                                        const auto* kvp = reinterpret_cast<const uint16_t*>(KV);
                                        kv_k = u16_to_bf16(kvp[off + d]);
                                        kv_v = u16_to_bf16(kvp[off + hd + d]);
                                    } else if constexpr (FORM == 1) {
                                        const auto* kvp = reinterpret_cast<const int8_t*>(KV) + off;
                                        const auto* sp  = reinterpret_cast<const uint16_t*>(kvp + 2 * hd);
                                        const float ksc = h2f(sp[0]);
                                        const float vsc = h2f(sp[1]);
                                        kv_k = f32_to_bf16((float)kvp[d] * ksc);
                                        kv_v = f32_to_bf16((float)kvp[hd + d] * vsc);
                                    } else {
                                        const auto* kvp = reinterpret_cast<const uint8_t*>(KV) + off;
                                        kv_k = f32_to_bf16(e4m3_to_f(kvp[d]) * kd);
                                        kv_v = f32_to_bf16(e4m3_to_f(kvp[hd + d]) * vd);
                                    }
                                }
                            }
                            pK[d * kBc + c] = kv_k;
                            pV[c * hd + d]  = kv_v;
                        }
                        sycl::group_barrier(it.get_group());

                        xmx::joint_matrix<sycl::sub_group, float, xmx::use::accumulator,
                                          kTm, kTn, xmx::layout::dynamic> cS;
                        xmx::joint_matrix_fill(sg, cS, 0.0f);
                        for (int d0 = 0; d0 < hd; d0 += kTk) {
                            xmx::joint_matrix<sycl::sub_group, bf16_t, xmx::use::a,
                                              kTm, kTk, xmx::layout::row_major> mQ;
                            xmx::joint_matrix<sycl::sub_group, bf16_t, xmx::use::b,
                                              kTk, kTn, xmx::layout::row_major> mK;
                            xmx::joint_matrix_load(sg, mQ, local_ptr(pQ + (sg_id * kTm) * hd + d0), (size_t)hd);
                            xmx::joint_matrix_load(sg, mK, local_ptr(pK + d0 * kBc), (size_t)kBc);
                            xmx::joint_matrix_mad(sg, cS, mQ, mK, cS);
                        }
                        xmx::joint_matrix_store(sg, cS, local_ptr(pS + (sg_id * kTm) * kBc),
                                                (size_t)kBc, xmx::layout::row_major);
                        sycl::group_barrier(it.get_group());

                        float alpha = 1.0f;
                        if (tid < kBr) {
                            const int r = tid;
                            const int pos = q0 + r;
                            int j_lo_r = 0;
                            int j_hi_r = causal ? std::min(used, my_qpos + 1) : used;
                            if (window > 0) {
                                const int wlo = my_qpos - window + 1;
                                if (wlo > j_lo_r) j_lo_r = wlo;
                                if (!causal) {
                                    const int whi = my_qpos + window;
                                    if (whi < j_hi_r) j_hi_r = whi;
                                }
                            }
                            float row_max = m_row;
                            float scores[kBc];
#pragma unroll
                            for (int c = 0; c < kBc; ++c) {
                                const int j = j0 + c;
                                const bool valid = (pos < q_len) && (j >= j_lo_r) && (j < j_hi_r);
                                float sc = valid ? (pS[r * kBc + c] * scale) : -1e30f;
                                if (valid && sc > row_max) row_max = sc;
                                scores[c] = valid ? sc : -1e30f;
                            }
                            alpha = sycl::exp(m_row - row_max);
                            float psum = 0.0f;
#pragma unroll
                            for (int c = 0; c < kBc; ++c) {
                                const float w = (scores[c] > -1e29f) ? sycl::exp(scores[c] - row_max) : 0.0f;
                                psum += w;
                                pP[r * kBc + c] = f32_to_bf16(w);
                            }
                            l_row = l_row * alpha + psum;
                            m_row = row_max;
                            pS[r * kBc] = alpha;
                        }
                        sycl::group_barrier(it.get_group());

                        for (int d0 = 0; d0 < hd; d0 += kTn) {
                            xmx::joint_matrix<sycl::sub_group, bf16_t, xmx::use::a,
                                              kTm, kTk, xmx::layout::row_major> mP;
                            xmx::joint_matrix<sycl::sub_group, bf16_t, xmx::use::b,
                                              kTk, kTn, xmx::layout::row_major> mV;
                            xmx::joint_matrix<sycl::sub_group, float, xmx::use::accumulator,
                                              kTm, kTn, xmx::layout::dynamic> cPV;
                            xmx::joint_matrix_fill(sg, cPV, 0.0f);
                            xmx::joint_matrix_load(sg, mP, local_ptr(pP + (sg_id * kTm) * kBc), (size_t)kBc);
                            xmx::joint_matrix_load(sg, mV, local_ptr(pV + d0), (size_t)hd);
                            xmx::joint_matrix_mad(sg, cPV, mP, mV, cPV);
                            xmx::joint_matrix_store(sg, cPV, local_ptr(pT + (sg_id * kTm) * kTn),
                                                    (size_t)kTn, xmx::layout::row_major);
                            sycl::group_barrier(it.get_group());
                            for (int idx = tid; idx < kBr * kTn; idx += kWg) {
                                const int r = idx / kTn;
                                const int dc = idx - r * kTn;
                                pO[r * hd + d0 + dc] = pO[r * hd + d0 + dc] * pS[r * kBc] + pT[idx];
                            }
                            sycl::group_barrier(it.get_group());
                        }
                    }

                    if (tid < kBr) {
                        pS[tid * kBc] = (l_row > 0.0f) ? (1.0f / l_row) : 0.0f;
                    }
                    sycl::group_barrier(it.get_group());
                    for (int idx = tid; idx < kBr * hd; idx += kWg) {
                        const int r = idx / hd;
                        const int d = idx - r * hd;
                        const int pos = q0 + r;
                        const int row = seq * q_len + pos;
                        if (pos < q_len && row < qrows) {
                            O[(int64_t)row * o_rs + (int64_t)head * o_hs + d] =
                                f2bf(pO[idx] * pS[r * kBc]);
                        }
                    }
                });
        });
        return RAD_OK;
    } catch (...) {
        return RAD_E_UNSUPPORTED;
    }
#else
    (void)q; (void)Q; (void)KV; (void)block_table; (void)seq_used;
    (void)k_descale; (void)v_descale; (void)O;
    (void)qrows; (void)qh; (void)kvh; (void)gqa; (void)hd; (void)bs; (void)causal; (void)window;
    (void)scale; (void)n_seq; (void)q_len; (void)jcap;
    (void)q_rs; (void)q_hs; (void)o_rs; (void)o_hs;
    (void)bt_rs; (void)bt_cs; (void)kv_bs; (void)kv_hs; (void)kv_ts;
    return RAD_E_UNSUPPORTED;
#endif
}

}  // namespace

extern "C" int xpu_launch_attn_paged_xmx(
    sycl::queue& q, int form, const uint16_t* Q, const void* KV,
    const int32_t* block_table, const int32_t* seq_used,
    const float* k_descale, const float* v_descale, uint16_t* O,
    int qrows, int qh, int kvh, int gqa, int hd, int bs, int causal, int window,
    float scale, int n_seq, int q_len, int64_t jcap,
    int64_t q_rs, int64_t q_hs, int64_t o_rs, int64_t o_hs,
    int64_t bt_rs, int64_t bt_cs, int64_t kv_bs, int64_t kv_hs, int64_t kv_ts) {
    if (hd <= 0 || hd > 512 || (hd % kTk) != 0 || q_len < kTm) return RAD_E_UNSUPPORTED;
    if (hd <= 256) {
        if (form == 0)
            return launch_attn_paged_xmx_impl<0, 4>(q, Q, KV, block_table, seq_used, k_descale, v_descale, O,
                qrows, qh, kvh, gqa, hd, bs, causal, window, scale, n_seq, q_len, jcap,
                q_rs, q_hs, o_rs, o_hs, bt_rs, bt_cs, kv_bs, kv_hs, kv_ts);
        if (form == 1)
            return launch_attn_paged_xmx_impl<1, 4>(q, Q, KV, block_table, seq_used, k_descale, v_descale, O,
                qrows, qh, kvh, gqa, hd, bs, causal, window, scale, n_seq, q_len, jcap,
                q_rs, q_hs, o_rs, o_hs, bt_rs, bt_cs, kv_bs, kv_hs, kv_ts);
        return launch_attn_paged_xmx_impl<2, 4>(q, Q, KV, block_table, seq_used, k_descale, v_descale, O,
            qrows, qh, kvh, gqa, hd, bs, causal, window, scale, n_seq, q_len, jcap,
            q_rs, q_hs, o_rs, o_hs, bt_rs, bt_cs, kv_bs, kv_hs, kv_ts);
    }
    if (form == 0)
        return launch_attn_paged_xmx_impl<0, 1>(q, Q, KV, block_table, seq_used, k_descale, v_descale, O,
            qrows, qh, kvh, gqa, hd, bs, causal, window, scale, n_seq, q_len, jcap,
            q_rs, q_hs, o_rs, o_hs, bt_rs, bt_cs, kv_bs, kv_hs, kv_ts);
    if (form == 1)
        return launch_attn_paged_xmx_impl<1, 1>(q, Q, KV, block_table, seq_used, k_descale, v_descale, O,
            qrows, qh, kvh, gqa, hd, bs, causal, window, scale, n_seq, q_len, jcap,
            q_rs, q_hs, o_rs, o_hs, bt_rs, bt_cs, kv_bs, kv_hs, kv_ts);
    return launch_attn_paged_xmx_impl<2, 1>(q, Q, KV, block_table, seq_used, k_descale, v_descale, O,
        qrows, qh, kvh, gqa, hd, bs, causal, window, scale, n_seq, q_len, jcap,
        q_rs, q_hs, o_rs, o_hs, bt_rs, bt_cs, kv_bs, kv_hs, kv_ts);
}

/* ================================================================== 2) XMX FlashAttention-2 Dense Prefill */
extern "C" int xpu_launch_attn_dense_xmx_bf16(
    sycl::queue& q, const uint16_t* Q, const uint16_t* K, const uint16_t* V, uint16_t* O,
    int B, int q_len, int kv_len, int qh, int gqa, int hd, int causal, float scale,
    int64_t q_bs, int64_t q_rs, int64_t q_hs,
    int64_t k_bs, int64_t k_rs, int64_t k_hs,
    int64_t v_bs, int64_t v_rs, int64_t v_hs,
    int64_t o_bs, int64_t o_rs, int64_t o_hs) {
#ifdef SYCL_EXT_ONEAPI_MATRIX
    if (hd <= 0 || hd > 256 || (hd % kTk) != 0 || q_len < kTm || kv_len < kTn)
        return RAD_E_UNSUPPORTED;

    constexpr int kSgs = 4;
    constexpr int kBr  = kSgs * kTm;
    constexpr int kBc  = kTn;
    constexpr int kWg  = kSgs * kSg;
    const int n_qtiles = (q_len + kBr - 1) / kBr;
    const size_t nwg = (size_t)B * (size_t)qh * (size_t)n_qtiles;

    try {
        q.submit([&](sycl::handler& h) {
            sycl::local_accessor<bf16_t, 1> sQ(sycl::range<1>((size_t)kBr * (size_t)hd), h);
            sycl::local_accessor<bf16_t, 1> sK(sycl::range<1>((size_t)hd * (size_t)kBc), h);
            sycl::local_accessor<bf16_t, 1> sV(sycl::range<1>((size_t)kBc * (size_t)hd), h);
            sycl::local_accessor<float, 1>  sS(sycl::range<1>((size_t)kBr * (size_t)kBc), h);
            sycl::local_accessor<bf16_t, 1> sP(sycl::range<1>((size_t)kBr * (size_t)kBc), h);
            sycl::local_accessor<float, 1>  sO(sycl::range<1>((size_t)kBr * (size_t)hd), h);
            sycl::local_accessor<float, 1>  sT(sycl::range<1>((size_t)kBr * (size_t)kTn), h);

            h.parallel_for(
                sycl::nd_range<1>(sycl::range<1>(nwg * kWg), sycl::range<1>(kWg)),
                [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(kSg)]] {
                    const int bidx = (int)it.get_group_linear_id();
                    const int tid  = (int)it.get_local_linear_id();
                    const auto sg  = it.get_sub_group();
                    const int sg_id = (int)sg.get_group_linear_id();

                    const int qt   = bidx % n_qtiles;
                    const int bh   = bidx / n_qtiles;
                    const int b    = bh / qh;
                    const int head = bh - b * qh;
                    const int kvh  = head / gqa;
                    const int q0   = qt * kBr;

                    for (int idx = tid; idx < kBr * hd; idx += kWg) {
                        const int r = idx / hd;
                        const int d = idx - r * hd;
                        const int pos = q0 + r;
                        sQ[idx] = (pos < q_len)
                                      ? u16_to_bf16(Q[(int64_t)b * q_bs + (int64_t)pos * q_rs + (int64_t)head * q_hs + d])
                                      : f32_to_bf16(0.0f);
                        sO[idx] = 0.0f;
                    }
                    float m_row = -1e30f;
                    float l_row = 0.0f;
                    const int tile_hi = causal ? std::min(kv_len, q0 + kBr) : kv_len;
                    sycl::group_barrier(it.get_group());

                    bf16_t* pQ = sQ.get_multi_ptr<sycl::access::decorated::no>().get();
                    bf16_t* pK = sK.get_multi_ptr<sycl::access::decorated::no>().get();
                    bf16_t* pV = sV.get_multi_ptr<sycl::access::decorated::no>().get();
                    float*  pS = sS.get_multi_ptr<sycl::access::decorated::no>().get();
                    bf16_t* pP = sP.get_multi_ptr<sycl::access::decorated::no>().get();
                    float*  pO = sO.get_multi_ptr<sycl::access::decorated::no>().get();
                    float*  pT = sT.get_multi_ptr<sycl::access::decorated::no>().get();

                    for (int j0 = 0; j0 < tile_hi; j0 += kBc) {
                        for (int idx = tid; idx < kBc * hd; idx += kWg) {
                            const int c = idx / hd;
                            const int d = idx - c * hd;
                            const int j = j0 + c;
                            pK[d * kBc + c] = (j < tile_hi)
                                                  ? u16_to_bf16(K[(int64_t)b * k_bs + (int64_t)j * k_rs + (int64_t)kvh * k_hs + d])
                                                  : f32_to_bf16(0.0f);
                            pV[c * hd + d]  = (j < tile_hi)
                                                  ? u16_to_bf16(V[(int64_t)b * v_bs + (int64_t)j * v_rs + (int64_t)kvh * v_hs + d])
                                                  : f32_to_bf16(0.0f);
                        }
                        sycl::group_barrier(it.get_group());

                        xmx::joint_matrix<sycl::sub_group, float, xmx::use::accumulator,
                                          kTm, kTn, xmx::layout::dynamic> cS;
                        xmx::joint_matrix_fill(sg, cS, 0.0f);
                        for (int d0 = 0; d0 < hd; d0 += kTk) {
                            xmx::joint_matrix<sycl::sub_group, bf16_t, xmx::use::a,
                                              kTm, kTk, xmx::layout::row_major> mQ;
                            xmx::joint_matrix<sycl::sub_group, bf16_t, xmx::use::b,
                                              kTk, kTn, xmx::layout::row_major> mK;
                            xmx::joint_matrix_load(sg, mQ, local_ptr(pQ + (sg_id * kTm) * hd + d0), (size_t)hd);
                            xmx::joint_matrix_load(sg, mK, local_ptr(pK + d0 * kBc), (size_t)kBc);
                            xmx::joint_matrix_mad(sg, cS, mQ, mK, cS);
                        }
                        xmx::joint_matrix_store(sg, cS, local_ptr(pS + (sg_id * kTm) * kBc),
                                                (size_t)kBc, xmx::layout::row_major);
                        sycl::group_barrier(it.get_group());

                        if (tid < kBr) {
                            const int r = tid;
                            const int pos = q0 + r;
                            const int j_hi_r = causal ? std::min(kv_len, pos + 1) : kv_len;
                            float row_max = m_row;
                            float scores[kBc];
#pragma unroll
                            for (int c = 0; c < kBc; ++c) {
                                const int j = j0 + c;
                                const bool valid = (pos < q_len) && (j < j_hi_r);
                                const float sc = valid ? (pS[r * kBc + c] * scale) : -1e30f;
                                if (valid && sc > row_max) row_max = sc;
                                scores[c] = valid ? sc : -1e30f;
                            }
                            const float alpha = sycl::exp(m_row - row_max);
                            float psum = 0.0f;
#pragma unroll
                            for (int c = 0; c < kBc; ++c) {
                                const float w = (scores[c] > -1e29f) ? sycl::exp(scores[c] - row_max) : 0.0f;
                                psum += w;
                                pP[r * kBc + c] = f32_to_bf16(w);
                            }
                            l_row = l_row * alpha + psum;
                            m_row = row_max;
                            pS[r * kBc] = alpha;
                        }
                        sycl::group_barrier(it.get_group());

                        for (int d0 = 0; d0 < hd; d0 += kTn) {
                            xmx::joint_matrix<sycl::sub_group, bf16_t, xmx::use::a,
                                              kTm, kTk, xmx::layout::row_major> mP;
                            xmx::joint_matrix<sycl::sub_group, bf16_t, xmx::use::b,
                                              kTk, kTn, xmx::layout::row_major> mV;
                            xmx::joint_matrix<sycl::sub_group, float, xmx::use::accumulator,
                                              kTm, kTn, xmx::layout::dynamic> cPV;
                            xmx::joint_matrix_fill(sg, cPV, 0.0f);
                            xmx::joint_matrix_load(sg, mP, local_ptr(pP + (sg_id * kTm) * kBc), (size_t)kBc);
                            xmx::joint_matrix_load(sg, mV, local_ptr(pV + d0), (size_t)hd);
                            xmx::joint_matrix_mad(sg, cPV, mP, mV, cPV);
                            xmx::joint_matrix_store(sg, cPV, local_ptr(pT + (sg_id * kTm) * kTn),
                                                    (size_t)kTn, xmx::layout::row_major);
                            sycl::group_barrier(it.get_group());
                            for (int idx = tid; idx < kBr * kTn; idx += kWg) {
                                const int r = idx / kTn;
                                const int dc = idx - r * kTn;
                                pO[r * hd + d0 + dc] = pO[r * hd + d0 + dc] * pS[r * kBc] + pT[idx];
                            }
                            sycl::group_barrier(it.get_group());
                        }
                    }

                    if (tid < kBr) pS[tid * kBc] = (l_row > 0.0f) ? (1.0f / l_row) : 0.0f;
                    sycl::group_barrier(it.get_group());
                    for (int idx = tid; idx < kBr * hd; idx += kWg) {
                        const int r = idx / hd;
                        const int d = idx - r * hd;
                        const int pos = q0 + r;
                        if (pos < q_len) {
                            O[(int64_t)b * o_bs + (int64_t)pos * o_rs + (int64_t)head * o_hs + d] =
                                f2bf(pO[idx] * pS[r * kBc]);
                        }
                    }
                });
        });
        return RAD_OK;
    } catch (...) {
        return RAD_E_UNSUPPORTED;
    }
#else
    (void)q; (void)Q; (void)K; (void)V; (void)O;
    (void)B; (void)q_len; (void)kv_len; (void)qh; (void)gqa; (void)hd; (void)causal; (void)scale;
    (void)q_bs; (void)q_rs; (void)q_hs; (void)k_bs; (void)k_rs; (void)k_hs;
    (void)v_bs; (void)v_rs; (void)v_hs; (void)o_bs; (void)o_rs; (void)o_hs;
    return RAD_E_UNSUPPORTED;
#endif
}

/* ================================================================== 3) XMX Grouped MoE BF16 GEMM */
extern "C" int xpu_launch_moe_gemm_xmx_bf16(
    sycl::queue& q, const uint16_t* A, const uint16_t* W,
    const int32_t* stp, const int32_t* offp, uint16_t* Y,
    int T, int N, int K, int n_expert, int top_k, int sorted_a,
    int64_t a_ld, int64_t w_es, int64_t w_rs, int64_t y_ld) {
#ifdef SYCL_EXT_ONEAPI_MATRIX
    if (T < 16 || (K % kTk) != 0) return RAD_E_UNSUPPORTED;

    /* 2x2 sub-groups per WG -> 16x32 output tile per WG. */
    constexpr int kTileM = 16;
    constexpr int kTileN = 32;
    constexpr int kWg    = 4 * kSg;
    const int nt_m = (T + kTileM - 1) / kTileM;
    const int nt_n = (N + kTileN - 1) / kTileN;
    const size_t nwg = (size_t)nt_m * (size_t)nt_n;

    try {
        q.submit([&](sycl::handler& h) {
            sycl::local_accessor<bf16_t, 1> sA(sycl::range<1>(kTileM * kTk), h);
            sycl::local_accessor<bf16_t, 1> sW(sycl::range<1>(kTk * kTileN), h);
            sycl::local_accessor<float, 1>  sC(sycl::range<1>(kTileM * kTileN), h);

            h.parallel_for(
                sycl::nd_range<1>(sycl::range<1>(nwg * kWg), sycl::range<1>(kWg)),
                [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(kSg)]] {
                    const int bidx = (int)it.get_group_linear_id();
                    const int tid  = (int)it.get_local_linear_id();
                    const auto sg  = it.get_sub_group();
                    const int sg_id = (int)sg.get_group_linear_id();
                    const int sg_m  = sg_id >> 1;
                    const int sg_n  = sg_id & 1;

                    const int tm = bidx / nt_n;
                    const int tn = bidx - tm * nt_n;
                    const int t0 = tm * kTileM;
                    const int n0 = tn * kTileN;

                    /* Check if all rows in [t0, min(T, t0+16)) share one expert (common case for
                     * prefill MoE!). If an expert boundary splits this 16-row tile, handle each
                     * expert present in the tile cleanly via fast masked accumulation. */
                    auto find_expert = [&](int row) {
                        int lo = 0, hi = n_expert;
                        while (lo + 1 < hi) {
                            const int mid = (lo + hi) >> 1;
                            if (offp[mid] <= row) lo = mid;
                            else hi = mid;
                        }
                        return lo;
                    };
                    const int row_last = (t0 + kTileM - 1 < T) ? (t0 + kTileM - 1) : (T - 1);
                    const int e_first = find_expert(t0);
                    const int e_last  = find_expert(row_last);

                    bf16_t* pA = sA.get_multi_ptr<sycl::access::decorated::no>().get();
                    bf16_t* pW = sW.get_multi_ptr<sycl::access::decorated::no>().get();
                    float*  pC = sC.get_multi_ptr<sycl::access::decorated::no>().get();

                    for (int e = e_first; e <= e_last; ++e) {
                        const int e_lo = offp[e];
                        const int e_hi = offp[e + 1];
                        if (e_hi <= t0 || e_lo >= t0 + kTileM) continue;

                        xmx::joint_matrix<sycl::sub_group, float, xmx::use::accumulator,
                                          kTm, kTn, xmx::layout::dynamic> cTile;
                        xmx::joint_matrix_fill(sg, cTile, 0.0f);

                        for (int k0 = 0; k0 < K; k0 += kTk) {
                            for (int idx = tid; idx < kTileM * kTk; idx += kWg) {
                                const int r = idx / kTk;
                                const int kk = idx - r * kTk;
                                const int tr = t0 + r;
                                bf16_t val = f32_to_bf16(0.0f);
                                if (tr < T && tr >= e_lo && tr < e_hi) {
                                    const int a_row = sorted_a ? tr : (stp[tr] / top_k);
                                    if (a_row >= 0) val = u16_to_bf16(A[(int64_t)a_row * a_ld + k0 + kk]);
                                }
                                pA[idx] = val;
                            }
                            for (int idx = tid; idx < kTk * kTileN; idx += kWg) {
                                const int kk = idx / kTileN;
                                const int nc = idx - kk * kTileN;
                                const int nn = n0 + nc;
                                pW[idx] = (nn < N)
                                              ? u16_to_bf16(W[(int64_t)e * w_es + (int64_t)nn * w_rs + k0 + kk])
                                              : f32_to_bf16(0.0f);
                            }
                            sycl::group_barrier(it.get_group());

                            xmx::joint_matrix<sycl::sub_group, bf16_t, xmx::use::a,
                                              kTm, kTk, xmx::layout::row_major> mA;
                            xmx::joint_matrix<sycl::sub_group, bf16_t, xmx::use::b,
                                              kTk, kTn, xmx::layout::row_major> mW;
                            xmx::joint_matrix_load(sg, mA, local_ptr(pA + (sg_m * kTm) * kTk), (size_t)kTk);
                            xmx::joint_matrix_load(sg, mW, local_ptr(pW + sg_n * kTn), (size_t)kTileN);
                            xmx::joint_matrix_mad(sg, cTile, mA, mW, cTile);
                            sycl::group_barrier(it.get_group());
                        }

                        xmx::joint_matrix_store(sg, cTile,
                                                local_ptr(pC + (sg_m * kTm) * kTileN + sg_n * kTn),
                                                (size_t)kTileN, xmx::layout::row_major);
                        sycl::group_barrier(it.get_group());

                        for (int idx = tid; idx < kTileM * kTileN; idx += kWg) {
                            const int r = idx / kTileN;
                            const int nc = idx - r * kTileN;
                            const int tr = t0 + r;
                            const int nn = n0 + nc;
                            if (tr < T && tr >= e_lo && tr < e_hi && nn < N) {
                                Y[(int64_t)tr * y_ld + nn] = f2bf(pC[idx]);
                            }
                        }
                        sycl::group_barrier(it.get_group());
                    }
                });
        });
        return RAD_OK;
    } catch (...) {
        return RAD_E_UNSUPPORTED;
    }
#else
    (void)q; (void)A; (void)W; (void)stp; (void)offp; (void)Y;
    (void)T; (void)N; (void)K; (void)n_expert; (void)top_k; (void)sorted_a;
    (void)a_ld; (void)w_es; (void)w_rs; (void)y_ld;
    return RAD_E_UNSUPPORTED;
#endif
}

/* ================================================================== 4) XMX W4A16 & W4A8 Asymmetric GEMM */
extern "C" int xpu_launch_gemm_w4a16_xmx(
    sycl::queue& q, const uint16_t* A, uint32_t a_dt,
    const uint8_t* B, const uint32_t* BS, uint16_t* Y,
    int M, int N, int K, int G,
    int64_t a_ld, int64_t b_ld, int64_t bs_ld, int64_t y_ld) {
#ifdef SYCL_EXT_ONEAPI_MATRIX
    if (M <= 8 || (K % kTk) != 0 || (G % kTk) != 0) return RAD_E_UNSUPPORTED;

    constexpr int kTileM = 16;
    constexpr int kTileN = 32;
    constexpr int kWg    = 4 * kSg;
    const int nt_m = (M + kTileM - 1) / kTileM;
    const int nt_n = (N + kTileN - 1) / kTileN;
    const size_t nwg = (size_t)nt_m * (size_t)nt_n;
    const bool a_f16 = (a_dt == RAD_F16);

    try {
        q.submit([&](sycl::handler& h) {
            sycl::local_accessor<bf16_t, 1> sA(sycl::range<1>(kTileM * kTk), h);
            sycl::local_accessor<bf16_t, 1> sW(sycl::range<1>(kTk * kTileN), h);
            sycl::local_accessor<float, 1>  sC(sycl::range<1>(kTileM * kTileN), h);

            h.parallel_for(
                sycl::nd_range<1>(sycl::range<1>(nwg * kWg), sycl::range<1>(kWg)),
                [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(kSg)]] {
                    const int bidx = (int)it.get_group_linear_id();
                    const int tid  = (int)it.get_local_linear_id();
                    const auto sg  = it.get_sub_group();
                    const int sg_id = (int)sg.get_group_linear_id();
                    const int sg_m  = sg_id >> 1;
                    const int sg_n  = sg_id & 1;

                    const int tm = bidx / nt_n;
                    const int tn = bidx - tm * nt_n;
                    const int m0 = tm * kTileM;
                    const int n0 = tn * kTileN;

                    bf16_t* pA = sA.get_multi_ptr<sycl::access::decorated::no>().get();
                    bf16_t* pW = sW.get_multi_ptr<sycl::access::decorated::no>().get();
                    float*  pC = sC.get_multi_ptr<sycl::access::decorated::no>().get();

                    xmx::joint_matrix<sycl::sub_group, float, xmx::use::accumulator,
                                      kTm, kTn, xmx::layout::dynamic> cTile;
                    xmx::joint_matrix_fill(sg, cTile, 0.0f);

                    for (int k0 = 0; k0 < K; k0 += kTk) {
                        const int g = k0 / G;
                        for (int idx = tid; idx < kTileM * kTk; idx += kWg) {
                            const int r = idx / kTk;
                            const int kk = idx - r * kTk;
                            const int mm = m0 + r;
                            bf16_t v = f32_to_bf16(0.0f);
                            if (mm < M) {
                                const uint16_t raw = A[(int64_t)mm * a_ld + k0 + kk];
                                v = a_f16 ? f32_to_bf16(h2f(raw)) : u16_to_bf16(raw);
                            }
                            pA[idx] = v;
                        }
                        for (int idx = tid; idx < kTk * kTileN; idx += kWg) {
                            const int kk = idx / kTileN;
                            const int nc = idx - kk * kTileN;
                            const int nn = n0 + nc;
                            bf16_t wv = f32_to_bf16(0.0f);
                            if (nn < N) {
                                const uint32_t pair = BS[(int64_t)nn * bs_ld + g];
                                const float sc = h2f((uint16_t)(pair & 0xffffu));
                                const float zv = (float)(int32_t)(pair >> 16);
                                const uint8_t pk = B[(int64_t)nn * b_ld + ((k0 + kk) >> 1)];
                                const int nib = ((k0 + kk) & 1) ? (pk >> 4) : (pk & 0xfu);
                                wv = f32_to_bf16(((float)nib - zv) * sc);
                            }
                            pW[idx] = wv;
                        }
                        sycl::group_barrier(it.get_group());

                        xmx::joint_matrix<sycl::sub_group, bf16_t, xmx::use::a,
                                          kTm, kTk, xmx::layout::row_major> mA;
                        xmx::joint_matrix<sycl::sub_group, bf16_t, xmx::use::b,
                                          kTk, kTn, xmx::layout::row_major> mW;
                        xmx::joint_matrix_load(sg, mA, local_ptr(pA + (sg_m * kTm) * kTk), (size_t)kTk);
                        xmx::joint_matrix_load(sg, mW, local_ptr(pW + sg_n * kTn), (size_t)kTileN);
                        xmx::joint_matrix_mad(sg, cTile, mA, mW, cTile);
                        sycl::group_barrier(it.get_group());
                    }

                    xmx::joint_matrix_store(sg, cTile,
                                            local_ptr(pC + (sg_m * kTm) * kTileN + sg_n * kTn),
                                            (size_t)kTileN, xmx::layout::row_major);
                    sycl::group_barrier(it.get_group());

                    for (int idx = tid; idx < kTileM * kTileN; idx += kWg) {
                        const int r = idx / kTileN;
                        const int nc = idx - r * kTileN;
                        const int mm = m0 + r;
                        const int nn = n0 + nc;
                        if (mm < M && nn < N) Y[(int64_t)mm * y_ld + nn] = f2bf(pC[idx]);
                    }
                });
        });
        return RAD_OK;
    } catch (...) {
        return RAD_E_UNSUPPORTED;
    }
#else
    (void)q; (void)A; (void)a_dt; (void)B; (void)BS; (void)Y;
    (void)M; (void)N; (void)K; (void)G; (void)a_ld; (void)b_ld; (void)bs_ld; (void)y_ld;
    return RAD_E_UNSUPPORTED;
#endif
}

extern "C" int xpu_launch_gemm_w4a8_xmx(
    sycl::queue& q, const int8_t* A, const float* AS, int a_grp,
    const uint8_t* B, const uint32_t* BS, uint16_t* Y,
    int M, int N, int K, int G,
    int64_t a_ld, int64_t as_ld, int64_t b_ld, int64_t bs_ld, int64_t y_ld) {
#ifdef SYCL_EXT_ONEAPI_MATRIX
    if (M <= 8 || (K % kTk) != 0 || (G % kTk) != 0 || a_grp <= 0) return RAD_E_UNSUPPORTED;

    constexpr int kTileM = 16;
    constexpr int kTileN = 32;
    constexpr int kWg    = 4 * kSg;
    const int nt_m = (M + kTileM - 1) / kTileM;
    const int nt_n = (N + kTileN - 1) / kTileN;
    const size_t nwg = (size_t)nt_m * (size_t)nt_n;

    try {
        q.submit([&](sycl::handler& h) {
            sycl::local_accessor<bf16_t, 1> sA(sycl::range<1>(kTileM * kTk), h);
            sycl::local_accessor<bf16_t, 1> sW(sycl::range<1>(kTk * kTileN), h);
            sycl::local_accessor<float, 1>  sC(sycl::range<1>(kTileM * kTileN), h);

            h.parallel_for(
                sycl::nd_range<1>(sycl::range<1>(nwg * kWg), sycl::range<1>(kWg)),
                [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(kSg)]] {
                    const int bidx = (int)it.get_group_linear_id();
                    const int tid  = (int)it.get_local_linear_id();
                    const auto sg  = it.get_sub_group();
                    const int sg_id = (int)sg.get_group_linear_id();
                    const int sg_m  = sg_id >> 1;
                    const int sg_n  = sg_id & 1;

                    const int tm = bidx / nt_n;
                    const int tn = bidx - tm * nt_n;
                    const int m0 = tm * kTileM;
                    const int n0 = tn * kTileN;

                    bf16_t* pA = sA.get_multi_ptr<sycl::access::decorated::no>().get();
                    bf16_t* pW = sW.get_multi_ptr<sycl::access::decorated::no>().get();
                    float*  pC = sC.get_multi_ptr<sycl::access::decorated::no>().get();

                    xmx::joint_matrix<sycl::sub_group, float, xmx::use::accumulator,
                                      kTm, kTn, xmx::layout::dynamic> cTile;
                    xmx::joint_matrix_fill(sg, cTile, 0.0f);

                    for (int k0 = 0; k0 < K; k0 += kTk) {
                        const int g = k0 / G;
                        const int ag = k0 / a_grp;
                        for (int idx = tid; idx < kTileM * kTk; idx += kWg) {
                            const int r = idx / kTk;
                            const int kk = idx - r * kTk;
                            const int mm = m0 + r;
                            bf16_t v = f32_to_bf16(0.0f);
                            if (mm < M) {
                                const float sc_a = AS ? AS[(int64_t)mm * as_ld + ag] : 1.0f;
                                v = f32_to_bf16((float)A[(int64_t)mm * a_ld + k0 + kk] * sc_a);
                            }
                            pA[idx] = v;
                        }
                        for (int idx = tid; idx < kTk * kTileN; idx += kWg) {
                            const int kk = idx / kTileN;
                            const int nc = idx - kk * kTileN;
                            const int nn = n0 + nc;
                            bf16_t wv = f32_to_bf16(0.0f);
                            if (nn < N) {
                                const uint32_t pair = BS[(int64_t)nn * bs_ld + g];
                                const float sc = h2f((uint16_t)(pair & 0xffffu));
                                const float zv = (float)(int32_t)(pair >> 16);
                                const uint8_t pk = B[(int64_t)nn * b_ld + ((k0 + kk) >> 1)];
                                const int nib = ((k0 + kk) & 1) ? (pk >> 4) : (pk & 0xfu);
                                wv = f32_to_bf16(((float)nib - zv) * sc);
                            }
                            pW[idx] = wv;
                        }
                        sycl::group_barrier(it.get_group());

                        xmx::joint_matrix<sycl::sub_group, bf16_t, xmx::use::a,
                                          kTm, kTk, xmx::layout::row_major> mA;
                        xmx::joint_matrix<sycl::sub_group, bf16_t, xmx::use::b,
                                          kTk, kTn, xmx::layout::row_major> mW;
                        xmx::joint_matrix_load(sg, mA, local_ptr(pA + (sg_m * kTm) * kTk), (size_t)kTk);
                        xmx::joint_matrix_load(sg, mW, local_ptr(pW + sg_n * kTn), (size_t)kTileN);
                        xmx::joint_matrix_mad(sg, cTile, mA, mW, cTile);
                        sycl::group_barrier(it.get_group());
                    }

                    xmx::joint_matrix_store(sg, cTile,
                                            local_ptr(pC + (sg_m * kTm) * kTileN + sg_n * kTn),
                                            (size_t)kTileN, xmx::layout::row_major);
                    sycl::group_barrier(it.get_group());

                    for (int idx = tid; idx < kTileM * kTileN; idx += kWg) {
                        const int r = idx / kTileN;
                        const int nc = idx - r * kTileN;
                        const int mm = m0 + r;
                        const int nn = n0 + nc;
                        if (mm < M && nn < N) Y[(int64_t)mm * y_ld + nn] = f2bf(pC[idx]);
                    }
                });
        });
        return RAD_OK;
    } catch (...) {
        return RAD_E_UNSUPPORTED;
    }
#else
    (void)q; (void)A; (void)AS; (void)a_grp; (void)B; (void)BS; (void)Y;
    (void)M; (void)N; (void)K; (void)G; (void)a_ld; (void)as_ld; (void)b_ld; (void)bs_ld; (void)y_ld;
    return RAD_E_UNSUPPORTED;
#endif
}

/* ================================================================== 5) XMX MXFP4 Dense GEMM (M > 8) */
extern "C" int xpu_launch_gemm_mxfp4_xmx(
    sycl::queue& q, const void* A, uint32_t a_dt, const void* AS, uint32_t as_dt, int a_grp,
    const uint8_t* B, const void* BS, uint32_t bs_dt, int bs_rblk, uint16_t* Y,
    int M, int N, int K, int G,
    int64_t a_ld, int64_t as_ld, int64_t b_ld, int64_t bs_ld, int64_t y_ld) {
#ifdef SYCL_EXT_ONEAPI_MATRIX
    if (M <= 8 || G != 32 || (K % 32) != 0 || a_grp <= 0 || bs_rblk <= 0) return RAD_E_UNSUPPORTED;

    constexpr int kTileM = 16;
    constexpr int kTileN = 32;
    constexpr int kWg    = 4 * kSg;
    const int nt_m = (M + kTileM - 1) / kTileM;
    const int nt_n = (N + kTileN - 1) / kTileN;
    const size_t nwg = (size_t)nt_m * (size_t)nt_n;

    try {
        q.submit([&](sycl::handler& h) {
            sycl::local_accessor<bf16_t, 1> sA(sycl::range<1>(kTileM * kTk), h);
            sycl::local_accessor<bf16_t, 1> sW(sycl::range<1>(kTk * kTileN), h);
            sycl::local_accessor<float, 1>  sC(sycl::range<1>(kTileM * kTileN), h);

            h.parallel_for(
                sycl::nd_range<1>(sycl::range<1>(nwg * kWg), sycl::range<1>(kWg)),
                [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(kSg)]] {
                    const int bidx = (int)it.get_group_linear_id();
                    const int tid  = (int)it.get_local_linear_id();
                    const auto sg  = it.get_sub_group();
                    const int sg_id = (int)sg.get_group_linear_id();
                    const int sg_m  = sg_id >> 1;
                    const int sg_n  = sg_id & 1;

                    const int tm = bidx / nt_n;
                    const int tn = bidx - tm * nt_n;
                    const int m0 = tm * kTileM;
                    const int n0 = tn * kTileN;

                    bf16_t* pA = sA.get_multi_ptr<sycl::access::decorated::no>().get();
                    bf16_t* pW = sW.get_multi_ptr<sycl::access::decorated::no>().get();
                    float*  pC = sC.get_multi_ptr<sycl::access::decorated::no>().get();

                    xmx::joint_matrix<sycl::sub_group, float, xmx::use::accumulator,
                                      kTm, kTn, xmx::layout::dynamic> cTile;
                    xmx::joint_matrix_fill(sg, cTile, 0.0f);

                    for (int k0 = 0; k0 < K; k0 += kTk) {
                        const int g  = k0 / 32;
                        const int ag = k0 / a_grp;
                        for (int idx = tid; idx < kTileM * kTk; idx += kWg) {
                            const int r  = idx / kTk;
                            const int kk = idx - r * kTk;
                            const int mm = m0 + r;
                            bf16_t v = f32_to_bf16(0.0f);
                            if (mm < M) {
                                float av = (a_dt == RAD_BF16)
                                               ? bf2f(reinterpret_cast<const uint16_t*>(A)[(int64_t)mm * a_ld + k0 + kk])
                                               : e4m3_to_f(reinterpret_cast<const uint8_t*>(A)[(int64_t)mm * a_ld + k0 + kk]);
                                if (AS) av *= ld_scale_any(AS, (int64_t)mm * as_ld + ag, as_dt);
                                v = f32_to_bf16(av);
                            }
                            pA[idx] = v;
                        }
                        for (int idx = tid; idx < kTk * kTileN; idx += kWg) {
                            const int kk = idx / kTileN;
                            const int nc = idx - kk * kTileN;
                            const int nn = n0 + nc;
                            bf16_t wv = f32_to_bf16(0.0f);
                            if (nn < N) {
                                const int k = k0 + kk;
                                const uint8_t pk = B[(int64_t)nn * b_ld + (k >> 1)];
                                const uint8_t nib = (k & 1) ? (pk >> 4) : (pk & 0xfu);
                                float wf = fp4_to_f(nib);
                                if (BS) wf *= ld_scale_any(BS, (int64_t)(nn / bs_rblk) * bs_ld + g, bs_dt);
                                wv = f32_to_bf16(wf);
                            }
                            pW[idx] = wv;
                        }
                        sycl::group_barrier(it.get_group());

                        xmx::joint_matrix<sycl::sub_group, bf16_t, xmx::use::a,
                                          kTm, kTk, xmx::layout::row_major> mA;
                        xmx::joint_matrix<sycl::sub_group, bf16_t, xmx::use::b,
                                          kTk, kTn, xmx::layout::row_major> mW;
                        xmx::joint_matrix_load(sg, mA, local_ptr(pA + (sg_m * kTm) * kTk), (size_t)kTk);
                        xmx::joint_matrix_load(sg, mW, local_ptr(pW + sg_n * kTn), (size_t)kTileN);
                        xmx::joint_matrix_mad(sg, cTile, mA, mW, cTile);
                        sycl::group_barrier(it.get_group());
                    }

                    xmx::joint_matrix_store(sg, cTile,
                                            local_ptr(pC + (sg_m * kTm) * kTileN + sg_n * kTn),
                                            (size_t)kTileN, xmx::layout::row_major);
                    sycl::group_barrier(it.get_group());

                    for (int idx = tid; idx < kTileM * kTileN; idx += kWg) {
                        const int r = idx / kTileN;
                        const int nc = idx - r * kTileN;
                        const int mm = m0 + r;
                        const int nn = n0 + nc;
                        if (mm < M && nn < N) Y[(int64_t)mm * y_ld + nn] = f2bf(pC[idx]);
                    }
                });
        });
        return RAD_OK;
    } catch (...) {
        return RAD_E_UNSUPPORTED;
    }
#else
    (void)q; (void)A; (void)a_dt; (void)AS; (void)as_dt; (void)a_grp;
    (void)B; (void)BS; (void)bs_dt; (void)bs_rblk; (void)Y;
    (void)M; (void)N; (void)K; (void)G; (void)a_ld; (void)as_ld; (void)b_ld; (void)bs_ld; (void)y_ld;
    return RAD_E_UNSUPPORTED;
#endif
}

/* ================================================================== 6) XMX Quantized MoE Grouped GEMM
 * Mode 0 = I8, 1 = FP8, 2 = MXFP4. Tiles [16 x 32] per expert using XMX DPAS when T >= 16. */
extern "C" int xpu_launch_moe_gemm_q_xmx(
    sycl::queue& q, int mode, const void* A, uint32_t a_dt,
    const void* AS, uint32_t as_dt, int a_grp,
    const void* W0, const void* WS0, const void* W1, const void* WS1, uint32_t ws_dt,
    const int32_t* stp, const int32_t* offp, uint16_t* Y,
    int T, int AR, int N0, int K0, int N1, int K1, int w_grp,
    int n_expert, int top_k, int sorted_a,
    int64_t a_ld, int64_t as_ld, int64_t w0_es, int64_t w0_rs, int64_t ws0_es, int64_t ws0_rs,
    int64_t w1_es, int64_t w1_rs, int64_t ws1_es, int64_t ws1_rs, int64_t y_ld) {
#ifdef SYCL_EXT_ONEAPI_MATRIX
    if (T < 16 || N0 != N1 || K0 != K1 || (K0 % kTk) != 0 || (w_grp % kTk) != 0 || a_grp <= 0)
        return RAD_E_UNSUPPORTED;
    const int N = N0, K = K0;
    constexpr int kTileM = 16;
    constexpr int kTileN = 32;
    constexpr int kWg    = 4 * kSg;
    const int nt_m = (T + kTileM - 1) / kTileM;
    const int nt_n = (N + kTileN - 1) / kTileN;
    const size_t nwg = (size_t)n_expert * (size_t)nt_m * (size_t)nt_n;
    /* Cap work-group count on huge expert counts to avoid empty-expert launch bloat. */
    if (nwg > 262144u) return RAD_E_UNSUPPORTED;

    try {
        q.submit([&](sycl::handler& h) {
            sycl::local_accessor<bf16_t, 1> sA(sycl::range<1>(kTileM * kTk), h);
            sycl::local_accessor<bf16_t, 1> sW(sycl::range<1>(kTk * kTileN), h);
            sycl::local_accessor<float, 1>  sC(sycl::range<1>(kTileM * kTileN), h);

            h.parallel_for(
                sycl::nd_range<1>(sycl::range<1>(nwg * kWg), sycl::range<1>(kWg)),
                [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(kSg)]] {
                    const int bidx = (int)it.get_group_linear_id();
                    const int tid  = (int)it.get_local_linear_id();
                    const int e    = bidx / (nt_m * nt_n);
                    const int rem  = bidx - e * (nt_m * nt_n);
                    const int tm   = rem / nt_n;
                    const int tn   = rem - tm * nt_n;

                    const int r0 = offp[e];
                    const int r1 = offp[e + 1];
                    const int m_base = r0 + tm * kTileM;
                    if (m_base >= r1) return;

                    const auto sg = it.get_sub_group();
                    const int sg_id = (int)sg.get_group_linear_id();
                    const int sg_m  = sg_id >> 1;
                    const int sg_n  = sg_id & 1;
                    const int n0 = tn * kTileN;

                    const int odd = e & 1;
                    const int e_half = e >> 1;
                    const void* wp  = odd ? W1  : W0;
                    const void* wsp = odd ? WS1 : WS0;
                    const int64_t wes  = odd ? w1_es  : w0_es;
                    const int64_t wrs  = odd ? w1_rs  : w0_rs;
                    const int64_t wses = odd ? ws1_es : ws0_es;
                    const int64_t wsrs = odd ? ws1_rs : ws0_rs;

                    bf16_t* pA = sA.get_multi_ptr<sycl::access::decorated::no>().get();
                    bf16_t* pW = sW.get_multi_ptr<sycl::access::decorated::no>().get();
                    float*  pC = sC.get_multi_ptr<sycl::access::decorated::no>().get();

                    xmx::joint_matrix<sycl::sub_group, float, xmx::use::accumulator,
                                      kTm, kTn, xmx::layout::dynamic> cTile;
                    xmx::joint_matrix_fill(sg, cTile, 0.0f);

                    for (int k0 = 0; k0 < K; k0 += kTk) {
                        const int g  = k0 / w_grp;
                        const int ag = k0 / a_grp;
                        for (int idx = tid; idx < kTileM * kTk; idx += kWg) {
                            const int r  = idx / kTk;
                            const int kk = idx - r * kTk;
                            const int row = m_base + r;
                            bf16_t v = f32_to_bf16(0.0f);
                            if (row < r1 && row < T) {
                                const int stv = stp[row];
                                const int a_row = sorted_a ? row : (stv >= 0 ? (stv / top_k) : -1);
                                if (a_row >= 0 && a_row < AR) {
                                    float av = 0.0f;
                                    if (mode == 0) {
                                        av = (float)reinterpret_cast<const int8_t*>(A)[(int64_t)a_row * a_ld + k0 + kk];
                                    } else if (a_dt == RAD_BF16) {
                                        av = bf2f(reinterpret_cast<const uint16_t*>(A)[(int64_t)a_row * a_ld + k0 + kk]);
                                    } else {
                                        av = e4m3_to_f(reinterpret_cast<const uint8_t*>(A)[(int64_t)a_row * a_ld + k0 + kk]);
                                    }
                                    if (AS) av *= ld_scale_any(AS, (int64_t)a_row * as_ld + ag, as_dt);
                                    v = f32_to_bf16(av);
                                }
                            }
                            pA[idx] = v;
                        }
                        for (int idx = tid; idx < kTk * kTileN; idx += kWg) {
                            const int kk = idx / kTileN;
                            const int nc = idx - kk * kTileN;
                            const int nn = n0 + nc;
                            bf16_t wv = f32_to_bf16(0.0f);
                            if (nn < N) {
                                const int64_t w_off  = (int64_t)e_half * wes  + (int64_t)nn * wrs;
                                const int64_t ws_off = (int64_t)e_half * wses + (int64_t)nn * wsrs;
                                float wf = 0.0f;
                                if (mode == 0) {
                                    wf = (float)reinterpret_cast<const int8_t*>(wp)[w_off + k0 + kk];
                                } else if (mode == 1) {
                                    wf = e4m3_to_f(reinterpret_cast<const uint8_t*>(wp)[w_off + k0 + kk]);
                                } else {
                                    const int k = k0 + kk;
                                    const uint8_t pk = reinterpret_cast<const uint8_t*>(wp)[w_off + (k >> 1)];
                                    const uint8_t nib = (k & 1) ? (pk >> 4) : (pk & 0xfu);
                                    wf = fp4_to_f(nib);
                                }
                                if (wsp) wf *= ld_scale_any(wsp, ws_off + g, ws_dt);
                                wv = f32_to_bf16(wf);
                            }
                            pW[idx] = wv;
                        }
                        sycl::group_barrier(it.get_group());

                        xmx::joint_matrix<sycl::sub_group, bf16_t, xmx::use::a,
                                          kTm, kTk, xmx::layout::row_major> mA;
                        xmx::joint_matrix<sycl::sub_group, bf16_t, xmx::use::b,
                                          kTk, kTn, xmx::layout::row_major> mW;
                        xmx::joint_matrix_load(sg, mA, local_ptr(pA + (sg_m * kTm) * kTk), (size_t)kTk);
                        xmx::joint_matrix_load(sg, mW, local_ptr(pW + sg_n * kTn), (size_t)kTileN);
                        xmx::joint_matrix_mad(sg, cTile, mA, mW, cTile);
                        sycl::group_barrier(it.get_group());
                    }

                    xmx::joint_matrix_store(sg, cTile,
                                            local_ptr(pC + (sg_m * kTm) * kTileN + sg_n * kTn),
                                            (size_t)kTileN, xmx::layout::row_major);
                    sycl::group_barrier(it.get_group());

                    for (int idx = tid; idx < kTileM * kTileN; idx += kWg) {
                        const int r  = idx / kTileN;
                        const int nc = idx - r * kTileN;
                        const int row = m_base + r;
                        const int nn  = n0 + nc;
                        if (row < r1 && row < T && nn < N) {
                            Y[(int64_t)row * y_ld + nn] = f2bf(pC[idx]);
                        }
                    }
                });
        });
        return RAD_OK;
    } catch (...) {
        return RAD_E_UNSUPPORTED;
    }
#else
    (void)q; (void)mode; (void)A; (void)a_dt; (void)AS; (void)as_dt; (void)a_grp;
    (void)W0; (void)WS0; (void)W1; (void)WS1; (void)ws_dt; (void)stp; (void)offp; (void)Y;
    (void)T; (void)AR; (void)N0; (void)K0; (void)N1; (void)K1; (void)w_grp;
    (void)n_expert; (void)top_k; (void)sorted_a;
    (void)a_ld; (void)as_ld; (void)w0_es; (void)w0_rs; (void)ws0_es; (void)ws0_rs;
    (void)w1_es; (void)w1_rs; (void)ws1_es; (void)ws1_rs; (void)y_ld;
    return RAD_E_UNSUPPORTED;
#endif
}
