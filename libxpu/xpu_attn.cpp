// SPDX-License-Identifier: Apache-2.0
/* libxpu/xpu_attn.cpp -- Paged Attention (BF16/I8/FP8 KV, any head_dim <= 512, GQA, sliding
 * window, varlen cu_seqlens) and Dense Attention (BF16, causal/non-causal) for Intel XPU SYCL. */
#include "xpu_common.h"
#include "xpu_plugin.h"

#include <cmath>
#include <cstdint>

namespace {

using namespace xpu;

enum XpuKvForm : int {
    XKV_BF16 = 0,
    XKV_I8   = 1,
    XKV_FP8  = 2,
};

template <int FORM>
int launch_attn_paged(sycl::queue& q, const uint16_t* Q, const void* KV,
                      const int32_t* block_table, const int32_t* seq_used,
                      const float* k_descale, const float* v_descale,
                      const int32_t* cu_seqlens, uint16_t* O,
                      int qrows, int qh, int kvh, int gqa, int hd, int bs,
                      int causal, int window, float scale, int n_seq, int q_len, int64_t jcap,
                      int64_t q_rs, int64_t q_hs, int64_t o_rs, int64_t o_hs,
                      int64_t bt_rs, int64_t bt_cs, int64_t kv_bs, int64_t kv_hs, int64_t kv_ts) {
    constexpr int kWg = 64;
    const size_t nwg = (size_t)qrows * (size_t)qh;
    try {
        q.submit([&](sycl::handler& h) {
            h.parallel_for(sycl::nd_range<1>(nwg * kWg, kWg), [=](sycl::nd_item<1> it) {
                const int bidx = (int)it.get_group_linear_id();
                const int tid = (int)it.get_local_linear_id();
                const int r = bidx / qh;
                const int head = bidx - r * qh;
                const int kvh_i = head / gqa;

                int seq = 0, pos = 0, qlen_s = q_len;
                if (cu_seqlens) {
                    int lo = 0, hi = n_seq;
                    while (lo + 1 < hi) {
                        const int mid = (lo + hi) >> 1;
                        if (cu_seqlens[mid] <= r) lo = mid;
                        else hi = mid;
                    }
                    seq = lo;
                    pos = r - cu_seqlens[seq];
                    qlen_s = cu_seqlens[seq + 1] - cu_seqlens[seq];
                } else {
                    seq = r / q_len;
                    pos = r - seq * q_len;
                }

                int used = seq_used[seq];
                if (used < 0) used = 0;
                if ((int64_t)used > jcap) used = (int)jcap;
                const int q_pos = used - qlen_s + pos;
                int j_hi = causal ? (q_pos + 1) : used;
                if (j_hi > used) j_hi = used;
                if (j_hi < 0) j_hi = 0;
                int j_lo = 0;
                if (window > 0) {
                    const int wlo = q_pos - window + 1;
                    if (wlo > j_lo) j_lo = wlo;
                    if (!causal) {
                        const int whi = q_pos + window;
                        if (whi < j_hi) j_hi = whi;
                    }
                }

                const uint16_t* qrow = Q + (int64_t)r * q_rs + (int64_t)head * q_hs;
                float acc[8] = { 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f };
                float qreg[8] = { 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f };
                for (int u = 0; u < 8; ++u) {
                    const int d = tid + u * kWg;
                    if (d < hd) qreg[u] = bf2f(qrow[d]) * scale;
                }
                const auto grp = it.get_group();

                float m_val = -1e30f;
                float l_val = 0.0f;
                const float kd = (FORM == XKV_FP8 && k_descale) ? k_descale[kvh_i] : 1.0f;
                const float vd = (FORM == XKV_FP8 && v_descale) ? v_descale[kvh_i] : 1.0f;

                for (int j = j_lo; j < j_hi; ++j) {
                    const int lb = j / bs;
                    const int to = j - lb * bs;
                    const int pb = block_table[(int64_t)seq * bt_rs + (int64_t)lb * bt_cs];
                    if (pb < 0) continue;
                    const int64_t kv_off = (int64_t)pb * kv_bs + (int64_t)kvh_i * kv_hs + (int64_t)to * kv_ts;

                    float dot = 0.0f;
                    float ksc = 1.0f, vsc = 1.0f;
                    if constexpr (FORM == XKV_BF16) {
                        const auto* kp = reinterpret_cast<const uint16_t*>(KV) + kv_off;
                        for (int u = 0; u < 8; ++u) {
                            const int d = tid + u * kWg;
                            if (d < hd) dot += qreg[u] * bf2f(kp[d]);
                        }
                    } else if constexpr (FORM == XKV_I8) {
                        const auto* kp = reinterpret_cast<const int8_t*>(KV) + kv_off;
                        const auto* sp = reinterpret_cast<const uint16_t*>(kp + 2 * hd);
                        ksc = h2f(sp[0]);
                        vsc = h2f(sp[1]);
                        for (int u = 0; u < 8; ++u) {
                            const int d = tid + u * kWg;
                            if (d < hd) dot += qreg[u] * ((float)kp[d] * ksc);
                        }
                    } else {
                        const auto* kp = reinterpret_cast<const uint8_t*>(KV) + kv_off;
                        for (int u = 0; u < 8; ++u) {
                            const int d = tid + u * kWg;
                            if (d < hd) dot += qreg[u] * (e4m3_to_f(kp[d]) * kd);
                        }
                    }

                    const float score = sycl::reduce_over_group(grp, dot, sycl::plus<float>());
                    const float m_new = score > m_val ? score : m_val;
                    const float alpha = sycl::exp(m_val - m_new);
                    const float w = sycl::exp(score - m_new);
                    l_val = l_val * alpha + w;
                    m_val = m_new;

                    if constexpr (FORM == XKV_BF16) {
                        const auto* vp = reinterpret_cast<const uint16_t*>(KV) + kv_off + hd;
                        for (int u = 0; u < 8; ++u) {
                            const int d = tid + u * kWg;
                            if (d < hd) acc[u] = acc[u] * alpha + w * bf2f(vp[d]);
                        }
                    } else if constexpr (FORM == XKV_I8) {
                        const auto* vp = reinterpret_cast<const int8_t*>(KV) + kv_off + hd;
                        for (int u = 0; u < 8; ++u) {
                            const int d = tid + u * kWg;
                            if (d < hd) acc[u] = acc[u] * alpha + w * ((float)vp[d] * vsc);
                        }
                    } else {
                        const auto* vp = reinterpret_cast<const uint8_t*>(KV) + kv_off + hd;
                        for (int u = 0; u < 8; ++u) {
                            const int d = tid + u * kWg;
                            if (d < hd) acc[u] = acc[u] * alpha + w * (e4m3_to_f(vp[d]) * vd);
                        }
                    }
                }

                const float inv_l = l_val > 0.0f ? (1.0f / l_val) : 0.0f;
                uint16_t* orow = O + (int64_t)r * o_rs + (int64_t)head * o_hs;
                for (int u = 0; u < 8; ++u) {
                    const int d = tid + u * kWg;
                    if (d < hd) orow[d] = f2bf(acc[u] * inv_l);
                }
            });
        });
        return RAD_OK;
    } catch (...) {
        return RAD_E_DEVICE;
    }
}

int launch_attn_paged_common(const RadArgs* a, RadStream stream, int form) {
    auto* q = stream_queue(stream);
    if (!q || !a || !a->t || a->n_t < 8) return RAD_E_INVAL;
    const RadTensor *Q = opt(a, 0), *KV = opt(a, 1), *BT = opt(a, 2),
                    *SU = opt(a, 3), *KDES = opt(a, 4), *VDES = opt(a, 5),
                    *CUS = opt(a, 6), *O = opt(a, 7);
    if (!Q || !KV || !BT || !SU || !O) return RAD_E_INVAL;
    if (Q->dtype != RAD_BF16 || O->dtype != RAD_BF16 || BT->dtype != RAD_I32 || SU->dtype != RAD_I32)
        return RAD_E_DTYPE;

    const int64_t hd = geti_or(a, "head_dim", Q->rank >= 3 ? Q->shape[Q->rank - 1] : 0);
    const int64_t gqa = geti_or(a, "gqa", 1);
    const int64_t bs = geti_or(a, "block_size", KV->rank == 4 ? KV->shape[2] : 0);
    const int causal = (int)geti_or(a, "causal", 1);
    const int window = (int)geti_or(a, "window", 0);
    if (hd <= 0 || hd > 512 || gqa <= 0 || bs <= 0 || window < 0) return RAD_E_SHAPE;
    if (KV->rank != 4 || KV->stride[3] != 1 || KV->shape[2] != bs) return RAD_E_STRIDE;

    const int64_t kvh = KV->shape[1];
    const int64_t qh = gqa * kvh;
    if (kvh <= 0) return RAD_E_SHAPE;
    if (form == XKV_I8 && KV->shape[3] != 2 * hd + 4) return RAD_E_SHAPE;
    if (form != XKV_I8 && KV->shape[3] < 2 * hd) return RAD_E_SHAPE;

    int64_t qrows = 0, qh_t = 0, q_hs = 0, q_rs = 0;
    int64_t orows = 0, oh_t = 0, o_hs = 0, o_rs = 0;
    if (!plane3(Q, hd, &qrows, &qh_t, &q_hs, &q_rs) || !plane3(O, hd, &orows, &oh_t, &o_hs, &o_rs))
        return RAD_E_SHAPE;
    if (qh_t != qh || oh_t != qh || qrows <= 0 || orows != qrows) return RAD_E_SHAPE;

    const int64_t n_seq = numel(SU);
    if (n_seq <= 0 || (!CUS && (qrows % n_seq) != 0) || (CUS && numel(CUS) != n_seq + 1))
        return RAD_E_SHAPE;
    const int64_t q_len = CUS ? 0 : (qrows / n_seq);
    const int64_t max_blocks = BT->rank >= 2 ? BT->shape[BT->rank - 1] : (numel(BT) / n_seq);
    const int64_t bt_rs = BT->rank >= 2 ? BT->stride[BT->rank - 2] : max_blocks;
    const int64_t bt_cs = BT->rank >= 2 ? BT->stride[BT->rank - 1] : 1;
    const int64_t jcap = max_blocks * bs;
    const float scale = (float)getf_or(a, "scale", 1.0 / std::sqrt((double)hd));

    if (form == XKV_BF16)
        return launch_attn_paged<XKV_BF16>(*q, (const uint16_t*)Q->data, KV->data,
                                           (const int32_t*)BT->data, (const int32_t*)SU->data,
                                           nullptr, nullptr, CUS ? (const int32_t*)CUS->data : nullptr,
                                           (uint16_t*)O->data, (int)qrows, (int)qh, (int)kvh, (int)gqa,
                                           (int)hd, (int)bs, causal, window, scale, (int)n_seq,
                                           (int)q_len, jcap, q_rs, q_hs, o_rs, o_hs, bt_rs, bt_cs,
                                           KV->stride[0], KV->stride[1], KV->stride[2]);
    if (form == XKV_I8)
        return launch_attn_paged<XKV_I8>(*q, (const uint16_t*)Q->data, KV->data,
                                         (const int32_t*)BT->data, (const int32_t*)SU->data,
                                         nullptr, nullptr, CUS ? (const int32_t*)CUS->data : nullptr,
                                         (uint16_t*)O->data, (int)qrows, (int)qh, (int)kvh, (int)gqa,
                                         (int)hd, (int)bs, causal, window, scale, (int)n_seq,
                                         (int)q_len, jcap, q_rs, q_hs, o_rs, o_hs, bt_rs, bt_cs,
                                         KV->stride[0], KV->stride[1], KV->stride[2]);
    return launch_attn_paged<XKV_FP8>(*q, (const uint16_t*)Q->data, KV->data,
                                      (const int32_t*)BT->data, (const int32_t*)SU->data,
                                      KDES ? (const float*)KDES->data : nullptr,
                                      VDES ? (const float*)VDES->data : nullptr,
                                      CUS ? (const int32_t*)CUS->data : nullptr,
                                      (uint16_t*)O->data, (int)qrows, (int)qh, (int)kvh, (int)gqa,
                                      (int)hd, (int)bs, causal, window, scale, (int)n_seq,
                                      (int)q_len, jcap, q_rs, q_hs, o_rs, o_hs, bt_rs, bt_cs,
                                      KV->stride[0], KV->stride[1], KV->stride[2]);
}

}  // namespace

extern "C" int xpu_rad_attn_paged_bf16(const RadArgs* a, RadStream s) {
    return launch_attn_paged_common(a, s, XKV_BF16);
}
extern "C" int xpu_rad_attn_paged_i8(const RadArgs* a, RadStream s) {
    return launch_attn_paged_common(a, s, XKV_I8);
}
extern "C" int xpu_rad_attn_paged_fp8(const RadArgs* a, RadStream s) {
    return launch_attn_paged_common(a, s, XKV_FP8);
}

extern "C" int xpu_rad_attn_dense_bf16(const RadArgs* a, RadStream stream) {
    auto* q = stream_queue(stream);
    if (!q || !a || !a->t || a->n_t < 5) return RAD_E_INVAL;
    const RadTensor *Q = opt(a, 0), *K = opt(a, 1), *V = opt(a, 2),
                    *CU = opt(a, 3), *O = opt(a, 4);
    if (!Q || !K || !V || !O) return RAD_E_INVAL;
    if (Q->dtype != RAD_BF16 || K->dtype != RAD_BF16 || V->dtype != RAD_BF16 || O->dtype != RAD_BF16)
        return RAD_E_DTYPE;

    const int64_t hd = geti_or(a, "head_dim", Q->rank >= 3 ? Q->shape[Q->rank - 1] : 0);
    const int64_t gqa = geti_or(a, "gqa", 1);
    const int causal = (int)geti_or(a, "causal", 0);
    const int window = (int)geti_or(a, "window", 0);
    const int cu_div = (int)geti_or(a, "cu_div", 1);
    if (hd <= 0 || hd > 512 || gqa <= 0 || cu_div <= 0) return RAD_E_SHAPE;

    int64_t qrows = 0, qh = 0, q_hs = 0, q_rs = 0;
    int64_t krows = 0, kh = 0, k_hs = 0, k_rs = 0;
    int64_t vrows = 0, vh = 0, v_hs = 0, v_rs = 0;
    int64_t orows = 0, oh = 0, o_hs = 0, o_rs = 0;
    if (!plane3(Q, hd, &qrows, &qh, &q_hs, &q_rs) || !plane3(K, hd, &krows, &kh, &k_hs, &k_rs) ||
        !plane3(V, hd, &vrows, &vh, &v_hs, &v_rs) || !plane3(O, hd, &orows, &oh, &o_hs, &o_rs))
        return RAD_E_SHAPE;
    if (qh != kh * gqa || vh != kh || oh != qh || krows != qrows || vrows != qrows || orows != qrows)
        return RAD_E_SHAPE;

    const int n_seq = CU ? (int)(numel(CU) - 1) : 1;
    if (n_seq <= 0) return RAD_E_SHAPE;
    const float scale = (float)getf_or(a, "scale", 1.0 / std::sqrt((double)hd));

    const auto* qp = reinterpret_cast<const uint16_t*>(Q->data);
    const auto* kp = reinterpret_cast<const uint16_t*>(K->data);
    const auto* vp = reinterpret_cast<const uint16_t*>(V->data);
    const auto* cup = CU ? reinterpret_cast<const int32_t*>(CU->data) : nullptr;
    auto* op = reinterpret_cast<uint16_t*>(O->data);

    constexpr int kWg = 64;
    const size_t nwg = (size_t)qrows * (size_t)qh;
    try {
        q->submit([&](sycl::handler& h) {
            sycl::local_accessor<float, 1> sQ(sycl::range<1>(512), h);
            sycl::local_accessor<float, 1> sAcc(sycl::range<1>(512), h);
            sycl::local_accessor<float, 1> sRed(sycl::range<1>(kWg), h);
            h.parallel_for(sycl::nd_range<1>(nwg * kWg, kWg), [=](sycl::nd_item<1> it) {
                const int bidx = (int)it.get_group_linear_id();
                const int tid = (int)it.get_local_linear_id();
                const int r = bidx / (int)qh;
                const int head = bidx - r * (int)qh;
                const int kvh_i = head / (int)gqa;

                int s0 = 0, s1 = (int)qrows;
                if (cup) {
                    int lo = 0, hi = n_seq;
                    while (lo + 1 < hi) {
                        const int mid = (lo + hi) >> 1;
                        if (cup[mid] / cu_div <= r) lo = mid;
                        else hi = mid;
                    }
                    s0 = cup[lo] / cu_div;
                    s1 = cup[lo + 1] / cu_div;
                }
                const int j_hi = causal ? (r + 1 < s1 ? r + 1 : s1) : s1;
                int j_lo = s0;
                if (window > 0 && j_hi - window > j_lo) j_lo = j_hi - window;

                const uint16_t* qrow = qp + (int64_t)r * q_rs + (int64_t)head * q_hs;
                for (int d = tid; d < (int)hd; d += kWg) {
                    sQ[d] = bf2f(qrow[d]) * scale;
                    sAcc[d] = 0.0f;
                }
                sycl::group_barrier(it.get_group());

                float m_val = -1e30f, l_val = 0.0f;
                for (int j = j_lo; j < j_hi; ++j) {
                    const uint16_t* krow = kp + (int64_t)j * k_rs + (int64_t)kvh_i * k_hs;
                    float dot = 0.0f;
                    for (int d = tid; d < (int)hd; d += kWg) dot += sQ[d] * bf2f(krow[d]);
                    sRed[tid] = dot;
                    sycl::group_barrier(it.get_group());
                    for (int s = kWg >> 1; s > 0; s >>= 1) {
                        if (tid < s) sRed[tid] += sRed[tid + s];
                        sycl::group_barrier(it.get_group());
                    }
                    const float score = sRed[0];
                    const float m_new = score > m_val ? score : m_val;
                    const float alpha = sycl::exp(m_val - m_new);
                    const float w = sycl::exp(score - m_new);
                    l_val = l_val * alpha + w;
                    m_val = m_new;
                    const uint16_t* vrow = vp + (int64_t)j * v_rs + (int64_t)kvh_i * v_hs;
                    for (int d = tid; d < (int)hd; d += kWg)
                        sAcc[d] = sAcc[d] * alpha + w * bf2f(vrow[d]);
                    sycl::group_barrier(it.get_group());
                }
                const float inv_l = l_val > 0.0f ? (1.0f / l_val) : 0.0f;
                uint16_t* orow = op + (int64_t)r * o_rs + (int64_t)head * o_hs;
                for (int d = tid; d < (int)hd; d += kWg) orow[d] = f2bf(sAcc[d] * inv_l);
            });
        });
        return RAD_OK;
    } catch (...) {
        return RAD_E_DEVICE;
    }
}
