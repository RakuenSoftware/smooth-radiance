// SPDX-License-Identifier: Apache-2.0
/* libxpu/xpu_attn.cpp -- High-throughput Paged Attention (BF16/I8/FP8 KV, Split-KV decode +
 * 128-bit vectorized merge_attn_states, any head_dim <= 512, GQA, sliding window, varlen
 * cu_seqlens) and Dense Attention (BF16, causal/non-causal) on Intel XPU SYCL.
 *
 * Split-KV online-softmax reduction and 128-bit uint4 merge_attn_states adapted from
 * vllm-project/vllm-xpu-kernels (Apache-2.0: csrc/attention/merge_attn_states.cpp).
 * Modified for smooth-radiance: pure C++20/SYCL, zero PyTorch dependency. */
#include "xpu_common.h"
#include "xpu_plugin.h"
#include "xpu_vllm_infra.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <mutex>

extern "C" {
int xpu_launch_attn_paged_xmx(
    sycl::queue& q, int form, const uint16_t* Q, const void* KV,
    const int32_t* block_table, const int32_t* seq_used,
    const float* k_descale, const float* v_descale, uint16_t* O,
    int qrows, int qh, int kvh, int gqa, int hd, int bs, int causal, int window,
    float scale, int n_seq, int q_len, int64_t jcap,
    int64_t q_rs, int64_t q_hs, int64_t o_rs, int64_t o_hs,
    int64_t bt_rs, int64_t bt_cs, int64_t kv_bs, int64_t kv_hs, int64_t kv_ts);
int xpu_launch_attn_dense_xmx_bf16(
    sycl::queue& q, const uint16_t* Q, const uint16_t* K, const uint16_t* V, uint16_t* O,
    int B, int q_len, int kv_len, int qh, int gqa, int hd, int causal, float scale,
    int64_t q_bs, int64_t q_rs, int64_t q_hs,
    int64_t k_bs, int64_t k_rs, int64_t k_hs,
    int64_t v_bs, int64_t v_rs, int64_t v_hs,
    int64_t o_bs, int64_t o_rs, int64_t o_hs);
}

namespace {

using namespace xpu;

enum XpuKvForm : int {
    XKV_BF16 = 0,
    XKV_I8   = 1,
    XKV_FP8  = 2,
};

/* Reusable per-context Split-KV scratch pool (partial outputs + LSEs) so Split-KV decode
 * allocates zero memory on the hot path. Freed cleanly on process exit or resize. */
struct SplitKvScratch {
    std::mutex   mu;
    sycl::context* ctx_tag = nullptr;
    float*       partial_o   = nullptr; /* [qrows, qh, max_splits, hd] */
    float*       partial_lse = nullptr; /* [qrows, qh, max_splits] */
    size_t       o_cap_elems = 0;
    size_t       lse_cap_elems = 0;

    bool ensure(sycl::queue& q, size_t need_o, size_t need_lse, float** out_o, float** out_lse) {
        std::lock_guard<std::mutex> lk(mu);
        try {
            if (need_o > o_cap_elems) {
                if (partial_o) sycl::free(partial_o, q);
                partial_o = sycl::malloc_device<float>(need_o, q);
                if (!partial_o) { o_cap_elems = 0; return false; }
                o_cap_elems = need_o;
            }
            if (need_lse > lse_cap_elems) {
                if (partial_lse) sycl::free(partial_lse, q);
                partial_lse = sycl::malloc_device<float>(need_lse, q);
                if (!partial_lse) { lse_cap_elems = 0; return false; }
                lse_cap_elems = need_lse;
            }
            *out_o = partial_o;
            *out_lse = partial_lse;
            return true;
        } catch (...) {
            return false;
        }
    }
};

SplitKvScratch& split_kv_scratch() {
    static SplitKvScratch* s = new SplitKvScratch();
    return *s;
}

/* ================================================================== Split-KV Paged Decode
 * Phase 1: Parallel KV partitions across (qrows * qh * num_splits) work-groups so long-context
 * decode saturates all Xe cores (instead of launching only qh work-groups).
 * Phase 2: Vectorized 128-bit merge_attn_states (adapted from vllm-xpu-kernels
 * csrc/attention/merge_attn_states.cpp) combining partial outputs via exact log-sum-exp. */
template <int FORM>
int launch_attn_paged_splitkv(sycl::queue& q, const uint16_t* Q, const void* KV,
                              const int32_t* block_table, const int32_t* seq_used,
                              const float* k_descale, const float* v_descale,
                              const int32_t* cu_seqlens, const void* sinks, uint32_t sink_dt,
                              uint16_t* O,
                              int qrows, int qh, int kvh, int gqa, int hd, int bs,
                              int causal, int window, float scale, int n_seq, int q_len,
                              int64_t jcap, int64_t q_rs, int64_t q_hs, int64_t o_rs, int64_t o_hs,
                              int64_t bt_rs, int64_t bt_cs,
                              int64_t kv_bs, int64_t kv_hs, int64_t kv_ts, int num_splits) {
    const size_t total_heads = (size_t)qrows * (size_t)qh;
    const size_t need_lse = total_heads * (size_t)num_splits;
    const size_t need_o   = need_lse * (size_t)hd;
    float* part_o = nullptr;
    float* part_lse = nullptr;
    if (!split_kv_scratch().ensure(q, need_o, need_lse, &part_o, &part_lse)) {
        return RAD_E_NOMEM;
    }

    constexpr int kWg = 64;
    const size_t nwg = total_heads * (size_t)num_splits;
    try {
        /* Phase 1: Per-partition online softmax. */
        sycl_submit_1d(q, nwg * kWg, kWg, [=](sycl::nd_item<1> it) {
            const int bidx = (int)it.get_group_linear_id();
            const int tid = (int)it.get_local_linear_id();
            const int split = bidx % num_splits;
            const int rh = bidx / num_splits;
            const int r = rh / qh;
            const int head = rh - r * qh;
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

            const int span = j_hi - j_lo;
            const int chunk = (span + num_splits - 1) / num_splits;
            const int p_lo = j_lo + split * chunk;
            const int p_hi = (p_lo + chunk < j_hi) ? (p_lo + chunk) : j_hi;

            const int64_t lse_idx = (int64_t)rh * num_splits + split;
            float* po = part_o + lse_idx * hd;
            if (p_lo >= p_hi) {
                if (tid == 0) part_lse[lse_idx] = -1e38f;
                for (int u = 0; u < 8; ++u) {
                    const int d = tid + u * kWg;
                    if (d < hd) po[d] = 0.0f;
                }
                return;
            }

            const uint16_t* qrow = Q + (int64_t)r * q_rs + (int64_t)head * q_hs;
            float acc[8] = { 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f };
            float qreg[8] = { 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f };
#pragma unroll
            for (int u = 0; u < 8; ++u) {
                const int d = tid + u * kWg;
                if (d < hd) qreg[u] = bf2f(qrow[d]) * scale;
            }
            const auto grp = it.get_group();
            float m_val = -1e30f;
            float l_val = 0.0f;
            const float kd = (FORM == XKV_FP8 && k_descale) ? k_descale[(int64_t)seq * kvh + kvh_i] : 1.0f;
            const float vd = (FORM == XKV_FP8 && v_descale) ? v_descale[(int64_t)seq * kvh + kvh_i] : 1.0f;

            for (int j = p_lo; j < p_hi; ++j) {
                const int lb = j / bs;
                const int to = j - lb * bs;
                const int pb = block_table[(int64_t)seq * bt_rs + (int64_t)lb * bt_cs];
                if (pb < 0) continue;
                const int64_t kv_off = (int64_t)pb * kv_bs + (int64_t)kvh_i * kv_hs + (int64_t)to * kv_ts;

                float dot = 0.0f;
                float ksc = 1.0f, vsc = 1.0f;
                if constexpr (FORM == XKV_BF16) {
                    const auto* kp = reinterpret_cast<const uint16_t*>(KV) + kv_off;
#pragma unroll
                    for (int u = 0; u < 8; ++u) {
                        const int d = tid + u * kWg;
                        if (d < hd) dot += qreg[u] * bf2f(kp[d]);
                    }
                } else if constexpr (FORM == XKV_I8) {
                    const auto* kp = reinterpret_cast<const int8_t*>(KV) + kv_off;
                    const auto* sp = reinterpret_cast<const uint16_t*>(kp + 2 * hd);
                    ksc = h2f(sp[0]);
                    vsc = h2f(sp[1]);
#pragma unroll
                    for (int u = 0; u < 8; ++u) {
                        const int d = tid + u * kWg;
                        if (d < hd) dot += qreg[u] * (float)kp[d];
                    }
                    dot *= ksc;
                } else {
                    const auto* kp = reinterpret_cast<const uint8_t*>(KV) + kv_off;
#pragma unroll
                    for (int u = 0; u < 8; ++u) {
                        const int d = tid + u * kWg;
                        if (d < hd) dot += qreg[u] * e4m3_to_f(kp[d]);
                    }
                    dot *= kd;
                }

                const float score = sycl::reduce_over_group(grp, dot, sycl::plus<float>());
                const float m_new = score > m_val ? score : m_val;
                const float alpha = sycl::exp(m_val - m_new);
                const float w = sycl::exp(score - m_new);
                l_val = l_val * alpha + w;
                m_val = m_new;

                if constexpr (FORM == XKV_BF16) {
                    const auto* vp = reinterpret_cast<const uint16_t*>(KV) + kv_off + hd;
#pragma unroll
                    for (int u = 0; u < 8; ++u) {
                        const int d = tid + u * kWg;
                        if (d < hd) acc[u] = acc[u] * alpha + w * bf2f(vp[d]);
                    }
                } else if constexpr (FORM == XKV_I8) {
                    const auto* vp = reinterpret_cast<const int8_t*>(KV) + kv_off + hd;
                    const float wv = w * vsc;
#pragma unroll
                    for (int u = 0; u < 8; ++u) {
                        const int d = tid + u * kWg;
                        if (d < hd) acc[u] = acc[u] * alpha + wv * (float)vp[d];
                    }
                } else {
                    const auto* vp = reinterpret_cast<const uint8_t*>(KV) + kv_off + hd;
                    const float wv = w * vd;
#pragma unroll
                    for (int u = 0; u < 8; ++u) {
                        const int d = tid + u * kWg;
                        if (d < hd) acc[u] = acc[u] * alpha + wv * e4m3_to_f(vp[d]);
                    }
                }
            }

            const float inv_l = l_val > 0.0f ? (1.0f / l_val) : 0.0f;
            if (tid == 0) part_lse[lse_idx] = l_val > 0.0f ? (m_val + sycl::log(l_val)) : -1e38f;
#pragma unroll
            for (int u = 0; u < 8; ++u) {
                const int d = tid + u * kWg;
                if (d < hd) po[d] = acc[u] * inv_l;
            }
        });

        /* Phase 2: Vectorized merge_attn_states reduction across all num_splits partitions
         * (adapted from vllm-xpu-kernels csrc/attention/merge_attn_states.cpp). */
        const bool vec4_ok = (hd % 4 == 0) && ((o_rs % 4) == 0) && ((o_hs % 4) == 0);
        if (vec4_ok) {
            const int hd4 = hd / 4;
            const int64_t total_packs = (int64_t)total_heads * hd4;
            constexpr size_t kMergeWg = 128;
            const size_t global = (size_t)((total_packs + (int64_t)kMergeWg - 1) / (int64_t)kMergeWg) * kMergeWg;
            sycl_submit_1d(q, global, kMergeWg, [=](sycl::nd_item<1> it) {
                const int64_t gid = (int64_t)it.get_global_linear_id();
                if (gid >= total_packs) return;
                const int rh = (int)(gid / hd4);
                const int pack = (int)(gid - (int64_t)rh * hd4);
                const int r = rh / qh;
                const int head = rh - r * qh;
                const float* lses = part_lse + (int64_t)rh * num_splits;

                float max_lse = sinks ? ld_any(sinks, head, sink_dt) : -1e38f;
                for (int s = 0; s < num_splits; ++s) {
                    if (lses[s] > max_lse) max_lse = lses[s];
                }
                float sum_e = sinks ? sycl::exp(ld_any(sinks, head, sink_dt) - max_lse) : 0.0f;
                float acc4[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
                if (max_lse > -1e37f) {
                    for (int s = 0; s < num_splits; ++s) {
                        const float lse = lses[s];
                        if (lse <= -1e37f) continue;
                        const float w = sycl::exp(lse - max_lse);
                        sum_e += w;
                        const vec_n_t<float, 4> po4 =
                            *reinterpret_cast<const vec_n_t<float, 4>*>(
                                part_o + ((int64_t)rh * num_splits + s) * hd + pack * 4);
#pragma unroll
                        for (int j = 0; j < 4; ++j) acc4[j] += po4.val[j] * w;
                    }
                }
                const float inv_e = sum_e > 0.0f ? (1.0f / sum_e) : 0.0f;
                uint16_t* dst = O + (int64_t)r * o_rs + (int64_t)head * o_hs + pack * 4;
                vec_n_t<uint16_t, 4> out4;
#pragma unroll
                for (int j = 0; j < 4; ++j) out4.val[j] = f2bf(acc4[j] * inv_e);
                *reinterpret_cast<vec_n_t<uint16_t, 4>*>(dst) = out4;
            });
        } else {
            const int64_t total_elems = (int64_t)total_heads * hd;
            constexpr size_t kMergeWg = 128;
            const size_t global = (size_t)((total_elems + (int64_t)kMergeWg - 1) / (int64_t)kMergeWg) * kMergeWg;
            sycl_submit_1d(q, global, kMergeWg, [=](sycl::nd_item<1> it) {
                const int64_t gid = (int64_t)it.get_global_linear_id();
                if (gid >= total_elems) return;
                const int rh = (int)(gid / hd);
                const int d = (int)(gid - (int64_t)rh * hd);
                const int r = rh / qh;
                const int head = rh - r * qh;
                const float* lses = part_lse + (int64_t)rh * num_splits;
                float max_lse = sinks ? ld_any(sinks, head, sink_dt) : -1e38f;
                for (int s = 0; s < num_splits; ++s) {
                    if (lses[s] > max_lse) max_lse = lses[s];
                }
                float sum_e = sinks ? sycl::exp(ld_any(sinks, head, sink_dt) - max_lse) : 0.0f;
                float acc = 0.0f;
                if (max_lse > -1e37f) {
                    for (int s = 0; s < num_splits; ++s) {
                        const float lse = lses[s];
                        if (lse <= -1e37f) continue;
                        const float w = sycl::exp(lse - max_lse);
                        sum_e += w;
                        acc += part_o[((int64_t)rh * num_splits + s) * hd + d] * w;
                    }
                }
                const float inv_e = sum_e > 0.0f ? (1.0f / sum_e) : 0.0f;
                O[(int64_t)r * o_rs + (int64_t)head * o_hs + d] = f2bf(acc * inv_e);
            });
        }
        return RAD_OK;
    } catch (...) {
        return RAD_E_DEVICE;
    }
}

template <int FORM>
int launch_attn_paged(sycl::queue& q, const uint16_t* Q, const void* KV,
                      const int32_t* block_table, const int32_t* seq_used,
                      const float* k_descale, const float* v_descale,
                      const int32_t* cu_seqlens, const void* sinks, uint32_t sink_dt,
                      uint16_t* O,
                      int qrows, int qh, int kvh, int gqa, int hd, int bs,
                      int causal, int window, float scale, int n_seq, int q_len, int64_t jcap,
                      int64_t q_rs, int64_t q_hs, int64_t o_rs, int64_t o_hs,
                      int64_t bt_rs, int64_t bt_cs, int64_t kv_bs, int64_t kv_hs, int64_t kv_ts) {
    /* Engage XMX FlashAttention-2 prefill on Arc / PVC / Xe2 / Xe3 hardware (BF16/I8/FP8, hd <= 512). */
    const auto& caps = dev_caps(q);
    if (!sinks && caps.has_xmx && !cu_seqlens && q_len >= 16 && (hd % 16 == 0) && hd <= 512) {
        const int rc = xpu_launch_attn_paged_xmx(
            q, FORM, Q, KV, block_table, seq_used, k_descale, v_descale, O,
            qrows, qh, kvh, gqa, hd, bs, causal, window, scale, n_seq, q_len, jcap,
            q_rs, q_hs, o_rs, o_hs, bt_rs, bt_cs, kv_bs, kv_hs, kv_ts);
        if (rc == RAD_OK) return RAD_OK;
    }

    /* Engage Split-KV decode when batch*heads cannot saturate all Xe cores and context is deep. */
    const int64_t base_wgs = (int64_t)qrows * qh;
    if (qrows <= 8 && jcap >= 512 && base_wgs < (int64_t)caps.eu_count * 2) {
        int splits = std::min<int>(16, std::max<int>(2, (int)((int64_t)caps.eu_count * 2 / std::max<int64_t>(1, base_wgs))));
        const int max_by_ctx = (int)(jcap / 128);
        if (splits > max_by_ctx) splits = max_by_ctx;
        if (splits >= 2) {
            const int rc = launch_attn_paged_splitkv<FORM>(
                q, Q, KV, block_table, seq_used, k_descale, v_descale, cu_seqlens, sinks, sink_dt, O,
                qrows, qh, kvh, gqa, hd, bs, causal, window, scale, n_seq, q_len, jcap,
                q_rs, q_hs, o_rs, o_hs, bt_rs, bt_cs, kv_bs, kv_hs, kv_ts, splits);
            if (rc == RAD_OK) return RAD_OK;
        }
    }

    constexpr int kWg = 64;
    const size_t nwg = (size_t)qrows * (size_t)qh;
    try {
        sycl_submit_1d(q, nwg * kWg, kWg, [=](sycl::nd_item<1> it) {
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
#pragma unroll
            for (int u = 0; u < 8; ++u) {
                const int d = tid + u * kWg;
                if (d < hd) qreg[u] = bf2f(qrow[d]) * scale;
            }
            const auto grp = it.get_group();

            float m_val = sinks ? ld_any(sinks, head, sink_dt) : -1e30f;
            float l_val = sinks ? 1.0f : 0.0f;
            const float kd = (FORM == XKV_FP8 && k_descale) ? k_descale[(int64_t)seq * kvh + kvh_i] : 1.0f;
            const float vd = (FORM == XKV_FP8 && v_descale) ? v_descale[(int64_t)seq * kvh + kvh_i] : 1.0f;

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
#pragma unroll
                    for (int u = 0; u < 8; ++u) {
                        const int d = tid + u * kWg;
                        if (d < hd) dot += qreg[u] * bf2f(kp[d]);
                    }
                } else if constexpr (FORM == XKV_I8) {
                    const auto* kp = reinterpret_cast<const int8_t*>(KV) + kv_off;
                    const auto* sp = reinterpret_cast<const uint16_t*>(kp + 2 * hd);
                    ksc = h2f(sp[0]);
                    vsc = h2f(sp[1]);
#pragma unroll
                    for (int u = 0; u < 8; ++u) {
                        const int d = tid + u * kWg;
                        if (d < hd) dot += qreg[u] * (float)kp[d];
                    }
                    dot *= ksc;
                } else {
                    const auto* kp = reinterpret_cast<const uint8_t*>(KV) + kv_off;
#pragma unroll
                    for (int u = 0; u < 8; ++u) {
                        const int d = tid + u * kWg;
                        if (d < hd) dot += qreg[u] * e4m3_to_f(kp[d]);
                    }
                    dot *= kd;
                }

                const float score = sycl::reduce_over_group(grp, dot, sycl::plus<float>());
                const float m_new = score > m_val ? score : m_val;
                const float alpha = sycl::exp(m_val - m_new);
                const float w = sycl::exp(score - m_new);
                l_val = l_val * alpha + w;
                m_val = m_new;

                if constexpr (FORM == XKV_BF16) {
                    const auto* vp = reinterpret_cast<const uint16_t*>(KV) + kv_off + hd;
#pragma unroll
                    for (int u = 0; u < 8; ++u) {
                        const int d = tid + u * kWg;
                        if (d < hd) acc[u] = acc[u] * alpha + w * bf2f(vp[d]);
                    }
                } else if constexpr (FORM == XKV_I8) {
                    const auto* vp = reinterpret_cast<const int8_t*>(KV) + kv_off + hd;
                    const float wv = w * vsc;
#pragma unroll
                    for (int u = 0; u < 8; ++u) {
                        const int d = tid + u * kWg;
                        if (d < hd) acc[u] = acc[u] * alpha + wv * (float)vp[d];
                    }
                } else {
                    const auto* vp = reinterpret_cast<const uint8_t*>(KV) + kv_off + hd;
                    const float wv = w * vd;
#pragma unroll
                    for (int u = 0; u < 8; ++u) {
                        const int d = tid + u * kWg;
                        if (d < hd) acc[u] = acc[u] * alpha + wv * e4m3_to_f(vp[d]);
                    }
                }
            }

            const float inv_l = l_val > 0.0f ? (1.0f / l_val) : 0.0f;
            uint16_t* orow = O + (int64_t)r * o_rs + (int64_t)head * o_hs;
#pragma unroll
            for (int u = 0; u < 8; ++u) {
                const int d = tid + u * kWg;
                if (d < hd) orow[d] = f2bf(acc[u] * inv_l);
            }
        });
        return RAD_OK;
    } catch (...) {
        return RAD_E_DEVICE;
    }
}

int launch_attn_paged_common(const RadArgs* a, RadStream stream, int form, bool has_sinks) {
    auto* q = stream_queue(stream);
    if (!q || !a || !a->t || a->n_t < (has_sinks ? 9 : 8)) return RAD_E_INVAL;
    const RadTensor *Q = opt(a, 0), *KV = opt(a, 1), *BT = opt(a, 2),
                    *SU = opt(a, 3), *KDES = opt(a, 4), *VDES = opt(a, 5),
                    *CUS = opt(a, 6);
    const RadTensor *SINKS = has_sinks ? opt(a, 7) : nullptr;
    const RadTensor *O     = has_sinks ? opt(a, 8) : opt(a, 7);
    if (!Q || !KV || !BT || !SU || !O || (has_sinks && !SINKS)) return RAD_E_INVAL;
    if (Q->dtype != RAD_BF16 || O->dtype != RAD_BF16 || BT->dtype != RAD_I32 || SU->dtype != RAD_I32)
        return RAD_E_DTYPE;
    if (SINKS && SINKS->dtype != RAD_F32 && SINKS->dtype != RAD_BF16 && SINKS->dtype != RAD_F16)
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
    if (SINKS && numel(SINKS) < qh) return RAD_E_SHAPE;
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
    const void* sp = SINKS ? SINKS->data : nullptr;
    const uint32_t sdt = SINKS ? SINKS->dtype : RAD_F32;

    if (form == XKV_BF16)
        return launch_attn_paged<XKV_BF16>(*q, (const uint16_t*)Q->data, KV->data,
                                           (const int32_t*)BT->data, (const int32_t*)SU->data,
                                           nullptr, nullptr, CUS ? (const int32_t*)CUS->data : nullptr,
                                           sp, sdt,
                                           (uint16_t*)O->data, (int)qrows, (int)qh, (int)kvh, (int)gqa,
                                           (int)hd, (int)bs, causal, window, scale, (int)n_seq,
                                           (int)q_len, jcap, q_rs, q_hs, o_rs, o_hs, bt_rs, bt_cs,
                                           KV->stride[0], KV->stride[1], KV->stride[2]);
    if (form == XKV_I8)
        return launch_attn_paged<XKV_I8>(*q, (const uint16_t*)Q->data, KV->data,
                                         (const int32_t*)BT->data, (const int32_t*)SU->data,
                                         nullptr, nullptr, CUS ? (const int32_t*)CUS->data : nullptr,
                                         sp, sdt,
                                         (uint16_t*)O->data, (int)qrows, (int)qh, (int)kvh, (int)gqa,
                                         (int)hd, (int)bs, causal, window, scale, (int)n_seq,
                                         (int)q_len, jcap, q_rs, q_hs, o_rs, o_hs, bt_rs, bt_cs,
                                         KV->stride[0], KV->stride[1], KV->stride[2]);
    return launch_attn_paged<XKV_FP8>(*q, (const uint16_t*)Q->data, KV->data,
                                      (const int32_t*)BT->data, (const int32_t*)SU->data,
                                      KDES ? (const float*)KDES->data : nullptr,
                                      VDES ? (const float*)VDES->data : nullptr,
                                      CUS ? (const int32_t*)CUS->data : nullptr,
                                      sp, sdt,
                                      (uint16_t*)O->data, (int)qrows, (int)qh, (int)kvh, (int)gqa,
                                      (int)hd, (int)bs, causal, window, scale, (int)n_seq,
                                      (int)q_len, jcap, q_rs, q_hs, o_rs, o_hs, bt_rs, bt_cs,
                                      KV->stride[0], KV->stride[1], KV->stride[2]);
}

}  // namespace

extern "C" int xpu_rad_attn_paged_bf16(const RadArgs* a, RadStream s) {
    return launch_attn_paged_common(a, s, XKV_BF16, false);
}
extern "C" int xpu_rad_attn_paged_i8(const RadArgs* a, RadStream s) {
    return launch_attn_paged_common(a, s, XKV_I8, false);
}
extern "C" int xpu_rad_attn_paged_fp8(const RadArgs* a, RadStream s) {
    return launch_attn_paged_common(a, s, XKV_FP8, false);
}
extern "C" int xpu_rad_attn_paged_sink_bf16(const RadArgs* a, RadStream s) {
    return launch_attn_paged_common(a, s, XKV_BF16, true);
}
extern "C" int xpu_rad_attn_paged_sink_i8(const RadArgs* a, RadStream s) {
    return launch_attn_paged_common(a, s, XKV_I8, true);
}
extern "C" int xpu_rad_attn_paged_sink_fp8(const RadArgs* a, RadStream s) {
    return launch_attn_paged_common(a, s, XKV_FP8, true);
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

    /* Engage XMX FlashAttention-2 prefill on Arc / PVC / Xe2 / Xe3 hardware. */
    if (!cup && window == 0 && dev_caps(*q).has_xmx && qrows >= 16 && (hd % 16 == 0) && hd <= 256) {
        const int rc = xpu_launch_attn_dense_xmx_bf16(
            *q, qp, kp, vp, op, 1, (int)qrows, (int)qrows, (int)qh, (int)gqa, (int)hd,
            (int)causal, scale, 0, q_rs, q_hs, 0, k_rs, k_hs, 0, v_rs, v_hs, 0, o_rs, o_hs);
        if (rc == RAD_OK) return RAD_OK;
    }

    /* Register-only online softmax with hardware group reduction (0 SLM, 1 barrier per KV token). */
    constexpr int kWg = 64;
    const size_t nwg = (size_t)qrows * (size_t)qh;
    try {
        sycl_submit_1d(*q, nwg * kWg, kWg, [=](sycl::nd_item<1> it) {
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
            float qreg[8] = { 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f };
            float acc[8]  = { 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f };
#pragma unroll
            for (int u = 0; u < 8; ++u) {
                const int d = tid + u * kWg;
                if (d < (int)hd) qreg[u] = bf2f(qrow[d]) * scale;
            }
            const auto grp = it.get_group();

            float m_val = -1e30f, l_val = 0.0f;
            for (int j = j_lo; j < j_hi; ++j) {
                const uint16_t* krow = kp + (int64_t)j * k_rs + (int64_t)kvh_i * k_hs;
                float dot = 0.0f;
#pragma unroll
                for (int u = 0; u < 8; ++u) {
                    const int d = tid + u * kWg;
                    if (d < (int)hd) dot += qreg[u] * bf2f(krow[d]);
                }
                const float score = sycl::reduce_over_group(grp, dot, sycl::plus<float>());
                const float m_new = score > m_val ? score : m_val;
                const float alpha = sycl::exp(m_val - m_new);
                const float w = sycl::exp(score - m_new);
                l_val = l_val * alpha + w;
                m_val = m_new;
                const uint16_t* vrow = vp + (int64_t)j * v_rs + (int64_t)kvh_i * v_hs;
#pragma unroll
                for (int u = 0; u < 8; ++u) {
                    const int d = tid + u * kWg;
                    if (d < (int)hd) acc[u] = acc[u] * alpha + w * bf2f(vrow[d]);
                }
            }
            const float inv_l = l_val > 0.0f ? (1.0f / l_val) : 0.0f;
            uint16_t* orow = op + (int64_t)r * o_rs + (int64_t)head * o_hs;
#pragma unroll
            for (int u = 0; u < 8; ++u) {
                const int d = tid + u * kWg;
                if (d < (int)hd) orow[d] = f2bf(acc[u] * inv_l);
            }
        });
        return RAD_OK;
    } catch (...) {
        return RAD_E_DEVICE;
    }
}
