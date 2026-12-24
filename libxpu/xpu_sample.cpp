// SPDX-License-Identifier: Apache-2.0
/* libxpu/xpu_sample.cpp -- GPU sampling stages on Intel XPU SYCL
 * (sample_argmax, sample_temp, sample_topk, sample_topp, sample_minp, sample_pick). */
#include "rad_sample.h"
#include "xpu_common.h"
#include "xpu_plugin.h"
#include "xpu_vllm_infra.h"

#include <cmath>
#include <cstdint>

namespace {

using namespace xpu;

inline float xpu_sample_uniform01(uint64_t seed, uint64_t pos) {
    const uint64_t h = rad_sample_splitmix64(seed * 0x9E3779B97F4A7C15ull + pos);
    return (float)(h >> 40) * (1.0f / 16777216.0f);
}

inline float xpu_cand_exp(float v, float mx) {
    if (sycl::isnan(v) || !(v > -INFINITY)) return 0.0f;
    if (sycl::isinf(mx)) return (v == mx) ? 1.0f : 0.0f;
    return sycl::exp(v - mx);
}

}  // namespace

extern "C" int xpu_rad_sample_argmax(const RadArgs* a, RadStream stream) {
    auto* q = stream_queue(stream);
    const RadTensor *L = opt(a, 0), *O = opt(a, 2);
    if (!q || !L || !O) return RAD_E_INVAL;
    if (L->dtype != RAD_F32 || O->dtype != RAD_I32) return RAD_E_DTYPE;
    const int64_t V = geti_or(a, "n_vocab", L->shape[L->rank - 1]);
    int64_t M = 0;
    const int64_t l_ld = rows_pitch(L, V, &M);
    if (l_ld < 0 || M <= 0 || numel(O) < M) return RAD_E_STRIDE;

    const auto* lp = reinterpret_cast<const float*>(L->data);
    auto* op = reinterpret_cast<int32_t*>(O->data);
    constexpr int kWg = 256;
    try {
        sycl_submit_1d(*q, (size_t)M * kWg, kWg, [=](sycl::nd_item<1> it) {
            const int m = (int)it.get_group_linear_id();
            const int tid = (int)it.get_local_linear_id();
            const float* row = lp + (int64_t)m * l_ld;
            float best_v = -INFINITY;
            int32_t best_i = (int32_t)V;
            for (int i = tid; i < (int)V; i += kWg) {
                const float v = row[i];
                if (sycl::isnan(v)) continue;
                if (best_i >= (int32_t)V || v > best_v || (v == best_v && i < best_i)) {
                    best_v = v;
                    best_i = i;
                }
            }
            const auto grp = it.get_group();
            /* 2x32-bit group reduction (vllm moe_topk_funcs.h) — zero SLM, zero 64-bit SG hang. */
            const int any_valid = sycl::reduce_over_group(grp, best_i < (int32_t)V ? 1 : 0, sycl::maximum<int>());
            const float win_v = sycl::reduce_over_group(grp, best_i < (int32_t)V ? best_v : -INFINITY, sycl::maximum<float>());
            const int32_t cand_i = (best_i < (int32_t)V && best_v == win_v) ? best_i : (int32_t)V;
            const int32_t win_i = sycl::reduce_over_group(grp, cand_i, sycl::minimum<int32_t>());
            if (tid == 0) op[m] = (any_valid && win_i < (int32_t)V) ? win_i : -1;
        });
        return RAD_OK;
    } catch (...) {
        return RAD_E_DEVICE;
    }
}

extern "C" int xpu_rad_sample_temp(const RadArgs* a, RadStream stream) {
    auto* q = stream_queue(stream);
    const RadTensor *L = opt(a, 0), *P = opt(a, 1);
    if (!q || !L || !P) return RAD_E_INVAL;
    if (L->dtype != RAD_F32) return RAD_E_DTYPE;
    const int64_t V = geti_or(a, "n_vocab", L->shape[L->rank - 1]);
    int64_t M = 0;
    const int64_t l_ld = rows_pitch(L, V, &M);
    if (l_ld < 0 || M <= 0) return RAD_E_STRIDE;

    auto* lp = reinterpret_cast<float*>(L->data);
    const auto* pp = reinterpret_cast<const RadSampleParams*>(P->data);
    try {
        sycl_submit(*q, sycl::range<2>((size_t)M, (size_t)V), [=](sycl::id<2> id) {
            const int m = (int)id[0];
            const int v = (int)id[1];
            const float t = pp[m].temp;
            if (t > 0.0f) lp[(int64_t)m * l_ld + v] /= t;
        });
        return RAD_OK;
    } catch (...) {
        return RAD_E_DEVICE;
    }
}

extern "C" int xpu_rad_sample_topk(const RadArgs* a, RadStream stream) {
    auto* q = stream_queue(stream);
    const RadTensor *L = opt(a, 0), *P = opt(a, 1), *CI = opt(a, 2), *CV = opt(a, 3);
    const RadTensor* PAIRS = (a && a->n_t > 4) ? opt(a, 4) : nullptr;
    if (!q || !L || !P || !CI || !CV) return RAD_E_INVAL;
    if (L->dtype != RAD_F32 || CI->dtype != RAD_I32 || CV->dtype != RAD_F32) return RAD_E_DTYPE;
    const int64_t V = geti_or(a, "n_vocab", L->shape[L->rank - 1]);
    const int64_t vocab_off = geti_or(a, "vocab_off", 0);
    const int64_t nc = CI->shape[CI->rank - 1];
    int64_t M = 0, Mci = 0, Mcv = 0, Mpr = 0;
    const int64_t l_ld = rows_pitch(L, V, &M);
    const int64_t ci_ld = rows_pitch(CI, nc, &Mci);
    const int64_t cv_ld = rows_pitch(CV, nc, &Mcv);
    const int64_t pr_ld = PAIRS ? rows_pitch(PAIRS, 2 * nc, &Mpr) : 0;
    if (l_ld < 0 || ci_ld < 0 || cv_ld < 0 || pr_ld < 0 || M <= 0 || Mci < M || Mcv < M ||
        (PAIRS && Mpr < M) || nc <= 0 || nc > 4096)
        return RAD_E_STRIDE;

    const auto* lp = reinterpret_cast<const float*>(L->data);
    const auto* pp = reinterpret_cast<const RadSampleParams*>(P->data);
    auto* cip = reinterpret_cast<int32_t*>(CI->data);
    auto* cvp = reinterpret_cast<float*>(CV->data);
    auto* prp = PAIRS ? reinterpret_cast<uint32_t*>(PAIRS->data) : nullptr;
    constexpr int kWg = 128;
    try {
        sycl_submit_1d(*q, (size_t)M * kWg, kWg, [=](sycl::nd_item<1> it) {
            const int m = (int)it.get_group_linear_id();
            const int tid = (int)it.get_local_linear_id();
            const auto grp = it.get_group();
            const float* row = lp + (int64_t)m * l_ld;
            int32_t* ci_row = cip + (int64_t)m * ci_ld;
            float* cv_row = cvp + (int64_t)m * cv_ld;
            uint32_t* pr_row = prp ? (prp + (int64_t)m * pr_ld) : nullptr;

            int k_keep = pp[m].top_k;
            if (k_keep <= 0 || k_keep > (int)nc) k_keep = (int)nc;
            if (pp[m].flags & RAD_SP_GREEDY) k_keep = 0;
            const int k_eff = k_keep < (int)V ? k_keep : (int)V;

            float prev_v = INFINITY;
            int32_t prev_i = -1;
            const uint32_t neg_inf_bits = 0xff800000u;
            for (int slot = 0; slot < (int)nc; ++slot) {
                if (slot >= k_eff) {
                    if (tid == 0) {
                        ci_row[slot] = -1;
                        cv_row[slot] = -INFINITY;
                        if (pr_row) {
                            pr_row[2 * slot] = 0xffffffffu;
                            pr_row[2 * slot + 1] = neg_inf_bits;
                        }
                    }
                    continue;
                }
                float best_v = -INFINITY;
                int32_t best_i = (int32_t)V;
                for (int i = tid; i < (int)V; i += kWg) {
                    const float v = row[i];
                    if (sycl::isnan(v)) continue;
                    if (slot > 0) {
                        if (v > prev_v || (v == prev_v && i <= prev_i)) continue;
                    }
                    if (best_i >= (int32_t)V || v > best_v || (v == best_v && i < best_i)) {
                        best_v = v;
                        best_i = i;
                    }
                }
                const int any_valid = sycl::reduce_over_group(grp, best_i < (int32_t)V ? 1 : 0, sycl::maximum<int>());
                const float win_v = sycl::reduce_over_group(grp, best_i < (int32_t)V ? best_v : -INFINITY, sycl::maximum<float>());
                const int32_t cand_i = (best_i < (int32_t)V && best_v == win_v) ? best_i : (int32_t)V;
                const int32_t win_i = sycl::reduce_over_group(grp, cand_i, sycl::minimum<int32_t>());
                prev_v = win_v;
                prev_i = any_valid ? win_i : (int32_t)V;
                if (tid == 0) {
                    if (prev_i < (int32_t)V) {
                        ci_row[slot] = prev_i;
                        cv_row[slot] = prev_v;
                        if (pr_row) {
                            pr_row[2 * slot] = (uint32_t)(prev_i + (int32_t)vocab_off);
                            pr_row[2 * slot + 1] = __builtin_bit_cast(uint32_t, prev_v);
                        }
                    } else {
                        ci_row[slot] = -1;
                        cv_row[slot] = -INFINITY;
                        if (pr_row) {
                            pr_row[2 * slot] = 0xffffffffu;
                            pr_row[2 * slot + 1] = neg_inf_bits;
                        }
                    }
                }
            }
        });
        return RAD_OK;
    } catch (...) {
        return RAD_E_DEVICE;
    }
}

extern "C" int xpu_rad_sample_topp(const RadArgs* a, RadStream stream) {
    auto* q = stream_queue(stream);
    const RadTensor *CI = opt(a, 0), *CV = opt(a, 1), *P = opt(a, 2);
    if (!q || !CI || !CV || !P) return RAD_E_INVAL;
    const int64_t nc = geti_or(a, "n_cand", CI->shape[CI->rank - 1]);
    int64_t M = 0, Mcv = 0;
    const int64_t ci_ld = rows_pitch(CI, nc, &M);
    const int64_t cv_ld = rows_pitch(CV, nc, &Mcv);
    if (ci_ld < 0 || cv_ld < 0 || M <= 0 || Mcv < M) return RAD_E_STRIDE;

    auto* cip = reinterpret_cast<int32_t*>(CI->data);
    auto* cvp = reinterpret_cast<float*>(CV->data);
    const auto* pp = reinterpret_cast<const RadSampleParams*>(P->data);
    try {
        q->parallel_for(sycl::range<1>((size_t)M), [=](sycl::id<1> id) {
            const int m = (int)id[0];
            if (pp[m].flags & RAD_SP_GREEDY) return;
            const float top_p = pp[m].top_p;
            if (!(top_p < 1.0f) || !(top_p > 0.0f)) return;
            int32_t* ci = cip + (int64_t)m * ci_ld;
            float* cv = cvp + (int64_t)m * cv_ld;
            float mx = -INFINITY;
            for (int i = 0; i < (int)nc; ++i)
                if (ci[i] >= 0 && cv[i] > mx) mx = cv[i];
            if (mx == -INFINITY) return;
            float sum = 0.0f;
            for (int i = 0; i < (int)nc; ++i)
                if (ci[i] >= 0) sum += xpu_cand_exp(cv[i], mx);
            const float inv = sum > 0.0f ? (1.0f / sum) : 0.0f;
            float cum = 0.0f;
            bool done = false;
            for (int i = 0; i < (int)nc; ++i) {
                if (ci[i] < 0) continue;
                if (done) {
                    ci[i] = -1;
                    cv[i] = -INFINITY;
                    continue;
                }
                cum += xpu_cand_exp(cv[i], mx) * inv;
                if (cum >= top_p) done = true;
            }
        });
        return RAD_OK;
    } catch (...) {
        return RAD_E_DEVICE;
    }
}

extern "C" int xpu_rad_sample_minp(const RadArgs* a, RadStream stream) {
    auto* q = stream_queue(stream);
    const RadTensor *CI = opt(a, 0), *CV = opt(a, 1), *P = opt(a, 2);
    if (!q || !CI || !CV || !P) return RAD_E_INVAL;
    const int64_t nc = geti_or(a, "n_cand", CI->shape[CI->rank - 1]);
    int64_t M = 0, Mcv = 0;
    const int64_t ci_ld = rows_pitch(CI, nc, &M);
    const int64_t cv_ld = rows_pitch(CV, nc, &Mcv);
    if (ci_ld < 0 || cv_ld < 0 || M <= 0 || Mcv < M) return RAD_E_STRIDE;

    auto* cip = reinterpret_cast<int32_t*>(CI->data);
    auto* cvp = reinterpret_cast<float*>(CV->data);
    const auto* pp = reinterpret_cast<const RadSampleParams*>(P->data);
    try {
        q->parallel_for(sycl::range<1>((size_t)M), [=](sycl::id<1> id) {
            const int m = (int)id[0];
            if (pp[m].flags & RAD_SP_GREEDY) return;
            const float min_p = pp[m].min_p;
            if (!(min_p > 0.0f)) return;
            int32_t* ci = cip + (int64_t)m * ci_ld;
            float* cv = cvp + (int64_t)m * cv_ld;
            float mx = -INFINITY;
            for (int i = 0; i < (int)nc; ++i)
                if (ci[i] >= 0 && cv[i] > mx) mx = cv[i];
            if (mx == -INFINITY) return;
            for (int i = 0; i < (int)nc; ++i) {
                if (ci[i] < 0) continue;
                const float v = cv[i];
                if (v == mx) continue;
                if (xpu_cand_exp(v, mx) < min_p) {
                    ci[i] = -1;
                    cv[i] = -INFINITY;
                }
            }
        });
        return RAD_OK;
    } catch (...) {
        return RAD_E_DEVICE;
    }
}

extern "C" int xpu_rad_sample_pick(const RadArgs* a, RadStream stream) {
    auto* q = stream_queue(stream);
    const RadTensor *CI = opt(a, 0), *CV = opt(a, 1), *P = opt(a, 2), *O = opt(a, 3);
    if (!q || !CI || !CV || !P || !O) return RAD_E_INVAL;
    if (CI->dtype != RAD_I32 || CV->dtype != RAD_F32 || O->dtype != RAD_I32) return RAD_E_DTYPE;
    const int64_t nc = geti_or(a, "n_cand", CI->shape[CI->rank - 1]);
    int64_t M = 0, Mcv = 0;
    const int64_t ci_ld = rows_pitch(CI, nc, &M);
    const int64_t cv_ld = rows_pitch(CV, nc, &Mcv);
    if (ci_ld < 0 || cv_ld < 0 || M <= 0 || Mcv < M || numel(O) < M) return RAD_E_STRIDE;

    const auto* cip = reinterpret_cast<const int32_t*>(CI->data);
    const auto* cvp = reinterpret_cast<const float*>(CV->data);
    const auto* pp = reinterpret_cast<const RadSampleParams*>(P->data);
    auto* op = reinterpret_cast<int32_t*>(O->data);
    try {
        q->parallel_for(sycl::range<1>((size_t)M), [=](sycl::id<1> id) {
            const int m = (int)id[0];
            if (pp[m].flags & RAD_SP_GREEDY) return;
            const int32_t* ci = cip + (int64_t)m * ci_ld;
            const float* cv = cvp + (int64_t)m * cv_ld;
            float mx = -INFINITY;
            for (int i = 0; i < (int)nc; ++i)
                if (ci[i] >= 0 && cv[i] > mx) mx = cv[i];
            if (mx == -INFINITY) { op[m] = -1; return; }
            float sum = 0.0f;
            for (int i = 0; i < (int)nc; ++i)
                if (ci[i] >= 0) sum += xpu_cand_exp(cv[i], mx);
            const float inv = sum > 0.0f ? (1.0f / sum) : 0.0f;
            const float u = xpu_sample_uniform01(pp[m].seed ^ RAD_SAMPLE_KEY_PICK, pp[m].pos);
            float cum = 0.0f;
            int32_t chosen = -1, last = -1;
            for (int i = 0; i < (int)nc; ++i) {
                const int32_t cid = ci[i];
                if (cid < 0) continue;
                const float v = cv[i];
                const float e = xpu_cand_exp(v, mx);
                if (!(e >= 0.0f)) continue;
                if (v > -INFINITY && (!sycl::isinf(mx) || e > 0.0f)) last = cid;
                cum += e * inv;
                if (u < cum) { chosen = cid; break; }
            }
            op[m] = chosen >= 0 ? chosen : last;
        });
        return RAD_OK;
    } catch (...) {
        return RAD_E_DEVICE;
    }
}

namespace {

inline bool xpu_hist_window(const RadSampleParams& sp, int32_t last_n, int64_t hmax,
                            int64_t* ho_out, int64_t* hl_out) {
    if (last_n == 0) return false;
    int64_t hl = sp.hist_len;
    int64_t ho = sp.hist_off < 0 ? 0 : sp.hist_off;
    if (ho > hmax) ho = hmax;
    if (hl > hmax - ho) hl = hmax - ho;
    if (last_n > 0 && hl > last_n) {
        ho += hl - last_n;
        hl = last_n;
    }
    *ho_out = ho;
    *hl_out = hl;
    return hl > 0;
}

inline float xpu_dry_penalty(float mult, float base, int64_t e) {
    float pen = mult;
    if (base == 1.0f) return pen;
    const float lim = 3.402823466e+38f / base;
    for (int64_t i = 0; i < e; ++i) {
        if (pen > lim) break;
        pen *= base;
    }
    return pen;
}

}  // namespace

/* Grammar bitmask (vllm compact_sampling_mask pattern): cleared bits become -INFINITY. */
extern "C" int xpu_rad_sample_mask(const RadArgs* a, RadStream stream) {
    auto* q = stream_queue(stream);
    const RadTensor *L = opt(a, 0), *P = opt(a, 1), *BM = opt(a, 2);
    if (!q || !L || !P || !BM) return RAD_E_INVAL;
    if (L->dtype != RAD_F32 || (BM->dtype != RAD_I32 && BM->dtype != RAD_U32)) return RAD_E_DTYPE;
    const int64_t V = geti_or(a, "n_vocab", L->shape[L->rank - 1]);
    int64_t M = 0;
    const int64_t l_ld = rows_pitch(L, V, &M);
    const int64_t words = (V + 31) / 32;
    int64_t mask_rows = 0;
    const int64_t bm_ld = rows_pitch(BM, words, &mask_rows);
    if (l_ld < 0 || bm_ld < 0 || M <= 0 || mask_rows <= 0) return RAD_E_STRIDE;

    auto* lp = reinterpret_cast<float*>(L->data);
    const auto* pp = reinterpret_cast<const RadSampleParams*>(P->data);
    const auto* bmp = reinterpret_cast<const uint32_t*>(BM->data);
    const int64_t total = M * V;
    constexpr size_t kWg = 256;
    const size_t global = (size_t)((total + (int64_t)kWg - 1) / (int64_t)kWg) * kWg;
    try {
        sycl_submit_1d(*q, global, kWg, [=](sycl::nd_item<1> it) {
            const int64_t gid = (int64_t)it.get_global_linear_id();
            if (gid >= total) return;
            const int m = (int)(gid / V);
            const int v = (int)(gid - (int64_t)m * V);
            const RadSampleParams sp = pp[m];
            if (!(sp.flags & RAD_SP_MASK)) return;
            const int row = sp.mask_row;
            if (row < 0 || row >= (int)mask_rows) return;
            const uint32_t word = bmp[(int64_t)row * bm_ld + (v >> 5)];
            if (!((word >> (v & 31)) & 1u)) lp[(int64_t)m * l_ld + v] = -INFINITY;
        });
        return RAD_OK;
    } catch (...) {
        return RAD_E_DEVICE;
    }
}

extern "C" int xpu_rad_sample_penalties(const RadArgs* a, RadStream stream) {
    auto* q = stream_queue(stream);
    const RadTensor *L = opt(a, 0), *P = opt(a, 1), *H = opt(a, 2);
    if (!q || !L || !P || !H) return RAD_E_INVAL;
    if (L->dtype != RAD_F32 || (H->dtype != RAD_I32 && H->dtype != RAD_U32)) return RAD_E_DTYPE;
    const int64_t V = geti_or(a, "n_vocab", L->shape[L->rank - 1]);
    const int64_t voff = geti_or(a, "vocab_off", 0);
    int64_t M = 0;
    const int64_t l_ld = rows_pitch(L, V, &M);
    if (l_ld < 0 || M <= 0) return RAD_E_STRIDE;
    const int64_t hmax = H->rank >= 2 ? H->shape[H->rank - 1] : (numel(H) / M);
    int64_t Mh = 0;
    const int64_t h_ld = hmax > 0 ? rows_pitch(H, hmax, &Mh) : 0;
    if (hmax <= 0 || h_ld < 0 || Mh < M) return RAD_E_STRIDE;

    auto* lp = reinterpret_cast<float*>(L->data);
    const auto* pp = reinterpret_cast<const RadSampleParams*>(P->data);
    const auto* hp = reinterpret_cast<const int32_t*>(H->data);
    try {
        sycl_submit(*q, sycl::range<1>((size_t)M), [=](sycl::id<1> id) {
            const int m = (int)id[0];
            const RadSampleParams sp = pp[m];
            if (!(sp.flags & RAD_SP_PENALTY)) return;
            const float rep = sp.rep_penalty, freq = sp.freq_penalty, pres = sp.pres_penalty;
            if (rep == 1.0f && freq == 0.0f && pres == 0.0f) return;
            int64_t ho = 0, hl = 0;
            if (!xpu_hist_window(sp, sp.penalty_last_n, hmax, &ho, &hl)) return;
            const int32_t* hrow = hp + (int64_t)m * h_ld + ho;
            float* lrow = lp + (int64_t)m * l_ld;
            for (int64_t i = 0; i < hl; ++i) {
                const int64_t tok = (int64_t)hrow[i];
                const int64_t col = tok - voff;
                if (tok < 0 || col < 0 || col >= V) continue;
                bool first = true;
                int32_t count = 0;
                for (int64_t j = 0; j < hl; ++j) {
                    if ((int64_t)hrow[j] != tok) continue;
                    if (j < i) { first = false; break; }
                    ++count;
                }
                if (!first) continue;
                float v = lrow[col];
                v = (v > 0.0f) ? (v / rep) : (v * rep);
                v -= (float)count * freq;
                v -= pres;
                lrow[col] = v;
            }
        });
        return RAD_OK;
    } catch (...) {
        return RAD_E_DEVICE;
    }
}

extern "C" int xpu_rad_sample_dry(const RadArgs* a, RadStream stream) {
    auto* q = stream_queue(stream);
    const RadTensor *L = opt(a, 0), *P = opt(a, 1), *H = opt(a, 2);
    const RadTensor* BRK = (a && a->n_t > 3) ? opt(a, 3) : nullptr;
    if (!q || !L || !P || !H) return RAD_E_INVAL;
    if (L->dtype != RAD_F32 || (H->dtype != RAD_I32 && H->dtype != RAD_U32)) return RAD_E_DTYPE;
    const int64_t V = geti_or(a, "n_vocab", L->shape[L->rank - 1]);
    const int64_t voff = geti_or(a, "vocab_off", 0);
    int64_t M = 0;
    const int64_t l_ld = rows_pitch(L, V, &M);
    if (l_ld < 0 || M <= 0) return RAD_E_STRIDE;
    const int64_t hmax = H->rank >= 2 ? H->shape[H->rank - 1] : (numel(H) / M);
    int64_t Mh = 0, Mb = 0;
    const int64_t h_ld = hmax > 0 ? rows_pitch(H, hmax, &Mh) : 0;
    const int64_t b_ld = (BRK && hmax > 0) ? rows_pitch(BRK, hmax, &Mb) : 0;
    if (hmax <= 0 || h_ld < 0 || Mh < M || (BRK && (b_ld < 0 || Mb < M))) return RAD_E_STRIDE;

    auto* lp = reinterpret_cast<float*>(L->data);
    const auto* pp = reinterpret_cast<const RadSampleParams*>(P->data);
    const auto* hp = reinterpret_cast<const int32_t*>(H->data);
    const void* bp = BRK ? BRK->data : nullptr;
    const uint32_t bdt = BRK ? BRK->dtype : RAD_U8;
    try {
        sycl_submit(*q, sycl::range<1>((size_t)M), [=](sycl::id<1> id) {
            const int m = (int)id[0];
            const RadSampleParams sp = pp[m];
            if (!(sp.flags & RAD_SP_DRY) || !(sp.dry_multiplier > 0.0f)) return;
            const int64_t allowed = sp.dry_allowed_length > 0 ? sp.dry_allowed_length : 2;
            int64_t ho = 0, hl = 0;
            if (!xpu_hist_window(sp, sp.dry_penalty_last_n, hmax, &ho, &hl)) return;
            if (hl <= allowed) return;
            const int64_t cap = (sp.dry_rep_limit > 0 && sp.dry_rep_limit < hl) ? sp.dry_rep_limit : hl;
            if (cap < allowed) return;

            const int32_t* hrow = hp + (int64_t)m * h_ld + ho;
            float* lrow = lp + (int64_t)m * l_ld;
            const float base = sp.dry_base > 0.0f ? sp.dry_base : 1.75f;
            auto is_exempt = [&](int64_t pos) {
                if (!bp) return false;
                const int64_t idx = (int64_t)m * b_ld + ho + pos;
                if (bdt == RAD_U8 || bdt == RAD_I8) return reinterpret_cast<const uint8_t*>(bp)[idx] != 0;
                return reinterpret_cast<const int32_t*>(bp)[idx] != 0;
            };

            /* For each j, check if hrow[j+1] is the first position producing this next token
             * among qualifying repeats, then take the max repeat length for that token. */
            for (int64_t j = 0; j + 1 < hl; ++j) {
                if (is_exempt(j + 1)) continue;
                const int64_t next = (int64_t)hrow[j + 1];
                const int64_t col = next - voff;
                if (next < 0 || col < 0 || col >= V) continue;
                const int64_t lim = (j + 1 < cap) ? (j + 1) : cap;
                int64_t n = 0;
                while (n < lim && hrow[j - n] == hrow[hl - 1 - n]) ++n;
                if (n < allowed) continue;

                /* Ensure we apply once per distinct next token, using max repeat length. */
                bool first = true;
                int64_t best_n = n;
                for (int64_t k = 0; k + 1 < hl; ++k) {
                    if (k == j || is_exempt(k + 1) || (int64_t)hrow[k + 1] != next) continue;
                    const int64_t klim = (k + 1 < cap) ? (k + 1) : cap;
                    int64_t kn = 0;
                    while (kn < klim && hrow[k - kn] == hrow[hl - 1 - kn]) ++kn;
                    if (kn < allowed) continue;
                    if (k < j) { first = false; break; }
                    if (kn > best_n) best_n = kn;
                }
                if (!first) continue;
                lrow[col] -= xpu_dry_penalty(sp.dry_multiplier, base, best_n - allowed);
            }
        });
        return RAD_OK;
    } catch (...) {
        return RAD_E_DEVICE;
    }
}

extern "C" int xpu_rad_sample_ngram_ban(const RadArgs* a, RadStream stream) {
    auto* q = stream_queue(stream);
    const RadTensor *L = opt(a, 0), *P = opt(a, 1), *H = opt(a, 2), *NG = opt(a, 3);
    const RadTensor* WL = (a && a->n_t > 4) ? opt(a, 4) : nullptr;
    if (!q || !L || !P || !H || !NG) return RAD_E_INVAL;
    if (L->dtype != RAD_F32 || (H->dtype != RAD_I32 && H->dtype != RAD_U32) ||
        (NG->dtype != RAD_I32 && NG->dtype != RAD_U32))
        return RAD_E_DTYPE;
    const int64_t V = geti_or(a, "n_vocab", L->shape[L->rank - 1]);
    const int64_t voff = geti_or(a, "vocab_off", 0);
    int64_t M = 0;
    const int64_t l_ld = rows_pitch(L, V, &M);
    if (l_ld < 0 || M <= 0 || numel(NG) < 2 * M) return RAD_E_STRIDE;
    const int64_t hmax = H->rank >= 2 ? H->shape[H->rank - 1] : (numel(H) / M);
    int64_t Mh = 0, Mng = 0, Mwl = 0;
    const int64_t h_ld = hmax > 0 ? rows_pitch(H, hmax, &Mh) : 0;
    const int64_t ng_ld = rows_pitch(NG, 2, &Mng);
    const int64_t wwords = (V + 31) / 32;
    const int64_t wl_ld = WL ? rows_pitch(WL, wwords, &Mwl) : 0;
    if (hmax <= 0 || h_ld < 0 || Mh < M || ng_ld < 0 || Mng < M || (WL && (wl_ld < 0 || Mwl < M)))
        return RAD_E_STRIDE;

    auto* lp = reinterpret_cast<float*>(L->data);
    const auto* pp = reinterpret_cast<const RadSampleParams*>(P->data);
    const auto* hp = reinterpret_cast<const int32_t*>(H->data);
    const auto* ngp = reinterpret_cast<const int32_t*>(NG->data);
    const auto* wlp = WL ? reinterpret_cast<const uint32_t*>(WL->data) : nullptr;
    try {
        sycl_submit(*q, sycl::range<1>((size_t)M), [=](sycl::id<1> id) {
            const int m = (int)id[0];
            const RadSampleParams sp = pp[m];
            const int64_t n = (int64_t)ngp[(int64_t)m * ng_ld];
            const int64_t win_req = (int64_t)ngp[(int64_t)m * ng_ld + 1];
            if (n <= 0) return;
            int64_t ho = 0, hl = 0;
            if (!xpu_hist_window(sp, -1, hmax, &ho, &hl)) return;
            if (hl < n) return;
            const int64_t win = (win_req > 0 && win_req < hl) ? win_req : hl;
            const int64_t search_start = hl - win;
            const int64_t search_end   = hl - n + 1;
            if (search_end <= search_start) return;

            const int32_t* hrow = hp + (int64_t)m * h_ld + ho;
            float* lrow = lp + (int64_t)m * l_ld;
            const uint32_t* wlrow = wlp ? (wlp + (int64_t)m * wl_ld) : nullptr;
            const int64_t plen = n - 1, p0 = hl - plen;
            for (int64_t idx = search_start; idx < search_end; ++idx) {
                bool match = true;
                for (int64_t j = 0; j < plen; ++j) {
                    if (hrow[idx + j] != hrow[p0 + j]) { match = false; break; }
                }
                if (!match) continue;
                const int64_t ban = (int64_t)hrow[idx + plen];
                const int64_t col = ban - voff;
                if (ban < 0 || col < 0 || col >= V) continue;
                if (wlrow && ((wlrow[col >> 5] >> (col & 31)) & 1u)) continue;
                lrow[col] = -INFINITY;
            }
        });
        return RAD_OK;
    } catch (...) {
        return RAD_E_DEVICE;
    }
}

extern "C" int xpu_rad_sample_typical(const RadArgs* a, RadStream stream) {
    auto* q = stream_queue(stream);
    const RadTensor *CI = opt(a, 0), *CV = opt(a, 1), *P = opt(a, 2);
    if (!q || !CI || !CV || !P) return RAD_E_INVAL;
    const int64_t nc = geti_or(a, "n_cand", CI->shape[CI->rank - 1]);
    int64_t M = 0, Mcv = 0;
    const int64_t ci_ld = rows_pitch(CI, nc, &M);
    const int64_t cv_ld = rows_pitch(CV, nc, &Mcv);
    if (ci_ld < 0 || cv_ld < 0 || M <= 0 || Mcv < M || nc <= 0 || nc > 4096) return RAD_E_STRIDE;

    auto* cip = reinterpret_cast<int32_t*>(CI->data);
    auto* cvp = reinterpret_cast<float*>(CV->data);
    const auto* pp = reinterpret_cast<const RadSampleParams*>(P->data);
    try {
        sycl_submit(*q, sycl::range<1>((size_t)M), [=](sycl::id<1> id) {
            const int m = (int)id[0];
            const RadSampleParams sp = pp[m];
            if (sp.flags & RAD_SP_GREEDY) return;
            const float p = sp.typical_p;
            if (!(p > 0.0f) || !(p < 1.0f)) return;
            int32_t* ci = cip + (int64_t)m * ci_ld;
            float* cv = cvp + (int64_t)m * cv_ld;

            float mx = -INFINITY;
            for (int i = 0; i < (int)nc; ++i)
                if (ci[i] >= 0 && cv[i] > mx) mx = cv[i];
            if (mx == -INFINITY) return;
            float sum = 0.0f;
            for (int i = 0; i < (int)nc; ++i)
                if (ci[i] >= 0) sum += xpu_cand_exp(cv[i], mx);
            if (!(sum > 0.0f)) return;
            const float inv = 1.0f / sum;

            float H = 0.0f;
            for (int i = 0; i < (int)nc; ++i) {
                if (ci[i] < 0) continue;
                const float qi = xpu_cand_exp(cv[i], mx) * inv;
                if (qi > 0.0f) H -= qi * sycl::log(qi);
            }

            float cut = 0.0f;
            bool have_cut = false;
            for (int c = 0; c < (int)nc; ++c) {
                if (ci[c] < 0) continue;
                const float qc = xpu_cand_exp(cv[c], mx) * inv;
                if (!(qc > 0.0f)) continue;
                const float dc = sycl::fabs(-sycl::log(qc) - H);
                float mass = 0.0f;
                for (int i = 0; i < (int)nc; ++i) {
                    if (ci[i] < 0) continue;
                    const float qi = xpu_cand_exp(cv[i], mx) * inv;
                    if (qi > 0.0f && sycl::fabs(-sycl::log(qi) - H) <= dc) mass += qi;
                }
                if (mass >= p && (!have_cut || dc < cut)) {
                    cut = dc;
                    have_cut = true;
                }
            }
            if (!have_cut) return;
            for (int i = 0; i < (int)nc; ++i) {
                if (ci[i] < 0) continue;
                const float qi = xpu_cand_exp(cv[i], mx) * inv;
                if (!(qi > 0.0f) || sycl::fabs(-sycl::log(qi) - H) > cut) {
                    ci[i] = -1;
                    cv[i] = -INFINITY;
                }
            }
        });
        return RAD_OK;
    } catch (...) {
        return RAD_E_DEVICE;
    }
}

extern "C" int xpu_rad_sample_xtc(const RadArgs* a, RadStream stream) {
    auto* q = stream_queue(stream);
    const RadTensor *CI = opt(a, 0), *CV = opt(a, 1), *P = opt(a, 2);
    if (!q || !CI || !CV || !P) return RAD_E_INVAL;
    const int64_t nc = geti_or(a, "n_cand", CI->shape[CI->rank - 1]);
    int64_t M = 0, Mcv = 0;
    const int64_t ci_ld = rows_pitch(CI, nc, &M);
    const int64_t cv_ld = rows_pitch(CV, nc, &Mcv);
    if (ci_ld < 0 || cv_ld < 0 || M <= 0 || Mcv < M || nc <= 0 || nc > 4096) return RAD_E_STRIDE;

    auto* cip = reinterpret_cast<int32_t*>(CI->data);
    auto* cvp = reinterpret_cast<float*>(CV->data);
    const auto* pp = reinterpret_cast<const RadSampleParams*>(P->data);
    try {
        sycl_submit(*q, sycl::range<1>((size_t)M), [=](sycl::id<1> id) {
            const int m = (int)id[0];
            const RadSampleParams sp = pp[m];
            if (sp.flags & RAD_SP_GREEDY) return;
            if (!(sp.xtc_probability > 0.0f) || !(sp.xtc_threshold > 0.0f)) return;
            if (xpu_sample_uniform01(sp.seed ^ RAD_SAMPLE_KEY_XTC, sp.pos) >= sp.xtc_probability)
                return;
            int32_t* ci = cip + (int64_t)m * ci_ld;
            float* cv = cvp + (int64_t)m * cv_ld;

            float mx = -INFINITY;
            for (int i = 0; i < (int)nc; ++i)
                if (ci[i] >= 0 && cv[i] > mx) mx = cv[i];
            if (mx == -INFINITY) return;
            float sum = 0.0f;
            for (int i = 0; i < (int)nc; ++i)
                if (ci[i] >= 0) sum += xpu_cand_exp(cv[i], mx);
            if (!(sum > 0.0f)) return;
            const float inv = 1.0f / sum;

            int last_above = -1, n_above = 0;
            for (int i = 0; i < (int)nc; ++i) {
                if (ci[i] >= 0 && xpu_cand_exp(cv[i], mx) * inv >= sp.xtc_threshold) {
                    last_above = i;
                    ++n_above;
                }
            }
            if (n_above < 2) return;
            for (int i = 0; i < (int)nc; ++i) {
                if (ci[i] < 0 || i == last_above) continue;
                if (xpu_cand_exp(cv[i], mx) * inv >= sp.xtc_threshold) {
                    ci[i] = -1;
                    cv[i] = -INFINITY;
                }
            }
        });
        return RAD_OK;
    } catch (...) {
        return RAD_E_DEVICE;
    }
}

extern "C" int xpu_rad_sample_logprobs(const RadArgs* a, RadStream stream) {
    auto* q = stream_queue(stream);
    if (!q || !a || !a->t || a->n_t < 3) return RAD_E_INVAL;
    const RadTensor *L = opt(a, 0), *P = opt(a, 1), *ST = opt(a, 2);
    if (!L || !ST) return RAD_E_INVAL;
    if (L->dtype != RAD_F32 || ST->dtype != RAD_F32) return RAD_E_DTYPE;

    const int64_t V = geti_or(a, "n_vocab", L->shape[L->rank - 1]);
    const int64_t voff = geti_or(a, "vocab_off", 0);
    const int64_t k = geti_or(a, "k", 0);
    const int64_t w = 2 + 2 * k;
    if (V <= 0 || k <= 0 || k > 64) return RAD_E_SHAPE;
    int64_t M = 0, Mst = 0;
    const int64_t l_ld = rows_pitch(L, V, &M);
    const int64_t st_ld = rows_pitch(ST, w, &Mst);
    if (l_ld < 0 || st_ld < 0 || M <= 0 || Mst < M) return RAD_E_STRIDE;

    const auto* lp = reinterpret_cast<const float*>(L->data);
    const auto* pp = P ? reinterpret_cast<const RadSampleParams*>(P->data) : nullptr;
    auto* stp = reinterpret_cast<float*>(ST->data);

    constexpr int kWg = 256;
    try {
        sycl_submit_1d(*q, (size_t)M * kWg, kWg, [=](sycl::nd_item<1> it) {
            const int m = (int)it.get_group_linear_id();
            const int tid = (int)it.get_local_linear_id();
            const auto grp = it.get_group();
            if (pp && !(pp[m].flags & RAD_SP_LOGPROBS)) return;

            const float* row = lp + (int64_t)m * l_ld;
            float* out = stp + (int64_t)m * st_ld;

            float mx = -INFINITY;
            for (int i = tid; i < (int)V; i += kWg) {
                const float v = row[i];
                if (v > mx) mx = v;
            }
            mx = sycl::reduce_over_group(grp, mx, sycl::maximum<float>());

            float sum = 0.0f;
            for (int i = tid; i < (int)V; i += kWg) sum += sycl::exp(row[i] - mx);
            sum = sycl::reduce_over_group(grp, sum, sycl::plus<float>());
            if (tid == 0) {
                out[0] = mx;
                out[1] = sum;
            }

            float prev_v = INFINITY;
            int32_t prev_i = -1;
            for (int j = 0; j < (int)k; ++j) {
                float best_v = -INFINITY;
                int32_t best_i = (int32_t)V;
                for (int i = tid; i < (int)V; i += kWg) {
                    const float v = row[i];
                    if (sycl::isnan(v)) continue;
                    if (j > 0 && (v > prev_v || (v == prev_v && i <= prev_i))) continue;
                    if (best_i >= (int32_t)V || v > best_v || (v == best_v && i < best_i)) {
                        best_v = v;
                        best_i = i;
                    }
                }
                const int any_valid = sycl::reduce_over_group(grp, best_i < (int32_t)V ? 1 : 0, sycl::maximum<int>());
                const float win_v = sycl::reduce_over_group(grp, best_i < (int32_t)V ? best_v : -INFINITY, sycl::maximum<float>());
                const int32_t cand_i = (best_i < (int32_t)V && best_v == win_v) ? best_i : (int32_t)V;
                const int32_t win_i = sycl::reduce_over_group(grp, cand_i, sycl::minimum<int32_t>());
                prev_v = win_v;
                prev_i = any_valid ? win_i : (int32_t)V;
                if (tid == 0) {
                    const bool ok = (prev_i < (int32_t)V);
                    out[2 + 2 * j]     = ok ? (float)(prev_i + voff) : -1.0f;
                    out[3 + 2 * j]     = ok ? prev_v : -INFINITY;
                }
            }
        });
        return RAD_OK;
    } catch (...) {
        return RAD_E_DEVICE;
    }
}

/* ================================================================== sample_logit_bias */
extern "C" int xpu_rad_sample_logit_bias(const RadArgs* a, RadStream stream) {
    auto* q = stream_queue(stream);
    const RadTensor *L = opt(a, 0), *COLS = opt(a, 1), *BOOSTS = opt(a, 2);
    if (!q || !L || !COLS || !BOOSTS) return RAD_E_INVAL;
    if ((L->dtype != RAD_F32 && L->dtype != RAD_BF16 && L->dtype != RAD_F16) ||
        COLS->dtype != RAD_I32 || BOOSTS->dtype != RAD_F32)
        return RAD_E_DTYPE;
    const int64_t V = geti_or(a, "n_vocab", L->shape[L->rank - 1]);
    if (V <= 0) return RAD_E_SHAPE;
    int64_t M = 0;
    const int64_t l_ld = rows_pitch(L, V, &M);
    if (l_ld < 0 || M <= 0 || numel(COLS) < M || numel(BOOSTS) < M) return RAD_E_STRIDE;

    void* lp = L->data;
    const uint32_t ldt = L->dtype;
    const auto* cp = reinterpret_cast<const int32_t*>(COLS->data);
    const auto* bp = reinterpret_cast<const float*>(BOOSTS->data);
    constexpr size_t kWg = 64;
    const size_t global = (size_t)((M + (int64_t)kWg - 1) / (int64_t)kWg) * kWg;
    try {
        sycl_submit_1d(*q, global, kWg, [=](sycl::nd_item<1> it) {
            const int64_t m = (int64_t)it.get_global_linear_id();
            if (m >= M) return;
            const int32_t c = cp[m];
            const float b = bp[m];
            if (c < 0 || (int64_t)c >= V || !sycl::isfinite(b) || !(b > 0.0f)) return;
            const int64_t idx = m * l_ld + (int64_t)c;
            const float v = ld_any(lp, idx, ldt);
            if (sycl::isfinite(v)) st_any(lp, idx, v + b, ldt);
        });
        return RAD_OK;
    } catch (...) {
        return RAD_E_DEVICE;
    }
}
