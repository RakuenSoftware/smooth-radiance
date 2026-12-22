// SPDX-License-Identifier: Apache-2.0
/* libxpu/xpu_sample.cpp -- GPU sampling stages on Intel XPU SYCL
 * (sample_argmax, sample_temp, sample_topk, sample_topp, sample_minp, sample_pick). */
#include "rad_sample.h"
#include "xpu_common.h"
#include "xpu_plugin.h"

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
        q->submit([&](sycl::handler& h) {
            sycl::local_accessor<float, 1> sVal(sycl::range<1>(kWg), h);
            sycl::local_accessor<int32_t, 1> sIdx(sycl::range<1>(kWg), h);
            h.parallel_for(sycl::nd_range<1>((size_t)M * kWg, kWg), [=](sycl::nd_item<1> it) {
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
                sVal[tid] = best_v;
                sIdx[tid] = best_i;
                sycl::group_barrier(it.get_group());
                for (int s = kWg >> 1; s > 0; s >>= 1) {
                    if (tid < s) {
                        const float rv = sVal[tid + s];
                        const int32_t ri = sIdx[tid + s];
                        if (ri < (int32_t)V &&
                            (sIdx[tid] >= (int32_t)V || rv > sVal[tid] || (rv == sVal[tid] && ri < sIdx[tid]))) {
                            sVal[tid] = rv;
                            sIdx[tid] = ri;
                        }
                    }
                    sycl::group_barrier(it.get_group());
                }
                if (tid == 0) op[m] = sIdx[0] < (int32_t)V ? sIdx[0] : -1;
            });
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
        q->parallel_for(sycl::range<2>((size_t)M, (size_t)V), [=](sycl::id<2> id) {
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
        q->submit([&](sycl::handler& h) {
            sycl::local_accessor<float, 1> sVal(sycl::range<1>(kWg), h);
            sycl::local_accessor<int32_t, 1> sIdx(sycl::range<1>(kWg), h);
            h.parallel_for(sycl::nd_range<1>((size_t)M * kWg, kWg), [=](sycl::nd_item<1> it) {
                const int m = (int)it.get_group_linear_id();
                const int tid = (int)it.get_local_linear_id();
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
                    sVal[tid] = best_v;
                    sIdx[tid] = best_i;
                    sycl::group_barrier(it.get_group());
                    for (int s = kWg >> 1; s > 0; s >>= 1) {
                        if (tid < s) {
                            const float rv = sVal[tid + s];
                            const int32_t ri = sIdx[tid + s];
                            if (ri < (int32_t)V &&
                                (sIdx[tid] >= (int32_t)V || rv > sVal[tid] ||
                                 (rv == sVal[tid] && ri < sIdx[tid]))) {
                                sVal[tid] = rv;
                                sIdx[tid] = ri;
                            }
                        }
                        sycl::group_barrier(it.get_group());
                    }
                    prev_v = sVal[0];
                    prev_i = sIdx[0];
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
                    sycl::group_barrier(it.get_group());
                }
            });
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
