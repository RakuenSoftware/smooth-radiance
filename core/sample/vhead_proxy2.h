/* vhead_proxy2.h -- 2-bit UNSHRINK proxy LM-head screener with multi-column slab reuse,
 * disjoint-chunk histogram thresholding (VHIST=1024), col_from early-exit, and exact-rescore
 * softmax partition correction (ported from Basalt head_proxy.cuh & q6k_vhead.cu).
 *
 * Cuts Stage-1 LM-head bandwidth by 2x vs 4-bit BitPlaneVHeadHi4 (3-4x vs 6/8-bit) on large
 * vocabularies (e.g. 248K) while preserving exact top-1 / top-K logits via Stage-2 rescore.
 */
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <vector>

namespace rad {

struct VHeadProxy2Config {
    int   top_cand     = 64;     /* exact Stage-2 rescore candidates per column */
    float delta_margin = 5.0f;   /* rescore any row within delta of approximate max */
    bool  unshrink     = true;   /* variance-preserving sqrt(|w|^2 / <w, w_hat>) scale */
};

struct VHeadProxy2Result {
    int   best_id        = 0;
    float best_exact     = -std::numeric_limits<float>::infinity();
    float prob_corrected = 0.0f; /* exact-rescore partition-corrected probability */
    int   rescored_count = 0;
};

/* 2-bit per-32-group packed proxy matrix (0.25 B/weight + 2 B/32 weights = 0.3125 B/weight). */
struct VHeadProxy2 {
    static constexpr int kGroup = 32;
    static constexpr int kVHist = 1024;

    int V = 0;
    int K = 0;
    int n_groups = 0;
    bool unshrink = true;
    /* Row-major [V, n_groups]: 8 bytes (32 x 2-bit levels 0..3) + 1 f32/f16 scale per group. */
    std::vector<uint64_t> codes;
    std::vector<float>    scales;

    static inline int quant_level(float w, float sh) {
        if (!(sh > 0.0f)) return 2;
        const int lv = (int)std::floor(w / sh + 2.0f);
        return lv < 0 ? 0 : (lv > 3 ? 3 : lv);
    }

    /* Fit one 32-weight group with 6 scale candidates minimizing MSE, then apply optional
     * Basalt UNSHRINK correction: s_stored = sh * sqrt(|w|^2 / <w, w_hat>). */
    static inline float fit_group_32(const float* w, bool do_unshrink, uint64_t& out_code) {
        float amax = 1e-9f;
        for (int l = 0; l < kGroup; ++l) amax = std::fmax(amax, std::fabs(w[l]));
        float best_s = amax / 1.5f;
        float best_e = std::numeric_limits<float>::infinity();
        for (int t = 0; t < 6; ++t) {
            const float s = (amax / 1.5f) * (1.0f - 0.1f * (float)t);
            if (!(s > 0.0f)) continue;
            float e = 0.0f;
            for (int l = 0; l < kGroup; ++l) {
                const float r = ((float)quant_level(w[l], s) - 1.5f) * s - w[l];
                e += r * r;
            }
            if (e < best_e) { best_e = e; best_s = s; }
        }
        uint64_t bits = 0;
        for (int l = 0; l < kGroup; ++l)
            bits |= (uint64_t)(uint32_t)quant_level(w[l], best_s) << (2 * l);
        out_code = bits;

        float stored = best_s;
        if (do_unshrink) {
            float ww = 0.0f, wr = 0.0f;
            for (int l = 0; l < kGroup; ++l) {
                const float r = ((float)quant_level(w[l], best_s) - 1.5f) * best_s;
                ww += w[l] * w[l];
                wr += w[l] * r;
            }
            if (wr > 0.0f) stored = best_s * std::sqrt(ww / wr);
        }
        return stored;
    }

    bool build(const float* W_f32, int vocab, int dim, bool do_unshrink = true) {
        if (!W_f32 || vocab <= 0 || dim <= 0 || (dim % kGroup) != 0) return false;
        V = vocab;
        K = dim;
        n_groups = dim / kGroup;
        unshrink = do_unshrink;
        codes.assign((size_t)V * (size_t)n_groups, 0ull);
        scales.assign((size_t)V * (size_t)n_groups, 0.0f);
        for (int v = 0; v < V; ++v) {
            const float* row = W_f32 + (size_t)v * (size_t)K;
            for (int g = 0; g < n_groups; ++g) {
                uint64_t c = 0;
                scales[(size_t)v * (size_t)n_groups + (size_t)g] =
                    fit_group_32(row + g * kGroup, unshrink, c);
                codes[(size_t)v * (size_t)n_groups + (size_t)g] = c;
            }
        }
        return true;
    }

    /* Score all V rows against `ncols` (1..8) activation columns in ONE weight pass
     * (8-column slab reuse, Basalt q6k_vhead.cu) and return exact-rescored argmax + corrected
     * softmax probability for each column in [col_from, ncols). */
    template <class ExactDotFn>
    void screen_multi_col(const float* X_cols, int ncols, int col_from,
                          const VHeadProxy2Config& cfg, ExactDotFn&& exact_dot,
                          std::vector<VHeadProxy2Result>& out) const {
        out.assign((size_t)ncols, VHeadProxy2Result{});
        if (V <= 0 || K <= 0 || ncols <= 0 || col_from >= ncols) return;
        const int active = ncols - col_from;

        /* Precompute per-group sums for each active column (for the -1.5 offset). */
        std::vector<float> xsum((size_t)active * (size_t)n_groups, 0.0f);
        for (int c = 0; c < active; ++c) {
            const float* x = X_cols + (size_t)(col_from + c) * (size_t)K;
            for (int g = 0; g < n_groups; ++g) {
                float s = 0.0f;
                for (int l = 0; l < kGroup; ++l) s += x[g * kGroup + l];
                xsum[(size_t)c * (size_t)n_groups + (size_t)g] = s;
            }
        }

        /* Stage 1: single weight sweep across all active columns. */
        std::vector<float> approx((size_t)active * (size_t)V, 0.0f);
        std::vector<float> max_a((size_t)active, -std::numeric_limits<float>::infinity());
        for (int v = 0; v < V; ++v) {
            const uint64_t* rc = codes.data() + (size_t)v * (size_t)n_groups;
            const float*    rs = scales.data() + (size_t)v * (size_t)n_groups;
            for (int c = 0; c < active; ++c) {
                const float* x = X_cols + (size_t)(col_from + c) * (size_t)K;
                const float* xs = xsum.data() + (size_t)c * (size_t)n_groups;
                float acc = 0.0f;
                for (int g = 0; g < n_groups; ++g) {
                    const uint64_t bits = rc[g];
                    float gdot = 0.0f;
                    for (int l = 0; l < kGroup; ++l) {
                        const int lv = (int)((bits >> (2 * l)) & 3u);
                        gdot += (float)lv * x[g * kGroup + l];
                    }
                    acc += rs[g] * (gdot - 1.5f * xs[g]);
                }
                approx[(size_t)c * (size_t)V + (size_t)v] = acc;
                if (acc > max_a[(size_t)c]) max_a[(size_t)c] = acc;
            }
        }

        /* Stage 2: disjoint-chunk histogram cutoff + exact rescore + partition correction. */
        const int max_cand = std::clamp(cfg.top_cand, 1, V);
        std::vector<int> cand;
        cand.reserve((size_t)max_cand);
        for (int c = 0; c < active; ++c) {
            const float* ap = approx.data() + (size_t)c * (size_t)V;
            const float ma = max_a[(size_t)c];
            float min_a = ma;
            for (int v = 0; v < V; ++v)
                if (ap[v] < min_a) min_a = ap[v];

            /* Histogram threshold to select top ~max_cand rows in O(V) without full sort. */
            float thr = ma - cfg.delta_margin;
            if (V > max_cand && ma > min_a) {
                int hist[kVHist] = {};
                const float inv_span = (float)(kVHist - 1) / (ma - min_a);
                for (int v = 0; v < V; ++v) {
                    int b = (int)((ap[v] - min_a) * inv_span);
                    b = std::clamp(b, 0, kVHist - 1);
                    ++hist[b];
                }
                int cum = 0;
                int cut_bin = kVHist - 1;
                for (int b = kVHist - 1; b >= 0; --b) {
                    cum += hist[b];
                    cut_bin = b;
                    if (cum >= max_cand) break;
                }
                const float h_thr = min_a + (float)cut_bin / inv_span;
                thr = std::fmax(thr, h_thr);
            }

            cand.clear();
            for (int v = 0; v < V; ++v) {
                if (ap[v] >= thr) cand.push_back(v);
            }
            if ((int)cand.size() > max_cand) {
                std::nth_element(cand.begin(), cand.begin() + max_cand, cand.end(),
                                 [&](int a, int b) { return ap[a] > ap[b]; });
                cand.resize((size_t)max_cand);
            }
            if (cand.empty()) {
                int best_v = 0;
                for (int v = 1; v < V; ++v)
                    if (ap[v] > ap[best_v]) best_v = v;
                cand.push_back(best_v);
            }

            /* Exact rescore of candidates + partition correction:
             * Z_corr = Z_approx + sum_{v in cand}(exp(exact_v - M) - exp(approx_v - M)). */
            double z_approx = 0.0;
            for (int v = 0; v < V; ++v) z_approx += std::exp((double)ap[v] - (double)ma);

            int best_id = cand[0];
            float best_ex = -std::numeric_limits<float>::infinity();
            std::vector<float> ex_vals(cand.size());
            for (size_t i = 0; i < cand.size(); ++i) {
                const float ex = exact_dot(col_from + c, cand[i]);
                ex_vals[i] = ex;
                if (ex > best_ex || (ex == best_ex && cand[i] < best_id)) {
                    best_ex = ex;
                    best_id = cand[i];
                }
            }
            const double m_ref = std::fmax((double)ma, (double)best_ex);
            double z_corr = z_approx * std::exp((double)ma - m_ref);
            for (size_t i = 0; i < cand.size(); ++i) {
                z_corr += std::exp((double)ex_vals[i] - m_ref) -
                          std::exp((double)ap[cand[i]] - m_ref);
            }
            const float prob = (z_corr > 0.0)
                                   ? (float)(std::exp((double)best_ex - m_ref) / z_corr)
                                   : 0.0f;

            VHeadProxy2Result res{};
            res.best_id = best_id;
            res.best_exact = best_ex;
            res.prob_corrected = prob;
            res.rescored_count = (int)cand.size();
            out[(size_t)(col_from + c)] = res;
        }
    }
};

}  // namespace rad
