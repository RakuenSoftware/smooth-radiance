/* spec_p1_controller.h -- Zero-probe speculative wake-up via ordinary-round target p_top1,
 * stale-tail prefix inheritance for block drafters (DFlash2/DSpark), concave-chord O(B) route
 * pruning, and 16-feature non-negative ridge regression cost model with EWMA residual correction
 * (ported from Neroued/ninfer src/models/common/speculative/{controller,cost_model,calibration}.cpp,
 *  Apache-2.0).
 */
#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <vector>

namespace rad::spec {

/* Safe logit/sigmoid helpers clamped to [1e-4, 1 - 1e-4]. */
inline float safe_logit(float p) {
    const float c = std::clamp(p, 1e-4f, 1.0f - 1e-4f);
    return std::log(c / (1.0f - c));
}

inline float safe_sigmoid(float x) {
    if (x >= 0.0f) {
        const float z = std::exp(-x);
        return 1.0f / (1.0f + z);
    }
    const float z = std::exp(x);
    return z / (1.0f + z);
}

/* Per-sequence adaptive acceptance tracker with:
 *   1. Zero-probe bypass wake-up via ordinary-round target p_top1 (no blind backoff pauses!)
 *   2. Stale-tail prefix inheritance (prevents permanent starvation of deeper K=7 block drafts) */
struct SpecP1Tracker {
    static constexpr int   kMaxDepth        = 16;
    static constexpr float kPriorMean       = 0.55f;
    static constexpr float kWakeDecay       = 0.85f;
    static constexpr float kStaleTailDecay  = 0.92f;
    static constexpr float kForget          = 0.85f;

    std::array<float, kMaxDepth> attempts{};
    std::array<float, kMaxDepth> accepts{};
    std::array<float, kMaxDepth> log_odds_bias{};
    int depth = 7;

    void reset(int max_depth = 7) {
        depth = std::clamp(max_depth, 1, kMaxDepth);
        attempts.fill(0.0f);
        accepts.fill(0.0f);
        log_odds_bias.fill(0.0f);
    }

    /* Observe a drafted round where `proposed` tokens were proposed and `accepted` matched. */
    void observe_draft_round(int proposed, int accepted) {
        const int p = std::clamp(proposed, 0, depth);
        const int a = std::clamp(accepted, 0, p);
        for (int j = 0; j < p; ++j) {
            attempts[(size_t)j] = attempts[(size_t)j] * kForget + 1.0f;
            accepts[(size_t)j]  = accepts[(size_t)j] * kForget + (j < a ? 1.0f : 0.0f);
            log_odds_bias[(size_t)j] *= 0.5f;  /* real evidence supersedes ordinary-round wake bias */
        }
    }

    /* Zero-probe wake-up on ordinary (W=1) plain decode steps (NInfer controller.cpp:515-569):
     * Uses target full-vocab p_top1 (free from sampling) to shift draft log-odds immediately
     * when the sequence enters a low-entropy regime (code/JSON/copy-edit). */
    void observe_ordinary_round(float target_p_top1) {
        const float emp0 = (attempts[0] + 2.0f * kPriorMean) / (attempts[0] + 2.0f);
        const float emp0_rate = (accepts[0] + 2.0f * kPriorMean) / (attempts[0] + 2.0f);
        (void)emp0;
        const float delta = 0.5f * (safe_logit(target_p_top1) - safe_logit(emp0_rate));
        float w = 1.0f;
        for (int j = 0; j < depth; ++j) {
            log_odds_bias[(size_t)j] = std::clamp(log_odds_bias[(size_t)j] * 0.5f + delta * w,
                                                  -4.0f, 4.0f);
            w *= kWakeDecay;
        }
    }

    /* Predict conditional survival probability at depth `j` with stale-tail prefix inheritance
     * (NInfer controller.cpp:544-559): untested deeper positions (attempts < 0.5) inherit decaying
     * log-odds (0.92 toward prior) from verified earlier positions whenever prev > kPriorMean. */
    float predict_conditional_survival(int j) const {
        if (j < 0 || j >= depth) return 0.0f;
        const float prior_lo = safe_logit(kPriorMean);
        float prev_lo = prior_lo;
        for (int i = 0; i <= j; ++i) {
            float lo;
            if (attempts[(size_t)i] >= 0.5f) {
                const float rate = (accepts[(size_t)i] + 1.0f * kPriorMean) /
                                   (attempts[(size_t)i] + 1.0f);
                lo = safe_logit(rate) + log_odds_bias[(size_t)i];
            } else if (i > 0 && prev_lo > prior_lo) {
                /* Stale-tail inheritance: decay excess log-odds toward prior by 0.92 per step. */
                lo = prior_lo + kStaleTailDecay * (prev_lo - prior_lo) + log_odds_bias[(size_t)i];
            } else {
                lo = prior_lo + log_odds_bias[(size_t)i];
            }
            prev_lo = lo;
        }
        return safe_sigmoid(prev_lo);
    }

    /* Expected emitted tokens (1 bonus + sum_k prod_{j<=k} p_j) for verifying `width` drafts. */
    float expected_tokens(int width) const {
        const int w = std::clamp(width, 0, depth);
        float total = 1.0f;
        float surv = 1.0f;
        for (int j = 0; j < w; ++j) {
            surv *= predict_conditional_survival(j);
            total += surv;
        }
        return total;
    }
};

/* Concave-chord upper-bound route pruning (NInfer controller.cpp:259-290):
 * Given a concave MoE unique-expert cost function c(R) where R is total verified rows,
 * checks in O(1) whether candidate (rows, max_gain) can possibly beat `best_tok_per_ms` using the
 * chord lower bound on cost between `base_rows` and `max_rows`. */
inline bool concave_chord_can_beat(int rows, int base_rows, int max_rows,
                                   double cost_at_base, double cost_at_max,
                                   double max_possible_gain, double best_tok_per_ms) {
    if (rows <= base_rows) return (max_possible_gain / std::max(1e-6, cost_at_base)) > best_tok_per_ms;
    const double t = (max_rows > base_rows)
                         ? std::clamp((double)(rows - base_rows) / (double)(max_rows - base_rows), 0.0, 1.0)
                         : 1.0;
    /* By concavity, c(rows) >= (1 - t) * c(base) + t * c(max), so chord gives valid lower bound! */
    const double cost_lb = (1.0 - t) * cost_at_base + t * cost_at_max;
    return (max_possible_gain / std::max(1e-6, cost_lb)) > best_tok_per_ms;
}

/* 16-feature non-negative ridge regression cost model with 400-sweep coordinate descent on
 * RMS-normalized Gram matrix + per-cell EWMA residual correction (NInfer cost_model.cpp:94-245). */
struct NonNegRidgeCostModel {
    static constexpr int kFeat = 16;

    std::array<double, kFeat> weights{};
    std::array<double, kFeat> feat_rms{};
    double ridge_lambda = 1e-3;
    bool fitted = false;

    /* Per-cell EWMA residual correction (prior weight 3.0, clamped [0.5, 2.0]). */
    struct ResidualCell {
        double ratio_num = 3.0;
        double ratio_den = 3.0;
        double factor() const { return std::clamp(ratio_num / std::max(1e-6, ratio_den), 0.5, 2.0); }
        void observe(double actual_ms, double pred_ms) {
            if (!(actual_ms > 0.0) || !(pred_ms > 0.0)) return;
            const double r = std::clamp(actual_ms / pred_ms, 0.5, 2.0);
            ratio_num = ratio_num * 0.85 + r;
            ratio_den = ratio_den * 0.85 + 1.0;
        }
    };

    /* Fit non-negative ridge weights w >= 0 minimizing sum_i (w . x_i - y_i)^2 + lambda ||w||^2. */
    bool fit(const std::vector<std::array<double, kFeat>>& X, const std::vector<double>& y,
             int sweeps = 400) {
        const size_t N = std::min(X.size(), y.size());
        if (N == 0) return false;
        feat_rms.fill(0.0);
        for (size_t i = 0; i < N; ++i)
            for (int f = 0; f < kFeat; ++f) feat_rms[(size_t)f] += X[i][(size_t)f] * X[i][(size_t)f];
        for (int f = 0; f < kFeat; ++f) {
            feat_rms[(size_t)f] = std::sqrt(feat_rms[(size_t)f] / (double)N);
            if (!(feat_rms[(size_t)f] > 1e-12)) feat_rms[(size_t)f] = 1.0;
        }

        double G[kFeat][kFeat] = {};
        double rhs[kFeat] = {};
        for (size_t i = 0; i < N; ++i) {
            double xn[kFeat];
            for (int f = 0; f < kFeat; ++f) xn[f] = X[i][(size_t)f] / feat_rms[(size_t)f];
            for (int a = 0; a < kFeat; ++a) {
                rhs[a] += xn[a] * y[i];
                for (int b = 0; b < kFeat; ++b) G[a][b] += xn[a] * xn[b];
            }
        }
        for (int f = 0; f < kFeat; ++f) G[f][f] += ridge_lambda * (double)N;

        double wn[kFeat] = {};
        for (int sw = 0; sw < sweeps; ++sw) {
            for (int a = 0; a < kFeat; ++a) {
                double dot = rhs[a];
                for (int b = 0; b < kFeat; ++b)
                    if (b != a) dot -= G[a][b] * wn[b];
                wn[a] = (G[a][a] > 1e-12) ? std::max(0.0, dot / G[a][a]) : 0.0;
            }
        }
        for (int f = 0; f < kFeat; ++f) weights[(size_t)f] = wn[f] / feat_rms[(size_t)f];
        fitted = true;
        return true;
    }

    double predict_ms(const std::array<double, kFeat>& x, const ResidualCell* cell = nullptr) const {
        double s = 0.0;
        for (int f = 0; f < kFeat; ++f) s += weights[(size_t)f] * x[(size_t)f];
        if (cell) s *= cell->factor();
        return std::max(0.0, s);
    }
};

/* Startup COW corner probe plan (NInfer calibration.cpp:98-149):
 * Generates compact (context_len, batch_size, draft_width) calibration corners to fit the
 * 16-feature cost model on any unseen GPU / dual-GPU hardware in < 200 ms at startup. */
struct CalibrationCorner {
    int ctx_len;
    int batch_size;
    int draft_width;
};

inline std::vector<CalibrationCorner> build_cow_calibration_corners(int max_batch, int max_width) {
    std::vector<CalibrationCorner> out;
    const int ctxs[2] = { 64, 2112 };
    std::vector<int> batches = { 1 };
    if (max_batch >= 2) batches.push_back(2);
    if (max_batch >= 4) batches.push_back(4);
    if (max_batch > 4)  batches.push_back(max_batch);
    std::vector<int> widths = { 0 };
    if (max_width >= 1) widths.push_back(1);
    if (max_width >= 4) widths.push_back(4);
    if (max_width > 4)  widths.push_back(max_width);
    for (int c : ctxs)
        for (int b : batches)
            for (int w : widths)
                out.push_back({ c, b, w });
    return out;
}

}  // namespace rad::spec
