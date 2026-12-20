/* spec_planner.h -- Speculative decoding & batch shaping planners:
 *   1. DraftRegimeSwitcher: auto drafted-vs-plain tok/ms switcher with exponential pause backoff
 *      (16..256 rounds) + may_verify(chance, j, n) upper-bound early stop (Basalt draft_policy.cpp)
 *   2. ThermalCostLearner: separates fresh vs thermally-settled (late) GPU step costs, rejects
 *      disturbed calibration runs, builds monotonic trimmed-mean curves (Strata draft_policy.cpp)
 *   3. Dinkelbach multi-lane batch draft planner maximizing E[tokens]/ms with group_ms &
 *      HIP graph capture_ms amortization (Strata split/src/batch_plan.hpp)
 *   4. GroupPolicy micro-group bandit, batch_fair_shares, split_pipeline_groups LPT 2-card balancer
 *      (Basalt src/program/serve/batch_plan.hpp)
 *   5. Support-invariant Gumbel-Max speculative coupling & exact logits tail-mass sink
 *      (Strata sampler.cu & tree_verify_kernels.cu) + round-robin chunk-striped draft vocab
 */
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <numeric>
#include <vector>

namespace rad::spec {

/* ================================================================== 1. DraftRegimeSwitcher */
struct DraftRegimeSwitcher {
    double ema_draft_tok_ms = 0.0;
    double ema_plain_tok_ms = 0.0;
    double alpha            = 0.2;
    int    pause_rem        = 0;
    int    backoff          = 16;
    static constexpr int kMinBackoff = 16;
    static constexpr int kMaxBackoff = 256;

    bool should_draft() {
        if (pause_rem > 0) {
            --pause_rem;
            return false;
        }
        return true;
    }

    void observe_round(bool drafted, int emitted_tokens, double elapsed_ms) {
        if (emitted_tokens <= 0 || !(elapsed_ms > 0.0)) return;
        const double rate = (double)emitted_tokens / elapsed_ms;
        if (drafted) {
            ema_draft_tok_ms = (ema_draft_tok_ms <= 0.0)
                                   ? rate
                                   : (1.0 - alpha) * ema_draft_tok_ms + alpha * rate;
            if (ema_plain_tok_ms > 0.0) {
                if (ema_draft_tok_ms < ema_plain_tok_ms * 0.97) {
                    pause_rem = backoff;
                    backoff = std::min(kMaxBackoff, backoff * 2);
                } else if (ema_draft_tok_ms > ema_plain_tok_ms * 1.03) {
                    backoff = kMinBackoff;
                }
            }
        } else {
            ema_plain_tok_ms = (ema_plain_tok_ms <= 0.0)
                                   ? rate
                                   : (1.0 - alpha) * ema_plain_tok_ms + alpha * rate;
        }
    }

    /* Upper-bound early stop for serial MTP/DFly chain (Basalt may_verify):
     * Given current step acceptance `chance`, remaining drafts after j using `best_rate`,
     * and marginal cost ratio `marginal_cost_tokens`, returns false when drafting further cannot
     * earn its verify slot even under optimistic future acceptance. */
    static inline bool may_verify(double cur_chance, double best_rate, int j, int max_n,
                                  double marginal_cost_tokens) {
        if (j < 0 || j >= max_n) return false;
        double expected_extra = 0.0;
        double prod = std::clamp(cur_chance, 0.0, 1.0);
        const double r = std::clamp(best_rate, 0.0, 1.0);
        for (int k = j; k < max_n; ++k) {
            expected_extra += prod;
            prod *= r;
        }
        return expected_extra > marginal_cost_tokens;
    }
};

/* ================================================================== 2. ThermalCostLearner */
struct ThermalCostLearner {
    double fresh_cutoff_s = 20.0;   /* busy_age <= 20 s = fresh boost clocks */
    double state_tol      = 0.06;   /* >6% shift separates late steady-state curve */

    std::vector<double> fresh_ms;
    std::vector<double> late_ms;

    void observe(double elapsed_ms, double busy_age_s) {
        if (!(elapsed_ms > 0.0)) return;
        auto& dst = (busy_age_s <= fresh_cutoff_s) ? fresh_ms : late_ms;
        if (dst.size() >= 256) dst.erase(dst.begin());
        dst.push_back(elapsed_ms);
    }

    static double trimmed_mean(std::vector<double> v) {
        if (v.empty()) return 0.0;
        std::sort(v.begin(), v.end());
        const size_t n = v.size();
        const double med = v[n / 2];
        /* Reject >2x median outlier spikes (e.g. OS preemption / GC stall). */
        std::vector<double> clean;
        clean.reserve(n);
        for (double x : v)
            if (x <= 2.0 * med) clean.push_back(x);
        if (clean.empty()) clean = std::move(v);
        const size_t trim = clean.size() / 5;
        double sum = 0.0;
        size_t cnt = 0;
        for (size_t i = trim; i + trim < clean.size(); ++i) { sum += clean[i]; ++cnt; }
        return cnt > 0 ? (sum / (double)cnt) : clean[clean.size() / 2];
    }

    double estimate_ms(double busy_age_s) const {
        const double f = trimmed_mean(fresh_ms);
        const double l = trimmed_mean(late_ms);
        if (l > 0.0 && f > 0.0) {
            if (busy_age_s > fresh_cutoff_s && std::fabs(l - f) / f > state_tol) return l;
            return (busy_age_s > fresh_cutoff_s) ? 0.5 * (f + l) : f;
        }
        return (busy_age_s > fresh_cutoff_s && l > 0.0) ? l : (f > 0.0 ? f : l);
    }
};

/* ================================================================== 3. Dinkelbach Batch Planner */
struct LaneDraftGain {
    /* gain[r] = expected accepted tokens (including bonus token) when allocating r rows (r >= 1). */
    std::vector<double> gain;
};

struct BatchDraftCost {
    double base_ms    = 2.0;    /* fixed per-step overhead */
    double per_row_ms = 0.12;   /* incremental verify cost per row */
    double group_ms   = 0.8;    /* penalty per extra distinct row count */
    double capture_ms = 9.0;    /* amortized penalty for uncaptured HIP graph shape */
};

/* Dinkelbach fractional-programming DP (Strata split/src/batch_plan.hpp:23-197):
 * Finds per-lane row allocations `rows[i] in [1..max_r]` maximizing
 *   (sum_i gain_i(rows[i])) / (base_ms + per_row_ms * sum_i rows[i])
 * in ~4 Dinkelbach iterations. */
inline std::vector<int> dinkelbach_plan_rows(const std::vector<LaneDraftGain>& lanes,
                                             const BatchDraftCost& cost) {
    const size_t L = lanes.size();
    std::vector<int> rows(L, 1);
    if (L == 0) return rows;

    double lambda = 0.0;
    for (int iter = 0; iter < 8; ++iter) {
        double num = 0.0;
        int tot_rows = 0;
        for (size_t i = 0; i < L; ++i) {
            const auto& g = lanes[i].gain;
            const int max_r = (int)g.size() - 1;
            int best_r = 1;
            double best_val = -std::numeric_limits<double>::infinity();
            for (int r = 1; r <= std::max(1, max_r); ++r) {
                const double gr = (r < (int)g.size()) ? g[(size_t)r] : 1.0;
                const double val = gr - lambda * cost.per_row_ms * (double)r;
                if (val > best_val) { best_val = val; best_r = r; }
            }
            rows[i] = best_r;
            num += (best_r < (int)g.size()) ? g[(size_t)best_r] : 1.0;
            tot_rows += best_r;
        }
        const double den = cost.base_ms + cost.per_row_ms * (double)tot_rows;
        const double next_lambda = num / std::max(1e-6, den);
        if (std::fabs(next_lambda - lambda) < 1e-6) break;
        lambda = next_lambda;
    }
    return rows;
}

/* Compare candidate plan against uniform plan and already-captured graph shapes (`held`),
 * charging `group_ms` for extra distinct row counts and `capture_ms` for uncaptured shapes. */
inline double score_batch_plan(const std::vector<LaneDraftGain>& lanes,
                               const std::vector<int>& rows,
                               const BatchDraftCost& cost,
                               bool already_captured) {
    if (lanes.empty() || lanes.size() != rows.size()) return 0.0;
    double num = 0.0;
    int tot_rows = 0;
    std::vector<int> uniq = rows;
    std::sort(uniq.begin(), uniq.end());
    uniq.erase(std::unique(uniq.begin(), uniq.end()), uniq.end());
    for (size_t i = 0; i < lanes.size(); ++i) {
        const int r = rows[i];
        num += (r >= 0 && r < (int)lanes[i].gain.size()) ? lanes[i].gain[(size_t)r] : 1.0;
        tot_rows += r;
    }
    const int extra_groups = std::max(0, (int)uniq.size() - 1);
    const double den = cost.base_ms + cost.per_row_ms * (double)tot_rows +
                       cost.group_ms * (double)extra_groups +
                       (already_captured ? 0.0 : cost.capture_ms);
    return num / std::max(1e-6, den);
}

/* ================================================================== 4. GroupPolicy & 2-Card LPT */
/* Max-min fair row-budget distribution across lanes (Basalt batch_fair_shares). */
inline std::vector<int> batch_fair_shares(const std::vector<int>& wants, int budget) {
    const size_t n = wants.size();
    std::vector<int> out(n, 0);
    if (n == 0 || budget <= 0) return out;
    int rem = budget;
    while (rem > 0) {
        int active = 0;
        for (size_t i = 0; i < n; ++i)
            if (out[i] < wants[i]) ++active;
        if (active == 0) break;
        const int share = std::max(1, rem / active);
        for (size_t i = 0; i < n && rem > 0; ++i) {
            if (out[i] < wants[i]) {
                const int give = std::min({ share, wants[i] - out[i], rem });
                out[i] += give;
                rem -= give;
            }
        }
    }
    return out;
}

/* LPT 2-group microbatch balancer for pipelined 2-GPU layer splits (Basalt split_pipeline_groups):
 * Partitions requests with weights `work[i]` into 2 balanced microbatches so card 0 and card 1
 * stay simultaneously busy across dual RX 7900 XTX pipeline stages. */
inline std::pair<std::vector<int>, std::vector<int>> split_pipeline_groups(
    const std::vector<int>& work) {
    std::vector<int> idx(work.size());
    std::iota(idx.begin(), idx.end(), 0);
    std::sort(idx.begin(), idx.end(), [&](int a, int b) {
        return work[(size_t)a] != work[(size_t)b] ? work[(size_t)a] > work[(size_t)b] : a < b;
    });
    std::vector<int> g0, g1;
    int64_t sum0 = 0, sum1 = 0;
    for (int id : idx) {
        if (sum0 <= sum1) { g0.push_back(id); sum0 += work[(size_t)id]; }
        else              { g1.push_back(id); sum1 += work[(size_t)id]; }
    }
    return { g0, g1 };
}

/* ================================================================== 5. Gumbel-Max & Tail Sink */
/* Deterministic splitmix64 uniform in (0, 1) keyed strictly on (seed, step, token_id). */
inline double gumbel_uniform_01(uint64_t seed, uint64_t step, uint32_t token_id) {
    uint64_t z = seed ^ (step * 0x9E3779B97F4A7C15ull) ^ ((uint64_t)token_id * 0xBF58476D1CE4E5B9ull);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    z = z ^ (z >> 31);
    /* Map to (2^-53, 1.0) so -log(u) is strictly finite and positive. */
    const double u = ((double)(z >> 11) + 0.5) * (1.0 / 9007199254740992.0);
    return u;
}

/* Support-invariant Gumbel-Max sampling (Strata sampler.cu:67-80):
 * argmax_i (log(p_i) - log(-log(u(seed, step, id_i)))) == argmax_i (p_i / -log(u_i)).
 * Because u depends ONLY on token_id (not candidate list position), drafter and target
 * shortlists of different sizes remain mathematically coupled! */
inline int32_t gumbel_max_sample(const int32_t* ids, const float* probs, int n,
                                 uint64_t seed, uint64_t step) {
    if (!ids || !probs || n <= 0) return -1;
    int32_t best_id = ids[0];
    double best_score = -std::numeric_limits<double>::infinity();
    for (int i = 0; i < n; ++i) {
        if (!(probs[i] > 0.0f)) continue;
        const double u = gumbel_uniform_01(seed, step, (uint32_t)ids[i]);
        const double exp1 = -std::log(u);
        const double score = (double)probs[i] / std::max(1e-30, exp1);
        if (score > best_score || (score == best_score && ids[i] < best_id)) {
            best_score = score;
            best_id = ids[i];
        }
    }
    return best_id;
}

/* Exact logits tail-mass sink (Strata tree_verify_kernels.cu:56-163):
 * Prevents top-K draft tree probabilities from inflating when significant probability mass lies
 * outside top-K ("out-of-top16 chimeras"). Scales top-K child probs by z_top / (z_top + z_tail). */
inline float compute_top_k_in_mass_ratio(const float* all_logits, int n_vocab,
                                         const int32_t* top_ids, int k) {
    if (!all_logits || n_vocab <= 0 || !top_ids || k <= 0) return 0.0f;
    float mx = all_logits[0];
    for (int i = 1; i < n_vocab; ++i)
        if (all_logits[i] > mx) mx = all_logits[i];
    double z_all = 0.0;
    for (int i = 0; i < n_vocab; ++i) z_all += std::exp((double)all_logits[i] - (double)mx);
    double z_top = 0.0;
    for (int i = 0; i < k; ++i) {
        if (top_ids[i] >= 0 && top_ids[i] < n_vocab)
            z_top += std::exp((double)all_logits[top_ids[i]] - (double)mx);
    }
    if (!(z_all > 0.0)) return 0.0f;
    return (float)std::clamp(z_top / z_all, 0.0, 1.0);
}

/* Round-robin chunk-striped draft vocabulary permutation (Basalt draft_vocab.cpp:87-99):
 * Distributes frequency-ranked draft vocab IDs evenly across `n_chunks` GPU workgroup chunks
 * so hot tokens never cluster in chunk 0. */
inline std::vector<int32_t> stripe_draft_vocab(const std::vector<int32_t>& ranked_ids,
                                               int n_chunks) {
    const size_t n = ranked_ids.size();
    if (n == 0 || n_chunks <= 1) return ranked_ids;
    std::vector<std::vector<int32_t>> buckets((size_t)n_chunks);
    for (size_t i = 0; i < n; ++i) buckets[i % (size_t)n_chunks].push_back(ranked_ids[i]);
    std::vector<int32_t> out;
    out.reserve(n);
    for (const auto& b : buckets) out.insert(out.end(), b.begin(), b.end());
    return out;
}

}  // namespace rad::spec
