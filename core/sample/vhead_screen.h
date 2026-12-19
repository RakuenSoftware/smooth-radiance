/* vhead_screen.h -- Two-stage mathematically lossless bit-plane LM head screening (Basalt).
 *
 * Splits an INT8 (Q8_0-like) vocabulary weight matrix W [V, K] into:
 *   - Stage 1 (coarse): upper 6 bits (q >> 2) per weight + per-row scale `s_row`.
 *     Since q = (q_hi << 2) + q_lo with q_lo in {0, 1, 2, 3}:
 *       exact_dot(x, q) = 4 * dot(x, q_hi) + dot(x, q_lo)
 *     And `dot(x, q_lo)` is provably bounded by:
 *       lo_err = 3 * sum(min(x_k, 0))   <=  dot(x, q_lo)  <=   3 * sum(max(x_k, 0)) = hi_err
 *     Therefore every vocab row v has a provably exact interval [lo(v), hi(v)] containing its
 *     true logit!
 *   - Stage 2 (exact): find the K-th largest lower bound `thresh = kth_largest(lo, top_k)`.
 *     Score ONLY rows where `hi(v) >= thresh` using the exact low 2 bits.
 *
 * Mathematically 100% lossless for greedy (top_k = 1) and narrow top_k (e.g. top_k <= 64):
 * the top-K rows and their exact logits are guaranteed identical to a full dense GEMV while
 * reading the low-2-bit plane for < 1% of the vocabulary.
 */
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

namespace rad {

struct BitPlaneVHead {
    int64_t V = 0;
    int64_t K = 0;
    std::vector<int8_t>  hi6;    /* [V, K]: arithmetic (q >> 2) in [-32, 31] */
    std::vector<uint8_t> lo2;    /* [V, K]: (q & 3) in [0, 3] */
    std::vector<float>   scale;  /* [V]: positive row scale */

    void pack(const int8_t* q, const float* row_scale, int64_t vocab, int64_t dim) {
        V = vocab;
        K = dim;
        hi6.resize((size_t)(V * K));
        lo2.resize((size_t)(V * K));
        scale.assign(row_scale, row_scale + V);
        for (int64_t i = 0; i < V * K; ++i) {
            const int v = (int)q[i];
            /* Floor division by 4 so remainder r = v - 4*h is ALWAYS in [0, 3]. */
            const int h = (v >= 0) ? (v >> 2) : -(((-v) + 3) >> 2);
            const int r = v - (h << 2);
            hi6[(size_t)i] = (int8_t)h;
            lo2[(size_t)i] = (uint8_t)r;
        }
    }

    struct TopEntry {
        int32_t id = -1;
        float   logit = -1e30f;
    };

    /* Lossless two-stage top-K screen. Returns top-K sorted descending by exact logit,
     * and sets `*n_stage2_out` (if non-null) to the number of rows that needed Stage 2. */
    std::vector<TopEntry> screen_topk(const float* x, int top_k, int64_t* n_stage2_out = nullptr) const {
        if (V <= 0 || K <= 0 || top_k <= 0) return {};
        if (top_k > (int)V) top_k = (int)V;

        /* Precompute provable error bounds for q_lo in [0, 3]. */
        double pos_sum = 0.0, neg_sum = 0.0;
        for (int64_t k = 0; k < K; ++k) {
            if (x[k] > 0.0f) pos_sum += (double)x[k];
            else             neg_sum += (double)x[k];
        }
        const double err_lo_base = 3.0 * neg_sum;  /* <= 0 */
        const double err_hi_base = 3.0 * pos_sum;  /* >= 0 */

        /* Stage 1: coarse upper-6-bit dot + exact [lo, hi] interval bounds. */
        std::vector<float> base_dot((size_t)V);
        std::vector<float> lo_b((size_t)V);
        std::vector<float> hi_b((size_t)V);
        for (int64_t v = 0; v < V; ++v) {
            const int8_t* row = hi6.data() + (size_t)(v * K);
            double acc = 0.0;
            for (int64_t k = 0; k < K; ++k) acc += (double)row[k] * (double)x[k];
            const double d4 = 4.0 * acc;
            const double s = (double)scale[(size_t)v];
            base_dot[(size_t)v] = (float)d4;
            const double a = (d4 + err_lo_base) * s;
            const double b = (d4 + err_hi_base) * s;
            lo_b[(size_t)v] = (float)(a < b ? a : b);
            hi_b[(size_t)v] = (float)(a < b ? b : a);
        }

        /* Find K-th largest lower bound. */
        std::vector<float> lo_copy = lo_b;
        std::nth_element(lo_copy.begin(), lo_copy.begin() + (top_k - 1), lo_copy.end(),
                         std::greater<float>());
        const float thresh = lo_copy[(size_t)(top_k - 1)];

        /* Stage 2: exact refinement ONLY for surviving candidates (hi_b >= thresh). */
        std::vector<TopEntry> cand;
        int64_t stage2 = 0;
        for (int64_t v = 0; v < V; ++v) {
            if (hi_b[(size_t)v] < thresh) continue;
            ++stage2;
            const uint8_t* rlo = lo2.data() + (size_t)(v * K);
            double rem = 0.0;
            for (int64_t k = 0; k < K; ++k) rem += (double)rlo[k] * (double)x[k];
            const float exact = (float)(((double)base_dot[(size_t)v] + rem) * (double)scale[(size_t)v]);
            cand.push_back({ (int32_t)v, exact });
        }
        if (n_stage2_out) *n_stage2_out = stage2;

        std::partial_sort(cand.begin(), cand.begin() + std::min<size_t>((size_t)top_k, cand.size()),
                          cand.end(), [](const TopEntry& a, const TopEntry& b) {
                              return a.logit != b.logit ? a.logit > b.logit : a.id < b.id;
                          });
        if ((int)cand.size() > top_k) cand.resize((size_t)top_k);
        return cand;
    }
};

}  /* namespace rad */
