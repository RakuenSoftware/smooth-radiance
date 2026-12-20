/* route_tail_skip.h -- Weight-thresholded cold-only MoE route tail skip (Strata INKLING_TURBO).
 *
 * Extends `--route-tail-skip N` with Strata's measured quality/speed Pareto controls:
 *   - `rank_from`:       first 0-based router rank eligible to drop (e.g. 6 or 7 in top-10; 0 = off)
 *   - `weight_thr`:      only drop an expert whose normalized router weight <= weight_thr (e.g. 0.08)
 *   - `max_drop_weight`: cumulative dropped weight cap per token (0 = uncapped)
 *   - `cold_only`:       when true, only drop experts that are NOT VRAM-resident (removing 25-35%
 *                        of RAM/SSD misses for KL ~2e-3..4e-3 while keeping all free GPU hits)
 *   - `renorm`:          optionally renormalize surviving router weights to preserve sum
 *
 * Works identically on host and device (__host__ __device__ under HIP).
 */
#pragma once

#include <cstdint>

#if defined(__HIPCC__)
#define RAD_RTS_HD __host__ __device__
#else
#define RAD_RTS_HD
#endif

namespace rad {

struct RouteTailSkipConfig {
    int   rank_from       = 0;      /* 0 = disabled; otherwise 0-based rank threshold (1..63) */
    float weight_thr      = 0.08f;  /* drop only if weight <= weight_thr (<= 0 disables weight check) */
    float max_drop_weight = 0.0f;   /* cumulative dropped weight ceiling (0 = unlimited) */
    bool  cold_only       = true;   /* only drop non-VRAM-resident experts */
    bool  renorm          = false;  /* renormalize remaining weights after dropping */
};

/* Apply tail-skip filtering to a single token's sorted top-K routing arrays:
 *   `expert_ids[0..k)`:  expert indices in descending router-weight order (dropped set to -1)
 *   `weights[0..k)`:     positive router weights in descending order (dropped set to 0.0f)
 *   `is_resident[0..k)`: optional residency flags (1 = in VRAM, 0 = host/SSD); nullptr treats all as cold.
 * Returns the number of dropped experts. Always preserves at least rank 0 (the top-1 expert). */
RAD_RTS_HD inline int apply_route_tail_skip(int32_t* expert_ids, float* weights,
                                            const uint8_t* is_resident, int k,
                                            const RouteTailSkipConfig& cfg) {
    if (!expert_ids || !weights || k <= 1 || cfg.rank_from <= 0 || cfg.rank_from >= k) return 0;

    float orig_sum = 0.0f;
    for (int i = 0; i < k; ++i) orig_sum += weights[i];

    int dropped = 0;
    float dropped_w = 0.0f;
    for (int i = cfg.rank_from; i < k; ++i) {
        if (expert_ids[i] < 0) continue;
        if (cfg.cold_only && is_resident && is_resident[i] != 0) continue;
        const float w = weights[i];
        if (cfg.weight_thr > 0.0f && w > cfg.weight_thr) continue;
        if (cfg.max_drop_weight > 0.0f && (dropped_w + w) > cfg.max_drop_weight) continue;
        expert_ids[i] = -1;
        weights[i] = 0.0f;
        dropped_w += w;
        ++dropped;
    }

    if (dropped > 0 && cfg.renorm && orig_sum > 0.0f) {
        const float rem = orig_sum - dropped_w;
        if (rem > 1e-12f) {
            const float scale = orig_sum / rem;
            for (int i = 0; i < k; ++i) {
                if (expert_ids[i] >= 0) weights[i] *= scale;
            }
        }
    }
    return dropped;
}

}  /* namespace rad */

#undef RAD_RTS_HD
