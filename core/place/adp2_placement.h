/* adp2_placement.h -- Attention Data Parallelism (ADP2) for dual-GPU MLA (e.g. 2x RX 7900 XTX):
 *   - Assigns each request an attention owner rank so each GPU stores ONLY its owned requests'
 *     MLA latent + Kpool indexer histories (doubling effective MLA KV capacity across 2 cards)
 *   - Load-balanced prefix-aware placement (`order_placements`): accepts any rank within 1.5x of
 *     minimum peak token load (2 * peak <= 3 * min_peak), breaking ties by local prefix cache hits
 *   - Owner-grouped `(P, L)` batch compaction keeping global rows packed in `[0, P)` and local
 *     owned MLA rows packed in `[0, L)` without enumerating owner vectors in the graph catalog
 * (ported from Neroued/ninfer src/runtime/engine/context_cache/placement_policy.cpp &
 *  docs/maintainer/glm5next-model.md, Apache-2.0).
 */
#pragma once

#include <algorithm>
#include <cstdint>
#include <limits>
#include <vector>

namespace rad::adp2 {

struct RankLoadState {
    int     rank            = 0;
    int64_t active_tokens   = 0;   /* current owned KV tokens on this rank */
    int64_t local_hit_toks  = 0;   /* prefix cache hit tokens for incoming request on this rank */
    int64_t free_kv_tokens  = 0;
};

/* Choose best attention owner rank for an incoming request (NInfer placement_policy.cpp:50-65):
 *   1. Filter to ranks with enough free KV capacity.
 *   2. Compute `min_peak = min_r (active_tokens[r] + req_tokens)`.
 *   3. Accept ranks within 1.5x of min_peak (`2 * peak <= 3 * min_peak`), breaking ties by
 *      highest local prefix cache hit tokens, then lowest peak load, then lowest rank id. */
inline int choose_adp_owner_rank(const std::vector<RankLoadState>& ranks, int64_t req_tokens) {
    if (ranks.empty()) return -1;
    int64_t min_peak = std::numeric_limits<int64_t>::max();
    bool any_fit = false;
    for (const auto& r : ranks) {
        if (r.free_kv_tokens < req_tokens) continue;
        any_fit = true;
        min_peak = std::min(min_peak, r.active_tokens + req_tokens);
    }
    if (!any_fit) return -1;

    int best_rank = -1;
    int64_t best_hit = -1;
    int64_t best_peak = std::numeric_limits<int64_t>::max();
    for (const auto& r : ranks) {
        if (r.free_kv_tokens < req_tokens) continue;
        const int64_t peak = r.active_tokens + req_tokens;
        if (peak * 2 > min_peak * 3) continue;  /* > 1.5x load imbalance rejected */
        if (best_rank < 0 ||
            r.local_hit_toks > best_hit ||
            (r.local_hit_toks == best_hit && peak < best_peak) ||
            (r.local_hit_toks == best_hit && peak == best_peak && r.rank < best_rank)) {
            best_rank = r.rank;
            best_hit = r.local_hit_toks;
            best_peak = peak;
        }
    }
    return best_rank;
}

/* Owner-grouped (P, L) batch compaction for TP2+ADP2:
 * Stably groups requests by owner rank (rank 0 first, rank 1 second) so:
 *   - Global packed batch height P = total rows (never 2*L)
 *   - Local MLA batch height L = max(rows_rank0, rows_rank1)
 *   - Graph catalog only needs feasible (P, L) pairs! */
struct AdpBatchSlot {
    uint64_t req_id = 0;
    int      owner_rank = 0;
    int      rows = 1;
};

struct AdpGroupedBatch {
    std::vector<AdpBatchSlot> ordered;
    int global_P = 0;
    int local_L  = 0;
    int rank0_rows = 0;
    int rank1_rows = 0;
};

inline AdpGroupedBatch pack_adp2_batch(const std::vector<AdpBatchSlot>& slots) {
    AdpGroupedBatch out{};
    out.ordered = slots;
    std::stable_sort(out.ordered.begin(), out.ordered.end(),
                     [](const AdpBatchSlot& a, const AdpBatchSlot& b) {
                         return a.owner_rank < b.owner_rank;
                     });
    for (const auto& s : out.ordered) {
        out.global_P += s.rows;
        if (s.owner_rank == 0) out.rank0_rows += s.rows;
        else                   out.rank1_rows += s.rows;
    }
    out.local_L = std::max(out.rank0_rows, out.rank1_rows);
    return out;
}

}  // namespace rad::adp2
