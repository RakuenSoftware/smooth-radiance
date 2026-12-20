/* xprefetch_dedup.h -- Foresight in-flight DMA deduplication & mover hold/unhold state machine
 * (Strata foresight_swap.hpp).
 *
 * Complements `core/runtime/xprefetch.h` with a small per-layer VRAM swap ring that accepts BOTH
 * router-lookahead predictions (`predict`) and recent misses (`note_miss`):
 *   - `take()` returns a landed slot immediately, OR—when `wait_inflight` is enabled and a DMA
 *     for `(layer, expert)` is already in flight—returns the in-flight slot + event handle so the
 *     caller synchronizes that copy instead of streaming duplicate bytes over PCIe zero-copy.
 *   - A slot is reusable only after `depth` more verify windows have retired (`completed >=
 *     last_ref + depth`), preventing overwrites while in-flight passes still reference it.
 *   - `hold(layer, expert)` / `unhold()` synchronizes with the adaptive mover (`core/place/mover.cpp`)
 *     so a prefetch copy never races against host-slot compaction or relocation.
 *
 * Pure host state machine (device-agnostic event handles & addresses) testable without a GPU.
 */
#pragma once

#include <cstdint>
#include <vector>

namespace rad {

class ForesightDedup {
public:
    static constexpr int16_t kEmpty = -1;
    static constexpr int16_t kHeld  = -2;

    enum class TakeStatus : uint8_t {
        Miss     = 0,   /* not in swap ring */
        Hit      = 1,   /* copy already landed; `dptr` ready to use */
        InFlight = 2,   /* DMA already issued; caller may sync `event` and call mark_landed() */
    };

    struct TakeResult {
        TakeStatus status = TakeStatus::Miss;
        uint64_t   dptr   = 0;
        void*      event  = nullptr;
        int        slot   = -1;
    };

    struct Stats {
        uint64_t hits        = 0;
        uint64_t wait_hits   = 0;
        uint64_t copies      = 0;
        uint64_t predicted   = 0;
        uint64_t dropped     = 0;
        uint64_t over_budget = 0;
        uint64_t busy        = 0;
    };

    void init(int n_layers, int n_experts, int slots_per_layer,
              uint64_t base_dptr, uint64_t slot_stride,
              int depth = 4, int budget_per_window = 32, bool wait_inflight = true) {
        n_layers_ = n_layers > 0 ? n_layers : 0;
        n_experts_ = n_experts > 0 ? n_experts : 0;
        slots_ = slots_per_layer > 0 ? slots_per_layer : 0;
        depth_ = depth > 0 ? depth : 1;
        budget_ = budget_per_window > 0 ? budget_per_window : 1;
        wait_inflight_ = wait_inflight;
        completed_ = 0;
        budget_round_ = 0;
        budget_used_ = 0;
        stats_ = Stats{};

        where_.assign((size_t)(n_layers_ * n_experts_), kEmpty);
        ring_.assign((size_t)(n_layers_ * slots_), Slot{});
        for (int l = 0; l < n_layers_; ++l) {
            for (int s = 0; s < slots_; ++s) {
                ring_[(size_t)(l * slots_ + s)].dptr =
                    base_dptr + (uint64_t)(l * slots_ + s) * slot_stride;
            }
        }
    }

    void complete_window() { ++completed_; }
    uint64_t completed() const { return completed_; }
    const Stats& stats() const { return stats_; }

    /* Query whether `(layer, expert)` is landed or in flight in the swap ring. */
    TakeResult take(int layer, int expert) {
        TakeResult out{};
        if (!valid_le(layer, expert) || slots_ <= 0) return out;
        const int16_t s = where_[(size_t)(layer * n_experts_ + expert)];
        if (s < 0) return out;
        Slot& sl = ring_[(size_t)(layer * slots_ + s)];
        if (sl.expert != expert) return out;
        if (sl.ready) {
            sl.last_ref = completed_;
            ++stats_.hits;
            return { TakeStatus::Hit, sl.dptr, sl.event, (int)s };
        }
        if (wait_inflight_ && sl.loading && sl.issued) {
            sl.last_ref = completed_;
            ++stats_.wait_hits;
            return { TakeStatus::InFlight, sl.dptr, sl.event, (int)s };
        }
        return out;
    }

    /* Mark an in-flight copy as landed after its DMA event has completed. */
    void mark_landed(int layer, int expert) {
        if (!valid_le(layer, expert) || slots_ <= 0) return;
        const int16_t s = where_[(size_t)(layer * n_experts_ + expert)];
        if (s < 0) return;
        Slot& sl = ring_[(size_t)(layer * slots_ + s)];
        if (sl.expert == expert && sl.loading) {
            sl.loading = false;
            sl.ready = true;
        }
    }

    /* Request a slot for `(layer, expert)` (from either a miss or next-layer router prediction).
     * Returns slot index >= 0 and writes target device address into `*out_dptr` if a slot was
     * allocated; returns -1 if already present, held by mover, over budget, or all slots busy. */
    int request_copy(int layer, int expert, bool is_predicted, void* event_handle,
                     uint64_t* out_dptr) {
        if (!valid_le(layer, expert) || slots_ <= 0) return -1;
        const size_t idx = (size_t)(layer * n_experts_ + expert);
        if (where_[idx] != kEmpty) return -1;  /* already cached/loading or kHeld */

        if (budget_round_ != completed_) {
            budget_round_ = completed_;
            budget_used_ = 0;
        }
        if (budget_used_ >= budget_) {
            ++stats_.over_budget;
            return -1;
        }

        /* Find a reusable slot in this layer whose last reference retired >= depth_ windows ago. */
        int best = -1;
        uint64_t best_ref = UINT64_MAX;
        for (int s = 0; s < slots_; ++s) {
            const Slot& sl = ring_[(size_t)(layer * slots_ + s)];
            if (sl.loading) continue;
            const bool retired = (sl.expert < 0) || (completed_ >= sl.last_ref + (uint64_t)depth_);
            if (!retired) continue;
            if (sl.expert < 0) { best = s; break; }
            if (sl.last_ref < best_ref) { best_ref = sl.last_ref; best = s; }
        }
        if (best < 0) {
            ++stats_.busy;
            return -1;
        }

        Slot& sl = ring_[(size_t)(layer * slots_ + best)];
        if (sl.expert >= 0) {
            const size_t old_idx = (size_t)(layer * n_experts_ + sl.expert);
            if (where_[old_idx] == (int16_t)best) where_[old_idx] = kEmpty;
        }
        sl.expert = expert;
        sl.ready = false;
        sl.loading = true;
        sl.issued = true;
        sl.event = event_handle;
        sl.last_ref = completed_;
        where_[idx] = (int16_t)best;
        ++budget_used_;
        ++stats_.copies;
        if (is_predicted) ++stats_.predicted;
        if (out_dptr) *out_dptr = sl.dptr;
        return best;
    }

    /* Mover handshake: drop any cached slot for `(layer, expert)` and block new copies until
     * `unhold()` once the expert's host bytes have settled at their new address. */
    void hold(int layer, int expert) {
        if (!valid_le(layer, expert)) return;
        const size_t idx = (size_t)(layer * n_experts_ + expert);
        const int16_t s = where_[idx];
        if (s >= 0 && s < slots_) {
            Slot& sl = ring_[(size_t)(layer * slots_ + s)];
            sl.expert = -2;   /* dropped: waits for depth_ retirement before reuse */
            sl.ready = false;
            sl.loading = false;
            sl.issued = false;
            ++stats_.dropped;
        }
        where_[idx] = kHeld;
    }

    void unhold(int layer, int expert) {
        if (!valid_le(layer, expert)) return;
        const size_t idx = (size_t)(layer * n_experts_ + expert);
        if (where_[idx] == kHeld) where_[idx] = kEmpty;
    }

private:
    struct Slot {
        int32_t  expert   = -1;
        bool     ready    = false;
        bool     loading  = false;
        bool     issued   = false;
        uint64_t last_ref = 0;
        uint64_t dptr     = 0;
        void*    event    = nullptr;
    };

    bool valid_le(int layer, int expert) const {
        return layer >= 0 && layer < n_layers_ && expert >= 0 && expert < n_experts_;
    }

    int      n_layers_     = 0;
    int      n_experts_    = 0;
    int      slots_        = 0;
    int      depth_        = 4;
    int      budget_       = 32;
    bool     wait_inflight_ = true;
    uint64_t completed_    = 0;
    uint64_t budget_round_ = 0;
    int      budget_used_  = 0;
    Stats    stats_{};

    std::vector<int16_t> where_;
    std::vector<Slot>    ring_;
};

}  /* namespace rad */
