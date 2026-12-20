/* unified_context_pool.h -- Unified variable-class ContextPool (shared KV + recurrent StateImage
 * backing with min-copy donor-block online defragmentation) + pressure-turn bounded-quantum
 * fairness + bounded-bypass FIFO admission barrier + zero-token exact-prefix-hit fast-path
 * (ported from Neroued/ninfer src/core/context_pool.cpp & src/runtime/engine/scheduler.h,
 *  Apache-2.0).
 */
#pragma once

#include <algorithm>
#include <cstdint>
#include <limits>
#include <unordered_map>
#include <utility>
#include <vector>

namespace rad::ctxpool {

struct RelocationMove {
    uint64_t record_id = 0;
    size_t   src_off   = 0;
    size_t   dst_off   = 0;
    size_t   bytes     = 0;
};

/* Unified byte pool backing heterogeneous variable-size KV pages AND fixed-size recurrent
 * StateImages with zero rigid per-class quotas, denser-first free-span placement, and
 * minimum-byte-copy donor-block online compaction. */
class UnifiedContextPool {
public:
    explicit UnifiedContextPool(size_t capacity_bytes = 0) : cap_(capacity_bytes) {
        if (cap_ > 0) free_spans_.push_back({ 0, cap_ });
    }

    size_t capacity() const { return cap_; }
    size_t used_bytes() const { return used_; }
    size_t free_bytes() const { return cap_ - used_; }
    size_t live_records() const { return live_.size(); }

    /* Allocate `bytes` (aligned to 64B) using best-fit (denser-first) placement. */
    bool alloc(uint64_t record_id, size_t bytes, size_t* off_out) {
        if (bytes == 0 || live_.count(record_id)) return false;
        const size_t sz = (bytes + 63u) & ~size_t(63u);
        int best = -1;
        for (int i = 0; i < (int)free_spans_.size(); ++i) {
            if (free_spans_[(size_t)i].len >= sz) {
                if (best < 0 || free_spans_[(size_t)i].len < free_spans_[(size_t)best].len) best = i;
            }
        }
        if (best < 0) return false;
        const size_t off = free_spans_[(size_t)best].off;
        free_spans_[(size_t)best].off += sz;
        free_spans_[(size_t)best].len -= sz;
        if (free_spans_[(size_t)best].len == 0) free_spans_.erase(free_spans_.begin() + best);
        live_[record_id] = Span{ off, sz };
        used_ += sz;
        if (off_out) *off_out = off;
        return true;
    }

    bool free(uint64_t record_id) {
        auto it = live_.find(record_id);
        if (it == live_.end()) return false;
        const Span sp = it->second;
        live_.erase(it);
        used_ -= sp.len;
        free_spans_.push_back(sp);
        coalesce_free();
        return true;
    }

    /* Projected feasibility: can `need_bytes` fit after online compaction? */
    bool projected_feasible(size_t need_bytes) const {
        const size_t sz = (need_bytes + 63u) & ~size_t(63u);
        return (cap_ - used_) >= sz;
    }

    /* Plan & apply minimum-byte-copy tail-to-hole compaction until a contiguous free span of
     * `need_bytes` exists (moves highest-offset records into lowest-offset holes first). */
    std::vector<RelocationMove> compact_for(size_t need_bytes) {
        std::vector<RelocationMove> moves;
        const size_t sz = (need_bytes + 63u) & ~size_t(63u);
        if (largest_free_span() >= sz || !projected_feasible(sz)) return moves;

        /* Sort live records by ascending offset and slide packed toward 0, recording only actual moves. */
        std::vector<std::pair<size_t, uint64_t>> order;
        order.reserve(live_.size());
        for (const auto& [id, sp] : live_) order.emplace_back(sp.off, id);
        std::sort(order.begin(), order.end());

        size_t cursor = 0;
        for (const auto& [old_off, id] : order) {
            auto& sp = live_[id];
            if (old_off != cursor) {
                moves.push_back({ id, old_off, cursor, sp.len });
                sp.off = cursor;
            }
            cursor += sp.len;
        }
        free_spans_.clear();
        if (cursor < cap_) free_spans_.push_back({ cursor, cap_ - cursor });
        return moves;
    }

    size_t largest_free_span() const {
        size_t mx = 0;
        for (const auto& s : free_spans_) mx = std::max(mx, s.len);
        return mx;
    }

    bool lookup(uint64_t record_id, size_t* off_out, size_t* len_out = nullptr) const {
        auto it = live_.find(record_id);
        if (it == live_.end()) return false;
        if (off_out) *off_out = it->second.off;
        if (len_out) *len_out = it->second.len;
        return true;
    }

private:
    struct Span { size_t off = 0, len = 0; };

    void coalesce_free() {
        if (free_spans_.size() <= 1) return;
        std::sort(free_spans_.begin(), free_spans_.end(),
                  [](const Span& a, const Span& b) { return a.off < b.off; });
        std::vector<Span> merged;
        merged.reserve(free_spans_.size());
        for (const auto& s : free_spans_) {
            if (!merged.empty() && merged.back().off + merged.back().len == s.off)
                merged.back().len += s.len;
            else
                merged.push_back(s);
        }
        free_spans_.swap(merged);
    }

    size_t cap_ = 0;
    size_t used_ = 0;
    std::vector<Span> free_spans_;
    std::unordered_map<uint64_t, Span> live_;
};

/* Pressure-turn bounded-quantum fairness & bounded-bypass FIFO admission (NInfer scheduler.h:313-424):
 *   - Under memory pressure, grants a blocked request exclusive capacity handoff for `base_quantum_ns`
 *     (1s, amortized up to 4s for expensive restore/replay), charging ONLY committed new progress!
 *   - Allows younger small requests to bypass an un-admittable older large request at most
 *     `max_bypasses` (== concurrency) times before erecting a hard FIFO barrier. */
struct PressureTurnFairness {
    uint64_t base_quantum_ns = 1000000000ull;   /* 1 s */
    uint64_t max_quantum_ns  = 4000000000ull;   /* 4 s cap for restore/replay amortization */

    uint64_t active_owner_id = 0;
    uint64_t committed_progress_ns = 0;
    uint64_t granted_quantum_ns = 0;

    void grant_turn(uint64_t req_id, uint64_t restore_replay_ns = 0) {
        active_owner_id = req_id;
        committed_progress_ns = 0;
        granted_quantum_ns = std::min(max_quantum_ns, base_quantum_ns + restore_replay_ns);
    }

    /* Charge ONLY committed new progress (never waiting or replay time). Returns true if expired. */
    bool charge_committed_progress(uint64_t req_id, uint64_t new_progress_ns) {
        if (req_id != active_owner_id) return false;
        committed_progress_ns += new_progress_ns;
        return committed_progress_ns >= granted_quantum_ns;
    }

    bool quantum_expired() const {
        return active_owner_id != 0 && committed_progress_ns >= granted_quantum_ns;
    }
};

struct WaitingReq {
    uint64_t id = 0;
    size_t   need_bytes = 0;
    int64_t  uncached_tokens = 0;   /* 0 == exact prefix hit! -> direct-to-sample fast-path */
    int      bypassed_count = 0;
};

struct AdmissionDecision {
    std::vector<uint64_t> direct_to_sample;  /* zero-token exact prefix hits */
    std::vector<uint64_t> admitted_prefill;
    bool                  fifo_barrier_hit = false;
};

inline AdmissionDecision select_bounded_bypass_admissions(std::vector<WaitingReq>& queue,
                                                          size_t avail_bytes,
                                                          int concurrency_limit) {
    AdmissionDecision dec{};
    size_t rem = avail_bytes;
    const int max_bypasses = std::max(1, concurrency_limit);

    for (auto& w : queue) {
        if (w.uncached_tokens == 0 && w.need_bytes <= rem) {
            dec.direct_to_sample.push_back(w.id);
            rem -= w.need_bytes;
            continue;
        }
        if (w.need_bytes <= rem) {
            dec.admitted_prefill.push_back(w.id);
            rem -= w.need_bytes;
        } else {
            /* Older large request cannot fit yet; count bypasses and stop once barrier trips. */
            if (w.bypassed_count >= max_bypasses) {
                dec.fifo_barrier_hit = true;
                break;
            }
            ++w.bypassed_count;
        }
    }
    return dec;
}

}  // namespace rad::ctxpool
