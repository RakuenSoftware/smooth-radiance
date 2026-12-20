/* kv_swap.h -- Host-RAM swap preemption buffer for running KV + recurrent/GDN state
 * (ported from Basalt src/program/serve/session_swap.cpp & session_park.cpp).
 *
 * Instead of destroying a preempted sequence's KV + recurrent state and recomputing from scratch,
 * KvSwapStore snapshots its KV blocks + recurrent state into host RAM under a bounded byte cap,
 * resumes preempted sequences oldest-first before new admissions, and calls release_park_heap()
 * (glibc malloc_trim(0)) after evictions so RSS drops immediately rather than falsely tripping
 * PsiMemoryGuard.
 */
#pragma once

#include <cstdint>
#include <deque>
#include <unordered_map>
#include <utility>
#include <vector>

#if defined(__GLIBC__)
#include <malloc.h>
#endif

namespace rad {

/* Release free glibc heap arenas back to the OS immediately after multi-GB cache evictions
 * (Basalt PR #2568: prevents stale glibc RSS from falsely triggering RAM/PSI guards). */
inline void release_park_heap() {
#if defined(__GLIBC__)
    (void)::malloc_trim(0);
#endif
}

struct SwappedSeq {
    uint64_t seq_id        = 0;
    int64_t  n_tokens      = 0;
    uint64_t swapped_at_ns = 0;
    std::vector<uint8_t> kv_bytes;
    std::vector<uint8_t> recurrent_bytes;

    size_t total_bytes() const { return kv_bytes.size() + recurrent_bytes.size(); }
};

class KvSwapStore {
public:
    explicit KvSwapStore(size_t max_bytes = 0) : max_bytes_(max_bytes) {}

    void set_budget(size_t max_bytes) { max_bytes_ = max_bytes; }
    size_t budget_bytes() const { return max_bytes_; }
    size_t used_bytes() const { return used_bytes_; }
    size_t count() const { return map_.size(); }

    /* Save a preempted sequence's KV + recurrent state. Returns false if budget cannot fit it
     * (caller falls back to recompute preemption). */
    bool swap_out(SwappedSeq seq) {
        const size_t need = seq.total_bytes();
        if (max_bytes_ > 0 && need > max_bytes_) return false;
        if (map_.count(seq.seq_id)) erase(seq.seq_id);
        if (max_bytes_ > 0 && used_bytes_ + need > max_bytes_) return false;
        const uint64_t id = seq.seq_id;
        used_bytes_ += need;
        fifo_.push_back(id);
        map_.emplace(id, std::move(seq));
        return true;
    }

    bool has(uint64_t seq_id) const { return map_.count(seq_id) != 0; }

    /* Peek oldest swapped sequence ID for oldest-first resume before new admissions. */
    bool peek_oldest(uint64_t* seq_id_out) const {
        for (uint64_t id : fifo_) {
            if (map_.count(id)) {
                if (seq_id_out) *seq_id_out = id;
                return true;
            }
        }
        return false;
    }

    /* Pop and return a swapped sequence by ID (or oldest if seq_id == 0). */
    bool swap_in(uint64_t seq_id, SwappedSeq* out) {
        if (seq_id == 0) {
            if (!peek_oldest(&seq_id)) return false;
        }
        auto it = map_.find(seq_id);
        if (it == map_.end()) return false;
        used_bytes_ -= it->second.total_bytes();
        if (out) *out = std::move(it->second);
        map_.erase(it);
        compact_fifo();
        if (map_.empty()) release_park_heap();
        return true;
    }

    bool erase(uint64_t seq_id) {
        auto it = map_.find(seq_id);
        if (it == map_.end()) return false;
        used_bytes_ -= it->second.total_bytes();
        map_.erase(it);
        compact_fifo();
        release_park_heap();
        return true;
    }

    void clear() {
        map_.clear();
        fifo_.clear();
        used_bytes_ = 0;
        release_park_heap();
    }

private:
    void compact_fifo() {
        while (!fifo_.empty() && !map_.count(fifo_.front())) fifo_.pop_front();
    }

    size_t max_bytes_ = 0;
    size_t used_bytes_ = 0;
    std::deque<uint64_t> fifo_;
    std::unordered_map<uint64_t, SwappedSeq> map_;
};

}  // namespace rad
