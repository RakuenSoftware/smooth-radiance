/* kv_reservoir.h -- Pre-allocated LIFO VMM physical page reservoir (--kv-pool), dynamic
 * zero-idle-VRAM vision scratch borrowing (ImageLoan), immutable MediaCache embedding LRU,
 * and dual pre/post final-media checkpoint bracketing
 * (ported from Basalt kv_reservoir.hpp, image_loan.cpp, media_cache.hpp, session_swap.cpp).
 */
#pragma once

#include <algorithm>
#include <cstdint>
#include <list>
#include <unordered_map>
#include <utility>
#include <vector>

namespace rad {

/* LIFO (TLB-warm) physical page handle reservoir maintaining a guaranteed KV floor (`floor_pages`)
 * while allowing elastic growth above floor and returning excess pages to the driver on give(). */
template <class Handle = uint64_t>
class KvReservoir {
public:
    explicit KvReservoir(size_t floor_pages = 0) : floor_pages_(floor_pages) {}

    void set_floor(size_t floor_pages) { floor_pages_ = floor_pages; }
    size_t floor() const { return floor_pages_; }
    size_t pooled() const { return pool_.size(); }
    size_t outstanding() const { return outstanding_; }

    /* Seed pre-allocated handles into the reservoir at startup. */
    void seed(Handle h) { pool_.push_back(h); }

    /* Take a TLB-warm handle LIFO if available, else invoke alloc_fn() to obtain a new physical page. */
    template <class AllocFn>
    bool take(Handle* out, AllocFn&& alloc_fn) {
        if (!pool_.empty()) {
            *out = pool_.back();
            pool_.pop_back();
            ++outstanding_;
            return true;
        }
        Handle h{};
        if (!alloc_fn(&h)) return false;
        *out = h;
        ++outstanding_;
        return true;
    }

    /* Return a handle: retained in LIFO reservoir while pooled() < floor_pages_, else released
     * back to the GPU driver via free_fn(h). */
    template <class FreeFn>
    void give(Handle h, FreeFn&& free_fn) {
        if (outstanding_ > 0) --outstanding_;
        if (pool_.size() < floor_pages_) {
            pool_.push_back(h);
        } else {
            free_fn(h);
        }
    }

private:
    size_t floor_pages_ = 0;
    size_t outstanding_ = 0;
    std::vector<Handle> pool_;
};

/* Dynamic zero-idle-VRAM vision scratch borrowing order (Basalt image_loan.cpp:22-75):
 * Ranks KV slots to borrow spare granules from during vision encoding:
 *   1. Idle slots first (largest spare first)
 *   2. Active slots with spare capacity (largest spare first) */
struct KvLoanSlot {
    int    slot_id        = -1;
    bool   idle           = false;
    size_t spare_granules = 0;
};

inline std::vector<int> kv_giveback_order(const std::vector<KvLoanSlot>& slots) {
    std::vector<KvLoanSlot> filtered;
    filtered.reserve(slots.size());
    for (const auto& s : slots)
        if (s.spare_granules > 0) filtered.push_back(s);
    std::sort(filtered.begin(), filtered.end(), [](const KvLoanSlot& a, const KvLoanSlot& b) {
        if (a.idle != b.idle) return a.idle > b.idle;
        if (a.spare_granules != b.spare_granules) return a.spare_granules > b.spare_granules;
        return a.slot_id < b.slot_id;
    });
    std::vector<int> order;
    order.reserve(filtered.size());
    for (const auto& s : filtered) order.push_back(s.slot_id);
    return order;
}

/* Reproducible startup VRAM bucketing (Basalt image_loan.cpp:8-20):
 * Rounds available VRAM down to 32 MiB buckets under --reproducible so A/B runs get identical plans. */
inline size_t kv_reproducible_budget_bytes(size_t free_bytes, bool reproducible) {
    if (!reproducible) return free_bytes;
    constexpr size_t kBucket = 32u * 1024u * 1024u;
    return (free_bytes / kBucket) * kBucket;
}

/* Immutable Media Embedding Handle LRU (Basalt media_cache.hpp:16-51):
 * Caches vision-encoded image embeddings by content hash so repeated images across turns/branches
 * skip re-running the vision encoder completely. */
template <class Value>
class MediaCache {
public:
    explicit MediaCache(size_t max_bytes) : max_bytes_(max_bytes) {}

    void set_budget(size_t max_bytes) {
        max_bytes_ = max_bytes;
        evict_to_fit(0);
    }
    size_t used_bytes() const { return used_bytes_; }
    size_t size() const { return map_.size(); }

    const Value* get(uint64_t content_hash) {
        auto it = map_.find(content_hash);
        if (it == map_.end()) return nullptr;
        lru_.splice(lru_.begin(), lru_, it->second.lru_it);
        return &it->second.val;
    }

    bool put(uint64_t content_hash, Value val, size_t bytes) {
        if (max_bytes_ == 0 || bytes > max_bytes_) return false;
        auto it = map_.find(content_hash);
        if (it != map_.end()) {
            used_bytes_ -= it->second.bytes;
            lru_.erase(it->second.lru_it);
            map_.erase(it);
        }
        evict_to_fit(bytes);
        if (used_bytes_ + bytes > max_bytes_) return false;
        lru_.push_front(content_hash);
        map_.emplace(content_hash, Entry{ std::move(val), bytes, lru_.begin() });
        used_bytes_ += bytes;
        return true;
    }

    void clear() {
        map_.clear();
        lru_.clear();
        used_bytes_ = 0;
    }

private:
    struct Entry {
        Value val;
        size_t bytes = 0;
        std::list<uint64_t>::iterator lru_it;
    };

    void evict_to_fit(size_t need) {
        while (!lru_.empty() && used_bytes_ + need > max_bytes_) {
            const uint64_t victim = lru_.back();
            lru_.pop_back();
            auto it = map_.find(victim);
            if (it != map_.end()) {
                used_bytes_ -= it->second.bytes;
                map_.erase(it);
            }
        }
    }

    size_t max_bytes_ = 0;
    size_t used_bytes_ = 0;
    std::list<uint64_t> lru_;
    std::unordered_map<uint64_t, Entry> map_;
};

/* Dual pre/post final-media checkpoint bracketing (Basalt docs/architecture/serving.md:67-79):
 * Checkpointing BOTH immediately before and immediately after the final media span lets
 * follow-up questions reuse the final image AND lets replacing the final image reuse all earlier images. */
struct MediaBracketCkpts {
    int64_t pre_final_media_at  = 0;
    int64_t post_final_media_at = 0;
};

inline MediaBracketCkpts compute_media_bracket_checkpoints(
    const std::vector<std::pair<int64_t, int64_t>>& media_spans, int64_t prompt_len) {
    MediaBracketCkpts out{};
    if (media_spans.empty()) return out;
    const auto [start, end] = media_spans.back();
    if (start > 0 && start < prompt_len) out.pre_final_media_at = start;
    if (end > start && end < prompt_len) out.post_final_media_at = end;
    return out;
}

}  // namespace rad
