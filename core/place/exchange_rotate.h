/* exchange_rotate.h -- Zero-memcpy host exchange buffer rotation across heterogeneous block sizes
 * (Strata EXCHANGE_ROTATION.md / exchange_storage.hpp).
 *
 * When swapping an evicted VRAM expert with a promoted host-resident expert of the same size
 * class, the naive path D2H-copies the evicted expert into a temporary host staging buffer and
 * then `memcpy`s those bytes into the promoted expert's vacated host slot.
 *
 * Rotation eliminates that host memcpy:
 *   1. Each distinct block-size class owns its own pool of pre-pinned (host_ptr, gpu_alias) pairs
 *      plus `n_spares` exchange buffers of that exact size.
 *   2. After D2H lands in a spare buffer `sp`, `commit_exchange(unit_promoted, unit_evicted, sp)`
 *      transfers ownership of `sp` to `unit_evicted` and returns `unit_promoted`'s old slot to the
 *      spare pool—zero host memcpy, immutable (host_ptr, gpu_alias) pairs, lock-free atomic slot
 *      lookups for concurrent residency readers.
 */
#pragma once

#include <atomic>
#include <cstdint>
#include <unordered_map>
#include <vector>

namespace rad {

class ExchangeSlotRotator {
public:
    struct Buf {
        void*    host_ptr  = nullptr;
        uint64_t gpu_alias = 0;
        int64_t  bytes     = 0;
        int32_t  size_cls  = -1;
    };

    struct Stats {
        uint64_t rotations     = 0;
        uint64_t avoided_bytes = 0;
    };

    void reset(int32_t n_units) {
        bufs_.clear();
        spares_by_size_.clear();
        size_to_cls_.clear();
        unit_size_cls_.assign((size_t)(n_units > 0 ? n_units : 0), -1);
        unit_slot_.clear();
        unit_slot_.reserve((size_t)(n_units > 0 ? n_units : 0));
        for (int32_t i = 0; i < n_units; ++i) unit_slot_.emplace_back(-1);
        stats_ = Stats{};
    }

    int32_t size_class_for(int64_t bytes) {
        if (bytes <= 0) return -1;
        auto it = size_to_cls_.find(bytes);
        if (it != size_to_cls_.end()) return it->second;
        const int32_t cls = (int32_t)spares_by_size_.size();
        size_to_cls_[bytes] = cls;
        spares_by_size_.emplace_back();
        return cls;
    }

    /* Register an initial resident buffer owned by `unit` (must not overlap existing units). */
    int32_t add_resident(int32_t unit, void* host_ptr, uint64_t gpu_alias, int64_t bytes) {
        if (unit < 0 || (size_t)unit >= unit_slot_.size() || !host_ptr || bytes <= 0) return -1;
        if (unit_slot_[(size_t)unit].load(std::memory_order_relaxed) >= 0) return -1;
        const int32_t cls = size_class_for(bytes);
        const int32_t slot = (int32_t)bufs_.size();
        bufs_.push_back({ host_ptr, gpu_alias, bytes, cls });
        unit_size_cls_[(size_t)unit] = cls;
        unit_slot_[(size_t)unit].store(slot, std::memory_order_release);
        return slot;
    }

    /* Register a spare exchange buffer of `bytes`. */
    int32_t add_spare(void* host_ptr, uint64_t gpu_alias, int64_t bytes) {
        if (!host_ptr || bytes <= 0) return -1;
        const int32_t cls = size_class_for(bytes);
        const int32_t slot = (int32_t)bufs_.size();
        bufs_.push_back({ host_ptr, gpu_alias, bytes, cls });
        spares_by_size_[(size_t)cls].push_back(slot);
        return slot;
    }

    /* Acquire a spare exchange slot matching `bytes` for D2H staging; returns slot id or -1. */
    int32_t acquire_spare(int64_t bytes) {
        auto it = size_to_cls_.find(bytes);
        if (it == size_to_cls_.end()) return -1;
        auto& q = spares_by_size_[(size_t)it->second];
        if (q.empty()) return -1;
        const int32_t s = q.back();
        q.pop_back();
        return s;
    }

    void release_spare(int32_t slot) {
        if (slot < 0 || (size_t)slot >= bufs_.size()) return;
        spares_by_size_[(size_t)bufs_[(size_t)slot].size_cls].push_back(slot);
    }

    /* Atomic lock-free lookup of a unit's current immutable (host_ptr, gpu_alias) pair. */
    const Buf* lookup(int32_t unit) const {
        if (unit < 0 || (size_t)unit >= unit_slot_.size()) return nullptr;
        const int32_t s = unit_slot_[(size_t)unit].load(std::memory_order_acquire);
        if (s < 0 || (size_t)s >= bufs_.size()) return nullptr;
        return &bufs_[(size_t)s];
    }

    const Buf* slot_buf(int32_t slot) const {
        if (slot < 0 || (size_t)slot >= bufs_.size()) return nullptr;
        return &bufs_[(size_t)slot];
    }

    /* Commit a zero-memcpy rotation:
     *   - `promoted_unit` moved from host -> VRAM (vacates its host slot back to the spare pool)
     *   - `evicted_unit` moved from VRAM -> `spare_slot` (takes ownership of `spare_slot`)
     * Both units and `spare_slot` must share the exact same block-size class. */
    bool commit_exchange(int32_t promoted_unit, int32_t evicted_unit, int32_t spare_slot) {
        if (promoted_unit < 0 || evicted_unit < 0 || promoted_unit == evicted_unit) return false;
        if ((size_t)promoted_unit >= unit_slot_.size() || (size_t)evicted_unit >= unit_slot_.size())
            return false;
        if (spare_slot < 0 || (size_t)spare_slot >= bufs_.size()) return false;

        const int32_t old_slot = unit_slot_[(size_t)promoted_unit].load(std::memory_order_acquire);
        if (old_slot < 0) return false;
        if (unit_slot_[(size_t)evicted_unit].load(std::memory_order_acquire) >= 0) return false;

        const int32_t cls = bufs_[(size_t)old_slot].size_cls;
        if (bufs_[(size_t)spare_slot].size_cls != cls) return false;
        if (unit_size_cls_[(size_t)evicted_unit] >= 0 && unit_size_cls_[(size_t)evicted_unit] != cls)
            return false;

        /* Flip ownership: evicted unit gets `spare_slot`, promoted unit releases `old_slot`. */
        unit_size_cls_[(size_t)evicted_unit] = cls;
        unit_slot_[(size_t)evicted_unit].store(spare_slot, std::memory_order_release);
        unit_slot_[(size_t)promoted_unit].store(-1, std::memory_order_release);
        spares_by_size_[(size_t)cls].push_back(old_slot);

        ++stats_.rotations;
        stats_.avoided_bytes += (uint64_t)bufs_[(size_t)spare_slot].bytes;
        return true;
    }

    const Stats& stats() const { return stats_; }
    size_t num_size_classes() const { return spares_by_size_.size(); }

private:
    std::vector<Buf>                     bufs_;
    std::unordered_map<int64_t, int32_t> size_to_cls_;
    std::vector<std::vector<int32_t>>    spares_by_size_;
    std::vector<int32_t>                 unit_size_cls_;
    /* Atomic slot indices stored in a deque-like non-relocating vector (allocated once in reset). */
    struct AtomicSlot {
        std::atomic<int32_t> v{ -1 };
        AtomicSlot() = default;
        explicit AtomicSlot(int32_t x) : v(x) {}
        AtomicSlot(const AtomicSlot& o) : v(o.v.load(std::memory_order_relaxed)) {}
        int32_t load(std::memory_order m) const { return v.load(m); }
        void store(int32_t x, std::memory_order m) { v.store(x, m); }
    };
    std::vector<AtomicSlot> unit_slot_;
    Stats                   stats_{};
};

}  /* namespace rad */
