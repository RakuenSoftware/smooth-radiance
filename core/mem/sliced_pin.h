/* sliced_pin.h -- Deferred 1 GiB sliced host registration + idle unpin / parallel wake re-pin
 * (Basalt expert_source_complement.cpp / ram_load.cpp).
 *
 * Allocates 2 MiB-aligned ordinary host RAM so weights load first without hitting all-or-nothing
 * GPU pin limits, then registers slices (default 1 GiB) with the device driver (falling back to
 * mlock on slices the GPU driver refuses). On idle/park, unpins all slices to return pinned RAM
 * to the OS; on wake, re-pins slices in parallel across worker threads while callers lazily wait
 * only on the specific slice they need.
 */
#pragma once

#include <atomic>
#include <cstdint>
#include <deque>
#include <functional>
#include <mutex>
#include <sys/mman.h>
#include <thread>
#include <vector>

namespace rad {

class SlicedHostPin {
public:
    static constexpr size_t kDefaultSliceBytes = (size_t)1 << 30;  /* 1 GiB */
    static constexpr size_t kAlignBytes        = (size_t)2 << 20;  /* 2 MiB */

    using RegisterFn   = std::function<bool(void* ptr, size_t bytes)>;
    using UnregisterFn = std::function<void(void* ptr, size_t bytes)>;

    SlicedHostPin() = default;
    ~SlicedHostPin() { release(); }
    SlicedHostPin(const SlicedHostPin&) = delete;
    SlicedHostPin& operator=(const SlicedHostPin&) = delete;

    /* Allocate `total_bytes` of 2 MiB-aligned ordinary RAM (unpinned until pin_slices()). */
    bool allocate(size_t total_bytes, size_t slice_bytes = kDefaultSliceBytes) {
        release();
        if (total_bytes == 0 || slice_bytes == 0) return false;
        const size_t aligned_total = (total_bytes + kAlignBytes - 1) & ~(kAlignBytes - 1);
        void* p = ::mmap(nullptr, aligned_total, PROT_READ | PROT_WRITE,
                         MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (p == MAP_FAILED) return false;
        base_ = static_cast<uint8_t*>(p);
        total_bytes_ = aligned_total;
        slice_bytes_ = slice_bytes;
        const size_t n = (aligned_total + slice_bytes - 1) / slice_bytes;
        slices_.resize(n);
        for (size_t i = 0; i < n; ++i) {
            const size_t off = i * slice_bytes;
            slices_[i].ptr   = base_ + off;
            slices_[i].bytes = (off + slice_bytes <= aligned_total) ? slice_bytes : (aligned_total - off);
            slices_[i].state.store(kUnpinned, std::memory_order_relaxed);
        }
        return true;
    }

    /* Pin slices sequentially (or partially if driver refuses later slices). Returns # pinned. */
    size_t pin_slices(const RegisterFn& reg_fn, const UnregisterFn& unreg_fn) {
        reg_fn_ = reg_fn;
        unreg_fn_ = unreg_fn;
        size_t pinned = 0;
        for (auto& sl : slices_) {
            if (sl.state.load(std::memory_order_acquire) == kPinned) { ++pinned; continue; }
            if (reg_fn_ && reg_fn_(sl.ptr, sl.bytes)) {
                sl.state.store(kPinned, std::memory_order_release);
                ++pinned;
            }
        }
        return pinned;
    }

    /* Unpin all slices when a model is idle/parked, keeping the backing RAM intact. */
    void unpin_all() {
        join_repin();
        for (auto& sl : slices_) {
            if (sl.state.exchange(kUnpinned, std::memory_order_acq_rel) == kPinned) {
                if (unreg_fn_) unreg_fn_(sl.ptr, sl.bytes);
            }
        }
    }

    /* Launch parallel background re-pinning on wake. */
    void repin_start(int n_workers = 4) {
        join_repin();
        if (!reg_fn_ || slices_.empty()) return;
        next_slice_.store(0, std::memory_order_relaxed);
        const int nw = std::max(1, std::min<int>(n_workers, (int)slices_.size()));
        for (int w = 0; w < nw; ++w) {
            workers_.emplace_back([this] {
                for (;;) {
                    const size_t idx = next_slice_.fetch_add(1, std::memory_order_relaxed);
                    if (idx >= slices_.size()) break;
                    repin_one(idx);
                }
            });
        }
    }

    /* Lazily wait for (or directly pin) the slice containing byte offset `off`. */
    bool repin_wait_offset(size_t off) {
        if (!base_ || off >= total_bytes_ || slice_bytes_ == 0) return false;
        const size_t idx = off / slice_bytes_;
        if (idx >= slices_.size()) return false;
        return repin_one(idx);
    }

    void join_repin() {
        for (auto& t : workers_) if (t.joinable()) t.join();
        workers_.clear();
    }

    void release() {
        unpin_all();
        if (base_) {
            ::munmap(base_, total_bytes_);
            base_ = nullptr;
        }
        total_bytes_ = 0;
        slices_.clear();
    }

    uint8_t* data() const { return base_; }
    size_t   total_bytes() const { return total_bytes_; }
    size_t   num_slices() const { return slices_.size(); }
    bool     slice_pinned(size_t idx) const {
        return idx < slices_.size() && slices_[idx].state.load(std::memory_order_acquire) == kPinned;
    }

private:
    enum : uint8_t { kUnpinned = 0, kPinning = 1, kPinned = 2 };

    struct Slice {
        void*                ptr   = nullptr;
        size_t               bytes = 0;
        std::atomic<uint8_t> state{ kUnpinned };
    };

    bool repin_one(size_t idx) {
        auto& sl = slices_[idx];
        uint8_t cur = sl.state.load(std::memory_order_acquire);
        if (cur == kPinned) return true;
        uint8_t expected = kUnpinned;
        if (sl.state.compare_exchange_strong(expected, kPinning, std::memory_order_acq_rel)) {
            const bool ok = reg_fn_ && reg_fn_(sl.ptr, sl.bytes);
            sl.state.store(ok ? kPinned : kUnpinned, std::memory_order_release);
            return ok;
        }
        /* Another worker is pinning this slice; spin-yield until it finishes. */
        while ((cur = sl.state.load(std::memory_order_acquire)) == kPinning)
            std::this_thread::yield();
        return cur == kPinned;
    }

    uint8_t*            base_        = nullptr;
    size_t              total_bytes_ = 0;
    size_t              slice_bytes_ = kDefaultSliceBytes;
    std::deque<Slice>   slices_;
    RegisterFn          reg_fn_;
    UnregisterFn        unreg_fn_;
    std::atomic<size_t> next_slice_{ 0 };
    std::vector<std::thread> workers_;
};

}  /* namespace rad */
