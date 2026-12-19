/* beside_yield.h -- Lock-free prefill-beside-decode layer-slice yielding (Basalt).
 *
 * When a chunked prefill runs concurrently on a lower-priority HIP stream beside active
 * decode rounds, `BesideYield` lets the decode thread signal prefill to pause between
 * layer launches while short serial draft/verify kernels issue, preventing long prefill
 * GEMMs from queuing ahead of latency-sensitive decode steps.
 */
#pragma once

#include <atomic>
#include <cstdint>
#include <thread>

namespace rad {

class BesideYield {
public:
    /* Called by the decode thread before issuing a short decode/draft burst. */
    void request_yield() {
        want_yield_.fetch_add(1, std::memory_order_release);
    }

    /* Called by the decode thread after its burst has been submitted. */
    void release_yield() {
        want_yield_.fetch_sub(1, std::memory_order_release);
    }

    /* Called by the prefill thread at each layer boundary. If decode is issuing, yields
     * briefly (bounded by `max_spins`) so decode packets land on the GPU queue first.
     * Returns true if it yielded. */
    bool maybe_yield(int max_spins = 64) const {
        if (want_yield_.load(std::memory_order_acquire) <= 0) return false;
        for (int i = 0; i < max_spins; ++i) {
            if (want_yield_.load(std::memory_order_acquire) <= 0) break;
            std::this_thread::yield();
        }
        return true;
    }

    bool active() const { return want_yield_.load(std::memory_order_acquire) > 0; }

private:
    std::atomic<int32_t> want_yield_{ 0 };
};

}  /* namespace rad */
