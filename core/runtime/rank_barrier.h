// SPDX-License-Identifier: Apache-2.0
/* rank_barrier.h -- adaptive spin-then-condvar release point for tensor-parallel rank threads.
 *
 * Radiance is one process with one thread per rank, each owning one device (spec §1), so the step
 * batch is shared by pointer rather than serialised to other processes. During active multi-GPU
 * decode, ranks arrive within microseconds of each other; a brief adaptive pause-spin (default 4 us,
 * configurable via RADIANCE_BARRIER_SPIN_US) avoids 10-15 us OS futex wakeup latency while falling
 * back cleanly to mutex+condvar sleep (0% CPU) whenever ranks are idle between requests.
 *
 * Generation-based (sense reversal), so a fast rank re-entering for the next step cannot slip
 * through a barrier its slower peers have not left yet.
 */
#pragma once
#include "../rad_core.h"

#include <atomic>
#include <condition_variable>
#include <mutex>

namespace rad {

class RankBarrier {
public:
    explicit RankBarrier(int n_ranks) : n_(n_ranks < 1 ? 1 : n_ranks) {}

    RankBarrier(const RankBarrier&) = delete;
    RankBarrier& operator=(const RankBarrier&) = delete;

    void arrive_and_wait();

    /* Release everyone regardless of how many have arrived, and make every later arrival return
     * at once. Called on shutdown and on a device fault, so ranks are not left parked on a barrier
     * an exited rank can no longer complete; the engine must be able to exit (spec §17). */
    void abort();

private:
    std::mutex                        m_;
    std::condition_variable           cv_;
    int                               n_;
    alignas(64) std::atomic<int>      arrived_{0};
    alignas(64) std::atomic<uint64_t> gen_{0};
    std::atomic<int>                  sleepers_{0};
    std::atomic<bool>                 aborted_{false};
};

}  /* namespace rad */
