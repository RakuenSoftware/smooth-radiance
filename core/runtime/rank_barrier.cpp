/* rank_barrier.cpp -- hybrid spin-then-condvar generation barrier for TP rank threads. */
#include "rank_barrier.h"

#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__)
#include <immintrin.h>
static inline void rad_cpu_pause() { _mm_pause(); }
#elif defined(__aarch64__)
static inline void rad_cpu_pause() { asm volatile("yield" ::: "memory"); }
#else
static inline void rad_cpu_pause() {}
#endif

namespace rad {

void RankBarrier::arrive_and_wait() {
    if (aborted_atomic_.load(std::memory_order_acquire)) return;
    if (n_ <= 1) return;

    const uint64_t my_gen = spin_gen_.load(std::memory_order_acquire);
    const int arrived = spin_arrived_.fetch_add(1, std::memory_order_acq_rel) + 1;
    if (arrived == n_) {
        spin_arrived_.store(0, std::memory_order_relaxed);
        spin_gen_.store(my_gen + 1, std::memory_order_seq_cst);
        /* seq_cst Dekker ordering with parked_.fetch_add below guarantees zero missed wakeups. */
        if (parked_.load(std::memory_order_seq_cst) > 0) {
            std::unique_lock<std::mutex> lk(m_);
            gen_ = my_gen + 1;
            lk.unlock();
            cv_.notify_all();
        }
        return;
    }

    /* Short bounded spin (~10-20 us on modern x86) covers normal TP=2/TP=4 rank skew without
     * paying a futex syscall; if a peer is delayed (e.g. preemption/OS jitter), park cleanly. */
    constexpr int kSpinIters = 2000;
    for (int i = 0; i < kSpinIters; ++i) {
        if (spin_gen_.load(std::memory_order_acquire) != my_gen ||
            aborted_atomic_.load(std::memory_order_acquire))
            return;
        rad_cpu_pause();
    }

    std::unique_lock<std::mutex> lk(m_);
    parked_.fetch_add(1, std::memory_order_seq_cst);
    if (!aborted_ && spin_gen_.load(std::memory_order_seq_cst) == my_gen) {
        cv_.wait(lk, [&] {
            return aborted_ || spin_gen_.load(std::memory_order_acquire) != my_gen;
        });
    }
    parked_.fetch_sub(1, std::memory_order_release);
}

void RankBarrier::abort() {
    aborted_atomic_.store(true, std::memory_order_release);
    {
        std::lock_guard<std::mutex> lk(m_);
        aborted_ = true;
        waiting_ = 0;
        ++gen_;
    }
    spin_gen_.fetch_add(1, std::memory_order_release);
    cv_.notify_all();
}

}  /* namespace rad */
