// SPDX-License-Identifier: Apache-2.0
/* rank_barrier.cpp -- adaptive spin-then-condvar multi-rank barrier (see rank_barrier.h). */
#include "rank_barrier.h"

#include <chrono>
#include <cstdlib>
#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__)
#include <immintrin.h>
#endif

namespace rad {

namespace {

inline void cpu_relax() {
#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__)
    _mm_pause();
#elif defined(__aarch64__)
    asm volatile("yield" ::: "memory");
#endif
}

int spin_us_budget() {
    static const int us = [] {
        const char* e = std::getenv("RADIANCE_BARRIER_SPIN_US");
        if (!e || !*e) return 4;
        const int v = std::atoi(e);
        return v < 0 ? 0 : (v > 200 ? 200 : v);
    }();
    return us;
}

}  // namespace

void RankBarrier::arrive_and_wait() {
    if (aborted_.load(std::memory_order_acquire) || n_ <= 1) return;

    const uint64_t my_gen = gen_.load(std::memory_order_acquire);
    const int pos = arrived_.fetch_add(1, std::memory_order_acq_rel) + 1;
    if (pos == n_) {
        arrived_.store(0, std::memory_order_relaxed);
        /* seq_cst pair with sleepers_.fetch_add(1, seq_cst) prevents Dekker store-load
         * reordering and guarantees zero lost wakeups. */
        gen_.store(my_gen + 1, std::memory_order_seq_cst);
        if (sleepers_.load(std::memory_order_seq_cst) > 0) {
            std::lock_guard<std::mutex> lk(m_);
            cv_.notify_all();
        }
        return;
    }

    /* Fast path: brief spin for tight multi-GPU decode steps (sub-microsecond handoff). */
    const int budget = spin_us_budget();
    if (budget > 0) {
        const auto deadline =
            std::chrono::steady_clock::now() + std::chrono::microseconds(budget);
        for (int iter = 0;; ++iter) {
            if (gen_.load(std::memory_order_acquire) != my_gen ||
                aborted_.load(std::memory_order_acquire))
                return;
            cpu_relax();
            if ((iter & 63) == 63 && std::chrono::steady_clock::now() >= deadline) break;
        }
    }

    /* Idle fallback: zero-CPU condvar sleep until the last rank flips gen_ or abort() fires. */
    std::unique_lock<std::mutex> lk(m_);
    sleepers_.fetch_add(1, std::memory_order_seq_cst);
    cv_.wait(lk, [&] {
        return aborted_.load(std::memory_order_seq_cst) ||
               gen_.load(std::memory_order_seq_cst) != my_gen;
    });
    sleepers_.fetch_sub(1, std::memory_order_relaxed);
}

void RankBarrier::abort() {
    aborted_.store(true, std::memory_order_release);
    {
        std::lock_guard<std::mutex> lk(m_);
        arrived_.store(0, std::memory_order_relaxed);
        gen_.fetch_add(1, std::memory_order_release);
    }
    cv_.notify_all();
}

}  /* namespace rad */
