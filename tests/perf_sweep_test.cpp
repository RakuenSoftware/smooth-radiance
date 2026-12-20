/* perf_sweep_test.cpp -- Unit tests for Tier 0 / Tier 1 / Tier 2 performance bottleneck fixes:
 *   1. StickySuffixDrafter exact match-length reporting (3-gram must NOT masquerade as 8-gram)
 *   2. AnswerNowRegistry lock-free atomic fast-path (`has_pending()`)
 *   3. RankBarrier hybrid spin-then-condvar multi-threaded stress (zero deadlocks / missed wakes)
 *   4. ct_prefetch_until_seq early abort on live sequence number change
 *   5. ThermalCostLearner bounded sliding window (no unbounded memory growth)
 *   6. SpillCostModel break-even gate
 */
#include "rad_test.h"

#include "core/mem/spill_policy.h"
#include "core/runtime/cputail_balance.h"
#include "core/runtime/rank_barrier.h"
#include "core/sample/thinking_control.h"
#include "core/sched/spec_planner.h"
#include "core/sched/suffix_sticky.h"

#include <atomic>
#include <cstdint>
#include <thread>
#include <vector>

TEST(perf_sticky_suffix_exact_match_len) {
    rad::StickySuffixDrafter d;
    /* Only a 3-gram [10, 20, 30] repeats (followed by 40, 50); no 8-gram repeats. */
    const int32_t seq[] = { 1, 2, 3, 4, 10, 20, 30, 40, 50, 99, 98, 97, 10, 20, 30 };
    d.append_batch(seq, (int)(sizeof(seq) / sizeof(seq[0])));
    int32_t out[4] = {};
    const int n = d.propose(out, 4);
    CHECK_EQ(n, 4);
    CHECK_EQ(out[0], 40);
    /* Must report 3-gram length (3), NOT 8-gram length (8), so min_match=6 is honored! */
    CHECK_EQ(d.last_match_len(), rad::StickySuffixDrafter::kShortN);
    CHECK(!rad::skip_draft_for_lookup(d.last_match_len(), 8));

    /* Advancing through an 8-gram repeat must report kLongN (8). */
    rad::StickySuffixDrafter d8;
    const int32_t seq8[] = {
        11, 12, 13, 14, 15, 16, 17, 18, 19, 20,
        77, 78, 79,
        11, 12, 13, 14, 15, 16, 17, 18
    };
    d8.append_batch(seq8, (int)(sizeof(seq8) / sizeof(seq8[0])));
    const int n8 = d8.propose(out, 4);
    CHECK_EQ(n8, 4);
    CHECK_EQ(out[0], 19);
    CHECK_EQ(d8.last_match_len(), rad::StickySuffixDrafter::kLongN);
    CHECK(rad::skip_draft_for_lookup(d8.last_match_len(), 8));
}

TEST(perf_answer_now_lockfree_fast_path) {
    auto& reg = rad::AnswerNowRegistry::instance();
    reg.clear();
    CHECK(!reg.has_pending());
    CHECK(!reg.is_requested("req-1"));
    CHECK(reg.request_abort("req-1"));
    CHECK(reg.has_pending());
    CHECK(reg.is_requested("req-1"));
    CHECK(!reg.is_requested("req-2"));
    CHECK(reg.consume("req-1"));
    CHECK(!reg.has_pending());
    CHECK(!reg.is_requested("req-1"));
}

TEST(perf_rank_barrier_spin_stress) {
    constexpr int kRanks = 4;
    constexpr int kIters = 500;
    rad::RankBarrier bar(kRanks);
    std::atomic<int> counter{ 0 };
    std::vector<std::thread> threads;
    for (int r = 0; r < kRanks; ++r) {
        threads.emplace_back([&, r] {
            for (int i = 0; i < kIters; ++i) {
                if (r == 0 && (i % 73) == 0) {
                    /* Periodically inject skew to exercise the condvar fallback path too. */
                    std::this_thread::yield();
                }
                counter.fetch_add(1, std::memory_order_relaxed);
                bar.arrive_and_wait();
                CHECK_EQ(counter.load(std::memory_order_acquire), (i + 1) * kRanks);
                bar.arrive_and_wait();
            }
        });
    }
    for (auto& t : threads) t.join();
    CHECK_EQ(counter.load(), kIters * kRanks);
}

TEST(perf_cputail_prefetch_aborts_on_seq_change) {
    std::vector<uint8_t> buf(65536, 0x5Au);
    uint32_t seq = 7u;
    /* Already changed before start -> aborts at offset 0. */
    const size_t n0 = rad::ct_prefetch_until_seq(buf.data(), buf.size(), &seq, 6u);
    CHECK_EQ(n0, (size_t)0);
    /* Unchanged -> warms full 64 KiB. */
    const size_t n1 = rad::ct_prefetch_until_seq(buf.data(), buf.size(), &seq, 7u);
    CHECK_EQ(n1, buf.size());
}

TEST(perf_thermal_cost_bounded_and_spill_gate) {
    rad::spec::ThermalCostLearner tcl;
    for (int i = 0; i < 400; ++i) tcl.observe(10.0, 5.0);
    for (int i = 0; i < 400; ++i) tcl.observe(12.5, 30.0);
    CHECK(tcl.fresh_ms.size() <= (size_t)256);
    CHECK(tcl.late_ms.size() <= (size_t)256);
    CHECK(tcl.estimate_ms(30.0) > tcl.estimate_ms(5.0));

    rad::SpillCostModel sc;
    /* Tiny 16-token block with huge 256 MiB payload must NOT spill. */
    CHECK(!sc.should_spill(16, 256ull << 20));
    /* Valuable 4096-token block with modest 16 MiB payload SHOULD spill. */
    CHECK(sc.should_spill(4096, 16ull << 20));
}

RAD_TEST_MAIN()
