/* wave2_spec_diag_test.cpp -- standalone verification for Batch D Wave-2 optimizations:
 *   - Sticky-cursor dual-order (3-gram + 4-way 8-gram) lookup drafter, propose_after(),
 *     neural-drafter skip rule, and O(dirty) reset (suffix_sticky.h)
 *   - DraftRegimeSwitcher, may_verify() early stop, ThermalCostLearner, Dinkelbach multi-lane
 *     planner, batch_fair_shares, split_pipeline_groups LPT balancer, support-invariant
 *     Gumbel-Max coupling, logits tail-mass sink, chunk-striped draft vocab (spec_planner.h)
 *   - Lock-free Perfetto TraceRing & rate-limited XGAP decode-gap attribution (trace_ring.h)
 *   - Dry-run --gpu-plan JSON planner & conversation-bootstrapped paired A/B CIs (gpu_plan.h)
 */
#include "rad_test.h"
#include "sched/suffix_sticky.h"
#include "sched/spec_planner.h"
#include "diag/trace_ring.h"
#include "diag/gpu_plan.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

namespace {

TEST(wave2_sticky_suffix) {
    rad::StickySuffixDrafter sd;
    /* Feed an older quoted stretch: [100..119], then a common trigram [100,101,102, 999]
     * that collides on 3-gram, then query with the full 8-gram [100..107].
     * Dual-order 8-gram table MUST recover [108..115] rather than colliding with 999! */
    std::vector<int32_t> seq;
    for (int i = 0; i < 20; ++i) seq.push_back(100 + i);
    seq.insert(seq.end(), { 100, 101, 102, 999, 998, 997 });
    for (int i = 0; i < 8; ++i) seq.push_back(100 + i);
    sd.append_batch(seq.data(), (int)seq.size());

    int32_t out[12];
    const int n = sd.propose(out, 10);
    CHECK(n == 10);
    CHECK(rad::skip_draft_for_lookup(n, 8));
    for (int i = 0; i < 10; ++i) CHECK(out[i] == 108 + i);

    /* Speculative propose_after() predicts next round without mutating state! */
    const int32_t accepted[4] = { 108, 109, 110, 111 };
    int32_t next_out[8];
    const int next_n = sd.propose_after(accepted, 4, next_out, 8);
    CHECK(next_n == 8);
    for (int i = 0; i < 8; ++i) CHECK(next_out[i] == 112 + i);

    /* Sticky cursor advances +1 per accepted token with zero hash probes. */
    const int32_t prev_cur = sd.cursor_next();
    sd.append(108);
    CHECK(sd.cursor_next() == prev_cur + 1);

    /* O(dirty) reset leaves clean state. */
    sd.reset();
    CHECK(sd.size() == 0 && sd.cursor_next() == -1);
    CHECK(sd.propose(out, 4) == 0);
}

TEST(wave2_spec_planner) {
    /* 1. DraftRegimeSwitcher pauses with exponential backoff when drafting loses to plain. */
    rad::spec::DraftRegimeSwitcher sw;
    for (int i = 0; i < 4; ++i) sw.observe_round(false, 1, 10.0); /* plain: 0.10 tok/ms */
    sw.observe_round(true, 1, 15.0); /* drafted: 0.067 tok/ms -> pause 16 rounds */
    CHECK(!sw.should_draft());
    for (int i = 0; i < 15; ++i) CHECK(!sw.should_draft());
    CHECK(sw.should_draft()); /* re-probe after 16 rounds */

    /* may_verify early stop */
    CHECK(rad::spec::DraftRegimeSwitcher::may_verify(0.9, 0.8, 0, 4, 0.5));
    CHECK(!rad::spec::DraftRegimeSwitcher::may_verify(0.1, 0.1, 2, 4, 0.5));

    /* 2. ThermalCostLearner separates fresh vs late + rejects >2x spikes. */
    rad::spec::ThermalCostLearner tcl;
    for (int i = 0; i < 6; ++i) tcl.observe(10.0, 5.0);
    tcl.observe(99.0, 5.0); /* outlier spike rejected */
    for (int i = 0; i < 6; ++i) tcl.observe(12.5, 60.0);
    CHECK(std::fabs(tcl.estimate_ms(5.0) - 10.0) < 0.2);
    CHECK(std::fabs(tcl.estimate_ms(60.0) - 12.5) < 0.2);

    /* 3. Dinkelbach multi-lane planner allocates more rows to high-acceptance lane. */
    std::vector<rad::spec::LaneDraftGain> lanes(2);
    /* Lane 0: very low acceptance (flat gain ~1.1). */
    lanes[0].gain = { 0.0, 1.0, 1.05, 1.08, 1.09, 1.10 };
    /* Lane 1: high acceptance (0.9 per draft). */
    lanes[1].gain = { 0.0, 1.0, 1.90, 2.71, 3.44, 4.10 };
    rad::spec::BatchDraftCost cost{};
    auto rows = rad::spec::dinkelbach_plan_rows(lanes, cost);
    CHECK(rows.size() == 2);
    CHECK(rows[0] == 1 && rows[1] == 5);
    const double sc_cap = rad::spec::score_batch_plan(lanes, rows, cost, true);
    const double sc_uncap = rad::spec::score_batch_plan(lanes, rows, cost, false);
    CHECK(sc_cap > sc_uncap);

    /* 4. batch_fair_shares & split_pipeline_groups LPT balancer. */
    auto shares = rad::spec::batch_fair_shares({ 2, 10, 10 }, 12);
    CHECK(shares[0] == 2 && shares[1] == 5 && shares[2] == 5);
    auto [g0, g1] = rad::spec::split_pipeline_groups({ 10, 9, 8, 7 });
    int s0 = 0, s1 = 0;
    const int w[4] = { 10, 9, 8, 7 };
    for (int i : g0) s0 += w[i];
    for (int i : g1) s1 += w[i];
    CHECK(s0 == 17 && s1 == 17);

    /* 5. Support-invariant Gumbel-Max coupling: identical winner regardless of candidate order
     * or extra low-probability tail tokens! */
    const int32_t ids_a[3] = { 42, 7, 99 };
    const float   pr_a[3]  = { 0.6f, 0.3f, 0.1f };
    const int32_t ids_b[3] = { 99, 42, 7 };
    const float   pr_b[3]  = { 0.1f, 0.6f, 0.3f };
    for (uint64_t step = 0; step < 32; ++step) {
        CHECK(rad::spec::gumbel_max_sample(ids_a, pr_a, 3, 12345, step) ==
              rad::spec::gumbel_max_sample(ids_b, pr_b, 3, 12345, step));
    }

    /* 6. Logits tail-mass sink */
    std::vector<float> logits(100, 0.0f);
    logits[5] = 4.0f;
    const int32_t top1[1] = { 5 };
    const float in_mass = rad::spec::compute_top_k_in_mass_ratio(logits.data(), 100, top1, 1);
    const float expected = (float)(std::exp(4.0) / (std::exp(4.0) + 99.0));
    CHECK(std::fabs(in_mass - expected) < 1e-4f);

    /* 7. Round-robin chunk-striped draft vocab */
    auto striped = rad::spec::stripe_draft_vocab({ 0, 1, 2, 3, 4, 5 }, 3);
    CHECK(striped == (std::vector<int32_t>{ 0, 3, 1, 4, 2, 5 }));
}

TEST(wave2_trace_ring_and_gpu_plan) {
    auto& tr = rad::diag::TraceRing::instance();
    tr.clear();
    tr.set_enabled(false);
    tr.record(0, "ignored", 1000, 10);
    CHECK(tr.dump_perfetto_json() == "{\"traceEvents\":[]}");

    tr.set_enabled(true);
    tr.record(0, "prefill_chunk", 1000000, 2500, 'X', 512);
    tr.record(1, "verify_step",   3500000,  800, 'X', 8);
    const std::string js = tr.dump_perfetto_json();
    CHECK(js.find("prefill_chunk") != std::string::npos);
    CHECK(js.find("verify_step") != std::string::npos);
    tr.set_enabled(false);

    /* XGAP cause attribution & 1/s rate limiter */
    rad::diag::GapBreakdown gb{};
    gb.total_ms = 220.0;
    gb.cpu_offload_ms = 160.0;
    gb.window_gpu_ms = 40.0;
    const auto cause = rad::diag::classify_decode_gap(gb);
    CHECK(cause == rad::diag::GapCause::CpuOffload);
    rad::diag::GapWarnings gw;
    CHECK(gw.should_emit(0, cause, 1000000000ull, gb.total_ms));
    CHECK(!gw.should_emit(0, cause, 1500000000ull, gb.total_ms)); /* < 1 s suppressed */
    CHECK(gw.should_emit(0, cause, 2100000000ull, gb.total_ms));  /* > 1 s allowed */
    CHECK(rad::diag::GapWarnings::format_xgap(0, cause, gb).find("cause=cpu_offload") != std::string::npos);

    /* Dry-run --gpu-plan for 2x RX 7900 XTX (48 GiB total) */
    const uint64_t GiB = 1024ull * 1024 * 1024;
    rad::diag::GpuPlanInput in{};
    in.card_free_bytes = { 23 * GiB, 23 * GiB };
    in.reclaim_bytes = 2 * GiB;
    in.model_dense_bytes = 4 * GiB;
    in.model_moe_bytes = 26 * GiB;
    in.kv_bytes_per_tok_bf16 = 65536; /* 64 KiB/tok */
    in.max_slots = 1;
    in.model_max_ctx = 262144;
    const auto plan = rad::diag::compute_gpu_plan(in);
    CHECK(plan.fits_without_offload);
    CHECK(plan.kv_caps.size() == 4);
    CHECK(plan.kv_caps[3].largest_context >= plan.kv_caps[0].largest_context);
    CHECK(plan.to_json().find("\"fits_without_offload\":true") != std::string::npos);

    /* Conversation-bootstrapped paired A/B CI */
    std::vector<rad::diag::ConvScore> a, b;
    for (int i = 0; i < 20; ++i) {
        a.push_back({ 10.0 + 0.1 * i, 100 });
        b.push_back({ 12.0 + 0.1 * i, 100 });
    }
    const auto ci = rad::diag::bootstrap_paired_diff(a, b, 200);
    CHECK(ci.mean < -0.015 && ci.ci_hi < 0.0);
}

}  // namespace

RAD_TEST_MAIN()
