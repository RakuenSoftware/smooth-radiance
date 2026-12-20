/* strata_opt_test.cpp -- standalone unit tests for Strata-derived optimizations:
 *   - QSA 6-shuffle 4-head scatter bit-exactness vs 20-shuffle butterfly
 *   - BitPlaneVHeadHi4 (4-bit nibble Cauchy-Schwarz lossless LM head screening)
 *   - CtSplitController PcieAuto closed-form bandwidth rule & cgroup CPU quota clamping
 *   - KFD lifecycle hardening (topology, xfer_value, evicted_ms settle, drain-before-unpin)
 *   - Polynomial numeric_progression_draft + SuffixIndex fallback
 *   - Semantic checkpoint previous-turn & non-splitting near-tail boundaries
 *   - Weight-thresholded cold-only route tail skip (RouteTailSkipConfig)
 *   - Busy-aware ITL prefill chunk cap & cooperative short-prompt preemption (ItlChunkCap / CoopPrefillYield)
 *   - Foresight in-flight DMA deduplication & mover hold/unhold (ForesightDedup)
 *   - Zero-memcpy heterogeneous exchange buffer rotation (ExchangeSlotRotator)
 *   - EXPDEC LDS bank-conflict-free layout & asymmetric k8v4 KV pack/unpack
 */
#include "rad_test.h"

#include "device/kfd_guard.h"
#include "mem/semantic_ckpt.h"
#include "place/exchange_rotate.h"
#include "runtime/cputail_state.h"
#include "runtime/xprefetch_dedup.h"
#include "sample/vhead_screen.h"
#include "sched/itl_cap.h"
#include "sched/route_tail_skip.h"
#include "sched/suffix.h"
#include "../libr3d/r3d_expdec_lds.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <set>
#include <string>
#include <vector>

namespace {

using namespace rad;

uint64_t g_rng = 0x9E3779B97F4A7C15ull;
uint32_t next_u32() {
    g_rng = g_rng * 6364136223846793005ull + 1442695040888963407ull;
    return (uint32_t)(g_rng >> 33);
}
float rand_f(float lo, float hi) {
    return lo + (hi - lo) * ((float)(next_u32() & 0xFFFFFFu) / (float)0x1000000u);
}

/* ---- 1. QSA 6-shuffle 4-head scatter bit-exactness ------------------------------------------ */

TEST(qsa_4head_scatter_is_bit_identical_to_20_shuffle_butterfly) {
    const float inv = 1.0f / std::sqrt(128.0f);
    for (int trial = 0; trial < 500; ++trial) {
        float dv[4][32];
        for (int h = 0; h < 4; ++h)
            for (int l = 0; l < 32; ++l)
                dv[h][l] = (trial == 0) ? 0.0f : rand_f(-3.5f, 3.5f);

        /* Reference: 20-shuffle butterfly (4 heads x 5 steps) + head-order ReLU sum. */
        float ref_dv[4][32];
        std::memcpy(ref_dv, dv, sizeof(dv));
        for (int off : { 16, 8, 4, 2, 1 }) {
            for (int h = 0; h < 4; ++h) {
                float nxt[32];
                for (int l = 0; l < 32; ++l) nxt[l] = ref_dv[h][l] + ref_dv[h][l ^ off];
                std::memcpy(ref_dv[h], nxt, sizeof(nxt));
            }
        }
        float ref_s = 0.0f;
        for (int h = 0; h < 4; ++h) ref_s += std::fmax(ref_dv[h][0], 0.0f);
        const float ref_out = ref_s * inv;

        /* 6-shuffle 4-head scatter + 3-shuffle gather (exact model of halo/r4d_qsa_score_bf16.hip). */
        float t0[32], t1[32], v[32];
        for (int l = 0; l < 32; ++l) {
            const bool hi16 = (l & 16) != 0;
            const float a0 = hi16 ? dv[2][l] : dv[0][l];
            const float b0 = (l ^ 16) >= 16 ? dv[0][l ^ 16] : dv[2][l ^ 16];
            t0[l] = a0 + b0;
            const float a1 = hi16 ? dv[3][l] : dv[1][l];
            const float b1 = (l ^ 16) >= 16 ? dv[1][l ^ 16] : dv[3][l ^ 16];
            t1[l] = a1 + b1;
        }
        for (int l = 0; l < 32; ++l) {
            const bool hi8 = (l & 8) != 0;
            const float p = hi8 ? t1[l] : t0[l];
            const float q_partner = (((l ^ 8) & 8) != 0) ? t0[l ^ 8] : t1[l ^ 8];
            v[l] = p + q_partner;
        }
        for (int off : { 4, 2, 1 }) {
            float nxt[32];
            for (int l = 0; l < 32; ++l) nxt[l] = v[l] + v[l ^ off];
            std::memcpy(v, nxt, sizeof(nxt));
        }
        const float r0 = std::fmax(v[0], 0.0f);
        const float r1 = std::fmax(v[8], 0.0f);
        const float r2 = std::fmax(v[16], 0.0f);
        const float r3 = std::fmax(v[24], 0.0f);
        const float got_out = (((r0 + r1) + r2) + r3) * inv;

        CHECK_EQ(std::memcmp(&ref_out, &got_out, sizeof(float)), 0);
    }
}

/* ---- 2. BitPlaneVHeadHi4 lossless 4-bit Cauchy-Schwarz screening ---------------------------- */

TEST(bitplane_vhead_hi4_is_100pct_lossless_and_prunes_heavily) {
    const int64_t V = 4096, K = 256;
    std::vector<int8_t> W((size_t)(V * K));
    std::vector<float>  S((size_t)V);
    std::vector<float>  x((size_t)K);
    for (int64_t i = 0; i < V * K; ++i) {
        /* Include full [-128, 127] range including -128 edge values. */
        W[(size_t)i] = (int8_t)((int)(next_u32() & 255u) - 128);
    }
    for (int64_t v = 0; v < V; ++v) S[(size_t)v] = 0.01f + 0.005f * (float)(next_u32() % 100u) / 100.0f;
    for (int64_t k = 0; k < K; ++k) x[(size_t)k] = rand_f(-1.0f, 1.0f);
    /* Plant 3 clearly elevated rows so top-1 and top-20 prune strongly. */
    for (int r : { 42, 777, 2048 })
        for (int64_t k = 0; k < K; ++k)
            W[(size_t)(r * K + k)] = (x[(size_t)k] >= 0.0f) ? (int8_t)127 : (int8_t)-128;

    BitPlaneVHeadHi4 vh;
    vh.pack(W.data(), S.data(), V, K);
    CHECK_EQ(vh.hi4_packed.size(), (size_t)(V * (K / 2)));   /* 50% of INT8 size! */

    std::vector<BitPlaneVHead::TopEntry> ref((size_t)V);
    for (int64_t v = 0; v < V; ++v) {
        double dot = 0.0;
        for (int64_t k = 0; k < K; ++k) dot += (double)W[(size_t)(v * K + k)] * (double)x[(size_t)k];
        ref[(size_t)v] = { (int32_t)v, (float)(dot * (double)S[(size_t)v]) };
    }
    std::sort(ref.begin(), ref.end(), [](const auto& a, const auto& b) {
        return a.logit != b.logit ? a.logit > b.logit : a.id < b.id;
    });

    int64_t s2_top1 = 0, s2_top20 = 0;
    const auto top1 = vh.screen_topk(x.data(), 1, &s2_top1);
    const auto top20 = vh.screen_topk(x.data(), 20, &s2_top20);
    CHECK_EQ(top1.size(), 1u);
    CHECK_EQ(top1[0].id, ref[0].id);
    CHECK(std::fabs(top1[0].logit - ref[0].logit) < 1e-4f);
    CHECK(s2_top1 < 64);   /* > 98% of vocab pruned! */

    CHECK_EQ(top20.size(), 20u);
    for (int i = 0; i < 20; ++i) {
        CHECK_EQ(top20[(size_t)i].id, ref[(size_t)i].id);
        CHECK(std::fabs(top20[(size_t)i].logit - ref[(size_t)i].logit) < 1e-4f);
    }
}

/* ---- 3. PcieAuto closed-form bandwidth split & cgroup CPU quota clamp ----------------------- */

TEST(pcie_auto_bandwidth_rule_and_cgroup_cpu_quota_clamp) {
    CHECK(std::fabs(CtSplitController::pcie_pool_k(10.0) - 0.8) < 1e-9);
    CHECK(std::fabs(CtSplitController::pcie_pool_k(12.0) - 0.8) < 1e-9);
    CHECK(std::fabs(CtSplitController::pcie_pool_k(30.0) - 1.85) < 1e-9);
    CHECK(std::fabs(CtSplitController::pcie_pool_k(50.0) - 1.85) < 1e-9);
    CHECK(std::fabs(CtSplitController::pcie_pool_k(21.0) - 1.325) < 1e-9);

    /* Fast CPU pool (50 GB/s) on x8 link (14 GB/s) -> low PCIe share (~0.15). */
    const double s_fast_cpu = CtSplitController::pcie_share_for(14.0, 50.0);
    CHECK(std::fabs(s_fast_cpu - 0.15) < 1e-9);
    /* Weak CPU pool (8 GB/s) on x16 link (26 GB/s) -> high PCIe share (~0.80). */
    const double s_weak_cpu = CtSplitController::pcie_share_for(26.0, 8.0);
    CHECK(std::fabs(s_weak_cpu - 0.80) < 1e-9);
    /* Fast-link override jumps to 1.0 when link >= 20 GB/s and >= 0.75 * R. */
    CHECK(std::fabs(CtSplitController::pcie_share_for(24.0, 20.0, 0.95, true, true) - 1.0) < 1e-9);
    CHECK(CtSplitController::pcie_share_for(12.0, 20.0, 0.95, true, true) < 0.5);

    /* Online observe_bw converges to the closed-form share. */
    CtSplitController ctrl;
    ctrl.configure_bw(24.0, 0.95, true, false);
    /* 10 MB in 200 us == 50 GB/s CPU pool -> k=1.85, 24 / (24 + 92.5) = 0.206 -> 0.20. */
    for (int i = 0; i < 20; ++i) ctrl.observe_bw(0, 10000000ull, 200.0);
    CHECK(std::fabs(ctrl.bus_share(0) - 0.20f) < 1e-5f);

    /* cgroup v2 cpu.max parser & worker clamp. */
    CHECK_EQ(ct_parse_cgroup_cpu_max("max 100000\n"), 0);
    CHECK_EQ(ct_parse_cgroup_cpu_max("1536000 100000\n"), 15);
    CHECK_EQ(ct_parse_cgroup_cpu_max("50000 100000\n"), 1);
    CHECK_EQ(ct_parse_cgroup_cpu_max("garbage"), 0);
    CHECK_EQ(ct_clamp_threads_for_quota(16, 0), 16);    /* unlimited */
    CHECK_EQ(ct_clamp_threads_for_quota(16, 15), 14);   /* leaves 1 core for main thread */
    CHECK_EQ(ct_clamp_threads_for_quota(7, 15), 7);
    CHECK_EQ(ct_clamp_threads_for_quota(7, 1), 1);
}

/* ---- 4. KFD lifecycle hardening (topology, xfer, settle, drain-before-unpin) ---------------- */

TEST(kfd_guard_topology_settle_and_teardown) {
    const std::string apu_txt = "cpu_cores_count 0\nsimd_count 16\ngfx_target_version 110501\n";
    const std::string dgpu_txt = "cpu_cores_count 0\nsimd_count 192\ngfx_target_version 110000\n";
    const std::string cpu_txt = "cpu_cores_count 16\nsimd_count 0\ngfx_target_version 0\n";
    const auto apu = kfd::parse_node_properties(apu_txt);
    const auto dgpu = kfd::parse_node_properties(dgpu_txt);
    const auto cpu = kfd::parse_node_properties(cpu_txt);
    CHECK_EQ(apu.gfx, 110501ll);
    CHECK_EQ(apu.simds, 16ll);
    CHECK(kfd::nodes_in_igpu_class({ cpu, apu }));
    CHECK(!kfd::nodes_in_igpu_class({ cpu, apu, dgpu }));
    CHECK(!kfd::nodes_in_igpu_class({ cpu }));

    CHECK(kfd::xfer_value(true, nullptr, nullptr, nullptr) != nullptr);
    CHECK(kfd::xfer_value(true, "0", nullptr, nullptr) == nullptr);
    CHECK(kfd::xfer_value(true, nullptr, nullptr, "2048") == nullptr);
    CHECK(kfd::xfer_value(false, nullptr, nullptr, nullptr) == nullptr);

    int64_t ms = -1;
    CHECK(kfd::parse_evicted_ms("  425 \n", ms) && ms == 425);
    CHECK(!kfd::parse_evicted_ms("-5", ms));
    CHECK(!kfd::parse_evicted_ms("12 34", ms));

    /* Settle waits until evicted_ms stays quiet for 2.0 s. */
    double clock_s = 0.0;
    int poll_n = 0;
    const auto sr = kfd::settle(
        [&]() -> kfd::EvictReading {
            /* Counter moves on polls 0..3 (up to 0.6 s), then stays quiet. */
            const int64_t v = (poll_n <= 3) ? (poll_n * 10) : 30;
            ++poll_n;
            return { kfd::EvictReading::Ok, v };
        },
        [&] { return clock_s; },
        [&](double dt) { clock_s += dt; },
        2.0, 10.0, 0.2);
    CHECK(sr.why == kfd::SettleResult::Quiet);
    CHECK_EQ(sr.ms, 30ll);
    CHECK(sr.waited_s >= 2.5 && sr.waited_s <= 2.9);

    /* Teardown unregisters ONLY when drain succeeds. */
    bool unreg_called = false;
    double t = 0.0;
    const auto ok = kfd::teardown(
        [] {}, [&](int) { t += 0.2; return true; },
        [&](int) { t += 0.3; return true; },
        [&] { unreg_called = true; }, [&] { return t; }, 3.0);
    CHECK(ok.released && ok.drained && ok.unregistered && unreg_called);

    unreg_called = false;
    const auto fail = kfd::teardown(
        [] {}, [](int) { return true; },
        [](int) { return false; },
        [&] { unreg_called = true; }, [] { return 0.0; }, 3.0);
    CHECK(fail.released && !fail.drained && !fail.unregistered && !unreg_called);
}

/* ---- 5. Polynomial numeric_progression_draft + SuffixIndex fallback ------------------------- */

TEST(numeric_progression_draft_fits_linear_quadratic_and_padded_tables) {
    /* Map ASCII digits '0'..'9' to token IDs 100..109, ','=200, ' '=201, ':'=202, '\n'=203. */
    constexpr int32_t D0 = 100, COMMA = 200, SP = 201, COLON = 202, NL = 203;
    auto push_num = [&](std::vector<int32_t>& v, const std::string& s) {
        for (char c : s) v.push_back(D0 + (c - '0'));
    };

    /* Quadratic progression: "1, 4, 9, 16, 25, " -> drafts "36, 49, " */
    {
        std::vector<int32_t> h;
        for (const char* s : { "1", "4", "9", "16", "25" }) {
            push_num(h, s);
            h.push_back(COMMA);
            h.push_back(SP);
        }
        TokenSeq seq{ h.data(), (int64_t)h.size() };
        int32_t out[16] = {};
        const int k = numeric_progression_draft(seq, D0, 8, out);
        REQUIRE(k >= 6);
        /* "36, 49" -> [103, 106, 200, 201, 104, 109] */
        CHECK_EQ(out[0], D0 + 3);
        CHECK_EQ(out[1], D0 + 6);
        CHECK_EQ(out[2], COMMA);
        CHECK_EQ(out[3], SP);
        CHECK_EQ(out[4], D0 + 4);
        CHECK_EQ(out[5], D0 + 9);
    }

    /* Two-column zero-padded table: "001: 10\n002: 20\n003: 30\n004: 40\n00" -> "5: 50\n" */
    {
        std::vector<int32_t> h;
        for (int i = 1; i <= 4; ++i) {
            push_num(h, "00" + std::to_string(i));
            h.push_back(COLON); h.push_back(SP);
            push_num(h, std::to_string(i * 10));
            h.push_back(NL);
        }
        push_num(h, "00");  /* partial number prefix */
        TokenSeq seq{ h.data(), (int64_t)h.size() };
        int32_t out[16] = {};
        SuffixIndex sfx;
        const auto res = sfx.propose(seq, /*owner=*/1, /*min_match=*/4, /*max_rows=*/8,
                                     /*min_score=*/0.5f, out, /*digit0=*/D0);
        REQUIRE(res.n >= 6);
        CHECK_EQ(out[0], D0 + 5);
        CHECK_EQ(out[1], COLON);
        CHECK_EQ(out[2], SP);
        CHECK_EQ(out[3], D0 + 5);
        CHECK_EQ(out[4], D0 + 0);
        CHECK_EQ(out[5], NL);
    }
}

/* ---- 6. Semantic checkpoints: prev_turn_at & non-splitting near-tail ------------------------ */

TEST(semantic_ckpt_detects_prev_turn_and_near_tail_without_splitting) {
    /* Long conversation (10,000 tokens) with a short 200-token final user turn. */
    std::vector<int32_t> toks(10000, 42);
    toks[0] = 1; toks[120] = 2;      /* system prompt root_at = 121 */
    toks[9800] = 1;                  /* prev_turn_at (start of final user message: prefix 9800 >= 8192, tail 200 <= 1024) */
    toks[9990] = 1;                  /* turn_at (start of final assistant header) */

    const auto b = find_semantic_boundaries(toks.data(), (int64_t)toks.size(),
                                            /*start=*/1, /*end=*/2, /*media=*/-1, /*tail_role=*/-1,
                                            /*chunk_size=*/2048, /*periodic_every=*/4096);
    CHECK_EQ(b.root_at, 121ll);
    CHECK_EQ(b.prev_turn_at, 9800ll);
    CHECK_EQ(b.turn_at, 9990ll);
    /* Last chunk boundary < 10000 at chunk=2048 is 8192, which is divisible by periodic=4096 -> 0. */
    CHECK_EQ(b.near_tail_at, 0ll);

    /* At prompt_len = 32769, chunk = 6144, periodic = 16384 -> near-tail at 30720 (5 * 6144). */
    CHECK_EQ(compute_near_tail_checkpoint(32769, 6144, 16384, 0), 30720ll);
    CHECK_EQ(compute_near_tail_checkpoint(30720, 6144, 0, 0), 24576ll);
    CHECK_EQ(compute_near_tail_checkpoint(4000, 6144, 0, 0), 0ll);
}

/* ---- 7. Weight-thresholded cold-only route tail skip ---------------------------------------- */

TEST(route_tail_skip_cold_only_respects_threshold_residency_and_renorm) {
    int32_t ids[8]     = { 10, 11, 12, 13, 14, 15, 16, 17 };
    float   w[8]       = { 0.30f, 0.22f, 0.16f, 0.10f, 0.09f, 0.06f, 0.04f, 0.03f };
    uint8_t res[8]     = { 1, 1, 1, 0, 0, 1, 0, 0 };  /* rank 5 is resident; ranks 6 & 7 are cold */

    RouteTailSkipConfig cfg{};
    cfg.rank_from = 5;
    cfg.weight_thr = 0.08f;
    cfg.cold_only = true;
    cfg.renorm = true;

    const int dropped = apply_route_tail_skip(ids, w, res, 8, cfg);
    CHECK_EQ(dropped, 2);           /* ranks 6 (0.04) and 7 (0.03) dropped; rank 5 kept (resident!) */
    CHECK_EQ(ids[5], 15);
    CHECK_EQ(ids[6], -1);
    CHECK_EQ(ids[7], -1);
    float sum = 0.0f;
    for (int i = 0; i < 8; ++i) sum += w[i];
    CHECK(std::fabs(sum - 1.0f) < 1e-5f);
}

/* ---- 8. Busy-aware ITL chunk cap & cooperative BYIELD preemption ---------------------------- */

TEST(itl_chunk_cap_and_cooperative_yield_policies) {
    ItlChunkCap cap;
    cap.target_itl_ms = 100.0;
    cap.min_chunk = 512;
    cap.align = 256;
    cap.observe_prefill(4096, 200.0);  /* 20,480 tok/s -> 100 ms = 2048 tokens */

    /* Idle server: no cap applied. */
    CHECK_EQ(cap.chunk_for(8192, /*active_decode=*/0), 8192ll);
    /* Busy server: capped to 2048. */
    CHECK_EQ(cap.chunk_for(8192, /*active_decode=*/2), 2048ll);
    /* Tight target floors at min_chunk (512). */
    cap.target_itl_ms = 10.0;          /* 10 ms = 204 tokens -> floored at 512 */
    CHECK_EQ(cap.chunk_for(8192, 1), 512ll);

    CoopPrefillYield coop;
    CHECK(coop.should_yield(/*remaining=*/8000, /*yields=*/0, /*waiting=*/1000));
    CHECK(!coop.should_yield(/*remaining=*/8000, /*yields=*/2, /*waiting=*/1000));  /* max_yields */
    CHECK(!coop.should_yield(/*remaining=*/8000, /*yields=*/0, /*waiting=*/5000));  /* not < 50% */
    CHECK(coop.admit_before(/*a_tok=*/128, 1.0, /*b_tok=*/16000, 10.0));
    CHECK(!coop.admit_before(/*a_tok=*/128, 1.0, /*b_tok=*/16000, 35.0));           /* starvation guard */
}

/* ---- 9. Foresight in-flight DMA deduplication & mover hold/unhold --------------------------- */

TEST(foresight_dedup_reuses_inflight_dma_and_honors_quarantine_and_hold) {
    ForesightDedup fd;
    fd.init(/*layers=*/2, /*experts=*/16, /*slots=*/2,
            /*base=*/0x1000000ull, /*stride=*/0x10000ull,
            /*depth=*/3, /*budget=*/8, /*wait_inflight=*/true);

    uint64_t dptr = 0;
    int ev_token = 123;
    const int s0 = fd.request_copy(0, 5, /*pred=*/true, &ev_token, &dptr);
    CHECK(s0 >= 0);
    CHECK_EQ(dptr, 0x1000000ull);

    /* Duplicate request is rejected while in flight. */
    CHECK_EQ(fd.request_copy(0, 5, false, &ev_token, &dptr), -1);

    /* take() returns InFlight with exact event handle (no duplicate PCIe stream!). */
    const auto r1 = fd.take(0, 5);
    CHECK(r1.status == ForesightDedup::TakeStatus::InFlight);
    CHECK_EQ(r1.dptr, 0x1000000ull);
    CHECK(r1.event == &ev_token);

    /* After sync -> mark_landed() -> subsequent take() returns Hit. */
    fd.mark_landed(0, 5);
    const auto r2 = fd.take(0, 5);
    CHECK(r2.status == ForesightDedup::TakeStatus::Hit);

    /* Fill second slot; third expert blocked until `depth` windows retire. */
    CHECK(fd.request_copy(0, 6, false, &ev_token, &dptr) >= 0);
    fd.mark_landed(0, 6);
    CHECK_EQ(fd.request_copy(0, 7, false, &ev_token, &dptr), -1);
    fd.complete_window();
    fd.complete_window();
    CHECK_EQ(fd.request_copy(0, 7, false, &ev_token, &dptr), -1);
    fd.complete_window();  /* 3 windows elapsed -> slot retires */
    CHECK(fd.request_copy(0, 7, false, &ev_token, &dptr) >= 0);

    /* Mover hold drops slot and blocks copies until unhold(). */
    fd.hold(0, 7);
    CHECK(fd.take(0, 7).status == ForesightDedup::TakeStatus::Miss);
    CHECK_EQ(fd.request_copy(0, 7, false, &ev_token, &dptr), -1);
    fd.unhold(0, 7);
    fd.complete_window(); fd.complete_window(); fd.complete_window();
    CHECK(fd.request_copy(0, 7, false, &ev_token, &dptr) >= 0);
}

/* ---- 10. Zero-memcpy heterogeneous exchange buffer rotation --------------------------------- */

TEST(exchange_slot_rotator_handles_heterogeneous_sizes_with_zero_memcpy) {
    ExchangeSlotRotator rot;
    rot.reset(12);

    /* Three distinct block sizes (like mixed-quant MoE layers). */
    const int64_t sizes[3] = { 1024, 2048, 3072 };
    std::vector<std::vector<uint8_t>> backing;
    backing.reserve(24);
    auto alloc_buf = [&](int64_t b, uint8_t tag) -> void* {
        backing.emplace_back((size_t)b, tag);
        return backing.back().data();
    };

    /* Units 0,1,2 resident in host (sizes 0,1,2); units 3,4,5 in VRAM (not resident in host). */
    for (int i = 0; i < 3; ++i) {
        void* p = alloc_buf(sizes[i], (uint8_t)(0x10 + i));
        CHECK(rot.add_resident(i, p, 0x80000000ull + (uint64_t)i * 0x10000ull, sizes[i]) >= 0);
        void* sp = alloc_buf(sizes[i], (uint8_t)(0xA0 + i));
        CHECK(rot.add_spare(sp, 0x90000000ull + (uint64_t)i * 0x10000ull, sizes[i]) >= 0);
    }
    CHECK_EQ(rot.num_size_classes(), 3u);

    /* Cross-size exchange must be refused. */
    const int32_t sp_wrong = rot.acquire_spare(sizes[1]);
    CHECK(sp_wrong >= 0);
    CHECK(!rot.commit_exchange(0, 3, sp_wrong));
    rot.release_spare(sp_wrong);

    /* Run 600 rotations back and forth across all 3 size classes. */
    int host_u[3] = { 0, 1, 2 };
    int vram_u[3] = { 3, 4, 5 };
    for (int round = 0; round < 200; ++round) {
        for (int c = 0; c < 3; ++c) {
            const int32_t sp = rot.acquire_spare(sizes[c]);
            REQUIRE(sp >= 0);
            const auto* sp_buf = rot.slot_buf(sp);
            const void* expected_ptr = sp_buf->host_ptr;
            const uint64_t expected_alias = sp_buf->gpu_alias;
            REQUIRE(rot.commit_exchange(host_u[c], vram_u[c], sp));
            CHECK(rot.lookup(host_u[c]) == nullptr);
            const auto* got = rot.lookup(vram_u[c]);
            REQUIRE(got != nullptr);
            CHECK(got->host_ptr == expected_ptr);
            CHECK_EQ(got->gpu_alias, expected_alias);
            std::swap(host_u[c], vram_u[c]);
        }
    }
    CHECK_EQ(rot.stats().rotations, 600ull);
    CHECK_EQ(rot.stats().avoided_bytes, 200ull * (1024 + 2048 + 3072));
}

/* ---- 11. EXPDEC bank-conflict-free LDS layout & k8v4 KV round-trip -------------------------- */

TEST(expdec_lds_is_bank_conflict_free_and_k8v4_saves_vram) {
    /* Across all 4 staged rows at the same word offset `w`, bank indices are strictly distinct. */
    for (int w = 0; w < ExpdecStageLayout::kWordsPerGrp; ++w) {
        std::set<int> banks;
        for (int r = 0; r < ExpdecStageLayout::kMaxGroupRows; ++r)
            banks.insert(ExpdecStageLayout::lds_bank(r, w));
        CHECK_EQ((int)banks.size(), ExpdecStageLayout::kMaxGroupRows);
    }
    CHECK(ExpdecStageLayout::lds_bytes(4, 2560) <= 16384);   /* comfortably fits 64 KiB LDS */

    /* k8v4 saves 24.6% VRAM at head_dim=256 (392 B vs i8's 520 B) and preserves K at int8 precision. */
    CHECK_EQ(kv_k8v4::row_bytes(256), 392);
    constexpr int D = 256;
    float k_in[D], v_in[D], k_out[D], v_out[D];
    for (int i = 0; i < D; ++i) {
        k_in[i] = rand_f(-2.0f, 2.0f);
        v_in[i] = rand_f(-1.5f, 1.5f);
    }
    int8_t k_q[D];
    uint8_t v_nib[D / 2];
    float ks = 0.0f, vs = 0.0f;
    kv_k8v4::pack_token_head(k_in, v_in, D, k_q, &ks, v_nib, &vs);
    kv_k8v4::unpack_token_head(k_q, ks, v_nib, vs, D, k_out, v_out);

    double k_err2 = 0.0, k_ref2 = 0.0, v_err2 = 0.0, v_ref2 = 0.0;
    for (int i = 0; i < D; ++i) {
        k_err2 += (k_out[i] - k_in[i]) * (k_out[i] - k_in[i]);
        k_ref2 += k_in[i] * k_in[i];
        v_err2 += (v_out[i] - v_in[i]) * (v_out[i] - v_in[i]);
        v_ref2 += v_in[i] * v_in[i];
    }
    CHECK(std::sqrt(k_err2 / k_ref2) < 0.01);   /* < 1% rel L2 on 8-bit keys */
    CHECK(std::sqrt(v_err2 / v_ref2) < 0.12);   /* clean 4-bit midrise on rotated values */
}

}  /* namespace */

RAD_TEST_MAIN()
