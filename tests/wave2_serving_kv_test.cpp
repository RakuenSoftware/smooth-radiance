/* wave2_serving_kv_test.cpp -- standalone verification for Batch C Wave-2 optimizations:
 *   - Streaming byte-level prefix respelling (prefix_respell.h)
 *   - Host-RAM swap preemption + malloc_trim(0) release_park_heap (kv_swap.h)
 *   - Dynamic break-even SpillCost EMA, ParkRoute, superseded-prefix eviction, O_DIRECT align,
 *     SharedDirLock, THP defrag stall guard (spill_policy.h)
 *   - LIFO VMM KvReservoir, zero-idle-VRAM kv_giveback_order, reproducible 32 MiB bucketing,
 *     MediaCache LRU, pre/post final-media checkpoint bracketing (kv_reservoir.h)
 *   - Direct-gather ring, 1s-plateau PCIe BW probe, 2-card StageTuner, RLIMIT_MEMLOCK budget
 *     (split_gpu_guard.h)
 *   - Live POST /v1/answer_now registry, answer-room budget, <think> loop guard (thinking_control.h)
 *   - Tool-call reserve_object, Qwen XML literal </parameter> disambiguation, guard redraw fallback,
 *     and GBNF nesting cap (schema_free_text.h)
 */
#include "rad_test.h"
#include "mem/prefix_respell.h"
#include "mem/kv_swap.h"
#include "mem/spill_policy.h"
#include "mem/kv_reservoir.h"
#include "device/split_gpu_guard.h"
#include "format/ckpt_formats.h"
#include "sample/thinking_control.h"
#include "sample/schema_free_text.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

namespace {

TEST(wave2_prefix_respell) {
    /* Toy vocab:
     *   0: "<|im_start|>" (control -> empty piece)
     *   1: "hello"  2: " world"  3: "hello "  4: "world"  5: "!"  6: "?"  7: "<|im_end|>" (control) */
    const std::string pieces[8] = { "", "hello", " world", "hello ", "world", "!", "?", "" };
    auto piece_fn = [&](int32_t id) -> std::string_view {
        return (id >= 0 && id < 8) ? std::string_view(pieces[id]) : std::string_view{};
    };

    /* Held:   [<|im_start|>, "hello", " world", "!", <|im_end|>]  (5 tokens)
     * Prompt: [<|im_start|>, "hello ", "world", "!", <|im_end|>, "?"] (6 tokens, BPE boundary drift!) */
    const std::vector<int32_t> held   = { 0, 1, 2, 5, 7 };
    const std::vector<int32_t> prompt = { 0, 3, 4, 5, 7, 6 };

    rad::RespellLimits lim{};
    lim.backed_cells = 5;
    lim.max_ctx = 16;
    auto m = rad::meet_held(held.data(), (int64_t)held.size(),
                            prompt.data(), (int64_t)prompt.size(), lim, piece_fn);
    CHECK(m.ok());
    CHECK(m.held == 5);
    CHECK(m.resume == 5);
    auto spliced = rad::splice_held(held.data(), prompt.data(), (int64_t)prompt.size(), m);
    CHECK(spliced.size() == 6);
    CHECK(spliced[0] == 0 && spliced[1] == 1 && spliced[2] == 2 && spliced[3] == 5 &&
          spliced[4] == 7 && spliced[5] == 6);

    /* Refusal: PastMedia */
    lim.first_image = 3;
    auto m_media = rad::meet_held(held.data(), (int64_t)held.size(),
                                  prompt.data(), (int64_t)prompt.size(), lim, piece_fn);
    CHECK(m_media.refusal == rad::RespellRefusal::PastMedia);

    /* Refusal: PastCells */
    lim.first_image = 100;
    lim.backed_cells = 4;
    auto m_cells = rad::meet_held(held.data(), (int64_t)held.size(),
                                  prompt.data(), (int64_t)prompt.size(), lim, piece_fn);
    CHECK(m_cells.refusal == rad::RespellRefusal::PastCells);

    /* Refusal: NoRoom */
    lim.backed_cells = 100;
    lim.max_ctx = 5;
    auto m_room = rad::meet_held(held.data(), (int64_t)held.size(),
                                 prompt.data(), (int64_t)prompt.size(), lim, piece_fn);
    CHECK(m_room.refusal == rad::RespellRefusal::NoRoom);

    /* Control token mismatch stops before control token. */
    const std::vector<int32_t> held_c   = { 0, 1, 2, 7 };
    const std::vector<int32_t> prompt_c = { 0, 3, 4, 0, 6 };
    lim.max_ctx = 100;
    auto m_ctrl = rad::meet_held(held_c.data(), (int64_t)held_c.size(),
                                 prompt_c.data(), (int64_t)prompt_c.size(), lim, piece_fn);
    CHECK(m_ctrl.ok());
    CHECK(m_ctrl.held == 3);
    CHECK(m_ctrl.resume == 3);
}

TEST(wave2_kv_swap_and_spill_policy) {
    rad::KvSwapStore sw(2048);
    rad::SwappedSeq s1{ 101, 512, 10, std::vector<uint8_t>(600, 1), std::vector<uint8_t>(200, 2) };
    rad::SwappedSeq s2{ 102, 1024, 20, std::vector<uint8_t>(800, 3), std::vector<uint8_t>(100, 4) };
    rad::SwappedSeq s3{ 103, 2048, 30, std::vector<uint8_t>(1000, 5), {} };
    CHECK(sw.swap_out(s1));
    CHECK(sw.swap_out(s2));
    CHECK(!sw.swap_out(s3));  /* exceeds 2048 budget */
    CHECK(sw.used_bytes() == 1700);

    uint64_t oldest = 0;
    CHECK(sw.peek_oldest(&oldest) && oldest == 101);
    rad::SwappedSeq out;
    CHECK(sw.swap_in(0, &out));
    CHECK(out.seq_id == 101 && out.kv_bytes.size() == 600 && out.recurrent_bytes.size() == 200);
    CHECK(sw.swap_in(102, &out));
    CHECK(out.seq_id == 102);
    CHECK(sw.count() == 0 && sw.used_bytes() == 0);

    /* SpillCostModel break-even: 256 MiB GDN state + 100 tokens -> do NOT spill! */
    rad::SpillCostModel sc;
    CHECK(!sc.should_spill(100, 256ull * 1024ull * 1024ull));
    /* 16K tokens + 64 MiB -> reread ~6400 ms >> 1.25 * 53 ms -> DO spill! */
    CHECK(sc.should_spill(16384, 64ull * 1024ull * 1024ull));

    /* ParkRoute: stream directly when RAM below floor. */
    CHECK(rad::choose_park_route(100, 500, 200, true) == rad::ParkRoute::Ram);
    CHECK(rad::choose_park_route(100, 250, 200, true) == rad::ParkRoute::Stream);
    CHECK(rad::choose_park_route(100, 250, 200, false) == rad::ParkRoute::Skip);

    /* Superseded-prefix-first eviction. */
    std::vector<rad::SpillEntryMeta> entries = {
        { 1, 100, 10, { 9, 9, 9 } },           /* oldest overall, unrelated */
        { 2, 500, 10, { 1, 2, 3 } },           /* newer, strict prefix of incoming! */
        { 3, 200, 10, { 1, 2, 3, 4, 5 } },     /* equal length, not strict prefix */
    };
    CHECK(rad::pick_spill_eviction_victim(entries, { 1, 2, 3, 4, 5 }) == 1);
    CHECK(rad::pick_spill_eviction_victim(entries, { 7, 8, 9 }) == 0);

    CHECK(rad::align_up_direct(1) == 4096);
    CHECK(rad::align_up_direct(8192) == 8192);
    CHECK(rad::thp_defrag_would_stall("[always] defer defer+madvise madvise never"));
    CHECK(!rad::thp_defrag_would_stall("always defer defer+madvise [madvise] never"));

    /* POSIX flock SharedDirLock round-trip on /tmp. */
    rad::SharedDirLock lk;
    CHECK(lk.lock("/tmp/rad_wave2_dir_lock_test.lock", true));
    CHECK(lk.locked());
    lk.unlock();
    CHECK(!lk.locked());
}

TEST(wave2_kv_reservoir_and_media) {
    rad::KvReservoir<int> res(2);
    res.seed(10);
    res.seed(20);
    int h = 0, allocs = 0, frees = 0;
    auto alloc_fn = [&](int* out) { *out = 100 + (++allocs); return true; };
    auto free_fn = [&](int) { ++frees; };
    /* LIFO takes 20 then 10, then allocates 101. */
    CHECK(res.take(&h, alloc_fn) && h == 20);
    CHECK(res.take(&h, alloc_fn) && h == 10);
    CHECK(res.take(&h, alloc_fn) && h == 101);
    CHECK(allocs == 1 && res.outstanding() == 3);
    /* Give back 3 handles: first 2 return to floor pool, 3rd frees to driver. */
    res.give(101, free_fn);
    res.give(10, free_fn);
    res.give(20, free_fn);
    CHECK(res.pooled() == 2 && frees == 1);

    /* Zero-idle-VRAM vision borrowing order: idle slots first, then largest spare. */
    auto ord = rad::kv_giveback_order({
        { 0, false, 100 }, { 1, true, 20 }, { 2, true, 50 }, { 3, false, 0 }, { 4, false, 200 }
    });
    CHECK(ord.size() == 4);
    CHECK(ord[0] == 2 && ord[1] == 1 && ord[2] == 4 && ord[3] == 0);

    CHECK(rad::kv_reproducible_budget_bytes(100ull * 1024 * 1024, true) == 96ull * 1024 * 1024);

    /* MediaCache LRU */
    rad::MediaCache<int> mc(100);
    CHECK(mc.put(1, 11, 60));
    CHECK(mc.put(2, 22, 40));
    CHECK(*mc.get(1) == 11);  /* touch 1 -> 2 becomes LRU */
    CHECK(mc.put(3, 33, 40)); /* evicts 2 (60 + 40 == 100) */
    CHECK(mc.get(2) == nullptr && mc.get(1) != nullptr && *mc.get(1) == 11 &&
          mc.get(3) != nullptr && *mc.get(3) == 33);

    /* Dual pre/post final-media checkpoints */
    auto br = rad::compute_media_bracket_checkpoints({ { 10, 266 }, { 500, 756 } }, 900);
    CHECK(br.pre_final_media_at == 500 && br.post_final_media_at == 756);
}

TEST(wave2_split_gpu_guard) {
    auto ring = rad::split_gpu::plan_direct_gather_ring(4);
    CHECK(ring.size() == 12);

    /* Plateau probe ignores initial ASPM ramp-up (8 -> 14 -> 24 -> 24.5 -> 24.2 -> 24.4). */
    rad::split_gpu::PlateauBwProbe p;
    CHECK(!p.observe(8.0, 0.3));
    CHECK(!p.observe(14.0, 0.3));
    CHECK(!p.observe(24.0, 0.35));
    CHECK(!p.observe(24.5, 0.35));
    CHECK(p.observe(24.2, 0.35));
    CHECK(p.settled && p.result_gbps() > 23.5);

    /* StageTuner balances 2 asymmetric cards (60 layers, card0 2x faster -> cut moves from 30 to 40). */
    rad::split_gpu::StageTuner st;
    st.init(60, 30);
    const int new_cut = st.observe(15.0, 30.0);
    CHECK(new_cut == 40);
    /* Already balanced -> no thrashing. */
    CHECK(st.observe(20.0, 20.4) == 40);

    const uint64_t GiB = 1024ull * 1024 * 1024;
    CHECK(rad::split_gpu::compute_mlock_budget(64 * GiB, 4 * GiB, 32 * GiB, 128 * GiB) ==
          (32 * GiB - (128 * GiB) / 20));
}

TEST(wave2_thinking_and_schema_free_text) {
    /* answer-room budget */
    CHECK(rad::compute_thinking_budget(2048, 16) == 2048 - 512 - 16);
    CHECK(rad::compute_thinking_budget(4096, 16) == 4096 - 1024 - 16);
    CHECK(rad::compute_thinking_budget(600, 16) == 600 - 300 - 16);

    /* Single-token repeat loop breaker */
    rad::ThinkingLoopGuard lg;
    lg.reset(4);
    CHECK(!lg.observe(42));
    CHECK(!lg.observe(42));
    CHECK(!lg.observe(42));
    CHECK(lg.observe(42));

    /* AnswerNowRegistry */
    auto& reg = rad::AnswerNowRegistry::instance();
    reg.clear();
    CHECK(reg.request_abort("req-123"));
    CHECK(!reg.request_abort("req-123"));
    CHECK(reg.is_requested("req-123"));
    CHECK(reg.consume("req-123"));
    CHECK(!reg.is_requested("req-123"));

    /* reserve_object */
    CHECK(rad::disambiguate_reserve_object(" { \"a\": 1 }") == 1);
    CHECK(rad::disambiguate_reserve_object("{}") == 1);
    CHECK(rad::disambiguate_reserve_object("{  ") == 0);
    CHECK(rad::disambiguate_reserve_object("{not_json}") == -1);
    CHECK(rad::disambiguate_reserve_object("hello") == -1);

    /* Qwen XML literal </parameter> */
    CHECK(rad::classify_qwen_param_close("\n  <parameter=foo>") == 1);
    CHECK(rad::classify_qwen_param_close(" </function>") == 1);
    CHECK(rad::classify_qwen_param_close(" <param") == 0);
    CHECK(rad::classify_qwen_param_close(" is an XML closing tag") == -1);

    /* Guard redraw fallback */
    const float logits[5] = { 1.0f, 9.0f, 5.0f, 3.0f, 8.0f };
    const uint8_t mask[5] = { 1, 0, 1, 1, 1 };
    CHECK(rad::select_guard_redraw_fallback(logits, mask, 5) == 4);
    CHECK(rad::select_guard_redraw_fallback(logits, mask, 5, { 1, 2 }) == 2);

    /* GBNF nesting cap */
    std::string deep(101, '(');
    deep += "a";
    deep += std::string(101, ')');
    CHECK(rad::gbnf_exceeds_nesting_cap(deep, 100));
    CHECK(!rad::gbnf_exceeds_nesting_cap("root ::= \"((((((((((((((((((\" (a)", 100));
}

TEST(track5_pp_cuts_and_checkpoint_decoders) {
    /* compute_pp_cuts: even, weighted, and explicit ratio strings. */
    {
        auto c = rad::split_gpu::compute_pp_cuts(64, 4, "auto");
        REQUIRE_EQ(c.size(), 5u);
        CHECK_EQ(c[0], 0); CHECK_EQ(c[1], 16); CHECK_EQ(c[2], 32);
        CHECK_EQ(c[3], 48); CHECK_EQ(c[4], 64);

        auto cw = rad::split_gpu::compute_pp_cuts(60, 2, "2,1");
        REQUIRE_EQ(cw.size(), 3u);
        CHECK_EQ(cw[0], 0); CHECK_EQ(cw[1], 40); CHECK_EQ(cw[2], 60);
    }

    /* decode_gptq_desc_act: 4-bit GPTQ v1 with reversed g_idx permutation. */
    {
        const int64_t N = 8, K = 16, G = 2;
        std::vector<uint32_t> qw((size_t)(K / 8 * N), 0x88888888u); /* q = 8 everywhere */
        std::vector<float> sc((size_t)(G * N), 1.0f);
        for (int64_t n = 0; n < N; ++n) { sc[(size_t)n] = 0.5f; sc[(size_t)(N + n)] = 2.0f; }
        /* v1 qzeros = 6 -> zp = 6+1 = 7 -> (q - zp) = +1.0 */
        std::vector<uint32_t> qz((size_t)(G * (N / 8)), 0x66666666u);
        std::vector<int32_t> gi((size_t)K);
        for (int64_t k = 0; k < K; ++k) gi[(size_t)k] = (k < 8) ? 1 : 0; /* reversed! */

        rad::SrcTensor t_qw{}, t_sc{}, t_qz{}, t_gi{};
        t_qw.name = "w.qweight"; t_qw.rad_dtype = RAD_I32; t_qw.shape = { K / 8, N }; t_qw.data = qw.data();
        t_sc.name = "w.scales";  t_sc.rad_dtype = RAD_F32; t_sc.shape = { G, N };     t_sc.data = sc.data();
        t_qz.name = "w.qzeros";  t_qz.rad_dtype = RAD_I32; t_qz.shape = { G, N / 8 }; t_qz.data = qz.data();
        t_gi.name = "w.g_idx";   t_gi.rad_dtype = RAD_I32; t_gi.shape = { K };        t_gi.data = gi.data();

        std::unique_ptr<uint8_t[]> out;
        std::vector<int64_t> sh;
        std::string err;
        CHECK_OK(rad::ckpt_fmt::decode_gptq_desc_act(&t_qw, &t_sc, &t_qz, &t_gi, 4, false, &out, &sh, &err));
        REQUIRE_EQ(sh.size(), 2u);
        CHECK_EQ(sh[0], N);
        CHECK_EQ(sh[1], K);
        const uint16_t* bf = reinterpret_cast<const uint16_t*>(out.get());
        CHECK(std::fabs(rad_bf16_to_f32(bf[0]) - 2.0f) < 1e-3f);
        CHECK(std::fabs(rad_bf16_to_f32(bf[8]) - 0.5f) < 1e-3f);
    }

    /* decode_awq_bf16: symmetric AWQ (no qzeros, zero=8) with group_size=8. */
    {
        const int64_t N = 8, K = 16, G = 2;
        std::vector<uint32_t> qw((size_t)(K * (N / 8)), 0x99999999u); /* q = 9 -> (9 - 8) = +1 */
        std::vector<float> sc((size_t)(G * N), 1.5f);
        rad::SrcTensor t_qw{}, t_sc{};
        t_qw.name = "w.qweight"; t_qw.rad_dtype = RAD_I32; t_qw.shape = { K, N / 8 }; t_qw.data = qw.data();
        t_sc.name = "w.scales";  t_sc.rad_dtype = RAD_F32; t_sc.shape = { G, N };     t_sc.data = sc.data();

        std::unique_ptr<uint8_t[]> out;
        std::vector<int64_t> sh;
        std::string err;
        CHECK_OK(rad::ckpt_fmt::decode_awq_bf16(&t_qw, &t_sc, nullptr, false, &out, &sh, &err));
        REQUIRE_EQ(sh.size(), 2u);
        CHECK_EQ(sh[0], N);
        CHECK_EQ(sh[1], K);
        const uint16_t* bf = reinterpret_cast<const uint16_t*>(out.get());
        CHECK(std::fabs(rad_bf16_to_f32(bf[0]) - 1.5f) < 1e-3f);
    }

    /* decode_marlin_4bit: 16x64 Marlin tile with uniform q=10 (10-8=2) and scale=0.25 -> 0.5. */
    {
        const int64_t K = 16, N = 64, G = 1;
        std::vector<uint32_t> qw(128, 0xAAAAAAAAu);
        std::vector<float> sc((size_t)(G * N), 0.25f);
        rad::SrcTensor t_qw{}, t_sc{};
        t_qw.name = "w.B"; t_qw.rad_dtype = RAD_I32; t_qw.shape = { 1, 128 }; t_qw.data = qw.data();
        t_sc.name = "w.s"; t_sc.rad_dtype = RAD_F32; t_sc.shape = { G, N };   t_sc.data = sc.data();

        std::unique_ptr<uint8_t[]> out;
        std::vector<int64_t> sh;
        std::string err;
        CHECK_OK(rad::ckpt_fmt::decode_marlin_4bit(&t_qw, &t_sc, nullptr, nullptr, false, &out, &sh, &err));
        REQUIRE_EQ(sh.size(), 2u);
        CHECK_EQ(sh[0], N);
        CHECK_EQ(sh[1], K);
        const uint16_t* bf = reinterpret_cast<const uint16_t*>(out.get());
        CHECK(std::fabs(rad_bf16_to_f32(bf[0]) - 0.5f) < 1e-3f);
        CHECK(std::fabs(rad_bf16_to_f32(bf[N * K - 1]) - 0.5f) < 1e-3f);
    }
}

}  // namespace

RAD_TEST_MAIN()
