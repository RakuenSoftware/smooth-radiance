/* ckpt_store_test.cpp -- unit tests for CheckpointStore (pinned host RAM mode). */
#include "rad_test.h"

#include "device/directio.h"
#include "device/vmm_guard.h"
#include "mem/ckpt_store.h"
#include "mem/disk_store.h"
#include "mem/host_range_lock.h"
#include "mem/ple_reader.h"
#include "mem/prefix.h"
#include "mem/psi_guard.h"
#include "mem/semantic_ckpt.h"
#include "mem/sliced_pin.h"
#include "place/file_reads.h"
#include "runtime/beside_yield.h"
#include "sample/accept.h"
#include "sample/grammar_draft.h"
#include "sample/script_guard.h"
#include "sample/vhead_screen.h"
#include "sched/step_cost.h"
#include "../arch/deepseek41/ds41_walk_geom.h"

#include <cstdio>
#include <cstring>
#include <dirent.h>
#include <string>
#include <unistd.h>
#include <vector>

namespace {

using namespace rad;

static void rm_rf_dir(const std::string& dir) {
    if (DIR* d = ::opendir(dir.c_str())) {
        while (struct dirent* e = ::readdir(d)) {
            if (!std::strcmp(e->d_name, ".") || !std::strcmp(e->d_name, "..")) continue;
            ::unlink((dir + "/" + e->d_name).c_str());
        }
        ::closedir(d);
    }
    ::rmdir(dir.c_str());
}

TEST(memory_mode_preserves_host_arena_allocator_semantics) {
    CheckpointStore store;
    REQUIRE_EQ(store.open(1024, 1024 * 4), RAD_OK);
    CHECK(store.enabled());
    CHECK_EQ(store.slot_bytes(), 1024ll);
    CHECK_EQ(store.capacity(), 4ll);
    CHECK_EQ(store.cap_bytes(), 4096ll);
    CHECK_EQ(store.pinned_bytes(), 4096ll);
    CHECK_EQ(store.used_slots(), 0ll);
    CHECK_EQ(store.free_slots(), 4ll);

    int32_t s0 = store.alloc();
    int32_t s1 = store.alloc();
    CHECK(s0 >= 0 && s1 >= 0 && s0 != s1);
    CHECK(store.in_use(s0));
    CHECK(store.in_use(s1));
    CHECK(store.at(s0) != nullptr);
    CHECK(store.at(s1) != nullptr);
    CHECK_EQ(store.used_slots(), 2ll);

    store.free(s0);
    store.free(s0);  /* idempotent double-free */
    CHECK(!store.in_use(s0));
    CHECK_EQ(store.used_slots(), 1ll);

    store.close();
    CHECK(!store.enabled());
}

TEST(kv_disk_store_async_dedup_checksum_and_recovery) {
    char tmpl[] = "/tmp/rad_disk_store_XXXXXX";
    REQUIRE(::mkdtemp(tmpl) != nullptr);
    const std::string dir(tmpl);

    const int64_t payload_bytes = 65536;
    std::vector<uint8_t> a((size_t)payload_bytes), b((size_t)payload_bytes), out((size_t)payload_bytes);
    for (size_t i = 0; i < a.size(); ++i) {
        a[i] = (uint8_t)((i * 37 + 11) & 0xff);
        b[i] = (uint8_t)((i * 73 + 29) & 0xff);
    }
    const BlockHash ha{ 0x1111222233334444ULL, 0x5555666677778888ULL };
    const BlockHash hb{ 0xaaaabbbbccccddddULL, 0x123456789abcdef0ULL };
    const BlockHash hc{ 0x0102030405060708ULL, 0x090a0b0c0d0e0f10ULL };

    {
        KvDiskStore ds;
        KvDiskStore::Config cfg{};
        cfg.dir = dir;
        /* Capacity fits 2 entries (each 4096 + 65536 = 69632 bytes -> 2 * 69632 = 139264). */
        cfg.cap_bytes = 150000;
        cfg.queue_cap_bytes = 4 * 1024 * 1024;
        cfg.min_free_bytes = 0;   /* disable volume floor for small /tmp */
        cfg.allow_buffered = true;
        REQUIRE_EQ(ds.open(cfg), RAD_OK);
        CHECK(ds.enabled());

        /* Put async + dedup check. */
        CHECK(ds.put_async(KvDiskStore::Kind::KvBlock, ha, a.data(), payload_bytes));
        CHECK(ds.put_async(KvDiskStore::Kind::KvBlock, ha, a.data(), payload_bytes));
        CHECK(ds.contains(KvDiskStore::Kind::KvBlock, ha));

        /* Read back (either queue-hit or disk-hit) and verify exact bytes. */
        REQUIRE_EQ(ds.get(KvDiskStore::Kind::KvBlock, ha, out.data(), payload_bytes), RAD_OK);
        CHECK_EQ(std::memcmp(out.data(), a.data(), (size_t)payload_bytes), 0);

        /* Put checkpoint kind under hb, flush to NVMe, and verify disk hit. */
        CHECK(ds.put_async(KvDiskStore::Kind::Checkpoint, hb, b.data(), payload_bytes));
        ds.flush();
        std::memset(out.data(), 0, out.size());
        REQUIRE_EQ(ds.get(KvDiskStore::Kind::Checkpoint, hb, out.data(), payload_bytes), RAD_OK);
        CHECK_EQ(std::memcmp(out.data(), b.data(), (size_t)payload_bytes), 0);

        auto st = ds.stats();
        CHECK_EQ(st.dedup_skips, 1ull);
        CHECK(st.disk_hits >= 1ull);
        CHECK_EQ(st.entries, 2ll);

        /* Inserting a 3rd entry evicts the LRU entry (ha, since hb was just touched). */
        CHECK(ds.put_async(KvDiskStore::Kind::KvBlock, hc, a.data(), payload_bytes));
        ds.flush();
        st = ds.stats();
        CHECK_EQ(st.evictions, 1ull);
        CHECK(!ds.contains(KvDiskStore::Kind::KvBlock, ha));
        CHECK(ds.contains(KvDiskStore::Kind::Checkpoint, hb));
        CHECK(ds.contains(KvDiskStore::Kind::KvBlock, hc));
        ds.close();
    }

    /* Corrupt hc's payload on disk and create a stale .tmp file; reopen should clean .tmp,
     * recover hb & hc, and fail closed on reading corrupted hc. */
    {
        FILE* tf = std::fopen((dir + "/stale.tmp").c_str(), "wb");
        REQUIRE(tf != nullptr);
        std::fputs("stale", tf);
        std::fclose(tf);

        const std::string hc_path = dir + "/kv-0102030405060708090a0b0c0d0e0f10.rkb";
        FILE* cf = std::fopen(hc_path.c_str(), "r+b");
        REQUIRE(cf != nullptr);
        std::fseek(cf, 4096 + 100, SEEK_SET);
        const uint8_t flip = 0xff;
        std::fwrite(&flip, 1, 1, cf);
        std::fclose(cf);

        KvDiskStore ds;
        KvDiskStore::Config cfg{};
        cfg.dir = dir;
        cfg.cap_bytes = 200000;
        cfg.min_free_bytes = 0;
        cfg.allow_buffered = true;
        REQUIRE_EQ(ds.open(cfg), RAD_OK);
        CHECK(::access((dir + "/stale.tmp").c_str(), F_OK) != 0);
        CHECK(ds.contains(KvDiskStore::Kind::Checkpoint, hb));
        CHECK(ds.contains(KvDiskStore::Kind::KvBlock, hc));

        /* Corrupted hc must fail closed and be unlinked. */
        CHECK_EQ(ds.get(KvDiskStore::Kind::KvBlock, hc, out.data(), payload_bytes), RAD_E_NOTFOUND);
        CHECK_EQ(ds.stats().corrupt_drops, 1ull);
        CHECK(::access(hc_path.c_str(), F_OK) != 0);

        /* Uncorrupted hb still reads intact after restart. */
        std::memset(out.data(), 0, out.size());
        REQUIRE_EQ(ds.get(KvDiskStore::Kind::Checkpoint, hb, out.data(), payload_bytes), RAD_OK);
        CHECK_EQ(std::memcmp(out.data(), b.data(), (size_t)payload_bytes), 0);
        ds.close();
    }

    rm_rf_dir(dir);
}

TEST(psi_memory_guard_parses_and_classifies) {
    const char* psi_txt =
        "some avg10=12.50 avg60=8.10 avg300=4.00 total=123456\n"
        "full avg10=1.00 avg60=0.50 avg300=0.10 total=1234\n";
    const double avg10 = PsiMemoryGuard::parse_psi_some_avg10(psi_txt);
    CHECK(avg10 > 12.4 && avg10 < 12.6);

    const char* mem_txt =
        "MemTotal:       65536000 kB\n"
        "MemFree:         1024000 kB\n"
        "MemAvailable:    1572864 kB\n";
    const int64_t avail = PsiMemoryGuard::parse_mem_available_bytes(mem_txt);
    CHECK_EQ(avail, 1572864ll * 1024ll);

    PsiMemoryGuard guard;
    CHECK(guard.classify(0.0, 8LL << 30) == MemoryPressure::None);
    CHECK(guard.classify(12.5, 8LL << 30) == MemoryPressure::Moderate);
    CHECK(guard.classify(0.0, 1500LL << 20) == MemoryPressure::Moderate);
    CHECK(guard.classify(40.0, 8LL << 30) == MemoryPressure::Critical);
    CHECK(guard.classify(0.0, 512LL << 20) == MemoryPressure::Critical);
}

TEST(step_cost_moe_unique_experts_sublinear) {
    StepCost lin(0.2);
    StepCost moe(0.2);
    moe.set_moe(128, 8);
    CHECK(std::fabs(moe.cost(1) - 1.0) < 1e-9);
    CHECK(std::fabs(lin.cost(1) - 1.0) < 1e-9);
    /* At R=16, unique experts U(16) = 128*(1 - (120/128)^16) ~ 82.5 << 16*8 = 128,
     * so MoE sublinear prior must be strictly below the linear prior. */
    CHECK(moe.cost(16) < lin.cost(16));
    CHECK(moe.cost(16) > moe.cost(1));
}

TEST(prefix_cache_eviction_score_prefers_high_hits_and_tokens) {
    const uint64_t one_hour = 3600ull * 1000000000ull;
    const double hot  = PrefixCache::eviction_score(10, 0, 2048, 1 << 20);
    const double cold = PrefixCache::eviction_score(0, 5 * one_hour, 256, 1 << 20);
    CHECK(hot > cold * 10.0);
}

TEST(ds41_prompt_skip_start_exact_bounds) {
    CHECK_EQ(ds41walk::prompt_skip_start(2668, 20, 128), 0ll);
    CHECK_EQ(ds41walk::prompt_skip_start(8192, 20, 128), 8192ll - (20ll * 127ll + 128ll));
}

TEST(accept_relaxed_accepts_high_prob_and_matches_exact_at_zero) {
    const int32_t draft[4]  = { 10, 20, 30, 40 };
    const int32_t target[5] = { 10, 99, 30, 40, 50 };
    const float   probs[4]  = { 0.9f, 0.55f, 0.8f, 0.2f };
    int32_t out[5] = {};
    int32_t n_acc = 0;
    /* Exact (threshold = 0): rejects at k=1 (20 != 99). */
    CHECK_EQ(accept_relaxed(draft, 4, target, probs, 0.0f, out, &n_acc), RAD_OK);
    CHECK_EQ(n_acc, 1);
    CHECK_EQ(out[0], 10);
    CHECK_EQ(out[1], 99);
    /* Relaxed (threshold = 0.5): accepts k=1 because probs[1]=0.55 >= 0.5, then k=2, k=3 match! */
    CHECK_EQ(accept_relaxed(draft, 4, target, probs, 0.5f, out, &n_acc), RAD_OK);
    CHECK_EQ(n_acc, 4);
    CHECK_EQ(out[1], 20);
    CHECK_EQ(out[4], 50);
}

TEST(script_guard_and_thinking_guard) {
    ScriptVocab sv;
    sv.build({ "hello", "世界", "```", "code", "123" });
    const uint8_t ban = ScriptVocab::banned_mask(ScriptFilterMode::Auto, "Write a Python script");
    CHECK_EQ(ban, (uint8_t)kScriptCjk);
    CHECK(!sv.is_disallowed(0, ban, false));
    CHECK( sv.is_disallowed(1, ban, false));
    /* BanLatin is suspended inside code spans/fences. */
    CHECK( sv.is_disallowed(3, kScriptLatin, false));
    CHECK(!sv.is_disallowed(3, kScriptLatin, true));

    ThinkingGuard tg;
    tg.thinking_temperature = 0.6;
    tg.max_codeblocks = 1;
    tg.force_call_on_reopen = true;
    tg.tools_offered = true;
    CHECK(std::fabs(tg.effective_temperature(0.2) - 0.2) < 1e-9);
    tg.on_think_open();
    CHECK(std::fabs(tg.effective_temperature(0.2) - 0.6) < 1e-9);
    tg.on_text_piece("```python\nx=1\n```");
    CHECK(tg.want_exit_think);
    tg.on_think_close();
    CHECK(!tg.want_force_tool);
    tg.on_think_open();
    CHECK(tg.want_force_tool);
}

TEST(grammar_draft_prune_and_extend) {
    /* Suppose grammar allows sequence [1, 2], then forces deterministic [3, 4], then stops. */
    const int32_t draft[4] = { 1, 2, 99, 100 };
    int step = 0;
    int32_t out[6] = {};
    const auto res = grammar_prune_and_extend(
        draft, 4, 6, 4,
        [&](int32_t tok) { return (step == 0 && tok == 1) || (step == 1 && tok == 2); },
        [&]() -> int32_t { return step == 2 ? 3 : (step == 3 ? 4 : -1); },
        [&](int32_t) { ++step; },
        out);
    CHECK_EQ(res.n_kept, 2);
    CHECK_EQ(res.n_forced, 2);
    CHECK_EQ(res.n_total, 4);
    CHECK_EQ(out[0], 1);
    CHECK_EQ(out[1], 2);
    CHECK_EQ(out[2], 3);
    CHECK_EQ(out[3], 4);
}

TEST(bitplane_vhead_screen_is_100pct_lossless_topk) {
    const int64_t V = 4096, K = 64;
    std::vector<int8_t> W((size_t)(V * K));
    std::vector<float>  S((size_t)V);
    std::vector<float>  x((size_t)K);
    uint64_t rng = 0x9E3779B97F4A7C15ull;
    auto nxt = [&]() -> uint32_t {
        rng = rng * 6364136223846793005ull + 1442695040888963407ull;
        return (uint32_t)(rng >> 33);
    };
    for (int64_t i = 0; i < V * K; ++i) W[(size_t)i] = (int8_t)((int)(nxt() % 255u) - 127);
    for (int64_t v = 0; v < V; ++v) S[(size_t)v] = 0.01f + 0.005f * (float)(nxt() % 100u) / 100.0f;
    for (int64_t k = 0; k < K; ++k) x[(size_t)k] = ((float)(nxt() % 2001u) - 1000.0f) / 1000.0f;
    /* Plant one clear high-scoring row so Stage 2 prunes almost all rows. */
    for (int64_t k = 0; k < K; ++k) W[(size_t)(777 * K + k)] = (x[(size_t)k] >= 0.0f) ? 120 : -120;

    BitPlaneVHead vh;
    vh.pack(W.data(), S.data(), V, K);

    /* Dense exact reference. */
    std::vector<BitPlaneVHead::TopEntry> ref((size_t)V);
    for (int64_t v = 0; v < V; ++v) {
        double acc = 0.0;
        for (int64_t k = 0; k < K; ++k) acc += (double)W[(size_t)(v * K + k)] * (double)x[(size_t)k];
        ref[(size_t)v] = { (int32_t)v, (float)(acc * (double)S[(size_t)v]) };
    }
    std::sort(ref.begin(), ref.end(), [](const auto& a, const auto& b) {
        return a.logit != b.logit ? a.logit > b.logit : a.id < b.id;
    });

    int64_t n_s2_top1 = 0, n_s2_top20 = 0;
    const auto top1  = vh.screen_topk(x.data(), 1, &n_s2_top1);
    const auto top20 = vh.screen_topk(x.data(), 20, &n_s2_top20);
    CHECK_EQ(top1.size(), 1u);
    CHECK_EQ(top1[0].id, ref[0].id);
    CHECK(std::fabs(top1[0].logit - ref[0].logit) < 1e-4f);
    CHECK(n_s2_top1 < 16);   /* pruned > 99.6% of rows! */

    CHECK_EQ(top20.size(), 20u);
    for (int i = 0; i < 20; ++i) {
        CHECK_EQ(top20[(size_t)i].id, ref[(size_t)i].id);
        CHECK(std::fabs(top20[(size_t)i].logit - ref[(size_t)i].logit) < 1e-4f);
    }
    CHECK(n_s2_top20 < V / 2);
}

TEST(host_range_lock_tracks_headroom_and_trims_under_pressure) {
    HostRangeLock::Config cfg;
    cfg.headroom_bytes = 4LL << 30;
    cfg.cap_bytes = 0;
    cfg.dry_run = true;
    HostRangeLock lock(cfg);

    alignas(4096) uint8_t buf1[8192] = {};
    alignas(4096) uint8_t buf2[8192] = {};
    /* Plenty of RAM (8 GiB avail): locks succeed. */
    CHECK(lock.try_lock(1, buf1, sizeof(buf1), 8LL << 30));
    CHECK(lock.try_lock(2, buf2, sizeof(buf2), 8LL << 30));
    CHECK_EQ(lock.count(), 2u);
    CHECK_EQ(lock.locked_bytes(), 16384ll);
    /* Tight RAM (below 4 GiB headroom): new lock refused. */
    alignas(4096) uint8_t buf3[8192] = {};
    CHECK(!lock.try_lock(3, buf3, sizeof(buf3), (4LL << 30) - 4096));
    /* Pressure trim unlocks coldest range first. */
    const int64_t freed = lock.trim_for_pressure((4LL << 30) - 4096);
    CHECK_EQ(freed, 8192ll);
    CHECK_EQ(lock.count(), 1u);
}

TEST(semantic_ckpt_finds_root_media_and_turn_excluding_tail_role) {
    /* Tokens: [SYS... <im_end>(2)] [USER ... <img_pad>(9) <img_pad>(9) ... <im_end>(2)]
     *         [<im_start>(1) assistant(5)] [<im_start>(1) effort(7) high] */
    const int32_t toks[] = {
        1, 10, 11, 2,                /* root_at = 4 */
        1, 20, 9, 9, 21, 2,          /* media_at = 8 */
        1, 5, 30,                    /* turn_at = 10 (real assistant turn) */
        1, 7, 31                     /* tail reasoning-effort turn -> skipped! */
    };
    const auto b = find_semantic_boundaries(toks, 16, /*start=*/1, /*end=*/2,
                                            /*media=*/9, /*tail_role=*/7);
    CHECK_EQ(b.root_at, 4ll);
    CHECK_EQ(b.media_at, 8ll);
    CHECK_EQ(b.turn_at, 10ll);
    const auto cuts = b.cut_points(16, 4);
    CHECK_EQ(cuts.size(), 2u);   /* 4 and 8 (10 aligns down to 8, deduplicated) */
    CHECK_EQ(cuts[0], 4ll);
    CHECK_EQ(cuts[1], 8ll);
}

TEST(vmm_range_table_resolves_rocm_coalesced_access_and_min_gran) {
    CHECK_EQ(VmmRangeTable::effective_granularity(4096), (size_t)(2 << 20));
    CHECK_EQ(VmmRangeTable::effective_granularity(4 << 20), (size_t)(4 << 20));
    VmmRangeTable t;
    const uintptr_t base = 0x700000000000ull;
    t.record_reserve(base, 64ull << 20);
    uintptr_t ob = 0;
    size_t olen = 0;
    CHECK(t.resolve_coalesced_access(base + (8ull << 20), 2ull << 20, &ob, &olen));
    CHECK_EQ(ob, base);
    CHECK_EQ(olen, (size_t)(10ull << 20));
    t.forget_reserve(base);
    CHECK(!t.resolve_coalesced_access(base + (8ull << 20), 2ull << 20, &ob, &olen));
}

TEST(beside_yield_signals_prefill_without_blocking) {
    BesideYield by;
    CHECK(!by.active());
    CHECK(!by.maybe_yield(4));
    by.request_yield();
    CHECK(by.active());
    CHECK(by.maybe_yield(2));
    by.release_yield();
    CHECK(!by.active());
}

TEST(ple_reader_coalesces_pages_and_caches_rows) {
    const std::string path = "/tmp/rad-ple-test-" + std::to_string((long)::getpid()) + ".bin";
    constexpr int64_t kRowBytes = 512;
    constexpr int64_t kRows = 64;
    std::vector<uint8_t> table((size_t)(kRows * kRowBytes));
    for (int64_t r = 0; r < kRows; ++r)
        for (int64_t b = 0; b < kRowBytes; ++b)
            table[(size_t)(r * kRowBytes + b)] = (uint8_t)((r * 37 + b * 13) & 0xFF);
    {
        DirectFile wf;
        CHECK_EQ(wf.open(path.c_str(), RAD_DIO_WRITE | RAD_DIO_CREATE | RAD_DIO_TRUNC | RAD_DIO_ALLOW_BUFFERED), RAD_OK);
        CHECK_EQ(wf.write_at(table.data(), 0, (int64_t)table.size()), RAD_OK);
    }
    PleReader pr;
    PleReader::Config cfg{};
    cfg.row_bytes = kRowBytes;
    cfg.table_off = 0;
    cfg.cache_bytes = 64 << 10;
    CHECK_EQ(pr.open(path.c_str(), cfg, /*allow_buffered=*/true), RAD_OK);

    const int64_t req[4] = { 0, 1, 17, 63 };
    std::vector<uint8_t> out((size_t)(4 * kRowBytes), 0);
    CHECK_EQ(pr.fetch_rows(req, 4, out.data()), RAD_OK);
    CHECK_EQ(pr.cache_misses(), 4ull);
    for (int i = 0; i < 4; ++i)
        CHECK_EQ(std::memcmp(out.data() + i * kRowBytes, table.data() + req[i] * kRowBytes, kRowBytes), 0);

    /* Second fetch of same rows hits the 8-way LRU RowCache with 0 misses. */
    CHECK_EQ(pr.fetch_rows(req, 4, out.data()), RAD_OK);
    CHECK_EQ(pr.cache_hits(), 4ull);
    CHECK_EQ(pr.cache_misses(), 4ull);
    pr.close();
    ::unlink(path.c_str());
}

TEST(sliced_host_pin_unpins_and_repins_lazily) {
    SlicedHostPin sp;
    CHECK(sp.allocate(4u << 20, 2u << 20));  /* 4 MiB in two 2 MiB slices */
    CHECK_EQ(sp.num_slices(), 2u);
    std::atomic<int> regs{ 0 }, unregs{ 0 };
    auto reg = [&](void*, size_t) { regs.fetch_add(1); return true; };
    auto unreg = [&](void*, size_t) { unregs.fetch_add(1); };
    CHECK_EQ(sp.pin_slices(reg, unreg), 2u);
    CHECK_EQ(regs.load(), 2);
    sp.unpin_all();
    CHECK_EQ(unregs.load(), 2);
    CHECK(!sp.slice_pinned(0));
    sp.repin_start(2);
    CHECK(sp.repin_wait_offset(3u << 20));
    sp.join_repin();
    CHECK(sp.slice_pinned(0));
    CHECK(sp.slice_pinned(1));
    CHECK_EQ(regs.load(), 4);
}

TEST(async_file_reads_and_fetch_scratch_ring) {
    FetchScratchRing ring;
    ring.init(16384, 4096);
    CHECK_EQ(ring.alloc(4096), 0ll);
    CHECK_EQ(ring.alloc(8192), 4096ll);
    CHECK_EQ(ring.alloc(8192), -1ll);  /* bank 0 full */
    ring.flip_bank();
    CHECK_EQ(ring.alloc(4096), 16384ll);

    /* Buddyinfo 2M parser + PSI full avg10 + CmaFree */
    const char* bi = "Node 0, zone Normal 10 20 30 40 50 60 70 80 90 4 2\n";
    /* order 9: 4 * 2M = 8M; order 10: 2 * 4M = 8M -> total 16 MiB */
    CHECK_EQ(PsiMemoryGuard::parse_buddyinfo_ready_2m_bytes(bi), 16LL << 20);
    const char* psi = "some avg10=2.00 avg60=1.00 avg300=0.50 total=0\n"
                      "full avg10=16.50 avg60=1.00 avg300=0.50 total=0\n";
    CHECK(PsiMemoryGuard::parse_psi_full_avg10(psi) > 16.4);
    PsiMemoryGuard g;
    CHECK(g.classify(2.0, 8LL << 30, 16.5) == MemoryPressure::Critical);
}

}  /* namespace */

RAD_TEST_MAIN()
