/* ckpt_store_test.cpp -- unit tests for CheckpointStore (pinned host RAM mode). */
#include "rad_test.h"

#include "mem/ckpt_store.h"
#include "mem/disk_store.h"
#include "mem/psi_guard.h"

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

}  /* namespace */

RAD_TEST_MAIN()
