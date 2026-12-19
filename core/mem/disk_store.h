/* disk_store.h -- content-addressed, deduplicated NVMe disk tier for evicted KV blocks and
 * GDN/recurrent checkpoints.
 *
 * Design (inspired by Basalt's ConversationStore):
 *   - Content-addressed by (Kind, BlockHash) so shared system prompts and multi-turn prefixes
 *     deduplicate automatically on disk (`kv-<hi><lo>.rkb` and `ck-<hi><lo>.rks`).
 *   - 4096-byte aligned on-disk header carrying per-1 MiB FNV-1a-64 checksums; every read
 *     verifies all chunk hashes and fails closed (unlinking corrupt/truncated files).
 *   - Asynchronous background writer thread bounded by `queue_cap_bytes` so evictions never
 *     stall compute/transfer threads. `get()` serves hits straight from the pending write queue
 *     without waiting for disk flush (Basalt's KvQueuedRead pattern).
 *   - LRU eviction under `cap_bytes` plus a filesystem free-space floor (`min_free_bytes`,
 *     default 4 GiB) checked via statvfs before every write.
 */
#pragma once

#include "mem/prefix.h"

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <list>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

namespace rad {

class KvDiskStore {
public:
    enum class Kind : uint8_t {
        KvBlock    = 1,
        Checkpoint = 2,
    };

    struct Config {
        std::string dir;
        int64_t     cap_bytes       = 0;             /* 0 disables disk store */
        int64_t     queue_cap_bytes = 256LL << 20;   /* async write-queue RAM cap (256 MiB) */
        int64_t     min_free_bytes  = 4LL << 30;     /* volume free-space floor (4 GiB) */
        bool        allow_buffered  = true;          /* allow buffered fallback on tmpfs/tests */
    };

    struct Stats {
        uint64_t puts          = 0;
        uint64_t dedup_skips   = 0;
        uint64_t queue_drops   = 0;
        uint64_t queue_hits    = 0;
        uint64_t disk_hits     = 0;
        uint64_t misses        = 0;
        uint64_t evictions     = 0;
        uint64_t corrupt_drops = 0;
        uint64_t free_floor_skips = 0;
        int64_t  bytes_on_disk = 0;
        int64_t  queue_bytes   = 0;
        int64_t  entries       = 0;
    };

    KvDiskStore() = default;
    ~KvDiskStore();
    KvDiskStore(const KvDiskStore&)            = delete;
    KvDiskStore& operator=(const KvDiskStore&) = delete;

    /* Open (creating `dir` if needed), clean stale `.tmp` files, rebuild LRU index from existing
     * content-addressed files, and start the background writer thread. */
    int  open(const Config& cfg);
    void close();
    bool enabled() const { return open_.load(std::memory_order_acquire); }

    /* Queue an object for asynchronous NVMe write. Copies `bytes` into an aligned buffer bounded
     * by `queue_cap_bytes`; returns true if accepted (or already present/deduplicated), false if
     * the write queue is full or the store is disabled. */
    bool put_async(Kind kind, const BlockHash& key, const void* data, int64_t bytes);

    /* True if present in either the pending async write queue or on disk. */
    bool contains(Kind kind, const BlockHash& key) const;

    /* Read an object into `dst` (must be at least `bytes` long). Serves immediately from the
     * pending write queue if not yet flushed; otherwise reads via DirectFile and verifies all
     * per-1 MiB checksums (unlinking and returning RAD_E_NOTFOUND on corruption). */
    int  get(Kind kind, const BlockHash& key, void* dst, int64_t bytes);

    /* Remove an entry from queue and/or disk. */
    void erase(Kind kind, const BlockHash& key);

    /* Wait until all queued async writes have been flushed to disk. */
    void flush();

    Stats stats() const;

private:
    struct Key {
        Kind      kind = Kind::KvBlock;
        BlockHash hash{};
        bool operator==(const Key& o) const { return kind == o.kind && hash == o.hash; }
    };
    struct KeyHash {
        size_t operator()(const Key& k) const {
            return BlockHashHash{}(k.hash) ^ ((size_t)k.kind * 0x517cc1b727220a95ULL);
        }
    };

    struct PendingItem {
        Key key;
        std::shared_ptr<std::vector<uint8_t>> data;
        int64_t bytes = 0;
    };

    struct DiskEntry {
        Key     key;
        int64_t disk_bytes = 0;   /* header + aligned payload bytes */
        int64_t payload_bytes = 0;
    };

    std::string path_for(const Key& k) const;
    void        writer_loop();
    int         write_one(const PendingItem& item, int64_t* out_disk_bytes);
    void        evict_to_fit_locked(int64_t need_bytes);
    bool        volume_has_room(int64_t need_bytes) const;
    void        scan_existing_locked();

    Config cfg_{};
    std::atomic<bool> open_{false};

    mutable std::mutex mu_;
    std::condition_variable cv_;
    std::condition_variable flush_cv_;
    bool stop_ = false;
    bool writing_ = false;

    /* Async write queue + fast lookup map for queue-hit reads (KvQueuedRead). */
    std::deque<PendingItem> queue_;
    std::unordered_map<Key, std::shared_ptr<std::vector<uint8_t>>, KeyHash> pending_;
    int64_t queue_bytes_ = 0;

    /* On-disk LRU (front = most recently used, back = eviction victim). */
    std::list<DiskEntry> lru_;
    std::unordered_map<Key, std::list<DiskEntry>::iterator, KeyHash> index_;
    int64_t bytes_on_disk_ = 0;

    Stats stats_{};
    std::thread writer_;
};

}  /* namespace rad */
