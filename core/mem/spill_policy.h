/* spill_policy.h -- Dynamic break-even SSD spill gate (SpillCost EMA), superseded-prefix-first
 * eviction, GPU->Disk streaming park routing (ParkRoute), 16 MiB aligned O_DIRECT helper,
 * multi-process POSIX flock DirLock, and Linux THP defrag stall guard
 * (ported from Strata conversation_spill.hpp/conversation_file.cpp & Basalt park_route.hpp/
 * conversation_store.hpp).
 */
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <string>
#include <vector>

#if defined(__linux__)
#include <fcntl.h>
#include <sys/file.h>
#include <unistd.h>
#endif

namespace rad {

/* Dynamic break-even SSD spill cost model (Strata conversation_spill.hpp:126-143):
 * Learns prompt re-prefill throughput and NVMe R/W speeds via EMA; refuses spilling short
 * conversations whose fixed GDN/recurrent state round-trip exceeds re-prefill cost. */
struct SpillCostModel {
    double reread_tok_per_ms = 2.5;     /* EMA prompt re-prefill speed (tokens/ms) */
    double write_mb_per_ms   = 2.0;     /* EMA NVMe write speed (MB/ms == GB/s) */
    double read_mb_per_ms    = 3.0;     /* EMA NVMe read speed (MB/ms == GB/s) */
    double safety_margin     = 1.25;    /* require reread_ms > 1.25 * (write_ms + read_ms) */
    double alpha             = 0.25;

    void observe_reread(int64_t tokens, double elapsed_ms) {
        if (tokens <= 0 || !(elapsed_ms > 0.01)) return;
        const double rate = (double)tokens / elapsed_ms;
        reread_tok_per_ms = (1.0 - alpha) * reread_tok_per_ms + alpha * rate;
    }

    void observe_write(size_t bytes, double elapsed_ms) {
        if (bytes == 0 || !(elapsed_ms > 0.01)) return;
        const double mb_ms = ((double)bytes / (1024.0 * 1024.0)) / elapsed_ms;
        write_mb_per_ms = (1.0 - alpha) * write_mb_per_ms + alpha * mb_ms;
    }

    void observe_read(size_t bytes, double elapsed_ms) {
        if (bytes == 0 || !(elapsed_ms > 0.01)) return;
        const double mb_ms = ((double)bytes / (1024.0 * 1024.0)) / elapsed_ms;
        read_mb_per_ms = (1.0 - alpha) * read_mb_per_ms + alpha * mb_ms;
    }

    double estimated_reread_ms(int64_t tokens) const {
        if (tokens <= 0) return 0.0;
        return (double)tokens / std::max(0.01, reread_tok_per_ms);
    }

    double estimated_io_roundtrip_ms(size_t bytes) const {
        if (bytes == 0) return 0.0;
        const double mb = (double)bytes / (1024.0 * 1024.0);
        return mb / std::max(0.01, write_mb_per_ms) + mb / std::max(0.01, read_mb_per_ms);
    }

    bool should_spill(int64_t tokens, size_t bytes) const {
        if (tokens <= 0 || bytes == 0) return false;
        return estimated_reread_ms(tokens) > safety_margin * estimated_io_roundtrip_ms(bytes);
    }
};

/* Direct GPU-to-Disk streaming park routing (Basalt park_route.hpp:13-53):
 * When host RAM is saturated by offloaded MoE experts (below `ram_floor_bytes`), stream evicted
 * KV directly from GPU to NVMe one write-buffer at a time instead of staging a multi-GB copy in RAM. */
enum class ParkRoute : uint8_t {
    Ram = 0,     /* stage in host RAM cache */
    Stream,      /* stream directly GPU -> NVMe without full RAM image */
    Skip,        /* neither RAM nor disk can accept */
};

inline ParkRoute choose_park_route(size_t payload_bytes, size_t ram_avail_bytes,
                                   size_t ram_floor_bytes, bool disk_enabled,
                                   bool force_stream = false) {
    if (force_stream) return disk_enabled ? ParkRoute::Stream : ParkRoute::Skip;
    if (ram_avail_bytes > ram_floor_bytes + payload_bytes) return ParkRoute::Ram;
    if (disk_enabled) return ParkRoute::Stream;
    return ParkRoute::Skip;
}

/* Superseded-prefix-first eviction victim selector (Strata conversation_spill.hpp:318-322):
 * Before evicting an unrelated LRU conversation, evict any entry whose token sequence is a strict
 * prefix of the incoming conversation (since the incoming entry strictly supersedes it). */
struct SpillEntryMeta {
    uint64_t id = 0;
    uint64_t last_used_ns = 0;
    size_t   bytes = 0;
    std::vector<int32_t> tokens;
};

inline bool is_strict_prefix(const std::vector<int32_t>& a, const std::vector<int32_t>& b) {
    if (a.empty() || a.size() >= b.size()) return false;
    return std::equal(a.begin(), a.end(), b.begin());
}

inline int pick_spill_eviction_victim(const std::vector<SpillEntryMeta>& entries,
                                      const std::vector<int32_t>& incoming_tokens) {
    if (entries.empty()) return -1;
    /* Pass 1: oldest strict prefix of incoming_tokens. */
    int best_prefix = -1;
    for (int i = 0; i < (int)entries.size(); ++i) {
        if (is_strict_prefix(entries[(size_t)i].tokens, incoming_tokens)) {
            if (best_prefix < 0 ||
                entries[(size_t)i].last_used_ns < entries[(size_t)best_prefix].last_used_ns) {
                best_prefix = i;
            }
        }
    }
    if (best_prefix >= 0) return best_prefix;

    /* Pass 2: global oldest LRU entry. */
    int best_lru = 0;
    for (int i = 1; i < (int)entries.size(); ++i) {
        if (entries[(size_t)i].last_used_ns < entries[(size_t)best_lru].last_used_ns)
            best_lru = i;
    }
    return best_lru;
}

/* 16 MiB O_DIRECT chunk alignment helper (Strata conversation_file.cpp:69-85). */
static constexpr size_t kDirectIoAlign = 4096;
static constexpr size_t kDirectIoChunk = 16u * 1024u * 1024u;

inline size_t align_up_direct(size_t n) {
    return (n + kDirectIoAlign - 1) & ~(kDirectIoAlign - 1);
}

/* Linux THP defrag stall guard (Basalt changelog 0.7.0):
 * Withhold MADV_HUGEPAGE when /sys/kernel/mm/transparent_hugepage/defrag is set to `[always]`,
 * which synchronously stalls page faults during compaction on memory-pressured hosts. */
inline bool thp_defrag_would_stall(const std::string& defrag_line) {
    return defrag_line.find("[always]") != std::string::npos;
}

inline bool should_advise_hugepage() {
#if defined(__linux__)
    std::ifstream f("/sys/kernel/mm/transparent_hugepage/defrag");
    if (!f) return true;
    std::string line;
    std::getline(f, line);
    return !thp_defrag_would_stall(line);
#else
    return true;
#endif
}

/* Multi-process shared disk cache directory lock (Basalt conversation_store.hpp:298-307):
 * RAII POSIX flock over `<cache_dir>/.rad_dir.lock` so multiple server instances share one NVMe
 * prefix cache folder without deleting files another process is actively writing. */
class SharedDirLock {
public:
    SharedDirLock() = default;
    ~SharedDirLock() { unlock(); }
    SharedDirLock(const SharedDirLock&) = delete;
    SharedDirLock& operator=(const SharedDirLock&) = delete;

    bool lock(const std::string& lock_file_path, bool exclusive = true) {
#if defined(__linux__)
        unlock();
        fd_ = ::open(lock_file_path.c_str(), O_CREAT | O_RDWR | O_CLOEXEC, 0644);
        if (fd_ < 0) return false;
        const int op = exclusive ? LOCK_EX : LOCK_SH;
        if (::flock(fd_, op) != 0) {
            ::close(fd_);
            fd_ = -1;
            return false;
        }
        return true;
#else
        (void)lock_file_path; (void)exclusive;
        return true;
#endif
    }

    void unlock() {
#if defined(__linux__)
        if (fd_ >= 0) {
            (void)::flock(fd_, LOCK_UN);
            ::close(fd_);
            fd_ = -1;
        }
#endif
    }

    bool locked() const { return fd_ >= 0; }

private:
    int fd_ = -1;
};

}  // namespace rad
