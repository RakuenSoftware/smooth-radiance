/* host_range_lock.h -- Dynamic mlock() manager for parked host KV/state (Basalt).
 *
 * Dynamically mlock()s parked conversation KV blocks and linear checkpoints in host RAM
 * against the OS's live spare RAM budget (MemAvailable minus a safety floor), preventing
 * Linux zswap/kswapd from compressing parked KV and causing major page faults on restore.
 * Automatically unlocks the coldest locked ranges when MemAvailable drops below the floor.
 */
#pragma once

#include "mem/psi_guard.h"

#include <cstdint>
#include <cstdio>
#include <deque>
#include <mutex>
#include <sys/mman.h>
#include <unistd.h>
#include <unordered_map>

namespace rad {

class HostRangeLock {
public:
    struct Config {
        int64_t headroom_bytes = 4LL << 30;   /* keep at least 4 GiB MemAvailable */
        int64_t cap_bytes      = 0;           /* 0 = unlimited up to headroom */
        bool    dry_run        = false;       /* for unit tests without CAP_IPC_LOCK */
    };

    HostRangeLock() = default;
    explicit HostRangeLock(const Config& c) : cfg_(c) {}
    ~HostRangeLock() { unlock_all(); }

    void configure(const Config& c) {
        std::lock_guard lk(mu_);
        cfg_ = c;
    }

    /* Try to lock [addr, addr + bytes) under `key`. Returns true if locked (or already locked). */
    bool try_lock(uint64_t key, void* addr, size_t bytes, int64_t avail_override = -1) {
        if (!addr || bytes == 0) return false;
        std::lock_guard lk(mu_);
        if (entries_.count(key)) return true;

        const size_t ps = page_size();
        const uintptr_t raw = (uintptr_t)addr;
        const uintptr_t aligned = raw & ~(uintptr_t)(ps - 1);
        const size_t len = ((raw + bytes - aligned) + ps - 1) & ~(ps - 1);

        const int64_t avail = avail_override >= 0 ? avail_override : read_mem_available();
        if (avail >= 0 && avail - (int64_t)len < cfg_.headroom_bytes) return false;
        if (cfg_.cap_bytes > 0 && locked_bytes_ + (int64_t)len > cfg_.cap_bytes) {
            /* Shed coldest locked ranges to make room if possible. */
            while (!order_.empty() && locked_bytes_ + (int64_t)len > cfg_.cap_bytes) {
                unlock_front_locked();
            }
            if (locked_bytes_ + (int64_t)len > cfg_.cap_bytes) return false;
        }

        if (!cfg_.dry_run) {
            if (::mlock((const void*)aligned, len) != 0) return false;
        }
        entries_[key] = Range{ (void*)aligned, len };
        order_.push_back(key);
        locked_bytes_ += (int64_t)len;
        return true;
    }

    /* Unlock a specific key. */
    void unlock(uint64_t key) {
        std::lock_guard lk(mu_);
        auto it = entries_.find(key);
        if (it == entries_.end()) return;
        if (!cfg_.dry_run) ::munlock(it->second.addr, it->second.len);
        locked_bytes_ -= (int64_t)it->second.len;
        entries_.erase(it);
    }

    /* Reclaim coldest locked ranges if MemAvailable fell below headroom. Returns bytes unlocked. */
    int64_t trim_for_pressure(int64_t avail_override = -1) {
        std::lock_guard lk(mu_);
        const int64_t avail = avail_override >= 0 ? avail_override : read_mem_available();
        if (avail < 0 || avail >= cfg_.headroom_bytes) return 0;
        const int64_t need = cfg_.headroom_bytes - avail;
        int64_t freed = 0;
        while (freed < need && !order_.empty()) {
            const int64_t b = unlock_front_locked();
            freed += b;
        }
        return freed;
    }

    void unlock_all() {
        std::lock_guard lk(mu_);
        for (const auto& kv : entries_) {
            if (!cfg_.dry_run) ::munlock(kv.second.addr, kv.second.len);
        }
        entries_.clear();
        order_.clear();
        locked_bytes_ = 0;
    }

    int64_t locked_bytes() const {
        std::lock_guard lk(mu_);
        return locked_bytes_;
    }

    size_t count() const {
        std::lock_guard lk(mu_);
        return entries_.size();
    }

private:
    struct Range {
        void*  addr = nullptr;
        size_t len  = 0;
    };

    static size_t page_size() {
        static const size_t ps = [] {
            const long p = ::sysconf(_SC_PAGESIZE);
            return p > 0 ? (size_t)p : (size_t)4096;
        }();
        return ps;
    }

    static int64_t read_mem_available() {
        FILE* f = std::fopen("/proc/meminfo", "r");
        if (!f) return -1;
        char buf[4096];
        const size_t n = std::fread(buf, 1, sizeof(buf) - 1, f);
        std::fclose(f);
        buf[n] = '\0';
        return PsiMemoryGuard::parse_mem_available_bytes(buf);
    }

    int64_t unlock_front_locked() {
        while (!order_.empty()) {
            const uint64_t k = order_.front();
            order_.pop_front();
            auto it = entries_.find(k);
            if (it == entries_.end()) continue;
            const int64_t len = (int64_t)it->second.len;
            if (!cfg_.dry_run) ::munlock(it->second.addr, it->second.len);
            locked_bytes_ -= len;
            entries_.erase(it);
            return len;
        }
        return 0;
    }

    Config cfg_{};
    mutable std::mutex mu_;
    std::unordered_map<uint64_t, Range> entries_;
    std::deque<uint64_t> order_;
    int64_t locked_bytes_ = 0;
};

}  /* namespace rad */
