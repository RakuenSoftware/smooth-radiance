/* file_reads.h -- Async background O_DIRECT FileReads worker & non-evicting 2-bank decode
 * fetch scratch ring (Basalt file_reads.cpp / expert_tier_ram.cpp:open_fetch_scratch).
 *
 * Overlaps NVMe expert misses with GPU/CPU compute on a dedicated background thread using
 * DirectFile::read_at / read_batch, returning futures/tickets so the dispatch thread never
 * stalls synchronously on NVMe I/O. FetchScratchRing manages a double-buffered 2-bank VRAM
 * scratch for one-off decode misses that must not evict hot LRU expert cache slots.
 */
#pragma once

#include "device/directio.h"
#include "rad_core.h"

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <memory>
#include <mutex>
#include <thread>
#include <vector>

namespace rad {

class AsyncFileReads {
public:
    struct Ticket {
        std::mutex              mu;
        std::condition_variable cv;
        bool                    done = false;
        int                     rc   = RAD_OK;

        int wait() {
            std::unique_lock lk(mu);
            cv.wait(lk, [&] { return done; });
            return rc;
        }
    };

    AsyncFileReads() = default;
    ~AsyncFileReads() { stop(); }
    AsyncFileReads(const AsyncFileReads&) = delete;
    AsyncFileReads& operator=(const AsyncFileReads&) = delete;

    void start() {
        std::lock_guard lk(mu_);
        if (running_) return;
        running_ = true;
        worker_ = std::thread([this] { loop(); });
    }

    void stop() {
        {
            std::lock_guard lk(mu_);
            if (!running_) return;
            running_ = false;
        }
        cv_.notify_all();
        if (worker_.joinable()) worker_.join();
    }

    std::shared_ptr<Ticket> submit(DirectFile* file, std::vector<DirectRead> ops) {
        auto t = std::make_shared<Ticket>();
        if (!file || ops.empty()) {
            t->done = true;
            t->rc = file ? RAD_OK : RAD_E_INVAL;
            return t;
        }
        {
            std::lock_guard lk(mu_);
            if (!running_) {
                running_ = true;
                worker_ = std::thread([this] { loop(); });
            }
            q_.push_back({ file, std::move(ops), t });
        }
        cv_.notify_one();
        return t;
    }

private:
    struct Job {
        DirectFile*             file;
        std::vector<DirectRead> ops;
        std::shared_ptr<Ticket> ticket;
    };

    void loop() {
        for (;;) {
            Job job;
            {
                std::unique_lock lk(mu_);
                cv_.wait(lk, [&] { return !running_ || !q_.empty(); });
                if (!running_ && q_.empty()) return;
                job = std::move(q_.front());
                q_.pop_front();
            }
            const int rc = job.file->read_batch(job.ops.data(), (int)job.ops.size());
            {
                std::lock_guard lk(job.ticket->mu);
                job.ticket->rc = rc;
                job.ticket->done = true;
            }
            job.ticket->cv.notify_all();
        }
    }

    std::mutex              mu_;
    std::condition_variable cv_;
    bool                    running_ = false;
    std::deque<Job>         q_;
    std::thread             worker_;
};

/* Double-buffered 2-bank non-evicting decode fetch scratch (Basalt open_fetch_scratch).
 * Allocates offsets within a flat scratch buffer without evicting permanent LRU expert slots. */
class FetchScratchRing {
public:
    static constexpr int kBanks = 2;

    void init(int64_t bank_bytes, int64_t align = 4096) {
        bank_bytes_ = bank_bytes;
        align_ = align > 0 ? align : 4096;
        bank_ = 0;
        cursor_[0] = cursor_[1] = 0;
    }

    void flip_bank() {
        bank_ = 1 - bank_;
        cursor_[bank_] = 0;
    }

    /* Returns byte offset within the flat [2 * bank_bytes_] buffer, or -1 if full. */
    int64_t alloc(int64_t bytes) {
        if (bytes <= 0 || bank_bytes_ <= 0) return -1;
        const int64_t aligned = (bytes + align_ - 1) & ~(align_ - 1);
        if (cursor_[bank_] + aligned > bank_bytes_) return -1;
        const int64_t off = (int64_t)bank_ * bank_bytes_ + cursor_[bank_];
        cursor_[bank_] += aligned;
        return off;
    }

    int     current_bank() const { return bank_; }
    int64_t bank_used() const    { return cursor_[bank_]; }
    int64_t bank_bytes() const   { return bank_bytes_; }

private:
    int64_t bank_bytes_ = 0;
    int64_t align_      = 4096;
    int     bank_       = 0;
    int64_t cursor_[kBanks] = { 0, 0 };
};

}  /* namespace rad */
