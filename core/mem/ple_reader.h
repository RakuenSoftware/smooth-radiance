/* ple_reader.h -- Async O_DIRECT + io_uring 4 KiB page-coalesced reader with 8-way LRU
 * RowCache for 38+ GiB n-gram / Engram / PLE tables on NVMe (Basalt ple_reader.cpp).
 *
 * Bypasses the Linux page cache so huge sparse lookup tables never evict host expert pools,
 * caches hot rows in an 8-way set-associative RAM cache, and coalesces cache misses into
 * one batched DirectFile::read_batch() io_uring round-trip.
 */
#pragma once

#include "device/directio.h"
#include "rad_core.h"

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <unordered_map>
#include <vector>

namespace rad {

class PleReader {
public:
    static constexpr int kWays = 8;
    static constexpr int64_t kPage = DirectFile::alignment();

    struct Config {
        int64_t row_bytes   = 0;
        int64_t table_off   = 0;      /* byte offset of row 0 in file */
        int64_t cache_bytes = 64LL << 20;
    };

    PleReader() = default;
    ~PleReader() { close(); }
    PleReader(const PleReader&) = delete;
    PleReader& operator=(const PleReader&) = delete;

    int open(const char* path, const Config& c, bool allow_buffered = false) {
        close();
        if (!path || c.row_bytes <= 0 || c.table_off < 0) return RAD_E_INVAL;
        const int flags = RAD_DIO_READ | (allow_buffered ? RAD_DIO_ALLOW_BUFFERED : 0);
        const int rc = file_.open(path, flags);
        if (rc != RAD_OK) return rc;
        cfg_ = c;
        const int64_t total_slots = std::max<int64_t>(kWays, c.cache_bytes / std::max<int64_t>(1, c.row_bytes));
        n_sets_ = std::max<int64_t>(1, total_slots / kWays);
        /* Round n_sets_ down to power of 2 for fast bitmask indexing. */
        int64_t p2 = 1;
        while (p2 * 2 <= n_sets_) p2 <<= 1;
        n_sets_ = p2;
        tags_.assign((size_t)(n_sets_ * kWays), -1);
        stamp_.assign((size_t)(n_sets_ * kWays), 0);
        data_.assign((size_t)(n_sets_ * kWays * cfg_.row_bytes), 0);
        clock_ = 0;
        hits_ = misses_ = 0;
        return RAD_OK;
    }

    void close() {
        file_.close();
        tags_.clear();
        stamp_.clear();
        data_.clear();
        n_sets_ = 0;
    }

    bool is_open() const { return file_.is_open(); }
    uint64_t cache_hits() const { return hits_; }
    uint64_t cache_misses() const { return misses_; }

    /* Fetch `count` rows (`row_ids[0..count)`) into `dst[i * row_bytes]`.
     * Cache hits copy immediately; misses are coalesced by 4 KiB page and read in ONE
     * batched DirectFile::read_batch() io_uring round-trip. */
    int fetch_rows(const int64_t* row_ids, int count, void* dst_base) {
        if (!is_open() || !row_ids || !dst_base || count < 0) return RAD_E_INVAL;
        if (count == 0) return RAD_OK;

        struct Miss {
            int     out_idx;
            int64_t row_id;
            int64_t page_off;
            int64_t page_len;
            int64_t in_page_off;
        };
        std::vector<Miss> misses;
        uint8_t* dst = static_cast<uint8_t*>(dst_base);

        for (int i = 0; i < count; ++i) {
            const int64_t id = row_ids[i];
            if (id < 0) return RAD_E_INVAL;
            if (lookup_copy(id, dst + (size_t)i * (size_t)cfg_.row_bytes)) {
                ++hits_;
                continue;
            }
            ++misses_;
            const int64_t foff = cfg_.table_off + id * cfg_.row_bytes;
            const int64_t p0 = (foff / kPage) * kPage;
            const int64_t p1 = ((foff + cfg_.row_bytes + kPage - 1) / kPage) * kPage;
            misses.push_back({ i, id, p0, p1 - p0, foff - p0 });
        }
        if (misses.empty()) return RAD_OK;

        /* Coalesce identical page extents so multiple misses on the same 4 KiB page issue 1 read. */
        struct PageReq {
            int64_t off;
            int64_t len;
            size_t  buf_off;
        };
        std::vector<PageReq> pages;
        std::unordered_map<int64_t, size_t> page_idx;
        size_t total_buf = 0;
        for (const Miss& m : misses) {
            auto it = page_idx.find(m.page_off);
            if (it == page_idx.end()) {
                page_idx[m.page_off] = pages.size();
                pages.push_back({ m.page_off, m.page_len, total_buf });
                total_buf += (size_t)m.page_len;
            } else if (m.page_len > pages[it->second].len) {
                /* Straddling row needs a wider extent from the same page_off. */
                pages.push_back({ m.page_off, m.page_len, total_buf });
                page_idx[m.page_off] = pages.size() - 1;
                total_buf += (size_t)m.page_len;
            }
        }

        void* raw_buf = nullptr;
        if (::posix_memalign(&raw_buf, (size_t)kPage, total_buf) != 0 || !raw_buf)
            return RAD_E_NOMEM;
        uint8_t* pbuf = static_cast<uint8_t*>(raw_buf);

        std::vector<DirectRead> ops;
        ops.reserve(pages.size());
        for (const PageReq& pr : pages) ops.push_back({ pbuf + pr.buf_off, pr.off, pr.len });

        const int rc = file_.read_batch(ops.data(), (int)ops.size());
        if (rc == RAD_OK) {
            for (const Miss& m : misses) {
                const PageReq& pr = pages[page_idx[m.page_off]];
                const uint8_t* src = pbuf + pr.buf_off + m.in_page_off;
                std::memcpy(dst + (size_t)m.out_idx * (size_t)cfg_.row_bytes, src, (size_t)cfg_.row_bytes);
                insert_cache(m.row_id, src);
            }
        }
        std::free(raw_buf);
        return rc;
    }

private:
    int64_t set_of(int64_t id) const {
        const uint64_t h = (uint64_t)id * 0x9E3779B97F4A7C15ull;
        return (int64_t)((h >> 32) & (uint64_t)(n_sets_ - 1));
    }

    bool lookup_copy(int64_t id, uint8_t* dst) {
        if (n_sets_ <= 0) return false;
        const int64_t base = set_of(id) * kWays;
        for (int w = 0; w < kWays; ++w) {
            if (tags_[(size_t)(base + w)] == id) {
                stamp_[(size_t)(base + w)] = ++clock_;
                std::memcpy(dst, data_.data() + (size_t)(base + w) * (size_t)cfg_.row_bytes,
                            (size_t)cfg_.row_bytes);
                return true;
            }
        }
        return false;
    }

    void insert_cache(int64_t id, const uint8_t* src) {
        if (n_sets_ <= 0) return;
        const int64_t base = set_of(id) * kWays;
        int victim = 0;
        uint64_t best = UINT64_MAX;
        for (int w = 0; w < kWays; ++w) {
            if (tags_[(size_t)(base + w)] == id) { victim = w; break; }
            if (tags_[(size_t)(base + w)] < 0)   { victim = w; break; }
            if (stamp_[(size_t)(base + w)] < best) { best = stamp_[(size_t)(base + w)]; victim = w; }
        }
        tags_[(size_t)(base + victim)] = id;
        stamp_[(size_t)(base + victim)] = ++clock_;
        std::memcpy(data_.data() + (size_t)(base + victim) * (size_t)cfg_.row_bytes, src,
                    (size_t)cfg_.row_bytes);
    }

    DirectFile           file_;
    Config               cfg_{};
    int64_t              n_sets_ = 0;
    uint64_t             clock_  = 0;
    uint64_t             hits_   = 0;
    uint64_t             misses_ = 0;
    std::vector<int64_t> tags_;
    std::vector<uint64_t> stamp_;
    std::vector<uint8_t> data_;
};

}  /* namespace rad */
