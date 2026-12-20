/* disk_store.cpp -- content-addressed NVMe disk tier for evicted KV blocks & GDN checkpoints. */
#include "mem/disk_store.h"
#include "mem/kv_swap.h"
#include "device/directio.h"
#include "rad_internal.h"

#include <algorithm>
#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <cstring>

#include <dirent.h>
#include <sys/stat.h>
#include <sys/statvfs.h>
#include <unistd.h>

namespace rad {
namespace {

constexpr uint64_t kDiskMagic      = 0x5241444B56445331ULL; /* "RADKVDS1" */
constexpr uint32_t kDiskVersion    = 1u;
constexpr int64_t  kHeaderBytes    = 4096;
constexpr int64_t  kChecksumChunk  = 1LL << 20;             /* 1 MiB per chunk checksum */
constexpr int      kMaxChunks      = 504;                   /* fits in 4096-byte header */

struct alignas(4096) DiskHeader {
    uint64_t magic;
    uint32_t version;
    uint32_t kind;
    uint64_t key_hi;
    uint64_t key_lo;
    int64_t  payload_bytes;
    uint32_t n_chunks;
    uint32_t reserved;
    uint64_t header_hash;
    uint64_t chunk_hash[kMaxChunks];
};
static_assert(sizeof(DiskHeader) <= (size_t)kHeaderBytes, "DiskHeader exceeds 4096 bytes");

uint64_t fnv1a_64(const void* data, size_t n) {
    const auto* p = static_cast<const uint8_t*>(data);
    uint64_t h = 14695981039346656037ULL;
    for (size_t i = 0; i < n; ++i) {
        h ^= (uint64_t)p[i];
        h *= 1099511628211ULL;
    }
    return h;
}

bool parse_hex64(const char* s, uint64_t* out) {
    uint64_t v = 0;
    for (int i = 0; i < 16; ++i) {
        const char c = s[i];
        uint64_t d = 0;
        if (c >= '0' && c <= '9') d = (uint64_t)(c - '0');
        else if (c >= 'a' && c <= 'f') d = (uint64_t)(c - 'a' + 10);
        else if (c >= 'A' && c <= 'F') d = (uint64_t)(c - 'A' + 10);
        else return false;
        v = (v << 4) | d;
    }
    *out = v;
    return true;
}

int ensure_dir(const std::string& dir) {
    if (dir.empty()) return RAD_E_INVAL;
    struct stat st{};
    if (::stat(dir.c_str(), &st) == 0)
        return S_ISDIR(st.st_mode) ? RAD_OK : RAD_E_IO;
    if (::mkdir(dir.c_str(), 0700) == 0 || errno == EEXIST) return RAD_OK;
    return RAD_E_IO;
}

}  /* namespace */

KvDiskStore::~KvDiskStore() { close(); }

std::string KvDiskStore::path_for(const Key& k) const {
    char name[64];
    const char* pfx = (k.kind == Kind::KvBlock) ? "kv" : "ck";
    const char* ext = (k.kind == Kind::KvBlock) ? "rkb" : "rks";
    std::snprintf(name, sizeof(name), "%s-%016llx%016llx.%s",
                  pfx, (unsigned long long)k.hash.hi, (unsigned long long)k.hash.lo, ext);
    if (!cfg_.dir.empty() && cfg_.dir.back() == '/') return cfg_.dir + name;
    return cfg_.dir + "/" + name;
}

bool KvDiskStore::volume_has_room(int64_t need_bytes) const {
    if (cfg_.min_free_bytes <= 0) return true;
    struct statvfs v{};
    if (::statvfs(cfg_.dir.c_str(), &v) != 0) return false;
    const int64_t avail = (int64_t)v.f_bavail * (int64_t)v.f_frsize;
    return avail >= cfg_.min_free_bytes + need_bytes;
}

void KvDiskStore::scan_existing_locked() {
    DIR* d = ::opendir(cfg_.dir.c_str());
    if (!d) return;
    struct Found { Key key; int64_t disk_bytes; time_t mtime; };
    std::vector<Found> found;
    while (struct dirent* e = ::readdir(d)) {
        const std::string nm(e->d_name);
        if (nm == "." || nm == "..") continue;
        const std::string full = cfg_.dir + "/" + nm;
        /* Clean up interrupted atomic writes from a prior crash. */
        if (nm.size() > 4 && nm.compare(nm.size() - 4, 4, ".tmp") == 0) {
            ::unlink(full.c_str());
            continue;
        }
        /* Expected: "kv-<32 hex>.rkb" or "ck-<32 hex>.rks" (39 chars). */
        if (nm.size() != 39) continue;
        Kind kind;
        if (nm.compare(0, 3, "kv-") == 0 && nm.compare(35, 4, ".rkb") == 0) kind = Kind::KvBlock;
        else if (nm.compare(0, 3, "ck-") == 0 && nm.compare(35, 4, ".rks") == 0) kind = Kind::Checkpoint;
        else continue;
        BlockHash h{};
        if (!parse_hex64(nm.c_str() + 3, &h.hi) || !parse_hex64(nm.c_str() + 19, &h.lo)) continue;
        struct stat st{};
        if (::stat(full.c_str(), &st) != 0 || !S_ISREG(st.st_mode) || st.st_size < kHeaderBytes) {
            ::unlink(full.c_str());
            continue;
        }
        found.push_back(Found{ Key{kind, h}, (int64_t)st.st_size, st.st_mtime });
    }
    ::closedir(d);

    /* Sort newest first so lru_.front() is MRU and lru_.back() is oldest victim. */
    std::sort(found.begin(), found.end(), [](const Found& a, const Found& b) {
        return a.mtime > b.mtime;
    });
    for (const Found& f : found) {
        if (bytes_on_disk_ + f.disk_bytes > cfg_.cap_bytes) {
            ::unlink(path_for(f.key).c_str());
            ++stats_.evictions;
            continue;
        }
        lru_.push_back(DiskEntry{ f.key, f.disk_bytes, f.disk_bytes - kHeaderBytes });
        auto it = std::prev(lru_.end());
        index_[f.key] = it;
        bytes_on_disk_ += f.disk_bytes;
    }
}

int KvDiskStore::open(const Config& cfg) {
    close();
    if (cfg.dir.empty() || cfg.cap_bytes <= 0) return RAD_OK;
    RAD_TRY(ensure_dir(cfg.dir));

    {
        std::lock_guard<std::mutex> lk(mu_);
        cfg_ = cfg;
        if (cfg_.queue_cap_bytes <= 0) cfg_.queue_cap_bytes = 256LL << 20;
        stop_ = false;
        writing_ = false;
        queue_.clear();
        pending_.clear();
        queue_bytes_ = 0;
        lru_.clear();
        index_.clear();
        bytes_on_disk_ = 0;
        stats_ = Stats{};
        scan_existing_locked();
    }
    open_.store(true, std::memory_order_release);
    writer_ = std::thread(&KvDiskStore::writer_loop, this);
    return RAD_OK;
}

void KvDiskStore::close() {
    if (!open_.exchange(false, std::memory_order_acq_rel)) return;
    {
        std::lock_guard<std::mutex> lk(mu_);
        stop_ = true;
    }
    cv_.notify_all();
    if (writer_.joinable()) writer_.join();
    std::lock_guard<std::mutex> lk(mu_);
    queue_.clear();
    pending_.clear();
    queue_bytes_ = 0;
    lru_.clear();
    index_.clear();
    bytes_on_disk_ = 0;
}

bool KvDiskStore::put_async(Kind kind, const BlockHash& key, const void* data, int64_t bytes) {
    if (!open_.load(std::memory_order_acquire) || !data || bytes <= 0) return false;
    const int64_t max_payload = (int64_t)kMaxChunks * kChecksumChunk;
    if (bytes > max_payload) return false;

    const Key k{ kind, key };
    std::lock_guard<std::mutex> lk(mu_);
    if (stop_) return false;
    if (pending_.find(k) != pending_.end() || index_.find(k) != index_.end()) {
        ++stats_.dedup_skips;
        return true;
    }
    if (queue_bytes_ + bytes > cfg_.queue_cap_bytes) {
        ++stats_.queue_drops;
        return false;
    }

    auto buf = std::make_shared<std::vector<uint8_t>>((size_t)bytes);
    std::memcpy(buf->data(), data, (size_t)bytes);
    queue_.push_back(PendingItem{ k, buf, bytes });
    pending_[k] = buf;
    queue_bytes_ += bytes;
    ++stats_.puts;
    cv_.notify_one();
    return true;
}

bool KvDiskStore::contains(Kind kind, const BlockHash& key) const {
    if (!open_.load(std::memory_order_acquire)) return false;
    const Key k{ kind, key };
    std::lock_guard<std::mutex> lk(mu_);
    return pending_.find(k) != pending_.end() || index_.find(k) != index_.end();
}

int KvDiskStore::get(Kind kind, const BlockHash& key, void* dst, int64_t bytes) {
    if (!open_.load(std::memory_order_acquire)) return RAD_E_NOTFOUND;
    if (!dst || bytes <= 0) return RAD_E_INVAL;
    const Key k{ kind, key };
    std::string path;

    {
        std::lock_guard<std::mutex> lk(mu_);
        /* Fast path: KvQueuedRead — serve directly from pending async write queue! */
        auto pit = pending_.find(k);
        if (pit != pending_.end()) {
            if ((int64_t)pit->second->size() != bytes) {
                ++stats_.misses;
                return RAD_E_NOTFOUND;
            }
            std::memcpy(dst, pit->second->data(), (size_t)bytes);
            ++stats_.queue_hits;
            return RAD_OK;
        }
        auto it = index_.find(k);
        if (it == index_.end()) {
            ++stats_.misses;
            return RAD_E_NOTFOUND;
        }
        /* Touch LRU. */
        lru_.splice(lru_.begin(), lru_, it->second);
        path = path_for(k);
    }

    /* Read from NVMe outside the lock, verifying header + per-1 MiB chunk checksums. */
    DirectFile f;
    const int dflags = RAD_DIO_READ | (cfg_.allow_buffered ? RAD_DIO_ALLOW_BUFFERED : 0);
    if (f.open(path.c_str(), dflags) != RAD_OK) {
        std::lock_guard<std::mutex> lk(mu_);
        auto it = index_.find(k);
        if (it != index_.end()) {
            bytes_on_disk_ -= it->second->disk_bytes;
            lru_.erase(it->second);
            index_.erase(it);
        }
        ++stats_.misses;
        return RAD_E_NOTFOUND;
    }

    const int64_t aligned_payload = align_up(bytes, DirectFile::alignment());
    const int64_t total_bytes = kHeaderBytes + aligned_payload;
    void* raw = nullptr;
    if (::posix_memalign(&raw, (size_t)DirectFile::alignment(), (size_t)total_bytes) != 0 || !raw) {
        f.close();
        return RAD_E_NOMEM;
    }
    const int rc = f.read_at(raw, 0, total_bytes);
    f.drop_page_cache(0, total_bytes);
    f.close();

    bool valid = (rc == RAD_OK);
    if (valid) {
        const auto* hdr = static_cast<const DiskHeader*>(raw);
        const uint32_t want_chunks = (uint32_t)((bytes + kChecksumChunk - 1) / kChecksumChunk);
        if (hdr->magic != kDiskMagic || hdr->version != kDiskVersion ||
            hdr->kind != (uint32_t)kind || hdr->key_hi != key.hi || hdr->key_lo != key.lo ||
            hdr->payload_bytes != bytes || hdr->n_chunks != want_chunks ||
            want_chunks > (uint32_t)kMaxChunks) {
            valid = false;
        } else {
            const uint8_t* payload = static_cast<const uint8_t*>(raw) + kHeaderBytes;
            for (uint32_t c = 0; c < want_chunks; ++c) {
                const int64_t off = (int64_t)c * kChecksumChunk;
                const size_t len = (size_t)std::min(kChecksumChunk, bytes - off);
                if (fnv1a_64(payload + off, len) != hdr->chunk_hash[c]) {
                    valid = false;
                    break;
                }
            }
            if (valid) std::memcpy(dst, payload, (size_t)bytes);
        }
    }
    std::free(raw);

    if (!valid) {
        /* Fail closed (drop_read): unlink corrupted/truncated file and drop from index. */
        ::unlink(path.c_str());
        std::lock_guard<std::mutex> lk(mu_);
        auto it = index_.find(k);
        if (it != index_.end()) {
            bytes_on_disk_ -= it->second->disk_bytes;
            lru_.erase(it->second);
            index_.erase(it);
        }
        ++stats_.corrupt_drops;
        ++stats_.misses;
        return RAD_E_NOTFOUND;
    }

    std::lock_guard<std::mutex> lk(mu_);
    ++stats_.disk_hits;
    return RAD_OK;
}

void KvDiskStore::erase(Kind kind, const BlockHash& key) {
    const Key k{ kind, key };
    std::string path;
    {
        std::lock_guard<std::mutex> lk(mu_);
        auto pit = pending_.find(k);
        if (pit != pending_.end()) {
            queue_bytes_ -= (int64_t)pit->second->size();
            pending_.erase(pit);
        }
        auto it = index_.find(k);
        if (it != index_.end()) {
            bytes_on_disk_ -= it->second->disk_bytes;
            lru_.erase(it->second);
            index_.erase(it);
            path = path_for(k);
        }
    }
    if (!path.empty()) ::unlink(path.c_str());
}

void KvDiskStore::flush() {
    std::unique_lock<std::mutex> lk(mu_);
    flush_cv_.wait(lk, [this] { return queue_.empty() && !writing_; });
}

KvDiskStore::Stats KvDiskStore::stats() const {
    std::lock_guard<std::mutex> lk(mu_);
    Stats s = stats_;
    s.bytes_on_disk = bytes_on_disk_;
    s.queue_bytes = queue_bytes_;
    s.entries = (int64_t)index_.size();
    return s;
}

void KvDiskStore::evict_to_fit_locked(int64_t need_bytes) {
    bool evicted = false;
    while (!lru_.empty() && (bytes_on_disk_ + need_bytes > cfg_.cap_bytes || !volume_has_room(need_bytes))) {
        const DiskEntry victim = lru_.back();
        lru_.pop_back();
        index_.erase(victim.key);
        bytes_on_disk_ -= victim.disk_bytes;
        ++stats_.evictions;
        ::unlink(path_for(victim.key).c_str());
        evicted = true;
    }
    if (evicted) release_park_heap();
}

int KvDiskStore::write_one(const PendingItem& item, int64_t* out_disk_bytes) {
    const int64_t aligned_payload = align_up(item.bytes, DirectFile::alignment());
    const int64_t total_bytes = kHeaderBytes + aligned_payload;
    if (out_disk_bytes) *out_disk_bytes = total_bytes;

    void* raw = nullptr;
    if (::posix_memalign(&raw, (size_t)DirectFile::alignment(), (size_t)total_bytes) != 0 || !raw)
        return RAD_E_NOMEM;
    std::memset(raw, 0, (size_t)kHeaderBytes);
    auto* hdr = static_cast<DiskHeader*>(raw);
    hdr->magic = kDiskMagic;
    hdr->version = kDiskVersion;
    hdr->kind = (uint32_t)item.key.kind;
    hdr->key_hi = item.key.hash.hi;
    hdr->key_lo = item.key.hash.lo;
    hdr->payload_bytes = item.bytes;
    const uint32_t n_chunks = (uint32_t)((item.bytes + kChecksumChunk - 1) / kChecksumChunk);
    hdr->n_chunks = n_chunks;

    uint8_t* payload = static_cast<uint8_t*>(raw) + kHeaderBytes;
    std::memcpy(payload, item.data->data(), (size_t)item.bytes);
    if (aligned_payload > item.bytes)
        std::memset(payload + item.bytes, 0, (size_t)(aligned_payload - item.bytes));
    for (uint32_t c = 0; c < n_chunks; ++c) {
        const int64_t off = (int64_t)c * kChecksumChunk;
        const size_t len = (size_t)std::min(kChecksumChunk, item.bytes - off);
        hdr->chunk_hash[c] = fnv1a_64(payload + off, len);
    }

    const std::string final_path = path_for(item.key);
    const std::string tmp_path = final_path + ".tmp";
    DirectFile fw;
    const int dflags = RAD_DIO_WRITE | RAD_DIO_CREATE | RAD_DIO_TRUNC |
                       (cfg_.allow_buffered ? RAD_DIO_ALLOW_BUFFERED : 0);
    int rc = fw.open(tmp_path.c_str(), dflags);
    if (rc == RAD_OK) {
        rc = fw.write_at(raw, 0, total_bytes);
        fw.drop_page_cache(0, total_bytes);
        fw.close();
    }
    std::free(raw);

    if (rc != RAD_OK) {
        ::unlink(tmp_path.c_str());
        return rc;
    }
    if (::rename(tmp_path.c_str(), final_path.c_str()) != 0) {
        ::unlink(tmp_path.c_str());
        return RAD_E_IO;
    }
    return RAD_OK;
}

void KvDiskStore::writer_loop() {
    for (;;) {
        PendingItem item;
        {
            std::unique_lock<std::mutex> lk(mu_);
            cv_.wait(lk, [this] { return stop_ || !queue_.empty(); });
            if (stop_ && queue_.empty()) break;
            item = std::move(queue_.front());
            queue_.pop_front();
            /* Skip if erased while queued. */
            if (pending_.find(item.key) == pending_.end()) {
                if (queue_.empty()) flush_cv_.notify_all();
                continue;
            }
            writing_ = true;
        }

        const int64_t need_disk = kHeaderBytes + align_up(item.bytes, DirectFile::alignment());
        bool can_write = true;
        {
            std::lock_guard<std::mutex> lk(mu_);
            evict_to_fit_locked(need_disk);
            if (need_disk > cfg_.cap_bytes || !volume_has_room(need_disk)) {
                ++stats_.free_floor_skips;
                can_write = false;
            }
        }

        int64_t disk_bytes = 0;
        const int rc = can_write ? write_one(item, &disk_bytes) : RAD_E_NOMEM;

        {
            std::lock_guard<std::mutex> lk(mu_);
            auto pit = pending_.find(item.key);
            if (pit != pending_.end()) {
                queue_bytes_ -= item.bytes;
                pending_.erase(pit);
            }
            if (rc == RAD_OK && index_.find(item.key) == index_.end()) {
                lru_.push_front(DiskEntry{ item.key, disk_bytes, item.bytes });
                index_[item.key] = lru_.begin();
                bytes_on_disk_ += disk_bytes;
            }
            writing_ = false;
            if (queue_.empty()) flush_cv_.notify_all();
        }
    }
}

}  /* namespace rad */
