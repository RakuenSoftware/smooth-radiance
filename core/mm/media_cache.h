/* media_cache.h -- Content-addressed SHA-256 MediaPreprocessCache with singleflight dedup &
 * bounded live-memory gate, bounded vision execution windowing + LPT multi-rank balancing,
 * Inkling-2-Mini exact 257-entry double-round BF16 pixel LUT + truncated-JPEG EOI repair, and
 * unified mRoPE position validation
 * (ported from Neroued/ninfer src/models/common/{frontend/media_cache.cpp,vision/window.cpp},
 *  src/models/inkling2/frontend/processor.cpp, and Basalt src/vision/mrope_positions.cpp).
 */
#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstring>
#include <functional>
#include <list>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

namespace rad::mm {

/* ================================================================== Compact SHA-256 */
struct Sha256Digest {
    std::array<uint8_t, 32> bytes{};
    bool operator==(const Sha256Digest& o) const { return bytes == o.bytes; }
};

struct Sha256DigestHash {
    size_t operator()(const Sha256Digest& d) const noexcept {
        uint64_t h = 0;
        std::memcpy(&h, d.bytes.data(), sizeof(h));
        return (size_t)h;
    }
};

inline Sha256Digest sha256_bytes(const uint8_t* data, size_t len) {
    static constexpr uint32_t K[64] = {
        0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u, 0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
        0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u, 0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
        0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu, 0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
        0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u, 0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
        0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u, 0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
        0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u, 0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
        0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u, 0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
        0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u, 0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u,
    };
    auto rotr = [](uint32_t x, unsigned n) -> uint32_t { return (x >> n) | (x << (32u - n)); };

    uint32_t H[8] = {
        0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
        0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u,
    };
    auto compress = [&](const uint8_t blk[64]) {
        uint32_t w[64];
        for (int i = 0; i < 16; ++i) {
            w[i] = ((uint32_t)blk[i * 4] << 24) | ((uint32_t)blk[i * 4 + 1] << 16) |
                   ((uint32_t)blk[i * 4 + 2] << 8) | (uint32_t)blk[i * 4 + 3];
        }
        for (int i = 16; i < 64; ++i) {
            const uint32_t s0 = rotr(w[i - 15], 7) ^ rotr(w[i - 15], 18) ^ (w[i - 15] >> 3);
            const uint32_t s1 = rotr(w[i - 2], 17) ^ rotr(w[i - 2], 19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16] + s0 + w[i - 7] + s1;
        }
        uint32_t a = H[0], b = H[1], c = H[2], d = H[3], e = H[4], f = H[5], g = H[6], h = H[7];
        for (int i = 0; i < 64; ++i) {
            const uint32_t S1 = rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25);
            const uint32_t ch = (e & f) ^ ((~e) & g);
            const uint32_t t1 = h + S1 + ch + K[i] + w[i];
            const uint32_t S0 = rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22);
            const uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
            const uint32_t t2 = S0 + maj;
            h = g; g = f; f = e; e = d + t1;
            d = c; c = b; b = a; a = t1 + t2;
        }
        H[0] += a; H[1] += b; H[2] += c; H[3] += d;
        H[4] += e; H[5] += f; H[6] += g; H[7] += h;
    };

    size_t off = 0;
    while (off + 64 <= len) {
        compress(data + off);
        off += 64;
    }
    uint8_t tail[128] = {};
    const size_t rem = len - off;
    if (rem > 0 && data) std::memcpy(tail, data + off, rem);
    tail[rem] = 0x80u;
    const size_t total_blk = (rem < 56) ? 64 : 128;
    const uint64_t bit_len = (uint64_t)len * 8ull;
    for (int i = 0; i < 8; ++i)
        tail[total_blk - 8 + (size_t)i] = (uint8_t)((bit_len >> (56 - i * 8)) & 0xffu);
    compress(tail);
    if (total_blk == 128) compress(tail + 64);

    Sha256Digest out{};
    for (int i = 0; i < 8; ++i) {
        out.bytes[(size_t)(i * 4 + 0)] = (uint8_t)((H[i] >> 24) & 0xffu);
        out.bytes[(size_t)(i * 4 + 1)] = (uint8_t)((H[i] >> 16) & 0xffu);
        out.bytes[(size_t)(i * 4 + 2)] = (uint8_t)((H[i] >> 8) & 0xffu);
        out.bytes[(size_t)(i * 4 + 3)] = (uint8_t)(H[i] & 0xffu);
    }
    return out;
}

/* ================================================================== 1. SHA-256 MediaPreprocessCache */
struct MediaCacheKey {
    Sha256Digest digest;
    uint32_t     modality = 0;   /* 0 = image, 1 = video, 2 = audio */
    uint32_t     profile  = 0;   /* preprocessing profile / grid hash */

    bool operator==(const MediaCacheKey& o) const {
        return modality == o.modality && profile == o.profile && digest == o.digest;
    }
};

struct MediaCacheKeyHash {
    size_t operator()(const MediaCacheKey& k) const noexcept {
        size_t h = Sha256DigestHash{}(k.digest);
        h ^= ((size_t)k.modality * 0x9e3779b97f4a7c15ull) + ((size_t)k.profile << 16);
        return h;
    }
};

struct CachedMediaPayload {
    std::vector<uint16_t> bf16_patches;
    int32_t               grid_t = 1;
    int32_t               grid_h = 0;
    int32_t               grid_w = 0;
    size_t                bytes() const { return bf16_patches.size() * sizeof(uint16_t) + 64; }
};

/* Thread-safe content-addressed LRU preprocess cache with singleflight deduplication so
 * concurrent multi-turn VLM requests referencing the same image decode & resize it only once. */
class MediaPreprocessCache {
public:
    explicit MediaPreprocessCache(size_t max_bytes = 512ull * 1024 * 1024)
        : max_bytes_(max_bytes) {}

    static MediaPreprocessCache& instance() {
        static MediaPreprocessCache c;
        return c;
    }

    struct Stats {
        uint64_t hits         = 0;
        uint64_t misses       = 0;
        uint64_t coalesced    = 0;
        uint64_t evictions    = 0;
    };

    /* Lookup or compute via singleflight `produce_fn()`. Concurrent callers for the exact same key
     * wait on the single leader flight instead of duplicating CPU decode/bicubic/patchify work. */
    template <class ProduceFn>
    std::shared_ptr<const CachedMediaPayload> get_or_compute(const MediaCacheKey& key,
                                                             ProduceFn&& produce_fn) {
        std::shared_ptr<Flight> flight;
        bool is_leader = false;
        {
            std::unique_lock<std::mutex> lk(mu_);
            auto it = entries_.find(key);
            if (it != entries_.end()) {
                lru_.splice(lru_.begin(), lru_, it->second.lru_it);
                ++stats_.hits;
                return it->second.payload;
            }
            auto fit = flights_.find(key);
            if (fit != flights_.end()) {
                flight = fit->second;
                ++stats_.coalesced;
            } else {
                flight = std::make_shared<Flight>();
                flights_.emplace(key, flight);
                is_leader = true;
                ++stats_.misses;
            }
        }

        if (!is_leader) {
            std::unique_lock<std::mutex> flk(flight->mu);
            flight->cv.wait(flk, [&] { return flight->done; });
            return flight->result;
        }

        std::shared_ptr<const CachedMediaPayload> produced = produce_fn();
        {
            std::lock_guard<std::mutex> lk(mu_);
            flights_.erase(key);
            if (produced && (max_bytes_ == 0 || produced->bytes() <= max_bytes_)) {
                insert_locked(key, produced);
            }
        }
        {
            std::lock_guard<std::mutex> flk(flight->mu);
            flight->result = produced;
            flight->done = true;
        }
        flight->cv.notify_all();
        return produced;
    }

    std::shared_ptr<const CachedMediaPayload> lookup(const MediaCacheKey& key) {
        std::lock_guard<std::mutex> lk(mu_);
        auto it = entries_.find(key);
        if (it == entries_.end()) return nullptr;
        lru_.splice(lru_.begin(), lru_, it->second.lru_it);
        ++stats_.hits;
        return it->second.payload;
    }

    void put(const MediaCacheKey& key, std::shared_ptr<const CachedMediaPayload> payload) {
        if (!payload) return;
        std::lock_guard<std::mutex> lk(mu_);
        if (max_bytes_ == 0 || payload->bytes() <= max_bytes_)
            insert_locked(key, payload);
    }

    size_t current_bytes() const {
        std::lock_guard<std::mutex> lk(mu_);
        return current_bytes_;
    }

    Stats stats() const {
        std::lock_guard<std::mutex> lk(mu_);
        return stats_;
    }

    void clear() {
        std::lock_guard<std::mutex> lk(mu_);
        entries_.clear();
        lru_.clear();
        current_bytes_ = 0;
    }

private:
    struct Flight {
        std::mutex mu;
        std::condition_variable cv;
        bool done = false;
        std::shared_ptr<const CachedMediaPayload> result;
    };
    struct Entry {
        std::shared_ptr<const CachedMediaPayload> payload;
        size_t bytes = 0;
        std::list<MediaCacheKey>::iterator lru_it;
    };

    void insert_locked(const MediaCacheKey& key, const std::shared_ptr<const CachedMediaPayload>& p) {
        const size_t b = p->bytes();
        auto old = entries_.find(key);
        if (old != entries_.end()) {
            current_bytes_ -= old->second.bytes;
            lru_.erase(old->second.lru_it);
            entries_.erase(old);
        }
        while (!lru_.empty() && max_bytes_ > 0 && current_bytes_ + b > max_bytes_) {
            const MediaCacheKey victim = lru_.back();
            lru_.pop_back();
            auto vit = entries_.find(victim);
            if (vit != entries_.end()) {
                current_bytes_ -= vit->second.bytes;
                entries_.erase(vit);
                ++stats_.evictions;
            }
        }
        lru_.push_front(key);
        entries_.emplace(key, Entry{ p, b, lru_.begin() });
        current_bytes_ += b;
    }

    mutable std::mutex mu_;
    size_t max_bytes_     = 0;
    size_t current_bytes_ = 0;
    std::list<MediaCacheKey> lru_;
    std::unordered_map<MediaCacheKey, Entry, MediaCacheKeyHash> entries_;
    std::unordered_map<MediaCacheKey, std::shared_ptr<Flight>, MediaCacheKeyHash> flights_;
    Stats stats_{};
};

/* ================================================================== 2. Vision Windowing & LPT */
struct VisionItemSpec {
    int32_t item_id   = 0;
    int32_t patch_cnt = 0;   /* H * W patches (feature rows) */
    int32_t cls_toks  = 1;   /* extra CLS/register tokens */

    uint64_t attention_cost() const {
        const uint64_t n = (uint64_t)std::max(1, patch_cnt + cls_toks);
        return n * n;
    }
};

struct VisionWindow {
    std::vector<int32_t> item_indices;
    int32_t              total_patches = 0;
};

/* Pack multi-image/video items into bounded ViT feature-capacity windows so activations never
 * exceed VRAM budgets (NInfer vision/window.cpp:47-170). */
inline std::vector<VisionWindow> plan_vision_windows(const std::vector<VisionItemSpec>& items,
                                                     int32_t max_window_patches) {
    std::vector<VisionWindow> out;
    if (items.empty() || max_window_patches <= 0) return out;
    VisionWindow cur{};
    for (size_t i = 0; i < items.size(); ++i) {
        const int32_t p = std::max(1, items[i].patch_cnt);
        if (!cur.item_indices.empty() && cur.total_patches + p > max_window_patches) {
            out.push_back(std::move(cur));
            cur = VisionWindow{};
        }
        cur.item_indices.push_back((int32_t)i);
        cur.total_patches += p;
    }
    if (!cur.item_indices.empty()) out.push_back(std::move(cur));
    return out;
}

/* Longest Processing Time First (LPT) multi-rank load balancer sorted by quadratic attention
 * cost ((H*W + cls)^2) to eliminate straggler ranks on multi-GPU vision prompts. */
inline std::vector<std::vector<int32_t>> balance_vision_lpt(const std::vector<VisionItemSpec>& items,
                                                            int n_ranks) {
    const int R = std::max(1, n_ranks);
    std::vector<std::vector<int32_t>> bins((size_t)R);
    std::vector<uint64_t> loads((size_t)R, 0);
    std::vector<int32_t> order(items.size());
    for (size_t i = 0; i < items.size(); ++i) order[i] = (int32_t)i;
    std::stable_sort(order.begin(), order.end(), [&](int32_t a, int32_t b) {
        return items[(size_t)a].attention_cost() > items[(size_t)b].attention_cost();
    });
    for (int32_t idx : order) {
        size_t best = 0;
        for (size_t r = 1; r < (size_t)R; ++r)
            if (loads[r] < loads[best]) best = r;
        bins[best].push_back(idx);
        loads[best] += items[(size_t)idx].attention_cost();
    }
    return bins;
}

/* ================================================================== 3. Inkling-2 BF16 LUT & JPEG EOI */
inline uint16_t f32_to_bf16_rne(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, 4);
    if ((u & 0x7f800000u) == 0x7f800000u && (u & 0x007fffffu) != 0)
        return (uint16_t)((u >> 16) | 0x0040u);
    const uint32_t lsb = (u >> 16) & 1u;
    u += 0x7fffu + lsb;
    return (uint16_t)(u >> 16);
}

inline float bf16_to_f32_exact(uint16_t b) {
    const uint32_t u = (uint32_t)b << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, 4);
    return f;
}

/* Precompute exact 257-entry per-channel BF16 LUT (0..255 + index 256 for -1.0 pad) reproducing
 * Inkling-2-Mini's exact `CLIP -> bf16 -> PE[-1,1] -> bf16` double-rounding in O(1) lookups. */
struct InklingPixelLut {
    std::array<std::array<uint16_t, 257>, 3> ch{};

    static InklingPixelLut build() {
        static constexpr float kClipMean[3] = { 0.48145466f, 0.4578275f, 0.40821073f };
        static constexpr float kClipStd[3]  = { 0.26862954f, 0.26130258f, 0.27577711f };
        InklingPixelLut lut{};
        const uint16_t neg_one = f32_to_bf16_rne(-1.0f);
        for (int c = 0; c < 3; ++c) {
            for (int v = 0; v < 256; ++v) {
                const float x01 = (float)v / 255.0f;
                const float clip_f = (x01 - kClipMean[c]) / kClipStd[c];
                const float clip_bf = bf16_to_f32_exact(f32_to_bf16_rne(clip_f));
                const float pe_f = (clip_bf * kClipStd[c] + kClipMean[c]) * 2.0f - 1.0f;
                lut.ch[(size_t)c][(size_t)v] = f32_to_bf16_rne(pe_f);
            }
            lut.ch[(size_t)c][256] = neg_one;
        }
        return lut;
    }
};

/* Append missing JPEG EOI (0xFF 0xD9) marker on slightly truncated JPEG buffers (NInfer
 * inkling2/frontend/processor.cpp:102-112). Returns true if repaired. */
inline bool repair_truncated_jpeg_eoi(std::vector<uint8_t>& buf) {
    if (buf.size() < 4) return false;
    if (buf[0] != 0xFFu || buf[1] != 0xD8u) return false;  /* not a JPEG SOI */
    if (buf[buf.size() - 2] == 0xFFu && buf[buf.size() - 1] == 0xD9u) return false;
    buf.push_back(0xFFu);
    buf.push_back(0xD9u);
    return true;
}

/* ================================================================== 4. Unified mRoPE Positions */
struct MRopeImageSpan {
    int32_t start_pos = 0;
    int32_t nt        = 1;
    int32_t ny        = 1;
    int32_t nx        = 1;
    int32_t count() const { return nt * ny * nx; }
};

struct MRopePositions {
    std::vector<int32_t> pos_t;
    std::vector<int32_t> pos_y;
    std::vector<int32_t> pos_x;
    int32_t              next_scalar = 0;
};

/* Unified mRoPE position builder & validator (Basalt src/vision/mrope_positions.cpp:8-42):
 * validates contiguous pad runs, rejects prompts ending in an image, and advances scalar
 * positions post-image by max(nt, ny, nx). */
inline bool build_mrope_positions(int32_t n_tokens, const std::vector<MRopeImageSpan>& spans,
                                  MRopePositions* out, std::string* err = nullptr) {
    if (!out || n_tokens <= 0) {
        if (err) *err = "invalid token count";
        return false;
    }
    out->pos_t.assign((size_t)n_tokens, 0);
    out->pos_y.assign((size_t)n_tokens, 0);
    out->pos_x.assign((size_t)n_tokens, 0);

    int32_t cursor = 0;
    int32_t scalar = 0;
    for (const auto& sp : spans) {
        if (sp.nt <= 0 || sp.ny <= 0 || sp.nx <= 0) {
            if (err) *err = "non-positive image grid dimension";
            return false;
        }
        const int32_t cnt = sp.count();
        if (sp.start_pos < cursor || sp.start_pos + cnt > n_tokens) {
            if (err) *err = "overlapping or out-of-range image span";
            return false;
        }
        if (sp.start_pos + cnt == n_tokens) {
            if (err) *err = "prompt cannot end directly on an image pad span";
            return false;
        }
        /* Text tokens before this image span. */
        while (cursor < sp.start_pos) {
            out->pos_t[(size_t)cursor] = scalar;
            out->pos_y[(size_t)cursor] = scalar;
            out->pos_x[(size_t)cursor] = scalar;
            ++cursor;
            ++scalar;
        }
        /* 3D grid positions inside the image/video span. */
        for (int32_t t = 0; t < sp.nt; ++t) {
            for (int32_t y = 0; y < sp.ny; ++y) {
                for (int32_t x = 0; x < sp.nx; ++x) {
                    out->pos_t[(size_t)cursor] = scalar + t;
                    out->pos_y[(size_t)cursor] = scalar + y;
                    out->pos_x[(size_t)cursor] = scalar + x;
                    ++cursor;
                }
            }
        }
        scalar += std::max({ sp.nt, sp.ny, sp.nx });
    }
    while (cursor < n_tokens) {
        out->pos_t[(size_t)cursor] = scalar;
        out->pos_y[(size_t)cursor] = scalar;
        out->pos_x[(size_t)cursor] = scalar;
        ++cursor;
        ++scalar;
    }
    out->next_scalar = scalar;
    return true;
}

}  // namespace rad::mm
