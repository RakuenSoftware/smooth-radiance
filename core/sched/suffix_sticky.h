/* suffix_sticky.h -- Sticky-cursor dual-order (3-gram + 4-way 8-gram) lookup drafter with
 * speculative propose_after() lookahead, neural-drafter skip gating, and O(dirty) reset
 * (ported from Basalt src/spec/suffix_drafter.cpp & Strata window_rule.hpp:41-68).
 */
#pragma once

#include <algorithm>
#include <array>
#include <cstdint>
#include <vector>

namespace rad {

/* Neural-drafter skip rule (Strata window_rule.hpp:41-68 / Basalt 0.8.0 +25% copy throughput):
 * When prompt/context suffix lookup confidently matches >= `min_lookup_match` tokens (default 8),
 * skip launching the GPU MTP/DFlash2 neural drafter completely for this round. */
inline bool skip_draft_for_lookup(int lookup_match_len, int min_lookup_match = 8) {
    return lookup_match_len >= min_lookup_match;
}

class StickySuffixDrafter {
public:
    static constexpr uint32_t kShortBits = 16;                 /* 65,536 3-gram slots */
    static constexpr uint32_t kShortMask = (1u << kShortBits) - 1u;
    static constexpr uint32_t kLongBits  = 14;                 /* 16,384 x 4-way 8-gram slots */
    static constexpr uint32_t kLongMask  = (1u << kLongBits) - 1u;
    static constexpr int      kLongWays  = 4;
    static constexpr int      kShortN    = 3;
    static constexpr int      kLongN     = 8;

    StickySuffixDrafter()
        : short_tbl_(1u << kShortBits),
          long_tbl_(1u << kLongBits) {
        for (auto& b : short_tbl_) b.fill(-1);
        for (auto& b : long_tbl_) b.fill(-1);
    }

    /* O(dirty) reset: clears ONLY touched table entries instead of zeroing 256+ KiB. */
    void reset() {
        for (uint32_t idx : dirty_short_) short_tbl_[idx].fill(-1);
        for (uint32_t idx : dirty_long_) long_tbl_[idx].fill(-1);
        dirty_short_.clear();
        dirty_long_.clear();
        tokens_.clear();
        cursor_next_ = -1;
        cursor_match_len_ = 0;
        last_match_len_ = 0;
    }

    size_t size() const { return tokens_.size(); }
    int32_t cursor_next() const { return cursor_next_; }
    int last_match_len() const { return last_match_len_; }

    /* Append one token, updating sticky cursor (+1 on match) and 3-gram + 4-way 8-gram tables. */
    void append(int32_t tok) {
        const int32_t pos = (int32_t)tokens_.size();
        if (cursor_next_ >= 0 && cursor_next_ < pos && tokens_[(size_t)cursor_next_] == tok) {
            ++cursor_next_;
            if (cursor_match_len_ < kLongN) ++cursor_match_len_;
        } else {
            cursor_next_ = -1;
            cursor_match_len_ = 0;
        }
        tokens_.push_back(tok);

        if (pos + 1 >= kShortN) {
            const uint32_t h3 = hash_n(tokens_.data() + pos + 1 - kShortN, kShortN) & kShortMask;
            auto& sb = short_tbl_[h3];
            if (sb[0] < 0) dirty_short_.push_back(h3);
            sb[1] = sb[0];
            sb[0] = pos + 1;  /* keep prior occurrence in sb[1] so propose() sees it */
        }
        if (pos + 1 >= kLongN) {
            const uint32_t h8 = hash_n(tokens_.data() + pos + 1 - kLongN, kLongN) & kLongMask;
            auto& bucket = long_tbl_[h8];
            if (bucket[0] < 0) dirty_long_.push_back(h8);
            for (int w = kLongWays - 1; w > 0; --w) bucket[(size_t)w] = bucket[(size_t)(w - 1)];
            bucket[0] = pos + 1;
        }
    }

    void append_batch(const int32_t* toks, int n) {
        for (int i = 0; i < n; ++i) append(toks[i]);
    }

    /* Propose up to `max_draft` continuation tokens from current tail.
     * Priority: (1) live sticky cursor, (2) 4-way 8-gram exact match, (3) 3-gram match. */
    int propose(int32_t* out, int max_draft) {
        last_match_len_ = 0;
        if (!out || max_draft <= 0 || tokens_.empty()) return 0;
        const int32_t n = (int32_t)tokens_.size();

        /* 1. Sticky cursor hit: O(1), zero hash probes, prevents mid-quote jumps. */
        if (cursor_next_ >= 0 && cursor_next_ < n) {
            const int avail = std::min(max_draft, n - cursor_next_);
            for (int i = 0; i < avail; ++i) out[i] = tokens_[(size_t)(cursor_next_ + i)];
            last_match_len_ = cursor_match_len_ > 0 ? cursor_match_len_ : kShortN;
            return avail;
        }

        /* 2. 4-way 8-gram table: protects older quoted stretches from common trigram collisions. */
        if (n >= kLongN) {
            const int32_t* tail = tokens_.data() + n - kLongN;
            const uint32_t h8 = hash_n(tail, kLongN) & kLongMask;
            const auto& bucket = long_tbl_[h8];
            for (int w = 0; w < kLongWays; ++w) {
                const int32_t cand_next = bucket[(size_t)w];
                if (cand_next < kLongN || cand_next >= n) continue;
                bool eq = true;
                for (int k = 0; k < kLongN; ++k) {
                    if (tokens_[(size_t)(cand_next - kLongN + k)] != tail[k]) { eq = false; break; }
                }
                if (eq) {
                    cursor_next_ = cand_next;
                    cursor_match_len_ = kLongN;
                    last_match_len_ = kLongN;
                    const int avail = std::min(max_draft, n - cand_next);
                    for (int i = 0; i < avail; ++i) out[i] = tokens_[(size_t)(cand_next + i)];
                    return avail;
                }
            }
        }

        /* 3. 2-way 3-gram fallback (checks previous occurrences < n). */
        if (n >= kShortN) {
            const int32_t* tail = tokens_.data() + n - kShortN;
            const uint32_t h3 = hash_n(tail, kShortN) & kShortMask;
            const auto& sb = short_tbl_[h3];
            for (int w = 0; w < 2; ++w) {
                const int32_t cand_next = sb[(size_t)w];
                if (cand_next < kShortN || cand_next >= n) continue;
                bool eq = true;
                for (int k = 0; k < kShortN; ++k) {
                    if (tokens_[(size_t)(cand_next - kShortN + k)] != tail[k]) { eq = false; break; }
                }
                if (eq) {
                    cursor_next_ = cand_next;
                    cursor_match_len_ = kShortN;
                    last_match_len_ = kShortN;
                    const int avail = std::min(max_draft, n - cand_next);
                    for (int i = 0; i < avail; ++i) out[i] = tokens_[(size_t)(cand_next + i)];
                    return avail;
                }
            }
        }
        return 0;
    }

    /* Speculative lookahead (Basalt propose_after): predicts next round's lookup match length
     * assuming `extra[0..extra_n)` are accepted, WITHOUT mutating the index — lets the scheduler
     * decide whether to skip launching the GPU neural drafter ahead of time. */
    int propose_after(const int32_t* extra, int extra_n, int32_t* out, int max_draft) const {
        if (max_draft <= 0 || tokens_.empty()) return 0;
        const int32_t n = (int32_t)tokens_.size();

        /* Fast sticky-cursor projection. */
        if (cursor_next_ >= 0 && cursor_next_ + extra_n < n) {
            bool all_ok = true;
            for (int i = 0; i < extra_n; ++i) {
                if (tokens_[(size_t)(cursor_next_ + i)] != extra[i]) { all_ok = false; break; }
            }
            if (all_ok) {
                const int32_t next_pos = cursor_next_ + extra_n;
                const int avail = std::min(max_draft, n - next_pos);
                if (out)
                    for (int i = 0; i < avail; ++i) out[i] = tokens_[(size_t)(next_pos + i)];
                return avail;
            }
        }

        /* Build virtual 8-token tail combining tokens_ and extra[0..extra_n). */
        auto get_virt = [&](int32_t idx) -> int32_t {
            return idx < n ? tokens_[(size_t)idx] : extra[idx - n];
        };
        const int32_t vn = n + extra_n;
        if (vn >= kLongN) {
            int32_t tail[kLongN];
            for (int k = 0; k < kLongN; ++k) tail[k] = get_virt(vn - kLongN + k);
            const uint32_t h8 = hash_n(tail, kLongN) & kLongMask;
            for (int w = 0; w < kLongWays; ++w) {
                const int32_t cand_next = long_tbl_[h8][(size_t)w];
                if (cand_next < kLongN || cand_next >= n) continue;
                bool eq = true;
                for (int k = 0; k < kLongN; ++k) {
                    if (tokens_[(size_t)(cand_next - kLongN + k)] != tail[k]) { eq = false; break; }
                }
                if (eq) {
                    const int avail = std::min(max_draft, n - cand_next);
                    if (out)
                        for (int i = 0; i < avail; ++i) out[i] = tokens_[(size_t)(cand_next + i)];
                    return avail;
                }
            }
        }
        if (vn >= kShortN) {
            int32_t tail[kShortN];
            for (int k = 0; k < kShortN; ++k) tail[k] = get_virt(vn - kShortN + k);
            const uint32_t h3 = hash_n(tail, kShortN) & kShortMask;
            for (int w = 0; w < 2; ++w) {
                const int32_t cand_next = short_tbl_[h3][(size_t)w];
                if (cand_next < kShortN || cand_next >= n) continue;
                bool eq = true;
                for (int k = 0; k < kShortN; ++k) {
                    if (tokens_[(size_t)(cand_next - kShortN + k)] != tail[k]) { eq = false; break; }
                }
                if (eq) {
                    const int avail = std::min(max_draft, n - cand_next);
                    if (out)
                        for (int i = 0; i < avail; ++i) out[i] = tokens_[(size_t)(cand_next + i)];
                    return avail;
                }
            }
        }
        return 0;
    }

private:
    static inline uint32_t hash_n(const int32_t* p, int n) {
        uint64_t h = 14695981039346656037ull;
        for (int i = 0; i < n; ++i) {
            h ^= (uint64_t)(uint32_t)p[i];
            h *= 1099511628211ull;
        }
        return (uint32_t)(h ^ (h >> 32));
    }

    std::vector<int32_t> tokens_;
    std::vector<std::array<int32_t, 2>> short_tbl_;
    std::vector<std::array<int32_t, kLongWays>> long_tbl_;
    std::vector<uint32_t> dirty_short_;
    std::vector<uint32_t> dirty_long_;
    int32_t cursor_next_ = -1;
    int     cursor_match_len_ = 0;
    int     last_match_len_ = 0;
};

}  // namespace rad
