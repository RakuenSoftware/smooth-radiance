/* stop_matcher.h -- Channel-aware cross-token stop-string matcher with independent
 * Reasoning vs Content `stop_pending` buffers and deterministic earliest-cut tie-breaking
 * (ported from Neroued/ninfer src/models/common/frontend/output_session.cpp:196-260, Apache-2.0).
 *
 * Guarantees:
 *   1. Reasoning tokens NEVER falsely trip content stop strings (separate channel buffers).
 *   2. Stop strings spanning arbitrary BPE token boundaries are caught via `longest_suffix_prefix`
 *      holdback without leaking partial stop prefixes to SSE clients.
 *   3. When multiple stop strings match in the same chunk, selects the deterministic winner by
 *      `(earliest_byte_cut, declaration_order)`.
 */
#pragma once

#include <algorithm>
#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

namespace rad::text {

enum class OutputChannel : uint8_t {
    Content   = 0,
    Reasoning = 1,
};

struct StopPushResult {
    std::string emit;          /* safe bytes ready to stream immediately */
    bool        matched = false;
    std::string matched_stop;  /* winning stop string when matched == true */
    int         stop_index = -1;
};

class ChannelStopMatcher {
public:
    ChannelStopMatcher() = default;

    void set_stops(OutputChannel ch, std::vector<std::string> stops) {
        auto& st = state(ch);
        st.stops.clear();
        for (auto& s : stops) {
            if (!s.empty()) st.stops.push_back(std::move(s));
        }
        st.pending.clear();
        st.stopped = false;
    }

    void reset() {
        for (auto& st : ch_) {
            st.pending.clear();
            st.stopped = false;
        }
    }

    /* Longest suffix of `buf` that is a strict prefix of any stop string in `stops`. */
    static size_t longest_suffix_prefix(std::string_view buf, const std::vector<std::string>& stops) {
        size_t best = 0;
        for (const std::string& stop : stops) {
            if (stop.size() <= 1) continue;
            const size_t max_k = std::min(buf.size(), stop.size() - 1);
            for (size_t k = max_k; k > best; --k) {
                if (buf.substr(buf.size() - k, k) == std::string_view(stop).substr(0, k)) {
                    best = k;
                    break;
                }
            }
        }
        return best;
    }

    /* Push newly decoded bytes on `ch`. Returns safe bytes to emit + whether a stop fired. */
    StopPushResult push(OutputChannel ch, std::string_view piece) {
        StopPushResult res{};
        auto& st = state(ch);
        if (st.stopped || piece.empty()) return res;
        if (st.stops.empty()) {
            res.emit.assign(piece);
            return res;
        }

        st.pending.append(piece.data(), piece.size());

        /* Deterministic earliest-cut tie-breaking: (earliest byte_cut, lowest declaration index). */
        size_t best_pos = std::string::npos;
        int    best_idx = -1;
        for (size_t i = 0; i < st.stops.size(); ++i) {
            const size_t pos = st.pending.find(st.stops[i]);
            if (pos != std::string::npos) {
                if (best_pos == std::string::npos || pos < best_pos) {
                    best_pos = pos;
                    best_idx = (int)i;
                }
            }
        }

        if (best_idx >= 0) {
            res.emit.assign(st.pending.data(), best_pos);
            res.matched = true;
            res.matched_stop = st.stops[(size_t)best_idx];
            res.stop_index = best_idx;
            st.pending.clear();
            st.stopped = true;
            return res;
        }

        const size_t hold = longest_suffix_prefix(st.pending, st.stops);
        const size_t flush_n = st.pending.size() - hold;
        if (flush_n > 0) {
            res.emit.assign(st.pending.data(), flush_n);
            st.pending.erase(0, flush_n);
        }
        return res;
    }

    /* Flush any held-back bytes at EOS (when no stop string completed). */
    std::string flush(OutputChannel ch) {
        auto& st = state(ch);
        std::string out = std::move(st.pending);
        st.pending.clear();
        return out;
    }

private:
    struct ChannelState {
        std::vector<std::string> stops;
        std::string              pending;
        bool                     stopped = false;
    };

    ChannelState& state(OutputChannel ch) { return ch_[ch == OutputChannel::Reasoning ? 1 : 0]; }
    ChannelState ch_[2];
};

}  // namespace rad::text
