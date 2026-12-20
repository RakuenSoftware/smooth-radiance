/* thinking_control.h -- Live mid-stream thinking abort (POST /v1/answer_now), automatic
 * answer-room budget reservation, and single-token <think> repeat loop breaker
 * (ported from Basalt docs/configuration/sampling.md:107-146).
 */
#pragma once

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <mutex>
#include <string>
#include <unordered_set>

namespace rad {

/* Compute automatic thinking-token budget given total `max_tokens` and `wrap_up_tokens`.
 * Reserves `answer_room = min(max(512, max_tokens/4), max_tokens/2)` so reasoning models never
 * exhaust max_tokens inside <think> and always leave room for the final answer. */
inline int64_t compute_thinking_budget(int64_t max_tokens, int64_t wrap_up_tokens = 16,
                                       int64_t explicit_answer_room = -1) {
    if (max_tokens <= 0) return 0;
    const int64_t reserve = (explicit_answer_room >= 0)
                                ? std::min(explicit_answer_room, max_tokens)
                                : std::min(std::max<int64_t>(512, max_tokens / 4), max_tokens / 2);
    const int64_t budget = max_tokens - reserve - std::max<int64_t>(0, wrap_up_tokens);
    return std::max<int64_t>(0, budget);
}

/* Single-token repeat loop breaker inside <think>: triggers abort if the exact same token repeats
 * `max_repeat` consecutive times (default 32, Basalt --thinking-loop-tokens). */
struct ThinkingLoopGuard {
    int32_t last_tok   = -1;
    int     streak     = 0;
    int     max_repeat = 32;

    void reset(int limit = 32) {
        last_tok = -1;
        streak = 0;
        max_repeat = std::max(2, limit);
    }

    /* Feed next generated token while inside <think>. Returns true if a loop is detected. */
    bool observe(int32_t tok) {
        if (tok == last_tok) {
            ++streak;
        } else {
            last_tok = tok;
            streak = 1;
        }
        return streak >= max_repeat;
    }
};

/* Thread-safe registry for live POST /v1/answer_now mid-stream thinking abort signals,
 * addressed by X-Request-Id, x-client-request-id, or session_id. */
class AnswerNowRegistry {
public:
    static AnswerNowRegistry& instance() {
        static AnswerNowRegistry reg;
        return reg;
    }

    /* Fast lock-free check for the 99.99% common case where no /v1/answer_now is pending. */
    bool has_pending() const {
        return pending_count_.load(std::memory_order_relaxed) != 0;
    }

    /* Request immediate transition out of <think> for `key`. Returns true if newly recorded. */
    bool request_abort(const std::string& key) {
        if (key.empty()) return false;
        std::lock_guard<std::mutex> lk(mu_);
        const bool inserted = pending_.insert(key).second;
        if (inserted) pending_count_.store((uint32_t)pending_.size(), std::memory_order_release);
        return inserted;
    }

    /* Poll (non-destructive) whether an abort has been requested for `key`. */
    bool is_requested(const std::string& key) const {
        if (key.empty() || pending_count_.load(std::memory_order_acquire) == 0) return false;
        std::lock_guard<std::mutex> lk(mu_);
        return pending_.count(key) != 0;
    }

    /* Consume and clear the abort signal once </think> has been injected. */
    bool consume(const std::string& key) {
        if (key.empty() || pending_count_.load(std::memory_order_acquire) == 0) return false;
        std::lock_guard<std::mutex> lk(mu_);
        const bool erased = pending_.erase(key) > 0;
        if (erased) pending_count_.store((uint32_t)pending_.size(), std::memory_order_release);
        return erased;
    }

    void clear() {
        std::lock_guard<std::mutex> lk(mu_);
        pending_.clear();
        pending_count_.store(0u, std::memory_order_release);
    }

private:
    mutable std::mutex mu_;
    std::unordered_set<std::string> pending_;
    std::atomic<uint32_t> pending_count_{ 0 };
};

}  // namespace rad
