/* semantic_ckpt.h -- Semantic prefix checkpoint boundaries (Basalt + Strata).
 *
 * Identifies high-value semantic cut points in a tokenized prompt where saving a KV/GDN
 * prefix checkpoint maximizes cross-request and multi-turn reuse:
 *   1. `root_at`:      end of the system prompt + tool definitions (pinned as chain root so every
 *                      new conversation sharing the system prompt skips prefill).
 *   2. `media_at`:     immediately after the last image/video pad token so follow-up questions
 *                      about the same media reuse vision prefill.
 *   3. `prev_turn_at`: previous turn boundary before the final user message when the shared prefix
 *                      is long (>= 8192) and the trailing user message is short (<= 1024), so an
 *                      agent editing/retrying its last message skips re-reading history
 *                      (Strata MESSAGE_BOUNDARY_CACHE).
 *   4. `turn_at`:      right before the final assistant turn header (excluding trailing
 *                      reasoning-effort turns via `tail_role_token` so toggling `reasoning_effort`
 *                      still hits the cached prefix).
 *   5. `near_tail_at`: optional non-splitting near-tail checkpoint at the last completed prefill
 *                      chunk boundary within one chunk of prompt end (Strata PROMPT_CACHE_TAIL).
 */
#pragma once

#include <algorithm>
#include <cstdint>
#include <vector>

namespace rad {

struct SemanticBoundaries {
    int64_t root_at      = 0;   /* end of system prompt + tools (0 = none) */
    int64_t media_at     = 0;   /* end of media pad span (0 = none) */
    int64_t prev_turn_at = 0;   /* boundary before final short user message (0 = none) */
    int64_t turn_at      = 0;   /* start of final assistant header (0 = none) */
    int64_t near_tail_at = 0;   /* non-splitting chunk boundary near prompt end (0 = none) */

    /* Returns sorted, unique, block-aligned cut positions in (0, prompt_len). */
    std::vector<int64_t> cut_points(int64_t prompt_len, int64_t block_size) const {
        std::vector<int64_t> out;
        if (prompt_len <= 0 || block_size <= 0) return out;
        const int64_t raw[5] = { root_at, media_at, prev_turn_at, turn_at, near_tail_at };
        for (int64_t p : raw) {
            if (p <= 0 || p >= prompt_len) continue;
            const int64_t aligned = (p / block_size) * block_size;
            if (aligned > 0 && aligned < prompt_len) out.push_back(aligned);
        }
        std::sort(out.begin(), out.end());
        out.erase(std::unique(out.begin(), out.end()), out.end());
        return out;
    }
};

/* Non-splitting near-tail checkpoint position (Strata --prompt-cache-tail):
 * picks the last completed prefill chunk boundary `k * chunk_size` strictly before
 * `prompt_len - short_read` and within one chunk of `prompt_len`, returning 0 when a
 * periodic checkpoint already covers it or the prompt is too short. */
inline int64_t compute_near_tail_checkpoint(int64_t prompt_len, int64_t chunk_size,
                                            int64_t periodic_every = 0, int64_t short_read = 0) {
    if (prompt_len <= 0 || chunk_size <= 0) return 0;
    const int64_t limit = prompt_len - std::max<int64_t>(0, short_read);
    if (limit <= chunk_size) return 0;
    /* Last full chunk strictly before `limit`. */
    const int64_t pos = ((limit - 1) / chunk_size) * chunk_size;
    if (pos <= 0 || pos >= prompt_len) return 0;
    /* Must lie within one chunk (+ short_read) of the prompt end. */
    if (prompt_len - pos > chunk_size + std::max<int64_t>(0, short_read)) return 0;
    /* Avoid duplicating an exact periodic checkpoint. */
    if (periodic_every > 0 && (pos % periodic_every) == 0) return 0;
    return pos;
}

/* Scans `tokens[0..n)` for semantic boundaries:
 *   - `end_turn_tok`:    e.g. <|im_end|> / <|eot_id|> (first occurrence marks `root_at` end)
 *   - `media_pad_tok`:   e.g. <|image_pad|> / <|video_pad|> (last occurrence + 1 marks `media_at`)
 *   - `start_turn_tok`:  e.g. <|im_start|> (last occurrence marks `turn_at`, unless followed
 *                        by `tail_role_tok`; second-to-last marks `prev_turn_at` when prefix
 *                        >= `min_msg_prefix` and tail <= `max_msg_tail`).
 *   - `chunk_size`:      when > 0, also computes non-splitting `near_tail_at`.
 */
inline SemanticBoundaries find_semantic_boundaries(
        const int32_t* tokens, int64_t n,
        int32_t start_turn_tok, int32_t end_turn_tok,
        int32_t media_pad_tok = -1, int32_t tail_role_tok = -1,
        int64_t chunk_size = 0, int64_t periodic_every = 0,
        int64_t min_msg_prefix = 8192, int64_t max_msg_tail = 1024) {
    SemanticBoundaries b{};
    if (!tokens || n <= 0) return b;

    if (end_turn_tok >= 0) {
        for (int64_t i = 0; i < n; ++i) {
            if (tokens[i] == end_turn_tok) {
                b.root_at = i + 1;
                break;
            }
        }
    }

    if (media_pad_tok >= 0) {
        for (int64_t i = n - 1; i >= 0; --i) {
            if (tokens[i] == media_pad_tok) {
                b.media_at = i + 1;
                break;
            }
        }
    }

    if (start_turn_tok >= 0) {
        int found = 0;
        for (int64_t i = n - 1; i >= 0; --i) {
            if (tokens[i] != start_turn_tok) continue;
            if (tail_role_tok >= 0 && i + 1 < n && tokens[i + 1] == tail_role_tok)
                continue;   /* skip trailing reasoning-effort turn header */
            if (found == 0) {
                b.turn_at = i;
                ++found;
            } else {
                /* Previous turn boundary before the final user message (Strata
                 * MESSAGE_BOUNDARY_CACHE): only save when prefix is long and tail is short. */
                if (i >= min_msg_prefix && (n - i) <= max_msg_tail) b.prev_turn_at = i;
                break;
            }
        }
    }

    if (chunk_size > 0) {
        b.near_tail_at = compute_near_tail_checkpoint(n, chunk_size, periodic_every);
    }
    return b;
}

}  /* namespace rad */
