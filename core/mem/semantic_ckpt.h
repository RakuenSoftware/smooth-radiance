/* semantic_ckpt.h -- Semantic prefix checkpoint boundaries (Basalt).
 *
 * Identifies high-value semantic cut points in a tokenized prompt where saving a KV/GDN
 * prefix checkpoint maximizes cross-request and multi-turn reuse:
 *   1. `root_at`:  end of the system prompt + tool definitions (pinned as chain root so every
 *                  new conversation sharing the system prompt skips prefill).
 *   2. `media_at`: immediately after the last image/video pad token so follow-up questions
 *                  about the same media reuse vision prefill.
 *   3. `turn_at`:  right before the final assistant turn header (excluding trailing
 *                  reasoning-effort turns via `tail_role_token` so toggling `reasoning_effort`
 *                  still hits the cached prefix).
 */
#pragma once

#include <algorithm>
#include <cstdint>
#include <vector>

namespace rad {

struct SemanticBoundaries {
    int64_t root_at  = 0;   /* end of system prompt + tools (0 = none) */
    int64_t media_at = 0;   /* end of media pad span (0 = none) */
    int64_t turn_at  = 0;   /* start of final assistant header (0 = none) */

    /* Returns sorted, unique, block-aligned cut positions in (0, prompt_len). */
    std::vector<int64_t> cut_points(int64_t prompt_len, int64_t block_size) const {
        std::vector<int64_t> out;
        if (prompt_len <= 0 || block_size <= 0) return out;
        const int64_t raw[3] = { root_at, media_at, turn_at };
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

/* Scans `tokens[0..n)` for semantic boundaries:
 *   - `end_turn_tok`:    e.g. <|im_end|> / <|eot_id|> (first occurrence marks `root_at` end)
 *   - `media_pad_tok`:   e.g. <|image_pad|> / <|video_pad|> (last occurrence + 1 marks `media_at`)
 *   - `start_turn_tok`:  e.g. <|im_start|> (last occurrence marks `turn_at`, unless followed
 *                        by `tail_role_tok` such as a reasoning-effort control token)
 */
inline SemanticBoundaries find_semantic_boundaries(
        const int32_t* tokens, int64_t n,
        int32_t start_turn_tok, int32_t end_turn_tok,
        int32_t media_pad_tok = -1, int32_t tail_role_tok = -1) {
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
        for (int64_t i = n - 1; i >= 0; --i) {
            if (tokens[i] != start_turn_tok) continue;
            if (tail_role_tok >= 0 && i + 1 < n && tokens[i + 1] == tail_role_tok)
                continue;   /* skip trailing reasoning-effort turn header */
            b.turn_at = i;
            break;
        }
    }
    return b;
}

}  /* namespace rad */
