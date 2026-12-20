/* prefix_respell.h -- Streaming byte-level prefix respelling for multi-turn agentic chats
 * (ported from Basalt src/program/serve/prefix_anchor.hpp & request_restore.cpp).
 *
 * When a client echoes a previous assistant reply or tool call, canonical BPE re-tokenization
 * often shifts a token boundary by 1 byte, turning a 98% prefix cache hit into a total miss.
 * After std::mismatch finds the first differing token `k`, `meet_held` walks `held[k..)` and
 * `prompt[k..)` as parallel byte streams at arbitrary context length, requiring exact ID equality
 * only for zero-byte control/turn tokens at boundaries (`ioff == 0 && joff == 0`), and splices
 * `held[0..m.held) + prompt[m.resume..)` when valid.
 */
#pragma once

#include <algorithm>
#include <cstdint>
#include <string_view>
#include <vector>

namespace rad {

enum class RespellRefusal : uint8_t {
    Ok = 0,
    NoAdvance,   /* respell did not recover past the exact token mismatch */
    PastMedia,   /* matched region crosses an immutable media/image boundary */
    NoRoom,      /* spliced token sequence would exceed max_ctx */
    PastCells,   /* matched prefix exceeds backed KV cells in the cached slot */
};

struct RespellMatch {
    int64_t held   = 0;   /* prefix length reusable from cached `held` sequence */
    int64_t resume = 0;   /* index in incoming `prompt` where new tokens resume */
    RespellRefusal refusal = RespellRefusal::NoAdvance;

    bool ok() const { return refusal == RespellRefusal::Ok; }
};

struct RespellLimits {
    int64_t backed_cells = INT64_MAX;  /* valid KV cells in `held` */
    int64_t first_image  = INT64_MAX;  /* first media/image token position in `prompt` */
    int64_t max_ctx      = INT64_MAX;  /* context cap on spliced length */
    int64_t min_gain     = 1;          /* minimum extra tokens beyond exact mismatch to accept */
};

/* Walk `held` and `prompt` as parallel byte streams starting from their first differing token ID.
 * `piece_fn(int32_t tok) -> std::string_view` returns the raw decoded byte piece of `tok`
 * (empty string_view for special/control/turn tokens, which must match by exact ID at boundaries). */
template <class PieceFn>
inline RespellMatch meet_held(const int32_t* held, int64_t n_held,
                              const int32_t* prompt, int64_t n_prompt,
                              const RespellLimits& lim,
                              PieceFn&& piece_fn) {
    RespellMatch out{};
    if (!held || !prompt || n_held <= 0 || n_prompt <= 0) return out;

    const int64_t common_lim = std::min(n_held, n_prompt);
    int64_t exact = 0;
    while (exact < common_lim && held[exact] == prompt[exact]) ++exact;

    int64_t i = exact, j = exact;
    size_t ioff = 0, joff = 0;
    int64_t best_held = exact;
    int64_t best_resume = exact;

    while (i < n_held && j < n_prompt) {
        const std::string_view ph = piece_fn(held[i]);
        const std::string_view pp = piece_fn(prompt[j]);

        /* Control / zero-byte special tokens must match by exact ID strictly at token boundaries. */
        if (ph.empty() || pp.empty()) {
            if (ioff == 0 && joff == 0 && held[i] == prompt[j]) {
                ++i;
                ++j;
                best_held = i;
                best_resume = j;
                continue;
            }
            break;
        }

        const size_t rem_h = ph.size() - ioff;
        const size_t rem_p = pp.size() - joff;
        const size_t step = std::min(rem_h, rem_p);
        if (ph.substr(ioff, step) != pp.substr(joff, step)) break;

        ioff += step;
        joff += step;
        if (ioff == ph.size()) { ++i; ioff = 0; }
        if (joff == pp.size()) { ++j; joff = 0; }
        /* Clean token-boundary resynchronization! */
        if (ioff == 0 && joff == 0) {
            best_held = i;
            best_resume = j;
        }
    }

    out.held = best_held;
    out.resume = best_resume;
    if (best_held < exact + lim.min_gain) {
        out.refusal = RespellRefusal::NoAdvance;
        return out;
    }
    if (best_resume > lim.first_image) {
        out.refusal = RespellRefusal::PastMedia;
        return out;
    }
    if (best_held > lim.backed_cells) {
        out.refusal = RespellRefusal::PastCells;
        return out;
    }
    const int64_t spliced_len = best_held + (n_prompt - best_resume);
    if (spliced_len > lim.max_ctx) {
        out.refusal = RespellRefusal::NoRoom;
        return out;
    }
    out.refusal = RespellRefusal::Ok;
    return out;
}

/* Build the respelled prompt `held[0..m.held) + prompt[m.resume..n_prompt)` so prefix cache
 * hashing matches the cached KV prefix exactly while preserving identical decoded text bytes. */
inline std::vector<int32_t> splice_held(const int32_t* held, const int32_t* prompt,
                                        int64_t n_prompt, const RespellMatch& m) {
    std::vector<int32_t> out;
    if (!m.ok() || !held || !prompt || m.resume > n_prompt) return out;
    const int64_t tail = n_prompt - m.resume;
    out.reserve((size_t)(m.held + tail));
    out.insert(out.end(), held, held + m.held);
    out.insert(out.end(), prompt + m.resume, prompt + n_prompt);
    return out;
}

}  // namespace rad
