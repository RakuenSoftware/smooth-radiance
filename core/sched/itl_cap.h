/* itl_cap.h -- Busy-aware ITL prefill chunk capping & cooperative short-prompt preemption
 * (Strata BATCHING.md: STRATA_BATCH_ITL_TARGET_MS, BYIELD, STRATA_ADMIT_SHORT_FIRST).
 *
 * Two pure, deterministic scheduling rules that complement `core/runtime/beside_yield.h`:
 *   1. ItlChunkCap: when at least one sequence is actively decoding, caps the next prefill
 *      chunk to `align_down(target_itl_ms * measured_prefill_tok_s, 256)` (floored at
 *      `min_chunk`, capped at `max_chunk`), keeping decode inter-token latency bounded without
 *      throttling cold prefills when the server is otherwise idle.
 *   2. CoopPrefillYield: at a chunk boundary of a long cold prefill, yields so a waiting
 *      short prompt (< half the remaining tokens) can be admitted first (at most `max_yields`
 *      times per long request to prevent starvation). Also provides SJF admission ordering with
 *      a wait-time starvation guard (`max_wait_s`).
 */
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>

namespace rad {

struct ItlChunkCap {
    double  target_itl_ms    = 0.0;    /* 0 = disabled */
    int64_t min_chunk        = 512;    /* floor when capping (aligned to kAlign) */
    int64_t align            = 256;    /* chunk alignment grain */
    double  ema_prefill_tps  = 0.0;    /* observed prefill tokens/sec (EMA) */

    void observe_prefill(int64_t tokens, double elapsed_ms) {
        if (tokens <= 0 || !(elapsed_ms > 0.0) || !std::isfinite(elapsed_ms)) return;
        const double tps = (double)tokens / (elapsed_ms * 1e-3);
        if (!(tps > 0.0) || !std::isfinite(tps)) return;
        ema_prefill_tps = (ema_prefill_tps <= 0.0) ? tps : (0.8 * ema_prefill_tps + 0.2 * tps);
    }

    /* Effective prefill chunk size for this step. Returns `max_chunk` unchanged when disabled,
     * when no sequence is decoding (`active_decode_seqs == 0`), or before any prefill has been
     * timed. */
    int64_t chunk_for(int64_t max_chunk, int active_decode_seqs) const {
        if (max_chunk <= 0) return 0;
        if (target_itl_ms <= 0.0 || active_decode_seqs <= 0 || ema_prefill_tps <= 0.0)
            return max_chunk;
        const double raw = (target_itl_ms * 1e-3) * ema_prefill_tps;
        const int64_t g = std::max<int64_t>(1, align);
        int64_t capped = ((int64_t)std::floor(raw) / g) * g;
        const int64_t floor_c = std::min(max_chunk, ((std::max<int64_t>(1, min_chunk) + g - 1) / g) * g);
        capped = std::max(floor_c, std::min(max_chunk, capped));
        return capped;
    }
};

struct CoopPrefillYield {
    int    max_yields_per_req = 2;     /* cap yields per long prompt so it always finishes */
    double short_ratio        = 0.5;   /* waiting prompt < short_ratio * remaining triggers yield */
    int64_t short_admit_max   = 512;   /* prompts <= this count as short for SJF admission */
    double  max_wait_s        = 30.0;  /* long prompts waiting >= max_wait_s promote to short */

    /* Should a running prefill with `remaining_tokens` left (having yielded `yields_so_far`
     * times already) yield at its next chunk boundary for a waiting prompt of `waiting_tokens`? */
    bool should_yield(int64_t remaining_tokens, int yields_so_far, int64_t waiting_tokens) const {
        if (remaining_tokens <= 0 || waiting_tokens <= 0) return false;
        if (yields_so_far >= max_yields_per_req) return false;
        return (double)waiting_tokens < short_ratio * (double)remaining_tokens;
    }

    /* Priority class for admission queue: returns true if `a` should be admitted before `b`
     * (short prompts ahead of long ones, unless a long prompt has waited >= `max_wait_s`). */
    bool admit_before(int64_t a_tokens, double a_wait_s, int64_t b_tokens, double b_wait_s) const {
        const bool a_short = (a_tokens <= short_admit_max) || (a_wait_s >= max_wait_s);
        const bool b_short = (b_tokens <= short_admit_max) || (b_wait_s >= max_wait_s);
        if (a_short != b_short) return a_short;
        return a_wait_s > b_wait_s;  /* FIFO within the same priority class */
    }
};

}  /* namespace rad */
