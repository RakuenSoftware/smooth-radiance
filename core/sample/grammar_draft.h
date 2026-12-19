/* grammar_draft.h -- Grammar-guided speculative draft pruning & forced-token extension (Basalt).
 *
 * Before launching a verify window on a grammar-constrained request (JSON schema / tool call /
 * GBNF), prunes any draft token disallowed by the grammar state and optionally appends
 * deterministic forced tokens (states with exactly one legal token, such as JSON punctuation
 * or required keys) so a single verify step jumps through boilerplate in one shot.
 */
#pragma once

#include <cstdint>
#include <functional>

namespace rad {

struct GrammarDraftResult {
    int n_kept   = 0;   /* prefix of original draft kept */
    int n_forced = 0;   /* deterministic forced tokens appended */
    int n_total  = 0;   /* n_kept + n_forced */
};

/* Prunes `draft[0..n_draft)` against an interactive grammar oracle:
 *   - `is_allowed(tok)` returns true if `tok` is valid in the current grammar state
 *   - `forced_single()` returns the unique legal token ID if the current state has
 *     cardinality 1 (deterministic), or -1 otherwise
 *   - `advance(tok)` advances the shadow grammar state by `tok`
 * Writes the resulting verify window into `out[0..max_out)` and returns counts. */
template <class IsAllowed, class ForcedSingle, class Advance>
inline GrammarDraftResult grammar_prune_and_extend(
        const int32_t* draft, int n_draft, int max_out, int max_forced,
        IsAllowed&& is_allowed, ForcedSingle&& forced_single, Advance&& advance,
        int32_t* out) {
    GrammarDraftResult res{};
    if (!out || max_out <= 0) return res;

    /* Phase 1: keep the longest valid prefix of the drafter's proposal. */
    for (int i = 0; i < n_draft && res.n_total < max_out; ++i) {
        const int32_t tok = draft[i];
        if (!is_allowed(tok)) break;
        out[res.n_total++] = tok;
        ++res.n_kept;
        advance(tok);
    }

    /* Phase 2: extend with deterministic single-choice grammar-forced tokens. */
    for (int f = 0; f < max_forced && res.n_total < max_out; ++f) {
        const int32_t forced = forced_single();
        if (forced < 0) break;
        out[res.n_total++] = forced;
        ++res.n_forced;
        advance(forced);
    }
    return res;
}

}  /* namespace rad */
