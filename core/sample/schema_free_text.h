/* schema_free_text.h -- Tool-call schema free-text disambiguation & grammar guard fallback
 * (ported from Basalt src/program/grammar/schema_free_text.cpp & guard.cpp:544-628).
 *
 *   1. `reserve_object`: in string-or-object tool unions, a leading '{' followed by '"' or '}'
 *      selects a JSON object, whereas '{' followed by anything else stays unquoted raw text.
 *   2. Qwen raw XML parameter close disambiguation: allows literal "</parameter>" inside raw XML
 *      tool values (e.g. code/HTML snippets) unless followed across ASCII whitespace by
 *      "<parameter=" or "</function>".
 *   3. `select_guard_redraw_fallback`: caps forced-prefix candidates and falls back to the highest
 *      valid logit among top-K allowed tokens instead of failing the request on mask mismatch.
 */
#pragma once

#include <algorithm>
#include <cctype>
#include <cstdint>
#include <limits>
#include <string_view>
#include <vector>

namespace rad {

/* Disambiguate string-or-object tool value starting with '{' (Basalt reserve_object).
 * Returns:
 *   +1 -> definitely a JSON object ('{' followed across optional ASCII ws by '"' or '}')
 *    0 -> undecided (only '{' and optional whitespace seen so far)
 *   -1 -> unquoted raw free text (not a JSON object) */
inline int disambiguate_reserve_object(std::string_view text) {
    size_t i = 0;
    while (i < text.size() && std::isspace((unsigned char)text[i])) ++i;
    if (i >= text.size()) return 0;
    if (text[i] != '{') return -1;
    ++i;
    while (i < text.size() && std::isspace((unsigned char)text[i])) ++i;
    if (i >= text.size()) return 0;
    return (text[i] == '"' || text[i] == '}') ? 1 : -1;
}

/* Determine whether a "</parameter>" occurrence at `close_pos` in a Qwen raw XML tool call is
 * an ACTUAL XML parameter close (followed across optional ASCII whitespace by "<parameter=" or
 * "</function>") vs a literal "</parameter>" inside code/text content.
 * Returns:
 *   +1 -> true close tag
 *    0 -> incomplete suffix (need more characters to decide)
 *   -1 -> literal "</parameter>" inside free text (continue reading value) */
inline int classify_qwen_param_close(std::string_view tail_after_close) {
    size_t i = 0;
    while (i < tail_after_close.size() && std::isspace((unsigned char)tail_after_close[i])) ++i;
    const std::string_view rem = tail_after_close.substr(i);
    if (rem.empty()) return 0;

    static constexpr std::string_view kNextParam = "<parameter=";
    static constexpr std::string_view kEndFunc   = "</function>";

    auto match_prefix = [](std::string_view s, std::string_view target) -> int {
        if (s.size() >= target.size()) return s.substr(0, target.size()) == target ? 1 : -1;
        return target.substr(0, s.size()) == s ? 0 : -1;
    };
    const int m1 = match_prefix(rem, kNextParam);
    const int m2 = match_prefix(rem, kEndFunc);
    if (m1 == 1 || m2 == 1) return 1;
    if (m1 == 0 || m2 == 0) return 0;
    return -1;
}

/* Grammar guard redraw fallback (Basalt guard.cpp:544-628):
 * Given raw `logits[n_vocab]`, `allowed_mask[n_vocab]` (non-zero = valid), and optional
 * `forced_prefix_ids` (non-empty when a forced literal prefix is active), returns the best valid
 * token among the top-`top_k` valid logits (default top-8), or -1 only if NO token is valid. */
inline int32_t select_guard_redraw_fallback(const float* logits, const uint8_t* allowed_mask,
                                            int n_vocab,
                                            const std::vector<int32_t>& forced_prefix_ids = {},
                                            int top_k = 8) {
    if (!logits || !allowed_mask || n_vocab <= 0) return -1;
    if (!forced_prefix_ids.empty()) {
        int32_t best_id = -1;
        float best_val = -std::numeric_limits<float>::infinity();
        for (int32_t id : forced_prefix_ids) {
            if (id >= 0 && id < n_vocab && allowed_mask[id] && logits[id] > best_val) {
                best_val = logits[id];
                best_id = id;
            }
        }
        if (best_id >= 0) return best_id;
    }
    const int k = std::max(1, top_k);
    std::vector<std::pair<float, int32_t>> best;
    best.reserve((size_t)k + 1);
    for (int i = 0; i < n_vocab; ++i) {
        if (!allowed_mask[i]) continue;
        const float v = logits[i];
        if ((int)best.size() < k || v > best.back().first) {
            best.emplace_back(v, i);
            std::sort(best.begin(), best.end(), [](const auto& a, const auto& b) {
                return a.first != b.first ? a.first > b.first : a.second < b.second;
            });
            if ((int)best.size() > k) best.pop_back();
        }
    }
    return best.empty() ? -1 : best.front().second;
}

/* GBNF grammar nesting depth guard (Basalt changelog 0.9.0: cap 100 groups -> HTTP 400 DoS guard). */
inline bool gbnf_exceeds_nesting_cap(std::string_view gbnf, int max_depth = 100) {
    int depth = 0;
    bool in_quote = false;
    bool in_bracket = false;
    bool esc = false;
    for (char c : gbnf) {
        if (esc) { esc = false; continue; }
        if (c == '\\' && (in_quote || in_bracket)) { esc = true; continue; }
        if (!in_bracket && c == '"') { in_quote = !in_quote; continue; }
        if (in_quote) continue;
        if (c == '[') { in_bracket = true; continue; }
        if (c == ']') { in_bracket = false; continue; }
        if (in_bracket) continue;
        if (c == '(') {
            if (++depth > max_depth) return true;
        } else if (c == ')' && depth > 0) {
            --depth;
        }
    }
    return false;
}

}  // namespace rad
