/* script_guard.h -- Zero-cost-unhit script-leakage guard and thinking guardrails (Basalt).
 *
 * ScriptVocab precomputes a compact Unicode script bitmask per vocabulary token once at startup.
 * On the hot decode path, checking a sampled token is a single O(1) bitmask test (zero GPU
 * overhead when unhit). Only when a sampled token hits a disallowed script does the caller
 * trigger a single masked redraw, while preserving Latin characters inside fenced code blocks
 * and inline backticks.
 *
 * ThinkingGuard tracks thinking-phase state (`<think>` / `</think>`), fenced codeblock count
 * (`--thinking-max-codeblocks`), per-phase temperature override (`--thinking-temperature`), and
 * reopen-to-tool-call enforcement (`--force-call-on-reopen`).
 */
#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace rad {

enum ScriptBits : uint8_t {
    kScriptNone     = 0,
    kScriptLatin    = 1u << 0,
    kScriptCjk      = 1u << 1,   /* Han / Hiragana / Katakana / Hangul */
    kScriptCyrillic = 1u << 2,
    kScriptBacktick = 1u << 3,   /* contains '`' (inline code / fence marker) */
};

enum class ScriptFilterMode : uint8_t {
    Off      = 0,
    Auto     = 1,   /* match prompt script: ban CJK on Latin-only prompts */
    BanCjk   = 2,
    BanLatin = 3,
};

inline ScriptFilterMode parse_script_filter(const std::string& s) {
    if (s == "auto")      return ScriptFilterMode::Auto;
    if (s == "ban-cjk")   return ScriptFilterMode::BanCjk;
    if (s == "ban-latin") return ScriptFilterMode::BanLatin;
    return ScriptFilterMode::Off;
}

inline uint8_t classify_utf8_scripts(const char* s, size_t len) {
    uint8_t mask = kScriptNone;
    size_t i = 0;
    while (i < len) {
        const uint8_t c = (uint8_t)s[i];
        if (c < 0x80u) {
            if ((c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z')) mask |= kScriptLatin;
            else if (c == '`') mask |= kScriptBacktick;
            ++i;
            continue;
        }
        uint32_t cp = 0;
        size_t adv = 1;
        if ((c & 0xE0u) == 0xC0u && i + 1 < len) {
            cp = ((uint32_t)(c & 0x1Fu) << 6) | ((uint32_t)s[i + 1] & 0x3Fu);
            adv = 2;
        } else if ((c & 0xF0u) == 0xE0u && i + 2 < len) {
            cp = ((uint32_t)(c & 0x0Fu) << 12) | (((uint32_t)s[i + 1] & 0x3Fu) << 6) |
                 ((uint32_t)s[i + 2] & 0x3Fu);
            adv = 3;
        } else if ((c & 0xF8u) == 0xF0u && i + 3 < len) {
            cp = ((uint32_t)(c & 0x07u) << 18) | (((uint32_t)s[i + 1] & 0x3Fu) << 12) |
                 (((uint32_t)s[i + 2] & 0x3Fu) << 6) | ((uint32_t)s[i + 3] & 0x3Fu);
            adv = 4;
        } else {
            /* Partial UTF-8 lead byte common in BPE CJK tokens (0xE3..0xE9). */
            if (c >= 0xE3u && c <= 0xE9u) mask |= kScriptCjk;
            ++i;
            continue;
        }
        if ((cp >= 0x4E00u && cp <= 0x9FFFu) || (cp >= 0x3400u && cp <= 0x4DBFu) ||
            (cp >= 0x3040u && cp <= 0x30FFu) || (cp >= 0xAC00u && cp <= 0xD7AFu) ||
            (cp >= 0x20000u && cp <= 0x2A6DFu)) {
            mask |= kScriptCjk;
        } else if (cp >= 0x0400u && cp <= 0x04FFu) {
            mask |= kScriptCyrillic;
        } else if ((cp >= 0x00C0u && cp <= 0x024Fu)) {
            mask |= kScriptLatin;
        }
        i += adv;
    }
    return mask;
}

class ScriptVocab {
public:
    void build(const std::vector<std::string>& pieces) {
        masks_.resize(pieces.size());
        for (size_t i = 0; i < pieces.size(); ++i)
            masks_[i] = classify_utf8_scripts(pieces[i].data(), pieces[i].size());
    }

    uint8_t mask_of(int32_t tok) const {
        if (tok < 0 || (size_t)tok >= masks_.size()) return kScriptNone;
        return masks_[(size_t)tok];
    }

    /* Resolve disallowed bitmask for a request given mode and prompt text. */
    static uint8_t banned_mask(ScriptFilterMode mode, const std::string& prompt) {
        if (mode == ScriptFilterMode::BanCjk)   return kScriptCjk;
        if (mode == ScriptFilterMode::BanLatin) return kScriptLatin;
        if (mode == ScriptFilterMode::Auto) {
            const uint8_t pm = classify_utf8_scripts(prompt.data(), prompt.size());
            if ((pm & kScriptLatin) && !(pm & kScriptCjk)) return kScriptCjk;
        }
        return kScriptNone;
    }

    /* Zero-cost-unhit check: returns true if `tok` violates `banned` (preserving Latin inside code). */
    bool is_disallowed(int32_t tok, uint8_t banned, bool in_code) const {
        if (banned == kScriptNone) return false;
        const uint8_t m = mask_of(tok);
        uint8_t eff_ban = banned;
        if (in_code) eff_ban &= (uint8_t)~kScriptLatin;
        return (m & eff_ban) != 0;
    }

    size_t size() const { return masks_.size(); }

private:
    std::vector<uint8_t> masks_;
};

struct ThinkingGuard {
    double  thinking_temperature = -1.0;  /* < 0: use request temperature */
    int64_t max_codeblocks = 0;           /* 0: unlimited */
    bool    force_call_on_reopen = false;
    bool    tools_offered = false;

    bool    in_think = false;
    int     think_blocks_seen = 0;
    int64_t codeblocks_in_think = 0;
    bool    in_fence = false;
    bool    want_exit_think = false;
    bool    want_force_tool = false;

    double effective_temperature(double req_temp) const {
        if (in_think && thinking_temperature >= 0.0) return thinking_temperature;
        return req_temp;
    }

    void on_think_open() {
        in_think = true;
        ++think_blocks_seen;
        codeblocks_in_think = 0;
        in_fence = false;
        if (force_call_on_reopen && tools_offered && think_blocks_seen >= 2)
            want_force_tool = true;
    }

    void on_think_close() {
        in_think = false;
        in_fence = false;
        want_exit_think = false;
    }

    void on_text_piece(const std::string& piece) {
        if (!in_think || max_codeblocks <= 0) return;
        size_t pos = 0;
        while ((pos = piece.find("```", pos)) != std::string::npos) {
            if (!in_fence) {
                in_fence = true;
            } else {
                in_fence = false;
                ++codeblocks_in_think;
                if (codeblocks_in_think >= max_codeblocks) want_exit_think = true;
            }
            pos += 3;
        }
    }
};

}  /* namespace rad */
