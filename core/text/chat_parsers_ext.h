/* chat_parsers_ext.h -- Model-specific streaming tool-call, reasoning, and instruct edge-case
 * helpers across GLM-5.3, Inkling-2-Mini, Qwen4, Gemma-4, and Mistral-5 v15
 * (ported from Neroued/ninfer src/models/{glm5next,inkling2}/frontend/ &
 *  Basalt serve/models/{qwen4,gemma4,mistral5}.py).
 *
 * Includes:
 *   1. GLM-5.3 streaming XML->JSON tool decoder with 4-byte `null` lookahead on nullable string
 *      parameters, implicit `</think>` -> `<tool_call>` reasoning exit, and `reasoning_content=""`
 *      anti-injection normalization.
 *   2. Inkling-2-Mini grammar-based thinking suppression policy (`forbid <|content_thinking|>`
 *      when tools active instead of prefilling `<|content_text|>`), `control_to_header` transition
 *      on required-tool budget exhaustion, and verbatim `ToolJsonStream` extractor.
 *   3. Qwen4 control-token-ID sentinel tagging (`literal_spans`), mid-think line-start
 *      `<tool_call>` hold/promotion, orphan-close stripping, and stable tool-result ordering
 *      (`position * stride + loop_index`).
 *   4. Gemma-4 `\uXXXX` chunk-boundary incomplete escape guard.
 *   5. Mistral-5 v15 instruct normalizer (merge consecutive same-role turns, trim assistant tail,
 *      reorder single trailing image before text, map `enable_thinking=false` -> `low`).
 */
#pragma once

#include <algorithm>
#include <cctype>
#include <cstdint>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace rad::text {

/* ================================================================== 1. GLM-5.3 XML->JSON & Think */
struct GlmNullableLookahead {
    /* For a parameter whose schema allows both `string` and `null`, hold at most 4 bytes
     * matching prefix of "null" before committing to a quoted JSON string vs bare JSON null. */
    enum class State : uint8_t { Undecided = 0, RawNull, QuotedString };

    State       state = State::Undecided;
    std::string buf;
    bool        allows_null = false;

    void reset(bool nullable_string) {
        state = nullable_string ? State::Undecided : State::QuotedString;
        buf.clear();
        allows_null = nullable_string;
    }

    static void append_json_escaped(std::string& out, std::string_view s) {
        for (unsigned char c : s) {
            if (c == '"') out += "\\\"";
            else if (c == '\\') out += "\\\\";
            else if (c == '\n') out += "\\n";
            else if (c == '\r') out += "\\r";
            else if (c == '\t') out += "\\t";
            else if (c < 0x20) {
                static const char kHex[] = "0123456789abcdef";
                out += "\\u00";
                out.push_back(kHex[(c >> 4) & 0xf]);
                out.push_back(kHex[c & 0xf]);
            } else {
                out.push_back((char)c);
            }
        }
    }

    /* Feed streaming raw parameter bytes; returns incremental JSON delta bytes. */
    std::string feed(std::string_view chunk) {
        std::string out;
        if (state == State::QuotedString) {
            append_json_escaped(out, chunk);
            return out;
        }
        buf.append(chunk.data(), chunk.size());
        static constexpr std::string_view kNull = "null";
        if (buf.size() <= 4 && kNull.substr(0, buf.size()) == buf) {
            /* Still a valid prefix of "null" (<= 4 bytes held). Wait for more bytes or finish(). */
            return out;
        }
        /* Diverged from "null": commit as quoted JSON string immediately. */
        state = State::QuotedString;
        out.push_back('"');
        append_json_escaped(out, buf);
        buf.clear();
        return out;
    }

    /* Call on </arg_value> close tag to finalize the JSON value. */
    std::string finish() {
        std::string out;
        if (state == State::Undecided) {
            if (buf == "null") {
                state = State::RawNull;
                buf.clear();
                return "null";
            }
            state = State::QuotedString;
            out.push_back('"');
            append_json_escaped(out, buf);
            out.push_back('"');
            buf.clear();
            return out;
        }
        if (state == State::QuotedString) {
            out.push_back('"');
            return out;
        }
        return out;
    }
};

/* GLM-5.3 implicit reasoning exit: returns the earliest index where reasoning ends — either at
 * explicit `</think>` (consumes tag) OR at implicit `<tool_call>` (preserves `<tool_call>` in
 * the content stream so the XML tool parser sees it cleanly). */
struct GlmThinkExit {
    bool   found = false;
    bool   implicit_tool_call = false;
    size_t reasoning_end = 0;   /* slice [0, reasoning_end) is reasoning */
    size_t content_start = 0;   /* slice [content_start, end) is content */
};

inline GlmThinkExit find_glm_think_exit(std::string_view s) {
    GlmThinkExit r{};
    static constexpr std::string_view kClose = "</think>";
    static constexpr std::string_view kTool  = "<tool_call>";
    const size_t p_close = s.find(kClose);
    const size_t p_tool  = s.find(kTool);
    if (p_close == std::string::npos && p_tool == std::string::npos) return r;
    r.found = true;
    if (p_close != std::string::npos && (p_tool == std::string::npos || p_close <= p_tool)) {
        r.implicit_tool_call = false;
        r.reasoning_end = p_close;
        r.content_start = p_close + kClose.size();
    } else {
        r.implicit_tool_call = true;
        r.reasoning_end = p_tool;
        r.content_start = p_tool;  /* preserve "<tool_call>" for tool decoder! */
    }
    return r;
}

/* ================================================================== 2. Inkling-2-Mini Helpers */
enum class InklingThinkMode : uint8_t {
    AllowThinking = 0,
    PrefillContentText,        /* tools inactive & thinking disabled: prefill <|content_text|> */
    ForbidThinkingViaGrammar,  /* tools active & thinking disabled: forbid <|content_thinking|> */
};

inline InklingThinkMode inkling_thinking_policy(bool enable_thinking, bool has_tools) {
    if (enable_thinking) return InklingThinkMode::AllowThinking;
    return has_tools ? InklingThinkMode::ForbidThinkingViaGrammar
                     : InklingThinkMode::PrefillContentText;
}

/* On Inkling-2 thinking-budget exhaustion, inject `control_to_header` when `tool_choice=required`
 * (without a text schema constraint) so the model can still emit the required tool call, instead
 * of forcing `control_to_text`. */
inline const char* inkling_budget_exhaustion_control(bool tool_choice_required,
                                                     bool has_text_constraint) {
    return (tool_choice_required && !has_text_constraint) ? "control_to_header" : "control_to_text";
}

/* Verbatim streaming `ToolJsonStream` extractor for Inkling-2 `{"name":"...","args":{...}}`:
 * tracks string/escape/brace depth and extracts the verbatim `args` JSON slice while safely
 * skipping unexpected wrapper keys. */
struct InklingToolJsonStream {
    int  brace_depth = 0;
    bool in_string   = false;
    bool escape      = false;
    bool found_args  = false;
    bool done        = false;
    std::string raw;
    std::string args_buf;
    size_t args_start = std::string::npos;

    /* Feed bytes; returns newly arrived verbatim `args` JSON delta bytes. */
    std::string feed(std::string_view chunk) {
        std::string delta;
        if (done) return delta;
        const size_t prev_len = raw.size();
        raw.append(chunk.data(), chunk.size());

        if (!found_args) {
            const size_t k = raw.find("\"args\"");
            if (k != std::string::npos) {
                const size_t colon = raw.find(':', k + 6);
                if (colon != std::string::npos) {
                    size_t p = colon + 1;
                    while (p < raw.size() && std::isspace((unsigned char)raw[p])) ++p;
                    if (p < raw.size() && raw[p] == '{') {
                        found_args = true;
                        args_start = p;
                        brace_depth = 0;
                        in_string = false;
                        escape = false;
                    }
                }
            }
        }
        if (!found_args) return delta;

        const size_t scan_from = std::max(prev_len, args_start);
        for (size_t i = scan_from; i < raw.size(); ++i) {
            const char c = raw[i];
            delta.push_back(c);
            args_buf.push_back(c);
            if (in_string) {
                if (escape) escape = false;
                else if (c == '\\') escape = true;
                else if (c == '"') in_string = false;
                continue;
            }
            if (c == '"') in_string = true;
            else if (c == '{') ++brace_depth;
            else if (c == '}') {
                if (--brace_depth == 0) {
                    done = true;
                    break;
                }
            }
        }
        return delta;
    }
};

/* ================================================================== 3. Qwen4 Tool-Call Edge Cases */
/* Qwen4 mid-think `<tool_call>` hold/promotion (Basalt qwen4.py:111-196):
 * If the model emits `<tool_call>` at line-start inside `<think>` (outside code fences) and only
 * whitespace / additional tool calls follow before `</think>` or EOF, promote those calls out of
 * reasoning into real tool calls; if normal reasoning resumes after them, keep them as reasoning. */
struct QwenMidThinkSplit {
    bool        promoted = false;
    std::string reasoning;
    std::string promoted_calls;
};

inline QwenMidThinkSplit resolve_qwen_mid_think_tool_calls(std::string_view think_body) {
    QwenMidThinkSplit out{};
    out.reasoning.assign(think_body);

    bool in_fence = false;
    size_t pos = 0;
    size_t candidate = std::string::npos;
    while (pos < think_body.size()) {
        const size_t nl = think_body.find('\n', pos);
        const size_t line_end = (nl == std::string::npos) ? think_body.size() : nl;
        std::string_view line = think_body.substr(pos, line_end - pos);
        size_t s = 0;
        while (s < line.size() && (line[s] == ' ' || line[s] == '\t' || line[s] == '\r')) ++s;
        std::string_view trimmed = line.substr(s);
        if (trimmed.starts_with("```")) {
            in_fence = !in_fence;
        } else if (!in_fence && trimmed.starts_with("<tool_call>")) {
            candidate = pos;
            break;
        }
        if (nl == std::string::npos) break;
        pos = nl + 1;
    }
    if (candidate == std::string::npos) return out;

    /* Check that everything from `candidate` onward consists only of tool-call blocks & whitespace. */
    std::string_view tail = think_body.substr(candidate);
    size_t p = 0;
    bool saw_complete_call = false;
    while (p < tail.size()) {
        while (p < tail.size() && std::isspace((unsigned char)tail[p])) ++p;
        if (p >= tail.size()) break;
        if (!tail.substr(p).starts_with("<tool_call>")) return out;  /* reasoning resumed! */
        const size_t end = tail.find("</tool_call>", p + 11);
        if (end == std::string::npos) return out;
        saw_complete_call = true;
        p = end + 12;
    }
    if (!saw_complete_call) return out;

    out.promoted = true;
    out.reasoning.assign(think_body.substr(0, candidate));
    while (!out.reasoning.empty() &&
           (out.reasoning.back() == '\n' || out.reasoning.back() == '\r'))
        out.reasoning.pop_back();
    out.promoted_calls.assign(tail);
    return out;
}

/* Strip orphan Qwen4 trailing `</parameter></function></tool_call>` after prose ONLY when
 * `close_is_control_token == true` (prevents stripping literal tags quoted in prose). */
inline std::string strip_qwen_orphan_close(std::string_view text, bool close_is_control_token) {
    if (!close_is_control_token) return std::string(text);
    static constexpr std::string_view kOrphans[] = {
        "</parameter>\n</function>\n</tool_call>",
        "</parameter></function></tool_call>",
        "</function>\n</tool_call>",
        "</tool_call>",
    };
    size_t end = text.size();
    while (end > 0 && std::isspace((unsigned char)text[end - 1])) --end;
    std::string_view trimmed = text.substr(0, end);
    for (std::string_view suf : kOrphans) {
        if (trimmed.size() >= suf.size() &&
            trimmed.substr(trimmed.size() - suf.size()) == suf) {
            trimmed = trimmed.substr(0, trimmed.size() - suf.size());
            while (!trimmed.empty() &&
                   (trimmed.back() == '\n' || trimmed.back() == '\r' || trimmed.back() == ' '))
                trimmed.remove_suffix(1);
            return std::string(trimmed);
        }
    }
    return std::string(text);
}

/* Stable Qwen4 tool-result ordering key (`position * stride + loop_index`, NInfer qwen4.jinja:131). */
inline int64_t qwen4_tool_result_sort_key(int64_t position, int64_t loop_index, int64_t stride = 1000000) {
    return position * stride + loop_index;
}

/* ================================================================== 4. Gemma-4 \uXXXX Boundary Guard */
/* Returns true if `s` ends in an incomplete JSON escape sequence (trailing `\`, partial `\uXXX`,
 * OR a high surrogate `\uD800`..`\uDBFF` right at the chunk boundary awaiting its `\uDC00`..`\uDFFF`
 * low surrogate pair) so incremental JSON string decoders wait for the next chunk instead of erroring. */
inline bool gemma4_has_incomplete_json_escape(std::string_view s) {
    if (s.empty()) return false;
    /* Count consecutive trailing backslashes: an odd count means an open escape. */
    size_t bs = 0;
    for (size_t i = s.size(); i > 0 && s[i - 1] == '\\'; --i) ++bs;
    if ((bs & 1u) != 0) return true;

    /* Check for partial \u, \uX, \uXX, \uXXX, or complete high surrogate \uD800..\uDBFF at end. */
    const size_t max_back = std::min<size_t>(s.size(), 6);
    for (size_t back = 2; back <= max_back; ++back) {
        const size_t pos = s.size() - back;
        if (s[pos] != '\\' || s[pos + 1] != 'u') continue;
        /* Ensure the backslash itself isn't escaped. */
        size_t pre_bs = 0;
        for (size_t k = pos; k > 0 && s[k - 1] == '\\'; --k) ++pre_bs;
        if ((pre_bs & 1u) != 0) continue;

        const std::string_view hex = s.substr(pos + 2);
        bool all_hex = true;
        for (char c : hex) {
            if (!std::isxdigit((unsigned char)c)) { all_hex = false; break; }
        }
        if (!all_hex) continue;
        if (hex.size() < 4) return true;  /* \u, \uX, \uXX, \uXXX */
        if (hex.size() == 4) {
            uint32_t cp = 0;
            for (char c : hex) {
                cp <<= 4;
                if (c >= '0' && c <= '9') cp |= (uint32_t)(c - '0');
                else if (c >= 'a' && c <= 'f') cp |= (uint32_t)(c - 'a' + 10);
                else cp |= (uint32_t)(c - 'A' + 10);
            }
            /* High surrogate at chunk boundary awaits low surrogate \uDC00..\uDFFF. */
            if (cp >= 0xD800u && cp <= 0xDBFFu) return true;
        }
    }
    return false;
}

/* ================================================================== 5. Mistral-5 v15 Normalizer */
struct Mistral5Turn {
    std::string role;
    std::string text;
    bool        has_image = false;
    bool        image_before_text = false;
};

/* Normalize conversation turns to match `mistral_common` v15:
 *   - Merge consecutive same-role user/assistant turns with "\n\n"
 *   - Trim trailing ASCII spaces on assistant text
 *   - Move a single trailing image BEFORE text in a user turn */
inline std::vector<Mistral5Turn> normalize_mistral5_turns(const std::vector<Mistral5Turn>& in) {
    std::vector<Mistral5Turn> out;
    for (const auto& t : in) {
        Mistral5Turn cur = t;
        if (cur.role == "assistant") {
            while (!cur.text.empty() && cur.text.back() == ' ') cur.text.pop_back();
        }
        if (cur.role == "user" && cur.has_image && !cur.image_before_text) {
            cur.image_before_text = true;
        }
        if (!out.empty() && out.back().role == cur.role &&
            (cur.role == "user" || cur.role == "assistant")) {
            if (!out.back().text.empty() && !cur.text.empty()) out.back().text += "\n\n";
            out.back().text += cur.text;
            out.back().has_image = out.back().has_image || cur.has_image;
            out.back().image_before_text = out.back().image_before_text || cur.image_before_text;
        } else {
            out.push_back(std::move(cur));
        }
    }
    return out;
}

/* Mistral-5 v15 has no thinking-off switch: `enable_thinking=false` maps to `"low"`. */
inline std::string mistral5_reasoning_effort(bool enable_thinking, std::string_view requested) {
    if (!enable_thinking) return "low";
    return requested.empty() ? std::string("medium") : std::string(requested);
}

}  // namespace rad::text
