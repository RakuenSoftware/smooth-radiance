/* wave4_wiring_residual_test.cpp -- Standalone unit tests for Wave-4 Track A/B/C modules:
 *   1. Socket hardening: TCP keepalive, POLLRDHUP w/ unread byte, Slowloris deadline,
 *      --api-key-file, --web-port route surface split (socket_hardening.h)
 *   2. Doctor JSON & multi-error config check JSON (doctor_json.h)
 *   3. Channel-aware cross-token stop-string matcher (stop_matcher.h)
 *   4. GLM-5.3, Inkling-2-Mini, Qwen4, Gemma-4, Mistral-5 v15 parsers (chat_parsers_ext.h)
 *   5. SHA-256 MediaPreprocessCache + singleflight, vision windowing/LPT, Inkling BF16 LUT,
 *      truncated JPEG EOI repair, unified mRoPE positions (media_cache.h)
 *   6. Hadamard-rotated k8v5 KV cache + Inkling-2 hybrid KV sizing (kv_k8v5_had.h)
 *   7. Prompt P*V int8 tile quant & Decode 2^15 softmax scaling (rad_attn_pv8_scale.h)
 *   8. Activation-weighted NVFP4 scale search, 16-tok MoE prior Hessian, FP16-subnormal
 *      folding guard, two-term FP4, STQ PAIR1 (lq_moe_prior_gptq.h)
 *   9. Exact-distribution speculative rejection sampling max(p - q, 0) (accept.h)
 */
#include "rad_test.h"

#include "diag/doctor_json.h"
#include "mem/kv_k8v5_had.h"
#include "mm/media_cache.h"
#include "sample/accept.h"
#include "server/socket_hardening.h"
#include "text/chat_parsers_ext.h"
#include "text/stop_matcher.h"
#include "../kernelcommon/rad_attn_pv8_scale.h"
#include "../libquant/lq_moe_prior_gptq.h"

#include <atomic>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <string>
#include <thread>
#include <vector>

#if defined(__linux__)
#include <sys/socket.h>
#include <unistd.h>
#endif

TEST(wave4_socket_hardening_and_doctor) {
    using namespace rad::server;
    /* HeaderDeadline Slowloris guard */
    HeaderDeadline dl;
    dl.reset(30.0, 1000000000ull);
    CHECK(!dl.expired(1000000000ull + 29000000000ull));
    CHECK(dl.expired(1000000000ull + 30000000000ull));
    CHECK(dl.remaining_ms(1000000000ull + 10000000000ull) == 20000);

    /* --web-port admin/API split */
    CHECK(route_allowed_on_port("/v1/chat/completions", false, true));
    CHECK(!route_allowed_on_port("/v1/chat/completions", true, true));
    CHECK(route_allowed_on_port("/admin/max-in-flight", true, true));
    CHECK(!route_allowed_on_port("/admin/max-in-flight", false, true));
    CHECK(route_allowed_on_port("/health", false, true));
    CHECK(route_allowed_on_port("/health", true, true));
    CHECK(route_allowed_on_port("/openapi.json", false, true));
    CHECK(route_allowed_on_port("/openapi.json", true, true));
    CHECK(route_allowed_on_port("/admin/max-in-flight", false, false));

    /* --api-key-file loader */
    const std::string tmp_key = "/tmp/rad_wave4_test_key.txt";
    {
        std::ofstream f(tmp_key);
        f << "  sk-test-secret-123 \n";
    }
    std::string loaded;
    CHECK(load_api_key_file(tmp_key, &loaded));
    CHECK(loaded == "sk-test-secret-123");
    std::remove(tmp_key.c_str());

#if defined(__linux__)
    /* POLLRDHUP catches peer FIN even with an unread trailing byte still in the buffer! */
    int sv[2] = { -1, -1 };
    if (::socketpair(AF_UNIX, SOCK_STREAM, 0, sv) == 0) {
        CHECK(!peer_closed_pollrdhup(sv[0]));
        const char ch = 'X';
        CHECK(::send(sv[1], &ch, 1, 0) == 1);
        ::shutdown(sv[1], SHUT_WR);
        CHECK(peer_closed_pollrdhup(sv[0]));
        ::close(sv[0]);
        ::close(sv[1]);
    }
#endif

    /* doctor --json & config check --json */
    const auto rep = rad::diag::run_host_doctor(".");
    const std::string j = rep.to_json();
    CHECK(j.find("\"schema_version\":1") != std::string::npos);
    CHECK(j.find("\"checks\":[") != std::string::npos);
    const std::string cj = rad::diag::format_config_check_json(
        false, { { "models[0].tp", "must be >= 1" }, { "port", "out of range" } });
    CHECK(cj.find("\"ok\":false") != std::string::npos);
    CHECK(cj.find("models[0].tp") != std::string::npos);
    CHECK(cj.find("out of range") != std::string::npos);
}

TEST(wave4_channel_stop_matcher_and_model_parsers) {
    using namespace rad::text;
    /* Channel-aware cross-token stop matcher */
    ChannelStopMatcher m;
    m.set_stops(OutputChannel::Content, { "END_STOP", "STOP" });
    /* Reasoning text containing "STOP" MUST NOT trip Content stop strings! */
    auto r0 = m.push(OutputChannel::Reasoning, "Let me think about STOP carefully.");
    CHECK(!r0.matched);
    CHECK(r0.emit == "Let me think about STOP carefully.");

    /* Cross-token stop string split across 3 pieces */
    auto c1 = m.push(OutputChannel::Content, "hello END_");
    CHECK(!c1.matched);
    CHECK(c1.emit == "hello ");  /* "END_" held back cleanly */
    auto c2 = m.push(OutputChannel::Content, "ST");
    CHECK(!c2.matched);
    CHECK(c2.emit.empty());
    auto c3 = m.push(OutputChannel::Content, "OP world");
    CHECK(c3.matched);
    CHECK(c3.matched_stop == "END_STOP");
    CHECK(c3.emit.empty());

    /* GLM-5.3 nullable string 4-byte lookahead */
    GlmNullableLookahead glm;
    glm.reset(/*nullable_string=*/true);
    CHECK(glm.feed("nu").empty());
    CHECK(glm.feed("ll").empty());
    CHECK(glm.finish() == "null");

    glm.reset(/*nullable_string=*/true);
    CHECK(glm.feed("nu").empty());
    CHECK(glm.feed("llify") == "\"nullify");
    CHECK(glm.finish() == "\"");

    /* GLM-5.3 implicit </think> -> <tool_call> exit */
    auto gx = find_glm_think_exit("step 1\n<tool_call>fn</tool_call>");
    CHECK(gx.found && gx.implicit_tool_call);
    CHECK(gx.reasoning_end == 7);
    CHECK(gx.content_start == 7);

    /* Inkling-2 thinking policy & verbatim ToolJsonStream */
    CHECK(inkling_thinking_policy(false, true) == InklingThinkMode::ForbidThinkingViaGrammar);
    CHECK(inkling_thinking_policy(false, false) == InklingThinkMode::PrefillContentText);
    CHECK(std::string(inkling_budget_exhaustion_control(true, false)) == "control_to_header");
    CHECK(std::string(inkling_budget_exhaustion_control(true, true)) == "control_to_text");
    InklingToolJsonStream ijs;
    CHECK(ijs.feed("{\"extra\":1,\"name\":\"ls\",\"args\":").empty());
    CHECK(ijs.feed("{\"path\":\"/tmp") == "{\"path\":\"/tmp");
    CHECK(ijs.feed("\",\"a\":{}}}") == "\",\"a\":{}}");
    CHECK(ijs.done);
    CHECK(ijs.args_buf == "{\"path\":\"/tmp\",\"a\":{}}");

    /* Qwen4 mid-think tool call promotion & orphan-close stripping */
    auto qp = resolve_qwen_mid_think_tool_calls("thinking...\n<tool_call>foo</tool_call>\n");
    CHECK(qp.promoted);
    CHECK(qp.reasoning == "thinking...");
    CHECK(qp.promoted_calls == "<tool_call>foo</tool_call>\n");

    auto qno = resolve_qwen_mid_think_tool_calls("plan:\n<tool_call>foo</tool_call>\nWait, let me reconsider.");
    CHECK(!qno.promoted);

    CHECK(strip_qwen_orphan_close("done!\n</parameter>\n</function>\n</tool_call>", true) == "done!");
    CHECK(strip_qwen_orphan_close("literal </tool_call>", false) == "literal </tool_call>");
    CHECK(qwen4_tool_result_sort_key(2, 1) < qwen4_tool_result_sort_key(2, 2));

    /* Gemma-4 \uXXXX & high-surrogate boundary guard */
    CHECK(gemma4_has_incomplete_json_escape("abc\\"));
    CHECK(gemma4_has_incomplete_json_escape("abc\\u00"));
    CHECK(gemma4_has_incomplete_json_escape("abc\\uD83D"));
    CHECK(!gemma4_has_incomplete_json_escape("abc\\u0041"));
    CHECK(!gemma4_has_incomplete_json_escape("abc\\\\"));

    /* Mistral-5 v15 normalizer */
    auto mt = normalize_mistral5_turns({
        { "user", "hi", false, false },
        { "user", "look", true, false },
        { "assistant", "sure   ", false, false },
    });
    CHECK(mt.size() == 2);
    CHECK(mt[0].text == "hi\n\nlook");
    CHECK(mt[0].has_image && mt[0].image_before_text);
    CHECK(mt[1].text == "sure");
    CHECK(mistral5_reasoning_effort(false, "high") == "low");
}

TEST(wave4_vision_cache_window_lut_and_mrope) {
    using namespace rad::mm;
    /* FIPS 180-4 SHA-256("abc") = ba7816bf 8f01cfea 414140de 5dae2223 ... */
    const auto d = sha256_bytes(reinterpret_cast<const uint8_t*>("abc"), 3);
    CHECK(d.bytes[0] == 0xba && d.bytes[1] == 0x78 && d.bytes[2] == 0x16 && d.bytes[3] == 0xbf);
    CHECK(d.bytes[31] == 0xad);

    /* MediaPreprocessCache LRU + concurrent singleflight dedup */
    MediaPreprocessCache cache(1024);
    MediaCacheKey key{ d, 0, 1 };
    std::atomic<int> compute_calls{ 0 };
    std::vector<std::thread> ths;
    for (int i = 0; i < 4; ++i) {
        ths.emplace_back([&] {
            auto p = cache.get_or_compute(key, [&] {
                ++compute_calls;
                auto res = std::make_shared<CachedMediaPayload>();
                res->bf16_patches.assign(64, 0x3f80u);
                return res;
            });
            CHECK(p != nullptr && p->bf16_patches.size() == 64);
        });
    }
    for (auto& t : ths) t.join();
    CHECK(compute_calls.load() == 1);

    /* Vision windowing & LPT multi-rank balancing */
    std::vector<VisionItemSpec> items = {
        { 0, 100, 1 }, { 1, 400, 1 }, { 2, 200, 1 }, { 3, 300, 1 }
    };
    const auto wins = plan_vision_windows(items, 550);
    CHECK(wins.size() == 2);
    const auto lpt = balance_vision_lpt(items, 2);
    CHECK(lpt.size() == 2);
    CHECK(lpt[0].size() + lpt[1].size() == 4);

    /* Inkling-2 257-entry BF16 LUT & truncated JPEG EOI repair */
    const auto lut = InklingPixelLut::build();
    CHECK(lut.ch[0][256] == f32_to_bf16_rne(-1.0f));
    CHECK(bf16_to_f32_exact(lut.ch[0][0]) < -0.95f);
    CHECK(bf16_to_f32_exact(lut.ch[0][255]) > 0.95f);

    std::vector<uint8_t> jpeg = { 0xFF, 0xD8, 0xFF, 0xE0, 0x00, 0x10 };
    CHECK(repair_truncated_jpeg_eoi(jpeg));
    CHECK(jpeg[jpeg.size() - 2] == 0xFF && jpeg[jpeg.size() - 1] == 0xD9);
    CHECK(!repair_truncated_jpeg_eoi(jpeg));

    /* Unified mRoPE positions */
    MRopePositions mp;
    std::string merr;
    CHECK(build_mrope_positions(8, { { 2, 1, 2, 2 } }, &mp, &merr));
    CHECK(mp.pos_x[2] == 2 && mp.pos_x[3] == 3 && mp.pos_y[4] == 3);
    CHECK(mp.pos_t[6] == 4 && mp.pos_t[7] == 5);
    /* Prompt ending in image span must be rejected */
    CHECK(!build_mrope_positions(6, { { 2, 1, 2, 2 } }, &mp, &merr));
}

TEST(wave4_k8v5_pv8_gptq_and_exact_rejection) {
    /* 1. Hadamard-rotated k8v5 KV cache */
    float vec[64], orig[64];
    for (int i = 0; i < 64; ++i) {
        orig[i] = (i == 7) ? 12.0f : (0.1f * std::sin((float)i));
        vec[i] = orig[i];
    }
    rad::kv::fwht_normalized_inplace(vec, 64);
    /* Quantize rotated K & V */
    rad::kv::K8Block32 kb0 = rad::kv::pack_k8_block(vec);
    rad::kv::K8Block32 kb1 = rad::kv::pack_k8_block(vec + 32);
    rad::kv::V5Block32 vb0 = rad::kv::pack_v5_block(vec);
    rad::kv::V5Block32 vb1 = rad::kv::pack_v5_block(vec + 32);
    float rec_k[64], rec_v[64];
    rad::kv::unpack_k8_block(kb0, rec_k);
    rad::kv::unpack_k8_block(kb1, rec_k + 32);
    rad::kv::unpack_v5_block(vb0, rec_v);
    rad::kv::unpack_v5_block(vb1, rec_v + 32);
    rad::kv::fwht_normalized_inplace(rec_k, 64);
    rad::kv::fwht_normalized_inplace(rec_v, 64);
    double mse_k = 0.0, mse_v = 0.0;
    for (int i = 0; i < 64; ++i) {
        mse_k += (rec_k[i] - orig[i]) * (rec_k[i] - orig[i]);
        mse_v += (rec_v[i] - orig[i]) * (rec_v[i] - orig[i]);
    }
    CHECK(std::sqrt(mse_k / 64.0) < 0.03);
    CHECK(std::sqrt(mse_v / 64.0) < 0.12);
    /* 45.3125% of FP16 VRAM */
    const size_t k8v5_b = rad::kv::k8v5_bytes_per_token(8, 128);
    const size_t fp16_b = 4u * 8u * 128u;
    CHECK(k8v5_b * 128u == fp16_b * 58u);
    CHECK(rad::kv::inkling2_kv_bytes(131072) < rad::kv::inkling2_kv_bytes(262144));

    /* 2. Decode 2^15 softmax scaling preserves >32K tail probs through FP16 rounding */
    const float tiny_p = 1.0e-6f;  /* flushes to 0 or deep subnormal in raw FP16 */
    const float scaled = rad::attn::scale_prob_for_fp16_mma(tiny_p);
    const float rt_fp16 = rad::kv::k8v5_f16_to_f32(rad::kv::k8v5_f32_to_f16(scaled));
    const float recovered = rad::attn::unscale_num_after_fp16_mma(rt_fp16);
    CHECK(std::fabs(recovered - tiny_p) < 1e-8f);

    /* Prompt P*V int8 tile quant */
    float probs[64], vsc[64];
    int8_t vi8[64];
    float exact_dot = 0.0f;
    for (int i = 0; i < 64; ++i) {
        probs[i] = 1.0f / 64.0f;
        vsc[i] = 0.05f + 0.001f * (float)(i & 7);
        vi8[i] = (int8_t)((i % 15) - 7);
        exact_dot += probs[i] * vsc[i] * (float)vi8[i];
    }
    const auto pvq = rad::attn::quantize_pv8_tile64(probs, vsc);
    const float approx_dot = rad::attn::dot_pv8_tile64(pvq, vi8);
    CHECK(std::fabs(approx_dot - exact_dot) < 1e-3f);

    /* 3. Activation-weighted NVFP4 scale search, 16-tok prior, subnormal guard, 2-term FP4 */
    float w16[16], diag_h[16];
    for (int i = 0; i < 16; ++i) {
        w16[i] = (i == 0) ? 5.9f : (0.4f * (float)((i % 5) - 2));
        diag_h[i] = (i == 0) ? 0.01f : 10.0f;
    }
    const float s_opt = lq::search_nvfp4_ue4m3_scale(w16, diag_h);
    CHECK(s_opt > 0.0f && s_opt <= 1.2f);
    CHECK(!lq::nvfp4_fold_safe_from_fp16_subnormals(1e-4f, 1.0f));
    CHECK(lq::nvfp4_fold_safe_from_fp16_subnormals(1.0f, 1.0f));

    float h_exp[4] = { 10.0f, 0.0f, 0.0f, 10.0f };
    float h_lay[4] = { 2.0f, 0.0f, 0.0f, 2.0f };
    float h_out[4] = {};
    lq::blend_expert_hessian_with_prior(h_exp, 0.0, h_lay, 4, h_out, 16.0);
    CHECK(std::fabs(h_out[0] - 2.0f) < 1e-5f);
    lq::blend_expert_hessian_with_prior(h_exp, 16.0, h_lay, 4, h_out, 16.0);
    CHECK(std::fabs(h_out[0] - 6.0f) < 1e-5f);

    const auto tt = lq::quantize_fp4_two_term16(w16);
    float dq2[16];
    lq::dequantize_fp4_two_term16(tt, dq2);
    double err1 = 0.0, err2 = 0.0;
    for (int i = 0; i < 16; ++i) {
        const float dq1 = tt.s1 * tt.q1[i];
        err1 += (w16[i] - dq1) * (w16[i] - dq1);
        err2 += (w16[i] - dq2[i]) * (w16[i] - dq2[i]);
    }
    CHECK(err2 < err1 * 0.25);

    const auto p1 = lq::decode_stq_pair1(0x1234u);
    CHECK(std::isfinite(p1.first) && std::isfinite(p1.second));

    /* 4. Exact-distribution speculative rejection sampling max(p - q, 0) */
    const int32_t draft[2] = { 10, 20 };
    const float p_tok[2] = { 0.8f, 0.2f };
    const float q_tok[2] = { 0.5f, 0.8f };  /* ratio[0]=1.0 (accept), ratio[1]=0.25 (reject for u=0.5) */
    const float u_acc[2] = { 0.9f, 0.5f };
    const float p_res[3] = { 0.1f, 0.2f, 0.7f };
    const float q_res[3] = { 0.3f, 0.6f, 0.1f };  /* residual only positive on index 2 -> id 30 */
    const int32_t cands[3] = { 10, 20, 30 };
    int32_t out[3] = {};
    int32_t n_acc = -1;
    CHECK(rad::accept_rejection_exact(draft, 2, p_tok, q_tok, u_acc,
                                      p_res, q_res, 3, cands, 0.5f, 99, out, &n_acc) == RAD_OK);
    CHECK(n_acc == 1);
    CHECK(out[0] == 10);
    CHECK(out[1] == 30);
}

RAD_TEST_MAIN()
