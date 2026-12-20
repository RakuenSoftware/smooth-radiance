/* gptoss -- OpenAI GPT-OSS (20B and 120B): alternating sliding-window (128) and full-attention
 * layers with 64 query heads, 8 KV heads (head_dim 64), biased Q/K/V/O projections, per-head
 * learned softmax sinks, NeoX RoPE with YaRN (theta 150000, factor 32, orig 4096, truncate false),
 * and every layer a top-4 softmax-routed MoE (32 experts for 20B, 128 for 120B) with biased
 * router and experts and clamped GPT-OSS SwiGLU ((up + 1) * gate * sigmoid(1.702 * gate)).
 *
 * Weights come from a BF16 checkpoint prepared by `tools/gptoss_prep.py` (which dequantises the
 * MXFP4 experts, de-interleaves gate_up into [gate | up], and optionally zero-pads 2880 -> 3072
 * with exact folded RMSNorm scaling so every K is a multiple of 256 for IQ8R / IQR-V4), or from
 * a recipe-quantised Radiance 2.x container (IQ8R trunk + IQR-V4 or IQ8R experts).
 *
 * Tensor parallelism splits query/KV heads and uses expert parallelism (each rank owns
 * `n_expert_all / world` whole experts), supporting world sizes 1, 2, 4, and 8.
 */
#include <arch/rad_arch.h>
#include <arch/rad_block_attn_q.h>
#include <arch/rad_block_moe_q.h>
#include "rad_abi_layout.h"

#include <climits>
#include <cstdio>
#include <vector>

namespace gptoss {
using namespace rad::arch;

struct Layer {
    bool  sliding = false;
    AttnQ attn{};
    MoeQ  moe{};
};

struct Model {
    Names       nm{};
    Geom        g{};
    int64_t     n_expert_all = 0, top_k = 0, sliding = 128;
    double      swiglu_limit = 7.0, swiglu_alpha = 1.702;
    rad_kvgroup kv_full = 0, kv_win = 0;
    bool        trunk_rot = false;
    int64_t     trunk_g8  = RAD_SCALE_GROUP;

    rad_buf    x = 0, h_out = 0, logits = 0, q = 0, k = 0, v = 0;
    ActQ       h{}, hr{}, attn{};
    MoeQ::Wire mw{};

    rad_weight         token = 0, final_norm = 0, lm_head = 0;
    rad_op             embed = 0, embed_ar = 0, final_rms = 0, gather = 0, logits_op = 0;
    std::vector<Layer> layers;
};

static Model g_model[MAX_SLOTS];

static int64_t meta_i(const RadModelMeta* meta, const char* a, const char* b, int64_t def) {
    int64_t v = meta_text_geti(meta, a, INT64_MIN);
    if (v == INT64_MIN && b) v = meta_text_geti(meta, b, INT64_MIN);
    return v == INT64_MIN ? def : v;
}

static int check_model(const RadModelMeta* meta, const Geom& g, Model& m) {
    m.n_expert_all = meta_i(meta, "num_local_experts", "num_experts", meta->n_expert);
    m.top_k        = meta_i(meta, "num_experts_per_tok", "experts_per_token", meta->n_expert_used);
    m.sliding      = meta_i(meta, "sliding_window", "gptoss.attention.sliding_window", 128);
    m.swiglu_limit = meta_text_getf(meta, "swiglu_limit", 7.0);
    m.swiglu_alpha = meta_text_getf(meta, "swiglu_alpha", 1.702);

    if (g.head_dim != 64 || g.n_head_all != 64 || g.n_head_kv_all != 8 ||
        g.n_embd < 2880 || (g.n_embd % 64) != 0 ||
        g.n_ff_all < 2880 || (g.n_ff_all % 64) != 0 ||
        m.n_expert_all <= 0 || m.top_k <= 0 || m.top_k > m.n_expert_all ||
        m.sliding <= 0 || !(m.swiglu_limit > 0.0) || !(m.swiglu_alpha > 0.0)) {
        fprintf(stderr, "radiance: gptoss: unsupported geometry (%lldL, hidden %lld, ff %lld, "
                        "%lld/%lld heads x %lld, %lld experts top-%lld, sliding %lld)\n",
                (long long)g.n_layer, (long long)g.n_embd, (long long)g.n_ff_all,
                (long long)g.n_head_all, (long long)g.n_head_kv_all, (long long)g.head_dim,
                (long long)m.n_expert_all, (long long)m.top_k, (long long)m.sliding);
        return RAD_E_UNSUPPORTED;
    }
    if (g.world > g.n_head_kv_all || (g.n_head_kv_all % g.world) != 0 ||
        (m.n_expert_all % g.world) != 0) {
        fprintf(stderr, "radiance: gptoss: world_size %d must divide n_head_kv (%lld) and "
                        "num_local_experts (%lld)\n",
                g.world, (long long)g.n_head_kv_all, (long long)m.n_expert_all);
        return RAD_E_UNSUPPORTED;
    }
    return RAD_OK;
}

static int declare(RadBuilder* b, const RadModelMeta* meta, const RadBuildCtx* ctx) {
    if (!b || !meta || !ctx || ctx->rank < 0 || ctx->rank >= MAX_RANKS ||
        rad_build_slot(ctx) >= MAX_SLOTS)
        return RAD_E_INVAL;
    Model& m = g_model[rad_build_slot(ctx)];
    m = Model{};
    m.nm = Names(ctx->scope);

    /* arch_splits_ff = true because we use expert parallelism (whole experts per rank). */
    RAD_ARCH_TRY(geom_from(m.g, meta, ctx, "bf16", RAD_BF16, /*arch_splits_ff=*/true));
    Geom&  g  = m.g;
    Names& nm = m.nm;
    RAD_ARCH_TRY(check_model(meta, g, m));

    if (ctx->kv_dtype != RAD_DT_INVALID && ctx->kv_dtype != RAD_BF16 && ctx->kv_dtype != RAD_I8) {
        fprintf(stderr, "radiance: gptoss serves a bf16 or an int8 KV cache, not %s\n",
                rad_dtype_name((uint32_t)ctx->kv_dtype));
        return RAD_E_UNSUPPORTED;
    }
    RAD_ARCH_TRY(yarn_from(g, meta, "", g.head_dim));

    std::vector<int> is_sliding;
    if (const char* lt = meta_text_gets(meta, "layer_types", nullptr)) {
        RAD_ARCH_TRY(parse_layer_kinds("gptoss", lt, {"sliding_attention"}, "full_attention",
                                       &is_sliding));
        if ((int64_t)is_sliding.size() != g.n_layer) {
            fprintf(stderr, "radiance: gptoss: layer_types names %zu layers for %lld\n",
                    is_sliding.size(), (long long)g.n_layer);
            return RAD_E_UNSUPPORTED;
        }
    } else {
        is_sliding.resize((size_t)g.n_layer);
        for (int64_t l = 0; l < g.n_layer; ++l) is_sliding[(size_t)l] = (l % 2 == 0) ? 1 : 0;
    }

    const int64_t n_expert_local = m.n_expert_all / g.world, top_k = m.top_k;
    RadKVGroupDecl kd{};
    kd.kind      = RAD_KV_FULL;
    kd.dtype     = rad_kv_cache_dtype(ctx, RAD_BF16);
    kd.n_head_kv = g.n_head_kv;
    kd.head_dim  = g.head_dim;
    m.kv_full    = rad_decl_kv_group(b, nm.f("kv_full"), &kd);
    RadKVGroupDecl kw = kd;
    kw.kind           = RAD_KV_WINDOW;
    kw.window         = m.sliding;
    m.kv_win          = rad_decl_kv_group(b, nm.f("kv_win"), &kw);
    if (!m.kv_full || !m.kv_win) return RAD_E_INVAL;
    g.kv_dtype = rad_dtype_name(kd.dtype);

    const bool gguf = rad_meta_geti(meta, "gguf_source", 0) != 0;
    const int64_t T = g.max_tok, qd = g.q_dim(), kvd = g.kv_dim();
    m.layers.resize((size_t)g.n_layer);
    RAD_ARCH_TRY(m.layers[0].attn.q.probe(b, nm, g, nm.f("blk.0.attn_q"),
                                          {gguf ? nm.ckpt("blk.0.attn_q.weight")
                                                : nm.ckpt("model.layers.0.self_attn.q_proj.weight")}));
    RadEncoding enc{};
    m.trunk_rot = weight_enc(b, nm.f("blk.0.attn_q.weight"), &enc) &&
                  trunk_rotation(enc, &m.trunk_g8);

    MoeQ::Config mc{};
    mc.n_expert_all   = m.n_expert_all;
    mc.n_expert       = n_expert_local;
    mc.expert_base    = n_expert_local * g.rank;
    mc.probed_expert  = mc.expert_base;
    mc.top_k          = top_k;
    mc.n_ff_exp       = g.n_ff_all;
    mc.norm_topk      = 1;
    mc.sigmoid_router = 0;
    mc.swiglu_limit   = m.swiglu_limit;
    mc.swiglu_alpha   = m.swiglu_alpha;
    mc.rows           = T < 2048 ? T : 2048;

    MoeQ::Src probe_src{};
    if (gguf) {
        probe_src.experts_gate = nm.ckpt("blk.0.ffn_gate_exps.weight");
        probe_src.experts_up   = nm.ckpt("blk.0.ffn_up_exps.weight");
        probe_src.experts_down = nm.ckpt("blk.0.ffn_down_exps.weight");
    } else {
        probe_src.experts_gate_up = nm.ckpt("model.layers.0.mlp.experts.gate_up_proj");
        probe_src.experts_down    = nm.ckpt("model.layers.0.mlp.experts.down_proj");
    }
    RAD_ARCH_TRY(MoeQ::probe(b, nm, 0, probe_src, &mc));

    const bool exp_a8 = (mc.expert_i8 != 0 || mc.expert_iqr != 0);
    if (m.trunk_rot && (mc.expert_bf16 || !mc.expert_rot)) {
        fprintf(stderr, "radiance: gptoss: rotated int8 trunk requires rotated quantised experts "
                        "(got %s)\n", mc.expert_bf16 ? "bf16" : "unrotated");
        return RAD_E_UNSUPPORTED;
    }

    const bool    rot   = m.trunk_rot;
    const int64_t g8    = m.trunk_g8;
    const bool    h_fed = rot && rad_op_declared(b, "rmsnorm_had_quant_i8g") &&
                          (g.world == 1 || rad_op_declared(b, "ar_rmsnorm_had_quant_i8g"));
    const bool    calib = calib_dir() != nullptr;

    m.x   = decl_b(b, nm.f("x"), RAD_BF16, {T, g.n_embd});
    m.h.x = decl_b(b, nm.f("h"), RAD_BF16, {T, g.n_embd});
    if (rot || (!mc.expert_bf16 && !exp_a8)) {
        RAD_ARCH_TRY(m.h.declare_qs(b, nm, g, "h", g.n_embd, 0, true, !h_fed,
                                    rot ? g8 : (int64_t)RAD_SCALE_GROUP));
        m.h.q8_fed = m.h.q8_rot = h_fed;
    }
    if ((rot && !h_fed) || (!rot && exp_a8)) {
        RAD_ARCH_TRY(m.hr.declare_qs(b, nm, g, "moe_hr", g.n_embd, 0, true, false,
                                     RAD_SCALE_GROUP));
        m.hr.q8_fed = m.hr.q8_rot = true;
    }

    m.q      = decl_b(b, nm.f("attn_q"), RAD_BF16, {T, qd});
    m.k      = decl_b(b, nm.f("attn_k"), RAD_BF16, {T, kvd});
    m.v      = decl_b(b, nm.f("attn_v"), RAD_BF16, {T, kvd});
    m.attn.x = decl_b(b, nm.f("attn_out"), RAD_BF16, {T, qd});
    if (rot) {
        RAD_ARCH_TRY(m.attn.declare_qs(b, nm, g, "attn_out", qd, 0, true, false, g8));
        m.attn.q8_fed = m.attn.q8_rot = true;
    }

    m.h_out  = decl_b(b, nm.f("h_out"), RAD_BF16, {g.max_logit_rows, g.n_embd});
    m.logits = decl_b(b, nm.f("logits"), RAD_F32, {g.max_logit_rows, g.n_vocab});
    RAD_ARCH_TRY(rad_declare_logits(b, m.logits));

    const int64_t S = mc.rows * top_k;
    m.mw.x      = m.x;
    m.mw.h      = m.h;
    m.mw.hr     = m.hr;
    m.mw.logits = decl_b(b, nm.f("moe_logits"), RAD_BF16, {T, m.n_expert_all});
    m.mw.ids    = decl_b(b, nm.f("moe_ids"), RAD_I32, {T, top_k});
    m.mw.ew     = decl_b(b, nm.f("moe_weights"), RAD_BF16, {T, top_k});
    m.mw.eoff   = decl_b(b, nm.f("moe_offsets"), RAD_I32, {n_expert_local + 1});
    m.mw.ecnt   = decl_b(b, nm.f("moe_counts"), RAD_I32, {n_expert_local}, RAD_BUF_PERSIST);
    m.mw.sorted = decl_b(b, nm.f("moe_sorted"), RAD_I32, {S});
    m.mw.egu    = decl_b(b, nm.f("moe_gate_up"), RAD_BF16, {S, 2 * mc.n_ff_exp});
    m.mw.eff.x  = decl_b(b, nm.f("moe_ffn"), RAD_BF16, {S, mc.n_ff_exp});
    if (exp_a8) {
        RAD_ARCH_TRY(m.mw.eff.declare_qs(b, nm, g, "moe_ffn", mc.n_ff_exp, S, true, false,
                                         RAD_SCALE_GROUP));
        m.mw.eff.q8_fed = m.mw.eff.q8_rot = true;
    } else if (!mc.expert_bf16) {
        RAD_ARCH_TRY(m.mw.eff.declare_qs(b, nm, g, "moe_ffn", mc.n_ff_exp, S, true));
    }
    m.mw.edn = decl_b(b, nm.f("moe_down"), RAD_BF16, {S, g.n_embd});

    RAD_ARCH_TRY(map_copy(b, nm.f("token_embd.weight"),
                          gguf ? nm.ckpt("token_embd.weight") : nm.ckpt("model.embed_tokens.weight")));
    RAD_ARCH_TRY(map_copy(b, nm.f("output_norm.weight"),
                          gguf ? nm.ckpt("output_norm.weight") : nm.ckpt("model.norm.weight")));
    RAD_ARCH_TRY(map_copy_alt(b, nm.f("output.weight"),
                              gguf ? nm.ckpt("output.weight") : nm.ckpt("lm_head.weight"),
                              gguf ? nm.ckpt("token_embd.weight") : nm.ckpt("model.embed_tokens.weight")));
    const char* tok_ggml = nullptr;
    const char* head_ggml = nullptr;
    m.token = decl_w_ggml_or(b, nm.f("token_embd.weight"),
                             weight_codes_dtype(b, nm.f("token_embd.weight"), RAD_BF16),
                             {g.n_vocab, g.n_embd}, RAD_ACCESS_VOCAB, RAD_SHARD_ROW, grp_model(),
                             &tok_ggml);
    m.final_norm = decl_w(b, nm.f("output_norm.weight"), RAD_F32, {g.n_embd},
                          RAD_ACCESS_PER_TOKEN, RAD_SHARD_NONE, grp_model());
    m.lm_head = decl_w_ggml_or(b, nm.f("output.weight"),
                               weight_codes_dtype(b, nm.f("output.weight"), RAD_BF16),
                               {g.n_vocab, g.n_embd}, RAD_ACCESS_VOCAB, RAD_SHARD_ROW, grp_model(),
                               &head_ggml);
    m.embed = decl_embed_ggml_or(b, T, g.n_embd, g.n_vocab, g.vocab_off, g.dtype,
                                 m.token, tok_ggml, m.x);
    if (g.world > 1) m.embed_ar = decl_all_reduce_exact(b, g, m.x);

    AttnQ::Wire aw{};
    aw.x = m.x; aw.h = m.h; aw.q = m.q; aw.k = m.k; aw.v = m.v; aw.attn = m.attn;

    const bool  plain_h    = !m.h.cq() && !m.h.cs();
    const char* ar_norm_op = plain_h ? "ar_rmsnorm"
                           : h_fed   ? "ar_rmsnorm_had_quant_i8g"
                                     : "ar_rmsnorm_quant_fp8";
    const bool  ar_fold_ok = g.world != 2 || rad_op_declared(b, ar_norm_op);

    for (int64_t l = 0; l < g.n_layer; ++l) {
        Layer&      lay = m.layers[(size_t)l];
        lay.sliding     = is_sliding[(size_t)l] != 0;
        const char* pre = nm.ckpt("model.layers.%lld", (long long)l);
        const char* sa  = nm.ckpt("%s.self_attn", pre);
        const char* mlp = nm.ckpt("%s.mlp", pre);

        AttnQ::Src as{};
        if (gguf) {
            as.norm   = nm.ckpt("blk.%lld.attn_norm.weight",   (long long)l);
            as.q      = nm.ckpt("blk.%lld.attn_q.weight",      (long long)l);
            as.q_bias = nm.ckpt("blk.%lld.attn_q.bias",        (long long)l);
            as.k      = nm.ckpt("blk.%lld.attn_k.weight",      (long long)l);
            as.k_bias = nm.ckpt("blk.%lld.attn_k.bias",        (long long)l);
            as.v      = nm.ckpt("blk.%lld.attn_v.weight",      (long long)l);
            as.v_bias = nm.ckpt("blk.%lld.attn_v.bias",        (long long)l);
            as.o      = nm.ckpt("blk.%lld.attn_output.weight", (long long)l);
            as.o_bias = nm.ckpt("blk.%lld.attn_output.bias",   (long long)l);
            as.sink   = nm.ckpt("blk.%lld.attn_sinks.weight",  (long long)l);
        } else {
            as.norm   = nm.ckpt("%s.input_layernorm.weight", pre);
            as.q      = nm.ckpt("%s.q_proj.weight", sa);
            as.q_bias = nm.ckpt("%s.q_proj.bias", sa);
            as.k      = nm.ckpt("%s.k_proj.weight", sa);
            as.k_bias = nm.ckpt("%s.k_proj.bias", sa);
            as.v      = nm.ckpt("%s.v_proj.weight", sa);
            as.v_bias = nm.ckpt("%s.v_proj.bias", sa);
            as.o      = nm.ckpt("%s.o_proj.weight", sa);
            as.o_bias = nm.ckpt("%s.o_proj.bias", sa);
            as.sink   = nm.ckpt("%s.sinks", sa);
        }
        as.window = lay.sliding ? m.sliding : 0;

        const rad_kvgroup grp = lay.sliding ? m.kv_win : m.kv_full;
        RAD_ARCH_TRY(rad_bind_layer_kv(b, (int)l, grp));
        LayerFold f = layer_fold(g, l, g.n_layer, nullptr, 0, false);
        if (!ar_fold_ok) {
            f.mix_ar_in = f.mlp_ar_in = kArNone;
            f.mix_ar_out = f.mlp_ar_out = false;
        }
        if (plain_h) {
            lay.attn.ar_out_take = kArOutExact;
            lay.moe.ar_out_take  = kArOutExact;
        }
        RAD_ARCH_TRY(lay.attn.declare(b, nm, g, (int)l, grp, g.head_dim, aw, as,
                                      f.mix_fold, false, f.mix_ar_in, f.mix_ar_out));

        MoeQ::Src ms{};
        ms.cfg                  = mc;
        ms.cfg.calib            = (calib && calib_layer_on((int)l)) ? 1 : 0;
        if (gguf) {
            ms.norm               = nm.ckpt("blk.%lld.post_attention_norm.weight", (long long)l);
            ms.router             = nm.ckpt("blk.%lld.ffn_gate_inp.weight",        (long long)l);
            ms.router_linear_bias = nm.ckpt("blk.%lld.ffn_gate_inp.bias",          (long long)l);
            ms.experts_gate       = nm.ckpt("blk.%lld.ffn_gate_exps.weight",       (long long)l);
            ms.experts_up         = nm.ckpt("blk.%lld.ffn_up_exps.weight",         (long long)l);
            ms.experts_down       = nm.ckpt("blk.%lld.ffn_down_exps.weight",       (long long)l);
            ms.experts_down_bias  = nm.ckpt("blk.%lld.ffn_down_exps.bias",         (long long)l);
        } else {
            ms.norm                 = nm.ckpt("%s.post_attention_layernorm.weight", pre);
            ms.router               = nm.ckpt("%s.router.weight", mlp);
            ms.router_linear_bias   = nm.ckpt("%s.router.bias", mlp);
            ms.experts_gate_up      = nm.ckpt("%s.experts.gate_up_proj", mlp);
            ms.experts_down         = nm.ckpt("%s.experts.down_proj", mlp);
            ms.experts_gate_up_bias = nm.ckpt("%s.experts.gate_up_proj_bias", mlp);
            ms.experts_down_bias    = nm.ckpt("%s.experts.down_proj_bias", mlp);
        }
        RAD_ARCH_TRY(lay.moe.declare(b, nm, g, (int)l, m.mw, ms, true, f.mlp_add,
                                     f.mlp_ar_in, f.mlp_ar_out));
    }

    for (int64_t l = 0; l + 1 < g.n_layer; ++l)
        m.layers[(size_t)l].moe.xp_next = &m.layers[(size_t)(l + 1)].moe;

    m.final_rms = rw(b, RAD_OP(b, "rmsnorm",
                        RAD_PARAMS(RAD_RANGE("M", 1, T), RAD_INT("n", g.n_embd),
                                   RAD_F64("eps", g.eps), RAD_F64("wadd", 0.0),
                                   RAD_STR("dtype", g.dtype)),
                        RAD_WEIGHTS(m.final_norm)),
                     {m.x}, {m.h.x});
    m.gather = rw(b, RAD_OP(b, "gather_rows",
                     RAD_PARAMS(RAD_RANGE("M", 1, g.max_logit_rows), RAD_INT("n", g.n_embd),
                                RAD_STR("dtype", g.dtype)),
                     RAD_NOWEIGHTS),
                  {m.h.x}, {m.h_out});
    m.logits_op = decl_logits_ggml_or(b, g.max_logit_rows, g.n_vocab, g.n_embd, g.dtype,
                                      m.lm_head, head_ggml, m.h_out, m.logits);

    rad_note(b, "GPT-OSS: %lld layers, hidden %lld, ff %lld, top-%lld/%lld softmax MoE, "
                "%lld/%lld heads x %lld, sliding window %lld, %s trunk, %s experts, %s KV cache",
             (long long)g.n_layer, (long long)g.n_embd, (long long)g.n_ff_all,
             (long long)top_k, (long long)m.n_expert_all,
             (long long)g.n_head_all, (long long)g.n_head_kv_all, (long long)g.head_dim,
             (long long)m.sliding,
             rot ? (g8 == RAD_I8_GROUP_WIDE ? "IQ8R" : "rotated int8") : "bf16",
             mc.expert_iqr ? "IQR-V4" : mc.expert_i8 ? "IQ8R" : mc.expert_bf16 ? "bf16" : "quant",
             g.kv_dtype);
    return RAD_OK;
}

static void step(RadCtx* c, const RadBatch* batch) {
    Model& m = g_model[rad_slot(c)];
    RAD_ISSUE(c, m.embed,
              praw(batch->token_ids, RAD_I32, batch->n_tok), RAD_W(m.token),
              brows(m.x, batch->n_tok));
    if (m.embed_ar)
        RAD_ISSUE_N(c, m.embed_ar, (int64_t)batch->n_tok * m.g.n_embd,
                    brows(m.x, batch->n_tok), RAD_NONE);

    for (Layer& layer : m.layers) {
        layer.attn.step(c, batch);
        layer.moe.step(c, batch);
    }

    RAD_ISSUE(c, m.final_rms, brows(m.x, batch->n_tok), RAD_W(m.final_norm),
              brows(m.h.x, batch->n_tok));
    if (batch->n_out > 0) {
        RAD_ISSUE_N(c, m.gather, batch->n_out,
                    brows(m.h.x, batch->n_tok), praw(batch->out_ids, RAD_I32, batch->n_out),
                    brows(m.h_out, batch->n_out));
        RAD_ISSUE_N(c, m.logits_op, batch->n_out,
                    brows(m.h_out, batch->n_out), RAD_W(m.lm_head),
                    brows(m.logits, batch->n_out));
    }
}

static int probe(const RadModelMeta* meta, RadArchProbe* out) {
    if (!meta || !out) return RAD_E_INVAL;
    out->draft_depth = 0;
    return RAD_OK;
}

}  // namespace gptoss

#ifndef RAD_ARCH_NO_EXPORTS
RAD_ARCH_PROBE(gptoss)
static const RadChatFormat kGptOssChatFormat = [] {
    RadChatFormat c{};
    c.struct_size         = (uint32_t)sizeof(RadChatFormat);
    c.name                = "plugin:gptoss";
    c.reasoning_open      = "<|channel|>analysis<|message|>";
    c.reasoning_close     = "<|end|>";
    c.reasoning_in_prompt = RAD_CHAT_THINK_NEVER;
    c.name_prefix         = "to=functions.";
    c.args_form           = RAD_CHAT_ARGS_HARMONY;
    return c;
}();
namespace gptoss {
inline const RadChatFormat* chat_format(const RadModelMeta*) { return &kGptOssChatFormat; }
}
RAD_ARCH_CHAT_FORMAT(gptoss)
RAD_ARCH_MULTI_INSTANCE()
RAD_ARCH_PLUGIN(gptoss, "gptoss", "", "0.1.0",
                "OpenAI GPT-OSS (20B/120B): 64/8 sink attention, sliding 128, top-4 MoE")
#endif
