/* Dense Qwen3-VL graph contracts, independent of the core planner and GPU. */
#define RAD_ARCH_NO_EXPORTS 1
#include "arch_fakes.h"
#include "../arch/qwen3vl/qwen3vl.cpp"

namespace {
RadModelMeta model_meta() {
    static const char* keys[] = {"text_config.rope_scaling.mrope_interleaved",
        "text_config.rope_scaling.mrope_section", "vision_config.depth",
        "vision_config.hidden_size", "vision_config.num_heads", "vision_config.intermediate_size",
        "vision_config.patch_size", "vision_config.temporal_patch_size", "vision_config.in_channels",
        "vision_config.spatial_merge_size", "vision_config.out_hidden_size",
        "vision_config.num_position_embeddings", "vision_config.deepstack_visual_indexes",
        "tie_word_embeddings"};
    static const char* vals[] = {"1", "24 20 20", "3", "128", "4", "256", "2", "2", "3",
        "2", "512", "16", "0 1 2", "0"};
    RadModelMeta m{};
    m.n_layers = 4; m.n_embd = 512; m.n_head = 4; m.n_head_kv = 2;
    m.head_dim = 128; m.n_ff = 1024; m.n_vocab = 1024;
    m.rms_eps = 1e-6; m.rope_theta = 5000000;
    m.n_kv = sizeof(keys) / sizeof(keys[0]); m.kv_key = keys; m.kv_val = vals;
    return m;
}
void formats(RadBuilder& b, bool quantized) {
    if (quantized) for (const char* key : {"attn_qkv.weight", "attn_output.weight",
                                         "ffn_gate_up.weight", "ffn_down.weight"})
        b.encs.push_back({key, rad_enc_affine(RAD_I4, RAD_F16, 1, 128)});
    b.encs.push_back({"", rad_enc_plain(RAD_BF16)});
}
}

TEST(qwen3vl_deepstack_runs_after_complete_residual_on_each_tensor_rank) {
    for (int world : {1, 2}) for (int rank = 0; rank < world; ++rank) {
        RadBuilder b; formats(b, false);
        auto meta = model_meta(); auto ctx = build_ctx(rank, world); ctx.max_enc_patches = 16;
        REQUIRE_EQ(qwen3vl::declare(&b, &meta, &ctx), (int)RAD_OK);
        auto& model = qwen3vl::g_model[rad_build_slot(&ctx)];
        CHECK_EQ(b.encoder.n_aux, 3);
        CHECK_EQ(model.op_deepstack[3], (rad_op)0);
        for (int tap = 0; tap < 3; ++tap) CHECK_EQ(b.encoder.aux_out[tap], model.vit.b_ds[tap]);
        auto batch = prefill_batch(); batch.n_mm_rows = 2; batch.n_mm_aux = 3;
        uint16_t aux[3][1024]{}; int32_t rows[] = {1, 33}; uint16_t base[1024]{};
        batch.mm_rows = rows; batch.mm_embd = base;
        for (int tap = 0; tap < 3; ++tap) batch.mm_aux[tap] = aux[tap];
        RadCtx c; c.b = &b; c.batch = &batch; c.rank = rank; c.world = world;
        qwen3vl::step(&c, &batch);
        CHECK(c.step_fail.empty());
        for (int tap = 0; tap < 3; ++tap) {
            size_t add_at = 0, tap_at = 0;
            for (size_t i = 0; i < c.issues.size(); ++i) {
                const auto& issue = c.issues[i];
                if (issue.op == model.layers[tap].mlp.op_add) add_at = i;
                if (issue.op == model.op_deepstack[tap]) {
                    tap_at = i; CHECK_EQ(issue.opd[0].raw, static_cast<void*>(aux[tap]));
                }
            }
            CHECK(tap_at > add_at);
            const auto& attn = model.layers[tap].attn;
            const auto* store = b.op_of(attn.op_kv_store);
            REQUIRE(store != nullptr);
            CHECK(std::find(store->reads.begin(), store->reads.end(), attn.w.k) != store->reads.end());
        }
        CHECK_LINT(b, &c);
        c.issues.clear(); batch.n_mm_rows = 0;
        qwen3vl::step(&c, &batch);
        CHECK(c.step_fail.empty());
        for (const auto& i : c.issues) for (int tap = 0; tap < 3; ++tap)
            CHECK(i.op != model.op_deepstack[tap]);
        CHECK_LINT(b, &c);
    }
}

TEST(qwen3vl_w4a8_uses_row_quantization_and_keeps_untied_output_head) {
    RadBuilder b; formats(b, true);
    auto meta = model_meta(); auto ctx = build_ctx();
    REQUIRE_EQ(qwen3vl::declare(&b, &meta, &ctx), (int)RAD_OK);
    auto& m = qwen3vl::g_model[rad_build_slot(&ctx)];
    for (const auto& l : m.layers) {
        CHECK(l.attn.qkv.row_i8); CHECK(l.attn.o.row_i8);
        CHECK(l.mlp.gate_up.row_i8); CHECK(l.mlp.down.row_i8);
    }
    bool head = false;
    for (const auto& map : b.maps) if (map.declared == "output.weight") {
        REQUIRE_EQ(map.src.size(), (size_t)1); CHECK_EQ(map.src[0], std::string("lm_head.weight")); head = true;
    }
    CHECK(head);
    RadBatch batch = prefill_batch(); RadCtx c; c.b = &b; c.batch = &batch;
    qwen3vl::step(&c, &batch); CHECK_LINT(b, &c);
}

TEST(qwen3vl_refuses_incomplete_deepstack_instead_of_silently_omitting_it) {
    RadBuilder b; formats(b, false);
    auto meta = model_meta(); auto ctx = build_ctx(); ctx.max_enc_patches = 16;
    REQUIRE_EQ(qwen3vl::declare(&b, &meta, &ctx), (int)RAD_OK);
    RadBatch batch = prefill_batch(); batch.n_mm_rows = 1;
    RadCtx c; c.b = &b; c.batch = &batch;
    qwen3vl::step(&c, &batch); CHECK(!c.step_fail.empty()); CHECK(c.issues.empty());
}
TEST(row_int4_column_spans_use_scale_group_units_and_reject_partial_groups) {
    using namespace rad::arch;
    for (bool aligned : {true, false}) {
        RadBuilder b; b.encs.push_back({"col", rad_enc_affine(RAD_I4, RAD_F16, 1, 128)});
        auto meta = model_meta(); auto ctx = build_ctx(); Geom g{};
        REQUIRE_EQ(geom_from(g, &meta, &ctx, "bf16", RAD_BF16), (int)RAD_OK);
        Names nm; ActQ act{};
        act.x = decl_b(&b, "input", RAD_BF16, {g.max_tok, 256});
        const auto output = decl_b(&b, "output", RAD_BF16, {g.max_tok, 32});
        LinearQ linear;
        const int st = linear.declare(&b, nm, g, "col", 32, 256, RAD_SHARD_COL,
                                      grp_model(), {"source.weight"}, act, output,
                                      0, {}, aligned ? 256 : 257, aligned ? 512 : 513);
        if (!aligned) { CHECK_EQ(st, (int)RAD_E_SHAPE); continue; }
        REQUIRE_EQ(st, (int)RAD_OK);
        CHECK_EQ(b.weights[linear.w - 1].span_lo, (int64_t)256);
        CHECK_EQ(b.weights[linear.w - 1].span_hi, (int64_t)512);
        CHECK_EQ(b.weights[linear.ws - 1].span_lo, (int64_t)2);
        CHECK_EQ(b.weights[linear.ws - 1].span_hi, (int64_t)4);
    }
}

TEST(plain_norm_cannot_drop_a_folded_residual_or_collective) {
    using namespace rad::arch;
    RadBuilder b; Names nm;
    auto meta = model_meta(); auto ctx = build_ctx(); Geom g{};
    REQUIRE_EQ(geom_from(g, &meta, &ctx, "bf16", RAD_BF16), (int)RAD_OK);
    const auto input = decl_b(&b, "input", RAD_BF16, {g.max_tok, g.n_embd});
    const auto gain = decl_w(&b, "norm.weight", RAD_F32, {g.n_embd},
                             RAD_ACCESS_PER_TOKEN, RAD_SHARD_NONE, grp_model());
    ActQ act{}; act.x = decl_b(&b, "output", RAD_BF16, {g.max_tok, g.n_embd});
    NormQuant norm;
    CHECK_EQ(norm.declare(&b, g, gain, input, act, g.n_embd, input), (int)RAD_OK);
    CHECK(norm.add_norm_fused || norm.op_add != 0);
    {
        RadBuilder b_unfused;
        b_unfused.undeclared.insert("add_rmsnorm");
        const auto in_u = decl_b(&b_unfused, "input", RAD_BF16, {g.max_tok, g.n_embd});
        const auto g_u  = decl_w(&b_unfused, "norm.weight", RAD_F32, {g.n_embd},
                                 RAD_ACCESS_PER_TOKEN, RAD_SHARD_NONE, grp_model());
        ActQ act_u{}; act_u.x = decl_b(&b_unfused, "output", RAD_BF16, {g.max_tok, g.n_embd});
        NormQuant norm_u;
        CHECK_EQ(norm_u.declare(&b_unfused, g, g_u, in_u, act_u, g.n_embd, in_u), (int)RAD_OK);
        CHECK(!norm_u.add_norm_fused);
        CHECK(norm_u.op_add != 0);
    }
    CHECK_EQ(norm.declare(&b, g, gain, input, act, g.n_embd, 0, 0, kArExact), (int)RAD_E_INVAL);
    CHECK_EQ(norm.declare(&b, g, gain, input, act, g.n_embd), (int)RAD_OK);
}

TEST(qwen3vl_sizing_does_not_replace_the_serving_tower_or_decoder_handles) {
    RadBuilder serving; formats(serving, true);
    auto meta = model_meta(); auto ctx = build_ctx(); ctx.max_enc_patches = 64;
    REQUIRE_EQ(qwen3vl::declare(&serving, &meta, &ctx), (int)RAD_OK);
    auto& model = qwen3vl::g_model[rad_build_slot(&ctx)];
    const auto query = model.b_q;
    const auto image_output = model.vit.b_out;
    auto sizing = ctx; sizing.shape_probe = 1; sizing.max_tok = 16; sizing.max_enc_patches = 16;
    RadBuilder scratch; formats(scratch, true);
    REQUIRE_EQ(qwen3vl::declare(&scratch, &meta, &sizing), (int)RAD_OK);
    CHECK_EQ(model.g.max_tok, ctx.max_tok);
    CHECK_EQ(model.vit.P, ctx.max_enc_patches);
    CHECK_EQ(model.b_q, query);
    CHECK_EQ(model.vit.b_out, image_output);
    RadBatch pass{}; pass.enc = RAD_MM_IMAGE; pass.enc_n_patch = 32; pass.enc_n_seg = 1;
    RadCtx c; c.b = &serving; c.batch = &pass;
    qwen3vl::step(&c, &pass);
    CHECK(c.step_fail.empty());
    CHECK(!c.issues.empty());
}

TEST(qwen3vl_probe_reports_enc_merge_and_guards_overflow) {
    MetaKV mk(model_meta());
    RadArchProbe p{};
    CHECK_EQ(qwen3vl::probe(mk.meta(), &p), (int)RAD_OK);
    CHECK_EQ(p.enc_merge, (int64_t)4);

    mk.set("vision_config.spatial_merge_size", "3");
    RadArchProbe p3{};
    CHECK_EQ(qwen3vl::probe(mk.meta(), &p3), (int)RAD_OK);
    CHECK_EQ(p3.enc_merge, (int64_t)9);

    for (const char* bad : { "0", "-2", "3037000500", "9223372036854775807" }) {
        mk.set("vision_config.spatial_merge_size", bad);
        RadArchProbe po{};
        CHECK_EQ(qwen3vl::probe(mk.meta(), &po), (int)RAD_OK);
        CHECK_EQ(po.enc_merge, (int64_t)0);
    }

    mk.set("vision_config.spatial_merge_size", "2").drop("vision_config.depth");
    RadArchProbe no_vis{};
    CHECK_EQ(qwen3vl::probe(mk.meta(), &no_vis), (int)RAD_OK);
    CHECK_EQ(no_vis.enc_merge, (int64_t)0);
}

RAD_TEST_MAIN()
