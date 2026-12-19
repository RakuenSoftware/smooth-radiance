/* mistrallarge5_sdsa_test.cpp -- static declare/step tests for NemoChonk's sparse attention block
 * (arch/mistrallarge5/rad_block_sdsa.h): which ops it declares with which parameters, which checkpoint
 * tensors it reads, its two caches, and that a step issues a lint-clean stream. The numerics of its
 * ops are tests/ref_test.cpp's (sdsa_layer_*). */
#include "arch_fakes.h"
#include "plugin_loader.h"

#include "../arch/mistrallarge5/rad_block_sdsa.h"

#include <string>
#include <vector>

namespace {
using namespace rad::arch;

void sdsa_encs(RadBuilder& b, bool iq8r, int64_t group = 256) {
    const auto bf16 = rad_enc_plain(RAD_BF16);
    RadEncoding trunk = bf16;
    if (iq8r) {
        if (group == 256) {
            trunk = rad_enc_iq8r(256);
        } else {
            trunk = rad_enc_affine(RAD_I8, RAD_BF16, 1, group);
            rad_enc_copy_str(trunk.transform, "fwht128");
        }
    }
    b.encs = {
        { "attn_idx_wkw", bf16 },
        { "attn_qkv", trunk },
        { "attn_idx_wq_b", trunk },
        { "attn_output", trunk },
    };
}

Geom sdsa_geom(bool iq8r, int world = 1, int rank = 0, int64_t max_tok = 256,
               int64_t max_ctx = 8192) {
    Geom g{};
    g.n_layer = 72;
    g.n_embd = 3072;
    g.head_dim = 256;
    g.n_head = g.n_head_all = 16;
    g.n_head_kv = g.n_head_kv_all = 1;
    g.world = world;
    g.rank = rank;
    g.attn_world = world;
    g.attn_rank = rank;
    g.max_tok = max_tok;
    g.max_seqs = 8;
    g.max_ctx = max_ctx;
    g.eps = 1e-5f;
    g.kv_dtype = "bf16";
    g.wire_exact = 1;
    g.dtype = "bf16";
    if (iq8r) g.i8_group = RAD_I8_GROUP_WIDE;
    else g.w_bf16 = true;
    return g;
}

/* The block's input as the model's attention_norm would leave it: the bf16 plane, and the trunk's
 * codes for a quantised trunk. */
struct In {
    ActQ   a{};
    rad_op op_fill = 0, op_q = 0;
    void issue(RadCtx* c, int64_t T) const {
        RAD_ISSUE_N(c, op_fill, T, brows(a.x, T));
        if (op_q) RAD_ISSUE_N(c, op_q, T, brows(a.x, T), brows(a.cq(), T), brows(a.cs(), T));
    }
};

In make_in(RadBuilder& b, Names& nm, const Geom& g) {
    In in{};
    in.a.x = decl_b(&b, nm.f("in.x"), RAD_BF16, { g.max_tok, Sdsa::kEmbd });
    in.op_fill = rw(&b, RAD_OP(&b, "fill",
                               RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok), RAD_INT("n", Sdsa::kEmbd),
                                          RAD_STR("dtype", "bf16"), RAD_F64("value", 0.0)),
                               RAD_NOWEIGHTS),
                    {}, { in.a.x });
    if (!g.w_bf16) {
        CHECK_EQ(in.a.declare_trunk(&b, nm, g, "in", Sdsa::kEmbd), RAD_OK);
        in.op_q = decl_trunk_quant(&b, g.max_tok, Sdsa::kEmbd, in.a);
    }
    return in;
}

/* Each issued op's operand count within its loaded schema's (libref's vocabulary, when the
 * plugin is on $RADIANCE_HOME). */
void check_schemas(const RadBuilder& b, const RadCtx& c) {
    const LoadedSchemas& lib = loaded_schemas();
    if (lib.ops.empty()) return;
    for (const RecIssue& is : c.issues) {
        const RecOp* op = b.op_of(is.op);
        REQUIRE(op);
        auto it = lib.ops.find(op->op);
        if (it == lib.ops.end()) continue;
        CHECK((int)is.opd.size() >= it->second.n_req_operands);
        CHECK((int)is.opd.size() <= it->second.n_operands);
    }
}

struct Built {
    RadBuilder b;
    Names nm{""};
    In in{};
    Sdsa::Wire w{};
    Sdsa blk[2]{};
    Sdsa::Caches caches{};
};

/* Two `*` layers (sublayers 5 and 12) over one wire and one pair of caches. */
std::unique_ptr<Built> build(const Geom& g, bool iq8r, Sdsa::Config cfg = {}) {
    auto x = std::make_unique<Built>();
    sdsa_encs(x->b, iq8r, g.i8_group ? g.i8_group : 256);
    x->in = make_in(x->b, x->nm, g);
    x->w.in = x->in.a;
    x->w.out = decl_b(&x->b, "out", RAD_BF16, { g.max_tok, Sdsa::kEmbd });
    int rc = Sdsa::declare_wire(&x->b, x->nm, g, &x->w);
    if (rc == RAD_OK)
        rc = x->blk[0].declare(&x->b, x->nm, g, 5, x->w, "layers.5.attention", &x->caches, cfg);
    if (rc == RAD_OK)
        rc = x->blk[1].declare(&x->b, x->nm, g, 12, x->w, "layers.12.attention", &x->caches, cfg);
    CHECK_EQ(rc, RAD_OK);
    return rc == RAD_OK ? std::move(x) : nullptr;
}

void run_step(Built& x, const std::vector<int>& dq, const std::vector<int>& pq, int64_t T,
              std::vector<std::string>* ops_out = nullptr, int32_t prefill_ctx = 0) {
    auto k = kit(x.b, dq, pq, prefill_ctx);
    const int64_t need_pitch = std::max<int64_t>(16, (k->b.max_ctx_len + Sdsa::kKvBlock - 1) / Sdsa::kKvBlock);
    if (need_pitch > 16) {
        k->table.assign((size_t)(k->b.n_seq * need_pitch), 0);
        for (size_t i = 0; i < k->table.size(); ++i) k->table[i] = (int32_t)i;
        for (auto& gb : k->kv) {
            gb.block_table = k->table.data();
            gb.block_table_pitch = need_pitch;
            gb.max_blocks = need_pitch;
        }
    }
    RadCtx c;
    c.b = &x.b;
    c.batch = &k->b;
    x.in.issue(&c, T);
    x.blk[0].step(&c, &k->b);
    x.blk[1].step(&c, &k->b);
    CHECK(c.step_fail.empty());
    CHECK_LINT(x.b, &c);
    check_schemas(x.b, c);
    if (ops_out) *ops_out = issued_ops(x.b, c);
}

}  // namespace

/* The bf16 model at TP1: names, caches, the indexer's parameters, the attention's. */
TEST(sdsa_declares_indexer_and_sparse_mqa_at_tp1) {
    const Geom g = sdsa_geom(false);
    auto x = build(g, false);
    REQUIRE(x);
    Built& B = *x;

    /* Fused q|k|v from the three checkpoint tensors; the indexer's [wk; weights_proj] fused and
     * bf16; q_input_norm and k_norm with their biases. */
    const RecMap* mqkv = find_map(B.b, "blk.5.attn_qkv.weight");
    REQUIRE(mqkv);
    REQUIRE_EQ((int)mqkv->src.size(), 3);
    CHECK(mqkv->src[0] == "layers.5.attention.wq.weight");
    CHECK(mqkv->src[1] == "layers.5.attention.wk.weight");
    CHECK(mqkv->src[2] == "layers.5.attention.wv.weight");
    const RecMap* mkw = find_map(B.b, "blk.12.attn_idx_wkw.weight");
    REQUIRE(mkw);
    REQUIRE_EQ((int)mkw->src.size(), 2);
    CHECK(mkw->src[0] == "layers.12.attention.indexer.wk.weight");
    CHECK(mkw->src[1] == "layers.12.attention.indexer.weights_proj.weight");
    const RecWeight* wqkv = find_w(B.b, "blk.5.attn_qkv.weight");
    REQUIRE(wqkv);
    CHECK_EQ(wqkv->d.shape[0], 4096 + 512);
    CHECK_EQ(wqkv->d.shape[1], 3072);
    const RecWeight* wkw = find_w(B.b, "blk.5.attn_idx_wkw.weight");
    REQUIRE(wkw);
    CHECK_EQ(wkw->d.dtype, (uint32_t)RAD_BF16);
    CHECK_EQ(wkw->d.shape[0], 132);
    for (const char* n : { "blk.5.attn_idx_qnorm.weight", "blk.5.attn_idx_qnorm.bias",
                           "blk.5.attn_idx_knorm.weight", "blk.5.attn_idx_knorm.bias" })
        CHECK(find_w(B.b, n) != nullptr);
    const RecMap* mqn = find_map(B.b, "blk.5.attn_idx_qnorm.bias");
    REQUIRE(mqn);
    CHECK(mqn->src[0] == "layers.5.attention.indexer.q_input_norm.bias");

    /* One bf16 [K | V] group and one U8 index group, shared by both layers, paged at 16. */
    REQUIRE(B.caches.core && B.caches.index);
    CHECK_EQ((int)B.b.kv_groups.size(), 2);
    const RecKV& kc = B.b.kv_groups[B.caches.core - 1];
    CHECK_EQ(kc.d.dtype, (uint32_t)RAD_BF16);
    CHECK_EQ(kc.d.n_head_kv, 1);
    CHECK_EQ(kc.d.head_dim, 256);
    CHECK(!kc.replicated);
    CHECK_EQ(rad_kv_block_size(&B.b, B.caches.core), 16);
    const RecKV& ki = B.b.kv_groups[B.caches.index - 1];
    CHECK_EQ(ki.d.dtype, (uint32_t)RAD_U8);
    CHECK_EQ(ki.d.head_dim, 66);
    CHECK(ki.dense);
    CHECK_EQ(rad_kv_block_size(&B.b, B.caches.index), 16);

    /* No rope anywhere; the indexer's constants. */
    CHECK_EQ(count_op(B.b, "rope"), 0);
    CHECK_EQ(count_op(B.b, "dsa_query"), 0);
    CHECK_EQ(count_op(B.b, "dsa_quant"), 2);
    CHECK_EQ(count_op(B.b, "layernorm"), 2);
    const RecOp* score = find_op(B.b, "dsa_token_score");
    REQUIRE(score);
    CHECK_EQ(pint(score, "heads"), 4);
    CHECK_EQ(pint(score, "n"), 128);
    CHECK_EQ(pint(score, "window"), 0);
    const RecOp* sel = find_op(B.b, "dsa_token_select");
    REQUIRE(sel);
    CHECK_EQ(pint(sel, "topk"), 2048);
    CHECK_EQ(pint(sel, "window"), 0);
    const RecOp* ln = find_op(B.b, "layernorm");
    REQUIRE(ln);
    CHECK_NEAR(pflt(ln, "eps"), 1e-6, 1e-12);
    const RecOp* attn = find_op(B.b, "mqa_attn_sparse");
    REQUIRE(attn);
    CHECK_EQ(pint(attn, "heads"), 16);
    CHECK_EQ(pint(attn, "head_dim"), 256);
    CHECK_NEAR(pflt(attn, "scale"), 0.0625, 0.0);
    CHECK(pstr(attn, "kv_dtype") == "bf16");
    CHECK_EQ(count_op(B.b, "kv_store"), 2);
    CHECK_EQ(count_op(B.b, "all_reduce"), 0);

    /* Short context (live_cols <= 2048): indexer keys are stored, scoring is bypassed. */
    std::vector<std::string> ops_short;
    run_step(B, { 1, 1 }, { 30 }, 32, &ops_short);
    int s_store = -1, s_istore = -1, s_scr = -1, s_sel = -1, s_att = -1;
    for (int i = 0; i < (int)ops_short.size(); ++i) {
        if (ops_short[i] == "kv_store" && s_store < 0) s_store = i;
        if (ops_short[i] == "dsa_index_store" && s_istore < 0) s_istore = i;
        if (ops_short[i] == "dsa_token_score" && s_scr < 0) s_scr = i;
        if (ops_short[i] == "dsa_token_select" && s_sel < 0) s_sel = i;
        if (ops_short[i] == "mqa_attn_sparse" && s_att < 0) s_att = i;
    }
    CHECK(s_store >= 0 && s_att > s_store);
    CHECK(s_istore >= 0 && s_scr < 0 && s_sel > s_istore && s_att > s_sel);

    /* Past topk (2048): indexer key is stored before its score, K/V before the attention. */
    std::vector<std::string> ops;
    run_step(B, { 1, 1 }, { 30 }, 32, &ops, 2500);
    int store = -1, istore = -1, scr = -1, att = -1;
    for (int i = 0; i < (int)ops.size(); ++i) {
        if (ops[i] == "kv_store" && store < 0) store = i;
        if (ops[i] == "dsa_index_store" && istore < 0) istore = i;
        if (ops[i] == "dsa_token_score" && scr < 0) scr = i;
        if (ops[i] == "mqa_attn_sparse" && att < 0) att = i;
    }
    CHECK(store >= 0 && att > store);
    CHECK(istore >= 0 && scr > istore && att > scr);
}

/* The FP8 528-byte row, an IQ8R trunk at TP2: the heads split, the K/V head, indexer and caches
 * replicated, wo reduced. */
TEST(sdsa_fp8_row_iq8r_tp2) {
    for (int rank : { 0, 1 }) {
        const Geom g = sdsa_geom(true, 2, rank);
        Sdsa::Config cfg{};
        cfg.fp8_kv = true;
        auto x = build(g, true, cfg);
        REQUIRE(x);
        Built& B = *x;
        const RecKV& kc = B.b.kv_groups[B.caches.core - 1];
        CHECK_EQ(kc.d.dtype, (uint32_t)RAD_U8);
        CHECK_EQ(kc.d.head_dim, 264);
        CHECK(kc.replicated);
        CHECK(B.b.kv_groups[B.caches.index - 1].replicated);
        CHECK_EQ(count_op(B.b, "kv_store_fp8ds"), 2);
        CHECK_EQ(count_op(B.b, "kv_store"), 0);
        const RecOp* attn = find_op(B.b, "mqa_attn_sparse");
        REQUIRE(attn);
        CHECK_EQ(pint(attn, "heads"), 8);
        CHECK(pstr(attn, "kv_dtype") == "fp8_ds");
        CHECK_EQ(count_op(B.b, "all_reduce"), 2);
        /* IQ8R (group 256) fuses both post-attention had_quant_act_i8g ops into mqa_attn_sparse. */
        CHECK_EQ(count_op(B.b, "had_quant_act_i8g"), 3);
        const RecWeight* wqkv = find_w(B.b, "blk.5.attn_qkv.weight");
        REQUIRE(wqkv);
        CHECK_EQ(wqkv->d.shape[0], 2048 + 512);
        run_step(B, { 1 }, { 63 }, 64);
    }
}

/* At group 128 rotated int8, mqa_attn_sparse fuses the post-attention FWHT-128 quantisation
 * directly (no standalone had_quant_act_i8g on sdsa.attn). */
TEST(sdsa_fp8_row_i8g128_fuses_attn_quant) {
    Geom g = sdsa_geom(true, 2, 0);
    g.i8_group = RAD_SCALE_GROUP;
    Sdsa::Config cfg{};
    cfg.fp8_kv = true;
    auto x = build(g, true, cfg);
    REQUIRE(x);
    Built& B = *x;
    /* Only the input quantiser + the two qin_quant ops remain; both attn_quant ops are fused. */
    CHECK_EQ(count_op(B.b, "had_quant_act_i8g"), 3);
    std::vector<std::string> ops;
    run_step(B, { 1 }, { 63 }, 64, &ops);
    int n_had = 0;
    for (const auto& o : ops) n_had += o == "had_quant_act_i8g";
    /* Short context bypasses q_input_norm too, so only the caller's input quantiser runs. */
    CHECK_EQ(n_had, 1);
    std::vector<std::string> ops_long;
    run_step(B, { 1 }, { 63 }, 64, &ops_long, 2500);
    int n_had_long = 0;
    for (const auto& o : ops_long) n_had_long += o == "had_quant_act_i8g";
    /* Past topk: caller input quantiser + two qin_quant ops; both attn_quant ops remain fused. */
    CHECK_EQ(n_had_long, 3);
}

/* The score buffer is flat 1D (256 MiB = 128 * 524288 floats at 524288 max_ctx) and packs rows
 * against live_cols: short contexts fit in one slice, while full-context steps slice at 128 rows. */
TEST(sdsa_slices_scoring_past_the_plane) {
    const Geom g = sdsa_geom(false, 1, 0, 512, 524288);
    auto x = build(g, false);
    REQUIRE(x);
    Built& B = *x;
    const RecBuf* sbuf = find_b(B.b, "sdsa.scores");
    REQUIRE(sbuf);
    CHECK_EQ(sbuf->d.rank, 1);
    CHECK_EQ(sbuf->d.shape[0], (int64_t)128 * 524288);
    std::vector<std::string> ops;
    run_step(B, {}, { 256, 256 }, 512, &ops, 2500);
    int n_score = 0;
    for (const auto& o : ops) n_score += o == "dsa_token_score";
    CHECK_EQ(n_score, 2 * 1);
}

/* A world that does not divide the 16 heads, or attention-zero ranks, is refused by name. */
TEST(sdsa_refuses_uneven_heads) {
    Geom g = sdsa_geom(false, 3, 0);
    RadBuilder b;
    sdsa_encs(b, false);
    Names nm("");
    Sdsa::Wire w{};
    In in = make_in(b, nm, sdsa_geom(false));
    w.in = in.a;
    w.out = decl_b(&b, "out", RAD_BF16, { g.max_tok, Sdsa::kEmbd });
    CHECK_EQ(stderr_of_rc([&] { return Sdsa::declare_wire(&b, nm, g, &w); }), RAD_E_INVAL);
    Sdsa s{};
    Sdsa::Caches c{};
    CHECK_EQ(stderr_of_rc([&] { return s.declare(&b, nm, g, 5, w, "layers.5.attention", &c, {}); }),
             RAD_E_UNSUPPORTED);
}

RAD_TEST_MAIN()
