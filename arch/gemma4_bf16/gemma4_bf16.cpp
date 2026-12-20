/* gemma4_bf16.cpp -- Gemma 4 dense, bf16, with its vision tower (rad_block_gemma4_vision.h) and,
 * for E2B/E4B, its audio encoder (rad_block_gemma4_audio.h); for the 12B ("unified"), its image and
 * audio embedders in their place (rad_block_gemma4_unified.h).
 *
 * Two attention classes over one residual stream, alternating by layer. A "sliding" layer is
 * sliding-window attention over head_dim 256 with a v projection and standard RoPE; a "global"
 * layer is windowless attention over head_dim 512 with no v projection (k == v) and proportional
 * RoPE (the "head" ladder) over the partial rotary width. Norms are plain RMSNorm, x_hat * w (see
 * declare), with a second norm on each projection's output before its residual, a weightless RMS
 * norm on the value, and a GELU (not SwiGLU) feed-forward. The final logits are soft-capped to
 * cap * tanh(x / cap).
 *
 * Three draft models, whichever the container carries under `draft.`: Google's assistant head (a
 * serial head over the trunk's own cache, the Gemma4Head below), z-lab's DFlash drafter (a
 * five-layer block drafter with its own cache, reading the trunk's residual stream at six layers,
 * arch/common/rad_block_dflash1.h; 15 tokens a pass on the 31B), or a DFlash2 drafter such as
 * RedHatAI's gemma-4-31B-it-speculator.dflash2 (arch/common/rad_block_dflash2.h; 7 a pass).
 */
#include <arch/rad_arch.h>
#include <arch/rad_block_gemma4_audio.h>
#include "rad_block_gemma4_unified.h"
#include <arch/rad_block_gemma4_vision.h>
#include <arch/rad_block_hc.h>
#include <arch/rad_gemma4_chat.h>
#include <arch/rad_gemma4_common.h>
#include <arch/rad_block_dflash1.h>
#include <arch/rad_block_dflash2.h>

#include <algorithm>
#include <climits>
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <cstring>
#include <string>
#include <vector>

namespace gemma4_bf16 {

using namespace rad::arch;

/* Residual junctions as one op each. A w4a8 block opens with rmsnorm -> quant_act_i8 and closes
 * with rmsnorm (post) -> add -> [scale], so between two blocks the stream runs five single-row
 * dispatches: the previous post-norm, the add, the layer scalar, this block's norm and its
 * quantiser. libr4d's `rmsnorm_quant_i8` is that chain in one byte-identical dispatch, and q, k and
 * v read one quantised pair instead of three. `qkv_norm_rope` does the same for the attention
 * prologue's five ops, `gelu_mul_quant_i8` for down's input, and at two ranks
 * `ar_rmsnorm_quant_i8` also folds in the all-reduce before each junction. A kernel set without an
 * op keeps that op's chain.
 *
 * The linears on quant_act_i8g's grid (i8a8, a4 and its five-bit form) take the `_i8g` twins of the
 * three: the same junctions with a scale per (row, 128) instead of per row. An a4 linear reads no
 * int8 pair up to its decode band (G4Linear::kA4Split rows) but an f16 copy of the bf16 norm output
 * (`cast`, then w4a16_asym or w5a16), so there its junction also writes that norm output where the
 * unfused norm would, into the linear's input row, and the cast and the skinny GEMM run as before. */


/* A linear's weight is its checkpoint's `X.weight`. Google's CT-INT4 (QAT) release ships
 * `X.weight_packed` and `X.weight_scale`, which the checkpoint reader imports as `X.weight`
 * (core/format/checkpoint.h), so one name map serves both releases. */

/* ClassGeom, g4_parse_types, g4_schedule live in arch/common/rad_gemma4_common.h. */

/* ---- one linear, plain bf16 or w4a8. The recipe quantises GEMM weights to int4 codes with an
 * f16 scale per [1 x 128]; a weight no rule matches stays bf16. The weight's encoding picks the
 * op: `gemm_nt` for plain bf16, `gemm_nt_q` at w4a8 for codes + scale. w4a8 reads an int8
 * activation and an f32 per-row scale, written by a quant_act_i8 declared here over the bf16
 * activation, in the GEMM's fragment byte order. Not quant_act_i8g (row-major, per-(row, group)
 * scale; i8a8's producer), and not w4a16, whose row expects an f16 activation and does not check
 * the operand dtype, so bf16 bits would be misread as f16. The name map is made before the weight
 * is queried (Builder::finish() needs the map entry before the declaration). */
#include <arch/rad_gemma_linear.h>

/* ---- one attention block, parameterised by class. */
struct Gemma4Attn {
    /* `qkv` is the fused projection's row, [max_tok, q | k | v], declared by the first layer of its
     * class that has one (the model's slot passed to declare). */
    struct Wire { rad_buf x = 0, h = 0, q = 0, k = 0, v = 0, attn = 0, qkv = 0; };

    Wire      w{};
    Geom      g{};
    ClassGeom cls{};
    int         layer = 0;
    rad_kvgroup kv    = 0;
    /* KV sharing (num_kv_shared_layers, Gemma 4 E2B/E4B): a shared layer has no k or v of its own
     * and attends over the cache of `kv_layer`, the last earlier layer of its class that keeps
     * one. A layer with its own cache has kv_layer == layer. */
    bool        shared   = false;
    int         kv_layer = 0;

    rad_weight w_norm = 0, w_qn = 0, w_kn = 0, w_post = 0;   /* the norms (always bf16) */
    G4Linear   ln_q{}, ln_k{}, ln_v{}, ln_o{};              /* the GEMM weights (bf16 or w4a8) */
    /* q, k and v as one linear, where the container holds them so (blk.N.attn_qkv): one GEMM a
     * layer instead of three. q, k and v are then column slices of `w.qkv`. */
    G4Linear   ln_qkv{};
    bool       fused = false;
    rad_op op_norm = 0, op_vn = 0, op_qn = 0, op_kn = 0,
           op_rq = 0, op_rk = 0, op_attn = 0, op_kv = 0, op_post = 0, op_ar = 0, op_add = 0;
    /* the five prologue ops (v norm, q norm, k norm, two rotaries) as one, where it resolves */
    rad_op op_qnr = 0;
    /* ...and that with kv_store folded in (qkv_norm_rope_kv_store), issued in place of op_qnr and
     * op_kv where it resolves; op_kv is then not declared */
    rad_op op_qnr_kv = 0;
    /* Fused only: attention reading q where it lies in the row (attn_paged_qrow), where it resolves
     * to the kernel attn_paged would take anyway -- at every height (op_attn_row), or at decode
     * heights up to dec_hi query rows a sequence (op_attn_dec); else the copy of q into its own rows
     * (`cast`) that a step of more than one row issues ahead of attn_paged. Without qkv_norm_rope
     * the copies of k and v too, ahead of the unfused prologue, which reads them dense. */
    rad_op op_attn_row = 0, op_attn_dec = 0, op_lift_q = 0, op_lift_k = 0, op_lift_v = 0;
    rad_op op_attn_q8 = 0;   /* attn_paged + step-order per-row i8 quant for ln_o, or 0 */
    rad_op op_qnr_only = 0;  /* shared-KV Q-only norm + rope, or 0 */
    int64_t dec_hi = 0;
    /* Tree verification (rad_drafter_tree): attention that honours RadBatch::spec_parent over a
     * step's decode rows, reading q in the row (attn_paged_qrow_tree) or dense (attn_paged_tree,
     * after op_tree_lift copies it out). Declared only when `tree` is set before declare; 0 where
     * no library serves it, which the model reads as "no trees". */
    bool   tree = false;
    rad_op op_attn_tree = 0, op_tree_lift = 0;
    /* Pictures read both ways (Model::bidi, set before declare; sliding layers only): attention
     * again over a run's keys without the causal bound (RadBatch::n_bidi), reading q in the row
     * (op_bidi_row) where the step's attention does, else in its own rows (op_bidi); 0 where no
     * kernel serves it. */
    bool   want_bidi = false;
    rad_op op_bidi = 0, op_bidi_row = 0;
    /* The same where the window bounds the keys behind a row only: a run longer than the window
     * (op_ahead_row where q is read in the row); 0 where no kernel serves it. */
    rad_op op_ahead = 0, op_ahead_row = 0;
    bool   bidi_ok() const { return op_bidi || op_bidi_row; }
    /* the feed-forward's gate_up read into the cache beside this block's all-reduce, or 0 (see
     * "Prefetch beside the reductions") */
    rad_op     op_pf = 0;
    rad_weight pf_w  = 0;
    /* the feed-forward's down_proj read into the cache beside the attention itself, or 0 */
    rad_op     op_pfd = 0;
    rad_weight pfd_w  = 0;

    /* The linear whose int8 pair a junction writes, and whether every projection reads it. */
    const G4Linear& ln_in() const { return fused ? ln_qkv : ln_q; }
    bool reads_pair() const {
        if (shared) return ln_q.pair();
        return fused ? ln_qkv.pair()
                     : ln_q.pair() && ln_k.shared_in && (!cls.has_v || ln_v.shared_in);
    }

    /* `kv_src` < 0: the layer keeps its own cache; else the layer whose cache it reads. */
    int  declare(RadBuilder* b, Names& nm, const Geom& geom, int l, const ClassGeom& cgeo,
                 rad_kvgroup group, const Wire& wire, const char* pre, rad_buf* qkv_slot,
                 int kv_src = -1);
    int  declare_shared(RadBuilder* b, Names& nm, const char* pre);
    /* `entry_done`: a junction op already wrote this block's quantised input (ln_q's pair).
     * `tail_fused`: the caller issues the post-norm and the add as a junction op. */
    void step(RadCtx* c, const RadBatch* batch, bool entry_done = false, bool tail_fused = false,
              bool ar_fused = false) const;
    /* step()'s parts, for the prefill overlap: the projections over rows [r0, r0 + n) from the
     * pair a junction wrote, everything between the projections and o_proj over the whole step
     * (it reads every row's keys), and o_proj over rows [r0, r0 + n). */
    void project(RadCtx* c, int64_t r0, int64_t n) const;
    bool attend(RadCtx* c, const RadBatch* batch) const;
    void out_proj(RadCtx* c, int64_t r0, int64_t n, bool q8_done = false) const;
    /* The prologue and the attention over rows [r0, r0 + n) of a one-sequence step alone (the
     * prefill overlap's slices), `used` the context the slice ends at (kv_len_trim for a slice
     * that ends before the step does). Only with the one-launch prologue and a prefill-height
     * attention that reads q dense or in the row (slicable). */
    bool slicable() const { return op_qnr_kv && (op_attn_row || op_attn); }
    bool attend_rows(RadCtx* c, const RadBatch* batch, int64_t r0, int64_t n,
                     RadOperand used) const;
    /* The rows of each run read both ways, attended again (see op_bidi); `q_dense`: the step's
     * attention left q in its own rows. */
    void attend_bidi(RadCtx* c, const RadBatch* batch, bool q_dense) const;
};

int Gemma4Attn::declare(RadBuilder* b, Names& nm, const Geom& geom, int l, const ClassGeom& cgeo,
                        rad_kvgroup group, const Wire& wire, const char* pre, rad_buf* qkv_slot,
                        int kv_src) {
    g = geom; cls = cgeo; layer = l; kv = group; w = wire;
    shared = kv_src >= 0;
    kv_layer = shared ? kv_src : l;
    if (shared) return declare_shared(b, nm, pre);
    const int64_t qd = cls.q_dim(), kvd = cls.kv_dim();
    const int64_t qkvd = qd + kvd + (cls.has_v ? kvd : 0);

    /* The norms: always bf16 (no rule matches them), name map first. */
    RAD_ARCH_TRY(map_copy(b, nm.f("blk.%d.attn_norm.weight", l),      nm.ckpt("%s.%lld.input_layernorm.weight",   pre, (long long)l)));
    RAD_ARCH_TRY(map_copy(b, nm.f("blk.%d.attn_q_norm.weight", l),    nm.ckpt("%s.%lld.self_attn.q_norm.weight",   pre, (long long)l)));
    RAD_ARCH_TRY(map_copy(b, nm.f("blk.%d.attn_k_norm.weight", l),    nm.ckpt("%s.%lld.self_attn.k_norm.weight",   pre, (long long)l)));
    RAD_ARCH_TRY(map_copy(b, nm.f("blk.%d.attn_post_norm.weight", l), nm.ckpt("%s.%lld.post_attention_layernorm.weight", pre, (long long)l)));
    /* Declared bf16, not f32: the checkpoint holds them bf16, and a widened weight cannot be
     * served from the mapped tier. Reading the gain as bf16 gives the same values. */
    w_norm = decl_w(b, nm.f("blk.%d.attn_norm.weight", l), RAD_BF16, {g.n_embd},
                    RAD_ACCESS_PER_TOKEN, RAD_SHARD_NONE, grp_layer(l));
    w_qn = decl_w(b, nm.f("blk.%d.attn_q_norm.weight", l), RAD_BF16, {cls.head_dim},
                 RAD_ACCESS_PER_TOKEN, RAD_SHARD_NONE, grp_layer(l));
    w_kn = decl_w(b, nm.f("blk.%d.attn_k_norm.weight", l), RAD_BF16, {cls.head_dim},
                 RAD_ACCESS_PER_TOKEN, RAD_SHARD_NONE, grp_layer(l));
    w_post = decl_w(b, nm.f("blk.%d.attn_post_norm.weight", l), RAD_BF16, {g.n_embd},
                     RAD_ACCESS_PER_TOKEN, RAD_SHARD_NONE, grp_layer(l));

    /* The GEMM weights: bf16 or w4a8, probed by G4Linear.
     *
     * q, k and v are one linear, `blk.N.attn_qkv` (q | k | v, or q | k on a k_eq_v class), where
     * the weight is on the w4a8 / w8a8 grid: a recipe that names it (rad-convert answers the
     * probe from the recipe) or a container converted with one. Each rank takes its slice of each
     * part, so the row holds this rank's q, k and v heads. The rows are q's, k's and v's rows, and
     * the grid's groups never cross a row, so the codes are the three linears' codes (libr4d's
     * skinny GEMM picks its K split from N, so on a card k and v may round differently in the last
     * bit). One GEMM a layer reads the three weights in one pass where three paid the skinny GEMM's
     * fixed cost each: on the R9700 at decode (--profile-ops, tp 4) q, k and v take 17 + 13.5 +
     * 13.5 us and a 4096-row GEMM of the same K 25 us. A container that holds the three apart, or
     * bf16 weights, keeps three linears reading q's int8 pair. */
    const char* q_src = nm.ckpt("%s.%lld.self_attn.q_proj.weight", pre, (long long)l);
    const char* k_src = nm.ckpt("%s.%lld.self_attn.k_proj.weight", pre, (long long)l);
    const char* v_src = nm.ckpt("%s.%lld.self_attn.v_proj.weight", pre, (long long)l);
    const char* qkv_wn = nm.f("blk.%d.attn_qkv.weight", l);
    if (cls.has_v) RAD_ARCH_TRY(map_concat(b, qkv_wn, { q_src, k_src, v_src }));
    else           RAD_ARCH_TRY(map_concat(b, qkv_wn, { q_src, k_src }));
    {
        /* one q|k|v GEMM wherever the weight is on a quantised grid: w4a8 / w8a8, i8a8, a4 or
         * its five-bit form */
        RadEncoding e{};
        fused = weight_enc(b, qkv_wn, &e) && (linear_is_grid_w4(e) || linear_is_w8(e) ||
                                              (rad_enc_is(&e, "affine") && e.n_planes == 3 &&
                                               (e.plane[0].dtype == RAD_U4 ||
                                                e.plane[0].dtype == RAD_U5)));
    }
    if (fused) {
        if (!qkv_slot) return RAD_E_INVAL;
        if (!*qkv_slot)
            /* named by class, not by the value path: a global class with its own v (E2B/E4B,
             * attention_k_eq_v false) has one too, and the two rows differ in width */
            *qkv_slot = decl_b(b, nm.f(cls.head_ladder ? "attn_qkvg" : "attn_qkvs"), g.act_dtype,
                               {g.max_tok, qkvd});
        w.qkv = *qkv_slot;
        if (cls.has_v)
            RAD_ARCH_TRY(ln_qkv.declare(b, nm, g, nm.f("blk.%d.attn_qkv", l), {}, qkvd, g.n_embd,
                                        RAD_SHARD_ROW, grp_layer(l), w.h, w.qkv, {qd, kvd, kvd}));
        else
            RAD_ARCH_TRY(ln_qkv.declare(b, nm, g, nm.f("blk.%d.attn_qkv", l), {}, qkvd, g.n_embd,
                                        RAD_SHARD_ROW, grp_layer(l), w.h, w.qkv, {qd, kvd}));
    } else {
        RAD_ARCH_TRY(ln_q.declare(b, nm, g, nm.f("blk.%d.attn_q", l), { q_src },
                                  qd, g.n_embd, RAD_SHARD_ROW, grp_layer(l), w.h, w.q));
        const G4Linear* qin = &ln_q;   /* k and v read q's int8 pair */
        RAD_ARCH_TRY(ln_k.declare(b, nm, g, nm.f("blk.%d.attn_k", l), { k_src },
                                  kvd, g.n_embd, RAD_SHARD_ROW, grp_layer(l), w.h, w.k, {}, qin));
        if (cls.has_v)
            RAD_ARCH_TRY(ln_v.declare(b, nm, g, nm.f("blk.%d.attn_v", l), { v_src },
                                      kvd, g.n_embd, RAD_SHARD_ROW, grp_layer(l), w.h, w.v, {}, qin));
    }
    RAD_ARCH_TRY(ln_o.declare(b, nm, g, nm.f("blk.%d.attn_o", l),
                              { nm.ckpt("%s.%lld.self_attn.o_proj.weight", pre, (long long)l) },
                              g.n_embd, qd, RAD_SHARD_COL, grp_layer(l), w.attn, w.h));

    /* A replicated KV head: this rank's k and v rows are its head's, not an even share. q stays
     * an even share; a rank's q heads all read that head. */
    if (cls.kv_rep) {
        const int64_t kv_all = cls.n_head_kv_all * cls.head_dim, q0 = (int64_t)g.rank * qd;
        if (fused) {
            const int64_t lo[3]  = { q0, cls.kv_off, cls.kv_off };
            const int64_t hi[3]  = { q0 + qd, cls.kv_off + kvd, cls.kv_off + kvd };
            const int64_t tot[3] = { qd * g.world, kv_all, kv_all };
            RAD_ARCH_TRY(ln_qkv.span_parts(b, lo, hi, tot, cls.has_v ? 3 : 2));
        } else {
            const int64_t lo = cls.kv_off, hi = cls.kv_off + kvd;
            RAD_ARCH_TRY(ln_k.span_parts(b, &lo, &hi, &kv_all, 1));
            if (cls.has_v) RAD_ARCH_TRY(ln_v.span_parts(b, &lo, &hi, &kv_all, 1));
        }
    }

    /* input norm: x_hat * w over the residual stream. */
    op_norm = rw(b, RAD_OP(b, "rmsnorm",
                  RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok), RAD_INT("n", g.n_embd),
                             RAD_F64("eps", g.eps), RAD_F64("wadd", g.wadd), RAD_STR("dtype", g.dtype)),
                  RAD_WEIGHTS(w_norm)),
                 {w.x}, {w.h});

    /* Gemma normalises the value with a weightless RMS norm (the checkpoint has no v_norm gain).
     * A sliding class normalises v in place; a k_eq_v class derives v from the raw k into its own
     * buffer, which must happen before k_norm rewrites k. */
    op_vn = rw(b, RAD_OP(b, "rmsnorm_p",
               RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok * cls.n_head_kv), RAD_INT("n", cls.head_dim),
                          RAD_F64("eps", g.eps), RAD_STR("dtype", g.dtype)),
               RAD_NOWEIGHTS),
              {cls.has_v ? w.v : w.k}, {w.v});

    op_qn = rw(b, RAD_OP(b, "rmsnorm",
               RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok * cls.n_head), RAD_INT("n", cls.head_dim),
                          RAD_F64("eps", g.eps), RAD_F64("wadd", g.wadd_qk), RAD_STR("dtype", g.dtype)),
               RAD_WEIGHTS(w_qn)),
             {w.q}, {w.q});
    op_kn = rw(b, RAD_OP(b, "rmsnorm",
               RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok * cls.n_head_kv), RAD_INT("n", cls.head_dim),
                          RAD_F64("eps", g.eps), RAD_F64("wadd", g.wadd_qk), RAD_STR("dtype", g.dtype)),
               RAD_WEIGHTS(w_kn)),
             {w.k}, {w.k});

    /* sliding: standard RoPE over the full width, theta_s. global: proportional over the partial
     * width (the "head" ladder), theta_g. q names its query heads; k its kv heads. */
    op_rq = rw(b, RAD_OP(b, "rope",
                 RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok), RAD_INT("head_dim", cls.head_dim),
                            RAD_INT("n_head", cls.n_head), RAD_INT("n_head_kv", 0),
                            RAD_F64("theta", cls.theta), RAD_F64("scale", cls.scale),
                            RAD_STR("mode", "neox"), RAD_INT("rotary_dim", cls.n_rot),
                            RAD_STR("ladder", cls.head_ladder ? "head" : "rotary")),
                 RAD_NOWEIGHTS),
                {w.q}, {w.q});
    /* The rope kernel rotates n_head + n_head_kv heads of a fused QKV row and requires
     * n_head > 0. K is a separate buffer, so it is rotated as a Q-only form over the K heads:
     * n_head = n_head_kv and n_head_kv = 0, a row of n_head_kv*head_dim, exactly K's width. Q and K
     * share theta and positions, so this matches the reference's separate K rope. */
    op_rk = rw(b, RAD_OP(b, "rope",
                  RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok), RAD_INT("head_dim", cls.head_dim),
                             RAD_INT("n_head", cls.n_head_kv), RAD_INT("n_head_kv", 0),
                             RAD_F64("theta", cls.theta), RAD_F64("scale", cls.scale),
                             RAD_STR("mode", "neox"), RAD_INT("rotary_dim", cls.n_rot),
                             RAD_STR("ladder", cls.head_ladder ? "head" : "rotary")),
                  RAD_NOWEIGHTS),
                 {w.k}, {w.k});

    /* Gemma 4 scores Q.K without the 1/sqrt(head_dim) factor (HF Gemma4TextAttention and vLLM
     * use scaling = 1.0; the q/k norm gains absorb it). attn_paged defaults to 1/sqrt(head_dim),
     * so 1.0 is passed explicitly. */
    auto attn = [&](const char* op, std::initializer_list<rad_buf> rd, int64_t q_hi = 0,
                    int causal = 1) {
        return rw(b, RAD_OP(b, op,
                     RAD_PARAMS(RAD_RANGE("q_len", 1, q_hi > 0 ? q_hi : g.max_tok),
                                RAD_INT("head_dim", cls.head_dim),
                                RAD_INT("gqa", cls.gqa()), RAD_INT("causal", causal),
                                RAD_INT("window", cls.window), RAD_INT("n_head", cls.n_head),
                                RAD_INT("block_size", RAD_KV_BLOCK),
                                RAD_INT("max_seqs", g.max_seqs), RAD_INT("max_ctx", g.max_ctx),
                                RAD_F64("scale", 1.0),
                                RAD_STR("q_dtype", g.dtype), RAD_STR("kv_dtype", g.kv_dtype)),
                     RAD_NOWEIGHTS),
                  rd, {w.attn});
    };

    /* The prologue as one op: libr4d's `qkv_norm_rope` is rmsnorm_p + rmsnorm + rmsnorm + rope +
     * rope over the three projections, byte-identical, one workgroup per (token, head). Declared
     * beside the unfused five and used only where it resolves; a multi-component or YaRN rotary
     * keeps the five, as does an engine whose libraries do not declare it (CPU-only), where asking
     * for it would stop the declare. It reads q, k and v at their own row pitches, so on a fused
     * layer it works in place on the row's column slices. */
    /* What the prologue reads and writes, either form. A k_eq_v class derives v from the raw k:
     * v is written, never read. */
    auto qnr_rw = [&](rad_op op) {
        if (fused)
            return cls.has_v ? rw(b, op, {w.qkv}, {w.qkv}) : rw(b, op, {w.qkv}, {w.qkv, w.v});
        return cls.has_v ? rw(b, op, {w.q, w.k, w.v}, {w.q, w.k, w.v})
                         : rw(b, op, {w.q, w.k}, {w.q, w.k, w.v});
    };
    auto decl_qnr = [&]() {
        if (g.rope_mc || g.yarn.factor != 0.0f || !rad_op_declared(b, "qkv_norm_rope")) return;
        op_qnr = RAD_OP(b, "qkv_norm_rope",
                      RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok), RAD_INT("head_dim", cls.head_dim),
                                 RAD_INT("n_head", cls.n_head), RAD_INT("n_head_kv", cls.n_head_kv),
                                 RAD_F64("theta", cls.theta), RAD_F64("eps", g.eps),
                                 RAD_F64("scale", cls.scale), RAD_STR("mode", "neox"),
                                 RAD_INT("rotary_dim", cls.n_rot),
                                 RAD_STR("ladder", cls.head_ladder ? "head" : "rotary"),
                                 RAD_F64("wadd", g.wadd_qk), RAD_INT("v_from_k", cls.has_v ? 0 : 1),
                                 RAD_STR("dtype", g.dtype)),
                      RAD_WEIGHTS(w_qn, w_kn));
        op_qnr = qnr_rw(op_qnr);
    };

    /* A column slice of the fused row copied into its own rows (`cast`, bf16 to bf16, which every
     * library takes with pitched operands). */
    auto lift = [&](int64_t n, rad_buf dst) {
        return cast_op(b, g.max_tok, n, g.dtype, g.dtype, w.qkv, dst);
    };

    if (!fused) {
        op_attn = attn("attn_paged", {w.q});
        decl_qnr();
    } else {
        /* The prologue first: what attention reads depends on it. Without it the unfused five read
         * q, k and v dense, so all three are copied out of the row ahead of them. */
        decl_qnr();
        if (!op_qnr) {
            op_lift_k = lift(kvd, w.k);
            if (cls.has_v) op_lift_v = lift(kvd, w.v);
        }
        /* With it attention reads q in the row where that costs nothing. libr4d's dedicated paged
         * kernels stop at head_dim 256; at 512 (the global class) attn_paged takes the windowed
         * kernel, which is the kernel attn_paged_qrow takes, so the row is read in place at every
         * height. At 256 the dedicated h256 kernels serve attn_paged in 0.26-0.71 of the windowed
         * kernel's time (libr4d/r4d_plugin.h, R4D_PRIO_ATTN_WINDOW). Their split-KV decode reads q
         * at a pitch under attn_paged_qrow too, over its band (q_len * gqa <= 64: 32 query rows a
         * sequence at the sliding class's gqa 2), so the sliding class reads the row there -- a
         * verify step included -- and keeps attn_paged above it, a prefill copying q out first. */
        const bool qrow = op_qnr && rad_op_declared(b, "attn_paged_qrow");
        if (qrow && cls.head_dim > 256) {
            op_attn_row = attn("attn_paged_qrow", {w.qkv});
        } else if (qrow) {
            dec_hi = std::min<int64_t>(g.max_tok, 64 / cls.gqa());
            op_attn_dec = attn("attn_paged_qrow", {w.qkv}, dec_hi);
            if (!op_attn_dec) dec_hi = 0;
        }
        if (!op_attn_row) {
            op_lift_q = lift(qd, w.q);
            op_attn = attn("attn_paged", {w.q, w.qkv});
        }
    }
    const bool q8_kv_ok = std::strcmp(g.kv_dtype, "bf16") == 0 || std::strcmp(g.kv_dtype, "i8") == 0;
    const bool q8_hd_ok = cls.head_dim >= 64 && cls.head_dim <= 512 && (cls.head_dim % 64) == 0;
    if (ln_o.quant && !ln_o.shared_in && !fused &&
        std::strcmp(g.dtype, "bf16") == 0 && q8_kv_ok && q8_hd_ok && RAD_KV_BLOCK == 16 &&
        rad_op_declared(b, "attn_paged_quant_i8")) {
        const rad_buf qsrc = w.q;
        op_attn_q8 = RAD_OP(b, "attn_paged_quant_i8",
                      RAD_PARAMS(RAD_RANGE("q_len", 1, g.max_tok),
                                 RAD_INT("head_dim", cls.head_dim),
                                 RAD_INT("gqa", cls.gqa()), RAD_INT("causal", 1),
                                 RAD_INT("window", cls.window), RAD_INT("n_head", cls.n_head),
                                 RAD_INT("block_size", RAD_KV_BLOCK),
                                 RAD_INT("max_seqs", g.max_seqs), RAD_INT("max_ctx", g.max_ctx),
                                 RAD_F64("scale", 1.0),
                                 RAD_STR("q_dtype", g.dtype), RAD_STR("kv_dtype", g.kv_dtype)),
                      RAD_NOWEIGHTS);
        if (op_attn_q8) {
            const rad_buf wr[3] = { w.attn, ln_o.q8, ln_o.s8 };
            rad_op_reads (b, op_attn_q8, &qsrc, 1);
            rad_op_writes(b, op_attn_q8, wr, 3);
        }
    }
    if (want_bidi) {
        if (op_attn_row) {
            op_bidi_row = attn("attn_paged_qrow", {w.qkv}, 0, 0);
            if (rad_op_declared(b, "attn_paged_qrow_ahead"))
                op_ahead_row = attn("attn_paged_qrow_ahead", {w.qkv}, 0, 0);
        } else {
            op_bidi = attn("attn_paged", {w.q}, 0, 0);
            if (rad_op_declared(b, "attn_paged_ahead"))
                op_ahead = attn("attn_paged_ahead", {w.q}, 0, 0);
        }
    }

    /* The tree form over the decode rows: a verify block of 1 + n_spec rows a sequence, so the
     * split-KV band (q_len * gqa <= 64) covers it at every class here. In the row where the
     * prologue leaves q there, else dense after a copy. */
    if (tree) {
        const int64_t thi = std::min<int64_t>(
            g.max_tok, std::max<int64_t>({ (int64_t)1, 64 / cls.gqa(), (int64_t)g.max_spec + 1 }));
        if (fused && op_qnr && rad_op_declared(b, "attn_paged_qrow_tree"))
            op_attn_tree = attn("attn_paged_qrow_tree", {w.qkv}, thi);
        if (!op_attn_tree && rad_op_declared(b, "attn_paged_tree")) {
            op_attn_tree = attn("attn_paged_tree", {w.q}, thi);
            if (op_attn_tree && fused && op_qnr) op_tree_lift = lift(qd, w.q);
        }
    }

    /* With the cache store folded into the prologue where a library serves it
     * (qkv_norm_rope_kv_store: the same prologue, then kv_store of the finished k and v from the
     * same launch, byte for byte), one launch a layer fewer. Declared after the attention ops,
     * since its block_size comes off the resolved attention kernel (rad_kv_block_size), and
     * issued in place of op_qnr and op_kv. */
    if (op_qnr && rad_op_declared(b, "qkv_norm_rope_kv_store")) {
        op_qnr_kv = RAD_OP(b, "qkv_norm_rope_kv_store",
                      RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok), RAD_INT("head_dim", cls.head_dim),
                                 RAD_INT("n_head", cls.n_head), RAD_INT("n_head_kv", cls.n_head_kv),
                                 RAD_F64("theta", cls.theta), RAD_F64("eps", g.eps),
                                 RAD_F64("scale", cls.scale), RAD_STR("mode", "neox"),
                                 RAD_INT("rotary_dim", cls.n_rot),
                                 RAD_STR("ladder", cls.head_ladder ? "head" : "rotary"),
                                 RAD_F64("wadd", g.wadd_qk), RAD_INT("v_from_k", cls.has_v ? 0 : 1),
                                 RAD_STR("dtype", g.dtype),
                                 RAD_INT("block_size", rad_kv_block_size(b, kv)),
                                 RAD_STR("kv_dtype", g.kv_dtype)),
                      RAD_WEIGHTS(w_qn, w_kn));
        if (op_qnr_kv) op_qnr_kv = qnr_rw(op_qnr_kv);
    }
    /* On a fused layer with the one-op prologue, k and v are stored from the row (kv_store takes
     * them at their own pitches); a k_eq_v class's v is its own buffer either way. Not declared
     * where the prologue stores them itself. */
    if (!op_qnr_kv) {
        op_kv = RAD_OP(b, "kv_store",
                    RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok), RAD_INT("head_dim", cls.head_dim),
                               RAD_INT("n_head_kv", cls.n_head_kv),
                               RAD_INT("block_size", rad_kv_block_size(b, kv)),
                               RAD_STR("kv_dtype", g.kv_dtype)),
                    RAD_NOWEIGHTS);
        if (!(fused && op_qnr)) op_kv = rw(b, op_kv, {w.k, w.v}, {});
        else if (cls.has_v)     op_kv = rw(b, op_kv, {w.qkv}, {});
        else                    op_kv = rw(b, op_kv, {w.qkv, w.v}, {});
    }

    /* o_proj is column-sharded: the rank's partial sum is reduced first, then normed. */
    if (g.world > 1)
        op_ar = decl_all_reduce(b, g, w.h);

    /* The second norm: the reduced attention output is normed before the residual add. */
    op_post = rw(b, RAD_OP(b, "rmsnorm",
                 RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok), RAD_INT("n", g.n_embd),
                            RAD_F64("eps", g.eps), RAD_F64("wadd", g.wadd), RAD_STR("dtype", g.dtype)),
                 RAD_WEIGHTS(w_post)),
                {w.h}, {w.h});

    op_add = rw(b, RAD_OP(b, "add",
               RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok), RAD_INT("n", g.n_embd), RAD_STR("dtype", g.dtype)),
               RAD_NOWEIGHTS),
              {w.x, w.h}, {w.x});
    return RAD_OK;
}

/* A KV-shared layer (transformers' Gemma4TextAttention with is_kv_shared_layer): q_proj, the per-head
 * q norm and the class's rotary, attention over the source layer's cache, o_proj and the two norms.
 * No k or v projection, no k or v norm and no cache store: the source layer, earlier in the same
 * step, wrote the keys and values these queries read. The checkpoint's k_proj / v_proj / k_norm of
 * these layers (the "frozen shared kv" file) are unused, as in the reference. */
int Gemma4Attn::declare_shared(RadBuilder* b, Names& nm, const char* pre) {
    const int l = layer;
    const int64_t qd = cls.q_dim();
    fused = false;
    RAD_ARCH_TRY(map_copy(b, nm.f("blk.%d.attn_norm.weight", l),      nm.ckpt("%s.%lld.input_layernorm.weight",   pre, (long long)l)));
    RAD_ARCH_TRY(map_copy(b, nm.f("blk.%d.attn_q_norm.weight", l),    nm.ckpt("%s.%lld.self_attn.q_norm.weight",   pre, (long long)l)));
    RAD_ARCH_TRY(map_copy(b, nm.f("blk.%d.attn_post_norm.weight", l), nm.ckpt("%s.%lld.post_attention_layernorm.weight", pre, (long long)l)));
    w_norm = decl_w(b, nm.f("blk.%d.attn_norm.weight", l), RAD_BF16, {g.n_embd},
                    RAD_ACCESS_PER_TOKEN, RAD_SHARD_NONE, grp_layer(l));
    w_qn = decl_w(b, nm.f("blk.%d.attn_q_norm.weight", l), RAD_BF16, {cls.head_dim},
                 RAD_ACCESS_PER_TOKEN, RAD_SHARD_NONE, grp_layer(l));
    w_post = decl_w(b, nm.f("blk.%d.attn_post_norm.weight", l), RAD_BF16, {g.n_embd},
                     RAD_ACCESS_PER_TOKEN, RAD_SHARD_NONE, grp_layer(l));
    RAD_ARCH_TRY(ln_q.declare(b, nm, g, nm.f("blk.%d.attn_q", l),
                              { nm.ckpt("%s.%lld.self_attn.q_proj.weight", pre, (long long)l) },
                              qd, g.n_embd, RAD_SHARD_ROW, grp_layer(l), w.h, w.q));
    RAD_ARCH_TRY(ln_o.declare(b, nm, g, nm.f("blk.%d.attn_o", l),
                              { nm.ckpt("%s.%lld.self_attn.o_proj.weight", pre, (long long)l) },
                              g.n_embd, qd, RAD_SHARD_COL, grp_layer(l), w.attn, w.h));
    op_norm = rw(b, RAD_OP(b, "rmsnorm",
                  RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok), RAD_INT("n", g.n_embd),
                             RAD_F64("eps", g.eps), RAD_F64("wadd", g.wadd), RAD_STR("dtype", g.dtype)),
                  RAD_WEIGHTS(w_norm)),
                 {w.x}, {w.h});
    op_qn = rw(b, RAD_OP(b, "rmsnorm",
               RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok * cls.n_head), RAD_INT("n", cls.head_dim),
                          RAD_F64("eps", g.eps), RAD_F64("wadd", g.wadd_qk), RAD_STR("dtype", g.dtype)),
               RAD_WEIGHTS(w_qn)),
             {w.q}, {w.q});
    op_rq = rw(b, RAD_OP(b, "rope",
                 RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok), RAD_INT("head_dim", cls.head_dim),
                            RAD_INT("n_head", cls.n_head), RAD_INT("n_head_kv", 0),
                            RAD_F64("theta", cls.theta), RAD_F64("scale", cls.scale),
                            RAD_STR("mode", "neox"), RAD_INT("rotary_dim", cls.n_rot),
                            RAD_STR("ladder", cls.head_ladder ? "head" : "rotary")),
                 RAD_NOWEIGHTS),
                {w.q}, {w.q});
    const bool qnr_hd_ok = cls.head_dim == 128 || cls.head_dim == 256 || cls.head_dim == 512;
    if (!g.rope_mc && g.yarn.factor == 0.0f && std::strcmp(g.dtype, "bf16") == 0 && qnr_hd_ok &&
        rad_op_declared(b, "q_norm_rope")) {
        op_qnr_only = rw(b, RAD_OP(b, "q_norm_rope",
                           RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok), RAD_INT("head_dim", cls.head_dim),
                                      RAD_INT("n_head", cls.n_head), RAD_F64("theta", cls.theta),
                                      RAD_F64("eps", g.eps), RAD_F64("scale", cls.scale),
                                      RAD_STR("mode", "neox"), RAD_INT("rotary_dim", cls.n_rot),
                                      RAD_STR("ladder", cls.head_ladder ? "head" : "rotary"),
                                      RAD_F64("wadd", g.wadd_qk), RAD_STR("dtype", g.dtype)),
                           RAD_WEIGHTS(w_qn)),
                         {w.q}, {w.q});
    }
    op_attn = rw(b, RAD_OP(b, "attn_paged",
                     RAD_PARAMS(RAD_RANGE("q_len", 1, g.max_tok),
                                RAD_INT("head_dim", cls.head_dim),
                                RAD_INT("gqa", cls.gqa()), RAD_INT("causal", 1),
                                RAD_INT("window", cls.window), RAD_INT("n_head", cls.n_head),
                                RAD_INT("block_size", RAD_KV_BLOCK),
                                RAD_INT("max_seqs", g.max_seqs), RAD_INT("max_ctx", g.max_ctx),
                                RAD_F64("scale", 1.0),
                                RAD_STR("q_dtype", g.dtype), RAD_STR("kv_dtype", g.kv_dtype)),
                     RAD_NOWEIGHTS),
                  {w.q}, {w.attn});
    if (want_bidi) {
        auto bidi = [&](const char* op) {
            return rw(b, RAD_OP(b, op,
                          RAD_PARAMS(RAD_RANGE("q_len", 1, g.max_tok),
                                     RAD_INT("head_dim", cls.head_dim),
                                     RAD_INT("gqa", cls.gqa()), RAD_INT("causal", 0),
                                     RAD_INT("window", cls.window), RAD_INT("n_head", cls.n_head),
                                     RAD_INT("block_size", RAD_KV_BLOCK),
                                     RAD_INT("max_seqs", g.max_seqs), RAD_INT("max_ctx", g.max_ctx),
                                     RAD_F64("scale", 1.0),
                                     RAD_STR("q_dtype", g.dtype), RAD_STR("kv_dtype", g.kv_dtype)),
                          RAD_NOWEIGHTS),
                       {w.q}, {w.attn});
        };
        op_bidi = bidi("attn_paged");
        if (rad_op_declared(b, "attn_paged_ahead"))
            op_ahead = bidi("attn_paged_ahead");
    }
    if (g.world > 1)
        op_ar = decl_all_reduce(b, g, w.h);
    op_post = rw(b, RAD_OP(b, "rmsnorm",
                 RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok), RAD_INT("n", g.n_embd),
                            RAD_F64("eps", g.eps), RAD_F64("wadd", g.wadd), RAD_STR("dtype", g.dtype)),
                 RAD_WEIGHTS(w_post)),
                {w.h}, {w.h});
    op_add = rw(b, RAD_OP(b, "add",
               RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok), RAD_INT("n", g.n_embd), RAD_STR("dtype", g.dtype)),
               RAD_NOWEIGHTS),
              {w.x, w.h}, {w.x});
    return (op_norm && op_qn && op_rq && op_attn && op_post && op_add) ? RAD_OK : RAD_E_INVAL;
}

/* ---- Prefetch beside the reductions (prefetch_beside, rad_arch.h). The all-reduce in front of
 * each GEMM leaves the card's memory idle for its round trip (~20 us at a DFlash2 verify's rows on
 * 4x R9700), so the trunk reads the next GEMM's leading bytes in that window -- gate_up's after
 * o_proj, the next layer's q|k|v after down_proj -- and the GEMM finds them in the 64 MB on-die
 * cache. The attention leaves it mostly idle too at a verify's few rows and a chat's context, so
 * down_proj's weight is read beside it, after q|k|v. On four cards (a microbenchmark of the
 * two-shot and a GEMM-like stream of a cold 29 MB weight) 16 MB read beside the reduction took a
 * layer from 84.0 us to 70.1; read on the same lane it gained nothing. */

/* The height prefetch_beside judges a trunk step by: its rows on a decode step (decode and verify
 * rows only), and none at all on one that carries a prompt's rows (rad_arch.h, kPrefetchRows): the
 * row ceiling keeps long prefills out, and this keeps out the short ones it would let in. */
static int64_t prefetch_height(const RadBatch* batch) {
    return batch->phase == RAD_PHASE_DECODE ? batch->n_tok : INT64_MAX;
}

void Gemma4Attn::step(RadCtx* c, const RadBatch* batch, bool entry_done, bool tail_fused,
                      bool ar_fused) const {
    const int64_t T = batch->n_tok;

    if (shared) {
        if (entry_done) ln_q.gemm(c, w.q, T);
        else {
            RAD_ISSUE(c, op_norm, brows(w.x, T), RAD_W(w_norm), brows(w.h, T));
            ln_q.step(c, w.h, w.q, T);
        }
    } else if (fused) {
        if (!entry_done) RAD_ISSUE(c, op_norm, brows(w.x, T), RAD_W(w_norm), brows(w.h, T));
        if (entry_done) ln_qkv.gemm(c, w.qkv, T);
        else            ln_qkv.step(c, w.h, w.qkv, T);
    } else if (entry_done) {
        ln_q.gemm(c, w.q, T);
        ln_k.gemm(c, w.k, T);
        if (cls.has_v) ln_v.gemm(c, w.v, T);
    } else {
        RAD_ISSUE(c, op_norm, brows(w.x, T), RAD_W(w_norm), brows(w.h, T));
        ln_q.step(c, w.h, w.q, T);
        ln_k.step(c, w.h, w.k, T);
        if (cls.has_v) ln_v.step(c, w.h, w.v, T);
    }
    prefetch_beside(c, op_pfd, pfd_w, prefetch_height(batch));
    const bool attn_q8 = attend(c, batch);

    if (attn_q8) ln_o.gemm(c, w.h, T);
    else         ln_o.step(c, w.attn, w.h, T);
    prefetch_beside(c, op_pf, pf_w, prefetch_height(batch));
    /* The all-reduce comes before the post-norm: o_proj is column-sharded, so each rank holds a
     * partial sum, and the norm is of the whole output (sum_r rmsnorm(p_r) != rmsnorm(sum_r p_r)). */
    if (op_ar && !(tail_fused && ar_fused)) RAD_ISSUE_N(c, op_ar, T * g.n_embd, brows(w.h, T), RAD_NONE);
    if (tail_fused) return;
    RAD_ISSUE_N(c, op_post, T, brows(w.h, T), RAD_W(w_post), brows(w.h, T));
    RAD_ISSUE(c, op_add,  brows(w.x, T), brows(w.h, T), brows(w.x, T));
}

void Gemma4Attn::project(RadCtx* c, int64_t r0, int64_t n) const {
    if (shared) {
        ln_q.gemm_rows(c, w.q, r0, n);
        return;
    }
    if (fused) {
        ln_qkv.gemm_rows(c, w.qkv, r0, n);
        return;
    }
    ln_q.gemm_rows(c, w.q, r0, n);
    ln_k.gemm_rows(c, w.k, r0, n);
    if (cls.has_v) ln_v.gemm_rows(c, w.v, r0, n);
}

void Gemma4Attn::out_proj(RadCtx* c, int64_t r0, int64_t n, bool q8_done) const {
    if (q8_done) ln_o.gemm_rows(c, w.h, r0, n);
    else         ln_o.step_rows(c, w.attn, w.h, r0, n);
}

bool Gemma4Attn::attend(RadCtx* c, const RadBatch* batch) const {
    const RadKVGroupBatch* kvb = kv_batch(batch, kv);
    const int32_t* slot  = kvb ? kvb->slot_mapping : nullptr;
    const int32_t* table = kvb ? kvb->block_table  : nullptr;
    const int32_t* used  = kvb ? kvb->seqused      : nullptr;
    const int64_t T = batch->n_tok;
    const int64_t qd = cls.q_dim(), kvd = cls.kv_dim();
    if (shared) {
        /* q only: its norm and rotary, then attention over the source layer's cache. */
        if (op_qnr_only) {
            RAD_ISSUE(c, op_qnr_only, brows(w.q, T), rope_posmc(g, batch, T), RAD_W(w_qn));
        } else {
            RAD_ISSUE_N(c, op_qn, T * cls.n_head, brows(w.q, T), RAD_W(w_qn), brows(w.q, T));
            RAD_ISSUE(c, op_rq, brows(w.q, T), rope_posmc(g, batch, T));
        }
        RAD_ISSUE_N(c, op_attn, batch->max_q_len,
                    brows(w.q, T), kv_cache(kv, kv_layer),
                    praw2(table, RAD_I32, batch->n_seq, kvb ? kvb->block_table_pitch : 0),
                    praw(used, RAD_I32, batch->n_seq),
                    RAD_NONE, RAD_NONE,
                    praw(batch->cu_seqlens, RAD_I32, batch->n_seq + 1),
                    brows(w.attn, T));
        attend_bidi(c, batch, true);
        return false;
    }
    /* q, k and v where the prologue works on them: their own buffers, or on a fused layer with the
     * one-op prologue the row's column slices (a k_eq_v class's v is its own buffer either way). */
    const bool row = fused && op_qnr;
    const RadOperand Q = row ? bcol(w.qkv, 0, qd, T) : brows(w.q, T);
    const RadOperand K = row ? bcol(w.qkv, qd, kvd, T) : brows(w.k, T);
    const RadOperand V = row && cls.has_v ? bcol(w.qkv, qd + kvd, kvd, T) : brows(w.v, T);

    if (op_qnr_kv) {
        RAD_ISSUE(c, op_qnr_kv, Q, K, V, rope_posmc(g, batch, T), RAD_W(w_qn), RAD_W(w_kn),
                  praw(slot, RAD_I32, T), kv_cache(kv, layer));
    } else if (op_qnr) {
        RAD_ISSUE(c, op_qnr, Q, K, V, rope_posmc(g, batch, T), RAD_W(w_qn), RAD_W(w_kn));
    } else {
        if (fused) {   /* the unfused five read q, k and v dense */
            RAD_ISSUE_N(c, op_lift_q, T, bcol(w.qkv, 0, qd, T), brows(w.q, T));
            RAD_ISSUE_N(c, op_lift_k, T, bcol(w.qkv, qd, kvd, T), brows(w.k, T));
            if (cls.has_v) RAD_ISSUE_N(c, op_lift_v, T, bcol(w.qkv, qd + kvd, kvd, T), brows(w.v, T));
        }
        /* Normalise v first: on a k_eq_v class v derives from the raw k, before k_norm rewrites it. */
        RAD_ISSUE_N(c, op_vn, T * cls.n_head_kv, brows(cls.has_v ? w.v : w.k, T), brows(w.v, T));
        RAD_ISSUE_N(c, op_qn, T * cls.n_head,    brows(w.q, T), RAD_W(w_qn), brows(w.q, T));
        RAD_ISSUE_N(c, op_kn, T * cls.n_head_kv, brows(w.k, T), RAD_W(w_kn), brows(w.k, T));

        RAD_ISSUE(c, op_rq, brows(w.q, T), rope_posmc(g, batch, T));
        RAD_ISSUE(c, op_rk, brows(w.k, T), rope_posmc(g, batch, T));
    }

    if (op_kv) RAD_ISSUE(c, op_kv, K, V, praw(slot, RAD_I32, T), kv_cache(kv, layer));

    /* A tree step (rad_drafter_tree): every decode row's verify block sees, inside the block,
     * only that row's ancestors (RadBatch::spec_parent), so the decode rows go through the tree
     * form. On a step of decode rows alone that is the step's attention; beside a prefill chunk the
     * ordinary form runs over every row first and the tree form then rewrites the decode rows,
     * which come first (spec §8). */
    const bool tree_step = op_attn_tree && batch->spec_parent && batch->draft_pass == 0 &&
                           batch->n_seq_decode > 0;
    const bool use_q8 = op_attn_q8 && !tree_step && !(batch->n_bidi > 0 && bidi_ok());
    bool q_dense = true;
    if (use_q8) {
        RAD_ISSUE_N(c, op_attn_q8, batch->max_q_len,
                    brows(w.q, T), kv_cache(kv, layer),
                    praw2(table, RAD_I32, batch->n_seq, kvb ? kvb->block_table_pitch : 0),
                    praw(used, RAD_I32, batch->n_seq),
                    RAD_NONE, RAD_NONE,
                    praw(batch->cu_seqlens, RAD_I32, batch->n_seq + 1),
                    brows(w.attn, T), brows(ln_o.q8, T), brows(ln_o.s8, T));
        return true;
    }
    if (!tree_step || batch->n_seq_decode < batch->n_seq) {
        /* attn_paged reads q dense: one row of the row's slice is, a taller step copies q out. */
        rad_op a_op = op_attn;
        RadOperand a_q = brows(w.q, T);
        if (op_attn_row) {
            a_op = op_attn_row;
            a_q  = Q;
        } else if (op_attn_dec && batch->max_q_len <= dec_hi) {
            a_op = op_attn_dec;
            a_q  = Q;
            q_dense = false;
        } else if (row) {
            if (T == 1) { a_q = Q; q_dense = false; }
            else        RAD_ISSUE_N(c, op_lift_q, T, Q, brows(w.q, T));
        }
        RAD_ISSUE_N(c, a_op, batch->max_q_len,
                    a_q, kv_cache(kv, layer),
                    praw2(table, RAD_I32, batch->n_seq, kvb ? kvb->block_table_pitch : 0),
                    praw(used, RAD_I32, batch->n_seq),
                    RAD_NONE, RAD_NONE,
                    praw(batch->cu_seqlens, RAD_I32, batch->n_seq + 1),
                    brows(w.attn, T));
    }
    if (tree_step) {
        const int64_t Td = batch->n_tok_decode, Sd = batch->n_seq_decode;
        RadOperand tq = row ? bcol(w.qkv, 0, qd, Td) : brows(w.q, Td);
        if (op_tree_lift) {
            RAD_ISSUE_N(c, op_tree_lift, Td, bcol(w.qkv, 0, qd, Td), brows(w.q, Td));
            tq = brows(w.q, Td);
        }
        RAD_ISSUE_N(c, op_attn_tree, batch->max_q_len_decode,
                    tq, kv_cache(kv, layer),
                    praw2(table, RAD_I32, Sd, kvb ? kvb->block_table_pitch : 0),
                    praw(used, RAD_I32, Sd),
                    RAD_NONE, RAD_NONE,
                    praw(batch->cu_seqlens, RAD_I32, Sd + 1),
                    brows(w.attn, Td),
                    praw(batch->spec_parent, RAD_I32, Td));
    }
    attend_bidi(c, batch, q_dense);
    return false;
}

/* A run's rows (RadBatch::n_bidi) see every key of their run, later ones included: attention over
 * their sequence's cache up to the run's end without the causal bound, written over what the
 * causal pass left in their rows, on a sliding layer. Its window stays: (causal or the run) and
 * the window, as transformers' mask has it. The window bounds the keys behind a row; within it a
 * run's far end is in reach of every row up to the window's length, and a longer run is read with
 * attn_paged_ahead, whose window bounds the keys behind only. The keys are all in the cache: the
 * step stored its own, and a run's earlier rows are this step's or a prefix hit's. */
void Gemma4Attn::attend_bidi(RadCtx* c, const RadBatch* batch, bool q_dense) const {
    if (batch->n_bidi <= 0 || !bidi_ok()) return;
    const RadKVGroupBatch* kvb = kv_batch(batch, kv);
    const int32_t* table = kvb ? kvb->block_table : nullptr;
    const int64_t pitch = kvb ? kvb->block_table_pitch : 0;
    const int64_t qd = cls.q_dim(), kvd = cls.kv_dim();
    const int64_t qkvd = qd + kvd + (cls.has_v ? kvd : 0);
    for (int64_t i = 0; i < batch->n_bidi; ++i) {
        const int64_t r0 = batch->bidi_row[i], n = batch->bidi_n[i], s = batch->bidi_seq[i];
        const RadOperand tb = praw2(table ? table + s * pitch : nullptr, RAD_I32, 1, pitch);
        const RadOperand used = praw(batch->bidi_used + i, RAD_I32, 1);
        const RadOperand out = brow_slice(w.attn, r0, n, qd);
        /* A run longer than the window has rows that miss its far end under a two-sided window;
         * transformers' mask bounds only the keys behind. */
        const bool ahead = n > cls.window;
        if (ahead && !(op_bidi_row ? op_ahead_row : op_ahead)) {
            rad_step_fail(c, "gemma4_bf16: bidirectional vision run exceeds sliding window and no "
                             "attn_paged_*_ahead kernel is available");
            return;
        }
        const rad_op bidi_row = ahead ? op_ahead_row : op_bidi_row;
        const rad_op bidi     = ahead ? op_ahead : op_bidi;
        if (op_bidi_row) {
            RAD_ISSUE_N(c, bidi_row, n, bcol_at(w.qkv, r0, qkvd, 0, qd, n),
                        kv_cache(kv, kv_layer), tb, used, RAD_NONE, RAD_NONE, RAD_NONE, out);
            continue;
        }
        if (!q_dense)
            RAD_ISSUE_N(c, op_lift_q, n, bcol_at(w.qkv, r0, qkvd, 0, qd, n),
                        brow_slice(w.q, r0, n, qd));
        RAD_ISSUE_N(c, bidi, n, brow_slice(w.q, r0, n, qd), kv_cache(kv, kv_layer), tb, used,
                    RAD_NONE, RAD_NONE, RAD_NONE, out);
    }
}

/* A slice's rows see exactly the keys they see in the whole step: the cache holds the step's
 * earlier rows (the slices run in order, each storing its own keys first), `used` ends the context
 * at the slice's last row, the kernel counts each row's position back from there, and the key
 * tiles start at the sequence's first key in both cases. The prologue is a row at a time. */
bool Gemma4Attn::attend_rows(RadCtx* c, const RadBatch* batch, int64_t r0, int64_t n,
                             RadOperand used) const {
    const RadKVGroupBatch* kvb = kv_batch(batch, kv);
    const int32_t* slot  = kvb ? kvb->slot_mapping : nullptr;
    const int32_t* table = kvb ? kvb->block_table  : nullptr;
    const int64_t qd = cls.q_dim(), kvd = cls.kv_dim();
    const int64_t qkvd = qd + kvd + (cls.has_v ? kvd : 0);
    const bool row = fused && op_qnr;
    const RadOperand Q = row ? bcol_at(w.qkv, r0, qkvd, 0, qd, n) : brow_slice(w.q, r0, n, qd);
    const RadOperand K = row ? bcol_at(w.qkv, r0, qkvd, qd, kvd, n) : brow_slice(w.k, r0, n, kvd);
    const RadOperand V = row && cls.has_v ? bcol_at(w.qkv, r0, qkvd, qd + kvd, kvd, n)
                                          : brow_slice(w.v, r0, n, kvd);
    RAD_ISSUE_N(c, op_qnr_kv, n, Q, K, V, praw(batch->positions + r0, RAD_I32, n), RAD_W(w_qn),
                RAD_W(w_kn), praw(slot ? slot + r0 : nullptr, RAD_I32, n), kv_cache(kv, layer));
    if (op_attn_q8) {
        RAD_ISSUE_N(c, op_attn_q8, n, brow_slice(w.q, r0, n, qd), kv_cache(kv, layer),
                    praw2(table, RAD_I32, 1, kvb ? kvb->block_table_pitch : 0), used,
                    RAD_NONE, RAD_NONE, RAD_NONE,
                    brow_slice(w.attn, r0, n, qd),
                    brow_slice(ln_o.q8, r0, n, qd),
                    brow_slice(ln_o.s8, r0, n, ln_o.scale_w()));
        return true;
    }
    rad_op a_op = op_attn;
    RadOperand a_q = brow_slice(w.q, r0, n, qd);
    if (op_attn_row) {
        a_op = op_attn_row;
        a_q  = Q;
    } else if (row) {
        RAD_ISSUE_N(c, op_lift_q, n, Q, a_q);
    }
    RAD_ISSUE_N(c, a_op, n, a_q, kv_cache(kv, layer),
                praw2(table, RAD_I32, 1, kvb ? kvb->block_table_pitch : 0), used,
                RAD_NONE, RAD_NONE, RAD_NONE, brow_slice(w.attn, r0, n, qd));
    return false;
}

/* ---- the feed-forward: GELU (not SwiGLU), with a second norm on the down-projection output. */
struct Gemma4Mlp {
    struct Wire { rad_buf x = 0, h = 0, gu = 0, ffn = 0; };

    Wire  w{};
    Geom  g{};              /* g.n_ff is this layer's width (double-wide layers are wider) */
    int   layer = 0;
    rad_weight w_norm = 0, w_post = 0;   /* the norms (always bf16) */
    G4Linear   ln_gu{}, ln_down{};      /* the GEMM weights (bf16 or w4a8) */
    rad_op op_norm = 0, op_act = 0, op_post = 0, op_ar = 0, op_add = 0;
    /* gelu_mul and down's quantiser as one, where it resolves (libr4d `gelu_mul_quant_i8`, or its
     * `_i8g` twin before a down_proj on quant_act_i8g's grid); not in an a4 down_proj's decode
     * band, which reads bf16 (gq_lo: the most rows that band takes, else 0) */
    rad_op  op_gq = 0;
    int64_t gq_lo = 0;
    /* the next layer's q|k|v read into the cache beside this block's all-reduce, or 0 (see
     * "Prefetch beside the reductions") */
    rad_op     op_pf = 0;
    rad_weight pf_w  = 0;

    int  declare(RadBuilder* b, Names& nm, const Geom& geom, int l, const Wire& wire, const char* pre,
                 int64_t n_ff);
    void step(RadCtx* c, const RadBatch* batch, bool entry_done = false, bool tail_fused = false,
              bool ar_fused = false) const;
    /* For the prefill overlap, over rows [r0, r0 + n): the arm from the pair a junction wrote to
     * down_proj's partial in `h`, and the post-norm and add the last layer takes unfused. */
    void arm(RadCtx* c, int64_t r0, int64_t n) const;
    void tail(RadCtx* c, int64_t r0, int64_t n) const;
};

void Gemma4Mlp::arm(RadCtx* c, int64_t r0, int64_t n) const {
    const int64_t F = g.n_ff;
    ln_gu.gemm_rows(c, w.gu, r0, n);
    if (op_gq && n > gq_lo) {
        RAD_ISSUE_N(c, op_gq, n, brow_slice(w.gu, r0, n, 2 * F), brow_slice(ln_down.q8, r0, n, F),
                    brow_slice(ln_down.s8, r0, n, ln_down.scale_w()), RAD_NONE);
        ln_down.gemm_rows(c, w.h, r0, n);
    } else {
        RAD_ISSUE_N(c, op_act, n, brow_slice(w.gu, r0, n, 2 * F), brow_slice(w.ffn, r0, n, F));
        ln_down.step_rows(c, w.ffn, w.h, r0, n);
    }
}

void Gemma4Mlp::tail(RadCtx* c, int64_t r0, int64_t n) const {
    const int64_t E = g.n_embd;
    RAD_ISSUE_N(c, op_post, n, brow_slice(w.h, r0, n, E), RAD_W(w_post), brow_slice(w.h, r0, n, E));
    RAD_ISSUE_N(c, op_add, n, brow_slice(w.x, r0, n, E), brow_slice(w.h, r0, n, E),
                brow_slice(w.x, r0, n, E));
}

int Gemma4Mlp::declare(RadBuilder* b, Names& nm, const Geom& geom, int l, const Wire& wire,
                       const char* pre, int64_t n_ff) {
    g = geom; layer = l; w = wire; g.n_ff = n_ff;

    /* The norms: always bf16 (no rule matches them), name map first. */
    RAD_ARCH_TRY(map_copy (b, nm.f("blk.%d.ffn_norm.weight", l), nm.ckpt("%s.%lld.pre_feedforward_layernorm.weight", pre, (long long)l)));
    RAD_ARCH_TRY(map_copy (b, nm.f("blk.%d.ffn_post_norm.weight", l), nm.ckpt("%s.%lld.post_feedforward_layernorm.weight", pre, (long long)l)));
    /* bf16, not f32, as for the attention norms: a widened weight cannot be served from the
     * mapped tier. */
    w_norm = decl_w(b, nm.f("blk.%d.ffn_norm.weight", l), RAD_BF16, {g.n_embd},
                    RAD_ACCESS_PER_TOKEN, RAD_SHARD_NONE, grp_layer(l));
    w_post = decl_w(b, nm.f("blk.%d.ffn_post_norm.weight", l), RAD_BF16, {g.n_embd},
                     RAD_ACCESS_PER_TOKEN, RAD_SHARD_NONE, grp_layer(l));

    /* The GEMM weights: bf16 or w4a8, probed by G4Linear. gate_up is the gate|up fusion. */
    RAD_ARCH_TRY(ln_gu.declare(b, nm, g, nm.f("blk.%d.ffn_gate_up", l),
                               { nm.ckpt("%s.%lld.mlp.gate_proj.weight", pre, (long long)l),
                                 nm.ckpt("%s.%lld.mlp.up_proj.weight", pre, (long long)l) },
                               2 * g.n_ff, g.n_embd, RAD_SHARD_ROW, grp_layer(l), w.h, w.gu,
                               { g.n_ff, g.n_ff }));
    RAD_ARCH_TRY(ln_down.declare(b, nm, g, nm.f("blk.%d.ffn_down", l),
                                 { nm.ckpt("%s.%lld.mlp.down_proj.weight", pre, (long long)l) },
                                 g.n_embd, g.n_ff, RAD_SHARD_COL, grp_layer(l), w.ffn, w.h));

    op_norm = rw(b, RAD_OP(b, "rmsnorm",
                RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok), RAD_INT("n", g.n_embd),
                           RAD_F64("eps", g.eps), RAD_F64("wadd", g.wadd), RAD_STR("dtype", g.dtype)),
                RAD_WEIGHTS(w_norm)),
               {w.x}, {w.h});
    op_act = rw(b, RAD_OP(b, "gelu_mul",
               RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok), RAD_INT("n", g.n_ff), RAD_STR("dtype", g.dtype)),
               RAD_NOWEIGHTS),
              {w.gu}, {w.ffn});
    const char* gq = ln_down.quant ? "gelu_mul_quant_i8"
                   : ln_down.grouped() ? "gelu_mul_quant_i8g" : nullptr;
    if (gq && !ln_down.shared_in && rad_op_declared(b, gq)) {
        op_gq = rw(b, RAD_OP(b, gq,
                     RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok), RAD_INT("n", g.n_ff), RAD_STR("dtype", g.dtype)),
                     RAD_NOWEIGHTS),
                   {w.gu}, {ln_down.q8, ln_down.s8});
        gq_lo = ln_down.a4 ? ln_down.a4_split : 0;
    }
    /* down_proj is column-sharded: reduce first, then the post-norm. */
    if (g.world > 1)
        op_ar = decl_all_reduce(b, g, w.h);
    op_post = rw(b, RAD_OP(b, "rmsnorm",
               RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok), RAD_INT("n", g.n_embd),
                          RAD_F64("eps", g.eps), RAD_F64("wadd", g.wadd), RAD_STR("dtype", g.dtype)),
               RAD_WEIGHTS(w_post)),
              {w.h}, {w.h});
    op_add = rw(b, RAD_OP(b, "add",
               RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok), RAD_INT("n", g.n_embd), RAD_STR("dtype", g.dtype)),
               RAD_NOWEIGHTS),
              {w.x, w.h}, {w.x});
    return RAD_OK;
}

void Gemma4Mlp::step(RadCtx* c, const RadBatch* batch, bool entry_done, bool tail_fused,
                     bool ar_fused) const {
    const int64_t T = batch->n_tok;
    if (entry_done) {
        ln_gu.gemm(c, w.gu, T);
    } else {
        RAD_ISSUE(c, op_norm,  brows(w.x, T),   RAD_W(w_norm),  brows(w.h, T));
        ln_gu.step(c, w.h, w.gu, T);
    }
    if (op_gq && T > gq_lo) {
        RAD_ISSUE_N(c, op_gq, T, brows(w.gu, T), brows(ln_down.q8, T), brows(ln_down.s8, T), RAD_NONE);
        ln_down.gemm(c, w.h, T);
    } else {
        RAD_ISSUE(c, op_act,   brows(w.gu, T),  brows(w.ffn, T));
        ln_down.step(c, w.ffn, w.h, T);
    }
    prefetch_beside(c, op_pf, pf_w, prefetch_height(batch));
    /* The all-reduce before the post-norm, as in the attention block: down_proj is column-sharded. */
    if (op_ar && !(tail_fused && ar_fused)) RAD_ISSUE_N(c, op_ar, T * g.n_embd, brows(w.h, T), RAD_NONE);
    if (tail_fused) return;
    RAD_ISSUE_N(c, op_post, T, brows(w.h, T), RAD_W(w_post), brows(w.h, T));
    RAD_ISSUE(c, op_add,   brows(w.x, T),   brows(w.h, T),  brows(w.x, T));
}

/* ---- one residual junction as one op: [post-norm of the branch `x`, the add into `res`, the
 * layer scalar,] the next block's norm and its int8 quantiser (libr4d `rmsnorm_quant_i8`, or
 * `rmsnorm_quant_i8g` before a linear on quant_act_i8g's grid). With `res` null it is the plain
 * norm of `x`, the first block's entry. Before an a4 linear the op also writes the bf16 norm output
 * into the linear's input row (`out_bf16`, `y`) in a step its decode band takes; that row is `x`
 * itself past the first block, as the unfused chain normalises into `h`. */
/* The four-rank fold's band. libr4d's four-rank row serves it in three forms, all byte-identical
 * to all_reduce + rmsnorm_quant_i8. Up to 4 rows it is the exact one-shot with the junction as its
 * epilogue: three times the message per rank and one fenced handshake a row, which wins at one row
 * (plain decode about 5% faster on 4x R9700) and loses to the standalone two-shot by 16. From 5
 * rows it is that two-shot with the junction as its tail (axis `tail`), behind a card-local count,
 * so the junction costs neither a handshake nor a launch. Above kAr4FoldRows a step issues the
 * pair. */
static constexpr int64_t kAr4FoldRows = 16;
/* From kArSpMinRows rows to kArSpMaxRows, libr4d's four-rank row takes `sp`: the all-reduce split
 * around the junction. Each rank reduces only the rows it owns (a quarter, in rank order), runs the
 * junction on them and gathers the int8 codes the next GEMM reads, so the second hop carries a byte
 * a column instead of two and the junction runs on a quarter of the rows. q and the scales are
 * the whole form's bytes; the residual stream then holds this rank's rows only, which is all the
 * next junction reads. A junction whose stream anything else reads next asks for every row (sp 2):
 * the layers the drafter taps, and the last layer's attention junction, since that layer's
 * feed-forward closes with its own all-reduce, post-norm and add over every row. Below 4 rows a
 * rank would idle (on 4x R9700, 31.7 against 18.7 us at one row); at 24-64 rows, where the pair
 * runs, the split form lost about 10% of aggregate throughput under load. */
static constexpr int64_t kArSpMinRows = 4;
static constexpr int64_t kArSpMaxRows = 16;

struct G4Junction {
    rad_op     op = 0;
    rad_op     op_ar = 0;   /* the same with the exact all-reduce of `x` in front, or 0 */
    int64_t    ar_rows = 0; /* the most rows op_ar serves: the step's at two ranks, a band at four */
    rad_op     op_sp = 0;   /* ...with the all-reduce split around it (four ranks), or 0 */
    int64_t    sp_hi = 0;   /* the most rows op_sp serves, from kArSpMinRows */
    rad_buf    x = 0, res = 0, q8 = 0, s8 = 0;
    rad_weight w = 0, wp = 0, sc = 0;
    int64_t    sw = 1;      /* the pair's scales a row (G4Linear::scale_w) */
    rad_buf    y = 0;       /* an a4 linear's input row, written in its decode band, or 0 */
    int64_t    y_hi = 0;    /* ...that band's most rows */

    /* `full_res`: something besides the next junction reads the residual stream after this one,
     * so the split form must leave it on every row. */
    int declare(RadBuilder* b, const Geom& g, rad_buf x_, rad_buf res_, rad_weight w_,
                rad_weight wp_, rad_weight sc_, const G4Linear& into, bool full_res = false) {
        x = x_; res = res_; w = w_; wp = wp_; sc = sc_; q8 = into.q8; s8 = into.s8;
        sw = into.scale_w();
        if (!into.pair() || into.shared_in || !q8 || !s8 || !w || (sc && !wp) || ((wp || sc) && !res))
            return RAD_E_INVAL;
        if (into.a4) {
            y = into.in;
            y_hi = into.a4_split;
            if (!y) return RAD_E_INVAL;
        }
        const bool grp = into.grouped();
        const char* rq  = grp ? "rmsnorm_quant_i8g" : "rmsnorm_quant_i8";
        const char* arq = grp ? "ar_rmsnorm_quant_i8g" : "ar_rmsnorm_quant_i8";
        const RadParam p[] = { RAD_RANGE("M", 1, g.max_tok), RAD_INT("n", g.n_embd),
                               RAD_F64("eps", g.eps), RAD_STR("dtype", g.dtype),
                               RAD_F64("wadd", g.wadd) };
        const rad_weight ws[3] = { w, wp, sc };
        const int nw = sc ? 3 : (wp ? 2 : 1);
        /* Not declared by any loaded library (CPU-only) or not resolved: the caller keeps the
         * unfused chain. */
        if (rad_op_declared(b, rq))
            op = rad_decl_op(b, rq, p, (int)(sizeof p / sizeof p[0]), ws, nw);
        if (!op) return RAD_OK;
        const rad_buf rd[2] = { x, res };
        rad_buf wr[4] = { q8, s8, 0, 0 };
        int nwr = 2;
        if (res) wr[nwr++] = res;
        if (y)   wr[nwr++] = y;
        rad_op_reads (b, op, rd, res ? 2 : 1);
        rad_op_writes(b, op, wr, nwr);
        /* With the all-reduce in front, at two or four ranks on the exact wire: `x` is then a
         * rank's partial sum of a column-sharded linear. With the lossy wire allowed, the
         * standalone all-reduce is kept, since it may choose that wire. At four ranks the fold
         * serves steps of up to kAr4FoldRows rows; the i8a8 grid has no four-rank fold, so there the
         * standalone all-reduce stays. */
        const bool four = g.world == 4;
        const int64_t hi = four ? std::min<int64_t>(kAr4FoldRows, g.max_tok) : g.max_tok;
        if (res && g.wire_exact && (g.world == 2 || (four && !grp)) && hi >= 1 &&
            rad_op_declared(b, arq)) {
            const RadParam pa[] = { RAD_RANGE("M", 1, hi), RAD_INT("n", g.n_embd),
                                    RAD_F64("eps", g.eps), RAD_INT("world_size", g.world),
                                    RAD_STR("dtype", g.dtype), RAD_F64("wadd", g.wadd) };
            op_ar = rad_decl_op(b, arq, pa, (int)(sizeof pa / sizeof pa[0]), ws, nw);
            if (op_ar) {
                const rad_buf wa[5] = { x, q8, s8, res, y };
                rad_op_reads (b, op_ar, rd, 2);
                rad_op_writes(b, op_ar, wa, y ? 5 : 4);
                ar_rows = hi;
            }
            /* The split form from kArSpMinRows to kArSpMaxRows rows. It needs the post-norm, as
             * every trunk junction past the first has; `x` is declared written, as the fold's.
             * Not at quant_act_i8g's grid, whose fold has no split form. */
            const int64_t top = std::min<int64_t>(g.max_tok, kArSpMaxRows);
            if (op_ar && four && wp && !grp && top >= kArSpMinRows) {
                const RadParam ps[] = { RAD_RANGE("M", 1, top), RAD_INT("n", g.n_embd),
                                        RAD_F64("eps", g.eps), RAD_INT("world_size", g.world),
                                        RAD_STR("dtype", g.dtype), RAD_F64("wadd", g.wadd),
                                        RAD_INT("sp", full_res ? 2 : 1) };
                op_sp = rad_decl_op(b, "ar_rmsnorm_quant_i8", ps, (int)(sizeof ps / sizeof ps[0]),
                                    ws, nw);
                if (op_sp) {
                    const rad_buf wa[4] = { x, q8, s8, res };
                    rad_op_reads (b, op_sp, rd, 2);
                    rad_op_writes(b, op_sp, wa, 4);
                    sp_hi = top;
                }
            }
        }
        return RAD_OK;
    }
    /* The most rows a step may have for step(..., true): the fold's band, and the split form's. */
    int64_t ar_top() const { return op_sp ? std::max(ar_rows, sp_hi) : ar_rows; }
    void step(RadCtx* c, int64_t T, bool with_ar = false) const {
        const rad_op o = !with_ar ? op : (op_sp && T >= kArSpMinRows && T <= sp_hi) ? op_sp : op_ar;
        RAD_ISSUE_N(c, o, T, brows(x, T), res ? brows(res, T) : RAD_NONE, RAD_W(w),
                    brows(q8, T), brows(s8, T), y && T <= y_hi ? brows(y, T) : RAD_NONE,
                    wp ? RAD_W(wp) : RAD_NONE, sc ? RAD_W(sc) : RAD_NONE);
    }
    /* Rows [r0, r0 + n), without the all-reduce: a slice of the prefill overlap, whose reduction
     * rode the second lane. A slice is above every decode band, so no bf16 row. */
    void step_rows(RadCtx* c, int64_t E, int64_t r0, int64_t n) const {
        RAD_ISSUE_N(c, op, n, brow_slice(x, r0, n, E), res ? brow_slice(res, r0, n, E) : RAD_NONE,
                    RAD_W(w), brow_slice(q8, r0, n, E), brow_slice(s8, r0, n, sw), RAD_NONE,
                    wp ? RAD_W(wp) : RAD_NONE, sc ? RAD_W(sc) : RAD_NONE);
    }
};

/* ==================================================================== the assistant head
 *
 * Gemma 4's draft head, the "assistant" (Gemma4AssistantForCausalLM), merged under `draft.` by
 * `rad-convert --draft-model <gemma-4-*-it-assistant>`. From the checkpoint and three references:
 * transformers' modeling_gemma4_assistant.py with its candidate generator, vLLM's gemma4_mtp.py
 * with spec_decode/gemma4.py, and llama.cpp's gemma4-assistant.cpp:
 *
 *     x  = pre_projection( concat( E_trunk[tok] * sqrt(n_trunk), h_trunk ) )        2*n_trunk -> n
 *     x  = the head's layers over x (31B: sliding, sliding, sliding, full)
 *     hd = norm(x)
 *     logits = lm_head(hd)       the head's own table, tied to its embed_tokens; no soft-cap
 *     h' = post_projection(hd)                                                       n -> n_trunk
 *
 * `h_trunk` is the trunk's final-normed hidden state (the trunk lm_head's input) and `E_trunk` the
 * trunk's embedding table, scaled as the trunk scales it. The head's own embed_tokens serves only
 * as its lm_head (vLLM uses the trunk's table on the input side). The concatenation is embedding
 * first, then hidden state; all three references agree.
 *
 * A head layer is a trunk layer without key and value: q_proj, the per-head q norm, its class's
 * rotary, attention over the trunk's cache at scale 1, o_proj, the same four plain-gain norms, the
 * GELU feed-forward and the per-layer scalar. Each layer reads the last trunk layer of its class
 * (58 and 59 on the 31B; vLLM's _setup_gemma4_kv_sharing), so the head's q heads and the trunk's
 * kv heads must share geometry, which declare checks.
 *
 * The head keeps no cache of its own (rad_drafter_shared_kv): no history pass, one row per
 * drafting sequence, every round at the committed position over the committed context. Round 1
 * embeds the token the trunk chose and continues from the trunk's hidden state; round r embeds
 * round r-1's proposal and continues from its h'. Those two are the only path from one round to
 * the next, by design of the head.
 *
 * Tensor-parallel split as the trunk's: q heads row-sharded, so each rank's queries meet its share
 * of the trunk's kv heads; o_proj and the feed-forward down projection column-sharded, each
 * followed by an all-reduce before its post-norm. The two projections and every norm are
 * replicated, since they read and write the replicated stream. The lm_head is vocab-sharded like
 * the trunk's and goes through the same sampler chain, greedy. */
/* Where the head's rows sit for the rotary, relative to the committed position
 * (rad_drafter_shared_kv), and the depth `--num-speculative-tokens auto` takes. */
static constexpr int kHeadPosOffset = 0;
static constexpr int kHeadDepth     = 3;

using Gemma4Head = Gemma4HeadT<G4Linear>;
static bool has_assistant(const RadModelMeta* m) { return g4_has_assistant(m); }

/* The prefill overlap's smallest slice (trunk_overlap). It is above every row band the sliced
 * kernels have, with room to spare: the int8 GEMMs' skinny band (64) and r4d_act_threads' last
 * width change at these widths (120 rows), which fixes the norms' and the quantisers'
 * sum-of-squares partition. And it is large enough that a slice's reduction is worth a second
 * lane. */
static constexpr int64_t kOverlapRows = 512;
/* ...and above an a4 linear's decode band, so a slice always reads the int8 pair a junction's
 * slice writes (G4Linear::gemm_rows, G4Junction::step_rows). */
static_assert(kOverlapRows > G4Linear::kA4Split, "a prefill slice inside an a4 decode band");

struct Layer {
    bool       global = false;
    Gemma4Attn attn{};
    Gemma4Mlp  mlp{};
    rad_weight w_scalar = 0;   /* the per-layer [1] residual scalar, `cur = cur * scalar` */
    rad_op     op_scale = 0;
    /* Per-layer embeddings (Gemma 4 E2B/E4B), after the feed-forward's residual add and before the
     * scalar: x += norm(proj(gelu(gate(x)) * pli[l])). `ple_post` is the norm's gain. */
    G4Linear   ln_pg{}, ln_pp{};
    rad_weight w_ple_post = 0;
    rad_op     op_ple_act = 0, op_ple_post = 0, op_ple_add = 0;
    /* The fused junctions (see "Residual junctions" above): attention -> this layer's
     * feed-forward, and this layer's feed-forward -> the next layer's attention, scalar included.
     * The last layer has no j_ma: its stream goes to the final norm, which feeds the lm_head, not
     * a quantiser. */
    G4Junction j_am{}, j_ma{};
    /* the DFlash drafter's tap: this layer's output into its column slice of `dflash_src` */
    rad_op     op_tap = 0;
    /* per-layer control vector (projection or additive steering), declared when ctx->cvec is set */
    HcProject  proj{};
    /* The prefill overlap's reductions (trunk_overlap): attn.op_ar and mlp.op_ar at `overlap` 1,
     * the narrow launch that leaves the CUs to the other slice's compute; 0 where not declared. */
    rad_op     op_ar_att_ov = 0, op_ar_ff_ov = 0;
};

/* The prefill overlap's attention per slice (trunk_overlap): slice A's context end, one
 * kv_len_trim a KV group the attention reads. */
struct SliceTrim {
    rad_kvgroup kv = 0;
    rad_op      op = 0;
    rad_buf     used = 0;   /* [max_seqs] int32 */
};

struct Model {
    Names      nm{""};
    Geom       g{};
    ClassGeom  cs{};   /* sliding class */
    ClassGeom  cg{};   /* global class  */
    int64_t    n_main = 0;

    rad_kvgroup kv_s = 0, kv_g = 0;

    rad_buf b_x = 0, b_h = 0, b_hout = 0, b_logits = 0, b_proj_on = 0;
    rad_buf b_qs = 0, b_ks = 0, b_vs = 0, b_attns = 0;   /* sliding rows */
    rad_buf b_qg = 0, b_kg = 0, b_vg = 0, b_atting = 0;  /* global rows  */
    rad_buf b_qkvs = 0, b_qkvg = 0;   /* the fused projections' rows, where a layer has one */
    rad_buf b_gu = 0, b_ffn = 0;
    /* ...and the double-wide layers' own pair, since a GEMM reads its activation packed (a narrow
     * layer in the wide buffer would read a padded row). Declared only for use_double_wide_mlp. */
    rad_buf b_gu_w = 0, b_ffn_w = 0;

    rad_weight w_tok = 0, w_out = 0, w_lm = 0;
    rad_op op_embed = 0, op_embed_ar = 0, op_final = 0, op_gather = 0, op_logits = 0, op_cap = 0;

    /* Per-layer embeddings (hidden_size_per_layer_input > 0): the token-identity table
     * (embed_tokens_per_layer, n_layer x n_ple wide), the context projection of the scaled
     * embedding and its per-(token, layer) norm, combined into `b_ple` [max_tok, n_layer * n_ple]
     * that every layer reads its slice of. At two ranks the table is vocab-sharded like the token
     * table, and its lookup is reduced the same way (op_ple_ar). The rest of the branch is
     * replicated, so no layer reduces it. */
    int64_t    n_ple = 0;
    rad_weight w_ple_tok = 0, w_ple_norm = 0;
    G4Linear   ln_ple_proj{};
    rad_buf    b_ple = 0, b_ple_tok = 0, b_pg = 0;
    rad_op     op_ple_tok = 0, op_ple_ar = 0, op_ple_norm = 0, op_ple_add = 0;
    /* An image's placeholder positions take the token-identity row of pad_token_id, as the
     * reference looks them up (Gemma4Model.forward: llm_input_ids = pad where multimodal): that row
     * times sqrt(n_ple), made as fill(sqrt(n_ple)) * the row, scattered over the image rows. */
    rad_weight w_ple_pad = 0;
    rad_buf    b_ple_pad = 0;
    rad_op     op_ple_pfill = 0, op_ple_pmul = 0, op_ple_pscat = 0;

    std::vector<Layer> layers;

    /* The assistant head, declared only when the container carries one and the deployment
     * speculates (`max_spec` > 0). */
    Gemma4Head head{};
    bool       have_head = false;

    /* The vision tower and the audio encoder, each declared when the container carries it and
     * the deployment serves that medium; `op_mm` writes their rows over the placeholders'
     * embeddings. */
    Gemma4Vision vis{};
    Gemma4Audio  aud{};
    Gemma4UnifiedVision uvis{};   /* the 12B's embedders, in place of the tower and encoder */
    Gemma4UnifiedAudio  uaud{};
    rad_op       op_mm = 0;
    /* A picture's or video frame's placeholders attend to each other both ways
     * (use_bidirectional_attention "vision"): every sliding layer attends a run's rows again
     * (Gemma4Attn::op_bidi), and the encoder says so (RadEncoderDecl::bidirectional). */
    bool         bidi = false;

    G4Junction j0{};       /* the first block's entry: norm + quantiser of the embedding stream */
    rad_op     op_last_j = 0; /* last layer FFN ar+post+add+scalar + final norm (TP2), or 0 */
    bool       fuse = false;
    bool       fuse_ar = false;   /* every junction also carries the all-reduce in front of it */
    int64_t    ar_rows = 0;       /* ...in a step of at most this many rows (G4Junction::ar_rows) */
    /* A prefill step of 2 * kOverlapRows rows or more runs as two slices, each slice's
     * all-reduces on the second lane beside the other's compute (trunk_overlap). Set at declare. */
    bool       overlap = false;

    /* z-lab's DFlash drafter (arch/common/rad_block_dflash1.h), declared only when the container
     * carries one and the deployment speculates: the trunk layers it taps, the [max_tok, taps x
     * n_embd] plane the taps fill, the block and its own KV group. */
    enum { MAX_TAPS = Dflash1::MAX_TAPS };
    int             n_taps = 0;
    int             tap_layer[MAX_TAPS] = {};
    rad_buf         b_dfsrc = 0;
    Dflash1 df{};
    rad_kvgroup     kv_draft = 0;
    bool            have_df = false;
    /* Or a DFlash2 drafter (arch/common/rad_block_dflash2.h): RedHatAI's speculators-format one
     * for the 31B. Same taps and plane; its own block, buffers and KV group. */
    Dflash2         df2{};
    Dflash2::Wire   df2w{};
    bool            have_df2 = false;
    /* Tree verification (RadBuildCtx::draft_tree): every layer's attention has its tree form, and
     * the drafter proposes trees once it has declared dflash_tree too. */
    bool            tree = false;
    /* The prefill overlap runs attention per slice: a trim a KV group (sliding, global). */
    SliceTrim       trim[2]{};
    int             n_trim = 0;
    bool            slice_attn = false;
};

static Model g_model[MAX_SLOTS];

/* A DFlash2 drafter's config key, from vLLM's speculators layout (the speculator's keys at the
 * top of `draft.`) or z-lab's (under `draft.dflash_config.`), whichever the checkpoint has. */
static int declare_dflash2(RadBuilder* b, const RadModelMeta* meta, const RadBuildCtx* ctx,
                           Model& m) {
    Dflash2MetaOpts o{};
    o.tag                  = "gemma4 DFlash2";
    o.log_prefix           = "radiance: gemma4";
    o.ck_head              = "model.language_model.embed_tokens.weight";
    o.base_layer           = (int)m.n_main;
    o.n_taps               = m.n_taps;
    o.prefetch             = ctx->weight_prefetch_off ? 0 : gemma4::kPrefetchBytes;
    o.trained_blk          = rad::arch::dflash_block(meta);
    o.src_buf              = m.b_dfsrc;
    o.tok_embd             = m.w_tok;
    o.check_embd           = true;
    o.speculators          = true;
    o.short_half_on_tree16 = true;
    o.tree                 = &m.tree;
    RAD_ARCH_TRY(declare_dflash2_from_meta(b, m.nm, meta, ctx, m.g, o, &m.df2, &m.df2w, &m.kv_draft));
    m.have_df2 = true;
    return RAD_OK;
}

static int declare(RadBuilder* b, const RadModelMeta* meta, const RadBuildCtx* ctx) {
    if (!b || !meta || !ctx) return RAD_E_INVAL;
    if (ctx->rank < 0 || ctx->rank >= MAX_RANKS || rad_build_slot(ctx) >= MAX_SLOTS)
        return RAD_E_INVAL;

    Model& m = g_model[rad_build_slot(ctx)];
    m = Model{};
    m.nm = Names(ctx->scope);
    RAD_ARCH_TRY(geom_from(m.g, meta, ctx, "bf16", RAD_BF16));

    if (meta->n_expert > 0) {
        fprintf(stderr, "radiance: gemma4_bf16 refuses a checkpoint with %lld experts; that is not this arch\n",
                (long long)meta->n_expert);
        return RAD_E_UNSUPPORTED;
    }

    Geom&  g  = m.g;
    Names& nm = m.nm;

    /* ---- geometry RadModelMeta does not name. */
    /* num_global_key_value_heads may be null (Gemma 4 E2B/E4B): the global layers then take the
     * model's num_key_value_heads, as transformers' per-layer config does. */
    const int64_t kv_g_all    = meta_text_geti(meta, "num_global_key_value_heads",
                                               meta_text_geti(meta, "num_key_value_heads", 0));
    const int64_t head_g      = meta_text_geti(meta, "global_head_dim", 0);
    const int64_t sliding_win = meta_text_geti(meta, "sliding_window", 0);
    const int64_t kv_shared   = meta_text_geti(meta, "num_kv_shared_layers", 0);
    const int64_t interval    = meta_text_geti(meta, "full_attention_interval", 0);
    /* Whether the global layers read V from K (attention_k_eq_v; the 31B's do, and have no
     * v_proj). A checkpoint that does not say is refused rather than guessed. */
    const long long k_eq_v    = meta_text_geti(meta, "attention_k_eq_v", -1);
    if (k_eq_v != 0 && k_eq_v != 1) {
        fprintf(stderr, "radiance: gemma4: the config does not say whether the global layers read "
                        "V from K (attention_k_eq_v)\n");
        return RAD_E_INVAL;
    }
    const double  theta_s     = meta_text_getf(meta, "rope_parameters.sliding_attention.rope_theta", 0.0);
    const double  theta_g     = meta_text_getf(meta, "rope_parameters.full_attention.rope_theta", 0.0);
    const double  softcap     = meta_text_getf(meta, "final_logit_softcapping", 0.0);
    double        prf         = meta_text_getf(meta, "rope_parameters.full_attention.partial_rotary_factor", -1.0);

    if (head_g <= 0 || kv_g_all <= 0) {
        fprintf(stderr, "radiance: gemma4: global_head_dim %lld / num_global_key_value_heads %lld; both required\n",
                (long long)head_g, (long long)kv_g_all);
        return RAD_E_INVAL;
    }
    if (head_g & 1) { fprintf(stderr, "radiance: gemma4: global head_dim %lld is odd\n", (long long)head_g); return RAD_E_INVAL; }
    if (!(theta_s > 0.0) || !(theta_g > 0.0)) {
        fprintf(stderr, "radiance: gemma4: both rope_parameters...rope_theta are required\n");
        return RAD_E_INVAL;
    }
    if (!(softcap > 0.0)) { fprintf(stderr, "radiance: gemma4: final_logit_softcapping is required\n"); return RAD_E_INVAL; }
    if (kv_shared < 0) { fprintf(stderr, "radiance: gemma4: num_kv_shared_layers %lld is negative\n", (long long)kv_shared); return RAD_E_INVAL; }
    if (kv_shared >= g.n_layer) {
        fprintf(stderr, "radiance: gemma4: num_kv_shared_layers %lld leaves no layer with a cache of "
                        "its own (%lld layers)\n", (long long)kv_shared, (long long)g.n_layer);
        return RAD_E_INVAL;
    }
    if (sliding_win <= 0) { fprintf(stderr, "radiance: gemma4: sliding_window %lld is required\n", (long long)sliding_win); return RAD_E_INVAL; }
    m.n_ple = meta_text_geti(meta, "hidden_size_per_layer_input", 0);
    if (m.n_ple < 0) { fprintf(stderr, "radiance: gemma4: hidden_size_per_layer_input %lld is negative\n", (long long)m.n_ple); return RAD_E_INVAL; }
    if (m.n_ple > 0) {
        const int64_t v_ple = meta_text_geti(meta, "vocab_size_per_layer_input", g.n_vocab_all);
        if (v_ple != g.n_vocab_all) {
            fprintf(stderr, "radiance: gemma4: vocab_size_per_layer_input %lld differs from the "
                            "vocabulary (%lld)\n", (long long)v_ple, (long long)g.n_vocab_all);
            return RAD_E_UNSUPPORTED;
        }
    }
    if (!(prf > 0.0)) prf = 1.0;
    const int64_t n_rot_g = (int64_t)(head_g * prf + 0.5);
    if (n_rot_g <= 0 || n_rot_g > head_g || (n_rot_g & 1)) {
        fprintf(stderr, "radiance: gemma4: global rotary width %lld out of range for head_dim %lld\n",
                (long long)n_rot_g, (long long)head_g);
        return RAD_E_INVAL;
    }

    /* The global class's KV heads, replicated like the sliding class's when there are fewer than
     * ranks (geom_from): each rank keeps one, at row kv_off_g. */
    int64_t kv_g = 0, kv_off_g = 0;
    if (g.world > kv_g_all) {
        if (g.world % kv_g_all) {
            fprintf(stderr, "radiance: gemma4: %d ranks cannot replicate %lld global KV heads; the "
                            "world must be a multiple of the KV head count\n",
                    g.world, (long long)kv_g_all);
            return RAD_E_INVAL;
        }
        kv_g = 1;
        kv_off_g = (int64_t)(g.rank / (g.world / kv_g_all)) * head_g;
    } else if (divide_or_fail(kv_g_all, g.world, "num_global_key_value_heads", &kv_g) < 0) {
        return RAD_E_INVAL;
    }

    /* Plain RMSNorm, x_hat * w, on every norm including the post-projection ones. Unlike
     * Gemma 2/3, Gemma 4 does not use the (1 + w) form: vLLM's stock RMSNorm, HF's Gemma4RMSNorm
     * (weight init 1.0) and llama.cpp's LLM_NORM_RMS all multiply by the weight alone. */
    g.wadd    = 0.0f;
    g.wadd_qk = 0.0f;
    const float final_wadd = 0.0f;

    m.n_main = g.n_layer;
    std::vector<int> is_global;
    RAD_ARCH_TRY(g4_schedule(meta, g.n_layer, interval, is_global));
    int n_global = 0;
    for (int v : is_global) n_global += v;

    /* KV sharing: from layer n_layer - num_kv_shared_layers on, a layer keeps no cache and reads the
     * last earlier non-shared layer of its own class (transformers' store_full_length_kv; E4B:
     * sliding layers read 22, full layers 23). kv_src[l] is that layer, or -1 for an own cache. */
    const int64_t first_shared = g.n_layer - kv_shared;
    std::vector<int> kv_src((size_t)g.n_layer, -1);
    if (kv_shared > 0) {
        int last_s = -1, last_f = -1;
        for (int64_t l = 0; l < first_shared; ++l) (is_global[(size_t)l] ? last_f : last_s) = (int)l;
        for (int64_t l = first_shared; l < g.n_layer; ++l) {
            const int src = is_global[(size_t)l] ? last_f : last_s;
            if (src < 0) {
                fprintf(stderr, "radiance: gemma4: KV-shared layer %lld is %s and no earlier layer of "
                                "that class keeps a cache\n", (long long)l,
                        is_global[(size_t)l] ? "full" : "sliding");
                return RAD_E_INVAL;
            }
            kv_src[(size_t)l] = src;
        }
    }

    /* A double-wide MLP (use_double_wide_mlp, Gemma 4 E2B): the layers from first_shared on have
     * 2 * intermediate_size, as transformers' Gemma4TextMLP builds them (`use_double_wide_mlp and
     * is_kv_shared_layer`). Each layer declares its own weights and op widths, and the two widths
     * keep a pair of activation buffers each (b_gu_w). */
    const bool wide_mlp = meta_text_getb(meta, "use_double_wide_mlp", false) && kv_shared > 0;
    const int64_t n_ff_wide = 2 * g.n_ff;

    /* The sliding class comes from geom_from (head_dim 256, 16 kv heads, full rotation, theta_s);
     * the global class is built from the container header. */
    m.cs.n_head = g.n_head;      m.cs.n_head_kv = g.n_head_kv; m.cs.head_dim = g.head_dim;
    m.cs.n_rot  = g.head_dim;    m.cs.window = sliding_win;    m.cs.theta = theta_s;
    m.cs.scale  = g.rope_scale;  m.cs.head_ladder = false;     m.cs.has_v = true;
    m.cg.n_head = g.n_head;      m.cg.n_head_kv = kv_g;        m.cg.head_dim = head_g;
    m.cg.n_rot  = n_rot_g;       m.cg.window = 0;              m.cg.theta = theta_g;
    m.cg.scale  = g.rope_scale;  m.cg.head_ladder = true;      m.cg.has_v = k_eq_v == 0;
    m.cs.kv_rep = g.world > g.n_head_kv_all;  m.cs.kv_off = g.kv_off;
    m.cs.n_head_kv_all = g.n_head_kv_all;
    m.cg.kv_rep = g.world > kv_g_all;         m.cg.kv_off = kv_off_g;
    m.cg.n_head_kv_all = kv_g_all;

    /* ---- the two KV groups. */
    const uint32_t kvdt = rad_kv_cache_dtype(ctx, RAD_BF16);
    RadKVGroupDecl sd{};
    sd.kind = RAD_KV_WINDOW;  sd.dtype = kvdt;  sd.window = sliding_win;
    sd.n_head_kv = g.n_head_kv;  sd.head_dim = g.head_dim;
    m.kv_s = rad_decl_kv_group(b, nm.f("kv_sliding"), &sd);
    RadKVGroupDecl gd{};
    gd.kind = RAD_KV_FULL;    gd.dtype = kvdt;  gd.window = 0;
    gd.n_head_kv = kv_g;      gd.head_dim = head_g;
    m.kv_g = rad_decl_kv_group(b, nm.f("kv_global"), &gd);
    g.kv_dtype = rad_dtype_name(kvdt);
    if (m.kv_s == 0 || m.kv_g == 0) { fprintf(stderr, "radiance: gemma4: a KV group failed to declare\n"); return RAD_E_INVAL; }

    /* ---- buffers. The two classes have different row widths, so they keep their own rows. */
    m.b_x  = decl_b(b, nm.f("x"), g.act_dtype, {g.max_tok, g.n_embd});
    m.b_proj_on = HcProject::declare_mask(b, nm.f("projection_on"), g, ctx->cvec);
    const rad_buf row_gates = HcProject::declare_row_gates(b, nm.f("cvec_row_gates"), g, ctx->cvec);
    m.b_h  = decl_b(b, nm.f("h"), g.act_dtype, {g.max_tok, g.n_embd});
    m.b_qs    = decl_b(b, nm.f("attn_qs"),   g.act_dtype, {g.max_tok, m.cs.q_dim()});
    m.b_ks    = decl_b(b, nm.f("attn_ks"),   g.act_dtype, {g.max_tok, m.cs.kv_dim()});
    m.b_vs    = decl_b(b, nm.f("attn_vs"),   g.act_dtype, {g.max_tok, m.cs.kv_dim()});
    m.b_attns = decl_b(b, nm.f("attn_outs"), g.act_dtype, {g.max_tok, m.cs.q_dim()});
    m.b_qg    = decl_b(b, nm.f("attn_qg"),    g.act_dtype, {g.max_tok, m.cg.q_dim()});
    m.b_kg    = decl_b(b, nm.f("attn_kg"),    g.act_dtype, {g.max_tok, m.cg.kv_dim()});
    m.b_vg    = decl_b(b, nm.f("attn_vg"),    g.act_dtype, {g.max_tok, m.cg.kv_dim()});
    m.b_atting= decl_b(b, nm.f("attn_outg"),  g.act_dtype, {g.max_tok, m.cg.q_dim()});
    m.b_gu   = decl_b(b, nm.f("gate_up"), g.act_dtype, {g.max_tok, 2 * g.n_ff});
    m.b_ffn  = decl_b(b, nm.f("ffn"),     g.act_dtype, {g.max_tok, g.n_ff});
    if (wide_mlp) {
        m.b_gu_w  = decl_b(b, nm.f("gate_up_wide"), g.act_dtype, {g.max_tok, 2 * n_ff_wide});
        m.b_ffn_w = decl_b(b, nm.f("ffn_wide"),     g.act_dtype, {g.max_tok, n_ff_wide});
        if (!m.b_gu_w || !m.b_ffn_w) return RAD_E_INVAL;
    }
    m.b_hout = decl_b(b, nm.f("h_out"),   g.act_dtype, {g.max_logit_rows, g.n_embd});
    m.b_logits = decl_b(b, nm.f("logits"), RAD_F32,     {g.max_logit_rows, g.n_vocab});
    RAD_ARCH_TRY(rad_declare_logits(b, m.b_logits));

    /* ---- the DFlash drafter's taps, declared when the container carries z-lab's drafter and this
     * serve speculates. The plane is declared here and written by an op declared inside each layer
     * it taps, because the buffer planner's liveness is declaration order (the tap below). */
    {
        const int n = rad::arch::dflash_kind(meta) == 2
            ? gemma4::dflash2_taps(meta, ctx, g.n_layer, m.tap_layer, Model::MAX_TAPS)
            : Dflash1::taps(meta, ctx, g.n_layer, m.tap_layer, Model::MAX_TAPS);
        if (n < 0) return n;
        m.n_taps = n;
        if (n > 0)
            m.b_dfsrc = decl_b(b, nm.f("dflash_src"), g.act_dtype,
                               {g.max_tok, (int64_t)n * g.n_embd});
    }

    /* ---- the vocabulary edges. Gemma 4 ties the head to the embedding. */
    const bool gguf = rad_meta_geti(meta, "gguf_source", 0) != 0;
    const char* pre = "model.language_model.layers";
    RAD_ARCH_TRY(map_copy(b, nm.f("token_embd.weight"),
                          gguf ? nm.ckpt("token_embd.weight")
                               : nm.ckpt("model.language_model.embed_tokens.weight")));
    RAD_ARCH_TRY(map_copy(b, nm.f("output_norm.weight"),
                          gguf ? nm.ckpt("output_norm.weight")
                               : nm.ckpt("model.language_model.norm.weight")));
    RAD_ARCH_TRY(map_copy_alt(b, nm.f("output.weight"),
                              gguf ? nm.ckpt("output.weight") : nm.ckpt("lm_head.weight"),
                              gguf ? nm.ckpt("token_embd.weight")
                                   : nm.ckpt("model.language_model.embed_tokens.weight")));
    const char* tok_ggml = nullptr;
    const char* head_ggml = nullptr;
    m.w_tok = decl_w_ggml_or(b, nm.f("token_embd.weight"), RAD_BF16, {g.n_vocab, g.n_embd},
                             RAD_ACCESS_VOCAB, RAD_SHARD_ROW, grp_model(), &tok_ggml);
    /* bf16, not f32: the model group is pinned to the mapped tier (token_embd's embed_lookup is
     * host-only), and a widened output_norm could not be served from the mapping. */
    m.w_out = decl_w(b, nm.f("output_norm.weight"), RAD_BF16, {g.n_embd},
                      RAD_ACCESS_PER_TOKEN, RAD_SHARD_NONE, grp_model());
    /* Declared at its codes' dtype, like the assistant head's lm_head: bf16 as shipped, or int8 /
     * block fp8 / GGML where a recipe or GGUF makes it so, selecting the matching logits_gemm
     * kernel. It is the trunk's largest single read at decode (n_vocab x n_embd per rank). */
    m.w_lm  = decl_w_ggml_or(b, nm.f("output.weight"),
                             weight_codes_dtype(b, nm.f("output.weight"), RAD_BF16),
                             {g.n_vocab, g.n_embd}, RAD_ACCESS_VOCAB, RAD_SHARD_ROW,
                             grp_model(), &head_ggml);

    /* The embedding is scaled by sqrt(n_embd) at the lookup, not in the table (as in llama.cpp's
     * build_inp_embd and HF's ScaledWordEmbedding), so the plain table stays tied to the head.
     * Without it the token signal in the residual stream would be ~73x too small. The scale is
     * sqrt(n_embd) rounded to bf16, as the reference multiplies by it (gemma4::embed_scale: 73.5
     * at 5376, not 73.32). The first norm hides the difference but the residual stream does not,
     * and the DFlash drafter was trained on the reference's hidden states. */
    m.op_embed = decl_embed_ggml_or(b, g.max_tok, g.n_embd, g.n_vocab, g.vocab_off, g.dtype,
                                    m.w_tok, tok_ggml, m.b_x, gemma4::embed_scale(g.n_embd));
    if (g.world > 1)
        m.op_embed_ar = decl_all_reduce_exact(b, g, m.b_x);
    /* Media rows (an image's or an audio clip's) overwrite their placeholders' embeddings after
     * the lookup and before its all-reduce (RadBatch::mm_embd: rank 0 holds the rows, every other
     * rank zeros). The reference scales token embeddings by sqrt(n_embd) and scatters the media
     * features in unscaled. */
    if (((Gemma4Vision::present(meta) || Gemma4UnifiedVision::present(meta)) &&
         ctx->max_enc_patches > 0) ||
        ((Gemma4Audio::present(meta) || Gemma4UnifiedAudio::present(meta)) &&
         ctx->max_audio_frames > 0))
        m.op_mm = rw(b, RAD_OP(b, "scatter_rows",
                               RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok), RAD_INT("n", g.n_embd),
                                          RAD_STR("dtype", "bf16")),
                               RAD_NOWEIGHTS),
                     {m.b_x}, {m.b_x});

    /* ---- per-layer embeddings (transformers' get_per_layer_inputs / project_per_layer_inputs):
     *   tok = embed_tokens_per_layer[id] * sqrt(n_ple)                      (bf16, sqrt(256) = 16)
     *   ctx = rmsnorm( (e @ W_proj^T) * n_embd^-0.5 ) per (token, layer)   over n_ple, gain w_norm
     *   pli = (ctx + tok) * 2^-0.5
     * `e` is the scaled embedding (after any image rows are scattered in). The projection's scale
     * is folded into the norm's eps, as embgemma2 does: rmsnorm(s x, eps) = rmsnorm(x, eps / s^2),
     * so no bf16 rounding of s x. The table is read a row a token, so the placement puts it in the
     * pinned host pool by default (--embedding-placement ram), off the card. */
    if (m.n_ple > 0) {
        const int64_t P = g.n_layer * m.n_ple;
        RAD_ARCH_TRY(map_copy(b, nm.f("ple_token_embd.weight"),
                              nm.ckpt("model.language_model.embed_tokens_per_layer.weight")));
        RAD_ARCH_TRY(map_copy(b, nm.f("ple_proj_norm.weight"),
                              nm.ckpt("model.language_model.per_layer_projection_norm.weight")));
        m.w_ple_tok = decl_w(b, nm.f("ple_token_embd.weight"), RAD_BF16, {g.n_vocab, P},
                             RAD_ACCESS_VOCAB, RAD_SHARD_ROW, grp_model());
        m.w_ple_norm = decl_w(b, nm.f("ple_proj_norm.weight"), RAD_BF16, {m.n_ple},
                              RAD_ACCESS_PER_TOKEN, RAD_SHARD_NONE, grp_model());
        m.b_ple     = decl_b(b, nm.f("ple_in"),  g.act_dtype, {g.max_tok, P});
        m.b_ple_tok = decl_b(b, nm.f("ple_tok"), g.act_dtype, {g.max_tok, P});
        m.b_pg      = decl_b(b, nm.f("ple_gate"), g.act_dtype, {g.max_tok, m.n_ple});
        if (!m.w_ple_tok || !m.w_ple_norm || !m.b_ple || !m.b_ple_tok || !m.b_pg) return RAD_E_INVAL;
        m.op_ple_tok = rw(b, RAD_OP(b, "embed_lookup",
                          RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok), RAD_INT("n_embd", P),
                                     RAD_INT("n_vocab", g.n_vocab), RAD_STR("dtype", g.dtype),
                                     RAD_INT("vocab_offset", g.vocab_off),
                                     RAD_F64("mult", std::sqrt((double)m.n_ple))),
                          RAD_WEIGHTS(m.w_ple_tok)),
                         {}, {m.b_ple_tok});
        /* A rank's lookup writes zeros for ids outside its vocabulary slice; the all-reduce makes
         * every row whole. */
        if (g.world > 1) {
            m.op_ple_ar = decl_all_reduce_exact(b, g, m.b_ple_tok, P, g.max_tok, g.dtype);
            if (!m.op_ple_ar) return RAD_E_INVAL;
        }
        RAD_ARCH_TRY(m.ln_ple_proj.declare(b, nm, g, nm.f("ple_model_proj"),
                                           { nm.ckpt("model.language_model.per_layer_model_projection.weight") },
                                           P, g.n_embd, RAD_SHARD_NONE, grp_model(), m.b_x, m.b_ple));
        m.op_ple_norm = rw(b, RAD_OP(b, "rmsnorm",
                           RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok * g.n_layer), RAD_INT("n", m.n_ple),
                                      RAD_F64("eps", (double)g.eps * (double)g.n_embd),
                                      RAD_F64("wadd", 0.0), RAD_STR("dtype", g.dtype)),
                           RAD_WEIGHTS(m.w_ple_norm)),
                          {m.b_ple}, {m.b_ple});
        m.op_ple_add = rw(b, RAD_OP(b, "add",
                          RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok), RAD_INT("n", P),
                                     RAD_STR("dtype", g.dtype), RAD_F64("div", std::sqrt(2.0))),
                          RAD_NOWEIGHTS),
                         {m.b_ple, m.b_ple_tok}, {m.b_ple});
        if (!m.op_ple_tok || !m.op_ple_norm || !m.op_ple_add) return RAD_E_INVAL;
        if (m.op_mm) {
            const int pad = (int)meta_text_geti(meta, "pad_token_id", 0);
            RAD_ARCH_TRY(map_slice(b, nm.f("ple_pad_row.weight"),
                                   nm.ckpt("model.language_model.embed_tokens_per_layer.weight"), pad));
            m.w_ple_pad = decl_w(b, nm.f("ple_pad_row.weight"), RAD_BF16, {P}, RAD_ACCESS_PER_TOKEN,
                                 RAD_SHARD_NONE, grp_model());
            m.b_ple_pad = decl_b(b, nm.f("ple_pad"), g.act_dtype, {g.max_tok, P});
            if (!m.w_ple_pad || !m.b_ple_pad) return RAD_E_INVAL;
            m.op_ple_pfill = rw(b, RAD_OP(b, "fill",
                                    RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok), RAD_INT("n", P),
                                               RAD_STR("dtype", g.dtype),
                                               RAD_F64("value", std::sqrt((double)m.n_ple))),
                                    RAD_NOWEIGHTS),
                                {}, {m.b_ple_pad});
            m.op_ple_pmul = rw(b, RAD_OP(b, "mul_weight",
                                   RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok), RAD_INT("n", P),
                                              RAD_STR("dtype", g.dtype), RAD_INT("scalar", 0)),
                                   RAD_WEIGHTS(m.w_ple_pad)),
                               {m.b_ple_pad}, {m.b_ple_pad});
            m.op_ple_pscat = rw(b, RAD_OP(b, "scatter_rows",
                                    RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok), RAD_INT("n", P),
                                               RAD_STR("dtype", "bf16")),
                                    RAD_NOWEIGHTS),
                                {m.b_ple_pad, m.b_ple_tok}, {m.b_ple_tok});
            if (!m.op_ple_pfill || !m.op_ple_pmul || !m.op_ple_pscat) return RAD_E_INVAL;
        }
    }

    /* ---- the layers. */
    Gemma4Attn::Wire sw{}; sw.x = m.b_x; sw.h = m.b_h; sw.q = m.b_qs; sw.k = m.b_ks; sw.v = m.b_vs;        sw.attn = m.b_attns;
    Gemma4Attn::Wire gw{}; gw.x = m.b_x; gw.h = m.b_h; gw.q = m.b_qg; gw.k = m.b_kg; gw.v = m.b_vg;        gw.attn = m.b_atting;
    Gemma4Mlp::Wire  mw{}; mw.x = m.b_x; mw.h = m.b_h; mw.gu = m.b_gu; mw.ffn = m.b_ffn;

    /* Tree verification for a DFlash2 drafter (RadBuildCtx::draft_tree, which the engine sets
     * from this plugin's probe; rad_drafter_tree): asked of every layer's attention here, before
     * the drafter, and used only if every layer has it. Not where a layer reads another layer's
     * cache (KV sharing, Gemma 4 E2B/E4B): untested there. */
    const bool tree_want = ctx->max_spec > 0 && m.n_taps > 0 && rad::arch::dflash_kind(meta) == 2 &&
                           kv_shared == 0 && ctx->draft_tree != 0;
    bool tree_all = tree_want;

    /* Pictures read both ways where the model was trained so, on the sliding layers alone: the
     * global layers stay causal (transformers' create_masks_for_vision_model, "Gemma 4 explicitly
     * disables bidirectional attention on global attention layers"; KerasHub's Gemma 4 decoder
     * block and vLLM agree). */
    const char* bidi_cfg = meta_text_gets(meta, "use_bidirectional_attention", "");
    const bool want_bidi = bidi_cfg && !std::strcmp(bidi_cfg, "vision") && ctx->max_enc_patches > 0 &&
                           (Gemma4Vision::present(meta) || Gemma4UnifiedVision::present(meta));
    m.layers.resize((size_t)m.n_main);
    for (int64_t l = 0; l < m.n_main; ++l) {
        Layer& lay = m.layers[(size_t)l];
        lay.global = (is_global[(size_t)l] == 1);
        lay.attn.want_bidi = want_bidi && !lay.global;
        const ClassGeom&        cgeo = lay.global ? m.cg : m.cs;
        const rad_kvgroup       kg   = lay.global ? m.kv_g : m.kv_s;
        const Gemma4Attn::Wire& aw   = lay.global ? gw : sw;
        /* A KV-shared layer is not bound: the group's pages hold only the layers that write. */
        if (kv_src[(size_t)l] < 0) RAD_ARCH_TRY(rad_bind_layer_kv(b, (int)l, kg));
        lay.attn.tree = tree_want;
        RAD_ARCH_TRY(lay.attn.declare(b, nm, g, (int)l, cgeo, kg, aw, pre,
                                      lay.global ? &m.b_qkvg : &m.b_qkvs, kv_src[(size_t)l]));
        if (tree_want && !lay.attn.op_attn_tree) tree_all = false;
        /* The double-wide layers write their own pair of buffers (see b_gu_w). */
        Gemma4Mlp::Wire lw = mw;
        const bool wide = wide_mlp && l >= first_shared;
        if (wide) { lw.gu = m.b_gu_w; lw.ffn = m.b_ffn_w; }
        RAD_ARCH_TRY(lay.mlp.declare(b, nm, g, (int)l, lw, pre, wide ? 2 * g.n_ff : g.n_ff));

        /* The per-layer scalar: `cur = cur * scalar`, a [1] bf16 over the residual stream. */
        RAD_ARCH_TRY(map_copy(b, nm.f("blk.%d.layer_scalar", (int)l),
                              nm.ckpt("%s.%lld.layer_scalar", pre, (long long)l)));
        lay.w_scalar = decl_w(b, nm.f("blk.%d.layer_scalar", (int)l), RAD_BF16, {1},
                              RAD_ACCESS_PER_TOKEN, RAD_SHARD_NONE, grp_layer((int)l));
        lay.op_scale = rw(b, RAD_OP(b, "scale",
                            RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok), RAD_INT("n", g.n_embd),
                                       RAD_STR("dtype", g.dtype)),
                            RAD_WEIGHTS(lay.w_scalar)),
                           {mw.x}, {mw.x});

        /* The per-layer embedding branch (transformers' Gemma4TextDecoderLayer, after the
         * feed-forward's residual add): gate n_embd -> n_ple, gelu_tanh times this layer's slice of
         * `ple_in`, projection back to n_embd into `h`, its norm, the residual add. The scalar
         * follows it. */
        if (m.n_ple > 0) {
            RAD_ARCH_TRY(lay.ln_pg.declare(b, nm, g, nm.f("blk.%d.ple_gate", (int)l),
                                           { nm.ckpt("%s.%lld.per_layer_input_gate.weight", pre, (long long)l) },
                                           m.n_ple, g.n_embd, RAD_SHARD_NONE, grp_layer((int)l),
                                           m.b_x, m.b_pg));
            RAD_ARCH_TRY(lay.ln_pp.declare(b, nm, g, nm.f("blk.%d.ple_proj", (int)l),
                                           { nm.ckpt("%s.%lld.per_layer_projection.weight", pre, (long long)l) },
                                           g.n_embd, m.n_ple, RAD_SHARD_NONE, grp_layer((int)l),
                                           m.b_pg, m.b_h));
            RAD_ARCH_TRY(map_copy(b, nm.f("blk.%d.ple_post_norm.weight", (int)l),
                                  nm.ckpt("%s.%lld.post_per_layer_input_norm.weight", pre, (long long)l)));
            lay.w_ple_post = decl_w(b, nm.f("blk.%d.ple_post_norm.weight", (int)l), RAD_BF16, {g.n_embd},
                                    RAD_ACCESS_PER_TOKEN, RAD_SHARD_NONE, grp_layer((int)l));
            lay.op_ple_act = rw(b, RAD_OP(b, "act_mul",
                                    RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok), RAD_INT("n", m.n_ple),
                                               RAD_STR("act", "gelu_tanh"), RAD_STR("dtype", g.dtype)),
                                    RAD_NOWEIGHTS),
                                {m.b_pg, m.b_ple}, {m.b_pg});
            lay.op_ple_post = rw(b, RAD_OP(b, "rmsnorm",
                                     RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok), RAD_INT("n", g.n_embd),
                                                RAD_F64("eps", g.eps), RAD_F64("wadd", g.wadd),
                                                RAD_STR("dtype", g.dtype)),
                                     RAD_WEIGHTS(lay.w_ple_post)),
                                 {m.b_h}, {m.b_h});
            lay.op_ple_add = rw(b, RAD_OP(b, "add",
                                    RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok), RAD_INT("n", g.n_embd),
                                               RAD_STR("dtype", g.dtype)),
                                    RAD_NOWEIGHTS),
                                {m.b_x, m.b_h}, {m.b_x});
            if (!lay.w_ple_post || !lay.op_ple_act || !lay.op_ple_post || !lay.op_ple_add)
                return RAD_E_INVAL;
        }

        /* Per-layer control vector, after the layer scalar (and PLE branch if present). */
        RAD_ARCH_TRY(lay.proj.declare(b, nm.f("blk.%lld.proj", (long long)l), g, l, ctx->cvec,
                                      m.b_proj_on, m.b_x, 1, 0, row_gates));

        /* The tap: a row copy of the layer's output (after the scalar, HF's hidden_states[l + 1])
         * into the column slice the tap owns. It is declared here, in the layer it is issued
         * after, because the buffer planner's liveness is declaration order. Declared after the
         * trunk, `dflash_src` would look born at its end and free to share with what every layer
         * writes: the drafts would fail while the reply stays fluent. */
        for (int t = 0; t < m.n_taps; ++t)
            if (m.tap_layer[t] == (int)l && !lay.op_tap)
                lay.op_tap = cast_op(b, g.max_tok, g.n_embd, g.dtype, g.dtype, m.b_x, m.b_dfsrc);
    }

    /* ---- the junctions, declared once every layer exists (j_ma reads the next layer's gain).
     * Used only when all resolved and every linear a junction feeds reads its int8 pair (q, k and
     * v through q's, and gate_up), at either grid: a junction writes that pair, not the bf16 norm
     * output (an a4 linear's decode band aside), so a bf16 k or v beside an int8 q would read a
     * stale buffer. Otherwise the blocks keep their own norms, quantisers, post-norms and adds. */
    if (m.n_main > 0) {
        bool ok = !m.b_proj_on;
        for (const Layer& lay : m.layers)
            ok = ok && lay.attn.reads_pair() && lay.mlp.ln_gu.pair();
        if (ok) {
            RAD_ARCH_TRY(m.j0.declare(b, g, m.b_x, 0, m.layers[0].attn.w_norm, 0, 0,
                                         m.layers[0].attn.ln_in()));
            ok = m.j0.op != 0;
            for (int64_t l = 0; ok && l < m.n_main; ++l) {
                Layer& lay = m.layers[(size_t)l];
                /* the split form's residual on every row: before the last layer's feed-forward
                 * (its own reduction, post-norm and add over every row), and where the drafter
                 * taps the stream */
                bool tapped = false;
                for (int t = 0; t < m.n_taps; ++t) tapped = tapped || m.tap_layer[t] == (int)l;
                /* every row also where the per-layer branch follows: the feed-forward then closes
                 * with its own all-reduce, post-norm and add */
                RAD_ARCH_TRY(lay.j_am.declare(b, g, m.b_h, m.b_x, lay.mlp.w_norm, lay.attn.w_post, 0,
                                              lay.mlp.ln_gu, l + 1 == m.n_main || m.n_ple > 0));
                ok = lay.j_am.op != 0;
                if (ok && l + 1 < m.n_main) {
                    const Layer& nx = m.layers[(size_t)l + 1];
                    /* With per-layer embeddings the junction closes the PLE branch instead of the
                     * feed-forward (whose post-norm and add then run apart): the branch's norm,
                     * its add, the scalar, the next norm and quantiser, in the reference's order. */
                    RAD_ARCH_TRY(lay.j_ma.declare(b, g, m.b_h, m.b_x, nx.attn.w_norm,
                                                  m.n_ple > 0 ? lay.w_ple_post : lay.mlp.w_post,
                                                  lay.w_scalar, nx.attn.ln_in(), tapped));
                    ok = lay.j_ma.op != 0;
                }
            }
        }
        m.fuse = ok;
        bool ar = ok && (g.world == 2 || g.world == 4);
        int64_t rows = g.max_tok;
        for (int64_t l = 0; ar && l < m.n_main; ++l) {
            const Layer& lay = m.layers[(size_t)l];
            ar = lay.j_am.op_ar != 0 && (l + 1 >= m.n_main || lay.j_ma.op_ar != 0);
            if (ar) rows = std::min(rows, lay.j_am.ar_top());
            if (ar && l + 1 < m.n_main) rows = std::min(rows, lay.j_ma.ar_top());
        }
        m.fuse_ar = ar;
        m.ar_rows = ar ? rows : 0;
    }

    /* ---- prefetch beside the reductions (see prefetch_beside): gate_up's first 20 MB beside the
     * attention block's all-reduce and the next layer's q|k|v's (q alone, unfused; after the last
     * layer, the lm_head's) beside the feed-forward's (gemma4::kPrefetchBytes), then down_proj's
     * first 9 MB beside the attention (gemma4::kPrefetchDownBytes). Only at more than one rank,
     * where there are reductions to sit beside, and not under --weight-prefetch off. */
    if (g.world > 1 && !ctx->weight_prefetch_off && rad_op_declared(b, "prefetch")) {
        for (size_t l = 0; l < m.layers.size(); ++l) {
            Layer& lay = m.layers[l];
            lay.attn.pf_w  = lay.mlp.ln_gu.w;
            lay.attn.op_pf = decl_prefetch(b, lay.attn.pf_w, gemma4::kPrefetchBytes);
            /* after the last layer the lm_head is the next weight streamed */
            if (l + 1 < m.layers.size()) {
                const Gemma4Attn& nx = m.layers[l + 1].attn;
                lay.mlp.pf_w = nx.fused ? nx.ln_qkv.w : nx.ln_q.w;
            } else {
                lay.mlp.pf_w = m.w_lm;
            }
            lay.mlp.op_pf = decl_prefetch(b, lay.mlp.pf_w, gemma4::kPrefetchBytes);
        }
        for (Layer& lay : m.layers) {
            lay.attn.pfd_w  = lay.mlp.ln_down.w;
            lay.attn.op_pfd = decl_prefetch(b, lay.attn.pfd_w, gemma4::kPrefetchDownBytes);
        }
    }

    /* ---- the prefill overlap (trunk_overlap). It needs a reduction to hide, every junction fused
     * (the slices issue only the fused forms), and the exact wire, the one shown to give a slice
     * the bits it gives the whole. The buffer the second lane reduces in place is taken out of the
     * arena's sharing, which the runtime asks of every buffer a second lane touches; it lives
     * across the whole trunk already. */
    /* Not with per-layer embeddings: the slices close each layer through j_ma alone, without the
     * per-layer branch. */
    m.overlap = g.world > 1 && g.wire_exact && m.fuse && m.n_ple == 0 &&
                g.max_tok >= 2 * kOverlapRows;
    for (const Layer& lay : m.layers)
        m.overlap = m.overlap && lay.attn.op_ar && lay.mlp.op_ar;
    if (m.overlap) RAD_ARCH_TRY(rad_buf_concurrent(b, m.b_h));
    /* The reductions the overlap runs on lane 1 are their own ops at `overlap` 1. Declared like
     * op_ar, they resolve to the wide launch: the exact two-shot over every word of a 512- to
     * 1024-row slice takes nb_for_shard's ceiling, 24 blocks of 1024 threads, each a whole CU
     * spinning on a peer flag for the ~1 ms the link takes -- a third of the card held away from
     * the other slice's GEMMs. At `overlap` 1 the row is ar_twoshot_4rank_exact_lane: the same
     * entry and the same fold per word (the block count moves no byte), four blocks by default
     * (tArTs4Lane). Its range starts at a slice, which is above every one-shot band. */
    if (m.overlap) {
        auto lane_ar = [&]() {
            return rw(b, RAD_OP(b, "all_reduce",
                         RAD_PARAMS(RAD_INT("world_size", g.world),
                                    RAD_RANGE("numel", kOverlapRows * g.n_embd,
                                              g.max_tok * g.n_embd),
                                    RAD_STR("dtype", g.dtype), RAD_INT("exact", g.wire_exact),
                                    RAD_INT("min_bytes", g.wire_min_bytes),
                                    RAD_INT("overlap", 1)),
                         RAD_NOWEIGHTS),
                      {m.b_h}, {m.b_h});
        };
        for (Layer& lay : m.layers) {
            lay.op_ar_att_ov = lane_ar();
            lay.op_ar_ff_ov  = lane_ar();
        }
    }
    /* ...and with attention per slice. Run whole between the slices, a layer's attention leaves
     * slice A's attention-side reduction only slice B's o_proj to hide behind, and slice B's
     * feed-forward reduction only slice A's junction and q|k|v. Per slice (A's projection,
     * prologue, attention and o_proj, then B's), each of the four reductions sits beside a whole
     * block: on 4x R9700 the exact two-shot of a 1024-row slice takes ~1.05 ms alone and ~1.4x
     * that beside card-filling compute, so the reductions want whole blocks to hide behind. Slice
     * A's attention reads its context end from kv_len_trim, one a KV group. A one-sequence step
     * only (the slices' rows are then one sequence's), with the one-launch prologue and no
     * multi-component rotary. A slice's attention rows see exactly the keys they see in the whole
     * step, so the output is the whole attention's byte for byte. */
    if (m.overlap) {
        bool ok = !g.rope_mc && rad_op_declared(b, "kv_len_trim");
        for (const Layer& lay : m.layers) ok = ok && lay.attn.slicable();
        for (const Layer& lay : m.layers) {
            if (!ok) break;
            int i = 0;
            while (i < m.n_trim && m.trim[i].kv != lay.attn.kv) ++i;
            if (i < m.n_trim) continue;
            if (m.n_trim == 2) { ok = false; break; }
            SliceTrim& t = m.trim[m.n_trim];
            t.kv = lay.attn.kv;
            t.used = decl_b(b, nm.f("slice_used_%d", m.n_trim), RAD_I32, {g.max_seqs});
            ok = t.used && rad_buf_concurrent(b, t.used) == RAD_OK;
            t.op = ok ? rw(b, RAD_OP(b, "kv_len_trim",
                                RAD_PARAMS(RAD_RANGE("trim", 1, g.max_tok),
                                           RAD_INT("max_seqs", g.max_seqs)),
                                RAD_NOWEIGHTS),
                           {}, {t.used})
                      : 0;
            ok = ok && t.op;
            ++m.n_trim;
        }
        m.slice_attn = ok && m.n_trim > 0;
    }

    /* ---- the tail: final norm, the sampled rows, the lm_head, and the soft-cap. */
    m.op_final = rw(b, RAD_OP(b, "rmsnorm",
                      RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok), RAD_INT("n", g.n_embd),
                                 RAD_F64("eps", g.eps), RAD_F64("wadd", final_wadd), RAD_STR("dtype", g.dtype)),
                      RAD_WEIGHTS(m.w_out)),
                     {m.b_x}, {m.b_h});
    if (m.fuse_ar && m.n_ple == 0 && m.n_main > 0 && g.world == 2 && g.wire_exact &&
        final_wadd == g.wadd && std::strcmp(g.dtype, "bf16") == 0 &&
        (g.n_embd % 8) == 0 && g.n_embd <= 30720 && rad_op_declared(b, "ar_sandwich_rmsnorm")) {
        const Layer& last = m.layers.back();
        const RadParam pj[] = { RAD_RANGE("M", 1, g.max_tok), RAD_INT("n", g.n_embd),
                                RAD_F64("eps", g.eps), RAD_INT("world_size", g.world),
                                RAD_STR("dtype", g.dtype), RAD_F64("wadd", g.wadd) };
        const rad_weight ws[3] = { m.w_out, last.mlp.w_post, last.w_scalar };
        m.op_last_j = rad_decl_op(b, "ar_sandwich_rmsnorm", pj, (int)(sizeof pj / sizeof pj[0]), ws, 3);
        if (m.op_last_j) {
            const rad_buf rd[2] = { m.b_h, m.b_x };
            const rad_buf wr[2] = { m.b_h, m.b_x };
            rad_op_reads (b, m.op_last_j, rd, 2);
            rad_op_writes(b, m.op_last_j, wr, 2);
        }
    }
    m.op_gather = rw(b, RAD_OP(b, "gather_rows",
                      RAD_PARAMS(RAD_RANGE("M", 1, g.max_logit_rows), RAD_INT("n", g.n_embd), RAD_STR("dtype", g.dtype)),
                      RAD_NOWEIGHTS),
                     {m.b_h}, {m.b_hout});
    m.op_logits = decl_logits_ggml_or(b, g.max_logit_rows, g.n_vocab, g.n_embd, g.dtype,
                                      m.w_lm, head_ggml, m.b_hout, m.b_logits);
    m.op_cap = rw(b, RAD_OP(b, "logit_softcap",
                      RAD_PARAMS(RAD_RANGE("M", 1, g.max_logit_rows), RAD_INT("n", g.n_vocab),
                                 RAD_F64("cap", softcap), RAD_STR("dtype", "f32")),
                      RAD_NOWEIGHTS),
                     {m.b_logits}, {m.b_logits});

    /* ---- the assistant head, when the container carries one (`rad-convert --draft-model`) and
     * the deployment speculates; otherwise its ~0.5 GB of weights stay off the card. */
    if (rad_ctx_draft_head(ctx) && has_assistant(meta)) {
        int last_s = -1, last_f = -1;
        /* the last layer of each class that keeps a cache (a KV-shared layer reads another's) */
        for (int64_t l = 0; l < m.n_main; ++l)
            if (kv_src[(size_t)l] < 0) (is_global[(size_t)l] ? last_f : last_s) = (int)l;
        RAD_ARCH_TRY(m.head.declare(b, nm, meta, g, m.cs, m.cg, m.kv_s, m.kv_g, last_s, last_f,
                                    m.n_main, m.w_tok, m.b_h, m.b_logits));
        m.have_head = true;

        /* Serial drafter: `max_spec` dependent passes, each embedding the last one's proposal,
         * through the ordinary sampler chain (proposal 0). The head has no cache of its own, so
         * the core stages every pass at the committed position. */
        RadDrafterDecl dd{};
        dd.name           = "mtp";
        dd.kind           = RAD_DRAFT_SERIAL;
        dd.depth          = ctx->max_spec;
        dd.proposal       = 0;
        dd.proposal_pitch = 1;
        dd.mask_token     = -1;
        RAD_ARCH_TRY(rad_declare_drafter(b, &dd));
        RAD_ARCH_TRY(rad_drafter_shared_kv(b, kHeadPosOffset));
    }

    /* ---- or z-lab's DFlash drafter, past the trunk's layers. It is declared last because
     * declaration order is the buffer planner's liveness. It reads the taps the trunk copied into
     * `dflash_src` and the trunk's tied table, as its embedding and, where the container holds no
     * 8-bit copy, as its head. */
    if (tree_want && !tree_all)
        rad_note(b, "DFlash2 tree: no library serves tree attention for every layer here "
                    "(attn_paged_qrow_tree / attn_paged_tree); the drafter proposes a chain");
    m.tree = tree_all;
    if (m.n_taps > 0 && rad::arch::dflash_kind(meta) == 2) {
        RAD_ARCH_TRY(declare_dflash2(b, meta, ctx, m));
    } else if (m.n_taps > 0) {
        Dflash1::Trunk t{};
        t.n_taps     = m.n_taps;
        t.escale     = gemma4::embed_scale(g.n_embd);
        t.src        = m.b_dfsrc;
        t.w_tok      = m.w_tok;
        t.tok_src    = nm.ckpt("model.language_model.embed_tokens.weight");
        t.base_layer = (int)m.n_main;
        RAD_ARCH_TRY(Dflash1::declare_drafter(b, meta, ctx, nm, g, t, &m.df, &m.kv_draft));
        m.have_df = true;
    }

    /* ---- the vision tower, its weight groups past the trunk's and the draft model's: the
     * assistant's layers and its exit, or the DFlash drafter's layers. They are counted even when
     * the draft model is not declared, so the groups do not move with max_spec. The audio
     * encoder's groups follow the tower's. */
    {
        int64_t head_groups = 0;
        if (has_assistant(meta))
            head_groups = meta_text_geti(meta, "num_hidden_layers", 0, "draft.") + 1;
        else if (rad::arch::dflash_kind(meta) == 1)
            head_groups = rad_meta_geti(meta, "draft.num_hidden_layers", 0);
        else if (rad::arch::dflash_kind(meta) == 2) {
            char k[160];
            std::snprintf(k, sizeof k, "%snum_hidden_layers", drafter_layer_prefix(meta));
            head_groups = rad_meta_geti(meta, k, 0);
        }
        m.bidi = want_bidi;
        for (const Layer& lay : m.layers) m.bidi = m.bidi && (lay.global || lay.attn.bidi_ok());
        if (want_bidi && !m.bidi)
            rad_note(b, "pictures are read causally: no kernel attends a run's rows without the "
                        "causal bound");
        m.vis.bidirectional = m.uvis.bidirectional = m.bidi;
        RAD_ARCH_TRY(m.vis.declare(b, meta, ctx, nm, g.n_embd, (int)(m.n_main + head_groups),
                                   "model.", "gemma4_bf16"));
        RAD_ARCH_TRY(m.aud.declare(b, meta, ctx, nm, g.n_embd,
                                   (int)(m.n_main + head_groups) + (int)m.vis.L.size(), "model.",
                                   "gemma4_bf16"));
        RAD_ARCH_TRY(m.uvis.declare(b, meta, ctx, nm, g.n_embd, "gemma4_bf16"));
        RAD_ARCH_TRY(m.uaud.declare(b, meta, ctx, nm, g.n_embd, "gemma4_bf16"));
    }

    rad_note(b, "rank %d/%d: %lld layers (%lld global, %lld sliding), sliding window %lld, "
                "slider %lld heads x %lld, global %lld heads x %lld, soft-capped logits",
             g.rank, g.world, (long long)g.n_layer, (long long)n_global,
             (long long)(g.n_layer - n_global), (long long)sliding_win,
              (long long)g.n_head, (long long)g.head_dim, (long long)g.n_head, (long long)head_g);
    if (kv_shared > 0) {
        int src_s = -1, src_f = -1;
        for (int64_t l = first_shared; l < g.n_layer; ++l)
            (is_global[(size_t)l] ? src_f : src_s) = kv_src[(size_t)l];
        rad_note(b, "KV sharing: layers %lld..%lld keep no cache and read the last earlier layer of "
                    "their class (sliding %d, full %d); %lld of %lld layers hold KV",
                 (long long)first_shared, (long long)(g.n_layer - 1), src_s, src_f,
                 (long long)first_shared, (long long)g.n_layer);
    }
    {
        int64_t n_fused = 0, n_row = 0, n_dec = 0, dec_hi = 0;
        for (const Layer& lay : m.layers) {
            n_fused += lay.attn.fused ? 1 : 0;
            n_row   += lay.attn.op_attn_row ? 1 : 0;
            if (lay.attn.op_attn_dec) { ++n_dec; dec_hi = lay.attn.dec_hi; }
        }
        if (n_fused)
            rad_note(b, "q, k and v as one linear (blk.*.attn_qkv) on %lld of %lld layers; attention "
                        "reads q in the row at every height on %lld, up to %lld query rows a "
                        "sequence on %lld, and copies it out above that or one row",
                     (long long)n_fused, (long long)m.layers.size(), (long long)n_row,
                     (long long)dec_hi, (long long)n_dec);
        else
            rad_note(b, "q, k and v as three linears (a container converted before attn_qkv, or "
                        "bf16 weights): convert with a recipe naming blk.*.attn_qkv.weight for one");
    }
    if (g.world > 1) {
        if (m.overlap)
            rad_note(b, "prefill overlap: a step of %lld rows or more runs as two slices, each "
                        "slice's all-reduces on a second stream beside the other's compute",
                     (long long)(2 * kOverlapRows));
        else
            rad_note(b, "prefill overlap: off (%s)",
                     !g.wire_exact ? "the lossy all-reduce wire"
                     : !m.fuse     ? "the residual junctions are not fused"
                     : m.n_ple > 0 ? "the per-layer branch is not split into slices"
                                   : "a step holds fewer than two slices");
    }
    if (m.fuse && (g.world == 2 || g.world == 4)) {
        if (!m.fuse_ar)
            rad_note(b, "residual junctions: the all-reduce in front of each issued apart");
        else if (g.world == 4 && m.layers[0].j_am.op_sp)
            rad_note(b, "residual junctions: the all-reduce in front of each folded in at steps of "
                        "%lld rows or fewer (libr4d's four-rank row: the fold to %lld rows, the "
                        "all-reduce split around the junction from %lld), issued apart above",
                     (long long)m.ar_rows, (long long)kArSpMinRows - 1, (long long)kArSpMinRows);
        else if (g.world == 4)
            rad_note(b, "residual junctions: the all-reduce in front of each folded in at steps of "
                        "%lld rows or fewer (the four-rank one-shot), issued apart above",
                     (long long)m.ar_rows);
        else
            rad_note(b, "residual junctions: the all-reduce in front of each folded in");
    }
    return RAD_OK;
}

/* ==================================================================== the prefill overlap
 *
 * A prefill step in two slices, each slice's all-reduces on the runtime's second lane (rad_lane)
 * beside the other slice's compute: arch/gemma4's trunk_overlap, on this trunk. A layer reduces
 * T x n_embd twice, after o_proj and after down_proj, both column-sharded; run whole, the
 * reductions and the compute take turns. Cut in two, a slice's reduction runs while the other
 * slice computes:
 *
 *   lane 0  o(A) o(B) . jam(A) arm(A) . jam(B) arm(B) . jma(A) qkv(A) . jma(B) qkv(B) attn o(A) ..
 *   lane 1       ar(A)       ar(B)              ar(A)              ar(B)
 *
 * Attention runs whole (the prologue, the cache write and attn_paged): it reads every row's keys,
 * and its batch bounds describe the whole step. The rest is a row at a time: the projections, the
 * junctions, the feed-forward arm and the reductions.
 *
 * The same kernels give the same bits (core/runtime/ctx.h, the second lane's rule four). Both slices
 * are at least kOverlapRows rows: above the int8 GEMMs' skinny band, whose prefill and tiled
 * kernels take each row's K in order whatever M is; above r4d_act_threads' last width change, so
 * every junction, quantiser and norm folds a row's sum of squares as the whole step's does; and the
 * exact all-reduce folds a word in fp32 in ascending rank order whatever message carries it. On
 * the exact wire only.
 *
 * One buffer carries both reductions: o_proj and down_proj both write `h`, and the junctions read
 * it. So the order below never lets lane 0 write rows of `h` lane 1 is reducing: slice A's arm
 * writes h[A] only after A's attention reduction was waited for, while lane 1 reduces h[B]. Every
 * reduction rides lane 1 behind a join from lane 0, which holds its producer; lane 0 waits for lane
 * 1 before the reduction's consumer; each wait goes in after the lane-0 work that does not need it.
 * The embedding's reduction stays on lane 0, ahead of everything lane 1 is first joined behind, so
 * the collectives keep one order on every rank. At two ranks the junctions here carry no
 * all-reduce (the reduction rode lane 1); a step that runs whole keeps the fused one. */
static int64_t split_at(const Model& m, int64_t T) {
    if (!m.overlap || T < 2 * kOverlapRows) return 0;
    return (T / 2) / 128 * 128;   /* slice A whole 128-row tiles; both slices >= kOverlapRows */
}

static void trunk_overlap(RadCtx* c, const Model& m, const RadBatch* batch, int64_t cut) {
    const int64_t T = batch->n_tok, E = m.g.n_embd;
    const int64_t a0 = 0, an = cut, b0 = cut, bn = T - cut;
    bool lanes_ok = true;
    /* An all-reduce in place over rows [r0, r0 + n) of `h`, on lane 1 behind everything lane 0
     * has issued -- its producer among it. */
    auto reduce = [&](rad_op op, int64_t r0, int64_t n) {
        lanes_ok = lanes_ok && rad_lane_join(c, 0, 1) == RAD_OK && rad_lane(c, 1) == RAD_OK;
        RAD_ISSUE_N(c, op, n * E, brow_slice(m.b_h, r0, n, E), RAD_NONE);
        lanes_ok = rad_lane(c, 0) == RAD_OK && lanes_ok;
    };
    /* Lane 0 behind every reduction issued so far. */
    auto join_back = [&] { lanes_ok = rad_lane_join(c, 1, 0) == RAD_OK && lanes_ok; };
    /* Rows [r0, r0 + n) of layer li's end, once their feed-forward reduction is in: the junction
     * into the next layer -- or the last layer's post-norm, add and scalar -- and the drafter's
     * taps of those rows. */
    auto join_ff = [&](size_t li, int64_t r0, int64_t n) {
        const Layer& y = m.layers[li];
        if (li + 1 < m.layers.size()) {
            y.j_ma.step_rows(c, E, r0, n);
        } else {
            y.mlp.tail(c, r0, n);
            RAD_ISSUE_N(c, y.op_scale, n, brow_slice(m.b_x, r0, n, E), RAD_W(y.w_scalar),
                        brow_slice(m.b_x, r0, n, E));
        }
        for (int t = 0; t < m.n_taps && y.op_tap; ++t)
            if (m.tap_layer[t] == (int)li)
                RAD_ISSUE_N(c, y.op_tap, n, brow_slice(m.b_x, r0, n, E),
                            bcol_at(m.b_dfsrc, r0, (int64_t)m.n_taps * E, (int64_t)t * E, E, n));
    };

    m.j0.step(c, T);
    const size_t L = m.layers.size();
    if (m.slice_attn && batch->n_seq == 1 && batch->n_bidi == 0) {
        /* Attention per slice (see Model::slice_attn): slice A's context end first, then each
         * layer as A's attention block, B's beside A's attention-side reduction, A's feed-forward
         * beside B's, B's feed-forward beside A's, and the next layer's A block beside B's. Each
         * join is issued before the reduction it must not wait for, so it orders lane 0 behind
         * exactly the ones issued so far; lane 1 always reduces rows of `h` lane 0 is not
         * touching. */
        auto used_of = [&](rad_kvgroup kv, bool slice_a) -> RadOperand {
            if (slice_a)
                for (int i = 0; i < m.n_trim; ++i)
                    if (m.trim[i].kv == kv) return brows(m.trim[i].used, 1);
            const RadKVGroupBatch* kvb = kv_batch(batch, kv);
            return praw(kvb ? kvb->seqused : nullptr, RAD_I32, 1);
        };
        for (int i = 0; i < m.n_trim; ++i) {
            const RadKVGroupBatch* kvb = kv_batch(batch, m.trim[i].kv);
            /* the trim is `tail`'s extent, slice B's rows: a launch reads its ranged parameter
             * as the band's upper bound, not as bn */
            RAD_ISSUE_N(c, m.trim[i].op, bn, praw(kvb ? kvb->seqused : nullptr, RAD_I32, 1),
                        praw(batch->positions + b0, RAD_I32, bn), brows(m.trim[i].used, 1));
        }
        for (size_t li = 0; li < L; ++li) {
            const Layer& y = m.layers[li];
            const rad_op ar_att = y.op_ar_att_ov ? y.op_ar_att_ov : y.attn.op_ar;
            const rad_op ar_ff  = y.op_ar_ff_ov ? y.op_ar_ff_ov : y.mlp.op_ar;
            if (li > 0) join_ff(li - 1, a0, an);     /* its reduction was waited for below */
            y.attn.project(c, a0, an);
            const bool qa = y.attn.attend_rows(c, batch, a0, an, used_of(y.attn.kv, true));
            y.attn.out_proj(c, a0, an, qa);
            if (li > 0) join_back();                 /* the last layer's feed-forward, slice B */
            reduce(ar_att, a0, an);
            if (li > 0) join_ff(li - 1, b0, bn);
            y.attn.project(c, b0, bn);
            const bool qb = y.attn.attend_rows(c, batch, b0, bn, used_of(y.attn.kv, false));
            y.attn.out_proj(c, b0, bn, qb);
            join_back();                             /* attention, slice A */
            reduce(ar_att, b0, bn);
            y.j_am.step_rows(c, E, a0, an);
            y.mlp.arm(c, a0, an);
            join_back();                             /* attention, slice B */
            reduce(ar_ff, a0, an);
            y.j_am.step_rows(c, E, b0, bn);
            y.mlp.arm(c, b0, bn);
            join_back();                             /* the feed-forward, slice A */
            reduce(ar_ff, b0, bn);
        }
        join_ff(L - 1, a0, an);
        join_back();                                 /* the last feed-forward, slice B */
        join_ff(L - 1, b0, bn);
        if (!lanes_ok)
            rad_step_fail(c, "gemma4_bf16: the prefill overlap could not order its second lane "
                             "against the first");
        return;
    }
    for (size_t li = 0; li < L; ++li) {
        const Layer& y = m.layers[li];
        if (li == 0) {
            y.attn.project(c, a0, an);
            y.attn.project(c, b0, bn);
        } else {
            join_ff(li - 1, a0, an);         /* its reduction was waited for last layer */
            y.attn.project(c, a0, an);
            join_back();                     /* the last layer's feed-forward, slice B */
            join_ff(li - 1, b0, bn);
            y.attn.project(c, b0, bn);
        }
        const bool q8 = y.attn.attend(c, batch);
        const rad_op ar_att = y.op_ar_att_ov ? y.op_ar_att_ov : y.attn.op_ar;
        const rad_op ar_ff  = y.op_ar_ff_ov ? y.op_ar_ff_ov : y.mlp.op_ar;
        y.attn.out_proj(c, a0, an, q8);
        reduce(ar_att, a0, an);
        y.attn.out_proj(c, b0, bn, q8);
        join_back();                         /* attention, slice A */
        reduce(ar_att, b0, bn);
        y.j_am.step_rows(c, E, a0, an);
        y.mlp.arm(c, a0, an);
        join_back();                         /* attention, slice B */
        reduce(ar_ff, a0, an);
        y.j_am.step_rows(c, E, b0, bn);
        y.mlp.arm(c, b0, bn);
        join_back();                         /* the feed-forward, slice A */
        reduce(ar_ff, b0, bn);
    }
    join_ff(L - 1, a0, an);
    join_back();                             /* the last feed-forward, slice B */
    join_ff(L - 1, b0, bn);
    if (!lanes_ok)
        rad_step_fail(c, "gemma4_bf16: the prefill overlap could not order its second lane against "
                         "the first");
}

static void step(RadCtx* c, const RadBatch* batch) {
    Model& m = g_model[rad_slot(c)];

    /* An encoder pass runs only its encoder. */
    if (batch->enc) {
        if (batch->enc == RAD_MM_AUDIO) {
            if (m.uaud.on) m.uaud.step(c, batch);
            else           m.aud.step(c, batch);
        } else if (m.uvis.on) {
            m.uvis.step(c, batch);
        } else {
            m.vis.step(c, batch);
        }
        return;
    }
    /* A draft pass runs only the draft model. The trunk already left its final-normed hidden state
     * in `h`, which the assistant's history pass gathers from, and its taps in `dflash_src`, which
     * the DFlash drafter's context pass reads. */
    if (batch->draft_pass != 0) {
        if (m.have_df) {
            if (batch->draft_pass > 0) m.df.step(c, batch);
            else                       m.df.context(c, batch);
            return;
        }
        if (m.have_df2) {
            if (batch->draft_pass > 0) m.df2.step(c, batch);
            else                       m.df2.context(c, batch);
            return;
        }
        if (!m.have_head) {
            rad_step_fail(c, "the batch asks for a drafter pass and no drafter is declared: the "
                             "container carries no `draft.` assistant or DFlash drafter, or declare "
                             "ran at max_spec 0");
            return;
        }
        m.head.step(c, batch);
        return;
    }
    RAD_ISSUE(c, m.op_embed,
              praw(batch->token_ids, RAD_I32, batch->n_tok), RAD_W(m.w_tok),
              brows(m.b_x, batch->n_tok));
    /* Before the all-reduce: after it, every rank past 0 would write zeros over its image rows. */
    if (m.op_mm && batch->n_mm_rows > 0)
        RAD_ISSUE_N(c, m.op_mm, batch->n_mm_rows,
                    praw2(batch->mm_embd, RAD_BF16, batch->n_mm_rows, m.g.n_embd),
                    praw(batch->mm_rows, RAD_I32, batch->n_mm_rows), brows(m.b_x, batch->n_tok));
    if (m.op_embed_ar)
        RAD_ISSUE_N(c, m.op_embed_ar, (int64_t)batch->n_tok * m.g.n_embd,
                    brows(m.b_x, batch->n_tok), RAD_NONE);

    const int64_t T = batch->n_tok;
    if (m.n_ple > 0) {
        RAD_ISSUE(c, m.op_ple_tok, praw(batch->token_ids, RAD_I32, T), RAD_W(m.w_ple_tok),
                  brows(m.b_ple_tok, T));
        /* before the pad rows of image positions go in: every rank writes those whole */
        if (m.op_ple_ar)
            RAD_ISSUE_N(c, m.op_ple_ar, T * m.g.n_layer * m.n_ple, brows(m.b_ple_tok, T), RAD_NONE);
        if (m.op_ple_pscat && batch->n_mm_rows > 0) {
            const int64_t nm_rows = batch->n_mm_rows;
            RAD_ISSUE_N(c, m.op_ple_pfill, nm_rows, brows(m.b_ple_pad, nm_rows));
            RAD_ISSUE_N(c, m.op_ple_pmul, nm_rows, brows(m.b_ple_pad, nm_rows), RAD_W(m.w_ple_pad),
                        brows(m.b_ple_pad, nm_rows));
            RAD_ISSUE_N(c, m.op_ple_pscat, nm_rows, brows(m.b_ple_pad, nm_rows),
                        praw(batch->mm_rows, RAD_I32, nm_rows), brows(m.b_ple_tok, T));
        }
        m.ln_ple_proj.step(c, m.b_x, m.b_ple, T);
        /* [T, n_layer * n_ple] read as [T * n_layer, n_ple]: one norm row per (token, layer). */
        RAD_ISSUE_N(c, m.op_ple_norm, T * m.g.n_layer, brows(m.b_ple, T), RAD_W(m.w_ple_norm),
                    brows(m.b_ple, T));
        RAD_ISSUE(c, m.op_ple_add, brows(m.b_ple, T), brows(m.b_ple_tok, T), brows(m.b_ple, T));
    }
    const int64_t cut = split_at(m, T);
    if (cut > 0) trunk_overlap(c, m, batch, cut);
    else if (m.fuse) m.j0.step(c, T);
    /* the junctions carry the reductions in front of them in a step their fold serves */
    const bool far = m.fuse_ar && T <= m.ar_rows;
    bool final_done = false;
    for (size_t li = 0; cut == 0 && li < m.layers.size(); ++li) {
        const Layer& l = m.layers[li];
        const bool last = li + 1 == m.layers.size();
        l.attn.step(c, batch, m.fuse, m.fuse, far);
        if (m.fuse) l.j_am.step(c, T, far);
        const bool ple = m.n_ple > 0;
        const bool last_fused = last && m.op_last_j && !ple && far;
        l.mlp.step(c, batch, m.fuse, (m.fuse && !last && !ple) || last_fused, far);
        if (ple) {
            l.ln_pg.step(c, m.b_x, m.b_pg, T);
            RAD_ISSUE(c, l.op_ple_act, brows(m.b_pg, T),
                      bcol(m.b_ple, (int64_t)li * m.n_ple, m.n_ple, T), brows(m.b_pg, T));
            l.ln_pp.step(c, m.b_pg, m.b_h, T);
            if (!(m.fuse && !last)) {
                RAD_ISSUE(c, l.op_ple_post, brows(m.b_h, T), RAD_W(l.w_ple_post), brows(m.b_h, T));
                RAD_ISSUE(c, l.op_ple_add, brows(m.b_x, T), brows(m.b_h, T), brows(m.b_x, T));
            }
        }
        if (m.fuse && !last) {
            /* [all-reduce,] post-norm, add, layer scalar, next block's norm and quantiser: one op.
             * With per-layer embeddings it closes the branch, whose output every rank holds whole
             * (the feed-forward's reduction ran above): no all-reduce in front. */
            l.j_ma.step(c, T, far && !ple);
        } else if (last_fused) {
            RAD_ISSUE_N(c, m.op_last_j, T, brows(m.b_h, T), brows(m.b_x, T), RAD_W(m.w_out),
                        brows(m.b_h, T), RAD_W(l.mlp.w_post), RAD_W(l.w_scalar));
            final_done = true;
        } else {
            /* The per-layer scalar, `cur = cur * scalar` over the residual stream, applied after
             * the mlp add, as vLLM's `hidden_states = hidden_states * self.layer_scalar`. The
             * checkpoint's values (0.03-0.99) are trained weights that rescale the residual toward
             * O(1). */
            RAD_ISSUE(c, l.op_scale, brows(m.b_x, batch->n_tok), RAD_W(l.w_scalar),
                      brows(m.b_x, batch->n_tok));
        }
        l.proj.step(c, batch, 0, T);
        /* The drafter's taps, once the layer's output is whole. Either way that is after the
         * scalar, since the junction applies it to the stream it writes. */
        for (int t = 0; t < m.n_taps && l.op_tap; ++t)
            if (m.tap_layer[t] == (int)li)
                RAD_ISSUE(c, l.op_tap, brows(m.b_x, T),
                          bcol(m.b_dfsrc, (int64_t)t * m.g.n_embd, m.g.n_embd, T));
    }

    if (!final_done)
        RAD_ISSUE(c, m.op_final,
                  brows(m.b_x, batch->n_tok), RAD_W(m.w_out), brows(m.b_h, batch->n_tok));

    if (batch->n_out > 0) {
        RAD_ISSUE_N(c, m.op_gather, batch->n_out,
                    brows(m.b_h, batch->n_tok),
                    praw(batch->out_ids, RAD_I32, batch->n_out),
                    brows(m.b_hout, batch->n_out));
        RAD_ISSUE_N(c, m.op_logits, batch->n_out,
                    brows(m.b_hout, batch->n_out), RAD_W(m.w_lm),
                    brows(m.b_logits, batch->n_out));
        RAD_ISSUE_N(c, m.op_cap, batch->n_out,
                    brows(m.b_logits, batch->n_out),
                    brows(m.b_logits, batch->n_out));
    }
}

/* The reply format: the model's, shared with arch/gemma4 (arch/common/rad_gemma4_chat.h). */
const RadChatFormat* chat_format(const RadModelMeta*) { return gemma4_chat_format(); }

/* The default draft depth for `--num-speculative-tokens auto`. A serial head's depth is an
 * operating point, not a trained depth: every depth runs. A DFlash drafter's is the block it was
 * trained at, fixed. */
static int probe(const RadModelMeta* meta, RadArchProbe* out) {
    if (!meta || !out) return RAD_E_INVAL;
    out->control_vector_ok = 1;
    if (has_assistant(meta)) {
        out->draft_depth = kHeadDepth;
        out->draft_depth_fixed = 0;
    }
    /* A DFlash drafter names the block it was trained at, and only that (rad_block_dflash1.h); a
     * DFlash2 one too (rad_block_dflash2.h). */
    (void)gemma4::dflash_probe(meta, out);
    (void)gemma4::dflash2_probe(meta, out);
    /* Chained launches pay on the dense trunk under any drafter and without one: its decode
     * kernels have chained forms (libr4d's rad_kernel_chain), the two-rank junctions among them,
     * and the weight reads beside the reductions then stay on lane 0 instead of a second queue.
     * Gemma 4 31B on two R9700, ms a decode step unchained / chained: grouped int8 35.81 / 27.60
     * without a drafter and 42.14 / 31.23 with the assistant head (44.93 / 34.17 at four
     * sequences); w4a8 26.14 / 15.78 and 32.30 / 20.36 (35.93 / 25.01). The 12B with its head:
     * bf16 38.65 / 28.84, grouped int8 24.35 / 14.74. */
    out->chain_pays = RAD_CHAIN_ALWAYS;
    /* The tower's pooling window, so a pass size the core picks itself is whole windows. */
    if (Gemma4Vision::present(meta)) {
        const int64_t k = rad_meta_geti(meta, "vision_config.pooling_kernel_size", 0);
        if (k > 0 && k <= INT64_MAX / k) out->enc_merge = k * k;
    }
    if (Gemma4Audio::present(meta)) out->audio_frames = Gemma4Audio::frames_for(meta);
    /* The 12B's embedders: a patch and an audio frame are a row each. */
    if (Gemma4UnifiedVision::present(meta)) out->enc_merge = 1;
    if (Gemma4UnifiedAudio::present(meta)) out->audio_frames = Gemma4UnifiedAudio::frames_for(meta);
    return RAD_OK;
}

#ifndef RAD_ARCH_NO_EXPORTS
/* Every per-instance state above is indexed by slot (rad_build_slot / rad_slot). */
RAD_ARCH_MULTI_INSTANCE()
RAD_ARCH_PLUGIN(gemma4_bf16, "gemma4", "compressed-tensors", "0.1.0",
                "Gemma 4 dense (text, images, E2B/E4B/12B audio), w4a8 or w8a8 from its bf16 or its CT-INT4 (QAT) "
                "release: sliding-window and proportional-RoPE global attention over a plain "
                "RMSNorm stream with GELU feed-forward, per-layer scalar scaling and soft-capped "
                "logits; Google's assistant head, z-lab's DFlash drafter or a DFlash2 drafter")
RAD_ARCH_CHAT_FORMAT(gemma4_bf16)
RAD_ARCH_PROBE(gemma4_bf16)
#endif

}  /* namespace gemma4_bf16 */
