/* rad_block_latent_moe.h -- NemoChonk-Nano's feed-forward sublayers: the latent shortcut MoE (`E`)
 * and the dense clamped-relu^2 FFN (`-`). The arch plugin (mistrallarge5.cpp) owns the wide residual
 * around them: it writes the two normed inputs and consumes the update(s).
 *
 * Ground truth is the MistralLarge5 MoE specification (cited as §n below), which reads Mistral's
 * vLLM fork (`ML5/` = vllm/models/mistral/mistral_large5/nvidia/).
 *
 *   NemoChonkMoe (`E`, §4)
 *     shortcut.x -> gemm_nt_f32 (gate, BF16 -> F32) -> router_sigmoid_topk          -> ids, ew
 *                   (router_biases F32 for selection only, unbiased sigmoid weights renormalised,
 *                    x routed_scale 3.16; MoeQ's sigmoid router over Config::router_k, §4.2)
 *     shortcut   -> routed_expert_down_proj (hidden -> latent 768, BF16 linear, §6.3) -> lat.x
 *                -> quant_act_fp8 32/ue8m0 (MXFP8 activation, §4.3, §6.2)
 *                -> MoeQ: scatter, MXFP4 w1 (moe_gemm_q mxfp4a8, a_group 32), relu2_clamped
 *                   (c = 16, bf16-rounded clamp: the routed reference, §3), quant 32/ue8m0, MXFP4
 *                   w2, gather (weight after GEMM2, f32 sum, one bf16 rounding) into lat.x;
 *                   at world > 1 the all-reduce of that latent partial (MoeQ's own collective)
 *                -> rmsnorm (routed_expert_norm, eps 1e-5, over the latent)          -> ln
 *                -> routed_expert_up_proj (latent -> hidden, BF16 linear)            -> out
 *     in         -> shared_experts.w1 -> relu2_clamped (c = 16, f32, one rounding, §3/§4.4)
 *                -> shared_experts.w2                                                -> sout
 *     out += sout   (Config::combine; §4.5)
 *
 *   NemoChonkDense (`-`, §5)
 *     in -> ffn.ffn.w1 [12288, 3072] -> relu2_clamped (c = 16, f32) -> ffn.ffn.w2 -> out
 *
 * ============================== WHY THE REDUCTION SITS IN THE LATENT ==============================
 *
 * Nemotron-H's LatentMoe (arch/nemotronh) applies fc2 per rank to its partial latent sum and
 * all-reduces once over the hidden width. That is wrong here: routed_expert_norm is an RMSNorm
 * between the routed sum and the up projection, and a norm of a partial is not the partial of a
 * norm. The reference all-reduces the latent before the norm (per the reference MoE), and so does this
 * block: the experts are expert-parallel (whole experts [expert_base, expert_base + n_expert) a
 * rank, the replicated router picking from all 512), MoeQ's gather writes the rank's partial latent
 * sum and its all-reduce (Config::no_reduce 0) sums it over the 768-wide row -- a quarter of the
 * hidden width. Everything after it (norm, up projection) and the whole trunk side (router,
 * down projection, shared expert, dense FFN) is replicated, so the block's output is whole on every
 * rank and the wide residual needs no collective. ERNIE-5.5's latent MoE (arch/ernie55) does the
 * same; this differs from it in the router (one sigmoid gate over a separate input), the ungated
 * clamped experts and a BF16 trunk.
 *
 * ============================== TWO INPUTS ==============================
 *
 * The router and the down projection read `shortcut`, the block-input streams read before the mixer
 * and normed by shortcut_moe_pre_norm; the shared expert reads `in`, the post-mixer FFN read normed
 * by ffn_norm (§4.1 `router_input`/`down_proj_input` vs `ffn_input`). Both are
 * the caller's.
 *
 * ============================== PRECISION ==============================
 *
 * The routed experts stay byte-exact MXFP4 (E2M1 codes, an E8M0 per 32 of K, low nibble = even
 * element, §6.1) against per-32 E4M3 activations under E8M0 scales: the serving numerics of
 * ML5's SM100 kernel (§4.3), not training's (UNRESOLVED 5). Their activation pairs are declared at
 * an expert geometry with `w_bf16` off, whatever the trunk: a BF16 trunk still needs codes here.
 * The trunk linears are whatever the container holds (LinearQ): BF16 as stored for the native
 * recipe, where the reference serves an MXFP8 re-quantisation of them (§6.2, UNRESOLVED 2).
 *
 * Rounding choices (all rounding-level, recorded so a parity hunt knows where to look):
 *   - routing weight applied after GEMM2, as ML5 serves it; NS's training reference applies it
 *     before GEMM2 with a bf16 round (§4.3, UNRESOLVED 3);
 *   - router renormalisation adds 1e-20 to the sum (router_sigmoid_topk's); ML5 adds none (§7);
 *     a sum of ten sigmoids is never small enough for that to move a bit;
 *   - rmsnorm rounds once after the gain (the fused form); the native norm rounds before it
 *     (§3, UNRESOLVED 7);
 *   - the combine rounds routed + shared to bf16 (`add`, the torch fallback); the fused CUDA write
 *     keeps it f32 into the streams (§4.5). Config::combine 0 hands both to the caller instead.
 *
 * ============================== NAMES ==============================
 *
 *   checkpoint (`pre` = "layers.L", L the mixer's sublayer index, §2)
 *     pre.gate.weight [512, 3072] BF16           pre.router_biases [512] F32
 *     pre.routed_expert_down_proj.weight         pre.routed_expert_norm.weight
 *     pre.routed_expert_up_proj.weight           pre.experts.E.{w1,w2}.weight (+ .weight_scale)
 *     pre.shared_experts.{w1,w2}.weight          dense: pre.ffn.ffn.{w1,w2}.weight
 *   declared (`l` = the caller's layer number)
 *     blk.l.glm_router.{weight,correction}       blk.l.ffn_latent_in / ffn_latent_out
 *     blk.l.ffn_latent_norm.weight               blk.l.ffn_{gate_up,down}_exps.E (MoeQ's)
 *     blk.l.ffn_up_shexp / ffn_down_shexp        dense: blk.l.ffn_up / ffn_down
 *
 * What this header does not do: the wide-residual reads/writes, the MTP layer's use of it, and the
 * loader's import of `.weight_scale` () -- the arch unit's and the
 * converter's. */
#ifndef RAD_BLOCK_NEMOCHONK_LATENT_MOE_H
#define RAD_BLOCK_NEMOCHONK_LATENT_MOE_H

#include <arch/rad_linear.h>
#include <arch/rad_block_moe_q.h>

#include <cmath>
#include <cstdio>

namespace rad {
namespace arch {

/* The released geometry (params.json, §1). The arch unit fills it from metadata; check() refuses a
 * geometry these blocks were not written for. */
struct NemoChonkFfnShape {
    int64_t embd = 3072;          /* dim */
    int64_t dense_ff = 12288;     /* hidden_dim, the `-` FFN's width */
    int64_t experts = 512;        /* moe.num_experts */
    int64_t top_k = 10;           /* moe.num_experts_per_tok */
    int64_t expert_ff = 4096;     /* moe.expert_hidden_dim */
    int64_t latent = 768;         /* moe.expert_latent_dim */
    int64_t shared_ff = 4096;     /* expert_hidden_dim * num_shared_experts (per the reference MoE) */
    double  route_scale = 3.16;   /* moe.routed_scale, applied once by the router (§4.2) */
    double  clamp = 16.0;         /* squared_relu_tanh_clamp_scale (§3) */
    double  eps = 1e-5;           /* norm_eps, routed_expert_norm's (§3) */

    int check() const {
        const bool ok = embd > 0 && dense_ff > 0 && experts >= 1 && experts <= 512 && top_k >= 1 &&
                        top_k <= experts && expert_ff > 0 && latent > 0 && shared_ff >= 0 &&
                        std::isfinite(route_scale) && route_scale > 0 && std::isfinite(clamp) &&
                        clamp > 0 && std::isfinite(eps) && eps > 0 &&
                        /* MXFP4 rows are K/2 bytes under an E8M0 a 32 of K, and the grouped GEMM
                         * takes K in 128s (moe_gemm_mxfp4a8): both expert K's. */
                        latent % 128 == 0 && expert_ff % 128 == 0 && embd % RAD_MX_GROUP == 0;
        if (!ok)
            fprintf(stderr, "radiance: mistrallarge5: feed-forward geometry (dim %lld, latent %lld, "
                            "expert ff %lld, %lld experts top-%lld, clamp %g) is not one these "
                            "blocks serve\n",
                    (long long)embd, (long long)latent, (long long)expert_ff, (long long)experts,
                    (long long)top_k, clamp);
        return ok ? RAD_OK : RAD_E_UNSUPPORTED;
    }
};

/* The routed experts' side of a geometry: their activation pairs and MoeQ are declared with codes
 * even on a BF16 trunk (see PRECISION). */
inline Geom mistrallarge5_expert_geom(const Geom& g, int64_t width) {
    Geom ge = g;
    ge.w_bf16 = false;
    ge.n_embd = width;
    return ge;
}

/* Whether an ungated FFN of width `ff` can be tensor-parallel sharded across `g.world` ranks
 * without crossing a quantisation group (128 or 256). */
inline bool mistrallarge5_shard_mlp(const Geom& g, int64_t ff) {
    const int64_t grp = g.i8_group ? g.i8_group : (g.w_bf16 ? 1 : (int64_t)RAD_SCALE_GROUP);
    return g.world > 1 && ff % g.world == 0 && (ff / g.world) % grp == 0;
}

/* Whether routed_expert_up_proj (fc2: [embd, latent]) can be column-sharded across `g.world` ranks
 * without splitting a quantisation/rotation group (TP2 at g=128 or BF16: 768/2 = 384 = 3*128). */
inline bool mistrallarge5_shard_fc2(const Geom& g, const NemoChonkFfnShape& s, const ActQ& ln) {
    const int64_t grp = g.i8_group ? g.i8_group : (g.w_bf16 ? 1 : (int64_t)RAD_SCALE_GROUP);
    return g.world > 1 && s.latent % g.world == 0 && (s.latent / g.world) % grp == 0 &&
           (!g.i8_group || ln.q8_fed);
}

/* One ungated clamped-relu^2 MLP: up [ff, embd] -> relu2_clamped (f32, one rounding: the
 * dense/shared-expert kernel, ML5/mlp.py:17-35, §3) -> down [embd, ff]. Row/col-sharded across
 * TP ranks when `sharded` is true (caller reduces `output`). */
struct NemoChonkRelu2Mlp {
    LinearQ   up{}, down{};
    GateQuant act{};
    ActQ      in{}, ff{};
    rad_buf   hup = 0, out = 0;
    int64_t   n_ff = 0;
    rad_op    op_up_relu2_i8g = 0;
    int64_t   up_relu2_rows = 0;

    int declare(RadBuilder* b, Names& nm, const Geom& g, int layer, const char* up_base,
                const char* down_base, const char* src_up, const char* src_down, int64_t width,
                double clamp, const ActQ& input, rad_buf up_out, const ActQ& inter,
                rad_buf output, bool sharded = false) {
        in = input;
        ff = inter;
        hup = up_out;
        out = output;
        n_ff = sharded ? width / g.world : width;
        op_up_relu2_i8g = 0;
        up_relu2_rows = 0;
        if (!in.x || !hup || !ff.x || !out || n_ff <= 0 || !(clamp > 0)) return RAD_E_INVAL;
        const RadWeightGroup grp = grp_layer(layer);
        RAD_ARCH_TRY(up.declare(b, nm, g, up_base, n_ff, g.n_embd,
                                sharded ? RAD_SHARD_ROW : RAD_SHARD_NONE, grp,
                                { src_up }, in, hup));
        /* Probe the down projection first: a plain (bf16) one reads the product itself, so the
         * activation writes no codes nobody reads. */
        if (!down.mapped) RAD_ARCH_TRY(down.probe(b, nm, g, down_base, { src_down }));
        const bool down_needs_x = down.reads_x && !(ff.q8_fed && down.probed_i8);
        act.silu_only = down_needs_x;
        act.relu2_round = false;
        RAD_ARCH_TRY(act.declare(b, g, hup, ff, n_ff, "relu2", 0, down_needs_x, false, clamp));
        if (!down_needs_x && up.i8 && up.i8_rot && !up.iqr && !up.op_q &&
            up.w_dtype == RAD_I8 && up.ws_dtype == RAD_BF16 &&
            up.w_group == RAD_SCALE_GROUP && std::strcmp(up.qdt_name, "i8a8h") == 0 &&
            in.q8_fed && in.q8_rot && ff.q8_fed && ff.q8_rot &&
            ff.cg() == RAD_SCALE_GROUP && (n_ff % RAD_SCALE_GROUP) == 0 &&
            (g.n_embd % RAD_SCALE_GROUP) == 0 &&
            rad_op_declared(b, "gemm_nt_q_relu2_had_i8g")) {
            const int64_t hi = std::min<int64_t>(g.max_tok, 64);
            if (hi >= 1) {
                op_up_relu2_i8g = rw(b, RAD_OP_OPT(b, "gemm_nt_q_relu2_had_i8g",
                                        RAD_PARAMS(RAD_RANGE("M", 1, hi),
                                                   RAD_INT("N", n_ff),
                                                   RAD_INT("K", g.n_embd),
                                                   RAD_INT("group", RAD_SCALE_GROUP),
                                                   RAD_F64("limit", clamp),
                                                   RAD_INT("round", act.relu2_round ? 1 : 0),
                                                   RAD_STR("dtype", "i8a8h")),
                                        RAD_WEIGHTS(up.w, up.ws)),
                                     { in.cq(), in.cs() }, { ff.cq(), ff.cs() });
                if (op_up_relu2_i8g) up_relu2_rows = hi;
            }
        }
        return down.declare(b, nm, g, down_base, g.n_embd, n_ff,
                            sharded ? RAD_SHARD_COL : RAD_SHARD_NONE, grp,
                            { src_down }, ff, out);
    }
    void step(RadCtx* c, int64_t T) const {
        if (op_up_relu2_i8g && T <= up_relu2_rows) {
            RAD_ISSUE_N(c, op_up_relu2_i8g, T,
                        brows(in.cq(), T), brows(in.cs(), T),
                        RAD_W(up.w), RAD_W(up.ws),
                        brows(ff.cq(), T), brows(ff.cs(), T),
                        RAD_NONE);
        } else {
            up.step(c, in, hup, T);
            act.step(c, hup, T);
        }
        down.step(c, ff, out, T);
    }
};

/* ================================================================== `-`: the dense FFN */
struct NemoChonkDense {
    struct Wire {
        ActQ    in{};      /* [max_tok, embd]      ffn_norm's output, set by the caller */
        rad_buf out = 0;   /* [max_tok, embd]      bf16, the update; set by the caller */
        rad_buf up = 0;    /* [max_tok, dense_ff]  bf16, w1's output */
        ActQ    ff{};      /* [max_tok, dense_ff]  the clamped relu^2 (+ codes for a quantised w2) */
    };
    Geom              g{};
    Wire              w{};
    NemoChonkRelu2Mlp mlp{};
    rad_op            op_ar = 0;
    bool              own_reduce = true;
    bool              sharded = false;

    bool needs_reduce() const { return sharded && !op_ar; }

    /* The scratch, once for every dense layer; `in` and `out` are the caller's. */
    static int declare_wire(RadBuilder* b, Names& nm, const Geom& g, const NemoChonkFfnShape& s,
                            Wire* w) {
        if (!b || !w) return RAD_E_INVAL;
        RAD_ARCH_TRY(s.check());
        const int64_t F = mistrallarge5_shard_mlp(g, s.dense_ff) ? s.dense_ff / g.world : s.dense_ff;
        w->up = decl_b(b, nm.f("mistrallarge5_dense.up"), RAD_BF16, { g.max_tok, F });
        w->ff.x = decl_b(b, nm.f("mistrallarge5_dense.ff"), RAD_BF16, { g.max_tok, F });
        if (!w->up || !w->ff.x) return RAD_E_INVAL;
        const bool i8 = g.i8_group != 0;
        const int64_t g8 = i8 ? g.i8_group : (int64_t)RAD_SCALE_GROUP;
        return w->ff.declare_pair(b, nm, g, "mistrallarge5_dense.ff", F, 0, i8, g8,
                                  "relu2_clamped_had_quant_i8g");
    }

    /* `pre`: the checkpoint's "layers.L" for the `-` sublayer itself (dense tensors are filed under
     * the `-` index, §2). */
    int declare(RadBuilder* b, Names& nm, const Geom& geom, int l, const NemoChonkFfnShape& s,
                const Wire& wire, const char* pre) {
        g = geom;
        w = wire;
        op_ar = 0;
        if (!b || !pre) return RAD_E_INVAL;
        RAD_ARCH_TRY(s.check());
        if (g.n_embd != s.embd || !w.in.x || !w.out || !w.up || !w.ff.x) {
            fprintf(stderr, "radiance: layer %d: the dense FFN reads Wire::in and writes Wire::out "
                            "at width %lld; its scratch is NemoChonkDense::declare_wire's\n",
                    l, (long long)s.embd);
            return RAD_E_INVAL;
        }
        char up_stem[64], dn_stem[64];
        std::snprintf(up_stem, sizeof up_stem, "blk.%d.ffn_up", l);
        std::snprintf(dn_stem, sizeof dn_stem, "blk.%d.ffn_down", l);
        const bool sh = mistrallarge5_shard_mlp(g, s.dense_ff);
        sharded = sh;
        RAD_ARCH_TRY(mlp.declare(b, nm, g, l, up_stem, dn_stem,
                                 nm.ckpt("%s.ffn.ffn.w1.weight", pre),
                                 nm.ckpt("%s.ffn.ffn.w2.weight", pre), s.dense_ff, s.clamp, w.in,
                                 w.up, w.ff, w.out, sh));
        if (sh && own_reduce) {
            op_ar = decl_all_reduce(b, g, w.out);
            if (!op_ar) return RAD_E_INVAL;
        }
        return RAD_OK;
    }
    /* in -> out, overwriting out. */
    void step(RadCtx* c, const RadBatch* batch) const {
        const int64_t T = batch->n_tok;
        mlp.step(c, T);
        if (op_ar) RAD_ISSUE_N(c, op_ar, T * g.n_embd, brows(w.out, T), RAD_NONE);
    }
};

/* ================================================================== `E`: the latent MoE */
struct NemoChonkMoe {
    struct Config {
        /* This rank's whole experts [expert_base, expert_base + n_expert) of the model's. 0: all. */
        int64_t n_expert = 0, expert_base = 0;
        /* Tokens per routed pass (MoeQ::Config::rows); 0 is the whole step. */
        int64_t rows = 0;
        /* Add the shared expert into `out` (bf16). Off: `out` is the routed update and `sout` the
         * shared one, for a wide-residual write that sums them in f32 (§4.5). */
        bool    combine = true;
        /* Round the routed experts' clamp to bf16 before squaring (the reference, §3); off squares
         * in f32 like the shared expert. A parity knob. */
        bool    routed_round = true;
        /* Perform the TP trunk reduction inside the block; off leaves the partial `out` (+ `sout`)
         * to a fused wide-residual write (`ar_wres_write`). */
        bool    own_reduce = true;
        /* Cap concurrent lane-1 collective blocks so lane-0 GEMMs keep most CUs during overlap. */
        bool    overlap_lane = false;
    };
    struct Wire {
        ActQ    shortcut{};    /* [max_tok, embd]   shortcut_moe_pre_norm's output; caller's */
        ActQ    in{};          /* [max_tok, embd]   ffn_norm's output; caller's */
        rad_buf out = 0;       /* [max_tok, embd]   the routed update (+ shared); caller's */
        rad_buf sout = 0;      /* [max_tok, embd]   the shared expert's output */
        rad_buf sup = 0;       /* [max_tok, shared_ff] */
        ActQ    sff{};         /* [max_tok, shared_ff] */
        /* routed_expert_down_proj's output with its MXFP8 pair (32/ue8m0); then MoeQ's gather,
         * the routed latent sum, all-reduced in place at world > 1. */
        ActQ    lat{};         /* [max_tok, latent] */
        ActQ    ln{};          /* [max_tok, latent] routed_expert_norm's output */
        /* The routed arm's planes (logits, ids, f32 ew, eoff, ecnt, sorted, egu, eff at group 32,
         * edn); its `h` and `route` are set at declare. */
        MoeQ::Wire moe{};
    };

    Geom              g{};
    NemoChonkFfnShape s{};
    Config            cfg{};
    Wire              w{};
    int               layer = 0;
    rad_weight        w_lnorm = 0;
    LinearQ           fc1{}, fc2{};
    QuantAct          lat_q{};
    rad_op            op_fc1_qfp8 = 0;
    int64_t           fc1_qfp8_rows = 0;
    NormQuantPair     ln_nq{};
    rad_op            op_ar_ln = 0, op_ar_gather_ln = 0;
    NemoChonkRelu2Mlp shared{};
    MoeQ              moe{};
    rad_op            op_add = 0, op_shared_ar = 0, op_trunk_ar = 0;
    bool              needs_reduce_ = false;
    bool              fc2_write_x_ = true;

    bool combined_out() const { return op_add != 0; }
    bool needs_reduce() const { return needs_reduce_; }
    /* True when routed compute and shared expert have no collectives of their own, while the
     * latent reduction runs as a standalone op (op_ar_gather_ln / op_ar_ln) that can execute on
     * lane 1 beside shared.step on lane 0. */
    bool can_overlap() const {
        return g.world > 1 && moe.op_ar == 0 && (op_ar_gather_ln != 0 || op_ar_ln != 0) &&
               !op_shared_ar && !op_add && !op_trunk_ar;
    }

    static int64_t pass_rows(const Geom& g, const Config& c) {
        return c.rows > 0 && c.rows < g.max_tok ? c.rows : g.max_tok;
    }
    static int64_t local_experts(const NemoChonkFfnShape& s, const Config& c) {
        return c.n_expert > 0 ? c.n_expert : s.experts;
    }

    static int check_config(const NemoChonkFfnShape& s, const Config& c) {
        const int64_t ne = local_experts(s, c);
        if (ne < 1 || c.expert_base < 0 || c.expert_base + ne > s.experts || c.rows < 0) {
            fprintf(stderr, "radiance: mistrallarge5: a rank takes whole experts inside the model's "
                            "%lld; asked for [%lld, %lld)\n",
                    (long long)s.experts, (long long)c.expert_base,
                    (long long)(c.expert_base + ne));
            return RAD_E_INVAL;
        }
        return RAD_OK;
    }

    /* This rank's even share of whole experts at `world` ranks, or an error naming why not. */
    static int expert_window(const NemoChonkFfnShape& s, int world, int rank, Config* c) {
        if (!c || world < 1 || rank < 0 || rank >= world) return RAD_E_INVAL;
        if (s.experts % world) {
            fprintf(stderr, "radiance: mistrallarge5: %lld experts do not split evenly over %d ranks\n",
                    (long long)s.experts, world);
            return RAD_E_UNSUPPORTED;
        }
        c->n_expert = s.experts / world;
        c->expert_base = (int64_t)rank * c->n_expert;
        return RAD_OK;
    }

    static void fill_moe_src(Names& nm, const Geom& g, const NemoChonkFfnShape& s,
                             const Config& c, const char* pre, MoeQ::Src* ms) {
        *ms = MoeQ::Src{};
        ms->router = nm.ckpt("%s.gate.weight", pre);
        ms->router_bias = nm.ckpt("%s.router_biases", pre);
        ms->experts = nm.ckpt("%s.experts", pre);
        /* Ungated: w1 is the only up shard and w2 the down projection . */
        ms->expert_up = "w1";
        ms->expert_down = "w2";
        MoeQ::Config& mc = ms->cfg;
        mc.n_expert = local_experts(s, c);
        mc.n_expert_all = s.experts;
        mc.expert_base = c.expert_base;
        mc.top_k = s.top_k;
        mc.n_ff_exp = s.expert_ff;
        /* NORMALIZED_SIGMOID: sigmoid scores, the F32 bias added to the scores for selection only
         * (router_bias_space "score"), the kept unbiased scores renormalised then x routed_scale
         * (§4.2). */
        mc.sigmoid_router = 1;
        mc.router_fuse = 1;
        mc.norm_topk = 1;
        mc.route_scale = s.route_scale;
        mc.router_k = s.embd;
        mc.ungated = 1;
        mc.relu2_limit = s.clamp;
        mc.relu2_round = c.routed_round ? 1 : 0;
        mc.allow_mxfp4 = 1;
        mc.no_reduce = 0;   /* the latent all-reduce before the norm (see the header) */
        mc.rows = pass_rows(g, c);
        mc.probed_expert = c.expert_base;
    }

    /* Reads layer `l`'s expert format; the native container's MXFP4 is the one served. An unknown
     * encoding (no container yet, as in the declare-only tests) is taken as MXFP4. */
    static int probe(RadBuilder* b, Names& nm, const Geom& g, int l, const NemoChonkFfnShape& s,
                     const Config& c, const char* pre, MoeQ::Src* out) {
        if (!b || !pre || !out) return RAD_E_INVAL;
        RAD_ARCH_TRY(s.check());
        RAD_ARCH_TRY(check_config(s, c));
        fill_moe_src(nm, g, s, c, pre, out);
        MoeQ::Config& mc = out->cfg;
        RAD_ARCH_TRY(MoeQ::probe(b, nm, l, *out, &mc));
        RadEncoding e{};
        const char* pn = nm.f("blk.%d.ffn_gate_up_exps.%lld.weight", l,
                              (long long)(mc.probed_expert + mc.probed_count - 1));
        if (!weight_enc(b, pn, &e)) {
            mc.expert_mx = 1;
            return RAD_OK;
        }
        if (!mc.expert_mx) {
            char en[256] = {};
            rad_enc_format(&e, en, sizeof en);
            fprintf(stderr, "radiance: '%s' is %s; NemoChonk's routed experts are served as their "
                            "OCP MXFP4 (E2M1 + E8M0 per 32) only so far\n", pn, en);
            return RAD_E_DTYPE;
        }
        return RAD_OK;
    }

    /* The scratch, once for every MoE layer (the routed planes are sized by the shape and Config,
     * which every layer shares); `shortcut`, `in` and `out` are the caller's. */
    static int declare_wire(RadBuilder* b, Names& nm, const Geom& g, const NemoChonkFfnShape& s,
                            const Config& c, Wire* w, int64_t route_layers = 0) {
        if (!b || !w) return RAD_E_INVAL;
        RAD_ARCH_TRY(s.check());
        RAD_ARCH_TRY(check_config(s, c));
        const int64_t T = g.max_tok, slots = pass_rows(g, c) * s.top_k, ne = local_experts(s, c);
        const int64_t SF = mistrallarge5_shard_mlp(g, s.shared_ff) ? s.shared_ff / g.world
                                                                   : s.shared_ff;
        w->sup = decl_b(b, nm.f("mistrallarge5_moe.shared_up"), RAD_BF16, { T, SF });
        w->sff.x = decl_b(b, nm.f("mistrallarge5_moe.shared_ff"), RAD_BF16, { T, SF });
        w->sout = decl_b(b, nm.f("mistrallarge5_moe.shared_out"), RAD_BF16, { T, s.embd });
        w->lat.x = decl_b(b, nm.f("mistrallarge5_moe.latent"), RAD_BF16, { T, s.latent });
        w->ln.x = decl_b(b, nm.f("mistrallarge5_moe.latent_norm"), RAD_BF16, { T, s.latent });
        if (!w->sup || !w->sff.x || !w->sout || !w->lat.x || !w->ln.x) return RAD_E_INVAL;
        const bool i8 = g.i8_group != 0;
        const int64_t g8 = i8 ? g.i8_group : (int64_t)RAD_SCALE_GROUP;
        RAD_ARCH_TRY(w->sff.declare_pair(b, nm, g, "mistrallarge5_moe.shared_ff", SF, 0, i8, g8,
                                         "relu2_clamped_had_quant_i8g"));
        RAD_ARCH_TRY(w->ln.declare_pair(b, nm, g, "mistrallarge5_moe.latent_norm", s.latent, 0, i8,
                                        g8, "rmsnorm_had_quant_i8g"));
        /* MXFP8 activations for the MXFP4 experts: per-32 E4M3 under E8M0 scales (§6.2's
         * activation rule is quant_act_fp8's ue8m0 form), with codes on any trunk. */
        auto decl_exp_act = [&](ActQ& a, const char* name, int64_t width, int64_t rows) {
            a.group = RAD_MX_GROUP;
            a.ue8m0 = true;
            return a.declare_qs(b, nm, mistrallarge5_expert_geom(g, width), name, width, rows);
        };
        RAD_ARCH_TRY(decl_exp_act(w->lat, "mistrallarge5_moe.latent", s.latent, 0));

        MoeQ::Wire& m = w->moe;
        m = MoeQ::Wire{};
        m.logits = decl_b(b, nm.f("mistrallarge5_moe.logits"), RAD_F32, { T, s.experts });
        m.ids = decl_b(b, nm.f("mistrallarge5_moe.ids"), RAD_I32, { T, s.top_k });
        m.ew = decl_b(b, nm.f("mistrallarge5_moe.ew"), RAD_F32, { T, s.top_k });
        m.eoff = decl_b(b, nm.f("mistrallarge5_moe.eoff"), RAD_I32, { ne + 1 });
        if (route_layers > 0) {
            m.ecnt = decl_b(b, nm.f("mistrallarge5_moe.ecnt"), RAD_I32,
                            { route_layers, s.experts }, RAD_BUF_PERSIST);
            if (m.ecnt) RAD_ARCH_TRY(rad_route_table(b, m.ecnt));
            m.ecnt_pitch = s.experts;
        } else {
            m.ecnt = decl_b(b, nm.f("mistrallarge5_moe.ecnt"), RAD_I32, { ne }, RAD_BUF_PERSIST);
        }
        m.sorted = decl_b(b, nm.f("mistrallarge5_moe.sorted"), RAD_I32, { slots });
        m.inv = decl_b(b, nm.f("mistrallarge5_moe.inv"), RAD_I32, { slots });
        /* Ungated: the first GEMM is expert_ff wide, not twice it. Skip the bf16 activation
         * plane when relu2_clamped_quant_fp8 is available (the MXFP4 experts read only eff.q/s,
         * so an unused eff.x would otherwise stay pinned across the entire arena lifetime). */
        m.egu = decl_b(b, nm.f("mistrallarge5_moe.egu"), RAD_BF16, { slots, s.expert_ff });
        const bool need_eff_x = !(s.clamp > 0.0 && (s.expert_ff & 31) == 0 &&
                                  rad_op_declared(b, "relu2_clamped_quant_fp8"));
        if (need_eff_x) {
            m.eff.x = decl_b(b, nm.f("mistrallarge5_moe.eff"), RAD_BF16, { slots, s.expert_ff });
            if (!m.eff.x) return RAD_E_INVAL;
        }
        m.edn = decl_b(b, nm.f("mistrallarge5_moe.edn"), RAD_BF16, { slots, s.latent });
        if (!m.logits || !m.ids || !m.ew || !m.eoff || !m.ecnt || !m.sorted || !m.inv || !m.egu ||
            !m.edn)
            return RAD_E_INVAL;
        return decl_exp_act(m.eff, "mistrallarge5_moe.eff", s.expert_ff, slots);
    }

    /* `pre`: the checkpoint's "layers.L", L the index of the mixer before the `E` (MoE tensors are
     * filed there, §2), or "mtp_layers.0". `probed`: this layer's probe() result, or null to probe
     * here. */
    int declare(RadBuilder* b, Names& nm, const Geom& geom, int l, const NemoChonkFfnShape& shape,
                const Config& config, const Wire& wire, const char* pre,
                const MoeQ::Src* probed = nullptr) {
        g = geom;
        s = shape;
        cfg = config;
        w = wire;
        layer = l;
        if (!b || !pre) return RAD_E_INVAL;
        RAD_ARCH_TRY(s.check());
        RAD_ARCH_TRY(check_config(s, cfg));
        const bool lat_ok = w.lat.q && w.lat.s && w.lat.group == RAD_MX_GROUP && w.lat.ue8m0 &&
                            !w.lat.q8_fed && w.moe.eff.q && w.moe.eff.s &&
                            w.moe.eff.group == RAD_MX_GROUP && w.moe.eff.ue8m0;
        if (g.n_embd != s.embd || !w.shortcut.x || !w.in.x || !w.out || !w.sout || !w.sup ||
            !w.sff.x || !w.lat.x || !lat_ok || !w.ln.x || !w.moe.logits || !w.moe.ids ||
            !w.moe.ew) {
            fprintf(stderr, "radiance: layer %d: the latent MoE reads Wire::shortcut and Wire::in "
                            "and writes Wire::out at width %lld; its scratch is "
                            "NemoChonkMoe::declare_wire's\n", l, (long long)s.embd);
            return RAD_E_INVAL;
        }
        const RadWeightGroup grp = grp_layer(l);

        /* ---- routed_expert_down_proj: hidden -> latent over the shortcut, then the latent's
         * MXFP8 codes for the experts' first GEMM. */
        char lat_in[64], lat_out[64], sh_up[64], sh_dn[64];
        std::snprintf(lat_in,  sizeof lat_in,  "blk.%d.ffn_latent_in", l);
        std::snprintf(lat_out, sizeof lat_out, "blk.%d.ffn_latent_out", l);
        std::snprintf(sh_up,   sizeof sh_up,   "blk.%d.ffn_up_shexp", l);
        std::snprintf(sh_dn,   sizeof sh_dn,   "blk.%d.ffn_down_shexp", l);
        RAD_ARCH_TRY(fc1.declare(b, nm, g, lat_in, s.latent, s.embd,
                                 RAD_SHARD_NONE, grp,
                                 { nm.ckpt("%s.routed_expert_down_proj.weight", pre) },
                                 w.shortcut, w.lat.x));
        const Geom gl = mistrallarge5_expert_geom(g, s.latent);
        RAD_ARCH_TRY(lat_q.declare(b, gl, w.lat, s.latent));
        op_fc1_qfp8 = 0;
        fc1_qfp8_rows = 0;
        if (!g.w_bf16 && fc1.i8 && fc1.i8_rot && !fc1.iqr && !fc1.op_q &&
            fc1.w_dtype == RAD_I8 && fc1.ws_dtype == RAD_BF16 &&
            fc1.w_group == RAD_SCALE_GROUP && std::strcmp(fc1.qdt_name, "i8a8h") == 0 &&
            w.shortcut.q8_fed && w.shortcut.q8_rot &&
            w.lat.group == RAD_MX_GROUP && w.lat.ue8m0 && !w.lat.q8_fed &&
            (s.latent % RAD_MX_GROUP) == 0 && (s.embd % RAD_SCALE_GROUP) == 0 &&
            rad_op_declared(b, "gemm_nt_q_quant_fp8")) {
            const int64_t hi = std::min<int64_t>(g.max_tok, 64);
            if (hi >= 1) {
                op_fc1_qfp8 = rw(b, RAD_OP_OPT(b, "gemm_nt_q_quant_fp8",
                                    RAD_PARAMS(RAD_RANGE("M", 1, hi),
                                               RAD_INT("N", s.latent),
                                               RAD_INT("K", s.embd),
                                               RAD_INT("group", RAD_SCALE_GROUP),
                                               RAD_INT("out_group", RAD_MX_GROUP),
                                               RAD_INT("ue8m0", 1),
                                               RAD_STR("dtype", "i8a8h")),
                                    RAD_WEIGHTS(fc1.w, fc1.ws)),
                                 { w.shortcut.cq(), w.shortcut.cs() }, { w.lat.q, w.lat.s });
                if (op_fc1_qfp8) fc1_qfp8_rows = hi;
            }
        }

        /* ---- the router and the routed experts over the latent (MoeQ at the latent width, the
         * router over the hidden width, Config::router_k), the gather and the latent all-reduce. */
        MoeQ::Src ms{};
        if (probed) {
            ms = *probed;
        } else {
            RAD_ARCH_TRY(probe(b, nm, g, l, s, cfg, pre, &ms));
        }
        if (!ms.cfg.expert_mx) return RAD_E_DTYPE;
        const bool fuse_ar_ln = g.world == 2 && w.ln.q8_fed && w.ln.q8_rot && w.ln.cq() &&
                                w.ln.cs() && (s.latent % w.ln.cg() == 0) &&
                                rad_op_declared(b, "ar_rmsnorm_had_quant_i8g") != 0;
        if (fuse_ar_ln) ms.cfg.no_reduce = 1;
        Geom ge = gl;
        ge.n_ff_all = s.expert_ff;
        MoeQ::Wire mw = w.moe;
        mw.h = w.lat;
        mw.route = w.shortcut.x;
        RAD_ARCH_TRY(moe.declare(b, nm, ge, l, mw, ms, false, false));

        /* Probe fc2 before declaring the latent norm so we know whether fc2 consumes the BF16
         * plane (`w.ln.x`) or rotated int8 codes (`w.ln.cq`), and whether column sharding is valid
         * (only quantized gemm_nt_q supports column-sliced inputs). */
        if (!fc2.mapped)
            RAD_ARCH_TRY(fc2.probe(b, nm, g, lat_out,
                                   { nm.ckpt("%s.routed_expert_up_proj.weight", pre) }));
        const bool fc2_needs_x = fc2.reads_x && !(w.ln.q8_fed && fc2.probed_i8);
        fc2_write_x_ = fc2_needs_x;

        /* ---- routed_expert_norm over the (whole) latent sum, then routed_expert_up_proj back to
         * the hidden width (§4.3). */
        op_ar_ln = 0;
        op_ar_gather_ln = 0;
        {
            const char* nn = nm.f("blk.%d.ffn_latent_norm.weight", l);
            RAD_ARCH_TRY(map_copy(b, nn, nm.ckpt("%s.routed_expert_norm.weight", pre)));
            w_lnorm = decl_w(b, nn, RAD_F32, { s.latent }, RAD_ACCESS_PER_TOKEN, RAD_SHARD_NONE,
                             grp);
            if (!w_lnorm) return RAD_E_INVAL;
            if (fuse_ar_ln) {
                const int64_t gmax = std::min<int64_t>(pass_rows(g, cfg), 64);
                if (rad_op_declared(b, "ar_gather_rmsnorm_had_quant_i8g") != 0) {
                    const rad_buf idx_buf = moe.scatter_inv ? w.moe.inv : w.moe.sorted;
                    const RadParam gps[] = {
                        RAD_RANGE("M", 1, gmax),
                        RAD_INT("n", s.latent),
                        RAD_INT("top_k", s.top_k),
                        RAD_F64("eps", s.eps),
                        RAD_INT("group", w.ln.cg()),
                        RAD_INT("world_size", g.world),
                        RAD_STR("dtype", "bf16"),
                        RAD_F64("wadd", 0.0),
                        RAD_INT("wire", 0),
                        RAD_INT("inv_given", moe.scatter_inv ? 1 : 0),
                        RAD_INT("overlap", 1),
                    };
                    const int ngp = (int)(sizeof gps / sizeof gps[0]) - (cfg.overlap_lane ? 0 : 1);
                    op_ar_gather_ln = rw(b, rad_decl_op(b, "ar_gather_rmsnorm_had_quant_i8g",
                                                        gps, ngp, &w_lnorm, 1),
                                         { w.moe.edn, w.moe.ew, idx_buf },
                                         { w.ln.cq(), w.ln.cs(), w.ln.x });
                    if (op_ar_gather_ln) {
                        moe.gather_out_rows = gmax;
                        moe.gather_out_rows6 = gmax;
                    }
                }
                if (!op_ar_gather_ln || gmax < g.max_tok) {
                    const RadParam lps[] = {
                        RAD_RANGE("M", 1, g.max_tok),
                        RAD_INT("n", s.latent),
                        RAD_F64("eps", s.eps),
                        RAD_INT("group", w.ln.cg()),
                        RAD_INT("world_size", g.world),
                        RAD_STR("dtype", "bf16"),
                        RAD_F64("wadd", 0.0),
                        RAD_INT("overlap", 1),
                    };
                    const int nlp = (int)(sizeof lps / sizeof lps[0]) - (cfg.overlap_lane ? 0 : 1);
                    op_ar_ln = rw(b, rad_decl_op(b, "ar_rmsnorm_had_quant_i8g",
                                                 lps, nlp, &w_lnorm, 1),
                                  { w.lat.x }, { w.ln.cq(), w.ln.cs(), w.ln.x, w.lat.x });
                    if (!op_ar_ln) return RAD_E_INVAL;
                }
            } else {
                Geom gn = g;
                gn.eps = s.eps;
                RAD_ARCH_TRY(ln_nq.declare(b, gn, w_lnorm, w.lat.x, w.ln, s.latent));
            }
        }
        const bool sh_sh = mistrallarge5_shard_mlp(g, s.shared_ff);
        const bool sh_fc2 = sh_sh && !fc2_needs_x && mistrallarge5_shard_fc2(g, s, w.ln);
        if (sh_fc2) {
            const int64_t lk = s.latent / g.world;
            fc2.a_full_k = s.latent;
            fc2.a_col_off = (int64_t)g.rank * lk;
            RAD_ARCH_TRY(fc2.declare(b, nm, g, lat_out, s.embd, lk, RAD_SHARD_COL, grp,
                                     { nm.ckpt("%s.routed_expert_up_proj.weight", pre) }, w.ln,
                                     w.out, 0, {}, fc2.a_col_off, fc2.a_col_off + lk));
        } else {
            RAD_ARCH_TRY(fc2.declare(b, nm, g, lat_out, s.embd, s.latent,
                                     RAD_SHARD_NONE, grp,
                                     { nm.ckpt("%s.routed_expert_up_proj.weight", pre) }, w.ln,
                                     w.out));
        }

        /* ---- the shared expert over ffn_in (§4.4), and the combine/reduction (§4.5). */
        RAD_ARCH_TRY(shared.declare(b, nm, g, l, sh_up, sh_dn,
                                    nm.ckpt("%s.shared_experts.w1.weight", pre),
                                    nm.ckpt("%s.shared_experts.w2.weight", pre), s.shared_ff,
                                    s.clamp, w.in, w.sup, w.sff, w.sout, sh_sh));
        op_add = op_shared_ar = op_trunk_ar = 0;
        needs_reduce_ = false;
        if (sh_fc2 && sh_sh) {
            if (cfg.own_reduce) {
                /* Both branch outputs are TP partials: combine locally, then one collective. */
                op_add = rw(b, RAD_OP(b, "add",
                                      RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok), RAD_INT("n", s.embd),
                                                 RAD_STR("dtype", "bf16")),
                                      RAD_NOWEIGHTS),
                            { w.out, w.sout }, { w.out });
                op_trunk_ar = decl_all_reduce(b, g, w.out);
                if (!op_add || !op_trunk_ar) return RAD_E_INVAL;
            } else {
                /* Caller fuses local (out + sout) + exact all-reduce + wide-residual write. */
                needs_reduce_ = true;
            }
        } else {
            if (sh_sh) {
                op_shared_ar = decl_all_reduce(b, g, w.sout);
                if (!op_shared_ar) return RAD_E_INVAL;
            }
            if (cfg.combine) {
                op_add = rw(b, RAD_OP(b, "add",
                                      RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok), RAD_INT("n", s.embd),
                                                 RAD_STR("dtype", "bf16")),
                                      RAD_NOWEIGHTS),
                            { w.out, w.sout }, { w.out });
                if (!op_add) return RAD_E_INVAL;
            }
        }
        return RAD_OK;
    }

    /* shortcut, in -> out (and sout), overwriting both. In declaration order. */
    void step(RadCtx* c, const RadBatch* batch) const { step_impl(c, batch, batch->n_tok); }
    /* The same over the first `T` rows of the wires only (the MTP head's history pass runs its
     * MoE at the proposal rows, gathered to the front: rad_block_ml5_mtp.h). */
    void step_rows(RadCtx* c, int64_t T) const { step_impl(c, nullptr, T); }

    /* Composable phases for dual-lane overlap on shortcut blocks (can_overlap() == true):
     *   1. step_routed_compute: reads w.shortcut, writes w.lat & w.moe.* (0 collectives)
     *   2. step_routed_ar_norm: reads w.moe.{edn,ew,inv/sorted} or w.lat.x, writes w.ln.* (1 AR)
     *   3. step_shared:         reads w.in, writes w.sup, w.sff.*, w.sout (0 collectives)
     *   4. step_routed_finish:  reads w.ln, writes w.out (fc2) */
    void step_routed_compute(RadCtx* c, const RadBatch* batch, int64_t T) const {
        if (op_fc1_qfp8 && T <= fc1_qfp8_rows) {
            RAD_ISSUE_N(c, op_fc1_qfp8, T,
                        brows(w.shortcut.cq(), T), brows(w.shortcut.cs(), T),
                        RAD_W(fc1.w), RAD_W(fc1.ws),
                        brows(w.lat.q, T), brows(w.lat.s, T),
                        RAD_NONE);
        } else {
            fc1.step(c, w.shortcut, w.lat.x, T);
            lat_q.step(c, T);
        }
        if (batch) moe.step(c, batch);
        else       moe.step_rows(c, T);
    }

    void step_routed_ar_norm(RadCtx* c, int64_t T) const {
        if (op_ar_gather_ln && T <= moe.gather_out_rows) {
            const int64_t k = s.top_k;
            RAD_ISSUE_N(c, op_ar_gather_ln, T,
                        brows(w.moe.edn, T * k),
                        brows(w.moe.ew, T),
                        brows(moe.scatter_inv ? w.moe.inv : w.moe.sorted, T * k),
                        RAD_W(w_lnorm),
                        brows(w.ln.cq(), T),
                        brows(w.ln.cs(), T),
                        fc2_write_x_ ? brows(w.ln.x, T) : RAD_NONE,
                        RAD_NONE);
        } else if (op_ar_ln) {
            RAD_ISSUE_N(c, op_ar_ln, T, brows(w.lat.x, T), RAD_NONE, RAD_W(w_lnorm),
                        brows(w.ln.cq(), T), brows(w.ln.cs(), T),
                        fc2_write_x_ ? brows(w.ln.x, T) : RAD_NONE);
        } else {
            ln_nq.step(c, T, w_lnorm, w.lat.x, w.ln);
        }
    }

    void step_shared(RadCtx* c, int64_t T) const {
        shared.step(c, T);
    }

    void step_routed_finish(RadCtx* c, int64_t T) const {
        fc2.step(c, w.ln, w.out, T);
    }

private:
    void step_impl(RadCtx* c, const RadBatch* batch, int64_t T) const {
        step_routed_compute(c, batch, T);
        step_routed_ar_norm(c, T);
        step_routed_finish(c, T);
        step_shared(c, T);
        if (op_shared_ar) RAD_ISSUE_N(c, op_shared_ar, T * s.embd, brows(w.sout, T), RAD_NONE);
        if (op_add)
            RAD_ISSUE_N(c, op_add, T, brow_slice(w.out, 0, T, s.embd),
                        brow_slice(w.sout, 0, T, s.embd), brow_slice(w.out, 0, T, s.embd));
        if (op_trunk_ar) RAD_ISSUE_N(c, op_trunk_ar, T * s.embd, brows(w.out, T), RAD_NONE);
    }
};

}  /* namespace arch */
}  /* namespace rad */

#endif /* RAD_BLOCK_NEMOCHONK_LATENT_MOE_H */
