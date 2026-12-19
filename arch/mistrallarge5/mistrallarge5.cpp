/* mistrallarge5 -- Mistral Large 5: NemoChonk-Nano-95B-A7B-Preview (Mistral consolidated release:
 * params.json, consolidated-*.safetensors), the language model, text only. NemoChonk-Flash uses
 * the same architecture with other variant keys (read_shape refuses the ones not written yet).
 *
 * The math is specified in nemochonk-ref/spec/ (skeleton.md for everything in this file; gdp.md,
 * attention.md and moe.md for the three blocks it calls). vLLM's mistral_large5 is the reference
 * implementation (skeleton.md §0).
 *
 * ============================== THE SCHEDULE ==============================
 *
 * `hybrid_layer_pattern` has one character a SUBLAYER (72): `M` a GDP linear-attention mixer, `*` a
 * sparse-attention (SDSA) mixer, `-` a dense FFN, `E` a shortcut MoE. A BLOCK is a mixer and the
 * FFN symbol right after it, if any (skeleton.md §2.1): 40 blocks, 4 `M-`, 8 `M`, 8 `*E`, 20 `ME`.
 * Checkpoint names use the sublayer index: a mixer's tensors sit under its own index, a dense
 * FFN's under the `-` index, and every MoE tensor of a `*E`/`ME` block under the MIXER's index
 * (the `E` index holds no tensors; skeleton.md §2.2,).
 *
 * ============================== THE WIDE RESIDUAL ==============================
 *
 * Three streams in one [T, 3 x 3072] row (rad_block_wide_resid.h). The embedding enters every
 * stream; each block (skeleton.md §3.5):
 *
 *   M / *     x = norm(read(S))  ->  mixer  ->  write(S)
 *   M-        then  x = norm(read(S))  ->  dense FFN  ->  write(S)
 *   ME / *E   x_mix = norm(read(S)), x_route = norm(shortcut_read(S)), both of the block input;
 *             mixer -> write(S); x_ffn = norm(read(S));
 *             U = routed(x_route) + shared(x_ffn)  ->  write(S)
 *
 * and the final read, the model norm and the untied head close it (skeleton.md §3.6, fp32 logits
 * from bf16 operands). Every read and norm runs redundantly on every rank: the branch outputs are
 * all-reduced by their blocks, so the streams stay identical with no collective of their own.
 *
 * ============================== WHAT IS HERE AND WHAT IS NOT ==============================
 *
 * This file: the schedule, the metadata contract and its refusals, the wide residual's wiring, the
 * embedding, the head, and the checkpoint name map for all of them. The blocks are the GDP mixer
 * (rad_block_gdp.h, GdpQ), the sparse attention (rad_block_sdsa.h, Sdsa), the shortcut latent MoE
 * (rad_block_latent_moe.h, NemoChonkMoe) and the replicated clamped-relu^2 FFN (NemoChonkDense).
 * The MTP head (`mtp_*`, `mtp_layers.0.*`; mtp_vision_io.md §1) is a serial drafter
 * (rad_block_ml5_mtp.h, Ml5Mtp) around one more Sdsa and NemoChonkMoe at layer index n_sub (72),
 * declared when the deployment speculates (rad_ctx_draft_head) and by rad-convert, which declares
 * at max_spec 4 and so keeps the head's tensors. Speculation runs the GDP trunk's verify in the
 * anchor form (rad_block_gdp.h). The Pixtral tower (`vision_encoder.*`, `pre_mm_projector_norm`,
 * `patch_merger`, `vision_language_adapter`; rad_block_vision.h, PixtralNative) is declared when the
 * deployment
 * gives the encoder a pass (RadBuildCtx::max_enc_patches) and the checkpoint carries it: its rows
 * replace the [IMG] placeholders' embeddings before the embedding's reduce (mtp_vision_io.md §2.5;
 * [IMG_BREAK]/[IMG_END] keep their text embeddings). The MTP head scatters the same rows into its
 * own embedding (ImageRows).
 *
 * ============================== THE METADATA CONTRACT ==============================
 *
 * There is no params.json reader in the core (), so the container's metadata
 * comes from a synthetic config.json: HF-style keys for RadModelMeta's typed fields
 * (num_hidden_layers 72 = the pattern's length, hidden_size, num_attention_heads 16,
 * num_key_value_heads 1, head_dim 256, intermediate_size 12288 (the dense FFN), vocab_size,
 * rms_norm_eps 1e-5, rope_theta) and params.json's own blocks, flattened by dotted path under
 * their params.json names: `hybrid_layer_pattern`, `gdp.*`, `dsa.*`, `moe.*`,
 * `residual.wide_residual.*`, `ffn_type`, `squared_relu_tanh_clamp_scale`, `tied_embeddings`,
 * `softmax_tanh_gating`, ... (read_shape lists every one it reads). The arch id comes from the
 * checkpoint reader (core/format/checkpoint.cpp): `mistrallarge5` for both the params.json form and
 * an HF config whose architectures name MistralLarge5ForCausalLM. Booleans flatten to 1/0 and JSON
 * nulls are absent (core/format/checkpoint.cpp). */
#include <arch/rad_linear.h>

#include "rad_block_wide_resid.h"
#include "rad_block_gdp.h"
#include "rad_block_sdsa.h"
#include "rad_block_latent_moe.h"
#include "chat.h"
#include "rad_block_vision.h"
#include "rad_block_ml5_mtp.h"

#include <cmath>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

namespace mistrallarge5 {
using namespace rad::arch;

/* The release's MTP depth (params.json mtp.n_layers = 1): its one layer, mtp_layers.0, owns weight
 * group and layer index n_sub; anything grouped after the trunk starts past it. */
constexpr int kMtpLayers = 1;

/* One block of the schedule: its mixer, its FFN, and the sublayer indices the checkpoint uses. */
struct Block {
    char mixer = 'M';   /* 'M' GDP, '*' SDSA */
    char ffn = 0;       /* 0 none, '-' dense, 'E' shortcut MoE */
    int  mix = 0;       /* the mixer's sublayer index: its tensors, its KV binding */
    int  ffn_at = -1;   /* the sublayer whose index names the FFN's tensors */
};

/* The released geometry this graph is written for; a checkpoint that differs is refused by name. */
struct Shape {
    int64_t n_embd = 0, n_sub = 0, ff_dense = 0;
    double  clamp = 0.0;
    std::string pattern;
    std::vector<Block> blocks;
    WideResid::Config wr{};
    GdpQ::Config      gdp{};          /* the checkpoint's heads (n_head = n_head_all); a rank splits */
    NemoChonkFfnShape moe{};          /* the routed and shared geometry (dense_ff = the `-` width) */
    int n_gdp = 0, n_sdsa = 0, n_dense = 0, n_moe = 0;
    int n_mtp = 0;                    /* mtp.n_layers: 1 when the checkpoint carries the head */
    /* dsa.fp8_kv_cache: the trunk's core cache is the 528-byte FP8 row in the checkpoint's own
     * serving. mtp.dsa.fp8_kv_cache 0: the MTP head keeps bf16 even when trunk uses fp8. */
    bool fp8_kv = false, mtp_kv_bf16 = false;
};

static const char* gets(const RadModelMeta* m, const char* k) { return rad_meta_gets(m, k, ""); }
static bool has(const RadModelMeta* m, const char* k) { return rad_meta_gets(m, k, nullptr); }
static bool is(const RadModelMeta* m, const char* k, const char* v) {
    return !std::strcmp(gets(m, k), v);
}
/* Any key under `k.`: the checkpoint reader (core/format/checkpoint.cpp flatten_json) turns a
 * JSON object into its dotted children and never stores the bare key, so a setting Mistral gives
 * as an object (yarn, llama_4_scaling, kv_sharing -- vllm-fork transformers_utils/configs/
 * mistral.py) is visible only through them. A JSON null is not stored at all. */
static bool has_child(const RadModelMeta* m, const char* k) {
    const size_t n = std::strlen(k);
    for (int i = 0; i < m->n_kv; ++i) {
        const char* key = m->kv_key[i];
        if (key && !std::strncmp(key, k, n) && key[n] == '.') return true;
    }
    return false;
}
/* A flag or optional setting that must be off: absent (JSON null), empty, 0 or false, and not an
 * object with any child set (an object-valued setting such as yarn is on whatever it holds). */
static bool off(const RadModelMeta* m, const char* k) {
    if (has_child(m, k)) return false;
    const char* v = rad_meta_gets(m, k, nullptr);
    return !v || !*v || !std::strcmp(v, "0") || !std::strcmp(v, "false") ||
           !std::strcmp(v, "False") || !std::strcmp(v, "None") || !std::strcmp(v, "null");
}

/* The pattern into blocks (vLLM's layer_pattern.py:19-52): a mixer opens a block, an FFN symbol
 * attaches to the mixer right before it. */
static bool parse_pattern(const std::string& p, std::vector<Block>& out) {
    out.clear();
    for (size_t i = 0; i < p.size(); ++i) {
        const char c = p[i];
        if (c == 'M' || c == '*') {
            Block bl;
            bl.mixer = c;
            bl.mix = (int)i;
            out.push_back(bl);
        } else if (c == '-' || c == 'E') {
            if (out.empty() || out.back().ffn || out.back().mix != (int)i - 1) return false;
            out.back().ffn = c;
            /* The MoE's tensors are stored under the mixer's index (moe.shortcut_moe_pos1). */
            out.back().ffn_at = c == 'E' ? out.back().mix : (int)i;
        } else {
            return false;
        }
    }
    return !out.empty();
}

static int read_shape(const RadModelMeta* meta, Shape& s) {
    s.n_embd = meta->n_embd;
    s.pattern = gets(meta, "hybrid_layer_pattern");
    s.n_sub = (int64_t)s.pattern.size();
    const bool pattern_ok = parse_pattern(s.pattern, s.blocks);
    for (const Block& bl : s.blocks) {
        s.n_gdp += bl.mixer == 'M';
        s.n_sdsa += bl.mixer == '*';
        s.n_dense += bl.ffn == '-';
        s.n_moe += bl.ffn == 'E';
    }
    s.ff_dense = meta->n_ff;
    s.clamp = rad_meta_getf(meta, "squared_relu_tanh_clamp_scale", 0.0);

    s.n_mtp = (int)rad_meta_geti(meta, "mtp.n_layers", 0);
    s.fp8_kv = rad_meta_geti(meta, "dsa.fp8_kv_cache", 0) != 0;
    s.mtp_kv_bf16 = has(meta, "mtp.dsa.fp8_kv_cache") &&
                    rad_meta_geti(meta, "mtp.dsa.fp8_kv_cache", 0) == 0;
    s.wr.streams = rad_meta_geti(meta, "residual.wide_residual.num_residuals", 0);
    s.wr.max_forget = rad_meta_getf(meta, "residual.wide_residual.retention.max_forget", -1.0);

    s.gdp.n_head_all = rad_meta_geti(meta, "gdp.n_qk_heads", 0);
    s.gdp.n_head = s.gdp.n_head_all;
    s.gdp.head_k = rad_meta_geti(meta, "gdp.qk_head_dim", 0);
    s.gdp.head_v = rad_meta_geti(meta, "gdp.v_head_dim", 0);
    s.gdp.conv_width = rad_meta_geti(meta, "gdp.conv_kernel_size", 0);
    s.gdp.householder = rad_meta_geti(meta, "gdp.num_householder", 0);
    s.gdp.norm_eps = meta->rms_eps;

    s.moe.embd = s.n_embd;
    s.moe.dense_ff = s.ff_dense;
    s.moe.experts = rad_meta_geti(meta, "moe.num_experts", 0);
    s.moe.top_k = rad_meta_geti(meta, "moe.num_experts_per_tok", 0);
    s.moe.latent = rad_meta_geti(meta, "moe.expert_latent_dim", 0);
    s.moe.expert_ff = rad_meta_geti(meta, "moe.expert_hidden_dim", 0);
    s.moe.shared_ff = s.moe.expert_ff * rad_meta_geti(meta, "moe.num_shared_experts", 0);
    s.moe.route_scale = rad_meta_getf(meta, "moe.routed_scale", 0.0);
    s.moe.clamp = s.clamp;
    s.moe.eps = meta->rms_eps;

    /* dsa.sharing: one entry a sublayer, `full` exactly at the `*` sublayers (each SDSA layer has
     * its own indexer, skeleton.md §2.3). Absent is the same reading. */
    bool sharing_ok = true;
    {
        int64_t i = 0;
        for_each_token(gets(meta, "dsa.sharing"), [&](const char* t, size_t n) {
            const bool star = i < s.n_sub && s.pattern[(size_t)i] == '*';
            sharing_ok = sharing_ok && token_is(t, n, star ? "full" : "off");
            ++i;
            return true;
        });
        sharing_ok = sharing_ok && (i == 0 || i == s.n_sub);
    }
    /* The variant keys Flash differs from Nano by. Nano serves a null decay lower bound and a
     * score-space router bias; a value for either is a different model, and its math is not
     * written here, so it is refused by name. */
    if (s.n_gdp && has(meta, "gdp.decay.lower_bound")) {
        fprintf(stderr, "radiance: mistrallarge5: gdp.decay.lower_bound is %s; this plugin serves "
                        "null (NemoChonk-Nano), a bounded decay is not written yet\n",
                gets(meta, "gdp.decay.lower_bound"));
        return RAD_E_UNSUPPORTED;
    }
    if (s.n_moe && has(meta, "moe.router_bias_space") &&
        !is(meta, "moe.router_bias_space", "score")) {
        fprintf(stderr, "radiance: mistrallarge5: moe.router_bias_space is %s; this plugin serves "
                        "score (NemoChonk-Nano), a logit-space router bias is not written yet\n",
                gets(meta, "moe.router_bias_space"));
        return RAD_E_UNSUPPORTED;
    }
    const bool any_sdsa = s.n_sdsa > 0, any_moe = s.n_moe > 0;
    const struct {
        const char* what;
        bool ok;
    } need[] = {
        { "a hybrid_layer_pattern of M, *, - and E, each - or E right after a mixer",
          pattern_ok },
        { "num_hidden_layers equal to the pattern's sublayer count",
          pattern_ok && meta->n_layers == s.n_sub },
        { "megatron layer naming", !has(meta, "layer_naming_convention") ||
                                       is(meta, "layer_naming_convention", "megatron") },
        { "a wide residual of 1 to 8 streams with max_forget in [0, 1]",
          WideResid::config_ok(s.wr) },
        { "replicated embeddings into the streams (wide_embedding false)",
          off(meta, "residual.wide_residual.wide_embedding") },
        { "no residual discount", off(meta, "residual.residual_discount") },
        { "a residual stream in the activation dtype (residual_in_fp32 false)",
          off(meta, "residual_in_fp32") },
        { "untied embeddings", off(meta, "tied_embeddings") && off(meta, "tie_word_embeddings") },
        { "no logit soft-cap (softmax_tanh_gating null)", off(meta, "softmax_tanh_gating") },
        { "no llama-4 attention scaling, YaRN, ssmax scaling or KV sharing",
          off(meta, "llama_4_scaling") && off(meta, "yarn") && off(meta, "ssmax_scaling") &&
              off(meta, "kv_sharing") && off(meta, "lerope") },
        { "no q LoRA (the SDSA core is plain MQA)", off(meta, "q_lora_rank") },
        { "squared_relu FFNs with a positive tanh clamp scale",
          is(meta, "ffn_type", "squared_relu") && s.clamp > 0 && std::isfinite(s.clamp) },
        { "a dense FFN width (intermediate_size) of whole 128-column blocks",
          s.n_dense == 0 || (s.ff_dense > 0 && s.ff_dense % RAD_SCALE_GROUP == 0) },
        { "GDP heads: qk and v head counts, dims, a conv width and Householder steps",
          s.n_gdp == 0 || (s.gdp.n_head_all > 0 &&
                           rad_meta_geti(meta, "gdp.n_v_heads", 0) == s.gdp.n_head_all &&
                           s.gdp.head_k > 0 && s.gdp.head_v > 0 && s.gdp.conv_width > 1 &&
                           s.gdp.householder >= 1) },
        { "a mamba2 output gate and softplus decay",
          s.n_gdp == 0 || (is(meta, "gdp.output_gate", "mamba2") &&
                           is(meta, "gdp.decay.activation", "softplus")) },
        { "NoPE sparse attention (dsa.rope_head_dim 0, nope)",
          !any_sdsa || (rad_meta_geti(meta, "dsa.rope_head_dim", -1) == 0 &&
                        (!has(meta, "nope") || is(meta, "nope", "nope"))) },
        { "an indexer of 4 heads x 128 with a top-2048 selection and a 1e-6 norm eps",
          !any_sdsa || (rad_meta_geti(meta, "dsa.n_heads", 0) == Sdsa::kIdxHeads &&
                        rad_meta_geti(meta, "dsa.head_dim", 0) == Sdsa::kIdxDim &&
                        rad_meta_geti(meta, "dsa.topk", 0) == Sdsa::kTopk &&
                        rad_meta_getf(meta, "dsa.norm_eps", 0.0) == Sdsa::kIdxEps &&
                        off(meta, "dsa.ssmax_scaling")) },
        { "dsa.sharing full exactly at the sparse-attention sublayers", sharing_ok },
        { "NORMALIZED_SIGMOID routing with a score-space load-balancing bias",
          !any_moe || (is(meta, "moe.renorm_strategy", "NORMALIZED_SIGMOID") &&
                       is(meta, "moe.router_bias_space", "score") &&
                       !off(meta, "moe.use_load_balancing_bias")) },
        { "ungrouped routing every layer", !any_moe ||
              (rad_meta_geti(meta, "moe.num_expert_groups", 1) == 1 &&
               rad_meta_geti(meta, "moe.num_expert_groups_per_tok", 1) == 1 &&
               rad_meta_geti(meta, "moe.route_every_n", 1) == 1) },
        { "routed experts (at most 512) with a top-k, a latent with its RMSNorm, one shared "
          "expert and a positive routed scale",
          !any_moe || (s.moe.experts > 0 && s.moe.experts <= 512 && s.moe.top_k > 0 &&
                       s.moe.top_k <= s.moe.experts && s.moe.latent > 0 &&
                       !off(meta, "moe.expert_latent_rms_norm") && s.moe.expert_ff > 0 &&
                       rad_meta_geti(meta, "moe.num_shared_experts", 0) == 1 &&
                       s.moe.route_scale > 0) },
        { "the shortcut MoE in position 1 (moe.shortcut_moe_pos1)",
          !any_moe || !off(meta, "moe.shortcut_moe_pos1") },
    };
    for (const auto& n : need)
        if (!n.ok) {
            fprintf(stderr, "radiance: mistrallarge5: this plugin serves %s, and the checkpoint "
                            "differs\n", n.what);
            return RAD_E_UNSUPPORTED;
        }
    return RAD_OK;
}

/* The MTP head this plugin serves (mtp_vision_io.md §1.1): one layer, megatron input norms, a
 * NoPE sparse-attention mixer with its own indexer at the trunk's geometry, and a shortcut MoE at
 * the trunk's MoE geometry (the draft config inherits every other key from the text config). A
 * missing `mtp.*` key reads as the release's value; a stated different one is refused by name. */
static int check_mtp(const RadModelMeta* m) {
    auto str_is = [&](const char* k, const char* v) { return !has(m, k) || is(m, k, v); };
    auto int_is = [&](const char* k, int64_t v) { return !has(m, k) || rad_meta_geti(m, k, v) == v; };
    auto on = [&](const char* k) { return !has(m, k) || !off(m, k); };
    const struct {
        const char* what;
        bool ok;
    } need[] = {
        { "one MTP layer (mtp.n_layers 1)", rad_meta_geti(m, "mtp.n_layers", 0) == 1 },
        { "megatron input norms (mtp.norm_strategy)", str_is("mtp.norm_strategy", "megatron") },
        { "a shortcut MoE layer (mtp.is_moe, mtp.shortcut_moe)",
          on("mtp.is_moe") && on("mtp.shortcut_moe") },
        { "NoPE attention (mtp.nope)", str_is("mtp.nope", "nope") &&
                                           int_is("mtp.dsa.rope_head_dim", 0) },
        { "an indexer of 4 heads x 128, top-2048, norm eps 1e-6, unshared",
          int_is("mtp.dsa.n_heads", Sdsa::kIdxHeads) && int_is("mtp.dsa.head_dim", Sdsa::kIdxDim) &&
              int_is("mtp.dsa.topk", Sdsa::kTopk) &&
              (!has(m, "mtp.dsa.norm_eps") ||
               rad_meta_getf(m, "mtp.dsa.norm_eps", 0.0) == Sdsa::kIdxEps) &&
              !has(m, "mtp.dsa.sharing") && !has_child(m, "mtp.dsa.sharing") &&
              off(m, "mtp.dsa.ssmax_scaling") },
        { "a sequential MTP head (no mtp.dspark, no ragged attention)",
          off(m, "mtp.dspark") && off(m, "mtp.ragged_attention") },
    };
    for (const auto& n : need)
        if (!n.ok) {
            fprintf(stderr, "radiance: mistrallarge5: the MTP head served is %s, and the "
                            "checkpoint's differs\n", n.what);
            return RAD_E_UNSUPPORTED;
        }
    return RAD_OK;
}

/* One all-reduce of [rows, n_embd] in place, or 0 at one rank. */
static rad_op reduce(RadBuilder* b, const Geom& g, rad_buf x, bool exact = false) {
    if (g.world <= 1) return 0;
    return rw(b, RAD_OP(b, "all_reduce",
                        RAD_PARAMS(RAD_INT("world_size", g.world),
                                   RAD_RANGE("numel", g.n_embd, g.max_tok * g.n_embd),
                                   RAD_STR("dtype", g.dtype),
                                   RAD_INT("exact", exact ? 1 : g.wire_exact),
                                   RAD_INT("min_bytes", g.wire_min_bytes)),
                        RAD_NOWEIGHTS),
              { x }, { x });
}

/* A block's declared pieces, in issue order. */
struct Layer {
    Block          bl{};
    WideRead       mix_read{}, route_read{}, ffn_read{};
    WideWrite      mix_write{}, ffn_write{};
    WideJunction   mix_junc{}, ffn_junc{};
    GdpQ           gdp{};
    Sdsa           sdsa{};
    NemoChonkDense dense{};
    NemoChonkMoe   moe{};
};

struct Model {
    Names nm{};
    Geom  g{};
    Shape s{};
    std::vector<Layer> layers;
    /* This rank's GDP geometry (whole heads), and the per-model state and conv groups. */
    GdpQ::Config gdp_cfg{};
    rad_kvgroup  gdp_state = 0, gdp_conv = 0;
    GdpQ::Wire   gdp_wire{};
    Sdsa::Wire   sdsa_wire{};
    Sdsa::Caches sdsa_caches{};
    Sdsa::Config sdsa_cfg{};
    NemoChonkDense::Wire dense_wire{};
    NemoChonkMoe::Config moe_cfg{};
    NemoChonkMoe::Wire   moe_wire{};
    NemoChonkFfnShape    moe_shape{};
    /* An int8 trunk (i8 codes, a scale per 128 or IQ8R's 256 of K), from the first dense FFN's w2;
     * a bf16 trunk sets Geom::w_bf16 instead. */
    bool    trunk_i8 = false;
    bool    dual_lane = false;
    int64_t trunk_g8 = RAD_SCALE_GROUP;
    rad_buf embd = 0, S = 0, rd = 0, y = 0, final_hidden = 0, logit_input = 0, logits = 0;
    ActQ    act{}, route{};
    rad_weight token = 0, head = 0;
    rad_op  embed = 0, embed_ar = 0, gather = 0, head_op = 0;
    /* The vision tower and the scatter of its rows into the embedding (0 when not declared). */
    PixtralNative vision{};
    ImageRows     inject{};
    WideEnter        enter{};
    const WideWrite* tail_write = nullptr;
    WideReadout      readout{};
    /* The draft head and its layer (index n_sub), declared only when the deployment speculates. */
    bool         want_mtp = false, have_mtp = false;
    Ml5Mtp       mtp{};
    Sdsa         mtp_sdsa{};
    Sdsa::Config mtp_sdsa_cfg{};
    Sdsa::Caches mtp_caches{};   /* its own core group when its row differs from the trunk's */
    NemoChonkMoe mtp_moe{};
};
static std::unique_ptr<Model> models[MAX_SLOTS];
static thread_local std::unique_ptr<Model> probe_model;

/* The trunk's format, read off the first dense FFN's w2 (its probe makes the name map, so the
 * block's declare does not probe it again): plain bf16 (the release as stored) or int8 (the IQ8R
 * recipe). Anything else is refused: the release's MXFP8 pairs are not served (), and block fp8 has no recipe here. */
static int probe_trunk(RadBuilder* b, Model& m) {
    for (Layer& lay : m.layers) {
        if (lay.bl.ffn != '-') continue;
        const int j = lay.bl.ffn_at;
        const char* dn = m.nm.f("blk.%d.ffn_down", j);
        RAD_ARCH_TRY(lay.dense.mlp.down.probe(b, m.nm, m.g, dn,
                                              { m.nm.ckpt("layers.%d.ffn.ffn.w2.weight", j) }));
        RadEncoding e{};
        const bool known = weight_enc(b, m.nm.f("%s.weight", dn), &e);
        const bool plain = known && rad_enc_is(&e, "plain") && e.n_planes == 1 &&
                           e.plane[0].dtype == RAD_BF16;
        m.trunk_i8 = lay.dense.mlp.down.probed_i8;
        m.trunk_g8 = lay.dense.mlp.down.probed_g8;
        m.g.w_bf16 = plain;
        if (!plain && !m.trunk_i8) {
            fprintf(stderr, "radiance: mistrallarge5: the trunk linears are served as plain bf16 "
                            "(the release as stored) or int8 (the IQ8R recipe); '%s' is neither\n",
                    m.nm.ckpt("layers.%d.ffn.ffn.w2.weight", j));
            return RAD_E_UNSUPPORTED;
        }
        return RAD_OK;
    }
    /* No dense FFN: the trunk's form is the mixers' business. */
    m.g.w_bf16 = true;
    return RAD_OK;
}

/* The two per-model state groups of the GDP mixers: the recurrent state (f32, whole heads a rank,
 * [head_v, head_k] per head) and the causal conv window (bf16, this rank's conv channels). */
static int declare_gdp_groups(RadBuilder* b, Model& m) {
    RadKVGroupDecl st{};
    st.kind = RAD_KV_LINEAR;
    st.dtype = RAD_F32;
    st.n_head_kv = m.gdp_cfg.n_head;
    st.state_dim[0] = m.gdp_cfg.head_v;
    st.state_dim[1] = m.gdp_cfg.head_k;
    m.gdp_state = rad_decl_kv_group(b, m.nm.f("kv_gdp_state"), &st);
    RadKVGroupDecl cv{};
    cv.kind = RAD_KV_CONV;
    cv.dtype = RAD_BF16;
    cv.n_head_kv = 1;
    cv.head_dim = m.gdp_cfg.conv_dim();
    cv.conv_width = m.gdp_cfg.conv_width;
    m.gdp_conv = rad_decl_kv_group(b, m.nm.f("kv_gdp_conv"), &cv);
    return m.gdp_state && m.gdp_conv ? RAD_OK : RAD_E_INVAL;
}

static int buffers(RadBuilder* b, Model& m) {
    auto& g = m.g;
    auto& s = m.s;
    auto& nm = m.nm;
    const int64_t T = g.max_tok, E = g.n_embd;
    auto bf = [&](const char* n, std::initializer_list<int64_t> shape) {
        return decl_b(b, nm.f("%s", n), RAD_BF16, shape);
    };
    m.embd = bf("embed", { T, E });
    m.S = bf("wres", { T, s.wr.streams * E });
    m.rd = bf("wres_read", { T, E });
    m.y = bf("branch", { T, E });
    m.act.x = bf("normed", { T, E });
    RAD_ARCH_TRY(m.act.declare_pair(b, nm, g, "normed", E, 0, m.trunk_i8, m.trunk_g8,
                                    "rmsnorm_had_quant_i8g"));
    const bool need_moe = s.n_moe || m.want_mtp, need_sdsa = s.n_sdsa || m.want_mtp;
    if (need_moe) {
        m.route.x = bf("route_normed", { T, E });
        RAD_ARCH_TRY(m.route.declare_pair(b, nm, g, "route_normed", E, 0, m.trunk_i8, m.trunk_g8,
                                          "rmsnorm_had_quant_i8g"));
    }
    m.final_hidden = decl_b(b, nm.f("final_hidden"), RAD_BF16, { T, E }, RAD_BUF_PERSIST);
    m.logit_input = bf("logit_input", { g.max_logit_rows, E });
    m.logits = decl_b(b, nm.f("logits"), RAD_F32, { g.max_logit_rows, g.n_vocab });
    RAD_ARCH_TRY(rad_declare_logits(b, m.logits));
    if (!m.embd || !m.S || !m.rd || !m.y || !m.act.x || !m.final_hidden || !m.logit_input ||
        !m.logits || (need_moe && !m.route.x))
        return RAD_E_INVAL;

    /* The blocks' scratch, shared by every layer of a kind (each declare binds the layer's own
     * weights). The mixers and the FFNs read the normed input (act) and write the branch (y). */
    if (s.n_gdp) {
        m.gdp_wire.h = m.act;
        m.gdp_wire.out = m.y;
        RAD_ARCH_TRY(GdpQ::buffers(b, nm, g, m.gdp_cfg, &m.gdp_wire, m.trunk_i8, m.trunk_g8));
    }
    if (need_sdsa) {
        m.sdsa_wire.in = m.act;
        m.sdsa_wire.out = m.y;
        RAD_ARCH_TRY(Sdsa::declare_wire(b, nm, g, &m.sdsa_wire));
    }
    if (s.n_dense) {
        m.dense_wire.in = m.act;
        m.dense_wire.out = m.y;
        RAD_ARCH_TRY(NemoChonkDense::declare_wire(b, nm, g, m.moe_shape, &m.dense_wire));
    }
    if (need_moe) {
        m.moe_wire.shortcut = m.route;
        m.moe_wire.in = m.act;
        m.moe_wire.out = m.y;
        const int64_t route_layers = m.s.n_sub + (m.want_mtp ? 1 : 0);
        RAD_ARCH_TRY(NemoChonkMoe::declare_wire(b, nm, g, m.moe_shape, m.moe_cfg, &m.moe_wire,
                                                route_layers));
    }
    return RAD_OK;
}

/* A connection's checkpoint names (skeleton.md §7.2): `layers.<i>.<conn>.reader.read_logit`,
 * `.writer.write_logit`, `.writer.discount.retention_logit`. */
static WideRead::Src read_src(Names& nm, int i, const char* conn, const char* norm) {
    WideRead::Src r;
    r.logit = nm.ckpt("layers.%d.%s.reader.read_logit", i, conn);
    r.gain = nm.ckpt("layers.%d.%s.weight", i, norm);
    return r;
}
static WideWrite::Src write_src(Names& nm, int i, const char* conn) {
    WideWrite::Src w;
    w.write_logit = nm.ckpt("layers.%d.%s.writer.write_logit", i, conn);
    w.retention_logit = nm.ckpt("layers.%d.%s.writer.discount.retention_logit", i, conn);
    return w;
}

/* The MTP head (rad_block_ml5_mtp.h) around its SDSA and shortcut-MoE layer at index n_sub: the
 * same blocks as the trunk's, over the same scratch, binding the same core and index cache groups
 * at its own layer, its weights under `mtp_layers.0` and its declared names under the `mtp` scope.
 * Declared after the trunk's head, in the order draft_pass issues it. */
static int declare_mtp(RadBuilder* b, Model& m, const RadModelMeta* meta, const RadBuildCtx* ctx) {
    auto& g = m.g;
    const int l = (int)m.s.n_sub;
    Ml5Mtp::Wire w;
    w.images = m.vision.on;
    w.final_hidden = m.final_hidden;
    w.logits = m.logits;
    w.branch = m.y;
    w.token = m.token;
    w.head = m.head;
    w.act = m.act;
    w.route = m.route;

    const char* q2_opt = rad_param_gets(meta->options, meta->n_options, "mtp-draft-head-q2", "on");
    const bool q2_off = std::strcmp(q2_opt, "off") == 0 ||
                        (std::strcmp(q2_opt, "auto") == 0 && g.world > 1 && !vocab_head_sharded(g));
    if (q2_off && ctx->draft_coupling) {
        fprintf(stderr, "radiance: mistrallarge5: --draft-coupling on requires the 2-bit MTP "
                        "draft head (incompatible with mtp-draft-head-q2=%s)\n", q2_opt);
        return RAD_E_UNSUPPORTED;
    }
    if (!q2_off && mtp_draft_head_q2(b, Ml5Mtp::head_name(m.mtp.nm), m.nm.ckpt("output.weight"))) {
        const int64_t dmpad = ((g.max_logit_rows + 15) / 16) * 16;
        const bool sh = vocab_head_sharded(g);
        const int64_t hrows = sh ? g.n_vocab : g.n_vocab_all;
        w.dq   = decl_b(b, m.nm.f("mtp_dq"),   RAD_I8,   { g.max_logit_rows, g.n_embd });
        w.ds   = decl_b(b, m.nm.f("mtp_ds"),   RAD_F32,  { g.max_logit_rows, 1 });
        w.dsum = decl_b(b, m.nm.f("mtp_dsum"), RAD_F32,  { g.n_embd / DraftHeadQ2::W2_GROUP, dmpad });
        w.dlog = decl_b(b, m.nm.f("mtp_dlog"), RAD_BF16, { g.max_logit_rows, hrows });
        w.didx = decl_b(b, m.nm.f("mtp_didx"), RAD_I32,  { g.max_logit_rows, Ml5Mtp::kDraftTopR });
        w.dval = decl_b(b, m.nm.f("mtp_dval"), RAD_F32,  { g.max_logit_rows, Ml5Mtp::kDraftTopR });
        if (!w.dq || !w.ds || !w.dsum || !w.dlog || !w.didx || !w.dval) return RAD_E_INVAL;
        if (sh) {
            w.dpair = decl_b(b, m.nm.f("mtp_dpair"), RAD_F32,
                             { g.max_logit_rows, Ml5Mtp::kDraftTopR, 2 });
            w.dgath = decl_b(b, m.nm.f("mtp_dgath"), RAD_F32,
                             { g.max_logit_rows, (int64_t)g.world * Ml5Mtp::kDraftTopR, 2 });
            if (!w.dpair || !w.dgath) return RAD_E_INVAL;
        }
        if (ctx->draft_coupling) {
            /* Engine binds these by exact suffix "mtp_couple_draws" / "mtp_couple_state". */
            w.couple_draws = decl_b(b, m.nm.f("mtp_couple_draws"), RAD_U32,
                                    { g.max_seqs, RAD_MTP_COUPLE_DRAW_WORDS }, RAD_BUF_PERSIST);
            w.couple_state = decl_b(b, m.nm.f("mtp_couple_state"), RAD_U32,
                                    { g.max_spec, g.max_seqs, RAD_MTP_COUPLE_STATE_WORDS },
                                    RAD_BUF_PERSIST);
            if (!w.couple_draws || !w.couple_state) return RAD_E_INVAL;
        }
    } else if (ctx->draft_coupling) {
        fprintf(stderr, "radiance: mistrallarge5: --draft-coupling on requires mtp.draft_head.weight "
                        "(U2) in the container\n");
        return RAD_E_UNSUPPORTED;
    }

    RAD_ARCH_TRY(m.mtp.declare_inputs(b, g, w, l));
    /* A cache group holds one row format: when the MTP head keeps bf16 beside an fp8 trunk, it
     * gets its own core group while continuing to share the FP8 indexer cache group. */
    Sdsa::Caches* hc = &m.sdsa_caches;
    if (m.mtp_sdsa_cfg.fp8_kv != m.sdsa_cfg.fp8_kv) {
        m.mtp_caches = Sdsa::Caches{};
        m.mtp_caches.index = m.sdsa_caches.index;
        hc = &m.mtp_caches;
    }
    const bool fuse_sdsa_ar = Ml5Mtp::can_fuse_sdsa_ar(b, g, w.act);
    m.mtp_sdsa_cfg.reduce_out = !fuse_sdsa_ar;
    m.mtp_sdsa_cfg.prune_history = g.max_seqs > 1;
    RAD_ARCH_TRY(m.mtp_sdsa.declare(b, m.mtp.nm, g, l, m.sdsa_wire,
                                    m.mtp.nm.ckpt("%s.attention", Ml5Mtp::kPre), hc,
                                    m.mtp_sdsa_cfg));
    RAD_ARCH_TRY(m.mtp.declare_join(b, fuse_sdsa_ar));
    /* The head sums routed + shared itself (one stream, no wide write to do it). At TP2 on the
     * exact wire with ar_rmsnorm available, leave the TP-sharded routed + shared reduction to
     * Ml5Mtp::step_head so combine + ar_rmsnorm replaces add + all_reduce + add_rmsnorm; when
     * fc2 is not column-sharded, NemoChonkMoe keeps its own shared reduction and combine. */
    const bool can_ar_head = g.world == 2 && g.wire_exact && (g.n_embd & 7) == 0 &&
                             rad_op_declared(b, "ar_rmsnorm") != 0;
    NemoChonkMoe::Config mc = m.moe_cfg;
    mc.combine = true;
    mc.own_reduce = !can_ar_head;
    RAD_ARCH_TRY(m.mtp_moe.declare(b, m.mtp.nm, g, l, m.moe_shape, mc, m.moe_wire,
                                   Ml5Mtp::kPre));
    RAD_ARCH_TRY(m.mtp.declare_head(b, m.mtp_moe.needs_reduce(),
                                    m.mtp_moe.combined_out() ? 0 : m.moe_wire.sout));
    m.have_mtp = true;
    return RAD_OK;
}

static int declare(RadBuilder* b, const RadModelMeta* meta, const RadBuildCtx* ctx) {
    if (!b || !meta || !ctx || ctx->is_draft || ctx->rank < 0 || ctx->rank >= MAX_RANKS ||
        rad_build_slot(ctx) >= MAX_SLOTS)
        return RAD_E_INVAL;
    const int world = ctx->world_size ? ctx->world_size : 1;
    auto& slot = ctx->shape_probe ? probe_model : models[rad_build_slot(ctx)];
    slot = std::make_unique<Model>();
    auto& m = *slot;
    auto& g = m.g;
    auto& s = m.s;
    m.nm = Names(ctx->scope);
    auto& nm = m.nm;
    RAD_ARCH_TRY(read_shape(meta, s));
    if (world != 1 && world != 2 && world != 4) {
        fprintf(stderr, "radiance: mistrallarge5: --tp %d; the head splits are built for 1, 2 or 4 "
                        "ranks\n", world);
        return RAD_E_UNSUPPORTED;
    }
    if ((s.n_gdp && s.gdp.n_head_all % world) ||
        ((s.n_moe || (s.n_mtp && rad_ctx_draft_head(ctx))) && s.moe.experts % world)) {
        fprintf(stderr, "radiance: mistrallarge5: %lld GDP heads or %lld routed experts do not "
                        "split over %d ranks\n", (long long)s.gdp.n_head_all,
                (long long)s.moe.experts, world);
        return RAD_E_UNSUPPORTED;
    }
    m.want_mtp = rad_ctx_draft_head(ctx) != 0;
    if (m.want_mtp) {
        if (s.n_mtp == 0) {
            fprintf(stderr, "radiance: mistrallarge5: --num-speculative-tokens %d and the checkpoint "
                            "carries no MTP head (mtp.n_layers); serve with 0\n", ctx->max_spec);
            return RAD_E_UNSUPPORTED;
        }
        RAD_ARCH_TRY(check_mtp(meta));
    }
    RAD_ARCH_TRY(geom_from(g, meta, ctx, "bf16", RAD_BF16));
    /* geom_from checked the SDSA core's heads (n_head / world, the one KV head replicated). */

    m.gdp_cfg = s.gdp;
    m.gdp_cfg.n_head = s.gdp.n_head_all / world;
    m.moe_shape = s.moe;
    const uint32_t kv_dt = rad_kv_cache_dtype(ctx, RAD_BF16);
    if (kv_dt != RAD_BF16 && kv_dt != RAD_F8E4M3) {
        fprintf(stderr, "radiance: mistrallarge5: kv-cache-dtype '%s' is not supported; use bf16 or fp8\n",
                rad_dtype_name(kv_dt));
        return RAD_E_UNSUPPORTED;
    }
    g.kv_dtype = kv_dt == RAD_F8E4M3 ? "fp8_e4m3" : "bf16";
    m.sdsa_cfg.fp8_kv = Sdsa::fp8_kv_default(g);
    m.mtp_sdsa_cfg = m.sdsa_cfg;
    if (s.mtp_kv_bf16) m.mtp_sdsa_cfg.fp8_kv = false;
    if (s.fp8_kv && !m.sdsa_cfg.fp8_kv && ctx->rank == 0 && !ctx->shape_probe)
        fprintf(stderr, "radiance: mistrallarge5: checkpoint specifies dsa.fp8_kv_cache=1; "
                        "serving with --kv-cache-dtype bf16 (pass --kv-cache-dtype fp8 for the "
                        "528-byte native cache)\n");
    if (s.n_moe || m.want_mtp)
        RAD_ARCH_TRY(NemoChonkMoe::expert_window(s.moe, world, ctx->rank, &m.moe_cfg));
    /* The routed and shared updates are summed in the wide write (§4.5), not in the MoE. */
    m.moe_cfg.combine = false;

    m.layers.resize(s.blocks.size());
    for (size_t k = 0; k < s.blocks.size(); ++k) m.layers[k].bl = s.blocks[k];
    RAD_ARCH_TRY(probe_trunk(b, m));
    /* A container converted before the head was declared (or with --max-spec 0) has none of its
     * tensors. Only a serve reads a container (rad-convert reads the checkpoint, which has them),
     * so this is a speculative serve: refused by name rather than left to the missing weight.
     * Asked through mtp_linear's name map, which the head's declare reuses. */
    if (m.want_mtp) {
        m.mtp.scope(ctx->scope);
        RAD_ARCH_TRY(m.mtp.map_eh(b));
        RadEncoding e{};
        if (!weight_enc(b, m.mtp.nm.f("eh_proj.weight"), &e)) {
            fprintf(stderr, "radiance: mistrallarge5: --num-speculative-tokens %d and the container "
                            "has no MTP head (mtp_linear, mtp_layers.0.*: converted with --max-spec "
                            "0, or before the head was declared); serve with 0\n", ctx->max_spec);
            return RAD_E_UNSUPPORTED;
        }
    }
    /* The int8 trunk's activations are quantised per the trunk's scale group (declare_trunk). */
    g.i8_group = m.trunk_i8 ? m.trunk_g8 : 0;
    if (m.trunk_i8 && s.n_dense && s.ff_dense % m.trunk_g8) {
        fprintf(stderr, "radiance: mistrallarge5: the int8 trunk keeps a scale per %lld columns, "
                        "which does not divide the %lld-wide dense FFN\n",
                (long long)m.trunk_g8, (long long)s.ff_dense);
        return RAD_E_UNSUPPORTED;
    }
    if (m.trunk_i8 && (s.n_moe || m.want_mtp) &&
        (s.moe.latent % m.trunk_g8 || s.moe.shared_ff % m.trunk_g8)) {
        fprintf(stderr, "radiance: mistrallarge5: the int8 trunk keeps a scale per %lld columns, "
                        "which does not divide latent %lld or shared FFN %lld\n",
                (long long)m.trunk_g8, (long long)s.moe.latent, (long long)s.moe.shared_ff);
        return RAD_E_UNSUPPORTED;
    }
    RAD_ARCH_TRY(buffers(b, m));
    if (s.n_gdp) RAD_ARCH_TRY(declare_gdp_groups(b, m));

    /* The embedding, vocab-split with an exact reduce (each token's row comes from one rank), then
     * copied into every stream (skeleton.md §3.2: no scaling, no per-stream embedding). */
    RAD_ARCH_TRY(map_copy(b, nm.f("token_embd.weight"), nm.ckpt("tok_embeddings.weight")));
    RAD_ARCH_TRY(map_copy(b, nm.f("output.weight"), nm.ckpt("output.weight")));
    m.token = decl_w(b, nm.f("token_embd.weight"), RAD_BF16, { g.n_vocab, g.n_embd },
                     RAD_ACCESS_VOCAB, RAD_SHARD_ROW, grp_model());
    /* bf16 as the release stores it, or the int8 grid (a bf16 scale per row per 128 of K) where a
     * recipe quantised it (nemochonk-nano-iq8r-head.recipe): logits_gemm reads either, and the MTP
     * draft reads this same head (declare_mtp), so both use one encoding. */
    m.head = decl_w(b, nm.f("output.weight"),
                    weight_codes_dtype(b, nm.f("output.weight"), RAD_BF16),
                    { g.n_vocab, g.n_embd }, RAD_ACCESS_VOCAB, RAD_SHARD_ROW, grp_model());
    if (!m.token || !m.head) return RAD_E_INVAL;
    m.embed = rw(b,
                 RAD_OP(b, "embed_lookup",
                        RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok), RAD_INT("n_embd", g.n_embd),
                                   RAD_INT("n_vocab", g.n_vocab), RAD_STR("dtype", "bf16"),
                                   RAD_INT("vocab_offset", g.vocab_off)),
                        RAD_WEIGHTS(m.token)),
                 {}, { m.embd });
    /* Images: the tower's rows replace their [IMG] placeholders' embeddings before the exact
     * reduce (rank 0 carries them, the others zeros, as nemotronh's MediaRows). Its weight groups
     * follow the sublayers' and the MTP layer's: layer group n_sub belongs to the MTP head
     * (mtp_layers.0, declared at layer index n_sub), so the tower starts at n_sub + 1 whether or
     * not the deployment speculates, as hyv4flash puts its ViT after the draft layers. */
    RAD_ARCH_TRY(m.vision.declare(b, meta, ctx, nm, g.n_embd, (int)s.n_sub + kMtpLayers));
    if (m.vision.on) RAD_ARCH_TRY(m.inject.declare(b, g.max_tok, g.n_embd, m.embd));
    m.embed_ar = reduce(b, g, m.embd, true);
    if (!m.embed || (g.world > 1 && !m.embed_ar)) return RAD_E_INVAL;
    RAD_ARCH_TRY(m.enter.declare(b, g, s.wr, m.embd, m.S));

    /* The blocks, each declared in the order step() issues it (the buffer plan reads liveness
     * from declaration order). At TP2 on the exact wire, ar_wres_write fuses every trunk sublayer's
     * all-reduce (and MoE's local routed + shared combine) into the wide-residual write. On shortcut
     * MoE blocks, the trunk loop runs inside a lane-1 window so collectives (ffn_junc and latent
     * ar_gather_ln / ar_ln) overlap with independent routed and shared compute on lane 0. */
    const bool fuse_ar_wres = WideWrite::can_fuse_ar(b, g, s.wr);
    Sdsa::Config trunk_sdsa_cfg = m.sdsa_cfg;
    trunk_sdsa_cfg.reduce_out = !fuse_ar_wres;
    NemoChonkMoe::Config trunk_moe_cfg = m.moe_cfg;
    trunk_moe_cfg.own_reduce = !fuse_ar_wres;
    const bool lane1_win = g.world > 1 && s.n_moe > 0;
    trunk_moe_cfg.overlap_lane = lane1_win && fuse_ar_wres;
    if (lane1_win) RAD_ARCH_TRY(rad_lane1_window_begin(b));
    WideWrite* pending = nullptr;
    bool lane1_gather_inv = false;
    bool lane1_gather_sorted = false;
    for (Layer& lay : m.layers) {
        const Block& bl = lay.bl;
        const int i = bl.mix;
        RAD_ARCH_TRY(lay.mix_read.declare_weights(
            b, nm, g, s.wr, i, nm.f("blk.%d.attn_read", i),
            read_src(nm, i, "attention_connection", "attention_norm"), m.S, m.rd, m.act));
        WideRead* route_rd = nullptr;
        if (bl.ffn == 'E') {
            WideRead::Src rs;
            rs.logit = nm.ckpt("layers.%d.shortcut_moe_reader.read_logit", i);
            rs.gain = nm.ckpt("layers.%d.shortcut_moe_pre_norm.weight", i);
            RAD_ARCH_TRY(lay.route_read.declare_weights(
                b, nm, g, s.wr, i, nm.f("blk.%d.route_read", i), rs, m.S, m.rd, m.route));
            route_rd = &lay.route_read;
        }
        RAD_ARCH_TRY(lay.mix_junc.declare(b, g, s.wr, pending, &lay.mix_read, route_rd));
        pending = nullptr;

        const char* pre = nm.ckpt("layers.%d.attention", i);
        if (bl.mixer == 'M') {
            lay.gdp.own_reduce = !fuse_ar_wres;
            RAD_ARCH_TRY(lay.gdp.declare(b, nm, g, m.gdp_cfg, i, m.gdp_state, m.gdp_conv,
                                         m.gdp_wire, GdpQ::Src::from(nm, pre)));
        } else {
            RAD_ARCH_TRY(lay.sdsa.declare(b, nm, g, i, m.sdsa_wire, pre, &m.sdsa_caches,
                                          trunk_sdsa_cfg));
        }
        RAD_ARCH_TRY(lay.mix_write.declare_weights(
            b, nm, g, s.wr, i, nm.f("blk.%d.attn_write", i),
            write_src(nm, i, "attention_connection"), m.y, 0, m.S, fuse_ar_wres));
        pending = &lay.mix_write;
        if (!bl.ffn) continue;

        const int j = bl.ffn_at;
        RAD_ARCH_TRY(lay.ffn_read.declare_weights(
            b, nm, g, s.wr, j, nm.f("blk.%d.ffn_read", j),
            read_src(nm, j, "ffn_connection", "ffn_norm"), m.S, m.rd, m.act));
        RAD_ARCH_TRY(lay.ffn_junc.declare(b, g, s.wr, pending, &lay.ffn_read, nullptr,
                                          bl.ffn == 'E' && lane1_win && fuse_ar_wres));
        pending = nullptr;

        rad_buf u2 = 0;
        bool ffn_reduce = false;
        if (bl.ffn == '-') {
            lay.dense.own_reduce = !fuse_ar_wres;
            RAD_ARCH_TRY(lay.dense.declare(b, nm, g, j, m.moe_shape, m.dense_wire,
                                           nm.ckpt("layers.%d", j)));
            ffn_reduce = lay.dense.needs_reduce();
        } else {
            RAD_ARCH_TRY(lay.moe.declare(b, nm, g, j, m.moe_shape, trunk_moe_cfg, m.moe_wire,
                                         nm.ckpt("layers.%d", j)));
            u2 = lay.moe.combined_out() ? 0 : m.moe_wire.sout;
            ffn_reduce = lay.moe.needs_reduce();
            if (lane1_win && lay.ffn_junc.op_arw && lay.moe.can_overlap()) {
                m.dual_lane = true;
                if (lay.moe.op_ar_gather_ln) {
                    if (lay.moe.moe.scatter_inv) lane1_gather_inv = true;
                    else                         lane1_gather_sorted = true;
                }
            }
        }
        RAD_ARCH_TRY(lay.ffn_write.declare_weights(
            b, nm, g, s.wr, j, nm.f("blk.%d.ffn_write", j),
            write_src(nm, j, "ffn_connection"), m.y, u2, m.S, ffn_reduce));
        pending = &lay.ffn_write;
    }
    if (lane1_win) RAD_ARCH_TRY(rad_lane1_window_end(b));
    if (m.dual_lane) {
        const rad_buf cbufs[] = {
            m.S, m.y, m.act.x, m.act.cq(), m.act.cs(),
            m.moe_wire.moe.edn, m.moe_wire.moe.ew,
            lane1_gather_inv ? m.moe_wire.moe.inv : (rad_buf)0,
            lane1_gather_sorted ? m.moe_wire.moe.sorted : (rad_buf)0,
            m.moe_wire.lat.x,
            m.moe_wire.ln.x, m.moe_wire.ln.cq(), m.moe_wire.ln.cs(),
        };
        for (rad_buf cb : cbufs)
            if (cb) RAD_ARCH_TRY(rad_buf_concurrent(b, cb));
    }
    if (pending) {
        RAD_ARCH_TRY(pending->declare_ops(b, g));
        m.tail_write = pending;
    }

    /* The final read port, the model norm and the untied head; fp32 logits from bf16 operands
     * (skeleton.md §3.6: the reference's torch.mm with out_dtype float32). */
    RAD_ARCH_TRY(m.readout.declare(b, nm, g, s.wr, nm.ckpt("wide_residual_readout.read_logit"),
                                   nm.ckpt("norm.weight"), m.S, m.rd, m.final_hidden));
    m.gather = rw(b,
                  RAD_OP(b, "gather_rows",
                         RAD_PARAMS(RAD_RANGE("M", 1, g.max_logit_rows), RAD_INT("n", g.n_embd),
                                    RAD_STR("dtype", "bf16")),
                         RAD_NOWEIGHTS),
                  { m.final_hidden }, { m.logit_input });
    m.head_op = rw(b,
                   RAD_OP(b, "logits_gemm",
                          RAD_PARAMS(RAD_RANGE("M", 1, g.max_logit_rows),
                                     RAD_INT("n_vocab", g.n_vocab), RAD_INT("n_embd", g.n_embd),
                                     RAD_STR("dtype", "bf16")),
                          RAD_WEIGHTS(m.head)),
                   { m.logit_input }, { m.logits });
    if (!m.gather || !m.head_op) return RAD_E_INVAL;
    if (m.want_mtp) RAD_ARCH_TRY(declare_mtp(b, m, meta, ctx));
    rad_note(b,
             "NemoChonk-Nano (mistrallarge5): TP%d, %zu blocks over %lld sublayers: %d GDP, %d "
             "sparse attention, %d dense FFN, %d shortcut MoE; a %lld-stream wide residual; %s trunk; "
             "MTP draft head %s; Pixtral tower %s",
             world, s.blocks.size(), (long long)s.n_sub, s.n_gdp, s.n_sdsa, s.n_dense, s.n_moe,
             (long long)s.wr.streams, g.w_bf16 ? "bf16" : "int8",
             m.have_mtp ? "enabled" : "disabled", m.vision.on ? "on" : "off");
    return RAD_OK;
}

/* One draft pass (RadBatch::draft_pass): a history pass (< 0) over every row of the trunk step,
 * its MoE and head at the proposal rows, or round r > 1 at one row a sequence. */
static void draft_pass(RadCtx* c, Model& m, const RadBatch* batch) {
    if (!m.have_mtp || batch->draft_pass == 1) {
        rad_step_fail(c, "mistrallarge5: no MTP draft head is declared, or a draft round 1 pass "
                         "(the history pass carries round 1)");
        return;
    }
    if (!m.mtp.images.ok(batch, batch->n_tok)) {
        rad_step_fail(c, "mistrallarge5: image rows need a declared vision tower and row data");
        return;
    }
    m.mtp.step_inputs(c, batch);
    /* A history pass with no proposal row fills the draft caches and ends there. */
    if (batch->draft_pass < 0 && batch->n_draft_out <= 0) {
        m.mtp_sdsa.step_kv_only(c, batch);
        return;
    }
    if (batch->draft_pass < 0 && batch->n_draft_out == 1 && batch->n_seq == 1 &&
        batch->n_tok > 1) {
        m.mtp_sdsa.step_history_tail1(c, batch);
        m.mtp.step_join_pruned(c, batch);
    } else if (m.mtp_sdsa.can_prune_history(batch)) {
        m.mtp_sdsa.step_history_pruned(c, batch);
        m.mtp.step_join_pruned(c, batch);
    } else {
        m.mtp_sdsa.step(c, batch);
        m.mtp.step_join(c, batch);
    }
    m.mtp_moe.step_rows(c, Ml5Mtp::head_rows(batch));
    m.mtp.step_head(c, batch);
}

static void step(RadCtx* c, const RadBatch* batch) {
    auto& m = *models[rad_slot(c)];
    const int64_t T = batch->n_tok, E = m.g.n_embd;
    if (batch->enc) {
        if (!m.vision.on) {
            rad_step_fail(c, "mistrallarge5: an encoder pass, and no vision tower is declared");
            return;
        }
        m.vision.step(c, batch);
        return;
    }
    if (batch->draft_pass) {
        draft_pass(c, m, batch);
        return;
    }
    if (!m.inject.ok(batch, T)) {
        rad_step_fail(c, "mistrallarge5: image rows need a declared vision tower and row data");
        return;
    }
    RAD_ISSUE_N(c, m.embed, T, praw(batch->token_ids, RAD_I32, T), RAD_W(m.token),
                brows(m.embd, T));
    m.inject.step(c, batch, T, E);
    if (m.embed_ar) RAD_ISSUE_N(c, m.embed_ar, T * E, brows(m.embd, T), RAD_NONE);
    m.enter.step(c, m.embd, m.S, T);
    for (const Layer& l : m.layers) {
        /* Both reads of a shortcut block see the block input (skeleton.md §3.5). */
        l.mix_junc.step(c, T);
        if (l.bl.mixer == 'M') l.gdp.step(c, batch);
        else                   l.sdsa.step(c, batch);
        if (!l.bl.ffn) continue;
        if (l.bl.ffn == 'E' && m.dual_lane && l.ffn_junc.op_arw && l.moe.can_overlap()) {
            /* Overlap #1: mixer wide-residual all-reduce/read (lane 1) beside routed MoE
             * compute over m.route (lane 0). Acyclic cross-join orders m.act into shared and
             * routed outputs into the latent collective, then Overlap #2 runs the latent
             * collective (lane 1) beside the shared expert (lane 0) before fc2. */
            rad_lane_join(c, 0, 1);
            rad_lane(c, 1);
            l.ffn_junc.step(c, T);
            rad_lane(c, 0);
            l.moe.step_routed_compute(c, batch, T);
            rad_lane_join(c, 1, 0);
            rad_lane_join(c, 0, 1);
            rad_lane(c, 1);
            l.moe.step_routed_ar_norm(c, T);
            rad_lane(c, 0);
            l.moe.step_shared(c, T);
            rad_lane_join(c, 1, 0);
            l.moe.step_routed_finish(c, T);
            continue;
        }
        l.ffn_junc.step(c, T);
        if (l.bl.ffn == '-') l.dense.step(c, batch);
        else                 l.moe.step(c, batch);
    }
    if (m.tail_write) m.tail_write->step(c, T);
    m.readout.step(c, T);
    if (batch->n_out > 0) {
        RAD_ISSUE_N(c, m.gather, batch->n_out, brows(m.final_hidden, T),
                    praw(batch->out_ids, RAD_I32, batch->n_out),
                    brows(m.logit_input, batch->n_out));
        RAD_ISSUE_N(c, m.head_op, batch->n_out, brows(m.logit_input, batch->n_out), RAD_W(m.head),
                    brows(m.logits, batch->n_out));
    }
}

static int probe(const RadModelMeta* meta, RadArchProbe* out) {
    if (!meta || !out) return RAD_E_INVAL;
    /* Every declare is the same graph at any max_tok. The vision tower's rows per output row (the
     * 2 x 2 merge), so an encoder pass bound is whole merged rows. A checkpoint with the MTP head
     * (mtp.n_layers 1) reports its draft depth (mtp.depth, 3 in the release), so `auto` resolves to
     * it; a serial head runs at any depth, so it is not fixed. Without the head, `auto` is 0. */
    out->shape_probe_ok = 1;
    out->kv_fp8_ok = 1;
    if (rad_meta_geti(meta, "mtp.n_layers", 0) == 1)
        out->draft_depth = rad_meta_geti(meta, "mtp.depth", 3);
    /* Chained launches (RadArchProbe::chain_pays): the IQ8R decode's narrow GEMM, its activation
     * quantisers and fused norms have chained forms in libr4d. On 2 R9700 TP2 the greedy decode
     * went 74.2 -> 80.4 tok/s with no drafter and 110.4 -> 116.1 with the MTP head (greedy text
     * identical), so they are on with or without one. */
    out->chain_pays = RAD_CHAIN_ALWAYS;
    if (PixtralNative::present(meta)) {
        if (rad_meta_geti(meta, "vision_encoder.spatial_merge_size", 0) != 2)
            return RAD_E_UNSUPPORTED;
        out->enc_merge = 4;
    }
    return RAD_OK;
}
}  // namespace mistrallarge5

#ifndef RAD_ARCH_NO_EXPORTS
RAD_ARCH_PROBE(mistrallarge5)
static const char* const kMtpDraftHeadQ2[] = { "auto", "on", "off" };
static const RadOptionSpec kOptions[] = {
    { "mtp-draft-head-q2", RAD_OPT_ENUM, "on", kMtpDraftHeadQ2, 3,
      "2-bit MTP draft head: on uses it when present, auto skips it when unreranked "
      "(world > 1 without vocab sharding), off always uses lm_head" },
};
extern "C" int rad_plugin_option_count(void) { return 1; }
extern "C" const RadOptionSpec* rad_plugin_option_at(int i) {
    return i == 0 ? &kOptions[0] : nullptr;
}
/* Every per-instance state above is indexed by slot (rad_build_slot / rad_slot). */
RAD_ARCH_MULTI_INSTANCE()
/* The reply grammar: [THINK] reasoning and [TOOL_CALLS] calls (chat.h). */
RAD_ARCH_CHAT_FORMAT(mistrallarge5)
/* The release's bf16 trunk as stored (descriptor ""), and the IQ8R recipe's int8 trunk
 * (descriptor w8a8_fwht128, docs/ARCHITECTURES.md). */
RAD_ARCH_PLUGIN_CLAIMS(mistrallarge5, "0.1.0",
                       "Mistral Large 5 (NemoChonk-Nano): GDP linear attention, DSA sparse MQA, "
                       "shortcut latent MoE, 3-stream wide residual",
                       { "mistrallarge5", "", 0, 0 }, { "mistrallarge5", "w8a8_fwht128", 0, 0 })
#endif
