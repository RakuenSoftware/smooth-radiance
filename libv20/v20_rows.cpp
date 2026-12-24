/* v20_rows.cpp -- kernel row table and plugin exports for libv20 (Vega 20 / MI60, gfx906).
 *
 * Op schemas are drawn directly from abi/rad_op_schemas.h via rad_build_kernel_schema_subset().
 * Hardware-neutral GPU kernels are delegated to libgeneric (rad_plugin_uses_generic() -> 1).
 */

#include "v20_plugin.h"
#include "rad_abi_layout.h"
#include "rad_op_schemas.h"
#include "rad_row_macros.h"

#include <dirent.h>

#include <cstdio>
#include <cstdlib>
#include <cstring>

#ifndef V20_BUILD_TARGET
#  define V20_BUILD_TARGET "gfx906"
#endif

/* ================================================================== constraints */

static const RadConstraint cAttnPaged[] = {
    C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "bf16 i8 fp8_e4m3"),
    C_EQ("block_size", 16), C_GE("causal", 0),
    C_GE("q_len", 1), C_GE("head_dim", 64),
    C_LE("head_dim", 512), C_DIV("head_dim", 64),
    C_GE("gqa", 1),
};
/* The same kernels at the 4-token pages a QSA attention group pins (`block_size` = the indexer's
 * ratio, arch/qwen4exp_fp8/rad_qsa.h): the kernel walks pages by the call's block size, so only the
 * constraint differs. Declared after the 16-token rows, which a query that leaves the block size
 * to the kernel still derives. */
static const RadConstraint cAttnPagedBs4[] = {
    C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "bf16 i8 fp8_e4m3"),
    C_EQ("block_size", 4), C_GE("causal", 0),
    C_GE("q_len", 1), C_GE("head_dim", 64),
    C_LE("head_dim", 512), C_DIV("head_dim", 64),
    C_GE("gqa", 1),
};
static const RadConstraint cAttnPagedTree[] = {
    C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "bf16 i8 fp8_e4m3"),
    C_EQ("block_size", 16), C_EQ("causal", 1),
    C_GE("q_len", 1), C_LE("q_len", 64),
    C_GE("head_dim", 64), C_LE("head_dim", 512),
    C_DIV("head_dim", 64), C_GE("gqa", 1),
};
static const RadConstraint cAttnPagedGq[] = {
    C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "bf16 i8 fp8_e4m3"),
    C_EQ("block_size", 16), C_GE("causal", 0), C_GE("q_len", 1),
    C_GE("head_dim", 128), C_LE("head_dim", 256), C_DIV("head_dim", 128),
    C_GE("gqa", 1), C_EQ("group", 128), C_IN("act", "sigmoid"),
};
static const RadConstraint cAttnDenseBf16[] = {
    C_IN("dtype", "bf16"), C_GE("head_dim", 2), C_LE("head_dim", 512), C_GE("gqa", 1),
};
static const RadConstraint cAttnPagedGqBs4[] = {
    C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "bf16 i8 fp8_e4m3"),
    C_EQ("block_size", 4), C_GE("causal", 0), C_GE("q_len", 1),
    C_GE("head_dim", 128), C_LE("head_dim", 256), C_DIV("head_dim", 128),
    C_GE("gqa", 1), C_EQ("group", 128), C_IN("act", "sigmoid"),
};
static const RadConstraint cQNormRope[] = {
    C_GE("head_dim", 256), C_LE("head_dim", 512), C_DIV("head_dim", 256), C_IN("dtype", "bf16"),
};
static const RadConstraint cQNormRopeH128[] = {
    C_EQ("head_dim", 128), C_IN("dtype", "bf16"),
};
static const RadConstraint cGemmW4A8[] = {
    C_IN("dtype", "w4a8"), C_EQ("group", 128),
    C_GE("M", 1), C_GE("N", 1), C_GE("K", 128), C_DIV("K", 128),
};
static const RadConstraint cGemmMxfp4G128[] = {
    C_IN("dtype", "mxfp4a8"), C_EQ("group", 128),
    C_GE("M", 1), C_LE("M", 65535 * 64), C_GE("N", 1), C_GE("K", 32), C_DIV("K", 32),
};
static const RadConstraint cGemmMxfp4G32[] = {
    C_IN("dtype", "mxfp4a8"), C_EQ("group", 32),
    C_GE("M", 1), C_LE("M", 65535 * 64), C_GE("N", 1), C_GE("K", 32), C_DIV("K", 32),
};
static const RadConstraint cGemmW8A8[] = {
    C_IN("dtype", "w8a8"), C_EQ("group", 128),
    C_GE("M", 1), C_GE("N", 1), C_GE("K", 128), C_DIV("K", 128),
};
static const RadConstraint cGemmBiasBf[] = {
    C_GE("M", 1), C_LE("M", 65535 * 64), C_GE("N", 1), C_LE("N", 65535 * 64), C_GE("K", 1), C_IN("dtype", "bf16"),
};
static const RadConstraint cGemmBf16[] = {
    C_IN("dtype", "bf16"), C_GE("M", 1), C_GE("N", 1), C_GE("K", 1),
};
static const RadConstraint cLogitsBf[] = {
    C_IN("dtype", "bf16"), C_GE("M", 1), C_GE("n_vocab", 1), C_GE("n_embd", 1),
};
static const RadConstraint cLogitRerankI8[] = {
    C_IN("dtype", "bf16"), C_GE("M", 1), C_GE("R", 1), C_LE("R", 64),
    C_GE("n_vocab", 1), C_GE("n_embd", 128), C_DIV("n_embd", 128),
};
static const RadConstraint cLogitsI8[] = {
    C_IN("dtype", "bf16"), C_GE("M", 1), C_GE("n_vocab", 1),
    C_GE("n_embd", 128), C_DIV("n_embd", 128),
};
static const RadConstraint cArBf16P2p[] = {
    C_IN("dtype", "bf16"), C_EQ("world_size", 2),
    C_EQ("exact", 1), C_P2P, C_GE("numel", 1),
};
static const RadConstraint cArBf16Host[] = {
    C_IN("dtype", "bf16"), C_EQ("world_size", 2),
    C_EQ("exact", 1), C_GE("numel", 1),
};
static const RadConstraint cArBf16Wht6P2p[] = {
    C_IN("dtype", "bf16"), C_EQ("world_size", 2),
    C_EQ("exact", 0), C_P2P, C_GE("numel", 1),
};
static const RadConstraint cArBf16Wht6Host[] = {
    C_IN("dtype", "bf16"), C_EQ("world_size", 2),
    C_EQ("exact", 0), C_GE("numel", 1),
};
static const RadConstraint cAgP2p[] = {
    C_IN("dtype", "f32 u32 i32"), C_EQ("world_size", 2), C_P2P, C_GE("numel", 1),
};
static const RadConstraint cAgHost[] = {
    C_IN("dtype", "f32 u32 i32"), C_EQ("world_size", 2), C_GE("numel", 1),
};
static const RadConstraint cQuantActFp8G128[] = {
    C_GE("n", 1), C_EQ("group", 128), C_IN("dtype", "bf16 f16 f32"), C_GE("M", 1),
};
static const RadConstraint cQuantActFp8G32[] = {
    C_GE("n", 1), C_EQ("group", 32), C_IN("dtype", "bf16 f16 f32"), C_GE("M", 1),
};
static const RadConstraint cFusedQuantFp8[] = {
    C_GE("n", 1), C_EQ("group", 128), C_IN("dtype", "bf16"), C_GE("M", 1),
};
static const RadConstraint cGemmFp8[] = {
    C_IN("dtype", "fp8a8 fp8a8f32"), C_EQ("group", 128),
    C_GE("M", 1), C_LE("M", 65535 * 64), C_GE("N", 1), C_GE("K", 128), C_DIV("K", 128),
};
/* Three to eight ranks (v20_collectives.hip, "three to eight ranks"): exact sums, which a lossy
 * (exact=0) caller also accepts. */
static const RadConstraint cArBf16NP2p[] = {
    C_IN("dtype", "bf16"), C_GE("world_size", 3), C_LE("world_size", 8),
    C_GE("exact", 0), C_P2P, C_GE("numel", 1),
};
static const RadConstraint cArBf16NHost[] = {
    C_IN("dtype", "bf16"), C_GE("world_size", 3), C_LE("world_size", 8),
    C_GE("exact", 0), C_GE("numel", 1),
};
static const RadConstraint cAgNP2p[] = {
    C_IN("dtype", "f32 u32 i32"), C_GE("world_size", 3), C_LE("world_size", 8), C_P2P,
    C_GE("numel", 1),
};
static const RadConstraint cAgNHost[] = {
    C_IN("dtype", "f32 u32 i32"), C_GE("world_size", 3), C_LE("world_size", 8), C_GE("numel", 1),
};
static const RadConstraint cHadQuantI8g[] = {
    C_DIV("n", 128), C_GE("n", 128), C_EQ("group", 128), C_IN("dtype", "bf16"), C_GE("M", 1),
};
static const RadConstraint cHadQuantI8g256[] = {
    C_DIV("n", 256), C_GE("n", 256), C_EQ("group", 256), C_IN("dtype", "bf16"), C_GE("M", 1),
};
static const RadConstraint cArHadQuantI8gP2p[] = {
    C_DIV("n", 128), C_GE("n", 128), C_EQ("group", 128), C_IN("dtype", "bf16"),
    C_EQ("world_size", 2), C_P2P, C_GE("M", 1),
};
static const RadConstraint cArHadQuantI8gHost[] = {
    C_DIV("n", 128), C_GE("n", 128), C_EQ("group", 128), C_IN("dtype", "bf16"),
    C_EQ("world_size", 2), C_GE("M", 1),
};
static const RadConstraint cArHadQuantI8g256P2p[] = {
    C_DIV("n", 256), C_GE("n", 256), C_EQ("group", 256), C_IN("dtype", "bf16"),
    C_EQ("world_size", 2), C_P2P, C_GE("M", 1),
};
static const RadConstraint cArHadQuantI8g256Host[] = {
    C_DIV("n", 256), C_GE("n", 256), C_EQ("group", 256), C_IN("dtype", "bf16"),
    C_EQ("world_size", 2), C_GE("M", 1),
};
static const RadConstraint cArRmsNormQuantI8P2p[] = {
    C_DIV("n", 16), C_GE("n", 16), C_LE("n", 30720), C_IN("dtype", "bf16"),
    C_EQ("world_size", 2), C_P2P, C_GE("M", 1),
};
static const RadConstraint cArRmsNormQuantI8Host[] = {
    C_DIV("n", 16), C_GE("n", 16), C_LE("n", 30720), C_IN("dtype", "bf16"),
    C_EQ("world_size", 2), C_GE("M", 1),
};
static const RadConstraint cArRmsNormP2p[] = {
    C_DIV("n", 8), C_GE("n", 8), C_LE("n", 30720), C_IN("dtype", "bf16"),
    C_EQ("world_size", 2), C_P2P, C_GE("M", 1),
};
static const RadConstraint cArRmsNormHost[] = {
    C_DIV("n", 8), C_GE("n", 8), C_LE("n", 30720), C_IN("dtype", "bf16"),
    C_EQ("world_size", 2), C_GE("M", 1),
};
static const RadConstraint cGemmIqr[] = {
    C_IN("dtype", "i8a8h i8a8"), C_EQ("group", 128), C_DIV("K", 128), C_DIV("N", 16),
    C_GE("M", 1), C_GE("N", 16), C_GE("K", 128),
};
static const RadConstraint cGemmI8a8G256[] = {
    C_IN("dtype", "i8a8h i8a8"), C_EQ("group", 256), C_DIV("K", 256),
    C_GE("M", 1), C_GE("N", 1), C_GE("K", 256),
};
static const RadConstraint cGemmIqrGated[] = {
    C_LE("M", 64), C_DIV("K", 256), C_DIV("N", 256), C_EQ("group", 128),
    C_IN("dtype", "i8a8h"), C_IN("act", "silu"),
};
static const RadConstraint cGemmW2A8[] = {
    C_IN("dtype", "w2a8"), C_EQ("group", 128), C_DIV("K", 128), C_DIV("N", 16),
    C_GE("M", 1), C_GE("N", 16), C_GE("K", 128),
};
static const RadConstraint cLogitsVocab[] = {
    C_DIV("n_embd", 256), C_IN("dtype", "bf16"), C_GE("M", 1), C_GE("n_vocab", 1),
};
static const RadConstraint cGdnKktSolve[] = {
    C_EQ("head_k", 128), C_EQ("chunk", 64),
};
static const RadConstraint cGdnChunkScan[] = {
    C_EQ("head_k", 128), C_EQ("head_v", 128), C_EQ("chunk", 64),
};
static const RadConstraint cGdnRecurrent[] = {
    C_EQ("head_k", 128), C_EQ("head_v", 128),
};
static const RadConstraint cGdnConvRecurrent[] = {
    C_EQ("head_k", 128), C_EQ("head_v", 128), C_EQ("conv_width", 4),
    C_GE("q_len", 1), C_LE("q_len", 8),
};
static const RadConstraint cGdnConvRecurrentTree[] = {
    C_EQ("head_k", 128), C_EQ("head_v", 128), C_EQ("conv_width", 4),
    C_GE("q_len", 1), C_LE("q_len", 16), C_IN("state_form", "anchor"),
};
static const RadConstraint cRouterGemmTopkScatter[] = {
    C_GE("M", 1), C_LE("M", 64), C_DIV("K", 16), C_GE("n_expert", 1), C_LE("n_expert", 512),
    C_GE("top_k", 1), C_LE("top_k", 32), C_IN("dtype", "bf16"),
};
static const RadConstraint cMoeScatter[] = {
    C_GE("M", 1), C_GE("n_expert", 1), C_LE("n_expert", 512), C_GE("top_k", 1),
};
static const RadConstraint cMoeGather[] = {
    C_GE("M", 1), C_GE("n", 1), C_GE("top_k", 1), C_IN("dtype", "bf16"),
};
static const RadConstraint cMoeGemmI8[] = {
    C_GE("M", 1), C_GE("N", 1), C_DIV("K", 128), C_GE("n_expert", 1), C_LE("n_expert", 65536),
    C_GE("top_k", 1), C_EQ("group", 128), C_IN("dtype", "i8a8 i8a8h"),
    C_IN("a_group", "128 256"),
};
static const RadConstraint cMoeGemmFp8[] = {
    C_GE("M", 1), C_GE("N", 1), C_DIV("K", 128), C_GE("n_expert", 1), C_LE("n_expert", 65536),
    C_GE("top_k", 1), C_EQ("group", 128), C_IN("dtype", "fp8a8 fp8a8f32"),
};
static const RadConstraint cMoeGemmW4A8[] = {
    C_GE("M", 1), C_GE("N", 1), C_DIV("K", 128), C_GE("n_expert", 1), C_LE("n_expert", 65536),
    C_GE("top_k", 1), C_EQ("group", 128), C_IN("dtype", "w4a8"),
};
static const RadConstraint cMoeGemmMxFp4[] = {
    C_GE("M", 1), C_GE("N", 1), C_DIV("K", 128), C_GE("n_expert", 1), C_LE("n_expert", 65536),
    C_GE("top_k", 1), C_IN("dtype", "mxfp4a8"),
};
static const RadConstraint cMoeGemmBf16[] = {
    C_GE("M", 1), C_GE("N", 1), C_DIV("K", 8), C_GE("n_expert", 1), C_LE("n_expert", 65536),
    C_GE("top_k", 1), C_IN("dtype", "bf16"),
};

/* ================================================================== kernel rows */

enum { V20_PRIO = 100 };

static const RadKernelInfo kKernels[] = {
    /* --- Paged attention --- */
    { "v20_attn_paged", "attn_paged", "attn",
      "wave64 FlashDecoding/FlashAttention paged attention (hd=64..512, bf16/i8 KV, split-KV)",
      "block_size=16, causal in {0,1}, hd in {64..512}, any gqa, window >= 0",
      "bf16 q/out, bf16 or i8 KV cache (libr4d-compatible)",
      RAD_DOMAIN_DEVICE, V20_PRIO, ROW(cAttnPaged), NOTUNE,
      nullptr, nullptr, v20_rad_attn_paged, v20_attn_scratch, nullptr, nullptr, nullptr, nullptr, nullptr, RAD_KERNEL_CAP_DYNAMIC_PREFILL_SPLIT },

    { "v20_attn_paged_bs4", "attn_paged", "attn",
      "v20_attn_paged at 4-token pages (a QSA attention group's)",
      "block_size=4, causal in {0,1}, hd in {64..512}, any gqa, window >= 0",
      "bf16 q/out, bf16 or i8 KV cache (libr4d-compatible)",
      RAD_DOMAIN_DEVICE, V20_PRIO, ROW(cAttnPagedBs4), NOTUNE,
      nullptr, nullptr, v20_rad_attn_paged, v20_attn_scratch, nullptr, nullptr, nullptr, nullptr, nullptr, RAD_KERNEL_CAP_DYNAMIC_PREFILL_SPLIT },

    { "v20_attn_paged_qrow", "attn_paged_qrow", "attn",
      "wave64 FlashDecoding/FlashAttention paged attention with pitched q (hd=64..512, bf16/i8 KV)",
      "block_size=16, causal in {0,1}, hd in {64..512}, any gqa, window >= 0",
      "pitched bf16 q, bf16 out, bf16 or i8 KV cache",
      RAD_DOMAIN_DEVICE, V20_PRIO, ROW(cAttnPaged), NOTUNE,
      nullptr, nullptr, v20_rad_attn_paged, v20_attn_scratch, nullptr, nullptr, nullptr, nullptr, nullptr, RAD_KERNEL_CAP_DYNAMIC_PREFILL_SPLIT },

    { "v20_attn_paged_gate_had_quant", "attn_paged_gate_had_quant", "attn",
      "wave64 paged attention fused with sigmoid output gate + FWHT-128 i8g quant (splits=1 and split-KV)",
      "block_size=16, hd in {128,256}, any gqa, group=128, act=sigmoid, bf16/i8 KV",
      "bf16 q/gate -> bf16 out + row-major i8 q8 + f32 scale",
      RAD_DOMAIN_DEVICE, V20_PRIO, ROW(cAttnPagedGq), NOTUNE,
      nullptr, nullptr, v20_attn_paged_gate_had_quant, v20_attn_scratch, nullptr, nullptr, nullptr, nullptr, nullptr, RAD_KERNEL_CAP_DYNAMIC_PREFILL_SPLIT },

    { "v20_attn_paged_gate_had_quant_bs4", "attn_paged_gate_had_quant", "attn",
      "v20_attn_paged_gate_had_quant at 4-token pages (a QSA attention group's sparse decode)",
      "block_size=4, hd in {128,256}, any gqa, group=128, act=sigmoid, bf16/i8 KV",
      "bf16 q/gate -> bf16 out + row-major i8 q8 + f32 scale",
      RAD_DOMAIN_DEVICE, V20_PRIO, ROW(cAttnPagedGqBs4), NOTUNE,
      nullptr, nullptr, v20_attn_paged_gate_had_quant, v20_attn_scratch, nullptr, nullptr, nullptr, nullptr, nullptr, RAD_KERNEL_CAP_DYNAMIC_PREFILL_SPLIT },

    { "v20_attn_paged_quant_i8", "attn_paged_quant_i8", "attn",
      "wave64 paged attention fused with per-row step-order i8 quant (fused split-KV combine+quant)",
      "block_size=16, causal in {0,1}, hd in {64..512}, any gqa, bf16/i8 KV",
      "bf16 q -> bf16 out + step-order i8 q8 + f32 scale",
      RAD_DOMAIN_DEVICE, V20_PRIO, ROW(cAttnPaged), NOTUNE,
      nullptr, nullptr, v20_attn_paged_quant_i8, v20_attn_scratch, nullptr, nullptr, nullptr, nullptr, nullptr, RAD_KERNEL_CAP_DYNAMIC_PREFILL_SPLIT },

    { "v20_q_norm_rope_bf16", "q_norm_rope", "attn",
      "wave64 fused per-head Q RMSNorm + NeoX RoPE in place (hd=256/512)",
      "head_dim in {256, 512}, neox, rotary/head ladder", "bf16 q inout, bf16/f32 q_w",
      RAD_DOMAIN_DEVICE, V20_PRIO, ROW(cQNormRope), NOTUNE,
      nullptr, nullptr, v20_rad_q_norm_rope, nullptr, nullptr, nullptr, nullptr },

    { "v20_q_norm_rope_h128_bf16", "q_norm_rope", "attn",
      "wave64 fused per-head Q RMSNorm + NeoX RoPE in place (hd=128)",
      "head_dim=128, neox, rotary/head ladder", "bf16 q inout, bf16/f32 q_w",
      RAD_DOMAIN_DEVICE, V20_PRIO, ROW(cQNormRopeH128), NOTUNE,
      nullptr, nullptr, v20_rad_q_norm_rope, nullptr, nullptr, nullptr, nullptr },

    { "v20_attn_paged_tree", "attn_paged_tree", "attn",
      "wave64 tree-verify paged attention (spec_parent mask, hd=64..512, bf16/i8 KV, split-KV)",
      "block_size=16, causal=1, q_len<=64, hd in {64..512}, any gqa, window >= 0",
      "bf16 q/out, bf16 or i8 KV cache, i32 spec_parent",
      RAD_DOMAIN_DEVICE, V20_PRIO, ROW(cAttnPagedTree), NOTUNE,
      nullptr, nullptr, v20_attn_paged_tree, v20_attn_scratch, nullptr, nullptr, nullptr, nullptr, nullptr, RAD_KERNEL_CAP_DYNAMIC_PREFILL_SPLIT },

    { "v20_attn_paged_qrow_tree", "attn_paged_qrow_tree", "attn",
      "wave64 tree-verify paged attention with pitched q (spec_parent mask, hd=64..512, bf16/i8 KV)",
      "block_size=16, causal=1, q_len<=64, hd in {64..512}, any gqa, window >= 0",
      "pitched bf16 q, bf16 out, bf16 or i8 KV cache, i32 spec_parent",
      RAD_DOMAIN_DEVICE, V20_PRIO, ROW(cAttnPagedTree), NOTUNE,
      nullptr, nullptr, v20_attn_paged_tree, v20_attn_scratch, nullptr, nullptr, nullptr, nullptr, nullptr, RAD_KERNEL_CAP_DYNAMIC_PREFILL_SPLIT },

    { "v20_attn_dense_bf16", "attn_dense", "attn",
      "wave64 unpaged varlen dense attention over cu_seqlens segments (vision & encoder towers)",
      "head_dim in 2..512, any gqa, causal or non-causal, optional window/window_right/block/cu_div",
      "bf16 q, k, v and out, i32 cu_seqlens, fp32 online softmax",
      RAD_DOMAIN_DEVICE, V20_PRIO, ROW(cAttnDenseBf16), NOTUNE,
      nullptr, nullptr, v20_rad_attn_dense, nullptr, nullptr, nullptr, v20_shape_attn_dense },

    /* --- GEMM & logits --- */
    { "v20_gemm_w4a8", "gemm_nt_q", "gemm",
      "gfx906 v_dot4_i32_i8 (sdot4) w4a8 GEMM (decode + tiled)",
      "dtype=w4a8, group=128, K%128==0, any M >= 1",
      "i8 step-order a, f32 a_scale, canonical i4 b, f16 b_scale -> bf16 y",
      RAD_DOMAIN_DEVICE, V20_PRIO, ROW(cGemmW4A8), NOTUNE,
      nullptr, nullptr, v20_rad_gemm_w4a8, nullptr, nullptr, nullptr, v20_shape_gemm_w4a8 },

    { "v20_gemm_mxfp4", "gemm_nt_q", "gemm",
      "gfx906 v_dot2_f32_f16 OCP-MXFP4 (mxfp4a8, group=128) GEMM (4-lane NT decode + BK=64 tiled)",
      "dtype=mxfp4a8, group=128, K%32==0, 1 <= M <= 65535*64, N >= 1 (opt b_ref, pb1/pb2)",
      "fp8_e4m3 a + f32 a_scale, packed fp4_e2m1 b + e8m0 b_scale -> bf16 y",
      RAD_DOMAIN_DEVICE, V20_PRIO, ROW(cGemmMxfp4G128), NOTUNE,
      nullptr, nullptr, v20_rad_gemm_mxfp4, nullptr, nullptr, nullptr, nullptr },

    { "v20_gemm_mxfp4_g32", "gemm_nt_q", "gemm",
      "gfx906 v_dot2_f32_f16 OCP-MXFP4 (mxfp4a8, group=32) GEMM (4-lane NT decode + BK=64 tiled)",
      "dtype=mxfp4a8, group=32, K%32==0, 1 <= M <= 65535*64, N >= 1 (opt b_ref, pb1/pb2)",
      "fp8_e4m3 a + f32 a_scale, packed fp4_e2m1 b + e8m0 b_scale -> bf16 y",
      RAD_DOMAIN_DEVICE, V20_PRIO, ROW(cGemmMxfp4G32), NOTUNE,
      nullptr, nullptr, v20_rad_gemm_mxfp4, nullptr, nullptr, nullptr, nullptr },

    { "v20_gemm_w8a8", "gemm_nt_q", "gemm",
      "gfx906 v_dot4_i32_i8 (sdot4) symmetric w8a8 GEMM (DFlash2 8-bit draft head + decode/tiled)",
      "dtype=w8a8, group=128, K%128==0, any M >= 1",
      "i8 step-order a, f32 per-row a_scale, canonical i8 b, f16 b_scale -> bf16 y",
      RAD_DOMAIN_DEVICE, V20_PRIO, ROW(cGemmW8A8), NOTUNE,
      nullptr, nullptr, v20_rad_gemm_w8a8, nullptr,
      v20_rad_layout_w8a8_rowmajor, nullptr, nullptr, nullptr },

    { "v20_gemm_iqr", "gemm_nt_q", "gemm",
      "gfx906 wave64 MAD trellis IQR-V4 & signed i2/i3/i4 GEMM (sdot4 decode + tiled prefill)",
      "dtype=i8a8h/i8a8, group=128, K%128==0, N%16==0",
      "i8 row-major rotated a, f32 a_scale, IQR trellis or signed i2/i3/i4 b -> bf16 y",
      RAD_DOMAIN_DEVICE, V20_PRIO, ROW(cGemmIqr), NOTUNE,
      nullptr, nullptr, v20_rad_gemm_iqr, nullptr,
      v20_rad_layout_iqr, v20_rad_relayout_iqr, nullptr, v20_rad_unrelayout_iqr },

    { "v20_gemm_iqr_gated", "gemm_nt_q_gated", "gemm",
      "gfx906 wave64 fused IQR-V4 & signed i2/i3/i4 gate_up GEMM + SiLU + FWHT-128 + i8g quant (M<=16)",
      "M<=16, dtype=i8a8h, act=silu, group=128, K%256==0, N%256==0",
      "i8 row-major rotated a, f32 a_scale, IQR/signed gate_up -> i8 q, f32 scale, opt out_bf16",
      RAD_DOMAIN_DEVICE, V20_PRIO, ROW(cGemmIqrGated), NOTUNE,
      nullptr, nullptr, v20_rad_gemm_iqr_gated, v20_rad_gemm_iqr_gated_scratch,
      v20_rad_layout_iqr, v20_rad_relayout_iqr, nullptr, v20_rad_unrelayout_iqr },

    { "v20_gemm_i8a8", "gemm_nt_q", "gemm",
      "gfx906 wave64 plain row-major i8 GEMM (group=128, single-level or two-level IQ8R scales)",
      "dtype=i8a8h/i8a8, group=128, K%128==0, N%16==0",
      "i8 row-major a, f32 a_scale, plain i8 b, single-level or joined rad.planes b_scale -> bf16 y",
      RAD_DOMAIN_DEVICE, V20_PRIO - 1, ROW(cGemmIqr), NOTUNE,
      nullptr, nullptr, v20_rad_gemm_i8a8, nullptr,
      v20_rad_layout_i8_rowmajor, v20_rad_relayout_i8_rowmajor, nullptr,
      v20_rad_unrelayout_i8_rowmajor },

    { "v20_gemm_i8a8_g256", "gemm_nt_q", "gemm",
      "gfx906 wave64 plain row-major i8 & IQ8R GEMM (group=256, single-level or two-level u8+float scales)",
      "dtype=i8a8h/i8a8, group=256, K%256==0, N>=1",
      "i8 row-major a, f32 a_scale, plain i8 b, single-level or joined rad.planes b_scale -> bf16 y",
      RAD_DOMAIN_DEVICE, V20_PRIO - 1, ROW(cGemmI8a8G256), NOTUNE,
      nullptr, nullptr, v20_rad_gemm_i8a8, nullptr,
      v20_rad_layout_i8_rowmajor, v20_rad_relayout_i8_rowmajor, nullptr,
      v20_rad_unrelayout_i8_rowmajor },

    { "v20_gemm_w2a8", "gemm_nt_q", "gemm",
      "gfx906 wave64 asymmetric u2 w2a8 GEMM (MTP U2 draft head)",
      "dtype=w2a8, group=128, K%128==0, N%16==0",
      "i8 step-order a, f32 a_scale+a_sum, packed u2 b + f16/u8 sz -> bf16 y",
      RAD_DOMAIN_DEVICE, V20_PRIO, ROW(cGemmW2A8), NOTUNE,
      nullptr, nullptr, v20_rad_gemm_w2a8, nullptr,
      v20_rad_layout_w2a8, v20_rad_relayout_w2a8, nullptr, v20_rad_unrelayout_w2a8 },

    { "v20_gemm_bf16", "gemm_nt", "gemm",
      "wave64 bf16 GEMM (f32 accumulate, decode + tiled)",
      "dtype=bf16, any M, N, K", "bf16 a, b -> bf16 y",
      RAD_DOMAIN_DEVICE, V20_PRIO, ROW(cGemmBf16), NOTUNE,
      nullptr, nullptr, v20_rad_gemm_bf16, nullptr, nullptr, nullptr, v20_shape_gemm_bf16 },
    { "v20_gemm_bias_bf16", "gemm_nt_bias", "gemm",
      "wave64 bf16 biased GEMM with fused act + residual epilogue (ViT / DiT / encoder)",
      "dtype=bf16, 1 <= M,N <= 65535*64, any K >= 1; act in {none, gelu, gelu_tanh, lrelu, mish, sigmoid, lrelu001}",
      "bf16 a, b, opt bf16/f32 bias, opt bf16 res -> bf16 y",
      RAD_DOMAIN_DEVICE, V20_PRIO, ROW(cGemmBiasBf), NOTUNE,
      nullptr, nullptr, v20_rad_gemm_bias_bf16, nullptr, nullptr, nullptr, nullptr },

    { "v20_logits_gemm_vocab_iqr", "logits_gemm_vocab", "vocab",
      "gfx906 wave64 multi-class MAD trellis IQR-V4 vocab-weighted logits GEMM",
      "n_embd%256==0, dtype=bf16, up to 4 bitwidth classes",
      "bf16 x -> FWHT128 split-i8 -> f32 logits",
      RAD_DOMAIN_DEVICE, V20_PRIO, ROW(cLogitsVocab), NOTUNE,
      nullptr, nullptr, v20_rad_logits_gemm_vocab_iqr, v20_rad_logits_gemm_vocab_scratch,
      v20_rad_layout_iqr_vocab, v20_rad_relayout_iqr_vocab, nullptr, v20_rad_unrelayout_iqr_vocab },

    { "v20_logits_gemm_i8", "logits_gemm", "vocab",
      "wave64 per-128-group i8 vocabulary projection to f32 logits (decode + tree + tiled)",
      "dtype=bf16, n_embd%128==0, any M, n_vocab", "bf16 x, i8+bf16-scale lm_head -> f32 logits",
      RAD_DOMAIN_DEVICE, V20_PRIO + 1, ROW(cLogitsI8), NOTUNE,
      nullptr, nullptr, v20_rad_logits_gemm_i8, nullptr,
      v20_rad_layout_logits_i8, v20_rad_relayout_logits_i8, nullptr,
      v20_rad_unrelayout_logits_i8 },

    { "v20_logit_rerank_i8", "logit_rerank", "vocab",
      "wave64 per-128-group i8 candidate logit rescoring + descending sort (ties to lower id)",
      "dtype=bf16, R <= 64, n_embd%128==0, any M, n_vocab", "bf16 x, i8+bf16-scale lm_head, i32 idx_in -> i32 idx, f32 val[, pairs]",
      RAD_DOMAIN_DEVICE, V20_PRIO + 1, ROW(cLogitRerankI8), NOTUNE,
      nullptr, nullptr, v20_rad_logit_rerank_i8, nullptr,
      v20_rad_layout_logits_i8, v20_rad_relayout_logits_i8, nullptr,
      v20_rad_unrelayout_logits_i8 },

    { "v20_logits_gemm_bf16", "logits_gemm", "vocab",
      "wave64 bf16 vocabulary projection to f32 logits (decode + tiled)",
      "dtype=bf16, any M, n_vocab, n_embd", "bf16 x, lm_head -> f32 logits",
      RAD_DOMAIN_DEVICE, V20_PRIO, ROW(cLogitsBf), NOTUNE,
      nullptr, nullptr, v20_rad_logits_gemm_bf16, nullptr, nullptr, nullptr, v20_shape_logits_gemm },

    /* --- Block-scaled FP8 (E4M3) GEMM & activation quantisers --- */
    { "v20_gemm_fp8", "gemm_nt_q", "gemm",
      "gfx906 v_dot2_f32_f16 block-scaled FP8 (fp8a8 / fp8a8f32) GEMM (decode + single-buffered BK=64 tiled)",
      "dtype in {fp8a8, fp8a8f32}, group=128, K%128==0, any M >= 1, N >= 1",
      "fp8_e4m3 a + f32 a_scale, canonical fp8_e4m3 b + bf16/f32 b_scale -> bf16 y",
      RAD_DOMAIN_DEVICE, V20_PRIO, ROW(cGemmFp8), NOTUNE,
      nullptr, nullptr, v20_rad_gemm_fp8, nullptr, nullptr, nullptr, nullptr },

    { "v20_quant_act_fp8", "quant_act_fp8", "quant",
      "wave64 per-128-group symmetric E4M3 activation quantiser (optional ue8m0 power-of-2 scales)",
      "bf16/f16/f32, group=128, any n >= 1, M >= 1, ue8m0 in {0, 1}",
      "float x -> fp8_e4m3 row-major q + f32 scale",
      RAD_DOMAIN_DEVICE, V20_PRIO, ROW(cQuantActFp8G128), NOTUNE,
      nullptr, nullptr, v20_rad_quant_act_fp8, nullptr, nullptr, nullptr, nullptr },

    { "v20_quant_act_fp8_g32", "quant_act_fp8", "quant",
      "wave64 per-32-group symmetric E4M3 activation quantiser (optional ue8m0 power-of-2 scales)",
      "bf16/f16/f32, group=32, any n >= 1, M >= 1, ue8m0 in {0, 1}",
      "float x -> fp8_e4m3 row-major q + f32 scale",
      RAD_DOMAIN_DEVICE, V20_PRIO, ROW(cQuantActFp8G32), NOTUNE,
      nullptr, nullptr, v20_rad_quant_act_fp8, nullptr, nullptr, nullptr, nullptr },

    { "v20_rmsnorm_quant_fp8", "rmsnorm_quant_fp8", "quant",
      "wave64 fused [residual add +] RMSNorm + per-128-group E4M3 quant",
      "bf16, group=128, any n >= 1, M >= 1",
      "bf16 in -> fp8_e4m3 row-major q + f32 scale + opt out_bf16",
      RAD_DOMAIN_DEVICE, V20_PRIO, ROW(cFusedQuantFp8), NOTUNE,
      nullptr, nullptr, v20_rad_rmsnorm_quant_fp8, nullptr, nullptr, nullptr, nullptr },

    { "v20_gated_quant_fp8", "gated_quant_fp8", "quant",
      "wave64 fused silu/sigmoid(gate)*up + per-128-group E4M3 quant",
      "bf16, group=128, any n >= 1, M >= 1, act in {silu, sigmoid}",
      "bf16 [M, 2n] gate_up -> fp8_e4m3 q + f32 scale + opt out_bf16",
      RAD_DOMAIN_DEVICE, V20_PRIO, ROW(cFusedQuantFp8), NOTUNE,
      nullptr, nullptr, v20_rad_gated_quant_fp8, nullptr, nullptr, nullptr, nullptr },

    { "v20_gate_quant_fp8", "gate_quant_fp8", "quant",
      "wave64 fused sigmoid/silu(gate)*x + per-128-group E4M3 quant",
      "bf16, group=128, any n >= 1, M >= 1, act in {sigmoid, silu}, x_groups=1",
      "bf16 gate + bf16 x -> fp8_e4m3 q + f32 scale + opt out_bf16",
      RAD_DOMAIN_DEVICE, V20_PRIO, ROW(cFusedQuantFp8), NOTUNE,
      nullptr, nullptr, v20_rad_gate_quant_fp8, nullptr, nullptr, nullptr, nullptr },

    /* --- FWHT-128 rotated i8g quant & fusions --- */
    { "v20_had_quant_act_i8g", "had_quant_act_i8g", "quant",
      "wave64 FWHT-128 rotated per-128-group symmetric i8 quantiser",
      "bf16, group=128, n%128==0", "bf16 x -> i8 row-major q + f32 scale",
      RAD_DOMAIN_DEVICE, V20_PRIO, ROW(cHadQuantI8g), NOTUNE,
      nullptr, nullptr, v20_rad_had_quant_act_i8g, nullptr, nullptr, nullptr, nullptr },

    { "v20_had_quant_act_i8g_g256", "had_quant_act_i8g", "quant",
      "wave64 FWHT-128 rotated per-256-group symmetric i8 quantiser (IQ8R)",
      "bf16, group=256, n%256==0", "bf16 x -> i8 row-major q + f32 scale",
      RAD_DOMAIN_DEVICE, V20_PRIO, ROW(cHadQuantI8g256), NOTUNE,
      nullptr, nullptr, v20_rad_had_quant_act_i8g, nullptr, nullptr, nullptr, nullptr },

    { "v20_rmsnorm_had_quant_i8g", "rmsnorm_had_quant_i8g", "quant",
      "wave64 fused [residual add +] RMSNorm + FWHT-128 per-group i8 quant",
      "bf16, group=128, n%128==0", "bf16 in -> i8 row-major q + f32 scale + opt out_bf16",
      RAD_DOMAIN_DEVICE, V20_PRIO, ROW(cHadQuantI8g), NOTUNE,
      nullptr, nullptr, v20_rad_rmsnorm_had_quant_i8g, nullptr, nullptr, nullptr, nullptr },

    { "v20_rmsnorm_had_quant_i8g_g256", "rmsnorm_had_quant_i8g", "quant",
      "wave64 fused [residual add +] RMSNorm + FWHT-128 per-256-group i8 quant (IQ8R)",
      "bf16, group=256, n%256==0", "bf16 in -> i8 row-major q + f32 scale + opt out_bf16",
      RAD_DOMAIN_DEVICE, V20_PRIO, ROW(cHadQuantI8g256), NOTUNE,
      nullptr, nullptr, v20_rad_rmsnorm_had_quant_i8g, nullptr, nullptr, nullptr, nullptr },

    { "v20_gated_had_quant_i8g", "gated_had_quant_i8g", "quant",
      "wave64 fused silu/sigmoid gate*up + FWHT-128 per-group i8 quant",
      "bf16, group=128, n%128==0", "bf16 gate_up -> i8 row-major q + f32 scale",
      RAD_DOMAIN_DEVICE, V20_PRIO, ROW(cHadQuantI8g), NOTUNE,
      nullptr, nullptr, v20_rad_gated_had_quant_i8g, nullptr, nullptr, nullptr, nullptr },

    { "v20_gated_had_quant_i8g_g256", "gated_had_quant_i8g", "quant",
      "wave64 fused silu/sigmoid gate*up + FWHT-128 per-256-group i8 quant (IQ8R)",
      "bf16, group=256, n%256==0", "bf16 gate_up -> i8 row-major q + f32 scale",
      RAD_DOMAIN_DEVICE, V20_PRIO, ROW(cHadQuantI8g256), NOTUNE,
      nullptr, nullptr, v20_rad_gated_had_quant_i8g, nullptr, nullptr, nullptr, nullptr },

    { "v20_gate_had_quant_i8g", "gate_had_quant_i8g", "quant",
      "wave64 fused act(gate)*x + FWHT-128 per-group i8 quant (in-place safe)",
      "bf16, group=128, n%128==0", "bf16 gate, x -> i8 row-major q + f32 scale",
      RAD_DOMAIN_DEVICE, V20_PRIO, ROW(cHadQuantI8g), NOTUNE,
      nullptr, nullptr, v20_rad_gate_had_quant_i8g, nullptr, nullptr, nullptr, nullptr },

    { "v20_gate_had_quant_i8g_g256", "gate_had_quant_i8g", "quant",
      "wave64 fused act(gate)*x + FWHT-128 per-256-group i8 quant (IQ8R, in-place safe)",
      "bf16, group=256, n%256==0", "bf16 gate, x -> i8 row-major q + f32 scale",
      RAD_DOMAIN_DEVICE, V20_PRIO, ROW(cHadQuantI8g256), NOTUNE,
      nullptr, nullptr, v20_rad_gate_had_quant_i8g, nullptr, nullptr, nullptr, nullptr },

    /* --- Gated DeltaNet (GDN) --- */
    { "v20_gdn_kkt_solve", "gdn_kkt_solve", "gdn",
      "wave64 GDN WY chunk64 lower-triangular KKT inverse (I + L)^-1",
      "head_k=128, chunk=64", "bf16 k + f32 beta/g -> bf16 A",
      RAD_DOMAIN_DEVICE, V20_PRIO, ROW(cGdnKktSolve), NOTUNE,
      nullptr, nullptr, v20_rad_gdn_kkt_solve, nullptr, nullptr, nullptr, nullptr },

    { "v20_gdn_chunk_scan", "gdn_chunk_scan", "gdn",
      "wave64 GDN chunked delta-rule scan (f32 or f16 state)",
      "head_k=128, head_v=128, chunk=64", "bf16 qkvA + f32/f16 state -> bf16 o + state",
      RAD_DOMAIN_DEVICE, V20_PRIO, ROW(cGdnChunkScan), NOTUNE,
      nullptr, nullptr, v20_rad_gdn_chunk_scan, nullptr, nullptr, nullptr, nullptr },

    { "v20_gdn_recurrent_update", "gdn_recurrent_update", "gdn",
      "wave64 GDN recurrent delta-rule update (per_candidate/anchor, f32/f16 state)",
      "head_k=128, head_v=128", "bf16 qkv + f32/f16 state -> bf16 o",
      RAD_DOMAIN_DEVICE, V20_PRIO, ROW(cGdnRecurrent), NOTUNE,
      nullptr, nullptr, v20_rad_gdn_recurrent_update, nullptr, nullptr, nullptr, nullptr },

    { "v20_gdn_conv_recurrent_update", "gdn_conv_recurrent_update", "gdn",
      "wave64 fused GDN conv + recurrent delta-rule update + gated RMSNorm",
      "conv_width=4, head_k=128, head_v=128, q_len in 1..8", "bf16 x + states -> bf16 o",
      RAD_DOMAIN_DEVICE, V20_PRIO, ROW(cGdnConvRecurrent), NOTUNE,
      nullptr, nullptr, v20_rad_gdn_conv_recurrent_update, nullptr, nullptr, nullptr, nullptr },

    { "v20_gdn_conv_recurrent_update_had", "gdn_conv_recurrent_update_had", "gdn",
      "wave64 fused GDN conv + recurrent update + gated RMSNorm + FWHT-128 i8g quant",
      "conv_width=4, head_k=128, head_v=128, q_len in 1..8", "bf16 x + states -> bf16 o + i8 o_q + f32 o_scale",
      RAD_DOMAIN_DEVICE, V20_PRIO, ROW(cGdnConvRecurrent), NOTUNE,
      nullptr, nullptr, v20_rad_gdn_conv_recurrent_update_had, nullptr, nullptr, nullptr, nullptr },

    { "v20_gdn_conv_recurrent_update_tree", "gdn_conv_recurrent_update_tree", "gdn",
      "wave64 fused GDN conv + tree-verify low-rank recurrent update + gated RMSNorm",
      "conv_width=4, head_k=128, head_v=128, q_len in 1..16, anchor", "bf16 x + states + i32 spec_parent -> bf16 o",
      RAD_DOMAIN_DEVICE, V20_PRIO, ROW(cGdnConvRecurrentTree), NOTUNE,
      nullptr, nullptr, v20_rad_gdn_conv_recurrent_update_tree, nullptr, nullptr, nullptr, nullptr },

    { "v20_gdn_conv_recurrent_update_had_tree", "gdn_conv_recurrent_update_had_tree", "gdn",
      "wave64 fused GDN conv + tree-verify low-rank recurrent update + gated RMSNorm + FWHT-128 i8g quant",
      "conv_width=4, head_k=128, head_v=128, q_len in 1..16, anchor", "bf16 x + states + i32 spec_parent -> bf16 o + i8 o_q + f32 o_scale",
      RAD_DOMAIN_DEVICE, V20_PRIO, ROW(cGdnConvRecurrentTree), NOTUNE,
      nullptr, nullptr, v20_rad_gdn_conv_recurrent_update_had_tree, nullptr, nullptr, nullptr, nullptr },

    /* --- TP2 Collectives (P2P preferred, host-mailbox fallback when --p2p off) --- */
    { "v20_ar_rmsnorm_quant_i8", "ar_rmsnorm_quant_i8", "ar",
      "TP2 exact P2P all-reduce + [post-norm + residual add + scalar] + RMSNorm + step-order i8 quant",
      "world_size=2, device.p2p=1, n%16==0, n<=30720", "bf16 x inout -> i8 step-order q + f32 scale",
      RAD_DOMAIN_DEVICE, V20_PRIO, ROW(cArRmsNormQuantI8P2p), NOTUNE,
      v20_ar_ln_init, v20_ar_fini, v20_rad_ar_rmsnorm_quant_i8, nullptr, nullptr, nullptr, nullptr },

    { "v20_ar_rmsnorm_quant_i8_host", "ar_rmsnorm_quant_i8", "ar",
      "TP2 exact host-mailbox all-reduce + [post-norm + residual add + scalar] + RMSNorm + i8 quant",
      "world_size=2, n%16==0, n<=30720", "bf16 x inout -> i8 step-order q + f32 scale",
      RAD_DOMAIN_DEVICE, V20_PRIO - 1, ROW(cArRmsNormQuantI8Host), NOTUNE,
      v20_ar_ln_host_init, v20_ar_fini, v20_rad_ar_rmsnorm_quant_i8, nullptr, nullptr, nullptr, nullptr },

    { "v20_ar_rmsnorm_bf16", "ar_rmsnorm", "ar",
      "TP2 exact P2P all-reduce + [residual add +] RMSNorm into bf16 output",
      "world_size=2, device.p2p=1, n%8==0, n<=30720", "bf16 x inout -> bf16 y",
      RAD_DOMAIN_DEVICE, V20_PRIO, ROW(cArRmsNormP2p), NOTUNE,
      v20_ar_ln_init, v20_ar_fini, v20_rad_ar_rmsnorm, nullptr, nullptr, nullptr, nullptr },

    { "v20_ar_rmsnorm_bf16_host", "ar_rmsnorm", "ar",
      "TP2 exact host-mailbox all-reduce + [residual add +] RMSNorm into bf16 output",
      "world_size=2, n%8==0, n<=30720", "bf16 x inout -> bf16 y",
      RAD_DOMAIN_DEVICE, V20_PRIO - 1, ROW(cArRmsNormHost), NOTUNE,
      v20_ar_ln_host_init, v20_ar_fini, v20_rad_ar_rmsnorm, nullptr, nullptr, nullptr, nullptr },

    { "v20_ar_sandwich_rmsnorm_bf16", "ar_sandwich_rmsnorm", "ar",
      "TP2 exact P2P all-reduce + [post-norm + residual add + scalar] + RMSNorm into bf16 output",
      "world_size=2, device.p2p=1, n%8==0, n<=30720", "bf16 x inout -> bf16 y",
      RAD_DOMAIN_DEVICE, V20_PRIO, ROW(cArRmsNormP2p), NOTUNE,
      v20_ar_ln_init, v20_ar_fini, v20_rad_ar_sandwich_rmsnorm, nullptr, nullptr, nullptr, nullptr },

    { "v20_ar_sandwich_rmsnorm_bf16_host", "ar_sandwich_rmsnorm", "ar",
      "TP2 exact host-mailbox all-reduce + [post-norm + residual add + scalar] + RMSNorm into bf16 output",
      "world_size=2, n%8==0, n<=30720", "bf16 x inout -> bf16 y",
      RAD_DOMAIN_DEVICE, V20_PRIO - 1, ROW(cArRmsNormHost), NOTUNE,
      v20_ar_ln_host_init, v20_ar_fini, v20_rad_ar_sandwich_rmsnorm, nullptr, nullptr, nullptr, nullptr },

    { "v20_ar_rmsnorm_had_quant_i8g", "ar_rmsnorm_had_quant_i8g", "ar",
      "TP2 exact P2P all-reduce + [residual add +] RMSNorm + FWHT-128 i8g quant",
      "world_size=2, device.p2p=1, group=128, n%128==0", "bf16 x inout -> i8 q + f32 scale",
      RAD_DOMAIN_DEVICE, V20_PRIO, ROW(cArHadQuantI8gP2p), NOTUNE,
      v20_ar_ln_init, v20_ar_fini, v20_rad_ar_rmsnorm_had_quant_i8g,
      nullptr, nullptr, nullptr, nullptr },

    { "v20_ar_rmsnorm_had_quant_i8g_host", "ar_rmsnorm_had_quant_i8g", "ar",
      "TP2 exact host-mailbox all-reduce + [residual add +] RMSNorm + FWHT-128 i8g quant",
      "world_size=2, group=128, n%128==0", "bf16 x inout -> i8 q + f32 scale",
      RAD_DOMAIN_DEVICE, V20_PRIO - 1, ROW(cArHadQuantI8gHost), NOTUNE,
      v20_ar_ln_host_init, v20_ar_fini, v20_rad_ar_rmsnorm_had_quant_i8g,
      nullptr, nullptr, nullptr, nullptr },

    { "v20_ar_rmsnorm_had_quant_i8g_g256", "ar_rmsnorm_had_quant_i8g", "ar",
      "TP2 exact P2P all-reduce + [residual add +] RMSNorm + FWHT-128 per-256-group i8g quant (IQ8R)",
      "world_size=2, device.p2p=1, group=256, n%256==0", "bf16 x inout -> i8 q + f32 scale",
      RAD_DOMAIN_DEVICE, V20_PRIO, ROW(cArHadQuantI8g256P2p), NOTUNE,
      v20_ar_ln_init, v20_ar_fini, v20_rad_ar_rmsnorm_had_quant_i8g,
      nullptr, nullptr, nullptr, nullptr },

    { "v20_ar_rmsnorm_had_quant_i8g_g256_host", "ar_rmsnorm_had_quant_i8g", "ar",
      "TP2 exact host-mailbox all-reduce + [residual add +] RMSNorm + FWHT-128 per-256-group i8g quant (IQ8R)",
      "world_size=2, group=256, n%256==0", "bf16 x inout -> i8 q + f32 scale",
      RAD_DOMAIN_DEVICE, V20_PRIO - 1, ROW(cArHadQuantI8g256Host), NOTUNE,
      v20_ar_ln_host_init, v20_ar_fini, v20_rad_ar_rmsnorm_had_quant_i8g,
      nullptr, nullptr, nullptr, nullptr },

    { "v20_all_reduce_bf16", "all_reduce", "ar",
      "TP2 exact bf16 all-reduce over P2P (f32 ascending rank order)",
      "world_size=2, dtype=bf16, exact=1, device.p2p=1", "bf16 x inout (optional y)",
      RAD_DOMAIN_DEVICE, V20_PRIO, ROW(cArBf16P2p), NOTUNE,
      v20_ar_init, v20_ar_fini, v20_rad_all_reduce_bf16, nullptr, nullptr, nullptr, nullptr },

    { "v20_all_reduce_bf16_host", "all_reduce", "ar",
      "TP2 exact bf16 all-reduce over pinned host mailbox (f32 ascending rank order)",
      "world_size=2, dtype=bf16, exact=1", "bf16 x inout (optional y)",
      RAD_DOMAIN_DEVICE, V20_PRIO - 1, ROW(cArBf16Host), NOTUNE,
      v20_ar_host_init, v20_ar_fini, v20_rad_all_reduce_bf16, nullptr, nullptr, nullptr, nullptr },

    { "v20_all_reduce_bf16_wht6", "all_reduce", "ar",
      "TP2 WHT-64 6-bit compressed bf16 all-reduce over P2P (falls back to exact below min_bytes)",
      "world_size=2, dtype=bf16, exact=0, device.p2p=1", "bf16 x inout (optional y)",
      RAD_DOMAIN_DEVICE, V20_PRIO, ROW(cArBf16Wht6P2p), NOTUNE,
      v20_ar_init, v20_ar_fini, v20_rad_all_reduce_bf16, nullptr, nullptr, nullptr, nullptr },

    { "v20_all_reduce_bf16_wht6_host", "all_reduce", "ar",
      "TP2 WHT-64 6-bit compressed bf16 all-reduce over host mailbox",
      "world_size=2, dtype=bf16, exact=0", "bf16 x inout (optional y)",
      RAD_DOMAIN_DEVICE, V20_PRIO - 1, ROW(cArBf16Wht6Host), NOTUNE,
      v20_ar_host_init, v20_ar_fini, v20_rad_all_reduce_bf16, nullptr, nullptr, nullptr, nullptr },

    { "v20_all_gather_f32", "all_gather", "ar",
      "TP2 32-bit all-gather over P2P (flat or row-interleaved)",
      "world_size=2, dtype in f32/u32/i32, device.p2p=1", "32-bit x -> y",
      RAD_DOMAIN_DEVICE, V20_PRIO, ROW(cAgP2p), NOTUNE,
      v20_ar_init, v20_ar_fini, v20_rad_all_gather_f32, nullptr, nullptr, nullptr, nullptr },

    { "v20_all_gather_f32_host", "all_gather", "ar",
      "TP2 32-bit all-gather over pinned host mailbox (flat or row-interleaved)",
      "world_size=2, dtype in f32/u32/i32", "32-bit x -> y",
      RAD_DOMAIN_DEVICE, V20_PRIO - 1, ROW(cAgHost), NOTUNE,
      v20_ar_host_init, v20_ar_fini, v20_rad_all_gather_f32, nullptr, nullptr, nullptr, nullptr },
    /* --- MoE routing, gather, and grouped GEMM (v20_moe.hip) --- */
    { "v20_router_gemm_topk_scatter_bf16", "router_gemm_topk_scatter", "moe",
      "wave64 router bf16 GEMM (+ optional shared gate) + exact softmax top-k + stable scatter",
      "1<=M<=64, M*top_k<=1024, K%16==0, 1<=n_expert<=512, 1<=top_k<=32, dtype=bf16",
      "bf16 a, b, optional gate_b -> bf16 logits, optional gate, i32 ids, bf16/f32 ew, i32 sorted/off/cnt",
      RAD_DOMAIN_DEVICE, V20_PRIO, ROW(cRouterGemmTopkScatter), NOTUNE,
      nullptr, nullptr, v20_rad_router_gemm_topk_scatter, nullptr, nullptr, nullptr, nullptr },

    { "v20_moe_scatter_i32", "moe_scatter", "moe",
      "wave64 stable counting sort of routing slots by expert (1-WG small path + 3-pass general)",
      "M>=1, 1<=n_expert<=512, top_k>=1, expert_base>=0, optional protect<=8",
      "i32 expert_ids -> i32 sorted_tok, expert_offset, expert_count",
      RAD_DOMAIN_DEVICE, V20_PRIO, ROW(cMoeScatter), NOTUNE,
      nullptr, nullptr, v20_rad_moe_scatter, v20_rad_moe_scatter_scratch, nullptr, nullptr, nullptr },

    { "v20_moe_scatter_inv_i32", "moe_scatter_inv", "moe",
      "wave64 stable counting sort of routing slots by expert, also writing per-slot inverse map",
      "M>=1, 1<=n_expert<=512, top_k>=1, expert_base>=0, optional protect<=8",
      "i32 expert_ids -> i32 sorted_tok, expert_offset, expert_count, inv",
      RAD_DOMAIN_DEVICE, V20_PRIO, ROW(cMoeScatter), NOTUNE,
      nullptr, nullptr, v20_rad_moe_scatter_inv, v20_rad_moe_scatter_scratch, nullptr, nullptr, nullptr },

    { "v20_moe_gather_bf16", "moe_gather", "moe",
      "wave64 weighted gather back to token order in ascending slot order (+ optional shared arm)",
      "M>=1, n>=1, top_k>=1, dtype=bf16, act in none/sigmoid",
      "bf16 y_expert, bf16/f32 expert_w, i32 sorted_tok, optional bf16 shared/gate -> bf16 y",
      RAD_DOMAIN_DEVICE, V20_PRIO, ROW(cMoeGather), NOTUNE,
      nullptr, nullptr, v20_rad_moe_gather, v20_rad_moe_gather_scratch, nullptr, nullptr, nullptr },

    { "v20_moe_gather_inv_bf16", "moe_gather_inv", "moe",
      "wave64 weighted gather reading precomputed inverse map from moe_scatter_inv",
      "M>=1, n>=1, top_k>=1, dtype=bf16, act in none/sigmoid",
      "bf16 y_expert, bf16/f32 expert_w, i32 inv, optional bf16 shared/gate -> bf16 y",
      RAD_DOMAIN_DEVICE, V20_PRIO, ROW(cMoeGather), NOTUNE,
      nullptr, nullptr, v20_rad_moe_gather_inv, nullptr, nullptr, nullptr, nullptr },

    { "v20_moe_gemm_i8a8", "moe_gemm_q", "moe",
      "wave64 sdot4_i8x4 grouped MoE GEMM (NT streaming decode + LDS-tiled prefill)",
      "M>=1, N>=1, K%128==0, group=128, a_group in {128,256}, dtype in {i8a8,i8a8h}",
      "i8 a, f32 a_scale, parity i8 expert tables with bf16/f16/f32 scales -> bf16 y",
      RAD_DOMAIN_DEVICE, V20_PRIO, ROW(cMoeGemmI8), NOTUNE,
      nullptr, nullptr, v20_rad_moe_gemm_i8a8, v20_rad_moe_gemm_i8a8_scratch,
      v20_rad_layout_moe_i8, nullptr, nullptr, nullptr },

    { "v20_moe_gemm_bf16", "moe_gemm", "moe",
      "wave64 FP32-accumulated BF16 grouped MoE GEMM (NT streaming decode + LDS-tiled prefill)",
      "M>=1, N>=1, K%8==0, 1<=n_expert<=65536, top_k>=1, dtype=bf16",
      "bf16 a, bf16 expert table -> bf16 y",
      RAD_DOMAIN_DEVICE, V20_PRIO, ROW(cMoeGemmBf16), NOTUNE,
      nullptr, nullptr, v20_rad_moe_gemm_bf16, v20_rad_moe_gemm_bf16_scratch, nullptr, nullptr, nullptr },

    { "v20_moe_gemm_fp8a8", "moe_gemm_q", "moe",
      "wave64 fdot2 grouped FP8 E4M3 MoE GEMM (fp8a8 / fp8a8f32, FM=4 run-aligned)",
      "M>=1, N>=1, K%128==0, group=128, dtype in {fp8a8,fp8a8f32}",
      "fp8_e4m3 a, f32 a_scale, parity fp8_e4m3 expert tables with 128x128 bf16/f16/f32 scales -> bf16 y",
      RAD_DOMAIN_DEVICE, V20_PRIO, ROW(cMoeGemmFp8), NOTUNE,
      nullptr, nullptr, v20_rad_moe_gemm_fp8a8, v20_rad_moe_gemm_fp8a8_scratch, nullptr, nullptr, nullptr },

    { "v20_moe_gemm_w4a8", "moe_gemm_q", "moe",
      "wave64 sdot4 grouped W4A8 MoE GEMM (i8 a x packed i4 weights, FM=4 run-aligned)",
      "M>=1, N>=1, K%128==0, group=128, dtype=w4a8",
      "i8 a, f32 a_scale, parity i4 expert tables with bf16/f16/f32 scales -> bf16 y",
      RAD_DOMAIN_DEVICE, V20_PRIO, ROW(cMoeGemmW4A8), NOTUNE,
      nullptr, nullptr, v20_rad_moe_gemm_w4a8, v20_rad_moe_gemm_w4a8_scratch, nullptr, nullptr, nullptr },

    { "v20_moe_gemm_mxfp4a8", "moe_gemm_q", "moe",
      "wave64 fdot2 grouped OCP MXFP4 MoE GEMM (fp8_e4m3 a x fp4_e2m1 + e8m0 weights, FM=4 run-aligned)",
      "M>=1, N>=1, K%128==0, dtype=mxfp4a8",
      "fp8_e4m3 a, f32 a_scale, parity fp4_e2m1 expert tables with e8m0 per-32 scales -> bf16 y",
      RAD_DOMAIN_DEVICE, V20_PRIO, ROW(cMoeGemmMxFp4), NOTUNE,
      nullptr, nullptr, v20_rad_moe_gemm_mxfp4a8, v20_rad_moe_gemm_mxfp4a8_scratch, nullptr, nullptr, nullptr },

    { "v20_all_reduce_bf16_nrank", "all_reduce", "ar",
      "3-8 rank exact bf16 one-shot all-reduce over P2P (f32 from zero, ascending rank order)",
      "world_size 3..8, dtype=bf16, device.p2p=1", "bf16 x inout (optional y)",
      RAD_DOMAIN_DEVICE, V20_PRIO, ROW(cArBf16NP2p), NOTUNE,
      v20_arn_init, v20_arn_fini, v20_rad_all_reduce_bf16_nrank, nullptr, nullptr, nullptr, nullptr },

    { "v20_all_reduce_bf16_nrank_host", "all_reduce", "ar",
      "3-8 rank exact bf16 one-shot all-reduce over pinned host mailboxes (f32 from zero, ascending rank order)",
      "world_size 3..8, dtype=bf16", "bf16 x inout (optional y)",
      RAD_DOMAIN_DEVICE, V20_PRIO - 1, ROW(cArBf16NHost), NOTUNE,
      v20_arn_host_init, v20_arn_fini, v20_rad_all_reduce_bf16_nrank, nullptr, nullptr, nullptr, nullptr },

    { "v20_all_gather_f32_nrank", "all_gather", "ar",
      "3-8 rank 32-bit one-shot all-gather over P2P (flat or row-interleaved)",
      "world_size 3..8, dtype in f32/u32/i32, device.p2p=1", "32-bit x -> y",
      RAD_DOMAIN_DEVICE, V20_PRIO, ROW(cAgNP2p), NOTUNE,
      v20_arn_init, v20_arn_fini, v20_rad_all_gather_f32_nrank, nullptr, nullptr, nullptr, nullptr },

    { "v20_all_gather_f32_nrank_host", "all_gather", "ar",
      "3-8 rank 32-bit one-shot all-gather over pinned host mailboxes (flat or row-interleaved)",
      "world_size 3..8, dtype in f32/u32/i32", "32-bit x -> y",
      RAD_DOMAIN_DEVICE, V20_PRIO - 1, ROW(cAgNHost), NOTUNE,
      v20_arn_host_init, v20_arn_fini, v20_rad_all_gather_f32_nrank, nullptr, nullptr, nullptr, nullptr },
};

/* ================================================================== plugin exports */

static const RadKernelSchemaSubset& v20_schemas() {
    static const RadKernelSchemaSubset s =
        rad_build_kernel_schema_subset(kKernels, NELEM(kKernels));
    return s;
}

static const RadPluginInfo kInfo = {
    RAD_PLUGIN_KERNEL,
    "libv20",
    "0.1.0",
    "Vega 20 (MI60, gfx906, wave64) kernel library for disaggregated decode",
    V20_BUILD_TARGET,
};

extern "C" uint32_t rad_plugin_abi_version(void) { return RAD_ABI_VERSION; }
RAD_PLUGIN_ABI_LAYOUT_EXPORT
extern "C" const RadPluginInfo* rad_plugin_info(void) { return &kInfo; }
extern "C" int rad_plugin_uses_generic(void) { return 1; }

extern "C" int rad_kernel_schema_count(void) { return v20_schemas().count; }
extern "C" const RadOpSchema* rad_kernel_schema_at(int i) {
    const auto& s = v20_schemas();
    return (i >= 0 && i < s.count) ? s.items[i] : nullptr;
}

extern "C" int rad_kernel_count(void) { return NELEM(kKernels); }
extern "C" const RadKernelInfo* rad_kernel_at(int i) {
    return (i >= 0 && i < NELEM(kKernels)) ? &kKernels[i] : nullptr;
}

/* Open iff KFD reports at least one gfx906 (Vega 20 / MI60, gfx_target_version == 90006) card. */
extern "C" int rad_plugin_open(void) {
    DIR* d = opendir("/sys/class/kfd/kfd/topology/nodes");
    if (!d) return RAD_E_UNSUPPORTED;
    bool found = false;
    while (struct dirent* e = readdir(d)) {
        if (e->d_name[0] == '.') continue;
        char path[512];
        std::snprintf(path, sizeof(path), "/sys/class/kfd/kfd/topology/nodes/%s/properties",
                      e->d_name);
        FILE* f = std::fopen(path, "r");
        if (!f) continue;
        char line[128];
        while (std::fgets(line, sizeof(line), f)) {
            unsigned long long v = 0;
            if (std::sscanf(line, "gfx_target_version %llu", &v) == 1) {
                if (v == 90006ull) found = true;
                break;
            }
        }
        std::fclose(f);
        if (found) break;
    }
    closedir(d);
    return found ? RAD_OK : RAD_E_UNSUPPORTED;
}

extern "C" void rad_plugin_close(void) { v20_collectives_close(); }

extern "C" int rad_kernel_concurrent(int i) {
    const RadKernelInfo* k = rad_kernel_at(i);
    if (!k) return 0;
    if (k->family && std::strcmp(k->family, "ar") == 0) return 0;
    return k->scratch == nullptr ? 1 : 0;
}

extern "C" int rad_kernel_collective(int i) {
    const RadKernelInfo* k = rad_kernel_at(i);
    return (k && (k->init == v20_ar_init || k->init == v20_ar_host_init ||
                  k->init == v20_arn_init || k->init == v20_arn_host_init ||
                  k->init == v20_ar_ln_init || k->init == v20_ar_ln_host_init)) ? 1 : 0;
}
