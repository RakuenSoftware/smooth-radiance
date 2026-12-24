// SPDX-License-Identifier: Apache-2.0
/* cu_rows.cpp -- Kernel row table and ABI-51 plugin exports for libcuda (NVIDIA CUDA).
 *
 * Op schemas are pulled from abi/rad_op_schemas.h via rad_build_kernel_schema_subset().
 * Every op libcuda does not implement is served by the shared libgeneric plugin
 * (rad_plugin_uses_generic() -> 1), keeping AMD HIP, NVIDIA CUDA, and future backends sharing
 * the same 285+ generic ops while swapping hardware-tuned kernels cleanly via ABI-51.
 */
#include "cu_cublas.h"
#include "cu_plugin.h"
#include "rad_abi_layout.h"
#include "rad_op_schemas.h"
#include "rad_row_macros.h"

#include <cuda_runtime_api.h>
#include <cstring>
#include <string>
#include <vector>

#ifndef CU_BUILD_TARGETS
#  define CU_BUILD_TARGETS "sm_60 sm_61 sm_70 sm_75 sm_80 sm_86 sm_89 sm_90 sm_100 sm_120"
#endif

static constexpr int CU_PRIO = 100;

/* ================================================================== constraints */

static const RadConstraint cCuElemBf16[] = { C_IN("dtype", "bf16") };
static const RadConstraint cCuRopeRow[] = {
    C_GE("head_dim", 1),
    C_IN("mode", "neox mrope gptj imrope axial imrope_gptj"),
};
static const RadConstraint cCuKvStoreBf16[] = {
    C_GE("block_size", 1), C_IN("kv_dtype", "bf16"),
};
static const RadConstraint cCuKvStoreI8[] = {
    C_GE("block_size", 1), C_LE("head_dim", 512), C_IN("kv_dtype", "i8"),
};
static const RadConstraint cCuKvStoreFp8[] = {
    C_GE("block_size", 1), C_IN("kv_dtype", "fp8_e4m3"),
};
static const RadConstraint cCuQkNormRope[] = {
    C_GE("head_dim", 32), C_LE("head_dim", 512), C_DIV("head_dim", 32),
    C_IN("mode", "neox gptj"),
};
static const RadConstraint cCuQkvNormRope[] = {
    C_GE("head_dim", 32), C_LE("head_dim", 512), C_DIV("head_dim", 32),
    C_IN("mode", "neox"), C_IN("dtype", "bf16"),
};
static const RadConstraint cCuQkvNormRopeKvBf16[] = {
    C_GE("head_dim", 32), C_LE("head_dim", 512), C_DIV("head_dim", 32),
    C_IN("mode", "neox"), C_IN("dtype", "bf16"), C_GE("block_size", 1), C_IN("kv_dtype", "bf16"),
};
static const RadConstraint cCuQkvNormRopeKvI8[] = {
    C_GE("head_dim", 32), C_LE("head_dim", 512), C_DIV("head_dim", 32),
    C_IN("mode", "neox"), C_IN("dtype", "bf16"), C_GE("block_size", 1), C_IN("kv_dtype", "i8"),
};
static const RadConstraint cCuQkvNormRopeKvFp8[] = {
    C_GE("head_dim", 32), C_LE("head_dim", 512), C_DIV("head_dim", 32),
    C_IN("mode", "neox"), C_IN("dtype", "bf16"), C_GE("block_size", 1), C_IN("kv_dtype", "fp8_e4m3"),
};
static const RadConstraint cCuNormAddNorm[] = {
    C_GE("n", 1), C_LE("n", 6144), C_IN("dtype", "bf16"),
};
static const RadConstraint cCuLogitSoftcap[] = {
    C_GE("M", 1), C_GE("n", 1), C_IN("dtype", "bf16 f32"),
};
static const RadConstraint cCuSwigluOss[] = {
    C_GE("M", 1), C_GE("n", 1), C_IN("dtype", "bf16"),
};
static const RadConstraint cCuQkNormRopeGate[] = {
    C_IN("q_dtype", "bf16"), C_IN("head_dim", "64 128 256"),
};
static const RadConstraint cCuQkNormRopeGateKvBf16[] = {
    C_IN("q_dtype", "bf16"), C_IN("head_dim", "64 128 256"),
    C_GE("block_size", 1), C_IN("kv_dtype", "bf16"),
};
static const RadConstraint cCuQkNormRopeGateKvI8[] = {
    C_IN("q_dtype", "bf16"), C_IN("head_dim", "64 128 256"),
    C_GE("block_size", 1), C_IN("kv_dtype", "i8"),
};
static const RadConstraint cCuQkNormRopeGateKvFp8[] = {
    C_IN("q_dtype", "bf16"), C_IN("head_dim", "64 128 256"),
    C_GE("block_size", 1), C_IN("kv_dtype", "fp8_e4m3"),
};

static const RadConstraint cGemmBf16[] = {
    C_IN("dtype", "bf16"), C_GE("M", 1), C_GE("N", 1), C_GE("K", 1),
};
static const RadConstraint cGemmNtF32[] = {
    C_IN("dtype", "bf16"), C_GE("M", 1), C_GE("N", 1), C_GE("K", 1),
};
static const RadConstraint cCuLoraShrink[] = {
    C_GE("R", 1), C_LE("R", 65536), C_GE("S", 1), C_LE("S", 1048576),
    C_IN("dtype", "bf16 f16 f32 fp8_e4m3 fp8_e5m2 i8"),
};
static const RadConstraint cCuLoraExpand[] = {
    C_GE("R", 1), C_LE("R", 65536), C_GE("S", 1), C_LE("S", 1048576),
    C_IN("dtype", "bf16 f16 f32"),
};
static const RadConstraint cGemmF16[] = {
    C_IN("dtype", "f16"), C_GE("M", 1), C_GE("N", 1), C_GE("K", 1),
};
static const RadConstraint cGemmBiasBf16[] = {
    C_IN("dtype", "bf16"), C_GE("M", 1), C_GE("N", 1), C_GE("K", 1),
    C_IN("act", "none gelu gelu_tanh"),
};

static const RadConstraint cGemmIq8r256[] = {
    C_IN("dtype", "i8a8h"), C_EQ("group", 256), C_DIV("K", 256), C_GE("M", 1), C_GE("N", 1),
};
static const RadConstraint cGemmIq8r128[] = {
    C_IN("dtype", "i8a8h i8a8"), C_EQ("group", 128), C_DIV("K", 128), C_GE("M", 1), C_GE("N", 1),
};
static const RadConstraint cGemmFp8a8[] = {
    C_IN("dtype", "fp8a8 fp8a8f32"), C_EQ("group", 128), C_DIV("K", 128), C_GE("M", 1), C_GE("N", 1),
};
static const RadConstraint cGemmMxfp8a8[] = {
    C_IN("dtype", "mxfp8a8"), C_IN("group", "32 128"), C_DIV("K", 32), C_GE("M", 1), C_GE("N", 1),
};
static const RadConstraint cGemmMxfp4a8[] = {
    C_IN("dtype", "mxfp4a8"), C_EQ("group", 32), C_DIV("K", 32), C_GE("M", 1), C_GE("N", 1),
};
static const RadConstraint cGemmNvfp4a8[] = {
    C_IN("dtype", "nvfp4a8"), C_IN("group", "16 128"), C_DIV("K", 16), C_GE("M", 1), C_GE("N", 1),
};
static const RadConstraint cGemmW4a16Asym[] = {
    C_IN("dtype", "w4a16_asym"), C_EQ("group", 128), C_DIV("K", 128), C_GE("M", 1), C_GE("N", 1),
};
static const RadConstraint cGemmW4a8i8Asym[] = {
    C_IN("dtype", "w4a8i8_asym"), C_EQ("group", 128), C_DIV("K", 128), C_GE("M", 1), C_GE("N", 1),
};

static const RadConstraint cLogitsBf16[] = {
    C_IN("dtype", "bf16"), C_GE("n_embd", 1), C_GE("n_vocab", 1),
};
static const RadConstraint cLogitsI8[] = {
    C_IN("dtype", "bf16"), C_DIV("n_embd", 128), C_GE("n_embd", 128), C_GE("n_vocab", 1),
};

static const RadConstraint cAttnPagedBf16[] = {
    C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "bf16"), C_IN("head_dim", "64 128 256 512"),
    C_GE("gqa", 1), C_GE("block_size", 1), C_GE("q_len", 1), C_GE("window", 0),
};
static const RadConstraint cAttnPagedI8[] = {
    C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "i8"), C_IN("head_dim", "64 128 256 512"),
    C_GE("gqa", 1), C_GE("block_size", 1), C_GE("q_len", 1), C_GE("window", 0),
};
static const RadConstraint cAttnPagedFp8[] = {
    C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "fp8_e4m3"), C_IN("head_dim", "64 128 256 512"),
    C_GE("gqa", 1), C_GE("block_size", 1), C_GE("q_len", 1), C_GE("window", 0),
};
static const RadConstraint cAttnPagedAnchorBf16[] = {
    C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "bf16"), C_IN("head_dim", "64 128 256 512"),
    C_GE("gqa", 1), C_GE("block_size", 1), C_GE("q_len", 1), C_GE("window", 1),
};
static const RadConstraint cAttnPagedAnchorI8[] = {
    C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "i8"), C_IN("head_dim", "64 128 256 512"),
    C_GE("gqa", 1), C_GE("block_size", 1), C_GE("q_len", 1), C_GE("window", 1),
};
static const RadConstraint cAttnPagedAnchorFp8[] = {
    C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "fp8_e4m3"), C_IN("head_dim", "64 128 256 512"),
    C_GE("gqa", 1), C_GE("block_size", 1), C_GE("q_len", 1), C_GE("window", 1),
};
static const RadConstraint cAttnDenseQ[] = {
    C_IN("dtype", "bf16"), C_IN("head_dim", "64 72"), C_GE("gqa", 1), C_EQ("causal", 0),
};
static const RadConstraint cAttnDense[] = {
    C_IN("dtype", "bf16"), C_IN("head_dim", "64 128 256"), C_GE("gqa", 1),
};
static const RadConstraint cSamAttn[] = {
    C_IN("dtype", "bf16"), C_EQ("head_dim", 64), C_GE("n_head", 1),
    C_GE("grid_h", 1), C_GE("grid_w", 1), C_GE("window", 0),
};

static const RadConstraint cGdnKkt[] = { C_EQ("head_k", 128), C_EQ("chunk", 64) };
static const RadConstraint cGdnScan[] = {
    C_EQ("head_k", 128), C_EQ("head_v", 128), C_EQ("chunk", 64),
};
static const RadConstraint cGdnRec[] = {
    C_EQ("head_k", 128), C_EQ("head_v", 128), C_IN("state_form", "per_candidate"),
};
static const RadConstraint cGdnRecAnchor[] = {
    C_EQ("head_k", 128), C_EQ("head_v", 128), C_IN("state_form", "anchor"),
};
static const RadConstraint cGdnConvRec[] = {
    C_EQ("head_k", 128), C_EQ("head_v", 128), C_EQ("conv_width", 4),
    C_GE("q_len", 1), C_LE("q_len", 8), C_IN("state_form", "per_candidate"),
};
static const RadConstraint cGdnConvRecAnchor[] = {
    C_EQ("head_k", 128), C_EQ("head_v", 128), C_EQ("conv_width", 4),
    C_GE("q_len", 1), C_LE("q_len", 8), C_IN("state_form", "anchor"),
};
static const RadConstraint cGdnConvRecWide[] = {
    C_EQ("head_k", 128), C_EQ("head_v", 128), C_EQ("conv_width", 4),
    C_GE("q_len", 1), C_LE("q_len", 8), C_DIV("n_head_v", 2),
    C_IN("state_form", "per_candidate"), C_IN("group", "256"),
};
static const RadConstraint cGdnConvRecWideAnchor[] = {
    C_EQ("head_k", 128), C_EQ("head_v", 128), C_EQ("conv_width", 4),
    C_GE("q_len", 1), C_LE("q_len", 8), C_DIV("n_head_v", 2),
    C_IN("state_form", "anchor"), C_IN("group", "256"),
};

static const RadConstraint cHadQuantI8g256[] = {
    C_EQ("group", 256), C_DIV("n", 256), C_IN("dtype", "bf16"),
};
static const RadConstraint cHadQuantI8g128[] = {
    C_EQ("group", 128), C_DIV("n", 128), C_IN("dtype", "bf16"),
};
static const RadConstraint cGatedHadI8g256[] = {
    C_EQ("group", 256), C_DIV("n", 256), C_IN("dtype", "bf16"), C_IN("act", "silu sigmoid"),
};
static const RadConstraint cGatedHadI8g128[] = {
    C_EQ("group", 128), C_DIV("n", 128), C_IN("dtype", "bf16"), C_IN("act", "silu sigmoid"),
};
static const RadConstraint cGatedQuantFp8[] = {
    C_EQ("group", 128), C_DIV("n", 128), C_IN("dtype", "bf16"), C_IN("act", "silu sigmoid gelu_tanh"),
};
static const RadConstraint cQuantFp8[] = {
    C_EQ("group", 128), C_DIV("n", 128), C_IN("dtype", "bf16"),
};
static const RadConstraint cCuQuantI8gNoGrp[] = {
    C_DIV("n", 128), C_GE("n", 128), C_IN("dtype", "bf16"),
};

static const RadConstraint cMoeGemmBf16[] = {
    C_IN("dtype", "bf16"), C_GE("M", 1), C_GE("N", 1), C_GE("K", 1),
    C_GE("n_expert", 1), C_LE("n_expert", 65535), C_GE("top_k", 1),
};
static const RadConstraint cMoeGemmI8a8h[] = {
    C_IN("dtype", "i8a8h"), C_IN("group", "128 256"), C_GE("M", 1), C_GE("N", 1), C_GE("K", 1),
    C_GE("n_expert", 1), C_LE("n_expert", 65535), C_GE("top_k", 1),
};
static const RadConstraint cMoeGemmFp8a8[] = {
    C_IN("dtype", "fp8a8 fp8a8f32"), C_EQ("group", 128), C_GE("M", 1), C_GE("N", 1), C_GE("K", 1),
    C_GE("n_expert", 1), C_LE("n_expert", 65535), C_GE("top_k", 1),
};
static const RadConstraint cMoeGemmMxfp8a8[] = {
    C_IN("dtype", "mxfp8a8"), C_IN("group", "32 128"), C_GE("M", 1), C_GE("N", 1), C_GE("K", 1),
    C_GE("n_expert", 1), C_LE("n_expert", 65535), C_GE("top_k", 1),
};
static const RadConstraint cMoeGemmMxfp4a8[] = {
    C_IN("dtype", "mxfp4a8"), C_EQ("group", 32), C_GE("M", 1), C_GE("N", 1), C_GE("K", 1),
    C_GE("n_expert", 1), C_LE("n_expert", 65535), C_GE("top_k", 1),
};
static const RadConstraint cMoeGemmNvfp4a8[] = {
    C_IN("dtype", "nvfp4a8"), C_IN("group", "16 128"), C_DIV("K", 16), C_GE("M", 1), C_GE("N", 1),
    C_GE("n_expert", 1), C_LE("n_expert", 65535), C_GE("top_k", 1),
};
static const RadConstraint cRouterGemmTopkScatter[] = {
    C_IN("dtype", "bf16"), C_GE("M", 1), C_LE("M", 64), C_GE("K", 1),
    C_GE("n_expert", 1), C_LE("n_expert", 512), C_GE("top_k", 1), C_LE("top_k", 32),
};
static const RadConstraint cCuRouterTopkScatter[] = {
    C_IN("dtype", "bf16"), C_GE("M", 1), C_LE("M", 64),
    C_GE("n_expert", 1), C_LE("n_expert", 512), C_GE("top_k", 1), C_LE("top_k", 32),
};
static const RadConstraint cCuMoeScatter[] = {
    C_GE("M", 1), C_LE("M", 64), C_GE("n_expert", 1), C_LE("n_expert", 512),
    C_GE("top_k", 1), C_LE("top_k", 32),
};
static const RadConstraint cCuMoeGather[] = {
    C_IN("dtype", "bf16"), C_GE("M", 1), C_GE("n", 1), C_GE("top_k", 1), C_LE("top_k", 64),
};

/* Native multi-GPU collectives (P2P rows; _host twins flip device.p2p 1 -> 0 automatically). */
static const RadConstraint cCuAllReduceExact[] = {
    C_GE("world_size", 2), C_LE("world_size", 8), C_GE("numel", 1),
    C_IN("dtype", "bf16 f16 f32"), C_EQ("exact", 1), C_EQ(RAD_FACT_P2P, 1),
};
static const RadConstraint cCuAllReduceTi8[] = {
    C_GE("world_size", 2), C_LE("world_size", 8), C_GE("numel", 1),
    C_IN("dtype", "bf16 f16 f32"), C_EQ("exact", 0), C_EQ(RAD_FACT_P2P, 1),
};
static const RadConstraint cCuAllGather[] = {
    C_GE("world_size", 2), C_LE("world_size", 8), C_GE("numel", 1),
    C_IN("dtype", "bf16 f16 f32 i32 u32"), C_EQ(RAD_FACT_P2P, 1),
};
static const RadConstraint cCuArRmsNorm[] = {
    C_GE("world_size", 2), C_LE("world_size", 8), C_GE("M", 1),
    C_GE("n", 8), C_DIV("n", 8), C_IN("dtype", "bf16"), C_EQ(RAD_FACT_P2P, 1),
};
static const RadConstraint cCuArRmsNormQuantFp8[] = {
    C_GE("world_size", 2), C_LE("world_size", 8), C_GE("M", 1),
    C_GE("n", 128), C_DIV("n", 128), C_EQ("group", 128),
    C_IN("dtype", "bf16"), C_EQ(RAD_FACT_P2P, 1),
};
static const RadConstraint cCuArRmsNormHadQuant128[] = {
    C_GE("world_size", 2), C_LE("world_size", 8), C_GE("M", 1),
    C_GE("n", 128), C_DIV("n", 128), C_EQ("group", 128),
    C_IN("dtype", "bf16"), C_EQ(RAD_FACT_P2P, 1),
};
static const RadConstraint cCuArRmsNormHadQuant256[] = {
    C_GE("world_size", 2), C_LE("world_size", 8), C_GE("M", 1),
    C_GE("n", 256), C_DIV("n", 256), C_EQ("group", 256),
    C_IN("dtype", "bf16"), C_EQ(RAD_FACT_P2P, 1),
};
static const RadConstraint cCuArRmsNormQuantI8g[] = {
    C_GE("world_size", 2), C_LE("world_size", 8), C_GE("M", 1),
    C_GE("n", 128), C_DIV("n", 128), C_IN("dtype", "bf16"), C_EQ(RAD_FACT_P2P, 1),
};
static const RadConstraint cCuArRmsNormQuantI8[] = {
    C_GE("world_size", 2), C_LE("world_size", 8), C_GE("M", 1),
    C_GE("n", 16), C_DIV("n", 16), C_IN("dtype", "bf16"), C_EQ(RAD_FACT_P2P, 1),
};
static const RadConstraint cCuEmbedLookupBf16[] = {
    C_GE("M", 1), C_GE("n_vocab", 1), C_GE("n_embd", 1), C_IN("dtype", "bf16"),
};
static const RadConstraint cCuArHcWrite[] = {
    C_GE("world_size", 2), C_LE("world_size", 8), C_GE("M", 1),
    C_GE("n", 8), C_DIV("n", 8), C_GE("hc", 2), C_LE("hc", 8),
    C_IN("dtype", "bf16"), C_EQ(RAD_FACT_P2P, 1),
};
static const RadConstraint cCuArGatherHcWrite[] = {
    C_GE("world_size", 2), C_LE("world_size", 8), C_GE("M", 1),
    C_GE("n", 8), C_DIV("n", 8), C_GE("hc", 2), C_LE("hc", 8),
    C_GE("top_k", 1), C_LE("top_k", 64), C_IN("dtype", "bf16"), C_EQ(RAD_FACT_P2P, 1),
};
static const RadConstraint cCuArGatherRmsNormHad128[] = {
    C_GE("world_size", 2), C_LE("world_size", 8), C_GE("M", 1),
    C_GE("n", 128), C_DIV("n", 128), C_EQ("group", 128),
    C_GE("top_k", 1), C_LE("top_k", 64), C_IN("dtype", "bf16"), C_EQ(RAD_FACT_P2P, 1),
};
static const RadConstraint cCuArGatherRmsNormHad256[] = {
    C_GE("world_size", 2), C_LE("world_size", 8), C_GE("M", 1),
    C_GE("n", 256), C_DIV("n", 256), C_EQ("group", 256),
    C_GE("top_k", 1), C_LE("top_k", 64), C_IN("dtype", "bf16"), C_EQ(RAD_FACT_P2P, 1),
};
static const RadConstraint cCuArMhcPost[] = {
    C_GE("world_size", 2), C_LE("world_size", 8), C_GE("M", 1),
    C_GE("n", 8), C_DIV("n", 8), C_GE("hc", 2), C_LE("hc", 8),
    C_IN("dtype", "bf16"), C_EQ(RAD_FACT_P2P, 1),
};

#ifdef CU_HAVE_GGML
#define CU_GG_T256 "q2_K q3_K q4_K q5_K q6_K iq4_xs iq2_xxs iq2_xs iq2_s iq3_xxs iq3_s iq1_s iq1_m"
#define CU_GG_T32  "q4_0 q4_1 q5_0 q5_1 q8_0 iq4_nl"
static const RadConstraint cCuGgMma256[] = {
    C_GE("M", 1), C_GE("N", 1), C_GE("K", 256), C_DIV("K", 256),
    C_IN("type", CU_GG_T256), C_IN("dtype", "bf16"),
};
static const RadConstraint cCuGgMma32[] = {
    C_GE("M", 1), C_GE("N", 1), C_GE("K", 32), C_DIV("K", 32),
    C_IN("type", CU_GG_T32), C_IN("dtype", "bf16"),
};
static const RadConstraint cCuGgLogitsMma256[] = {
    C_GE("M", 1), C_GE("n_vocab", 1), C_GE("n_embd", 256), C_DIV("n_embd", 256),
    C_IN("type", CU_GG_T256), C_IN("dtype", "bf16"),
};
static const RadConstraint cCuGgLogitsMma32[] = {
    C_GE("M", 1), C_GE("n_vocab", 1), C_GE("n_embd", 32), C_DIV("n_embd", 32),
    C_IN("type", CU_GG_T32), C_IN("dtype", "bf16"),
};
static const RadConstraint cCuGgMoeMma256[] = {
    C_GE("M", 1), C_GE("N", 1), C_GE("K", 256), C_DIV("K", 256),
    C_GE("n_expert", 1), C_LE("n_expert", 4096), C_GE("top_k", 1), C_IN("a_order", "token sorted"),
    C_IN("type", CU_GG_T256), C_IN("dtype", "bf16"),
};
static const RadConstraint cCuGgMoeMma32[] = {
    C_GE("M", 1), C_GE("N", 1), C_GE("K", 32), C_DIV("K", 32),
    C_GE("n_expert", 1), C_LE("n_expert", 4096), C_GE("top_k", 1), C_IN("a_order", "token sorted"),
    C_IN("type", CU_GG_T32), C_IN("dtype", "bf16"),
};
static const RadConstraint cCuGgEmbed256[] = {
    C_GE("M", 1), C_GE("n_vocab", 1), C_GE("n_embd", 256), C_DIV("n_embd", 256),
    C_IN("type", CU_GG_T256), C_IN("dtype", "bf16"),
};
static const RadConstraint cCuGgEmbed32[] = {
    C_GE("M", 1), C_GE("n_vocab", 1), C_GE("n_embd", 32), C_DIV("n_embd", 32),
    C_IN("type", CU_GG_T32), C_IN("dtype", "bf16"),
};
#undef CU_GG_T256
#undef CU_GG_T32
#endif

static int cu_fuse_gdn_conv_recurrent_had(const RadParam*, int, uint64_t, int, RadFuseStep*) {
    return RAD_E_UNSUPPORTED;
}

/* ================================================================== rows */

static const RadKernelInfo kKernels[] = {
    /* Hot PDL Elementwise, Norm, RoPE & KV Store */
    ROW_DEV_NOTUNE("cu_add_rmsnorm_bf16", "add_rmsnorm", "norm",
                   "CUDA vectorized 128-bit PDL fused residual add + RMSNorm (bf16)",
                   "dtype=bf16, f32/bf16 gain", "bf16 x/a/y, f32/bf16 w",
                   CU_PRIO + 10, cCuElemBf16, cu_rad_add_rmsnorm, nullptr, nullptr, nullptr,
                   cu_shape_add_rmsnorm),
    ROW_DEV_NOTUNE("cu_embed_lookup_bf16", "embed_lookup", "vocab",
                   "CUDA vectorized 128-bit coalesced PDL bf16 embedding table gather",
                   "dtype=bf16, any n_vocab/n_embd, VRAM or pinned host table",
                   "i32 tok, bf16 wte -> bf16 x (optional mult and vocab_offset)",
                   CU_PRIO + 10, cCuEmbedLookupBf16, cu_rad_embed_lookup_bf16, nullptr, nullptr,
                   nullptr, cu_shape_embed_lookup),
    ROW_DEV_NOTUNE("cu_rmsnorm_bf16", "rmsnorm", "norm",
                   "CUDA vectorized 128-bit PDL RMSNorm (bf16/f32 x -> bf16 y)",
                   "dtype=bf16, optional f32/bf16 gain", "bf16/f32 x, optional w -> bf16 y",
                   CU_PRIO + 10, cCuElemBf16, cu_rad_rmsnorm, nullptr, nullptr, nullptr,
                   cu_shape_rmsnorm),
    ROW_DEV_NOTUNE("cu_silu_mul_bf16", "silu_mul", "elem",
                   "CUDA vectorized 128-bit PDL fused silu(gate) * up (bf16)",
                   "dtype=bf16, fused [M, 2n] -> [M, n]", "bf16 gate_up -> bf16 y",
                   CU_PRIO + 10, cCuElemBf16, cu_rad_silu_mul, nullptr, nullptr, nullptr,
                   cu_shape_silu_mul),
    ROW_DEV_NOTUNE("cu_rope_bf16", "rope", "attn",
                   "CUDA PDL single-angle-per-pair in-place RoPE (neox/gptj/mrope/imrope/axial)",
                   "any head_dim, even rotary_dim", "bf16 qkv, i32 pos",
                   CU_PRIO + 10, cCuRopeRow, cu_rad_rope, nullptr, nullptr, nullptr,
                   cu_shape_rope),
    ROW_DEV_NOTUNE("cu_rope_rows_bf16", "rope_rows", "attn",
                   "CUDA PDL single-angle-per-pair in-place RoPE (row-tiled)",
                   "any head_dim, even rotary_dim", "bf16 qkv, i32 pos",
                   CU_PRIO + 10, cCuRopeRow, cu_rad_rope, nullptr, nullptr, nullptr,
                   cu_shape_rope),
    ROW_DEV_NOTUNE("cu_kv_store_bf16", "kv_store", "attn",
                   "CUDA vectorized 128-bit PDL paged bf16 KV cache scatter",
                   "kv_dtype=bf16, block_size >= 1", "bf16 k/v/cache, i32 slot_mapping",
                   CU_PRIO + 10, cCuKvStoreBf16, cu_rad_kv_store_bf16, nullptr, nullptr, nullptr,
                   cu_shape_kv_store),
    ROW_DEV_NOTUNE("cu_kv_store_i8", "kv_store", "attn",
                   "CUDA PDL paged int8 KV cache scatter with f16 scales",
                   "kv_dtype=i8, head_dim <= 512, block_size >= 1", "bf16 k/v, i8 cache, i32 slot_mapping",
                   CU_PRIO + 10, cCuKvStoreI8, cu_rad_kv_store_i8, nullptr, nullptr, nullptr,
                   cu_shape_kv_store),
    ROW_DEV_NOTUNE("cu_kv_store_fp8", "kv_store", "attn",
                   "CUDA vectorized PDL paged fp8_e4m3 KV cache scatter (HW cvt on sm_89+)",
                   "kv_dtype=fp8_e4m3, block_size >= 1", "bf16 k/v, fp8 cache, i32 slot_mapping",
                   CU_PRIO + 10, cCuKvStoreFp8, cu_rad_kv_store_fp8, nullptr, nullptr, nullptr,
                   cu_shape_kv_store),
    ROW_DEV_NOTUNE("cu_qk_norm_rope_bf16", "qk_norm_rope", "attn",
                   "CUDA parallel 1-warp-per-head PDL Q/K RMSNorm + RoPE (optional V norm)",
                   "head_dim 32..512 (mult 32), mode neox/gptj", "bf16 qkv, bf16/f32 gains, i32/f32 pos",
                   CU_PRIO + 10, cCuQkNormRope, cu_rad_qk_norm_rope),
    ROW_DEV_NOTUNE("cu_qkv_norm_rope_bf16", "qkv_norm_rope", "attn",
                   "CUDA parallel 1-warp-per-head PDL separate Q/K/V RMSNorm + NeoX RoPE",
                   "head_dim 32..512 (mult 32), mode neox, dtype bf16", "bf16 q/k/v, bf16/f32 gains, i32 pos",
                   CU_PRIO + 10, cCuQkvNormRope, cu_rad_qkv_norm_rope, nullptr, nullptr, nullptr,
                   cu_shape_qkv_norm_rope),
    ROW_DEV_NOTUNE("cu_qkv_norm_rope_kv_store_bf16", "qkv_norm_rope_kv_store", "attn",
                   "CUDA parallel 1-warp-per-head PDL Q/K/V RMSNorm + NeoX RoPE + BF16 paged KV store",
                   "head_dim 32..512 (mult 32), mode neox, kv_dtype bf16", "bf16 q/k/v/cache, i32 pos/slots",
                   CU_PRIO + 10, cCuQkvNormRopeKvBf16, cu_rad_qkv_norm_rope_kv_store, nullptr, nullptr, nullptr,
                   cu_shape_qkv_norm_rope_kv_store),
    ROW_DEV_NOTUNE("cu_qkv_norm_rope_kv_store_i8", "qkv_norm_rope_kv_store", "attn",
                   "CUDA parallel 1-warp-per-head PDL Q/K/V RMSNorm + NeoX RoPE + int8 paged KV store",
                   "head_dim 32..512 (mult 32), mode neox, kv_dtype i8", "bf16 q/k/v, i8 cache, i32 pos/slots",
                   CU_PRIO + 10, cCuQkvNormRopeKvI8, cu_rad_qkv_norm_rope_kv_store, nullptr, nullptr, nullptr,
                   cu_shape_qkv_norm_rope_kv_store),
    ROW_DEV_NOTUNE("cu_qkv_norm_rope_kv_store_fp8", "qkv_norm_rope_kv_store", "attn",
                   "CUDA parallel 1-warp-per-head PDL Q/K/V RMSNorm + NeoX RoPE + FP8 E4M3 paged KV store",
                   "head_dim 32..512 (mult 32), mode neox, kv_dtype fp8_e4m3", "bf16 q/k/v, fp8 cache, i32 pos/slots",
                   CU_PRIO + 10, cCuQkvNormRopeKvFp8, cu_rad_qkv_norm_rope_kv_store, nullptr, nullptr, nullptr,
                   cu_shape_qkv_norm_rope_kv_store),
    ROW_DEV_NOTUNE("cu_norm_add_norm_bf16", "norm_add_norm", "norm",
                   "CUDA vectorized 128-bit PDL fused post-norm + residual add + pre-norm",
                   "dtype=bf16, n <= 6144", "bf16 a/x/y, f32 gains",
                   CU_PRIO + 10, cCuNormAddNorm, cu_rad_norm_add_norm),
    ROW_DEV_NOTUNE("cu_act_mul_bf16", "act_mul", "elem",
                   "CUDA vectorized 128-bit PDL gated activation (silu/gelu/gelu_tanh/sigmoid/relu)",
                   "dtype=bf16, any M, n", "bf16 a, b -> bf16 y",
                   CU_PRIO + 10, cCuElemBf16, cu_rad_act_mul, nullptr, nullptr, nullptr,
                   cu_shape_binary),
    ROW_DEV_NOTUNE("cu_add_bf16", "add", "elem",
                   "CUDA vectorized 128-bit PDL elementwise bf16 add (with row broadcast & div)",
                   "dtype=bf16, any M, n", "bf16 a, b -> bf16 y",
                   CU_PRIO + 10, cCuElemBf16, cu_rad_add, nullptr, nullptr, nullptr,
                   cu_shape_binary),
    ROW_DEV_NOTUNE("cu_mul_weight_bf16", "mul_weight", "elem",
                   "CUDA vectorized 128-bit PDL bf16 activation * scalar or row weight",
                   "dtype=bf16, any M, n", "bf16 x, bf16/f32 w -> bf16 y",
                   CU_PRIO + 10, cCuElemBf16, cu_rad_mul_weight, nullptr, nullptr, nullptr,
                   cu_shape_mul_weight),
    ROW_DEV_NOTUNE("cu_logit_softcap", "logit_softcap", "elem",
                   "CUDA PDL logit soft-capping cap * tanh(x / cap) (bf16/f32)",
                   "dtype bf16/f32, any M, n", "bf16/f32 x -> y",
                   CU_PRIO + 10, cCuLogitSoftcap, cu_rad_logit_softcap),
    ROW_DEV_NOTUNE("cu_swiglu_oss_bf16", "swiglu_oss", "elem",
                   "CUDA PDL GPT-OSS clamped SwiGLU (min(g,L)*sigmoid(a*min(g,L)))*(clamp(u,-L,L)+1)",
                   "dtype=bf16, any M, n", "bf16 gate_up -> bf16 y",
                   CU_PRIO + 10, cCuSwigluOss, cu_rad_swiglu_oss),
    ROW_DEV_NOTUNE("cu_qk_norm_rope_gate", "qk_norm_rope_gate", "attn",
                   "CUDA PDL QK RMSNorm + partial NeoX RoPE + interleaved gate split",
                   "head_dim 64/128/256, q_dtype=bf16", "bf16 qg/k -> qo/ko/go",
                   CU_PRIO + 10, cCuQkNormRopeGate, cu_rad_qk_norm_rope_gate),
    ROW_DEV_NOTUNE("cu_qk_norm_rope_gate_kv_store_bf16", "qk_norm_rope_gate_kv_store", "attn",
                   "CUDA PDL qk_norm_rope_gate + paged BF16 KV store",
                   "head_dim 64/128/256, q_dtype=bf16, kv_dtype=bf16", "bf16 qg/k/v -> qo/ko/go/cache",
                   CU_PRIO + 10, cCuQkNormRopeGateKvBf16, cu_rad_qk_norm_rope_gate_kv_store),
    ROW_DEV_NOTUNE("cu_qk_norm_rope_gate_kv_store_i8", "qk_norm_rope_gate_kv_store", "attn",
                   "CUDA PDL qk_norm_rope_gate + paged int8 KV store with f16 scales",
                   "head_dim 64/128/256, q_dtype=bf16, kv_dtype=i8", "bf16 qg/k/v -> qo/ko/go, i8 cache",
                   CU_PRIO + 10, cCuQkNormRopeGateKvI8, cu_rad_qk_norm_rope_gate_kv_store),
    ROW_DEV_NOTUNE("cu_qk_norm_rope_gate_kv_store_fp8", "qk_norm_rope_gate_kv_store", "attn",
                   "CUDA PDL qk_norm_rope_gate + paged E4M3 FP8 KV store (HW cvt on sm_89+)",
                   "head_dim 64/128/256, q_dtype=bf16, kv_dtype=fp8_e4m3", "bf16 qg/k/v -> qo/ko/go, fp8 cache",
                   CU_PRIO + 10, cCuQkNormRopeGateKvFp8, cu_rad_qk_norm_rope_gate_kv_store),

    /* Dense GEMM & Runtime LoRA */
    ROW_DEV_NOTUNE("cu_gemm_bf16", "gemm_nt", "gemm",
                   "CUDA bf16 GEMM: Basalt-adapted warp-per-row GEMV decode (M<=8) and cuBLAS "
                   "Tensor Core prefill (M>8) with FP32 accumulation",
                   "dtype=bf16, any M, N, K", "bf16 a, b -> bf16 y",
                   CU_PRIO, cGemmBf16, cu_rad_gemm_bf16, nullptr, nullptr, nullptr,
                   cu_shape_gemm_bf16),
    ROW_DEV_NOTUNE("cu_gemm_f16", "gemm_nt", "gemm",
                   "CUDA f16 GEMM: warp-per-row GEMV decode (M<=8) and cuBLAS Tensor Core prefill",
                   "dtype=f16, any M, N, K", "f16 a, b -> f16 y",
                   CU_PRIO, cGemmF16, cu_rad_gemm_f16, nullptr, nullptr, nullptr,
                   cu_shape_gemm_bf16),
    ROW_DEV_NOTUNE("cu_gemm_bias_bf16", "gemm_nt_bias", "gemm",
                   "CUDA biased bf16 GEMM: cuBLAS (beta=1 for in-place residual) + epilogue",
                   "dtype=bf16, act none/gelu/gelu_tanh, any M, N, K", "bf16 a, b, res -> bf16 y",
                   CU_PRIO, cGemmBiasBf16, cu_rad_gemm_nt_bias, nullptr, nullptr, nullptr,
                   cu_shape_gemm_nt_bias),
    ROW_DEV_NOTUNE("cu_gemm_nt_f32", "gemm_nt_f32", "gemm",
                   "CUDA BF16 x (BF16/F32) -> F32 GEMM: cuBLAS TC prefill + PDL warp-per-row decode",
                   "dtype=bf16, w_dtype f32/bf16, any M, N, K", "bf16 a, f32/bf16 b -> f32 y",
                   CU_PRIO, cGemmNtF32, cu_rad_gemm_nt_f32),
    ROW_DEV_NOTUNE("cu_lora_shrink", "lora_shrink", "gemm",
                   "CUDA PDL warp-per-output runtime LoRA shrink (base rows untouched)",
                   "any M, K, 1<=R<=65536, 1<=S<=2^20; bf16/f16/f32/fp8/i8 a",
                   "bf16/f16/f32/fp8/i8 a, bf16 lora_a, i32 slot -> f32 t",
                   CU_PRIO, cCuLoraShrink, cu_rad_lora_shrink),
    ROW_DEV_NOTUNE("cu_lora_expand", "lora_expand", "gemm",
                   "CUDA PDL runtime LoRA expand (base rows untouched, exact j-ascending sum)",
                   "any M, N, 1<=R<=65536, 1<=S<=2^20; bf16/f16/f32 y",
                   "f32 t/scale, bf16 lora_b, i32 slot, bf16/f16/f32 y inout",
                   CU_PRIO, cCuLoraExpand, cu_rad_lora_expand),
    ROW_DEV_NOTUNE("cu_lora_expand_mm", "lora_expand_mm", "gemm",
                   "CUDA PDL runtime LoRA expand_mm (bf16-rounded t, base rows untouched)",
                   "any M, N, 1<=R<=65536, 1<=S<=2^20; bf16/f16/f32 y",
                   "f32 t (rounded bf16), f32 scale, bf16 lora_b, i32 slot, bf16/f16/f32 y inout",
                   CU_PRIO, cCuLoraExpand, cu_rad_lora_expand_mm),

    /* Quantized GEMM */
    ROW_DEV_NOTUNE("cu_gemm_i8a8h_g256", "gemm_nt_q", "gemm",
                   "CUDA __dp4a w8a8 trunk GEMM (IQ8R group 256): weight-streaming decode arm "
                   "(M<=16) and 64x64 shared-memory tiled prefill arm, exact libref fold order",
                   "dtype=i8a8h, group=256, K%256==0", "i8 a/b, f32 a_scale, bf16 b_scale -> bf16 y",
                   CU_PRIO, cGemmIq8r256, cu_rad_gemm_i8a8h_g256, nullptr, cu_layout_iq8r,
                   cu_relayout_iq8r, cu_shape_gemm_i8a8h),
    ROW_DEV_NOTUNE("cu_gemm_i8a8h_g128", "gemm_nt_q", "gemm",
                   "CUDA __dp4a w8a8 GEMM (group 128, i8a8h and unrotated i8a8)",
                   "dtype=i8a8h/i8a8, group=128, K%128==0",
                   "i8 a/b, f32 a_scale, bf16 b_scale -> bf16 y",
                   CU_PRIO, cGemmIq8r128, cu_rad_gemm_i8a8h_g128, nullptr, nullptr, nullptr,
                   cu_shape_gemm_i8a8h),
    ROW_DEV_NOTUNE("cu_gemm_fp8a8", "gemm_nt_q", "gemm",
                   "CUDA E4M3 FP8 block/per-row GEMM (group 128, bf16/f32 weight scales)",
                   "dtype=fp8a8/fp8a8f32, group=128, K%128==0", "fp8 a/b, scales -> bf16 y",
                   CU_PRIO, cGemmFp8a8, cu_rad_gemm_fp8a8),
    ROW_DEV_NOTUNE("cu_gemm_mxfp8a8", "gemm_nt_q", "gemm",
                   "CUDA OCP MXFP8 E4M3 + UE8M0 GEMM (group 32)",
                   "dtype=mxfp8a8, group=32, K%32==0", "fp8 a/b, e8m0 b_scale -> bf16 y",
                   CU_PRIO, cGemmMxfp8a8, cu_rad_gemm_fp8a8),
    ROW_DEV_NOTUNE("cu_gemm_mxfp4a8", "gemm_nt_q", "gemm",
                   "CUDA OCP MXFP4 E2M1 + UE8M0 GEMM (group 32, optional ParoQuant parts)",
                   "dtype=mxfp4a8, group=32, K%32==0", "fp8/bf16 a, fp4 b, u8/e8m0 b_scale -> bf16 y",
                   CU_PRIO, cGemmMxfp4a8, cu_rad_gemm_mxfp4a8),
    ROW_DEV_NOTUNE("cu_gemm_nvfp4a8", "gemm_nt_q", "gemm",
                   "CUDA NVFP4 E2M1 + F32 block-16 GEMM (optional ParoQuant parts)",
                   "dtype=nvfp4a8, group=16/128, K%16==0", "fp8/bf16 a, fp4 b, f32 b_scale -> bf16 y",
                   CU_PRIO, cGemmNvfp4a8, cu_rad_gemm_nvfp4a8),
    ROW_DEV_NOTUNE("cu_gemm_w4a16_asym", "gemm_nt_q", "gemm",
                   "CUDA 4-bit asymmetric GEMM (w4a16_asym: AWQ/GPTQ/CT-INT4, group 128)",
                   "dtype=w4a16_asym, group=128, K%128==0",
                   "bf16/f16 a, u4 b, packed f16 scale+zero -> bf16 y",
                   CU_PRIO, cGemmW4a16Asym, cu_rad_gemm_w4a16_asym, nullptr, cu_layout_w4_asym,
                   cu_relayout_w4_asym, nullptr, cu_unrelayout_w4_asym),
    ROW_DEV_NOTUNE("cu_gemm_w4a8i8_asym", "gemm_nt_q", "gemm",
                   "CUDA __dp4a 4-bit asymmetric x int8 activation GEMM (w4a8i8_asym, group 128)",
                   "dtype=w4a8i8_asym, group=128, K%128==0",
                   "i8 a, f32 a_scale, u4 b, packed f16 scale+zero -> bf16 y",
                   CU_PRIO, cGemmW4a8i8Asym, cu_rad_gemm_w4a8i8_asym, nullptr, cu_layout_w4_asym,
                   cu_relayout_w4_asym, nullptr, cu_unrelayout_w4_asym),

    /* LM-head logits GEMM */
    ROW_DEV_NOTUNE("cu_logits_gemm_i8", "logits_gemm", "head",
                   "CUDA int8 LM-head logits GEMM (r4d.i8lm.r128 layout, bf16 scale per 128 K)",
                   "dtype=bf16, n_embd%128==0, i8 head", "bf16 hout, i8 head -> f32 logits",
                   CU_PRIO + 10, cLogitsI8, cu_rad_logits_gemm_i8, nullptr, cu_layout_i8_head,
                   cu_relayout_i8_head, cu_shape_logits_gemm, cu_unrelayout_i8_head),
    ROW_DEV_NOTUNE("cu_logits_gemm_bf16", "logits_gemm", "head",
                   "CUDA bf16 LM-head logits GEMM: warp-per-row GEMV decode and cuBLAS prefill",
                   "dtype=bf16, any n_embd, n_vocab", "bf16 hout, bf16 head -> f32 logits",
                   CU_PRIO, cLogitsBf16, cu_rad_logits_gemm_bf16, nullptr, nullptr, nullptr,
                   cu_shape_logits_gemm),

    /* Attention */
    ROW_DEV_NOTUNE("cu_attn_paged_bf16", "attn_paged", "attn",
                   "CUDA GQA Split-KV FlashDecoding + BF16 Tensor Core FlashAttention-2 prefill (bf16 KV)",
                   "q_dtype=bf16, kv_dtype=bf16, head_dim 64/128/256/512", "bf16 q/kv -> bf16 out",
                   CU_PRIO, cAttnPagedBf16, cu_rad_attn_paged_bf16, cu_rad_attn_paged_scratch,
                   nullptr, nullptr, cu_shape_attn_paged),
    ROW_DEV_NOTUNE("cu_attn_paged_i8", "attn_paged", "attn",
                   "CUDA GQA Split-KV FlashDecoding + FlashAttention-2 prefill over int8 KV cache",
                   "q_dtype=bf16, kv_dtype=i8, head_dim 64/128/256/512", "bf16 q, i8 kv -> bf16 out",
                   CU_PRIO, cAttnPagedI8, cu_rad_attn_paged_i8, cu_rad_attn_paged_scratch,
                   nullptr, nullptr, cu_shape_attn_paged_i8),
    ROW_DEV_NOTUNE("cu_attn_paged_fp8", "attn_paged", "attn",
                   "CUDA GQA Split-KV FlashDecoding + FlashAttention-2 prefill over E4M3 FP8 KV cache",
                   "q_dtype=bf16, kv_dtype=fp8_e4m3, head_dim 64/128/256/512",
                   "bf16 q, fp8 kv -> bf16 out",
                   CU_PRIO, cAttnPagedFp8, cu_rad_attn_paged_fp8, cu_rad_attn_paged_scratch,
                   nullptr, nullptr, cu_shape_attn_paged),
    ROW_DEV_NOTUNE("cu_attn_paged_qrow_bf16", "attn_paged_qrow", "attn",
                   "CUDA pitched-Q GQA Split-KV FlashDecoding + FlashAttention-2 prefill (bf16 KV)",
                   "q_dtype=bf16, kv_dtype=bf16, head_dim 64/128/256/512", "bf16 q/kv -> bf16 out",
                   CU_PRIO, cAttnPagedBf16, cu_rad_attn_paged_bf16, cu_rad_attn_paged_scratch,
                   nullptr, nullptr, cu_shape_attn_paged),
    ROW_DEV_NOTUNE("cu_attn_paged_qrow_i8", "attn_paged_qrow", "attn",
                   "CUDA pitched-Q GQA Split-KV FlashDecoding + FlashAttention-2 prefill (i8 KV)",
                   "q_dtype=bf16, kv_dtype=i8, head_dim 64/128/256/512", "bf16 q, i8 kv -> bf16 out",
                   CU_PRIO, cAttnPagedI8, cu_rad_attn_paged_i8, cu_rad_attn_paged_scratch,
                   nullptr, nullptr, cu_shape_attn_paged_i8),
    ROW_DEV_NOTUNE("cu_attn_paged_qrow_fp8", "attn_paged_qrow", "attn",
                   "CUDA pitched-Q GQA Split-KV FlashDecoding + FlashAttention-2 prefill (fp8 KV)",
                   "q_dtype=bf16, kv_dtype=fp8_e4m3, head_dim 64/128/256/512",
                   "bf16 q, fp8 kv -> bf16 out",
                   CU_PRIO, cAttnPagedFp8, cu_rad_attn_paged_fp8, cu_rad_attn_paged_scratch,
                   nullptr, nullptr, cu_shape_attn_paged),
    ROW_DEV_NOTUNE("cu_attn_paged_sink_bf16", "attn_paged_sink", "attn",
                   "CUDA GQA Split-KV FlashDecoding + prefill paged attention with per-head sinks (bf16 KV)",
                   "q_dtype=bf16, kv_dtype=bf16, head_dim 64/128/256/512", "bf16 q/kv, f32 sinks -> bf16 out",
                   CU_PRIO, cAttnPagedBf16, cu_rad_attn_paged_sink_bf16, cu_rad_attn_paged_scratch),
    ROW_DEV_NOTUNE("cu_attn_paged_sink_i8", "attn_paged_sink", "attn",
                   "CUDA GQA Split-KV FlashDecoding + prefill paged attention with per-head sinks (i8 KV)",
                   "q_dtype=bf16, kv_dtype=i8, head_dim 64/128/256/512", "bf16 q, i8 kv, f32 sinks -> bf16 out",
                   CU_PRIO, cAttnPagedI8, cu_rad_attn_paged_sink_i8, cu_rad_attn_paged_scratch),
    ROW_DEV_NOTUNE("cu_attn_paged_sink_fp8", "attn_paged_sink", "attn",
                   "CUDA GQA Split-KV FlashDecoding + prefill paged attention with per-head sinks (fp8 KV)",
                   "q_dtype=bf16, kv_dtype=fp8_e4m3, head_dim 64/128/256/512", "bf16 q, fp8 kv, f32 sinks -> bf16 out",
                   CU_PRIO, cAttnPagedFp8, cu_rad_attn_paged_sink_fp8, cu_rad_attn_paged_scratch),
    ROW_DEV_NOTUNE("cu_attn_paged_tree_bf16", "attn_paged_tree", "attn",
                   "CUDA PDL speculative tree verification paged attention (bf16 KV)",
                   "q_dtype=bf16, kv_dtype=bf16, head_dim 64/128/256/512", "bf16 q/kv, i32 spec_parent -> bf16 out",
                   CU_PRIO, cAttnPagedBf16, cu_rad_attn_paged_tree_bf16),
    ROW_DEV_NOTUNE("cu_attn_paged_tree_i8", "attn_paged_tree", "attn",
                   "CUDA PDL speculative tree verification paged attention (i8 KV)",
                   "q_dtype=bf16, kv_dtype=i8, head_dim 64/128/256/512", "bf16 q, i8 kv, i32 spec_parent -> bf16 out",
                   CU_PRIO, cAttnPagedI8, cu_rad_attn_paged_tree_i8),
    ROW_DEV_NOTUNE("cu_attn_paged_tree_fp8", "attn_paged_tree", "attn",
                   "CUDA PDL speculative tree verification paged attention (fp8 KV)",
                   "q_dtype=bf16, kv_dtype=fp8_e4m3, head_dim 64/128/256/512", "bf16 q, fp8 kv, i32 spec_parent -> bf16 out",
                   CU_PRIO, cAttnPagedFp8, cu_rad_attn_paged_tree_fp8),
    ROW_DEV_NOTUNE("cu_attn_paged_qrow_tree_bf16", "attn_paged_qrow_tree", "attn",
                   "CUDA PDL pitched-Q speculative tree verification paged attention (bf16 KV)",
                   "q_dtype=bf16, kv_dtype=bf16, head_dim 64/128/256/512", "bf16 q/kv, i32 spec_parent -> bf16 out",
                   CU_PRIO, cAttnPagedBf16, cu_rad_attn_paged_tree_bf16),
    ROW_DEV_NOTUNE("cu_attn_paged_qrow_tree_i8", "attn_paged_qrow_tree", "attn",
                   "CUDA PDL pitched-Q speculative tree verification paged attention (i8 KV)",
                   "q_dtype=bf16, kv_dtype=i8, head_dim 64/128/256/512", "bf16 q, i8 kv, i32 spec_parent -> bf16 out",
                   CU_PRIO, cAttnPagedI8, cu_rad_attn_paged_tree_i8),
    ROW_DEV_NOTUNE("cu_attn_paged_qrow_tree_fp8", "attn_paged_qrow_tree", "attn",
                   "CUDA PDL pitched-Q speculative tree verification paged attention (fp8 KV)",
                   "q_dtype=bf16, kv_dtype=fp8_e4m3, head_dim 64/128/256/512", "bf16 q, fp8 kv, i32 spec_parent -> bf16 out",
                   CU_PRIO, cAttnPagedFp8, cu_rad_attn_paged_tree_fp8),
    ROW_DEV_NOTUNE("cu_attn_paged_anchor_window_bf16", "attn_paged_anchor_window", "attn",
                   "CUDA PDL shared-anchor sliding window paged attention (bf16 KV)",
                   "q_dtype=bf16, kv_dtype=bf16, head_dim 64/128/256/512, window >= 1", "bf16 q/kv -> bf16 out",
                   CU_PRIO, cAttnPagedAnchorBf16, cu_rad_attn_paged_anchor_window_bf16),
    ROW_DEV_NOTUNE("cu_attn_paged_anchor_window_i8", "attn_paged_anchor_window", "attn",
                   "CUDA PDL shared-anchor sliding window paged attention (i8 KV)",
                   "q_dtype=bf16, kv_dtype=i8, head_dim 64/128/256/512, window >= 1", "bf16 q, i8 kv -> bf16 out",
                   CU_PRIO, cAttnPagedAnchorI8, cu_rad_attn_paged_anchor_window_i8),
    ROW_DEV_NOTUNE("cu_attn_paged_anchor_window_fp8", "attn_paged_anchor_window", "attn",
                   "CUDA PDL shared-anchor sliding window paged attention (fp8 KV)",
                   "q_dtype=bf16, kv_dtype=fp8_e4m3, head_dim 64/128/256/512, window >= 1", "bf16 q, fp8 kv -> bf16 out",
                   CU_PRIO, cAttnPagedAnchorFp8, cu_rad_attn_paged_anchor_window_fp8),
    ROW_DEV_NOTUNE("cu_attn_dense_q", "attn_dense", "attn",
                   "CUDA query-tiled non-causal dense attention (head_dim 64/72, ViT)",
                   "dtype=bf16, head_dim 64/72, causal=0", "bf16 q/k/v -> bf16 out",
                   CU_PRIO + 10, cAttnDenseQ, cu_rad_attn_dense_bf16),
    ROW_DEV_NOTUNE("cu_attn_dense", "attn_dense", "attn",
                   "CUDA warp-32 dense varlen attention (head_dim 64/128/256)",
                   "dtype=bf16, head_dim 64/128/256", "bf16 q/k/v -> bf16 out",
                   CU_PRIO, cAttnDense, cu_rad_attn_dense_bf16),
    ROW_DEV_NOTUNE("cu_sam_attn_bf16", "sam_attn", "attn",
                   "CUDA SAM tower windowed/global attention (head_dim 64, decomposed rel_pos)",
                   "dtype=bf16, head_dim=64", "bf16 q/k/v/rel_pos -> bf16 out",
                   CU_PRIO, cSamAttn, cu_rad_sam_attn_bf16, nullptr, nullptr, nullptr,
                   cu_shape_sam_attn),

    /* Gated DeltaNet (GDN) */
    ROW_DEV_NOTUNE("cu_gdn_kkt_solve", "gdn_kkt_solve", "gdn",
                   "CUDA GDN chunk preamble: exact lower-triangular inverse (I+M)^{-1} in f32",
                   "head_k=128, chunk=64", "bf16 k, f32 beta/g -> bf16 A",
                   CU_PRIO, cGdnKkt, cu_rad_gdn_kkt_solve),
    ROW_DEV_NOTUNE("cu_gdn_chunk_scan", "gdn_chunk_scan", "gdn",
                   "CUDA GDN chunked scan with register state (f32 or f16 state)",
                   "head_k=128, head_v=128, chunk=64", "bf16 q/k/v/A -> bf16 o, optional state",
                   CU_PRIO, cGdnScan, cu_rad_gdn_chunk_scan),
    ROW_DEV_NOTUNE("cu_gdn_recurrent_update", "gdn_recurrent_update", "gdn",
                   "CUDA GDN decode recurrence (per_candidate state, f32/f16, fused gated RMSNorm)",
                   "head_k=128, head_v=128, state_form=per_candidate", "bf16 q/k/v -> bf16 o",
                   CU_PRIO, cGdnRec, cu_rad_gdn_recurrent_update),
    ROW_DEV_NOTUNE("cu_gdn_recurrent_update_anchor", "gdn_recurrent_update", "gdn",
                   "CUDA GDN decode recurrence (anchor state form with prefix replay)",
                   "head_k=128, head_v=128, state_form=anchor", "bf16 q/k/v -> bf16 o",
                   CU_PRIO, cGdnRecAnchor, cu_rad_gdn_recurrent_update),
    ROW_DEV_NOTUNE("cu_gdn_conv_recurrent_update", "gdn_conv_recurrent_update", "gdn",
                   "CUDA GDN fused conv+recurrence (per_candidate, race-free scratch pipeline)",
                   "head_k=128, head_v=128, conv_width=4, q_len=1..8, per_candidate",
                   "bf16 x/conv_state -> bf16 o",
                   CU_PRIO, cGdnConvRec, cu_rad_gdn_conv_recurrent_update,
                   cu_rad_gdn_conv_recurrent_scratch),
    ROW_DEV_NOTUNE("cu_gdn_conv_recurrent_update_anchor", "gdn_conv_recurrent_update", "gdn",
                   "CUDA GDN fused conv+recurrence (anchor state form)",
                   "head_k=128, head_v=128, conv_width=4, q_len=1..8, anchor",
                   "bf16 x/conv_state -> bf16 o",
                   CU_PRIO, cGdnConvRecAnchor, cu_rad_gdn_conv_recurrent_update,
                   cu_rad_gdn_conv_recurrent_scratch),
    ROW_DEV_NOTUNE("cu_gdn_conv_recurrent_update_had_g256", "gdn_conv_recurrent_update_had", "gdn",
                   "CUDA GDN conv+recurrence + FWHT128 int8 quant epilogue (group 256, per_candidate)",
                   "head_k=128, head_v=128, conv_width=4, q_len=1..8, group=256, per_candidate",
                   "bf16 x -> bf16 o, i8 o_q, f32 o_scale",
                   CU_PRIO + 10, cGdnConvRecWide, cu_rad_gdn_conv_recurrent_update_had,
                   cu_rad_gdn_conv_recurrent_scratch, nullptr, nullptr,
                   cu_shape_gdn_conv_recurrent_had, nullptr, cu_fuse_gdn_conv_recurrent_had),
    ROW_DEV_NOTUNE("cu_gdn_conv_recurrent_update_had_g256_anchor", "gdn_conv_recurrent_update_had",
                   "gdn",
                   "CUDA GDN conv+recurrence + FWHT128 int8 quant epilogue (group 256, anchor)",
                   "head_k=128, head_v=128, conv_width=4, q_len=1..8, group=256, anchor",
                   "bf16 x -> bf16 o, i8 o_q, f32 o_scale",
                   CU_PRIO + 10, cGdnConvRecWideAnchor, cu_rad_gdn_conv_recurrent_update_had,
                   cu_rad_gdn_conv_recurrent_scratch, nullptr, nullptr,
                   cu_shape_gdn_conv_recurrent_had, nullptr, cu_fuse_gdn_conv_recurrent_had),
    ROW_DEV_NOTUNE("cu_gdn_conv_recurrent_update_had_g128", "gdn_conv_recurrent_update_had", "gdn",
                   "CUDA GDN conv+recurrence + FWHT128 int8 quant epilogue (group 128, per_candidate)",
                   "head_k=128, head_v=128, conv_width=4, q_len=1..8, group=128",
                   "bf16 x -> bf16 o, i8 o_q, f32 o_scale",
                   CU_PRIO, cGdnConvRec, cu_rad_gdn_conv_recurrent_update_had,
                   cu_rad_gdn_conv_recurrent_scratch, nullptr, nullptr,
                   cu_shape_gdn_conv_recurrent_had, nullptr, cu_fuse_gdn_conv_recurrent_had),
    ROW_DEV_NOTUNE("cu_gdn_conv_recurrent_update_had_g128_anchor", "gdn_conv_recurrent_update_had",
                   "gdn",
                   "CUDA GDN conv+recurrence + FWHT128 int8 quant epilogue (group 128, anchor)",
                   "head_k=128, head_v=128, conv_width=4, q_len=1..8, group=128, anchor",
                   "bf16 x -> bf16 o, i8 o_q, f32 o_scale",
                   CU_PRIO, cGdnConvRecAnchor, cu_rad_gdn_conv_recurrent_update_had,
                   cu_rad_gdn_conv_recurrent_scratch, nullptr, nullptr,
                   cu_shape_gdn_conv_recurrent_had, nullptr, cu_fuse_gdn_conv_recurrent_had),

    /* Hadamard, i8g & FP8 Quantizers */
    ROW_DEV_NOTUNE("cu_quant_act_i8g_128", "quant_act_i8g", "quant",
                   "CUDA warp-32 group-128 unrotated int8 activation quantizer",
                   "group=128, n%128==0, dtype=bf16", "bf16 x -> i8 q, f32 scale",
                   CU_PRIO, cHadQuantI8g128, cu_rad_quant_act_i8g, nullptr, nullptr, nullptr,
                   cu_shape_had_quant_act_i8g),
    ROW_DEV_NOTUNE("cu_had_quant_act_i8g_256", "had_quant_act_i8g", "quant",
                   "CUDA warp-32 unnormalized FWHT128 + group-256 int8 quantizer",
                   "group=256, n%256==0, dtype=bf16", "bf16 x -> i8 q, f32 scale",
                   CU_PRIO, cHadQuantI8g256, cu_rad_had_quant_act_i8g, nullptr, nullptr, nullptr,
                   cu_shape_had_quant_act_i8g),
    ROW_DEV_NOTUNE("cu_had_quant_act_i8g_128", "had_quant_act_i8g", "quant",
                   "CUDA warp-32 unnormalized FWHT128 + group-128 int8 quantizer",
                   "group=128, n%128==0, dtype=bf16", "bf16 x -> i8 q, f32 scale",
                   CU_PRIO, cHadQuantI8g128, cu_rad_had_quant_act_i8g, nullptr, nullptr, nullptr,
                   cu_shape_had_quant_act_i8g),
    ROW_DEV_NOTUNE("cu_rmsnorm_had_quant_i8g_256", "rmsnorm_had_quant_i8g", "quant",
                   "CUDA fused residual+GemmaRMSNorm+FWHT128+int8 quantizer (group 256)",
                   "group=256, n%256==0, dtype=bf16", "bf16 x, w -> i8 q, f32 scale",
                   CU_PRIO, cHadQuantI8g256, cu_rad_rmsnorm_had_quant_i8g, nullptr, nullptr,
                   nullptr, cu_shape_rmsnorm_had_quant_i8g),
    ROW_DEV_NOTUNE("cu_rmsnorm_had_quant_i8g_128", "rmsnorm_had_quant_i8g", "quant",
                   "CUDA fused residual+GemmaRMSNorm+FWHT128+int8 quantizer (group 128)",
                   "group=128, n%128==0, dtype=bf16", "bf16 x, w -> i8 q, f32 scale",
                   CU_PRIO, cHadQuantI8g128, cu_rad_rmsnorm_had_quant_i8g, nullptr, nullptr,
                   nullptr, cu_shape_rmsnorm_had_quant_i8g),
    ROW_DEV_NOTUNE("cu_gated_had_quant_i8g_256", "gated_had_quant_i8g", "quant",
                   "CUDA fused silu/sigmoid*up + FWHT128 + int8 quantizer (group 256)",
                   "group=256, n%256==0, dtype=bf16, act silu/sigmoid",
                   "bf16 gate_up -> i8 q, f32 scale",
                   CU_PRIO, cGatedHadI8g256, cu_rad_gated_had_quant_i8g, nullptr, nullptr, nullptr,
                   cu_shape_gated_had_quant_i8g),
    ROW_DEV_NOTUNE("cu_gated_had_quant_i8g_128", "gated_had_quant_i8g", "quant",
                   "CUDA fused silu/sigmoid*up + FWHT128 + int8 quantizer (group 128)",
                   "group=128, n%128==0, dtype=bf16, act silu/sigmoid",
                   "bf16 gate_up -> i8 q, f32 scale",
                   CU_PRIO, cGatedHadI8g128, cu_rad_gated_had_quant_i8g, nullptr, nullptr, nullptr,
                   cu_shape_gated_had_quant_i8g),
    ROW_DEV_NOTUNE("cu_gate_had_quant_i8g_256", "gate_had_quant_i8g", "quant",
                   "CUDA fused sigmoid/silu(gate)*x + FWHT128 + int8 quantizer (group 256)",
                   "group=256, n%256==0, dtype=bf16, act silu/sigmoid",
                   "bf16 gate, x -> i8 q, f32 scale",
                   CU_PRIO, cGatedHadI8g256, cu_rad_gate_had_quant_i8g, nullptr, nullptr, nullptr,
                   cu_shape_gate_had_quant_i8g),
    ROW_DEV_NOTUNE("cu_gate_had_quant_i8g_128", "gate_had_quant_i8g", "quant",
                   "CUDA fused sigmoid/silu(gate)*x + FWHT128 + int8 quantizer (group 128)",
                   "group=128, n%128==0, dtype=bf16, act silu/sigmoid",
                   "bf16 gate, x -> i8 q, f32 scale",
                   CU_PRIO, cGatedHadI8g128, cu_rad_gate_had_quant_i8g, nullptr, nullptr, nullptr,
                   cu_shape_gate_had_quant_i8g),
    ROW_DEV_NOTUNE("cu_quant_act_fp8", "quant_act_fp8", "quant",
                   "CUDA E4M3 group-128 activation quantizer",
                   "group=128, n%128==0, dtype=bf16", "bf16 x -> fp8 q, f32 scale",
                   CU_PRIO, cQuantFp8, cu_rad_quant_act_fp8),
    ROW_DEV_NOTUNE("cu_rmsnorm_quant_fp8", "rmsnorm_quant_fp8", "quant",
                   "CUDA fused GemmaRMSNorm + E4M3 group-128 activation quantizer",
                   "group=128, n%128==0, dtype=bf16", "bf16 x, w -> fp8 q, f32 scale",
                   CU_PRIO, cQuantFp8, cu_rad_rmsnorm_quant_fp8),
    ROW_DEV_NOTUNE("cu_gated_quant_fp8", "gated_quant_fp8", "quant",
                   "CUDA fused silu/sigmoid/gelu_tanh*up + E4M3 group-128 activation quantizer",
                   "group=128, n%128==0, dtype=bf16, act silu/sigmoid/gelu_tanh",
                   "bf16 gate_up -> fp8 q, f32 scale, optional bf16 out",
                   CU_PRIO, cGatedQuantFp8, cu_rad_gated_quant_fp8),
    ROW_DEV_NOTUNE("cu_gelu_mul_quant_i8g", "gelu_mul_quant_i8g", "quant",
                   "CUDA PDL fused tanh-GELU(gate)*up + group-128 int8 quantizer",
                   "n%128==0, dtype=bf16", "bf16 gate_up -> i8 q, f32 scale, optional bf16 out",
                   CU_PRIO + 10, cCuQuantI8gNoGrp, cu_rad_gelu_mul_quant_i8g),
    ROW_DEV_NOTUNE("cu_rmsnorm_quant_i8g", "rmsnorm_quant_i8g", "quant",
                   "CUDA PDL fused [post-norm + residual + scalar] + RMSNorm + group-128 int8 quantizer",
                   "n%128==0, dtype=bf16", "bf16 x, optional res/w_post/scalar, w -> i8 q, f32 scale",
                   CU_PRIO + 10, cCuQuantI8gNoGrp, cu_rad_rmsnorm_quant_i8g),

    /* MoE */
    ROW_DEV_NOTUNE("cu_moe_gemm_bf16", "moe_gemm", "moe",
                   "CUDA grouped bf16 MoE GEMM (a_order token or sorted)",
                   "dtype=bf16, n_expert<=65536", "bf16 a, w, i32 sorted/off -> bf16 y",
                   CU_PRIO, cMoeGemmBf16, cu_rad_moe_gemm_bf16),
    ROW_DEV_NOTUNE("cu_moe_gemm_i8a8h", "moe_gemm_q", "moe",
                   "CUDA grouped __dp4a i8a8h MoE GEMM (2-class parity split)",
                   "dtype=i8a8h, group 128/256", "i8 a, w0/w1, scales -> bf16 y",
                   CU_PRIO, cMoeGemmI8a8h, cu_rad_moe_gemm_i8a8h),
    ROW_DEV_NOTUNE("cu_moe_gemm_fp8a8", "moe_gemm_q", "moe",
                   "CUDA grouped E4M3 fp8a8 MoE GEMM (2-class parity split)",
                   "dtype=fp8a8, group=128", "fp8 a, w0/w1, scales -> bf16 y",
                   CU_PRIO, cMoeGemmFp8a8, cu_rad_moe_gemm_fp8a8),
    ROW_DEV_NOTUNE("cu_moe_gemm_mxfp8a8", "moe_gemm_q", "moe",
                   "CUDA grouped OCP MXFP8 E4M3 + UE8M0 MoE GEMM (group 32)",
                   "dtype=mxfp8a8, group=32", "fp8 a, w0/w1, e8m0 scales -> bf16 y",
                   CU_PRIO, cMoeGemmMxfp8a8, cu_rad_moe_gemm_fp8a8),
    ROW_DEV_NOTUNE("cu_moe_gemm_mxfp4a8", "moe_gemm_q", "moe",
                   "CUDA grouped OCP MXFP4 MoE GEMM (2-class parity split)",
                   "dtype=mxfp4a8, group=32", "fp8/bf16 a, fp4 w0/w1, u8 scales -> bf16 y",
                   CU_PRIO, cMoeGemmMxfp4a8, cu_rad_moe_gemm_mxfp4a8),
    ROW_DEV_NOTUNE("cu_moe_gemm_nvfp4a8", "moe_gemm_q", "moe",
                   "CUDA grouped NVFP4 E2M1 block-16 MoE GEMM (Blackwell TC + decode)",
                   "dtype=nvfp4a8, group 16/128, K%16==0", "fp8/bf16 a, fp4 w0/w1, f32/e4m3 scales -> bf16 y",
                   CU_PRIO, cMoeGemmNvfp4a8, cu_rad_moe_gemm_nvfp4a8),
    ROW_DEV_NOTUNE("cu_router_gemm_topk_scatter", "router_gemm_topk_scatter", "moe",
                   "CUDA fused router bf16 GEMM + optional shared gate + softmax top-k + stable sort",
                   "dtype=bf16, M<=64, n_expert<=512, top_k<=32",
                   "bf16 a, b, [gate_b] -> logits, ids, w, sorted, off, cnt, [gate]",
                   CU_PRIO, cRouterGemmTopkScatter, cu_rad_router_gemm_topk_scatter, nullptr,
                   nullptr, nullptr, cu_shape_router_gemm_topk_scatter),
    ROW_DEV_NOTUNE("cu_router_topk_scatter", "router_topk_scatter", "moe",
                   "CUDA PDL fused router softmax top-k + stable counting sort",
                   "dtype=bf16, M<=64, n_expert<=512, top_k<=32",
                   "bf16 logits -> i32 ids, bf16 w, i32 sorted/off/cnt",
                   CU_PRIO + 10, cCuRouterTopkScatter, cu_rad_router_topk_scatter),
    ROW_DEV_NOTUNE("cu_moe_scatter", "moe_scatter", "moe",
                   "CUDA PDL single-launch stable counting sort for MoE routing slots",
                   "M<=64, n_expert<=512, top_k<=32", "i32 expert_ids -> i32 sorted/off/cnt",
                   CU_PRIO + 10, cCuMoeScatter, cu_rad_moe_scatter),
    ROW_DEV_NOTUNE("cu_moe_gather_bf16", "moe_gather", "moe",
                   "CUDA PDL weighted MoE gather with optional sigmoid-gated shared expert",
                   "dtype=bf16, top_k<=64, any M, n", "bf16 y_expert, bf16/f32 w, i32 sorted -> bf16 y",
                   CU_PRIO + 10, cCuMoeGather, cu_rad_moe_gather),

    /* Native multi-GPU collectives (P2P VRAM; _host pinned-mailbox twins derived below). */
    { "cu_all_reduce_exact", "all_reduce", "ar",
      "CUDA exact ascending-rank FP32 all-reduce over P2P (one-shot decode + two-shot 1-hop direct-gather prefill)",
      "world_size 2..8, dtype bf16/f16/f32, exact=1, peer-accessible, CUDA-graph safe",
      "exact ascending-rank FP32 sum, bit-identical across ranks",
      RAD_DOMAIN_DEVICE, CU_PRIO, ROW(cCuAllReduceExact), NOTUNE,
      cu_ar_init, cu_ar_fini, cu_rad_all_reduce, nullptr, nullptr, nullptr, nullptr },
    { "cu_all_reduce_ti8", "all_reduce", "ar",
      "CUDA tiered-int8 compressed-wire all-reduce over P2P (exact below min_bytes, 1.88x PCIe savings above)",
      "world_size 2..8, dtype bf16/f16/f32, exact=0, peer-accessible, CUDA-graph safe",
      "ascending-rank FP32 accumulate over 32-elem int8+f16 packets, bit-identical across ranks",
      RAD_DOMAIN_DEVICE, CU_PRIO, ROW(cCuAllReduceTi8), NOTUNE,
      cu_ar_init, cu_ar_fini, cu_rad_all_reduce, nullptr, nullptr, nullptr, nullptr },
    { "cu_all_gather", "all_gather", "ar",
      "CUDA one-shot P2P all-gather (flat or row-interleaved, optional dlopen NCCL fast-path)",
      "world_size 2..8, dtype bf16/f16/f32/i32/u32, peer-accessible, CUDA-graph safe",
      "raw byte copy, bit-exact",
      RAD_DOMAIN_DEVICE, CU_PRIO, ROW(cCuAllGather), NOTUNE,
      cu_ar_init, cu_ar_fini, cu_rad_all_gather, nullptr, nullptr, nullptr, nullptr },
    { "cu_ar_rmsnorm", "ar_rmsnorm", "ar",
      "CUDA fused exact P2P all-reduce + optional residual add + RMSNorm -> bf16",
      "world_size 2..8, n%8==0, dtype=bf16, peer-accessible, CUDA-graph safe",
      "bf16 x inout -> bf16 y",
      RAD_DOMAIN_DEVICE, CU_PRIO, ROW(cCuArRmsNorm), NOTUNE,
      cu_ar_ln_init, cu_ar_fini, cu_rad_ar_rmsnorm, nullptr, nullptr, nullptr, nullptr },
    { "cu_ar_sandwich_rmsnorm", "ar_sandwich_rmsnorm", "ar",
      "CUDA fused exact P2P all-reduce + optional post-norm/residual/scalar + RMSNorm -> bf16",
      "world_size 2..8, n%8==0, dtype=bf16, peer-accessible, CUDA-graph safe",
      "bf16 x inout -> bf16 y",
      RAD_DOMAIN_DEVICE, CU_PRIO, ROW(cCuArRmsNorm), NOTUNE,
      cu_ar_ln_init, cu_ar_fini, cu_rad_ar_sandwich_rmsnorm, nullptr, nullptr, nullptr, nullptr },
    { "cu_ar_rmsnorm_quant_fp8", "ar_rmsnorm_quant_fp8", "ar",
      "CUDA fused exact P2P all-reduce + optional residual + RMSNorm + OCP E4M3 g128 quant",
      "world_size 2..8, group=128, n%128==0, dtype=bf16, peer-accessible, CUDA-graph safe",
      "bf16 x inout -> fp8 q + f32 scale (+ optional bf16 out)",
      RAD_DOMAIN_DEVICE, CU_PRIO, ROW(cCuArRmsNormQuantFp8), NOTUNE,
      cu_ar_ln_init, cu_ar_fini, cu_rad_ar_rmsnorm_quant_fp8, nullptr, nullptr, nullptr, nullptr },
    { "cu_ar_rmsnorm_post_quant_fp8", "ar_rmsnorm_post_quant_fp8", "ar",
      "CUDA fused exact P2P all-reduce + post-norm + residual + RMSNorm + OCP E4M3 g128 quant",
      "world_size 2..8, group=128, n%128==0, dtype=bf16, peer-accessible, CUDA-graph safe",
      "bf16 x inout -> fp8 q + f32 scale (+ optional bf16 out)",
      RAD_DOMAIN_DEVICE, CU_PRIO, ROW(cCuArRmsNormQuantFp8), NOTUNE,
      cu_ar_ln_init, cu_ar_fini, cu_rad_ar_rmsnorm_post_quant_fp8, nullptr, nullptr, nullptr, nullptr },
    { "cu_ar_rmsnorm_had_quant_i8g_128", "ar_rmsnorm_had_quant_i8g", "ar",
      "CUDA fused exact P2P all-reduce + optional residual + RMSNorm + FWHT128 + i8 g128 quant",
      "world_size 2..8, group=128, n%128==0, dtype=bf16, peer-accessible, CUDA-graph safe",
      "bf16 x inout -> i8 q + f32 scale (+ optional bf16 out)",
      RAD_DOMAIN_DEVICE, CU_PRIO, ROW(cCuArRmsNormHadQuant128), NOTUNE,
      cu_ar_ln_init, cu_ar_fini, cu_rad_ar_rmsnorm_had_quant_i8g, nullptr, nullptr, nullptr, nullptr },
    { "cu_ar_rmsnorm_had_quant_i8g_256", "ar_rmsnorm_had_quant_i8g", "ar",
      "CUDA fused exact P2P all-reduce + optional residual + RMSNorm + FWHT128 + i8 g256 quant (IQ8R)",
      "world_size 2..8, group=256, n%256==0, dtype=bf16, peer-accessible, CUDA-graph safe",
      "bf16 x inout -> i8 q + f32 scale (+ optional bf16 out)",
      RAD_DOMAIN_DEVICE, CU_PRIO, ROW(cCuArRmsNormHadQuant256), NOTUNE,
      cu_ar_ln_init, cu_ar_fini, cu_rad_ar_rmsnorm_had_quant_i8g, nullptr, nullptr, nullptr, nullptr },
    { "cu_ar_rmsnorm_quant_i8g", "ar_rmsnorm_quant_i8g", "ar",
      "CUDA fused exact P2P all-reduce + optional post-norm/residual/scalar + RMSNorm + i8 g128 quant",
      "world_size 2..8, n%128==0, dtype=bf16, peer-accessible, CUDA-graph safe",
      "bf16 x inout -> i8 q + f32 scale (+ optional bf16 out)",
      RAD_DOMAIN_DEVICE, CU_PRIO, ROW(cCuArRmsNormQuantI8g), NOTUNE,
      cu_ar_ln_init, cu_ar_fini, cu_rad_ar_rmsnorm_quant_i8g, nullptr, nullptr, nullptr, nullptr },
    { "cu_ar_rmsnorm_quant_i8", "ar_rmsnorm_quant_i8", "ar",
      "CUDA fused exact/ti8 P2P all-reduce + optional post-norm/residual/scalar + RMSNorm + per-row i8 quant",
      "world_size 2..8, n%16==0, dtype=bf16, peer-accessible, CUDA-graph safe",
      "bf16 x inout -> i8 q (w4a8 fragment order) + f32 per-row scale (+ optional bf16 out)",
      RAD_DOMAIN_DEVICE, CU_PRIO, ROW(cCuArRmsNormQuantI8), NOTUNE,
      cu_ar_ln_init, cu_ar_fini, cu_rad_ar_rmsnorm_quant_i8, nullptr, nullptr, nullptr, nullptr },
    { "cu_ar_hc_write", "ar_hc_write", "ar",
      "CUDA fused exact P2P all-reduce + gated multi-stream residual write h[s] += inj[s] * y",
      "world_size 2..8, n%8==0, hc 2..8, dtype=bf16, peer-accessible, CUDA-graph safe",
      "bf16 y inout, inj, h inout",
      RAD_DOMAIN_DEVICE, CU_PRIO, ROW(cCuArHcWrite), NOTUNE,
      cu_ar_ln_init, cu_ar_fini, cu_rad_ar_hc_write, nullptr, nullptr, nullptr, nullptr },
    { "cu_ar_gather_hc_write", "ar_gather_hc_write", "ar",
      "CUDA fused MoE gather + exact P2P all-reduce + gated multi-stream residual write",
      "world_size 2..8, n%8==0, hc 2..8, top_k 1..64, dtype=bf16, peer-accessible, CUDA-graph safe",
      "bf16 y_expert + routing -> bf16 y inout, h inout",
      RAD_DOMAIN_DEVICE, CU_PRIO, ROW(cCuArGatherHcWrite), NOTUNE,
      cu_ar_ln_init, cu_ar_fini, cu_rad_ar_gather_hc_write, cu_rad_ar_gather_inv_scratch,
      nullptr, nullptr, nullptr },
    { "cu_ar_gather_rmsnorm_had_quant_i8g_128", "ar_gather_rmsnorm_had_quant_i8g", "ar",
      "CUDA fused MoE gather + exact P2P all-reduce + RMSNorm + FWHT128 + i8 g128 quant",
      "world_size 2..8, group=128, n%128==0, top_k 1..64, dtype=bf16, peer-accessible, CUDA-graph safe",
      "bf16 y_expert + routing -> i8 q + f32 scale (+ optional out_bf16, x_out)",
      RAD_DOMAIN_DEVICE, CU_PRIO, ROW(cCuArGatherRmsNormHad128), NOTUNE,
      cu_ar_ln_init, cu_ar_fini, cu_rad_ar_gather_rmsnorm_had_quant_i8g,
      cu_rad_ar_gather_inv_scratch, nullptr, nullptr, nullptr },
    { "cu_ar_gather_rmsnorm_had_quant_i8g_256", "ar_gather_rmsnorm_had_quant_i8g", "ar",
      "CUDA fused MoE gather + exact P2P all-reduce + RMSNorm + FWHT128 + i8 g256 quant (IQ8R)",
      "world_size 2..8, group=256, n%256==0, top_k 1..64, dtype=bf16, peer-accessible, CUDA-graph safe",
      "bf16 y_expert + routing -> i8 q + f32 scale (+ optional out_bf16, x_out)",
      RAD_DOMAIN_DEVICE, CU_PRIO, ROW(cCuArGatherRmsNormHad256), NOTUNE,
      cu_ar_ln_init, cu_ar_fini, cu_rad_ar_gather_rmsnorm_had_quant_i8g,
      cu_rad_ar_gather_inv_scratch, nullptr, nullptr, nullptr },
    { "cu_ar_mhc_post", "ar_mhc_post", "ar",
      "CUDA fused exact P2P all-reduce + mHC post multi-stream residual combine",
      "world_size 2..8, n%8==0, hc 2..8, dtype=bf16, peer-accessible, CUDA-graph safe",
      "bf16 x inout, h, f32 post/comb -> bf16 out",
      RAD_DOMAIN_DEVICE, CU_PRIO, ROW(cCuArMhcPost), NOTUNE,
      cu_ar_ln_init, cu_ar_fini, cu_rad_ar_mhc_post, nullptr, nullptr, nullptr, nullptr },

#ifdef CU_HAVE_GGML
    /* GGML native-block INT8 Tensor Core prefill (sm_75+ mma.sync, Pascal __dp4a fallback) */
    ROW_DEV_NOTUNE("cu_gemm_nt_ggml_qk256_mma", "gemm_nt_ggml", "gemm",
                   "CUDA INT8 Tensor Core (mma.sync) 128x128 prefill GEMM over all 256-value GGUF formats",
                   "M >= 17, any N, K a multiple of 256",
                   "bf16 a and y; all 13 256-value GGUF K-/I-quant block formats (single-pass Q8_1 + mma.sync)",
                   CU_PRIO, cCuGgMma256, cu_rad_gemm_nt_ggml_mma, cu_rad_gemm_nt_ggml_mma_scratch,
                   cu_ggml_layout, cu_ggml_relayout, cu_shape_gemm_nt_ggml, cu_ggml_unrelayout),
    ROW_DEV_NOTUNE("cu_gemm_nt_ggml_qk32_mma", "gemm_nt_ggml", "gemm",
                   "CUDA INT8 Tensor Core (mma.sync) 128x128 prefill GEMM over all 32-value GGUF formats",
                   "M >= 17, any N, K a multiple of 32",
                   "bf16 a and y; q4_0, q4_1, q5_0, q5_1, q8_0, iq4_nl blocks (single-pass Q8_1 + mma.sync)",
                   CU_PRIO, cCuGgMma32, cu_rad_gemm_nt_ggml_mma, cu_rad_gemm_nt_ggml_mma_scratch,
                   cu_ggml_layout, cu_ggml_relayout, cu_shape_gemm_nt_ggml, cu_ggml_unrelayout),
    ROW_DEV_NOTUNE("cu_logits_gemm_ggml_qk256_mma", "logits_gemm_ggml", "vocab",
                   "CUDA INT8 Tensor Core (mma.sync) 128x128 prefill logits GEMM over 256-value GGUF formats",
                   "M >= 17, any n_vocab, n_embd a multiple of 256",
                   "bf16 x, f32 logits; all 13 256-value GGUF K-/I-quant block formats",
                   CU_PRIO, cCuGgLogitsMma256, cu_rad_logits_gemm_ggml_mma,
                   cu_rad_logits_gemm_ggml_mma_scratch,
                   cu_ggml_layout, cu_ggml_relayout, cu_shape_logits_gemm_ggml, cu_ggml_unrelayout),
    ROW_DEV_NOTUNE("cu_logits_gemm_ggml_qk32_mma", "logits_gemm_ggml", "vocab",
                   "CUDA INT8 Tensor Core (mma.sync) 128x128 prefill logits GEMM over 32-value GGUF formats",
                   "M >= 17, any n_vocab, n_embd a multiple of 32",
                   "bf16 x, f32 logits; q4_0, q4_1, q5_0, q5_1, q8_0, iq4_nl blocks",
                   CU_PRIO, cCuGgLogitsMma32, cu_rad_logits_gemm_ggml_mma,
                   cu_rad_logits_gemm_ggml_mma_scratch,
                   cu_ggml_layout, cu_ggml_relayout, cu_shape_logits_gemm_ggml, cu_ggml_unrelayout),
    ROW_DEV_NOTUNE("cu_moe_gemm_ggml_qk256_mma", "moe_gemm_ggml", "moe",
                   "CUDA INT8 Tensor Core (mma.sync) 128x128 prefill MoE GEMM over 256-value GGUF formats",
                   "M >= 17, any N, K a multiple of 256, up to 4096 experts",
                   "bf16 a and y; all 13 256-value GGUF K-/I-quant experts, i32 routing",
                   CU_PRIO, cCuGgMoeMma256, cu_rad_moe_gemm_ggml_mma,
                   cu_rad_moe_gemm_ggml_mma_scratch,
                   cu_ggml_layout, cu_ggml_relayout, cu_shape_moe_gemm_ggml, cu_ggml_unrelayout),
    ROW_DEV_NOTUNE("cu_moe_gemm_ggml_qk32_mma", "moe_gemm_ggml", "moe",
                   "CUDA GGML MoE GEMM (coalesced decode GEMV + INT8 mma.sync prefill) over 32-value GGUF formats",
                   "M >= 1, any N, K a multiple of 32, up to 4096 experts",
                   "bf16 a and y; q4_0, q4_1, q5_0, q5_1, q8_0, iq4_nl experts, i32 routing",
                   CU_PRIO, cCuGgMoeMma32, cu_rad_moe_gemm_ggml_mma,
                   cu_rad_moe_gemm_ggml_mma_scratch,
                   cu_ggml_layout, cu_ggml_relayout, cu_shape_moe_gemm_ggml, cu_ggml_unrelayout),
    ROW_DEV_NOTUNE("cu_embed_lookup_ggml_qk256", "embed_lookup_ggml", "embed",
                   "CUDA coalesced 128-bit shared-memory staged embedding lookup over 256-value GGUF formats",
                   "M >= 1, any n_vocab, n_embd a multiple of 256",
                   "i32 tok_ids, 256-value GGUF table -> bf16 x",
                   CU_PRIO, cCuGgEmbed256, cu_rad_embed_lookup_ggml, nullptr,
                   cu_ggml_layout, cu_ggml_relayout, cu_shape_embed_lookup_ggml, cu_ggml_unrelayout),
    ROW_DEV_NOTUNE("cu_embed_lookup_ggml_qk32", "embed_lookup_ggml", "embed",
                   "CUDA coalesced 128-bit shared-memory staged embedding lookup over 32-value GGUF formats",
                   "M >= 1, any n_vocab, n_embd a multiple of 32",
                   "i32 tok_ids, 32-value GGUF table -> bf16 x",
                   CU_PRIO, cCuGgEmbed32, cu_rad_embed_lookup_ggml, nullptr,
                   cu_ggml_layout, cu_ggml_relayout, cu_shape_embed_lookup_ggml, cu_ggml_unrelayout),
#endif
};

/* ================================================================== host-mailbox twins */

namespace {

struct CuHostTwin {
    RadKernelInfo              info;
    std::string                name, computes, shape;
    std::vector<RadConstraint> c;
};

RadInitFn cu_host_init_for(RadInitFn f) {
    if (f == cu_ar_init)    return cu_ar_host_init;
    if (f == cu_ar_ln_init) return cu_ar_ln_host_init;
    return nullptr;
}

std::string cu_replaced(std::string s, const char* from, const char* to) {
    const size_t at = s.find(from);
    if (at != std::string::npos) s.replace(at, std::strlen(from), to);
    return s;
}

const std::vector<CuHostTwin>& cu_host_twins() {
    static const std::vector<CuHostTwin> v = [] {
        std::vector<CuHostTwin> t;
        for (const RadKernelInfo& k : kKernels) {
            const RadInitFn init = cu_host_init_for(k.init);
            if (!init) continue;
            CuHostTwin h;
            h.c.assign(k.constraints, k.constraints + k.n_constraints);
            int p2p = 0;
            for (RadConstraint& c : h.c) {
                if (!std::strcmp(c.key, RAD_FACT_P2P) && c.op == RAD_C_EQ && c.ival == 1) {
                    c.ival = 0;
                    ++p2p;
                }
            }
            if (p2p != 1) continue;
            h.info = k;
            h.info.init = init;
            h.info.priority = k.priority - 1;
            h.name = std::string(k.name) + "_host";
            h.computes = cu_replaced(k.computes, "P2P", "pinned host-memory mailbox");
            h.shape = cu_replaced(k.shape, "peer-accessible", "no peer access needed");
            t.push_back(std::move(h));
        }
        for (CuHostTwin& h : t) {
            h.info.name          = h.name.c_str();
            h.info.computes      = h.computes.c_str();
            h.info.shape         = h.shape.c_str();
            h.info.constraints   = h.c.data();
            h.info.n_constraints = (int)h.c.size();
        }
        return t;
    }();
    return v;
}

}  // namespace

/* ================================================================== plugin exports */

static const RadKernelSchemaSubset& cu_schemas() {
    static const RadKernelSchemaSubset s =
        rad_build_kernel_schema_subset(kKernels, NELEM(kKernels));
    return s;
}

static const RadPluginInfo kInfo = {
    RAD_PLUGIN_KERNEL,
    "libcuda",
    "0.1.0",
    "NVIDIA CUDA kernel library (sm_60/61 Pascal through sm_120+ Blackwell, adapted from Basalt)",
    CU_BUILD_TARGETS,
};

extern "C" uint32_t rad_plugin_abi_version(void) { return RAD_ABI_VERSION; }
RAD_PLUGIN_ABI_LAYOUT_EXPORT
extern "C" const RadPluginInfo* rad_plugin_info(void) { return &kInfo; }
extern "C" int rad_plugin_uses_generic(void) { return 1; }

extern "C" int rad_kernel_schema_count(void) { return cu_schemas().count; }
extern "C" const RadOpSchema* rad_kernel_schema_at(int i) {
    const auto& s = cu_schemas();
    return (i >= 0 && i < s.count) ? s.items[i] : nullptr;
}

extern "C" int rad_kernel_count(void) {
    return (int)NELEM(kKernels) + (int)cu_host_twins().size();
}
extern "C" const RadKernelInfo* rad_kernel_at(int i) {
    const int base = (int)NELEM(kKernels);
    if (i < 0 || i >= rad_kernel_count()) return nullptr;
    if (i < base) return &kKernels[i];
    return &cu_host_twins()[(size_t)(i - base)].info;
}

extern "C" int rad_plugin_open(void) {
    int n = 0;
    if (cudaGetDeviceCount(&n) != cudaSuccess || n <= 0) {
        (void)cudaGetLastError();
        return RAD_E_UNSUPPORTED;
    }
    if (!cu_probe_device_image()) return RAD_E_UNSUPPORTED;
    rad_cu_cublas_warm();
    return RAD_OK;
}

extern "C" void rad_plugin_close(void) {
    cu_collectives_close();
    rad_cu_cublas_shutdown();
}

extern "C" int rad_kernel_collective(int i) {
    const RadKernelInfo* k = rad_kernel_at(i);
    if (!k || !k->init) return 0;
    const bool coll = (k->init == cu_ar_init || k->init == cu_ar_host_init ||
                       k->init == cu_ar_ln_init || k->init == cu_ar_ln_host_init);
    if (!coll) return 0;
    /* P2P all_reduce and all_gather kernels early-release the card's link_gate after their final
     * handshake (RAD_LINK_ENDED); _host twins leave early=0 and return RAD_OK cleanly. */
    if (k->launch == cu_rad_all_reduce || k->launch == cu_rad_all_gather) return 2;
    return 1;
}

extern "C" int rad_kernel_concurrent(int i) {
    const RadKernelInfo* k = rad_kernel_at(i);
    if (!k) return 0;
    if ((k->family && std::strcmp(k->family, "ar") == 0) || rad_kernel_collective(i)) return 0;
    return 1;
}
