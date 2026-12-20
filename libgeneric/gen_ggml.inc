// SPDX-License-Identifier: Apache-2.0
/* gen_ggml.inc -- constraint specs and kRows entries for libgeneric's hardware-neutral GGML
 * kernels (all 19 llama.cpp GGUF block formats). Included twice in gen_rows.cpp:
 *   GEN_GGML_SPECS (file scope constraints)
 *   GEN_GGML_ROWS  (kRows entries)
 */
#if defined(GEN_HAVE_GGML)

#if defined(GEN_GGML_SPECS)

#define GEN_GG_T256 "q2_K q3_K q4_K q5_K q6_K iq4_xs iq2_xxs iq2_xs iq2_s iq3_xxs iq3_s iq1_s iq1_m"
#define GEN_GG_T32  "q4_0 q4_1 q5_0 q5_1 q8_0 iq4_nl"

static const RadConstraint cGenGgGemv256[] = {
    C_GE("M", 1), C_LE("M", 48), C_GE("N", 1), C_GE("K", 256), C_DIV("K", 256),
    C_IN("type", GEN_GG_T256), C_IN("dtype", "bf16"),
};
static const RadConstraint cGenGgGemv32[] = {
    C_GE("M", 1), C_LE("M", 48), C_GE("N", 1), C_GE("K", 32), C_DIV("K", 32),
    C_IN("type", GEN_GG_T32), C_IN("dtype", "bf16"),
};
static const RadConstraint cGenGgTiled256[] = {
    C_GE("M", 1), C_GE("N", 1), C_GE("K", 256), C_DIV("K", 256),
    C_IN("type", GEN_GG_T256), C_IN("dtype", "bf16"),
};
static const RadConstraint cGenGgTiled32[] = {
    C_GE("M", 1), C_GE("N", 1), C_GE("K", 32), C_DIV("K", 32),
    C_IN("type", GEN_GG_T32), C_IN("dtype", "bf16"),
};
static const RadConstraint cGenGgMoeGemv256[] = {
    C_GE("M", 1), C_LE("M", 48), C_GE("N", 1), C_GE("K", 256), C_DIV("K", 256),
    C_GE("n_expert", 1), C_LE("n_expert", 4096), C_GE("top_k", 1), C_IN("a_order", "token sorted"),
    C_IN("type", GEN_GG_T256), C_IN("dtype", "bf16"),
};
static const RadConstraint cGenGgMoeGemv32[] = {
    C_GE("M", 1), C_LE("M", 48), C_GE("N", 1), C_GE("K", 32), C_DIV("K", 32),
    C_GE("n_expert", 1), C_LE("n_expert", 4096), C_GE("top_k", 1), C_IN("a_order", "token sorted"),
    C_IN("type", GEN_GG_T32), C_IN("dtype", "bf16"),
};
static const RadConstraint cGenGgMoeTiled256[] = {
    C_GE("M", 1), C_GE("N", 1), C_GE("K", 256), C_DIV("K", 256),
    C_GE("n_expert", 1), C_LE("n_expert", 4096), C_GE("top_k", 1), C_IN("a_order", "token sorted"),
    C_IN("type", GEN_GG_T256), C_IN("dtype", "bf16"),
};
static const RadConstraint cGenGgMoeTiled32[] = {
    C_GE("M", 1), C_GE("N", 1), C_GE("K", 32), C_DIV("K", 32),
    C_GE("n_expert", 1), C_LE("n_expert", 4096), C_GE("top_k", 1), C_IN("a_order", "token sorted"),
    C_IN("type", GEN_GG_T32), C_IN("dtype", "bf16"),
};
static const RadConstraint cGenGgLogitsGemv256[] = {
    C_GE("M", 1), C_LE("M", 48), C_GE("n_vocab", 1), C_GE("n_embd", 256), C_DIV("n_embd", 256),
    C_IN("type", GEN_GG_T256), C_IN("dtype", "bf16"),
};
static const RadConstraint cGenGgLogitsGemv32[] = {
    C_GE("M", 1), C_LE("M", 48), C_GE("n_vocab", 1), C_GE("n_embd", 32), C_DIV("n_embd", 32),
    C_IN("type", GEN_GG_T32), C_IN("dtype", "bf16"),
};
static const RadConstraint cGenGgLogitsTiled256[] = {
    C_GE("M", 1), C_GE("n_vocab", 1), C_GE("n_embd", 256), C_DIV("n_embd", 256),
    C_IN("type", GEN_GG_T256), C_IN("dtype", "bf16"),
};
static const RadConstraint cGenGgLogitsTiled32[] = {
    C_GE("M", 1), C_GE("n_vocab", 1), C_GE("n_embd", 32), C_DIV("n_embd", 32),
    C_IN("type", GEN_GG_T32), C_IN("dtype", "bf16"),
};
static const RadConstraint cGenGgEmbed256[] = {
    C_GE("M", 1), C_GE("n_vocab", 1), C_GE("n_embd", 256), C_DIV("n_embd", 256),
    C_IN("type", GEN_GG_T256), C_IN("dtype", "bf16"),
};
static const RadConstraint cGenGgEmbed32[] = {
    C_GE("M", 1), C_GE("n_vocab", 1), C_GE("n_embd", 32), C_DIV("n_embd", 32),
    C_IN("type", GEN_GG_T32), C_IN("dtype", "bf16"),
};

#undef GEN_GG_T256
#undef GEN_GG_T32

#elif defined(GEN_GGML_ROWS)

ROW_DEV_NOTUNE("gen_gemm_nt_ggml_qk256_gemv", "gemm_nt_ggml", "gemm",
    "portable Q8_1 sdot4/dp4a + f32 weight-streaming decode GEMV over all 256-value GGUF block formats",
    "M 1..48, any N, K a multiple of 256",
    "bf16 a and y; all 13 256-value GGUF K-/I-quant block formats (or f32 logical form)",
    56, cGenGgGemv256, gen_rad_gemm_nt_ggml_gemv, nullptr,
    gen_ggml_layout, gen_ggml_relayout, gen_shape_gemm_nt_ggml, gen_ggml_unrelayout),

ROW_DEV_NOTUNE("gen_gemm_nt_ggml_qk32_gemv", "gemm_nt_ggml", "gemm",
    "portable Q8_1 sdot4/dp4a weight-streaming decode GEMV over all 32-value GGUF block formats",
    "M 1..48, any N, K a multiple of 32",
    "bf16 a and y; q4_0, q4_1, q5_0, q5_1, q8_0, iq4_nl blocks (or f32 logical form)",
    56, cGenGgGemv32, gen_rad_gemm_nt_ggml_gemv, nullptr,
    gen_ggml_layout, gen_ggml_relayout, gen_shape_gemm_nt_ggml, gen_ggml_unrelayout),

ROW_DEV_NOTUNE("gen_gemm_nt_ggml_qk256_tiled", "gemm_nt_ggml", "gemm",
    "portable 64x64 LDS-tiled prefill GEMM over all 256-value GGUF block formats",
    "any M, any N, K a multiple of 256",
    "bf16 a and y; all 13 256-value GGUF K-/I-quant block formats (or f32 logical form)",
    28, cGenGgTiled256, gen_rad_gemm_nt_ggml_tiled, nullptr,
    gen_ggml_layout, gen_ggml_relayout, gen_shape_gemm_nt_ggml, gen_ggml_unrelayout),

ROW_DEV_NOTUNE("gen_gemm_nt_ggml_qk32_tiled", "gemm_nt_ggml", "gemm",
    "portable 64x64 LDS-tiled prefill GEMM over all 32-value GGUF block formats",
    "any M, any N, K a multiple of 32",
    "bf16 a and y; q4_0, q4_1, q5_0, q5_1, q8_0, iq4_nl blocks (or f32 logical form)",
    28, cGenGgTiled32, gen_rad_gemm_nt_ggml_tiled, nullptr,
    gen_ggml_layout, gen_ggml_relayout, gen_shape_gemm_nt_ggml, gen_ggml_unrelayout),

ROW_DEV_NOTUNE("gen_moe_gemm_ggml_qk256_gemv", "moe_gemm_ggml", "moe",
    "portable grouped MoE decode GEMV over all 256-value GGUF block formats (stacked or wtab)",
    "M 1..48, any N, K a multiple of 256, up to 4096 experts",
    "bf16 a and y; all 13 256-value GGUF K-/I-quant block formats, i32 routing",
    56, cGenGgMoeGemv256, gen_rad_moe_gemm_ggml_gemv, nullptr,
    gen_ggml_layout, gen_ggml_relayout, gen_shape_moe_gemm_ggml, gen_ggml_unrelayout),

ROW_DEV_NOTUNE("gen_moe_gemm_ggml_qk32_gemv", "moe_gemm_ggml", "moe",
    "portable grouped MoE decode GEMV over all 32-value GGUF block formats (stacked or wtab)",
    "M 1..48, any N, K a multiple of 32, up to 4096 experts",
    "bf16 a and y; q4_0, q4_1, q5_0, q5_1, q8_0, iq4_nl blocks, i32 routing",
    56, cGenGgMoeGemv32, gen_rad_moe_gemm_ggml_gemv, nullptr,
    gen_ggml_layout, gen_ggml_relayout, gen_shape_moe_gemm_ggml, gen_ggml_unrelayout),

ROW_DEV_NOTUNE("gen_moe_gemm_ggml_qk256_tiled", "moe_gemm_ggml", "moe",
    "portable grouped MoE tiled prefill GEMM over all 256-value GGUF block formats",
    "any M, any N, K a multiple of 256, up to 4096 experts",
    "bf16 a and y; all 13 256-value GGUF K-/I-quant block formats, i32 routing",
    28, cGenGgMoeTiled256, gen_rad_moe_gemm_ggml_tiled, nullptr,
    gen_ggml_layout, gen_ggml_relayout, gen_shape_moe_gemm_ggml, gen_ggml_unrelayout),

ROW_DEV_NOTUNE("gen_moe_gemm_ggml_qk32_tiled", "moe_gemm_ggml", "moe",
    "portable grouped MoE tiled prefill GEMM over all 32-value GGUF block formats",
    "any M, any N, K a multiple of 32, up to 4096 experts",
    "bf16 a and y; q4_0, q4_1, q5_0, q5_1, q8_0, iq4_nl blocks, i32 routing",
    28, cGenGgMoeTiled32, gen_rad_moe_gemm_ggml_tiled, nullptr,
    gen_ggml_layout, gen_ggml_relayout, gen_shape_moe_gemm_ggml, gen_ggml_unrelayout),

ROW_DEV_NOTUNE("gen_logits_gemm_ggml_qk256_gemv", "logits_gemm_ggml", "vocab",
    "portable Q8_1 sdot4/dp4a decode logits GEMV over all 256-value GGUF block formats",
    "M 1..48, any n_vocab, n_embd a multiple of 256",
    "bf16 x, f32 logits; all 13 256-value GGUF K-/I-quant block formats",
    56, cGenGgLogitsGemv256, gen_rad_logits_gemm_ggml_gemv, nullptr,
    gen_ggml_layout, gen_ggml_relayout, gen_shape_logits_gemm_ggml, gen_ggml_unrelayout),

ROW_DEV_NOTUNE("gen_logits_gemm_ggml_qk32_gemv", "logits_gemm_ggml", "vocab",
    "portable Q8_1 sdot4/dp4a decode logits GEMV over all 32-value GGUF block formats",
    "M 1..48, any n_vocab, n_embd a multiple of 32",
    "bf16 x, f32 logits; q4_0, q4_1, q5_0, q5_1, q8_0, iq4_nl blocks",
    56, cGenGgLogitsGemv32, gen_rad_logits_gemm_ggml_gemv, nullptr,
    gen_ggml_layout, gen_ggml_relayout, gen_shape_logits_gemm_ggml, gen_ggml_unrelayout),

ROW_DEV_NOTUNE("gen_logits_gemm_ggml_qk256_tiled", "logits_gemm_ggml", "vocab",
    "portable 64x64 LDS-tiled prefill logits GEMM over all 256-value GGUF block formats",
    "any M, any n_vocab, n_embd a multiple of 256",
    "bf16 x, f32 logits; all 13 256-value GGUF K-/I-quant block formats",
    28, cGenGgLogitsTiled256, gen_rad_logits_gemm_ggml_tiled, nullptr,
    gen_ggml_layout, gen_ggml_relayout, gen_shape_logits_gemm_ggml, gen_ggml_unrelayout),

ROW_DEV_NOTUNE("gen_logits_gemm_ggml_qk32_tiled", "logits_gemm_ggml", "vocab",
    "portable 64x64 LDS-tiled prefill logits GEMM over all 32-value GGUF block formats",
    "any M, any n_vocab, n_embd a multiple of 32",
    "bf16 x, f32 logits; q4_0, q4_1, q5_0, q5_1, q8_0, iq4_nl blocks",
    28, cGenGgLogitsTiled32, gen_rad_logits_gemm_ggml_tiled, nullptr,
    gen_ggml_layout, gen_ggml_relayout, gen_shape_logits_gemm_ggml, gen_ggml_unrelayout),

ROW_DEV_NOTUNE("gen_embed_lookup_ggml_qk256", "embed_lookup_ggml", "vocab",
    "portable embedding gather from all 256-value GGUF block formats",
    "any M and n_vocab, n_embd a multiple of 256; negative or out-of-range id writes zero row",
    "i32 tokens, bf16 x; all 13 256-value GGUF K-/I-quant block formats",
    GEN_PRIO_ONLY, cGenGgEmbed256, gen_rad_embed_lookup_ggml, nullptr,
    gen_ggml_layout, gen_ggml_relayout, gen_shape_embed_lookup_ggml, gen_ggml_unrelayout),

ROW_DEV_NOTUNE("gen_embed_lookup_ggml_qk32", "embed_lookup_ggml", "vocab",
    "portable embedding gather from all 32-value GGUF block formats",
    "any M and n_vocab, n_embd a multiple of 32; negative or out-of-range id writes zero row",
    "i32 tokens, bf16 x; q4_0, q4_1, q5_0, q5_1, q8_0, iq4_nl blocks",
    GEN_PRIO_ONLY, cGenGgEmbed32, gen_rad_embed_lookup_ggml, nullptr,
    gen_ggml_layout, gen_ggml_relayout, gen_shape_embed_lookup_ggml, gen_ggml_unrelayout),

#endif  /* GEN_GGML_SPECS / GEN_GGML_ROWS */
#endif  /* GEN_HAVE_GGML */
