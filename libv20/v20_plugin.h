/* v20_plugin.h -- C entry-point declarations shared by libv20's row table and HIP units. */
#ifndef V20_PLUGIN_H
#define V20_PLUGIN_H

#include "rad_abi.h"

#ifdef __cplusplus
extern "C" {
#endif

/* --- Paged attention (v20_attn_paged.hip) --- */
int v20_rad_attn_paged(const RadArgs*, RadStream);
int v20_attn_paged_tree(const RadArgs*, RadStream);
int v20_attn_paged_gate_had_quant(const RadArgs*, RadStream);
int v20_attn_paged_quant_i8(const RadArgs*, RadStream);
int64_t v20_attn_scratch(const RadArgs*);

/* --- Dense varlen attention (v20_attn_dense.hip) --- */
int v20_rad_attn_dense(const RadArgs*, RadStream);

/* --- Gemma 4 Q-only norm+RoPE fusion (v20_gemma4_fused.hip) --- */
int v20_rad_q_norm_rope(const RadArgs*, RadStream);

/* --- FWHT-128 & rotated i8g quant/fusions (v20_had_quant_i8g.hip) --- */
int v20_rad_had_quant_act_i8g(const RadArgs*, RadStream);
int v20_rad_rmsnorm_had_quant_i8g(const RadArgs*, RadStream);
int v20_rad_gated_had_quant_i8g(const RadArgs*, RadStream);
int v20_rad_gate_had_quant_i8g(const RadArgs*, RadStream);

/* --- FP8 (E4M3) activation quantisers & GEMM (v20_quant_fp8.hip, v20_gemm_fp8.hip) --- */
int v20_rad_quant_act_fp8(const RadArgs*, RadStream);
int v20_rad_rmsnorm_quant_fp8(const RadArgs*, RadStream);
int v20_rad_gated_quant_fp8(const RadArgs*, RadStream);
int v20_rad_gate_quant_fp8(const RadArgs*, RadStream);
int v20_rad_gemm_fp8(const RadArgs*, RadStream);

/* --- IQR-V4 GEMM, vocab-weighted head, MTP U2 --- */
int v20_rad_gemm_iqr(const RadArgs*, RadStream);
int64_t v20_rad_gemm_iqr_gated_scratch(const RadArgs*);
int v20_rad_gemm_iqr_gated(const RadArgs*, RadStream);
int v20_rad_gemm_i8a8(const RadArgs*, RadStream);
int64_t v20_rad_logits_gemm_vocab_scratch(const RadArgs*);
int v20_rad_logits_gemm_vocab_iqr(const RadArgs*, RadStream);
int v20_rad_gemm_w2a8(const RadArgs*, RadStream);

int v20_rad_layout_iqr(const RadParam*, int, int, const RadEncoding*, const int*, const RadTensor*, int, RadLayout*);
int v20_rad_relayout_iqr(const RadParam*, int, int, const RadEncoding*, const int*, const RadTensor*, int, void*, int64_t);
int v20_rad_unrelayout_iqr(const RadParam*, int, int, const RadEncoding*, const int*, const void*, int64_t, const RadTensor*, int);
int v20_rad_layout_iqr_vocab(const RadParam*, int, int, const RadEncoding*, const int*, const RadTensor*, int, RadLayout*);
int v20_rad_relayout_iqr_vocab(const RadParam*, int, int, const RadEncoding*, const int*, const RadTensor*, int, void*, int64_t);
int v20_rad_unrelayout_iqr_vocab(const RadParam*, int, int, const RadEncoding*, const int*, const void*, int64_t, const RadTensor*, int);
int v20_rad_layout_i8_rowmajor(const RadParam*, int, int, const RadEncoding*, const int*, const RadTensor*, int, RadLayout*);
int v20_rad_relayout_i8_rowmajor(const RadParam*, int, int, const RadEncoding*, const int*, const RadTensor*, int, void*, int64_t);
int v20_rad_unrelayout_i8_rowmajor(const RadParam*, int, int, const RadEncoding*, const int*, const void*, int64_t, const RadTensor*, int);
int v20_rad_layout_w8a8_rowmajor(const RadParam*, int, int, const RadEncoding*, const int*, const RadTensor*, int, RadLayout*);
int v20_rad_layout_logits_i8(const RadParam*, int, int, const RadEncoding*, const int*, const RadTensor*, int, RadLayout*);
int v20_rad_relayout_logits_i8(const RadParam*, int, int, const RadEncoding*, const int*, const RadTensor*, int, void*, int64_t);
int v20_rad_unrelayout_logits_i8(const RadParam*, int, int, const RadEncoding*, const int*, const void*, int64_t, const RadTensor*, int);
int v20_rad_layout_w2a8(const RadParam*, int, int, const RadEncoding*, const int*, const RadTensor*, int, RadLayout*);
int v20_rad_relayout_w2a8(const RadParam*, int, int, const RadEncoding*, const int*, const RadTensor*, int, void*, int64_t);
int v20_rad_unrelayout_w2a8(const RadParam*, int, int, const RadEncoding*, const int*, const void*, int64_t, const RadTensor*, int);

/* --- Gated DeltaNet (v20_gdn_prefill.hip, v20_gdn_decode.hip) --- */
int v20_rad_gdn_kkt_solve(const RadArgs*, RadStream);
int v20_rad_gdn_chunk_scan(const RadArgs*, RadStream);
int v20_rad_gdn_recurrent_update(const RadArgs*, RadStream);
int v20_rad_gdn_conv_recurrent_update(const RadArgs*, RadStream);
int v20_rad_gdn_conv_recurrent_update_had(const RadArgs*, RadStream);
int v20_rad_gdn_conv_recurrent_update_tree(const RadArgs*, RadStream);
int v20_rad_gdn_conv_recurrent_update_had_tree(const RadArgs*, RadStream);

/* --- GEMM / logits (v20_gemm_*.hip, v20_vocab_bf16.hip, v20_logits_i8.hip) --- */
int v20_rad_gemm_w4a8(const RadArgs*, RadStream);
int v20_rad_gemm_w8a8(const RadArgs*, RadStream);
int v20_rad_gemm_mxfp4(const RadArgs*, RadStream);
int v20_rad_gemm_bf16(const RadArgs*, RadStream);
int v20_rad_gemm_bias_bf16(const RadArgs*, RadStream);
int v20_rad_logits_gemm_bf16(const RadArgs*, RadStream);
int v20_rad_logits_gemm_i8(const RadArgs*, RadStream);
int v20_rad_logit_rerank_i8(const RadArgs*, RadStream);

/* --- TP collectives (v20_collectives.hip) --- */
int v20_ar_init(const RadParam*, int, int, int, void**);
int v20_ar_host_init(const RadParam*, int, int, int, void**);
int v20_ar_ln_init(const RadParam*, int, int, int, void**);
int v20_ar_ln_host_init(const RadParam*, int, int, int, void**);
void v20_ar_fini(void*);
int v20_rad_all_reduce_bf16(const RadArgs*, RadStream);
int v20_rad_all_gather_f32(const RadArgs*, RadStream);
int v20_rad_ar_rmsnorm_quant_i8(const RadArgs*, RadStream);
int v20_rad_ar_rmsnorm_had_quant_i8g(const RadArgs*, RadStream);
int v20_rad_ar_rmsnorm(const RadArgs*, RadStream);
int v20_rad_ar_sandwich_rmsnorm(const RadArgs*, RadStream);
void v20_collectives_close(void);
int v20_arn_init(const RadParam*, int, int, int, void**);
int v20_arn_host_init(const RadParam*, int, int, int, void**);
void v20_arn_fini(void*);
int v20_rad_all_reduce_bf16_nrank(const RadArgs*, RadStream);
int v20_rad_all_gather_f32_nrank(const RadArgs*, RadStream);

/* --- MoE routing, gather, and grouped GEMM (v20_moe.hip) --- */
int64_t v20_rad_moe_scatter_scratch(const RadArgs*);
int     v20_rad_moe_scatter(const RadArgs*, RadStream);
int     v20_rad_moe_scatter_inv(const RadArgs*, RadStream);
int     v20_rad_router_gemm_topk_scatter(const RadArgs*, RadStream);
int64_t v20_rad_moe_gather_scratch(const RadArgs*);
int     v20_rad_moe_gather(const RadArgs*, RadStream);
int     v20_rad_moe_gather_inv(const RadArgs*, RadStream);
int64_t v20_rad_moe_gemm_i8a8_scratch(const RadArgs*);
int     v20_rad_moe_gemm_i8a8(const RadArgs*, RadStream);
int     v20_rad_layout_moe_i8(const RadParam*, int, int, const RadEncoding*, const int*,
                              const RadTensor*, int, RadLayout*);
int64_t v20_rad_moe_gemm_bf16_scratch(const RadArgs*);
int     v20_rad_moe_gemm_bf16(const RadArgs*, RadStream);
int64_t v20_rad_moe_gemm_fp8a8_scratch(const RadArgs*);
int     v20_rad_moe_gemm_fp8a8(const RadArgs*, RadStream);
int64_t v20_rad_moe_gemm_w4a8_scratch(const RadArgs*);
int     v20_rad_moe_gemm_w4a8(const RadArgs*, RadStream);
int64_t v20_rad_moe_gemm_mxfp4a8_scratch(const RadArgs*);
int     v20_rad_moe_gemm_mxfp4a8(const RadArgs*, RadStream);

/* --- Shape hooks (v20_shapes.cpp) --- */
int v20_shape_gemm_w4a8(const RadParam*, int, int, RadOpdDesc*);
int v20_shape_gemm_bf16(const RadParam*, int, int, RadOpdDesc*);
int v20_shape_logits_gemm(const RadParam*, int, int, RadOpdDesc*);
int v20_shape_attn_dense(const RadParam*, int, int, RadOpdDesc*);

#ifdef __cplusplus
}
#endif

#endif /* V20_PLUGIN_H */
