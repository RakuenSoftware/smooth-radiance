// SPDX-License-Identifier: Apache-2.0
/* cu_plugin.h -- C entry-point declarations shared by libcuda's row table and CUDA units. */
#ifndef CU_PLUGIN_H
#define CU_PLUGIN_H

#include "rad_abi.h"

#ifdef __cplusplus
extern "C" {
#endif

/* --- Dense BF16/F16 GEMM & Biased GEMM (cu_gemm_bf16.cu) --- */
int cu_rad_gemm_bf16(const RadArgs*, RadStream);
int cu_rad_gemm_f16(const RadArgs*, RadStream);
int cu_rad_gemm_nt_bias(const RadArgs*, RadStream);
int cu_rad_gemm_nt_f32(const RadArgs*, RadStream);

/* --- Runtime LoRA (cu_lora.cu) --- */
int cu_rad_lora_shrink(const RadArgs*, RadStream);
int cu_rad_lora_expand(const RadArgs*, RadStream);
int cu_rad_lora_expand_mm(const RadArgs*, RadStream);

/* --- LM-Head Logits GEMM (cu_logits.cu, cu_layout.cpp) --- */
int cu_rad_logits_gemm_bf16(const RadArgs*, RadStream);
int cu_rad_logits_gemm_i8(const RadArgs*, RadStream);
int cu_layout_i8_head(const RadParam*, int, int, const RadEncoding*, const int*,
                      const RadTensor*, int, RadLayout*);
int cu_relayout_i8_head(const RadParam*, int, int, const RadEncoding*, const int*,
                        const RadTensor*, int, void*, int64_t);
int cu_unrelayout_i8_head(const RadParam*, int, int, const RadEncoding*, const int*, const void*,
                          int64_t, const RadTensor*, int);

/* --- Quantized GEMM: i8a8h (g256/g128), i8a8, fp8a8/fp8a8f32, mxfp4a8, w4a16/w4a8i8 asym --- */
int cu_rad_gemm_i8a8h_g256(const RadArgs*, RadStream);
int cu_rad_gemm_i8a8h_g128(const RadArgs*, RadStream);
int cu_rad_gemm_fp8a8(const RadArgs*, RadStream);
int cu_rad_gemm_mxfp4a8(const RadArgs*, RadStream);
int cu_rad_gemm_nvfp4a8(const RadArgs*, RadStream);
int cu_rad_gemm_w4a16_asym(const RadArgs*, RadStream);
int cu_rad_gemm_w4a8i8_asym(const RadArgs*, RadStream);
int cu_layout_iq8r(const RadParam*, int, int, const RadEncoding*, const int*,
                   const RadTensor*, int, RadLayout*);
int cu_relayout_iq8r(const RadParam*, int, int, const RadEncoding*, const int*,
                     const RadTensor*, int, void*, int64_t);
int cu_layout_w4_asym(const RadParam*, int, int, const RadEncoding*, const int*,
                      const RadTensor*, int, RadLayout*);
int cu_relayout_w4_asym(const RadParam*, int, int, const RadEncoding*, const int*,
                        const RadTensor*, int, void*, int64_t);
int cu_unrelayout_w4_asym(const RadParam*, int, int, const RadEncoding*, const int*, const void*,
                          int64_t, const RadTensor*, int);

/* --- Paged, Dense & SAM Attention (cu_attn_paged.cu) --- */
int64_t cu_rad_attn_paged_scratch(const RadArgs*);
int cu_rad_attn_paged_bf16(const RadArgs*, RadStream);
int cu_rad_attn_paged_i8(const RadArgs*, RadStream);
int cu_rad_attn_paged_fp8(const RadArgs*, RadStream);
int cu_rad_attn_paged_sink_bf16(const RadArgs*, RadStream);
int cu_rad_attn_paged_sink_i8(const RadArgs*, RadStream);
int cu_rad_attn_paged_sink_fp8(const RadArgs*, RadStream);
int cu_rad_attn_paged_tree_bf16(const RadArgs*, RadStream);
int cu_rad_attn_paged_tree_i8(const RadArgs*, RadStream);
int cu_rad_attn_paged_tree_fp8(const RadArgs*, RadStream);
int cu_rad_attn_paged_anchor_window_bf16(const RadArgs*, RadStream);
int cu_rad_attn_paged_anchor_window_i8(const RadArgs*, RadStream);
int cu_rad_attn_paged_anchor_window_fp8(const RadArgs*, RadStream);
int cu_rad_attn_dense_bf16(const RadArgs*, RadStream);
int cu_rad_sam_attn_bf16(const RadArgs*, RadStream);

/* --- Gated DeltaNet (GDN) Recurrence & Chunk Scan (cu_gdn.cu) --- */
int cu_rad_gdn_kkt_solve(const RadArgs*, RadStream);
int cu_rad_gdn_chunk_scan(const RadArgs*, RadStream);
int cu_rad_gdn_recurrent_update(const RadArgs*, RadStream);
int cu_rad_gdn_conv_recurrent_update(const RadArgs*, RadStream);
int cu_rad_gdn_conv_recurrent_update_had(const RadArgs*, RadStream);
int64_t cu_rad_gdn_conv_recurrent_scratch(const RadArgs*);

/* --- Hadamard / i8g / FP8 Activation Quantizers (cu_quant_had.cu) --- */
int cu_rad_quant_act_i8g(const RadArgs*, RadStream);
int cu_rad_had_quant_act_i8g(const RadArgs*, RadStream);
int cu_rad_rmsnorm_had_quant_i8g(const RadArgs*, RadStream);
int cu_rad_gate_had_quant_i8g(const RadArgs*, RadStream);
int cu_rad_gated_had_quant_i8g(const RadArgs*, RadStream);
int cu_rad_quant_act_fp8(const RadArgs*, RadStream);
int cu_rad_rmsnorm_quant_fp8(const RadArgs*, RadStream);
int cu_rad_gated_quant_fp8(const RadArgs*, RadStream);
int cu_rad_gelu_mul_quant_i8g(const RadArgs*, RadStream);
int cu_rad_rmsnorm_quant_i8g(const RadArgs*, RadStream);

/* --- MoE GEMM, Router, Scatter & Gather (cu_moe.cu) --- */
int cu_rad_moe_gemm_bf16(const RadArgs*, RadStream);
int cu_rad_moe_gemm_i8a8h(const RadArgs*, RadStream);
int cu_rad_moe_gemm_fp8a8(const RadArgs*, RadStream);
int cu_rad_moe_gemm_mxfp4a8(const RadArgs*, RadStream);
int cu_rad_moe_gemm_nvfp4a8(const RadArgs*, RadStream);
int cu_rad_router_gemm_topk_scatter(const RadArgs*, RadStream);
int cu_rad_router_topk_scatter(const RadArgs*, RadStream);
int cu_rad_moe_scatter(const RadArgs*, RadStream);
int cu_rad_moe_gather(const RadArgs*, RadStream);

/* --- Native Multi-GPU Collectives (cu_collectives.cu, cu_nccl.cpp) --- */
int  cu_ar_init(const RadParam*, int, int, int, void**);
int  cu_ar_host_init(const RadParam*, int, int, int, void**);
int  cu_ar_ln_init(const RadParam*, int, int, int, void**);
int  cu_ar_ln_host_init(const RadParam*, int, int, int, void**);
void cu_ar_fini(void*);
void cu_collectives_close(void);
int  cu_rad_all_reduce(const RadArgs*, RadStream);
int  cu_rad_all_gather(const RadArgs*, RadStream);
int  cu_rad_ar_rmsnorm(const RadArgs*, RadStream);
int  cu_rad_ar_sandwich_rmsnorm(const RadArgs*, RadStream);
int  cu_rad_ar_rmsnorm_quant_fp8(const RadArgs*, RadStream);
int  cu_rad_ar_rmsnorm_post_quant_fp8(const RadArgs*, RadStream);
int  cu_rad_ar_rmsnorm_had_quant_i8g(const RadArgs*, RadStream);
int  cu_rad_ar_rmsnorm_quant_i8g(const RadArgs*, RadStream);
int  cu_rad_ar_rmsnorm_quant_i8(const RadArgs*, RadStream);
int  cu_rad_ar_hc_write(const RadArgs*, RadStream);
int  cu_rad_ar_gather_hc_write(const RadArgs*, RadStream);
int  cu_rad_ar_gather_rmsnorm_had_quant_i8g(const RadArgs*, RadStream);
int  cu_rad_ar_mhc_post(const RadArgs*, RadStream);
int64_t cu_rad_ar_gather_inv_scratch(const RadArgs*);

/* --- GGML INT8 Tensor Core Prefill (cu_ggml_mma.cu, cu_ggml_layout.cpp) --- */
#ifdef CU_HAVE_GGML
int cu_rad_gemm_nt_ggml_mma(const RadArgs*, RadStream);
int cu_rad_logits_gemm_ggml_mma(const RadArgs*, RadStream);
int cu_rad_moe_gemm_ggml_mma(const RadArgs*, RadStream);
int cu_rad_embed_lookup_ggml(const RadArgs*, RadStream);
int64_t cu_rad_gemm_nt_ggml_mma_scratch(const RadArgs*);
int64_t cu_rad_logits_gemm_ggml_mma_scratch(const RadArgs*);
int64_t cu_rad_moe_gemm_ggml_mma_scratch(const RadArgs*);
int cu_ggml_layout(const RadParam*, int, int, const RadEncoding*, const int*,
                   const RadTensor*, int, RadLayout*);
int cu_ggml_relayout(const RadParam*, int, int, const RadEncoding*, const int*,
                     const RadTensor*, int, void*, int64_t);
int cu_ggml_unrelayout(const RadParam*, int, int, const RadEncoding*, const int*, const void*,
                       int64_t, const RadTensor*, int);
int cu_shape_gemm_nt_ggml(const RadParam*, int, int, RadOpdDesc*);
int cu_shape_logits_gemm_ggml(const RadParam*, int, int, RadOpdDesc*);
int cu_shape_moe_gemm_ggml(const RadParam*, int, int, RadOpdDesc*);
int cu_shape_embed_lookup_ggml(const RadParam*, int, int, RadOpdDesc*);
#endif

/* --- Hot PDL Elementwise, Norm, RoPE & KV Store (cu_elem.cu) --- */
int cu_rad_add_rmsnorm(const RadArgs*, RadStream);
int cu_rad_rmsnorm(const RadArgs*, RadStream);
int cu_rad_silu_mul(const RadArgs*, RadStream);
int cu_rad_rope(const RadArgs*, RadStream);
int cu_rad_kv_store_bf16(const RadArgs*, RadStream);
int cu_rad_kv_store_i8(const RadArgs*, RadStream);
int cu_rad_kv_store_fp8(const RadArgs*, RadStream);
int cu_rad_qk_norm_rope(const RadArgs*, RadStream);
int cu_rad_qkv_norm_rope(const RadArgs*, RadStream);
int cu_rad_qkv_norm_rope_kv_store(const RadArgs*, RadStream);
int cu_rad_norm_add_norm(const RadArgs*, RadStream);
int cu_rad_act_mul(const RadArgs*, RadStream);
int cu_rad_add(const RadArgs*, RadStream);
int cu_rad_mul_weight(const RadArgs*, RadStream);
int cu_rad_embed_lookup_bf16(const RadArgs*, RadStream);
int cu_rad_logit_softcap(const RadArgs*, RadStream);
int cu_rad_swiglu_oss(const RadArgs*, RadStream);
int cu_rad_qk_norm_rope_gate(const RadArgs*, RadStream);
int cu_rad_qk_norm_rope_gate_kv_store(const RadArgs*, RadStream);
int cu_probe_device_image(void);

/* --- Operand shape hooks (cu_shapes.cpp) --- */
int cu_shape_add_rmsnorm(const RadParam*, int, int, RadOpdDesc*);
int cu_shape_rmsnorm(const RadParam*, int, int, RadOpdDesc*);
int cu_shape_silu_mul(const RadParam*, int, int, RadOpdDesc*);
int cu_shape_rope(const RadParam*, int, int, RadOpdDesc*);
int cu_shape_kv_store(const RadParam*, int, int, RadOpdDesc*);
int cu_shape_qkv_norm_rope(const RadParam*, int, int, RadOpdDesc*);
int cu_shape_qkv_norm_rope_kv_store(const RadParam*, int, int, RadOpdDesc*);
int cu_shape_binary(const RadParam*, int, int, RadOpdDesc*);
int cu_shape_mul_weight(const RadParam*, int, int, RadOpdDesc*);
int cu_shape_embed_lookup(const RadParam*, int, int, RadOpdDesc*);
int cu_shape_gemm_bf16(const RadParam*, int, int, RadOpdDesc*);
int cu_shape_gemm_i8a8h(const RadParam*, int, int, RadOpdDesc*);
int cu_shape_gemm_nt_bias(const RadParam*, int, int, RadOpdDesc*);
int cu_shape_attn_paged(const RadParam*, int, int, RadOpdDesc*);
int cu_shape_attn_paged_i8(const RadParam*, int, int, RadOpdDesc*);
int cu_shape_sam_attn(const RadParam*, int, int, RadOpdDesc*);
int cu_shape_logits_gemm(const RadParam*, int, int, RadOpdDesc*);
int cu_shape_router_gemm_topk_scatter(const RadParam*, int, int, RadOpdDesc*);
int cu_shape_rmsnorm_had_quant_i8g(const RadParam*, int, int, RadOpdDesc*);
int cu_shape_had_quant_act_i8g(const RadParam*, int, int, RadOpdDesc*);
int cu_shape_gated_had_quant_i8g(const RadParam*, int, int, RadOpdDesc*);
int cu_shape_gate_had_quant_i8g(const RadParam*, int, int, RadOpdDesc*);
int cu_shape_gdn_conv_recurrent_had(const RadParam*, int, int, RadOpdDesc*);

#ifdef __cplusplus
}
#endif

#endif /* CU_PLUGIN_H */
