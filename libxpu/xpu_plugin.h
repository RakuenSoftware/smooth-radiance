// SPDX-License-Identifier: Apache-2.0
/* libxpu/xpu_plugin.h -- C entry-point declarations for Intel XPU SYCL/oneMKL plugin rows. */
#pragma once

#include "rad_abi.h"

#ifdef __cplusplus
extern "C" {
#endif

/* --- Dense & Biased GEMM + Logits GEMM (xpu_gemm.cpp) --- */
int xpu_rad_gemm_nt(const RadArgs*, RadStream);
int xpu_rad_gemm_nt_bias(const RadArgs*, RadStream);
int xpu_rad_logits_gemm(const RadArgs*, RadStream);
int xpu_rad_gemm_nt_f32(const RadArgs*, RadStream);
int xpu_rad_lora_shrink(const RadArgs*, RadStream);
int xpu_rad_lora_expand(const RadArgs*, RadStream);
int xpu_rad_lora_expand_mm(const RadArgs*, RadStream);
int xpu_rad_gemm_nt_q_i8(const RadArgs*, RadStream);
int xpu_rad_gemm_nt_q_fp8(const RadArgs*, RadStream);
int xpu_rad_gemm_nt_q_mxfp4(const RadArgs*, RadStream);
int xpu_rad_gemm_nt_q_w4a16(const RadArgs*, RadStream);
int xpu_rad_gemm_nt_q_w4a8i8(const RadArgs*, RadStream);
int xpu_layout_w4_asym(const RadParam*, int, int, const RadEncoding*, const int*,
                       const RadTensor*, int, RadLayout*);
int xpu_relayout_w4_asym(const RadParam*, int, int, const RadEncoding*, const int*,
                         const RadTensor*, int, void*, int64_t);
int xpu_unrelayout_w4_asym(const RadParam*, int, int, const RadEncoding*, const int*, const void*,
                           int64_t, const RadTensor*, int);

/* --- Attention (xpu_attn.cpp) --- */
int xpu_rad_attn_paged_bf16(const RadArgs*, RadStream);
int xpu_rad_attn_paged_i8(const RadArgs*, RadStream);
int xpu_rad_attn_paged_fp8(const RadArgs*, RadStream);
int xpu_rad_attn_paged_sink_bf16(const RadArgs*, RadStream);
int xpu_rad_attn_paged_sink_i8(const RadArgs*, RadStream);
int xpu_rad_attn_paged_sink_fp8(const RadArgs*, RadStream);
int xpu_rad_attn_dense_bf16(const RadArgs*, RadStream);

/* --- Elementwise, Norms, RoPE, KV Store, Embed, Cast (xpu_elem.cpp) --- */
int xpu_rad_rmsnorm(const RadArgs*, RadStream);
int xpu_rad_add_rmsnorm(const RadArgs*, RadStream);
int xpu_rad_norm_add_norm(const RadArgs*, RadStream);
int xpu_rad_layernorm(const RadArgs*, RadStream);
int xpu_rad_add(const RadArgs*, RadStream);
int xpu_rad_mul(const RadArgs*, RadStream);
int xpu_rad_mul_weight(const RadArgs*, RadStream);
int xpu_rad_scale(const RadArgs*, RadStream);
int xpu_rad_silu_mul(const RadArgs*, RadStream);
int xpu_rad_gelu_mul(const RadArgs*, RadStream);
int xpu_rad_act_mul(const RadArgs*, RadStream);
int xpu_rad_silu(const RadArgs*, RadStream);
int xpu_rad_gelu(const RadArgs*, RadStream);
int xpu_rad_gelu_tanh(const RadArgs*, RadStream);
int xpu_rad_sigmoid(const RadArgs*, RadStream);
int xpu_rad_softmax(const RadArgs*, RadStream);
int xpu_rad_cast(const RadArgs*, RadStream);
int xpu_rad_embed_lookup(const RadArgs*, RadStream);
int xpu_rad_gather_rows(const RadArgs*, RadStream);
int xpu_rad_scatter_rows(const RadArgs*, RadStream);
int xpu_rad_rope(const RadArgs*, RadStream);
int xpu_rad_rope_table(const RadArgs*, RadStream);
int xpu_rad_qk_norm_rope(const RadArgs*, RadStream);
int xpu_rad_qkv_norm_rope(const RadArgs*, RadStream);
int xpu_rad_qkv_norm_rope_kv_store(const RadArgs*, RadStream);
int xpu_rad_kv_store_bf16(const RadArgs*, RadStream);
int xpu_rad_kv_store_i8(const RadArgs*, RadStream);
int xpu_rad_kv_store_fp8(const RadArgs*, RadStream);
int xpu_rad_logit_softcap(const RadArgs*, RadStream);
int xpu_rad_rmsnorm_p(const RadArgs*, RadStream);
int xpu_rad_fill(const RadArgs*, RadStream);
int xpu_rad_clamp(const RadArgs*, RadStream);
int xpu_rad_pool_rows(const RadArgs*, RadStream);
int xpu_rad_ple_gate(const RadArgs*, RadStream);
int xpu_rad_kv_len_trim(const RadArgs*, RadStream);
int xpu_rad_expert_scale(const RadArgs*, RadStream);
int xpu_rad_join_add_scale(const RadArgs*, RadStream);
int xpu_rad_table_add(const RadArgs*, RadStream);
int xpu_rad_swiglu_oss(const RadArgs*, RadStream);
int xpu_rad_swiglu_clamped(const RadArgs*, RadStream);
int xpu_rad_relu2_clamped(const RadArgs*, RadStream);

/* --- Quantizers, MoE & GDN (xpu_quant_moe_gdn.cpp) --- */
int xpu_rad_quant_act_fp8(const RadArgs*, RadStream);
int xpu_rad_rmsnorm_quant_fp8(const RadArgs*, RadStream);
int xpu_rad_gated_quant_fp8(const RadArgs*, RadStream);
int xpu_rad_quant_act_i8(const RadArgs*, RadStream);
int xpu_rad_quant_act_i8g(const RadArgs*, RadStream);
int xpu_rad_had_quant_act_i8g(const RadArgs*, RadStream);
int xpu_rad_rmsnorm_had_quant_i8g(const RadArgs*, RadStream);
int xpu_rad_gated_had_quant_i8g(const RadArgs*, RadStream);
int xpu_rad_moe_gemm_bf16(const RadArgs*, RadStream);
int xpu_rad_moe_gemm_q_i8(const RadArgs*, RadStream);
int xpu_rad_moe_gemm_q_fp8(const RadArgs*, RadStream);
int xpu_rad_moe_gemm_q_mxfp4(const RadArgs*, RadStream);
int xpu_rad_moe_scatter(const RadArgs*, RadStream);
int xpu_rad_moe_gather(const RadArgs*, RadStream);
int xpu_rad_router_topk(const RadArgs*, RadStream);
int xpu_rad_router_topk_scatter(const RadArgs*, RadStream);
int xpu_rad_router_gemm_topk_scatter(const RadArgs*, RadStream);
int xpu_rad_router_sigmoid_topk(const RadArgs*, RadStream);
int xpu_rad_router_sigmoid_group_topk(const RadArgs*, RadStream);
int xpu_rad_moe_bias_add(const RadArgs*, RadStream);
int xpu_rad_row_topk(const RadArgs*, RadStream);
int xpu_rad_gdn_conv_prep(const RadArgs*, RadStream);
int xpu_rad_gdn_conv_update(const RadArgs*, RadStream);
int xpu_rad_gdn_gated_rmsnorm(const RadArgs*, RadStream);
int xpu_rad_gdn_kkt_solve(const RadArgs*, RadStream);
int xpu_rad_gdn_chunk_scan(const RadArgs*, RadStream);
int xpu_rad_gdn_recurrent_update(const RadArgs*, RadStream);
int xpu_rad_gdn_conv_recurrent_update(const RadArgs*, RadStream);

/* --- GGML Native-Block Kernels (xpu_ggml.cpp, xpu_ggml_layout.cpp) --- */
int xpu_rad_gemm_nt_ggml(const RadArgs*, RadStream);
int xpu_rad_logits_gemm_ggml(const RadArgs*, RadStream);
int xpu_rad_moe_gemm_ggml(const RadArgs*, RadStream);
int xpu_rad_embed_lookup_ggml(const RadArgs*, RadStream);
int xpu_ggml_layout(const RadParam*, int, int, const RadEncoding*, const int*,
                    const RadTensor*, int, RadLayout*);
int xpu_ggml_relayout(const RadParam*, int, int, const RadEncoding*, const int*,
                      const RadTensor*, int, void*, int64_t);
int xpu_ggml_unrelayout(const RadParam*, int, int, const RadEncoding*, const int*, const void*,
                        int64_t, const RadTensor*, int);

/* --- Sampling (xpu_sample.cpp) --- */
int xpu_rad_sample_argmax(const RadArgs*, RadStream);
int xpu_rad_sample_temp(const RadArgs*, RadStream);
int xpu_rad_sample_topk(const RadArgs*, RadStream);
int xpu_rad_sample_topp(const RadArgs*, RadStream);
int xpu_rad_sample_minp(const RadArgs*, RadStream);
int xpu_rad_sample_typical(const RadArgs*, RadStream);
int xpu_rad_sample_xtc(const RadArgs*, RadStream);
int xpu_rad_sample_mask(const RadArgs*, RadStream);
int xpu_rad_sample_penalties(const RadArgs*, RadStream);
int xpu_rad_sample_dry(const RadArgs*, RadStream);
int xpu_rad_sample_ngram_ban(const RadArgs*, RadStream);
int xpu_rad_sample_logprobs(const RadArgs*, RadStream);
int xpu_rad_sample_logit_bias(const RadArgs*, RadStream);
int xpu_rad_sample_pick(const RadArgs*, RadStream);

/* --- Multi-GPU Collectives (xpu_collectives.cpp) --- */
int xpu_rad_all_reduce(const RadArgs*, RadStream);
int xpu_rad_all_gather(const RadArgs*, RadStream);
int xpu_rad_ar_rmsnorm(const RadArgs*, RadStream);
int xpu_rad_ar_rmsnorm_quant_fp8(const RadArgs*, RadStream);
int xpu_rad_ar_rmsnorm_had_quant_i8g(const RadArgs*, RadStream);

/* --- Device probe for rad_plugin_open --- */
int xpu_has_gpu_device(void);

#ifdef __cplusplus
}
#endif
