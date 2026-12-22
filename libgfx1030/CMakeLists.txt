# libr2d serves the gfx103x family (RDNA2: Navi 21/22/23/24, Radeon Pro V620 / RX 6000),
# declared here and nowhere else. Its kernels rely on wave32, replicated-half 16x16x16 matrix
# fragments emulated via DPP16 (`v_dot4c_i32_i8_dpp`, `v_dot2c_f32_f16_dpp`, `v_fmac_f32_dpp`),
# software E4M3 conversions, `s_waitcnt_vscnt` store waits, and `hipDeviceMallocUncached` P2P
# scratch/flags. RAD_GPU_TARGETS must name a gfx103x part (or gfx10-3-generic).
#
# Built in radiance's tree, or standalone against an installed radiance
# (`cmake -S libr2d -B build -DCMAKE_PREFIX_PATH=<radiance prefix>`, naming the HIP compiler as for
# the tree); see cmake/RadAddPlugin.cmake.
if(NOT COMMAND rad_add_plugin)
  cmake_minimum_required(VERSION 3.21)
  project(libgfx1030 LANGUAGES CXX HIP)
  find_package(radiance REQUIRED)
  rad_plugin_defaults()
endif()

rad_plugin_gpu_targets(R2D_GPU_TARGETS "^gfx103" "^gfx10-3-generic")
if(NOT R2D_GPU_TARGETS)
  message(STATUS
    "libr2d: gfx103x (RDNA2) only, and this build targets ${RAD_GPU_TARGETS} -- not built")
  return()
endif()

# R2D_UNITS is generated: libr2d/gen_stubs.py writes the list below from the r2d_*.hip files
# present (each "unit|extra flags", mirroring libr4d's R4D_UNITS), so add a unit by adding its
# .hip, not by editing the list. Every unit compiles -ffp-contract=off (rad_hipify): the
# quantised all-reduce requires it, for the reason libr4d/CMakeLists.txt gives.
set(R2D_UNITS
  "r2d_ar_entry|"
  "r2d_ar_gather_2rank|"
  "r2d_ar_gather_Nrank|"
  "r2d_ar_ln_had_quant_i8|"
  "r2d_ar_oneshot_2rank_exact|"
  "r2d_ar_oneshot_2rank_wht6|"
  "r2d_ar_oneshot_Nrank_exact|"
  "r2d_ar_twoshot_Nrank_exact|"
  "r2d_ar_twoshot_Nrank_ti8|"
  "r2d_attn_dense_bf16|"
  "r2d_attn_dense_f32|"
  "r2d_attn_gen|"
  "r2d_attn_paged_gqa8|"
  "r2d_attn_paged_h128_gqa1|"
  "r2d_attn_paged_h128_gqa16|"
  "r2d_attn_paged_h128_gqa2|"
  "r2d_attn_paged_h128_gqa2w|"
  "r2d_attn_paged_h128_gqa4|"
  "r2d_attn_paged_h128_gqa7|"
  "r2d_attn_paged_h128_gqa8w|"
  "r2d_attn_paged_h256_gqa12|"
  "r2d_attn_paged_h256_gqa2|"
  "r2d_attn_paged_h256_gqa2_bs4|"
  "r2d_attn_paged_h256_gqa4|"
  "r2d_attn_paged_h256_gqa4_bs4|"
  "r2d_attn_paged_h256_gqa6|"
  "r2d_attn_paged_h256_gqa6_bs4|"
  "r2d_attn_paged_h256_gqa8_bs4|"
  "r2d_attn_paged_window|"
  "r2d_attn_rel|"
  "r2d_attn_res|"
  "r2d_attn_vit_h72_bf16|"
  "r2d_audio|"
  "r2d_conv2d_nhwc|"
  "r2d_conv_t1d|"
  "r2d_dequant_w4_bf16|"
  "r2d_dflash_conv_fused|"
  "r2d_dflash_conv_t2_g16_bf16|"
  "r2d_dflash_markov_bf16|"
  "r2d_dflash_select_bf16|"
  "r2d_dflash_tree_bf16|"
  "r2d_dsa|"
  "r2d_encoder_bf16|"
  "r2d_expert_scale_bf16|"
  "r2d_fused_quant_fp8|"
  "r2d_gated_had_quant_i8|"
  "r2d_gdn_chunk_scan|"
  "r2d_gdn_conv_w4_h128_bf16|"
  "r2d_gdn_gated_norm_had_quant_i8|"
  "r2d_gdn_gated_rmsnorm_h128_bf16|"
  "r2d_gdn_kkt_solve|"
  "r2d_gdn_recurrent_update_k128_v128_bf16_fp32state|"
  "r2d_gelu_mul_quant_i8|"
  "r2d_gemm_bf16_nt_m16|"
  "r2d_gemm_bf16_nt_m64|"
  "r2d_gemm_bf16_nt_tiled|"
  "r2d_gemm_f32_nt_bias|"
  "r2d_gemm_fp8_f32scale|"
  "r2d_gemm_fp8a16_m1|"
  "r2d_gemm_fp8a8|"
  "r2d_gemm_iqr|"
  "r2d_gemm_mxfp4a8_decode|"
  "r2d_gemm_mxfp4a8_gated|"
  "r2d_gemm_mxfp4a8_gemv|"
  "r2d_gemm_mxfp4a8_nt_m64|"
  "r2d_gemm_mxfp4a8_tiled|"
  "r2d_gemm_nt_bias|"
  "r2d_gemm_nt_f32|"
  "r2d_gemm_w2a8_nt|"
  "r2d_gemm_w4a16_nt_m64|"
  "r2d_gemm_w4a8_nt_m64|"
  "r2d_gemm_w4a8_tiled|"
  "r2d_gemm_w5a16_nt_m64|"
  "r2d_gemm_w8a16_nt_m64|"
  "r2d_gemm_w8a8_nt_m64|"
  "r2d_gemm_w8a8_tiled|"
  "r2d_gemm_wpa8i8_tiled|"
  "r2d_gen|"
  "r2d_givens_dense|"
  "r2d_givens_rotate|"
  "r2d_glm|"
  "r2d_gram_accum_fp8|"
  "r2d_had_quant_act_i8|"
  "r2d_hc_bf16|"
  "r2d_hc_read|"
  "r2d_iqr_embed|"
  "r2d_kda|"
  "r2d_kv_len_trim|"
  "r2d_kv_resolve|"
  "r2d_l2_clip_bf16|"
  "r2d_lili|"
  "r2d_logits_gemm|"
  "r2d_logits_vocab|"
  "r2d_lora_bf16|"
  "r2d_ltx|"
  "r2d_mhc|"
  "r2d_mla|"
  "r2d_model_bf16|"
  "r2d_moe|"
  "r2d_moe_gemm_bf16|"
  "r2d_moe_gemm_q|"
  "r2d_moe_gemv|"
  "r2d_moe_iqr|"
  "r2d_moe_mxfp4|"
  "r2d_mtp_enter|"
  "r2d_nemotron_bf16|"
  "r2d_ngram_ids|"
  "r2d_norm_join_bf16|"
  "r2d_p2p_copy2d|"
  "r2d_pair_argmax_f32|"
  "r2d_ple_conv_bf16|"
  "r2d_ple_gate_bf16|"
  "r2d_prefetch|"
  "r2d_qk_norm_rope_gate|"
  "r2d_qkv_norm_rope|"
  "r2d_qsa_block_key_bf16|"
  "r2d_qsa_score_bf16|"
  "r2d_qsa_select_bf16|"
  "r2d_qsa_tail_store_bf16|"
  "r2d_qsa_work_bf16|"
  "r2d_qsa_work_bkey_tail_bf16|"
  "r2d_quant_act_fp8|"
  "r2d_quant_act_i8|"
  "r2d_rmsnorm_had_quant_i8|"
  "r2d_rmsnorm_quant_i8|"
  "r2d_router_gemm_scatter|"
  "r2d_router_scatter|"
  "r2d_router_sigmoid_topk_f32|"
  "r2d_router_topk_bf16|"
  "r2d_rowtopk_bf16|"
  "r2d_sam_attn_bf16|"
  "r2d_sample_chain_f32|"
  "r2d_sample_ngram_f32|"
  "r2d_sample_stages_f32|"
  "r2d_scale_rows_bf16|"
  "r2d_situ|"
  "r2d_ssd|"
  "r2d_upscaler|"
  "r2d_video|"
  "r2d_vit_muse|"
  "r2d_vit_norm_embed|"
  "r2d_vsa|"
)

set(R2D_SRC "")
foreach(u ${R2D_UNITS})
  string(REPLACE "|" ";" parts "${u}")
  list(GET parts 0 unit)
  list(LENGTH parts n)
  set(extra "")
  if(n GREATER 1)
    list(GET parts 1 extra)
  endif()
  set(src "${CMAKE_CURRENT_SOURCE_DIR}/${unit}.hip")
  if(NOT EXISTS "${src}")
    message(FATAL_ERROR "libr2d unit ${unit}.hip is missing from ${CMAKE_CURRENT_SOURCE_DIR}")
  endif()
  if(extra)
    set_source_files_properties("${src}" PROPERTIES COMPILE_OPTIONS "${extra}")
  endif()
  list(APPEND R2D_SRC "${src}")
endforeach()

# The host sources are declaration only: the row table, weight layouts and relayouts, operand
# descriptions and fusion claims, plus the weak stub file (0 stubs when complete). They are pure
# host C++ that includes neither r2d.h nor hip_runtime.h, so these tables compile and can be
# inspected without ROCm.
set(R2D_DECLARATION r2d_rows.cpp r2d_layout.cpp r2d_fp8_layout.cpp r2d_iqr_layout.cpp
                    r2d_shapes.cpp r2d_fuse.cpp r2d_stubs.cpp r2d_hsimd.cpp)
include(${CMAKE_CURRENT_LIST_DIR}/../cmake/RadSimdLevels.cmake)
rad_simd_level_objects(r2d_hsimd ${CMAKE_CURRENT_SOURCE_DIR}/r2d_hsimd_kernels.cpp R2D_HSIMD_OBJS
                       DEFINE R2D_HSIMD_LEVEL INCLUDES ${CMAKE_CURRENT_SOURCE_DIR})
list(APPEND R2D_DECLARATION ${R2D_HSIMD_OBJS})

rad_add_plugin(libgfx1030 kernels
  SOURCES     ${R2D_DECLARATION}
  HIP_SOURCES ${R2D_SRC}
  GPU_TARGETS ${R2D_GPU_TARGETS}
  INCLUDES    ${CMAKE_CURRENT_SOURCE_DIR})

target_include_directories(libgfx1030 PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/../kernelcommon)

# rad_plugin_info's build_target is this build's own target list, spelled as the device reports its
# arch, because the loader warns when a plugin claims a card the running device is not
# (core/plugin/loader.cpp, target_covers).
string(REPLACE ";" " " R2D_BUILD_TARGET "${R2D_GPU_TARGETS}")
target_compile_definitions(libgfx1030 PRIVATE R2D_BUILD_TARGET="${R2D_BUILD_TARGET}")

# Catalogue & fusion dump: prints every row and, on a card, calls each launch with a minimal valid
# input and checks declared fusion chains against their component ops.
add_executable(r2d_selftest ${CMAKE_CURRENT_SOURCE_DIR}/r2d_selftest.cpp)
target_link_libraries(r2d_selftest PRIVATE radiance::abi ${CMAKE_DL_LIBS} ${RAD_HIP_RUNTIME})
target_include_directories(r2d_selftest PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
set_target_properties(r2d_selftest PROPERTIES RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)
install(TARGETS r2d_selftest RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR})

# Interface parity with libr4d (r2d_parity.cpp): schemas, rows, constraints, tunables and the
# concurrency/collective promises, compared table against table. Built when both targets exist.
if(TARGET libr4d)
  add_executable(r2d_parity ${CMAKE_CURRENT_SOURCE_DIR}/r2d_parity.cpp)
  target_link_libraries(r2d_parity PRIVATE radiance::abi ${CMAKE_DL_LIBS})
  set_target_properties(r2d_parity PROPERTIES RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)
endif()

# C++17 matches libr4d/libhalo across all ported device translation units.
set_target_properties(libgfx1030 PROPERTIES HIP_STANDARD 17 HIP_STANDARD_REQUIRED ON)
