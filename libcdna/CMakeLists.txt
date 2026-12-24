# libcdna serves AMD CDNA1 (gfx908, Instinct MI100) Wave64 GPUs. Only gfx908: gfx906 (MI50/60)
# lacks the MFMA instructions, and gfx90a (MI200) has a different MFMA set nobody has tested here.
# Hardware-neutral GPU ops are served by libgeneric (rad_plugin_uses_generic() -> 1).
if(NOT COMMAND rad_add_plugin)
  cmake_minimum_required(VERSION 3.21)
  project(libcdna LANGUAGES CXX HIP)
  find_package(radiance REQUIRED)
  rad_plugin_defaults()
endif()

rad_plugin_gpu_targets(CDNA_GPU_TARGETS "^gfx908|^gfx90a|^gfx942")
if(NOT CDNA_GPU_TARGETS)
  message(STATUS
    "libcdna: AMD CDNA (gfx908/gfx90a/gfx942) only, and this build targets ${RAD_GPU_TARGETS} -- not built")
  return()
endif()

set(CDNA_UNITS
  "cdna_model_bf16|"
  "cdna_quant|"
  "cdna_vocab_bf16|"
  "cdna_gemm_bf16|"
  "cdna_gemm_q|"
  "cdna_attn_paged|"
  "cdna_gdn_conv|"
  "cdna_gdn_chunk|"
  "cdna_gdn_recurrent|"
  "cdna_gdn_fused|"
  "cdna_gemm_iqr|"
  "cdna_vae2d|"
  "cdna_attn_cross|"
  "cdna_lora|"
  "cdna_filter_ops|"
  "cdna_dat_ops|"
  "cdna_hc_moe|"
  "cdna_hc_read|"
  "cdna_moe_w4nl|"
  "cdna_moe_q|"
  "cdna_collectives|"
)

set(CDNA_SRC "")
foreach(u ${CDNA_UNITS})
  string(REPLACE "|" ";" parts "${u}")
  list(GET parts 0 unit)
  list(LENGTH parts n)
  set(extra "")
  if(n GREATER 1)
    list(GET parts 1 extra)
  endif()
  set(src "${CMAKE_CURRENT_SOURCE_DIR}/${unit}.hip")
  if(NOT EXISTS "${src}")
    message(FATAL_ERROR "libcdna unit ${unit}.hip is missing from ${CMAKE_CURRENT_SOURCE_DIR}")
  endif()
  if(extra)
    set_source_files_properties("${src}" PROPERTIES COMPILE_OPTIONS "${extra}")
  endif()
  list(APPEND CDNA_SRC "${src}")
endforeach()

set(CDNA_DECLARATION cdna_rows.cpp cdna_shapes.cpp)
set(CDNA_GGML_DIR ${CMAKE_CURRENT_SOURCE_DIR}/../libquant)
if(EXISTS ${CDNA_GGML_DIR}/lq_ggml_planes.cpp)
  list(APPEND CDNA_DECLARATION
    cdna_ggml_layout.cpp
    ${CDNA_GGML_DIR}/lq_ggml_planes.cpp
    ${CDNA_GGML_DIR}/lq_ggml_dequant.cpp
    ${CDNA_GGML_DIR}/lq_ggml_tables.cpp
  )
  list(APPEND CDNA_SRC ${CMAKE_CURRENT_SOURCE_DIR}/cdna_ggml_mfma.hip)
  set(CDNA_HAVE_GGML_DEF CDNA_HAVE_GGML=1)
endif()

rad_add_plugin(libcdna kernels
  SOURCES     ${CDNA_DECLARATION}
  HIP_SOURCES ${CDNA_SRC}
  GPU_TARGETS ${CDNA_GPU_TARGETS}
  INCLUDES    ${CMAKE_CURRENT_SOURCE_DIR})
target_include_directories(libcdna PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/../kernelcommon)
if(CDNA_HAVE_GGML_DEF)
  target_include_directories(libcdna PRIVATE ${CDNA_GGML_DIR})
  target_compile_definitions(libcdna PRIVATE ${CDNA_HAVE_GGML_DEF})
endif()

string(REPLACE ";" " " CDNA_BUILD_TARGET "${CDNA_GPU_TARGETS}")
target_compile_definitions(libcdna PRIVATE CDNA_BUILD_TARGET="${CDNA_BUILD_TARGET}")

add_executable(cdna_selftest ${CMAKE_CURRENT_SOURCE_DIR}/cdna_selftest.cpp)
target_link_libraries(cdna_selftest PRIVATE radiance::abi ${CMAKE_DL_LIBS} ${RAD_HIP_RUNTIME})
target_include_directories(cdna_selftest PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
set_target_properties(cdna_selftest PROPERTIES RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)
install(TARGETS cdna_selftest RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR})

set_target_properties(libcdna PROPERTIES HIP_STANDARD 17 HIP_STANDARD_REQUIRED ON)
