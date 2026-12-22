# libcuda -- NVIDIA CUDA kernel library for Radiance (Ampere/Ada sm_80+ and Blackwell sm_120+).
#
# Built when RAD_CUDA_FOUND is ON. Uses dynamic dlopen for cuBLAS (zero link dependency on
# libcublas.so) and static libcudart_static (via rad_cudafy). Every op not claimed here is
# served by the shared libgeneric plugin (rad_plugin_uses_generic() -> 1).

if(NOT RAD_CUDA_FOUND)
  return()
endif()

set(_cu_targets_str "")
foreach(_sm ${RAD_CUDA_ARCHITECTURES})
  if(_cu_targets_str)
    string(APPEND _cu_targets_str " ")
  endif()
  string(APPEND _cu_targets_str "sm_${_sm}")
endforeach()
if(NOT _cu_targets_str)
  set(_cu_targets_str "sm_60 sm_61 sm_75 sm_80 sm_86 sm_89 sm_120")
endif()

set(CU_GGML_DIR ${CMAKE_CURRENT_SOURCE_DIR}/../libquant)
set(CU_HOST_SOURCES
  cu_cublas.cpp
  cu_nccl.cpp
  cu_layout.cpp
  cu_shapes.cpp
  cu_rows.cpp
)
set(CU_DEVICE_SOURCES
  cu_elem.cu
  cu_gemm_bf16.cu
  cu_logits.cu
  cu_gemm_q.cu
  cu_quant_had.cu
  cu_attn_paged.cu
  cu_gdn.cu
  cu_moe.cu
  cu_collectives.cu
)
if(EXISTS ${CU_GGML_DIR}/lq_ggml_planes.cpp)
  list(APPEND CU_HOST_SOURCES
    cu_ggml_layout.cpp
    ${CU_GGML_DIR}/lq_ggml_planes.cpp
    ${CU_GGML_DIR}/lq_ggml_dequant.cpp
    ${CU_GGML_DIR}/lq_ggml_tables.cpp
  )
  list(APPEND CU_DEVICE_SOURCES cu_ggml_mma.cu)
  set(CU_HAVE_GGML_DEF CU_HAVE_GGML=1)
endif()

set(CU_EXTRA_LIBS ${CMAKE_DL_LIBS})
set(CU_HAVE_SM120A_DEF "")
if("120" IN_LIST RAD_CUDA_ARCHITECTURES AND
   CMAKE_CUDA_COMPILER_VERSION VERSION_GREATER_EQUAL 12.8)
  add_library(cu_blackwell_tc OBJECT cu_blackwell_tc.cu)
  set_source_files_properties(cu_blackwell_tc.cu PROPERTIES LANGUAGE CUDA)
  set_target_properties(cu_blackwell_tc PROPERTIES
    CUDA_ARCHITECTURES OFF
    CUDA_RUNTIME_LIBRARY Static
    CUDA_SEPARABLE_COMPILATION OFF
    POSITION_INDEPENDENT_CODE ON)
  target_compile_options(cu_blackwell_tc PRIVATE
    $<$<COMPILE_LANGUAGE:CUDA>:-gencode=arch=compute_120a,code=sm_120a>
    $<$<COMPILE_LANGUAGE:CUDA>:--expt-relaxed-constexpr>
    $<$<COMPILE_LANGUAGE:CUDA>:--fmad=false>
    $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=-fPIC>)
  target_compile_definitions(cu_blackwell_tc PRIVATE CU_HAVE_SM120A=1)
  target_include_directories(cu_blackwell_tc PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${CMAKE_SOURCE_DIR}/kernelcommon)
  target_include_directories(cu_blackwell_tc SYSTEM PRIVATE ${CUDAToolkit_INCLUDE_DIRS})
  target_link_libraries(cu_blackwell_tc PRIVATE radiance::abi)
  list(APPEND CU_EXTRA_LIBS cu_blackwell_tc)
  set(CU_HAVE_SM120A_DEF CU_HAVE_SM120A=1)
endif()

rad_add_plugin(libcuda kernels
  SOURCES
    ${CU_HOST_SOURCES}
  CUDA_SOURCES
    ${CU_DEVICE_SOURCES}
  LIBS
    ${CU_EXTRA_LIBS}
)

target_compile_definitions(libcuda PRIVATE
  CU_BUILD_TARGETS="${_cu_targets_str}"
)
if(CU_HAVE_SM120A_DEF)
  target_compile_definitions(libcuda PRIVATE ${CU_HAVE_SM120A_DEF})
endif()
target_include_directories(libcuda PRIVATE
  ${CMAKE_CURRENT_SOURCE_DIR}
  ${CMAKE_SOURCE_DIR}/kernelcommon
)
if(CU_HAVE_GGML_DEF)
  target_include_directories(libcuda PRIVATE ${CU_GGML_DIR})
  target_compile_definitions(libcuda PRIVATE ${CU_HAVE_GGML_DEF})
endif()
