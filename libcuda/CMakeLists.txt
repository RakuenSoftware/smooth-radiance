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
  set(_cu_targets_str "sm_60 sm_61 sm_70 sm_75 sm_80 sm_86 sm_89 sm_90 sm_100 sm_120")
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
  cu_lora.cu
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
set(CU_HAVE_SM121A_DEF "")
set(CU_HAVE_SM89_DEF "")
set(CU_HAVE_SM80_DEF "")

set(_cu_bw_gencodes "")
set(_cu_ada_gencodes "")
set(_cu_amp_gencodes "")
set(_cu_ada_min_sm 9999)
set(_cu_amp_min_sm 9999)
foreach(_sm ${RAD_CUDA_ARCHITECTURES})
  string(REGEX REPLACE "[^0-9].*" "" _sm_num "${_sm}")
  if(_sm_num MATCHES "^[0-9]+$")
    if(_sm_num EQUAL 120)
      list(APPEND _cu_bw_gencodes "-gencode=arch=compute_120a,code=sm_120a")
      set(CU_HAVE_SM120A_DEF CU_HAVE_SM120A=1)
    elseif(_sm_num EQUAL 121 AND CMAKE_CUDA_COMPILER_VERSION VERSION_GREATER_EQUAL 12.9)
      list(APPEND _cu_bw_gencodes "-gencode=arch=compute_121a,code=sm_121a")
      set(CU_HAVE_SM121A_DEF CU_HAVE_SM121A=1)
    endif()
    if(_sm_num GREATER_EQUAL 89)
      list(APPEND _cu_ada_gencodes "-gencode=arch=compute_${_sm_num},code=sm_${_sm_num}")
      if(_sm_num LESS _cu_ada_min_sm)
        set(_cu_ada_min_sm ${_sm_num})
      endif()
    endif()
    if(_sm_num GREATER_EQUAL 80)
      list(APPEND _cu_amp_gencodes "-gencode=arch=compute_${_sm_num},code=sm_${_sm_num}")
      if(_sm_num LESS _cu_amp_min_sm)
        set(_cu_amp_min_sm ${_sm_num})
      endif()
    endif()
  endif()
endforeach()
list(REMOVE_DUPLICATES _cu_bw_gencodes)
list(REMOVE_DUPLICATES _cu_ada_gencodes)
list(REMOVE_DUPLICATES _cu_amp_gencodes)

if(_cu_bw_gencodes AND CMAKE_CUDA_COMPILER_VERSION VERSION_GREATER_EQUAL 12.8)
  add_library(cu_blackwell_tc OBJECT cu_blackwell_tc.cu)
  set_source_files_properties(cu_blackwell_tc.cu PROPERTIES LANGUAGE CUDA)
  set_target_properties(cu_blackwell_tc PROPERTIES
    CUDA_ARCHITECTURES OFF
    CUDA_RUNTIME_LIBRARY Static
    CUDA_SEPARABLE_COMPILATION OFF
    POSITION_INDEPENDENT_CODE ON)
  foreach(_gc ${_cu_bw_gencodes})
    target_compile_options(cu_blackwell_tc PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:${_gc}>)
  endforeach()
  target_compile_options(cu_blackwell_tc PRIVATE
    $<$<COMPILE_LANGUAGE:CUDA>:--expt-relaxed-constexpr>
    $<$<COMPILE_LANGUAGE:CUDA>:--fmad=false>
    $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=-fPIC>)
  if(CU_HAVE_SM120A_DEF)
    target_compile_definitions(cu_blackwell_tc PRIVATE ${CU_HAVE_SM120A_DEF})
  endif()
  if(CU_HAVE_SM121A_DEF)
    target_compile_definitions(cu_blackwell_tc PRIVATE ${CU_HAVE_SM121A_DEF})
  endif()
  target_compile_definitions(cu_blackwell_tc PRIVATE CU_HAVE_BW_TC=1)
  target_include_directories(cu_blackwell_tc PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${CMAKE_SOURCE_DIR}/kernelcommon)
  target_include_directories(cu_blackwell_tc SYSTEM PRIVATE ${CUDAToolkit_INCLUDE_DIRS})
  target_link_libraries(cu_blackwell_tc PRIVATE radiance::abi)
  list(APPEND CU_EXTRA_LIBS cu_blackwell_tc)
else()
  set(CU_HAVE_SM120A_DEF "")
  set(CU_HAVE_SM121A_DEF "")
endif()

if(_cu_ada_min_sm LESS 9999)
  # Embed baseline virtual PTX at the lowest >=89 arch (regardless of input order) so any
  # unlisted or future NVIDIA GPU (e.g. sm_90/100/103/121/130+) JIT-compiles Ada FP8/MXFP4/MXFP8 TC.
  list(APPEND _cu_ada_gencodes "-gencode=arch=compute_${_cu_ada_min_sm},code=compute_${_cu_ada_min_sm}")
endif()
if(_cu_amp_min_sm LESS 9999)
  # Embed baseline virtual PTX at the lowest >=80 arch (regardless of input order) so unlisted
  # sm_8x GPUs (e.g. sm_87 Jetson Orin) JIT-compile Ampere FP16 TC cleanly.
  list(APPEND _cu_amp_gencodes "-gencode=arch=compute_${_cu_amp_min_sm},code=compute_${_cu_amp_min_sm}")
endif()

if(_cu_ada_gencodes AND CMAKE_CUDA_COMPILER_VERSION VERSION_GREATER_EQUAL 12.1)
  add_library(cu_ada_tc OBJECT cu_ada_tc.cu)
  set_source_files_properties(cu_ada_tc.cu PROPERTIES LANGUAGE CUDA)
  set_target_properties(cu_ada_tc PROPERTIES
    CUDA_ARCHITECTURES OFF
    CUDA_RUNTIME_LIBRARY Static
    CUDA_SEPARABLE_COMPILATION OFF
    POSITION_INDEPENDENT_CODE ON)
  foreach(_gc ${_cu_ada_gencodes})
    target_compile_options(cu_ada_tc PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:${_gc}>)
  endforeach()
  target_compile_options(cu_ada_tc PRIVATE
    $<$<COMPILE_LANGUAGE:CUDA>:--expt-relaxed-constexpr>
    $<$<COMPILE_LANGUAGE:CUDA>:--fmad=false>
    $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=-fPIC>)
  target_compile_definitions(cu_ada_tc PRIVATE CU_HAVE_SM89=1)
  target_include_directories(cu_ada_tc PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${CMAKE_SOURCE_DIR}/kernelcommon)
  target_include_directories(cu_ada_tc SYSTEM PRIVATE ${CUDAToolkit_INCLUDE_DIRS})
  target_link_libraries(cu_ada_tc PRIVATE radiance::abi)
  list(APPEND CU_EXTRA_LIBS cu_ada_tc)
  set(CU_HAVE_SM89_DEF CU_HAVE_SM89=1)
endif()

if(_cu_amp_gencodes)
  add_library(cu_ampere_tc OBJECT cu_ampere_tc.cu)
  set_source_files_properties(cu_ampere_tc.cu PROPERTIES LANGUAGE CUDA)
  set_target_properties(cu_ampere_tc PROPERTIES
    CUDA_ARCHITECTURES OFF
    CUDA_RUNTIME_LIBRARY Static
    CUDA_SEPARABLE_COMPILATION OFF
    POSITION_INDEPENDENT_CODE ON)
  foreach(_gc ${_cu_amp_gencodes})
    target_compile_options(cu_ampere_tc PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:${_gc}>)
  endforeach()
  target_compile_options(cu_ampere_tc PRIVATE
    $<$<COMPILE_LANGUAGE:CUDA>:--expt-relaxed-constexpr>
    $<$<COMPILE_LANGUAGE:CUDA>:--fmad=false>
    $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=-fPIC>)
  target_compile_definitions(cu_ampere_tc PRIVATE CU_HAVE_SM80=1)
  target_include_directories(cu_ampere_tc PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${CMAKE_SOURCE_DIR}/kernelcommon)
  target_include_directories(cu_ampere_tc SYSTEM PRIVATE ${CUDAToolkit_INCLUDE_DIRS})
  target_link_libraries(cu_ampere_tc PRIVATE radiance::abi)
  list(APPEND CU_EXTRA_LIBS cu_ampere_tc)
  set(CU_HAVE_SM80_DEF CU_HAVE_SM80=1)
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
  target_compile_definitions(libcuda PRIVATE ${CU_HAVE_SM120A_DEF} CU_HAVE_BW_TC=1)
endif()
if(CU_HAVE_SM121A_DEF)
  target_compile_definitions(libcuda PRIVATE ${CU_HAVE_SM121A_DEF} CU_HAVE_BW_TC=1)
endif()
if(CU_HAVE_SM89_DEF)
  target_compile_definitions(libcuda PRIVATE ${CU_HAVE_SM89_DEF})
endif()
if(CU_HAVE_SM80_DEF)
  target_compile_definitions(libcuda PRIVATE ${CU_HAVE_SM80_DEF})
endif()
target_include_directories(libcuda PRIVATE
  ${CMAKE_CURRENT_SOURCE_DIR}
  ${CMAKE_SOURCE_DIR}/kernelcommon
)
if(CU_HAVE_GGML_DEF)
  target_include_directories(libcuda PRIVATE ${CU_GGML_DIR})
  target_compile_definitions(libcuda PRIVATE ${CU_HAVE_GGML_DEF})
endif()
