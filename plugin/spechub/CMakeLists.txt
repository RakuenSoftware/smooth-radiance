# spechub -- the linear-MTP coupling kernels.
#
# Two ops, `mtp_couple_propose` and `mtp_couple_verify`, each with a device row and a host reference
# row. The arithmetic is abi/rad_spechub.h's, shared with the engine. The device launches include
# libr4d/r4d_emit.h by its path in this tree, so the device form builds from this tree's sources
# (in the tree's build or standalone against an install); a host-only build needs abi/ alone.
if(NOT COMMAND rad_add_plugin)
  cmake_minimum_required(VERSION 3.21)
  project(spechub LANGUAGES CXX)
  find_package(radiance REQUIRED)
  # The device rows are built where the installed radiance has a device build; HIP is enabled
  # after project(), from the package's record of that build.
  if(RAD_HIP_FOUND)
    enable_language(HIP)
  endif()
  rad_plugin_defaults()
endif()

set(SPECHUB_COMMON
    ${CMAKE_CURRENT_SOURCE_DIR}/spechub.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/ref_spechub.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/exports.cpp)

if(RAD_HIP_FOUND)
  rad_plugin_gpu_targets(SPECHUB_GPU_TARGETS "^gfx1[12]")
endif()
if(RAD_HIP_FOUND AND SPECHUB_GPU_TARGETS)
  # The owning project must enable HIP itself; enable_language() is project scope. The top-level tree
  # does it with -DRAD_WITH_HIP=ON, and a standalone build must do the same after project().
  get_property(spechub_langs GLOBAL PROPERTY ENABLED_LANGUAGES)
  if(NOT "HIP" IN_LIST spechub_langs)
    message(FATAL_ERROR "spechub: HIP_SOURCES need `enable_language(HIP)` in this project (set "
                        "-DRAD_WITH_HIP=ON, or enable it after project()).")
  endif()
  string(JOIN "," SPECHUB_BUILD_TARGET ${SPECHUB_GPU_TARGETS})
  rad_add_plugin(spechub kernels SOURCES ${SPECHUB_COMMON}
                  HIP_SOURCES ${CMAKE_CURRENT_SOURCE_DIR}/spechub.hip
                  GPU_TARGETS ${SPECHUB_GPU_TARGETS})
  target_compile_definitions(spechub PRIVATE
    RAD_SPECHUB_WITH_DEVICE=1
    RAD_SPECHUB_BUILD_TARGET="${SPECHUB_BUILD_TARGET}")
  target_compile_options(spechub PRIVATE -ffp-contract=off)
elseif(RAD_CUDA_FOUND)
  set(_sh_targets_str "")
  foreach(_sm ${RAD_CUDA_ARCHITECTURES})
    if(_sh_targets_str)
      string(APPEND _sh_targets_str ",")
    endif()
    string(APPEND _sh_targets_str "sm_${_sm}")
  endforeach()
  if(NOT _sh_targets_str)
    set(_sh_targets_str "sm_75,sm_80,sm_86,sm_89,sm_90,sm_100,sm_120,sm_121")
  endif()
  rad_add_plugin(spechub kernels SOURCES ${SPECHUB_COMMON}
                  CUDA_SOURCES ${CMAKE_CURRENT_SOURCE_DIR}/spechub.hip)
  target_compile_definitions(spechub PRIVATE
    RAD_SPECHUB_WITH_DEVICE=1
    RAD_SPECHUB_CUDA=1
    RAD_SPECHUB_BUILD_TARGET="${_sh_targets_str}")
  # -ffp-contract=off on host CXX and --fmad=false (set by rad_cudafy) on CUDA device code.
  target_compile_options(spechub PRIVATE
    $<$<COMPILE_LANGUAGE:CXX>:-ffp-contract=off>
    $<$<COMPILE_LANGUAGE:CUDA>:--extended-lambda>
    $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=-ffp-contract=off>)
else()
  message(STATUS "spechub: no device build here -- only the host reference is built")
  rad_add_plugin(spechub kernels SOURCES ${SPECHUB_COMMON})
  target_compile_definitions(spechub PRIVATE RAD_SPECHUB_BUILD_TARGET="host")
  target_compile_options(spechub PRIVATE -ffp-contract=off)
endif()
