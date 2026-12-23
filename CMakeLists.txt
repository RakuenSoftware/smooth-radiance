cmake_minimum_required(VERSION 3.21)
# VERSION is the server release that /version reports. The plugin ABI version is separate and is
# read from abi/rad_abi.h below.
project(radiance VERSION 2.11.0 LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_C_STANDARD 11)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE RelWithDebInfo)
endif()

# A cache STRING, not option(): option() is boolean, so AUTO would collapse to OFF and skip
# detection.
set(RAD_WITH_HIP "AUTO" CACHE STRING "ON | OFF | AUTO -- build the HIP backend and device kernels")
set_property(CACHE RAD_WITH_HIP PROPERTY STRINGS ON OFF AUTO)
set(RAD_WITH_CUDA "AUTO" CACHE STRING "ON | OFF | AUTO -- build the CUDA backend and NVIDIA device kernels")
set_property(CACHE RAD_WITH_CUDA PROPERTY STRINGS ON OFF AUTO)
set(RAD_CUDA_ARCHITECTURES "" CACHE STRING "Semicolon-separated CUDA SM architectures (e.g. 60;61;75;80;86;89;90;120)")
set(RAD_WITH_XPU "AUTO" CACHE STRING "ON | OFF | AUTO -- build the Intel XPU/SYCL backend and device kernels")
set_property(CACHE RAD_WITH_XPU PROPERTY STRINGS ON OFF AUTO)
set(RAD_XPU_TARGETS "" CACHE STRING "Semicolon-separated Intel XPU targets (e.g. spir64 or dg2;bmg;lnl;mtl;pvc)")
set(RAD_WITH_FFMPEG "AUTO" CACHE STRING
    "ON | OFF | AUTO -- decode image, video and audio parts with libavformat/libavcodec/libswscale/libswresample")
set_property(CACHE RAD_WITH_FFMPEG PROPERTY STRINGS ON OFF AUTO)
option(RAD_BUILD_TESTS "Build the test suite"                            ON)
option(RAD_ASAN        "Build host code with AddressSanitizer and UBSan"  OFF)
option(RAD_TSAN        "Build host code with ThreadSanitizer"             OFF)
# LLVM 24's VOPD pairing is not repeatable unless patched; when OFF, pairing is disabled on LLVM 24.
# See rad_hip_repeatable in cmake/RadAddPlugin.cmake.
option(RAD_HIP_VOPD_REPEATABLE "The HIP compiler's VOPD pairing is repeatable" OFF)
# Default is to embed the path of the build-time ROCm directory as an RPATH in all executables,
# so it can be found at runtime even if it's in a non-standard location (e.g., /opt/rocm). This
# is unnecessary when using a system ROCm installation, and some packaging systems (Fedora)
# reject it.
option(RAD_HIP_RPATH   "Embed the ROCm runtime path in all executables"   ON)

# ---------------------------------------------------------------- HIP detection
# RAD_GPU_TARGETS lists the offload architectures device kernels are compiled for. Which cards the
# engine serves is decided by the installed kernel plugins, not here (spec §18). Unset means
# enumerate this machine's devices with the ROCm toolchain.
#
# A kernel library covering only some architectures narrows the list with rad_plugin_gpu_targets()
# and skips itself when the intersection is empty (libr4d is RDNA4-only).
#
# Without ROCm the host backend is built, a supported configuration that exercises everything
# except device kernels.
set(_rad_backends_on 0)
if(RAD_WITH_HIP STREQUAL "ON")
  math(EXPR _rad_backends_on "${_rad_backends_on} + 1")
endif()
if(RAD_WITH_CUDA STREQUAL "ON")
  math(EXPR _rad_backends_on "${_rad_backends_on} + 1")
endif()
if(RAD_WITH_XPU STREQUAL "ON")
  math(EXPR _rad_backends_on "${_rad_backends_on} + 1")
endif()
if(_rad_backends_on GREATER 1)
  message(FATAL_ERROR
    "RAD_WITH_HIP=ON, RAD_WITH_CUDA=ON and RAD_WITH_XPU=ON cannot be combined in one build; "
    "configure separate build directories for AMD HIP, NVIDIA CUDA and Intel XPU.")
endif()

set(RAD_HIP_FOUND OFF)
if(NOT RAD_WITH_HIP STREQUAL "OFF" AND NOT RAD_WITH_CUDA STREQUAL "ON" AND NOT RAD_WITH_XPU STREQUAL "ON")
  find_program(RAD_HIPCC hipcc HINTS /opt/rocm/bin /opt/rocm/llvm/bin ENV ROCM_PATH)
  if(RAD_HIPCC)
    execute_process(COMMAND ${RAD_HIPCC} --version OUTPUT_VARIABLE RAD_HIPCC_VER ERROR_QUIET)
    set(RAD_HIP_FOUND ON)
  elseif(RAD_WITH_HIP STREQUAL "ON")
    message(FATAL_ERROR "RAD_WITH_HIP=ON but hipcc was not found.")
  endif()
endif()

if(RAD_HIP_FOUND AND NOT DEFINED RAD_GPU_TARGETS)
  # amdgpu-arch / offload-arch print one architecture per visible device, integrated graphics
  # included. Plugins filter the list to what they serve.
  find_program(RAD_ARCH_TOOL NAMES amdgpu-arch offload-arch
               HINTS /opt/rocm/bin /opt/rocm/llvm/bin ENV ROCM_PATH)
  if(RAD_ARCH_TOOL)
    execute_process(COMMAND ${RAD_ARCH_TOOL} OUTPUT_VARIABLE RAD_ARCH_OUT
                    RESULT_VARIABLE RAD_ARCH_RC ERROR_QUIET OUTPUT_STRIP_TRAILING_WHITESPACE)
    if(RAD_ARCH_RC EQUAL 0)
      string(REPLACE "\n" ";" RAD_ARCH_OUT "${RAD_ARCH_OUT}")
      list(FILTER RAD_ARCH_OUT INCLUDE REGEX "^gfx")
      list(REMOVE_DUPLICATES RAD_ARCH_OUT)
      set(RAD_GPU_TARGETS ${RAD_ARCH_OUT})
    endif()
  endif()
  if(NOT RAD_GPU_TARGETS)
    # No card attached: do not guess an architecture. Decline the device build and say how to
    # request one.
    set(RAD_HIP_FOUND OFF)
    message(WARNING
      "radiance: hipcc was found but no AMD GPU could be enumerated, so this build has no device "
      "kernels. To cross-compile them anyway, name the architectures: -DRAD_GPU_TARGETS=gfx1201 "
      "(semicolon-separated for several).")
  endif()
endif()

# ---------------------------------------------------------------- CUDA detection
set(RAD_CUDA_FOUND OFF)
if(NOT RAD_HIP_FOUND AND NOT RAD_WITH_CUDA STREQUAL "OFF" AND NOT RAD_WITH_XPU STREQUAL "ON")
  find_program(RAD_NVCC nvcc HINTS /usr/local/cuda/bin ENV CUDA_PATH ENV CUDAToolkit_ROOT
               PATH_SUFFIXES bin)
  if(RAD_NVCC)
    if(NOT DEFINED CMAKE_CUDA_COMPILER)
      set(CMAKE_CUDA_COMPILER "${RAD_NVCC}" CACHE FILEPATH "CUDA compiler" FORCE)
    endif()
    set(RAD_CUDA_FOUND ON)
  elseif(RAD_WITH_CUDA STREQUAL "ON")
    message(FATAL_ERROR "RAD_WITH_CUDA=ON but nvcc was not found. Checked /usr/local/cuda/bin, $CUDA_PATH and PATH.")
  endif()
endif()

if(RAD_CUDA_FOUND AND NOT RAD_CUDA_ARCHITECTURES)
  # Accept -DRAD_GPU_TARGETS='sm_120;sm_89' as an alias for -DRAD_CUDA_ARCHITECTURES='120;89'.
  if(DEFINED RAD_GPU_TARGETS AND RAD_GPU_TARGETS)
    set(_cuda_from_gpu "")
    foreach(_t ${RAD_GPU_TARGETS})
      if(_t MATCHES "^sm_([0-9]+a?)$")
        list(APPEND _cuda_from_gpu "${CMAKE_MATCH_1}")
      elseif(_t MATCHES "^([0-9]+a?)$")
        list(APPEND _cuda_from_gpu "${CMAKE_MATCH_1}")
      endif()
    endforeach()
    if(_cuda_from_gpu)
      list(REMOVE_DUPLICATES _cuda_from_gpu)
      set(RAD_CUDA_ARCHITECTURES "${_cuda_from_gpu}" CACHE STRING "CUDA SM architectures" FORCE)
    endif()
  endif()
endif()

if(RAD_CUDA_FOUND AND NOT RAD_CUDA_ARCHITECTURES)
  find_program(RAD_NVIDIA_SMI nvidia-smi)
  if(RAD_NVIDIA_SMI)
    execute_process(
      COMMAND ${RAD_NVIDIA_SMI} --query-gpu=compute_cap --format=csv,noheader
      OUTPUT_VARIABLE RAD_CUDA_CAP_OUT RESULT_VARIABLE RAD_CUDA_CAP_RC
      ERROR_QUIET OUTPUT_STRIP_TRAILING_WHITESPACE)
    if(RAD_CUDA_CAP_RC EQUAL 0 AND RAD_CUDA_CAP_OUT)
      string(REPLACE "\n" ";" RAD_CUDA_CAP_OUT "${RAD_CUDA_CAP_OUT}")
      set(_detected_sm "")
      foreach(_cap ${RAD_CUDA_CAP_OUT})
        string(STRIP "${_cap}" _cap)
        string(REPLACE "." "" _sm "${_cap}")
        if(_sm MATCHES "^[0-9]+$")
          list(APPEND _detected_sm "${_sm}")
        endif()
      endforeach()
      list(REMOVE_DUPLICATES _detected_sm)
      if(_detected_sm)
        set(RAD_CUDA_ARCHITECTURES "${_detected_sm}" CACHE STRING "CUDA SM architectures" FORCE)
      endif()
    endif()
  endif()
  if(NOT RAD_CUDA_ARCHITECTURES)
    if(RAD_WITH_CUDA STREQUAL "ON")
      # Headless / cross-compile CUDA build: Pascal + Volta + Turing + Ampere + Ada + Hopper + Blackwell.
      # Toolkits that drop older SMs (e.g. CUDA 13.x dropping sm_6x/70) are filtered automatically below.
      set(RAD_CUDA_ARCHITECTURES "60;61;70;75;80;86;89;90;100;120" CACHE STRING "CUDA SM architectures" FORCE)
    else()
      set(RAD_CUDA_FOUND OFF)
      message(WARNING
        "radiance: nvcc was found but no NVIDIA GPU could be enumerated, so this build has no CUDA "
        "device kernels. To cross-compile them anyway, pass -DRAD_WITH_CUDA=ON "
        "-DRAD_CUDA_ARCHITECTURES='60;61;70;75;80;86;89;90;100;120'.")
    endif()
  endif()
endif()

if(RAD_CUDA_FOUND)
  # Filter RAD_CUDA_ARCHITECTURES against what the active nvcc actually supports (for example,
  # CUDA 13.x dropped Pascal sm_60/sm_61 while CUDA 12.8/12.9 compiles 60..120 in one fatbin).
  execute_process(
    COMMAND ${RAD_NVCC} --list-gpu-arch
    OUTPUT_VARIABLE _nvcc_arches_out RESULT_VARIABLE _nvcc_arches_rc
    ERROR_QUIET OUTPUT_STRIP_TRAILING_WHITESPACE)
  if(_nvcc_arches_rc EQUAL 0 AND _nvcc_arches_out)
    string(REPLACE "\n" ";" _nvcc_arches "${_nvcc_arches_out}")
    set(_kept_arches "")
    set(_dropped_arches "")
    foreach(_sm ${RAD_CUDA_ARCHITECTURES})
      string(REGEX MATCH "^[0-9]+" _sm_num "${_sm}")
      if(_sm_num AND "compute_${_sm_num}" IN_LIST _nvcc_arches)
        list(APPEND _kept_arches "${_sm}")
      else()
        list(APPEND _dropped_arches "${_sm}")
      endif()
    endforeach()
    if(_dropped_arches)
      if(NOT _kept_arches)
        message(FATAL_ERROR
          "radiance: none of RAD_CUDA_ARCHITECTURES (${RAD_CUDA_ARCHITECTURES}) are supported by "
          "${RAD_NVCC}. For Pascal (sm_60/sm_61) + Blackwell (sm_120), build with CUDA 12.8 or 12.9.")
      endif()
      message(WARNING
        "radiance: ${RAD_NVCC} does not support CUDA arch(es) ${_dropped_arches} -- building with "
        "${_kept_arches} instead. Use CUDA 12.8/12.9 to include Pascal (sm_60;sm_61).")
      set(RAD_CUDA_ARCHITECTURES "${_kept_arches}" CACHE STRING "CUDA SM architectures" FORCE)
    endif()
  endif()

  # Mirror CUDA architectures into RAD_GPU_TARGETS as sm_<N> so rad_plugin_gpu_targets() works
  # uniformly across AMD (^gfx), NVIDIA (^sm_) and future Intel (^xpu_) plugins.
  set(_rad_sm_targets "")
  foreach(_sm ${RAD_CUDA_ARCHITECTURES})
    string(REGEX REPLACE "a(-real)?$" "" _sm_clean "${_sm}")
    list(APPEND _rad_sm_targets "sm_${_sm_clean}")
  endforeach()
  list(REMOVE_DUPLICATES _rad_sm_targets)
  set(RAD_GPU_TARGETS "${_rad_sm_targets}")
  message(STATUS "radiance: CUDA backend ON, architectures ${RAD_CUDA_ARCHITECTURES} (${RAD_GPU_TARGETS})")
endif()

# ---------------------------------------------------------------- Intel XPU (SYCL) detection
set(RAD_XPU_FOUND OFF)
set(RAD_XPU_MKL_FOUND OFF)
if(NOT RAD_HIP_FOUND AND NOT RAD_CUDA_FOUND AND NOT RAD_WITH_XPU STREQUAL "OFF")
  if(CMAKE_CXX_COMPILER_ID STREQUAL "IntelLLVM")
    set(RAD_ICPX "${CMAKE_CXX_COMPILER}")
    set(RAD_XPU_FOUND ON)
  else()
    find_program(RAD_ICPX icpx
                 HINTS /opt/intel/oneapi/compiler/latest/bin ENV ONEAPI_ROOT ENV CMPLR_ROOT
                 PATH_SUFFIXES bin compiler/latest/bin)
    if(RAD_WITH_XPU STREQUAL "ON")
      message(FATAL_ERROR
        "RAD_WITH_XPU=ON requires Intel oneAPI DPC++ (icpx) as CMAKE_CXX_COMPILER "
        "(current compiler is ${CMAKE_CXX_COMPILER_ID}: ${CMAKE_CXX_COMPILER}). "
        "Configure with: source /opt/intel/oneapi/setvars.sh && cmake -DCMAKE_C_COMPILER=icx "
        "-DCMAKE_CXX_COMPILER=icpx -DRAD_WITH_XPU=ON ...")
    endif()
  endif()
endif()

if(RAD_XPU_FOUND)
  if(NOT RAD_XPU_TARGETS)
    if(DEFINED RAD_GPU_TARGETS AND RAD_GPU_TARGETS)
      set(_xpu_from_gpu "")
      foreach(_t ${RAD_GPU_TARGETS})
        if(_t MATCHES "^xpu_(.+)$")
          list(APPEND _xpu_from_gpu "${CMAKE_MATCH_1}")
        elseif(_t MATCHES "^(spir64|dg2|bmg|lnl|mtl|arl|pvc|xelp|acm)")
          list(APPEND _xpu_from_gpu "${_t}")
        endif()
      endforeach()
      if(_xpu_from_gpu)
        list(REMOVE_DUPLICATES _xpu_from_gpu)
        set(RAD_XPU_TARGETS "${_xpu_from_gpu}" CACHE STRING "Intel XPU targets" FORCE)
      endif()
    endif()
  endif()
  if(NOT RAD_XPU_TARGETS)
    # Portable SPIR-V JIT runs on every Intel Gen12+ / Arc / Battlemage / Lunar Lake / PVC GPU
    # without requiring ocloc at build time; users can also add AOT targets (e.g. dg2;bmg).
    set(RAD_XPU_TARGETS "spir64" CACHE STRING "Intel XPU targets" FORCE)
  endif()

  # Mirror Intel XPU targets into RAD_GPU_TARGETS as xpu_<target> so rad_plugin_gpu_targets()
  # works uniformly across AMD (^gfx), NVIDIA (^sm_) and Intel (^xpu_) plugins.
  set(_rad_xpu_gpu_targets "")
  foreach(_xt ${RAD_XPU_TARGETS})
    list(APPEND _rad_xpu_gpu_targets "xpu_${_xt}")
  endforeach()
  list(REMOVE_DUPLICATES _rad_xpu_gpu_targets)
  set(RAD_GPU_TARGETS "${_rad_xpu_gpu_targets}")

  # Optional Intel oneMKL SYCL BLAS (accelerated XMX DPAS GEMM on Arc / Battlemage / PVC / Xe).
  find_path(RAD_MKL_INCLUDE oneapi/mkl/blas.hpp
            HINTS ENV MKLROOT /opt/intel/oneapi/mkl/latest
            PATH_SUFFIXES include)
  find_library(RAD_MKL_SYCL_BLAS mkl_sycl_blas
               HINTS ENV MKLROOT /opt/intel/oneapi/mkl/latest
               PATH_SUFFIXES lib lib/intel64)
  find_library(RAD_MKL_INTEL_LP64 mkl_intel_lp64
               HINTS ENV MKLROOT /opt/intel/oneapi/mkl/latest
               PATH_SUFFIXES lib lib/intel64)
  find_library(RAD_MKL_TBB_THREAD mkl_tbb_thread
               HINTS ENV MKLROOT /opt/intel/oneapi/mkl/latest
               PATH_SUFFIXES lib lib/intel64)
  find_library(RAD_MKL_CORE mkl_core
               HINTS ENV MKLROOT /opt/intel/oneapi/mkl/latest
               PATH_SUFFIXES lib lib/intel64)
  find_library(RAD_TBB_LIB tbb
               HINTS ENV TBBROOT /opt/intel/oneapi/tbb/latest
               PATH_SUFFIXES lib lib/intel64/gcc4.8)
  if(RAD_MKL_INCLUDE AND RAD_MKL_SYCL_BLAS AND RAD_MKL_INTEL_LP64 AND RAD_MKL_TBB_THREAD AND RAD_MKL_CORE)
    set(RAD_XPU_MKL_FOUND ON)
    set(RAD_MKL_SYCL_LIBS "${RAD_MKL_SYCL_BLAS}" "${RAD_MKL_INTEL_LP64}" "${RAD_MKL_TBB_THREAD}" "${RAD_MKL_CORE}")
    if(RAD_TBB_LIB)
      list(APPEND RAD_MKL_SYCL_LIBS "${RAD_TBB_LIB}")
    endif()
    message(STATUS "radiance: Intel oneMKL SYCL BLAS found (${RAD_MKL_SYCL_BLAS})")
  else()
    message(STATUS "radiance: Intel oneMKL SYCL BLAS not found -- libxpu will use built-in SYCL GEMM kernels")
  endif()

  # Optional Intel oneDNN (SYCL interop primitive-cached matmul, adapted from vllm-xpu-kernels).
  set(RAD_XPU_ONEDNN_FOUND OFF)
  find_path(RAD_ONEDNN_INCLUDE oneapi/dnnl/dnnl_sycl.hpp
            HINTS ENV DNNLROOT /opt/intel/oneapi/dnnl/latest
            PATH_SUFFIXES include)
  find_library(RAD_ONEDNN_LIB dnnl
               HINTS ENV DNNLROOT /opt/intel/oneapi/dnnl/latest
               PATH_SUFFIXES lib lib/intel64)
  if(RAD_ONEDNN_INCLUDE AND RAD_ONEDNN_LIB)
    set(RAD_XPU_ONEDNN_FOUND ON)
    message(STATUS "radiance: Intel oneDNN SYCL found (${RAD_ONEDNN_LIB})")
  endif()
  message(STATUS "radiance: Intel XPU (SYCL) backend ON, targets ${RAD_XPU_TARGETS} (${RAD_GPU_TARGETS})")
endif()

# IntelLLVM (icx/icpx) defaults to -fp-model=fast, which enables FMA contraction and float
# reassociation (breaking NaN/Inf checks in libref, samplers, and rad-kbench norms). Match
# GCC/Clang's strict IEEE-754 default across host C/C++ translation units.
if(CMAKE_CXX_COMPILER_ID STREQUAL "IntelLLVM")
  add_compile_options($<$<COMPILE_LANGUAGE:C,CXX>:-fp-model=precise>
                      $<$<COMPILE_LANGUAGE:C,CXX>:-Wno-overriding-option>)
endif()

if(RAD_HIP_FOUND)
  message(STATUS "radiance: HIP backend ON, targets ${RAD_GPU_TARGETS}")
elseif(RAD_CUDA_FOUND OR RAD_XPU_FOUND)
  # Already reported above.
elseif(RAD_WITH_HIP STREQUAL "OFF" AND RAD_WITH_CUDA STREQUAL "OFF" AND RAD_WITH_XPU STREQUAL "OFF")
  message(STATUS "radiance: GPU backends OFF by request -- host backend only")
elseif(NOT RAD_HIPCC AND NOT RAD_NVCC AND NOT RAD_ICPX)
  message(WARNING
    "radiance: GPU backends OFF -- none of hipcc, nvcc, or icpx was found, so this build has no device kernels.\n"
    "  Expected on a CPU-only machine, wrong on one with GPUs.")
endif()

# ASan + UBSan for host code only. AMD's amdgcn ASan needs xnack+ for its page-fault-based shadow,
# and RDNA has no xnack, so the generator expressions keep the flags off HIP. Device kernels rely on
# rad-kbench's red zones instead: a poisoned margin around every operand and scratch allocation,
# checked after the launch, which catches out-of-bounds writes.
#
# TSan, likewise host code only, for the threaded host paths (scheduler, server, stager, tokenizer
# cache). libgomp is not instrumented, so tests run it with one thread (tests/CMakeLists.txt).
if(RAD_ASAN AND RAD_TSAN)
  message(FATAL_ERROR "RAD_ASAN and RAD_TSAN cannot be combined; use a build directory for each.")
endif()
if(RAD_ASAN)
  # -fdata-sections gives each global its own aligned section, avoiding a Clang 22 ASan+UBSan
  # codegen bug that emits a global's label before .p2align in shared .rodata and aborts in
  # __asan_register_globals.
  add_compile_options($<$<COMPILE_LANGUAGE:CXX>:-fsanitize=address,undefined>
                      $<$<COMPILE_LANGUAGE:CXX>:-fno-omit-frame-pointer>
                      $<$<COMPILE_LANGUAGE:CXX>:-fno-sanitize-recover=all>
                      $<$<COMPILE_LANGUAGE:CXX>:-fdata-sections>)
  add_link_options(-fsanitize=address,undefined)
endif()
if(RAD_TSAN)
  add_compile_options($<$<COMPILE_LANGUAGE:CXX>:-fsanitize=thread>
                      $<$<COMPILE_LANGUAGE:CXX>:-fno-omit-frame-pointer>)
  add_link_options(-fsanitize=thread)
endif()

add_compile_options(
  $<$<COMPILE_LANGUAGE:C,CXX,HIP>:-Wall>
  $<$<COMPILE_LANGUAGE:C,CXX,HIP>:-Wextra>
  $<$<COMPILE_LANGUAGE:C,CXX,HIP>:-Wno-unused-parameter>
  $<$<COMPILE_LANGUAGE:C,CXX,HIP>:-Wno-missing-field-initializers>)

# A GNU build-id on every binary: rad-kbench names its reference cache by the build-ids of a kernel
# library and what it links, and caches nothing for a library that has none. GCC and most distros'
# clang pass --build-id by default; a clang configured without ENABLE_LINKER_BUILD_ID does not.
include(CheckLinkerFlag)
check_linker_flag(CXX "-Wl,--build-id=sha1" RAD_LINKER_BUILD_ID)
if(RAD_LINKER_BUILD_ID)
  add_link_options(-Wl,--build-id=sha1)
endif()

# Before the ABI: its INSTALL_INTERFACE path uses CMAKE_INSTALL_INCLUDEDIR, which would otherwise
# expand to nothing and silently export the wrong include directory.
include(GNUInstallDirs)

# ---------------------------------------------------------------- the ABI
# Header-only, and the only thing plugins compile against.
add_library(rad_abi INTERFACE)
# Plugins link radiance::abi: an ALIAS here, an imported target when installed, so rad_add_plugin
# (cmake/RadAddPlugin.cmake) needs one body for both.
add_library(radiance::abi ALIAS rad_abi)
set_target_properties(rad_abi PROPERTIES EXPORT_NAME abi)
# CMAKE_INSTALL_FULL_DATADIR, not a literal "share", so it follows the plugin install destination.
set(RAD_DEFAULT_HOME "${CMAKE_INSTALL_FULL_DATADIR}/radiance" CACHE STRING "default $RADIANCE_HOME")
target_include_directories(rad_abi INTERFACE
  # abi/, not the repo root, so a plugin sees only the ABI headers, never core/ or arch/.
  # Generator expressions because the target is exported, and install(EXPORT) rejects a source
  # path. Plugins write `#include "rad_abi.h"` both in-tree and installed.
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/abi>
  $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}/radiance>)
target_compile_definitions(rad_abi INTERFACE RAD_DEFAULT_HOME="${RAD_DEFAULT_HOME}")

if(RAD_HIP_FOUND)
  target_compile_definitions(rad_abi INTERFACE RAD_HAVE_HIP=1 RAD_HAVE_DEVICE=1)
  # Host translation units such as core/device/hip.cpp use the ordinary C++ compiler and need the
  # HIP headers explicitly.
  #
  # SYSTEM: hipcc already has this directory as a system include. A plain -I would take precedence
  # and make ROCm headers warn in every plugin (rad_abi is an INTERFACE dependency of all of them).
  #
  # BUILD_INTERFACE only: the path is this machine's. The installed package config finds the
  # headers on the consumer's machine (cmake/radiance-config.cmake.in).
  get_filename_component(RAD_ROCM_BIN "${RAD_HIPCC}" DIRECTORY)
  get_filename_component(RAD_ROCM_ROOT "${RAD_ROCM_BIN}" DIRECTORY)
  if(EXISTS "${RAD_ROCM_ROOT}/include/hip/hip_runtime.h")
    set(RAD_ROCM_INCLUDE "${RAD_ROCM_ROOT}/include")
  elseif(EXISTS "/opt/rocm/include/hip/hip_runtime.h")
    set(RAD_ROCM_INCLUDE "/opt/rocm/include")
  endif()
  if(RAD_ROCM_INCLUDE)
    target_include_directories(rad_abi SYSTEM INTERFACE $<BUILD_INTERFACE:${RAD_ROCM_INCLUDE}>)
  else()
    message(FATAL_ERROR
      "hipcc is at ${RAD_HIPCC} but hip/hip_runtime.h is not under ${RAD_ROCM_ROOT}/include "
      "or /opt/rocm/include. Set ROCM_PATH.")
  endif()
  target_compile_definitions(rad_abi INTERFACE __HIP_PLATFORM_AMD__=1)
endif()

set(RAD_PLUGIN_OUT ${CMAKE_BINARY_DIR}/radiance_home)
file(MAKE_DIRECTORY ${RAD_PLUGIN_OUT}/kernels ${RAD_PLUGIN_OUT}/architectures)

# Recorded kernel fixtures, copied into the build's $RADIANCE_HOME (where rad-kbench looks; an
# installed prefix has no source tree). data/kernels.rkb lets rad-kbench run with no model: it holds
# geometries, input seeds and libref's answers reduced to a norm and a sample. Re-record with a 27B
# IQ8R container that carries its DFlash2 drafter:
#
#   rad-kbench -m <model.rad> --max-cases 1 --record data/kernels.rkb
if(EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/data/kernels.rkb)
  configure_file(${CMAKE_CURRENT_SOURCE_DIR}/data/kernels.rkb
                 ${RAD_PLUGIN_OUT}/kernels.rkb COPYONLY)
  install(FILES ${CMAKE_CURRENT_SOURCE_DIR}/data/kernels.rkb
          DESTINATION ${CMAKE_INSTALL_DATADIR}/radiance)
endif()

# A recording covers one container's geometries, and no single model declares the whole vocabulary.
# The 27B is dense with a DFlash2 drafter and gqa 6; the 35B-A3B IQ8R container is routed
# (moe_gemm_q, the fused router, moe_gather, scale_rows) with an MTP head and gqa 8. Re-record with
#
#   rad-kbench -m <model.rad> --max-cases 1 --record data/kernels_moe.rkb
#
if(EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/data/kernels_moe.rkb)
  configure_file(${CMAKE_CURRENT_SOURCE_DIR}/data/kernels_moe.rkb
                 ${RAD_PLUGIN_OUT}/kernels_moe.rkb COPYONLY)
  install(FILES ${CMAKE_CURRENT_SOURCE_DIR}/data/kernels_moe.rkb
          DESTINATION ${CMAKE_INSTALL_DATADIR}/radiance)
endif()

# Every served model's recording, one fixture per container and KV-cache width (data/fixtures/<model>_kv<dtype>.rkb; a
# model whose two widths record the same cases keeps one file, <model>.rkb). Together with kernels.rkb and kernels_moe.rkb
# they reach the rows every container selects; see data/fixtures/README.md for how each was recorded. Copied into the
# build's $RADIANCE_HOME/fixtures and installed beside the others.
file(GLOB RAD_MODEL_FIXTURES CONFIGURE_DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/data/fixtures/*.rkb)
foreach(fx IN LISTS RAD_MODEL_FIXTURES)
  get_filename_component(leaf ${fx} NAME)
  configure_file(${fx} ${RAD_PLUGIN_OUT}/fixtures/${leaf} COPYONLY)
endforeach()
if(RAD_MODEL_FIXTURES)
  install(FILES ${RAD_MODEL_FIXTURES} DESTINATION ${CMAKE_INSTALL_DATADIR}/radiance/fixtures)
endif()
# Conversion recipes used by rad-convert and rad-export.
file(GLOB RAD_RECIPES CONFIGURE_DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/data/recipes/*.recipe)
if(RAD_RECIPES)
  install(FILES ${RAD_RECIPES} DESTINATION ${CMAKE_INSTALL_DATADIR}/radiance/recipes)
endif()
# Published control vectors are hosted at StillDeadcode/radiance-vectors on Hugging Face and
# fetched on demand into the persistent download cache via scripts/hfget.sh (core/hf_model.cpp).
# Keep an empty vectors/ directory in the build home so operators can also drop local overrides.
file(MAKE_DIRECTORY ${RAD_PLUGIN_OUT}/vectors)

# The downloader behind a model source naming a repo, `model: <owner/name>` (core/hf_model.cpp).
# The engine looks in <bin>/../libexec/radiance/, so the build tree mirrors that layout.
configure_file(${CMAKE_CURRENT_SOURCE_DIR}/scripts/hfget.sh
               ${CMAKE_BINARY_DIR}/libexec/radiance/hfget.sh COPYONLY)
install(PROGRAMS ${CMAKE_CURRENT_SOURCE_DIR}/scripts/hfget.sh
        DESTINATION ${CMAKE_INSTALL_LIBEXECDIR}/radiance)

# rad-export (a finetune to a .rad with the stock model's recipe) runs on the host alongside the
# trainer and is installed with the other CLI tools.
install(PROGRAMS ${CMAKE_CURRENT_SOURCE_DIR}/tools/rad-export
        DESTINATION ${CMAKE_INSTALL_BINDIR})

# rad_add_plugin() and rad_hipify(), shared with the installed package config. The variables it
# expects are all set above.
include(${CMAKE_CURRENT_SOURCE_DIR}/cmake/RadAddPlugin.cmake)

if(RAD_HIP_FOUND)
  string(TOUPPER "${CMAKE_BUILD_TYPE}" RAD_CFG_UPPER)
  # The HIP language (CMake >= 3.21): device sources are LANGUAGE HIP and everything else stays on
  # the C++ compiler. Do not set CMAKE_CXX_COMPILER to hipcc; after project() it is silently
  # ignored. CMake refuses hipcc as CMAKE_HIP_COMPILER, so this is ROCm's clang++. ROCm 7.2 /
  # LLVM 22 requires a global address space for __builtin_amdgcn_global_load_tr_b128_v8i16, hence
  # the cast in libr4d/r4d_common.h.
  enable_language(HIP)
  rad_hip_rule_fixes()

  # Device optimisation level for every config. Depending on its version, CMake leaves
  # CMAKE_HIP_FLAGS_<CONFIG> empty (device code at -O0 with asserts) or, from CMake 4.4, pre-fills
  # the host-style '-O2 -g -DNDEBUG'. At -O0 decode reads weights at ~7 GB/s on a ~640 GB/s card.
  # -O3 for kernels; no -g on the device, where it slows compiles and inhibits scheduling.
  #
  # The assignment is unconditional (FORCE) because a guard cannot tell a toolchain default from an
  # operator's choice. Override by name with RAD_HIP_FLAGS_<CONFIG>.
  foreach(cfg DEBUG RELEASE RELWITHDEBINFO MINSIZEREL)
    if(cfg STREQUAL "DEBUG")
      set(lvl "-O0 -g")
    elseif(cfg STREQUAL "MINSIZEREL")
      set(lvl "-Os -DNDEBUG")
    else()
      set(lvl "-O3 -DNDEBUG")
    endif()
    if(RAD_HIP_FLAGS_${cfg})
      set(lvl "${RAD_HIP_FLAGS_${cfg}}")
      message(STATUS "radiance: HIP ${cfg} flags overridden by RAD_HIP_FLAGS_${cfg}: '${lvl}'")
    endif()
    set(CMAKE_HIP_FLAGS_${cfg} "${lvl}" CACHE STRING "HIP flags for ${cfg}" FORCE)
  endforeach()
  message(STATUS "radiance: HIP ${CMAKE_BUILD_TYPE} flags '${CMAKE_HIP_FLAGS_${RAD_CFG_UPPER}}'")

  find_library(RAD_HIP_RUNTIME amdhip64 HINTS /opt/rocm/lib ENV ROCM_PATH)
  # The AQL backend writes packets into HSA queues itself (core/device/aql.cpp).
  find_library(RAD_HSA_RUNTIME hsa-runtime64 HINTS /opt/rocm/lib ENV ROCM_PATH)
endif()

if(RAD_CUDA_FOUND)
  set(CMAKE_CUDA_ARCHITECTURES "${RAD_CUDA_ARCHITECTURES}" CACHE STRING "CUDA architectures" FORCE)
  enable_language(CUDA)
  set(CMAKE_CUDA_STANDARD 17)
  set(CMAKE_CUDA_STANDARD_REQUIRED ON)
  if(NOT DEFINED CUDAToolkit_ROOT AND NOT DEFINED ENV{CUDAToolkit_ROOT} AND
     CMAKE_CUDA_COMPILER_TOOLKIT_ROOT)
    set(CUDAToolkit_ROOT "${CMAKE_CUDA_COMPILER_TOOLKIT_ROOT}")
  endif()
  find_package(CUDAToolkit REQUIRED)
  target_compile_definitions(rad_abi INTERFACE RAD_HAVE_CUDA=1 RAD_HAVE_DEVICE=1)
  target_include_directories(rad_abi SYSTEM INTERFACE $<BUILD_INTERFACE:${CUDAToolkit_INCLUDE_DIRS}>)
  message(STATUS "radiance: CUDA toolkit ${CUDAToolkit_VERSION} at ${CUDAToolkit_LIBRARY_DIR}")
endif()

if(RAD_XPU_FOUND)
  target_compile_definitions(rad_abi INTERFACE RAD_HAVE_XPU=1 RAD_HAVE_DEVICE=1)
  if(RAD_XPU_MKL_FOUND)
    target_include_directories(rad_abi SYSTEM INTERFACE $<BUILD_INTERFACE:${RAD_MKL_INCLUDE}>)
  endif()
endif()

find_package(Threads REQUIRED)

# ---------------------------------------------------------------- media decoding
# Image, video and audio request parts are decoded by libavformat/libavcodec and converted by
# libswscale/libswresample (core/mm/media.cpp). Without them the engine serves text and refuses media
# parts. Tri-state like HIP, so a machine with the libraries does not silently build without them.
set(RAD_FFMPEG_FOUND OFF)
if(NOT RAD_WITH_FFMPEG STREQUAL "OFF")
  find_package(PkgConfig QUIET)
  if(PkgConfig_FOUND)
    pkg_check_modules(RAD_FFMPEG QUIET IMPORTED_TARGET libavformat libavcodec libavutil libswscale
                      libswresample)
  endif()
  if(RAD_FFMPEG_FOUND)
    message(STATUS "radiance: media decoding via libavformat ${RAD_FFMPEG_libavformat_VERSION}")
  elseif(RAD_WITH_FFMPEG STREQUAL "ON")
    message(FATAL_ERROR "RAD_WITH_FFMPEG=ON but libavformat/libavcodec/libavutil/libswscale/libswresample were not found.")
  else()
    message(STATUS "radiance: no libavformat -- image, video and audio input will be refused")
  endif()
endif()

# ---------------------------------------------------------------- PDF documents
# A PDF in a chat message (core/server/documents.h) is read by tools/rad-pdf, a process of its own
# built on pdfium; the engine itself links none of it. -DRAD_PDFIUM_DIR names a pdfium build with
# include/fpdfview.h and lib/libpdfium.so, such as github.com/bblanchon/pdfium-binaries' plain
# (no V8, no XFA) build. Without it rad-pdf is not built and PDF parts are refused.
set(RAD_PDFIUM_DIR "" CACHE PATH "a pdfium build (include/, lib/libpdfium.so) for rad-pdf")
set(RAD_PDFIUM_FOUND OFF)
if(RAD_PDFIUM_DIR)
  find_path(RAD_PDFIUM_INCLUDE fpdfview.h PATHS ${RAD_PDFIUM_DIR}/include NO_DEFAULT_PATH)
  find_library(RAD_PDFIUM_LIB pdfium PATHS ${RAD_PDFIUM_DIR}/lib NO_DEFAULT_PATH)
  if(RAD_PDFIUM_INCLUDE AND RAD_PDFIUM_LIB)
    set(RAD_PDFIUM_FOUND ON)
    message(STATUS "radiance: PDF documents via pdfium in ${RAD_PDFIUM_DIR}")
  else()
    message(FATAL_ERROR "RAD_PDFIUM_DIR=${RAD_PDFIUM_DIR} holds no include/fpdfview.h and lib/libpdfium.so")
  endif()
else()
  message(STATUS "radiance: no RAD_PDFIUM_DIR -- PDF document parts will be refused")
endif()

add_subdirectory(vendor)
add_subdirectory(core)
# Kernel plugins, one root directory each. Each holds its kernels, row table and layouts and links
# only rad_abi, exactly like a plugin written out of tree.
add_subdirectory(libref)
# libquant: the built-in quantisers, the third plugin kind (spec §4.5). Host C++, built everywhere:
# rad-convert drives it and the oracle decodes through it.
add_subdirectory(libquant)
if((RAD_HIP_FOUND OR RAD_CUDA_FOUND) AND EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/libgeneric/CMakeLists.txt)
  add_subdirectory(libgeneric)
endif()
if(RAD_CUDA_FOUND AND EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/libcuda/CMakeLists.txt)
  add_subdirectory(libcuda)
endif()
if(RAD_XPU_FOUND AND EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/libxpu/CMakeLists.txt)
  add_subdirectory(libxpu)
endif()
if(RAD_HIP_FOUND AND EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/libr4d/CMakeLists.txt)
  add_subdirectory(libr4d)
endif()
# libr3d: the RDNA3 kernel library, same shape as libr4d and same guard -- device code needs a HIP
# toolchain. It declares itself for `^gfx11` and returns without a target when the build's
# RAD_GPU_TARGETS holds no RDNA3, so a gfx12-only build of this tree does not produce it, and
# declines every machine without a gfx11 card (rad_plugin_open). A card with no kernel library of
# its own refuses device-only ops (docs/PLUGIN.md §10).
if(RAD_HIP_FOUND AND EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/libr3d/CMakeLists.txt)
  add_subdirectory(libr3d)
endif()
# libhalo: the Strix Halo (gfx1151) kernel library, built only when RAD_GPU_TARGETS names gfx1151.
# On a gfx1151 it is preferred over libr3d, which also serves the chip: with no --kernels list the
# loader takes libraries in file-name order (libhalo.so ahead of libr3d.so), the first library with
# a row for an op supplies it, and libhalo declines every machine without a gfx1151
# (rad_plugin_open), so other RDNA3 cards get libr3d alone.
if(RAD_HIP_FOUND AND EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/libhalo/CMakeLists.txt)
  add_subdirectory(libhalo)
endif()
# libgfx1030: full-coverage RDNA2 (gfx103x, `gfx10-3-generic`) kernel library ported from
# opengfx1030/radiance (DPP16 16x16x16 emulation, paged/dense attention, GDN, MoE, P2P/host AR,
# IQR-V4, quantise fusions). Sorts alphabetically ahead of libr2d so it takes priority on RDNA2
# while sharing libgeneric for hardware-neutral ops.
if(RAD_HIP_FOUND AND EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/libgfx1030/CMakeLists.txt)
  add_subdirectory(libgfx1030)
endif()
# libr2d: the RDNA2 (gfx103x, `gfx10-3-generic`) kernel library, built only when RAD_GPU_TARGETS
# names an RDNA2 target. RDNA2 has no matrix cores, so its rows are wave32 VALU kernels; every
# hardware-neutral op is libgeneric's, which the loader ranks right behind this library.
if(RAD_HIP_FOUND AND EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/libr2d/CMakeLists.txt)
  add_subdirectory(libr2d)
endif()
# libv20: Vega 20 / MI60 (gfx906, wave64) kernel library, built only when RAD_GPU_TARGETS names gfx906.
if(RAD_HIP_FOUND AND EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/libv20/CMakeLists.txt)
  add_subdirectory(libv20)
endif()
# libcdna: the AMD CDNA (gfx908, Instinct MI100) Wave64 kernel library.
if(RAD_HIP_FOUND AND EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/libcdna/CMakeLists.txt)
  add_subdirectory(libcdna)
endif()
# libavx: the production host kernels (x86 SIMD, dispatched by CPU feature), built on every x86-64.
# Not optional: host-placed ops need a kernel other than the oracle (rad_gate_reference_kernels
# refuses libref), and a table too large for the card, such as the n-gram embedding's gather, runs
# on the host every step. Also builds standalone without ROCm (`cmake -S libavx -B build-avx`).
if(CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|AMD64|amd64)$")
  add_subdirectory(libavx)
endif()
add_subdirectory(arch)
# spechub: the linear-MTP coupling kernels (--draft-coupling). Built by default; without the flag
# no op resolves to its rows.
add_subdirectory(plugin/spechub)
# glm: GLM-5.3-Flash's own fused kernels, ops only glm5next issues where a library declares them.
add_subdirectory(plugin/glm)
add_subdirectory(tools)
if(RAD_BUILD_TESTS)
  enable_testing()
  add_subdirectory(tests)
endif()

# ---------------------------------------------------------------- the installed package
# Install-only rules for `find_package(radiance)`; they do not affect the build tree.
#
# (a) The ABI headers, which include only each other and C standard headers. arch/common/ is
# installed by arch/CMakeLists.txt. Under include/radiance/ to avoid clashes in shared prefixes such
# as /usr; the include spelling is unchanged because the target's include path is radiance/ itself.
install(DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}/abi/
        DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}/radiance
        FILES_MATCHING PATTERN "*.h")

# (b) The ABI target as radiance::abi. It carries the include path, RAD_DEFAULT_HOME and RAD_HAVE_HIP,
# the flags a plugin must be compiled with to load in this engine.
install(TARGETS rad_abi EXPORT radianceTargets)
install(EXPORT radianceTargets
        NAMESPACE radiance::
        FILE radianceTargets.cmake
        DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/radiance)

# (c) The package config. Its version is the ABI version, read from the header: the loader requires
# an exact RAD_ABI_VERSION match (core/plugin/loader.cpp), which SameMajorVersion with the ABI as
# the major expresses to CMake.
file(STRINGS "${CMAKE_CURRENT_SOURCE_DIR}/abi/rad_abi.h" RAD_ABI_VERSION_LINE
     REGEX "^#define[ \t]+RAD_ABI_VERSION[ \t]")
string(REGEX MATCH "[0-9]+" RAD_ABI_VERSION "${RAD_ABI_VERSION_LINE}")
if(NOT RAD_ABI_VERSION)
  message(FATAL_ERROR
    "could not read RAD_ABI_VERSION out of abi/rad_abi.h; the package config cannot state the "
    "plugin compatibility it is built for without it.")
endif()

include(CMakePackageConfigHelpers)

# PATH_VARS, so the config resolves these relative to where the package is found, which keeps
# staged (DESTDIR) and relocated installs working.
set(RAD_HOME_RELDIR "${CMAKE_INSTALL_DATADIR}/radiance")
set(RAD_INCLUDE_RELDIR "${CMAKE_INSTALL_INCLUDEDIR}/radiance")
configure_package_config_file(
  ${CMAKE_CURRENT_SOURCE_DIR}/cmake/radiance-config.cmake.in
  ${CMAKE_CURRENT_BINARY_DIR}/radiance-config.cmake
  INSTALL_DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/radiance
  PATH_VARS RAD_INCLUDE_RELDIR RAD_HOME_RELDIR)
write_basic_package_version_file(
  ${CMAKE_CURRENT_BINARY_DIR}/radiance-config-version.cmake
  VERSION ${RAD_ABI_VERSION}.0.0
  COMPATIBILITY SameMajorVersion)

install(FILES
        ${CMAKE_CURRENT_BINARY_DIR}/radiance-config.cmake
        ${CMAKE_CURRENT_BINARY_DIR}/radiance-config-version.cmake
        # The config includes this exact file, so there is one copy for both builds.
        ${CMAKE_CURRENT_SOURCE_DIR}/cmake/RadAddPlugin.cmake
        DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/radiance)

# (d) License and notices. Apache-2.0 and the bundled components' licenses require them to travel
# with every copy, including images built from the install.
install(FILES LICENSE NOTICE DESTINATION ${CMAKE_INSTALL_DOCDIR})
install(FILES vendor/llama/LICENSE
        DESTINATION ${CMAKE_INSTALL_DOCDIR}/third_party RENAME llama.cpp.LICENSE)
install(FILES vendor/yyjson/LICENSE
        DESTINATION ${CMAKE_INSTALL_DOCDIR}/third_party RENAME yyjson.LICENSE)
install(FILES vendor/cpp-httplib/LICENSE
        DESTINATION ${CMAKE_INSTALL_DOCDIR}/third_party RENAME cpp-httplib.LICENSE)
install(FILES core/server/adapters/LICENSE.lfm
        DESTINATION ${CMAKE_INSTALL_DOCDIR}/third_party RENAME liquidai-d1.LICENSE)
install(FILES dashboard/THIRD-PARTY-LICENSES.txt
        DESTINATION ${CMAKE_INSTALL_DOCDIR}/third_party RENAME dashboard.LICENSES)
