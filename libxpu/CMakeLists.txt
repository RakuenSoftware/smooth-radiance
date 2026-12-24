# libxpu -- Intel XPU (SYCL / Level Zero / oneMKL) kernel plugin.
#
# Built when RAD_XPU_FOUND is ON (icpx -fsycl). Targets portable SPIR-V (xpu_spir64) by default
# so one plugin runs on every Intel Gen12+ iGPU (UHD 770 / Iris Xe), Arc Alchemist (dg2),
# Meteor Lake (mtl), Arrow Lake (arl), Lunar Lake (lnl), Battlemage (bmg), and Data Center GPU
# Max (pvc), with optional AOT targets via RAD_XPU_TARGETS.

if(NOT RAD_XPU_FOUND)
  return()
endif()

set(_xpu_targets_list "")
foreach(_xt ${RAD_XPU_TARGETS})
  list(APPEND _xpu_targets_list "xpu_${_xt}")
endforeach()
if(NOT _xpu_targets_list)
  set(_xpu_targets_list "xpu_spir64")
endif()
list(REMOVE_DUPLICATES _xpu_targets_list)
string(JOIN " " _xpu_targets_str ${_xpu_targets_list})

set(_xpu_host_srcs
  xpu_rows.cpp
  xpu_ggml_layout.cpp
  ${CMAKE_SOURCE_DIR}/libquant/lq_ggml_planes.cpp
  ${CMAKE_SOURCE_DIR}/libquant/lq_ggml_dequant.cpp
  ${CMAKE_SOURCE_DIR}/libquant/lq_ggml_tables.cpp)

set(_xpu_sycl_srcs
  xpu_gemm.cpp
  xpu_attn.cpp
  xpu_elem.cpp
  xpu_quant_moe_gdn.cpp
  xpu_ggml.cpp
  xpu_sample.cpp
  xpu_xmx.cpp
  xpu_collectives.cpp)

set(_xpu_libs "")
if(RAD_XPU_MKL_FOUND)
  list(APPEND _xpu_libs ${RAD_MKL_SYCL_LIBS})
endif()
if(RAD_XPU_ONEDNN_FOUND)
  list(APPEND _xpu_libs ${RAD_ONEDNN_LIB})
endif()

rad_add_plugin(libxpu kernels
  SOURCES ${_xpu_host_srcs}
  XPU_SOURCES ${_xpu_sycl_srcs}
  XPU_TARGETS ${RAD_XPU_TARGETS}
  LIBS ${_xpu_libs}
  INCLUDES
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${CMAKE_SOURCE_DIR}/kernelcommon
    ${CMAKE_SOURCE_DIR}/libquant)

target_compile_definitions(libxpu PRIVATE
  XPU_BUILD_TARGETS="${_xpu_targets_str}"
  XPU_HAVE_GGML=1)

if(RAD_XPU_MKL_FOUND)
  target_compile_definitions(libxpu PRIVATE XPU_HAVE_ONEMKL=1)
  target_include_directories(libxpu SYSTEM PRIVATE ${RAD_MKL_INCLUDE})
endif()
if(RAD_XPU_ONEDNN_FOUND)
  target_compile_definitions(libxpu PRIVATE XPU_HAVE_ONEDNN=1)
  target_include_directories(libxpu SYSTEM PRIVATE ${RAD_ONEDNN_INCLUDE})
  get_filename_component(_rad_onednn_libdir "${RAD_ONEDNN_LIB}" DIRECTORY)
  set_property(TARGET libxpu APPEND PROPERTY INSTALL_RPATH "${_rad_onednn_libdir}")
endif()
