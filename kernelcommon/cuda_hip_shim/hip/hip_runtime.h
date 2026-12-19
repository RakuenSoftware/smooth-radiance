/* kernelcommon/cuda_hip_shim/hip/hip_runtime.h -- thin HIP-to-CUDA source-compatibility shim.
 *
 * Included ONLY when compiling shared GPU_SOURCES (such as libgeneric) under the CUDA backend
 * (RAD_CUDA_FOUND). Never on the include path during AMD HIP builds.
 *
 * Maps hardware-neutral HIP runtime types, launch macros, and 32-lane warp intrinsics directly
 * onto CUDA equivalents so shared kernel libraries maintain one source tree across AMD and
 * NVIDIA (and future GPU backends).
 */
#ifndef RAD_CUDA_HIP_SHIM_RUNTIME_H
#define RAD_CUDA_HIP_SHIM_RUNTIME_H

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <stdint.h>

/* ---- Runtime types and status codes ---- */
using hipError_t      = cudaError_t;
using hipStream_t     = cudaStream_t;
using hipEvent_t      = cudaEvent_t;
using hipDeviceProp_t = cudaDeviceProp;
using hipMemcpyKind   = cudaMemcpyKind;

static constexpr cudaError_t hipSuccess                  = cudaSuccess;
static constexpr cudaMemcpyKind hipMemcpyHostToDevice    = cudaMemcpyHostToDevice;
static constexpr cudaMemcpyKind hipMemcpyDeviceToHost    = cudaMemcpyDeviceToHost;
static constexpr cudaMemcpyKind hipMemcpyDeviceToDevice  = cudaMemcpyDeviceToDevice;
static constexpr cudaMemcpyKind hipMemcpyDefault         = cudaMemcpyDefault;

/* ---- Runtime API forwarders ---- */
static inline hipError_t hipGetLastError(void) { return cudaGetLastError(); }
static inline hipError_t hipPeekAtLastError(void) { return cudaPeekAtLastError(); }
static inline const char* hipGetErrorString(hipError_t e) { return cudaGetErrorString(e); }
static inline const char* hipGetErrorName(hipError_t e) { return cudaGetErrorName(e); }
static inline hipError_t hipGetDevice(int* d) { return cudaGetDevice(d); }
static inline hipError_t hipGetDeviceProperties(hipDeviceProp_t* p, int d) {
    return cudaGetDeviceProperties(p, d);
}
static inline hipError_t hipMemcpyAsync(void* dst, const void* src, size_t n, hipMemcpyKind k,
                                        hipStream_t s) {
    return cudaMemcpyAsync(dst, src, n, k, s);
}
static inline hipError_t hipMemcpy2DAsync(void* dst, size_t dpitch, const void* src, size_t spitch,
                                          size_t width, size_t height, hipMemcpyKind k,
                                          hipStream_t s) {
    return cudaMemcpy2DAsync(dst, dpitch, src, spitch, width, height, k, s);
}
static inline hipError_t hipMemsetAsync(void* dst, int v, size_t n, hipStream_t s) {
    return cudaMemsetAsync(dst, v, n, s);
}
static inline hipError_t hipLaunchKernel(const void* fn, dim3 grid, dim3 block, void** args,
                                         size_t shared, hipStream_t s) {
    return cudaLaunchKernel(fn, grid, block, args, shared, s);
}

/* ---- Launch macro ----
 * hipLaunchKernelGGL(kernel, grid, block, shared, stream, ...args)
 * Uses ##__VA_ARGS__ (supported by nvcc/GCC/Clang) so zero-argument kernels also compile. */
#define hipLaunchKernelGGL(kern, grid, block, shmem, stream, ...) \
    (kern)<<<(grid), (block), (shmem), (stream)>>>(__VA_ARGS__)

/* ---- BF16 / FP16 typedefs ---- */
using __hip_bfloat16  = __nv_bfloat16;
using __hip_bfloat162 = __nv_bfloat162;

/* ---- Device warp shuffles & ballot (32-lane full-warp equivalents) ---- */
#if defined(__CUDACC__)
template <typename T>
__device__ __forceinline__ T __shfl(T v, int srcLane, int width = 32) {
    return __shfl_sync(0xffffffffu, v, srcLane, width);
}
template <typename T>
__device__ __forceinline__ T __shfl_xor(T v, int laneMask, int width = 32) {
    return __shfl_xor_sync(0xffffffffu, v, laneMask, width);
}
template <typename T>
__device__ __forceinline__ T __shfl_up(T v, unsigned int delta, int width = 32) {
    return __shfl_up_sync(0xffffffffu, v, delta, width);
}
template <typename T>
__device__ __forceinline__ T __shfl_down(T v, unsigned int delta, int width = 32) {
    return __shfl_down_sync(0xffffffffu, v, delta, width);
}
#define __ballot(pred) __ballot_sync(0xffffffffu, (pred))
#define __any(pred)    __any_sync(0xffffffffu, (pred))
#define __all(pred)    __all_sync(0xffffffffu, (pred))

__device__ __forceinline__ int __builtin_amdgcn_readfirstlane(int v) {
    const unsigned int m = __activemask();
    return __shfl_sync(m, v, __ffs((int)m) - 1);
}
#endif /* __CUDACC__ */

#endif /* RAD_CUDA_HIP_SHIM_RUNTIME_H */
