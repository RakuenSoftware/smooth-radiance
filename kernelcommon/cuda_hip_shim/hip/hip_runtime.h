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

#include <atomic>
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
/* Opt-in dynamic shared memory > 48 KiB on Volta+ (sm_70+); Pascal (sm_60/61) caps at 48 KiB
 * and cleanly returns cudaErrorInvalidValue without leaking a sticky error. Lock-free per-(fn,dev)
 * cache avoids repeating cudaFuncSetAttribute on hot launches. */
static inline cudaError_t rad_cuda_ensure_smem(const void* fn, size_t shared) {
    if (shared <= 49152u) return cudaSuccess;
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0) {
        (void)cudaGetLastError();
        return cudaErrorInvalidDevice;
    }
    constexpr size_t kSlots = 256;
    struct SmemSlot {
        std::atomic<uintptr_t> key{0};
        std::atomic<int>       cap{0};
    };
    static SmemSlot tbl[kSlots]{};
    const uintptr_t k = (reinterpret_cast<uintptr_t>(fn) ^ (static_cast<uintptr_t>(dev + 1) * 0x9e3779b97f4a7c15ULL)) | 1ULL;
    const size_t base = (k ^ (k >> 16)) & (kSlots - 1);
    size_t slot = kSlots;
    for (size_t probe = 0; probe < 16; ++probe) {
        const size_t s = (base + probe) & (kSlots - 1);
        const uintptr_t cur = tbl[s].key.load(std::memory_order_acquire);
        if (cur == k) {
            const int cur_cap = tbl[s].cap.load(std::memory_order_acquire);
            if (cur_cap >= (int)shared) return cudaSuccess;
            if (cur_cap < 0) return cudaErrorInvalidValue;
            slot = s;
            break;
        }
        if (cur == 0) { slot = s; break; }
    }
    int max_optin = 49152;
    if (cudaDeviceGetAttribute(&max_optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev) != cudaSuccess) {
        (void)cudaGetLastError();
        max_optin = 49152;
    }
    if ((int)shared > max_optin) {
        if (slot < kSlots) {
            uintptr_t expected = 0;
            (void)tbl[slot].key.compare_exchange_strong(expected, k, std::memory_order_acq_rel);
            if (tbl[slot].key.load(std::memory_order_acquire) == k)
                tbl[slot].cap.store(-1, std::memory_order_release);
        }
        return cudaErrorInvalidValue;
    }
    cudaError_t err = cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)shared);
    if (err != cudaSuccess) {
        (void)cudaGetLastError();
        return err;
    }
    if (slot < kSlots) {
        uintptr_t expected = 0;
        (void)tbl[slot].key.compare_exchange_strong(expected, k, std::memory_order_acq_rel);
        if (tbl[slot].key.load(std::memory_order_acquire) == k) {
            int prev = tbl[slot].cap.load(std::memory_order_relaxed);
            while (prev >= 0 && prev < (int)shared &&
                   !tbl[slot].cap.compare_exchange_weak(prev, (int)shared, std::memory_order_release)) {}
        }
    }
    return cudaSuccess;
}

static inline hipError_t hipLaunchKernel(const void* fn, dim3 grid, dim3 block, void** args,
                                         size_t shared, hipStream_t s) {
    if (shared > 49152u) {
        cudaError_t e = rad_cuda_ensure_smem(fn, shared);
        if (e != cudaSuccess) return e;
    }
    return cudaLaunchKernel(fn, grid, block, args, shared, s);
}

/* ---- Launch macro ----
 * hipLaunchKernelGGL(kernel, grid, block, shared, stream, ...args)
 * Uses ##__VA_ARGS__ (supported by nvcc/GCC/Clang) so zero-argument kernels also compile. */
#define hipLaunchKernelGGL(kern, grid, block, shmem, stream, ...)                  \
    do {                                                                           \
        const size_t _rad_shm = (size_t)(shmem);                                   \
        if (_rad_shm <= 49152u ||                                                  \
            rad_cuda_ensure_smem((const void*)(kern), _rad_shm) == cudaSuccess) {  \
            (kern)<<<(grid), (block), _rad_shm, (stream)>>>(__VA_ARGS__);          \
        }                                                                          \
    } while (0)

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
