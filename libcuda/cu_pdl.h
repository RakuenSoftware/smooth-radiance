// SPDX-License-Identifier: Apache-2.0
/* cu_pdl.h -- Blackwell / Hopper Programmatic Dependent Launch (PDL) & streaming load helpers.
 *
 * Adapted from Basalt's pdl.hpp (MIT). On sm_90+ (Hopper/Blackwell) with CUDA 12.3+, kernels
 * launched via cu_launch_pdl() run with cudaLaunchAttributeProgrammaticStreamSerialization=1:
 *   - Constant data (e.g. first weight superblock) may be loaded BEFORE cu_pdl_wait().
 *   - cu_pdl_wait() blocks until all preceding kernels on the stream complete their writes.
 *   - cu_pdl_launch_dependents() signals the GPU scheduler to launch the next dependent kernel
 *     as soon as all CTAs reach it (typically right before final output stores), overlapping
 *     kernel drain tails and cold-start DRAM weight loads across the entire CUDA Graph.
 *
 * On pre-sm_90 GPUs or CUDA < 12.3, cu_pdl_wait() / cu_pdl_launch_dependents() compile to
 * no-ops and cu_launch_pdl() falls back to a standard <<<>>> launch with zero overhead.
 * Runtime opt-out: RADIANCE_CUDA_PDL=0.
 */
#ifndef CU_PDL_H
#define CU_PDL_H

#include <cuda_runtime.h>
#include <stdint.h>
#include <cstdlib>

#if defined(CUDART_VERSION) && CUDART_VERSION >= 12030
#  define CU_PDL_LAUNCH 1
#  include <map>
#  include <mutex>
#  include <utility>
#endif

namespace cu {

__device__ __forceinline__ void pdl_wait() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile("griddepcontrol.wait;" ::: "memory");
#endif
}

__device__ __forceinline__ void pdl_launch_dependents() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif
}

/* Streaming (evict-first) 128-bit weight load: avoids thrashing L2 with read-once GEMV weights. */
__device__ __forceinline__ uint4 ld_cs_u4(const void* p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    uint4 v;
    asm("ld.global.cs.v4.u32 {%0, %1, %2, %3}, [%4];"
        : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
        : "l"(p));
    return v;
#else
    return *reinterpret_cast<const uint4*>(p);
#endif
}

__device__ __forceinline__ uint32_t ld_cs_u32(const void* p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    uint32_t v;
    asm("ld.global.cs.u32 %0, [%1];" : "=r"(v) : "l"(p));
    return v;
#else
    return *reinterpret_cast<const uint32_t*>(p);
#endif
}

inline bool pdl_enabled() {
    static const bool on = [] {
        const char* e = std::getenv("RADIANCE_CUDA_PDL");
        return !(e && e[0] == '0' && e[1] == '\0');
    }();
    return on;
}

#if defined(CU_PDL_LAUNCH)
inline bool pdl_kernel_ok(const void* func) {
    if (!pdl_enabled()) return false;
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) {
        (void)cudaGetLastError();
        return false;
    }
    static std::mutex mu;
    static std::map<std::pair<const void*, int>, bool> cache;
    std::lock_guard<std::mutex> lock(mu);
    const auto key = std::make_pair(func, dev);
    const auto it = cache.find(key);
    if (it != cache.end()) return it->second;
    int major = 0;
    bool ok = cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess &&
              major >= 9;
    if (ok) {
        cudaFuncAttributes fa{};
        if (cudaFuncGetAttributes(&fa, func) != cudaSuccess) {
            (void)cudaGetLastError();
            ok = false;
        } else {
            ok = (fa.ptxVersion >= 90 && fa.binaryVersion >= 90);
        }
    }
    cache[key] = ok;
    return ok;
}
#endif

template <typename... KArgs, typename... Args>
inline void launch_pdl(void (*kernel)(KArgs...), dim3 grid, dim3 block, size_t smem,
                       cudaStream_t stream, Args... args) {
#if defined(CU_PDL_LAUNCH)
    if (pdl_kernel_ok((const void*)kernel)) {
        cudaLaunchAttribute attr[1];
        attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
        attr[0].val.programmaticStreamSerializationAllowed = 1;
        cudaLaunchConfig_t cfg{};
        cfg.gridDim = grid;
        cfg.blockDim = block;
        cfg.dynamicSmemBytes = smem;
        cfg.stream = stream;
        cfg.attrs = attr;
        cfg.numAttrs = 1;
        (void)cudaLaunchKernelEx(&cfg, kernel, args...);
        return;
    }
#endif
    kernel<<<grid, block, smem, stream>>>(args...);
}

}  // namespace cu

#endif /* CU_PDL_H */
