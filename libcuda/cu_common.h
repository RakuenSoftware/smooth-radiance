// SPDX-License-Identifier: Apache-2.0
/* cu_common.h -- CUDA device primitives shared across libcuda kernels (sm_80+ and Blackwell sm_120+).
 *
 * Numeric contract: IEEE FP32 accumulation with RTNE bf16/fp16/fp8 conversions matching libref
 * and abi/rad_plugin.h. Warp width is 32 on all NVIDIA architectures.
 */
#ifndef CU_COMMON_H
#define CU_COMMON_H

#include <cuda_bf16.h>
#include <atomic>
#include <cstdlib>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <stdint.h>

namespace cu {

constexpr int kWave = 32;

__device__ __forceinline__ float bf16_to_f32(uint16_t b) {
    return __uint_as_float((uint32_t)b << 16);
}

__device__ __forceinline__ uint16_t f32_to_bf16(float f) {
    uint32_t u = __float_as_uint(f);
    if ((u & 0x7fffffffu) > 0x7f800000u) return (uint16_t)((u >> 16) | 0x0040u);
    u += 0x7fffu + ((u >> 16) & 1u);
    return (uint16_t)(u >> 16);
}

__device__ __forceinline__ float f16_to_f32(uint16_t h) {
    return __half2float(__ushort_as_half(h));
}

__device__ __forceinline__ uint16_t f32_to_f16(float f) {
    return __half_as_ushort(__float2half_rn(f));
}

/* Exact OCP E4M3-fn <-> f32 matching abi/rad_plugin.h bit-for-bit across all 256 codes. */
__device__ __forceinline__ float e4m3_to_f32(uint32_t b) {
    const uint32_t em = b & 0x7fu;
    const float nrm = __uint_as_float((em + (120u << 3)) << 20);
    const float sub = (float)em * 0x1p-9f;
    uint32_t u = __float_as_uint(em < 8u ? sub : nrm);
    u = em == 0x7fu ? 0x7fc00000u : u;
    return __uint_as_float(u | ((b & 0x80u) << 24));
}

__device__ __forceinline__ uint32_t f32_to_e4m3(float f) {
    const uint32_t u = __float_as_uint(f);
    const uint32_t s = (u >> 24) & 0x80u;
    const uint32_t a = u & 0x7fffffffu;
    if (a > 0x7f800000u) return s | 0x7fu;
    if (a >= 0x43e00000u) return s | 0x7eu;
    const int e = (int)(a >> 23) - 127;
    uint32_t m = a & 0x7fffffu;
    if (e < -10) return s;
    if (e < -6) {
        const int sh = -6 - e + 20;
        m |= 0x800000u;
        const uint32_t lo = m & ((1u << sh) - 1u);
        uint32_t q = m >> sh;
        const uint32_t half = 1u << (sh - 1);
        if (lo > half || (lo == half && (q & 1u))) ++q;
        return s | q;
    }
    uint32_t q = m >> 20;
    const uint32_t lo = m & 0xfffffu;
    if (lo > 0x80000u || (lo == 0x80000u && (q & 1u))) ++q;
    int ee = e + 7;
    if (q == 0x8u) { q = 0; ++ee; }
    if (ee > 15 || (ee == 15 && q >= 7u)) return s | 0x7eu;
    return s | ((uint32_t)ee << 3) | q;
}

/* OCP MXFP4 E2M1 nibble -> f32 (exact). */
__device__ __forceinline__ float e2m1_to_f32(uint32_t nib) {
    static constexpr float kLut[16] = {
         0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
        -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f,
    };
    return kLut[nib & 0xfu];
}

__device__ __forceinline__ float ue8m0_to_f32(uint8_t e) {
    if (e == 255u) return __uint_as_float(0x7fc00000u);
    if (e == 0u) return 0x1p-127f;
    return __uint_as_float((uint32_t)e << 23);
}

/* Warp-32 / sub-warp butterfly reductions with exact per-group sync mask (required on sm_70+ ITS). */
template <int N>
__device__ __forceinline__ unsigned subwarp_mask() {
    static_assert(N >= 1 && N <= 32 && (N & (N - 1)) == 0);
    if constexpr (N == 32) {
        return 0xffffffffu;
    } else {
        const unsigned lane = (unsigned)(threadIdx.x & 31u);
        return ((1u << N) - 1u) << (lane & ~(unsigned)(N - 1));
    }
}

template <int N>
__device__ __forceinline__ float xor_sum(float v) {
    static_assert(N >= 1 && N <= 32 && (N & (N - 1)) == 0);
    const unsigned mask = subwarp_mask<N>();
    if constexpr (N >= 2)  v += __shfl_xor_sync(mask, v, 1, N);
    if constexpr (N >= 4)  v += __shfl_xor_sync(mask, v, 2, N);
    if constexpr (N >= 8)  v += __shfl_xor_sync(mask, v, 4, N);
    if constexpr (N >= 16) v += __shfl_xor_sync(mask, v, 8, N);
    if constexpr (N >= 32) v += __shfl_xor_sync(mask, v, 16, N);
    return v;
}

template <int N>
__device__ __forceinline__ float xor_max(float v) {
    static_assert(N >= 1 && N <= 32 && (N & (N - 1)) == 0);
    const unsigned mask = subwarp_mask<N>();
    if constexpr (N >= 2)  v = fmaxf(v, __shfl_xor_sync(mask, v, 1, N));
    if constexpr (N >= 4)  v = fmaxf(v, __shfl_xor_sync(mask, v, 2, N));
    if constexpr (N >= 8)  v = fmaxf(v, __shfl_xor_sync(mask, v, 4, N));
    if constexpr (N >= 16) v = fmaxf(v, __shfl_xor_sync(mask, v, 8, N));
    if constexpr (N >= 32) v = fmaxf(v, __shfl_xor_sync(mask, v, 16, N));
    return v;
}

template <int N>
__device__ __forceinline__ int32_t xor_sum_i32(int32_t v) {
    static_assert(N >= 1 && N <= 32 && (N & (N - 1)) == 0);
    const unsigned mask = subwarp_mask<N>();
    if constexpr (N >= 2)  v += __shfl_xor_sync(mask, v, 1, N);
    if constexpr (N >= 4)  v += __shfl_xor_sync(mask, v, 2, N);
    if constexpr (N >= 8)  v += __shfl_xor_sync(mask, v, 4, N);
    if constexpr (N >= 16) v += __shfl_xor_sync(mask, v, 8, N);
    if constexpr (N >= 32) v += __shfl_xor_sync(mask, v, 16, N);
    return v;
}

__device__ __forceinline__ float wave_sum(float v) { return xor_sum<32>(v); }
__device__ __forceinline__ float wave_max(float v) { return xor_max<32>(v); }

/* 32-point in-register FWHT (unnormalized; caller multiplies by 1/sqrt(128) or 1/sqrt(32)). */
__device__ __forceinline__ void fwht32_inplace(float& x, int lane) {
    float y;
    y = __shfl_xor_sync(0xffffffffu, x, 1, 32);  x = (lane & 1)  ? (y - x) : (x + y);
    y = __shfl_xor_sync(0xffffffffu, x, 2, 32);  x = (lane & 2)  ? (y - x) : (x + y);
    y = __shfl_xor_sync(0xffffffffu, x, 4, 32);  x = (lane & 4)  ? (y - x) : (x + y);
    y = __shfl_xor_sync(0xffffffffu, x, 8, 32);  x = (lane & 8)  ? (y - x) : (x + y);
    y = __shfl_xor_sync(0xffffffffu, x, 16, 32); x = (lane & 16) ? (y - x) : (x + y);
}

/* 128-point unnormalized FWHT across 32 lanes (4 elements per lane).
 * Matches abi/rad_plugin.h rad_fwht128 / libref's FWHT128 exact butterfly order:
 * strides 1, 2 inside a lane's 4 registers, strides 4..64 across lanes via warp shuffles.
 * Note: unnormalized because weight scales (i8a8h) carry the 1/128 factor. */
__device__ __forceinline__ void fwht128_lane4(float v[4], int lane) {
    /* 4-point local butterfly: indices (0,1,2,3) -> stride 1 then stride 2. */
    float a0 = v[0] + v[1], a1 = v[0] - v[1];
    float a2 = v[2] + v[3], a3 = v[2] - v[3];
    v[0] = a0 + a2;
    v[1] = a1 + a3;
    v[2] = a0 - a2;
    v[3] = a1 - a3;
    /* 32-lane butterfly across lanes (strides 4, 8, 16, 32, 64). */
#pragma unroll
    for (int k = 0; k < 4; ++k) fwht32_inplace(v[k], lane);
}

__device__ __forceinline__ int dp4a(int a, int b, int c) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 610
    return __dp4a(a, b, c);
#else
    return c + (int)(int8_t)(a) * (int)(int8_t)(b) +
           (int)(int8_t)(a >> 8) * (int)(int8_t)(b >> 8) +
           (int)(int8_t)(a >> 16) * (int)(int8_t)(b >> 16) +
           (int)(int8_t)(a >> 24) * (int)(int8_t)(b >> 24);
#endif
}

inline int device_index() {
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) {
        (void)cudaGetLastError();
        return 0;
    }
    return (dev >= 0 && dev < 64) ? dev : 0;
}

/* Runtime SM compute capability (major * 10 + minor, e.g. 120 for RTX 5080, 89 for Ada, 80 for A100).
 * Cached per device; honors optional RAD_CUDA_FORCE_CC (clamped <= actual_cc) for cross-tier validation. */
inline int device_cc() {
    static std::atomic<int> cached[64]{};
    const int dev = device_index();
    int v = cached[dev].load(std::memory_order_relaxed);
    if (v != 0) return v > 0 ? v : 0;
    int maj = 0, min = 0;
    if (cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess ||
        cudaDeviceGetAttribute(&min, cudaDevAttrComputeCapabilityMinor, dev) != cudaSuccess) {
        (void)cudaGetLastError();
        cached[dev].store(-1, std::memory_order_relaxed);
        return 0;
    }
    int cc = maj * 10 + min;
    if (const char* env = std::getenv("RAD_CUDA_FORCE_CC")) {
        const int forced = std::atoi(env);
        if (forced > 0 && forced < cc) cc = forced;
    }
    cached[dev].store(cc > 0 ? cc : -1, std::memory_order_relaxed);
    return cc;
}

/* Block size implied by a scale grid of `blocks` pieces over `ext` elements, matching
 * abi/rad_host_common.h rad_host::grid_block() bit-for-bit (e.g. ext=576, blocks=5 -> 128). */
inline int64_t grid_block(int64_t ext, int64_t blocks) {
    if (ext <= 0) return 1;
    if (blocks <= 1) return ext;
    const int64_t lo = (ext + blocks - 1) / blocks;
    int64_t b = 1;
    while (b < lo) b <<= 1;
    return (ext + b - 1) / b == blocks ? b : lo;
}

/* Lock-free per-(func, dev) cache verifying that `func` has a runnable cubin/PTX image on the
 * current CUDA device with ptxVersion >= min_ptx (0 = any runnable image). Prevents silent
 * no-op launches when a build omits an SM tier and JIT-runs lower PTX on a newer GPU. */
inline bool kernel_ptx_ok(const void* func, int min_ptx = 0) {
    if (!func) return false;
    const int dev = device_index();
    constexpr size_t kSlots = 512;
    struct Entry {
        std::atomic<uintptr_t> key{0};
        std::atomic<int>       ptx{0};  /* >0: ptxVersion; -1: unavailable */
    };
    static Entry tbl[kSlots]{};
    const uintptr_t k = (reinterpret_cast<uintptr_t>(func) ^ (static_cast<uintptr_t>(dev + 1) * 0x9e3779b97f4a7c15ULL)) | 1ULL;
    size_t idx = (k ^ (k >> 16)) & (kSlots - 1);
    for (size_t probe = 0; probe < 16; ++probe) {
        const size_t s = (idx + probe) & (kSlots - 1);
        const uintptr_t cur = tbl[s].key.load(std::memory_order_acquire);
        if (cur == k) {
            const int p = tbl[s].ptx.load(std::memory_order_acquire);
            if (p != 0) return p > 0 && p >= min_ptx;
        } else if (cur == 0) {
            cudaFuncAttributes fa{};
            int p = -1;
            if (cudaFuncGetAttributes(&fa, func) == cudaSuccess) {
                p = (fa.ptxVersion > 0) ? fa.ptxVersion : 1;
            } else {
                (void)cudaGetLastError();
            }
            uintptr_t expected = 0;
            if (tbl[s].key.compare_exchange_strong(expected, k, std::memory_order_acq_rel)) {
                tbl[s].ptx.store(p, std::memory_order_release);
            }
            return p > 0 && p >= min_ptx;
        }
    }
    cudaFuncAttributes fa{};
    if (cudaFuncGetAttributes(&fa, func) != cudaSuccess) {
        (void)cudaGetLastError();
        return false;
    }
    return fa.ptxVersion >= min_ptx;
}

/* Cached SM count per device (e.g. 28 on RTX 4060, 84 on RTX 5080, 128 on RTX 4090). */
inline int device_sms() {
    static std::atomic<int> cached[64]{};
    const int dev = device_index();
    int v = cached[dev].load(std::memory_order_relaxed);
    if (v > 0) return v;
    int sms = 0;
    if (cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev) != cudaSuccess || sms <= 0) {
        (void)cudaGetLastError();
        sms = 64;
    }
    cached[dev].store(sms, std::memory_order_relaxed);
    return sms;
}

}  // namespace cu

#endif /* CU_COMMON_H */
