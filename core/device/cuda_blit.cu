// SPDX-License-Identifier: Apache-2.0
/* cuda_blit.cu -- CUDA copy-convert and ranged-copy kernels for the CUDA device backend.
 *
 * Plain 1D/2D copies and fills use cudaMemcpyAsync / cudaMemcpy2DAsync / cudaMemsetAsync directly
 * in cuda.cpp. Only the two structured copies (rad_memcpy_2d_cvt_async and
 * rad_memcpy_ranges_async) run as kernels here, sharing core/device/cvt.h so rounding matches the
 * host and HIP backends bit for bit.
 */
#include <cuda_runtime.h>

#include <cstdint>

#include "cvt.h"
#include "device.h"

namespace {

constexpr int kThreads = 256;
constexpr uint64_t kMaxBlocks = 2048;
constexpr int kRangeWords = 16;

__global__ __launch_bounds__(kThreads) void cuda_copy_ranges(const uint4* __restrict__ src16,
                                                             uint4* __restrict__ dst16,
                                                             uint64_t n16,
                                                             unsigned prefix_blocks,
                                                             const RadCopyRange* __restrict__ r) {
    if (blockIdx.x < prefix_blocks) {
        const uint64_t stride = (uint64_t)prefix_blocks * kThreads;
        uint64_t i = (uint64_t)blockIdx.x * kThreads + threadIdx.x;
        for (; i + 3 * stride < n16; i += 4 * stride) {
            const uint4 a = src16[i], b = src16[i + stride], c = src16[i + 2 * stride],
                        d = src16[i + 3 * stride];
            dst16[i] = a;
            dst16[i + stride] = b;
            dst16[i + 2 * stride] = c;
            dst16[i + 3 * stride] = d;
        }
        for (; i < n16; i += stride) dst16[i] = src16[i];
        return;
    }
    const RadCopyRange g = r[blockIdx.x - prefix_blocks];
    const unsigned* s4 = (const unsigned*)((const char*)src16 + g.src);
    unsigned* d4 = (unsigned*)((char*)dst16 + g.dst);
    const int64_t n = g.bytes / 4;
    for (int64_t base = 0; base < n; base += (int64_t)kThreads * kRangeWords) {
        unsigned v[kRangeWords];
#pragma unroll
        for (int k = 0; k < kRangeWords; ++k) {
            const int64_t w = base + (int64_t)k * kThreads + threadIdx.x;
            v[k] = s4[w < n ? w : n - 1];
        }
#pragma unroll
        for (int k = 0; k < kRangeWords; ++k) {
            const int64_t w = base + (int64_t)k * kThreads + threadIdx.x;
            if (w < n) d4[w] = v[k];
        }
    }
}

template <bool F16>
__device__ inline unsigned cvt_narrow(unsigned f32_bits) {
    const float f = rad_cvt::real(f32_bits);
    return F16 ? rad_cvt::f32_to_f16_sat(f) : rad_cvt::f32_to_bf16(f);
}
template <bool F16>
__device__ inline unsigned cvt_widen(unsigned h) {
    const uint16_t x = (uint16_t)h;
    return rad_cvt::bits(F16 ? rad_cvt::f16_to_f32(x) : rad_cvt::bf16_to_f32(x));
}

template <bool F16>
__global__ __launch_bounds__(kThreads) void cuda_narrow2d8(const uint4* __restrict__ src,
                                                           uint4* __restrict__ dst,
                                                           uint64_t spitch16, uint64_t dpitch16,
                                                           uint64_t n8, uint64_t height) {
    const uint64_t cstride = (uint64_t)gridDim.x * kThreads;
    for (uint64_t r = blockIdx.y; r < height; r += gridDim.y) {
        const uint4* s = src + r * spitch16;
        uint4* d = dst + r * dpitch16;
        for (uint64_t c = (uint64_t)blockIdx.x * kThreads + threadIdx.x; c < n8; c += cstride) {
            const uint4 a = s[2 * c], b = s[2 * c + 1];
            uint4 o;
            o.x = cvt_narrow<F16>(a.x) | (cvt_narrow<F16>(a.y) << 16);
            o.y = cvt_narrow<F16>(a.z) | (cvt_narrow<F16>(a.w) << 16);
            o.z = cvt_narrow<F16>(b.x) | (cvt_narrow<F16>(b.y) << 16);
            o.w = cvt_narrow<F16>(b.z) | (cvt_narrow<F16>(b.w) << 16);
            d[c] = o;
        }
    }
}

template <bool F16>
__global__ __launch_bounds__(kThreads) void cuda_widen2d8(const uint4* __restrict__ src,
                                                          uint4* __restrict__ dst,
                                                          uint64_t spitch16, uint64_t dpitch16,
                                                          uint64_t n8, uint64_t height) {
    const uint64_t cstride = (uint64_t)gridDim.x * kThreads;
    for (uint64_t r = blockIdx.y; r < height; r += gridDim.y) {
        const uint4* s = src + r * spitch16;
        uint4* d = dst + r * dpitch16;
        for (uint64_t c = (uint64_t)blockIdx.x * kThreads + threadIdx.x; c < n8; c += cstride) {
            const uint4 v = s[c];
            uint4 a, b;
            a.x = cvt_widen<F16>(v.x & 0xffffu);
            a.y = cvt_widen<F16>(v.x >> 16);
            a.z = cvt_widen<F16>(v.y & 0xffffu);
            a.w = cvt_widen<F16>(v.y >> 16);
            b.x = cvt_widen<F16>(v.z & 0xffffu);
            b.y = cvt_widen<F16>(v.z >> 16);
            b.z = cvt_widen<F16>(v.w & 0xffffu);
            b.w = cvt_widen<F16>(v.w >> 16);
            d[2 * c] = a;
            d[2 * c + 1] = b;
        }
    }
}

template <bool NARROW, bool F16>
__global__ __launch_bounds__(kThreads) void cuda_cvt2d1(const unsigned char* __restrict__ src,
                                                        unsigned char* __restrict__ dst,
                                                        uint64_t spitch, uint64_t dpitch,
                                                        uint64_t n, uint64_t height) {
    const uint64_t cstride = (uint64_t)gridDim.x * kThreads;
    for (uint64_t r = blockIdx.y; r < height; r += gridDim.y) {
        const unsigned char* s = src + r * spitch;
        unsigned char* d = dst + r * dpitch;
        for (uint64_t c = (uint64_t)blockIdx.x * kThreads + threadIdx.x; c < n; c += cstride) {
            if (NARROW) ((uint16_t*)d)[c] = (uint16_t)cvt_narrow<F16>(((const unsigned*)s)[c]);
            else        ((unsigned*)d)[c] = cvt_widen<F16>(((const uint16_t*)s)[c]);
        }
    }
}

inline unsigned blocks_for(uint64_t n, uint64_t per_block, uint64_t cap = kMaxBlocks) {
    uint64_t b = (n + per_block - 1) / per_block;
    if (b < 1) b = 1;
    if (b > cap) b = cap;
    return (unsigned)b;
}

inline bool aligned16(uint64_t v) { return (v & 15u) == 0; }

template <bool NARROW, bool F16>
void launch_cvt2d(void* dst, uint64_t dpitch, const void* src, uint64_t spitch, uint64_t n,
                  uint64_t height, cudaStream_t s) {
    const unsigned by = (unsigned)(height < 65535 ? height : 65535);
    if (n % 8 == 0 &&
        aligned16((uint64_t)(uintptr_t)dst | (uint64_t)(uintptr_t)src | dpitch | spitch)) {
        const uint64_t n8 = n / 8;
        const dim3 grid(blocks_for(n8, kThreads), by);
        if (NARROW)
            cuda_narrow2d8<F16><<<grid, dim3(kThreads), 0, s>>>(
                (const uint4*)src, (uint4*)dst, spitch / 16, dpitch / 16, n8, height);
        else
            cuda_widen2d8<F16><<<grid, dim3(kThreads), 0, s>>>(
                (const uint4*)src, (uint4*)dst, spitch / 16, dpitch / 16, n8, height);
    } else {
        cuda_cvt2d1<NARROW, F16><<<dim3(blocks_for(n, kThreads), by), dim3(kThreads), 0, s>>>(
            (const unsigned char*)src, (unsigned char*)dst, spitch, dpitch, n, height);
    }
}

}  // namespace

extern "C" int rad_cuda_blit_cvt2d(void* dst, uint64_t dpitch, int dst_dtype, const void* src,
                                   uint64_t spitch, int src_dtype, uint64_t n, uint64_t height,
                                   void* stream) {
    if (n == 0 || height == 0) return 0;
    const cudaStream_t s = reinterpret_cast<cudaStream_t>(stream);
    const bool narrow = src_dtype == RAD_F32;
    const bool f16 = (narrow ? dst_dtype : src_dtype) == RAD_F16;
    if (narrow && f16) launch_cvt2d<true, true>(dst, dpitch, src, spitch, n, height, s);
    else if (narrow)   launch_cvt2d<true, false>(dst, dpitch, src, spitch, n, height, s);
    else if (f16)      launch_cvt2d<false, true>(dst, dpitch, src, spitch, n, height, s);
    else               launch_cvt2d<false, false>(dst, dpitch, src, spitch, n, height, s);
    return cudaPeekAtLastError() == cudaSuccess ? 0 : -1;
}

extern "C" int rad_cuda_blit_ranges(void* dst, const void* src, uint64_t prefix,
                                    const RadCopyRange* ranges, int n, void* stream) {
    const uint64_t n16 = prefix / 16;
    const unsigned pb = n16 ? blocks_for(n16, 4 * kThreads) : 0;
    if (pb == 0 && n == 0) return 0;
    cuda_copy_ranges<<<dim3(pb + (unsigned)n), dim3(kThreads), 0,
                       reinterpret_cast<cudaStream_t>(stream)>>>(
        (const uint4*)src, (uint4*)dst, n16, pb, ranges);
    return cudaPeekAtLastError() == cudaSuccess ? 0 : -1;
}

namespace {
__global__ __launch_bounds__(kThreads) void cuda_copy16_kernel(const uint4* __restrict__ src,
                                                               uint4* __restrict__ dst,
                                                               uint64_t n) {
    const uint64_t stride = (uint64_t)gridDim.x * kThreads;
    for (uint64_t i = (uint64_t)blockIdx.x * kThreads + threadIdx.x; i < n; i += stride)
        dst[i] = src[i];
}

__global__ __launch_bounds__(kThreads) void cuda_copy1_kernel(const unsigned char* __restrict__ src,
                                                              unsigned char* __restrict__ dst,
                                                              uint64_t n) {
    const uint64_t stride = (uint64_t)gridDim.x * kThreads;
    for (uint64_t i = (uint64_t)blockIdx.x * kThreads + threadIdx.x; i < n; i += stride)
        dst[i] = src[i];
}

__global__ __launch_bounds__(32) void cuda_gate_wait_kernel(volatile uint32_t* flag) {
    if (threadIdx.x == 0) {
        for (;;) {
            unsigned int v = 0u;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
            asm volatile("ld.acquire.sys.global.u32 %0, [%1];" : "=r"(v) : "l"(flag) : "memory");
            if (v != 0u) break;
            __nanosleep(64);
#else
            v = *flag;
            if (v != 0u) {
                __threadfence_system();
                break;
            }
#endif
        }
    }
    __syncthreads();
}
}  // namespace

extern "C" int rad_cuda_blit_copy(void* dst, const void* src, uint64_t bytes, void* stream) {
    if (bytes == 0) return 0;
    const cudaStream_t s = reinterpret_cast<cudaStream_t>(stream);
    if (aligned16((uint64_t)(uintptr_t)dst | (uint64_t)(uintptr_t)src | bytes)) {
        const uint64_t n = bytes / 16;
        cuda_copy16_kernel<<<dim3(blocks_for(n, 4 * kThreads, 256)), dim3(kThreads), 0, s>>>(
            (const uint4*)src, (uint4*)dst, n);
    } else {
        cuda_copy1_kernel<<<dim3(blocks_for(bytes, 4 * kThreads, 256)), dim3(kThreads), 0, s>>>(
            (const unsigned char*)src, (unsigned char*)dst, bytes);
    }
    return cudaPeekAtLastError() == cudaSuccess ? 0 : -1;
}

extern "C" int rad_cuda_gate_wait(volatile uint32_t* flag, void* stream) {
    cuda_gate_wait_kernel<<<dim3(1), dim3(32), 0, reinterpret_cast<cudaStream_t>(stream)>>>(flag);
    return cudaPeekAtLastError() == cudaSuccess ? 0 : -1;
}

namespace {
__global__ __launch_bounds__(32) void cuda_link_gate_add_kernel(unsigned long long* gate,
                                                                unsigned long long delta) {
    if (threadIdx.x == 0) {
        __threadfence_system();
        atomicAdd_system(gate, delta);
    }
}

__global__ __launch_bounds__(32) void cuda_link_yield_wait_kernel(const volatile uint64_t* gate) {
    if (threadIdx.x == 0) {
        /* Wait while the card's link hold word is odd (a collective owns the PCIe/NVLink).
         * Bounded spin avoids permanent hang if a peer faults. */
        for (unsigned iter = 0; iter < 10000000u; ++iter) {
            uint64_t v = 0ull;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
            asm volatile("ld.acquire.sys.global.u64 %0, [%1];" : "=l"(v) : "l"(gate) : "memory");
            if ((v & 1ull) == 0ull) break;
            __nanosleep(128);
#else
            v = *gate;
            if ((v & 1ull) == 0ull) {
                __threadfence_system();
                break;
            }
#endif
        }
    }
    __syncthreads();
}
}  // namespace

extern "C" int rad_cuda_link_gate_add(uint64_t* gate, int64_t delta, void* stream) {
    cuda_link_gate_add_kernel<<<dim3(1), dim3(32), 0, reinterpret_cast<cudaStream_t>(stream)>>>(
        reinterpret_cast<unsigned long long*>(gate), (unsigned long long)delta);
    return cudaPeekAtLastError() == cudaSuccess ? 0 : -1;
}

extern "C" int rad_cuda_link_yield_wait(const volatile uint64_t* gate, void* stream) {
    cuda_link_yield_wait_kernel<<<dim3(1), dim3(32), 0, reinterpret_cast<cudaStream_t>(stream)>>>(
        gate);
    return cudaPeekAtLastError() == cudaSuccess ? 0 : -1;
}
