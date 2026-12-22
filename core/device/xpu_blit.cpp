// SPDX-License-Identifier: Apache-2.0
/* core/device/xpu_blit.cpp -- SYCL copy-convert, strided 2D copy, and ranged-copy kernels
 * for the Intel XPU device backend. Shares core/device/cvt.h so rounding matches host/HIP/CUDA
 * bit for bit. */
#if defined(RAD_HAVE_XPU) && RAD_HAVE_XPU

#include <sycl/sycl.hpp>

#include <cstdint>

#include "cvt.h"
#include "device.h"

namespace {

template <bool F16>
inline uint16_t xpu_cvt_narrow(uint32_t f32_bits) {
    const float f = rad_cvt::real(f32_bits);
    return F16 ? rad_cvt::f32_to_f16_sat(f) : rad_cvt::f32_to_bf16(f);
}

template <bool F16>
inline uint32_t xpu_cvt_widen(uint16_t h) {
    return rad_cvt::bits(F16 ? rad_cvt::f16_to_f32(h) : rad_cvt::bf16_to_f32(h));
}

template <bool NARROW, bool F16>
int launch_xpu_cvt2d(void* dst, uint64_t dpitch, const void* src, uint64_t spitch, uint64_t n,
                     uint64_t height, sycl::queue& q) {
    const uint64_t total = n * height;
    if (total == 0) return 0;
    auto* d_ptr = reinterpret_cast<uint8_t*>(dst);
    const auto* s_ptr = reinterpret_cast<const uint8_t*>(src);
    try {
        q.parallel_for(sycl::range<1>((size_t)total), [=](sycl::id<1> idx) {
            const uint64_t i = (uint64_t)idx[0];
            const uint64_t r = i / n;
            const uint64_t c = i - r * n;
            const uint8_t* s = s_ptr + r * spitch;
            uint8_t* d = d_ptr + r * dpitch;
            if constexpr (NARROW) {
                reinterpret_cast<uint16_t*>(d)[c] =
                    xpu_cvt_narrow<F16>(reinterpret_cast<const uint32_t*>(s)[c]);
            } else {
                reinterpret_cast<uint32_t*>(d)[c] =
                    xpu_cvt_widen<F16>(reinterpret_cast<const uint16_t*>(s)[c]);
            }
        });
        return 0;
    } catch (...) {
        return -1;
    }
}

}  // namespace

extern "C" int rad_xpu_blit_cvt2d(void* dst, uint64_t dpitch, int dst_dtype, const void* src,
                                  uint64_t spitch, int src_dtype, uint64_t n, uint64_t height,
                                  void* stream) {
    if (n == 0 || height == 0) return 0;
    auto* q = reinterpret_cast<sycl::queue*>(stream);
    if (!q) return -1;
    const bool narrow = (src_dtype == RAD_F32);
    const bool f16 = ((narrow ? dst_dtype : src_dtype) == RAD_F16);
    if (narrow && f16) return launch_xpu_cvt2d<true, true>(dst, dpitch, src, spitch, n, height, *q);
    if (narrow)        return launch_xpu_cvt2d<true, false>(dst, dpitch, src, spitch, n, height, *q);
    if (f16)           return launch_xpu_cvt2d<false, true>(dst, dpitch, src, spitch, n, height, *q);
    return launch_xpu_cvt2d<false, false>(dst, dpitch, src, spitch, n, height, *q);
}

extern "C" int rad_xpu_blit_copy2d(void* dst, uint64_t dpitch, const void* src, uint64_t spitch,
                                   uint64_t width, uint64_t height, void* stream) {
    if (width == 0 || height == 0) return 0;
    auto* q = reinterpret_cast<sycl::queue*>(stream);
    if (!q) return -1;
    auto* d_ptr = reinterpret_cast<uint8_t*>(dst);
    const auto* s_ptr = reinterpret_cast<const uint8_t*>(src);
    try {
        if (((uintptr_t)dst & 3u) == 0 && ((uintptr_t)src & 3u) == 0 &&
            (dpitch & 3u) == 0 && (spitch & 3u) == 0 && (width & 3u) == 0) {
            const uint64_t w4 = width / 4;
            const uint64_t dp4 = dpitch / 4;
            const uint64_t sp4 = spitch / 4;
            auto* d4 = reinterpret_cast<uint32_t*>(dst);
            const auto* s4 = reinterpret_cast<const uint32_t*>(src);
            q->parallel_for(sycl::range<1>((size_t)(w4 * height)), [=](sycl::id<1> idx) {
                const uint64_t i = (uint64_t)idx[0];
                const uint64_t r = i / w4;
                const uint64_t c = i - r * w4;
                d4[r * dp4 + c] = s4[r * sp4 + c];
            });
        } else {
            q->parallel_for(sycl::range<1>((size_t)(width * height)), [=](sycl::id<1> idx) {
                const uint64_t i = (uint64_t)idx[0];
                const uint64_t r = i / width;
                const uint64_t c = i - r * width;
                d_ptr[r * dpitch + c] = s_ptr[r * spitch + c];
            });
        }
        return 0;
    } catch (...) {
        return -1;
    }
}

extern "C" int rad_xpu_blit_ranges(void* dst, const void* src, uint64_t prefix,
                                   const RadCopyRange* ranges, int n, void* stream) {
    auto* q = reinterpret_cast<sycl::queue*>(stream);
    if (!q) return -1;
    try {
        if (prefix > 0) q->memcpy(dst, src, (size_t)prefix);
        if (n > 0 && ranges) {
            auto* d_base = reinterpret_cast<uint8_t*>(dst);
            const auto* s_base = reinterpret_cast<const uint8_t*>(src);
            /* ranges is device/USM-host memory; run one work-group per range in parallel. */
            constexpr size_t kWg = 128;
            q->parallel_for(sycl::nd_range<1>((size_t)n * kWg, kWg), [=](sycl::nd_item<1> it) {
                const int gidx = (int)it.get_group_linear_id();
                const size_t lid = it.get_local_linear_id();
                const RadCopyRange g = ranges[gidx];
                const uint8_t* sb = s_base + g.src;
                uint8_t* db = d_base + g.dst;
                const int64_t bytes = g.bytes;
                if (((uintptr_t)sb & 3u) == 0 && ((uintptr_t)db & 3u) == 0 && (bytes & 3) == 0) {
                    const int64_t nw = bytes / 4;
                    const auto* s4 = reinterpret_cast<const uint32_t*>(sb);
                    auto* d4 = reinterpret_cast<uint32_t*>(db);
                    for (int64_t i = (int64_t)lid; i < nw; i += (int64_t)kWg) d4[i] = s4[i];
                } else {
                    for (int64_t i = (int64_t)lid; i < bytes; i += (int64_t)kWg) db[i] = sb[i];
                }
            });
        }
        return 0;
    } catch (...) {
        return -1;
    }
}

extern "C" int rad_xpu_gate_wait(volatile uint32_t* flag, void* stream) {
    auto* q = reinterpret_cast<sycl::queue*>(stream);
    if (!q || !flag) return -1;
    uint32_t* p = const_cast<uint32_t*>(flag);
    try {
        q->single_task([=]() {
            sycl::atomic_ref<uint32_t, sycl::memory_order::relaxed, sycl::memory_scope::system,
                             sycl::access::address_space::global_space>
                a(*p);
            while (a.load(sycl::memory_order::acquire) == 0u) {
            }
        });
        return 0;
    } catch (...) {
        return -1;
    }
}

extern "C" int rad_xpu_blit_copy(void* dst, const void* src, uint64_t bytes, void* stream) {
    auto* q = reinterpret_cast<sycl::queue*>(stream);
    if (!q || !dst || !src) return -1;
    if (bytes == 0) return 0;
    try {
        if (((uintptr_t)dst & 3u) == 0 && ((uintptr_t)src & 3u) == 0 && (bytes & 3u) == 0) {
            const uint64_t nw = bytes / 4;
            auto* d4 = reinterpret_cast<uint32_t*>(dst);
            const auto* s4 = reinterpret_cast<const uint32_t*>(src);
            q->parallel_for(sycl::range<1>((size_t)nw), [=](sycl::id<1> idx) {
                d4[idx[0]] = s4[idx[0]];
            });
        } else {
            auto* d1 = reinterpret_cast<uint8_t*>(dst);
            const auto* s1 = reinterpret_cast<const uint8_t*>(src);
            q->parallel_for(sycl::range<1>((size_t)bytes), [=](sycl::id<1> idx) {
                d1[idx[0]] = s1[idx[0]];
            });
        }
        return 0;
    } catch (...) {
        return -1;
    }
}

#endif /* RAD_HAVE_XPU */
