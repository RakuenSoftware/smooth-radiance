// SPDX-License-Identifier: Apache-2.0
/* libxpu/xpu_vllm_infra.h -- Intel XPU SYCL kernel launch, vectorization, hardware
 * introspection, and Xe micro-architecture primitives.
 *
 * Adapted from vllm-project/vllm-xpu-kernels (Apache-2.0):
 *   - csrc/sycl_launch.h (handler-free sycl_ext_oneapi_enqueue_functions::nd_launch)
 *   - csrc/quantization/utils.h (vec_n_t, PackedBytes<N>, fused_quant_block_size)
 *   - csrc/utils.h (Xe architecture / LLC / EU / SLM cached queries)
 *   - csrc/moe/moe_topk_funcs.h (2x32-bit sub-group reduction avoiding Xe 64-bit SG hang)
 *   - csrc/quantization/fp4/mxfp4_quant.hpp (branchless FP4 E2M1 + pow2_ceil_scale)
 *
 * Modified for smooth-radiance: pure C++20/SYCL with zero PyTorch/ATen dependency. */
#pragma once

#include <sycl/sycl.hpp>

#include <algorithm>
#include <array>
#include <atomic>
#include <cstdint>
#include <type_traits>
#include <utility>

namespace xpu {

namespace syclext = sycl::ext::oneapi;
namespace syclexp = sycl::ext::oneapi::experimental;

/* ================================================================== handler-free SYCL launch
 * Adapted from vllm-project/vllm-xpu-kernels csrc/sycl_launch.h.
 * Routes non-SLM kernels through sycl_ext_oneapi_enqueue_functions (nd_launch / parallel_for)
 * to eliminate command-group handler allocation overhead on decode-sized dispatches. */

#if !defined(RAD_XPU_USE_ENQUEUE_FUNCTIONS)
#  if defined(SYCL_EXT_ONEAPI_ENQUEUE_FUNCTIONS)
#    define RAD_XPU_USE_ENQUEUE_FUNCTIONS 1
#  else
#    define RAD_XPU_USE_ENQUEUE_FUNCTIONS 0
#  endif
#endif

struct SyclKernelNeedsHandler {};

namespace detail {

template <typename T>
inline constexpr bool needs_handler_v =
    std::is_base_of_v<SyclKernelNeedsHandler, std::decay_t<T>>;

template <typename T>
struct is_nd_range : std::false_type {};

template <int Dims>
struct is_nd_range<sycl::nd_range<Dims>> : std::true_type {};

template <typename KernelName, typename RangeT, typename KernelT>
inline void launch_impl(sycl::queue& queue, const RangeT& range, KernelT kernel) {
    constexpr bool named = !std::is_void_v<KernelName>;
#if RAD_XPU_USE_ENQUEUE_FUNCTIONS
    if constexpr (!needs_handler_v<KernelT>) {
        if constexpr (is_nd_range<RangeT>::value) {
            if constexpr (named) syclexp::nd_launch<KernelName>(queue, range, kernel);
            else                 syclexp::nd_launch(queue, range, kernel);
        } else {
            if constexpr (named) syclexp::parallel_for<KernelName>(queue, range, kernel);
            else                 syclexp::parallel_for(queue, range, kernel);
        }
        return;
    }
#endif
    queue.submit([&](sycl::handler& cgh) {
        if constexpr (needs_handler_v<KernelT>) kernel.sycl_ker_config_convention(cgh);
        if constexpr (named) cgh.parallel_for<KernelName>(range, kernel);
        else                 cgh.parallel_for(range, kernel);
    });
}

}  // namespace detail

template <typename KernelName = void, typename RangeT, typename KernelT>
inline void sycl_submit(sycl::queue& queue, const RangeT& range, const KernelT& kernel) {
    detail::launch_impl<KernelName>(queue, range, kernel);
}

template <typename KernelName = void, typename KernelT>
inline void sycl_submit_1d(sycl::queue& queue, size_t global, size_t local, const KernelT& kernel) {
    detail::launch_impl<KernelName>(
        queue, sycl::nd_range<1>(sycl::range<1>(global), sycl::range<1>(local)), kernel);
}

/* ================================================================== cached device introspection
 * Queries device hardware geometry once per queue/device for zero-cost host dispatch. */

struct XpuDevCaps {
    int64_t llc_bytes = 0;
    int64_t slm_bytes = 65536;
    int     eu_count = 16;
    int     max_wg_size = 512;
    int     max_sub_groups = 32;
    int     simd32_wg_cap = 512;
    bool    has_sg32 = true;
    bool    has_xmx = false;      /* Intel XMX / DPAS joint_matrix (Arc Alchemist, PVC, Xe2, Xe3) */
    bool    is_xe2_plus = false;
};

inline XpuDevCaps query_caps_uncached(const sycl::device& dev) {
    XpuDevCaps c{};
    try {
        c.llc_bytes = (int64_t)dev.get_info<sycl::info::device::global_mem_cache_size>();
        c.slm_bytes = (int64_t)dev.get_info<sycl::info::device::local_mem_size>();
        c.eu_count  = std::max(1, (int)dev.get_info<sycl::info::device::max_compute_units>());
        c.max_wg_size = std::max(64, (int)dev.get_info<sycl::info::device::max_work_group_size>());
        c.max_sub_groups = std::max(1, (int)dev.get_info<sycl::info::device::max_num_sub_groups>());
        c.has_sg32 = false;
        for (size_t sg : dev.get_info<sycl::info::device::sub_group_sizes>()) {
            if (sg == 32) { c.has_sg32 = true; break; }
        }
        c.simd32_wg_cap = std::min(c.max_wg_size, c.max_sub_groups * (c.has_sg32 ? 32 : 16));
        if (c.simd32_wg_cap < 32) c.simd32_wg_cap = 32;
#ifdef SYCL_EXT_ONEAPI_MATRIX
        try {
            const auto combs = dev.get_info<syclexp::info::device::matrix_combinations>();
            for (const auto& mc : combs) {
                if (mc.atype == syclexp::matrix::matrix_type::bf16 &&
                    mc.btype == syclexp::matrix::matrix_type::bf16 &&
                    mc.ctype == syclexp::matrix::matrix_type::fp32 &&
                    mc.msize >= 8 && mc.nsize >= 16 && mc.ksize >= 16) {
                    c.has_xmx = true;
                    break;
                }
            }
        } catch (...) {}
#endif
#ifdef SYCL_EXT_ONEAPI_DEVICE_ARCHITECTURE
        try {
            const auto arch = dev.get_info<syclexp::info::device::architecture>();
            c.is_xe2_plus =
                arch == syclexp::architecture::intel_gpu_bmg_g21 ||
                arch == syclexp::architecture::intel_gpu_bmg_g31 ||
                arch == syclexp::architecture::intel_gpu_lnl_m ||
                arch == syclexp::architecture::intel_gpu_pvc;
        } catch (...) {}
#endif
    } catch (...) {}
    return c;
}

inline const XpuDevCaps& dev_caps(const sycl::queue& q) {
    static const XpuDevCaps cached = query_caps_uncached(q.get_device());
    return cached;
}

template <typename KernelT>
inline int max_wg_size_for_kernel(const sycl::queue& q, int cap = 1024) {
    int wg = std::min(dev_caps(q).max_wg_size, cap);
    try {
        auto ctx = q.get_context();
        auto dev = q.get_device();
        auto kid = sycl::get_kernel_id<KernelT>();
        auto kb  = sycl::get_kernel_bundle<sycl::bundle_state::executable>(ctx, {dev}, {kid});
        auto ker = kb.get_kernel(kid);
        const size_t kwg = ker.template get_info<sycl::info::kernel_device_specific::work_group_size>(dev);
        if (kwg > 0) wg = std::min(wg, (int)kwg);
    } catch (...) {}
    return std::max(32, wg);
}

/* ================================================================== vectorization & byte packing
 * Adapted from vllm-project/vllm-xpu-kernels csrc/quantization/utils.h. */

template <typename T, size_t N>
struct alignas(N * sizeof(T)) vec_n_t {
    T val[N];
};

/* Pack N one-byte outputs (e.g. FP8 E4M3 / INT8) into 32-bit words and issue one aligned vector
 * store. Avoids Intel Xe per-byte register-move penalty on byte-vector stores. */
template <int N>
struct PackedBytes {
    static_assert(N % 4 == 0, "PackedBytes requires a multiple of 4 bytes");
    uint32_t words[N / 4] = {};

    inline void set(int i, uint8_t b) {
        words[i >> 2] |= static_cast<uint32_t>(b) << ((i & 3) * 8);
    }

    inline void store(void* dst) const {
        vec_n_t<uint32_t, N / 4> v;
#pragma unroll
        for (int w = 0; w < N / 4; ++w) v.val[w] = words[w];
        *reinterpret_cast<vec_n_t<uint32_t, N / 4>*>(dst) = v;
    }
};

/* ================================================================== Xe micro-arch helpers */

/* 2x32-bit sub-group argmax reduction (vllm-xpu-kernels csrc/moe/moe_topk_funcs.h).
 * Workaround for Intel Xe hardware/compiler hang on 64-bit sycl::reduce_over_group(sg, uint64_t). */
struct ValIdx {
    float val;
    int   idx;
};

inline ValIdx sg_argmax(const sycl::sub_group& sg, float val, int idx) {
    const int sg_size = (int)sg.get_local_linear_range();
    for (int mask = sg_size >> 1; mask > 0; mask >>= 1) {
        const float o_val = sycl::permute_group_by_xor(sg, val, mask);
        const int   o_idx = sycl::permute_group_by_xor(sg, idx, mask);
        if (o_val > val || (o_val == val && o_idx < idx)) {
            val = o_val;
            idx = o_idx;
        }
    }
    return ValIdx{ val, idx };
}

/* Branchless FP32 -> OCP FP4 E2M1 nibble (vllm-xpu-kernels mxfp4_quant.hpp). */
inline uint8_t fp4_e2m1_from_f32(float x) {
    const uint32_t bits = __builtin_bit_cast(uint32_t, x);
    const uint32_t sign = (bits >> 28) & 0x8u;
    const float ax = __builtin_bit_cast(float, bits & 0x7fffffffu);
    uint32_t code = 0u;
    code += (ax > 0.25f);
    code += (ax >= 0.75f);
    code += (ax > 1.25f);
    code += (ax >= 1.75f);
    code += (ax > 2.5f);
    code += (ax >= 3.5f);
    code += (ax > 5.0f);
    return static_cast<uint8_t>(sign | code);
}

/* Power-of-two ceiling scale via IEEE-754 bit twiddling (no log2f / exp2f). */
inline float pow2_ceil_scale(float amax, float max_val) {
    const float raw = amax / max_val;
    if (!(raw > 0.0f)) return 1.0f;
    const uint32_t u = __builtin_bit_cast(uint32_t, raw);
    const uint32_t exp = (u >> 23) & 0xffu;
    const uint32_t mant = u & 0x7fffffu;
    const uint32_t out_exp = mant ? (exp + 1u) : exp;
    return __builtin_bit_cast(float, out_exp << 23);
}

/* Fused norm+quant work-group sizing heuristic (vllm-xpu-kernels csrc/quantization/utils.h). */
inline int fused_quant_wg_size(int64_t num_rows, int eu_count, int64_t work_items,
                               int items_per_wi, int wg_cap) {
    int64_t wg = 256;
    if (num_rows < eu_count) {
        wg = std::max<int64_t>(32, ((work_items + 31) / 32) * 32);
    } else {
        const int64_t want = (work_items + items_per_wi - 1) / items_per_wi;
        wg = ((want + 31) / 32) * 32;
        if (wg < 1024) wg = std::min<int64_t>(wg, 512);
        wg = std::min<int64_t>(wg, std::max<int64_t>(32, ((work_items + 31) / 32) * 32));
    }
    wg = std::max<int64_t>(32, std::min<int64_t>(wg, wg_cap));
    return (int)wg;
}

}  // namespace xpu
