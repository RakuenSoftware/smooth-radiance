// SPDX-License-Identifier: Apache-2.0
/* libxpu/xpu_onednn.h -- Intel oneDNN SYCL primitive-cached GEMM engine for dense BF16/FP16
 * (with fused bias + GELU/GELU-tanh/SiLU/sigmoid post-ops) and quantized INT8 / FP8 / MXFP4
 * matmul on Intel XPU (Xe-LP through Arc Alchemist, Battlemage Xe2, PVC, and Xe3 XMX).
 *
 * Adapted from vllm-project/vllm-xpu-kernels (Apache-2.0):
 *   - csrc/xpu/onednn/onednn_ext.h
 *   - csrc/xpu/onednn/lru_cache.h
 *   - csrc/xpu/onednn/onednn_matmul.cpp
 *   - csrc/xpu/onednn/fp8_gemm_w8a8.h
 *   - csrc/xpu/onednn/fp8_gemm_w8a16.h
 *   - csrc/xpu/onednn/fp4_gemm_w4a4.h
 *
 * Modified for smooth-radiance: pure C++20/SYCL with zero PyTorch dependency, reusable USM
 * scratchpad pool, and O(1) negative cache for graceful fallback on non-XMX iGPUs. */
#pragma once

#ifdef XPU_HAVE_ONEDNN

#include "rad_abi.h"

#include <oneapi/dnnl/dnnl.hpp>
#include <oneapi/dnnl/dnnl_sycl.hpp>
#include <sycl/sycl.hpp>

#include "xpu_vllm_infra.h"

#include <cstdint>
#include <cstring>
#include <list>
#include <memory>
#include <mutex>
#include <unordered_map>
#include <unordered_set>

namespace xpu {

enum OneDnnKind : int {
    OD_BF16_BF16 = 0,
    OD_F16_F16   = 1,
    OD_BF16_F32  = 2,
    OD_I8_A8     = 3,
    OD_FP8_A8    = 4,
    OD_FP8_A16   = 5,
    OD_MXFP4_A8  = 6,
};

struct OneDnnKey {
    int64_t M = 0, N = 0, K = 0;
    int64_t lda = 0, ldb = 0, ldc = 0;
    int64_t a_grp = 0, b_grp = 0, b_rblk = 1;
    int64_t as_ld = 0, bs_ld = 0;
    uint32_t a_dt = 0, as_dt = 0, bs_dt = 0;
    int kind = 0;
    int has_bias = 0;
    int act_mode = 0;

    bool operator==(const OneDnnKey& o) const {
        return M == o.M && N == o.N && K == o.K &&
               lda == o.lda && ldb == o.ldb && ldc == o.ldc &&
               a_grp == o.a_grp && b_grp == o.b_grp && b_rblk == o.b_rblk &&
               as_ld == o.as_ld && bs_ld == o.bs_ld &&
               a_dt == o.a_dt && as_dt == o.as_dt && bs_dt == o.bs_dt &&
               kind == o.kind && has_bias == o.has_bias && act_mode == o.act_mode;
    }
};

struct OneDnnKeyHash {
    size_t operator()(const OneDnnKey& k) const {
        size_t h = 0x9e3779b97f4a7c15ULL;
        auto mix = [&](int64_t v) {
            h ^= (size_t)v + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
        };
        mix(k.M); mix(k.N); mix(k.K);
        mix(k.lda); mix(k.ldb); mix(k.ldc);
        mix(k.a_grp); mix(k.b_grp); mix(k.b_rblk);
        mix(k.as_ld); mix(k.bs_ld);
        mix((int64_t)k.a_dt); mix((int64_t)k.as_dt); mix((int64_t)k.bs_dt);
        mix(k.kind); mix(k.has_bias); mix(k.act_mode);
        return h;
    }
};

struct OneDnnEntry {
    dnnl::matmul prim;
    dnnl::memory m_src;
    dnnl::memory m_wei;
    dnnl::memory m_dst;
    dnnl::memory m_bias;
    dnnl::memory m_src_sc;
    dnnl::memory m_wei_sc;
    dnnl::memory m_scratch;
    bool   has_bias = false;
    bool   has_src_sc = false;
    bool   has_wei_sc = false;
    bool   transpose_wei_sc = false;
    size_t scratch_bytes = 0;
};

inline dnnl::memory::data_type rad_scale_to_dnnl_dt(uint32_t dt) {
    switch (dt) {
        case RAD_F32:  return dnnl::memory::data_type::f32;
        case RAD_BF16: return dnnl::memory::data_type::bf16;
        case RAD_F16:  return dnnl::memory::data_type::f16;
#ifdef DNNL_AARCH64_USE_ACL
        default:       return dnnl::memory::data_type::undef;
#else
        case RAD_U8:
        case RAD_E8M0: return dnnl::memory::data_type::e8m0;
        default:       return dnnl::memory::data_type::undef;
#endif
    }
}

/* 512-entry LRU primitive cache (vllm-xpu-kernels csrc/xpu/onednn/lru_cache.h) with reusable
 * device scratchpad and O(1) negative-unsupported cache for zero-cost fallback on Xe-LP. */
class OneDnnEngine {
public:
    static constexpr size_t kCap = 512;
    static constexpr size_t kNegCap = 1024;

    bool try_dense(sycl::queue& q, const void* A, int64_t lda, const void* W, int64_t ldw,
                   const void* bias, void* Y, int64_t ldc, int64_t M, int64_t N, int64_t K,
                   bool f16, bool out_f32, int act_mode) {
        if (act_mode < 0 || act_mode > 3) return false;
        OneDnnKey key{};
        key.M = M; key.N = N; key.K = K;
        key.lda = lda; key.ldb = ldw; key.ldc = ldc;
        key.kind = out_f32 ? OD_BF16_F32 : (f16 ? OD_F16_F16 : OD_BF16_BF16);
        key.has_bias = bias ? 1 : 0;
        key.act_mode = act_mode;
        return run_cached(q, key, A, nullptr, W, nullptr, bias, Y);
    }

    bool try_i8a8(sycl::queue& q, const void* A, int64_t lda, const void* AS, uint32_t as_dt,
                  int64_t as_ld, int a_grp, const void* B, int64_t ldb, const void* BS, int64_t bs_ld,
                  uint32_t bs_dt, int bs_rblk, void* Y, int64_t ldc,
                  int64_t M, int64_t N, int64_t K, int G) {
        if (!dev_caps(q).has_xmx) return false;
        if (!AS || !BS) return false;
        if (bs_rblk <= 0 || (N % bs_rblk) != 0) return false;
        if (rad_scale_to_dnnl_dt(as_dt) == dnnl::memory::data_type::undef) return false;
        if (rad_scale_to_dnnl_dt(bs_dt) == dnnl::memory::data_type::undef) return false;
        OneDnnKey key{};
        key.M = M; key.N = N; key.K = K;
        key.lda = lda; key.ldb = ldb; key.ldc = ldc;
        key.a_grp = a_grp; key.b_grp = G; key.b_rblk = bs_rblk;
        key.as_ld = as_ld; key.bs_ld = bs_ld;
        key.a_dt = RAD_I8; key.as_dt = as_dt; key.bs_dt = bs_dt;
        key.kind = OD_I8_A8;
        return run_cached(q, key, A, AS, B, BS, nullptr, Y);
    }

    bool try_fp8(sycl::queue& q, const void* A, uint32_t a_dt, int64_t lda,
                 const void* AS, uint32_t as_dt, int64_t as_ld, int a_grp,
                 const void* B, int64_t ldb, const void* BS, int64_t bs_ld,
                 uint32_t bs_dt, int bs_rblk, void* Y, int64_t ldc,
                 int64_t M, int64_t N, int64_t K, int G) {
        if (!dev_caps(q).has_xmx) return false;
        if (a_dt != RAD_F8E4M3 && a_dt != RAD_BF16 && a_dt != RAD_F16) return false;
        if (bs_rblk <= 0 || (N % bs_rblk) != 0) return false;
        if (AS && rad_scale_to_dnnl_dt(as_dt) == dnnl::memory::data_type::undef) return false;
        if (BS && rad_scale_to_dnnl_dt(bs_dt) == dnnl::memory::data_type::undef) return false;
        OneDnnKey key{};
        key.M = M; key.N = N; key.K = K;
        key.lda = lda; key.ldb = ldb; key.ldc = ldc;
        key.a_grp = AS ? a_grp : 0;
        key.b_grp = BS ? G : 0;
        key.b_rblk = bs_rblk;
        key.as_ld = AS ? as_ld : 0;
        key.bs_ld = BS ? bs_ld : 0;
        key.a_dt = a_dt; key.as_dt = AS ? as_dt : 0; key.bs_dt = BS ? bs_dt : 0;
        key.kind = (a_dt == RAD_F8E4M3) ? OD_FP8_A8 : OD_FP8_A16;
        return run_cached(q, key, A, AS, B, BS, nullptr, Y);
    }

    bool try_mxfp4(sycl::queue& q, const void* A, uint32_t a_dt, int64_t lda,
                   const void* AS, uint32_t as_dt, int64_t as_ld, int a_grp,
                   const void* B, int64_t ldb, const void* BS, int64_t bs_ld,
                   uint32_t bs_dt, int bs_rblk, void* Y, int64_t ldc,
                   int64_t M, int64_t N, int64_t K, int G) {
        if (!dev_caps(q).has_xmx) return false;
        if (G != 32 || bs_rblk != 1 || (bs_dt != RAD_U8 && bs_dt != RAD_E8M0) || !BS) return false;
        if (a_dt != RAD_F8E4M3 && a_dt != RAD_BF16) return false;
        if (AS && rad_scale_to_dnnl_dt(as_dt) == dnnl::memory::data_type::undef) return false;
        OneDnnKey key{};
        key.M = M; key.N = N; key.K = K;
        key.lda = lda; key.ldb = ldb; key.ldc = ldc;
        key.a_grp = AS ? a_grp : 0;
        key.b_grp = G; key.b_rblk = 1;
        key.as_ld = AS ? as_ld : 0;
        key.bs_ld = bs_ld;
        key.a_dt = a_dt; key.as_dt = AS ? as_dt : 0; key.bs_dt = bs_dt;
        key.kind = OD_MXFP4_A8;
        return run_cached(q, key, A, AS, B, BS, nullptr, Y);
    }

private:
    std::mutex mu_;
    std::unique_ptr<dnnl::engine> eng_;
    void*  scratch_ptr_ = nullptr;
    size_t scratch_cap_ = 0;
    void*  wsc_t_ptr_   = nullptr;
    size_t wsc_t_cap_   = 0;
    std::list<OneDnnKey> lru_;
    std::unordered_map<OneDnnKey, std::pair<OneDnnEntry, std::list<OneDnnKey>::iterator>, OneDnnKeyHash> map_;
    std::unordered_set<OneDnnKey, OneDnnKeyHash> unsupported_;

    bool stage_transposed_wei_scales(sycl::queue& q, const OneDnnKey& k, const void* BS) {
        const int64_t b_ng = k.K / k.b_grp;
        const int64_t b_nr = k.N / k.b_rblk;
        const size_t eb = (k.bs_dt == RAD_F32) ? 4u : ((k.bs_dt == RAD_BF16 || k.bs_dt == RAD_F16) ? 2u : 1u);
        const size_t need = (size_t)b_ng * (size_t)b_nr * eb;
        if (need > wsc_t_cap_) {
            if (wsc_t_ptr_) sycl::free(wsc_t_ptr_, q);
            wsc_t_ptr_ = sycl::malloc_device(need, q);
            wsc_t_cap_ = wsc_t_ptr_ ? need : 0;
            if (!wsc_t_ptr_) return false;
        }
        const int64_t total = b_ng * b_nr;
        const int64_t bs_ld = k.bs_ld;
        void* dst = wsc_t_ptr_;
        constexpr size_t kWg = 128;
        const size_t global = (size_t)((total + (int64_t)kWg - 1) / (int64_t)kWg) * kWg;
        if (eb == 4u) {
            const auto* src = reinterpret_cast<const uint32_t*>(BS);
            auto* out = reinterpret_cast<uint32_t*>(dst);
            sycl_submit_1d(q, global, kWg, [=](sycl::nd_item<1> it) {
                const int64_t gid = (int64_t)it.get_global_linear_id();
                if (gid >= total) return;
                const int64_t g = gid / b_nr;
                const int64_t r = gid - g * b_nr;
                out[gid] = src[r * bs_ld + g];
            });
        } else if (eb == 2u) {
            const auto* src = reinterpret_cast<const uint16_t*>(BS);
            auto* out = reinterpret_cast<uint16_t*>(dst);
            sycl_submit_1d(q, global, kWg, [=](sycl::nd_item<1> it) {
                const int64_t gid = (int64_t)it.get_global_linear_id();
                if (gid >= total) return;
                const int64_t g = gid / b_nr;
                const int64_t r = gid - g * b_nr;
                out[gid] = src[r * bs_ld + g];
            });
        } else {
            const auto* src = reinterpret_cast<const uint8_t*>(BS);
            auto* out = reinterpret_cast<uint8_t*>(dst);
            sycl_submit_1d(q, global, kWg, [=](sycl::nd_item<1> it) {
                const int64_t gid = (int64_t)it.get_global_linear_id();
                if (gid >= total) return;
                const int64_t g = gid / b_nr;
                const int64_t r = gid - g * b_nr;
                out[gid] = src[r * bs_ld + g];
            });
        }
        return true;
    }

    bool run_cached(sycl::queue& q, const OneDnnKey& key,
                    const void* A, const void* AS, const void* W, const void* BS,
                    const void* bias, void* Y) {
        std::lock_guard<std::mutex> lk(mu_);
        if (unsupported_.count(key)) return false;

        try {
            if (!eng_) {
                eng_ = std::make_unique<dnnl::engine>(
                    dnnl::sycl_interop::make_engine(q.get_device(), q.get_context()));
            }
            dnnl::stream strm = dnnl::sycl_interop::make_stream(*eng_, q);

            auto it = map_.find(key);
            if (it == map_.end()) {
                OneDnnEntry e;
                if (!build_entry(q, key, A, AS, W, BS, bias, Y, e)) {
                    if (unsupported_.size() < kNegCap) unsupported_.insert(key);
                    return false;
                }
                if (map_.size() >= kCap) {
                    map_.erase(lru_.back());
                    lru_.pop_back();
                }
                lru_.push_front(key);
                it = map_.emplace(key, std::make_pair(std::move(e), lru_.begin())).first;
            } else {
                lru_.splice(lru_.begin(), lru_, it->second.second);
                OneDnnEntry& e = it->second.first;
                e.m_src.set_data_handle(const_cast<void*>(A));
                e.m_wei.set_data_handle(const_cast<void*>(W));
                e.m_dst.set_data_handle(Y);
                if (e.has_bias)   e.m_bias.set_data_handle(const_cast<void*>(bias));
                if (e.has_src_sc) e.m_src_sc.set_data_handle(const_cast<void*>(AS));
                if (e.has_wei_sc && !e.transpose_wei_sc) e.m_wei_sc.set_data_handle(const_cast<void*>(BS));
                if (e.scratch_bytes > 0) e.m_scratch.set_data_handle(scratch_ptr_);
            }

            OneDnnEntry& e = it->second.first;
            if (e.has_wei_sc && e.transpose_wei_sc) {
                if (!stage_transposed_wei_scales(q, key, BS)) return false;
                e.m_wei_sc.set_data_handle(wsc_t_ptr_);
            }
            std::unordered_map<int, dnnl::memory> args;
            args.reserve(7);
            args[DNNL_ARG_SRC] = e.m_src;
            args[DNNL_ARG_WEIGHTS] = e.m_wei;
            args[DNNL_ARG_DST] = e.m_dst;
            if (e.has_bias)   args[DNNL_ARG_BIAS] = e.m_bias;
            if (e.has_src_sc) args[DNNL_ARG_ATTR_SCALES | DNNL_ARG_SRC] = e.m_src_sc;
            if (e.has_wei_sc) args[DNNL_ARG_ATTR_SCALES | DNNL_ARG_WEIGHTS] = e.m_wei_sc;
            if (e.scratch_bytes > 0) args[DNNL_ARG_SCRATCHPAD] = e.m_scratch;
            e.prim.execute(strm, args);
            return true;
        } catch (...) {
            if (unsupported_.size() < kNegCap) unsupported_.insert(key);
            return false;
        }
    }

    bool build_entry(sycl::queue& q, const OneDnnKey& k,
                     const void* A, const void* AS, const void* W, const void* BS,
                     const void* bias, void* Y, OneDnnEntry& e) {
        using dt = dnnl::memory::data_type;
        dt src_dt = dt::bf16, wei_dt = dt::bf16, dst_dt = dt::bf16;
        int64_t wei_stride_k = 1, wei_stride_n = k.ldb;

        if (k.kind == OD_BF16_BF16) {
            src_dt = dt::bf16; wei_dt = dt::bf16; dst_dt = dt::bf16;
        } else if (k.kind == OD_F16_F16) {
            src_dt = dt::f16; wei_dt = dt::f16; dst_dt = dt::f16;
        } else if (k.kind == OD_BF16_F32) {
            src_dt = dt::bf16; wei_dt = dt::bf16; dst_dt = dt::f32;
        } else if (k.kind == OD_I8_A8) {
            src_dt = dt::s8; wei_dt = dt::s8; dst_dt = dt::bf16;
        } else if (k.kind == OD_FP8_A8) {
            src_dt = dt::f8_e4m3; wei_dt = dt::f8_e4m3; dst_dt = dt::bf16;
        } else if (k.kind == OD_FP8_A16) {
            src_dt = (k.a_dt == RAD_F16) ? dt::f16 : dt::bf16;
            wei_dt = dt::f8_e4m3;
            dst_dt = dt::bf16;
        } else if (k.kind == OD_MXFP4_A8) {
            src_dt = (k.a_dt == RAD_F8E4M3) ? dt::f8_e4m3 : dt::bf16;
            wei_dt = dt::f4_e2m1;
            dst_dt = dt::bf16;
            /* Radiance stores packed MXFP4 [N, K/2] row-major -> element stride along N is K. */
            wei_stride_k = 1;
            wei_stride_n = k.ldb * 2;
        } else {
            return false;
        }

        dnnl::memory::desc src_md({k.M, k.K}, src_dt, {k.lda, 1});
        dnnl::memory::desc wei_md({k.K, k.N}, wei_dt, {wei_stride_k, wei_stride_n});
        dnnl::memory::desc dst_md({k.M, k.N}, dst_dt, {k.ldc, 1});
        dnnl::memory::desc bias_md;
        if (k.has_bias) {
            bias_md = dnnl::memory::desc({1, k.N}, (k.kind == OD_F16_F16) ? dt::f16 : dt::bf16, {k.N, 1});
        }

        dnnl::primitive_attr attr;
        attr.set_scratchpad_mode(dnnl::scratchpad_mode::user);
        if (k.kind == OD_BF16_BF16 || k.kind == OD_BF16_F32) {
            attr.set_fpmath_mode(dnnl::fpmath_mode::bf16, true);
        } else if (k.kind == OD_F16_F16) {
            attr.set_fpmath_mode(dnnl::fpmath_mode::f16, true);
        }

        if (k.act_mode != 0) {
            dnnl::post_ops ops;
            if (k.act_mode == 1)      ops.append_eltwise(dnnl::algorithm::eltwise_gelu_erf, 0.0f, 0.0f);
            else if (k.act_mode == 2) ops.append_eltwise(dnnl::algorithm::eltwise_gelu_tanh, 0.0f, 0.0f);
            else if (k.act_mode == 3) ops.append_eltwise(dnnl::algorithm::eltwise_logistic, 0.0f, 0.0f);
            else return false;
            attr.set_post_ops(ops);
        }

        /* Configure quantization scales matching Radiance tensor layouts:
         *  AS [M, K / a_grp] row-major (stride {as_ld, 1}) -> SRC mask (1<<0)|(1<<1), groups {1, a_grp}
         *  BS [N / b_rblk, K / b_grp] row-major -> transposed to wei [K, N]: dims {K/b_grp, N/b_rblk},
         *     strides {1, bs_ld}, WEI mask (1<<0)|(1<<1), groups {b_grp, b_rblk}. */
        dnnl::memory::desc src_sc_md, wei_sc_md;
        if (k.a_grp > 0 && AS) {
            const dt asc_dt = rad_scale_to_dnnl_dt(k.as_dt ? k.as_dt : RAD_F32);
            if (asc_dt == dt::undef) return false;
            const int64_t a_ng = k.K / k.a_grp;
            if (a_ng == 1) {
                attr.set_scales(DNNL_ARG_SRC, (1 << 0), {}, asc_dt);
                src_sc_md = dnnl::memory::desc({k.M, 1}, asc_dt, {k.as_ld, 1});
            } else {
                attr.set_scales(DNNL_ARG_SRC, (1 << 0) + (1 << 1), {1, k.a_grp}, asc_dt);
                src_sc_md = dnnl::memory::desc({k.M, a_ng}, asc_dt, {k.as_ld, 1});
            }
            e.has_src_sc = true;
        }
        if (k.b_grp > 0 && BS) {
            const dt wsc_dt = rad_scale_to_dnnl_dt(k.bs_dt);
            if (wsc_dt == dt::undef) return false;
            const int64_t b_ng = k.K / k.b_grp;
            const int64_t b_nr = k.N / k.b_rblk;
            if (b_ng == 1 && k.b_rblk == 1 && k.bs_ld == 1) {
                attr.set_scales(DNNL_ARG_WEIGHTS, (1 << 1), {}, wsc_dt);
                wei_sc_md = dnnl::memory::desc({1, k.N}, wsc_dt, {k.N, 1});
                e.transpose_wei_sc = false;
            } else {
                attr.set_scales(DNNL_ARG_WEIGHTS, (1 << 0) + (1 << 1), {k.b_grp, k.b_rblk}, wsc_dt);
                /* oneDNN GPU requires row-major contiguous {b_ng, b_nr} scales memory. */
                wei_sc_md = dnnl::memory::desc({b_ng, b_nr}, wsc_dt, {b_nr, 1});
                e.transpose_wei_sc = true;
            }
            e.has_wei_sc = true;
        }

        dnnl::matmul::primitive_desc pd = k.has_bias
            ? dnnl::matmul::primitive_desc(*eng_, src_md, wei_md, bias_md, dst_md, attr)
            : dnnl::matmul::primitive_desc(*eng_, src_md, wei_md, dst_md, attr);

        /* Never execute oneDNN's slow reference fallback kernel; fall back to our SYCL kernels. */
        const char* impl = pd.impl_info_str();
        if (impl && (std::strstr(impl, "ref") != nullptr)) return false;

        e.prim = dnnl::matmul(pd);
        e.m_src = dnnl::sycl_interop::make_memory(src_md, *eng_, dnnl::sycl_interop::memory_kind::usm, const_cast<void*>(A));
        e.m_wei = dnnl::sycl_interop::make_memory(wei_md, *eng_, dnnl::sycl_interop::memory_kind::usm, const_cast<void*>(W));
        e.m_dst = dnnl::sycl_interop::make_memory(dst_md, *eng_, dnnl::sycl_interop::memory_kind::usm, Y);
        if (k.has_bias) {
            e.has_bias = true;
            e.m_bias = dnnl::sycl_interop::make_memory(bias_md, *eng_, dnnl::sycl_interop::memory_kind::usm, const_cast<void*>(bias));
        }
        if (e.has_src_sc) {
            e.m_src_sc = dnnl::sycl_interop::make_memory(src_sc_md, *eng_, dnnl::sycl_interop::memory_kind::usm, const_cast<void*>(AS));
        }
        if (e.has_wei_sc) {
            e.m_wei_sc = dnnl::sycl_interop::make_memory(
                wei_sc_md, *eng_, dnnl::sycl_interop::memory_kind::usm,
                e.transpose_wei_sc ? nullptr : const_cast<void*>(BS));
        }

        e.scratch_bytes = pd.scratchpad_desc().get_size();
        if (e.scratch_bytes > scratch_cap_) {
            if (scratch_ptr_) sycl::free(scratch_ptr_, q);
            scratch_ptr_ = sycl::malloc_device(e.scratch_bytes, q);
            scratch_cap_ = scratch_ptr_ ? e.scratch_bytes : 0;
        }
        if (e.scratch_bytes > 0) {
            if (!scratch_ptr_) return false;
            e.m_scratch = dnnl::sycl_interop::make_memory(
                pd.scratchpad_desc(), *eng_, dnnl::sycl_interop::memory_kind::usm, scratch_ptr_);
        }
        return true;
    }
};

inline OneDnnEngine& onednn_engine() {
    static OneDnnEngine* eng = new OneDnnEngine();
    return *eng;
}

}  // namespace xpu

#endif  // XPU_HAVE_ONEDNN
