// SPDX-License-Identifier: Apache-2.0
/* libxpu/xpu_elem.cpp -- Vectorized Intel XPU SYCL norms, elementwise ops, activations,
 * embeddings, cast, RoPE, fused QK-norm+RoPE, and paged KV-cache scatter (bf16/i8/fp8_e4m3).
 *
 * Vectorization, multi-row RMSNorm, register-cached fused_add_rms_norm, LLC-aware flattened
 * vectorized RoPE, and register-only subgroup QK-norm+RoPE adapted from
 * vllm-project/vllm-xpu-kernels (Apache-2.0: layernorm.cpp, pos_encoding_kernels.cpp,
 * fused_qknorm_rope.cpp). Modified for smooth-radiance: pure C++20/SYCL, exact IEEE/BF16
 * bit-rounding, zero PyTorch dependency. */
#include "xpu_common.h"
#include "xpu_plugin.h"
#include "xpu_vllm_infra.h"
#include "rad_yarn.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>

namespace {

using namespace xpu;

inline float eval_act(float g, int act) {
    switch (act) {
        case 0: return act_silu(g);
        case 1: return act_gelu(g);
        case 2: return act_gelu_tanh(g);
        case 3: return act_sigmoid(g);
        case 4: {
            const float k = bf2f(f2bf(1.702f));
            return 1.0f / (1.0f + sycl::exp(-bf2f(f2bf(g * k))));
        }
        case 5: return g > 0.0f ? g : 0.0f;
        default: return act_silu(g);
    }
}

inline bool is_aligned16(const void* p) {
    return (reinterpret_cast<uintptr_t>(p) & 15u) == 0u;
}

inline int pick_row_wg(int64_t M, int64_t work_items, int cap) {
    const int max_wg = (M < 256) ? std::min(cap, 512) : std::min(cap, 256);
    int wg = (int)std::min<int64_t>(max_wg, ((work_items + 31) / 32) * 32);
    if (wg < 32) wg = 32;
    return wg;
}

}  // namespace

/* ================================================================== rmsnorm
 * Ported from vllm-xpu-kernels csrc/layernorm.cpp:
 *  1) Multi-row WG packing (ROWS_PER_WG=16 + shift_group_left) for small rows (head_dim=64..256)
 *  2) 16-byte vectorized vec_n_t<uint16_t, 8> + hardware reduce_over_group (no SLM barriers)
 *  3) General scalar fallback with hardware reduce_over_group. */
extern "C" int xpu_rad_rmsnorm(const RadArgs* a, RadStream stream) {
    auto* q = stream_queue(stream);
    const RadTensor *x = opt(a, 0), *w = opt(a, 1), *y = opt(a, 2);
    if (!q || !x || !y) return RAD_E_INVAL;
    if ((x->dtype != RAD_BF16 && x->dtype != RAD_F32) || y->dtype != RAD_BF16) return RAD_E_DTYPE;
    if (w && w->dtype != RAD_F32 && w->dtype != RAD_BF16) return RAD_E_DTYPE;

    const RadTensor* ref_t = w ? w : y;
    const int64_t n = geti_or(a, "n", ref_t->shape[ref_t->rank - 1]);
    if (n <= 0 || (w && numel(w) < n)) return RAD_E_SHAPE;
    int64_t M = 0, My = 0;
    const int64_t x_ld = rows_pitch(x, n, &M);
    const int64_t y_ld = rows_pitch(y, n, &My);
    if (x_ld < 0 || y_ld < 0 || M <= 0 || My < M) return RAD_E_STRIDE;

    const float eps = (float)getf_or(a, "eps", 1e-6);
    const float wadd = (float)getf_or(a, "wadd", 0.0);
    const float mult = (float)getf_or(a, "mult", 1.0);
    const bool x_f32 = (x->dtype == RAD_F32);
    const bool w_f32 = w ? (w->dtype == RAD_F32) : false;
    const void* xp = x->data;
    const void* wp = w ? w->data : nullptr;
    auto* yp = reinterpret_cast<uint16_t*>(y->data);
    const auto& caps = dev_caps(*q);

    try {
        const bool bf16_vec8 =
            !x_f32 && (n % 8 == 0) && (x_ld % 8 == 0) && (y_ld % 8 == 0) &&
            is_aligned16(xp) && is_aligned16(yp) && (!wp || is_aligned16(wp));

        if (bf16_vec8) {
            const int nv = (int)(n / 8);
            const int64_t xv_ld = x_ld / 8;
            const int64_t yv_ld = y_ld / 8;
            const auto* xv = reinterpret_cast<const vec_n_t<uint16_t, 8>*>(xp);
            auto* yv = reinterpret_cast<vec_n_t<uint16_t, 8>*>(yp);

            /* Path 1: Multi-row WG packing for small n when M is large enough to saturate EUs. */
            constexpr int kRowsPerWg = 16;
            if (caps.has_sg32 && nv <= 32 && (32 % nv) == 0 && M >= 64 &&
                (M % kRowsPerWg) == 0 && kRowsPerWg * nv <= caps.simd32_wg_cap) {
                const size_t nwg = (size_t)(M / kRowsPerWg);
                const size_t wg = (size_t)(kRowsPerWg * nv);
                sycl_submit_1d(*q, nwg * wg, wg, [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(32)]] {
                    const int lid = (int)it.get_local_linear_id();
                    const int row_in_wg = lid / nv;
                    const int col = lid - row_in_wg * nv;
                    const int m = (int)it.get_group_linear_id() * kRowsPerWg + row_in_wg;
                    const vec_n_t<uint16_t, 8> v = xv[(int64_t)m * xv_ld + col];
                    float ss = 0.0f;
#pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        const float fv = bf2f(v.val[j]);
                        ss += fv * fv;
                    }
                    auto sg = it.get_sub_group();
                    const int lane = (int)sg.get_local_linear_id();
                    const int seg_base = lane & ~(nv - 1);
                    for (int off = nv >> 1; off > 0; off >>= 1) {
                        ss += sycl::shift_group_left(sg, ss, off);
                    }
                    const float total_ss = sycl::select_from_group(sg, ss, seg_base);
                    const float sc = sycl::rsqrt(total_ss / (float)n + eps);
                    vec_n_t<uint16_t, 8> out;
                    if (!wp) {
#pragma unroll
                        for (int j = 0; j < 8; ++j) out.val[j] = f2bf(bf2f(v.val[j]) * sc * mult);
                    } else if (w_f32) {
                        const auto* wf = reinterpret_cast<const vec_n_t<float, 4>*>(wp);
                        const vec_n_t<float, 4> w0 = wf[col * 2];
                        const vec_n_t<float, 4> w1 = wf[col * 2 + 1];
#pragma unroll
                        for (int j = 0; j < 4; ++j) {
                            out.val[j]     = f2bf((bf2f(v.val[j]) * sc) * (w0.val[j] + wadd) * mult);
                            out.val[j + 4] = f2bf((bf2f(v.val[j + 4]) * sc) * (w1.val[j] + wadd) * mult);
                        }
                    } else {
                        const vec_n_t<uint16_t, 8> wb =
                            reinterpret_cast<const vec_n_t<uint16_t, 8>*>(wp)[col];
#pragma unroll
                        for (int j = 0; j < 8; ++j)
                            out.val[j] = f2bf((bf2f(v.val[j]) * sc) * (bf2f(wb.val[j]) + wadd) * mult);
                    }
                    yv[(int64_t)m * yv_ld + col] = out;
                });
                return RAD_OK;
            }

            /* Path 1b: Single-SG32 register-only RMSNorm (zero SLM barrier) for nv <= 32. */
            if (caps.has_sg32 && nv <= 32) {
                sycl_submit_1d(*q, (size_t)M * 32u, 32u,
                               [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(32)]] {
                    const int m = (int)it.get_group_linear_id();
                    const int lane = (int)it.get_local_linear_id();
                    const auto* xr = xv + (int64_t)m * xv_ld;
                    auto* yr = yv + (int64_t)m * yv_ld;
                    vec_n_t<uint16_t, 8> v{};
                    float ss = 0.0f;
                    if (lane < nv) {
                        v = xr[lane];
#pragma unroll
                        for (int j = 0; j < 8; ++j) {
                            const float fv = bf2f(v.val[j]);
                            ss += fv * fv;
                        }
                    }
                    ss = sycl::reduce_over_group(it.get_sub_group(), ss, sycl::plus<float>());
                    const float sc = sycl::rsqrt(ss / (float)n + eps);
                    if (lane < nv) {
                        vec_n_t<uint16_t, 8> out;
                        if (!wp) {
#pragma unroll
                            for (int j = 0; j < 8; ++j) out.val[j] = f2bf(bf2f(v.val[j]) * sc * mult);
                        } else if (w_f32) {
                            const auto* wf = reinterpret_cast<const vec_n_t<float, 4>*>(wp);
                            const vec_n_t<float, 4> w0 = wf[lane * 2];
                            const vec_n_t<float, 4> w1 = wf[lane * 2 + 1];
#pragma unroll
                            for (int j = 0; j < 4; ++j) {
                                out.val[j]     = f2bf((bf2f(v.val[j]) * sc) * (w0.val[j] + wadd) * mult);
                                out.val[j + 4] = f2bf((bf2f(v.val[j + 4]) * sc) * (w1.val[j] + wadd) * mult);
                            }
                        } else {
                            const vec_n_t<uint16_t, 8> wb =
                                reinterpret_cast<const vec_n_t<uint16_t, 8>*>(wp)[lane];
#pragma unroll
                            for (int j = 0; j < 8; ++j)
                                out.val[j] = f2bf((bf2f(v.val[j]) * sc) * (bf2f(wb.val[j]) + wadd) * mult);
                        }
                        yr[lane] = out;
                    }
                });
                return RAD_OK;
            }

            /* Path 2: Vectorized 16B single-row RMSNorm (handler-free, zero SLM). */
            const int wg = pick_row_wg(M, nv, caps.max_wg_size);
            sycl_submit_1d(*q, (size_t)M * (size_t)wg, (size_t)wg, [=](sycl::nd_item<1> it) {
                const int m = (int)it.get_group_linear_id();
                const int tid = (int)it.get_local_linear_id();
                const auto* xr = xv + (int64_t)m * xv_ld;
                auto* yr = yv + (int64_t)m * yv_ld;
                float ss = 0.0f;
                for (int i = tid; i < nv; i += wg) {
                    const vec_n_t<uint16_t, 8> v = xr[i];
#pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        const float fv = bf2f(v.val[j]);
                        ss += fv * fv;
                    }
                }
                ss = sycl::reduce_over_group(it.get_group(), ss, sycl::plus<float>());
                const float sc = sycl::rsqrt(ss / (float)n + eps);
                for (int i = tid; i < nv; i += wg) {
                    const vec_n_t<uint16_t, 8> v = xr[i];
                    vec_n_t<uint16_t, 8> out;
                    if (!wp) {
#pragma unroll
                        for (int j = 0; j < 8; ++j) out.val[j] = f2bf(bf2f(v.val[j]) * sc * mult);
                    } else if (w_f32) {
                        const auto* wf = reinterpret_cast<const vec_n_t<float, 4>*>(wp);
                        const vec_n_t<float, 4> w0 = wf[i * 2];
                        const vec_n_t<float, 4> w1 = wf[i * 2 + 1];
#pragma unroll
                        for (int j = 0; j < 4; ++j) {
                            out.val[j]     = f2bf((bf2f(v.val[j]) * sc) * (w0.val[j] + wadd) * mult);
                            out.val[j + 4] = f2bf((bf2f(v.val[j + 4]) * sc) * (w1.val[j] + wadd) * mult);
                        }
                    } else {
                        const vec_n_t<uint16_t, 8> wb =
                            reinterpret_cast<const vec_n_t<uint16_t, 8>*>(wp)[i];
#pragma unroll
                        for (int j = 0; j < 8; ++j)
                            out.val[j] = f2bf((bf2f(v.val[j]) * sc) * (bf2f(wb.val[j]) + wadd) * mult);
                    }
                    yr[i] = out;
                }
            });
            return RAD_OK;
        }

        /* Path 3: General scalar fallback with hardware group reduction. */
        const int wg = pick_row_wg(M, n, caps.max_wg_size);
        sycl_submit_1d(*q, (size_t)M * (size_t)wg, (size_t)wg, [=](sycl::nd_item<1> it) {
            const int m = (int)it.get_group_linear_id();
            const int tid = (int)it.get_local_linear_id();
            float ss = 0.0f;
            for (int i = tid; i < (int)n; i += wg) {
                const float v = x_f32 ? reinterpret_cast<const float*>(xp)[(int64_t)m * x_ld + i]
                                      : bf2f(reinterpret_cast<const uint16_t*>(xp)[(int64_t)m * x_ld + i]);
                ss += v * v;
            }
            ss = sycl::reduce_over_group(it.get_group(), ss, sycl::plus<float>());
            const float sc = sycl::rsqrt(ss / (float)n + eps);
            uint16_t* yr = yp + (int64_t)m * y_ld;
            for (int i = tid; i < (int)n; i += wg) {
                const float v = x_f32 ? reinterpret_cast<const float*>(xp)[(int64_t)m * x_ld + i]
                                      : bf2f(reinterpret_cast<const uint16_t*>(xp)[(int64_t)m * x_ld + i]);
                float g = 1.0f;
                if (wp) g = (w_f32 ? reinterpret_cast<const float*>(wp)[i]
                                   : bf2f(reinterpret_cast<const uint16_t*>(wp)[i])) + wadd;
                yr[i] = f2bf((v * sc) * g * mult);
            }
        });
        return RAD_OK;
    } catch (...) {
        return RAD_E_DEVICE;
    }
}

/* ================================================================== add_rmsnorm
 * Ported from vllm-xpu-kernels csrc/layernorm.cpp::fused_add_rms_norm_kernel:
 *  - KeepVecs=1/2 register-cached single-read path (eliminates re-reading residual from DRAM!)
 *  - 16-byte vectorized vec_n_t<uint16_t, 8> + hardware reduce_over_group. */
extern "C" int xpu_rad_add_rmsnorm(const RadArgs* a, RadStream stream) {
    auto* q = stream_queue(stream);
    if (!q || !a || a->n_t < 4) return RAD_E_INVAL;
    const RadTensor *x = opt(a, 0), *ad = opt(a, 1), *w = opt(a, 2), *y = opt(a, 3);
    if (!x || !ad || !w || !y) return RAD_E_INVAL;
    if (x->dtype != RAD_BF16 || ad->dtype != RAD_BF16 || y->dtype != RAD_BF16 ||
        (w->dtype != RAD_F32 && w->dtype != RAD_BF16))
        return RAD_E_DTYPE;

    const int64_t n = geti_or(a, "n", w->shape[w->rank - 1]);
    if (n <= 0 || numel(w) < n) return RAD_E_SHAPE;
    int64_t M = 0, Ma = 0, My = 0;
    const int64_t x_ld = rows_pitch(x, n, &M);
    const int64_t a_ld = rows_pitch(ad, n, &Ma);
    const int64_t y_ld = rows_pitch(y, n, &My);
    if (x_ld < 0 || a_ld < 0 || y_ld < 0 || M <= 0 || Ma < M || My < M) return RAD_E_STRIDE;

    const float eps = (float)getf_or(a, "eps", 1e-6);
    const float wadd = (float)getf_or(a, "wadd", 0.0);
    const float mult = (float)getf_or(a, "mult", 1.0);
    const bool w_f32 = (w->dtype == RAD_F32);
    auto* xp = reinterpret_cast<uint16_t*>(x->data);
    const auto* ap = reinterpret_cast<const uint16_t*>(ad->data);
    const void* wp = w->data;
    auto* yp = reinterpret_cast<uint16_t*>(y->data);
    const auto& caps = dev_caps(*q);

    try {
        const bool can_vec8 = (n % 8 == 0) && (x_ld % 8 == 0) && (a_ld % 8 == 0) &&
                              (y_ld % 8 == 0) && is_aligned16(xp) && is_aligned16(ap) &&
                              is_aligned16(yp) && is_aligned16(wp);
        if (can_vec8) {
            const int nv = (int)(n / 8);
            const int64_t xv_ld = x_ld / 8, av_ld = a_ld / 8, yv_ld = y_ld / 8;
            auto* xv = reinterpret_cast<vec_n_t<uint16_t, 8>*>(xp);
            const auto* av = reinterpret_cast<const vec_n_t<uint16_t, 8>*>(ap);
            auto* yv = reinterpret_cast<vec_n_t<uint16_t, 8>*>(yp);

            /* KeepVecs=2 path: covers hidden_size up to 8 * 2 * min(512, max_wg) = 8192! */
            const int max_kv_wg = std::min(caps.max_wg_size, 512);
            if (nv <= max_kv_wg * 2) {
                const int wg = std::max(16, std::min(max_kv_wg, ((nv + 1) / 2 + 15) / 16 * 16));
                sycl_submit_1d(*q, (size_t)M * (size_t)wg, (size_t)wg,
                               [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
                    const int m = (int)it.get_group_linear_id();
                    const int tid = (int)it.get_local_linear_id();
                    auto* xr = xv + (int64_t)m * xv_ld;
                    const auto* ar = av + (int64_t)m * av_ld;
                    auto* yr = yv + (int64_t)m * yv_ld;
                    vec_n_t<uint16_t, 8> cached[2];
                    float ss = 0.0f;
#pragma unroll
                    for (int k = 0; k < 2; ++k) {
                        const int idx = tid + k * wg;
                        if (idx < nv) {
                            vec_n_t<uint16_t, 8> vx = xr[idx];
                            const vec_n_t<uint16_t, 8> va = ar[idx];
#pragma unroll
                            for (int j = 0; j < 8; ++j) {
                                const uint16_t hx = f2bf(bf2f(vx.val[j]) + bf2f(va.val[j]));
                                vx.val[j] = hx;
                                const float v = bf2f(hx);
                                ss += v * v;
                            }
                            xr[idx] = vx;
                            cached[k] = vx;
                        }
                    }
                    ss = sycl::reduce_over_group(it.get_group(), ss, sycl::plus<float>());
                    const float sc = sycl::rsqrt(ss / (float)n + eps);
#pragma unroll
                    for (int k = 0; k < 2; ++k) {
                        const int idx = tid + k * wg;
                        if (idx < nv) {
                            vec_n_t<uint16_t, 8> out;
                            if (w_f32) {
                                const auto* wf = reinterpret_cast<const vec_n_t<float, 4>*>(wp);
                                const vec_n_t<float, 4> w0 = wf[idx * 2];
                                const vec_n_t<float, 4> w1 = wf[idx * 2 + 1];
#pragma unroll
                                for (int j = 0; j < 4; ++j) {
                                    out.val[j]     = f2bf((bf2f(cached[k].val[j]) * sc) * (w0.val[j] + wadd) * mult);
                                    out.val[j + 4] = f2bf((bf2f(cached[k].val[j + 4]) * sc) * (w1.val[j] + wadd) * mult);
                                }
                            } else {
                                const vec_n_t<uint16_t, 8> wb =
                                    reinterpret_cast<const vec_n_t<uint16_t, 8>*>(wp)[idx];
#pragma unroll
                                for (int j = 0; j < 8; ++j)
                                    out.val[j] = f2bf((bf2f(cached[k].val[j]) * sc) * (bf2f(wb.val[j]) + wadd) * mult);
                            }
                            yr[idx] = out;
                        }
                    }
                });
                return RAD_OK;
            }

            /* Large hidden_size (>8192): vectorized 16B 2-pass with hardware group reduction. */
            const int wg = pick_row_wg(M, nv, caps.max_wg_size);
            sycl_submit_1d(*q, (size_t)M * (size_t)wg, (size_t)wg, [=](sycl::nd_item<1> it) {
                const int m = (int)it.get_group_linear_id();
                const int tid = (int)it.get_local_linear_id();
                auto* xr = xv + (int64_t)m * xv_ld;
                const auto* ar = av + (int64_t)m * av_ld;
                auto* yr = yv + (int64_t)m * yv_ld;
                float ss = 0.0f;
                for (int idx = tid; idx < nv; idx += wg) {
                    vec_n_t<uint16_t, 8> vx = xr[idx];
                    const vec_n_t<uint16_t, 8> va = ar[idx];
#pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        const uint16_t hx = f2bf(bf2f(vx.val[j]) + bf2f(va.val[j]));
                        vx.val[j] = hx;
                        const float v = bf2f(hx);
                        ss += v * v;
                    }
                    xr[idx] = vx;
                }
                ss = sycl::reduce_over_group(it.get_group(), ss, sycl::plus<float>());
                const float sc = sycl::rsqrt(ss / (float)n + eps);
                for (int idx = tid; idx < nv; idx += wg) {
                    const vec_n_t<uint16_t, 8> vx = xr[idx];
                    vec_n_t<uint16_t, 8> out;
                    if (w_f32) {
                        const auto* wf = reinterpret_cast<const vec_n_t<float, 4>*>(wp);
                        const vec_n_t<float, 4> w0 = wf[idx * 2];
                        const vec_n_t<float, 4> w1 = wf[idx * 2 + 1];
#pragma unroll
                        for (int j = 0; j < 4; ++j) {
                            out.val[j]     = f2bf((bf2f(vx.val[j]) * sc) * (w0.val[j] + wadd) * mult);
                            out.val[j + 4] = f2bf((bf2f(vx.val[j + 4]) * sc) * (w1.val[j] + wadd) * mult);
                        }
                    } else {
                        const vec_n_t<uint16_t, 8> wb =
                            reinterpret_cast<const vec_n_t<uint16_t, 8>*>(wp)[idx];
#pragma unroll
                        for (int j = 0; j < 8; ++j)
                            out.val[j] = f2bf((bf2f(vx.val[j]) * sc) * (bf2f(wb.val[j]) + wadd) * mult);
                    }
                    yr[idx] = out;
                }
            });
            return RAD_OK;
        }

        const int wg = pick_row_wg(M, n, caps.max_wg_size);
        sycl_submit_1d(*q, (size_t)M * (size_t)wg, (size_t)wg, [=](sycl::nd_item<1> it) {
            const int m = (int)it.get_group_linear_id();
            const int tid = (int)it.get_local_linear_id();
            uint16_t* xr = xp + (int64_t)m * x_ld;
            const uint16_t* ar = ap + (int64_t)m * a_ld;
            float ss = 0.0f;
            for (int i = tid; i < (int)n; i += wg) {
                const uint16_t hx = f2bf(bf2f(xr[i]) + bf2f(ar[i]));
                xr[i] = hx;
                const float v = bf2f(hx);
                ss += v * v;
            }
            ss = sycl::reduce_over_group(it.get_group(), ss, sycl::plus<float>());
            const float sc = sycl::rsqrt(ss / (float)n + eps);
            uint16_t* yr = yp + (int64_t)m * y_ld;
            for (int i = tid; i < (int)n; i += wg) {
                const float g = (w_f32 ? reinterpret_cast<const float*>(wp)[i]
                                       : bf2f(reinterpret_cast<const uint16_t*>(wp)[i])) + wadd;
                yr[i] = f2bf((bf2f(xr[i]) * sc) * g * mult);
            }
        });
        return RAD_OK;
    } catch (...) {
        return RAD_E_DEVICE;
    }
}

/* ================================================================== norm_add_norm */
extern "C" int xpu_rad_norm_add_norm(const RadArgs* a, RadStream stream) {
    auto* q = stream_queue(stream);
    if (!q || !a || a->n_t < 5) return RAD_E_INVAL;
    const RadTensor *x = opt(a, 0), *ta = opt(a, 1), *wa = opt(a, 2), *wy = opt(a, 3), *y = opt(a, 4);
    if (!x || !ta || !wa || !wy || !y) return RAD_E_INVAL;
    if (x->dtype != RAD_BF16 || ta->dtype != RAD_BF16 || y->dtype != RAD_BF16 ||
        (wa->dtype != RAD_F32 && wa->dtype != RAD_BF16) ||
        (wy->dtype != RAD_F32 && wy->dtype != RAD_BF16))
        return RAD_E_DTYPE;

    const int64_t n = geti_or(a, "n", wa->shape[wa->rank - 1]);
    int64_t M = 0, Ma = 0, My = 0;
    const int64_t x_ld = rows_pitch(x, n, &M);
    const int64_t a_ld = rows_pitch(ta, n, &Ma);
    const int64_t y_ld = rows_pitch(y, n, &My);
    if (n <= 0 || x_ld < 0 || a_ld < 0 || y_ld < 0 || M <= 0 || Ma < M || My < M) return RAD_E_STRIDE;

    const float eps = (float)getf_or(a, "eps", 1e-6);
    const bool wa_f32 = (wa->dtype == RAD_F32);
    const bool wy_f32 = (wy->dtype == RAD_F32);
    auto* xp = reinterpret_cast<uint16_t*>(x->data);
    const auto* ap = reinterpret_cast<const uint16_t*>(ta->data);
    const void* wap = wa->data;
    const void* wyp = wy->data;
    auto* yp = reinterpret_cast<uint16_t*>(y->data);

    const int wg = pick_row_wg(M, n, dev_caps(*q).max_wg_size);
    try {
        sycl_submit_1d(*q, (size_t)M * (size_t)wg, (size_t)wg, [=](sycl::nd_item<1> it) {
            const int m = (int)it.get_group_linear_id();
            const int tid = (int)it.get_local_linear_id();
            const uint16_t* ar = ap + (int64_t)m * a_ld;
            uint16_t* xr = xp + (int64_t)m * x_ld;
            uint16_t* yr = yp + (int64_t)m * y_ld;

            float ss = 0.0f;
            for (int i = tid; i < (int)n; i += wg) {
                const float v = bf2f(ar[i]);
                ss += v * v;
            }
            ss = sycl::reduce_over_group(it.get_group(), ss, sycl::plus<float>());
            const float sa = sycl::rsqrt(ss / (float)n + eps);

            ss = 0.0f;
            for (int i = tid; i < (int)n; i += wg) {
                const float g = wa_f32 ? reinterpret_cast<const float*>(wap)[i]
                                       : bf2f(reinterpret_cast<const uint16_t*>(wap)[i]);
                const float t = bf2f(f2bf((bf2f(ar[i]) * sa) * g));
                const uint16_t hx = f2bf(bf2f(xr[i]) + t);
                xr[i] = hx;
                const float xv = bf2f(hx);
                ss += xv * xv;
            }
            ss = sycl::reduce_over_group(it.get_group(), ss, sycl::plus<float>());
            const float sx = sycl::rsqrt(ss / (float)n + eps);
            for (int i = tid; i < (int)n; i += wg) {
                const float g = wy_f32 ? reinterpret_cast<const float*>(wyp)[i]
                                       : bf2f(reinterpret_cast<const uint16_t*>(wyp)[i]);
                yr[i] = f2bf((bf2f(xr[i]) * sx) * g);
            }
        });
        return RAD_OK;
    } catch (...) {
        return RAD_E_DEVICE;
    }
}

/* ================================================================== layernorm */
extern "C" int xpu_rad_layernorm(const RadArgs* a, RadStream stream) {
    auto* q = stream_queue(stream);
    const RadTensor *x = opt(a, 0), *w = opt(a, 1), *b = opt(a, 2), *y = opt(a, 3);
    if (!q || !x || !w || !y) return RAD_E_INVAL;
    if ((x->dtype != RAD_BF16 && x->dtype != RAD_F32) || y->dtype != x->dtype) return RAD_E_DTYPE;

    const int64_t n = geti_or(a, "n", w->shape[w->rank - 1]);
    int64_t M = 0, My = 0;
    const int64_t x_ld = rows_pitch(x, n, &M);
    const int64_t y_ld = rows_pitch(y, n, &My);
    if (n <= 0 || x_ld < 0 || y_ld < 0 || M <= 0 || My < M) return RAD_E_STRIDE;

    const float eps = (float)getf_or(a, "eps", 1e-5);
    const uint32_t xdt = x->dtype, wdt = w->dtype, bdt = b ? b->dtype : RAD_F32;
    const void *xp = x->data, *wp = w->data, *bp = b ? b->data : nullptr;
    void* yp = y->data;
    const int wg = pick_row_wg(M, n, dev_caps(*q).max_wg_size);
    try {
        sycl_submit_1d(*q, (size_t)M * (size_t)wg, (size_t)wg, [=](sycl::nd_item<1> it) {
            const int m = (int)it.get_group_linear_id();
            const int tid = (int)it.get_local_linear_id();
            float sum = 0.0f;
            for (int i = tid; i < (int)n; i += wg) sum += ld_any(xp, (int64_t)m * x_ld + i, xdt);
            const float mean = sycl::reduce_over_group(it.get_group(), sum, sycl::plus<float>()) / (float)n;
            float var = 0.0f;
            for (int i = tid; i < (int)n; i += wg) {
                const float d = ld_any(xp, (int64_t)m * x_ld + i, xdt) - mean;
                var += d * d;
            }
            const float inv = sycl::rsqrt(
                sycl::reduce_over_group(it.get_group(), var, sycl::plus<float>()) / (float)n + eps);
            for (int i = tid; i < (int)n; i += wg) {
                const float xv = ld_any(xp, (int64_t)m * x_ld + i, xdt);
                const float wv = ld_any(wp, i, wdt);
                const float bv = bp ? ld_any(bp, i, bdt) : 0.0f;
                st_any(yp, (int64_t)m * y_ld + i, (xv - mean) * inv * wv + bv, xdt);
            }
        });
        return RAD_OK;
    } catch (...) {
        return RAD_E_DEVICE;
    }
}

/* ================================================================== add / mul / mul_weight / scale */
extern "C" int xpu_rad_add(const RadArgs* a, RadStream stream) {
    auto* q = stream_queue(stream);
    const RadTensor *A = opt(a, 0), *B = opt(a, 1), *Y = opt(a, 2);
    if (!q || !A || !B || !Y) return RAD_E_INVAL;
    if (A->dtype != RAD_BF16 || B->dtype != RAD_BF16 || Y->dtype != RAD_BF16) return RAD_E_DTYPE;
    const int64_t n = geti_or(a, "n", Y->shape[Y->rank - 1]);
    int64_t M = 0, Ma = 0, Mb = 0;
    const int64_t y_ld = rows_pitch(Y, n, &M);
    const int64_t a_ld = rows_pitch(A, n, &Ma);
    if (n <= 0 || y_ld < 0 || a_ld < 0 || M <= 0 || Ma < M) return RAD_E_STRIDE;
    const int64_t b_ld = (numel(B) == n) ? 0 : rows_pitch(B, n, &Mb);
    if (b_ld < 0 || (b_ld > 0 && Mb < M)) return RAD_E_STRIDE;
    const float div = (float)getf_or(a, "div", 1.0);
    const bool has_div = (div != 1.0f);
    const auto *ap = reinterpret_cast<const uint16_t*>(A->data),
               *bp = reinterpret_cast<const uint16_t*>(B->data);
    auto* yp = reinterpret_cast<uint16_t*>(Y->data);
    try {
        if ((n % 8 == 0) && (a_ld % 8 == 0) && (b_ld % 8 == 0) && (y_ld % 8 == 0) &&
            is_aligned16(ap) && is_aligned16(bp) && is_aligned16(yp)) {
            const int nv = (int)(n / 8);
            const int64_t total = M * nv;
            const int64_t av_ld = a_ld / 8, bv_ld = b_ld / 8, yv_ld = y_ld / 8;
            const auto *av = reinterpret_cast<const vec_n_t<uint16_t, 8>*>(ap);
            const auto *bv = reinterpret_cast<const vec_n_t<uint16_t, 8>*>(bp);
            auto* yv = reinterpret_cast<vec_n_t<uint16_t, 8>*>(yp);
            constexpr size_t kWg = 256;
            const size_t global = (size_t)((total + (int64_t)kWg - 1) / (int64_t)kWg) * kWg;
            sycl_submit_1d(*q, global, kWg, [=](sycl::nd_item<1> it) {
                const int64_t idx = (int64_t)it.get_global_linear_id();
                if (idx >= total) return;
                const int64_t m = idx / nv;
                const int64_t c = idx - m * nv;
                const vec_n_t<uint16_t, 8> va = av[m * av_ld + c];
                const vec_n_t<uint16_t, 8> vb = bv[(bv_ld > 0 ? m * bv_ld : 0) + c];
                vec_n_t<uint16_t, 8> vy;
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    uint16_t h = f2bf(bf2f(va.val[j]) + bf2f(vb.val[j]));
                    if (has_div) h = f2bf(bf2f(h) / div);
                    vy.val[j] = h;
                }
                yv[m * yv_ld + c] = vy;
            });
            return RAD_OK;
        }
        sycl_submit(*q, sycl::range<2>((size_t)M, (size_t)n), [=](sycl::id<2> id) {
            const int m = (int)id[0], i = (int)id[1];
            uint16_t h = f2bf(bf2f(ap[(int64_t)m * a_ld + i]) +
                              bf2f(bp[(b_ld > 0 ? (int64_t)m * b_ld : 0) + i]));
            if (has_div) h = f2bf(bf2f(h) / div);
            yp[(int64_t)m * y_ld + i] = h;
        });
        return RAD_OK;
    } catch (...) {
        return RAD_E_DEVICE;
    }
}

extern "C" int xpu_rad_mul(const RadArgs* a, RadStream stream) {
    auto* q = stream_queue(stream);
    const RadTensor *A = opt(a, 0), *B = opt(a, 1), *Y = opt(a, 2);
    if (!q || !A || !B || !Y) return RAD_E_INVAL;
    if (A->dtype != RAD_BF16 || B->dtype != RAD_BF16 || Y->dtype != RAD_BF16) return RAD_E_DTYPE;
    const int64_t n = geti_or(a, "n", Y->shape[Y->rank - 1]);
    int64_t M = 0, Ma = 0, Mb = 0;
    const int64_t y_ld = rows_pitch(Y, n, &M);
    const int64_t a_ld = rows_pitch(A, n, &Ma);
    const int64_t b_ld = (numel(B) == n) ? 0 : rows_pitch(B, n, &Mb);
    if (n <= 0 || y_ld < 0 || a_ld < 0 || b_ld < 0 || M <= 0 || Ma < M || (b_ld > 0 && Mb < M))
        return RAD_E_STRIDE;
    const auto *ap = reinterpret_cast<const uint16_t*>(A->data),
               *bp = reinterpret_cast<const uint16_t*>(B->data);
    auto* yp = reinterpret_cast<uint16_t*>(Y->data);
    try {
        if ((n % 8 == 0) && (a_ld % 8 == 0) && (b_ld % 8 == 0) && (y_ld % 8 == 0) &&
            is_aligned16(ap) && is_aligned16(bp) && is_aligned16(yp)) {
            const int nv = (int)(n / 8);
            const int64_t total = M * nv;
            const int64_t av_ld = a_ld / 8, bv_ld = b_ld / 8, yv_ld = y_ld / 8;
            const auto *av = reinterpret_cast<const vec_n_t<uint16_t, 8>*>(ap);
            const auto *bv = reinterpret_cast<const vec_n_t<uint16_t, 8>*>(bp);
            auto* yv = reinterpret_cast<vec_n_t<uint16_t, 8>*>(yp);
            constexpr size_t kWg = 256;
            const size_t global = (size_t)((total + (int64_t)kWg - 1) / (int64_t)kWg) * kWg;
            sycl_submit_1d(*q, global, kWg, [=](sycl::nd_item<1> it) {
                const int64_t idx = (int64_t)it.get_global_linear_id();
                if (idx >= total) return;
                const int64_t m = idx / nv;
                const int64_t c = idx - m * nv;
                const vec_n_t<uint16_t, 8> va = av[m * av_ld + c];
                const vec_n_t<uint16_t, 8> vb = bv[(bv_ld > 0 ? m * bv_ld : 0) + c];
                vec_n_t<uint16_t, 8> vy;
#pragma unroll
                for (int j = 0; j < 8; ++j) vy.val[j] = f2bf(bf2f(va.val[j]) * bf2f(vb.val[j]));
                yv[m * yv_ld + c] = vy;
            });
            return RAD_OK;
        }
        sycl_submit(*q, sycl::range<2>((size_t)M, (size_t)n), [=](sycl::id<2> id) {
            const int m = (int)id[0], i = (int)id[1];
            yp[(int64_t)m * y_ld + i] = f2bf(bf2f(ap[(int64_t)m * a_ld + i]) *
                                             bf2f(bp[(b_ld > 0 ? (int64_t)m * b_ld : 0) + i]));
        });
        return RAD_OK;
    } catch (...) {
        return RAD_E_DEVICE;
    }
}

extern "C" int xpu_rad_mul_weight(const RadArgs* a, RadStream stream) {
    auto* q = stream_queue(stream);
    const RadTensor *X = opt(a, 0), *W = opt(a, 1), *Y = opt(a, 2);
    if (!q || !X || !W || !Y) return RAD_E_INVAL;
    if (X->dtype != RAD_BF16 || Y->dtype != RAD_BF16 || (W->dtype != RAD_BF16 && W->dtype != RAD_F32))
        return RAD_E_DTYPE;
    const int64_t n = geti_or(a, "n", Y->shape[Y->rank - 1]);
    int64_t M = 0, Mx = 0;
    const int64_t y_ld = rows_pitch(Y, n, &M);
    const int64_t x_ld = rows_pitch(X, n, &Mx);
    if (n <= 0 || y_ld < 0 || x_ld < 0 || M <= 0 || Mx < M) return RAD_E_STRIDE;
    const bool scalar_w = (numel(W) == 1);
    const bool wf32 = (W->dtype == RAD_F32);
    const auto* xp = reinterpret_cast<const uint16_t*>(X->data);
    const void* wp = W->data;
    auto* yp = reinterpret_cast<uint16_t*>(Y->data);
    try {
        sycl_submit(*q, sycl::range<2>((size_t)M, (size_t)n), [=](sycl::id<2> id) {
            const int m = (int)id[0], i = (int)id[1];
            const int wi = scalar_w ? 0 : i;
            const float wv = wf32 ? reinterpret_cast<const float*>(wp)[wi]
                                  : bf2f(reinterpret_cast<const uint16_t*>(wp)[wi]);
            yp[(int64_t)m * y_ld + i] = f2bf(bf2f(xp[(int64_t)m * x_ld + i]) * wv);
        });
        return RAD_OK;
    } catch (...) {
        return RAD_E_DEVICE;
    }
}

extern "C" int xpu_rad_scale(const RadArgs* a, RadStream stream) {
    auto* q = stream_queue(stream);
    const RadTensor *X = opt(a, 0), *Y = opt(a, 1);
    if (!q || !X || !Y) return RAD_E_INVAL;
    if (X->dtype != Y->dtype) return RAD_E_DTYPE;
    const int64_t n = geti_or(a, "n", Y->shape[Y->rank - 1]);
    int64_t M = 0, Mx = 0;
    const int64_t y_ld = rows_pitch(Y, n, &M);
    const int64_t x_ld = rows_pitch(X, n, &Mx);
    if (n <= 0 || y_ld < 0 || x_ld < 0 || M <= 0 || Mx < M) return RAD_E_STRIDE;
    const float sc = (float)getf_or(a, "scale", 1.0);
    const uint32_t dt = X->dtype;
    const void* xp = X->data;
    void* yp = Y->data;
    try {
        sycl_submit(*q, sycl::range<2>((size_t)M, (size_t)n), [=](sycl::id<2> id) {
            const int m = (int)id[0], i = (int)id[1];
            st_any(yp, (int64_t)m * y_ld + i, ld_any(xp, (int64_t)m * x_ld + i, dt) * sc, dt);
        });
        return RAD_OK;
    } catch (...) {
        return RAD_E_DEVICE;
    }
}

/* ================================================================== gated & unary activations
 * Vectorized 16B vec_n_t<uint16_t, 8> + handler-free nd_launch (vllm-xpu-kernels activation_kernels.cpp). */
static int launch_gated_mul(const RadArgs* a, RadStream stream, int act_id) {
    auto* q = stream_queue(stream);
    const RadTensor *GU = opt(a, 0), *Y = opt(a, 1);
    if (!q || !GU || !Y) return RAD_E_INVAL;
    if (GU->dtype != RAD_BF16 || Y->dtype != RAD_BF16) return RAD_E_DTYPE;
    const int64_t n = geti_or(a, "n", Y->shape[Y->rank - 1]);
    int64_t M = 0, Mg = 0;
    const int64_t y_ld = rows_pitch(Y, n, &M);
    const int64_t gu_ld = rows_pitch(GU, 2 * n, &Mg);
    if (n <= 0 || y_ld < 0 || gu_ld < 0 || M <= 0 || Mg < M) return RAD_E_STRIDE;
    const auto* gup = reinterpret_cast<const uint16_t*>(GU->data);
    auto* yp = reinterpret_cast<uint16_t*>(Y->data);
    try {
        if ((n % 8 == 0) && (gu_ld % 8 == 0) && (y_ld % 8 == 0) &&
            is_aligned16(gup) && is_aligned16(yp)) {
            const int nv = (int)(n / 8);
            const int64_t total = M * nv;
            const int64_t guv_ld = gu_ld / 8, yv_ld = y_ld / 8;
            const auto* guv = reinterpret_cast<const vec_n_t<uint16_t, 8>*>(gup);
            auto* yv = reinterpret_cast<vec_n_t<uint16_t, 8>*>(yp);
            constexpr size_t kWg = 256;
            const size_t global = (size_t)((total + (int64_t)kWg - 1) / (int64_t)kWg) * kWg;
            sycl_submit_1d(*q, global, kWg, [=](sycl::nd_item<1> it) {
                const int64_t idx = (int64_t)it.get_global_linear_id();
                if (idx >= total) return;
                const int64_t m = idx / nv;
                const int64_t c = idx - m * nv;
                const vec_n_t<uint16_t, 8> vg = guv[m * guv_ld + c];
                const vec_n_t<uint16_t, 8> vu = guv[m * guv_ld + nv + c];
                vec_n_t<uint16_t, 8> vy;
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const float ga = bf2f(f2bf(eval_act(bf2f(vg.val[j]), act_id)));
                    vy.val[j] = f2bf(ga * bf2f(vu.val[j]));
                }
                yv[m * yv_ld + c] = vy;
            });
            return RAD_OK;
        }
        sycl_submit(*q, sycl::range<2>((size_t)M, (size_t)n), [=](sycl::id<2> id) {
            const int m = (int)id[0], i = (int)id[1];
            const float g = bf2f(gup[(int64_t)m * gu_ld + i]);
            const float u = bf2f(gup[(int64_t)m * gu_ld + n + i]);
            const float ga = bf2f(f2bf(eval_act(g, act_id)));
            yp[(int64_t)m * y_ld + i] = f2bf(ga * u);
        });
        return RAD_OK;
    } catch (...) {
        return RAD_E_DEVICE;
    }
}

extern "C" int xpu_rad_silu_mul(const RadArgs* a, RadStream s) { return launch_gated_mul(a, s, 0); }
extern "C" int xpu_rad_gelu_mul(const RadArgs* a, RadStream s) { return launch_gated_mul(a, s, 2); }

extern "C" int xpu_rad_act_mul(const RadArgs* a, RadStream stream) {
    auto* q = stream_queue(stream);
    const RadTensor *A = opt(a, 0), *B = opt(a, 1), *Y = opt(a, 2);
    if (!q || !A || !B || !Y) return RAD_E_INVAL;
    if (A->dtype != RAD_BF16 || B->dtype != RAD_BF16 || Y->dtype != RAD_BF16) return RAD_E_DTYPE;
    const char* acts = gets(a, "act");
    int act_id = 0;
    if (acts) {
        if (std::strcmp(acts, "silu") == 0) act_id = 0;
        else if (std::strcmp(acts, "gelu") == 0) act_id = 1;
        else if (std::strcmp(acts, "gelu_tanh") == 0) act_id = 2;
        else if (std::strcmp(acts, "sigmoid") == 0) act_id = 3;
        else if (std::strcmp(acts, "quick_gelu") == 0) act_id = 4;
        else if (std::strcmp(acts, "relu") == 0) act_id = 5;
        else return RAD_E_UNSUPPORTED;
    }
    const int64_t n = geti_or(a, "n", Y->shape[Y->rank - 1]);
    int64_t M = 0, Ma = 0, Mb = 0;
    const int64_t y_ld = rows_pitch(Y, n, &M);
    const int64_t a_ld = rows_pitch(A, n, &Ma);
    const int64_t b_ld = rows_pitch(B, n, &Mb);
    if (n <= 0 || y_ld < 0 || a_ld < 0 || b_ld < 0 || M <= 0 || Ma < M || Mb < M) return RAD_E_STRIDE;
    const auto *ap = reinterpret_cast<const uint16_t*>(A->data),
               *bp = reinterpret_cast<const uint16_t*>(B->data);
    auto* yp = reinterpret_cast<uint16_t*>(Y->data);
    try {
        if ((n % 8 == 0) && (a_ld % 8 == 0) && (b_ld % 8 == 0) && (y_ld % 8 == 0) &&
            is_aligned16(ap) && is_aligned16(bp) && is_aligned16(yp)) {
            const int nv = (int)(n / 8);
            const int64_t total = M * nv;
            const int64_t av_ld = a_ld / 8, bv_ld = b_ld / 8, yv_ld = y_ld / 8;
            const auto *av = reinterpret_cast<const vec_n_t<uint16_t, 8>*>(ap);
            const auto *bv = reinterpret_cast<const vec_n_t<uint16_t, 8>*>(bp);
            auto* yv = reinterpret_cast<vec_n_t<uint16_t, 8>*>(yp);
            constexpr size_t kWg = 256;
            const size_t global = (size_t)((total + (int64_t)kWg - 1) / (int64_t)kWg) * kWg;
            sycl_submit_1d(*q, global, kWg, [=](sycl::nd_item<1> it) {
                const int64_t idx = (int64_t)it.get_global_linear_id();
                if (idx >= total) return;
                const int64_t m = idx / nv;
                const int64_t c = idx - m * nv;
                const vec_n_t<uint16_t, 8> va = av[m * av_ld + c];
                const vec_n_t<uint16_t, 8> vb = bv[m * bv_ld + c];
                vec_n_t<uint16_t, 8> vy;
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const float g = bf2f(f2bf(eval_act(bf2f(va.val[j]), act_id)));
                    vy.val[j] = f2bf(g * bf2f(vb.val[j]));
                }
                yv[m * yv_ld + c] = vy;
            });
            return RAD_OK;
        }
        sycl_submit(*q, sycl::range<2>((size_t)M, (size_t)n), [=](sycl::id<2> id) {
            const int m = (int)id[0], i = (int)id[1];
            const float g = bf2f(f2bf(eval_act(bf2f(ap[(int64_t)m * a_ld + i]), act_id)));
            yp[(int64_t)m * y_ld + i] = f2bf(g * bf2f(bp[(int64_t)m * b_ld + i]));
        });
        return RAD_OK;
    } catch (...) {
        return RAD_E_DEVICE;
    }
}

static int launch_unary_act(const RadArgs* a, RadStream stream, int act_id) {
    auto* q = stream_queue(stream);
    const RadTensor *X = opt(a, 0), *Y = opt(a, 1);
    if (!q || !X || !Y) return RAD_E_INVAL;
    if (X->dtype != Y->dtype) return RAD_E_DTYPE;
    const int64_t n = geti_or(a, "n", Y->shape[Y->rank - 1]);
    int64_t M = 0, Mx = 0;
    const int64_t y_ld = rows_pitch(Y, n, &M);
    const int64_t x_ld = rows_pitch(X, n, &Mx);
    if (n <= 0 || y_ld < 0 || x_ld < 0 || M <= 0 || Mx < M) return RAD_E_STRIDE;
    const uint32_t dt = X->dtype;
    const void* xp = X->data;
    void* yp = Y->data;
    try {
        sycl_submit(*q, sycl::range<2>((size_t)M, (size_t)n), [=](sycl::id<2> id) {
            const int m = (int)id[0], i = (int)id[1];
            const float v = ld_any(xp, (int64_t)m * x_ld + i, dt);
            st_any(yp, (int64_t)m * y_ld + i, eval_act(v, act_id), dt);
        });
        return RAD_OK;
    } catch (...) {
        return RAD_E_DEVICE;
    }
}

extern "C" int xpu_rad_silu(const RadArgs* a, RadStream s)      { return launch_unary_act(a, s, 0); }
extern "C" int xpu_rad_gelu(const RadArgs* a, RadStream s)      { return launch_unary_act(a, s, 1); }
extern "C" int xpu_rad_gelu_tanh(const RadArgs* a, RadStream s) { return launch_unary_act(a, s, 2); }
extern "C" int xpu_rad_sigmoid(const RadArgs* a, RadStream s)   { return launch_unary_act(a, s, 3); }

extern "C" int xpu_rad_softmax(const RadArgs* a, RadStream stream) {
    auto* q = stream_queue(stream);
    const RadTensor *X = opt(a, 0), *Y = opt(a, 1);
    if (!q || !X || !Y) return RAD_E_INVAL;
    if (X->dtype != Y->dtype) return RAD_E_DTYPE;
    const int64_t n = geti_or(a, "n", Y->shape[Y->rank - 1]);
    int64_t M = 0, Mx = 0;
    const int64_t y_ld = rows_pitch(Y, n, &M);
    const int64_t x_ld = rows_pitch(X, n, &Mx);
    if (n <= 0 || y_ld < 0 || x_ld < 0 || M <= 0 || Mx < M) return RAD_E_STRIDE;
    const uint32_t dt = X->dtype;
    const void* xp = X->data;
    void* yp = Y->data;
    const int wg = pick_row_wg(M, n, dev_caps(*q).max_wg_size);
    try {
        sycl_submit_1d(*q, (size_t)M * (size_t)wg, (size_t)wg, [=](sycl::nd_item<1> it) {
            const int m = (int)it.get_group_linear_id();
            const int tid = (int)it.get_local_linear_id();
            float mx = -1e38f;
            for (int i = tid; i < (int)n; i += wg) {
                const float v = ld_any(xp, (int64_t)m * x_ld + i, dt);
                if (v > mx) mx = v;
            }
            const float rmax = sycl::reduce_over_group(it.get_group(), mx, sycl::maximum<float>());
            float sum = 0.0f;
            for (int i = tid; i < (int)n; i += wg)
                sum += sycl::exp(ld_any(xp, (int64_t)m * x_ld + i, dt) - rmax);
            const float total = sycl::reduce_over_group(it.get_group(), sum, sycl::plus<float>());
            const float inv = total > 0.0f ? (1.0f / total) : 0.0f;
            for (int i = tid; i < (int)n; i += wg)
                st_any(yp, (int64_t)m * y_ld + i,
                       sycl::exp(ld_any(xp, (int64_t)m * x_ld + i, dt) - rmax) * inv, dt);
        });
        return RAD_OK;
    } catch (...) {
        return RAD_E_DEVICE;
    }
}

/* ================================================================== cast & embed_lookup */
extern "C" int xpu_rad_cast(const RadArgs* a, RadStream stream) {
    auto* q = stream_queue(stream);
    const RadTensor *X = opt(a, 0), *Y = opt(a, 1);
    if (!q || !X || !Y) return RAD_E_INVAL;
    const int64_t n = geti_or(a, "n", Y->shape[Y->rank - 1]);
    int64_t M = 0, Mx = 0;
    const int64_t y_ld = rows_pitch(Y, n, &M);
    const int64_t x_ld = rows_pitch(X, n, &Mx);
    if (n <= 0 || y_ld < 0 || x_ld < 0 || M <= 0 || Mx < M) return RAD_E_STRIDE;
    const uint32_t xdt = X->dtype, ydt = Y->dtype;
    const void* xp = X->data;
    void* yp = Y->data;
    try {
        sycl_submit(*q, sycl::range<2>((size_t)M, (size_t)n), [=](sycl::id<2> id) {
            const int m = (int)id[0], i = (int)id[1];
            st_any(yp, (int64_t)m * y_ld + i, ld_any(xp, (int64_t)m * x_ld + i, xdt), ydt);
        });
        return RAD_OK;
    } catch (...) {
        return RAD_E_DEVICE;
    }
}

extern "C" int xpu_rad_embed_lookup(const RadArgs* a, RadStream stream) {
    auto* q = stream_queue(stream);
    const RadTensor *TOK = opt(a, 0), *W = opt(a, 1), *X = opt(a, 2);
    if (!q || !TOK || !W || !X) return RAD_E_INVAL;
    if (TOK->dtype != RAD_I32) return RAD_E_DTYPE;
    const int64_t n_embd = geti_or(a, "n_embd", W->shape[W->rank - 1]);
    const int64_t n_vocab = geti_or(a, "n_vocab", W->shape[W->rank - 2]);
    const int64_t vocab_off = geti_or(a, "vocab_offset", 0);
    const float mult = (float)getf_or(a, "mult", 1.0) * (float)getf_or(a, "wscale", 1.0);
    int64_t M = 0, Mw = 0;
    const int64_t x_ld = rows_pitch(X, n_embd, &M);
    const int64_t w_ld = rows_pitch(W, n_embd, &Mw);
    if (n_embd <= 0 || n_vocab <= 0 || x_ld < 0 || w_ld < 0 || M <= 0 || numel(TOK) < M || Mw < n_vocab)
        return RAD_E_STRIDE;
    const uint32_t wdt = W->dtype, xdt = X->dtype;
    const auto* tokp = reinterpret_cast<const int32_t*>(TOK->data);
    const void* wp = W->data;
    void* xp = X->data;
    try {
        if (wdt == RAD_BF16 && xdt == RAD_BF16 && (n_embd % 8 == 0) && (x_ld % 8 == 0) &&
            (w_ld % 8 == 0) && is_aligned16(wp) && is_aligned16(xp)) {
            const int nv = (int)(n_embd / 8);
            const int64_t total = M * nv;
            const int64_t xv_ld = x_ld / 8, wv_ld = w_ld / 8;
            const auto* wv = reinterpret_cast<const vec_n_t<uint16_t, 8>*>(wp);
            auto* xv = reinterpret_cast<vec_n_t<uint16_t, 8>*>(xp);
            const bool do_scale = (mult != 1.0f);
            constexpr size_t kWg = 256;
            const size_t global = (size_t)((total + (int64_t)kWg - 1) / (int64_t)kWg) * kWg;
            sycl_submit_1d(*q, global, kWg, [=](sycl::nd_item<1> it) {
                const int64_t idx = (int64_t)it.get_global_linear_id();
                if (idx >= total) return;
                const int64_t m = idx / nv;
                const int64_t c = idx - m * nv;
                const int64_t tid = (int64_t)tokp[m] - vocab_off;
                vec_n_t<uint16_t, 8> out{};
                if (tid >= 0 && tid < n_vocab) {
                    const vec_n_t<uint16_t, 8> vw = wv[tid * wv_ld + c];
                    if (do_scale) {
#pragma unroll
                        for (int j = 0; j < 8; ++j) out.val[j] = f2bf(bf2f(vw.val[j]) * mult);
                    } else {
                        out = vw;
                    }
                }
                xv[m * xv_ld + c] = out;
            });
            return RAD_OK;
        }
        sycl_submit(*q, sycl::range<2>((size_t)M, (size_t)n_embd), [=](sycl::id<2> id) {
            const int m = (int)id[0], i = (int)id[1];
            const int64_t tid = (int64_t)tokp[m] - vocab_off;
            float v = 0.0f;
            if (tid >= 0 && tid < n_vocab) v = ld_any(wp, tid * w_ld + i, wdt) * mult;
            st_any(xp, (int64_t)m * x_ld + i, v, xdt);
        });
        return RAD_OK;
    } catch (...) {
        return RAD_E_DEVICE;
    }
}

/* ================================================================== rope & qk_norm_rope
 * Adapted from vllm-xpu-kernels csrc/pos_encoding_kernels.cpp (1D flattened vectorized
 * Q+K dispatch with 32-bit index math & LLC-aware WG sizing) and csrc/fused_qknorm_rope.cpp
 * (register-only 32-lane sub-group QK-norm + interleaved zero-shuffle NeoX RoPE). */
extern "C" int xpu_rad_rope(const RadArgs* a, RadStream stream) {
    auto* q = stream_queue(stream);
    if (!q || !a || a->n_t < 2) return RAD_E_INVAL;
    const RadTensor *qkv = opt(a, 0), *pos = opt(a, 1);
    if (!qkv || !pos) return RAD_E_INVAL;
    if (qkv->dtype != RAD_BF16 || (pos->dtype != RAD_I32 && pos->dtype != RAD_U32 && pos->dtype != RAD_F32))
        return RAD_E_DTYPE;

    const int64_t head_dim = geti_or(a, "head_dim", 0);
    const int64_t n_head = geti_or(a, "n_head", 0);
    const int64_t n_head_kv = geti_or(a, "n_head_kv", 0);
    const int64_t rot = geti_or(a, "rotary_dim", head_dim);
    if (head_dim <= 0 || n_head <= 0 || rot <= 0 || rot > head_dim || (rot & 1)) return RAD_E_SHAPE;

    const char* mode_s = gets(a, "mode");
    const bool gptj = (mode_s && std::strcmp(mode_s, "gptj") == 0);
    const bool neox = (!mode_s || std::strcmp(mode_s, "neox") == 0);
    if (!gptj && !neox) return RAD_E_UNSUPPORTED;

    const int64_t n_rot_heads = n_head + n_head_kv;
    const int64_t total_cols = qkv->rank >= 2 ? qkv->shape[qkv->rank - 1] : 0;
    const int64_t lane = (qkv->rank == 2) ? total_cols : (n_rot_heads * head_dim);
    int64_t M = 0;
    const int64_t ld = rows_pitch(qkv, lane, &M);
    if (ld < 0 || M <= 0 || lane < n_rot_heads * head_dim) return RAD_E_STRIDE;

    const float theta = (float)getf_or(a, "theta", 10000.0);
    const float rscale = (float)getf_or(a, "scale", 1.0);
    const float div = rscale != 0.0f ? rscale : 1.0f;
    const bool pos_f32 = (pos->dtype == RAD_F32);
    const int64_t half = rot / 2;
    const float neg_log2_theta_inv_rot = -std::log2f(theta) / (float)rot;

    auto* qkvp = reinterpret_cast<uint16_t*>(qkv->data);
    const void* posp = pos->data;
    const auto& caps = dev_caps(*q);
    try {
        /* 1D flattened vectorized path for large prefill (4 rotation pairs per lane);
         * for decode / small batches (total_pairs <= 65536), 1 pair per lane keeps all EUs
         * saturated and avoids 4x sequential transcendental latency. */
        const int64_t total_pairs = M * n_rot_heads * half;
        const bool can_vec4 = (total_pairs > 65536) && (half % 4 == 0) && (head_dim % 8 == 0) &&
                              (ld % 8 == 0) && is_aligned16(qkvp) &&
                              (total_pairs / 4) < 0x70000000LL;
        if (can_vec4) {
            const int vecs_per_head = (int)(half / 4);
            const int vecs_per_tok = (int)(n_rot_heads * vecs_per_head);
            const int total_vecs = (int)(M * vecs_per_tok);
            const int wg = (total_pairs * 4 > 2 * caps.llc_bytes && caps.simd32_wg_cap >= 512)
                               ? std::min(caps.simd32_wg_cap, 1024)
                               : std::min(caps.simd32_wg_cap, 256);
            const size_t global = (size_t)((total_vecs + wg - 1) / wg) * (size_t)wg;
            sycl_submit_1d(*q, global, (size_t)wg, [=](sycl::nd_item<1> it) {
                const int idx = (int)it.get_global_linear_id();
                if (idx >= total_vecs) return;
                const int m = idx / vecs_per_tok;
                const int rem = idx - m * vecs_per_tok;
                const int hh = rem / vecs_per_head;
                const int i0 = (rem - hh * vecs_per_head) * 4;
                const float p = (pos_f32 ? reinterpret_cast<const float*>(posp)[m]
                                         : (float)reinterpret_cast<const int32_t*>(posp)[m]) / div;
                uint16_t* h = qkvp + (int64_t)m * ld + (int64_t)hh * head_dim;
                if (!gptj) {
                    vec_n_t<uint16_t, 4> vx = *reinterpret_cast<const vec_n_t<uint16_t, 4>*>(h + i0);
                    vec_n_t<uint16_t, 4> vy = *reinterpret_cast<const vec_n_t<uint16_t, 4>*>(h + i0 + (int)half);
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const float ang = p * sycl::exp2((float)(2 * (i0 + j)) * neg_log2_theta_inv_rot);
                        float cs = 0.0f;
                        const float sn = sycl::sincos(ang, &cs);
                        const float x0 = bf2f(vx.val[j]), x1 = bf2f(vy.val[j]);
                        vx.val[j] = f2bf(x0 * cs - x1 * sn);
                        vy.val[j] = f2bf(x0 * sn + x1 * cs);
                    }
                    *reinterpret_cast<vec_n_t<uint16_t, 4>*>(h + i0) = vx;
                    *reinterpret_cast<vec_n_t<uint16_t, 4>*>(h + i0 + (int)half) = vy;
                } else {
                    vec_n_t<uint16_t, 8> vv = *reinterpret_cast<const vec_n_t<uint16_t, 8>*>(h + 2 * i0);
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const float ang = p * sycl::exp2((float)(2 * (i0 + j)) * neg_log2_theta_inv_rot);
                        float cs = 0.0f;
                        const float sn = sycl::sincos(ang, &cs);
                        const float x0 = bf2f(vv.val[2 * j]), x1 = bf2f(vv.val[2 * j + 1]);
                        vv.val[2 * j]     = f2bf(x0 * cs - x1 * sn);
                        vv.val[2 * j + 1] = f2bf(x0 * sn + x1 * cs);
                    }
                    *reinterpret_cast<vec_n_t<uint16_t, 8>*>(h + 2 * i0) = vv;
                }
            });
            return RAD_OK;
        }

        const int pairs_per_head = (int)half;
        const int pairs_per_tok = (int)(n_rot_heads * half);
        const int wg = (total_pairs <= 256) ? 64 : 128;
        const size_t global = (size_t)((total_pairs + wg - 1) / wg) * (size_t)wg;
        sycl_submit_1d(*q, global, (size_t)wg, [=](sycl::nd_item<1> it) {
            const int64_t idx = (int64_t)it.get_global_linear_id();
            if (idx >= total_pairs) return;
            const int m = (int)(idx / pairs_per_tok);
            const int rem = (int)(idx - (int64_t)m * pairs_per_tok);
            const int hh = rem / pairs_per_head;
            const int i = rem - hh * pairs_per_head;
            const float p = (pos_f32 ? reinterpret_cast<const float*>(posp)[m]
                                     : (float)reinterpret_cast<const int32_t*>(posp)[m]) / div;
            const float ang = p * sycl::exp2((float)(2 * i) * neg_log2_theta_inv_rot);
            float cs = 0.0f;
            const float sn = sycl::sincos(ang, &cs);
            uint16_t* h = qkvp + (int64_t)m * ld + (int64_t)hh * head_dim;
            const int i0 = gptj ? (2 * i) : i;
            const int i1 = gptj ? (2 * i + 1) : (i + pairs_per_head);
            const float x0 = bf2f(h[i0]), x1 = bf2f(h[i1]);
            h[i0] = f2bf(x0 * cs - x1 * sn);
            h[i1] = f2bf(x0 * sn + x1 * cs);
        });
        return RAD_OK;
    } catch (...) {
        return RAD_E_DEVICE;
    }
}

/* Fused QK-norm + RoPE: register-only 32-lane sub-group kernel (zero SLM, zero work-group
 * barriers, interleaved NeoX zero-shuffle path adapted from vllm-xpu-kernels fused_qknorm_rope.cpp). */
template <int HEAD_DIM>
static int launch_qk_norm_rope_sg32(sycl::queue& q, uint16_t* qkvp, const void* posp,
                                    const void* qwp, const void* kwp, int M, int64_t ld,
                                    int n_head, int n_rope, int n_norm, int rot, int freq_den, bool gptj,
                                    bool pos_f32, bool wf32, float theta, float eps,
                                    float div, float wadd) {
    constexpr int kSg = 32;
    constexpr int kNept = HEAD_DIM / kSg;
    constexpr int kHalfNept = kNept / 2;
    constexpr int kHalf = HEAD_DIM / 2;
    constexpr int kWg = 256;
    constexpr int kSgsPerWg = kWg / kSg;
    const int total_sgs = M * n_norm;
    const size_t nwg = (size_t)((total_sgs + kSgsPerWg - 1) / kSgsPerWg);
    const bool interleave_neox = (!gptj && rot == HEAD_DIM);
    const float inv_rot = freq_den > 0 ? (1.0f / (float)freq_den) : 0.0f;
    try {
        sycl_submit_1d(q, nwg * kWg, kWg,
                       [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(kSg)]] {
            auto sg = it.get_sub_group();
            const int lane = (int)sg.get_local_linear_id();
            const int gsg = (int)it.get_group_linear_id() * kSgsPerWg + (int)sg.get_group_linear_id();
            if (gsg >= total_sgs) return;
            const int m = gsg / n_norm;
            const int hh = gsg - m * n_norm;
            const bool is_v = (hh >= n_rope);
            const void* w = (hh < n_head) ? qwp : kwp;
            uint16_t* hr = qkvp + (int64_t)m * ld + (int64_t)hh * HEAD_DIM;

            auto ld_w = [&](int d) -> float {
                if (is_v || !w) return 1.0f;
                return (wf32 ? reinterpret_cast<const float*>(w)[d]
                             : bf2f(reinterpret_cast<const uint16_t*>(w)[d])) + wadd;
            };

            if (interleave_neox) {
                /* Zero-shuffle interleaved NeoX: lane owns [d] and [d + HEAD_DIM/2]. */
                float ef[kHalfNept], ep[kHalfNept];
                float ss = 0.0f;
#pragma unroll
                for (int j = 0; j < kHalfNept; ++j) {
                    const int d = lane * kHalfNept + j;
                    ef[j] = bf2f(hr[d]);
                    ep[j] = bf2f(hr[d + kHalf]);
                    ss += ef[j] * ef[j] + ep[j] * ep[j];
                }
                ss = sycl::reduce_over_group(sg, ss, sycl::plus<float>());
                const float sc = sycl::rsqrt(ss / (float)HEAD_DIM + eps);
                const float p = !is_v ? ((pos_f32 ? reinterpret_cast<const float*>(posp)[m]
                                                  : (float)reinterpret_cast<const int32_t*>(posp)[m]) / div)
                                      : 0.0f;
#pragma unroll
                for (int j = 0; j < kHalfNept; ++j) {
                    const int d = lane * kHalfNept + j;
                    float nf = bf2f(f2bf(ef[j] * sc * ld_w(d)));
                    float np = bf2f(f2bf(ep[j] * sc * ld_w(d + kHalf)));
                    if (!is_v) {
                        const float ang = p / sycl::pow(theta, (float)(2 * d) * inv_rot);
                        const float sn = sycl::sin(ang), cs = sycl::cos(ang);
                        const float r0 = nf * cs - np * sn;
                        const float r1 = nf * sn + np * cs;
                        nf = r0;
                        np = r1;
                    }
                    hr[d]         = f2bf(nf);
                    hr[d + kHalf] = f2bf(np);
                }
                return;
            }

            /* Contiguous per-lane path (GPT-J or partial NeoX). */
            float el[kNept];
            float ss = 0.0f;
#pragma unroll
            for (int j = 0; j < kNept; ++j) {
                const int d = lane * kNept + j;
                el[j] = bf2f(hr[d]);
                ss += el[j] * el[j];
            }
            ss = sycl::reduce_over_group(sg, ss, sycl::plus<float>());
            const float sc = sycl::rsqrt(ss / (float)HEAD_DIM + eps);
#pragma unroll
            for (int j = 0; j < kNept; ++j) {
                const int d = lane * kNept + j;
                el[j] = bf2f(f2bf(el[j] * sc * ld_w(d)));
            }
            if (!is_v && rot > 0) {
                const float p = (pos_f32 ? reinterpret_cast<const float*>(posp)[m]
                                         : (float)reinterpret_cast<const int32_t*>(posp)[m]) / div;
                const int rot_lanes = rot / kNept;
                if (gptj) {
                    if (lane < rot_lanes) {
#pragma unroll
                        for (int j = 0; j < kHalfNept; ++j) {
                            const int pair_idx = (lane * kNept + 2 * j) >> 1;
                            const float ang = p / sycl::pow(theta, (float)(2 * pair_idx) * inv_rot);
                            const float sn = sycl::sin(ang), cs = sycl::cos(ang);
                            const float x0 = el[2 * j], x1 = el[2 * j + 1];
                            el[2 * j]     = x0 * cs - x1 * sn;
                            el[2 * j + 1] = x0 * sn + x1 * cs;
                        }
                    }
                } else {
                    const int pair_off = (rot / 2) / kNept;
#pragma unroll
                    for (int j = 0; j < kNept; ++j) {
                        const float partner = sycl::permute_group_by_xor(sg, el[j], pair_off);
                        if (lane < rot_lanes) {
                            const float sign = (lane < pair_off) ? -1.0f : 1.0f;
                            const int dim = lane * kNept + j;
                            const int half_d = (dim < rot / 2) ? dim : (dim - rot / 2);
                            const float ang = p / sycl::pow(theta, (float)(2 * half_d) * inv_rot);
                            const float sn = sycl::sin(ang), cs = sycl::cos(ang);
                            el[j] = el[j] * cs + sign * partner * sn;
                        }
                    }
                }
            }
#pragma unroll
            for (int j = 0; j < kNept; ++j) hr[lane * kNept + j] = f2bf(el[j]);
        });
        return RAD_OK;
    } catch (...) {
        return RAD_E_DEVICE;
    }
}

extern "C" int xpu_rad_qk_norm_rope(const RadArgs* a, RadStream stream) {
    auto* q = stream_queue(stream);
    if (!q || !a || a->n_t < 4) return RAD_E_INVAL;
    const RadTensor *qkv = opt(a, 0), *pos = opt(a, 1), *qw = opt(a, 2), *kw = opt(a, 3);
    if (!qkv || !pos) return RAD_E_INVAL;
    if (qkv->dtype != RAD_BF16) return RAD_E_DTYPE;

    const int64_t head_dim = geti_or(a, "head_dim", 0);
    const int64_t n_head = geti_or(a, "n_head", 0);
    const int64_t n_head_kv = geti_or(a, "n_head_kv", 0);
    const int64_t rot = geti_or(a, "rotary_dim", head_dim);
    const int v_norm = (int)geti_or(a, "v_norm", 0);
    if (head_dim <= 0 || head_dim > 512 || n_head <= 0 || n_head_kv <= 0) return RAD_E_SHAPE;

    const char* mode_s = gets(a, "mode");
    const bool gptj = (mode_s && std::strcmp(mode_s, "gptj") == 0);
    const char* ladder_s = gets(a, "ladder");
    const int freq_den = (ladder_s && std::strcmp(ladder_s, "head") == 0) ? (int)head_dim : (int)rot;
    const int64_t n_rope = n_head + n_head_kv;
    const int64_t n_norm = n_rope + (v_norm ? n_head_kv : 0);
    const int64_t lane = (n_head + 2 * n_head_kv) * head_dim;
    int64_t M = 0;
    const int64_t ld = rows_pitch(qkv, lane, &M);
    if (ld < 0 || M <= 0) return RAD_E_STRIDE;

    const float theta = (float)getf_or(a, "theta", 10000.0);
    const float eps = (float)getf_or(a, "eps", 1e-6);
    const float rscale = (float)getf_or(a, "scale", 1.0);
    const float div = rscale != 0.0f ? rscale : 1.0f;
    const float wadd = (float)getf_or(a, "wadd", 0.0);
    const bool pos_f32 = (pos->dtype == RAD_F32);
    const bool wf32 = (qw ? qw->dtype == RAD_F32 : (kw ? kw->dtype == RAD_F32 : true));

    auto* qkvp = reinterpret_cast<uint16_t*>(qkv->data);
    const void* posp = pos->data;
    const void* qwp = qw ? qw->data : nullptr;
    const void* kwp = kw ? kw->data : nullptr;

    /* Fast register-only SG32 path for standard head_dims (64, 128, 256, 512). */
    const auto& caps = dev_caps(*q);
    if (caps.has_sg32) {
        const bool rot_ok = (rot == 0) || (rot == head_dim) ||
                            (freq_den == (int)rot &&
                             ((gptj && (rot % (head_dim / 32) == 0)) ||
                              (!gptj && (rot % (2 * (head_dim / 32)) == 0) &&
                               (((rot / 2) / (head_dim / 32)) & (((rot / 2) / (head_dim / 32)) - 1)) == 0)));
        if (rot_ok) {
            if (head_dim == 64)
                return launch_qk_norm_rope_sg32<64>(*q, qkvp, posp, qwp, kwp, (int)M, ld,
                    (int)n_head, (int)n_rope, (int)n_norm, (int)rot, freq_den, gptj, pos_f32, wf32,
                    theta, eps, div, wadd);
            if (head_dim == 128)
                return launch_qk_norm_rope_sg32<128>(*q, qkvp, posp, qwp, kwp, (int)M, ld,
                    (int)n_head, (int)n_rope, (int)n_norm, (int)rot, freq_den, gptj, pos_f32, wf32,
                    theta, eps, div, wadd);
            if (head_dim == 256)
                return launch_qk_norm_rope_sg32<256>(*q, qkvp, posp, qwp, kwp, (int)M, ld,
                    (int)n_head, (int)n_rope, (int)n_norm, (int)rot, freq_den, gptj, pos_f32, wf32,
                    theta, eps, div, wadd);
            if (head_dim == 512)
                return launch_qk_norm_rope_sg32<512>(*q, qkvp, posp, qwp, kwp, (int)M, ld,
                    (int)n_head, (int)n_rope, (int)n_norm, (int)rot, freq_den, gptj, pos_f32, wf32,
                    theta, eps, div, wadd);
        }
    }

    constexpr int kWg = 64;
    const size_t nwg = (size_t)M * (size_t)n_norm;
    try {
        q->submit([&](sycl::handler& h) {
            sycl::local_accessor<float, 1> sBuf(sycl::range<1>(512), h);
            h.parallel_for(sycl::nd_range<1>(nwg * kWg, kWg), [=](sycl::nd_item<1> it) {
                const int bidx = (int)it.get_group_linear_id();
                const int tid = (int)it.get_local_linear_id();
                const int m = bidx / (int)n_norm;
                const int hh = bidx - m * (int)n_norm;
                uint16_t* hr = qkvp + (int64_t)m * ld + (int64_t)hh * head_dim;

                float ss = 0.0f;
                for (int d = tid; d < (int)head_dim; d += kWg) {
                    const float v = bf2f(hr[d]);
                    sBuf[d] = v;
                    ss += v * v;
                }
                ss = sycl::reduce_over_group(it.get_group(), ss, sycl::plus<float>());
                const float sc = sycl::rsqrt(ss / (float)head_dim + eps);
                const bool is_v = (hh >= (int)n_rope);
                const void* w = (hh < (int)n_head) ? qwp : kwp;
                for (int d = tid; d < (int)head_dim; d += kWg) {
                    float g = 1.0f;
                    if (!is_v && w)
                        g = (wf32 ? reinterpret_cast<const float*>(w)[d]
                                  : bf2f(reinterpret_cast<const uint16_t*>(w)[d])) + wadd;
                    sBuf[d] = bf2f(f2bf(sBuf[d] * sc * g));
                }
                sycl::group_barrier(it.get_group());

                if (!is_v && rot > 0) {
                    const float p = (pos_f32 ? reinterpret_cast<const float*>(posp)[m]
                                             : (float)reinterpret_cast<const int32_t*>(posp)[m]) / div;
                    const int nfreq = (int)(rot / 2);
                    const int rot_l = (!gptj && freq_den == (int)head_dim && rot < head_dim)
                                      ? (int)head_dim : (int)rot;
                    const int half = rot_l / 2;
                    for (int i = tid; i < half; i += kWg) {
                        const float ang = (i < nfreq)
                            ? (p / sycl::pow(theta, (float)(2 * i) / (float)freq_den))
                            : 0.0f;
                        const float sn = sycl::sin(ang), cs = sycl::cos(ang);
                        const int i0 = gptj ? (2 * i) : i;
                        const int i1 = gptj ? (2 * i + 1) : (i + half);
                        const float x0 = sBuf[i0], x1 = sBuf[i1];
                        sBuf[i0] = x0 * cs - x1 * sn;
                        sBuf[i1] = x0 * sn + x1 * cs;
                    }
                    sycl::group_barrier(it.get_group());
                }
                for (int d = tid; d < (int)head_dim; d += kWg) hr[d] = f2bf(sBuf[d]);
            });
        });
        return RAD_OK;
    } catch (...) {
        return RAD_E_DEVICE;
    }
}

/* ================================================================== qkv_norm_rope (+ kv_store)
 * Fused separate Q/K/V per-head RMSNorm + optional V weightless RMSNorm (or v_from_k) +
 * NeoX RoPE (rotary or head ladder) + optional BF16/I8/FP8 paged KV scatter. */
static int launch_qkv_norm_rope_common(const RadArgs* a, RadStream stream, bool store) {
    auto* q = stream_queue(stream);
    if (!q || !a || a->n_t < (store ? 8 : 6)) return RAD_E_INVAL;
    const RadTensor *qt = opt(a, 0), *kt = opt(a, 1), *vt = opt(a, 2),
                    *ps = opt(a, 3), *qw = opt(a, 4), *kw = opt(a, 5);
    if (!kt || !vt || !ps || !qw || !kw) return RAD_E_INVAL;
    if ((qt && qt->dtype != RAD_BF16) || kt->dtype != RAD_BF16 || vt->dtype != RAD_BF16 ||
        (ps->dtype != RAD_I32 && ps->dtype != RAD_F32) ||
        (qw->dtype != RAD_F32 && qw->dtype != RAD_BF16) || qw->dtype != kw->dtype)
        return RAD_E_DTYPE;

    const int64_t hd  = geti_or(a, "head_dim", 0);
    const int64_t nq  = geti_or(a, "n_head", 0);
    const int64_t nkv = geti_or(a, "n_head_kv", 0);
    const int64_t rot = geti_or(a, "rotary_dim", hd);
    const int vk      = (int)geti_or(a, "v_from_k", 0);
    const int vn      = (int)geti_or(a, "v_norm", 1);
    const char* lad   = gets(a, "ladder");
    int den           = (int)rot;
    if (lad) {
        if (std::strcmp(lad, "head") == 0) den = (int)hd;
        else if (std::strcmp(lad, "rotary") != 0) return RAD_E_UNSUPPORTED;
    }
    const int nfreq   = (int)(rot / 2);
    const int rot_l   = (den == (int)hd && rot < hd) ? (int)hd : (int)rot;
    if (hd <= 0 || hd > 512 || nkv <= 0 || nq < 0 || rot < 0 || rot > hd || (rot & 1))
        return RAD_E_SHAPE;
    if (nq > 0 && !qt) return RAD_E_INVAL;

    int64_t M = 0, Mk = 0, Mv = 0;
    const int64_t q_ld = nq > 0 ? rows_pitch(qt, nq * hd, &M) : 0;
    const int64_t k_ld = rows_pitch(kt, nkv * hd, &Mk);
    const int64_t v_ld = rows_pitch(vt, nkv * hd, &Mv);
    if (q_ld < 0 || k_ld < 0 || v_ld < 0) return RAD_E_STRIDE;
    if (nq == 0) M = Mk;
    const int64_t Mp = numel(ps);
    if (M <= 0 || Mp <= 0 || Mk != M || Mv != M) return RAD_E_SHAPE;

    int kvw = 0;
    const RadTensor *sm = nullptr, *kv = nullptr;
    int64_t bs = 0, nblk = 0, nslot = 0, kv_sb = 0, kv_sh = 0, kv_so = 0;
    float kinv = 1.0f, vinv = 1.0f;
    auto is_contig = [](const RadTensor* t) -> bool {
        if (!t || t->rank == 0) return false;
        int64_t s = 1;
        for (int d = (int)t->rank - 1; d >= 0; --d) {
            if (t->shape[d] > 1 && t->stride[d] != s) return false;
            s *= t->shape[d];
        }
        return true;
    };
    if (store) {
        sm = opt(a, 6);
        kv = opt(a, 7);
        if (!sm || !kv) return RAD_E_INVAL;
        if ((sm->dtype != RAD_I32 && sm->dtype != RAD_U32) || !is_contig(sm) || !is_contig(kv))
            return RAD_E_STRIDE;
        bs = geti_or(a, "block_size", kv->rank == 4 ? kv->shape[2] : 0);
        if (bs <= 0 || kv->rank != 4 || kv->shape[1] != nkv || kv->shape[2] != bs ||
            kv->shape[3] != (kv->dtype == RAD_I8 ? 2 * hd + 4 : 2 * hd))
            return RAD_E_SHAPE;
        nblk  = kv->shape[0];
        nslot = numel(sm);
        kv_sb = kv->stride[0]; kv_sh = kv->stride[1]; kv_so = kv->stride[2];
        if (nslot <= 0 || nslot > M) return RAD_E_SHAPE;
        if (kv->dtype == RAD_F8E4M3) {
            const double ks = getf_or(a, "k_scale", 1.0);
            const double vs = getf_or(a, "v_scale", 1.0);
            if (!(ks > 0.0) || !(vs > 0.0)) return RAD_E_INVAL;
            kinv = 1.0f / (float)ks;
            vinv = 1.0f / (float)vs;
            kvw = 1;
        } else if (kv->dtype == RAD_BF16) {
            kvw = 2;
        } else if (kv->dtype == RAD_I8) {
            kvw = 3;
        } else {
            return RAD_E_DTYPE;
        }
    }

    const float eps   = (float)getf_or(a, "eps", 1e-6);
    const float wadd  = (float)getf_or(a, "wadd", 0.0);
    const float theta = (float)getf_or(a, "theta", 10000.0);
    const float rsc   = (float)getf_or(a, "scale", 1.0);
    const float div   = rsc != 0.0f ? rsc : 1.0f;
    const bool wf32   = (qw->dtype == RAD_F32);
    const bool pos_f32 = (ps->dtype == RAD_F32);
    const int64_t heads = nq + nkv + ((vk || (!vn && !store)) ? 0 : nkv);

    auto* qp = qt ? reinterpret_cast<uint16_t*>(qt->data) : nullptr;
    auto* kp = reinterpret_cast<uint16_t*>(kt->data);
    auto* vp = reinterpret_cast<uint16_t*>(vt->data);
    const void* posp = ps->data;
    const void* qwp  = qw->data;
    const void* kwp  = kw->data;
    const auto* smp  = sm ? reinterpret_cast<const int32_t*>(sm->data) : nullptr;
    void* kvp        = kv ? kv->data : nullptr;

    constexpr int kWg = 64;
    const size_t nwg = (size_t)M * (size_t)heads;
    try {
        q->submit([&](sycl::handler& h) {
            sycl::local_accessor<float, 1> sBuf(sycl::range<1>(512), h);
            sycl::local_accessor<float, 1> sVBuf(sycl::range<1>(512), h);
            h.parallel_for(sycl::nd_range<1>(nwg * kWg, kWg), [=](sycl::nd_item<1> it) {
                const int bidx = (int)it.get_group_linear_id();
                const int tid  = (int)it.get_local_linear_id();
                const int m    = bidx / (int)heads;
                const int hh   = bidx - m * (int)heads;
                const bool is_q = (hh < (int)nq);
                const bool is_k = (!is_q && hh < (int)(nq + nkv));
                const int h_idx = is_q ? hh : (is_k ? (hh - (int)nq) : (hh - (int)(nq + nkv)));

                uint16_t* hr = is_q ? (qp + (int64_t)m * q_ld + (int64_t)h_idx * hd)
                             : is_k ? (kp + (int64_t)m * k_ld + (int64_t)h_idx * hd)
                                    : (vp + (int64_t)m * v_ld + (int64_t)h_idx * hd);

                /* If v_from_k && is_k, also compute weightless RMSNorm of raw K -> V. */
                float ss = 0.0f;
                for (int d = tid; d < (int)hd; d += kWg) {
                    const float v = bf2f(hr[d]);
                    sBuf[d] = v;
                    ss += v * v;
                }
                ss = sycl::reduce_over_group(it.get_group(), ss, sycl::plus<float>());
                const float sc = sycl::rsqrt(ss / (float)hd + eps);

                if (is_k && vk) {
                    uint16_t* vr = vp + (int64_t)m * v_ld + (int64_t)h_idx * hd;
                    for (int d = tid; d < (int)hd; d += kWg) {
                        const uint16_t vb = f2bf(sBuf[d] * sc);
                        vr[d] = vb;
                        sVBuf[d] = bf2f(vb);
                    }
                }

                if (is_q || is_k) {
                    const void* w = is_q ? qwp : kwp;
                    for (int d = tid; d < (int)hd; d += kWg) {
                        const float g = (wf32 ? reinterpret_cast<const float*>(w)[d]
                                              : bf2f(reinterpret_cast<const uint16_t*>(w)[d])) + wadd;
                        sBuf[d] = bf2f(f2bf(sBuf[d] * sc * g));
                    }
                    sycl::group_barrier(it.get_group());
                    if (rot > 0) {
                        const int pm = (m < (int)Mp) ? m : ((int)Mp - 1);
                        const float p = (pos_f32 ? reinterpret_cast<const float*>(posp)[pm]
                                                 : (float)reinterpret_cast<const int32_t*>(posp)[pm]) / div;
                        const int half = rot_l / 2;
                        for (int i = tid; i < half; i += kWg) {
                            const float ang = (i < nfreq)
                                ? (p / sycl::pow(theta, (float)(2 * i) / (float)den))
                                : 0.0f;
                            const float sn = sycl::sin(ang), cs = sycl::cos(ang);
                            const float x0 = sBuf[i], x1 = sBuf[i + half];
                            sBuf[i]        = bf2f(f2bf(x0 * cs - x1 * sn));
                            sBuf[i + half] = bf2f(f2bf(x0 * sn + x1 * cs));
                        }
                        sycl::group_barrier(it.get_group());
                    }
                    for (int d = tid; d < (int)hd; d += kWg) hr[d] = f2bf(sBuf[d]);
                } else if (vn) {
                    for (int d = tid; d < (int)hd; d += kWg) {
                        const uint16_t vb = f2bf(sBuf[d] * sc);
                        hr[d] = vb;
                        sBuf[d] = bf2f(vb);
                    }
                    sycl::group_barrier(it.get_group());
                }

                /* Optional fused paged KV scatter. */
                if (kvw != 0 && !is_q && m < (int)nslot) {
                    const int32_t sl = smp[m];
                    if (sl >= 0) {
                        const int64_t blk = sl / bs;
                        if (blk < nblk) {
                            const int64_t off = sl - blk * bs;
                            const int64_t base = blk * kv_sb + (int64_t)h_idx * kv_sh + off * kv_so;
                            auto store_half = [&](bool is_v_half, const float* vals) {
                                const int64_t hoff = is_v_half ? hd : 0;
                                if (kvw == 2) {
                                    auto* dst = reinterpret_cast<uint16_t*>(kvp) + base + hoff;
                                    for (int d = tid; d < (int)hd; d += kWg) dst[d] = f2bf(vals[d]);
                                } else if (kvw == 1) {
                                    const float inv = is_v_half ? vinv : kinv;
                                    auto* dst = reinterpret_cast<uint8_t*>(kvp) + base + hoff;
                                    for (int d = tid; d < (int)hd; d += kWg)
                                        dst[d] = f_to_e4m3(sycl::fmin(sycl::fmax(vals[d] * inv, -448.0f), 448.0f));
                                } else {
                                    float mx = 0.0f;
                                    for (int d = tid; d < (int)hd; d += kWg) {
                                        const float av = sycl::fabs(vals[d]);
                                        if (av > mx) mx = av;
                                    }
                                    mx = sycl::reduce_over_group(it.get_group(), mx, sycl::maximum<float>());
                                    const uint16_t sh = f2h(mx > 0.0f ? (mx * (1.0f / 127.0f)) : 1.0f);
                                    const float sc_q = h2f(sh);
                                    const float inv = sc_q > 0.0f ? (1.0f / sc_q) : 0.0f;
                                    auto* dst = reinterpret_cast<int8_t*>(kvp) + base;
                                    for (int d = tid; d < (int)hd; d += kWg) {
                                        const int qi = (int)sycl::rint(sycl::fmin(sycl::fmax(vals[d] * inv, -127.0f), 127.0f));
                                        dst[hoff + d] = (int8_t)qi;
                                    }
                                    if (tid == 0) {
                                        reinterpret_cast<uint16_t*>(dst + 2 * hd)[is_v_half ? 1 : 0] = sh;
                                    }
                                }
                            };
                            if (is_k) {
                                store_half(false, sBuf.get_multi_ptr<sycl::access::decorated::no>().get());
                                if (vk) store_half(true, sVBuf.get_multi_ptr<sycl::access::decorated::no>().get());
                            } else {
                                store_half(true, sBuf.get_multi_ptr<sycl::access::decorated::no>().get());
                            }
                        }
                    }
                }
            });
        });
        return RAD_OK;
    } catch (...) {
        return RAD_E_DEVICE;
    }
}

extern "C" int xpu_rad_qkv_norm_rope(const RadArgs* a, RadStream stream) {
    return launch_qkv_norm_rope_common(a, stream, false);
}

extern "C" int xpu_rad_qkv_norm_rope_kv_store(const RadArgs* a, RadStream stream) {
    return launch_qkv_norm_rope_common(a, stream, true);
}

/* ================================================================== kv_store (bf16/i8/fp8)
 * Vectorized 16B copy + PackedBytes<8> FP8/I8 stores + handler-free nd_launch. */
extern "C" int xpu_rad_kv_store_bf16(const RadArgs* a, RadStream stream) {
    auto* q = stream_queue(stream);
    if (!q || !a || a->n_t < 4) return RAD_E_INVAL;
    const RadTensor *k = opt(a, 0), *v = opt(a, 1), *sm = opt(a, 2), *kv = opt(a, 3);
    if (!k || !v || !sm || !kv) return RAD_E_INVAL;
    if (k->dtype != RAD_BF16 || v->dtype != RAD_BF16 || kv->dtype != RAD_BF16 ||
        (sm->dtype != RAD_I32 && sm->dtype != RAD_U32))
        return RAD_E_DTYPE;

    const int64_t head_dim = geti_or(a, "head_dim", k->shape[k->rank - 1]);
    const int64_t block_size = geti_or(a, "block_size", kv->shape[2]);
    const int64_t kv_heads = geti_or(a, "n_head_kv", kv->shape[1]);
    const int64_t n_blocks = kv->shape[0];
    const int64_t lane = kv_heads * head_dim;
    int64_t Mk = 0, Mv = 0;
    const int64_t k_ld = rows_pitch(k, lane, &Mk);
    const int64_t v_ld = rows_pitch(v, lane, &Mv);
    const int64_t T = numel(sm);
    if (head_dim <= 0 || block_size <= 0 || kv_heads <= 0 || k_ld < 0 || v_ld < 0 || T <= 0 ||
        Mk < T || Mv < T)
        return RAD_E_STRIDE;

    const int64_t kv_sb = kv->rank == 4 ? kv->stride[0] : (kv_heads * block_size * 2 * head_dim);
    const int64_t kv_sh = kv->rank == 4 ? kv->stride[1] : (block_size * 2 * head_dim);
    const int64_t kv_so = kv->rank == 4 ? kv->stride[2] : (2 * head_dim);
    const auto *kp = reinterpret_cast<const uint16_t*>(k->data),
               *vp = reinterpret_cast<const uint16_t*>(v->data);
    const auto* smp = reinterpret_cast<const int32_t*>(sm->data);
    auto* kvp = reinterpret_cast<uint16_t*>(kv->data);
    try {
        if ((head_dim % 8 == 0) && (k_ld % 8 == 0) && (v_ld % 8 == 0) &&
            (kv_sb % 8 == 0) && (kv_sh % 8 == 0) && (kv_so % 8 == 0) &&
            is_aligned16(kp) && is_aligned16(vp) && is_aligned16(kvp)) {
            const int hd_v = (int)(head_dim / 8);
            const int lane_v = (int)(kv_heads * hd_v);
            const int64_t total = T * lane_v;
            const int64_t k_ldv = k_ld / 8, v_ldv = v_ld / 8;
            const int64_t sb_v = kv_sb / 8, sh_v = kv_sh / 8, so_v = kv_so / 8;
            const auto* kv_k = reinterpret_cast<const vec_n_t<uint16_t, 8>*>(kp);
            const auto* kv_v = reinterpret_cast<const vec_n_t<uint16_t, 8>*>(vp);
            auto* dst_v = reinterpret_cast<vec_n_t<uint16_t, 8>*>(kvp);
            constexpr size_t kWg = 256;
            const size_t global = (size_t)((total + (int64_t)kWg - 1) / (int64_t)kWg) * kWg;
            sycl_submit_1d(*q, global, kWg, [=](sycl::nd_item<1> it) {
                const int64_t gid = (int64_t)it.get_global_linear_id();
                if (gid >= total) return;
                const int t = (int)(gid / lane_v);
                const int idx = (int)(gid - (int64_t)t * lane_v);
                const int32_t s = smp[t];
                if (s < 0) return;
                const int64_t blk = s / block_size;
                if (blk >= n_blocks) return;
                const int64_t off = s - blk * block_size;
                const int h = idx / hd_v;
                const int d = idx - h * hd_v;
                const int64_t base = blk * sb_v + (int64_t)h * sh_v + off * so_v;
                dst_v[base + d]        = kv_k[(int64_t)t * k_ldv + idx];
                dst_v[base + hd_v + d] = kv_v[(int64_t)t * v_ldv + idx];
            });
            return RAD_OK;
        }
        sycl_submit(*q, sycl::range<2>((size_t)T, (size_t)lane), [=](sycl::id<2> id) {
            const int t = (int)id[0], idx = (int)id[1];
            const int32_t s = smp[t];
            if (s < 0) return;
            const int64_t blk = s / block_size;
            if (blk >= n_blocks) return;
            const int64_t off = s - blk * block_size;
            const int64_t h = idx / head_dim;
            const int64_t d = idx - h * head_dim;
            const int64_t base = blk * kv_sb + h * kv_sh + off * kv_so;
            kvp[base + d] = kp[(int64_t)t * k_ld + idx];
            kvp[base + head_dim + d] = vp[(int64_t)t * v_ld + idx];
        });
        return RAD_OK;
    } catch (...) {
        return RAD_E_DEVICE;
    }
}

extern "C" int xpu_rad_kv_store_i8(const RadArgs* a, RadStream stream) {
    auto* q = stream_queue(stream);
    if (!q || !a || a->n_t < 4) return RAD_E_INVAL;
    if (geti_or(a, "rope_dim", 0) > 0) return RAD_E_UNSUPPORTED;
    const RadTensor *k = opt(a, 0), *v = opt(a, 1), *sm = opt(a, 2), *kv = opt(a, 3);
    if (!k || !v || !sm || !kv) return RAD_E_INVAL;
    if (k->dtype != RAD_BF16 || v->dtype != RAD_BF16 || kv->dtype != RAD_I8 ||
        (sm->dtype != RAD_I32 && sm->dtype != RAD_U32))
        return RAD_E_DTYPE;

    const int64_t head_dim = geti_or(a, "head_dim", k->shape[k->rank - 1]);
    const int64_t block_size = geti_or(a, "block_size", kv->shape[2]);
    const int64_t kv_heads = geti_or(a, "n_head_kv", kv->shape[1]);
    const int64_t n_blocks = kv->shape[0];
    const int64_t lane = kv_heads * head_dim;
    int64_t Mk = 0, Mv = 0;
    const int64_t k_ld = rows_pitch(k, lane, &Mk);
    const int64_t v_ld = rows_pitch(v, lane, &Mv);
    const int64_t T = numel(sm);
    if (head_dim <= 0 || head_dim > 512 || block_size <= 0 || kv_heads <= 0 || k_ld < 0 ||
        v_ld < 0 || T <= 0 || Mk < T || Mv < T)
        return RAD_E_STRIDE;

    const int64_t kv_sb = kv->rank == 4 ? kv->stride[0] : (kv_heads * block_size * (2 * head_dim + 4));
    const int64_t kv_sh = kv->rank == 4 ? kv->stride[1] : (block_size * (2 * head_dim + 4));
    const int64_t kv_so = kv->rank == 4 ? kv->stride[2] : (2 * head_dim + 4);
    const auto *kp = reinterpret_cast<const uint16_t*>(k->data),
               *vp = reinterpret_cast<const uint16_t*>(v->data);
    const auto* smp = reinterpret_cast<const int32_t*>(sm->data);
    auto* kvp = reinterpret_cast<uint8_t*>(kv->data);
    constexpr int kWg = 64;
    const size_t nwg = (size_t)T * (size_t)kv_heads;
    try {
        sycl_submit_1d(*q, nwg * kWg, kWg, [=](sycl::nd_item<1> it) {
            const int bidx = (int)it.get_group_linear_id();
            const int tid = (int)it.get_local_linear_id();
            const int t = bidx / (int)kv_heads;
            const int hh = bidx - t * (int)kv_heads;
            const int32_t s = smp[t];
            if (s < 0) return;
            const int64_t blk = s / block_size;
            if (blk >= n_blocks) return;
            const int64_t off = s - blk * block_size;

            float km = 0.0f, vm = 0.0f;
            for (int d = tid; d < (int)head_dim; d += kWg) {
                const float kf = sycl::fabs(bf2f(kp[(int64_t)t * k_ld + (int64_t)hh * head_dim + d]));
                const float vf = sycl::fabs(bf2f(vp[(int64_t)t * v_ld + (int64_t)hh * head_dim + d]));
                if (kf > km) km = kf;
                if (vf > vm) vm = vf;
            }
            km = sycl::reduce_over_group(it.get_group(), km, sycl::maximum<float>());
            vm = sycl::reduce_over_group(it.get_group(), vm, sycl::maximum<float>());
            const uint16_t k16 = f2h(sycl::fmin(km / 127.0f, 515.0f));
            const uint16_t v16 = f2h(sycl::fmin(vm / 127.0f, 515.0f));
            const float ksc = h2f(k16), vsc = h2f(v16);
            uint8_t* dst = kvp + blk * kv_sb + hh * kv_sh + off * kv_so;
            for (int d = tid; d < (int)head_dim; d += kWg) {
                const float kf = bf2f(kp[(int64_t)t * k_ld + (int64_t)hh * head_dim + d]);
                const float vf = bf2f(vp[(int64_t)t * v_ld + (int64_t)hh * head_dim + d]);
                const float kr = ksc > 0.0f ? sycl::rint(kf / ksc) : 0.0f;
                const float vr = vsc > 0.0f ? sycl::rint(vf / vsc) : 0.0f;
                dst[d] = (uint8_t)(int8_t)(int)sycl::fmin(sycl::fmax(kr, -127.0f), 127.0f);
                dst[head_dim + d] = (uint8_t)(int8_t)(int)sycl::fmin(sycl::fmax(vr, -127.0f), 127.0f);
            }
            if (tid == 0) {
                *reinterpret_cast<uint16_t*>(dst + 2 * head_dim) = k16;
                *reinterpret_cast<uint16_t*>(dst + 2 * head_dim + 2) = v16;
            }
        });
        return RAD_OK;
    } catch (...) {
        return RAD_E_DEVICE;
    }
}

extern "C" int xpu_rad_kv_store_fp8(const RadArgs* a, RadStream stream) {
    auto* q = stream_queue(stream);
    if (!q || !a || a->n_t < 4) return RAD_E_INVAL;
    const RadTensor *k = opt(a, 0), *v = opt(a, 1), *sm = opt(a, 2), *kv = opt(a, 3);
    if (!k || !v || !sm || !kv) return RAD_E_INVAL;
    if (k->dtype != RAD_BF16 || v->dtype != RAD_BF16 || kv->dtype != RAD_F8E4M3 ||
        (sm->dtype != RAD_I32 && sm->dtype != RAD_U32))
        return RAD_E_DTYPE;

    const int64_t head_dim = geti_or(a, "head_dim", k->shape[k->rank - 1]);
    const int64_t block_size = geti_or(a, "block_size", kv->shape[2]);
    const int64_t kv_heads = geti_or(a, "n_head_kv", kv->shape[1]);
    const int64_t n_blocks = kv->shape[0];
    const int64_t lane = kv_heads * head_dim;
    int64_t Mk = 0, Mv = 0;
    const int64_t k_ld = rows_pitch(k, lane, &Mk);
    const int64_t v_ld = rows_pitch(v, lane, &Mv);
    const int64_t T = numel(sm);
    if (head_dim <= 0 || block_size <= 0 || kv_heads <= 0 || k_ld < 0 || v_ld < 0 || T <= 0 ||
        Mk < T || Mv < T)
        return RAD_E_STRIDE;

    const float ks = (float)getf_or(a, "k_scale", 1.0);
    const float vs = (float)getf_or(a, "v_scale", 1.0);
    const float inv_ks = ks > 0.0f ? (1.0f / ks) : 1.0f;
    const float inv_vs = vs > 0.0f ? (1.0f / vs) : 1.0f;

    const int64_t kv_sb = kv->rank == 4 ? kv->stride[0] : (kv_heads * block_size * 2 * head_dim);
    const int64_t kv_sh = kv->rank == 4 ? kv->stride[1] : (block_size * 2 * head_dim);
    const int64_t kv_so = kv->rank == 4 ? kv->stride[2] : (2 * head_dim);
    const auto *kp = reinterpret_cast<const uint16_t*>(k->data),
               *vp = reinterpret_cast<const uint16_t*>(v->data);
    const auto* smp = reinterpret_cast<const int32_t*>(sm->data);
    auto* kvp = reinterpret_cast<uint8_t*>(kv->data);
    try {
        if ((head_dim % 8 == 0) && (k_ld % 8 == 0) && (v_ld % 8 == 0) &&
            (kv_sb % 8 == 0) && (kv_sh % 8 == 0) && (kv_so % 8 == 0) &&
            is_aligned16(kp) && is_aligned16(vp) &&
            (reinterpret_cast<uintptr_t>(kvp) & 7u) == 0u) {
            const int hd_v = (int)(head_dim / 8);
            const int lane_v = (int)(kv_heads * hd_v);
            const int64_t total = T * lane_v;
            const int64_t k_ldv = k_ld / 8, v_ldv = v_ld / 8;
            const auto* kv_k = reinterpret_cast<const vec_n_t<uint16_t, 8>*>(kp);
            const auto* kv_v = reinterpret_cast<const vec_n_t<uint16_t, 8>*>(vp);
            constexpr size_t kWg = 256;
            const size_t global = (size_t)((total + (int64_t)kWg - 1) / (int64_t)kWg) * kWg;
            sycl_submit_1d(*q, global, kWg, [=](sycl::nd_item<1> it) {
                const int64_t gid = (int64_t)it.get_global_linear_id();
                if (gid >= total) return;
                const int t = (int)(gid / lane_v);
                const int idx = (int)(gid - (int64_t)t * lane_v);
                const int32_t s = smp[t];
                if (s < 0) return;
                const int64_t blk = s / block_size;
                if (blk >= n_blocks) return;
                const int64_t off = s - blk * block_size;
                const int h = idx / hd_v;
                const int d = (idx - h * hd_v) * 8;
                const int64_t base = blk * kv_sb + (int64_t)h * kv_sh + off * kv_so;
                const vec_n_t<uint16_t, 8> vk = kv_k[(int64_t)t * k_ldv + idx];
                const vec_n_t<uint16_t, 8> vv = kv_v[(int64_t)t * v_ldv + idx];
                PackedBytes<8> pk, pv;
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    pk.set(j, f_to_e4m3(bf2f(vk.val[j]) * inv_ks));
                    pv.set(j, f_to_e4m3(bf2f(vv.val[j]) * inv_vs));
                }
                pk.store(kvp + base + d);
                pv.store(kvp + base + head_dim + d);
            });
            return RAD_OK;
        }
        sycl_submit(*q, sycl::range<2>((size_t)T, (size_t)lane), [=](sycl::id<2> id) {
            const int t = (int)id[0], idx = (int)id[1];
            const int32_t s = smp[t];
            if (s < 0) return;
            const int64_t blk = s / block_size;
            if (blk >= n_blocks) return;
            const int64_t off = s - blk * block_size;
            const int64_t h = idx / head_dim;
            const int64_t d = idx - h * head_dim;
            const int64_t base = blk * kv_sb + h * kv_sh + off * kv_so;
            kvp[base + d] = f_to_e4m3(bf2f(kp[(int64_t)t * k_ld + idx]) * inv_ks);
            kvp[base + head_dim + d] = f_to_e4m3(bf2f(vp[(int64_t)t * v_ld + idx]) * inv_vs);
        });
        return RAD_OK;
    } catch (...) {
        return RAD_E_DEVICE;
    }
}

/* ================================================================== gather_rows & scatter_rows */
namespace {

int launch_gather_scatter(const RadArgs* a, RadStream stream, bool scatter) {
    auto* q = stream_queue(stream);
    if (!q || !a || !a->t || a->n_t < 3) return RAD_E_INVAL;
    const RadTensor* packed = scatter ? opt(a, 0) : opt(a, 2);
    const RadTensor* idx    = opt(a, 1);
    const RadTensor* pool   = scatter ? opt(a, 2) : opt(a, 0);
    if (!packed || !idx || !pool) return RAD_E_INVAL;
    if (packed->dtype != pool->dtype) return RAD_E_DTYPE;
    if (idx->dtype != RAD_I32 && idx->dtype != RAD_I64) return RAD_E_DTYPE;

    const int64_t n = geti_or(a, "n", packed->rank >= 1 ? packed->shape[packed->rank - 1] : 0);
    if (n <= 0) return RAD_E_SHAPE;
    int64_t M = 0, pool_rows = 0;
    const int64_t p_ld = rows_pitch(packed, n, &M);
    const int64_t q_ld = rows_pitch(pool, n, &pool_rows);
    if (p_ld < 0 || q_ld < 0 || M <= 0 || pool_rows <= 0 || numel(idx) < M) return RAD_E_STRIDE;

    const size_t eb = (packed->dtype == RAD_F32 || packed->dtype == RAD_I32 || packed->dtype == RAD_U32) ? 4
                    : (packed->dtype == RAD_BF16 || packed->dtype == RAD_F16 || packed->dtype == RAD_I16) ? 2
                    : (packed->dtype == RAD_U8 || packed->dtype == RAD_I8 || packed->dtype == RAD_F8E4M3) ? 1 : 0;
    if (eb == 0) return RAD_E_DTYPE;

    const int64_t row_bytes = n * (int64_t)eb;
    const int64_t p_bstride = p_ld * (int64_t)eb;
    const int64_t q_bstride = q_ld * (int64_t)eb;
    const bool idx64 = (idx->dtype == RAD_I64);
    const void* idxp = idx->data;
    auto* packed_b = reinterpret_cast<uint8_t*>(packed->data);
    auto* pool_b   = reinterpret_cast<uint8_t*>(pool->data);

    try {
        const bool vec16 = (row_bytes % 16 == 0) && (p_bstride % 16 == 0) && (q_bstride % 16 == 0) &&
                           is_aligned16(packed_b) && is_aligned16(pool_b);
        if (vec16) {
            const int64_t nv = row_bytes / 16;
            const int64_t pv_ld = p_bstride / 16;
            const int64_t qv_ld = q_bstride / 16;
            const int64_t total = M * nv;
            auto* pv = reinterpret_cast<vec_n_t<uint32_t, 4>*>(packed_b);
            auto* qv = reinterpret_cast<vec_n_t<uint32_t, 4>*>(pool_b);
            constexpr size_t kWg = 256;
            const size_t global = (size_t)((total + (int64_t)kWg - 1) / (int64_t)kWg) * kWg;
            sycl_submit_1d(*q, global, kWg, [=](sycl::nd_item<1> it) {
                const int64_t gid = (int64_t)it.get_global_linear_id();
                if (gid >= total) return;
                const int64_t m = gid / nv;
                const int64_t c = gid - m * nv;
                const int64_t r = idx64 ? reinterpret_cast<const int64_t*>(idxp)[m]
                                        : (int64_t)reinterpret_cast<const int32_t*>(idxp)[m];
                if (r < 0 || r >= pool_rows) {
                    if (!scatter) {
                        vec_n_t<uint32_t, 4> z{};
                        pv[m * pv_ld + c] = z;
                    }
                    return;
                }
                if (scatter) qv[r * qv_ld + c] = pv[m * pv_ld + c];
                else         pv[m * pv_ld + c] = qv[r * qv_ld + c];
            });
            return RAD_OK;
        }
        const int64_t total = M * row_bytes;
        constexpr size_t kWg = 256;
        const size_t global = (size_t)((total + (int64_t)kWg - 1) / (int64_t)kWg) * kWg;
        sycl_submit_1d(*q, global, kWg, [=](sycl::nd_item<1> it) {
            const int64_t gid = (int64_t)it.get_global_linear_id();
            if (gid >= total) return;
            const int64_t m = gid / row_bytes;
            const int64_t b = gid - m * row_bytes;
            const int64_t r = idx64 ? reinterpret_cast<const int64_t*>(idxp)[m]
                                    : (int64_t)reinterpret_cast<const int32_t*>(idxp)[m];
            if (r < 0 || r >= pool_rows) {
                if (!scatter) packed_b[m * p_bstride + b] = 0;
                return;
            }
            if (scatter) pool_b[r * q_bstride + b] = packed_b[m * p_bstride + b];
            else         packed_b[m * p_bstride + b] = pool_b[r * q_bstride + b];
        });
        return RAD_OK;
    } catch (...) {
        return RAD_E_DEVICE;
    }
}

}  // namespace

extern "C" int xpu_rad_gather_rows(const RadArgs* a, RadStream stream) {
    return launch_gather_scatter(a, stream, false);
}

extern "C" int xpu_rad_scatter_rows(const RadArgs* a, RadStream stream) {
    return launch_gather_scatter(a, stream, true);
}

/* ================================================================== rope_table */
extern "C" int xpu_rad_rope_table(const RadArgs* a, RadStream stream) {
    auto* q = stream_queue(stream);
    if (!q || !a || !a->t || a->n_t < 2) return RAD_E_INVAL;
    const RadTensor *pos = opt(a, 0), *cs = opt(a, 1);
    if (!pos || !cs) return RAD_E_INVAL;
    if (cs->dtype != RAD_F32 && cs->dtype != RAD_BF16 && cs->dtype != RAD_F16) return RAD_E_DTYPE;
    if (pos->dtype != RAD_I32 && pos->dtype != RAD_U32 && pos->dtype != RAD_I64) return RAD_E_DTYPE;

    const int64_t rot      = geti_or(a, "rot", 0);
    const int64_t head_dim = geti_or(a, "head_dim", 0);
    const float   theta    = (float)getf_or(a, "theta", 10000.0);
    const float   rscale   = (float)getf_or(a, "scale", 1.0);
    if (rot < 2 || (rot & 1)) return RAD_E_SHAPE;
    const char* ladder = gets(a, "ladder");
    int64_t den = rot;
    if (ladder && std::strcmp(ladder, "head_dim") == 0) {
        if (head_dim <= 0) return RAD_E_SHAPE;
        den = head_dim;
    }
    const int64_t M = numel(pos);
    if (M <= 0 || numel(cs) % rot != 0) return RAD_E_SHAPE;
    const int64_t rows = numel(cs) / rot;
    const int64_t half = rot / 2;

    const RadYarn yarn = rad_yarn_args(a);
    if (!rad_yarn_valid(yarn) || (yarn.factor != 0.0f && rscale != 1.0f)) return RAD_E_INVAL;
    const float y_factor = yarn.factor;
    const float y_low    = yarn.low;
    const float y_high   = yarn.high;
    const float y_mag    = yarn.magnitude;
    const float div      = rscale != 0.0f ? rscale : 1.0f;
    const float neg_log2_theta_inv_den = -std::log2f(theta) / (float)den;

    const uint32_t pdt = pos->dtype, cdt = cs->dtype;
    const void* posp = pos->data;
    void* csp = cs->data;
    const int64_t total = M * half;
    constexpr size_t kWg = 128;
    const size_t global = (size_t)((total + (int64_t)kWg - 1) / (int64_t)kWg) * kWg;
    try {
        sycl_submit_1d(*q, global, kWg, [=](sycl::nd_item<1> it) {
            const int64_t gid = (int64_t)it.get_global_linear_id();
            if (gid >= total) return;
            const int64_t m = gid / half;
            const int64_t i = gid - m * half;
            const int64_t pp = (pdt == RAD_I64) ? reinterpret_cast<const int64_t*>(posp)[m]
                             : (pdt == RAD_U32) ? (int64_t)reinterpret_cast<const uint32_t*>(posp)[m]
                                                : (int64_t)reinterpret_cast<const int32_t*>(posp)[m];
            if (pp < 0 || pp >= rows) return;
            const float p = (float)pp / div;
            float inv = sycl::exp2((float)(2 * i) * neg_log2_theta_inv_den);
            if (y_factor != 0.0f) {
                const float width = (y_high == y_low) ? 0.001f : (y_high - y_low);
                const float ramp = sycl::fmin(1.0f, sycl::fmax(0.0f, ((float)i - y_low) / width));
                const float mask = 1.0f - ramp;
                inv = (inv / y_factor) * (1.0f - mask) + inv * mask;
            }
            const float ang = p * inv;
            float c = 0.0f;
            const float s = sycl::sincos(ang, &c);
            st_any(csp, pp * rot + i,        c * y_mag, cdt);
            st_any(csp, pp * rot + half + i, s * y_mag, cdt);
        });
        return RAD_OK;
    } catch (...) {
        return RAD_E_DEVICE;
    }
}

/* ================================================================== logit_softcap */
extern "C" int xpu_rad_logit_softcap(const RadArgs* a, RadStream stream) {
    auto* q = stream_queue(stream);
    const RadTensor *x = opt(a, 0), *y = opt(a, 1);
    if (!q || !x || !y) return RAD_E_INVAL;
    if ((x->dtype != RAD_F32 && x->dtype != RAD_BF16 && x->dtype != RAD_F16) ||
        (y->dtype != RAD_F32 && y->dtype != RAD_BF16 && y->dtype != RAD_F16))
        return RAD_E_DTYPE;
    const int64_t n = geti_or(a, "n", y->shape[y->rank - 1]);
    const float cap = (float)getf_or(a, "cap", 30.0);
    if (n <= 0 || !(cap > 0.0f)) return RAD_E_INVAL;
    int64_t M = 0, Mx = 0;
    const int64_t y_ld = rows_pitch(y, n, &M);
    const int64_t x_ld = rows_pitch(x, n, &Mx);
    if (y_ld < 0 || x_ld < 0 || M <= 0 || Mx < M) return RAD_E_STRIDE;

    const void* xp = x->data;
    void* yp = y->data;
    const uint32_t xdt = x->dtype, ydt = y->dtype;
    const float inv_cap = 1.0f / cap;
    const int64_t total = M * n;
    constexpr size_t kWg = 128;
    const size_t global = (size_t)((total + (int64_t)kWg - 1) / (int64_t)kWg) * kWg;
    try {
        sycl_submit_1d(*q, global, kWg, [=](sycl::nd_item<1> it) {
            const int64_t gid = (int64_t)it.get_global_linear_id();
            if (gid >= total) return;
            const int64_t m = gid / n;
            const int64_t i = gid - m * n;
            const float v = ld_any(xp, m * x_ld + i, xdt);
            st_any(yp, m * y_ld + i, cap * sycl::tanh(v * inv_cap), ydt);
        });
        return RAD_OK;
    } catch (...) {
        return RAD_E_DEVICE;
    }
}

/* ================================================================== rmsnorm_p (weightless RMSNorm) */
extern "C" int xpu_rad_rmsnorm_p(const RadArgs* a, RadStream stream) {
    auto* q = stream_queue(stream);
    const RadTensor *x = opt(a, 0), *y = opt(a, 1);
    if (!q || !x || !y) return RAD_E_INVAL;
    if ((x->dtype != RAD_BF16 && x->dtype != RAD_F16 && x->dtype != RAD_F32) ||
        (y->dtype != RAD_BF16 && y->dtype != RAD_F16 && y->dtype != RAD_F32))
        return RAD_E_DTYPE;
    const int64_t n = geti_or(a, "n", y->shape[y->rank - 1]);
    if (n <= 0) return RAD_E_SHAPE;
    int64_t M = 0, Mx = 0;
    const int64_t y_ld = rows_pitch(y, n, &M);
    const int64_t x_ld = rows_pitch(x, n, &Mx);
    if (y_ld < 0 || x_ld < 0 || M <= 0 || Mx < M) return RAD_E_STRIDE;
    const float eps = (float)getf_or(a, "eps", 1e-6);
    const void* xp = x->data;
    void* yp = y->data;
    const uint32_t xdt = x->dtype, ydt = y->dtype;
    const int wg = pick_row_wg(M, n, dev_caps(*q).max_wg_size);
    try {
        sycl_submit_1d(*q, (size_t)M * (size_t)wg, (size_t)wg, [=](sycl::nd_item<1> it) {
            const int m = (int)it.get_group_linear_id();
            const int tid = (int)it.get_local_linear_id();
            float ss = 0.0f;
            for (int i = tid; i < (int)n; i += wg) {
                const float v = ld_any(xp, (int64_t)m * x_ld + i, xdt);
                ss += v * v;
            }
            ss = sycl::reduce_over_group(it.get_group(), ss, sycl::plus<float>());
            const float sc = sycl::rsqrt(ss / (float)n + eps);
            for (int i = tid; i < (int)n; i += wg) {
                const float v = ld_any(xp, (int64_t)m * x_ld + i, xdt);
                st_any(yp, (int64_t)m * y_ld + i, v * sc, ydt);
            }
        });
        return RAD_OK;
    } catch (...) {
        return RAD_E_DEVICE;
    }
}

/* ================================================================== fill */
extern "C" int xpu_rad_fill(const RadArgs* a, RadStream stream) {
    auto* q = stream_queue(stream);
    const RadTensor* y = opt(a, 0);
    if (!q || !y) return RAD_E_INVAL;
    if (y->dtype != RAD_BF16 && y->dtype != RAD_F16 && y->dtype != RAD_F32) return RAD_E_DTYPE;
    const int64_t n = geti_or(a, "n", y->shape[y->rank - 1]);
    if (n <= 0) return RAD_E_SHAPE;
    int64_t M = 0;
    const int64_t y_ld = rows_pitch(y, n, &M);
    if (y_ld < 0 || M <= 0) return RAD_E_STRIDE;
    const float val = (float)getf_or(a, "value", 0.0);
    void* yp = y->data;
    const uint32_t ydt = y->dtype;
    const int64_t total = M * n;
    constexpr size_t kWg = 128;
    const size_t global = (size_t)((total + (int64_t)kWg - 1) / (int64_t)kWg) * kWg;
    try {
        sycl_submit_1d(*q, global, kWg, [=](sycl::nd_item<1> it) {
            const int64_t gid = (int64_t)it.get_global_linear_id();
            if (gid >= total) return;
            const int64_t m = gid / n;
            const int64_t i = gid - m * n;
            st_any(yp, m * y_ld + i, val, ydt);
        });
        return RAD_OK;
    } catch (...) {
        return RAD_E_DEVICE;
    }
}

/* ================================================================== clamp */
extern "C" int xpu_rad_clamp(const RadArgs* a, RadStream stream) {
    auto* q = stream_queue(stream);
    const RadTensor *x = opt(a, 0), *lo = opt(a, 1), *hi = opt(a, 2), *y = opt(a, 3);
    if (!q || !x || !lo || !hi || !y) return RAD_E_INVAL;
    if ((x->dtype != RAD_BF16 && x->dtype != RAD_F16 && x->dtype != RAD_F32) ||
        (y->dtype != RAD_BF16 && y->dtype != RAD_F16 && y->dtype != RAD_F32))
        return RAD_E_DTYPE;
    const int64_t n = geti_or(a, "n", y->shape[y->rank - 1]);
    if (n <= 0 || numel(lo) < 1 || numel(hi) < 1) return RAD_E_SHAPE;
    int64_t M = 0, Mx = 0;
    const int64_t y_ld = rows_pitch(y, n, &M);
    const int64_t x_ld = rows_pitch(x, n, &Mx);
    if (y_ld < 0 || x_ld < 0 || M <= 0 || Mx < M) return RAD_E_STRIDE;
    const void *xp = x->data, *lop = lo->data, *hip = hi->data;
    void* yp = y->data;
    const uint32_t xdt = x->dtype, ydt = y->dtype, ldt = lo->dtype, hdt = hi->dtype;
    const int64_t total = M * n;
    constexpr size_t kWg = 128;
    const size_t global = (size_t)((total + (int64_t)kWg - 1) / (int64_t)kWg) * kWg;
    try {
        sycl_submit_1d(*q, global, kWg, [=](sycl::nd_item<1> it) {
            const int64_t gid = (int64_t)it.get_global_linear_id();
            if (gid >= total) return;
            const int64_t m = gid / n;
            const int64_t i = gid - m * n;
            const float lv = ld_any(lop, 0, ldt);
            const float hv = ld_any(hip, 0, hdt);
            float v = ld_any(xp, m * x_ld + i, xdt);
            if (v < lv) v = lv;
            if (v > hv) v = hv;
            st_any(yp, m * y_ld + i, v, ydt);
        });
        return RAD_OK;
    } catch (...) {
        return RAD_E_DEVICE;
    }
}

/* ================================================================== pool_rows */
extern "C" int xpu_rad_pool_rows(const RadArgs* a, RadStream stream) {
    auto* q = stream_queue(stream);
    const RadTensor *x = opt(a, 0), *y = opt(a, 1);
    if (!q || !x || !y) return RAD_E_INVAL;
    if ((x->dtype != RAD_BF16 && x->dtype != RAD_F16 && x->dtype != RAD_F32) ||
        (y->dtype != RAD_BF16 && y->dtype != RAD_F16 && y->dtype != RAD_F32))
        return RAD_E_DTYPE;
    const int64_t n = geti_or(a, "n", y->shape[y->rank - 1]);
    const int64_t k = geti_or(a, "k", 0);
    const float mult = (float)getf_or(a, "mult", 1.0);
    if (n <= 0 || k <= 0) return RAD_E_SHAPE;
    int64_t Mx = 0, My = 0;
    const int64_t x_ld = rows_pitch(x, n, &Mx);
    const int64_t y_ld = rows_pitch(y, n, &My);
    if (x_ld < 0 || y_ld < 0 || Mx <= 0 || (Mx % k) != 0) return RAD_E_SHAPE;
    const int64_t rows = Mx / k;
    if (My < rows) return RAD_E_SHAPE;
    const float inv_k = 1.0f / (float)k;
    const void* xp = x->data;
    void* yp = y->data;
    const uint32_t xdt = x->dtype, ydt = y->dtype;
    const int64_t total = rows * n;
    constexpr size_t kWg = 128;
    const size_t global = (size_t)((total + (int64_t)kWg - 1) / (int64_t)kWg) * kWg;
    try {
        sycl_submit_1d(*q, global, kWg, [=](sycl::nd_item<1> it) {
            const int64_t gid = (int64_t)it.get_global_linear_id();
            if (gid >= total) return;
            const int64_t r = gid / n;
            const int64_t i = gid - r * n;
            float acc = 0.0f;
            for (int64_t j = 0; j < k; ++j) acc += ld_any(xp, (r * k + j) * x_ld + i, xdt);
            const float avg = (ydt == RAD_BF16) ? bf2f(f2bf(acc * inv_k))
                            : (ydt == RAD_F16)  ? h2f(f2h(acc * inv_k))
                                                : (acc * inv_k);
            st_any(yp, r * y_ld + i, avg * mult, ydt);
        });
        return RAD_OK;
    } catch (...) {
        return RAD_E_DEVICE;
    }
}

/* ================================================================== table_add */
extern "C" int xpu_rad_table_add(const RadArgs* a, RadStream stream) {
    auto* q = stream_queue(stream);
    const RadTensor *x = opt(a, 0), *t = opt(a, 1), *y = opt(a, 2);
    if (!q || !x || !t || !y) return RAD_E_INVAL;
    if ((x->dtype != RAD_BF16 && x->dtype != RAD_F16 && x->dtype != RAD_F32) ||
        (t->dtype != RAD_BF16 && t->dtype != RAD_F16 && t->dtype != RAD_F32) ||
        (y->dtype != RAD_BF16 && y->dtype != RAD_F16 && y->dtype != RAD_F32))
        return RAD_E_DTYPE;
    const int64_t n = geti_or(a, "n", 0), L = geti_or(a, "L", 0);
    if (n <= 0 || L <= 0 || numel(t) < L * n) return RAD_E_SHAPE;
    int64_t Mx = 0, My = 0;
    const int64_t y_ld = rows_pitch(y, L * n, &My);
    const int64_t x_ld = rows_pitch(x, n, &Mx);
    if (y_ld < 0 || x_ld < 0 || My <= 0 || Mx < My) return RAD_E_STRIDE;
    const void *xp = x->data, *tp = t->data;
    void* yp = y->data;
    const uint32_t xdt = x->dtype, tdt = t->dtype, ydt = y->dtype;
    const int64_t ln = L * n;
    const int64_t total = My * ln;
    constexpr size_t kWg = 128;
    const size_t global = (size_t)((total + (int64_t)kWg - 1) / (int64_t)kWg) * kWg;
    try {
        sycl_submit_1d(*q, global, kWg, [=](sycl::nd_item<1> it) {
            const int64_t gid = (int64_t)it.get_global_linear_id();
            if (gid >= total) return;
            const int64_t r = gid / ln;
            const int64_t lc = gid - r * ln;
            const int64_t c = lc % n;
            const float xv = ld_any(xp, r * x_ld + c, xdt);
            const float tv = ld_any(tp, lc, tdt);
            st_any(yp, r * y_ld + lc, xv + tv, ydt);
        });
        return RAD_OK;
    } catch (...) {
        return RAD_E_DEVICE;
    }
}

/* ================================================================== kv_len_trim */
extern "C" int xpu_rad_kv_len_trim(const RadArgs* a, RadStream stream) {
    auto* q = stream_queue(stream);
    const RadTensor *in = opt(a, 0), *tail = opt(a, 1), *out = opt(a, 2);
    if (!q || !in || !tail || !out) return RAD_E_INVAL;
    if (in->dtype != RAD_I32 || out->dtype != RAD_I32) return RAD_E_DTYPE;
    const int64_t n = numel(in);
    if (n < 1 || numel(out) < n) return RAD_E_SHAPE;
    const int64_t trim = tail->rank ? numel(tail) : 0;
    if (trim < 0 || trim > 0x7fffffffLL) return RAD_E_SHAPE;
    const auto* inp = reinterpret_cast<const int32_t*>(in->data);
    auto* outp = reinterpret_cast<int32_t*>(out->data);
    const int tr = (int)trim;
    constexpr size_t kWg = 64;
    const size_t global = (size_t)((n + (int64_t)kWg - 1) / (int64_t)kWg) * kWg;
    try {
        sycl_submit_1d(*q, global, kWg, [=](sycl::nd_item<1> it) {
            const int64_t i = (int64_t)it.get_global_linear_id();
            if (i < n) {
                const int v = inp[i] - tr;
                outp[i] = v > 0 ? v : 0;
            }
        });
        return RAD_OK;
    } catch (...) {
        return RAD_E_DEVICE;
    }
}

/* ================================================================== expert_scale */
extern "C" int xpu_rad_expert_scale(const RadArgs* a, RadStream stream) {
    auto* q = stream_queue(stream);
    const RadTensor *ids = opt(a, 0), *sc = opt(a, 1), *ew = opt(a, 2);
    if (!q || !ids || !sc || !ew) return RAD_E_INVAL;
    if (ids->dtype != RAD_I32 || sc->dtype != RAD_BF16 || ew->dtype != RAD_BF16) return RAD_E_DTYPE;
    const int64_t k = geti_or(a, "top_k", 0), ne = geti_or(a, "n_expert", 0);
    if (k <= 0 || ne <= 0 || numel(sc) < ne) return RAD_E_SHAPE;
    int64_t Mi = 0, Mw = 0;
    const int64_t i_ld = rows_pitch(ids, k, &Mi);
    const int64_t w_ld = rows_pitch(ew, k, &Mw);
    if (i_ld < 0 || w_ld < 0 || Mw <= 0 || Mi < Mw) return RAD_E_SHAPE;
    const auto* ip = reinterpret_cast<const int32_t*>(ids->data);
    const auto* sp = reinterpret_cast<const uint16_t*>(sc->data);
    auto* wp = reinterpret_cast<uint16_t*>(ew->data);
    const int64_t total = Mw * k;
    constexpr size_t kWg = 128;
    const size_t global = (size_t)((total + (int64_t)kWg - 1) / (int64_t)kWg) * kWg;
    try {
        sycl_submit_1d(*q, global, kWg, [=](sycl::nd_item<1> it) {
            const int64_t gid = (int64_t)it.get_global_linear_id();
            if (gid >= total) return;
            const int64_t r = gid / k;
            const int64_t c = gid - r * k;
            const int32_t id = ip[r * i_ld + c];
            const float s = (id >= 0 && id < ne) ? bf2f(sp[id]) : 0.0f;
            uint16_t* dst = wp + r * w_ld + c;
            *dst = f2bf(bf2f(*dst) * s);
        });
        return RAD_OK;
    } catch (...) {
        return RAD_E_DEVICE;
    }
}

/* ================================================================== swiglu_oss / swiglu_clamped / relu2_clamped */
static int launch_swiglu_clamped_xpu(const RadArgs* a, RadStream stream, bool oss) {
    auto* q = stream_queue(stream);
    const RadTensor *gu = opt(a, 0), *y = opt(a, 1);
    if (!q || !gu || !y) return RAD_E_INVAL;
    if ((gu->dtype != RAD_BF16 && gu->dtype != RAD_F16 && gu->dtype != RAD_F32) ||
        (y->dtype != RAD_BF16 && y->dtype != RAD_F16 && y->dtype != RAD_F32))
        return RAD_E_DTYPE;
    const int64_t n = geti_or(a, "n", y->shape[y->rank - 1]);
    const float limit = (float)getf_or(a, "limit", 0.0);
    const float alpha = oss ? (float)getf_or(a, "alpha", 1.702) : 1.0f;
    if (n <= 0 || !std::isfinite(limit) || !(limit > 0.0f) || !std::isfinite(alpha) || !(alpha > 0.0f))
        return RAD_E_SHAPE;
    int64_t Mg = 0, My = 0;
    const int64_t g_ld = rows_pitch(gu, 2 * n, &Mg);
    const int64_t y_ld = rows_pitch(y, n, &My);
    if (g_ld < 0 || y_ld < 0 || My <= 0 || Mg < My) return RAD_E_STRIDE;
    const void* gp = gu->data;
    void* yp = y->data;
    const uint32_t gdt = gu->dtype, ydt = y->dtype;
    const int64_t total = My * n;
    constexpr size_t kWg = 128;
    const size_t global = (size_t)((total + (int64_t)kWg - 1) / (int64_t)kWg) * kWg;
    try {
        sycl_submit_1d(*q, global, kWg, [=](sycl::nd_item<1> it) {
            const int64_t gid = (int64_t)it.get_global_linear_id();
            if (gid >= total) return;
            const int64_t r = gid / n;
            const int64_t i = gid - r * n;
            const float raw = ld_any(gp, r * g_ld + i, gdt);
            float u = ld_any(gp, r * g_ld + n + i, gdt);
            if (u < -limit) u = -limit;
            if (u > limit)  u = limit;
            const float cg = raw < limit ? raw : limit;
            const float g = oss ? (cg / (1.0f + sycl::exp(-alpha * cg))) : act_silu(cg);
            st_any(yp, r * y_ld + i, g * (oss ? (u + 1.0f) : u), ydt);
        });
        return RAD_OK;
    } catch (...) {
        return RAD_E_DEVICE;
    }
}

extern "C" int xpu_rad_swiglu_oss(const RadArgs* a, RadStream s) {
    return launch_swiglu_clamped_xpu(a, s, true);
}

extern "C" int xpu_rad_swiglu_clamped(const RadArgs* a, RadStream s) {
    return launch_swiglu_clamped_xpu(a, s, false);
}

extern "C" int xpu_rad_relu2_clamped(const RadArgs* a, RadStream stream) {
    auto* q = stream_queue(stream);
    const RadTensor *x = opt(a, 0), *y = opt(a, 1);
    if (!q || !x || !y) return RAD_E_INVAL;
    if ((x->dtype != RAD_BF16 && x->dtype != RAD_F16 && x->dtype != RAD_F32) ||
        (y->dtype != RAD_BF16 && y->dtype != RAD_F16 && y->dtype != RAD_F32))
        return RAD_E_DTYPE;
    const int64_t n = geti_or(a, "n", y->shape[y->rank - 1]);
    const float limit = (float)getf_or(a, "limit", 0.0);
    const bool rnd = geti_or(a, "round", 0) != 0;
    if (n <= 0 || !std::isfinite(limit) || !(limit > 0.0f)) return RAD_E_SHAPE;
    int64_t Mx = 0, My = 0;
    const int64_t x_ld = rows_pitch(x, n, &Mx);
    const int64_t y_ld = rows_pitch(y, n, &My);
    if (x_ld < 0 || y_ld < 0 || My <= 0 || Mx < My) return RAD_E_STRIDE;
    const void* xp = x->data;
    void* yp = y->data;
    const uint32_t xdt = x->dtype, ydt = y->dtype;
    const int64_t total = My * n;
    constexpr size_t kWg = 128;
    const size_t global = (size_t)((total + (int64_t)kWg - 1) / (int64_t)kWg) * kWg;
    try {
        sycl_submit_1d(*q, global, kWg, [=](sycl::nd_item<1> it) {
            const int64_t gid = (int64_t)it.get_global_linear_id();
            if (gid >= total) return;
            const int64_t r = gid / n;
            const int64_t i = gid - r * n;
            const float v = ld_any(xp, r * x_ld + i, xdt);
            float t = limit * sycl::tanh(v / limit);
            if (rnd) {
                if (ydt == RAD_BF16) t = bf2f(f2bf(t));
                else if (ydt == RAD_F16) t = h2f(f2h(t));
            }
            if (!(t >= 0.0f) && !sycl::isnan(t)) t = 0.0f;
            st_any(yp, r * y_ld + i, t * t, ydt);
        });
        return RAD_OK;
    } catch (...) {
        return RAD_E_DEVICE;
    }
}

/* ================================================================== ple_gate */
extern "C" int xpu_rad_ple_gate(const RadArgs* a, RadStream stream) {
    auto* q = stream_queue(stream);
    if (!q || !a || !a->t || a->n_t < 8) return RAD_E_INVAL;
    const RadTensor *k = opt(a, 0), *qt = opt(a, 1), *v = opt(a, 2),
                    *wk = opt(a, 3), *wq = opt(a, 4), *wc = opt(a, 5),
                    *gv = opt(a, 6), *gvn = opt(a, 7);
    if (!k || !qt || !v || !wk || !wq || !wc || !gv || !gvn) return RAD_E_INVAL;
    const int64_t n = geti_or(a, "n", 0), hc = geti_or(a, "hc", 0);
    const float eps = (float)getf_or(a, "eps", 1e-6);
    const float wadd = (float)getf_or(a, "wadd", 0.0);
    const float geps = (float)getf_or(a, "gate_eps", 1e-6);
    if (n <= 0 || hc <= 0) return RAD_E_SHAPE;
    const int64_t hn = hc * n;
    int64_t M = 0, Mk = 0, Mq = 0, Mg = 0, Mgn = 0;
    const int64_t v_ld  = rows_pitch(v, n, &M);
    const int64_t k_ld  = rows_pitch(k, hn, &Mk);
    const int64_t q_ld  = rows_pitch(qt, hn, &Mq);
    const int64_t g_ld  = rows_pitch(gv, hn, &Mg);
    const int64_t gn_ld = rows_pitch(gvn, hn, &Mgn);
    if (v_ld < 0 || k_ld < 0 || q_ld < 0 || g_ld < 0 || gn_ld < 0 ||
        M <= 0 || Mk < M || Mq < M || Mg < M || Mgn < M ||
        numel(wk) < hn || numel(wq) < hn || numel(wc) < hn)
        return RAD_E_SHAPE;

    const void *kp = k->data, *qp = qt->data, *vp = v->data;
    const void *wkp = wk->data, *wqp = wq->data, *wcp = wc->data;
    void *gvp = gv->data, *gvnp = gvn->data;
    const uint32_t kdt = k->dtype, qdt = qt->dtype, vdt = v->dtype;
    const uint32_t wkdt = wk->dtype, wqdt = wq->dtype, wcdt = wc->dtype;
    const uint32_t gvdt = gv->dtype, gvndt = gvn->dtype;
    const int wg = pick_row_wg(M * hc, n, dev_caps(*q).max_wg_size);
    const size_t nwg = (size_t)(M * hc);
    try {
        sycl_submit_1d(*q, nwg * (size_t)wg, (size_t)wg, [=](sycl::nd_item<1> it) {
            const int64_t mc = (int64_t)it.get_group_linear_id();
            const int tid = (int)it.get_local_linear_id();
            const auto grp = it.get_group();
            const int64_t m = mc / hc;
            const int64_t c = mc - m * hc;
            const int64_t c0 = c * n;

            float sk = 0.0f, sq = 0.0f;
            for (int i = tid; i < (int)n; i += wg) {
                const float kv = ld_any(kp, m * k_ld + c0 + i, kdt);
                const float qv = ld_any(qp, m * q_ld + c0 + i, qdt);
                sk += kv * kv;
                sq += qv * qv;
            }
            sk = sycl::reduce_over_group(grp, sk, sycl::plus<float>());
            sq = sycl::reduce_over_group(grp, sq, sycl::plus<float>());
            const float rk = sycl::rsqrt(sk / (float)n + eps);
            const float rq = sycl::rsqrt(sq / (float)n + eps);

            float dot = 0.0f;
            for (int i = tid; i < (int)n; i += wg) {
                const int64_t j = c0 + i;
                float kk = ld_any(kp, m * k_ld + j, kdt) * rk * (ld_any(wkp, j, wkdt) + wadd);
                float qq = ld_any(qp, m * q_ld + j, qdt) * rq * (ld_any(wqp, j, wqdt) + wadd);
                if (kdt == RAD_BF16) kk = bf2f(f2bf(kk));
                else if (kdt == RAD_F16) kk = h2f(f2h(kk));
                if (qdt == RAD_BF16) qq = bf2f(f2bf(qq));
                else if (qdt == RAD_F16) qq = h2f(f2h(qq));
                dot += kk * qq;
            }
            dot = sycl::reduce_over_group(grp, dot, sycl::plus<float>());
            float s = dot / sycl::sqrt((float)n);
            const float abs_s = sycl::fabs(s);
            const float mag = sycl::sqrt(abs_s < geps ? geps : abs_s);
            s = s > 0.0f ? mag : (s < 0.0f ? -mag : 0.0f);
            const float g = act_sigmoid(s);

            float sgv = 0.0f;
            for (int i = tid; i < (int)n; i += wg) {
                const int64_t j = c0 + i;
                const float raw = g * ld_any(vp, m * v_ld + i, vdt);
                st_any(gvp, m * g_ld + j, raw, gvdt);
                const float gvr = (gvdt == RAD_BF16) ? bf2f(f2bf(raw))
                                : (gvdt == RAD_F16)  ? h2f(f2h(raw))
                                                     : raw;
                sgv += gvr * gvr;
            }
            sgv = sycl::reduce_over_group(grp, sgv, sycl::plus<float>());
            const float rg = sycl::rsqrt(sgv / (float)n + eps);
            for (int i = tid; i < (int)n; i += wg) {
                const int64_t j = c0 + i;
                const float gvr = ld_any(gvp, m * g_ld + j, gvdt);
                st_any(gvnp, m * gn_ld + j, gvr * rg * (ld_any(wcp, j, wcdt) + wadd), gvndt);
            }
        });
        return RAD_OK;
    } catch (...) {
        return RAD_E_DEVICE;
    }
}

/* ================================================================== join_add_scale */
extern "C" int xpu_rad_join_add_scale(const RadArgs* a, RadStream stream) {
    auto* q = stream_queue(stream);
    if (!q || !a || !a->t || a->n_t < 7) return RAD_E_INVAL;
    const RadTensor *d = opt(a, 0), *wd = opt(a, 1), *r = opt(a, 2), *wr = opt(a, 3),
                    *wj = opt(a, 4), *x = opt(a, 5), *s = opt(a, 6);
    const RadTensor *wn = (a->n_t > 7) ? opt(a, 7) : nullptr;
    const RadTensor *y  = (a->n_t > 8) ? opt(a, 8) : nullptr;
    if (!d || !wd || !r || !wr || !wj || !x || !s) return RAD_E_INVAL;
    if ((wn != nullptr) != (y != nullptr)) return RAD_E_INVAL;
    if (d->dtype != RAD_BF16 || r->dtype != RAD_BF16 || x->dtype != RAD_BF16 ||
        s->dtype != RAD_BF16 || (y && y->dtype != RAD_BF16))
        return RAD_E_DTYPE;
    const int64_t n = geti_or(a, "n", d->shape[d->rank - 1]);
    const float eps = (float)getf_or(a, "eps", 1e-6);
    if (n <= 0 || numel(wd) < n || numel(wr) < n || numel(wj) < n || numel(s) < 1 ||
        (wn && numel(wn) < n))
        return RAD_E_SHAPE;
    int64_t Md = 0, Mr = 0, Mx = 0, My = 0;
    const int64_t d_ld = rows_pitch(d, n, &Md);
    const int64_t r_ld = rows_pitch(r, n, &Mr);
    const int64_t x_ld = rows_pitch(x, n, &Mx);
    const int64_t y_ld = y ? rows_pitch(y, n, &My) : 0;
    if (d_ld < 0 || r_ld < 0 || x_ld < 0 || (y && (y_ld < 0 || My < Mx)) ||
        Mx <= 0 || Md < Mx || Mr < Mx)
        return RAD_E_STRIDE;

    const auto* dp = reinterpret_cast<const uint16_t*>(d->data);
    const auto* rp = reinterpret_cast<const uint16_t*>(r->data);
    auto* xp = reinterpret_cast<uint16_t*>(x->data);
    const auto* sp = reinterpret_cast<const uint16_t*>(s->data);
    const void *wdp = wd->data, *wrp = wr->data, *wjp = wj->data;
    const void* wnp = wn ? wn->data : nullptr;
    auto* yp = y ? reinterpret_cast<uint16_t*>(y->data) : nullptr;
    const uint32_t wddt = wd->dtype, wrdt = wr->dtype, wjdt = wj->dtype;
    const uint32_t wndt = wn ? wn->dtype : RAD_F32;
    const int wg = pick_row_wg(Mx, n, dev_caps(*q).max_wg_size);
    try {
        sycl_submit_1d(*q, (size_t)Mx * (size_t)wg, (size_t)wg, [=](sycl::nd_item<1> it) {
            const int64_t m = (int64_t)it.get_group_linear_id();
            const int tid = (int)it.get_local_linear_id();
            const auto grp = it.get_group();
            const uint16_t* dr = dp + m * d_ld;
            const uint16_t* rr = rp + m * r_ld;
            uint16_t* xr = xp + m * x_ld;
            const float sc = bf2f(*sp);

            float sd2 = 0.0f, sr2 = 0.0f;
            for (int i = tid; i < (int)n; i += wg) {
                const float dv = bf2f(dr[i]);
                const float rv = bf2f(rr[i]);
                sd2 += dv * dv;
                sr2 += rv * rv;
            }
            sd2 = sycl::reduce_over_group(grp, sd2, sycl::plus<float>());
            sr2 = sycl::reduce_over_group(grp, sr2, sycl::plus<float>());
            const float sd = sycl::rsqrt(sd2 / (float)n + eps);
            const float sr = sycl::rsqrt(sr2 / (float)n + eps);

            float sj2 = 0.0f;
            for (int i = tid; i < (int)n; i += wg) {
                const float u = bf2f(f2bf((bf2f(dr[i]) * sd) * ld_any(wdp, i, wddt)));
                const float v = bf2f(f2bf((bf2f(rr[i]) * sr) * ld_any(wrp, i, wrdt)));
                const float uv = bf2f(f2bf(u + v));
                sj2 += uv * uv;
            }
            sj2 = sycl::reduce_over_group(grp, sj2, sycl::plus<float>());
            const float sj = sycl::rsqrt(sj2 / (float)n + eps);

            float sx2 = 0.0f;
            for (int i = tid; i < (int)n; i += wg) {
                const float u = bf2f(f2bf((bf2f(dr[i]) * sd) * ld_any(wdp, i, wddt)));
                const float v = bf2f(f2bf((bf2f(rr[i]) * sr) * ld_any(wrp, i, wrdt)));
                const float uv = bf2f(f2bf(u + v));
                const float jv = bf2f(f2bf((uv * sj) * ld_any(wjp, i, wjdt)));
                const float x1 = bf2f(f2bf(bf2f(xr[i]) + jv));
                const uint16_t xn = f2bf(x1 * sc);
                xr[i] = xn;
                if (yp) {
                    const float xf = bf2f(xn);
                    sx2 += xf * xf;
                }
            }
            if (yp) {
                sx2 = sycl::reduce_over_group(grp, sx2, sycl::plus<float>());
                const float sn = sycl::rsqrt(sx2 / (float)n + eps);
                uint16_t* yr = yp + m * y_ld;
                for (int i = tid; i < (int)n; i += wg) {
                    yr[i] = f2bf((bf2f(xr[i]) * sn) * ld_any(wnp, i, wndt));
                }
            }
        });
        return RAD_OK;
    } catch (...) {
        return RAD_E_DEVICE;
    }
}
