// SPDX-License-Identifier: Apache-2.0
/* libxpu/xpu_elem.cpp -- Norms, elementwise ops, activations, embeddings, cast, RoPE,
 * QK-norm+RoPE, and paged KV-cache scatter (bf16/i8/fp8_e4m3) on Intel XPU SYCL. */
#include "xpu_common.h"
#include "xpu_plugin.h"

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

}  // namespace

/* ================================================================== rmsnorm */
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

    constexpr int kWg = 256;
    try {
        q->submit([&](sycl::handler& h) {
            sycl::local_accessor<float, 1> sRed(sycl::range<1>(kWg), h);
            h.parallel_for(sycl::nd_range<1>((size_t)M * kWg, kWg), [=](sycl::nd_item<1> it) {
                const int m = (int)it.get_group_linear_id();
                const int tid = (int)it.get_local_linear_id();
                float ss = 0.0f;
                for (int i = tid; i < (int)n; i += kWg) {
                    const float v = x_f32 ? reinterpret_cast<const float*>(xp)[(int64_t)m * x_ld + i]
                                          : bf2f(reinterpret_cast<const uint16_t*>(xp)[(int64_t)m * x_ld + i]);
                    ss += v * v;
                }
                sRed[tid] = ss;
                sycl::group_barrier(it.get_group());
                for (int s = kWg >> 1; s > 0; s >>= 1) {
                    if (tid < s) sRed[tid] += sRed[tid + s];
                    sycl::group_barrier(it.get_group());
                }
                const float sc = sycl::rsqrt(sRed[0] / (float)n + eps);
                uint16_t* yr = yp + (int64_t)m * y_ld;
                for (int i = tid; i < (int)n; i += kWg) {
                    const float v = x_f32 ? reinterpret_cast<const float*>(xp)[(int64_t)m * x_ld + i]
                                          : bf2f(reinterpret_cast<const uint16_t*>(xp)[(int64_t)m * x_ld + i]);
                    float g = 1.0f;
                    if (wp) g = (w_f32 ? reinterpret_cast<const float*>(wp)[i]
                                       : bf2f(reinterpret_cast<const uint16_t*>(wp)[i])) + wadd;
                    yr[i] = f2bf((v * sc) * g * mult);
                }
            });
        });
        return RAD_OK;
    } catch (...) {
        return RAD_E_DEVICE;
    }
}

/* ================================================================== add_rmsnorm */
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

    constexpr int kWg = 256;
    try {
        q->submit([&](sycl::handler& h) {
            sycl::local_accessor<float, 1> sRed(sycl::range<1>(kWg), h);
            h.parallel_for(sycl::nd_range<1>((size_t)M * kWg, kWg), [=](sycl::nd_item<1> it) {
                const int m = (int)it.get_group_linear_id();
                const int tid = (int)it.get_local_linear_id();
                uint16_t* xr = xp + (int64_t)m * x_ld;
                const uint16_t* ar = ap + (int64_t)m * a_ld;
                float ss = 0.0f;
                for (int i = tid; i < (int)n; i += kWg) {
                    const uint16_t hx = f2bf(bf2f(xr[i]) + bf2f(ar[i]));
                    xr[i] = hx;
                    const float v = bf2f(hx);
                    ss += v * v;
                }
                sRed[tid] = ss;
                sycl::group_barrier(it.get_group());
                for (int s = kWg >> 1; s > 0; s >>= 1) {
                    if (tid < s) sRed[tid] += sRed[tid + s];
                    sycl::group_barrier(it.get_group());
                }
                const float sc = sycl::rsqrt(sRed[0] / (float)n + eps);
                uint16_t* yr = yp + (int64_t)m * y_ld;
                for (int i = tid; i < (int)n; i += kWg) {
                    const float g = (w_f32 ? reinterpret_cast<const float*>(wp)[i]
                                           : bf2f(reinterpret_cast<const uint16_t*>(wp)[i])) + wadd;
                    yr[i] = f2bf((bf2f(xr[i]) * sc) * g * mult);
                }
            });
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

    constexpr int kWg = 256;
    try {
        q->submit([&](sycl::handler& h) {
            sycl::local_accessor<float, 1> sRed(sycl::range<1>(kWg), h);
            h.parallel_for(sycl::nd_range<1>((size_t)M * kWg, kWg), [=](sycl::nd_item<1> it) {
                const int m = (int)it.get_group_linear_id();
                const int tid = (int)it.get_local_linear_id();
                const uint16_t* ar = ap + (int64_t)m * a_ld;
                uint16_t* xr = xp + (int64_t)m * x_ld;
                uint16_t* yr = yp + (int64_t)m * y_ld;

                float ss = 0.0f;
                for (int i = tid; i < (int)n; i += kWg) {
                    const float v = bf2f(ar[i]);
                    ss += v * v;
                }
                sRed[tid] = ss;
                sycl::group_barrier(it.get_group());
                for (int s = kWg >> 1; s > 0; s >>= 1) {
                    if (tid < s) sRed[tid] += sRed[tid + s];
                    sycl::group_barrier(it.get_group());
                }
                const float sa = sycl::rsqrt(sRed[0] / (float)n + eps);

                ss = 0.0f;
                for (int i = tid; i < (int)n; i += kWg) {
                    const float g = wa_f32 ? reinterpret_cast<const float*>(wap)[i]
                                           : bf2f(reinterpret_cast<const uint16_t*>(wap)[i]);
                    const float t = bf2f(f2bf((bf2f(ar[i]) * sa) * g));
                    const uint16_t hx = f2bf(bf2f(xr[i]) + t);
                    xr[i] = hx;
                    const float xv = bf2f(hx);
                    ss += xv * xv;
                }
                sRed[tid] = ss;
                sycl::group_barrier(it.get_group());
                for (int s = kWg >> 1; s > 0; s >>= 1) {
                    if (tid < s) sRed[tid] += sRed[tid + s];
                    sycl::group_barrier(it.get_group());
                }
                const float sx = sycl::rsqrt(sRed[0] / (float)n + eps);
                for (int i = tid; i < (int)n; i += kWg) {
                    const float g = wy_f32 ? reinterpret_cast<const float*>(wyp)[i]
                                           : bf2f(reinterpret_cast<const uint16_t*>(wyp)[i]);
                    yr[i] = f2bf((bf2f(xr[i]) * sx) * g);
                }
            });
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
    constexpr int kWg = 256;
    try {
        q->submit([&](sycl::handler& h) {
            sycl::local_accessor<float, 1> sRed(sycl::range<1>(kWg), h);
            h.parallel_for(sycl::nd_range<1>((size_t)M * kWg, kWg), [=](sycl::nd_item<1> it) {
                const int m = (int)it.get_group_linear_id();
                const int tid = (int)it.get_local_linear_id();
                float sum = 0.0f;
                for (int i = tid; i < (int)n; i += kWg) sum += ld_any(xp, (int64_t)m * x_ld + i, xdt);
                sRed[tid] = sum;
                sycl::group_barrier(it.get_group());
                for (int s = kWg >> 1; s > 0; s >>= 1) {
                    if (tid < s) sRed[tid] += sRed[tid + s];
                    sycl::group_barrier(it.get_group());
                }
                const float mean = sRed[0] / (float)n;
                float var = 0.0f;
                for (int i = tid; i < (int)n; i += kWg) {
                    const float d = ld_any(xp, (int64_t)m * x_ld + i, xdt) - mean;
                    var += d * d;
                }
                sRed[tid] = var;
                sycl::group_barrier(it.get_group());
                for (int s = kWg >> 1; s > 0; s >>= 1) {
                    if (tid < s) sRed[tid] += sRed[tid + s];
                    sycl::group_barrier(it.get_group());
                }
                const float inv = sycl::rsqrt(sRed[0] / (float)n + eps);
                for (int i = tid; i < (int)n; i += kWg) {
                    const float xv = ld_any(xp, (int64_t)m * x_ld + i, xdt);
                    const float wv = ld_any(wp, i, wdt);
                    const float bv = bp ? ld_any(bp, i, bdt) : 0.0f;
                    st_any(yp, (int64_t)m * y_ld + i, (xv - mean) * inv * wv + bv, xdt);
                }
            });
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
        q->parallel_for(sycl::range<2>((size_t)M, (size_t)n), [=](sycl::id<2> id) {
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
        q->parallel_for(sycl::range<2>((size_t)M, (size_t)n), [=](sycl::id<2> id) {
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
        q->parallel_for(sycl::range<2>((size_t)M, (size_t)n), [=](sycl::id<2> id) {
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
        q->parallel_for(sycl::range<2>((size_t)M, (size_t)n), [=](sycl::id<2> id) {
            const int m = (int)id[0], i = (int)id[1];
            st_any(yp, (int64_t)m * y_ld + i, ld_any(xp, (int64_t)m * x_ld + i, dt) * sc, dt);
        });
        return RAD_OK;
    } catch (...) {
        return RAD_E_DEVICE;
    }
}

/* ================================================================== gated & unary activations */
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
        q->parallel_for(sycl::range<2>((size_t)M, (size_t)n), [=](sycl::id<2> id) {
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
        q->parallel_for(sycl::range<2>((size_t)M, (size_t)n), [=](sycl::id<2> id) {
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
        q->parallel_for(sycl::range<2>((size_t)M, (size_t)n), [=](sycl::id<2> id) {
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
    constexpr int kWg = 128;
    try {
        q->submit([&](sycl::handler& h) {
            sycl::local_accessor<float, 1> sRed(sycl::range<1>(kWg), h);
            h.parallel_for(sycl::nd_range<1>((size_t)M * kWg, kWg), [=](sycl::nd_item<1> it) {
                const int m = (int)it.get_group_linear_id();
                const int tid = (int)it.get_local_linear_id();
                float mx = -1e38f;
                for (int i = tid; i < (int)n; i += kWg) {
                    const float v = ld_any(xp, (int64_t)m * x_ld + i, dt);
                    if (v > mx) mx = v;
                }
                sRed[tid] = mx;
                sycl::group_barrier(it.get_group());
                for (int s = kWg >> 1; s > 0; s >>= 1) {
                    if (tid < s && sRed[tid + s] > sRed[tid]) sRed[tid] = sRed[tid + s];
                    sycl::group_barrier(it.get_group());
                }
                const float rmax = sRed[0];
                float sum = 0.0f;
                for (int i = tid; i < (int)n; i += kWg)
                    sum += sycl::exp(ld_any(xp, (int64_t)m * x_ld + i, dt) - rmax);
                sRed[tid] = sum;
                sycl::group_barrier(it.get_group());
                for (int s = kWg >> 1; s > 0; s >>= 1) {
                    if (tid < s) sRed[tid] += sRed[tid + s];
                    sycl::group_barrier(it.get_group());
                }
                const float inv = sRed[0] > 0.0f ? (1.0f / sRed[0]) : 0.0f;
                for (int i = tid; i < (int)n; i += kWg)
                    st_any(yp, (int64_t)m * y_ld + i,
                           sycl::exp(ld_any(xp, (int64_t)m * x_ld + i, dt) - rmax) * inv, dt);
            });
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
        q->parallel_for(sycl::range<2>((size_t)M, (size_t)n), [=](sycl::id<2> id) {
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
        q->parallel_for(sycl::range<2>((size_t)M, (size_t)n_embd), [=](sycl::id<2> id) {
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

/* ================================================================== rope & qk_norm_rope */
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

    auto* qkvp = reinterpret_cast<uint16_t*>(qkv->data);
    const void* posp = pos->data;
    try {
        q->parallel_for(sycl::range<3>((size_t)M, (size_t)n_rot_heads, (size_t)half),
                        [=](sycl::id<3> id) {
                            const int m = (int)id[0], hh = (int)id[1], i = (int)id[2];
                            const float p = (pos_f32 ? reinterpret_cast<const float*>(posp)[m]
                                                     : (float)reinterpret_cast<const int32_t*>(posp)[m]) /
                                            div;
                            const float inv = 1.0f / sycl::pow(theta, (float)(2 * i) / (float)rot);
                            const float ang = p * inv;
                            const float sn = sycl::sin(ang);
                            const float cs = sycl::cos(ang);
                            uint16_t* h = qkvp + (int64_t)m * ld + (int64_t)hh * head_dim;
                            const int i0 = gptj ? (2 * i) : i;
                            const int i1 = gptj ? (2 * i + 1) : (i + (int)half);
                            const float x0 = bf2f(h[i0]), x1 = bf2f(h[i1]);
                            h[i0] = f2bf(x0 * cs - x1 * sn);
                            h[i1] = f2bf(x0 * sn + x1 * cs);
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

    constexpr int kWg = 64;
    const size_t nwg = (size_t)M * (size_t)n_norm;
    try {
        q->submit([&](sycl::handler& h) {
            sycl::local_accessor<float, 1> sBuf(sycl::range<1>(512), h);
            sycl::local_accessor<float, 1> sRed(sycl::range<1>(kWg), h);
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
                sRed[tid] = ss;
                sycl::group_barrier(it.get_group());
                for (int s = kWg >> 1; s > 0; s >>= 1) {
                    if (tid < s) sRed[tid] += sRed[tid + s];
                    sycl::group_barrier(it.get_group());
                }
                const float sc = sycl::rsqrt(sRed[0] / (float)head_dim + eps);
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
                                             : (float)reinterpret_cast<const int32_t*>(posp)[m]) /
                                    div;
                    const int half = (int)(rot / 2);
                    for (int i = tid; i < half; i += kWg) {
                        const float inv = 1.0f / sycl::pow(theta, (float)(2 * i) / (float)rot);
                        const float ang = p * inv;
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

/* ================================================================== kv_store (bf16/i8/fp8) */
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
        q->parallel_for(sycl::range<2>((size_t)T, (size_t)lane), [=](sycl::id<2> id) {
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
        q->submit([&](sycl::handler& h) {
            sycl::local_accessor<float, 1> sKm(sycl::range<1>(kWg), h);
            sycl::local_accessor<float, 1> sVm(sycl::range<1>(kWg), h);
            h.parallel_for(sycl::nd_range<1>(nwg * kWg, kWg), [=](sycl::nd_item<1> it) {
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
                sKm[tid] = km;
                sVm[tid] = vm;
                sycl::group_barrier(it.get_group());
                for (int st = kWg >> 1; st > 0; st >>= 1) {
                    if (tid < st) {
                        if (sKm[tid + st] > sKm[tid]) sKm[tid] = sKm[tid + st];
                        if (sVm[tid + st] > sVm[tid]) sVm[tid] = sVm[tid + st];
                    }
                    sycl::group_barrier(it.get_group());
                }
                const uint16_t k16 = f2h(sycl::fmin(sKm[0] / 127.0f, 515.0f));
                const uint16_t v16 = f2h(sycl::fmin(sVm[0] / 127.0f, 515.0f));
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
        q->parallel_for(sycl::range<2>((size_t)T, (size_t)lane), [=](sycl::id<2> id) {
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
