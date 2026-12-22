// SPDX-License-Identifier: Apache-2.0
/* libxpu/xpu_ggml.cpp -- All 19 llama.cpp GGUF block formats on Intel XPU SYCL
 * (gemm_nt_ggml, logits_gemm_ggml, moe_gemm_ggml, embed_lookup_ggml).
 * Shares kernelcommon/rad_ggml_decode.h bit-for-bit with AMD HIP, NVIDIA CUDA, and host. */
#include "rad_ggml_decode.h"
#include "xpu_common.h"
#include "xpu_plugin.h"

#include <cstdint>
#include <type_traits>

namespace {

using namespace xpu;

template <typename Fn>
int dispatch_ggml_type(int ty, Fn&& fn) {
    switch (ty) {
        case RAD_GG_Q4_0:    return fn(std::integral_constant<int, RAD_GG_Q4_0>{});
        case RAD_GG_Q4_1:    return fn(std::integral_constant<int, RAD_GG_Q4_1>{});
        case RAD_GG_Q5_0:    return fn(std::integral_constant<int, RAD_GG_Q5_0>{});
        case RAD_GG_Q5_1:    return fn(std::integral_constant<int, RAD_GG_Q5_1>{});
        case RAD_GG_Q8_0:    return fn(std::integral_constant<int, RAD_GG_Q8_0>{});
        case RAD_GG_IQ4_NL:  return fn(std::integral_constant<int, RAD_GG_IQ4_NL>{});
        case RAD_GG_Q2_K:    return fn(std::integral_constant<int, RAD_GG_Q2_K>{});
        case RAD_GG_Q3_K:    return fn(std::integral_constant<int, RAD_GG_Q3_K>{});
        case RAD_GG_Q4_K:    return fn(std::integral_constant<int, RAD_GG_Q4_K>{});
        case RAD_GG_Q5_K:    return fn(std::integral_constant<int, RAD_GG_Q5_K>{});
        case RAD_GG_Q6_K:    return fn(std::integral_constant<int, RAD_GG_Q6_K>{});
        case RAD_GG_IQ4_XS:  return fn(std::integral_constant<int, RAD_GG_IQ4_XS>{});
        case RAD_GG_IQ2_XXS: return fn(std::integral_constant<int, RAD_GG_IQ2_XXS>{});
        case RAD_GG_IQ2_XS:  return fn(std::integral_constant<int, RAD_GG_IQ2_XS>{});
        case RAD_GG_IQ2_S:   return fn(std::integral_constant<int, RAD_GG_IQ2_S>{});
        case RAD_GG_IQ3_XXS: return fn(std::integral_constant<int, RAD_GG_IQ3_XXS>{});
        case RAD_GG_IQ3_S:   return fn(std::integral_constant<int, RAD_GG_IQ3_S>{});
        case RAD_GG_IQ1_S:   return fn(std::integral_constant<int, RAD_GG_IQ1_S>{});
        case RAD_GG_IQ1_M:   return fn(std::integral_constant<int, RAD_GG_IQ1_M>{});
        default:             return RAD_E_UNSUPPORTED;
    }
}

template <bool OUT_F32, int T>
int launch_ggml_gemm_t(sycl::queue& q, const uint16_t* A, int64_t lda, const uint8_t* W,
                       int64_t row_bytes, void* Y, int64_t ldc, int M, int N, int K) {
    constexpr int kGrp = 16;
    constexpr int kOutPerWg = 8;
    constexpr int kWg = kGrp * kOutPerWg;
    const int n_slabs = K / 32;
    const int64_t total_out = (int64_t)M * N;
    const size_t nwg = (size_t)((total_out + kOutPerWg - 1) / kOutPerWg);
    try {
        q.submit([&](sycl::handler& h) {
            sycl::local_accessor<float, 1> smem(sycl::range<1>(kWg), h);
            h.parallel_for(sycl::nd_range<1>(nwg * kWg, kWg), [=](sycl::nd_item<1> it) {
                const int wg = (int)it.get_group_linear_id();
                const int lid = (int)it.get_local_linear_id();
                const int r_in_wg = lid / kGrp;
                const int lane = lid - r_in_wg * kGrp;
                const int64_t idx = (int64_t)wg * kOutPerWg + r_in_wg;
                float acc = 0.0f;
                if (idx < total_out) {
                    const int m = (int)(idx / N);
                    const int n = (int)(idx - (int64_t)m * N);
                    const uint16_t* a_row = A + (int64_t)m * lda;
                    const uint8_t* w_row = W + (int64_t)n * row_bytes;
                    float w32[32];
                    for (int s = lane; s < n_slabs; s += kGrp) {
                        rad_ggml_decode32<T>(w_row, s, w32);
                        const int k0 = s * 32;
                        for (int i = 0; i < 32; ++i) acc += bf2f(a_row[k0 + i]) * w32[i];
                    }
                }
                smem[lid] = acc;
                sycl::group_barrier(it.get_group());
                if (lane == 0 && idx < total_out) {
                    float sum = 0.0f;
                    const int base = r_in_wg * kGrp;
                    for (int i = 0; i < kGrp; ++i) sum += smem[base + i];
                    const int m = (int)(idx / N);
                    const int n = (int)(idx - (int64_t)m * N);
                    if constexpr (OUT_F32)
                        reinterpret_cast<float*>(Y)[(int64_t)m * ldc + n] = sum;
                    else
                        reinterpret_cast<uint16_t*>(Y)[(int64_t)m * ldc + n] = f2bf(sum);
                }
            });
        });
        return RAD_OK;
    } catch (...) {
        return RAD_E_DEVICE;
    }
}

template <bool OUT_F32>
int launch_ggml_gemm(sycl::queue& q, const uint16_t* A, int64_t lda, const uint8_t* W,
                     int64_t row_bytes, void* Y, int64_t ldc, int M, int N, int K, int ty) {
    return dispatch_ggml_type(ty, [&](auto tag) {
        return launch_ggml_gemm_t<OUT_F32, decltype(tag)::value>(
            q, A, lda, W, row_bytes, Y, ldc, M, N, K);
    });
}

template <int T>
int launch_ggml_moe_t(sycl::queue& q, const uint16_t* ap, int64_t a_ld, int64_t AR,
                      const uint8_t* wp, int64_t row_bytes, int64_t exp_bytes,
                      const int32_t* stp, const int32_t* offp, uint16_t* yp, int64_t y_ld,
                      int64_t T_rows, int64_t N, int64_t K, int64_t n_expert, int64_t top_k,
                      int sorted_a) {
    const int n_slabs = (int)(K / 32);
    constexpr int kGrp = 16;
    constexpr int kOutPerWg = 8;
    constexpr int kWg = kGrp * kOutPerWg;
    const int64_t total_out = T_rows * N;
    const size_t nwg = (size_t)((total_out + kOutPerWg - 1) / kOutPerWg);
    try {
        q.submit([&](sycl::handler& h) {
            sycl::local_accessor<float, 1> smem(sycl::range<1>(kWg), h);
            h.parallel_for(sycl::nd_range<1>(nwg * kWg, kWg), [=](sycl::nd_item<1> it) {
                const int wg = (int)it.get_group_linear_id();
                const int lid = (int)it.get_local_linear_id();
                const int r_in_wg = lid / kGrp;
                const int lane = lid - r_in_wg * kGrp;
                const int64_t idx = (int64_t)wg * kOutPerWg + r_in_wg;
                float acc = 0.0f;
                int row = 0, n = 0;
                bool valid = false;
                if (idx < total_out) {
                    row = (int)(idx / N);
                    n = (int)(idx - (int64_t)row * N);
                    const int stv = stp[row];
                    if (stv >= 0) {
                        int lo = 0, hi = (int)n_expert;
                        while (lo + 1 < hi) {
                            const int mid = (lo + hi) >> 1;
                            if (offp[mid] <= row) lo = mid;
                            else hi = mid;
                        }
                        if (row >= offp[lo] && row < offp[lo + 1]) {
                            const int a_row = sorted_a ? row : (stv / (int)top_k);
                            if (a_row >= 0 && a_row < (int)AR) {
                                valid = true;
                                const uint16_t* ar = ap + (int64_t)a_row * a_ld;
                                const uint8_t* wr = wp + (int64_t)lo * exp_bytes + (int64_t)n * row_bytes;
                                float w32[32];
                                for (int s = lane; s < n_slabs; s += kGrp) {
                                    rad_ggml_decode32<T>(wr, s, w32);
                                    const int k0 = s * 32;
                                    for (int i = 0; i < 32; ++i) acc += bf2f(ar[k0 + i]) * w32[i];
                                }
                            }
                        }
                    }
                }
                smem[lid] = acc;
                sycl::group_barrier(it.get_group());
                if (lane == 0 && idx < total_out) {
                    float sum = 0.0f;
                    if (valid) {
                        const int base = r_in_wg * kGrp;
                        for (int i = 0; i < kGrp; ++i) sum += smem[base + i];
                    }
                    yp[(int64_t)row * y_ld + n] = f2bf(sum);
                }
            });
        });
        return RAD_OK;
    } catch (...) {
        return RAD_E_DEVICE;
    }
}

template <int T>
int launch_ggml_embed_t(sycl::queue& q, const int32_t* tokp, const uint8_t* wp, uint16_t* xp,
                        int64_t x_ld, int64_t row_bytes, int64_t M, int64_t n_embd,
                        int64_t n_vocab, int64_t vocab_off, float mult) {
    const int n_slabs = (int)(n_embd / 32);
    try {
        q.parallel_for(sycl::range<2>((size_t)M, (size_t)n_slabs), [=](sycl::id<2> id) {
            const int m = (int)id[0];
            const int s = (int)id[1];
            const int64_t tid = (int64_t)tokp[m] - vocab_off;
            uint16_t* dst = xp + (int64_t)m * x_ld + s * 32;
            if (tid < 0 || tid >= n_vocab) {
                for (int i = 0; i < 32; ++i) dst[i] = 0;
                return;
            }
            float w32[32];
            rad_ggml_decode32<T>(wp + tid * row_bytes, s, w32);
            for (int i = 0; i < 32; ++i) dst[i] = f2bf(w32[i] * mult);
        });
        return RAD_OK;
    } catch (...) {
        return RAD_E_DEVICE;
    }
}

}  // namespace

extern "C" int xpu_rad_gemm_nt_ggml(const RadArgs* a, RadStream stream) {
    auto* q = stream_queue(stream);
    const RadTensor *A = opt(a, 0), *W = opt(a, 1), *Y = opt(a, 2);
    if (!q || !A || !W || !Y) return RAD_E_INVAL;
    if (A->dtype != RAD_BF16 || Y->dtype != RAD_BF16) return RAD_E_DTYPE;
    const int ty = rad_ggml_type_from_name(gets(a, "type"));
    if (ty < 0) return RAD_E_UNSUPPORTED;
    const int64_t N = geti_or(a, "N", 0);
    const int64_t K = geti_or(a, "K", 0);
    const int qk = rad_ggml_block_elems(ty);
    if (N <= 0 || K <= 0 || qk <= 0 || (K % qk) != 0) return RAD_E_SHAPE;
    int64_t M = 0, Ma = 0;
    const int64_t ldc = rows_pitch(Y, N, &M);
    const int64_t lda = rows_pitch(A, K, &Ma);
    if (ldc < 0 || lda < 0 || M <= 0 || Ma < M) return RAD_E_STRIDE;
    const int64_t row_bytes = (K / qk) * (int64_t)rad_ggml_block_bytes(ty);
    return launch_ggml_gemm<false>(*q, (const uint16_t*)A->data, lda, (const uint8_t*)W->data,
                                   row_bytes, Y->data, ldc, (int)M, (int)N, (int)K, ty);
}

extern "C" int xpu_rad_logits_gemm_ggml(const RadArgs* a, RadStream stream) {
    auto* q = stream_queue(stream);
    const RadTensor *A = opt(a, 0), *W = opt(a, 1), *Y = opt(a, 2);
    if (!q || !A || !W || !Y) return RAD_E_INVAL;
    if (A->dtype != RAD_BF16 || Y->dtype != RAD_F32) return RAD_E_DTYPE;
    const int ty = rad_ggml_type_from_name(gets(a, "type"));
    if (ty < 0) return RAD_E_UNSUPPORTED;
    const int64_t N = geti_or(a, "n_vocab", 0);
    const int64_t K = geti_or(a, "n_embd", 0);
    const int qk = rad_ggml_block_elems(ty);
    if (N <= 0 || K <= 0 || qk <= 0 || (K % qk) != 0) return RAD_E_SHAPE;
    int64_t M = 0, Ma = 0;
    const int64_t ldc = rows_pitch(Y, N, &M);
    const int64_t lda = rows_pitch(A, K, &Ma);
    if (ldc < 0 || lda < 0 || M <= 0 || Ma < M) return RAD_E_STRIDE;
    const int64_t row_bytes = (K / qk) * (int64_t)rad_ggml_block_bytes(ty);
    return launch_ggml_gemm<true>(*q, (const uint16_t*)A->data, lda, (const uint8_t*)W->data,
                                  row_bytes, Y->data, ldc, (int)M, (int)N, (int)K, ty);
}

extern "C" int xpu_rad_moe_gemm_ggml(const RadArgs* a, RadStream stream) {
    auto* q = stream_queue(stream);
    if (!q || !a || !a->t || a->n_t < 5) return RAD_E_INVAL;
    const RadTensor *A = opt(a, 0), *W = opt(a, 1), *ST = opt(a, 2),
                    *OFF = opt(a, 3), *Y = opt(a, 4);
    if (!A || !W || !ST || !OFF || !Y) return RAD_E_INVAL;
    if (A->dtype != RAD_BF16 || Y->dtype != RAD_BF16 || ST->dtype != RAD_I32 || OFF->dtype != RAD_I32)
        return RAD_E_DTYPE;
    const int ty = rad_ggml_type_from_name(gets(a, "type"));
    if (ty < 0) return RAD_E_UNSUPPORTED;
    const char* ord = gets(a, "a_order");
    const int sorted_a = (ord && std::strcmp(ord, "sorted") == 0) ? 1 : 0;

    const int64_t N = geti_or(a, "N", 0);
    const int64_t K = geti_or(a, "K", 0);
    const int64_t n_expert = geti_or(a, "n_expert", 0);
    const int64_t top_k = geti_or(a, "top_k", 1);
    const int qk = rad_ggml_block_elems(ty);
    if (N <= 0 || K <= 0 || n_expert <= 0 || top_k <= 0 || qk <= 0 || (K % qk) != 0)
        return RAD_E_SHAPE;

    int64_t T_rows = 0, AR = 0;
    const int64_t y_ld = rows_pitch(Y, N, &T_rows);
    const int64_t a_ld = rows_pitch(A, K, &AR);
    if (y_ld < 0 || a_ld < 0 || T_rows <= 0 || AR <= 0) return RAD_E_STRIDE;

    const int64_t row_bytes = (K / qk) * (int64_t)rad_ggml_block_bytes(ty);
    const int64_t exp_bytes = N * row_bytes;
    return dispatch_ggml_type(ty, [&](auto tag) {
        return launch_ggml_moe_t<decltype(tag)::value>(
            *q, (const uint16_t*)A->data, a_ld, AR, (const uint8_t*)W->data, row_bytes, exp_bytes,
            (const int32_t*)ST->data, (const int32_t*)OFF->data, (uint16_t*)Y->data, y_ld,
            T_rows, N, K, n_expert, top_k, sorted_a);
    });
}

extern "C" int xpu_rad_embed_lookup_ggml(const RadArgs* a, RadStream stream) {
    auto* q = stream_queue(stream);
    const RadTensor *TOK = opt(a, 0), *W = opt(a, 1), *X = opt(a, 2);
    if (!q || !TOK || !W || !X) return RAD_E_INVAL;
    if (TOK->dtype != RAD_I32 || X->dtype != RAD_BF16) return RAD_E_DTYPE;
    const int ty = rad_ggml_type_from_name(gets(a, "type"));
    if (ty < 0) return RAD_E_UNSUPPORTED;
    const int64_t n_embd = geti_or(a, "n_embd", 0);
    const int64_t n_vocab = geti_or(a, "n_vocab", 0);
    const int64_t vocab_off = geti_or(a, "vocab_offset", 0);
    const float mult = (float)getf_or(a, "mult", 1.0);
    const int qk = rad_ggml_block_elems(ty);
    if (n_embd <= 0 || n_vocab <= 0 || qk <= 0 || (n_embd % qk) != 0) return RAD_E_SHAPE;
    int64_t M = 0;
    const int64_t x_ld = rows_pitch(X, n_embd, &M);
    if (x_ld < 0 || M <= 0 || numel(TOK) < M) return RAD_E_STRIDE;

    const int64_t row_bytes = (n_embd / qk) * (int64_t)rad_ggml_block_bytes(ty);
    return dispatch_ggml_type(ty, [&](auto tag) {
        return launch_ggml_embed_t<decltype(tag)::value>(
            *q, (const int32_t*)TOK->data, (const uint8_t*)W->data, (uint16_t*)X->data,
            x_ld, row_bytes, M, n_embd, n_vocab, vocab_off, mult);
    });
}
