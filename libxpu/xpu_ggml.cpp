// SPDX-License-Identifier: Apache-2.0
/* libxpu/xpu_ggml.cpp -- Subgroup-vectorized GGUF native-block kernels (all 19 llama.cpp
 * formats: gemm_nt_ggml, logits_gemm_ggml, moe_gemm_ggml, embed_lookup_ggml) on Intel XPU SYCL.
 * Shares kernelcommon/rad_ggml_decode.h bit-for-bit with AMD HIP, NVIDIA CUDA, and host.
 * Uses handler-free nd_launch + reqd_sub_group_size(16) hardware reduce_over_group (zero SLM). */
#include "rad_ggml_decode.h"
#include "xpu_common.h"
#include "xpu_plugin.h"
#include "xpu_vllm_infra.h"

#include <cstdint>
#include <cstring>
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
int launch_ggml_gemm_tiled_t(sycl::queue& q, const uint16_t* A, int64_t lda, const uint8_t* W,
                             int64_t row_bytes, void* Y, int64_t ldc, int M, int N, int K) {
    /* 16x16 SLM-tiled prefill: decodes each 32-element GGUF slab once per N column into SLM
     * and reuses it across 16 batch rows (16x reduction in weight bandwidth & dequant ALU). */
    constexpr int kTm = 16;
    constexpr int kTn = 16;
    constexpr int kTk = 32;
    const int n_slabs = K / kTk;
    const size_t gm = (size_t)((M + kTm - 1) / kTm) * kTm;
    const size_t gn = (size_t)((N + kTn - 1) / kTn) * kTn;
    try {
        q.submit([&](sycl::handler& h) {
            sycl::local_accessor<float, 2> sA(sycl::range<2>(kTm, kTk), h);
            sycl::local_accessor<float, 2> sW(sycl::range<2>(kTn, kTk), h);
            h.parallel_for(
                sycl::nd_range<2>(sycl::range<2>(gm, gn), sycl::range<2>(kTm, kTn)),
                [=](sycl::nd_item<2> it) {
                    const int lm = (int)it.get_local_id(0);
                    const int ln = (int)it.get_local_id(1);
                    const int tid = lm * kTn + ln;
                    const int m0 = (int)it.get_group(0) * kTm;
                    const int n0 = (int)it.get_group(1) * kTn;
                    const int m  = m0 + lm;
                    const int n  = n0 + ln;
                    float acc = 0.0f;

                    for (int s = 0; s < n_slabs; ++s) {
                        const int k0 = s * kTk;
                        /* Cooperative load of A[m0..m0+15, k0..k0+31] (512 elems / 256 threads = 2/thread). */
                        for (int idx = tid; idx < kTm * kTk; idx += kTm * kTn) {
                            const int rm = idx / kTk;
                            const int kk = idx - rm * kTk;
                            const int mm = m0 + rm;
                            sA[rm][kk] = (mm < M) ? bf2f(A[(int64_t)mm * lda + k0 + kk]) : 0.0f;
                        }
                        /* One thread per output column (tid < kTn) decodes its 32-elem GGUF slab once. */
                        if (tid < kTn) {
                            const int nn = n0 + tid;
                            if (nn < N) {
                                float w32[32];
                                rad_ggml_decode32<T>(W + (int64_t)nn * row_bytes, s, w32);
#pragma unroll
                                for (int kk = 0; kk < kTk; ++kk) sW[tid][kk] = w32[kk];
                            } else {
#pragma unroll
                                for (int kk = 0; kk < kTk; ++kk) sW[tid][kk] = 0.0f;
                            }
                        }
                        sycl::group_barrier(it.get_group());
#pragma unroll 8
                        for (int kk = 0; kk < kTk; ++kk) acc += sA[lm][kk] * sW[ln][kk];
                        sycl::group_barrier(it.get_group());
                    }

                    if (m < M && n < N) {
                        if constexpr (OUT_F32)
                            reinterpret_cast<float*>(Y)[(int64_t)m * ldc + n] = acc;
                        else
                            reinterpret_cast<uint16_t*>(Y)[(int64_t)m * ldc + n] = f2bf(acc);
                    }
                });
        });
        return RAD_OK;
    } catch (...) {
        return RAD_E_DEVICE;
    }
}

template <bool OUT_F32, int T>
int launch_ggml_gemm_t(sycl::queue& q, const uint16_t* A, int64_t lda, const uint8_t* W,
                       int64_t row_bytes, void* Y, int64_t ldc, int M, int N, int K) {
    if (M >= 8) {
        return launch_ggml_gemm_tiled_t<OUT_F32, T>(q, A, lda, W, row_bytes, Y, ldc, M, N, K);
    }
    /* Decode & tiny-batch (M = 1..7): 1 sub-group per output column n; decodes each 32-element
     * GGUF weight slab ONCE and multiplies across all M batch rows in registers! */
    constexpr int kSg = 16;
    constexpr int kOutPerWg = 8;
    constexpr int kWg = kSg * kOutPerWg;
    const int n_slabs = K / 32;
    const size_t nwg = (size_t)((N + kOutPerWg - 1) / kOutPerWg);
    try {
        sycl_submit_1d(q, nwg * kWg, kWg, [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(kSg)]] {
            auto sg = it.get_sub_group();
            const int r_in_wg = (int)sg.get_group_linear_id();
            const int lane = (int)sg.get_local_linear_id();
            const int n = (int)it.get_group_linear_id() * kOutPerWg + r_in_wg;
            if (n >= N) return;
            const uint8_t* w_row = W + (int64_t)n * row_bytes;
            float acc[7] = { 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f };
            float w32[32];
            for (int s = lane; s < n_slabs; s += kSg) {
                rad_ggml_decode32<T>(w_row, s, w32);
                const int k0 = s * 32;
                for (int m = 0; m < M; ++m) {
                    const uint16_t* a_row = A + (int64_t)m * lda + k0;
                    float dot = 0.0f;
#pragma unroll 8
                    for (int i = 0; i < 32; ++i) dot += bf2f(a_row[i]) * w32[i];
                    acc[m] += dot;
                }
            }
            for (int m = 0; m < M; ++m) {
                const float sum = sycl::reduce_over_group(sg, acc[m], sycl::plus<float>());
                if (lane == 0) {
                    if constexpr (OUT_F32)
                        reinterpret_cast<float*>(Y)[(int64_t)m * ldc + n] = sum;
                    else
                        reinterpret_cast<uint16_t*>(Y)[(int64_t)m * ldc + n] = f2bf(sum);
                }
            }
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
    constexpr int kSg = 16;
    constexpr int kOutPerWg = 8;
    constexpr int kWg = kSg * kOutPerWg;
    const int64_t total_out = T_rows * N;
    const size_t nwg = (size_t)((total_out + kOutPerWg - 1) / kOutPerWg);
    try {
        sycl_submit_1d(q, nwg * kWg, kWg, [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(kSg)]] {
            auto sg = it.get_sub_group();
            const int r_in_wg = (int)sg.get_group_linear_id();
            const int lane = (int)sg.get_local_linear_id();
            const int64_t idx = (int64_t)it.get_group_linear_id() * kOutPerWg + r_in_wg;
            if (idx >= total_out) return;
            const int row = (int)(idx / N);
            const int n = (int)(idx - (int64_t)row * N);
            const int stv = stp[row];
            float acc = 0.0f;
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
                        const uint16_t* ar = ap + (int64_t)a_row * a_ld;
                        const uint8_t* wr = wp + (int64_t)lo * exp_bytes + (int64_t)n * row_bytes;
                        float w32[32];
                        for (int s = lane; s < n_slabs; s += kSg) {
                            rad_ggml_decode32<T>(wr, s, w32);
                            const int k0 = s * 32;
#pragma unroll 8
                            for (int i = 0; i < 32; ++i) acc += bf2f(ar[k0 + i]) * w32[i];
                        }
                    }
                }
            }
            const float sum = sycl::reduce_over_group(sg, acc, sycl::plus<float>());
            if (lane == 0) yp[(int64_t)row * y_ld + n] = f2bf(sum);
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
        sycl_submit(q, sycl::range<2>((size_t)M, (size_t)n_slabs), [=](sycl::id<2> id) {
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
