// SPDX-License-Identifier: Apache-2.0
/* cu_cublas.cpp -- dynamic runtime loader for cuBLAS / cuBLASLt.
 *
 * Adapted from Basalt (https://github.com/jesdga95/basalt, src/platform/cublas_library.cpp,
 * MIT License, Copyright (c) 2026 Jesus Gulfo).
 * Modified for smooth-radiance: non-fatal error return, thread-safe per-device handle pool,
 * and automatic /usr/local/cuda/lib64 fallback lookup on Linux.
 */
#include "cu_cublas.h"
#include "rad_abi.h"

#include <dlfcn.h>

#include <cstdio>
#include <cstdlib>
#include <mutex>
#include <string>
#include <unordered_map>

namespace {

#define RAD_CUBLAS_FNS(X)                                                                          \
    X(0, cublasCreate_v2, (cublasHandle_t*))                                                       \
    X(0, cublasDestroy_v2, (cublasHandle_t))                                                       \
    X(0, cublasSetStream_v2, (cublasHandle_t, cudaStream_t))                                       \
    X(0, cublasSetMathMode, (cublasHandle_t, cublasMath_t))                                        \
    X(0, cublasSetPointerMode_v2, (cublasHandle_t, cublasPointerMode_t))                           \
    X(0, cublasGemmEx,                                                                             \
      (cublasHandle_t, cublasOperation_t, cublasOperation_t, int, int, int, const void*,           \
       const void*, cudaDataType, int, const void*, cudaDataType, int, const void*, void*,         \
       cudaDataType, int, cublasComputeType_t, cublasGemmAlgo_t))                                  \
    X(1, cublasLtCreate, (cublasLtHandle_t*))                                                      \
    X(1, cublasLtDestroy, (cublasLtHandle_t))

struct CublasTable {
#define ENTRY(lib, name, params) cublasStatus_t(CUBLASWINAPI* name) params = nullptr;
    RAD_CUBLAS_FNS(ENTRY)
#undef ENTRY
    void* libs[2] = { nullptr, nullptr };
    bool  loaded  = false;
};

void* open_cuda_lib(const std::string& so_name) {
    if (void* h = dlopen(so_name.c_str(), RTLD_LAZY | RTLD_LOCAL)) return h;
    static const char* const kDirs[] = {
        "/usr/local/cuda/lib64/",
        "/usr/local/cuda/targets/x86_64-linux/lib/",
        "/usr/lib/x86_64-linux-gnu/",
    };
    for (const char* d : kDirs) {
        const std::string full = std::string(d) + so_name;
        if (void* h = dlopen(full.c_str(), RTLD_LAZY | RTLD_LOCAL)) return h;
    }
    return nullptr;
}

const CublasTable& cublas_tbl() {
    static const CublasTable t = [] {
        CublasTable s;
        const std::string major = std::to_string(CUBLAS_VER_MAJOR);
        /* Try the compile-time major first, then fall back across ABI-compatible cuBLAS 13/12/unversioned
         * SONAMEs so a single package runs on hosts with CUDA 12.x or 13.x runtime libraries. */
        const std::string candidates[][2] = {
            { "libcublas.so." + major, "libcublasLt.so." + major },
            { "libcublas.so.13",       "libcublasLt.so.13"       },
            { "libcublas.so.12",       "libcublasLt.so.12"       },
            { "libcublas.so",          "libcublasLt.so"          },
        };
        for (const auto& pair : candidates) {
            /* Load cuBLASLt first, then cuBLAS (Basalt's order). */
            void* h_lt = open_cuda_lib(pair[1]);
            if (!h_lt) continue;
            void* h_bl = open_cuda_lib(pair[0]);
            if (!h_bl) {
                dlclose(h_lt);
                continue;
            }
            s.libs[0] = h_bl;
            s.libs[1] = h_lt;
            break;
        }
        if (!s.libs[0] || !s.libs[1]) return s;
#define RESOLVE(lib, name, params)                                                                 \
        s.name = reinterpret_cast<decltype(s.name)>(dlsym(s.libs[lib], #name));                    \
        if (!s.name) return s;
        RAD_CUBLAS_FNS(RESOLVE)
#undef RESOLVE
        s.loaded = true;
        return s;
    }();
    return t;
}

struct DevHandle {
    std::mutex     mu;
    cublasHandle_t h  = nullptr;
    int            cc = 0;  /* major * 10 + minor (e.g. 75 Turing, 80 Ampere, 120 Blackwell) */
};

std::mutex                              g_handles_mu;
std::unordered_map<int, DevHandle*>     g_handles;

DevHandle* get_dev_handle() {
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) {
        (void)cudaGetLastError();
        return nullptr;
    }
    std::lock_guard<std::mutex> lk(g_handles_mu);
    auto it = g_handles.find(dev);
    if (it != g_handles.end()) return it->second;
    const CublasTable& t = cublas_tbl();
    if (!t.loaded) return nullptr;
    cublasHandle_t h = nullptr;
    if (t.cublasCreate_v2(&h) != CUBLAS_STATUS_SUCCESS || !h) return nullptr;
    /* Use CUBLAS_DEFAULT_MATH so cublasGemmEx(CUBLAS_COMPUTE_32F) selects full-speed BF16/FP16
     * Tensor Core kernels on Ampere/Ada/Blackwell while keeping exact FP32 accumulation. */
    (void)t.cublasSetMathMode(h, CUBLAS_DEFAULT_MATH);
    (void)t.cublasSetPointerMode_v2(h, CUBLAS_POINTER_MODE_HOST);
    int maj = 0, min = 0;
    if (cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess ||
        cudaDeviceGetAttribute(&min, cudaDevAttrComputeCapabilityMinor, dev) != cudaSuccess) {
        (void)cudaGetLastError();
    }
    auto* dh = new DevHandle();
    dh->h = h;
    int cc = maj * 10 + min;
    if (const char* env = std::getenv("RAD_CUDA_FORCE_CC")) {
        const int forced = std::atoi(env);
        if (forced > 0 && forced < cc) cc = forced;
    }
    dh->cc = cc;
    g_handles[dev] = dh;
    return dh;
}

int run_gemm_ex(const void* A, cudaDataType a_dt, int lda,
                const void* B, cudaDataType b_dt, int ldb,
                void* Y, cudaDataType y_dt, int ldy,
                int M, int N, int K, float beta, cudaStream_t stream) {
    const CublasTable& t = cublas_tbl();
    if (!t.loaded) return RAD_E_UNSUPPORTED;
    /* cublasCreate_v2 is forbidden during CUDA stream graph capture; decline cleanly so callers
     * fall back to native CUDA-graph-safe kernels if cuBLAS was not yet initialized on this card. */
    cudaStreamCaptureStatus cap_st = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(stream, &cap_st) == cudaSuccess &&
        cap_st != cudaStreamCaptureStatusNone) {
        int dev = 0;
        if (cudaGetDevice(&dev) != cudaSuccess) { (void)cudaGetLastError(); return RAD_E_UNSUPPORTED; }
        std::lock_guard<std::mutex> lk(g_handles_mu);
        if (g_handles.find(dev) == g_handles.end()) return RAD_E_UNSUPPORTED;
    }
    DevHandle* dh = get_dev_handle();
    if (!dh) return RAD_E_DEVICE;

    /* Turing (sm_75) and earlier lack hardware BF16 Tensor Cores; cuBLAS rejects CUDA_R_16BF
     * with CUBLAS_STATUS_ARCH_MISMATCH. Decline cleanly so callers fall back to our CUDA BF16
     * FP32-accumulating tiled/GEMV kernels, while still using FP16 Tensor Cores on sm_75. */
    if ((a_dt == CUDA_R_16BF || b_dt == CUDA_R_16BF || y_dt == CUDA_R_16BF) && dh->cc < 80)
        return RAD_E_UNSUPPORTED;

    std::lock_guard<std::mutex> lk(dh->mu);
    if (t.cublasSetStream_v2(dh->h, stream) != CUBLAS_STATUS_SUCCESS) return RAD_E_DEVICE;

    /* Row-major Y[M, N] = A[M, K] * B[N, K]^T
     * Column-major equivalent: Y^T[N, M] = B^T[K, N]^T * A^T[K, M]
     *   op(B^T) = CUBLAS_OP_T -> [N, K], ldb_cm = ldb (elements)
     *   op(A^T) = CUBLAS_OP_N -> [K, M], lda_cm = lda (elements)
     *   C       = Y^T         -> [N, M], ldc_cm = ldy (elements) */
    const float alpha = 1.0f;
    const cublasStatus_t st = t.cublasGemmEx(
        dh->h, CUBLAS_OP_T, CUBLAS_OP_N,
        N, M, K,
        &alpha,
        B, b_dt, ldb,
        A, a_dt, lda,
        &beta,
        Y, y_dt, ldy,
        CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
    if (st == CUBLAS_STATUS_ARCH_MISMATCH || st == CUBLAS_STATUS_NOT_SUPPORTED)
        return RAD_E_UNSUPPORTED;
    return st == CUBLAS_STATUS_SUCCESS ? RAD_OK : RAD_E_DEVICE;
}

}  // namespace

extern "C" int rad_cu_cublas_available(void) {
    return cublas_tbl().loaded ? 1 : 0;
}

extern "C" void rad_cu_cublas_warm(void) {
    if (!cublas_tbl().loaded) return;
    int dev_count = 0;
    if (cudaGetDeviceCount(&dev_count) != cudaSuccess || dev_count <= 0) {
        (void)cudaGetLastError();
        return;
    }
    int prev = 0;
    const bool got_prev = (cudaGetDevice(&prev) == cudaSuccess);
    if (!got_prev) (void)cudaGetLastError();
    for (int d = 0; d < dev_count; ++d) {
        if (cudaSetDevice(d) == cudaSuccess) (void)get_dev_handle();
        else (void)cudaGetLastError();
    }
    if (got_prev) (void)cudaSetDevice(prev);
}

extern "C" void rad_cu_cublas_shutdown(void) {
    const CublasTable& t = cublas_tbl();
    int prev = 0;
    const bool got_prev = (cudaGetDevice(&prev) == cudaSuccess);
    if (!got_prev) (void)cudaGetLastError();
    std::lock_guard<std::mutex> lk(g_handles_mu);
    for (auto& kv : g_handles) {
        if (kv.second) {
            if (kv.second->h && t.loaded) {
                (void)cudaSetDevice(kv.first);
                (void)t.cublasDestroy_v2(kv.second->h);
            }
            delete kv.second;
        }
    }
    g_handles.clear();
    if (got_prev) (void)cudaSetDevice(prev);
}

extern "C" int rad_cu_cublas_gemm_bf16(const void* A, int lda, const void* B, int ldb, void* Y,
                                       int ldy, int M, int N, int K, cudaStream_t stream) {
    return run_gemm_ex(A, CUDA_R_16BF, lda, B, CUDA_R_16BF, ldb, Y, CUDA_R_16BF, ldy, M, N, K,
                       0.0f, stream);
}

extern "C" int rad_cu_cublas_gemm_bf16_beta(const void* A, int lda, const void* B, int ldb, void* Y,
                                            int ldy, int M, int N, int K, float beta,
                                            cudaStream_t stream) {
    return run_gemm_ex(A, CUDA_R_16BF, lda, B, CUDA_R_16BF, ldb, Y, CUDA_R_16BF, ldy, M, N, K,
                       beta, stream);
}

extern "C" int rad_cu_cublas_gemm_f16(const void* A, int lda, const void* B, int ldb, void* Y,
                                      int ldy, int M, int N, int K, cudaStream_t stream) {
    return run_gemm_ex(A, CUDA_R_16F, lda, B, CUDA_R_16F, ldb, Y, CUDA_R_16F, ldy, M, N, K,
                       0.0f, stream);
}

extern "C" int rad_cu_cublas_gemm_bf16_f32(const void* A, int lda, const void* B, int ldb, float* Y,
                                           int ldy, int M, int N, int K, cudaStream_t stream) {
    return run_gemm_ex(A, CUDA_R_16BF, lda, B, CUDA_R_16BF, ldb, Y, CUDA_R_32F, ldy, M, N, K,
                       0.0f, stream);
}

extern "C" int rad_cu_cublas_gemm_f32(const void* A, int lda, const void* B, int ldb, float* Y,
                                      int ldy, int M, int N, int K, cudaStream_t stream) {
    return run_gemm_ex(A, CUDA_R_32F, lda, B, CUDA_R_32F, ldb, Y, CUDA_R_32F, ldy, M, N, K,
                       0.0f, stream);
}
