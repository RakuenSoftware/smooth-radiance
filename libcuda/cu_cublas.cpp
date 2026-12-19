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
        const std::string files[2] = {
            "libcublas.so." + major,
            "libcublasLt.so." + major,
        };
        /* Load cuBLASLt first, then cuBLAS (Basalt's order). */
        for (int i : { 1, 0 }) {
            s.libs[i] = open_cuda_lib(files[i]);
            if (!s.libs[i]) return s;
        }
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
    cublasHandle_t h = nullptr;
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
    /* Keep exact IEEE FP32 accumulation (no TF32 rounding surprises on F32 inputs). */
    (void)t.cublasSetMathMode(h, CUBLAS_PEDANTIC_MATH);
    (void)t.cublasSetPointerMode_v2(h, CUBLAS_POINTER_MODE_HOST);
    auto* dh = new DevHandle();
    dh->h = h;
    g_handles[dev] = dh;
    return dh;
}

int run_gemm_ex(const void* A, cudaDataType a_dt, int lda,
                const void* B, cudaDataType b_dt, int ldb,
                void* Y, cudaDataType y_dt, int ldy,
                int M, int N, int K, cudaStream_t stream) {
    const CublasTable& t = cublas_tbl();
    if (!t.loaded) return RAD_E_UNSUPPORTED;
    DevHandle* dh = get_dev_handle();
    if (!dh) return RAD_E_DEVICE;

    std::lock_guard<std::mutex> lk(dh->mu);
    if (t.cublasSetStream_v2(dh->h, stream) != CUBLAS_STATUS_SUCCESS) return RAD_E_DEVICE;

    /* Row-major Y[M, N] = A[M, K] * B[N, K]^T
     * Column-major equivalent: Y^T[N, M] = B^T[K, N]^T * A^T[K, M]
     *   op(B^T) = CUBLAS_OP_T -> [N, K], ldb_cm = ldb (elements)
     *   op(A^T) = CUBLAS_OP_N -> [K, M], lda_cm = lda (elements)
     *   C       = Y^T         -> [N, M], ldc_cm = ldy (elements) */
    const float alpha = 1.0f;
    const float beta  = 0.0f;
    const cublasStatus_t st = t.cublasGemmEx(
        dh->h, CUBLAS_OP_T, CUBLAS_OP_N,
        N, M, K,
        &alpha,
        B, b_dt, ldb,
        A, a_dt, lda,
        &beta,
        Y, y_dt, ldy,
        CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
    return st == CUBLAS_STATUS_SUCCESS ? RAD_OK : RAD_E_DEVICE;
}

}  // namespace

extern "C" int rad_cu_cublas_available(void) {
    return cublas_tbl().loaded ? 1 : 0;
}

extern "C" void rad_cu_cublas_shutdown(void) {
    const CublasTable& t = cublas_tbl();
    std::lock_guard<std::mutex> lk(g_handles_mu);
    for (auto& kv : g_handles) {
        if (kv.second) {
            if (kv.second->h && t.loaded) (void)t.cublasDestroy_v2(kv.second->h);
            delete kv.second;
        }
    }
    g_handles.clear();
}

extern "C" int rad_cu_cublas_gemm_bf16(const void* A, int lda, const void* B, int ldb, void* Y,
                                       int ldy, int M, int N, int K, cudaStream_t stream) {
    return run_gemm_ex(A, CUDA_R_16BF, lda, B, CUDA_R_16BF, ldb, Y, CUDA_R_16BF, ldy, M, N, K,
                       stream);
}

extern "C" int rad_cu_cublas_gemm_f16(const void* A, int lda, const void* B, int ldb, void* Y,
                                      int ldy, int M, int N, int K, cudaStream_t stream) {
    return run_gemm_ex(A, CUDA_R_16F, lda, B, CUDA_R_16F, ldb, Y, CUDA_R_16F, ldy, M, N, K,
                       stream);
}

extern "C" int rad_cu_cublas_gemm_bf16_f32(const void* A, int lda, const void* B, int ldb, float* Y,
                                           int ldy, int M, int N, int K, cudaStream_t stream) {
    return run_gemm_ex(A, CUDA_R_16BF, lda, B, CUDA_R_16BF, ldb, Y, CUDA_R_32F, ldy, M, N, K,
                       stream);
}
