/* The two-class F32 softmax used by retrieval heads on RDNA2 (derived from fe12b49a:libr4d/r4d_softmax2.h). */
#pragma once

#include "rad_plugin.h"
#include <hip/hip_runtime.h>
#include <cmath>

namespace {
constexpr int softmax2_threads = 64;

__global__ void softmax2_f32(const float* x, float* y, int64_t rows,
                             int64_t x_pitch, int64_t y_pitch) {
    const int64_t r = (int64_t)blockIdx.x * softmax2_threads + threadIdx.x;
    if (r >= rows) return;
    const float a = x[r * x_pitch], b = x[r * x_pitch + 1];
    const float maximum = fmaxf(a, b);
    const float ea = expf(a - maximum), eb = expf(b - maximum);
    const float inv = 1.0f / (ea + eb);
    y[r * y_pitch] = ea * inv;
    y[r * y_pitch + 1] = eb * inv;
}

int launch_softmax2_f32(const RadArgs* a, RadStream stream) {
    if (!rad_args_have(a, 2)) return RAD_E_INVAL;
    const auto& x = a->t[0];
    const auto& y = a->t[1];
    if (x.dtype != RAD_F32 || y.dtype != RAD_F32) return RAD_E_DTYPE;
    const int64_t rows = y.shape[0];
    if (rad_args_geti_or(a, "n", 0) != 2 || x.rank != 2 || y.rank != 2 ||
        x.shape[1] != 2 || y.shape[1] != 2 || x.shape[0] != rows ||
        rows <= 0 || rows > INT32_MAX) return RAD_E_SHAPE;
    if (x.stride[1] != 1 || y.stride[1] != 1 || x.stride[0] < 2 || y.stride[0] < 2 ||
        x.stride[0] > INT64_MAX / rows || y.stride[0] > INT64_MAX / rows) return RAD_E_STRIDE;
    hipLaunchKernelGGL(softmax2_f32, dim3((rows + softmax2_threads - 1) / softmax2_threads),
                       dim3(softmax2_threads), 0, (hipStream_t)stream, (const float*)x.data,
                       (float*)y.data, rows, x.stride[0], y.stride[0]);
    return hipGetLastError() == hipSuccess ? RAD_OK : RAD_E_DEVICE;
}
} // namespace
