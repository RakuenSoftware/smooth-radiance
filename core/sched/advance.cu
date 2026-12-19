/* advance.cu -- CUDA launchers for step_advance and step_compact (shared body in advance_impl.h). */
#include <cuda_runtime.h>

#include "advance_impl.h"

namespace {

constexpr int kThreads = 64;
constexpr int kCompactThreads = 64;

__global__ __launch_bounds__(kThreads) void rad_cuda_step_advance(rad::AdvanceArgs a) {
    const int i = (int)(blockIdx.x * kThreads + threadIdx.x);
    if (i < a.n_seq) rad::adv_row(a, i);
}

__global__ __launch_bounds__(kCompactThreads) void rad_cuda_step_compact(rad::AdvanceArgs a) {
    int p = 0, l = 0, h = 0;
    if (!rad::adv_compact_item(a, (int)blockIdx.x, &p, &l, &h)) return;
    rad::adv_compact(a, (int)blockIdx.y, p, l, h, (int)threadIdx.x, kCompactThreads);
}

}  // namespace

extern "C" int rad_step_compact_launch(const rad::AdvanceArgs* args, void* stream) {
    if (!args || args->n_seq <= 0) return 0;
    const int items = rad::adv_compact_items(*args);
    if (items <= 0) return 0;
    rad_cuda_step_compact<<<dim3((unsigned)items, (unsigned)args->n_seq), dim3(kCompactThreads), 0,
                            reinterpret_cast<cudaStream_t>(stream)>>>(*args);
    return cudaGetLastError() == cudaSuccess ? 0 : -1;
}

extern "C" int rad_step_advance_launch(const rad::AdvanceArgs* args, void* stream) {
    if (!args || args->n_seq <= 0) return 0;
    const unsigned blocks = (unsigned)((args->n_seq + kThreads - 1) / kThreads);
    rad_cuda_step_advance<<<dim3(blocks), dim3(kThreads), 0,
                            reinterpret_cast<cudaStream_t>(stream)>>>(*args);
    return cudaGetLastError() == cudaSuccess ? 0 : -1;
}
