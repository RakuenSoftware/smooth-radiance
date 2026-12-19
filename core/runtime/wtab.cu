/* wtab.cu -- CUDA launcher for in-stream weight-table patching (see wtab.h). */
#include <cuda_runtime.h>

#include "wtab.h"

namespace {

__global__ __launch_bounds__(64) void rad_cuda_wtab_patch(rad::WtabPatch p) {
    const uint32_t i = threadIdx.x;
    if (i < p.n) *p.dst[i] = p.val[i];
}

}  // namespace

extern "C" int rad_wtab_patch_launch(const rad::WtabPatch* p, void* stream) {
    if (!p || p->n == 0) return 0;
    rad_cuda_wtab_patch<<<dim3(1), dim3(64), 0, reinterpret_cast<cudaStream_t>(stream)>>>(*p);
    return cudaGetLastError() == cudaSuccess ? 0 : -1;
}
