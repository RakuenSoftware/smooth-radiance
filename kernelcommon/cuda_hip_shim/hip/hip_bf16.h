/* kernelcommon/cuda_hip_shim/hip/hip_bf16.h -- CUDA shim for <hip/hip_bf16.h>. */
#ifndef RAD_CUDA_HIP_SHIM_BF16_H
#define RAD_CUDA_HIP_SHIM_BF16_H

#include <cuda_bf16.h>
using __hip_bfloat16  = __nv_bfloat16;
using __hip_bfloat162 = __nv_bfloat162;

#endif /* RAD_CUDA_HIP_SHIM_BF16_H */
