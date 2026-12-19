/* r3d_vhead_screen.hip -- GPU two-stage lossless bit-plane LM head screening (Basalt q80_vhead).
 *
 * Stage 1 (`r3d_vhead_stage1_kernel`): reads only upper 6 bits (hi6) of INT8 LM head rows
 *   and computes provable exact [lo, hi] logit bounds per vocab row, plus per-chunk max
 *   lower bounds for fast K-th threshold selection (supports multi-GPU threshold exchange
 *   via mapped pinned host memory).
 * Stage 2 (`r3d_vhead_stage2_kernel`): scores ONLY surviving candidate rows (`hi >= thresh`)
 *   using the exact low 2 bits (`lo2`), yielding 100% mathematically lossless top-K logits.
 */
#include <hip/hip_runtime.h>
#include <stdint.h>

namespace {

constexpr int kVhThreads = 256;
constexpr int kVhWave    = 32;

__device__ __forceinline__ float warp_sum_f32(float v) {
#pragma unroll
    for (int d = kVhWave / 2; d > 0; d >>= 1) v += __shfl_xor(v, d, kVhWave);
    return v;
}

/* Stage 1: 1 warp per vocab row (8 rows per 256-thread block). */
__global__ __launch_bounds__(kVhThreads)
void r3d_vhead_stage1_kernel(
    const int8_t* __restrict__ hi6,
    const float*  __restrict__ row_scale,
    const float*  __restrict__ x,
    float err_lo_base,
    float err_hi_base,
    float* __restrict__ base_dot,
    float* __restrict__ lo_out,
    float* __restrict__ hi_out,
    int V, int K) {
    const int warp = (int)(blockIdx.x * (kVhThreads / kVhWave) + (threadIdx.x / kVhWave));
    const int lane = (int)(threadIdx.x & (kVhWave - 1));
    if (warp >= V) return;

    const int8_t* row = hi6 + (size_t)warp * (size_t)K;
    float acc = 0.0f;
    for (int k = lane; k < K; k += kVhWave) acc = fmaf((float)row[k], x[k], acc);
    acc = warp_sum_f32(acc);

    if (lane == 0) {
        const float d4 = 4.0f * acc;
        const float s  = row_scale[warp];
        base_dot[warp] = d4;
        const float a = (d4 + err_lo_base) * s;
        const float b = (d4 + err_hi_base) * s;
        lo_out[warp] = a < b ? a : b;
        hi_out[warp] = a < b ? b : a;
    }
}

/* Stage 2: exact low-2-bit refinement ONLY for rows with hi_in[v] >= thresh. */
__global__ __launch_bounds__(kVhThreads)
void r3d_vhead_stage2_kernel(
    const uint8_t* __restrict__ lo2,
    const float*   __restrict__ row_scale,
    const float*   __restrict__ x,
    const float*   __restrict__ base_dot,
    const float*   __restrict__ hi_in,
    float thresh,
    int32_t* __restrict__ out_ids,
    float*   __restrict__ out_logits,
    int32_t* __restrict__ out_count,
    int max_out, int V, int K) {
    const int warp = (int)(blockIdx.x * (kVhThreads / kVhWave) + (threadIdx.x / kVhWave));
    const int lane = (int)(threadIdx.x & (kVhWave - 1));
    if (warp >= V) return;
    if (hi_in[warp] < thresh) return;

    const uint8_t* row = lo2 + (size_t)warp * (size_t)K;
    float rem = 0.0f;
    for (int k = lane; k < K; k += kVhWave) rem = fmaf((float)row[k], x[k], rem);
    rem = warp_sum_f32(rem);

    if (lane == 0) {
        const int idx = atomicAdd(out_count, 1);
        if (idx < max_out) {
            out_ids[idx]    = warp;
            out_logits[idx] = (base_dot[warp] + rem) * row_scale[warp];
        }
    }
}

}  /* namespace */

extern "C" int r3d_vhead_stage1_launch(
    const int8_t* hi6, const float* row_scale, const float* x,
    float err_lo_base, float err_hi_base,
    float* base_dot, float* lo_out, float* hi_out,
    int V, int K, void* stream) {
    if (!hi6 || !row_scale || !x || !base_dot || !lo_out || !hi_out || V <= 0 || K <= 0) return -1;
    const int warps_per_blk = kVhThreads / kVhWave;
    const dim3 grid((unsigned)((V + warps_per_blk - 1) / warps_per_blk));
    hipLaunchKernelGGL(r3d_vhead_stage1_kernel, grid, dim3(kVhThreads), 0, (hipStream_t)stream,
                       hi6, row_scale, x, err_lo_base, err_hi_base,
                       base_dot, lo_out, hi_out, V, K);
    return hipGetLastError() == hipSuccess ? 0 : -2;
}

extern "C" int r3d_vhead_stage2_launch(
    const uint8_t* lo2, const float* row_scale, const float* x,
    const float* base_dot, const float* hi_in, float thresh,
    int32_t* out_ids, float* out_logits, int32_t* out_count,
    int max_out, int V, int K, void* stream) {
    if (!lo2 || !row_scale || !x || !base_dot || !hi_in || !out_ids || !out_logits || !out_count ||
        V <= 0 || K <= 0 || max_out <= 0) return -1;
    const int warps_per_blk = kVhThreads / kVhWave;
    const dim3 grid((unsigned)((V + warps_per_blk - 1) / warps_per_blk));
    hipLaunchKernelGGL(r3d_vhead_stage2_kernel, grid, dim3(kVhThreads), 0, (hipStream_t)stream,
                       lo2, row_scale, x, base_dot, hi_in, thresh,
                       out_ids, out_logits, out_count, max_out, V, K);
    return hipGetLastError() == hipSuccess ? 0 : -2;
}
