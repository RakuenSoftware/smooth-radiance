/* rad_short_conv_attn_res.h -- Fused 4-tap causal short-conv + Block-AttnRes mixing +
 * speculative state snapshot (ported from Neroued/ninfer src/ops/short_conv/fused_attn_res.cu,
 * Apache-2.0).
 *
 * Eliminates up to 96 separate global memory round-trips + kernel launches per Inkling-2-Mini
 * decode step by keeping the convolved partial sum in registers directly into Block-AttnRes mix.
 */
#pragma once

#include <cmath>
#include <cstdint>

#if defined(__HIPCC__) || defined(__CUDACC__)
#  define RAD_SC_HD __host__ __device__ __forceinline__
#else
#  define RAD_SC_HD static inline
#endif

namespace rad::short_conv_res {

static constexpr int kTap = 4;

/* Single-channel fused 4-tap causal short-conv + optional Block-AttnRes weighted residual mix +
 * state ring shift & optional speculative snapshot:
 *   state_in[0..2] holds the previous 3 taps; x_cur is tap 3.
 *   conv_out = w[0]*s0 + w[1]*s1 + w[2]*s2 + w[3]*x_cur + bias
 *   state_out = [s1, s2, x_cur]
 *   y_mixed  = alpha_partial * (partial + conv_out) + sum_b alpha_blk[b] * blk_hist[b] */
RAD_SC_HD void fused_short_conv_attn_res_elem(
    float x_cur,
    const float state_in[3],
    const float w[4],
    float bias,
    float partial_in,
    const float* blk_hist,   /* [n_blocks] strided or packed per channel */
    const float* attn_w,     /* [n_blocks + 1]: [0..n_blocks-1] blocks, [n_blocks] partial */
    int n_blocks,
    float* state_out,        /* [3] updated conv state */
    float* partial_out,      /* updated partial = partial_in + conv_out */
    float* y_out) {
    const float conv = w[0] * state_in[0] + w[1] * state_in[1] +
                       w[2] * state_in[2] + w[3] * x_cur + bias;
    state_out[0] = state_in[1];
    state_out[1] = state_in[2];
    state_out[2] = x_cur;

    const float p_new = partial_in + conv;
    *partial_out = p_new;

    float mix = attn_w[n_blocks] * p_new;
    for (int b = 0; b < n_blocks; ++b) mix += attn_w[b] * blk_hist[b];
    *y_out = mix;
}

}  // namespace rad::short_conv_res
