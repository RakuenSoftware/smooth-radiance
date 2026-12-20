/* rad_mhc_fused.h -- Fused 4-stream Manifold Hyper-Connection (mHC) operators:
 *   1. `mhc_post_pre_fused`: fuses consecutive mHC post-update + next-layer mHC pre-mix while
 *      strictly preserving the observable BF16 residual rounding boundary AND emitting optional
 *      inline `mean_tap` (for DFlash2 conditioning capture) in one HBM pass.
 *   2. `mhc_post_mean_norm_fused`: fuses final mHC post-update + 4-stream mean + final RMSNorm.
 * (ported from Neroued/ninfer include/ninfer/ops/mhc.h:104-135, Apache-2.0).
 */
#pragma once

#include <cmath>
#include <cstdint>
#include <cstring>

namespace rad::mhc_fused {

static constexpr int kStreams = 4;

inline float round_bf16(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return f;
    u += 0x7FFFu + ((u >> 16) & 1u);
    u &= 0xFFFF0000u;
    std::memcpy(&f, &u, 4);
    return f;
}

/* Fused mHC post (layer L) + mHC pre (layer L+1) + optional inline DFlash2 mean_tap:
 *   resid_out[s][d] = bf16( sum_{j=0..3} H_res[s][j] * resid_in[j][d] + H_post[s] * branch_out[d] )
 *   pre_out[d]      = sum_{s=0..3} H_pre_next[s] * resid_out[s][d]
 *   mean_tap[d]     = 0.25 * sum_{s=0..3} resid_out[s][d]   (when mean_tap != nullptr)
 * Avoids re-reading the 4-stream residual from HBM between layers while staying bit-identical
 * to unfused BF16 residual writes. */
inline void mhc_post_pre_fused(const float* resid_in[kStreams],
                               const float* branch_out,
                               const float H_res[kStreams][kStreams],
                               const float H_post[kStreams],
                               const float H_pre_next[kStreams],
                               int dim,
                               float* resid_out[kStreams],
                               float* pre_out,
                               float* mean_tap = nullptr) {
    for (int d = 0; d < dim; ++d) {
        const float r0 = resid_in[0][d], r1 = resid_in[1][d],
                    r2 = resid_in[2][d], r3 = resid_in[3][d];
        const float b = branch_out[d];
        float pre_acc = 0.0f;
        float mean_acc = 0.0f;
        for (int s = 0; s < kStreams; ++s) {
            const float v = round_bf16(H_res[s][0] * r0 + H_res[s][1] * r1 +
                                       H_res[s][2] * r2 + H_res[s][3] * r3 +
                                       H_post[s] * b);
            resid_out[s][d] = v;
            pre_acc += H_pre_next[s] * v;
            mean_acc += v;
        }
        pre_out[d] = pre_acc;
        if (mean_tap) mean_tap[d] = 0.25f * mean_acc;
    }
}

/* Fused final mHC post + 4-stream mean + final RMSNorm in one pass over `dim`. */
inline void mhc_post_mean_norm_fused(const float* resid_in[kStreams],
                                     const float* branch_out,
                                     const float H_res[kStreams][kStreams],
                                     const float H_post[kStreams],
                                     const float* norm_weight,
                                     int dim, float eps,
                                     float* out_normed) {
    double ss = 0.0;
    for (int d = 0; d < dim; ++d) {
        const float r0 = resid_in[0][d], r1 = resid_in[1][d],
                    r2 = resid_in[2][d], r3 = resid_in[3][d];
        const float b = branch_out[d];
        float mean_acc = 0.0f;
        for (int s = 0; s < kStreams; ++s) {
            mean_acc += round_bf16(H_res[s][0] * r0 + H_res[s][1] * r1 +
                                   H_res[s][2] * r2 + H_res[s][3] * r3 +
                                   H_post[s] * b);
        }
        const float m = 0.25f * mean_acc;
        out_normed[d] = m;
        ss += (double)m * (double)m;
    }
    const float inv_rms = (float)(1.0 / std::sqrt(ss / (double)dim + (double)eps));
    for (int d = 0; d < dim; ++d) {
        out_normed[d] = out_normed[d] * inv_rms * (norm_weight ? norm_weight[d] : 1.0f);
    }
}

}  // namespace rad::mhc_fused
