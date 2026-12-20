/* rad_replay_ssm_fold.h -- Closed-form analytical ReplaySSM fold:
 *   S_m = S_0 * diag(D_{0:m-1}) + sum_{t=0}^{m-1} delta_t * (k_t * D_{t+1:m-1})^T
 * in one streaming pass (single rescale of S_0 + m pure FMA outer products), with automatic
 * sequential fallback when cumulative suffix decay underflows below `kUnderflowFloor`, and
 * single-launch cross-layer grid descriptor (grid(H, L, B))
 * (ported from Neroued/ninfer src/ops/linear_attention/gated_delta_net/replay/rtx5090/fold.cu,
 *  Apache-2.0).
 */
#pragma once

#include <cmath>
#include <cstdint>
#include <vector>

namespace rad::replay_ssm {

static constexpr float kUnderflowFloor = 1e-18f;

/* Closed-form fold of `m` accepted GDN/KDA transitions onto state matrix S[V, K]:
 *   decay[t * K + k]   = per-step scalar/channel decay g_t[k] in (0, 1]
 *   k_hat[t * K + k]   = normalized key vector at accepted step t
 *   delta[t * V + v]   = residual update vector beta_t * (v_t - S_{t-1} k_t) at accepted step t
 * Returns true if the fast closed-form single-rescale FMA path ran; false if suffix decay
 * underflowed and the exact sequential fallback ran instead. */
inline bool fold_ssm_transitions(float* S, int V, int K, int m,
                                 const float* decay, const float* k_hat, const float* delta) {
    if (!S || V <= 0 || K <= 0 || m <= 0) return true;

    /* Compute suffix products suf[t][k] = prod_{j=t+1}^{m-1} decay[j][k], and total[k] = prod_{0}^{m-1}. */
    std::vector<float> total((size_t)K, 1.0f);
    std::vector<float> suf((size_t)m * (size_t)K, 1.0f);
    bool underflow = false;
    for (int k = 0; k < K; ++k) {
        float acc = 1.0f;
        for (int t = m - 1; t >= 0; --t) {
            suf[(size_t)t * (size_t)K + (size_t)k] = acc;
            acc *= decay[(size_t)t * (size_t)K + (size_t)k];
            if (!(acc > kUnderflowFloor) && decay[(size_t)t * (size_t)K + (size_t)k] > 0.0f) {
                underflow = true;
            }
        }
        total[(size_t)k] = acc;
    }

    if (underflow) {
        /* Exact sequential fallback: preserves precision when cumulative decay approaches subnormal. */
        for (int t = 0; t < m; ++t) {
            const float* g = decay + (size_t)t * (size_t)K;
            const float* kh = k_hat + (size_t)t * (size_t)K;
            const float* dl = delta + (size_t)t * (size_t)V;
            for (int v = 0; v < V; ++v) {
                float* srow = S + (size_t)v * (size_t)K;
                const float dv = dl[v];
                for (int k = 0; k < K; ++k) srow[k] = srow[k] * g[k] + dv * kh[k];
            }
        }
        return false;
    }

    /* Pre-weight k_scaled[t][k] = k_hat[t][k] * suf[t][k] once, then stream S[V, K] ONCE:
     * single scale by total[k] + m pure FMAs per state element! */
    std::vector<float> k_scaled((size_t)m * (size_t)K);
    for (int t = 0; t < m; ++t) {
        for (int k = 0; k < K; ++k) {
            const size_t idx = (size_t)t * (size_t)K + (size_t)k;
            k_scaled[idx] = k_hat[idx] * suf[idx];
        }
    }
    for (int v = 0; v < V; ++v) {
        float* srow = S + (size_t)v * (size_t)K;
        for (int k = 0; k < K; ++k) {
            float acc = srow[k] * total[(size_t)k];
            for (int t = 0; t < m; ++t) {
                acc = std::fma(delta[(size_t)t * (size_t)V + (size_t)v],
                               k_scaled[(size_t)t * (size_t)K + (size_t)k], acc);
            }
            srow[k] = acc;
        }
    }
    return true;
}

/* Cross-layer commit launch geometry: grid(n_heads, n_layers, batch_size) commits all GDN/KDA
 * layers in a single GPU launch instead of L separate per-layer commit kernels. */
struct CrossLayerGrid {
    uint32_t x_heads  = 1;
    uint32_t y_layers = 1;
    uint32_t z_batch  = 1;
};

inline CrossLayerGrid plan_cross_layer_fold_grid(int n_heads, int n_layers, int batch_size) {
    return { (uint32_t)(n_heads > 0 ? n_heads : 1),
             (uint32_t)(n_layers > 0 ? n_layers : 1),
             (uint32_t)(batch_size > 0 ? batch_size : 1) };
}

}  // namespace rad::replay_ssm
