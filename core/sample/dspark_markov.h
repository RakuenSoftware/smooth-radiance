/* dspark_markov.h -- Inkling-2-Mini native DSpark (rnn_hidden Markov head):
 *   1. Offline FP64 pre-folding of W_fold = W_unembed @ W_hidden_out [V, 256] and
 *      b_fold = W_unembed @ b_hidden_out [V] (9x smaller sequential Markov LM-head read)
 *   2. Rank-256 GRU-style Markov RNN state transition (dspark_f_rnn)
 *   3. Zero-materialization fused (W_fold @ z + b_fold) + base_logits -> softcap +
 *      online per-64-row-tile (max_logit, argmax_id, exp_mass) reduction emitting
 *      (draft_id, p_top1 = 1/mass) without materializing [B, V] logits to HBM
 * (ported from Neroued/ninfer tools/convert/inkling2.py & src/ops/sampling/markov_head/, Apache-2.0).
 */
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <vector>

namespace rad::dspark {

static constexpr int kRank = 256;
static constexpr int kTileRows = 64;

inline uint16_t f32_to_bf16_rn(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return (uint16_t)((u >> 16) | 0x0040u);
    u += 0x7FFFu + ((u >> 16) & 1u);
    return (uint16_t)(u >> 16);
}

inline float bf16_to_f32(uint16_t b) {
    uint32_t u = (uint32_t)b << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

/* Packed 32-bit per-tile summary: upper 16 bits = BF16 tile max, lower 16 bits = argmax offset. */
struct LogitTileResult {
    uint32_t packed_max_idx = 0;
    float    exp_mass       = 0.0f;

    static inline uint32_t pack(float max_v, uint16_t local_idx) {
        return ((uint32_t)f32_to_bf16_rn(max_v) << 16) | (uint32_t)local_idx;
    }
    float    tile_max() const { return bf16_to_f32((uint16_t)(packed_max_idx >> 16)); }
    uint16_t local_argmax() const { return (uint16_t)(packed_max_idx & 0xFFFFu); }
};

struct DSparkPick {
    int32_t token_id = 0;
    float   max_logit = -std::numeric_limits<float>::infinity();
    float   p_top1 = 0.0f;   /* exact 1 / sum_v exp(logit_v - max_logit) for adaptive drafting */
};

/* 1. Offline FP64 pre-fold: W_fold[V, R] = W_unembed[V, D] @ W_hidden_out[D, R],
 *    b_fold[V] = W_unembed[V, D] @ b_hidden_out[D]. Stored in BF16 (W_fold) and F32 (b_fold). */
inline void fold_unembed_hidden_f64(const float* W_unembed, const float* W_hidden_out,
                                    const float* b_hidden_out, int V, int D, int R,
                                    std::vector<uint16_t>& W_fold_bf16,
                                    std::vector<float>& b_fold_f32) {
    W_fold_bf16.assign((size_t)V * (size_t)R, 0);
    b_fold_f32.assign((size_t)V, 0.0f);
    for (int v = 0; v < V; ++v) {
        const float* wu = W_unembed + (size_t)v * (size_t)D;
        for (int r = 0; r < R; ++r) {
            double acc = 0.0;
            for (int d = 0; d < D; ++d)
                acc += (double)wu[d] * (double)W_hidden_out[(size_t)d * (size_t)R + (size_t)r];
            W_fold_bf16[(size_t)v * (size_t)R + (size_t)r] = f32_to_bf16_rn((float)acc);
        }
        if (b_hidden_out) {
            double bacc = 0.0;
            for (int d = 0; d < D; ++d) bacc += (double)wu[d] * (double)b_hidden_out[d];
            b_fold_f32[(size_t)v] = (float)bacc;
        }
    }
}

/* 2. Rank-R GRU-style Markov RNN state transition (NInfer markov_head/step.cu):
 *    gate = sigmoid(W_g * x_tok + U_g * h_prev + b_g)
 *    cand = tanh(W_c * x_tok + U_c * (gate * h_prev) + b_c)
 *    h_new = (1 - gate) * h_prev + gate * cand
 *    z_out = h_new * readout_scale (elementwise readout weights) */
inline void rnn_step_256(const float* x_tok, const float* h_prev,
                         const float* w_gate, const float* u_gate, const float* b_gate,
                         const float* w_cand, const float* u_cand, const float* b_cand,
                         const float* readout, int R,
                         float* h_new, float* z_out) {
    auto sigmoid = [](float v) { return 1.0f / (1.0f + std::exp(-v)); };
    for (int r = 0; r < R; ++r) {
        const float g = sigmoid(w_gate[r] * x_tok[r] + u_gate[r] * h_prev[r] + b_gate[r]);
        const float c = std::tanh(w_cand[r] * x_tok[r] + u_cand[r] * (g * h_prev[r]) + b_cand[r]);
        const float hn = (1.0f - g) * h_prev[r] + g * c;
        h_new[r] = hn;
        z_out[r] = readout ? (hn * readout[r]) : hn;
    }
}

/* 3. Zero-materialization fused (W_fold @ z + b_fold) + base_logits -> softcap +
 *    online per-64-row-tile (max_logit, argmax_id, exp_mass) reduction -> final (token_id, p_top1). */
inline DSparkPick fused_logits_softcap_argmax(const uint16_t* W_fold_bf16,
                                              const float* b_fold_f32,
                                              const float* base_logits,
                                              const float* z, int V, int R,
                                              float softcap = 0.0f) {
    DSparkPick out{};
    if (!W_fold_bf16 || !z || V <= 0 || R <= 0) return out;

    const int n_tiles = (V + kTileRows - 1) / kTileRows;
    std::vector<LogitTileResult> tiles((size_t)n_tiles);
    std::vector<float> tile_exact_max((size_t)n_tiles, -std::numeric_limits<float>::infinity());

    /* Pass 1 (per-tile): compute 64 logits in registers, never writing [V] to HBM. */
    for (int t = 0; t < n_tiles; ++t) {
        const int v0 = t * kTileRows;
        const int v1 = std::min(V, v0 + kTileRows);
        float vals[kTileRows];
        float tmax = -std::numeric_limits<float>::infinity();
        int argm = 0;
        for (int v = v0; v < v1; ++v) {
            const uint16_t* wr = W_fold_bf16 + (size_t)v * (size_t)R;
            float acc = b_fold_f32 ? b_fold_f32[v] : 0.0f;
            for (int r = 0; r < R; ++r) acc += bf16_to_f32(wr[r]) * z[r];
            if (base_logits) acc += base_logits[v];
            if (softcap > 0.0f) acc = softcap * std::tanh(acc / softcap);
            vals[v - v0] = acc;
            if (acc > tmax) { tmax = acc; argm = v - v0; }
        }
        float mass = 0.0f;
        for (int i = 0; i < v1 - v0; ++i) mass += std::exp(vals[i] - tmax);
        tiles[(size_t)t].packed_max_idx = LogitTileResult::pack(tmax, (uint16_t)argm);
        tiles[(size_t)t].exp_mass = mass;
        tile_exact_max[(size_t)t] = tmax;
    }

    /* Pass 2 (finish): reduce n_tiles summaries into exact global (argmax, p_top1 = 1/Z). */
    float gmax = -std::numeric_limits<float>::infinity();
    int32_t gargmax = 0;
    for (int t = 0; t < n_tiles; ++t) {
        const float tm = tile_exact_max[(size_t)t];
        const int32_t id = t * kTileRows + (int32_t)tiles[(size_t)t].local_argmax();
        if (tm > gmax || (tm == gmax && id < gargmax)) {
            gmax = tm;
            gargmax = id;
        }
    }
    double total_mass = 0.0;
    for (int t = 0; t < n_tiles; ++t) {
        total_mass += (double)tiles[(size_t)t].exp_mass *
                      std::exp((double)tile_exact_max[(size_t)t] - (double)gmax);
    }
    out.token_id = gargmax;
    out.max_logit = gmax;
    out.p_top1 = (total_mass > 0.0) ? (float)(1.0 / total_mass) : 0.0f;
    return out;
}

}  // namespace rad::dspark
