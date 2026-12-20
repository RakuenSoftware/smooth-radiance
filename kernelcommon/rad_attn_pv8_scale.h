/* rad_attn_pv8_scale.h -- Prompt P*V int8 tensor-core attention quantization (`prompt-pv8`)
 * and Decode 2^15 softmax probability scaling trick preventing FP16 MMA underflow on >32K-key
 * attention tails
 * (ported from Basalt docs/precision/{qwen38-27b,inkling2}.md).
 *
 * Host + HIP/CUDA device compatible header for libr3d/libr4d WMMA attention kernels & tests.
 */
#pragma once

#include <cmath>
#include <cstdint>

#if defined(__HIPCC__) || defined(__CUDACC__)
#define RAD_PV8_HD __host__ __device__ __forceinline__
#else
#define RAD_PV8_HD inline
#endif

namespace rad::attn {

/* ================================================================== 1. Decode 2^15 Softmax Scaling */
/* At >32K keys, individual FP32 softmax probabilities frequently fall below FP16 normal minimum
 * (2^-14 = 6.1e-5) and flush to zero when cast to FP16 for tensor-core P*V MMA!
 * Multiplying probabilities by 2^15 (= 32768.0f) before FP16 rounding shifts [2^-29, 2^-14]
 * cleanly into FP16 normal range [2^-14, 2^1], then dividing the FP32 numerator by 2^15 before
 * split-KV merge restores exact values (paired dNLL +0.0024 +- 0.025 at 131K keys!). */
static constexpr float kDecodeProbScale    = 32768.0f;         /* 2^15 */
static constexpr float kDecodeProbInvScale = 1.0f / 32768.0f;  /* 2^-15 */

RAD_PV8_HD float scale_prob_for_fp16_mma(float p_f32) {
    const float s = p_f32 * kDecodeProbScale;
    /* Clamp to FP16 finite max (65504.0f) in case p_f32 == 1.0 (single dominant sink token). */
    return s > 65504.0f ? 65504.0f : s;
}

RAD_PV8_HD float unscale_num_after_fp16_mma(float acc_f32) {
    return acc_f32 * kDecodeProbInvScale;
}

/* ================================================================== 2. Prompt P*V Int8 Tile Quant */
/* Per 64-key V tile: absorbs each key's V-scale `v_scale[k]` into its softmax weight
 * `w[k] = prob[k] * v_scale[k]`, quantizes `w[0..63]` to unsigned 8-bit `u8` against the tile
 * max (`255 = max(w)`), allowing exact int8xint8->int32 tensor-core `P*V` accumulation before
 * multiplying the final FP32 accumulator by `tile_max / 255.0f`. */
struct Pv8TileQuant {
    uint8_t q[64]{};
    float   dequant_scale = 0.0f;
};

RAD_PV8_HD Pv8TileQuant quantize_pv8_tile64(const float prob[64], const float v_scale[64]) {
    Pv8TileQuant out{};
    float wmax = 0.0f;
    float w[64];
    for (int i = 0; i < 64; ++i) {
        const float wi = prob[i] * v_scale[i];
        w[i] = wi > 0.0f ? wi : 0.0f;
        if (w[i] > wmax) wmax = w[i];
    }
    if (wmax <= 0.0f) {
        out.dequant_scale = 0.0f;
        return out;
    }
    const float inv = 255.0f / wmax;
    out.dequant_scale = wmax * (1.0f / 255.0f);
    for (int i = 0; i < 64; ++i) {
        int qi = (int)(w[i] * inv + 0.5f);
        if (qi < 0) qi = 0;
        if (qi > 255) qi = 255;
        out.q[i] = (uint8_t)qi;
    }
    return out;
}

/* Exact int32 accumulation of u8 probabilities against int8 quantized V column `v_i8[64]`. */
RAD_PV8_HD float dot_pv8_tile64(const Pv8TileQuant& pq, const int8_t v_i8[64]) {
    int32_t acc = 0;
    for (int i = 0; i < 64; ++i) acc += (int32_t)pq.q[i] * (int32_t)v_i8[i];
    return (float)acc * pq.dequant_scale;
}

}  // namespace rad::attn

#undef RAD_PV8_HD
