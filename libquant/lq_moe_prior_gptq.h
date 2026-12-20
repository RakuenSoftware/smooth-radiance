/* lq_moe_prior_gptq.h -- Activation-weighted NVFP4 UE4M3 scale search, MoE per-expert
 * 16-token layer-prior Hessian blending, NVFP4 FP16-subnormal global-scale folding guard,
 * two-term FP4 activation quantization, and STQ-Trellis PAIR1 codeword decoder
 * (ported from Basalt docs/precision/{calibrated-nvfp4,exl3,inkling2}.md, tools/convert/stq.py,
 *  and Strata docs/NVFP4.md:72-120).
 */
#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <vector>

namespace lq {

/* Standard NVFP4 E2M1 magnitude table (8 non-negative levels: 0..6). */
inline constexpr float kFp4E2M1Levels[8] = {
    0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f
};

inline float quantize_fp4_e2m1_scalar(float x) {
    const float s = x < 0.0f ? -1.0f : 1.0f;
    const float a = std::fabs(x);
    float best = 0.0f;
    float best_err = a;
    for (int i = 1; i < 8; ++i) {
        const float err = std::fabs(a - kFp4E2M1Levels[i]);
        if (err < best_err) {
            best_err = err;
            best = kFp4E2M1Levels[i];
        }
    }
    return s * best;
}

/* Quantize positive scale to unsigned FP8 E4M3 (UE4M3: exp bias 7, 3 mantissa bits, range [0, 448]). */
inline float round_ue4m3(float s) {
    if (!(s > 0.0f) || !std::isfinite(s)) return 0.0f;
    s = std::min(s, 448.0f);
    int exp = 0;
    const float m = std::frexp(s, &exp);  /* s = m * 2^exp, m in [0.5, 1) */
    const int e_real = exp - 1;
    if (e_real < -6) {
        /* Subnormal UE4M3 step = 2^-9 */
        const float step = 1.0f / 512.0f;
        return std::round(s / step) * step;
    }
    /* Normal: 3 mantissa bits -> 8 steps in [1, 2) -> quantize 2*m in [1, 2) to 1/8 grid */
    const float q = std::round((m * 2.0f - 1.0f) * 8.0f) / 8.0f;
    return std::ldexp(1.0f + q, e_real);
}

/* ================================================================== 1. Activation-Weighted NVFP4 Scale Search */
/* Searches UE4M3 scales around `amax / 6` minimizing weighted squared error
 * sum_i diag_h[i] * (w[i] - s * q_fp4(w[i] / s))^2 (Basalt calibrated-nvfp4.md:
 * data-free drops Qwen4-35B-A3B KLD 0.1191 -> 0.1037; activation-weighted -> 0.0966!). */
inline float search_nvfp4_ue4m3_scale(const float w[16], const float* diag_h = nullptr) {
    float amax = 0.0f;
    for (int i = 0; i < 16; ++i) amax = std::max(amax, std::fabs(w[i]));
    if (amax <= 0.0f) return 0.0f;

    const float base = amax / 6.0f;
    float best_s = round_ue4m3(base);
    double best_err = 1e300;
    /* Search 15 multipliers in [0.70, 1.12] around amax/6, snapped to representable UE4M3. */
    for (int step = 0; step <= 14; ++step) {
        const float mult = 0.70f + 0.03f * (float)step;
        const float cand = round_ue4m3(base * mult);
        if (!(cand > 0.0f)) continue;
        const float inv = 1.0f / cand;
        double err = 0.0;
        for (int i = 0; i < 16; ++i) {
            const float dq = cand * quantize_fp4_e2m1_scalar(w[i] * inv);
            const double diff = (double)w[i] - (double)dq;
            const double wt = diag_h ? std::max(1e-8, (double)diag_h[i]) : 1.0;
            err += wt * diff * diff;
        }
        if (err < best_err) {
            best_err = err;
            best_s = cand;
        }
    }
    return best_s;
}

/* ================================================================== 2. MoE 16-Token Layer-Prior Hessian */
/* Blends a per-expert Hessian matrix `H_expert` (observed over `expert_tokens` routed tokens)
 * with `prior_tokens` (default 16) of the layer-mean Hessian `H_layer_mean` so rarely-routed
 * MoE experts never suffer singular/noisy Cholesky updates during block-128 GPTQ
 * (Basalt calibrated-nvfp4.md:1-84). */
inline void blend_expert_hessian_with_prior(const float* H_expert, double expert_tokens,
                                            const float* H_layer_mean, int n_elems,
                                            float* H_out, double prior_tokens = 16.0) {
    if (!H_expert || !H_layer_mean || !H_out || n_elems <= 0) return;
    const double n_exp = std::max(0.0, expert_tokens);
    const double n_pri = std::max(0.0, prior_tokens);
    const double denom = n_exp + n_pri;
    if (denom <= 0.0) {
        for (int i = 0; i < n_elems; ++i) H_out[i] = H_layer_mean[i];
        return;
    }
    const double w_exp = n_exp / denom;
    const double w_pri = n_pri / denom;
    for (int i = 0; i < n_elems; ++i)
        H_out[i] = (float)(w_exp * (double)H_expert[i] + w_pri * (double)H_layer_mean[i]);
}

/* ================================================================== 3. NVFP4 Subnormal Folding Guard */
/* Guard against Strata NVFP4.md:72-120 FP16-subnormal hazard:
 * Folding NVFP4 global scale `s_down` (~1e-4) into `up` drops SwiGLU intermediates near 1e-5,
 * pushing FP16 Q8_0/Q8_1 activation scales (`amax / 127`) below FP16 min normal (6.1035e-5) and
 * inflating expert error from 1.1% to 2-12%! Returns false if folding would enter FP16 subnormals. */
inline bool nvfp4_fold_safe_from_fp16_subnormals(float s_down, float typical_hidden_amax = 1.0f) {
    static constexpr float kFp16MinNormal = 6.103515625e-5f; /* 2^-14 */
    const float folded_amax = std::fabs(s_down) * std::fabs(typical_hidden_amax);
    const float q8_scale = folded_amax / 127.0f;
    return q8_scale >= kFp16MinNormal;
}

/* ================================================================== 4. Two-Term FP4 Activation Quant */
/* Represents an activation block as sum of two FP4 E2M1 terms: x ~= s1 * q1 + s2 * q2, where
 * term 2 quantizes the residual (x - s1 * q1) (Basalt inkling2.md:52-55: cuts W4A4 KLD from
 * 0.00407 -> 0.00264 matching MMQ at 1.5x speed!). */
struct TwoTermFp4Block16 {
    float s1 = 0.0f;
    float s2 = 0.0f;
    float q1[16]{};
    float q2[16]{};
};

inline TwoTermFp4Block16 quantize_fp4_two_term16(const float x[16]) {
    TwoTermFp4Block16 out{};
    float amax1 = 0.0f;
    for (int i = 0; i < 16; ++i) amax1 = std::max(amax1, std::fabs(x[i]));
    out.s1 = amax1 / 6.0f;
    const float inv1 = out.s1 > 0.0f ? (1.0f / out.s1) : 0.0f;
    float res[16];
    float amax2 = 0.0f;
    for (int i = 0; i < 16; ++i) {
        out.q1[i] = quantize_fp4_e2m1_scalar(x[i] * inv1);
        res[i] = x[i] - out.s1 * out.q1[i];
        amax2 = std::max(amax2, std::fabs(res[i]));
    }
    out.s2 = amax2 / 6.0f;
    const float inv2 = out.s2 > 0.0f ? (1.0f / out.s2) : 0.0f;
    for (int i = 0; i < 16; ++i) out.q2[i] = quantize_fp4_e2m1_scalar(res[i] * inv2);
    return out;
}

inline void dequantize_fp4_two_term16(const TwoTermFp4Block16& b, float out[16]) {
    for (int i = 0; i < 16; ++i) out[i] = b.s1 * b.q1[i] + b.s2 * b.q2[i];
}

/* ================================================================== 5. STQ-Trellis PAIR1 Codebook */
/* Decodes 2 weights from one 16-bit STQ-Trellis PAIR1 codeword using multiplicative-hash
 * half-sum-scaled codebook mapping (Basalt tools/convert/stq.py, 1.75-2.14 bpw). */
inline std::pair<float, float> decode_stq_pair1(uint16_t codeword) {
    static constexpr uint32_t kMult = 0x9e3779b1u;
    auto rotl32 = [](uint32_t x, unsigned r) -> uint32_t { return (x << r) | (x >> (32u - r)); };
    const uint32_t h = rotl32((uint32_t)codeword * kMult, 11u) ^ ((uint32_t)codeword * 0x85ebca6bu);
    /* Map two 8-bit uniform bytes into zero-mean Gaussian-like pair via 4-byte Irwin-Hall sum. */
    const int s0 = (int)(h & 0xffu) + (int)((h >> 8) & 0xffu) - 255;
    const int s1 = (int)((h >> 16) & 0xffu) + (int)((h >> 24) & 0xffu) - 255;
    const float inv = 1.0f / 128.0f;
    return { (float)s0 * inv, (float)s1 * inv };
}

}  // namespace lq
