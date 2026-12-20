/* r3d_expdec_lds.h -- Bank-conflict-free LDS activation staging for multi-token MoE decode
 * (Strata EXPDEC) and asymmetric k8v4 (int8 K + rotated 4-bit V) KV packing helpers.
 *
 * 1. ExpdecActStage: stages up to `kMaxGroupRows` (4) quantized int8 activation rows into
 *    LDS split across two bank-conflict-free planes (`lo` and `hi` 16-byte chunks) with
 *    pre-converted FP32 block scales, so multi-token verify passes read activations via
 *    coalesced 16-byte LDS loads instead of scattered global reads.
 * 2. KvK8V4: asymmetric KV row layout storing keys at 8-bit (`int8_t` + FP32/FP16 scale)
 *    and values as Hadamard-rotated 4-bit midrise nibbles (`i4r`, 2 values/byte), cutting
 *    KV VRAM by ~23% vs pure `i8` while preserving full 8-bit key score precision.
 *
 * Host+device safe so exact layout, bank-index, and round-trip math are unit-testable on CPU.
 */
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>

#if defined(__HIPCC__)
#define RAD_EXPDEC_HD __host__ __device__
#else
#define RAD_EXPDEC_HD
#endif

namespace rad {

/* ---- EXPDEC bank-conflict-free LDS activation staging layout -------------------------------- */

struct ExpdecStageLayout {
    static constexpr int kMaxGroupRows = 4;   /* tokens staged together in one LDS pass */
    static constexpr int kGroupK       = 128; /* activation quantization group width */
    static constexpr int kWordsPerGrp  = 32;  /* 128 int8 bytes == 32 uint32 words */
    static constexpr int kPadWords     = 1;   /* +1 word stride breaks 32-bank LDS conflicts */
    static constexpr int kRowStrideW   = kWordsPerGrp + kPadWords; /* 33 words per (row, grp) */

    /* Word index inside a single group's LDS tile for `(row, word_in_group)`. */
    RAD_EXPDEC_HD static constexpr int lds_word_idx(int row, int w) {
        return row * kRowStrideW + w;
    }

    /* Verify bank index (0..31) on 32-bank AMD LDS: adjacent rows at the same `w` map to
     * distinct banks `(row * 33 + w) & 31 == (row + w) & 31` -> ZERO bank conflicts! */
    RAD_EXPDEC_HD static constexpr int lds_bank(int row, int w) {
        return lds_word_idx(row, w) & 31;
    }

    /* Bytes required in LDS to stage `rows` (<= kMaxGroupRows) x `k_dim` int8 activations
     * plus `rows * (k_dim / 128)` pre-converted FP32 scales. */
    RAD_EXPDEC_HD static constexpr int lds_bytes(int rows, int k_dim) {
        const int ng = (k_dim + kGroupK - 1) / kGroupK;
        return rows * ng * (kRowStrideW * (int)sizeof(uint32_t) + (int)sizeof(float));
    }
};

/* ---- Asymmetric k8v4 KV cache layout (8-bit K + rotated 4-bit midrise V) -------------------- */

namespace kv_k8v4 {

/* Per-token, per-head byte size for head_dim D (must be a multiple of 32):
 *   K: D bytes (int8_t codes) + 4 bytes (f32 scale)
 *   V: D/2 bytes (packed 4-bit midrise codes in [0..15] -> c - 7.5) + 4 bytes (f32 scale)
 * At D=256: i8 takes 520 B (256+4 + 256+4); k8v4 takes 392 B -> 24.6% smaller! */
RAD_EXPDEC_HD inline constexpr int row_bytes(int head_dim) {
    return head_dim + 4 + (head_dim / 2) + 4;
}

/* Pack one K vector (D floats -> D int8 codes + f32 scale) and one rotated V vector
 * (D floats -> D/2 packed 4-bit midrise nibbles + f32 scale). */
inline void pack_token_head(const float* k_in, const float* v_rot_in, int D,
                            int8_t* k_codes, float* k_scale,
                            uint8_t* v_nibbles, float* v_scale) {
    float kmax = 0.0f, vmax = 0.0f;
    for (int i = 0; i < D; ++i) {
        const float ak = std::fabs(k_in[i]);
        const float av = std::fabs(v_rot_in[i]);
        if (ak > kmax) kmax = ak;
        if (av > vmax) vmax = av;
    }
    const float ks = kmax > 0.0f ? (kmax / 127.0f) : 1.0f;
    const float iks = 1.0f / ks;
    *k_scale = ks;
    for (int i = 0; i < D; ++i) {
        const float q = std::max(-127.0f, std::min(127.0f, std::nearbyint(k_in[i] * iks)));
        k_codes[i] = (int8_t)q;
    }

    /* Midrise 4-bit symmetric quantization: code u in [0..15] represents (u - 7.5) * vs. */
    const float vs = vmax > 0.0f ? (vmax / 7.5f) : 1.0f;
    const float ivs = 1.0f / vs;
    *v_scale = vs;
    for (int i = 0; i < D; i += 2) {
        auto enc4 = [&](float x) -> uint8_t {
            const float f = std::floor(x * ivs + 8.0f);
            const int u = (int)std::max(0.0f, std::min(15.0f, f));
            return (uint8_t)u;
        };
        const uint8_t u0 = enc4(v_rot_in[i]);
        const uint8_t u1 = (i + 1 < D) ? enc4(v_rot_in[i + 1]) : 8u;
        v_nibbles[i >> 1] = (uint8_t)(u0 | (u1 << 4));
    }
}

inline void unpack_token_head(const int8_t* k_codes, float k_scale,
                              const uint8_t* v_nibbles, float v_scale, int D,
                              float* k_out, float* v_rot_out) {
    for (int i = 0; i < D; ++i) k_out[i] = (float)k_codes[i] * k_scale;
    for (int i = 0; i < D; i += 2) {
        const uint8_t p = v_nibbles[i >> 1];
        v_rot_out[i] = ((float)(p & 0x0Fu) - 7.5f) * v_scale;
        if (i + 1 < D) v_rot_out[i + 1] = ((float)(p >> 4) - 7.5f) * v_scale;
    }
}

}  /* namespace kv_k8v4 */

}  /* namespace rad */

#undef RAD_EXPDEC_HD
