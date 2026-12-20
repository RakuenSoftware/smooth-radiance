/* dflash_q8_codebook.h -- DFlash2 Q8_G32_FP16 quantized codebooks (~50% VRAM savings),
 * parallel 16x16 edge-lattice scoring (saturating all CUs at small batch), and lockstep
 * 5-exchange bitonic merge for TP2 sorted top-16 candidate lists
 * (ported from Neroued/ninfer src/ops/sampling/candidate_path/, Apache-2.0).
 */
#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <vector>

namespace rad::dflash_opt {

static constexpr int kGroup = 32;

inline uint16_t f32_to_f16(float x) {
    uint32_t u;
    std::memcpy(&u, &x, 4);
    const uint32_t sign = (u >> 16) & 0x8000u;
    int32_t exp = (int32_t)((u >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = u & 0x007FFFFFu;
    if (exp <= 0) return (uint16_t)sign;
    if (exp >= 31) return (uint16_t)(sign | 0x7C00u);
    const uint32_t lsb = (mant >> 13) & 1u;
    const uint32_t rem = mant & 0x1FFFu;
    uint32_t res = ((uint32_t)exp << 10) | (mant >> 13);
    if (rem > 0x1000u || (rem == 0x1000u && lsb)) ++res;
    return (uint16_t)(sign | res);
}

inline float f16_to_f32(uint16_t h) {
    const uint32_t s = (uint32_t)(h & 0x8000u) << 16;
    uint32_t e = (h >> 10) & 0x1Fu, m = h & 0x3FFu, bits;
    if (e == 0x1Fu) bits = s | 0x7F800000u | (m << 13);
    else if (e != 0u) bits = s | ((e + 112u) << 23) | (m << 13);
    else if (m == 0u) bits = s;
    else { e = 113u; while (!(m & 0x400u)) { m <<= 1; --e; } bits = s | (e << 23) | ((m & 0x3FFu) << 13); }
    float f;
    std::memcpy(&f, &bits, 4);
    return f;
}

/* Q8_G32_FP16 codebook (1.0625 B/elem vs 2.0 B/elem BF16 -> ~47% VRAM saved on [V, 256]). */
struct Q8Codebook {
    int V = 0;
    int R = 0;
    int n_groups = 0;
    std::vector<int8_t>   qs;     /* [V, R] */
    std::vector<uint16_t> scales; /* [V, R/32] FP16 */

    bool pack(const float* src, int vocab, int rank) {
        if (!src || vocab <= 0 || rank <= 0 || (rank % kGroup) != 0) return false;
        V = vocab;
        R = rank;
        n_groups = rank / kGroup;
        qs.assign((size_t)V * (size_t)R, 0);
        scales.assign((size_t)V * (size_t)n_groups, 0);
        for (int v = 0; v < V; ++v) {
            const float* row = src + (size_t)v * (size_t)R;
            int8_t* qr = qs.data() + (size_t)v * (size_t)R;
            uint16_t* sr = scales.data() + (size_t)v * (size_t)n_groups;
            for (int g = 0; g < n_groups; ++g) {
                float amax = 0.0f;
                for (int i = 0; i < kGroup; ++i) amax = std::fmax(amax, std::fabs(row[g * kGroup + i]));
                const float d = amax / 127.0f;
                const uint16_t dh = f32_to_f16(d);
                const float df = f16_to_f32(dh);
                const float inv = (df > 0.0f) ? (1.0f / df) : 0.0f;
                sr[g] = dh;
                for (int i = 0; i < kGroup; ++i) {
                    const float q = std::round(row[g * kGroup + i] * inv);
                    qr[g * kGroup + i] = (int8_t)std::clamp(q, -127.0f, 127.0f);
                }
            }
        }
        return true;
    }

    float dot_row(int token_id, const float* a) const {
        if (token_id < 0 || token_id >= V) return 0.0f;
        const int8_t* qr = qs.data() + (size_t)token_id * (size_t)R;
        const uint16_t* sr = scales.data() + (size_t)token_id * (size_t)n_groups;
        float sum = 0.0f;
        for (int g = 0; g < n_groups; ++g) {
            float gsum = 0.0f;
            for (int i = 0; i < kGroup; ++i) gsum += (float)qr[g * kGroup + i] * a[g * kGroup + i];
            sum += f16_to_f32(sr[g]) * gsum;
        }
        return sum;
    }
};

/* Hybrid Lattice vs Direct selector routing decision (NInfer candidate_path/execute.cpp:8-27):
 * Parallel dim3(steps*B, K) edge lattice saturates CUs at small batch when steps > 4. */
inline bool use_parallel_edge_lattice(int batch_size, int steps, bool gathered_keys) {
    if (steps <= 4) return false;
    return gathered_keys ? (batch_size <= 2) : (batch_size <= 7);
}

/* Pack (score, token_id) into a 64-bit descending-sort key (higher score wins; tie -> lower id). */
inline uint64_t pack_cand_key(float score, int32_t token_id) {
    uint32_t bits;
    std::memcpy(&bits, &score, 4);
    const uint32_t ordered = (bits & 0x80000000u) ? ~bits : (bits ^ 0x80000000u);
    return ((uint64_t)ordered << 32) | (uint64_t)(uint32_t)(~token_id);
}

/* Lockstep 5-exchange bitonic merge of two descending-sorted 16-element TP2 candidate lists
 * into the top-16 merged descending list (NInfer candidate_path/launch.cu:129-149).
 * Matches the exact 5-step __shfl_xor_sync warp bitonic merge executed on GPU! */
inline void bitonic_merge_top16_tp2(const std::array<uint64_t, 16>& a_desc,
                                    const std::array<uint64_t, 16>& b_desc,
                                    std::array<uint64_t, 16>& out_desc) {
    /* Form 32-element bitonic sequence: lanes 0..15 descending (a), lanes 16..31 ascending (rev b). */
    std::array<uint64_t, 32> v{};
    for (int i = 0; i < 16; ++i) {
        v[(size_t)i] = a_desc[(size_t)i];
        v[(size_t)(16 + i)] = b_desc[(size_t)(15 - i)];
    }
    /* 5 bitonic compare-exchange stages (stride 16, 8, 4, 2, 1) -> full 32-elem descending sort. */
    for (int stride = 16; stride >= 1; stride >>= 1) {
        for (int i = 0; i < 32; ++i) {
            const int j = i ^ stride;
            if (j > i && v[(size_t)j] > v[(size_t)i]) std::swap(v[(size_t)i], v[(size_t)j]);
        }
    }
    for (int i = 0; i < 16; ++i) out_desc[(size_t)i] = v[(size_t)i];
}

/* Parallel edge-lattice evaluation + O(steps * K) walk over Q8 codebooks:
 * Precomputes all KxK predecessor->candidate scores independently per step, then walks greedily. */
inline void parallel_lattice_select(const Q8Codebook& pred, const Q8Codebook& succ,
                                    const int32_t* cand, const float* unary,
                                    int32_t anchor_tok, int steps, int K,
                                    int32_t* out_tokens) {
    const int R = pred.R;
    /* Step 0 uses anchor_tok; steps 1..steps-1 precompute K x K transition scores in parallel. */
    std::vector<float> lattice((size_t)steps * (size_t)K * (size_t)K, 0.0f);
    std::vector<float> prow((size_t)R, 0.0f);

    for (int l = 0; l < steps; ++l) {
        const int n_prev = (l == 0) ? 1 : K;
        for (int p = 0; p < n_prev; ++p) {
            const int32_t pid = (l == 0) ? anchor_tok : cand[(l - 1) * K + p];
            if (pid >= 0 && pid < pred.V) {
                for (int g = 0; g < pred.n_groups; ++g) {
                    const float sc = f16_to_f32(pred.scales[(size_t)pid * (size_t)pred.n_groups + (size_t)g]);
                    for (int i = 0; i < kGroup; ++i)
                        prow[(size_t)(g * kGroup + i)] = sc * (float)pred.qs[(size_t)pid * (size_t)R + (size_t)(g * kGroup + i)];
                }
            } else {
                std::fill(prow.begin(), prow.end(), 0.0f);
            }
            for (int c = 0; c < K; ++c) {
                const int32_t cid = cand[l * K + c];
                lattice[((size_t)l * (size_t)K + (size_t)p) * (size_t)K + (size_t)c] =
                    unary[l * K + c] + succ.dot_row(cid, prow.data());
            }
        }
    }

    int prev_slot = 0;
    for (int l = 0; l < steps; ++l) {
        const int p_idx = (l == 0) ? 0 : prev_slot;
        int best_c = 0;
        float best_s = -std::numeric_limits<float>::infinity();
        for (int c = 0; c < K; ++c) {
            const float sc = lattice[((size_t)l * (size_t)K + (size_t)p_idx) * (size_t)K + (size_t)c];
            if (sc > best_s) { best_s = sc; best_c = c; }
        }
        out_tokens[l] = cand[l * K + best_c];
        prev_slot = best_c;
    }
}

}  // namespace rad::dflash_opt
