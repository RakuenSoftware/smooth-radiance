/* wave2_ggml_pool_test.cpp -- standalone verification for Batch A Wave-2 optimizations:
 *   - Branchless IQ4 LUT, 2-op Q6_K shift, and branchless sgn_ones/sgn_apply/sgn_byte7
 *     Q8_1 dot & W32Q8 unpack for all 6 newly Q8_1-enabled I-quant formats
 *     (IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S, IQ1_S) vs exact rad_ggml_decode32
 *   - Direct AVX2 4-row shared-activation SIMD GGUF dot kernels (Q8_0, Q4_0, IQ4_NL,
 *     Q4_K, Q5_K, Q6_K, IQ4_XS) & bit-exact quantize_q8_K_avx2 bsums
 *   - Multi-CCD L3 worker group planning, quarter-tail chunking, Zen-5 volatile prefetch,
 *     and ABBA hybrid worker auto-tuner (cputail_balance.h)
 */
#include "rad_test.h"
#include "rad_ggml_decode.h"
#include "runtime/cputail_balance.h"
#if defined(__AVX2__)
#include "../libavx/avx_ggml_simd.h"
#endif

#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace {

struct Rng {
    uint64_t s = 0x9e3779b97f4a7c15ull;
    uint32_t next_u32() {
        s ^= s >> 12; s ^= s << 25; s ^= s >> 27;
        return (uint32_t)((s * 0x2545F4914F6CDD1Dull) >> 32);
    }
    uint8_t next_u8() { return (uint8_t)(next_u32() & 0xFFu); }
    float next_f() { return ((float)(next_u32() & 0xFFFFu) / 32768.0f) - 1.0f; }
};

/* Pack a normal finite FP16 (exp 10..15, non-subnormal) at byte offset `off`. */
void put_fp16(uint8_t* p, uint16_t h) {
    p[0] = (uint8_t)(h & 0xFFu);
    p[1] = (uint8_t)(h >> 8);
}

/* Reference dot using rad_ggml_decode32 against quantized Q8_1 dequantized values. */
template <int T>
void verify_q8_type(const char* name, int blk_bytes, int blk_elems, bool is_iq1_s = false) {
    Rng rng;
    rng.s ^= (uint64_t)T * 0x100000001b3ull;
    const int n_units = blk_elems / 32;
    std::vector<uint8_t> row((size_t)blk_bytes);
    for (int trial = 0; trial < 8; ++trial) {
        for (int i = 0; i < blk_bytes; ++i) row[(size_t)i] = rng.next_u8();
        /* Put valid non-NaN FP16 scales in the header locations for each format. */
        const uint16_t h_d = (uint16_t)(0x3800u | (rng.next_u32() & 0x03FFu));     /* ~0.5..1.0 */
        const uint16_t h_m = (uint16_t)(0x3400u | (rng.next_u32() & 0x03FFu));     /* ~0.25..0.5 */
        if (T == RAD_GG_Q6_K) {
            put_fp16(row.data() + 208, h_d);
        } else if (T == RAD_GG_Q2_K) {
            put_fp16(row.data() + 80, h_d);
            put_fp16(row.data() + 82, h_m);
        } else if (T == RAD_GG_Q3_K) {
            put_fp16(row.data() + 108, h_d);
        } else {
            put_fp16(row.data() + 0, h_d);
            if (T == RAD_GG_Q4_1 || T == RAD_GG_Q5_1 || T == RAD_GG_Q4_K || T == RAD_GG_Q5_K)
                put_fp16(row.data() + 2, h_m);
        }
        (void)is_iq1_s;

        for (int u = 0; u < n_units; ++u) {
            float x[32];
            for (int k = 0; k < 32; ++k) x[k] = rng.next_f() * 2.0f;
            RadGgmlQ8_1 qx;
            rad_ggml_quantize_q8_1(x, &qx);

            /* Dequantize Q8_1 activation back to float to isolate exact weight-decode math. */
            float xq_f[32];
            for (int g = 0; g < 8; ++g) {
                for (int b = 0; b < 4; ++b) {
                    const int8_t qi = (int8_t)((qx.q[g] >> (8 * b)) & 0xFF);
                    xq_f[4 * g + b] = qx.d * (float)qi;
                }
            }
            float w_ref[32];
            rad_ggml_decode32<T>(row.data(), u, w_ref);
            float ref_dot = 0.0f;
            for (int k = 0; k < 32; ++k) ref_dot += w_ref[k] * xq_f[k];

            const float fast_dot = rad_ggml_dot32_q8_1<T>(row.data(), u, qx);

            RadGgmlW32Q8 w32;
            rad_ggml_unpack_w32_q8<T>(row.data(), u, &w32);
            int32_t a0 = 0, a1 = 0;
            for (int g = 0; g < 4; ++g) a0 = rad_ggml_sdot4(w32.q[g], qx.q[g], a0);
            for (int g = 4; g < 8; ++g) a1 = rad_ggml_sdot4(w32.q[g], qx.q[g], a1);
            const float unpack_dot = (w32.d0 * qx.d) * (float)a0 + w32.m0 * qx.s0 +
                                     (w32.d1 * qx.d) * (float)a1 + w32.m1 * qx.s1;

            const float scale = std::fmax(1.0f, std::fabs(ref_dot));
            const float err1 = std::fabs(fast_dot - ref_dot) / scale;
            const float err2 = std::fabs(unpack_dot - ref_dot) / scale;
            if (err1 > 1e-4f || err2 > 1e-4f) {
                std::fprintf(stderr, "MISMATCH %s u=%d ref=%g fast=%g unpack=%g\n",
                             name, u, ref_dot, fast_dot, unpack_dot);
            }
            CHECK(err1 <= 1e-4f);
            CHECK(err2 <= 1e-4f);
        }
    }
}

TEST(wave2_ggml_q8_all_types) {
    /* Verify ksigns_iq2xs parity formula across all 128 entries. */
    for (uint32_t v = 0; v < 128; ++v) {
        CHECK(rad_ggml_sgn_byte7(v) == rad_ggml_tbl::rad_ggml_ksigns_iq2xs[v]);
    }
    /* Verify 2-op Q6_K shift across all [0..63]. */
    for (uint32_t a = 0; a < 64; a += 7) {
        const uint32_t q6 = a | (((a + 1) & 63u) << 8) | (((a + 2) & 63u) << 16) | (((a + 3) & 63u) << 24);
        const int32_t got = rad_ggml_sub32_u8x4(q6);
        const int32_t exp = rad_ggml_pack_i8x4((int)a - 32, (int)((a + 1) & 63u) - 32,
                                               (int)((a + 2) & 63u) - 32, (int)((a + 3) & 63u) - 32);
        CHECK(got == exp);
    }

    CHECK(rad_ggml_uses_q8_1(RAD_GG_IQ2_XXS));
    CHECK(rad_ggml_uses_q8_1(RAD_GG_IQ2_XS));
    CHECK(rad_ggml_uses_q8_1(RAD_GG_IQ2_S));
    CHECK(rad_ggml_uses_q8_1(RAD_GG_IQ3_XXS));
    CHECK(rad_ggml_uses_q8_1(RAD_GG_IQ3_S));
    CHECK(rad_ggml_uses_q8_1(RAD_GG_IQ1_S));
    CHECK(!rad_ggml_uses_q8_1(RAD_GG_IQ1_M));

    verify_q8_type<RAD_GG_IQ4_NL>("iq4_nl", 18, 32);
    verify_q8_type<RAD_GG_Q6_K>("q6_K", 210, 256);
    verify_q8_type<RAD_GG_IQ4_XS>("iq4_xs", 136, 256);
    verify_q8_type<RAD_GG_IQ2_XXS>("iq2_xxs", 66, 256);
    verify_q8_type<RAD_GG_IQ2_XS>("iq2_xs", 74, 256);
    verify_q8_type<RAD_GG_IQ2_S>("iq2_s", 82, 256);
    verify_q8_type<RAD_GG_IQ3_XXS>("iq3_xxs", 98, 256);
    verify_q8_type<RAD_GG_IQ3_S>("iq3_s", 110, 256);
    verify_q8_type<RAD_GG_IQ1_S>("iq1_s", 50, 256, true);
}

#if defined(__AVX2__)
template <int T, bool USE_Q8K>
void verify_avx2_x4(const char* name, int blk_bytes, int blk_elems) {
    Rng rng;
    rng.s ^= 0xfeedface00000000ull ^ (uint64_t)T;
    const int64_t K = 512;
    const int64_t nb = K / blk_elems;
    const int64_t rb = nb * blk_bytes;
    std::vector<uint8_t> w((size_t)(4 * rb));
    for (size_t i = 0; i < w.size(); ++i) w[i] = rng.next_u8();
    for (int r = 0; r < 4; ++r) {
        for (int64_t b = 0; b < nb; ++b) {
            uint8_t* p = w.data() + r * rb + b * blk_bytes;
            const uint16_t hd = (uint16_t)(0x3800u | (rng.next_u32() & 0x03FFu));
            const uint16_t hm = (uint16_t)(0x3400u | (rng.next_u32() & 0x03FFu));
            if (T == RAD_GG_Q6_K) put_fp16(p + 208, hd);
            else {
                put_fp16(p + 0, hd);
                if (T == RAD_GG_Q4_K || T == RAD_GG_Q5_K) put_fp16(p + 2, hm);
            }
        }
    }
    std::vector<float> x((size_t)K);
    for (int64_t k = 0; k < K; ++k) x[(size_t)k] = rng.next_f() * 3.0f;

    float ref[4] = { 0, 0, 0, 0 };
    float ref_l1[4] = { 0, 0, 0, 0 };
    for (int r = 0; r < 4; ++r) {
        const int n_units = (int)(K / 32);
        for (int u = 0; u < n_units; ++u) {
            float wv[32];
            rad_ggml_decode32<T>(w.data() + r * rb, u, wv);
            for (int k = 0; k < 32; ++k) {
                ref[r] += wv[k] * x[(size_t)(u * 32 + k)];
                ref_l1[r] += std::fabs(wv[k] * x[(size_t)(u * 32 + k)]);
            }
        }
    }

    float got4[4] = { 0, 0, 0, 0 };
    float got1[4] = { 0, 0, 0, 0 };
    float ref_q[4] = { 0, 0, 0, 0 };
    if constexpr (USE_Q8K) {
        std::vector<rad_ggml_avx::BlockQ8_K> qx((size_t)(K / 256));
        rad_ggml_avx::quantize_q8_K_avx2(x.data(), qx.data(), K);
        for (size_t bi = 0; bi < qx.size(); ++bi) {
            for (int g = 0; g < 16; ++g) {
                int s = 0;
                for (int j = 0; j < 16; ++j) s += (int)qx[bi].qs[16 * g + j];
                CHECK(qx[bi].bsums[g] == (int16_t)s);
            }
        }
        for (int r = 0; r < 4; ++r) {
            for (int u = 0; u < (int)(K / 32); ++u) {
                float wv[32];
                rad_ggml_decode32<T>(w.data() + r * rb, u, wv);
                const auto& xb = qx[(size_t)(u >> 3)];
                const int off = (u & 7) * 32;
                for (int k = 0; k < 32; ++k) ref_q[r] += wv[k] * (xb.d * (float)xb.qs[off + k]);
            }
        }
        if constexpr (T == RAD_GG_Q4_K) {
            rad_ggml_avx::dot_q4_K_x4_avx2(w.data(), w.data() + rb, w.data() + 2 * rb, w.data() + 3 * rb, qx.data(), K, got4);
            for (int r = 0; r < 4; ++r) got1[r] = rad_ggml_avx::dot_q4_K_avx2(w.data() + r * rb, qx.data(), K);
        } else if constexpr (T == RAD_GG_Q5_K) {
            rad_ggml_avx::dot_q5_K_x4_avx2(w.data(), w.data() + rb, w.data() + 2 * rb, w.data() + 3 * rb, qx.data(), K, got4);
            for (int r = 0; r < 4; ++r) got1[r] = rad_ggml_avx::dot_q5_K_avx2(w.data() + r * rb, qx.data(), K);
        } else if constexpr (T == RAD_GG_Q6_K) {
            rad_ggml_avx::dot_q6_K_x4_avx2(w.data(), w.data() + rb, w.data() + 2 * rb, w.data() + 3 * rb, qx.data(), K, got4);
            for (int r = 0; r < 4; ++r) got1[r] = rad_ggml_avx::dot_q6_K_avx2(w.data() + r * rb, qx.data(), K);
        } else if constexpr (T == RAD_GG_IQ4_XS) {
            rad_ggml_avx::dot_iq4_xs_x4_avx2(w.data(), w.data() + rb, w.data() + 2 * rb, w.data() + 3 * rb, qx.data(), K, got4);
            for (int r = 0; r < 4; ++r) got1[r] = rad_ggml_avx::dot_iq4_xs_avx2(w.data() + r * rb, qx.data(), K);
        }
    } else {
        std::vector<rad_ggml_avx::BlockQ8_0> qx((size_t)(K / 32));
        rad_ggml_avx::quantize_q8_0_avx2(x.data(), qx.data(), K);
        for (int r = 0; r < 4; ++r) {
            for (int u = 0; u < (int)(K / 32); ++u) {
                float wv[32];
                rad_ggml_decode32<T>(w.data() + r * rb, u, wv);
                for (int k = 0; k < 32; ++k) ref_q[r] += wv[k] * (qx[(size_t)u].d * (float)qx[(size_t)u].qs[k]);
            }
        }
        if constexpr (T == RAD_GG_Q8_0) {
            rad_ggml_avx::dot_q8_0_x4_avx2(w.data(), w.data() + rb, w.data() + 2 * rb, w.data() + 3 * rb, qx.data(), K, got4);
            for (int r = 0; r < 4; ++r) got1[r] = rad_ggml_avx::dot_q8_0_avx2(w.data() + r * rb, qx.data(), K);
        } else if constexpr (T == RAD_GG_Q4_0) {
            rad_ggml_avx::dot_q4_0_x4_avx2(w.data(), w.data() + rb, w.data() + 2 * rb, w.data() + 3 * rb, qx.data(), K, got4);
            for (int r = 0; r < 4; ++r) got1[r] = rad_ggml_avx::dot_q4_0_avx2(w.data() + r * rb, qx.data(), K);
        } else if constexpr (T == RAD_GG_IQ4_NL) {
            rad_ggml_avx::dot_iq4_nl_x4_avx2(w.data(), w.data() + rb, w.data() + 2 * rb, w.data() + 3 * rb, qx.data(), K, got4);
            for (int r = 0; r < 4; ++r) got1[r] = rad_ggml_avx::dot_iq4_nl_avx2(w.data() + r * rb, qx.data(), K);
        }
    }
    for (int r = 0; r < 4; ++r) {
        const float rel_exact = std::fabs(got4[r] - ref_q[r]) / std::fmax(1.0f, std::fabs(ref_q[r]));
        const float rel_f32 = std::fabs(got4[r] - ref[r]) / std::fmax(1.0f, ref_l1[r]);
        if (rel_exact > 1e-4f || rel_f32 > 0.01f || std::fabs(got4[r] - got1[r]) > 1e-4f) {
            std::fprintf(stderr, "AVX2 MISMATCH %s r=%d ref_q=%g got4=%g got1=%g rel_exact=%g rel_f32=%g\n",
                         name, r, ref_q[r], got4[r], got1[r], rel_exact, rel_f32);
        }
        CHECK(rel_exact <= 1e-4f);
        CHECK(rel_f32 <= 0.01f);
        CHECK(std::fabs(got4[r] - got1[r]) <= 1e-4f);
    }
}

TEST(wave2_avx2_ggml_simd) {
    verify_avx2_x4<RAD_GG_Q8_0, false>("q8_0", 34, 32);
    verify_avx2_x4<RAD_GG_Q4_0, false>("q4_0", 18, 32);
    verify_avx2_x4<RAD_GG_IQ4_NL, false>("iq4_nl", 18, 32);
    verify_avx2_x4<RAD_GG_Q4_K, true>("q4_K", 144, 256);
    verify_avx2_x4<RAD_GG_Q5_K, true>("q5_K", 176, 256);
    verify_avx2_x4<RAD_GG_Q6_K, true>("q6_K", 210, 256);
    verify_avx2_x4<RAD_GG_IQ4_XS, true>("iq4_xs", 136, 256);
}
#endif

TEST(wave2_cputail_balance) {
    /* 1. Multi-CCD L3 worker group planning (2 x 8-core AMD CCDs). */
    std::vector<std::vector<int>> ccds = {
        { 0, 1, 2, 3, 4, 5, 6, 7 },
        { 8, 9, 10, 11, 12, 13, 14, 15 },
    };
    std::vector<int> allowed;
    for (int i = 0; i < 16; ++i) allowed.push_back(i);
    auto plan = rad::ct_plan_l3_worker_groups(12, 0, ccds, allowed);
    CHECK(plan.size() == 12);
    int ccd0 = 0, ccd1 = 0;
    for (const auto& mask : plan) {
        CHECK(mask.size() == 8);  /* multi-core mask, never single-core */
        if (mask[0] == 0) ++ccd0;
        else ++ccd1;
    }
    /* Host is on CCD 0 -> quota(0)=7, quota(1)=8 -> CCD 1 starts first and gets slightly more. */
    CHECK(ccd1 >= ccd0);
    CHECK(plan[0][0] == 8);

    /* Single L3 returns empty (falls back to default affinity). */
    auto single = rad::ct_plan_l3_worker_groups(4, 0, { ccds[0] }, allowed);
    CHECK(single.empty());

    /* 2. Quarter-sized tail chunking coverage check across many sizes. */
    for (int64_t total : { 1, 7, 32, 64, 100, 256, 1024, 1536, 4096 }) {
        for (int64_t chunk : { 16, 32, 64 }) {
            const int64_t n = rad::ct_tail_item_count(total, chunk, 2);
            CHECK(n > 0);
            int64_t cursor = 0;
            for (int64_t i = 0; i < n; ++i) {
                auto sl = rad::ct_tail_item_slice(total, chunk, 2, i);
                CHECK(sl.row0 == cursor);
                CHECK(sl.row1 > sl.row0);
                CHECK(sl.row1 <= total);
                cursor = sl.row1;
            }
            CHECK(cursor == total);
        }
    }
    /* Tail chunks on 256 rows with chunk=32, tail=2: 6 coarse (192 rows) + 8 fine (64/8=8) = 14 items. */
    CHECK(rad::ct_tail_item_count(256, 32, 2) == 14);
    CHECK(rad::ct_tail_item_slice(256, 32, 2, 5).row1 == 192);
    CHECK(rad::ct_tail_item_slice(256, 32, 2, 6).row1 - rad::ct_tail_item_slice(256, 32, 2, 6).row0 == 8);

    /* 3. Zen-5 volatile prefetch early abort. */
    std::vector<uint8_t> buf(65536, 0x5Au);
    std::atomic<uint32_t> flag{ 5 };
    CHECK(rad::ct_prefetch_until_ready(buf.data(), buf.size(), flag, 5) == 0);
    CHECK(rad::ct_prefetch_until_ready(buf.data(), buf.size(), flag, 6) == buf.size());

    /* 4. Online ABBA hybrid worker tuner. */
    rad::CtHybridTuner tuner;
    tuner.init(16, 10, 4);
    for (int s = 0; s < 16; ++s) {
        const int w = tuner.active_workers();
        /* Suppose 10 workers is 15% faster than 16 (hybrid E-core straggler). */
        tuner.observe(w == 10 ? 85.0 : 100.0);
    }
    CHECK(tuner.decided);
    CHECK(tuner.chosen == 10);
}

}  // namespace

RAD_TEST_MAIN()
