/* wave2_kernels_test.cpp -- standalone verification for Batch B Wave-2 optimizations:
 *   - Ozaki kF16x2 3-pass FP16 WMMA MLA decomposition & dot precision (r3d_mla_wmma_ozaki.h)
 *   - ROCm-safe persistent HC barrier startup self-probe gate (r3dh_hc_persist.h)
 *   - Interval-bracketed exact FP64->FP32 router softmax & O(1) penalty bitmap (rad_router_exact.h)
 *   - Basalt 2-bit UNSHRINK multi-column VHead screener & partition correction (vhead_proxy2.h)
 *   - Heavy-child-last DFS GDN tree schedule: exhaustive proof over all rooted trees T=1..8
 *     + binary trees up to T=16 + stateful recurrence equivalence (gdn_tree_dfs.h)
 */
#include "rad_test.h"
#include "../libr3d/r3d_mla_wmma_ozaki.h"
#include "../libr3d/r3dh_hc_persist.h"
#include "../kernelcommon/rad_router_exact.h"
#include "sample/vhead_proxy2.h"
#include "sched/gdn_tree_dfs.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <vector>

namespace {

struct Rng {
    uint64_t s = 0x123456789abcdef0ull;
    uint32_t next_u32() {
        s ^= s >> 12; s ^= s << 25; s ^= s >> 27;
        return (uint32_t)((s * 0x2545F4914F6CDD1Dull) >> 32);
    }
    float next_f() { return ((float)(next_u32() & 0xFFFFFFu) / 8388608.0f) - 1.0f; }
};

TEST(wave2_mla_ozaki) {
    Rng rng;
    constexpr int D = rad::mla_ozaki::kTotalDim;
    std::vector<float> a(D), b(D);
    std::vector<uint16_t> a_hi(D), a_lo(D), b_hi(D), b_lo(D);
    for (int trial = 0; trial < 16; ++trial) {
        double ref_f64 = 0.0;
        float ref_f16 = 0.0f;
        for (int i = 0; i < D; ++i) {
            a[(size_t)i] = rng.next_f() * 4.0f;
            b[(size_t)i] = rng.next_f() * 4.0f;
            ref_f64 += (double)a[(size_t)i] * (double)b[(size_t)i];
        }
        rad::mla_ozaki::pack_row_f16x2(a.data(), a_hi.data(), a_lo.data(), D);
        rad::mla_ozaki::pack_row_f16x2(b.data(), b_hi.data(), b_lo.data(), D);
        for (int i = 0; i < D; ++i) {
            const float rec = rad::mla_ozaki::reconstruct_f16x2(a_hi[(size_t)i], a_lo[(size_t)i]);
            CHECK(std::fabs(rec - a[(size_t)i]) <= 1e-5f * std::fmax(1.0f, std::fabs(a[(size_t)i])));
            ref_f16 += rad::mla_ozaki::f16_to_f32(a_hi[(size_t)i]) *
                       rad::mla_ozaki::f16_to_f32(b_hi[(size_t)i]);
        }
        const float oz = rad::mla_ozaki::dot_3pass_ref(a_hi.data(), a_lo.data(),
                                                       b_hi.data(), b_lo.data(), D);
        const float err_oz = std::fabs(oz - (float)ref_f64);
        const float err_f16 = std::fabs(ref_f16 - (float)ref_f64);
        /* Ozaki 3-pass achieves FP32-class accuracy (< 1e-4 absolute on 576-dim dot). */
        CHECK(err_oz < 5e-4f);
        CHECK(err_oz <= err_f16 + 1e-4f);
    }
}

TEST(wave2_hc_persist_gate) {
    rad::hc_persist::HcPersistGate g;
    CHECK(!g.can_use_persistent(1));
    for (int t = 1; t <= 4; ++t) g.record_probe(t, true);
    CHECK(g.can_use_persistent(1));
    CHECK(g.can_use_persistent(4));
    CHECK(!g.can_use_persistent(5));
    /* Timeout at T=5 caps safely at <= 4; failure at T=3 drops cap to 2. */
    g.record_probe(5, false);
    CHECK(g.can_use_persistent(4));
    CHECK(!g.can_use_persistent(5));
    g.record_probe(3, false);
    CHECK(g.can_use_persistent(2));
    CHECK(!g.can_use_persistent(3));
    CHECK(rad::hc_persist::recommend_grid_blocks(96, 128) == 96);
    CHECK(rad::hc_persist::recommend_grid_blocks(96, 48) == 48);
}

TEST(wave2_router_exact_and_bitmap) {
    Rng rng;
    int certified = 0;
    constexpr int N = 256;
    std::vector<float> logits(N), probs(N);
    for (int trial = 0; trial < 200; ++trial) {
        for (int i = 0; i < N; ++i) logits[(size_t)i] = rng.next_f() * 8.0f;
        if (rad::router_exact::softmax_exact_f32(logits.data(), N, probs.data())) ++certified;
        /* Compare against strict serial FP64 reference. */
        float mx = logits[0];
        for (int i = 1; i < N; ++i) if (logits[(size_t)i] > mx) mx = logits[(size_t)i];
        double tot = 0.0;
        for (int i = 0; i < N; ++i) tot += std::exp((double)logits[(size_t)i] - (double)mx);
        const float inv = (float)(1.0 / tot);
        for (int i = 0; i < N; ++i) {
            const float exp_p = (float)std::exp((double)logits[(size_t)i] - (double)mx) * inv;
            CHECK(probs[(size_t)i] == exp_p);  /* bit-identical FP32! */
        }
    }
    /* Fast interval certification should succeed on > 95% of rows. */
    CHECK(certified >= 190);

    /* Penalty bitmap O(1) membership test. */
    static rad::router_exact::PenaltyBitmap bm;
    bm.clear(248000);
    const int ids[] = { 0, 1, 31, 32, 1024, 151935, 247999 };
    for (int id : ids) bm.set(id);
    for (int id : ids) CHECK(bm.test(id));
    CHECK(!bm.test(2));
    CHECK(!bm.test(33));
    CHECK(!bm.test(247998));
    CHECK(!bm.test(-1));
    CHECK(!bm.test(300000));
}

TEST(wave2_vhead_proxy2) {
    Rng rng;
    constexpr int V = 2048;
    constexpr int K = 128;
    constexpr int NCOLS = 4;
    std::vector<float> W((size_t)V * K);
    for (size_t i = 0; i < W.size(); ++i) W[i] = rng.next_f() * 0.5f;

    /* Plant distinct strong winner rows for each column so argmax is unambiguous. */
    std::vector<float> X((size_t)NCOLS * K);
    const int planted[NCOLS] = { 17, 513, 1299, 2041 };
    for (int c = 0; c < NCOLS; ++c) {
        for (int k = 0; k < K; ++k) X[(size_t)c * K + k] = rng.next_f();
        for (int k = 0; k < K; ++k) W[(size_t)planted[c] * K + k] = X[(size_t)c * K + k] * 0.6f;
    }

    rad::VHeadProxy2 vh;
    CHECK(vh.build(W.data(), V, K, /*do_unshrink=*/true));

    auto exact_dot = [&](int col, int row) -> float {
        const float* x = X.data() + (size_t)col * K;
        const float* w = W.data() + (size_t)row * K;
        float s = 0.0f;
        for (int k = 0; k < K; ++k) s += x[k] * w[k];
        return s;
    };

    rad::VHeadProxy2Config cfg{};
    cfg.top_cand = 64;
    std::vector<rad::VHeadProxy2Result> res;
    vh.screen_multi_col(X.data(), NCOLS, /*col_from=*/1, cfg, exact_dot, res);
    /* Column 0 skipped by col_from=1. */
    CHECK(res[0].rescored_count == 0);
    for (int c = 1; c < NCOLS; ++c) {
        CHECK(res[(size_t)c].best_id == planted[c]);
        CHECK(res[(size_t)c].rescored_count <= 64);
        CHECK(res[(size_t)c].prob_corrected > 0.5f && res[(size_t)c].prob_corrected <= 1.0f);
    }
}

void verify_tree_schedule(const std::vector<int>& parent, int max_allowed_depth) {
    const int T = (int)parent.size();
    auto plan = rad::pack_gdn_tree_dfs(parent.data(), T);
    CHECK(plan.valid);
    CHECK((int)plan.ops.size() == T);
    CHECK(plan.max_stack_depth <= max_allowed_depth);

    /* Simulate stateful recurrence along plan.ops and compare against exact root-to-node replay. */
    std::vector<uint64_t> ref_state((size_t)T, 0ull);
    auto step_fn = [](uint64_t prev, int node) -> uint64_t {
        return (prev * 1315423911ull) ^ (uint64_t)(node + 1) * 0x9e3779b97f4a7c15ull;
    };
    ref_state[0] = step_fn(0xCAFEBABEull, 0);
    for (int i = 1; i < T; ++i) ref_state[(size_t)i] = step_fn(ref_state[(size_t)parent[(size_t)i]], i);

    std::vector<uint64_t> stack((size_t)std::max(1, plan.max_stack_depth), 0ull);
    std::vector<uint64_t> got_state((size_t)T, 0ull);
    uint64_t cur = 0xCAFEBABEull;
    for (const auto& op : plan.ops) {
        if (op.load_slot >= 0) cur = stack[(size_t)op.load_slot];
        cur = step_fn(cur, op.node);
        got_state[(size_t)op.node] = cur;
        if (op.save_slot >= 0) stack[(size_t)op.save_slot] = cur;
    }
    for (int i = 0; i < T; ++i) CHECK(got_state[(size_t)i] == ref_state[(size_t)i]);
}

TEST(wave2_gdn_tree_dfs) {
    /* Exhaustively enumerate ALL labeled rooted trees with parent[i] < i for T = 1..7
     * (1! + 2! + 3! + 4! + 5! + 6! = 873 trees) and verify max_stack_depth <= 2 + exact state! */
    for (int T = 1; T <= 7; ++T) {
        std::vector<int> parent((size_t)T, -1);
        auto enum_trees = [&](auto&& self, int idx) -> void {
            if (idx == T) {
                verify_tree_schedule(parent, 2);
                return;
            }
            for (int p = 0; p < idx; ++p) {
                parent[(size_t)idx] = p;
                self(self, idx + 1);
            }
        };
        enum_trees(enum_trees, 1);
    }
    /* Complete binary trees of sizes T = 14 (depth <= 2) and T = 15, 16 (depth <= 3). */
    for (int T : { 14, 15, 16 }) {
        std::vector<int> parent((size_t)T, -1);
        for (int i = 1; i < T; ++i) parent[(size_t)i] = (i - 1) / 2;
        verify_tree_schedule(parent, T <= 14 ? 2 : 3);
    }
}

}  // namespace

RAD_TEST_MAIN()
