/* wave3_ninfer_test.cpp -- standalone verification for all 13 Wave-3 Neroued/ninfer optimizations:
 *   1. DSpark offline FP64 unembed-hidden fold, GRU-style Markov RNN step, and zero-materialization
 *      fused logit-softcap-argmax tile reduction (dspark_markov.h)
 *   2. Zero-probe target p_top1 wake-up, stale-tail prefix inheritance, concave-chord pruning,
 *      16-feature non-negative ridge cost model + EWMA residual + COW corners (spec_p1_controller.h)
 *   3. DFlash2 Q8_G32_FP16 quantized codebooks, parallel 16x16 edge-lattice selector, and
 *      lockstep 5-exchange bitonic warp merge for TP2 (dflash_q8_codebook.h)
 *   4. Asymmetric micro-scaled K8V4 KV codec (FP8 G128/UE8M0 K + NVFP4 G16/UE4M3 V) (kv_k8v4_fp.h)
 *   5. Fused 4-tap causal short-conv + Block-AttnRes mixing (rad_short_conv_attn_res.h)
 *   6. Stateful OpenAI Responses Store (shared-parent DAG, refcounted byte accounting, LRU,
 *      strict normalize_call_graph, preserve_thinking inheritance) (responses_store.h)
 *   7. NF4-to-BF16 exact 4 KB LUT + zero-FP AVX2 PLE decode + override integrity (avx_nf4_ple.h)
 *   8. Flat-graph ContextBucketSite dedup, SlotPatchSite, memset-disable guard (graph_patch_site.h)
 *   9. UnifiedContextPool min-copy compaction, PressureTurnFairness, bounded-bypass FIFO,
 *      zero-token exact-prefix-hit fast-path (unified_context_pool.h)
 *  10. ADP2 load-balanced prefix-aware owner placement & (P, L) packing (adp2_placement.h)
 *  11. Closed-form single-rescale + FMA ReplaySSM fold + underflow fallback (rad_replay_ssm_fold.h)
 *  12. Quadratic-attention + Vision ContextMachineCostModel (context_cost_model.h)
 *  13. CSF32 compressed NVFP4 block scales + zero-decomp TP slicing (csf32_scales.h)
 *  14. Fused mhc_post_pre (with inline mean_tap) & mhc_post_mean_norm (rad_mhc_fused.h)
 */
#include "rad_test.h"
#include "sample/dspark_markov.h"
#include "sched/spec_p1_controller.h"
#include "sample/dflash_q8_codebook.h"
#include "mem/kv_k8v4_fp.h"
#include "../kernelcommon/rad_short_conv_attn_res.h"
#include "server/responses_store.h"
#include "../libavx/avx_nf4_ple.h"
#include "runtime/graph_patch_site.h"
#include "mem/unified_context_pool.h"
#include "place/adp2_placement.h"
#include "../kernelcommon/rad_replay_ssm_fold.h"
#include "mem/context_cost_model.h"
#include "format/csf32_scales.h"
#include "../kernelcommon/rad_mhc_fused.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <string>
#include <vector>

namespace {

struct Rng {
    uint64_t s = 0xCAFEBABE12345678ull;
    uint32_t next_u32() {
        s ^= s >> 12; s ^= s << 25; s ^= s >> 27;
        return (uint32_t)((s * 0x2545F4914F6CDD1Dull) >> 32);
    }
    float next_f() { return ((float)(next_u32() & 0xFFFFu) / 32768.0f) - 1.0f; }
};

TEST(wave3_dspark_markov) {
    Rng rng;
    constexpr int V = 300, D = 32, R = 16;
    std::vector<float> Wu(V * D), Wh(D * R), bh(D), z(R), base(V);
    for (auto& x : Wu) x = rng.next_f() * 0.2f;
    for (auto& x : Wh) x = rng.next_f() * 0.2f;
    for (auto& x : bh) x = rng.next_f() * 0.1f;
    for (auto& x : z) x = rng.next_f();
    for (auto& x : base) x = rng.next_f() * 2.0f;
    base[197] = 12.0f; /* clear winner */

    std::vector<uint16_t> Wf;
    std::vector<float> bf;
    rad::dspark::fold_unembed_hidden_f64(Wu.data(), Wh.data(), bh.data(), V, D, R, Wf, bf);
    CHECK(Wf.size() == (size_t)V * R && bf.size() == (size_t)V);

    /* Compare folded + fused tile reduction vs unfused full-materialization reference. */
    const float cap = 30.0f;
    auto pick = rad::dspark::fused_logits_softcap_argmax(Wf.data(), bf.data(), base.data(), z.data(), V, R, cap);
    CHECK(pick.token_id == 197);
    CHECK(pick.p_top1 > 0.9f && pick.p_top1 <= 1.0f);

    /* Verify exact match against reference logits computed from Wf/bf. */
    std::vector<float> ref_l(V);
    float mx = -1e30f;
    int argm = 0;
    for (int v = 0; v < V; ++v) {
        float acc = bf[(size_t)v] + base[(size_t)v];
        for (int r = 0; r < R; ++r) acc += rad::dspark::bf16_to_f32(Wf[(size_t)v * R + r]) * z[(size_t)r];
        acc = cap * std::tanh(acc / cap);
        ref_l[(size_t)v] = acc;
        if (acc > mx) { mx = acc; argm = v; }
    }
    double Z = 0.0;
    for (int v = 0; v < V; ++v) Z += std::exp((double)ref_l[(size_t)v] - (double)mx);
    CHECK(pick.token_id == argm);
    CHECK(std::fabs(pick.p_top1 - (float)(1.0 / Z)) < 1e-5f);

    /* RNN step smoke check */
    float x_t[R] = {}, h_p[R] = {}, wg[R], ug[R], bg[R], wc[R], uc[R], bc[R], ro[R], h_n[R], z_o[R];
    for (int r = 0; r < R; ++r) {
        x_t[r] = 0.5f; h_p[r] = 0.1f; wg[r] = 1.0f; ug[r] = 0.5f; bg[r] = 0.0f;
        wc[r] = 1.0f; uc[r] = 0.5f; bc[r] = 0.0f; ro[r] = 2.0f;
    }
    rad::dspark::rnn_step_256(x_t, h_p, wg, ug, bg, wc, uc, bc, ro, R, h_n, z_o);
    CHECK(std::fabs(z_o[0] - 2.0f * h_n[0]) < 1e-6f);
}

TEST(wave3_spec_p1_and_ridge) {
    rad::spec::SpecP1Tracker tr;
    tr.reset(7);
    /* Start with poor acceptance -> would normally bypass speculation. */
    for (int i = 0; i < 6; ++i) tr.observe_draft_round(2, 0);
    const float p_before = tr.predict_conditional_survival(0);
    /* Ordinary-round high target p_top1 = 0.98 wakes speculation on the VERY NEXT step! */
    tr.observe_ordinary_round(0.98f);
    const float p_after = tr.predict_conditional_survival(0);
    CHECK(p_after > p_before + 0.15f);

    /* Stale-tail prefix inheritance: verify position 0..1 at 100% -> untested pos 5 inherits high survival. */
    tr.reset(7);
    for (int i = 0; i < 5; ++i) tr.observe_draft_round(2, 2);
    CHECK(tr.predict_conditional_survival(5) > rad::spec::SpecP1Tracker::kPriorMean + 0.1f);

    /* Concave chord pruning */
    CHECK(!rad::spec::concave_chord_can_beat(8, 1, 16, 10.0, 25.0, 2.0, 0.5));
    CHECK(rad::spec::concave_chord_can_beat(8, 1, 16, 10.0, 25.0, 12.0, 0.5));

    /* 16-feature non-negative ridge regression + EWMA residual cell */
    rad::spec::NonNegRidgeCostModel cm;
    std::vector<std::array<double, 16>> X;
    std::vector<double> y;
    for (int i = 1; i <= 32; ++i) {
        std::array<double, 16> feat{};
        feat[0] = 1.0;
        feat[1] = (double)i;
        feat[2] = std::sqrt((double)i);
        X.push_back(feat);
        y.push_back(2.0 + 0.5 * (double)i + 0.3 * std::sqrt((double)i));
    }
    CHECK(cm.fit(X, y));
    for (int f = 0; f < 16; ++f) CHECK(cm.weights[(size_t)f] >= 0.0);
    const double pred = cm.predict_ms(X[15]);
    CHECK(std::fabs(pred - y[15]) < 0.25);

    rad::spec::NonNegRidgeCostModel::ResidualCell cell;
    for (int i = 0; i < 10; ++i) cell.observe(1.4 * pred, pred);
    CHECK(cell.factor() > 1.2 && cell.factor() <= 2.0);
    CHECK(!rad::spec::build_cow_calibration_corners(8, 7).empty());
}

TEST(wave3_dflash_q8_lattice_bitonic) {
    Rng rng;
    constexpr int V = 128, R = 64, K = 16, STEPS = 6;
    std::vector<float> pred_f(V * R), succ_f(V * R);
    for (auto& x : pred_f) x = rng.next_f();
    for (auto& x : succ_f) x = rng.next_f();

    rad::dflash_opt::Q8Codebook pq, sq;
    CHECK(pq.pack(pred_f.data(), V, R));
    CHECK(sq.pack(succ_f.data(), V, R));
    CHECK(rad::dflash_opt::use_parallel_edge_lattice(4, 7, false));
    CHECK(!rad::dflash_opt::use_parallel_edge_lattice(8, 7, false));

    /* Verify parallel lattice selector matches direct greedy walk bit-for-bit. */
    std::vector<int32_t> cand(STEPS * K);
    std::vector<float> unary(STEPS * K);
    for (int i = 0; i < STEPS * K; ++i) {
        cand[(size_t)i] = (int32_t)(rng.next_u32() % V);
        unary[(size_t)i] = rng.next_f() * 3.0f;
    }
    int32_t out_lat[STEPS] = {};
    rad::dflash_opt::parallel_lattice_select(pq, sq, cand.data(), unary.data(), 5, STEPS, K, out_lat);
    int32_t prev = 5;
    for (int l = 0; l < STEPS; ++l) {
        std::vector<float> prow(R);
        for (int g = 0; g < pq.n_groups; ++g) {
            const float sc = rad::dflash_opt::f16_to_f32(pq.scales[(size_t)prev * pq.n_groups + g]);
            for (int i = 0; i < 32; ++i) prow[(size_t)(g * 32 + i)] = sc * (float)pq.qs[(size_t)prev * R + g * 32 + i];
        }
        int best = 0;
        float bs = -1e30f;
        for (int c = 0; c < K; ++c) {
            const float s = unary[(size_t)(l * K + c)] + sq.dot_row(cand[(size_t)(l * K + c)], prow.data());
            if (s > bs) { bs = s; best = c; }
        }
        CHECK(out_lat[l] == cand[(size_t)(l * K + best)]);
        prev = out_lat[l];
    }

    /* Verify 5-exchange bitonic warp merge of two descending top-16 lists. */
    std::array<uint64_t, 16> a{}, b{}, merged{};
    std::vector<uint64_t> all;
    for (int i = 0; i < 16; ++i) {
        a[(size_t)i] = rad::dflash_opt::pack_cand_key(20.0f - (float)i * 1.1f, i * 2);
        b[(size_t)i] = rad::dflash_opt::pack_cand_key(19.5f - (float)i * 1.3f, i * 2 + 1);
        all.push_back(a[(size_t)i]);
        all.push_back(b[(size_t)i]);
    }
    std::sort(all.begin(), all.end(), std::greater<uint64_t>());
    rad::dflash_opt::bitonic_merge_top16_tp2(a, b, merged);
    for (int i = 0; i < 16; ++i) CHECK(merged[(size_t)i] == all[(size_t)i]);
}

TEST(wave3_k8v4_fp_and_short_conv) {
    Rng rng;
    constexpr int D = 256;
    float k_in[D], v_in[D], k_out[D], v_out[D];
    for (int i = 0; i < D; ++i) {
        k_in[i] = rng.next_f() * 3.0f;
        v_in[i] = rng.next_f() * 2.0f;
    }
    uint8_t k_codes[D], k_sc[D / 128], v_nib[D / 2], v_sc[D / 16];
    rad::kv_k8v4_fp::pack_key_fp8_g128(k_in, D, k_codes, k_sc);
    rad::kv_k8v4_fp::unpack_key_fp8_g128(k_codes, k_sc, D, k_out);
    rad::kv_k8v4_fp::pack_val_fp4_g16(v_in, D, v_nib, v_sc);
    rad::kv_k8v4_fp::unpack_val_fp4_g16(v_nib, v_sc, D, v_out);

    CHECK(rad::kv_k8v4_fp::row_bytes(256) == 258 + 144); /* 402 B vs 512 B FP8 -> 21.5% smaller */
    double ke = 0, kr = 0, ve = 0, vr = 0;
    for (int i = 0; i < D; ++i) {
        ke += (k_out[i] - k_in[i]) * (k_out[i] - k_in[i]); kr += k_in[i] * k_in[i];
        ve += (v_out[i] - v_in[i]) * (v_out[i] - v_in[i]); vr += v_in[i] * v_in[i];
    }
    CHECK(std::sqrt(ke / kr) < 0.04);  /* tight FP8 key accuracy */
    CHECK(std::sqrt(ve / vr) < 0.16);  /* clean NVFP4 G16 value accuracy */

    /* Fused short-conv + Block-AttnRes */
    const float st_in[3] = { 1.0f, 2.0f, 3.0f };
    const float w[4] = { 0.1f, 0.2f, 0.3f, 0.4f };
    const float hist[2] = { 10.0f, 20.0f };
    const float aw[3] = { 0.2f, 0.3f, 0.5f };
    float st_out[3], p_out, y_out;
    rad::short_conv_res::fused_short_conv_attn_res_elem(4.0f, st_in, w, 0.5f, 1.0f, hist, aw, 2,
                                                        st_out, &p_out, &y_out);
    /* conv = 0.1+0.4+0.9+1.6+0.5 = 3.5; p_out = 4.5; y_out = 0.2*10 + 0.3*20 + 0.5*4.5 = 10.25 */
    CHECK(std::fabs(p_out - 4.5f) < 1e-5f);
    CHECK(std::fabs(y_out - 10.25f) < 1e-5f);
    CHECK(st_out[0] == 2.0f && st_out[1] == 3.0f && st_out[2] == 4.0f);
}

TEST(wave3_responses_store_and_call_graph) {
    /* Strict call-graph normalization: out-of-order outputs canonically reordered, orphans rejected. */
    std::vector<rad::server::ResponseItem> items = {
        { "function_call", "assistant", "c1", "f1", "{}" },
        { "function_call", "assistant", "c2", "f2", "{}" },
        { "function_call_output", "", "c2", "", "res2" },
        { "function_call_output", "", "c1", "", "res1" },
    };
    std::vector<rad::server::ResponseItem> norm;
    CHECK(rad::server::normalize_call_graph(items, norm));
    CHECK(norm.size() == 4);
    CHECK(norm[2].call_id == "c1" && norm[3].call_id == "c2");

    std::vector<rad::server::ResponseItem> bad = {
        { "function_call_output", "", "orphan", "", "x" }
    };
    std::string err;
    CHECK(!rad::server::normalize_call_graph(bad, norm, &err));

    /* Shared-parent DAG + refcounted byte accounting + preserve_thinking inheritance. */
    rad::server::OpenAIResponsesStore store(16, 1024 * 1024);
    CHECK(store.put("resp_1", "", "m", "{\"id\":\"resp_1\"}",
                    { { "message", "user", "", "", std::string(500, 'a') } }, /*preserve_thinking=*/1));
    const size_t b1 = store.total_bytes();
    CHECK(store.put("resp_2", "resp_1", "m", "{\"id\":\"resp_2\"}",
                    { { "message", "user", "", "", "hi" } }, /*omitted -> inherit=*/-1));
    const size_t b2 = store.total_bytes();
    /* Shared 500-byte ancestor must NOT be double-counted! */
    CHECK(b2 - b1 < 300);

    bool eff = false, changed = false;
    CHECK(store.resolve_thinking_flag("resp_2", -1, &eff, &changed) && eff && !changed);
    CHECK(store.resolve_thinking_flag("resp_2", 0, &eff, &changed) && !eff && changed);

    std::vector<rad::server::ResponseItem> flat;
    CHECK(store.get_full_items("resp_2", flat) && flat.size() == 2);
    CHECK(store.erase("resp_1") && store.get_full_items("resp_2", flat) && flat.size() == 2);
}

TEST(wave3_nf4_ple_and_graph_patch) {
    rad::nf4_ple::Nf4Bf16Lut lut;
    lut.build(0.75);
    const uint8_t packed[8] = { 0x10, 0x32, 0x54, 0x76, 0x98, 0xBA, 0xDC, 0xFE };
    uint16_t dst[16] = {};
    lut.decode_group16(packed, 56, dst);
    for (int i = 0; i < 16; ++i) CHECK(dst[i] == lut.tbl[56][i]);

    rad::nf4_ple::NgramOverrideMeta m1{ 10000000, 256, 4, 2, 0xABCDEF123456ull };
    rad::nf4_ple::NgramOverrideMeta m2{ 10000000, 256, 4, 1, 0xABCDEF123456ull };
    CHECK(m1.matches_model(m2));

    /* Graph patch site dedup + memset guard */
    CHECK(!rad::graph_patch::node_safe_to_toggle_enabled(rad::graph_patch::PatchNodeKind::Memset));
    CHECK(rad::graph_patch::node_safe_to_toggle_enabled(rad::graph_patch::PatchNodeKind::Kernel));
    rad::graph_patch::ContextBucketSite site;
    int applied = 0;
    auto prof_fn = [](int b) {
        return rad::graph_patch::OpGraphProfile{ b < 2 ? 4096 : rad::graph_patch::kContextBuckets[b], 1, 16, 0 };
    };
    CHECK(site.ensure_bucket(1500, prof_fn, [&](auto) { ++applied; }));
    CHECK(!site.ensure_bucket(3000, prof_fn, [&](auto) { ++applied; })); /* same profile -> deduped! */
    CHECK(site.ensure_bucket(10000, prof_fn, [&](auto) { ++applied; }));
    CHECK(applied == 2 && site.skipped_dedup_patches == 1);
    rad::graph_patch::SlotPatchSite slot;
    CHECK(slot.next_write_slot() == 1 && slot.commit_swap() == 1 && slot.next_write_slot() == 0);
}

TEST(wave3_ctxpool_adp2_replay_cost_csf_mhc) {
    /* UnifiedContextPool min-copy compaction */
    rad::ctxpool::UnifiedContextPool pool(1024);
    size_t o1 = 0, o2 = 0, o3 = 0;
    CHECK(pool.alloc(1, 256, &o1) && pool.alloc(2, 256, &o2) && pool.alloc(3, 256, &o3));
    CHECK(pool.free(1)); /* hole [0, 256) + tail [768, 1024) = 512 free, max contiguous = 256 */
    CHECK(!pool.alloc(4, 512, &o1));
    CHECK(pool.projected_feasible(512));
    auto moves = pool.compact_for(512);
    CHECK(moves.size() == 2 && pool.alloc(4, 512, &o1) && o1 == 512);

    /* PressureTurnFairness & bounded-bypass FIFO + direct-to-sample */
    rad::ctxpool::PressureTurnFairness pt;
    pt.grant_turn(42, 500000000ull);
    CHECK(!pt.charge_committed_progress(42, 1000000000ull));
    CHECK(pt.charge_committed_progress(42, 600000000ull));
    std::vector<rad::ctxpool::WaitingReq> wq = {
        { 1, 100, 0, 0 },   /* exact prefix hit -> direct-to-sample */
        { 2, 900, 500, 2 }, /* too large & already bypassed == concurrency(2) -> FIFO barrier! */
        { 3, 100, 50, 0 },  /* blocked behind FIFO barrier */
    };
    auto dec = rad::ctxpool::select_bounded_bypass_admissions(wq, 500, 2);
    CHECK(dec.direct_to_sample.size() == 1 && dec.direct_to_sample[0] == 1);
    CHECK(dec.fifo_barrier_hit && dec.admitted_prefill.empty());

    /* ADP2 owner placement + (P, L) packing */
    const int owner = rad::adp2::choose_adp_owner_rank({
        { 0, 1000, 0, 10000 },
        { 1, 1200, 800, 10000 },  /* within 1.5x peak and higher prefix hit -> wins! */
    }, 500);
    CHECK(owner == 1);
    auto grp = rad::adp2::pack_adp2_batch({ { 1, 1, 4 }, { 2, 0, 2 }, { 3, 1, 3 }, { 4, 0, 5 } });
    CHECK(grp.global_P == 14 && grp.rank0_rows == 7 && grp.rank1_rows == 7 && grp.local_L == 7);
    CHECK(grp.ordered[0].owner_rank == 0 && grp.ordered[2].owner_rank == 1);

    /* Closed-form ReplaySSM fold matches sequential recurrence bit-close + triggers underflow fallback */
    Rng rng;
    constexpr int V = 8, K = 8, M = 5;
    std::vector<float> S_fast(V * K), S_seq(V * K), g(M * K), kh(M * K), dl(M * V);
    for (int i = 0; i < V * K; ++i) S_fast[i] = S_seq[i] = rng.next_f();
    for (int i = 0; i < M * K; ++i) { g[i] = 0.7f + 0.25f * std::fabs(rng.next_f()); kh[i] = rng.next_f(); }
    for (int i = 0; i < M * V; ++i) dl[i] = rng.next_f();
    CHECK(rad::replay_ssm::fold_ssm_transitions(S_fast.data(), V, K, M, g.data(), kh.data(), dl.data()));
    for (int t = 0; t < M; ++t)
        for (int v = 0; v < V; ++v)
            for (int k = 0; k < K; ++k)
                S_seq[(size_t)(v * K + k)] = S_seq[(size_t)(v * K + k)] * g[(size_t)(t * K + k)] +
                                             dl[(size_t)(t * V + v)] * kh[(size_t)(t * K + k)];
    for (int i = 0; i < V * K; ++i) CHECK(std::fabs(S_fast[i] - S_seq[i]) < 1e-4f);
    std::fill(g.begin(), g.end(), 1e-5f); /* 1e-25 < 1e-18 triggers exact sequential fallback */
    CHECK(!rad::replay_ssm::fold_ssm_transitions(S_fast.data(), V, K, M, g.data(), kh.data(), dl.data()));

    /* Quadratic-attention + Vision ContextMachineCostModel */
    rad::mem::ContextMachineCostModel ccm;
    CHECK(ccm.prefill_ns(100000, 2048) > ccm.prefill_ns(0, 2048));
    CHECK(ccm.restore_beats_prefill(rad::mem::TransferDir::H2D, 32ull * 1024 * 1024, 4, 0, 8192, 2, 256));

    /* CSF32 compressed NVFP4 scales + zero-decomp TP row slicing */
    std::vector<uint8_t> raw_sc(16 * 64);
    for (int r = 0; r < 16; ++r)
        for (int c = 0; c < 64; ++c)
            raw_sc[(size_t)(r * 64 + c)] = (uint8_t)((c == 7 || c == 51) ? 200 : (60 + (c % 12)));
    rad::csf32::Csf32ScalePlane csf;
    CHECK(csf.compress(raw_sc.data(), 16, 64));
    CHECK(csf.compressed_bytes() < raw_sc.size());
    auto sliced = csf.slice_rows(4, 12);
    CHECK(sliced.rows == 8);
    std::vector<uint8_t> dec_row(64);
    for (int r = 0; r < 8; ++r) {
        sliced.decompress_row(r, dec_row.data());
        for (int c = 0; c < 64; ++c) CHECK(dec_row[(size_t)c] == raw_sc[(size_t)((r + 4) * 64 + c)]);
    }

    /* Fused mhc_post_pre (with mean_tap) & mhc_post_mean_norm */
    constexpr int MD = 16;
    float r_in_buf[4][MD], r_out_buf[4][MD], br[MD], pre[MD], tap[MD], normed[MD], nw[MD];
    const float* rin[4] = { r_in_buf[0], r_in_buf[1], r_in_buf[2], r_in_buf[3] };
    float* rout[4] = { r_out_buf[0], r_out_buf[1], r_out_buf[2], r_out_buf[3] };
    for (int d = 0; d < MD; ++d) {
        br[d] = 0.5f; nw[d] = 1.0f;
        for (int s = 0; s < 4; ++s) r_in_buf[s][d] = (float)(s + 1);
    }
    const float Hres[4][4] = { {1,0,0,0}, {0,1,0,0}, {0,0,1,0}, {0,0,0,1} };
    const float Hpost[4] = { 1, 1, 1, 1 };
    const float Hpre[4] = { 0.25f, 0.25f, 0.25f, 0.25f };
    rad::mhc_fused::mhc_post_pre_fused(rin, br, Hres, Hpost, Hpre, MD, rout, pre, tap);
    for (int d = 0; d < MD; ++d) {
        CHECK(std::fabs(pre[d] - 3.0f) < 1e-4f);
        CHECK(std::fabs(tap[d] - 3.0f) < 1e-4f);
    }
    rad::mhc_fused::mhc_post_mean_norm_fused(rin, br, Hres, Hpost, nw, MD, 1e-6f, normed);
    for (int d = 0; d < MD; ++d) CHECK(std::fabs(normed[d] - 1.0f) < 1e-4f);
}

}  // namespace

RAD_TEST_MAIN()
