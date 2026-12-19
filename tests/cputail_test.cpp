/* cputail_test.cpp -- the CPU tail's worker pool (core/runtime/cputail.cpp) on the host: mailboxes
 * laid out as the post kernel writes them, answered by the real workers, every tail row against a
 * scalar reference of the arithmetic (gate_up per 128-block, bf16, silu x up, bf16, FWHT128, int8 a
 * 128-block, down, bf16). The pool sums its blocks in another order, so a bf16 rounding or an int8
 * code can differ at a tie: the rows agree to a relative L2 bound, not bit for bit. */
#include "rad_test.h"
#include "rad_internal.h"
#include "rad_plugin.h"
#include "../core/runtime/cputail_state.h"

#include <algorithm>
#include <chrono>
#include <climits>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <linux/futex.h>
#include <memory>
#include <set>
#include <sys/syscall.h>
#include <thread>
#include <unistd.h>
#include <vector>

using namespace rad;

namespace {

uint64_t g_seed = 0x2545F4914F6CDD1Dull;
uint32_t rnd() {
    g_seed = g_seed * 6364136223846793005ull + 1442695040888963407ull;
    return (uint32_t)(g_seed >> 33);
}
int8_t code() { return (int8_t)((int)(rnd() % 255u) - 127); }
float bfr(float f) { return rad_bf16_to_f32(rad_f32_to_bf16(f)); }

bool have_vnni() { return ct_isa() > 0; }

/* One expert's slice on a rank: gate_up [2 * fc, E] and down [E, fc], int8 codes with a bf16
 * scale per row and 128 of K. */
struct Expert {
    int64_t fc = 0, E = 0;
    std::vector<int8_t>   gu, dn;
    std::vector<uint16_t> gus, dns;
};
Expert make_expert(int64_t fc, int64_t E) {
    Expert x;
    x.fc = fc; x.E = E;
    x.gu.resize((size_t)(2 * fc * E));
    x.dn.resize((size_t)(E * fc));
    x.gus.resize((size_t)(2 * fc * (E / 128)));
    x.dns.resize((size_t)(E * (fc / 128)));
    for (auto& c : x.gu) c = code();
    for (auto& c : x.dn) c = code();
    for (auto& s : x.gus) s = rad_f32_to_bf16(0.0005f + 0.001f * (float)(rnd() % 1000u) / 1000.0f);
    for (auto& s : x.dns) s = rad_f32_to_bf16(0.0005f + 0.001f * (float)(rnd() % 1000u) / 1000.0f);
    return x;
}

/* The tail's arithmetic for one row of activation codes `a` (E int8, scales `as` a group of ag). */
void ref_row(const Expert& x, const int8_t* a, const float* as, int ag, float* out) {
    const int64_t E = x.E, fc = x.fc, nb = E / 128, nbk = fc / 128;
    std::vector<float> g((size_t)(2 * fc));
    for (int64_t n = 0; n < 2 * fc; ++n) {
        float acc = 0.f;
        for (int64_t b = 0; b < nb; ++b) {
            int32_t s = 0;
            for (int i = 0; i < 128; ++i)
                s += (int32_t)a[b * 128 + i] * (int32_t)x.gu[(size_t)(n * E + b * 128 + i)];
            acc += (float)s * (as[b * 128 / ag] * rad_bf16_to_f32(x.gus[(size_t)(n * nb + b)]));
        }
        g[(size_t)n] = bfr(acc);
    }
    std::vector<float> v((size_t)fc);
    for (int64_t i = 0; i < fc; ++i) {
        const float gt = g[(size_t)i], up = g[(size_t)(fc + i)];
        v[(size_t)i] = bfr(gt / (1.0f + std::exp(-gt)) * up);
    }
    std::vector<int8_t> q((size_t)fc);
    std::vector<float>  qs((size_t)nbk);
    for (int64_t b = 0; b < nbk; ++b) {
        float* p = v.data() + b * 128;
        for (int h = 1; h < 128; h <<= 1)
            for (int i = 0; i < 128; i += 2 * h)
                for (int j = i; j < i + h; ++j) {
                    const float l = p[j], r = p[j + h];
                    p[j] = l + r;
                    p[j + h] = l - r;
                }
        float amax = 0.f;
        for (int i = 0; i < 128; ++i) amax = std::max(amax, std::fabs(p[i]));
        const float sc = amax > 0.f ? amax * (1.0f / 127.0f) : 1.0f, inv = 1.0f / sc;
        for (int i = 0; i < 128; ++i) {
            const float c = std::min(127.f, std::max(-127.f, p[i] * inv));
            q[(size_t)(b * 128 + i)] = (int8_t)std::nearbyint(c);
        }
        qs[(size_t)b] = sc;
    }
    for (int64_t n = 0; n < E; ++n) {
        float acc = 0.f;
        for (int64_t b = 0; b < nbk; ++b) {
            int32_t s = 0;
            for (int i = 0; i < 128; ++i)
                s += (int32_t)q[(size_t)(b * 128 + i)] * (int32_t)x.dn[(size_t)(n * fc + b * 128 + i)];
            acc += (float)s * (qs[(size_t)b] * rad_bf16_to_f32(x.dns[(size_t)(n * nbk + b)]));
        }
        out[n] = bfr(acc);
    }
}

void futex_wake(std::atomic<uint32_t>* w) {
    syscall(SYS_futex, (uint32_t*)w, FUTEX_WAKE_PRIVATE, INT_MAX, nullptr, nullptr, 0);
}

/* A CtState as Ctx::ct_open lays it out, in ordinary host memory, and its workers. */
struct Pool {
    CtState x;
    std::unique_ptr<CtBox> box{ new CtBox() };
    alignas(64) uint32_t done[16] = {};
    std::vector<uint16_t> plane;
    CtStats st{};

    explicit Pool(int nthr) {
        x.rank = 0;
        x.nthr = nthr;
        x.box = box.get();
        x.done = done;
        plane.assign((size_t)kCtMaxSlots * kCtMaxEmbd, 0xFFFF);
        x.plane = plane.data();
        x.hst = &st;
        x.layers.resize(kCtMaxLayers);
        x.a_q.assign((size_t)kCtMaxRows * kCtMaxEmbd, 0);
        x.a_bias.assign((size_t)kCtMaxRows * (kCtMaxEmbd / 8), 0);
        x.a_sc.assign((size_t)kCtMaxRows * (kCtMaxEmbd / 128), 0.f);
        x.gbuf.assign((size_t)kCtMaxSlots * 2 * kCtMaxFf, 0.f);
        x.q_q.assign((size_t)kCtMaxSlots * kCtMaxFf, 0);
        x.q_bias.assign((size_t)kCtMaxSlots * (kCtMaxFf / 8), 0);
        x.q_sc.assign((size_t)kCtMaxSlots * (kCtMaxFf / 128), 0.f);
        x.last_log_ns = rad_mono_ns();
        x.eng_idle.store(0);   /* as after Ctx::ct_kick: thread 0 polls */
    }
    void start() {
        CtState* xs = &x;
        for (int i = 0; i < x.nthr; ++i) x.thr.emplace_back([xs, i] { ct_worker(*xs, i); });
    }
    void stop() {
        ct_stop_workers(x);
    }
    ~Pool() { stop(); }
    bool wait_done(uint32_t seq, int ms) {
        const auto t0 = std::chrono::steady_clock::now();
        while (__atomic_load_n(done, __ATOMIC_ACQUIRE) != seq)
            if (std::chrono::steady_clock::now() - t0 > std::chrono::milliseconds(ms)) return false;
        return true;
    }
};

/* One pass: `rows` tokens of top_k slots, the experts in `ex` taking the listed slots, laid out the
 * way the post kernel lays them out (each job's rows consecutive from row0, `slot` by row). */
struct Pass {
    int rows = 0, top_k = 0, a_group = 128;
    std::vector<int8_t> aq;     /* [rows][E] */
    std::vector<float>  as;     /* [rows][E / a_group] */
    struct Job { int ex; int cls; std::vector<int> slots; };
    std::vector<Job> jobs;
};

/* Posts the pass into the box under `seq`, waits for the pool, and checks every tail row. */
void run_pass(Pool& p, const Pass& ps, const std::vector<Expert>& ex, int layer, uint32_t seq,
              double* rel_out) {
    const int64_t E = ex[0].E;
    CtBox* b = p.box.get();
    int row = 0;
    b->n_jobs = (int32_t)ps.jobs.size();
    for (size_t j = 0; j < ps.jobs.size(); ++j) {
        const Pass::Job& jb = ps.jobs[j];
        const Expert& e = ex[(size_t)jb.ex];
        CtJob& o = b->jobs[j];
        o.gu = (uint64_t)(uintptr_t)e.gu.data();
        o.gus = (uint64_t)(uintptr_t)e.gus.data();
        o.dn = (uint64_t)(uintptr_t)e.dn.data();
        o.dns = (uint64_t)(uintptr_t)e.dns.data();
        o.cls = jb.cls; o.row0 = row; o.n = (int32_t)jb.slots.size(); o.pad = 0;
        for (int s : jb.slots) b->slot[row++] = s;
    }
    b->rows = ps.rows; b->top_k = ps.top_k; b->layer = layer;
    b->n_embd = (int32_t)E; b->a_group = ps.a_group; b->check = 0;
    std::memcpy(b->aq, ps.aq.data(), ps.aq.size());
    std::memcpy(b->as, ps.as.data(), ps.as.size() * sizeof(float));
    std::fill(p.plane.begin(), p.plane.end(), (uint16_t)0xFFFF);
    __atomic_store_n(&b->seq, seq, __ATOMIC_RELEASE);
    REQUIRE(p.wait_done(seq, 5000));

    const int nas = (int)(E / ps.a_group);
    double d2 = 0, r2 = 0;
    std::vector<float> want((size_t)E);
    row = 0;
    for (const Pass::Job& jb : ps.jobs)
        for (int s : jb.slots) {
            const int t = s / ps.top_k;
            ref_row(ex[(size_t)jb.ex], ps.aq.data() + (size_t)t * E, ps.as.data() + (size_t)t * nas,
                    ps.a_group, want.data());
            for (int64_t n = 0; n < E; ++n) {
                const double g = rad_bf16_to_f32(p.plane[(size_t)(row * E + n)]), w = want[(size_t)n];
                d2 += (g - w) * (g - w);
                r2 += w * w;
            }
            ++row;
        }
    /* Rows past the tail's are not written. */
    for (size_t i = (size_t)(row * E); i < (size_t)((row + 1) * E); ++i)
        CHECK_EQ(p.plane[i], (uint16_t)0xFFFF);
    *rel_out = r2 > 0 ? std::sqrt(d2 / r2) : 0.0;
}

Pass make_pass(int rows, int top_k, int64_t E, int a_group, int n_ex) {
    Pass ps;
    ps.rows = rows; ps.top_k = top_k; ps.a_group = a_group;
    ps.aq.resize((size_t)(rows * E));
    for (auto& c : ps.aq) c = code();
    ps.as.resize((size_t)(rows * (E / a_group)));
    for (auto& s : ps.as) s = 0.005f + 0.01f * (float)(rnd() % 1000u) / 1000.0f;
    /* Slot (t, j) to expert (t * 7 + j * 3) % n_ex, every expert that gets a slot one job. */
    std::vector<std::vector<int>> by((size_t)n_ex);
    for (int t = 0; t < rows; ++t)
        for (int j = 0; j < top_k; ++j) by[(size_t)((t * 7 + j * 3) % n_ex)].push_back(t * top_k + j);
    for (int e = 0; e < n_ex; ++e)
        if (!by[(size_t)e].empty()) ps.jobs.push_back({ e, e & 1, by[(size_t)e] });
    return ps;
}

}  // namespace

TEST(the_pool_answers_every_mailbox_with_the_tails_rows) {
    if (!have_vnni()) SKIP("the host has neither AVX-512 VNNI nor AVX-VNNI");
    /* Two parity classes of different widths (128 and 256 of an expert on this rank), 256 wide,
     * activation scales a group of 128 and of 256, from one token to the 16-token bound. */
    const int64_t E = 256;
    std::vector<Expert> ex;
    for (int e = 0; e < 6; ++e) ex.push_back(make_expert(e & 1 ? 256 : 128, E));
    Pool p(3);
    const int layer = 5;
    p.x.layers[(size_t)layer].wq[0] = 128;
    p.x.layers[(size_t)layer].wq[1] = 256;
    p.x.layers[(size_t)layer].wmax = 256;
    p.start();
    uint32_t seq = 0;
    struct Case { int rows, top_k, a_group; };
    for (const Case cs : { Case{ 1, 4, 128 }, Case{ 4, 4, 256 }, Case{ 16, 2, 128 },
                           Case{ 3, 6, 128 } }) {
        const Pass ps = make_pass(cs.rows, cs.top_k, E, cs.a_group, (int)ex.size());
        double rel = 1;
        run_pass(p, ps, ex, layer, ++seq, &rel);
        std::printf("  %d token(s) x top-%d, a_group %d: %zu jobs, rel l2 %.3e\n", cs.rows, cs.top_k,
                    cs.a_group, ps.jobs.size(), rel);
        CHECK(rel < 1e-2);
    }
    p.stop();   /* joined: thread 0's counters are settled */
    CHECK_EQ(p.x.n_layers, (uint64_t)seq);
}

TEST(an_idle_pool_sleeps_and_a_kick_wakes_it) {
    if (!have_vnni()) SKIP("the host has neither AVX-512 VNNI nor AVX-VNNI");
    const int64_t E = 128;
    std::vector<Expert> ex = { make_expert(128, E), make_expert(128, E) };
    Pool p(2);
    p.x.idle_ns = 2000000ull;   /* 2 ms */
    const int layer = 0;
    p.x.layers[0].wq[0] = p.x.layers[0].wq[1] = p.x.layers[0].wmax = 128;
    p.start();
    const Pass ps = make_pass(2, 2, E, 128, 2);
    double rel = 1;
    run_pass(p, ps, ex, layer, 1, &rel);
    CHECK(rel < 1e-2);
    /* The step loop's idle branch (Ctx::ct_idle): thread 0 blocks on its futex. */
    p.x.idle_since_ns.store(0);
    p.x.eng_idle.store(1);
    const auto t0 = std::chrono::steady_clock::now();
    while (!p.x.t0_sleeping.load() &&
           std::chrono::steady_clock::now() - t0 < std::chrono::seconds(3))
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    REQUIRE(p.x.t0_sleeping.load() == 1);
    /* A step is issued (Ctx::ct_kick), then its mailbox. */
    p.x.eng_idle.store(0);
    p.x.kick.fetch_add(1);
    futex_wake(&p.x.kick);
    const auto t1 = std::chrono::steady_clock::now();
    run_pass(p, ps, ex, layer, 2, &rel);
    const double ms =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t1).count();
    p.stop();   /* joined: thread 0's counters are settled */
    std::printf("  woke and answered in %.2f ms after %llu sleep(s)\n", ms,
                (unsigned long long)p.x.t0_sleeps);
    CHECK(rel < 1e-2);
    CHECK(p.x.t0_sleeps >= 1);
    CHECK(ms < 500.0);
}

TEST(ctbox_in_flight_gate_blocks_repost_until_late_worker_finishes) {
    /* Verify the CtCtl::in_flight protocol with a live worker pool (0-job mailboxes need no VNNI,
     * so this regression test runs on every host): after a merge timeout leaves `in_flight = 1`,
     * subsequent posts must be blocked without touching CtBox until the late worker publishes
     * `*done == ctl.ctr`, after which offloading resumes cleanly. */
    CHECK_EQ(ct_ctl_next_seq(0u), 1u);
    CHECK_EQ(ct_ctl_next_seq(0xFFFFFFFFu), 1u);

    Pool p(3);
    p.x.idle_ns = 1000000ull;   /* 1 ms */
    p.x.idle_since_ns.store(0);
    p.x.eng_idle.store(1);
    p.start();

    /* Case A: thread 0 is asleep on `kick` when mailbox 1 is posted and times out. */
    const auto sleep_t0 = std::chrono::steady_clock::now();
    while (!p.x.t0_sleeping.load() &&
           std::chrono::steady_clock::now() - sleep_t0 < std::chrono::seconds(3))
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    REQUIRE(p.x.t0_sleeping.load() == 1);
    /* Give thread 0 a short margin past `t0_sleeping = 1` to enter `futex_wait`. */
    std::this_thread::sleep_for(std::chrono::milliseconds(10));

    CtCtl ctl{};
    REQUIRE(ct_ctl_try_claim_box(&ctl, p.done));
    CtBox* b = p.box.get();
    b->n_jobs = 0; b->rows = 0; b->top_k = 1; b->layer = 7;
    b->n_embd = 128; b->a_group = 128; b->check = 0;
    const uint32_t s1 = ct_ctl_next_seq(ctl.ctr);
    ctl.ctr = s1;
    ctl.in_flight = 1u;
    __atomic_store_n(&b->seq, s1, __ATOMIC_RELEASE);

    /* Simulate a merge timeout before thread 0 wakes: `ctl.in_flight` stays 1. */
    CHECK(!p.wait_done(s1, 10));
    for (int attempt = 0; attempt < 10; ++attempt) {
        CHECK(!ct_ctl_try_claim_box(&ctl, p.done));
        CHECK_EQ(ctl.in_flight, 1u);
        CHECK_EQ(ctl.ctr, s1);
        CHECK_EQ(b->layer, 7);
    }

    /* Wake thread 0: it reads the intact mailbox 1 and publishes `*done = s1`. */
    p.x.eng_idle.store(0);
    p.x.kick.fetch_add(1);
    futex_wake(&p.x.kick);
    REQUIRE(p.wait_done(s1, 5000));

    /* Next post observes `*done == ctl.ctr`, clears `in_flight`, and posts mailbox 2. */
    REQUIRE(ct_ctl_try_claim_box(&ctl, p.done));
    CHECK_EQ(ctl.in_flight, 0u);
    b->layer = 8;
    const uint32_t s2 = ct_ctl_next_seq(ctl.ctr);
    ctl.ctr = s2;
    ctl.in_flight = 1u;
    __atomic_store_n(&b->seq, s2, __ATOMIC_RELEASE);
    REQUIRE(p.wait_done(s2, 5000));
    ctl.in_flight = 0u;   /* normal non-timeout merge clears in_flight */

    /* Case B: thread 0 is actively stalled mid-layer (stall_ms = 200) when merge times out. */
    p.x.stall_layer = 9;
    p.x.stall_after = 0;
    p.x.stall_ms = 200;
    p.x.stalled = false;
    REQUIRE(ct_ctl_try_claim_box(&ctl, p.done));
    b->layer = 9;
    const uint32_t s3 = ct_ctl_next_seq(ctl.ctr);
    ctl.ctr = s3;
    ctl.in_flight = 1u;
    __atomic_store_n(&b->seq, s3, __ATOMIC_RELEASE);

    CHECK(!p.wait_done(s3, 15));
    CHECK(!ct_ctl_try_claim_box(&ctl, p.done));
    CHECK_EQ(ctl.in_flight, 1u);
    CHECK_EQ(b->layer, 9);

    REQUIRE(p.wait_done(s3, 5000));
    REQUIRE(ct_ctl_try_claim_box(&ctl, p.done));
    CHECK_EQ(ctl.in_flight, 0u);
    b->layer = 10;
    const uint32_t s4 = ct_ctl_next_seq(ctl.ctr);
    ctl.ctr = s4;
    ctl.in_flight = 1u;
    __atomic_store_n(&b->seq, s4, __ATOMIC_RELEASE);
    REQUIRE(p.wait_done(s4, 5000));
    ctl.in_flight = 0u;

    /* Sticky `dead` permanently blocks claims even when `in_flight == 0`. */
    ctl.dead = 1u;
    CHECK(!ct_ctl_try_claim_box(&ctl, p.done));

    p.stop();
    CHECK_EQ(p.x.n_layers, 4ull);
}

TEST(timeout_repost_with_vnni_preserves_box_pointers_and_accuracy) {
    if (!have_vnni()) SKIP("the host has neither AVX-512 VNNI nor AVX-VNNI");
    const int64_t E = 128;
    std::vector<Expert> ex = { make_expert(128, E), make_expert(128, E) };
    Pool p(3);
    p.x.layers[0].wq[0] = p.x.layers[0].wq[1] = p.x.layers[0].wmax = 128;
    p.x.stall_layer = 0;
    p.x.stall_after = 0;
    p.x.stall_ms = 200;
    p.start();

    CtCtl ctl{};
    const Pass ps1 = make_pass(2, 2, E, 128, 2);
    REQUIRE(ct_ctl_try_claim_box(&ctl, p.done));
    CtBox* b = p.box.get();
    int row = 0;
    b->n_jobs = (int32_t)ps1.jobs.size();
    for (size_t j = 0; j < ps1.jobs.size(); ++j) {
        const Pass::Job& jb = ps1.jobs[j];
        const Expert& e = ex[(size_t)jb.ex];
        CtJob& o = b->jobs[j];
        o.gu = (uint64_t)(uintptr_t)e.gu.data();
        o.gus = (uint64_t)(uintptr_t)e.gus.data();
        o.dn = (uint64_t)(uintptr_t)e.dn.data();
        o.dns = (uint64_t)(uintptr_t)e.dns.data();
        o.cls = jb.cls; o.row0 = row; o.n = (int32_t)jb.slots.size(); o.pad = 0;
        for (int s : jb.slots) b->slot[row++] = s;
    }
    b->rows = ps1.rows; b->top_k = ps1.top_k; b->layer = 0;
    b->n_embd = (int32_t)E; b->a_group = ps1.a_group; b->check = 0;
    std::memcpy(b->aq, ps1.aq.data(), ps1.aq.size());
    std::memcpy(b->as, ps1.as.data(), ps1.as.size() * sizeof(float));
    ctl.ctr = ct_ctl_next_seq(ctl.ctr);
    ctl.in_flight = 1u;
    __atomic_store_n(&b->seq, ctl.ctr, __ATOMIC_RELEASE);

    /* Timeout while worker is mid-stall: reposts are blocked, keeping weight pointers intact. */
    CHECK(!p.wait_done(ctl.ctr, 15));
    CHECK(!ct_ctl_try_claim_box(&ctl, p.done));
    REQUIRE(p.wait_done(ctl.ctr, 5000));

    /* Next layer claims cleanly and matches scalar reference. */
    REQUIRE(ct_ctl_try_claim_box(&ctl, p.done));
    const Pass ps2 = make_pass(2, 2, E, 128, 2);
    double rel = 1.0;
    run_pass(p, ps2, ex, 0, ct_ctl_next_seq(ctl.ctr), &rel);
    CHECK(rel < 1e-2);
    p.stop();
}

TEST(dead_state_is_isolated_per_engine_group) {
    int eng_a = 0, eng_b = 0;
    CtStats st_a0{}, st_a1{}, st_b0{};
    CtState a0, a1, b0;
    a0.rank = 0; a0.hst = &st_a0; a0.group_key = &eng_a; a0.group_dead = ct_group_dead_acquire(&eng_a);
    a1.rank = 1; a1.hst = &st_a1; a1.group_key = &eng_a; a1.group_dead = ct_group_dead_acquire(&eng_a);
    b0.rank = 0; b0.hst = &st_b0; b0.group_key = &eng_b; b0.group_dead = ct_group_dead_acquire(&eng_b);

    CHECK(a0.group_dead.get() == a1.group_dead.get());
    CHECK(a0.group_dead.get() != b0.group_dead.get());

    /* Rank 0 of engine A dies: rank 1 of engine A follows, while engine B stays alive. */
    st_a0.timeouts = 3;
    st_a0.dead = 1;
    CHECK(!ct_poll_dead(a0));
    CHECK(a0.dead_told);
    CHECK_EQ(a0.group_dead->load(), 1);

    CHECK(ct_poll_dead(a1));
    CHECK(a1.dead_told);
    CHECK(!ct_poll_dead(a1));   /* fires only once */

    CHECK(!ct_poll_dead(b0));
    CHECK(!b0.dead_told);
    CHECK_EQ(b0.group_dead->load(), 0);

    /* After engine A closes all ranks, reusing the same key address starts clean (not poisoned). */
    ct_group_dead_release(a0.group_key, a0.group_dead);
    ct_group_dead_release(a1.group_key, a1.group_dead);
    auto fresh_a = ct_group_dead_acquire(&eng_a);
    CHECK_EQ(fresh_a->load(), 0);
    ct_group_dead_release(&eng_a, fresh_a);
    ct_group_dead_release(b0.group_key, b0.group_dead);

    /* Null key creates strictly private dead flags. */
    auto p0 = ct_group_dead_acquire(nullptr);
    auto p1 = ct_group_dead_acquire(nullptr);
    CHECK(p0.get() != p1.get());
    p0->store(1);
    CHECK_EQ(p1->load(), 0);
}

TEST(worker_cpu_affinity_handles_nthr_over_8_without_negatives_or_collisions) {
    /* Default CCD-top placement preserved for nthr <= 8. */
    for (int id = 0; id < 7; ++id) {
        CHECK_EQ(ct_worker_cpu(0, 7, id, -1, 32), 1 + id);
        CHECK_EQ(ct_worker_cpu(1, 7, id, -1, 32), 9 + id);
    }
    for (int id = 0; id < 8; ++id) {
        CHECK_EQ(ct_worker_cpu(0, 8, id, -1, 32), id);
        CHECK_EQ(ct_worker_cpu(1, 8, id, -1, 32), 8 + id);
    }

    /* nthr > 8: never negative and strictly disjoint across ranks. */
    for (int nthr : { 9, 12, 16, 32 }) {
        std::set<int> seen;
        for (int rank = 0; rank < 4; ++rank) {
            for (int id = 0; id < nthr; ++id) {
                const int cpu = ct_worker_cpu(rank, nthr, id, -1, 256);
                CHECK(cpu >= 0);
                CHECK(cpu < 256);
                CHECK(seen.insert(cpu).second);
            }
        }
    }

    /* Beyond online CPU count: leave unpinned (-1) rather than colliding or passing invalid CPU. */
    CHECK_EQ(ct_worker_cpu(1, 12, 0, -1, 16), 12);
    CHECK_EQ(ct_worker_cpu(1, 12, 3, -1, 16), 15);
    CHECK_EQ(ct_worker_cpu(1, 12, 4, -1, 16), -1);

    /* Explicit RADIANCE_CPU_TAIL_CPU0 base, invalid args, and overflow guard. */
    CHECK_EQ(ct_worker_cpu(0, 12, 0, 4, 64), 4);
    CHECK_EQ(ct_worker_cpu(1, 12, 0, 4, 64), 16);
    CHECK_EQ(ct_worker_cpu(-1, 7, 0, -1, 32), -1);
    CHECK_EQ(ct_worker_cpu(0, 0, 0, -1, 32), -1);
    CHECK_EQ(ct_worker_cpu(0, 7, 7, -1, 32), -1);
    CHECK_EQ(ct_worker_cpu(1, 8, 0, INT_MAX, 32), -1);
}

TEST(cpulist_parses_ranges_and_hybrid_pinning_maps_ranks_in_order) {
    const std::vector<int> e = ct_parse_cpulist("8-23\n");
    CHECK_EQ((int)e.size(), 16);
    CHECK_EQ(e.front(), 8);
    CHECK_EQ(e.back(), 23);
    const std::vector<int> m = ct_parse_cpulist("0-1,4,6-7");
    CHECK_EQ((int)m.size(), 5);
    CHECK_EQ(m[2], 4);
    CHECK_EQ(m[4], 7);
    CHECK(ct_parse_cpulist("").empty());
    CHECK(ct_parse_cpulist("x").empty());
    for (int id = 0; id < 7; ++id) {
        CHECK_EQ(ct_worker_cpu_list(e, 0, 7, id), 8 + id);
        CHECK_EQ(ct_worker_cpu_list(e, 1, 7, id), 15 + id);
    }
    CHECK_EQ(ct_worker_cpu_list(e, 2, 7, 2), -1);   /* past the list: unpinned */
    CHECK_EQ(ct_worker_cpu_list(e, 0, 7, 7), -1);   /* id out of range */
}

TEST(watchdog_ticks_scales_with_device_wall_clock_rate) {
    unsigned long long khz = 0;
    /* 100 MHz (RDNA 3/4): 2000 ms = 200,000,000 ticks. */
    CHECK_EQ(ct_watchdog_ticks(2000, 100000, &khz), 200000000ull);
    CHECK_EQ(khz, 100000ull);
    /* 25 MHz (CDNA / Vega): 2000 ms = 50,000,000 ticks (not 4x too slow). */
    CHECK_EQ(ct_watchdog_ticks(2000, 25000, &khz), 50000000ull);
    CHECK_EQ(khz, 25000ull);
    /* Invalid wall_khz falls back safely to 100000 kHz. */
    CHECK_EQ(ct_watchdog_ticks(1500, 0, &khz), 150000000ull);
    CHECK_EQ(khz, 100000ull);
    CHECK_EQ(ct_watchdog_ticks(1500, -5, &khz), 150000000ull);
    CHECK_EQ(khz, 100000ull);
    /* watchdog_ms clamps to [1, 5000]. */
    CHECK_EQ(ct_watchdog_ticks(0, 25000, &khz), 25000ull);
    CHECK_EQ(ct_watchdog_ticks(99999, 25000, &khz), 125000000ull);
}

TEST(shutdown_wakes_sleeping_helpers_without_one_second_stall) {
    /* Wait until thread 0 and all helper threads are blocked in futex_wait, then verify
     * ct_stop_workers() wakes every thread promptly instead of stalling for the 1 s timeout. */
    for (int iter = 0; iter < 5; ++iter) {
        Pool p(4);
        p.x.idle_ns = 1000000ull;   /* 1 ms */
        p.x.idle_since_ns.store(0);
        p.x.eng_idle.store(1);
        p.start();
        const auto wait_t0 = std::chrono::steady_clock::now();
        while ((p.x.t0_sleeping.load() == 0 || p.x.sleepers.load() < 3) &&
               std::chrono::steady_clock::now() - wait_t0 < std::chrono::seconds(3))
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        REQUIRE(p.x.t0_sleeping.load() == 1);
        REQUIRE(p.x.sleepers.load() == 3);

        const auto stop_t0 = std::chrono::steady_clock::now();
        p.stop();
        const double ms = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - stop_t0).count();
        CHECK(ms < 200.0);
    }

    /* Rapid shutdowns right across the idle threshold to stress the futex-entry race window. */
    for (int iter = 0; iter < 10; ++iter) {
        Pool p(4);
        p.x.idle_ns = 1000000ull;   /* 1 ms */
        p.x.idle_since_ns.store(0);
        p.x.eng_idle.store(1);
        p.start();
        if (iter & 3) std::this_thread::sleep_for(std::chrono::milliseconds(iter & 3));
        const auto stop_t0 = std::chrono::steady_clock::now();
        p.stop();
        const double ms = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - stop_t0).count();
        CHECK(ms < 200.0);
    }
}

TEST(shutdown_during_stalled_layer_does_not_deadlock) {
    /* Stop while thread 0 is stalled between reading `box->seq` and publishing `x.go`: helpers
     * must stay alive through the layer's barriers (via `go_stop`, not `stop`) and then exit
     * cleanly once thread 0 completes the layer, never deadlocking at `barrier()`. */
    Pool p(4);
    p.x.stall_layer = 3;
    p.x.stall_after = 0;
    p.x.stall_ms = 120;
    p.start();

    CtBox* b = p.box.get();
    b->n_jobs = 0; b->rows = 0; b->top_k = 1; b->layer = 3;
    b->n_embd = 128; b->a_group = 128; b->check = 0;
    __atomic_store_n(&b->seq, 1u, __ATOMIC_RELEASE);

    /* Wait until thread 0 enters the stall before calling stop(). */
    std::this_thread::sleep_for(std::chrono::milliseconds(30));
    const auto stop_t0 = std::chrono::steady_clock::now();
    p.stop();
    const double ms = std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - stop_t0).count();
    CHECK_EQ(__atomic_load_n(p.done, __ATOMIC_ACQUIRE), 1u);
    CHECK_EQ(p.x.n_layers, 1ull);
    CHECK(ms < 2000.0);
}

/* Regression test: weights equal to int8_t(-128) (valid under libquant clamp=full) paired with
 * negative activations must not overflow 8-bit signed negation and flip the product sign. */
TEST(the_pool_handles_int8_min_weights_without_sign_flip) {
    if (!have_vnni()) SKIP("the host has neither AVX-512 VNNI nor AVX-VNNI");
    const int64_t E = 256;
    std::vector<Expert> ex = { make_expert(128, E), make_expert(128, E) };
    /* Populate gate_up and down weights heavily with -128 (0x80) and activations with negative codes. */
    for (Expert& e : ex) {
        for (size_t i = 0; i < e.gu.size(); ++i) e.gu[i] = (i % 3 == 0) ? (int8_t)-128 : code();
        for (size_t i = 0; i < e.dn.size(); ++i) e.dn[i] = (i % 3 == 0) ? (int8_t)-128 : code();
    }
    Pool p(2);
    const int layer = 2;
    p.x.layers[(size_t)layer].wq[0] = p.x.layers[(size_t)layer].wq[1] = p.x.layers[(size_t)layer].wmax = 128;
    p.start();
    Pass ps = make_pass(4, 2, E, 128, 2);
    for (size_t i = 0; i < ps.aq.size(); ++i)
        ps.aq[i] = (i % 2 == 0) ? (int8_t)-128 : (int8_t)-64;
    double rel = 1;
    run_pass(p, ps, ex, layer, 1, &rel);
    p.stop();
    std::printf("  int8(-128) weights + negative activations: rel l2 %.3e\n", rel);
    CHECK(rel < 1e-2);
}

TEST(ct_select_host_experts_prefers_lowest_multiplicity) {
    /* Experts 0..7: host flags and token counts. High-multiplicity experts (cnt=8, cnt=5)
     * should stay on the GPU when cap=3, while cnt=1 and the first cnt=2 go to the CPU. */
    const int32_t cnt[8]    = { 8, 5, 2, 1, 2, 1, 4, 3 };
    const uint8_t is_host[8] = { 1, 1, 1, 1, 1, 0, 1, 1 };
    uint8_t eff[8] = {};
    const int sel = ct_select_host_experts(cnt, is_host, 8, 3, eff);
    CHECK_EQ(sel, 3);
    /* Selected: expert 3 (cnt=1), expert 2 (cnt=2), expert 4 (cnt=2). Expert 5 is non-host. */
    CHECK_EQ(eff[0], 0);
    CHECK_EQ(eff[1], 0);
    CHECK_EQ(eff[2], 1);
    CHECK_EQ(eff[3], 1);
    CHECK_EQ(eff[4], 1);
    CHECK_EQ(eff[5], 0);
    CHECK_EQ(eff[6], 0);
    CHECK_EQ(eff[7], 0);

    /* Fast path: cap >= n_host selects all host experts with cnt > 0. */
    const int sel_all = ct_select_host_experts(cnt, is_host, 8, 16, eff);
    CHECK_EQ(sel_all, 7);
    CHECK_EQ(eff[5], 0);
    CHECK_EQ(eff[0], 1);

    /* cap = 0 selects none. */
    CHECK_EQ(ct_select_host_experts(cnt, is_host, 8, 0, eff), 0);
}

TEST(ct_split_controller_adapts_bus_share_per_regime) {
    CtSplitController ctrl;
    CHECK_EQ(ct_regime_for_rows(1), 0);
    CHECK_EQ(ct_regime_for_rows(4), 1);
    CHECK_EQ(ct_regime_for_rows(8), 2);
    CHECK_EQ(ct_regime_for_rows(16), 3);

    /* Simulate a quadratic cost curve with optimum at bus_share = 0.60 in regime 1 (starts 0.25). */
    auto sim_us = [](float s) {
        const double d = (double)s - 0.60;
        return 100.0 + 400.0 * d * d;
    };
    for (int step = 0; step < 300; ++step) {
        const float s = ctrl.bus_share(1);
        ctrl.observe(1, sim_us(s));
    }
    const float learned = ctrl.bus_share(1);
    std::printf("  CtSplitController regime 1 learned bus_share=%.2f (optimum 0.60)\n", learned);
    CHECK(learned >= 0.50f && learned <= 0.70f);
    /* Regime 0 was untouched. */
    CHECK(std::fabs(ctrl.bus_share(0) - 0.0f) < 1e-6f);
}

RAD_TEST_MAIN()
