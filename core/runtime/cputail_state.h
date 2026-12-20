/* cputail_state.h -- the CPU tail's host state, held by the Ctx (Ctx::ct_). See cputail.h. */
#pragma once
#include "cputail.h"
#include "cputail_balance.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <memory>
#include <string>
#include <thread>
#include <vector>

namespace rad {

/* Online dynamic PCIe-vs-CPU expert split controller:
 *   1. Closed-form bandwidth balance (Strata PcieAuto, pcie_share_rule.hpp):
 *        bus_share = clamp(round_0.05(link / (link + k(R) * R)), 0.10, ceiling)
 *      where `link` is PCIe H2D bandwidth (GB/s), `R` is observed CPU-tail bandwidth (GB/s),
 *      and `k(R)` ramps linearly from 0.8 (compute-bound pool <= 12 GB/s) to 1.85 (DRAM-contention
 *      pool >= 30 GB/s). Avoids the CPU-only latency bias of pure hill-climbing.
 *   2. Legacy 1-in-32 hill-climber (`observe(regime, layer_us)`), kept for direct step-time tests.
 *
 * `bus_share_[r]` in [0.0, 1.0] is the fraction of host-resident experts kept on the GPU
 * (transferred over PCIe, highest token multiplicity first) rather than offloaded to the
 * CPU tail. Published as Q16 (0..65536) into `done[1 + r]` so recorded HIP graphs read the
 * updated split without re-recording. */
class CtSplitController {
public:
    static constexpr int kRegimes = 4;
    static constexpr int kProbePeriod = 32;
    static constexpr int kProbeWindow = 4;
    static constexpr float kStep = 0.10f;
    static constexpr double kPcieCeilingDefault = 0.95;
    static constexpr double kPcieFastLinkMinGbps = 20.0;
    static constexpr double kPcieFastLinkRatio   = 0.75;

    CtSplitController() { reset(); }

    void reset() {
        /* Default priors: single-token decode sends all host experts to CPU (0.0);
         * larger batches gradually shift high-multiplicity experts to PCIe GPU. */
        const float init[kRegimes] = { 0.0f, 0.25f, 0.50f, 0.75f };
        for (int r = 0; r < kRegimes; ++r) {
            reg_[r] = Regime{};
            reg_[r].share = init[r];
        }
    }

    void configure_bw(double link_gbps, double ceiling = kPcieCeilingDefault,
                      bool k_rule = true, bool fast_link = false) {
        link_gbps_ = link_gbps > 0.0 ? link_gbps : 24.0;
        ceiling_   = std::clamp(ceiling, 0.10, 1.0);
        k_rule_    = k_rule;
        fast_link_ = fast_link;
    }

    /* Strata PcieAuto pool-rate contention factor k(R): 1.85 at R >= 30 GB/s (RAM-BW contention
     * with PCIe uploads), falling linearly to 0.8 at R <= 12 GB/s (compute-bound pool). */
    static double pcie_pool_k(double pool_gbps, bool k_rule = true) {
        if (!k_rule || pool_gbps >= 30.0) return 1.85;
        if (pool_gbps <= 12.0) return 0.8;
        return 0.8 + (pool_gbps - 12.0) / 18.0 * (1.85 - 0.8);
    }

    /* Closed-form PCIe share in [0.10, ceiling], rounded to 0.05 (or 1.0 under fast_link). */
    static double pcie_share_for(double link_gbps, double pool_gbps,
                                 double ceiling = kPcieCeilingDefault,
                                 bool k_rule = true, bool fast_link = false) {
        if (link_gbps <= 0.0) return 0.10;
        if (fast_link && link_gbps >= kPcieFastLinkMinGbps &&
            (pool_gbps <= 0.0 || link_gbps >= kPcieFastLinkRatio * pool_gbps))
            return 1.0;
        const double denom = link_gbps + pcie_pool_k(pool_gbps, k_rule) * std::max(0.0, pool_gbps);
        const double raw = denom > 0.0 ? (link_gbps / denom) : 0.10;
        return std::min(ceiling, std::max(0.10, std::round(raw * 20.0) / 20.0));
    }

    float bus_share(int regime) const {
        if (regime < 0 || regime >= kRegimes) return 0.0f;
        return reg_[regime].share;
    }

    double pool_gbps(int regime) const {
        if (regime < 0 || regime >= kRegimes) return 0.0;
        return reg_[regime].ema_gbps;
    }

    uint32_t share_q16(int regime) const {
        const float s = bus_share(regime);
        if (s <= 0.0f) return 0u;
        if (s >= 1.0f) return 65536u;
        return (uint32_t)(s * 65536.0f + 0.5f);
    }

    /* Observe one completed layer's expert payload bytes and wall time (microseconds) in `regime`,
     * updating the closed-form PcieAuto bus_share. Returns the updated Q16 bus_share. */
    uint32_t observe_bw(int regime, uint64_t layer_bytes, double layer_us) {
        if (regime < 0 || regime >= kRegimes || layer_bytes == 0 || layer_us <= 0.0)
            return share_q16(regime);
        Regime& g = reg_[regime];
        /* bytes / (us * 1e3) == GB/s (decimal 10^9 B/s, matching Strata's PCIe probe). */
        const double inst_gbps = (double)layer_bytes / (layer_us * 1e3);
        if (!(inst_gbps > 0.0) || !std::isfinite(inst_gbps)) return share_q16(regime);
        g.ema_gbps = (g.ema_gbps <= 0.0) ? inst_gbps : (0.85 * g.ema_gbps + 0.15 * inst_gbps);
        ++g.obs;
        g.share = (float)pcie_share_for(link_gbps_, g.ema_gbps, ceiling_, k_rule_, fast_link_);
        return share_q16(regime);
    }

    /* Observe one completed layer's wall time (microseconds) in `regime` (hill-climber mode).
     * Returns the updated Q16 bus_share for `regime`. */
    uint32_t observe(int regime, double layer_us) {
        if (regime < 0 || regime >= kRegimes || layer_us <= 0.0) return 0u;
        Regime& g = reg_[regime];
        ++g.obs;
        if (g.ema_us <= 0.0) {
            g.ema_us = layer_us;
            return share_q16(regime);
        }
        if (g.probing) {
            g.probe_sum_us += layer_us;
            ++g.probe_n;
            if (g.probe_n >= kProbeWindow) {
                const double probe_avg = g.probe_sum_us / (double)g.probe_n;
                if (probe_avg < g.base_us * 0.99) {
                    /* Probe improved latency: keep new share and keep stepping this way. */
                    g.ema_us = probe_avg;
                } else {
                    /* No improvement: revert and flip direction for next probe. */
                    g.share = g.saved_share;
                    g.dir = -g.dir;
                }
                g.probing = false;
                g.probe_n = 0;
                g.probe_sum_us = 0.0;
            }
            return share_q16(regime);
        }
        g.ema_us = 0.85 * g.ema_us + 0.15 * layer_us;
        if (g.obs % kProbePeriod == 0) {
            float cand = g.share + (float)g.dir * kStep;
            if (cand < 0.0f || cand > 1.0f) {
                g.dir = -g.dir;
                cand = g.share + (float)g.dir * kStep;
            }
            if (cand >= 0.0f && cand <= 1.0f && cand != g.share) {
                g.saved_share = g.share;
                g.base_us = g.ema_us;
                g.share = cand;
                g.probing = true;
                g.probe_n = 0;
                g.probe_sum_us = 0.0;
            }
        }
        return share_q16(regime);
    }

private:
    struct Regime {
        float    share = 0.0f;
        float    saved_share = 0.0f;
        double   ema_us = 0.0;
        double   ema_gbps = 0.0;
        double   base_us = 0.0;
        double   probe_sum_us = 0.0;
        uint64_t obs = 0;
        int      dir = 1;
        int      probe_n = 0;
        bool     probing = false;
    };
    double link_gbps_ = 24.0;
    double ceiling_   = kPcieCeilingDefault;
    bool   k_rule_    = true;
    bool   fast_link_ = false;
    Regime reg_[kRegimes];
};

/* Parse Linux cgroup v2 `cpu.max` ("<quota> <period>" or "max <period>") into effective whole
 * CPUs (rounded down), or 0 when unlimited / unparseable. */
inline int ct_parse_cgroup_cpu_max(const char* text) {
    if (!text) return 0;
    while (*text == ' ' || *text == '\t') ++text;
    if (text[0] == 'm' && text[1] == 'a' && text[2] == 'x') return 0;
    char* end1 = nullptr;
    const long long quota = std::strtoll(text, &end1, 10);
    if (!end1 || end1 == text || quota <= 0) return 0;
    char* end2 = nullptr;
    const long long period = std::strtoll(end1, &end2, 10);
    if (!end2 || end2 == end1 || period <= 0) return 0;
    const long long cpus = quota / period;
    return cpus > 0 ? (int)std::min<long long>(cpus, 1024) : 1;
}

/* Clamp a default worker count to the container's CPU quota minus 1 (leaving 1 core for the
 * main/AQL thread so spinning MWAITX workers never starve host dispatch, Strata 0.2.26). */
inline int ct_clamp_threads_for_quota(int dflt_thr, int quota_cpus) {
    if (quota_cpus <= 0) return std::max(1, dflt_thr);
    const int cap = std::max(1, quota_cpus - 1);
    return std::max(1, std::min(dflt_thr, cap));
}

/* A routed layer as the tail knows it: its class widths and whether its map is bound. */
struct CtLayer {
    std::vector<int32_t> slots;       /* the weight tables its four parts live in */
    int64_t wq[2] = { 0, 0 };
    int64_t wmax = 0;
    int     kind = 0;
    bool    bound = false;
    bool    seen = false;
};

struct CtState {
    int      rank = 0;
    int      nthr = 0;
    int      cap = kCtMaxJobs;
    int      check = 0;
    CtPools  pools{};
    /* Pinned host memory (same address on the card). */
    CtBox*    box = nullptr;
    uint32_t* done = nullptr;          /* its own 64-byte line */
    uint16_t* plane = nullptr;         /* [kCtMaxSlots][kCtMaxEmbd] bf16, by edn row */
    void**    maps = nullptr;          /* [kCtMaxLayers][kCtMaxNe][4]: table entry addresses */
    CtStats*  hst = nullptr;
    /* Device. */
    CtCtl*    ctl = nullptr;
    float*    fb = nullptr;            /* the merge fallback's gate_up rows */
    std::vector<CtLayer> layers;

    /* The workers. Thread 0 waits for the mailbox and lays out the work; all of them run it. */
    std::vector<std::thread> thr;
    bool     started = false;          /* workers spawned (at the first bound layer) */
    std::atomic<bool>        stop{ false };
    /* Set only by thread 0 right before bumping `go` on exit so helpers never deadlock at a
     * barrier during an in-flight layer and never sleep for the 1 s futex timeout on shutdown. */
    std::atomic<bool>        go_stop{ false };
    alignas(64) std::atomic<uint32_t> go{ 0 };
    /* Idle blocking: thread 0 polls the mailbox only while steps are being issued (Ctx::ct_kick);
     * past `idle_ns` without a step it sleeps on the `kick` futex, and the helpers past `idle_ns`
     * without work sleep on `go`'s. */
    alignas(64) std::atomic<uint32_t> kick{ 0 };
    std::atomic<int>      t0_sleeping{ 0 };
    /* Set by the step loop's idle branch (Ctx::ct_idle: nothing issued, everything collected, so no
     * mailbox can come), cleared by every step issued (Ctx::ct_kick). Thread 0 sleeps only after
     * the engine has been idle for idle_ns: a time since the last host event is no proof, because
     * the card can run queued work (a long prefill chunk) far past it. */
    std::atomic<int>      eng_idle{ 1 };
    std::atomic<uint64_t> idle_since_ns{ 0 };
    std::atomic<int>      sleepers{ 0 };
    std::atomic<uint64_t> last_go_ns{ 0 };
    uint64_t idle_ns = 50000000ull;
    /* RADIANCE_CPU_TAIL_TEST_STALL: one stall of rank 0's workers on this layer (default 2500 ms). */
    int      stall_layer = -1;
    uint64_t stall_after = 20000;
    int      stall_ms = 2500;
    bool     stalled = false;
    bool     dead_told = false;
    /* Shared per-engine dead flag across TP ranks of the same engine (keyed by Registry*), so one
     * engine's timeout switch-off disables its sibling ranks without poisoning unrelated engines. */
    const void* group_key = nullptr;
    std::shared_ptr<std::atomic<int>> group_dead;
    /* The merge's watchdog (wall-clock ticks) and device wall-clock rate in kHz (ticks per ms);
     * the events before the tail switches off and the events the host has reported. */
    unsigned long long wall_khz = 100000ull;
    unsigned long long limit = 200000000ull;
    int      max_timeouts = 3;
    unsigned long long told_timeouts = 0;
    /* Thread 0's futex sleeps, and those it left with a mailbox already waiting (a late wake). */
    uint64_t t0_sleeps = 0, t0_late = 0;
    alignas(64) std::atomic<uint64_t> bar{ 0 };
    struct alignas(64) PaddedItem {
        std::atomic<uint64_t> v{ 0 };
    };
    PaddedItem items[3] = {};
    uint64_t base[3] = { 0, 0, 0 };
    int      n_items[3] = { 0, 0, 0 };
    int      active_nthr = 1;
    uint64_t bar_base = 0;

    /* The layer being worked (written by thread 0 before `go`). */
    int      n_jobs = 0, rows = 0, top_k = 0, layer = 0, n_embd = 0, a_group = 128;
    int      kind = 0, relu2_round = 1, ue8m0 = 1;
    float    relu2_limit = 16.0f;
    int64_t  wq[2] = { 0, 0 }, wmax = 0;
    CtJob    jobs[kCtMaxJobs];
    int32_t  job_ti[kCtMaxJobs + 1];      /* first tail index of each job */
    int32_t  item0[3][kCtMaxJobs + 1];    /* first item of each job, per phase */
    int32_t  ti_tok[kCtMaxSlots], ti_row[kCtMaxSlots], ti_job[kCtMaxSlots];
    int      n_tail = 0;

    /* Scratch: the pass's activation rows prepared for VNNI (signed codes + per-lane 128*sum(a)
     * bias so unsigned-biased weights (w ^ 0x80) never overflow int8_t(-128)), the gate_up output,
     * and the down input. */
    std::vector<int8_t>   a_q;         /* [kCtMaxRows][kCtMaxEmbd] */
    std::vector<int32_t>  a_bias;      /* [kCtMaxRows][kCtMaxEmbd / 8] (16 lanes per 128-block) */
    std::vector<float>    a_sc;        /* [kCtMaxRows][kCtMaxEmbd / 128] */
    std::vector<float>    gbuf;        /* [kCtMaxSlots][2 * kCtMaxFf] */
    std::vector<int8_t>   q_q;         /* [kCtMaxSlots][kCtMaxFf] */
    std::vector<int32_t>  q_bias;      /* [kCtMaxSlots][kCtMaxFf / 8] */
    std::vector<float>    q_sc;        /* [kCtMaxSlots][kCtMaxFf / 128] */
    /* Pre-decoded & pre-scaled float activations for MXFP4 / MXFP8 AVX2 workers. */
    std::vector<float>    a_f32;       /* [kCtMaxRows][kCtMaxEmbd] */
    std::vector<float>    q_f32;       /* [kCtMaxSlots][kCtMaxFf] */

    /* Counters, thread 0's. */
    uint64_t n_layers = 0, n_jobs_tot = 0, n_rows_tot = 0, bytes_tot = 0;
    double   busy_us = 0;
    uint64_t last_log_ns = 0;
    bool     dynamic_split = false;
    CtSplitController split;
    CtHybridTuner     hybrid_tuner;
    uint64_t          last_expert_hint = 0;
    size_t            last_expert_hint_bytes = 0;
};

/* One worker of the pool (cputail.cpp): `id` 0 waits for the mailbox and lays out the layer, all
 * of them compute it; returns once `stop` is set. Ctx::ct_post starts them; tests drive the pool
 * on a state of their own. Needs ct_isa() > 0 for non-empty layers (rows > 0 or n_jobs > 0). */
void ct_worker(CtState& x, int id);

/* Stops and joins all workers in `x`, waking sleeping threads without waiting for idle timeouts. */
void ct_stop_workers(CtState& x);

/* CPU core to pin worker `id` of `rank` (`nthr` workers per rank) to, or -1 to leave unpinned.
 * `base >= 0` reflects RADIANCE_CPU_TAIL_CPU0; `ncpus > 0` is the host's online CPU count. */
int ct_worker_cpu(int rank, int nthr, int id, int base, int ncpus);

/* The kernels the workers run: 2 AVX-512 F/BW/VNNI, 1 AVX2 + FMA + AVX-VNNI (256-bit), 0 neither
 * (the tail stays off). RADIANCE_CPU_TAIL_ISA=avx2 or avx512 asks for one (0 if the host lacks it). */
int ct_isa();

/* "0-3,8,10-11" -> {0,1,2,3,8,10,11}; stops at the first malformed entry. */
std::vector<int> ct_parse_cpulist(const std::string& s);

/* Worker `id` of `rank` on `cpus` (a hybrid host's core list), or -1 past its end. */
int ct_worker_cpu_list(const std::vector<int>& cpus, int rank, int nthr, int id);

/* Converts watchdog milliseconds (clamped to [1, 5000]) and device wall-clock kHz (fallback 100000
 * when <= 0) into device wall-clock ticks, returning the effective kHz via `*eff_khz` if non-null. */
unsigned long long ct_watchdog_ticks(int watchdog_ms, int wall_khz,
                                     unsigned long long* eff_khz = nullptr);

/* Per-engine shared dead flag lifecycle and poll reconciliation (isolated per `key`, or private
 * when `key == nullptr`). `ct_poll_dead` returns true once when a sibling rank switched off first. */
std::shared_ptr<std::atomic<int>> ct_group_dead_acquire(const void* key);
void ct_group_dead_release(const void* key, std::shared_ptr<std::atomic<int>>& sp);
bool ct_poll_dead(CtState& x);

}  /* namespace rad */
