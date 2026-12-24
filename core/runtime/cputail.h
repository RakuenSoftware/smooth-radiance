/* cputail.h -- the CPU tail: routed experts that sit in the pinned host pool computed on the CPU at
 * decode, beside the card computing the VRAM-resident ones. Off unless RADIANCE_CPU_TAIL=1. It
 * serves MoeQ's int8 rotated experts (i8a8h for both projections, two parity classes), e.g. an
 * all-int8 Qwen3.8-Flash-Next or Qwen3.6-35B-A3B under expert_tiered; every other layer form stays on
 * the card. The workers start when the first layer of that form binds, so a process serving another
 * form never runs them. docs/CPU-TAIL.md has the measurements.
 *
 * Per routed layer and rank, for a pass of at most kCtMaxRows tokens (int8 rotated experts, i8a8h,
 * two parity classes, no protected experts):
 *
 *   Ctx::ct_post first brings the layer's weight tables up to the mover's residency (a host step
 *     of a recorded pass, kTapeCtTable), since a table is otherwise refreshed only at its GEMM's
 *     issue, after the post;
 *   ct_post (one block, after the scatter): finds every routed expert whose four table entries all
 *     point into the host pool, rewrites `sorted` and `eoff` in place so those experts' runs are
 *     empty and their rows sit past the live count (eoff[n]), and writes a mailbox in pinned host
 *     memory: the experts' weight pointers, their rows' slots, and the pass's activation rows. The
 *     mailbox number comes from a device counter, so the dispatch's arguments are the same at every
 *     play and the kernel is recorded into the pass's tape like any other.
 *   the card runs the grouped GEMMs over the VRAM experts only (their runs are what is left);
 *   a worker pool per rank (cputail.cpp) sees the number, computes gate_up -> silu*up -> FWHT128 ->
 *     int8 -> down for the tail rows with AVX-512 VNNI, writes bf16 rows to a pinned plane and the
 *     number to the done word;
 *   ct_merge (after the down GEMM): waits for the done word, copies the plane's rows into `edn`.
 * The gather that follows reads `sorted` and `edn`, both permuted consistently.
 *
 * RADIANCE_CPU_TAIL_CHECK=1: the card also computes the tail experts (nothing is permuted) and
 * ct_merge compares the CPU rows with the card's instead of copying them (by-value check).
 *
 * A late CPU never yields wrong rows, never corrupts a subsequent layer's mailbox, and never fails
 * a request: the merge waits for the CPU up to a watchdog (RADIANCE_CPU_TAIL_WATCHDOG_MS, default
 * 2000; the CPU normally needs ~0.35 ms), and past it the card recomputes the layer's CPU jobs itself
 * from the mailbox (one block a job, the same arithmetic as the CPU), so the step's output is
 * correct; the late CPU rows are never read. While that timed-out mailbox is still in flight on the
 * CPU workers (`ctl->in_flight == 1`), subsequent `ct_post` launches leave all experts on the card
 * without touching `CtBox` until `*done == ctl->ctr` is observed with acquire ordering. The wait is
 * bounded so a stuck worker cannot hold a kernel past the driver's lockup timeout. After
 * RADIANCE_CPU_TAIL_MAX_TIMEOUTS events (default 3) the merge sets the sticky `dead` word and
 * ct_post hands nothing more to the CPU for this engine (pure GPU path, in stream order, recorded
 * passes included; sibling TP ranks of the same engine follow via `ct_poll`, without poisoning
 * unrelated engines in the same process). The host logs a WARN per event and an ERR at the
 * switch-off (Ctx::ct_poll, from the step loop). RADIANCE_CPU_TAIL_TEST_STALL=<layer> makes rank 0's
 * workers sleep 2.5 s once on that layer (after RADIANCE_CPU_TAIL_TEST_STALL_AFTER layers, default
 * 20000) to prove the path.
 */
#pragma once
#include <cstdint>

namespace rad {

constexpr int kCtMaxRows  = 16;      /* tokens a pass */
constexpr int kCtMaxSlots = 256;     /* rows * top_k */
constexpr int kCtMaxNe    = 512;     /* experts a rank's layer */
constexpr int kCtMaxJobs  = 128;
constexpr int kCtMaxEmbd  = 4096;
constexpr int kCtMaxFf    = 4096;    /* widest class slice of an expert on a rank */
constexpr int kCtMaxPools = 64;
constexpr int kCtMaxLayers = 128;
/* The largest layer the merge's on-card fallback serves (its LDS tile); ct_post engages only
 * layers within it, so a timeout always has the fallback. */
constexpr int kCtFbEmbd = 2560;
constexpr int kCtFbFf   = 512;

constexpr int kCtKindI8         = 0;
constexpr int kCtKindMxFp4Relu2 = 1;
constexpr int kCtKindMxFp8Relu2 = 2;

struct CtPools {
    uint64_t lo[kCtMaxPools], hi[kCtMaxPools];
    int32_t  n;
};
struct CtJob {
    uint64_t gu, gus, dn, dns;      /* host addresses: codes [N, K] int8, scales [N, K/128] bf16 */
    int32_t  cls, row0, n, pad;     /* parity class; first `edn` row; rows */
};
/* The mailbox, pinned host memory; ct_post writes everything, then `seq`. */
struct CtBox {
    CtJob    jobs[kCtMaxJobs];
    int32_t  slot[kCtMaxSlots];     /* by edn row: the flat (token * top_k + j) slot */
    int32_t  n_jobs, rows, top_k, layer;
    int32_t  n_embd, a_group, check, kind;
    int32_t  wq0, wq1, wmax, relu2_round;
    float    relu2_limit;
    int32_t  ue8m0, pad4, pad5;
    CtPools  pools;                 /* populated once in ct_open; read by ct_post_k */
    alignas(64) int8_t aq[kCtMaxRows * kCtMaxEmbd];
    alignas(64) float  as[kCtMaxRows * kCtMaxEmbd / 32];
    alignas(64) uint32_t seq;
    uint32_t pad2[15];
};
/* The merge's counts (check mode compares instead of copying). */
struct CtStats {
    unsigned long long timeouts;
    unsigned long long checked_rows;
    double   sum_d2, sum_r2, max_abs;
    uint32_t dead;                  /* sticky: too many timeouts, the tail is off */
    int32_t  err_layer;             /* the layer the last timeout was at */
    uint32_t fallback_jobs;         /* the jobs the card recomputed at the last timeout */
    uint32_t pad;
    unsigned long long wait_ticks;  /* how long the last timed-out merge waited (wall clock) */
};
/* Device control words: the mailbox counter, the rows the merge copies, and the merge's counts. */
struct CtCtl {
    uint32_t ctr;
    int32_t  n_list;
    int32_t  list[kCtMaxSlots];
    CtStats  st;
    uint32_t dead;                  /* sticky, read by ct_post */
    int32_t  layer;                 /* the layer ct_post last ran for */
    uint32_t verdict_seq, verdict_ok;   /* the merge's block 0 tells the others */
    uint32_t in_flight;             /* 1 while mailbox `ctr` may still be in use by CPU workers */
    uint32_t pad_ctl;
};

#if defined(__HIPCC__) || defined(__CUDACC__)
#define RAD_CT_HD __host__ __device__
#else
#define RAD_CT_HD
#endif

RAD_CT_HD inline uint32_t ct_ctl_next_seq(uint32_t ctr) {
    const uint32_t s = ctr + 1u;
    return s == 0u ? 1u : s;
}

/* Batch-size regime for dynamic PCIe-vs-CPU expert split (4 buckets across 1..kCtMaxRows). */
RAD_CT_HD inline int ct_regime_for_rows(int rows) {
    if (rows <= 1) return 0;
    if (rows <= 4) return 1;
    if (rows <= 8) return 2;
    return 3;
}

/* Host-side reference of ct_post_k's token-multiplicity-aware host expert selection:
 * chooses up to `cap` host-resident experts with the LOWEST token multiplicity `cnt[e]`
 * (ties broken by expert index `e`), leaving high-multiplicity experts for the GPU where
 * one PCIe transfer amortizes across multiple tokens. Returns number of selected experts. */
inline int ct_select_host_experts(const int32_t* cnt, const uint8_t* is_host, int ne, int cap,
                                  uint8_t* out_eff) {
    int n_host = 0;
    int hist[kCtMaxRows + 1] = {};
    for (int e = 0; e < ne; ++e) {
        out_eff[e] = 0;
        if (!is_host[e] || cnt[e] <= 0) continue;
        ++n_host;
        const int c = cnt[e] < kCtMaxRows ? cnt[e] : kCtMaxRows;
        ++hist[c];
    }
    const int eff_cap = cap < 0 ? 0 : (cap > kCtMaxJobs ? kCtMaxJobs : cap);
    if (eff_cap == 0 || n_host == 0) return 0;
    if (n_host <= eff_cap) {
        for (int e = 0; e < ne; ++e)
            if (is_host[e] && cnt[e] > 0) out_eff[e] = 1;
        return n_host;
    }
    int cum = 0, cutoff = kCtMaxRows + 1, rem = 0;
    for (int b = 1; b <= kCtMaxRows; ++b) {
        if (cum + hist[b] > eff_cap) {
            cutoff = b;
            rem = eff_cap - cum;
            break;
        }
        cum += hist[b];
    }
    int selected = 0, cut_seen = 0;
    for (int e = 0; e < ne; ++e) {
        if (!is_host[e] || cnt[e] <= 0) continue;
        const int c = cnt[e] < kCtMaxRows ? cnt[e] : kCtMaxRows;
        if (c < cutoff) {
            out_eff[e] = 1;
            ++selected;
        } else if (c == cutoff && cut_seen < rem) {
            out_eff[e] = 1;
            ++cut_seen;
            ++selected;
        }
    }
    return selected;
}

/* Returns true if `ct_post` may claim `CtBox` for the next layer. Fast path (`in_flight == 0`)
 * touches only `ctl` with zero host-memory reads. After a merge timeout (`in_flight == 1`), it
 * checks `*done == ctl->ctr` with acquire ordering so `ct_post` never overwrites `CtBox` while
 * late CPU workers may still be reading it. */
RAD_CT_HD inline bool ct_ctl_try_claim_box(CtCtl* ctl, const uint32_t* done) {
#if defined(__HIP_DEVICE_COMPILE__)
    if (__hip_atomic_load(&ctl->dead, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) != 0)
        return false;
    if (__hip_atomic_load(&ctl->in_flight, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) != 0) {
        const uint32_t cur = ctl->ctr;
        if (__hip_atomic_load(done, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM) != cur)
            return false;
        __hip_atomic_store(&ctl->in_flight, 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
    }
    return true;
#elif defined(__CUDA_ARCH__)
    if (atomicAdd(&ctl->dead, 0u) != 0u) return false;
    if (atomicAdd(&ctl->in_flight, 0u) != 0u) {
        const uint32_t cur = ctl->ctr;
        const uint32_t d = atomicAdd_system(const_cast<uint32_t*>(done), 0u);
        __threadfence_system();
        if (d != cur) return false;
        atomicExch(&ctl->in_flight, 0u);
    }
    return true;
#elif defined(__SYCL_DEVICE_ONLY__)
    if (sycl::atomic_ref<uint32_t, sycl::memory_order::relaxed, sycl::memory_scope::device,
                         sycl::access::address_space::global_space>(ctl->dead).load() != 0u)
        return false;
    if (sycl::atomic_ref<uint32_t, sycl::memory_order::relaxed, sycl::memory_scope::device,
                         sycl::access::address_space::global_space>(ctl->in_flight).load() != 0u) {
        const uint32_t cur = ctl->ctr;
        const uint32_t d = sycl::atomic_ref<uint32_t, sycl::memory_order::acq_rel,
                                            sycl::memory_scope::system,
                                            sycl::access::address_space::global_space>(
                               *const_cast<uint32_t*>(done)).load(sycl::memory_order::acquire);
        if (d != cur) return false;
        sycl::atomic_ref<uint32_t, sycl::memory_order::relaxed, sycl::memory_scope::device,
                         sycl::access::address_space::global_space>(ctl->in_flight).store(0u);
    }
    return true;
#else
    if (__atomic_load_n(&ctl->dead, __ATOMIC_RELAXED) != 0)
        return false;
    if (__atomic_load_n(&ctl->in_flight, __ATOMIC_RELAXED) != 0) {
        const uint32_t cur = ctl->ctr;
        if (__atomic_load_n(done, __ATOMIC_ACQUIRE) != cur)
            return false;
        __atomic_store_n(&ctl->in_flight, 0u, __ATOMIC_RELAXED);
    }
    return true;
#endif
}

#undef RAD_CT_HD

}  /* namespace rad */

extern "C" int rad_ct_wall_clock_khz(int device);
extern "C" int rad_ct_post_launch(int32_t* eoff, int32_t* sorted, int32_t* inv, int T,
                                  int ne, void* const* map, const int8_t* aq,
                                  const float* as, int rows, int n_embd, int n_as, int top_k,
                                  int cap, int check, rad::CtBox* box, const uint32_t* done,
                                  rad::CtCtl* ctl, int layer, int wq0, int wq1, int wmax,
                                  int kind, float relu2_limit, int relu2_round, int ue8m0,
                                  void* stream);
extern "C" int rad_ct_merge_launch(rad::CtCtl* ctl, const uint32_t* done, const uint16_t* plane,
                                   uint16_t* edn, int n_embd, int check, rad::CtStats* host_st,
                                   const rad::CtBox* box, float* fb, unsigned long long limit,
                                   int max_timeouts, void* stream);
