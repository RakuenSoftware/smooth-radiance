/* r3dh_hc_persist.h -- ROCm-safe persistent 1-launch Hyper-Connection grid-barrier primitive
 * and startup wall_clock64() barrier-timeout self-probe (ported from Strata AMD_HIP.md /
 * 2026-10-12-hc-persist-gfx1030).
 *
 * Key ROCm safety invariant:
 *   Never rely on hipOccupancyMaxActiveBlocksPerMultiprocessor (ROCm 7.x under-reports on some
 *   cards and over-reports under HSA_CU_MASK, causing persistent grid barriers to deadlock).
 *   Instead, probe every decode token count T in [1..kMaxPersistT] once at startup with a
 *   50 ms wall_clock64() timeout; any timeout permanently disables persistence for >= T.
 */
#pragma once

#include <cstdint>

namespace rad::hc_persist {

static constexpr int      kMaxPersistT       = 8;
static constexpr uint64_t kDefaultTimeoutMs  = 50;

/* State tracked per device/model to gate persistent 1-launch HC read safely. */
struct HcPersistGate {
    int max_safe_t = 0;       /* highest T in [1..kMaxPersistT] that passed startup probe */
    bool probed    = false;

    void reset() {
        max_safe_t = 0;
        probed = false;
    }

    /* Record probe result for token count `t` (1..kMaxPersistT). Any failure caps max_safe_t
     * strictly below `t` (monotone guarantee: if T fails co-residency, T+1 is never attempted). */
    void record_probe(int t, bool ok) {
        if (t < 1 || t > kMaxPersistT) return;
        probed = true;
        if (ok) {
            if (t == max_safe_t + 1) max_safe_t = t;
        } else {
            if (max_safe_t >= t) max_safe_t = t - 1;
        }
    }

    bool can_use_persistent(int t) const {
        return probed && t >= 1 && t <= max_safe_t;
    }
};

/* Recommended persistent grid size: 2 blocks per WGP (= 1 block per CU on RDNA, capped by
 * work partitions so persistent blocks never exceed hardware co-residency). */
inline int recommend_grid_blocks(int num_cus, int max_work_blocks) {
    if (num_cus <= 0 || max_work_blocks <= 0) return 0;
    const int hw_cap = num_cus;  /* 1 block/CU == 2 blocks/WGP on RDNA2/3/4 */
    return max_work_blocks < hw_cap ? max_work_blocks : hw_cap;
}

#if defined(__HIP_DEVICE_COMPILE__) && defined(__AMDGCN__)
/* Atomic grid barrier with wall_clock64() timeout guard (avoids hipLaunchCooperativeKernel's
 * ~12 us/launch overhead while guaranteeing bounded failure if co-residency is broken).
 * Returns true on normal arrival, false if the timeout tripped (*timed_out set to 1). */
__device__ __forceinline__ bool hc_grid_barrier_timeout(uint32_t* barrier_cnt,
                                                        uint32_t* barrier_gen,
                                                        uint32_t* timed_out,
                                                        uint32_t n_blocks,
                                                        uint64_t timeout_ticks) {
    __syncthreads();
    if (threadIdx.x == 0) {
        __threadfence();
        const uint32_t my_gen = __atomic_load_n(barrier_gen, __ATOMIC_ACQUIRE);
        const uint32_t prev = atomicAdd(barrier_cnt, 1u);
        if (prev + 1u == n_blocks) {
            __atomic_store_n(barrier_cnt, 0u, __ATOMIC_RELAXED);
            __threadfence();
            __atomic_store_n(barrier_gen, my_gen + 1u, __ATOMIC_RELEASE);
        } else {
            const uint64_t t0 = wall_clock64();
            while (__atomic_load_n(barrier_gen, __ATOMIC_ACQUIRE) == my_gen) {
                if (__atomic_load_n(timed_out, __ATOMIC_RELAXED) != 0u) break;
                if (timeout_ticks > 0 && (wall_clock64() - t0) > timeout_ticks) {
                    __atomic_store_n(timed_out, 1u, __ATOMIC_RELAXED);
                    break;
                }
            }
        }
    }
    __syncthreads();
    return __atomic_load_n(timed_out, __ATOMIC_ACQUIRE) == 0u;
}
#endif

}  // namespace rad::hc_persist
