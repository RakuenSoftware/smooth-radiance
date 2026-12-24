/* split_gpu_guard.h -- Dual-GPU (2x RX 7900 XTX) & multi-card runtime primitives:
 *   1. HIP Graph-capture-safe sync memcpy/memset redirect onto a private non-blocking stream
 *      (Strata engine/src/split/src/hip/fnx_hip.h:43-85)
 *   2. Direct-gather copy-engine ring schedule eliminating n-2 forwarding hops
 *      (Strata engine/src/split/src/pf_ring_plan.hpp:84-110)
 *   3. 1-second plateau PCIe H2D link bandwidth probe defeating ASPM ramp-up under-measurement
 *      (Basalt src/core/card_link.cpp:42-112)
 *   4. Adaptive 2-card pipeline StageTuner bisecting layer cost & rebalancing when gain > 3%
 *      (Basalt src/model/stage_tuner.cpp:16-119)
 *   5. RLIMIT_MEMLOCK-aware parallel mlock budget calculator
 *      (Strata engine/src/split/src/memlock.hpp:85-190)
 */
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <string>
#include <vector>

#if defined(RAD_HAVE_HIP) && RAD_HAVE_HIP
#include <hip/hip_runtime.h>
#endif
#if (defined(RAD_HAVE_CUDA) && RAD_HAVE_CUDA) || defined(__CUDACC__)
#include <cuda_runtime.h>
#endif

namespace rad::split_gpu {

/* ================================================================== 1. Graph-capture-safe HIP copy */
#if defined(RAD_HAVE_HIP) && RAD_HAVE_HIP
/* ROCm/HIP rejects synchronous legacy-stream hipMemcpy/hipMemset whenever ANY stream in the
 * process is capturing a HIP graph. Redirecting through a per-(device, thread) private
 * hipStreamNonBlocking + hipStreamSynchronize prevents capture failures across multi-GPU threads. */
inline hipStream_t private_sync_stream(int dev) {
    static constexpr int kMaxDev = 16;
    thread_local hipStream_t streams[kMaxDev] = {};
    if (dev < 0 || dev >= kMaxDev) return nullptr;
    if (!streams[dev]) {
        int prev = -1;
        (void)hipGetDevice(&prev);
        (void)hipSetDevice(dev);
        (void)hipStreamCreateWithFlags(&streams[dev], hipStreamNonBlocking);
        if (prev >= 0 && prev != dev) (void)hipSetDevice(prev);
    }
    return streams[dev];
}

inline hipError_t hip_sync_memcpy_safe(void* dst, const void* src, size_t bytes,
                                       hipMemcpyKind kind, int dev = -1) {
    if (dev < 0) (void)hipGetDevice(&dev);
    hipStream_t st = private_sync_stream(dev);
    if (!st) return hipMemcpy(dst, src, bytes, kind);
    hipError_t e = hipMemcpyAsync(dst, src, bytes, kind, st);
    if (e != hipSuccess) return e;
    return hipStreamSynchronize(st);
}

inline hipError_t hip_sync_memset_safe(void* dst, int val, size_t bytes, int dev = -1) {
    if (dev < 0) (void)hipGetDevice(&dev);
    hipStream_t st = private_sync_stream(dev);
    if (!st) return hipMemset(dst, val, bytes);
    hipError_t e = hipMemsetAsync(dst, val, bytes, st);
    if (e != hipSuccess) return e;
    return hipStreamSynchronize(st);
}
#endif

#if (defined(RAD_HAVE_CUDA) && RAD_HAVE_CUDA) || defined(__CUDACC__)
/* CUDA rejects synchronous default-stream cudaMemcpy/cudaMemset while any sibling stream in the
 * process is capturing a CUDA Graph (cudaErrorStreamCaptureImplicit). Redirect through a per-
 * (device, thread) private cudaStreamNonBlocking + cudaStreamSynchronize to keep graph capture
 * intact across multi-GPU worker threads. */
inline cudaStream_t cuda_private_sync_stream(int dev) {
    static constexpr int kMaxDev = 16;
    thread_local cudaStream_t streams[kMaxDev] = {};
    if (dev < 0 || dev >= kMaxDev) return nullptr;
    if (!streams[dev]) {
        int prev = -1;
        (void)cudaGetDevice(&prev);
        (void)cudaSetDevice(dev);
        (void)cudaStreamCreateWithFlags(&streams[dev], cudaStreamNonBlocking);
        if (prev >= 0 && prev != dev) (void)cudaSetDevice(prev);
    }
    return streams[dev];
}

inline cudaError_t cuda_sync_memcpy_safe(void* dst, const void* src, size_t bytes,
                                         cudaMemcpyKind kind, int dev = -1) {
    if (dev < 0) (void)cudaGetDevice(&dev);
    cudaStream_t st = cuda_private_sync_stream(dev);
    if (!st) return cudaMemcpy(dst, src, bytes, kind);
    cudaError_t e = cudaMemcpyAsync(dst, src, bytes, kind, st);
    if (e != cudaSuccess) return e;
    return cudaStreamSynchronize(st);
}

inline cudaError_t cuda_sync_memset_safe(void* dst, int val, size_t bytes, int dev = -1) {
    if (dev < 0) (void)cudaGetDevice(&dev);
    cudaStream_t st = cuda_private_sync_stream(dev);
    if (!st) return cudaMemset(dst, val, bytes);
    cudaError_t e = cudaMemsetAsync(dst, val, bytes, st);
    if (e != cudaSuccess) return e;
    return cudaStreamSynchronize(st);
}
#endif

/* ================================================================== 2. Direct-gather ring schedule */
struct DirectGatherTransfer {
    int src_rank = 0;
    int dst_rank = 0;
    int chunk_id = 0;
};

/* Direct-gather schedule (Strata pf_ring_plan.hpp:84-110): after reduce-scatter completes with
 * rank r owning reduced chunk r, rank r writes chunk r directly to every peer's receive buffer
 * in 1 hop (eliminating n - 2 sequential forwarding hops and host-to-host copies). */
inline std::vector<DirectGatherTransfer> plan_direct_gather_ring(int world_size) {
    std::vector<DirectGatherTransfer> ops;
    if (world_size <= 1) return ops;
    ops.reserve((size_t)world_size * (size_t)(world_size - 1));
    for (int step = 1; step < world_size; ++step) {
        for (int r = 0; r < world_size; ++r) {
            ops.push_back({ r, (r + step) % world_size, r });
        }
    }
    return ops;
}

/* ================================================================== 3. 1s-plateau PCIe H2D probe */
/* Runs burst probes until consecutive readings stay within +/-10% for >= 1.0 s (up to 16 rounds),
 * preventing PCIe ASPM power-state ramp-up from under-measuring link bandwidth. */
struct PlateauBwProbe {
    double tol_frac        = 0.10;
    double min_plateau_s   = 1.0;
    int    max_rounds      = 16;

    double anchor_gbps     = 0.0;
    double plateau_accum_s = 0.0;
    double best_gbps       = 0.0;
    int    rounds          = 0;
    bool   settled         = false;

    void reset() {
        anchor_gbps = plateau_accum_s = best_gbps = 0.0;
        rounds = 0;
        settled = false;
    }

    /* Feed one burst round `(gbps, round_duration_s)`. Returns true once plateau is locked. */
    bool observe(double gbps, double round_duration_s) {
        if (settled) return true;
        ++rounds;
        if (gbps > best_gbps) best_gbps = gbps;
        if (anchor_gbps <= 0.0 || std::fabs(gbps - anchor_gbps) > tol_frac * anchor_gbps) {
            anchor_gbps = gbps;
            plateau_accum_s = round_duration_s;
        } else {
            plateau_accum_s += round_duration_s;
            anchor_gbps = 0.5 * (anchor_gbps + gbps);
        }
        if (plateau_accum_s >= min_plateau_s || rounds >= max_rounds) {
            settled = true;
            return true;
        }
        return false;
    }

    double result_gbps() const { return anchor_gbps > 0.0 ? anchor_gbps : best_gbps; }
};

/* ================================================================== 4. Adaptive 2-card StageTuner */
/* Bisects per-card layer cost from observed 2-card pipeline timings and recommends moving the
 * layer split cut `cut` (card 0 runs [0, cut), card 1 runs [cut, n_layers)) when gain > 3%. */
struct StageTuner {
    int    n_layers      = 0;
    int    cut           = 0;
    int    min_cut       = 1;
    int    max_cut       = 0;
    double min_gain_frac = 0.03;

    void init(int total_layers, int initial_cut, int lo_cut = 1, int hi_cut = -1) {
        n_layers = std::max(2, total_layers);
        min_cut = std::clamp(lo_cut, 1, n_layers - 1);
        max_cut = (hi_cut > 0) ? std::clamp(hi_cut, min_cut, n_layers - 1) : (n_layers - 1);
        cut = std::clamp(initial_cut, min_cut, max_cut);
    }

    /* Observe card 0 & card 1 stage times (ms). Returns recommended new cut (unchanged if <= 3% gain). */
    int observe(double card0_ms, double card1_ms) {
        if (n_layers < 2 || !(card0_ms > 0.0) || !(card1_ms > 0.0)) return cut;
        const double per0 = card0_ms / (double)cut;
        const double per1 = card1_ms / (double)(n_layers - cut);
        const double cur_bottleneck = std::max(card0_ms, card1_ms);

        /* Optimal continuous cut where per0 * c == per1 * (N - c): c = N * per1 / (per0 + per1). */
        const double ideal = (double)n_layers * per1 / (per0 + per1);
        int best_c = cut;
        double best_bt = cur_bottleneck;
        for (int cand : { (int)std::floor(ideal), (int)std::ceil(ideal) }) {
            const int c = std::clamp(cand, min_cut, max_cut);
            const double bt = std::max(per0 * (double)c, per1 * (double)(n_layers - c));
            if (bt < best_bt) {
                best_bt = bt;
                best_c = c;
            }
        }
        if (best_c != cut && (cur_bottleneck - best_bt) / cur_bottleneck > min_gain_frac) {
            cut = best_c;
        }
        return cut;
    }
};

/* Computes pipeline-parallel stage cut boundaries [0 = cut[0] < cut[1] < ... < cut[pp] = n_layers].
 * `spec` may be empty/"auto" (even split, or VRAM-weighted via `weights` if provided) or a
 * comma-separated list of `pp` positive ratios/weights (e.g. "1,1" or "12,20"). */
inline std::vector<int> compute_pp_cuts(int n_layers, int pp, const std::string& spec = "",
                                        const std::vector<double>& weights = {}) {
    std::vector<int> cuts;
    if (pp <= 1 || n_layers <= 0) {
        cuts.push_back(0);
        cuts.push_back(std::max(0, n_layers));
        return cuts;
    }
    const int stages = std::min(pp, std::max(1, n_layers));
    std::vector<double> w;
    if (!spec.empty() && spec != "auto") {
        size_t pos = 0;
        while (pos < spec.size()) {
            size_t end = spec.find(',', pos);
            if (end == std::string::npos) end = spec.size();
            const double v = std::atof(spec.substr(pos, end - pos).c_str());
            if (v > 0.0) w.push_back(v);
            pos = end + 1;
        }
    }
    if ((int)w.size() != stages) {
        w.assign((size_t)stages, 1.0);
        if ((int)weights.size() == stages) {
            bool all_pos = true;
            for (double v : weights) if (!(v > 0.0)) all_pos = false;
            if (all_pos) w = weights;
        }
    }
    double sum = 0.0;
    for (double v : w) sum += v;
    cuts.resize((size_t)stages + 1, 0);
    double acc = 0.0;
    for (int s = 1; s < stages; ++s) {
        acc += w[(size_t)(s - 1)];
        int c = (int)std::llround((acc / sum) * (double)n_layers);
        const int lo = cuts[(size_t)(s - 1)] + 1;
        const int hi = n_layers - (stages - s);
        cuts[(size_t)s] = std::clamp(c, lo, hi);
    }
    cuts[(size_t)stages] = n_layers;
    return cuts;
}

/* ================================================================== 5. RLIMIT_MEMLOCK budget */
/* Computes safe mlock byte budget = min(rlimit_max - vm_locked, mem_avail - max(4 GiB, 5% total))
 * (Strata engine/src/split/src/memlock.hpp:85-190). */
inline uint64_t compute_mlock_budget(uint64_t rlimit_bytes, uint64_t vm_locked_bytes,
                                     uint64_t mem_avail_bytes, uint64_t mem_total_bytes) {
    const uint64_t rlim_rem = (rlimit_bytes > vm_locked_bytes) ? (rlimit_bytes - vm_locked_bytes) : 0;
    const uint64_t reserve = std::max<uint64_t>(4ull * 1024ull * 1024ull * 1024ull,
                                                mem_total_bytes / 20ull);
    const uint64_t ram_rem = (mem_avail_bytes > reserve) ? (mem_avail_bytes - reserve) : 0;
    return std::min(rlim_rem, ram_rem);
}

}  // namespace rad::split_gpu
