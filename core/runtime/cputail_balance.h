/* cputail_balance.h -- multi-CCD L3 topology worker balancing, straggler-free tail chunking,
 * Zen-5 volatile prefetch helper, yield-spin backoff, and online ABBA hybrid P/E worker tuner
 * (ported from Basalt include/basalt/kernels/cpu/pool_balance.hpp & src/kernels/cpu/pool.cpp).
 */
#pragma once

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <fstream>
#include <set>
#include <string>
#include <thread>
#include <vector>

#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#endif

namespace rad {

inline void ct_cpu_relax() {
#if defined(__x86_64__) || defined(_M_X64)
    _mm_pause();
#elif defined(__aarch64__)
    asm volatile("yield" ::: "memory");
#else
    std::this_thread::yield();
#endif
}

/* Pauses without reading the clock on short waits, then yields once every `yield_every`
 * so a preempted peer thread on the same core is not stalled for a full OS quantum. */
template <class Period>
class CtYieldSpin {
public:
    explicit CtYieldSpin(Period yield_every) : yield_every_(yield_every) {}

    void operator()() {
        ct_cpu_relax();
        if ((++spins_ & 63u) != 0) return;
        const auto now = std::chrono::steady_clock::now();
        if (!armed_) {
            armed_ = true;
            yield_at_ = now + yield_every_;
            return;
        }
        if (now >= yield_at_) {
            std::this_thread::yield();
            yield_at_ = now + yield_every_;
        }
    }

private:
    Period yield_every_;
    uint32_t spins_ = 0;
    bool armed_ = false;
    std::chrono::steady_clock::time_point yield_at_{};
};

/* Parse a Linux sysfs CPU list like "0-7,16-23" into sorted unique logical CPU IDs. */
inline std::vector<int> ct_parse_sysfs_cpulist(const std::string& s) {
    std::vector<int> out;
    size_t i = 0;
    while (i < s.size()) {
        while (i < s.size() && (s[i] == ',' || s[i] == ' ' || s[i] == '\n' || s[i] == '\r')) ++i;
        if (i >= s.size() || s[i] < '0' || s[i] > '9') break;
        int lo = 0;
        while (i < s.size() && s[i] >= '0' && s[i] <= '9') lo = lo * 10 + (s[i++] - '0');
        int hi = lo;
        if (i < s.size() && s[i] == '-') {
            ++i;
            hi = 0;
            while (i < s.size() && s[i] >= '0' && s[i] <= '9') hi = hi * 10 + (s[i++] - '0');
        }
        for (int c = lo; c <= hi; ++c) out.push_back(c);
    }
    std::sort(out.begin(), out.end());
    out.erase(std::unique(out.begin(), out.end()), out.end());
    return out;
}

/* Discover distinct L3 cache groups (AMD CCDs / NUMA L3 domains) from Linux sysfs. */
inline std::vector<std::vector<int>> ct_discover_l3_groups(int max_cpus = 256) {
    std::vector<std::vector<int>> groups;
    std::set<std::vector<int>> seen;
    for (int cpu = 0; cpu < max_cpus; ++cpu) {
        std::string path = "/sys/devices/system/cpu/cpu" + std::to_string(cpu) +
                           "/cache/index3/shared_cpu_list";
        std::ifstream f(path);
        if (!f) continue;
        std::string line;
        if (!std::getline(f, line)) continue;
        auto list = ct_parse_sysfs_cpulist(line);
        if (!list.empty() && seen.insert(list).second) groups.push_back(std::move(list));
    }
    return groups;
}

/* Plan multi-core L3-cache group affinity masks for `n_workers` across `l3_groups`.
 * Never pins a worker to a single core (each mask has >= 2 CPUs), reserves 1 core on the
 * host thread's CCD, and interleaves workers proportionally so any active prefix 0..k-1
 * stays balanced across AMD CCDs. Returns empty if single-L3 or constraints cannot be met. */
inline std::vector<std::vector<int>> ct_plan_l3_worker_groups(
    int n_workers, int host_cpu,
    const std::vector<std::vector<int>>& l3_groups,
    const std::vector<int>& allowed_cores) {
    if (n_workers <= 1 || l3_groups.size() < 2 || allowed_cores.empty()) return {};

    int max_cpu = -1;
    for (int c : allowed_cores)
        if (c > max_cpu) max_cpu = c;
    if (max_cpu < 0) return {};

    std::vector<char> allowed((size_t)max_cpu + 1, 0);
    for (int c : allowed_cores)
        if (c >= 0) allowed[(size_t)c] = 1;

    std::vector<std::vector<int>> active;
    size_t host_g = 0;
    bool found_host_g = false;
    for (const auto& g : l3_groups) {
        std::vector<int> cur;
        for (int c : g) {
            if (c >= 0 && (size_t)c < allowed.size() && allowed[(size_t)c]) cur.push_back(c);
        }
        if (!cur.empty()) {
            if (!found_host_g && std::find(g.begin(), g.end(), host_cpu) != g.end()) {
                host_g = active.size();
                found_host_g = true;
            }
            active.push_back(std::move(cur));
        }
    }
    if (active.size() < 2) return {};

    int total_cores = 0;
    for (const auto& g : active) {
        if (g.size() < 2) return {};
        total_cores += (int)g.size();
    }
    if (n_workers > total_cores) return {};

    std::vector<int> quota(active.size(), 0);
    int total_quota = 0;
    for (size_t gi = 0; gi < active.size(); ++gi) {
        quota[gi] = std::max(1, (int)active[gi].size() - (gi == host_g ? 1 : 0));
        total_quota += quota[gi];
    }
    if (total_quota <= 0) return {};

    std::vector<int> assigned(active.size(), 0);
    std::vector<std::vector<int>> plan((size_t)n_workers);
    for (int i = 0; i < n_workers; ++i) {
        size_t best = 0;
        for (size_t gi = 1; gi < active.size(); ++gi) {
            const int64_t lhs = (int64_t)(assigned[gi] + 1) * quota[best];
            const int64_t rhs = (int64_t)(assigned[best] + 1) * quota[gi];
            if (lhs < rhs || (lhs == rhs && quota[gi] > quota[best])) best = gi;
        }
        ++assigned[best];
        plan[(size_t)i] = active[best];
    }
    return plan;
}

/* Tail-finer row partitioning (Basalt part_row_tail): splits [0, total_rows) into uniform
 * coarse chunks of `chunk` rows followed by quarter-sized (`max(1, chunk / 4)`) tail chunks
 * for the final `tail_chunks * chunk` rows to eliminate straggler barrier wait latency. */
struct CtRowSlice {
    int64_t row0 = 0;
    int64_t row1 = 0;
};

inline int64_t ct_tail_item_count(int64_t total_rows, int64_t chunk, int64_t tail_coarse_chunks) {
    if (total_rows <= 0 || chunk <= 0) return 0;
    const int64_t fine = std::max<int64_t>(1, chunk / 4);
    const int64_t tail_rows = std::min<int64_t>(total_rows, std::max<int64_t>(0, tail_coarse_chunks) * chunk);
    const int64_t coarse_rows = total_rows - tail_rows;
    const int64_t n_coarse = (coarse_rows + chunk - 1) / chunk;
    const int64_t actual_coarse_end = std::min<int64_t>(total_rows, n_coarse * chunk);
    const int64_t rem = total_rows - actual_coarse_end;
    const int64_t n_fine = rem > 0 ? (rem + fine - 1) / fine : 0;
    return n_coarse + n_fine;
}

inline CtRowSlice ct_tail_item_slice(int64_t total_rows, int64_t chunk, int64_t tail_coarse_chunks,
                                     int64_t item_idx) {
    if (total_rows <= 0 || chunk <= 0 || item_idx < 0) return {};
    const int64_t fine = std::max<int64_t>(1, chunk / 4);
    const int64_t tail_rows = std::min<int64_t>(total_rows, std::max<int64_t>(0, tail_coarse_chunks) * chunk);
    const int64_t coarse_rows = total_rows - tail_rows;
    const int64_t n_coarse = (coarse_rows + chunk - 1) / chunk;
    if (item_idx < n_coarse) {
        const int64_t r0 = item_idx * chunk;
        return { r0, std::min<int64_t>(total_rows, r0 + chunk) };
    }
    const int64_t coarse_end = std::min<int64_t>(total_rows, n_coarse * chunk);
    const int64_t r0 = coarse_end + (item_idx - n_coarse) * fine;
    if (r0 >= total_rows) return { total_rows, total_rows };
    return { r0, std::min<int64_t>(total_rows, r0 + fine) };
}

/* Zen-5 safe cache-line warmer: uses volatile byte loads (not PREFETCHT0, which Zen 5 drops
 * when its miss queue fills) and polls `ready` every 4 KiB to abort immediately when work starts. */
inline size_t ct_prefetch_until_ready(const void* data, size_t bytes,
                                      const std::atomic<uint32_t>& ready_flag,
                                      uint32_t ready_target) {
    const auto* p = static_cast<const volatile uint8_t*>(data);
    uint8_t sink = 0;
    size_t off = 0;
    for (; off < bytes; off += 64) {
        if ((off & 4095u) == 0 && ready_flag.load(std::memory_order_acquire) >= ready_target) break;
        sink ^= p[off];
    }
    (void)sink;
    return off;
}

/* Raw-mailbox overload: polls `*seq_ptr != last_seq` every 4 KiB so thread 0 immediately aborts
 * prefetching the instant the GPU publishes the next layer sequence number. */
inline size_t ct_prefetch_until_seq(const void* data, size_t bytes,
                                    const uint32_t* seq_ptr, uint32_t last_seq) {
    const auto* p = static_cast<const volatile uint8_t*>(data);
    uint8_t sink = 0;
    size_t off = 0;
    for (; off < bytes; off += 64) {
        if ((off & 4095u) == 0 && __atomic_load_n(seq_ptr, __ATOMIC_ACQUIRE) != last_seq) break;
        sink ^= p[off];
    }
    (void)sink;
    return off;
}

/* Online ABBA worker-count auto-tuner for hybrid P+E CPUs (Basalt pool.cpp tune_step):
 * compares full worker count `n_hi` (P-1 + E) vs trimmed `n_lo` (P-1 + E/2) in A-B-B-A order
 * to cancel monotonic thermal/cache drift, then commits the faster configuration. */
struct CtHybridTuner {
    int n_hi = 0;
    int n_lo = 0;
    int samples_per_arm = 8;
    int step = 0;
    double sum_hi = 0.0;
    double sum_lo = 0.0;
    int cnt_hi = 0;
    int cnt_lo = 0;
    bool decided = false;
    int chosen = 0;

    void init(int hi_workers, int lo_workers, int per_arm = 8) {
        n_hi = std::max(1, hi_workers);
        n_lo = std::clamp(lo_workers, 1, n_hi);
        samples_per_arm = std::max(1, per_arm);
        step = 0;
        sum_hi = sum_lo = 0.0;
        cnt_hi = cnt_lo = 0;
        decided = (n_hi == n_lo);
        chosen = n_hi;
    }

    int active_workers() const {
        if (decided) return chosen;
        const int phase = (step / samples_per_arm) & 3;  /* 0:A(hi), 1:B(lo), 2:B(lo), 3:A(hi) */
        return (phase == 0 || phase == 3) ? n_hi : n_lo;
    }

    void observe(double elapsed_us) {
        if (decided || elapsed_us <= 0.0) return;
        const int phase = (step / samples_per_arm) & 3;
        if (phase == 0 || phase == 3) {
            sum_hi += elapsed_us;
            ++cnt_hi;
        } else {
            sum_lo += elapsed_us;
            ++cnt_lo;
        }
        ++step;
        if (step >= 4 * samples_per_arm && cnt_hi > 0 && cnt_lo > 0) {
            const double mean_hi = sum_hi / (double)cnt_hi;
            const double mean_lo = sum_lo / (double)cnt_lo;
            chosen = (mean_lo < mean_hi * 0.98) ? n_lo : n_hi;
            decided = true;
        }
    }
};

}  // namespace rad
