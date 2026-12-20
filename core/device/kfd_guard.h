/* kfd_guard.h -- ROCm / KFD lifecycle hardening for AMD GPUs and APUs (Strata kfd_settle / kfd_quiet).
 *
 * Three pure, testable safeguards against amdgpu/KFD queue eviction resets on Linux:
 *   1. XFER (apply_early_env): before HIP starts on integrated gfx11 APUs (gfx1103 / gfx1150 /
 *      gfx1151), sets GPU_PINNED_MIN_XFER_SIZE=1000000 if unset so pageable copies stage instead
 *      of pinning host pages in-place via KFD userptr.
 *   2. SETTLE (settle_before_ready): after weight/arena loading on integrated gfx11 APUs, polls
 *      `/sys/class/kfd/kfd/proc/<pid>/stats_* /evicted_ms` until quiet for 2.0 s (cap 10.0 s) so
 *      post-load kernel compaction finishes before the first GPU dispatch.
 *   3. EXIT (teardown): enforces stop -> release GPU waits -> drain device (3.0 s bound) ->
 *      unregister pinned host arenas ONLY if drained, preventing hard GPU resets on shutdown.
 *
 * All three are opt-out via RADIANCE_KFD_QUIET=0 (or RADIANCE_NO_KFD_SETTLE=1 for settle).
 */
#pragma once

#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <thread>
#include <vector>

#if defined(__linux__)
#include <dirent.h>
#include <unistd.h>
#endif

namespace rad::kfd {

struct Node {
    int64_t gfx   = 0;   /* gfx_target_version (e.g. 110003 = gfx1103, 110501 = gfx1151) */
    int64_t simds = 0;   /* simd_count (> 0 for GPU nodes, 0 for CPU nodes) */
};

/* Parse one `/sys/class/kfd/kfd/topology/nodes/<N>/properties` text blob. */
inline Node parse_node_properties(const std::string& text) {
    Node n{};
    size_t i = 0;
    while (i < text.size()) {
        size_t e = text.find('\n', i);
        if (e == std::string::npos) e = text.size();
        const std::string line = text.substr(i, e - i);
        i = e + 1;
        const size_t sp = line.find(' ');
        if (sp == std::string::npos) continue;
        const std::string key = line.substr(0, sp);
        int64_t* dst = (key == "gfx_target_version") ? &n.gfx
                     : (key == "simd_count")         ? &n.simds
                                                     : nullptr;
        if (!dst) continue;
        int64_t v = 0;
        size_t j = sp;
        while (j < line.size() && line[j] == ' ') ++j;
        bool any = false;
        for (; j < line.size() && line[j] >= '0' && line[j] <= '9' && v < 1000000000000000LL; ++j) {
            v = v * 10 + (line[j] - '0');
            any = true;
        }
        if (any) *dst = v;
    }
    return n;
}

/* Integrated gfx11 APUs (780M/760M gfx1103, Strix Point gfx1150, Strix Halo gfx1151). */
inline bool gfx_in_igpu_class(int64_t gfx) {
    return gfx == 110003 || gfx == 110500 || gfx == 110501;
}

/* True iff at least one GPU node is present and EVERY GPU node is in the integrated gfx11 class.
 * Hosts with a discrete card beside an iGPU return false. */
inline bool nodes_in_igpu_class(const std::vector<Node>& nodes) {
    int gpus = 0;
    for (const Node& n : nodes) {
        if (n.simds <= 0) continue;
        ++gpus;
        if (!gfx_in_igpu_class(n.gfx)) return false;
    }
    return gpus > 0;
}

inline bool switch_on(const char* all, const char* one) {
    auto is_off = [](const char* v) { return v != nullptr && v[0] == '0'; };
    return !is_off(all) && !is_off(one);
}

inline const char* xfer_value(bool in_igpu_class, const char* all_env, const char* xfer_env,
                              const char* already_set) {
    if (!in_igpu_class || !switch_on(all_env, xfer_env) || already_set != nullptr) return nullptr;
    return "1000000";
}

#if defined(__linux__)
inline std::vector<Node> read_topology(const std::string& topo = "/sys/class/kfd/kfd/topology/nodes") {
    std::vector<Node> out;
    DIR* d = ::opendir(topo.c_str());
    if (!d) return out;
    while (const dirent* e = ::readdir(d)) {
        if (e->d_name[0] < '0' || e->d_name[0] > '9') continue;
        const std::string path = topo + "/" + e->d_name + "/properties";
        std::FILE* f = std::fopen(path.c_str(), "r");
        if (!f) continue;
        std::string text;
        char buf[4096];
        size_t got = 0;
        while ((got = std::fread(buf, 1, sizeof(buf), f)) > 0) text.append(buf, got);
        std::fclose(f);
        out.push_back(parse_node_properties(text));
    }
    ::closedir(d);
    return out;
}
#endif

/* ---- KFD eviction counter settle ------------------------------------------------------------ */

struct EvictReading {
    enum Kind { Missing, Unreadable, Ok } kind = Missing;
    int64_t ms = 0;
};

/* Parse a non-negative decimal integer from `evicted_ms` (whitespace around allowed). */
inline bool parse_evicted_ms(const std::string& text, int64_t& ms) {
    auto is_ws = [](char c) { return c == ' ' || c == '\t' || c == '\n' || c == '\r'; };
    size_t i = 0;
    const size_t n = text.size();
    while (i < n && is_ws(text[i])) ++i;
    const size_t first = i;
    int64_t v = 0;
    while (i < n && text[i] >= '0' && text[i] <= '9') {
        if (i - first >= 18) return false;
        v = v * 10 + (text[i] - '0');
        ++i;
    }
    if (i == first) return false;
    while (i < n && is_ws(text[i])) ++i;
    if (i != n) return false;
    ms = v;
    return true;
}

#if defined(__linux__)
inline std::string own_proc_dir() {
    return "/sys/class/kfd/kfd/proc/" + std::to_string((long long)::getpid());
}

inline EvictReading read_own_evicted_ms(const std::string& proc_dir) {
    EvictReading r{};
    DIR* d = ::opendir(proc_dir.c_str());
    if (!d) return r;
    int64_t sum = 0;
    bool any = false, bad = false;
    while (const dirent* e = ::readdir(d)) {
        const std::string name = e->d_name;
        if (name.compare(0, 6, "stats_") != 0) continue;
        const std::string path = proc_dir + "/" + name + "/evicted_ms";
        std::FILE* f = std::fopen(path.c_str(), "r");
        if (!f) continue;
        char buf[64] = {};
        const size_t got = std::fread(buf, 1, sizeof(buf) - 1, f);
        const bool err = std::ferror(f) != 0;
        std::fclose(f);
        int64_t ms = 0;
        if (err || !parse_evicted_ms(std::string(buf, got), ms)) { bad = true; break; }
        sum += ms;
        any = true;
    }
    ::closedir(d);
    if (bad) { r.kind = EvictReading::Unreadable; return r; }
    if (!any) return r;
    r.kind = EvictReading::Ok;
    r.ms = sum;
    return r;
}
#endif

struct SettleResult {
    enum Why { NoCounter, Quiet, Cap } why = NoCounter;
    double  waited_s = 0.0;
    int64_t ms       = 0;
};

/* Pure settle loop: waits until `read_fn()` stays unchanged for `quiet_s`, capped at `cap_s`. */
template <class ReadFn, class NowFn, class SleepFn>
SettleResult settle(ReadFn read_fn, NowFn now_fn, SleepFn sleep_fn,
                    double quiet_s = 2.0, double cap_s = 10.0, double poll_s = 0.2) {
    SettleResult r{};
    const EvictReading first = read_fn();
    if (first.kind != EvictReading::Ok) return r;
    const double t0 = now_fn();
    double last_move = t0;
    r.ms = first.ms;
    for (;;) {
        sleep_fn(poll_s);
        const EvictReading cur = read_fn();
        const double t = now_fn();
        r.waited_s = t - t0;
        if (cur.kind != EvictReading::Ok) { r.why = SettleResult::NoCounter; return r; }
        if (cur.ms != r.ms) { r.ms = cur.ms; last_move = t; }
        if (t - last_move >= quiet_s) { r.why = SettleResult::Quiet; return r; }
        if (t - t0 >= cap_s) { r.why = SettleResult::Cap; return r; }
    }
}

/* ---- Graceful drain-before-unpin teardown --------------------------------------------------- */

constexpr double kExitBoundS = 3.0;

struct TeardownResult {
    bool released     = false;
    bool drained      = false;
    bool unregistered = false;
};

/* Enforces: stop() -> release(left_ms) -> drain(left_ms) -> unregister() ONLY if drained. */
template <class Stop, class Release, class Drain, class Unregister, class Now>
TeardownResult teardown(Stop stop, Release release, Drain drain, Unregister unregister,
                        Now now, double bound_s = kExitBoundS) {
    TeardownResult r{};
    const double t0 = now();
    auto left_ms = [&] {
        const double l = bound_s - (now() - t0);
        return l > 0.0 ? (int)(l * 1000.0) : 0;
    };
    stop();
    r.released = release(left_ms());
    r.drained  = drain(left_ms());
    if (r.drained) {
        unregister();
        r.unregistered = true;
    }
    return r;
}

/* ---- Process-wide hooks --------------------------------------------------------------------- */

inline std::atomic<bool>& igpu_class_flag() {
    static std::atomic<bool> f{ false };
    return f;
}

/* Call before HIP runtime initialization in main(). */
inline void apply_early_env() {
#if defined(__linux__)
    const bool in_cls = nodes_in_igpu_class(read_topology());
    igpu_class_flag().store(in_cls, std::memory_order_relaxed);
    if (const char* v = xfer_value(in_cls, std::getenv("RADIANCE_KFD_QUIET"),
                                   std::getenv("RADIANCE_KFD_QUIET_XFER"),
                                   std::getenv("GPU_PINNED_MIN_XFER_SIZE"))) {
        ::setenv("GPU_PINNED_MIN_XFER_SIZE", v, 0);
    }
#endif
}

/* Call right after weight/arena loading completes before entering serve(). */
inline SettleResult settle_before_ready() {
    SettleResult r{};
#if defined(__linux__)
    if (!igpu_class_flag().load(std::memory_order_relaxed)) return r;
    if (!switch_on(std::getenv("RADIANCE_KFD_QUIET"), std::getenv("RADIANCE_KFD_QUIET_SETTLE")))
        return r;
    if (const char* no = std::getenv("RADIANCE_NO_KFD_SETTLE"); no && no[0] != '\0' && no[0] != '0')
        return r;
    const std::string dir = own_proc_dir();
    using clock = std::chrono::steady_clock;
    const auto base = clock::now();
    r = settle([&] { return read_own_evicted_ms(dir); },
               [&] { return std::chrono::duration<double>(clock::now() - base).count(); },
               [](double s) { std::this_thread::sleep_for(std::chrono::duration<double>(s)); },
               2.0, 10.0, 0.2);
#endif
    return r;
}

}  /* namespace rad::kfd */
