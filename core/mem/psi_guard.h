/* psi_guard.h -- Linux PSI (/proc/pressure/memory) + MemAvailable host memory pressure monitor.
 *
 * Lets IdleTiers / PrefixCache shed or spill host-resident KV cache entries before external
 * host memory pressure triggers Linux swap storms or the OOM killer. Rate-limited so calling
 * poll() on the step path costs nothing.
 */
#pragma once

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace rad {

enum class MemoryPressure : uint8_t {
    None     = 0,
    Moderate = 1,   /* shed/spill oldest host-only KV entries */
    Critical = 2,   /* aggressive shed to avoid swap/OOM */
};

struct PsiSample {
    double         some_avg10 = 0.0;   /* /proc/pressure/memory `some avg10` (0..100) */
    int64_t        avail_bytes = -1;   /* /proc/meminfo `MemAvailable`, or -1 if unread */
    MemoryPressure level = MemoryPressure::None;
};

class PsiMemoryGuard {
public:
    struct Config {
        double  moderate_avg10    = 10.0;              /* PSI some avg10 >= 10% -> Moderate */
        double  critical_avg10    = 35.0;              /* PSI some avg10 >= 35% -> Critical */
        int64_t moderate_avail_b  = 2LL << 30;         /* < 2 GiB MemAvailable -> Moderate */
        int64_t critical_avail_b  = 1LL << 30;         /* < 1 GiB MemAvailable -> Critical */
        int64_t poll_interval_ms  = 1000;              /* rate limit */
    };

    PsiMemoryGuard() = default;
    explicit PsiMemoryGuard(const Config& c) : cfg_(c) {}

    void configure(const Config& c) { cfg_ = c; }

    /* Pure parser for `/proc/pressure/memory` content; returns >= 0.0 on match or -1.0. */
    static double parse_psi_some_avg10(const char* text) {
        if (!text) return -1.0;
        const char* p = std::strstr(text, "some ");
        if (!p) return -1.0;
        const char* a = std::strstr(p, "avg10=");
        if (!a) return -1.0;
        char* end = nullptr;
        const double v = std::strtod(a + 6, &end);
        return (end && end != a + 6) ? v : -1.0;
    }

    /* Pure parser for `/proc/meminfo` `MemAvailable:` line; returns bytes or -1. */
    static int64_t parse_mem_available_bytes(const char* text) {
        if (!text) return -1;
        const char* p = std::strstr(text, "MemAvailable:");
        if (!p) return -1;
        p += 13;
        while (*p == ' ' || *p == '\t') ++p;
        char* end = nullptr;
        const long long kb = std::strtoll(p, &end, 10);
        if (!end || end == p || kb < 0) return -1;
        return (int64_t)kb * 1024;
    }

    MemoryPressure classify(double some_avg10, int64_t avail_bytes) const {
        if ((some_avg10 >= cfg_.critical_avg10) ||
            (avail_bytes >= 0 && avail_bytes < cfg_.critical_avail_b)) {
            return MemoryPressure::Critical;
        }
        if ((some_avg10 >= cfg_.moderate_avg10) ||
            (avail_bytes >= 0 && avail_bytes < cfg_.moderate_avail_b)) {
            return MemoryPressure::Moderate;
        }
        return MemoryPressure::None;
    }

    /* Rate-limited poll against Linux /proc; returns cached sample between intervals. */
    PsiSample poll(bool force = false) {
        const auto now = std::chrono::steady_clock::now();
        if (!force && has_sample_) {
            const auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(now - last_poll_).count();
            if (ms < cfg_.poll_interval_ms) return last_;
        }
        last_poll_ = now;
        has_sample_ = true;

        PsiSample s{};
#if defined(__linux__)
        char buf[1024];
        if (FILE* f = std::fopen("/proc/pressure/memory", "r")) {
            const size_t n = std::fread(buf, 1, sizeof(buf) - 1, f);
            buf[n] = '\0';
            std::fclose(f);
            const double v = parse_psi_some_avg10(buf);
            if (v >= 0.0) s.some_avg10 = v;
        }
        if (FILE* f = std::fopen("/proc/meminfo", "r")) {
            const size_t n = std::fread(buf, 1, sizeof(buf) - 1, f);
            buf[n] = '\0';
            std::fclose(f);
            s.avail_bytes = parse_mem_available_bytes(buf);
        }
#endif
        s.level = classify(s.some_avg10, s.avail_bytes);
        last_ = s;
        return s;
    }

    PsiSample last() const { return last_; }

private:
    Config cfg_{};
    bool has_sample_ = false;
    std::chrono::steady_clock::time_point last_poll_{};
    PsiSample last_{};
};

}  /* namespace rad */
