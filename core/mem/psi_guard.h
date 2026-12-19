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
#if defined(__GLIBC__)
#include <malloc.h>
#endif

namespace rad {

enum class MemoryPressure : uint8_t {
    None     = 0,
    Moderate = 1,   /* shed/spill oldest host-only KV entries */
    Critical = 2,   /* aggressive shed to avoid swap/OOM */
};

struct PsiSample {
    double         some_avg10 = 0.0;   /* /proc/pressure/memory `some avg10` (0..100) */
    double         full_avg10 = 0.0;   /* /proc/pressure/memory `full avg10` (0..100) */
    int64_t        avail_bytes = -1;   /* /proc/meminfo `MemAvailable`, or -1 if unread */
    int64_t        cma_free_b  = -1;   /* /proc/meminfo `CmaFree`, or -1 if unread */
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

    /* Pure parser for `/proc/pressure/memory` `full avg10=` content; returns >= 0.0 or -1.0. */
    static double parse_psi_full_avg10(const char* text) {
        if (!text) return -1.0;
        const char* p = std::strstr(text, "full ");
        if (!p) return -1.0;
        const char* a = std::strstr(p, "avg10=");
        if (!a) return -1.0;
        char* end = nullptr;
        const double v = std::strtod(a + 6, &end);
        return (end && end != a + 6) ? v : -1.0;
    }

    /* Pure parser for `/proc/meminfo` `Key:` kB line; returns bytes or -1. */
    static int64_t parse_meminfo_kb_key(const char* text, const char* key) {
        if (!text || !key) return -1;
        const char* p = std::strstr(text, key);
        if (!p) return -1;
        p += std::strlen(key);
        while (*p == ' ' || *p == '\t') ++p;
        char* end = nullptr;
        const long long kb = std::strtoll(p, &end, 10);
        if (!end || end == p || kb < 0) return -1;
        return (int64_t)kb * 1024;
    }

    /* Pure parser for `/proc/meminfo` `MemAvailable:` line; returns bytes or -1. */
    static int64_t parse_mem_available_bytes(const char* text) {
        return parse_meminfo_kb_key(text, "MemAvailable:");
    }

    static int64_t parse_cma_free_bytes(const char* text) {
        return parse_meminfo_kb_key(text, "CmaFree:");
    }

    /* Pure parser for `/proc/buddyinfo`: sums ready order >= 9 (>= 2 MiB) free blocks
     * in bytes so callers avoid THP synchronous compaction stalls (Basalt memory_advise.cpp). */
    static int64_t parse_buddyinfo_ready_2m_bytes(const char* text) {
        if (!text) return 0;
        int64_t total_2m = 0;
        const char* p = text;
        while (*p) {
            const char* nl = std::strchr(p, '\n');
            const size_t len = nl ? (size_t)(nl - p) : std::strlen(p);
            const char* z = std::strstr(p, "zone ");
            if (z && (size_t)(z - p) < len) {
                /* Skip "zone <Name>" then parse up to 11 order counts (orders 0..10). */
                const char* q = z + 5;
                while ((size_t)(q - p) < len && (*q == ' ' || *q == '\t')) ++q;
                while ((size_t)(q - p) < len && *q != ' ' && *q != '\t') ++q;
                int order = 0;
                while ((size_t)(q - p) < len && order < 16) {
                    while ((size_t)(q - p) < len && (*q == ' ' || *q == '\t')) ++q;
                    if ((size_t)(q - p) >= len) break;
                    char* end = nullptr;
                    const long long cnt = std::strtoll(q, &end, 10);
                    if (!end || end == q) break;
                    if (order >= 9 && cnt > 0) total_2m += cnt * (1LL << (order - 9));
                    q = end;
                    ++order;
                }
            }
            if (!nl) break;
            p = nl + 1;
        }
        return total_2m * (2LL << 20);
    }

    MemoryPressure classify(double some_avg10, int64_t avail_bytes, double full_avg10 = 0.0) const {
        if ((some_avg10 >= cfg_.critical_avg10) || (full_avg10 >= 15.0) ||
            (avail_bytes >= 0 && avail_bytes < cfg_.critical_avail_b)) {
            return MemoryPressure::Critical;
        }
        if ((some_avg10 >= cfg_.moderate_avg10) || (full_avg10 >= 5.0) ||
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
            const double fv = parse_psi_full_avg10(buf);
            if (fv >= 0.0) s.full_avg10 = fv;
        }
        if (FILE* f = std::fopen("/proc/meminfo", "r")) {
            const size_t n = std::fread(buf, 1, sizeof(buf) - 1, f);
            buf[n] = '\0';
            std::fclose(f);
            s.avail_bytes = parse_mem_available_bytes(buf);
            s.cma_free_b  = parse_cma_free_bytes(buf);
        }
#endif
        s.level = classify(s.some_avg10, s.avail_bytes, s.full_avg10);
#if defined(__GLIBC__)
        if (s.level == MemoryPressure::Critical) ::malloc_trim(0);
#endif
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
