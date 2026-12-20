/* trace_ring.h -- Always-on lock-free Perfetto flight recorder (TraceRing) and live
 * decode-gap cause attribution (GapTracker / XGAP)
 * (ported from Basalt trace_ring.hpp, trace_recorder.hpp, and decode_gaps.hpp).
 *
 * When disabled, recording costs 1 relaxed atomic<bool> load. When enabled, each lane pushes
 * 32-byte events into a power-of-two ring buffer without locks and exports Chrome Trace JSON
 * compatible with https://ui.perfetto.dev on POST /v1/trace or --trace-gap-ms triggers.
 */
#pragma once

#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <unordered_map>
#include <vector>

namespace rad::diag {

struct alignas(32) TraceEvent {
    uint64_t ts_ns   = 0;
    uint32_t dur_us  = 0;
    uint16_t lane    = 0;
    uint8_t  phase   = 'X';   /* 'X' complete, 'B' begin, 'E' end, 'i' instant */
    uint8_t  cat     = 0;
    uint64_t arg0    = 0;
    const char* name = nullptr;
};
static_assert(sizeof(TraceEvent) == 32, "TraceEvent must remain 32 bytes");

class TraceRing {
public:
    static constexpr size_t kLanes     = 16;
    static constexpr size_t kLaneSlots = 1024;  /* power of two -> 32 KiB/lane, 512 KiB total */
    static constexpr size_t kLaneMask  = kLaneSlots - 1;

    static TraceRing& instance() {
        static TraceRing ring;
        return ring;
    }

    void set_enabled(bool on) { enabled_.store(on, std::memory_order_release); }
    bool enabled() const { return enabled_.load(std::memory_order_relaxed); }

    /* Zero-lock O(1) event record (1 relaxed load when disabled). */
    void record(uint16_t lane, const char* name, uint64_t ts_ns, uint32_t dur_us = 0,
                uint8_t phase = 'X', uint64_t arg0 = 0) {
        if (!enabled_.load(std::memory_order_relaxed)) return;
        const size_t l = (size_t)lane & (kLanes - 1);
        const uint64_t idx = write_pos_[l].fetch_add(1, std::memory_order_relaxed);
        TraceEvent& ev = buf_[l][idx & kLaneMask];
        ev.ts_ns = ts_ns;
        ev.dur_us = dur_us;
        ev.lane = (uint16_t)l;
        ev.phase = phase;
        ev.cat = 0;
        ev.arg0 = arg0;
        ev.name = name;
    }

    void clear() {
        for (size_t l = 0; l < kLanes; ++l) {
            write_pos_[l].store(0, std::memory_order_relaxed);
            for (size_t i = 0; i < kLaneSlots; ++i) buf_[l][i] = TraceEvent{};
        }
    }

    /* Snapshot all recorded events into Chrome Trace Event JSON for ui.perfetto.dev. */
    std::string dump_perfetto_json() const {
        std::string out = "{\"traceEvents\":[";
        bool first = true;
        char tmp[256];
        for (size_t l = 0; l < kLanes; ++l) {
            const uint64_t wp = write_pos_[l].load(std::memory_order_acquire);
            const uint64_t count = wp < kLaneSlots ? wp : kLaneSlots;
            const uint64_t start = wp - count;
            for (uint64_t seq = start; seq < wp; ++seq) {
                const TraceEvent& ev = buf_[l][seq & kLaneMask];
                if (!ev.name) continue;
                if (!first) out.push_back(',');
                first = false;
                const double ts_us = (double)ev.ts_ns * 1e-3;
                std::snprintf(tmp, sizeof tmp,
                              "{\"name\":\"%s\",\"ph\":\"%c\",\"pid\":1,\"tid\":%u,"
                              "\"ts\":%.3f,\"dur\":%u,\"args\":{\"arg0\":%llu}}",
                              ev.name, (char)ev.phase, (unsigned)ev.lane, ts_us,
                              (unsigned)ev.dur_us, (unsigned long long)ev.arg0);
                out.append(tmp);
            }
        }
        out.append("]}");
        return out;
    }

private:
    std::atomic<bool> enabled_{ false };
    std::atomic<uint64_t> write_pos_[kLanes]{};
    TraceEvent buf_[kLanes][kLaneSlots]{};
};

/* ================================================================== Live Decode-Gap Attribution */
enum class GapCause : uint8_t {
    WindowGpu = 0,
    CpuOffload,
    Kv,
    Emit,
    Idle,
    Command,
    Other,
};

inline const char* gap_cause_name(GapCause c) {
    switch (c) {
        case GapCause::WindowGpu:  return "window_gpu";
        case GapCause::CpuOffload: return "cpu_offload";
        case GapCause::Kv:         return "kv";
        case GapCause::Emit:       return "emit";
        case GapCause::Idle:       return "idle";
        case GapCause::Command:    return "command";
        default:                   return "other";
    }
}

struct GapBreakdown {
    double window_gpu_ms  = 0.0;
    double cpu_offload_ms = 0.0;
    double kv_ms          = 0.0;
    double emit_ms        = 0.0;
    double idle_ms        = 0.0;
    double command_ms     = 0.0;
    double total_ms       = 0.0;
};

/* Attribute an over-threshold decode ITL gap to its dominant sub-phase. */
inline GapCause classify_decode_gap(const GapBreakdown& b) {
    const double accounted = b.window_gpu_ms + b.cpu_offload_ms + b.kv_ms +
                             b.emit_ms + b.idle_ms + b.command_ms;
    const double other_ms = std::max(0.0, b.total_ms - accounted);
    struct Pair { GapCause c; double ms; };
    const Pair ps[7] = {
        { GapCause::WindowGpu,  b.window_gpu_ms },
        { GapCause::CpuOffload, b.cpu_offload_ms },
        { GapCause::Kv,         b.kv_ms },
        { GapCause::Emit,       b.emit_ms },
        { GapCause::Idle,       b.idle_ms },
        { GapCause::Command,    b.command_ms },
        { GapCause::Other,      other_ms },
    };
    GapCause best = GapCause::Other;
    double best_ms = -1.0;
    for (const auto& p : ps) {
        if (p.ms > best_ms) { best_ms = p.ms; best = p.c; }
    }
    return best;
}

/* Rate-limited XGAP reporter (Basalt decode_gaps.hpp:29-357):
 * Max 1 warning per (slot, cause) per second, and 1000 warnings per rolling hour. */
class GapWarnings {
public:
    double threshold_ms   = 150.0;
    int    max_per_hour   = 1000;

    bool should_emit(int slot, GapCause cause, uint64_t now_ns, double total_ms) {
        if (total_ms < threshold_ms) return false;
        if (hour_start_ns_ == 0 || now_ns - hour_start_ns_ >= 3600ull * 1000000000ull) {
            hour_start_ns_ = now_ns;
            hour_count_ = 0;
        }
        if (hour_count_ >= max_per_hour) return false;
        const uint64_t key = ((uint64_t)(uint32_t)slot << 8) | (uint64_t)cause;
        auto it = last_emit_ns_.find(key);
        if (it != last_emit_ns_.end() && now_ns - it->second < 1000000000ull) return false;
        last_emit_ns_[key] = now_ns;
        ++hour_count_;
        return true;
    }

    static std::string format_xgap(int slot, GapCause cause, const GapBreakdown& b) {
        char buf[256];
        std::snprintf(buf, sizeof buf,
                      "XGAP slot=%d cause=%s total_ms=%.1f gpu=%.1f cpu=%.1f kv=%.1f emit=%.1f",
                      slot, gap_cause_name(cause), b.total_ms, b.window_gpu_ms,
                      b.cpu_offload_ms, b.kv_ms, b.emit_ms);
        return std::string(buf);
    }

private:
    uint64_t hour_start_ns_ = 0;
    int      hour_count_    = 0;
    std::unordered_map<uint64_t, uint64_t> last_emit_ns_;
};

}  // namespace rad::diag
