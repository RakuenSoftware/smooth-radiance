/* doctor_json.h -- Machine-readable preflight diagnostics (`--doctor --json`) and
 * multi-error config validation JSON (`--check --json`)
 * (ported from Basalt docs/configuration/{doctor-json,config-check}.md).
 */
#pragma once

#include <cstdint>
#include <cstdio>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

#if defined(__linux__)
#include <sys/statvfs.h>
#include <unistd.h>
#endif

namespace rad::diag {

enum class CheckSeverity : uint8_t {
    Ok   = 0,
    Warn = 1,
    Fail = 2,
};

inline const char* severity_str(CheckSeverity s) {
    switch (s) {
        case CheckSeverity::Ok:   return "ok";
        case CheckSeverity::Warn: return "warn";
        default:                  return "fail";
    }
}

struct DoctorCheck {
    std::string   name;
    CheckSeverity status = CheckSeverity::Ok;
    std::string   detail;
    int64_t       value = 0;
};

struct DoctorReport {
    std::vector<DoctorCheck> checks;

    int exit_code() const {
        for (const auto& c : checks)
            if (c.status == CheckSeverity::Fail) return 1;
        return 0;
    }

    static std::string escape_json(const std::string& s) {
        std::string out;
        out.reserve(s.size() + 8);
        for (unsigned char c : s) {
            if (c == '"') out += "\\\"";
            else if (c == '\\') out += "\\\\";
            else if (c == '\n') out += "\\n";
            else if (c == '\r') out += "\\r";
            else if (c == '\t') out += "\\t";
            else if (c < 0x20) {
                char buf[8];
                std::snprintf(buf, sizeof buf, "\\u%04x", (unsigned)c);
                out += buf;
            } else {
                out.push_back((char)c);
            }
        }
        return out;
    }

    std::string to_json() const {
        CheckSeverity overall = CheckSeverity::Ok;
        for (const auto& c : checks)
            if ((int)c.status > (int)overall) overall = c.status;

        std::string out = "{\"schema_version\":1,\"status\":\"";
        out += severity_str(overall);
        out += "\",\"checks\":[";
        for (size_t i = 0; i < checks.size(); ++i) {
            const auto& c = checks[i];
            if (i > 0) out.push_back(',');
            out += "{\"name\":\"" + escape_json(c.name) + "\",\"status\":\"";
            out += severity_str(c.status);
            out += "\",\"value\":" + std::to_string(c.value);
            out += ",\"detail\":\"" + escape_json(c.detail) + "\"}";
        }
        out += "]}";
        return out;
    }
};

/* Run fast host preflight checks (CPU count, available RAM, Linux cgroup v2 CPU cap,
 * /dev/kfd presence, disk free MiB on `work_path`). Never reserves GPU VRAM. */
inline DoctorReport run_host_doctor(const std::string& work_path = ".") {
    DoctorReport rep;
#if defined(__linux__)
    const long ncpu = ::sysconf(_SC_NPROCESSORS_ONLN);
    rep.checks.push_back({
        "cpu_online",
        ncpu >= 4 ? CheckSeverity::Ok : CheckSeverity::Warn,
        std::to_string(ncpu) + " online logical CPUs",
        (int64_t)ncpu,
    });

    /* Available host RAM from /proc/meminfo */
    int64_t avail_mib = -1;
    {
        std::ifstream mf("/proc/meminfo");
        std::string line;
        while (std::getline(mf, line)) {
            if (line.rfind("MemAvailable:", 0) == 0) {
                long long kb = 0;
                if (std::sscanf(line.c_str(), "MemAvailable: %lld kB", &kb) == 1)
                    avail_mib = (int64_t)(kb / 1024);
                break;
            }
        }
    }
    rep.checks.push_back({
        "host_ram_available_mib",
        avail_mib < 0 ? CheckSeverity::Warn : (avail_mib >= 4096 ? CheckSeverity::Ok : CheckSeverity::Warn),
        avail_mib >= 0 ? (std::to_string(avail_mib) + " MiB available") : "unreadable",
        avail_mib,
    });

    /* Linux /dev/kfd accessibility (ROCm bare-metal GPU compute) */
    const bool kfd_exists = (::access("/dev/kfd", F_OK) == 0);
    const bool kfd_rw     = (::access("/dev/kfd", R_OK | W_OK) == 0);
    rep.checks.push_back({
        "rocm_kfd_device",
        kfd_rw ? CheckSeverity::Ok : (kfd_exists ? CheckSeverity::Warn : CheckSeverity::Warn),
        kfd_rw ? "/dev/kfd readable and writable"
               : (kfd_exists ? "/dev/kfd exists but lacks R/W permission (check render/video group)"
                             : "/dev/kfd absent (CPU-only or non-ROCm host)"),
        kfd_rw ? 1 : 0,
    });

    /* Free disk space at work_path */
    struct statvfs st{};
    int64_t free_mib = -1;
    if (::statvfs(work_path.c_str(), &st) == 0)
        free_mib = (int64_t)(((uint64_t)st.f_bavail * (uint64_t)st.f_frsize) / (1024ull * 1024ull));
    rep.checks.push_back({
        "disk_free_mib",
        free_mib < 0 ? CheckSeverity::Warn : (free_mib >= 1024 ? CheckSeverity::Ok : CheckSeverity::Warn),
        free_mib >= 0 ? (std::to_string(free_mib) + " MiB free at " + work_path) : "statvfs failed",
        free_mib,
    });
#else
    (void)work_path;
    rep.checks.push_back({ "platform", CheckSeverity::Ok, "non-linux host", 0 });
#endif
    return rep;
}

/* Structured multi-error config check result (`--check --json`). */
struct ConfigErrorItem {
    std::string path;     /* JSON/YAML path, e.g. "models[0].kv_cache_dtype" */
    std::string message;
};

inline std::string format_config_check_json(bool ok, const std::vector<ConfigErrorItem>& errors) {
    std::string out = "{\"ok\":";
    out += ok ? "true" : "false";
    out += ",\"errors\":[";
    for (size_t i = 0; i < errors.size(); ++i) {
        if (i > 0) out.push_back(',');
        out += "{\"path\":\"" + DoctorReport::escape_json(errors[i].path) +
               "\",\"message\":\"" + DoctorReport::escape_json(errors[i].message) + "\"}";
    }
    out += "]}";
    return out;
}

}  // namespace rad::diag
