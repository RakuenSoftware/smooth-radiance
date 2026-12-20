/* socket_hardening.h -- Linux TCP keepalive + TCP_USER_TIMEOUT + POLLRDHUP dead-peer detection,
 * total pre-auth Slowloris header deadline, --api-key-file loader, and --web-port admin/API split
 * (ported from Neroued/ninfer src/serve/http_transport.cpp:36-41,108-120 &
 *  Basalt serve/handler_body.py:16-24,60-115, serve/handler.py:86-112).
 */
#pragma once

#include <chrono>
#include <cstdint>
#include <fstream>
#include <string>
#include <string_view>

#if defined(__linux__)
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <sys/socket.h>
#endif

namespace rad::server {

struct TcpKeepaliveConfig {
    int keep_idle_s      = 10;     /* TCP_KEEPIDLE: start probes after 10 s idle */
    int keep_intvl_s     = 3;      /* TCP_KEEPINTVL: probe every 3 s */
    int keep_cnt         = 3;      /* TCP_KEEPCNT: drop after 3 failed probes */
    int user_timeout_ms  = 15000;  /* TCP_USER_TIMEOUT: abort unacked writes after 15 s */
};

/* Apply aggressive TCP keepalive + TCP_USER_TIMEOUT on a Linux socket so dropped Wi-Fi/NAT
 * clients free GPU decode slots within seconds instead of leaking zombie slots. */
inline bool apply_tcp_keepalive(int fd, const TcpKeepaliveConfig& cfg = {}) {
    if (fd < 0) return false;
#if defined(__linux__)
    int on = 1;
    bool ok = (::setsockopt(fd, SOL_SOCKET, SO_KEEPALIVE, &on, sizeof(on)) == 0);
#ifdef TCP_KEEPIDLE
    if (cfg.keep_idle_s > 0)
        ok = (::setsockopt(fd, IPPROTO_TCP, TCP_KEEPIDLE, &cfg.keep_idle_s,
                           sizeof(cfg.keep_idle_s)) == 0) && ok;
#endif
#ifdef TCP_KEEPINTVL
    if (cfg.keep_intvl_s > 0)
        ok = (::setsockopt(fd, IPPROTO_TCP, TCP_KEEPINTVL, &cfg.keep_intvl_s,
                           sizeof(cfg.keep_intvl_s)) == 0) && ok;
#endif
#ifdef TCP_KEEPCNT
    if (cfg.keep_cnt > 0)
        ok = (::setsockopt(fd, IPPROTO_TCP, TCP_KEEPCNT, &cfg.keep_cnt,
                           sizeof(cfg.keep_cnt)) == 0) && ok;
#endif
#ifdef TCP_USER_TIMEOUT
    if (cfg.user_timeout_ms > 0) {
        unsigned int ut = (unsigned int)cfg.user_timeout_ms;
        ok = (::setsockopt(fd, IPPROTO_TCP, TCP_USER_TIMEOUT, &ut, sizeof(ut)) == 0) && ok;
    }
#endif
    return ok;
#else
    (void)cfg;
    return false;
#endif
}

/* Non-blocking peer-disconnect check using POLLRDHUP (catches peer FIN even when unread trailing
 * bytes cause MSG_PEEK to keep returning > 0 bytes). */
inline bool peer_closed_pollrdhup(int fd) {
    if (fd < 0) return true;
#if defined(__linux__) && defined(POLLRDHUP)
    struct pollfd pfd{};
    pfd.fd = fd;
    pfd.events = POLLRDHUP;
    const int rc = ::poll(&pfd, 1, 0);
    if (rc > 0 && (pfd.revents & (POLLRDHUP | POLLHUP | POLLERR | POLLNVAL))) return true;
    return false;
#else
    return false;
#endif
}

/* Monotonic total pre-auth Slowloris header deadline (Basalt HTTP_HEAD_S = 30s):
 * Unlike per-read socket timeouts (which a 1-byte/sec client bypasses indefinitely), tracks total
 * elapsed monotonic wall time from connection accept / request start. */
struct HeaderDeadline {
    uint64_t start_ns    = 0;
    uint64_t deadline_ns = 30ull * 1000000000ull;

    static uint64_t now_ns() {
        return (uint64_t)std::chrono::duration_cast<std::chrono::nanoseconds>(
                   std::chrono::steady_clock::now().time_since_epoch())
            .count();
    }

    void reset(double seconds = 30.0, uint64_t now = 0) {
        start_ns = now ? now : now_ns();
        deadline_ns = seconds > 0.0 ? (uint64_t)(seconds * 1e9) : 0ull;
    }

    bool expired(uint64_t now = 0) const {
        if (deadline_ns == 0) return false;
        const uint64_t t = now ? now : now_ns();
        return t >= start_ns && (t - start_ns) >= deadline_ns;
    }

    int remaining_ms(uint64_t now = 0) const {
        if (deadline_ns == 0) return 0;
        const uint64_t t = now ? now : now_ns();
        if (t <= start_ns) return (int)(deadline_ns / 1000000ull);
        const uint64_t el = t - start_ns;
        if (el >= deadline_ns) return 0;
        return (int)((deadline_ns - el) / 1000000ull);
    }
};

/* Load API key from a file (--api-key-file) so secrets never leak in /proc/<pid>/cmdline.
 * Trims leading/trailing ASCII whitespace and newlines. Returns false if file cannot be read
 * or yields an empty key. */
inline bool load_api_key_file(const std::string& path, std::string* key_out) {
    if (!key_out || path.empty()) return false;
    std::ifstream f(path);
    if (!f.is_open()) return false;
    std::string raw((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
    size_t a = 0;
    while (a < raw.size() && (raw[a] == ' ' || raw[a] == '\t' || raw[a] == '\r' || raw[a] == '\n'))
        ++a;
    size_t b = raw.size();
    while (b > a && (raw[b - 1] == ' ' || raw[b - 1] == '\t' || raw[b - 1] == '\r' || raw[b - 1] == '\n'))
        --b;
    if (b <= a) return false;
    *key_out = raw.substr(a, b - a);
    return true;
}

/* Admin vs API route surface classifier (--web-port / --web-host split, Basalt handler.py:86-112):
 *   - Shared routes (/health, /v1/health, /healthz, /ping, /openapi.json) answer on BOTH ports.
 *   - Admin/Web routes (/admin/..., /dashboard..., /diagnostics, /v1/trace, /reset_prefix_cache,
 *     /v1/load_lora_adapter, /v1/unload_lora_adapter, /props, /server_info, /metrics) answer on
 *     the web/admin port (and return 404 on the API port when --web-port split is active).
 *   - Client inference routes (/v1/..., /chat/..., /completions, /responses, /tokenize, etc.)
 *     answer on the API port (and return 404 on the web port when split is active). */
enum class RouteSurface : uint8_t {
    Shared = 0,
    Api    = 1,
    Web    = 2,
};

inline RouteSurface classify_route_surface(std::string_view path) {
    if (path == "/health" || path == "/v1/health" || path == "/healthz" ||
        path == "/ping" || path == "/openapi.json" || path == "/version") {
        return RouteSurface::Shared;
    }
    if (path.starts_with("/admin/") || path.starts_with("/dashboard") ||
        path == "/" || path == "/diagnostics" || path == "/v1/trace" ||
        path == "/reset_prefix_cache" || path == "/v1/load_lora_adapter" ||
        path == "/v1/unload_lora_adapter" || path == "/props" ||
        path == "/server_info" || path == "/metrics" || path == "/sessions") {
        return RouteSurface::Web;
    }
    return RouteSurface::Api;
}

inline bool route_allowed_on_port(std::string_view path, bool is_web_port, bool split_enabled) {
    if (!split_enabled) return true;
    const RouteSurface s = classify_route_surface(path);
    if (s == RouteSurface::Shared) return true;
    return is_web_port ? (s == RouteSurface::Web) : (s == RouteSurface::Api);
}

}  // namespace rad::server
