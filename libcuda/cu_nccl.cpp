// SPDX-License-Identifier: Apache-2.0
/* cu_nccl.cpp -- Runtime dlopen("libnccl.so.2") bridge with per-tp_group rendezvous. */
#include "cu_nccl.h"

#include <arpa/inet.h>
#include <condition_variable>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <map>
#include <memory>
#include <mutex>
#include <netdb.h>
#include <sys/socket.h>
#include <unistd.h>

namespace {

/* ABI-stable NCCL 2.x definitions (no compile-time nccl.h required). */
using ncclComm_t = void*;
enum ncclResult_t : int { ncclSuccess = 0 };
enum ncclDataType_t : int {
    ncclInt8     = 0,
    ncclUint8    = 1,
    ncclFloat16  = 6,
    ncclFloat32  = 7,
    ncclBfloat16 = 9,
};
enum ncclRedOp_t : int { ncclSum = 0 };

struct ncclUniqueId {
    char internal[128];
};

using FnGetUniqueId  = ncclResult_t (*)(ncclUniqueId*);
using FnCommInitRank = ncclResult_t (*)(ncclComm_t*, int, ncclUniqueId, int);
using FnCommDestroy  = ncclResult_t (*)(ncclComm_t);
using FnAllReduce    = ncclResult_t (*)(const void*, void*, size_t, ncclDataType_t, ncclRedOp_t,
                                        ncclComm_t, cudaStream_t);
using FnAllGather    = ncclResult_t (*)(const void*, void*, size_t, ncclDataType_t,
                                        ncclComm_t, cudaStream_t);

struct NcclLib {
    void*          handle       = nullptr;
    FnGetUniqueId  get_uid      = nullptr;
    FnCommInitRank comm_init    = nullptr;
    FnCommDestroy  comm_destroy = nullptr;
    FnAllReduce    all_reduce   = nullptr;
    FnAllGather    all_gather   = nullptr;
    bool           ok           = false;

    NcclLib() {
        const char* env = std::getenv("RADIANCE_CUDA_NCCL");
        if (env && env[0] == '0' && env[1] == '\0') return;
        handle = dlopen("libnccl.so.2", RTLD_LAZY | RTLD_LOCAL);
        if (!handle) handle = dlopen("libnccl.so", RTLD_LAZY | RTLD_LOCAL);
        if (!handle) return;
        get_uid      = reinterpret_cast<FnGetUniqueId>(dlsym(handle, "ncclGetUniqueId"));
        comm_init    = reinterpret_cast<FnCommInitRank>(dlsym(handle, "ncclCommInitRank"));
        comm_destroy = reinterpret_cast<FnCommDestroy>(dlsym(handle, "ncclCommDestroy"));
        all_reduce   = reinterpret_cast<FnAllReduce>(dlsym(handle, "ncclAllReduce"));
        all_gather   = reinterpret_cast<FnAllGather>(dlsym(handle, "ncclAllGather"));
        ok = get_uid && comm_init && comm_destroy && all_reduce && all_gather;
        if (!ok) {
            dlclose(handle);
            handle = nullptr;
        }
    }
};

const NcclLib& nccl_lib() {
    static const NcclLib lib;
    return lib;
}

struct NcclGroupRv {
    std::mutex              mu;
    std::condition_variable cv;
    ncclUniqueId            uid{};
    bool                    uid_ready = false;
    bool                    failed    = false;
    int                     arrived   = 0;
    int                     epoch     = 0;
};

std::mutex g_nccl_mu;
std::map<std::pair<long long, int>, std::unique_ptr<NcclGroupRv>> g_nccl_rvs;

NcclGroupRv& group_rv(long long tp_group, int world) {
    std::lock_guard<std::mutex> lk(g_nccl_mu);
    auto& p = g_nccl_rvs[{ tp_group, world }];
    if (!p) p.reset(new NcclGroupRv());
    return *p;
}

bool stream_capturing(cudaStream_t stream) {
    cudaStreamCaptureStatus st = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(stream, &st) != cudaSuccess) {
        (void)cudaGetLastError();
        return true;
    }
    return st != cudaStreamCaptureStatusNone;
}

}  // namespace

struct CuNcclComm {
    ncclComm_t comm     = nullptr;
    long long  tp_group = 0;
    int        rank     = 0;
    int        world    = 0;
    int        dev      = 0;
    int        refs     = 1;
};

namespace {

struct NcclCommKey {
    long long tp_group;
    int       world;
    int       dev;
    bool operator<(const NcclCommKey& o) const {
        if (tp_group != o.tp_group) return tp_group < o.tp_group;
        if (world != o.world) return world < o.world;
        return dev < o.dev;
    }
};

std::map<NcclCommKey, CuNcclComm*> g_nccl_comms;

}  // namespace

bool cu_nccl_available(void) { return nccl_lib().ok; }

bool cu_nccl_ar_enabled(void) {
    if (!nccl_lib().ok) return false;
    const char* env = std::getenv("RADIANCE_CUDA_NCCL");
    return env && env[0] == '1' && env[1] == '\0';
}

CuNcclComm* cu_nccl_comm_acquire(long long tp_group, int rank, int world, int dev) {
    const NcclLib& lib = nccl_lib();
    if (!lib.ok || world < 2 || rank < 0 || rank >= world) return nullptr;

    const NcclCommKey key{ tp_group, world, dev };
    {
        std::lock_guard<std::mutex> lk(g_nccl_mu);
        auto it = g_nccl_comms.find(key);
        if (it != g_nccl_comms.end() && it->second && it->second->rank == rank) {
            it->second->refs++;
            return it->second;
        }
    }

    /* Multi-node TP bootstrap:
     *   1) RADIANCE_NCCL_UNIQUE_ID=<256 hex chars>: pre-shared ncclUniqueId across nodes.
     *   2) RADIANCE_MASTER_ADDR + RADIANCE_MASTER_PORT: rank 0 generates ncclUniqueId and
     *      distributes it over TCP to ranks 1..world-1.
     *   3) Default: single-node in-process thread rendezvous via NcclGroupRv. */
    ncclUniqueId uid{};
    bool got_uid = false;
    if (const char* hex = std::getenv("RADIANCE_NCCL_UNIQUE_ID"); hex && std::strlen(hex) == 256) {
        auto hex_nibble = [](char c) -> int {
            if (c >= '0' && c <= '9') return c - '0';
            if (c >= 'a' && c <= 'f') return c - 'a' + 10;
            if (c >= 'A' && c <= 'F') return c - 'A' + 10;
            return -1;
        };
        bool ok_hex = true;
        for (int i = 0; i < 128; ++i) {
            const int hi = hex_nibble(hex[2 * i]);
            const int lo = hex_nibble(hex[2 * i + 1]);
            if (hi < 0 || lo < 0) { ok_hex = false; break; }
            uid.internal[i] = (char)((hi << 4) | lo);
        }
        if (ok_hex) got_uid = true;
    }
    if (!got_uid) {
        const char* maddr = std::getenv("RADIANCE_MASTER_ADDR");
        const char* mport = std::getenv("RADIANCE_MASTER_PORT");
        if (maddr && *maddr && mport && *mport) {
            const int port = std::atoi(mport);
            if (port > 0 && port < 65536) {
                if (rank == 0) {
                    if (lib.get_uid(&uid) != ncclSuccess) return nullptr;
                    const int lfd = ::socket(AF_INET, SOCK_STREAM, 0);
                    if (lfd >= 0) {
                        int one = 1;
                        ::setsockopt(lfd, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));
                        sockaddr_in sa{};
                        sa.sin_family = AF_INET;
                        sa.sin_port = htons((uint16_t)port);
                        sa.sin_addr.s_addr = INADDR_ANY;
                        if (::bind(lfd, (sockaddr*)&sa, sizeof(sa)) == 0 && ::listen(lfd, world) == 0) {
                            bool all_sent = true;
                            for (int peer = 1; peer < world; ++peer) {
                                const int cfd = ::accept(lfd, nullptr, nullptr);
                                if (cfd < 0) { all_sent = false; break; }
                                size_t off = 0;
                                while (off < sizeof(uid.internal)) {
                                    const ssize_t n = ::send(cfd, uid.internal + off, sizeof(uid.internal) - off, MSG_NOSIGNAL);
                                    if (n <= 0) { all_sent = false; break; }
                                    off += (size_t)n;
                                }
                                ::close(cfd);
                                if (!all_sent) break;
                            }
                            got_uid = all_sent;
                        }
                        ::close(lfd);
                    }
                    if (!got_uid) return nullptr;
                } else {
                    addrinfo hints{};
                    hints.ai_family = AF_INET;
                    hints.ai_socktype = SOCK_STREAM;
                    addrinfo* res = nullptr;
                    if (::getaddrinfo(maddr, mport, &hints, &res) == 0 && res) {
                        for (int attempt = 0; attempt < 150 && !got_uid; ++attempt) {
                            const int cfd = ::socket(res->ai_family, res->ai_socktype, res->ai_protocol);
                            if (cfd >= 0) {
                                if (::connect(cfd, res->ai_addr, res->ai_addrlen) == 0) {
                                    size_t off = 0;
                                    while (off < sizeof(uid.internal)) {
                                        const ssize_t n = ::recv(cfd, uid.internal + off, sizeof(uid.internal) - off, 0);
                                        if (n <= 0) break;
                                        off += (size_t)n;
                                    }
                                    if (off == sizeof(uid.internal)) got_uid = true;
                                }
                                ::close(cfd);
                            }
                            if (!got_uid) ::usleep(100000);
                        }
                        ::freeaddrinfo(res);
                    }
                    if (!got_uid) return nullptr;
                }
            }
        }
    }
    if (!got_uid) {
        /* Exchange ncclUniqueId across ranks of this tp_group (only when all ranks have distinct
         * physical devices — NCCL rejects duplicate device ordinals in one communicator). */
        NcclGroupRv& rv = group_rv(tp_group, world);
        std::unique_lock<std::mutex> lk(rv.mu);
        const int ep = rv.epoch;
        if (rank == 0) {
            rv.failed = (lib.get_uid(&rv.uid) != ncclSuccess);
            rv.uid_ready = true;
            rv.cv.notify_all();
        } else {
            rv.cv.wait(lk, [&] { return rv.uid_ready || rv.epoch != ep; });
        }
        const bool bad = rv.failed;
        uid = rv.uid;
        if (++rv.arrived == world) {
            rv.arrived = 0;
            rv.uid_ready = false;
            rv.failed = false;
            rv.epoch++;
            rv.cv.notify_all();
        } else {
            rv.cv.wait(lk, [&] { return rv.epoch != ep; });
        }
        if (bad) return nullptr;
    }

    int prev = -1;
    (void)cudaGetDevice(&prev);
    if (cudaSetDevice(dev) != cudaSuccess) {
        (void)cudaGetLastError();
        return nullptr;
    }
    ncclComm_t comm = nullptr;
    const ncclResult_t rc = lib.comm_init(&comm, world, uid, rank);
    if (prev >= 0 && prev != dev) (void)cudaSetDevice(prev);
    if (rc != ncclSuccess || !comm) return nullptr;

    auto* out = new (std::nothrow) CuNcclComm{ comm, tp_group, rank, world, dev, 1 };
    if (!out) {
        (void)lib.comm_destroy(comm);
        return nullptr;
    }
    {
        std::lock_guard<std::mutex> lk(g_nccl_mu);
        auto it = g_nccl_comms.find(key);
        if (it != g_nccl_comms.end() && it->second && it->second->rank == rank) {
            it->second->refs++;
            CuNcclComm* shared = it->second;
            int p2 = -1;
            (void)cudaGetDevice(&p2);
            (void)cudaSetDevice(dev);
            (void)lib.comm_destroy(comm);
            if (p2 >= 0 && p2 != dev) (void)cudaSetDevice(p2);
            delete out;
            return shared;
        }
        g_nccl_comms[key] = out;
    }
    return out;
}

void cu_nccl_comm_release(CuNcclComm* comm) {
    if (!comm) return;
    bool destroy = false;
    {
        std::lock_guard<std::mutex> lk(g_nccl_mu);
        if (--comm->refs <= 0) {
            const NcclCommKey key{ comm->tp_group, comm->world, comm->dev };
            auto it = g_nccl_comms.find(key);
            if (it != g_nccl_comms.end() && it->second == comm) g_nccl_comms.erase(it);
            destroy = true;
        }
    }
    if (!destroy) return;
    if (comm->comm && nccl_lib().ok) {
        int prev = -1;
        (void)cudaGetDevice(&prev);
        (void)cudaSetDevice(comm->dev);
        (void)nccl_lib().comm_destroy(comm->comm);
        if (prev >= 0 && prev != comm->dev) (void)cudaSetDevice(prev);
    }
    delete comm;
}

void cu_nccl_shutdown(void) {
    std::map<NcclCommKey, CuNcclComm*> leftover;
    {
        std::lock_guard<std::mutex> lk(g_nccl_mu);
        leftover.swap(g_nccl_comms);
        g_nccl_rvs.clear();
    }
    for (auto& kv : leftover) {
        CuNcclComm* c = kv.second;
        if (!c) continue;
        if (c->comm && nccl_lib().ok) {
            int prev = -1;
            (void)cudaGetDevice(&prev);
            (void)cudaSetDevice(c->dev);
            (void)nccl_lib().comm_destroy(c->comm);
            if (prev >= 0 && prev != c->dev) (void)cudaSetDevice(prev);
        }
        delete c;
    }
}

int cu_nccl_all_gather_bytes(CuNcclComm* comm, const void* sendbuf, void* recvbuf,
                             size_t send_bytes, cudaStream_t stream) {
    const NcclLib& lib = nccl_lib();
    if (!comm || !comm->comm || !lib.ok || stream_capturing(stream)) return -1;
    return lib.all_gather(sendbuf, recvbuf, send_bytes, ncclUint8, comm->comm, stream) ==
                   ncclSuccess
               ? 0
               : -1;
}

int cu_nccl_all_reduce_sum(CuNcclComm* comm, const void* sendbuf, void* recvbuf,
                           size_t numel, int dtype, cudaStream_t stream) {
    const NcclLib& lib = nccl_lib();
    if (!comm || !comm->comm || !lib.ok || stream_capturing(stream)) return -1;
    ncclDataType_t nt = ncclBfloat16;
    if (dtype == 0) nt = ncclBfloat16;
    else if (dtype == 1) nt = ncclFloat16;
    else if (dtype == 2) nt = ncclFloat32;
    else return -1;
    return lib.all_reduce(sendbuf, recvbuf, numel, nt, ncclSum, comm->comm, stream) == ncclSuccess
               ? 0
               : -1;
}
