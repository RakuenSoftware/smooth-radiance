// SPDX-License-Identifier: Apache-2.0
/* libxpu/xpu_collectives.cpp -- Native Intel XPU multi-GPU collectives (world_size 2..8).
 *
 * Implements:
 *   - all_reduce               (bf16/f16/f32, exact ascending-rank sum)
 *   - all_gather               (bf16/f16/f32/i32/u32, flat & row-interleaved)
 *   - ar_rmsnorm               (fused exact AR + optional residual + RMSNorm -> bf16)
 *   - ar_rmsnorm_quant_fp8     (fused exact AR + optional residual + RMSNorm + FP8 E4M3 g128)
 *   - ar_rmsnorm_had_quant_i8g (fused exact AR + optional residual + RMSNorm + FWHT-128 + i8 g128/256)
 *
 * Transport:
 *   - Uses shared-context SYCL USM coherent host-allocated mailboxes (`sycl::aligned_alloc_host`)
 *     or P2P device USM (`sycl::aligned_alloc_device`) when every peer pair supports
 *     `ext_oneapi_can_access_peer`.
 *   - Device-side per-group sequence counters + double-buffered parity slots keep every collective
 *     100% safe for SYCL command_graph capture & replay with zero host synchronization on replay.
 */
#include "xpu_common.h"
#include "xpu_plugin.h"
#include "xpu_vllm_infra.h"

#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <cstring>
#include <map>
#include <memory>
#include <mutex>
#include <vector>

namespace {

using namespace xpu;

constexpr int     kMaxRanks     = 8;
constexpr int     kMaxBlocks    = 32;
constexpr int     kArWg         = 128;
constexpr int64_t kMaxSlotBytes = 16ll * 1024ll * 1024ll;

struct XpuPeerTable {
    uint8_t*  scratch[kMaxRanks];
    uint32_t* flags[kMaxRanks];
};

struct XpuCommGroup {
    std::mutex              mu;
    std::condition_variable cv;
    int                     world      = 0;
    int                     registered = 0;
    bool                    ready      = false;
    bool                    failed     = false;
    bool                    use_p2p    = false;
    int64_t                 slot_bytes = 0;
    sycl::context*          ctx        = nullptr;
    sycl::device            devs[kMaxRanks];
    uint8_t*                scratch[kMaxRanks]  = {};
    uint32_t*               flags[kMaxRanks]    = {};
    uint32_t*               seq_ctrs[kMaxRanks] = {};
};

std::mutex g_xcomm_mu;
std::map<std::pair<long long, int>, std::shared_ptr<XpuCommGroup>> g_xcomms;

std::shared_ptr<XpuCommGroup> get_comm_group(sycl::queue& q, long long tp_group,
                                             int rank, int world, int64_t need_bytes) {
    if (rank < 0 || rank >= world || world < 2 || world > kMaxRanks) return nullptr;
    const int64_t want_slot = std::min<int64_t>(
        kMaxSlotBytes, std::max<int64_t>(1ll << 20, ((need_bytes + 4095ll) & ~4095ll)));

    std::shared_ptr<XpuCommGroup> grp;
    {
        std::lock_guard<std::mutex> lk(g_xcomm_mu);
        auto& slot = g_xcomms[{ tp_group, world }];
        if (!slot || (slot->ready && slot->slot_bytes < want_slot)) {
            slot = std::make_shared<XpuCommGroup>();
            slot->world = world;
            slot->slot_bytes = want_slot;
        }
        grp = slot;
    }

    std::unique_lock<std::mutex> lk(grp->mu);
    if (!grp->ready && !grp->failed) {
        if (!grp->ctx) grp->ctx = new sycl::context(q.get_context());
        grp->devs[rank] = q.get_device();
        ++grp->registered;
        if (grp->registered == world) {
            bool all_p2p = true;
#ifdef SYCL_EXT_ONEAPI_PEER_ACCESS
            try {
                for (int i = 0; i < world && all_p2p; ++i) {
                    for (int j = 0; j < world && all_p2p; ++j) {
                        if (i == j) continue;
                        if (!grp->devs[i].ext_oneapi_can_access_peer(
                                grp->devs[j], sycl::ext::oneapi::peer_access::access_supported)) {
                            all_p2p = false;
                        }
                    }
                }
                if (all_p2p) {
                    for (int i = 0; i < world; ++i)
                        for (int j = 0; j < world; ++j)
                            if (i != j) grp->devs[i].ext_oneapi_enable_peer_access(grp->devs[j]);
                }
            } catch (...) {
                all_p2p = false;
            }
#else
            all_p2p = false;
#endif
            grp->use_p2p = all_p2p;
            try {
                const size_t flg_bytes = (size_t)(kMaxBlocks * kMaxRanks) * sizeof(uint32_t);
                const size_t seq_bytes = (size_t)kMaxBlocks * sizeof(uint32_t);
                for (int r = 0; r < world; ++r) {
                    if (all_p2p) {
                        grp->scratch[r] = static_cast<uint8_t*>(
                            sycl::aligned_alloc_device(256, (size_t)(grp->slot_bytes * 2),
                                                       grp->devs[r], *grp->ctx));
                        grp->flags[r] = static_cast<uint32_t*>(
                            sycl::aligned_alloc_device(256, flg_bytes, grp->devs[r], *grp->ctx));
                    } else {
                        grp->scratch[r] = static_cast<uint8_t*>(
                            sycl::aligned_alloc_host(256, (size_t)(grp->slot_bytes * 2), *grp->ctx));
                        grp->flags[r] = static_cast<uint32_t*>(
                            sycl::aligned_alloc_host(256, flg_bytes, *grp->ctx));
                    }
                    grp->seq_ctrs[r] = static_cast<uint32_t*>(
                        sycl::aligned_alloc_device(256, seq_bytes, grp->devs[r], *grp->ctx));
                    if (!grp->scratch[r] || !grp->flags[r] || !grp->seq_ctrs[r]) {
                        grp->failed = true;
                        break;
                    }
                    sycl::queue init_q(*grp->ctx, grp->devs[r],
                                       sycl::property_list{ sycl::property::queue::in_order{} });
                    init_q.memset(grp->flags[r], 0, flg_bytes);
                    init_q.memset(grp->seq_ctrs[r], 0, seq_bytes);
                    init_q.wait();
                }
                if (!grp->failed) grp->ready = true;
            } catch (...) {
                grp->failed = true;
            }
            grp->cv.notify_all();
        } else {
            grp->cv.wait(lk, [&] { return grp->ready || grp->failed; });
        }
    }
    return grp->ready ? grp : nullptr;
}

inline XpuPeerTable make_peer_table(const XpuCommGroup& g) {
    XpuPeerTable pt{};
    for (int r = 0; r < kMaxRanks; ++r) {
        pt.scratch[r] = g.scratch[r];
        pt.flags[r]   = g.flags[r];
    }
    return pt;
}

inline void xpu_sys_store_release(uint32_t* p, uint32_t v) {
    sycl::atomic_ref<uint32_t, sycl::memory_order::relaxed,
                     sycl::memory_scope::system,
                     sycl::access::address_space::global_space> a(*p);
    a.store(v, sycl::memory_order::release);
}

inline uint32_t xpu_sys_load_acquire(uint32_t* p) {
    sycl::atomic_ref<uint32_t, sycl::memory_order::relaxed,
                     sycl::memory_scope::system,
                     sycl::access::address_space::global_space> a(*p);
    return a.load(sycl::memory_order::acquire);
}

inline void xpu_block_handshake(const XpuPeerTable& pt, int rank, int world,
                                int b, uint32_t flag_val, int tid, sycl::group<1> grp) {
    sycl::atomic_fence(sycl::memory_order::acq_rel, sycl::memory_scope::system);
    sycl::group_barrier(grp);
    if (tid == 0) {
        const int base = b * kMaxRanks;
        for (int step = 1; step < world; ++step) {
            const int dst = (rank + step) % world;
            xpu_sys_store_release(pt.flags[dst] + base + rank, flag_val);
        }
        uint32_t* my_f = pt.flags[rank] + base;
        for (int step = 1; step < world; ++step) {
            const int src = (rank + step) % world;
            while (xpu_sys_load_acquire(my_f + src) < flag_val) {}
        }
    }
    sycl::group_barrier(grp);
}

}  // namespace

/* ================================================================== all_reduce */
extern "C" int xpu_rad_all_reduce(const RadArgs* a, RadStream stream) {
    auto* q = stream_queue(stream);
    if (!q || !a || !a->t || a->n_t < 1) return RAD_E_INVAL;
    const RadTensor* X = opt(a, 0);
    const RadTensor* Y = (a->n_t > 1 && opt(a, 1)) ? opt(a, 1) : X;
    if (!X || !Y) return RAD_E_INVAL;
    if (X->dtype != Y->dtype) return RAD_E_DTYPE;
    if (X->dtype != RAD_BF16 && X->dtype != RAD_F16 && X->dtype != RAD_F32) return RAD_E_DTYPE;

    const int world = a->world_size > 0 ? a->world_size : (int)geti_or(a, "world_size", 1);
    const int rank  = a->rank;
    const int64_t n = geti_or(a, "numel", numel(X));
    if (n <= 0) return RAD_OK;
    if (world <= 1) {
        if (X->data != Y->data) {
            const size_t eb = (X->dtype == RAD_F32) ? 4u : 2u;
            try { q->memcpy(Y->data, X->data, (size_t)n * eb); } catch (...) { return RAD_E_DEVICE; }
        }
        return RAD_OK;
    }

    const size_t eb = (X->dtype == RAD_F32) ? 4u : 2u;
    const int64_t total_bytes = n * (int64_t)eb;
    const long long tp_group = geti_or(a, "tp_group", 0);
    auto comm = get_comm_group(*q, tp_group, rank, world, total_bytes);
    if (!comm) return RAD_E_DEVICE;

    const XpuPeerTable pt = make_peer_table(*comm);
    uint32_t* seq_ctrs = comm->seq_ctrs[rank];
    const int64_t max_elems = comm->slot_bytes / (int64_t)eb;
    const int64_t slot_bytes = comm->slot_bytes;
    const uint32_t dt = X->dtype;
    const uint8_t* xp = reinterpret_cast<const uint8_t*>(X->data);
    uint8_t* yp = reinterpret_cast<uint8_t*>(Y->data);

    try {
        for (int64_t off = 0; off < n; off += max_elems) {
            const int64_t cnt = std::min<int64_t>(max_elems, n - off);
            const int nb = (int)std::min<int64_t>(kMaxBlocks, std::max<int64_t>(1, (cnt + kArWg - 1) / kArWg));
            const uint8_t* xw = xp + (size_t)off * eb;
            uint8_t*       yw = yp + (size_t)off * eb;

            sycl_submit_1d(*q, (size_t)nb * kArWg, kArWg, [=](sycl::nd_item<1> it) {
                const int b   = (int)it.get_group_linear_id();
                const int tid = (int)it.get_local_linear_id();
                const auto grp = it.get_group();

                const uint32_t prev = seq_ctrs[b];
                const uint32_t fval = prev + 1u;
                const uint32_t par  = prev & 1u;
                sycl::group_barrier(grp);
                if (tid == 0) seq_ctrs[b] = fval;

                const int64_t slot_off = (int64_t)par * slot_bytes;
                uint8_t* my_buf = pt.scratch[rank] + slot_off;
                const int64_t chunk = (cnt + nb - 1) / nb;
                const int64_t lo = (int64_t)b * chunk;
                const int64_t hi = std::min<int64_t>(cnt, lo + chunk);

                for (int64_t i = lo + tid; i < hi; i += kArWg) {
                    if (dt == RAD_F32)
                        reinterpret_cast<float*>(my_buf)[i] = reinterpret_cast<const float*>(xw)[i];
                    else
                        reinterpret_cast<uint16_t*>(my_buf)[i] = reinterpret_cast<const uint16_t*>(xw)[i];
                }

                xpu_block_handshake(pt, rank, world, b, fval, tid, grp);

                for (int64_t i = lo + tid; i < hi; i += kArWg) {
                    float acc = 0.0f;
                    for (int r = 0; r < world; ++r) {
                        const void* pb = pt.scratch[r] + slot_off;
                        acc += ld_any(pb, i, dt);
                    }
                    st_any(yw, i, acc, dt);
                }

                /* Second handshake guarantees peers have finished reading parity slot `par`
                 * before the next launch can reuse it. */
                xpu_block_handshake(pt, rank, world, b, fval + 1u, tid, grp);
                if (tid == 0) seq_ctrs[b] = fval + 1u;
            });
        }
        return RAD_OK;
    } catch (...) {
        return RAD_E_DEVICE;
    }
}

/* ================================================================== all_gather */
extern "C" int xpu_rad_all_gather(const RadArgs* a, RadStream stream) {
    auto* q = stream_queue(stream);
    if (!q || !a || !a->t || a->n_t < 2) return RAD_E_INVAL;
    const RadTensor *X = opt(a, 0), *Y = opt(a, 1);
    if (!X || !Y) return RAD_E_INVAL;
    if (X->dtype != Y->dtype) return RAD_E_DTYPE;

    const int world = a->world_size > 0 ? a->world_size : (int)geti_or(a, "world_size", 1);
    const int rank  = a->rank;
    const int64_t n = geti_or(a, "numel", numel(X));
    const int64_t row = geti_or(a, "row", 0);
    if (n <= 0) return RAD_OK;

    const size_t eb = (X->dtype == RAD_F32 || X->dtype == RAD_I32 || X->dtype == RAD_U32) ? 4u : 2u;
    if (world <= 1) {
        if (X->data != Y->data) {
            try { q->memcpy(Y->data, X->data, (size_t)n * eb); } catch (...) { return RAD_E_DEVICE; }
        }
        return RAD_OK;
    }

    const int64_t n_rows = (row > 0 && (n % row) == 0) ? (n / row) : 1;
    const int64_t row_w  = (row > 0 && (n % row) == 0) ? row : n;
    const int64_t total_bytes = n * (int64_t)eb;
    const long long tp_group = geti_or(a, "tp_group", 0);
    auto comm = get_comm_group(*q, tp_group, rank, world, total_bytes);
    if (!comm) return RAD_E_DEVICE;

    const XpuPeerTable pt = make_peer_table(*comm);
    uint32_t* seq_ctrs = comm->seq_ctrs[rank];
    const int64_t max_elems = comm->slot_bytes / (int64_t)eb;
    const int64_t slot_bytes = comm->slot_bytes;
    const uint8_t* xp = reinterpret_cast<const uint8_t*>(X->data);
    uint8_t* yp = reinterpret_cast<uint8_t*>(Y->data);

    try {
        for (int64_t off = 0; off < n; off += max_elems) {
            const int64_t cnt = std::min<int64_t>(max_elems, n - off);
            const int nb = (int)std::min<int64_t>(kMaxBlocks, std::max<int64_t>(1, (cnt + kArWg - 1) / kArWg));
            const uint8_t* xw = xp + (size_t)off * eb;

            sycl_submit_1d(*q, (size_t)nb * kArWg, kArWg, [=](sycl::nd_item<1> it) {
                const int b   = (int)it.get_group_linear_id();
                const int tid = (int)it.get_local_linear_id();
                const auto grp = it.get_group();

                const uint32_t prev = seq_ctrs[b];
                const uint32_t fval = prev + 1u;
                const uint32_t par  = prev & 1u;
                sycl::group_barrier(grp);
                if (tid == 0) seq_ctrs[b] = fval;

                const int64_t slot_off = (int64_t)par * slot_bytes;
                uint8_t* my_buf = pt.scratch[rank] + slot_off;
                const int64_t chunk = (cnt + nb - 1) / nb;
                const int64_t lo = (int64_t)b * chunk;
                const int64_t hi = std::min<int64_t>(cnt, lo + chunk);

                for (int64_t i = lo + tid; i < hi; i += kArWg) {
                    if (eb == 4u)
                        reinterpret_cast<uint32_t*>(my_buf)[i] = reinterpret_cast<const uint32_t*>(xw)[i];
                    else
                        reinterpret_cast<uint16_t*>(my_buf)[i] = reinterpret_cast<const uint16_t*>(xw)[i];
                }

                xpu_block_handshake(pt, rank, world, b, fval, tid, grp);

                for (int r = 0; r < world; ++r) {
                    const uint8_t* sb = pt.scratch[r] + slot_off;
                    for (int64_t i = lo + tid; i < hi; i += kArWg) {
                        const int64_t gidx = off + i;
                        int64_t dst_idx = 0;
                        if (n_rows > 1) {
                            const int64_t rr = gidx / row_w;
                            const int64_t cc = gidx - rr * row_w;
                            dst_idx = rr * (row_w * world) + (int64_t)r * row_w + cc;
                        } else {
                            dst_idx = (int64_t)r * n + gidx;
                        }
                        if (eb == 4u)
                            reinterpret_cast<uint32_t*>(yp)[dst_idx] = reinterpret_cast<const uint32_t*>(sb)[i];
                        else
                            reinterpret_cast<uint16_t*>(yp)[dst_idx] = reinterpret_cast<const uint16_t*>(sb)[i];
                    }
                }

                xpu_block_handshake(pt, rank, world, b, fval + 1u, tid, grp);
                if (tid == 0) seq_ctrs[b] = fval + 1u;
            });
        }
        return RAD_OK;
    } catch (...) {
        return RAD_E_DEVICE;
    }
}

/* ================================================================== fused AR + RMSNorm (+ FP8 / FWHT-I8) */
extern "C" int xpu_rad_ar_rmsnorm(const RadArgs* a, RadStream stream) {
    auto* q = stream_queue(stream);
    if (!q || !a || !a->t || a->n_t < 4) return RAD_E_INVAL;
    const RadTensor *X = opt(a, 0), *RES = opt(a, 1), *W = opt(a, 2), *Y = opt(a, 3);
    if (!X || !W || !Y) return RAD_E_INVAL;
    if (X->dtype != RAD_BF16 || Y->dtype != RAD_BF16) return RAD_E_DTYPE;

    /* Exact all_reduce X in place first, then fused add_rmsnorm or rmsnorm on the same queue. */
    const int64_t n = geti_or(a, "n", W->shape[W->rank - 1]);
    int64_t M = 0;
    if (rows_pitch(X, n, &M) < 0 || M <= 0) return RAD_E_STRIDE;

    const RadParam arp[] = {
        RAD_INT("world_size", a->world_size > 0 ? a->world_size : geti_or(a, "world_size", 1)),
        RAD_INT("numel", M * n),
        RAD_STR("dtype", "bf16"),
        RAD_INT("exact", 1),
        RAD_INT("tp_group", geti_or(a, "tp_group", 0)),
    };
    const RadTensor art[] = { *X, *X };
    const RadArgs ara{ art, 2, arp, 5, nullptr, 0, nullptr, a->rank, a->world_size };
    const int rc = xpu_rad_all_reduce(&ara, stream);
    if (rc != RAD_OK) return rc;

    const RadParam np[] = {
        RAD_INT("n", n),
        RAD_F64("eps", getf_or(a, "eps", 1e-6)),
        RAD_F64("wadd", getf_or(a, "wadd", 0.0)),
    };
    if (RES && RES->data) {
        const RadTensor nt[] = { *RES, *X, *W, *Y };
        const RadArgs na{ nt, 4, np, 3, nullptr, 0, nullptr, a->rank, a->world_size };
        return xpu_rad_add_rmsnorm(&na, stream);
    }
    const RadTensor nt[] = { *X, *W, *Y };
    const RadArgs na{ nt, 3, np, 3, nullptr, 0, nullptr, a->rank, a->world_size };
    return xpu_rad_rmsnorm(&na, stream);
}

extern "C" int xpu_rad_ar_rmsnorm_quant_fp8(const RadArgs* a, RadStream stream) {
    auto* q = stream_queue(stream);
    if (!q || !a || !a->t || a->n_t < 5) return RAD_E_INVAL;
    const RadTensor *X = opt(a, 0), *RES = opt(a, 1), *W = opt(a, 2),
                    *Q = opt(a, 3), *S = opt(a, 4);
    const RadTensor* OUT_BF = (a->n_t > 5) ? opt(a, 5) : nullptr;
    if (!X || !W || !Q || !S) return RAD_E_INVAL;

    const int64_t n = geti_or(a, "n", W->shape[W->rank - 1]);
    int64_t M = 0;
    if (rows_pitch(X, n, &M) < 0 || M <= 0) return RAD_E_STRIDE;

    const RadParam arp[] = {
        RAD_INT("world_size", a->world_size > 0 ? a->world_size : geti_or(a, "world_size", 1)),
        RAD_INT("numel", M * n),
        RAD_STR("dtype", "bf16"),
        RAD_INT("exact", 1),
        RAD_INT("tp_group", geti_or(a, "tp_group", 0)),
    };
    const RadTensor art[] = { *X, *X };
    const RadArgs ara{ art, 2, arp, 5, nullptr, 0, nullptr, a->rank, a->world_size };
    const int rc = xpu_rad_all_reduce(&ara, stream);
    if (rc != RAD_OK) return rc;

    if (RES && RES->data) {
        const RadParam ap[] = { RAD_INT("n", n) };
        const RadTensor at[] = { *RES, *X, *RES };
        const RadArgs aa{ at, 3, ap, 1, nullptr, 0, nullptr, a->rank, a->world_size };
        const int arc = xpu_rad_add(&aa, stream);
        if (arc != RAD_OK) return arc;
    }
    const RadTensor* src = (RES && RES->data) ? RES : X;
    const RadParam qp[] = {
        RAD_INT("n", n),
        RAD_INT("group", geti_or(a, "group", 128)),
        RAD_F64("eps", getf_or(a, "eps", 1e-6)),
        RAD_F64("wadd", getf_or(a, "wadd", 0.0)),
    };
    if (OUT_BF && OUT_BF->data) {
        const RadTensor nt[] = { *src, *W, *OUT_BF };
        const RadArgs na{ nt, 3, qp, 4, nullptr, 0, nullptr, a->rank, a->world_size };
        const int nrc = xpu_rad_rmsnorm(&na, stream);
        if (nrc != RAD_OK) return nrc;
        const RadTensor qt[] = { *OUT_BF, *Q, *S };
        const RadArgs qa{ qt, 3, qp, 4, nullptr, 0, nullptr, a->rank, a->world_size };
        return xpu_rad_quant_act_fp8(&qa, stream);
    }
    const RadTensor qt[] = { *src, *W, *Q, *S };
    const RadArgs qa{ qt, 4, qp, 4, nullptr, 0, nullptr, a->rank, a->world_size };
    return xpu_rad_rmsnorm_quant_fp8(&qa, stream);
}

extern "C" int xpu_rad_ar_rmsnorm_had_quant_i8g(const RadArgs* a, RadStream stream) {
    auto* q = stream_queue(stream);
    if (!q || !a || !a->t || a->n_t < 5) return RAD_E_INVAL;
    const RadTensor *X = opt(a, 0), *RES = opt(a, 1), *W = opt(a, 2),
                    *Q = opt(a, 3), *S = opt(a, 4);
    const RadTensor* OUT_BF = (a->n_t > 5) ? opt(a, 5) : nullptr;
    if (!X || !W || !Q || !S) return RAD_E_INVAL;

    const int64_t n = geti_or(a, "n", W->shape[W->rank - 1]);
    int64_t M = 0;
    if (rows_pitch(X, n, &M) < 0 || M <= 0) return RAD_E_STRIDE;

    const RadParam arp[] = {
        RAD_INT("world_size", a->world_size > 0 ? a->world_size : geti_or(a, "world_size", 1)),
        RAD_INT("numel", M * n),
        RAD_STR("dtype", "bf16"),
        RAD_INT("exact", 1),
        RAD_INT("tp_group", geti_or(a, "tp_group", 0)),
    };
    const RadTensor art[] = { *X, *X };
    const RadArgs ara{ art, 2, arp, 5, nullptr, 0, nullptr, a->rank, a->world_size };
    const int rc = xpu_rad_all_reduce(&ara, stream);
    if (rc != RAD_OK) return rc;

    if (RES && RES->data) {
        const RadParam ap[] = { RAD_INT("n", n) };
        const RadTensor at[] = { *RES, *X, *RES };
        const RadArgs aa{ at, 3, ap, 1, nullptr, 0, nullptr, a->rank, a->world_size };
        const int arc = xpu_rad_add(&aa, stream);
        if (arc != RAD_OK) return arc;
    }
    const RadTensor* src = (RES && RES->data) ? RES : X;
    const RadParam qp[] = {
        RAD_INT("n", n),
        RAD_INT("group", geti_or(a, "group", 128)),
        RAD_F64("eps", getf_or(a, "eps", 1e-6)),
        RAD_F64("wadd", getf_or(a, "wadd", 0.0)),
    };
    if (OUT_BF && OUT_BF->data) {
        const RadTensor nt[] = { *src, *W, *OUT_BF };
        const RadArgs na{ nt, 3, qp, 4, nullptr, 0, nullptr, a->rank, a->world_size };
        const int nrc = xpu_rad_rmsnorm(&na, stream);
        if (nrc != RAD_OK) return nrc;
        const RadTensor qt[] = { *OUT_BF, *Q, *S };
        const RadArgs qa{ qt, 3, qp, 4, nullptr, 0, nullptr, a->rank, a->world_size };
        return xpu_rad_had_quant_act_i8g(&qa, stream);
    }
    const RadTensor qt[] = { *src, *W, *Q, *S };
    const RadArgs qa{ qt, 4, qp, 4, nullptr, 0, nullptr, a->rank, a->world_size };
    return xpu_rad_rmsnorm_had_quant_i8g(&qa, stream);
}
