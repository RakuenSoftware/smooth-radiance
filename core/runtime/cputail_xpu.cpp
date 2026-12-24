// SPDX-License-Identifier: Apache-2.0
/* cputail_xpu.cpp -- Intel XPU (SYCL) port of the CPU tail's mailbox kernels (ct_post & ct_merge). */
#if defined(RAD_HAVE_XPU) && RAD_HAVE_XPU

#include <sycl/sycl.hpp>
#include <cmath>
#include <cstdint>
#include <cstring>

#include "cputail.h"

namespace {

constexpr int kPostThreads  = 512;
constexpr int kMergeThreads = 256;
constexpr int kMergeBlocks  = 16;

inline uint32_t xpu_sys_load_u32(const uint32_t* p) {
    return sycl::atomic_ref<uint32_t, sycl::memory_order::acq_rel, sycl::memory_scope::system,
                            sycl::access::address_space::global_space>(*const_cast<uint32_t*>(p))
        .load(sycl::memory_order::acquire);
}

inline void xpu_sys_store_u32(uint32_t* p, uint32_t v) {
    sycl::atomic_ref<uint32_t, sycl::memory_order::acq_rel, sycl::memory_scope::system,
                     sycl::access::address_space::global_space>(*p)
        .store(v, sycl::memory_order::release);
}

inline uint64_t xpu_sys_load_u64(const uint64_t* p) {
    return sycl::atomic_ref<uint64_t, sycl::memory_order::relaxed, sycl::memory_scope::system,
                            sycl::access::address_space::global_space>(*const_cast<uint64_t*>(p))
        .load();
}

inline void xpu_sys_store_u64(uint64_t* p, uint64_t v) {
    sycl::atomic_ref<uint64_t, sycl::memory_order::acq_rel, sycl::memory_scope::system,
                     sycl::access::address_space::global_space>(*p)
        .store(v, sycl::memory_order::release);
}

inline uint32_t xpu_dev_load_u32(const uint32_t* p) {
    return sycl::atomic_ref<uint32_t, sycl::memory_order::acq_rel, sycl::memory_scope::device,
                            sycl::access::address_space::global_space>(*const_cast<uint32_t*>(p))
        .load(sycl::memory_order::acquire);
}

inline void xpu_dev_store_u32(uint32_t* p, uint32_t v) {
    sycl::atomic_ref<uint32_t, sycl::memory_order::acq_rel, sycl::memory_scope::device,
                     sycl::access::address_space::global_space>(*p)
        .store(v, sycl::memory_order::release);
}

inline bool ct_in_pool(uint64_t p, const rad::CtPools& pl) {
    for (int i = 0; i < pl.n; ++i)
        if (p >= pl.lo[i] && p < pl.hi[i]) return true;
    return false;
}

inline float ct_bf(uint16_t h) {
    const uint32_t u = (uint32_t)h << 16;
    float f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

}  // namespace

extern "C" int rad_ct_wall_clock_khz(int /*device*/) { return 100000; }

extern "C" int rad_ct_post_launch(int32_t* eoff, int32_t* sorted, int32_t* inv, int T, int ne,
                                  void* const* map, const int8_t* aq,
                                  const float* as, int rows, int n_embd, int n_as, int top_k,
                                  int cap, int check, rad::CtBox* box, const uint32_t* done,
                                  rad::CtCtl* ctl, int layer, int wq0, int wq1, int wmax,
                                  int kind, float relu2_limit, int relu2_round, int ue8m0,
                                  void* stream) {
    if (!stream || ne > kPostThreads || T > rad::kCtMaxSlots || rows > rad::kCtMaxRows ||
        n_embd > rad::kCtMaxEmbd || (n_embd % 16) != 0)
        return -1;
    auto* q = static_cast<sycl::queue*>(stream);
    try {
        q->submit([&](sycl::handler& cgh) {
            sycl::local_accessor<int, 1> s_sorted(sycl::range<1>(rad::kCtMaxSlots), cgh);
            sycl::local_accessor<int, 1> s_hist(sycl::range<1>(rad::kCtMaxRows + 1), cgh);
            sycl::local_accessor<int, 1> s_meta(sycl::range<1>(8), cgh);

            cgh.parallel_for(
                sycl::nd_range<1>(sycl::range<1>(kPostThreads), sycl::range<1>(kPostThreads)),
                [=](sycl::nd_item<1> it) {
                    const int tid = (int)it.get_local_id(0);
                    auto grp = it.get_group();
                    if (tid == 0) {
                        ctl->layer = layer;
                        const int skip = !rad::ct_ctl_try_claim_box(ctl, done);
                        s_meta[1] = skip;
                        if (skip) ctl->n_list = 0;
                    }
                    sycl::group_barrier(grp);
                    if (s_meta[1]) return;

                    for (int i = tid; i < T; i += kPostThreads) s_sorted[i] = sorted[i];
                    if (tid == 0) s_meta[0] = (map != nullptr && eoff[ne] >= 0 && eoff[ne] <= T) ? 1 : 0;

                    int c0 = 0, cnt = 0, host = 0;
                    uint64_t p[4] = { 0, 0, 0, 0 };
                    if (tid < ne) {
                        c0 = eoff[tid];
                        cnt = eoff[tid + 1] - c0;
                        if (cnt > 0 && map) {
                            host = 1;
                            for (int k = 0; k < 4; ++k) {
                                void* const* ent = (void* const*)(uintptr_t)xpu_sys_load_u64(
                                    (const uint64_t*)&map[(size_t)tid * 4 + k]);
                                if (!ent) { host = 0; break; }
                                p[k] = (uint64_t)(uintptr_t)*ent;
                                if (!ct_in_pool(p[k], box->pools)) { host = 0; break; }
                            }
                        }
                    }
                    sycl::group_barrier(grp);
                    if (!s_meta[0]) host = 0;

                    const int hpos   = sycl::exclusive_scan_over_group(grp, host, sycl::plus<int>());
                    const int n_host = sycl::reduce_over_group(grp, host, sycl::plus<int>());

                    if (tid == 0) {
                        int ec = cap < rad::kCtMaxJobs ? cap : rad::kCtMaxJobs;
                        if (ec < 0) ec = 0;
                        const int reg = rad::ct_regime_for_rows(rows);
                        const uint32_t share_q16 = xpu_sys_load_u32(&done[1 + reg]);
                        if (share_q16 > 0u && share_q16 <= 65536u && n_host > 0) {
                            const int dyn_cap = (int)(((uint64_t)n_host * (65536u - share_q16) + 32768u) >> 16);
                            if (dyn_cap < ec) ec = dyn_cap;
                        }
                        s_meta[4] = ec;
                    }
                    if (tid <= rad::kCtMaxRows) s_hist[tid] = 0;
                    sycl::group_barrier(grp);

                    const int eff_cap = s_meta[4];
                    int eff = 0;
                    if (n_host <= eff_cap) {
                        eff = (host && hpos < eff_cap) ? 1 : 0;
                    } else if (eff_cap > 0) {
                        const int c = host ? (cnt < rad::kCtMaxRows ? cnt : rad::kCtMaxRows) : 0;
                        if (host) {
                            sycl::atomic_ref<int, sycl::memory_order::relaxed,
                                             sycl::memory_scope::work_group,
                                             sycl::access::address_space::local_space>(s_hist[c])
                                .fetch_add(1);
                        }
                        sycl::group_barrier(grp);
                        if (tid == 0) {
                            int cum = 0, cut = rad::kCtMaxRows + 1, rem = 0;
                            for (int b = 1; b <= rad::kCtMaxRows; ++b) {
                                if (cum + s_hist[b] > eff_cap) {
                                    cut = b;
                                    rem = eff_cap - cum;
                                    break;
                                }
                                cum += s_hist[b];
                            }
                            s_meta[2] = cut;
                            s_meta[3] = rem;
                        }
                        sycl::group_barrier(grp);
                        const int cut = s_meta[2], rem = s_meta[3];
                        const int cut_pos = sycl::exclusive_scan_over_group(
                            grp, (host && c == cut) ? 1 : 0, sycl::plus<int>());
                        eff = (host && (c < cut || (c == cut && cut_pos < rem))) ? 1 : 0;
                    }

                    const int j  = sycl::exclusive_scan_over_group(grp, eff, sycl::plus<int>());
                    const int nj = sycl::reduce_over_group(grp, eff, sycl::plus<int>());
                    int nl = 0, row0 = c0, lpos = 0;
                    if (check) {
                        lpos = sycl::exclusive_scan_over_group(grp, eff ? cnt : 0, sycl::plus<int>());
                        nl   = sycl::reduce_over_group(grp, eff ? cnt : 0, sycl::plus<int>());
                    } else {
                        const int vpre = sycl::exclusive_scan_over_group(grp, eff ? 0 : cnt, sycl::plus<int>());
                        const int vt   = sycl::reduce_over_group(grp, eff ? 0 : cnt, sycl::plus<int>());
                        lpos = sycl::exclusive_scan_over_group(grp, eff ? cnt : 0, sycl::plus<int>());
                        nl   = sycl::reduce_over_group(grp, eff ? cnt : 0, sycl::plus<int>());
                        if (nj > 0) {
                            if (tid < ne) eoff[tid] = vpre;
                            if (tid == 0) eoff[ne] = vt;
                            if (cnt > 0 && !eff) {
                                for (int i = 0; i < cnt; ++i) {
                                    const int sl = s_sorted[c0 + i];
                                    sorted[vpre + i] = sl;
                                    if (inv && sl >= 0 && sl < T) inv[sl] = vpre + i;
                                }
                            }
                            row0 = vt + lpos;
                        }
                    }

                    if (eff) {
                        box->jobs[j] = { p[0], p[1], p[2], p[3], tid & 1, row0, cnt, 0 };
                        for (int i = 0; i < cnt; ++i) {
                            const int sl = s_sorted[c0 + i];
                            if (!check) {
                                sorted[row0 + i] = sl;
                                if (inv && sl >= 0 && sl < T) inv[sl] = row0 + i;
                            }
                            box->slot[row0 + i] = sl;
                            ctl->list[lpos + i] = row0 + i;
                        }
                    }
                    if (tid == 0) ctl->n_list = nj > 0 ? nl : 0;
                    if (nj > 0) {
                        const int n_bytes = rows * n_embd;
                        for (int i = tid; i < n_bytes; i += kPostThreads) box->aq[i] = aq[i];
                        for (int i = tid; i < rows * n_as; i += kPostThreads) box->as[i] = as[i];
                        if (tid == 0) {
                            box->n_jobs = nj; box->rows = rows; box->top_k = top_k; box->layer = layer;
                            box->n_embd = n_embd; box->a_group = n_embd / n_as; box->check = check;
                            box->kind = kind;
                            box->wq0 = wq0; box->wq1 = wq1; box->wmax = wmax;
                            box->relu2_limit = relu2_limit; box->relu2_round = relu2_round; box->ue8m0 = ue8m0;
                        }
                    }
                    sycl::atomic_fence(sycl::memory_order::seq_cst, sycl::memory_scope::system);
                    sycl::group_barrier(grp);
                    if (tid == 0 && nj > 0) {
                        const uint32_t s = rad::ct_ctl_next_seq(ctl->ctr);
                        ctl->ctr = s;
                        xpu_dev_store_u32(&ctl->in_flight, 1u);
                        xpu_sys_store_u32(&box->seq, s);
                    }
                });
        });
        return 0;
    } catch (...) {
        return -1;
    }
}

extern "C" int rad_ct_merge_launch(rad::CtCtl* ctl, const uint32_t* done, const uint16_t* plane,
                                   uint16_t* edn, int n_embd, int check, rad::CtStats* host_st,
                                   const rad::CtBox* box, float* /*fb*/, unsigned long long limit,
                                   int max_timeouts, void* stream) {
    if (!stream || (n_embd % 4) != 0 || n_embd > rad::kCtMaxEmbd) return -1;
    auto* q = static_cast<sycl::queue*>(stream);
    const int n_blks = check ? 1 : kMergeBlocks;
    try {
        q->submit([&](sycl::handler& cgh) {
            sycl::local_accessor<int, 1> s_ok(sycl::range<1>(1), cgh);
            cgh.parallel_for(
                sycl::nd_range<1>(sycl::range<1>((size_t)n_blks * kMergeThreads),
                                  sycl::range<1>(kMergeThreads)),
                [=](sycl::nd_item<1> it) {
                    const int n = ctl->n_list;
                    if (n <= 0) return;
                    const uint32_t want = ctl->ctr;
                    const int tid = (int)it.get_local_id(0);
                    const int bid = (int)it.get_group(0);
                    auto grp = it.get_group();

                    if (tid == 0) {
                        int ok = 1;
                        if (bid == 0) {
                            unsigned long long spins = 0ULL;
                            const unsigned long long max_spins = limit > 0ULL ? (limit * 8ULL) : 200000000ULL;
                            while (xpu_sys_load_u32(done) != want) {
                                if (++spins > max_spins) { ok = 0; break; }
                            }
                            if (ok) {
                                xpu_dev_store_u32(&ctl->in_flight, 0u);
                            } else {
                                const unsigned long long t = ++ctl->st.timeouts;
                                xpu_sys_store_u32((uint32_t*)&host_st->err_layer, (uint32_t)ctl->layer);
                                xpu_sys_store_u32(&host_st->fallback_jobs, (uint32_t)box->n_jobs);
                                xpu_sys_store_u64((uint64_t*)&host_st->wait_ticks, spins);
                                xpu_sys_store_u64((uint64_t*)&host_st->timeouts, (uint64_t)t);
                                if (t >= (unsigned long long)max_timeouts) {
                                    xpu_dev_store_u32(&ctl->dead, 1u);
                                    xpu_sys_store_u32(&host_st->dead, 1u);
                                }
                            }
                            xpu_dev_store_u32(&ctl->verdict_ok, (uint32_t)ok);
                            xpu_dev_store_u32(&ctl->verdict_seq, want);
                        } else {
                            while (xpu_dev_load_u32(&ctl->verdict_seq) != want) {}
                            ok = (int)xpu_dev_load_u32(&ctl->verdict_ok);
                        }
                        s_ok[0] = ok;
                    }
                    sycl::group_barrier(grp);
                    sycl::atomic_fence(sycl::memory_order::seq_cst, sycl::memory_scope::system);
                    if (!s_ok[0]) return;

                    if (!check) {
                        for (int r = bid; r < n; r += n_blks) {
                            const int row = ctl->list[r];
                            const uint16_t* src = plane + (size_t)row * n_embd;
                            uint16_t* dst = edn + (size_t)row * n_embd;
                            for (int i = tid; i < n_embd; i += kMergeThreads) dst[i] = src[i];
                        }
                        return;
                    }

                    double d2 = 0.0, r2 = 0.0, mx = 0.0;
                    for (int r = 0; r < n; ++r) {
                        const int row = ctl->list[r];
                        const uint16_t* src = plane + (size_t)row * n_embd;
                        const uint16_t* ref = edn + (size_t)row * n_embd;
                        for (int i = tid; i < n_embd; i += kMergeThreads) {
                            const double fa = (double)ct_bf(src[i]);
                            const double fb2 = (double)ct_bf(ref[i]);
                            const double d = fa - fb2;
                            d2 += d * d;
                            r2 += fb2 * fb2;
                            const double ad = sycl::fabs(d);
                            if (ad > mx) mx = ad;
                        }
                    }
                    d2 = sycl::reduce_over_group(grp, d2, sycl::plus<double>());
                    r2 = sycl::reduce_over_group(grp, r2, sycl::plus<double>());
                    mx = sycl::reduce_over_group(grp, mx, sycl::maximum<double>());
                    if (tid == 0) {
                        rad::CtStats& st = ctl->st;
                        st.sum_d2 += d2;
                        st.sum_r2 += r2;
                        if (mx > st.max_abs) st.max_abs = mx;
                        st.checked_rows += (unsigned long long)n;
                        host_st->sum_d2 = st.sum_d2;
                        host_st->sum_r2 = st.sum_r2;
                        host_st->max_abs = st.max_abs;
                        xpu_sys_store_u64((uint64_t*)&host_st->checked_rows, (uint64_t)st.checked_rows);
                    }
                });
        });
        return 0;
    } catch (...) {
        return -1;
    }
}

#endif /* RAD_HAVE_XPU */
