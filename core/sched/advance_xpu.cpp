// SPDX-License-Identifier: Apache-2.0
/* core/sched/advance_xpu.cpp -- SYCL launchers for step_advance and step_compact
 * (shared body in advance_impl.h). */
#if defined(RAD_HAVE_XPU) && RAD_HAVE_XPU

#include <sycl/sycl.hpp>

#include "advance_impl.h"

extern "C" int rad_step_advance_launch(const rad::AdvanceArgs* args, void* stream) {
    if (!args || args->n_seq <= 0) return 0;
    auto* q = reinterpret_cast<sycl::queue*>(stream);
    if (!q) return -1;
    const rad::AdvanceArgs a = *args;
    try {
        q->parallel_for(sycl::range<1>((size_t)a.n_seq), [=](sycl::id<1> idx) {
            rad::adv_row(a, (int)idx[0]);
        });
        return 0;
    } catch (...) {
        return -1;
    }
}

extern "C" int rad_step_compact_launch(const rad::AdvanceArgs* args, void* stream) {
    if (!args || args->n_seq <= 0) return 0;
    const int items = rad::adv_compact_items(*args);
    if (items <= 0) return 0;
    auto* q = reinterpret_cast<sycl::queue*>(stream);
    if (!q) return -1;
    const rad::AdvanceArgs a = *args;
    constexpr int kCompactThreads = 64;
    try {
        q->parallel_for(
            sycl::nd_range<2>(sycl::range<2>((size_t)a.n_seq, (size_t)items * kCompactThreads),
                              sycl::range<2>(1, kCompactThreads)),
            [=](sycl::nd_item<2> it) {
                const int seq = (int)it.get_group(0);
                const int item = (int)it.get_group(1);
                const int tid = (int)it.get_local_id(1);
                int p = 0, l = 0, h = 0;
                if (!rad::adv_compact_item(a, item, &p, &l, &h)) return;
                rad::adv_compact(a, seq, p, l, h, tid, kCompactThreads);
            });
        return 0;
    } catch (...) {
        return -1;
    }
}

#endif /* RAD_HAVE_XPU */
