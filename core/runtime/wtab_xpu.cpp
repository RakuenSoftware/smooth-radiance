// SPDX-License-Identifier: Apache-2.0
/* core/runtime/wtab_xpu.cpp -- SYCL launcher for in-stream weight-table patching (see wtab.h). */
#if defined(RAD_HAVE_XPU) && RAD_HAVE_XPU

#include <sycl/sycl.hpp>

#include "wtab.h"

extern "C" int rad_wtab_patch_launch(const rad::WtabPatch* patch, void* stream) {
    if (!patch || patch->n == 0) return 0;
    auto* q = reinterpret_cast<sycl::queue*>(stream);
    if (!q) return -1;
    const rad::WtabPatch p = *patch;
    try {
        q->parallel_for(sycl::range<1>((size_t)p.n), [=](sycl::id<1> idx) {
            const uint32_t i = (uint32_t)idx[0];
            *p.dst[i] = p.val[i];
        });
        return 0;
    } catch (...) {
        return -1;
    }
}

#endif /* RAD_HAVE_XPU */
