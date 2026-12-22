// SPDX-License-Identifier: Apache-2.0
/* core/device/xpu.cpp -- Intel XPU (SYCL / Level Zero) device backend.
 *
 * Implements the exact DeviceBackend vtable behind RAD_HAVE_XPU, mirroring core/device/cuda.cpp.
 * RadStream is an in-order sycl::queue* so ABI-52 plugins (libxpu) cast stream straight into
 * sycl::queue* for SYCL kernels and oneMKL SYCL BLAS calls with zero extra indirection. */
#if defined(RAD_HAVE_XPU) && RAD_HAVE_XPU

#include <sycl/sycl.hpp>

#include <algorithm>
#include <atomic>
#include <cctype>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

#include "cvt.h"
#include "device.h"
#include "../rad_internal.h"

extern "C" int rad_xpu_blit_cvt2d(void* dst, uint64_t dpitch, int dst_dtype, const void* src,
                                  uint64_t spitch, int src_dtype, uint64_t n, uint64_t height,
                                  void* stream);
extern "C" int rad_xpu_blit_copy2d(void* dst, uint64_t dpitch, const void* src, uint64_t spitch,
                                   uint64_t width, uint64_t height, void* stream);
extern "C" int rad_xpu_blit_ranges(void* dst, const void* src, uint64_t prefix,
                                   const RadCopyRange* ranges, int n, void* stream);

namespace rad {
namespace {

struct XpuEvent {
    std::mutex  mu;
    sycl::event ev;
    bool        recorded = false;
    unsigned    flags = 0;
};

struct XpuAllocRec {
    int     kind = RAD_MEM_DEVICE;
    int     dev = 0;
    int64_t bytes = 0;
};

struct XpuState {
    std::vector<sycl::device>       devs;
    std::unique_ptr<sycl::context>  ctx;
    std::string                     runtime_ver;
    std::mutex                      alloc_mu;
    std::unordered_map<void*, XpuAllocRec> allocs;
    std::unique_ptr<std::atomic<int64_t>[]> dev_used;
    size_t                                  dev_used_n = 0;
    bool                            initialized = false;
};

XpuState& xpu_state() {
    static XpuState* s = new XpuState();
    return *s;
}

thread_local int t_xpu_dev = 0;

std::string lower_str(std::string s) {
    for (char& c : s) c = (char)std::tolower((unsigned char)c);
    return s;
}

/* Map an Intel GPU (name + optional PCI device ID) to a canonical xpu_* target name. */
std::string classify_intel_arch(const sycl::device& dev) {
    uint32_t pci_id = 0;
#ifdef SYCL_EXT_INTEL_DEVICE_INFO
    try {
        if (dev.has(sycl::aspect::ext_intel_device_id)) {
            pci_id = dev.get_info<sycl::ext::intel::info::device::device_id>();
        }
    } catch (...) {}
#endif
    const uint32_t hi = pci_id & 0xff00u;
    if (hi == 0xe200u) return "xpu_bmg";   /* Battlemage (Arc B580 / B570 / BMG) */
    if (hi == 0x6400u) return "xpu_lnl";   /* Lunar Lake (Xe2 iGPU) */
    if (hi == 0x5600u) return "xpu_dg2";   /* Alchemist (Arc A770 / A750 / A380 / Flex) */
    if (hi == 0x0b00u) return "xpu_pvc";   /* Ponte Vecchio (Data Center GPU Max) */
    if (hi == 0x7d00u) {
        const std::string nm = lower_str(dev.get_info<sycl::info::device::name>());
        if (nm.find("arrow") != std::string::npos) return "xpu_arl";
        return "xpu_mtl";                  /* Meteor Lake / Arrow Lake Xe-LPG */
    }
    if (hi == 0xa700u || hi == 0x4600u || hi == 0x9a00u || hi == 0x4c00u || hi == 0x4900u)
        return "xpu_xelp";                 /* Raptor/Alder/Tiger/Rocket Lake UHD 770 / Iris Xe */

    const std::string nm = lower_str(dev.get_info<sycl::info::device::name>());
    if (nm.find("battlemage") != std::string::npos || nm.find("arc(tm) b") != std::string::npos ||
        nm.find("arc b") != std::string::npos)
        return "xpu_bmg";
    if (nm.find("lunar") != std::string::npos || nm.find("140v") != std::string::npos ||
        nm.find("130v") != std::string::npos)
        return "xpu_lnl";
    if (nm.find("ponte vecchio") != std::string::npos || nm.find("gpu max") != std::string::npos)
        return "xpu_pvc";
    if (nm.find("alchemist") != std::string::npos || nm.find("arc(tm) a") != std::string::npos ||
        nm.find("arc a") != std::string::npos || nm.find("flex") != std::string::npos)
        return "xpu_dg2";
    if (nm.find("meteor") != std::string::npos) return "xpu_mtl";
    if (nm.find("arrow") != std::string::npos) return "xpu_arl";
    if (nm.find("uhd graphics 7") != std::string::npos || nm.find("iris") != std::string::npos)
        return "xpu_xelp";
    return "xpu_spir64";
}

bool xpu_discover() {
    XpuState& st = xpu_state();
    if (st.initialized) return !st.devs.empty();
    st.initialized = true;

    std::vector<sycl::device> l0_gpus;
    std::vector<sycl::device> ocl_gpus;
    try {
        for (const auto& plat : sycl::platform::get_platforms()) {
            const auto be = plat.get_backend();
            for (const auto& dev : plat.get_devices(sycl::info::device_type::gpu)) {
                const uint32_t vid = dev.get_info<sycl::info::device::vendor_id>();
                const std::string vname = lower_str(dev.get_info<sycl::info::device::vendor>());
                const bool is_intel = (vid == 0x8086u) || (vname.find("intel") != std::string::npos);
                if (!is_intel) continue;
                if (be == sycl::backend::ext_oneapi_level_zero) l0_gpus.push_back(dev);
                else if (be == sycl::backend::opencl) ocl_gpus.push_back(dev);
            }
        }
    } catch (const std::exception& e) {
        RAD_DEBUG("device: xpu discovery exception: %s", e.what());
    }

    st.devs = !l0_gpus.empty() ? std::move(l0_gpus) : std::move(ocl_gpus);
    if (st.devs.empty()) return false;

    try {
        st.ctx = std::make_unique<sycl::context>(st.devs);
    } catch (const std::exception& e) {
        RAD_WARN("device: failed to create shared SYCL context (%s); falling back to device 0", e.what());
        st.devs.resize(1);
        try {
            st.ctx = std::make_unique<sycl::context>(st.devs[0]);
        } catch (const std::exception& e2) {
            RAD_WARN("device: failed to create SYCL context on device 0: %s", e2.what());
            st.devs.clear();
            return false;
        }
    }

    st.dev_used_n = st.devs.size();
    st.dev_used = std::make_unique<std::atomic<int64_t>[]>(st.dev_used_n);
    for (size_t i = 0; i < st.dev_used_n; ++i) st.dev_used[i].store(0, std::memory_order_relaxed);

    const bool is_l0 = (st.devs[0].get_backend() == sycl::backend::ext_oneapi_level_zero);
    const std::string drv = st.devs[0].get_info<sycl::info::device::driver_version>();
    st.runtime_ver = std::string(is_l0 ? "SYCL/L0 " : "SYCL/OpenCL ") + drv;
    return true;
}

int cur_dev() {
    const int n = (int)xpu_state().devs.size();
    if (n <= 0) return 0;
    if (t_xpu_dev < 0 || t_xpu_dev >= n) t_xpu_dev = 0;
    return t_xpu_dev;
}

/* ------------------------------------------------------------------ vtable impl */

int x_count(void) { return (int)xpu_state().devs.size(); }

int x_set(int device) {
    if (device < 0 || device >= x_count()) {
        device_set_error("xpu: invalid device %d (count=%d)", device, x_count());
        return RAD_E_INVAL;
    }
    t_xpu_dev = device;
    return RAD_OK;
}

int x_props(int device, RadDeviceProps* out) {
    if (!out || device < 0 || device >= x_count()) return RAD_E_INVAL;
    std::memset(out, 0, sizeof(*out));
    const sycl::device& dev = xpu_state().devs[(size_t)device];

    try {
        const std::string nm = dev.get_info<sycl::info::device::name>();
        std::snprintf(out->name, sizeof(out->name), "%s", nm.c_str());

        const std::string arch = classify_intel_arch(dev);
        std::snprintf(out->arch, sizeof(out->arch), "%s", arch.c_str());

        out->n_cu = (int)dev.get_info<sycl::info::device::max_compute_units>();
        if (out->n_cu <= 0) out->n_cu = 1;

        const auto sgs = dev.get_info<sycl::info::device::sub_group_sizes>();
        int warp = 16;
        if (!sgs.empty()) {
            bool has16 = false;
            for (size_t sz : sgs) {
                if (sz == 16) { has16 = true; break; }
            }
            warp = has16 ? 16 : (int)sgs.front();
        }
        out->warp_size = warp;

        const int64_t gmem = (int64_t)dev.get_info<sycl::info::device::global_mem_size>();
        out->vram_bytes = gmem;
        int64_t free_mem = gmem - xpu_state().dev_used[(size_t)device].load(std::memory_order_relaxed);
#ifdef SYCL_EXT_INTEL_DEVICE_INFO
        try {
            if (dev.has(sycl::aspect::ext_intel_free_memory)) {
                free_mem = (int64_t)dev.get_info<sycl::ext::intel::info::device::free_memory>();
            }
        } catch (...) {}
#endif
        if (free_mem < 0) free_mem = 0;
        if (free_mem > gmem) free_mem = gmem;
        out->vram_free = free_mem;

        out->lds_bytes = (int)dev.get_info<sycl::info::device::local_mem_size>();
#if defined(__clang__)
#  pragma clang diagnostic push
#  pragma clang diagnostic ignored "-Wdeprecated-declarations"
#endif
        out->unified = dev.get_info<sycl::info::device::host_unified_memory>() ? 1 : 0;
#if defined(__clang__)
#  pragma clang diagnostic pop
#endif

        int64_t bw = 0;
#ifdef SYCL_EXT_INTEL_DEVICE_INFO
        try {
            if (dev.has(sycl::aspect::ext_intel_memory_clock_rate) &&
                dev.has(sycl::aspect::ext_intel_memory_bus_width)) {
                const int64_t mhz = (int64_t)dev.get_info<sycl::ext::intel::info::device::memory_clock_rate>();
                const int64_t bits = (int64_t)dev.get_info<sycl::ext::intel::info::device::memory_bus_width>();
                if (mhz > 0 && bits > 0) bw = mhz * 1000000LL * 2LL * (bits / 8LL);
            }
        } catch (...) {}
#endif
        if (bw <= 0) bw = out->unified ? (50LL << 30) : (256LL << 30);
        out->mem_bw_bytes_per_s = bw;
        out->supports_p2p = (x_count() > 1) ? 1 : 0;
    } catch (const std::exception& e) {
        device_set_error("xpu_props(%d): %s", device, e.what());
        return RAD_E_DEVICE;
    }
    return RAD_OK;
}

int x_enable_peer(int self, int peer) {
    if (self < 0 || self >= x_count() || peer < 0 || peer >= x_count()) return RAD_E_INVAL;
    if (self == peer) return RAD_OK;
#ifdef SYCL_EXT_ONEAPI_PEER_ACCESS
    try {
        auto& a = xpu_state().devs[(size_t)self];
        auto& b = xpu_state().devs[(size_t)peer];
        if (a.ext_oneapi_can_access_peer(b, sycl::ext::oneapi::peer_access::access_supported)) {
            a.ext_oneapi_enable_peer_access(b);
            return RAD_OK;
        }
    } catch (...) {}
#endif
    return RAD_E_UNSUPPORTED;
}

void* x_alloc(int64_t bytes, int kind) {
    if (bytes <= 0) {
        device_set_error("xpu_alloc: invalid size %lld", (long long)bytes);
        return nullptr;
    }
    if (kind != RAD_MEM_DEVICE && kind != RAD_MEM_HOST &&
        kind != RAD_MEM_HOST_PINNED && kind != RAD_MEM_HOST_MAPPED) {
        device_set_error("xpu_alloc: invalid memory kind %d", kind);
        return nullptr;
    }
    XpuState& st = xpu_state();
    const int dev = cur_dev();
    void* ptr = nullptr;
    auto report_oom = [&](const char* detail) {
        int64_t free_b = 0;
        const int64_t used_b = st.dev_used[(size_t)dev].load(std::memory_order_relaxed);
#ifdef SYCL_EXT_INTEL_DEVICE_INFO
        try {
            if (st.devs[(size_t)dev].has(sycl::aspect::ext_intel_free_memory))
                free_b = (int64_t)st.devs[(size_t)dev].get_info<sycl::ext::intel::info::device::free_memory>();
        } catch (...) {}
#endif
        device_set_error("xpu_alloc(%lld bytes) on card %d: the driver has %lld free; this process holds %lld (%s)",
                         (long long)bytes, dev, (long long)free_b, (long long)used_b, detail);
    };
    try {
        if (kind == RAD_MEM_DEVICE) {
            ptr = sycl::aligned_alloc_device(256, (size_t)bytes, st.devs[(size_t)dev], *st.ctx);
        } else if (kind == RAD_MEM_HOST_PINNED || kind == RAD_MEM_HOST_MAPPED) {
            ptr = sycl::aligned_alloc_host(4096, (size_t)bytes, *st.ctx);
        } else {
            const size_t aligned = ((size_t)bytes + 4095u) & ~4095u;
            ptr = std::aligned_alloc(4096, aligned);
        }
    } catch (const std::exception& e) {
        report_oom(e.what());
        return nullptr;
    }
    if (!ptr) {
        report_oom("out of memory");
        return nullptr;
    }
    {
        std::lock_guard<std::mutex> lk(st.alloc_mu);
        st.allocs[ptr] = XpuAllocRec{ kind, dev, bytes };
    }
    if (kind == RAD_MEM_DEVICE)
        st.dev_used[(size_t)dev].fetch_add(bytes, std::memory_order_relaxed);
    return ptr;
}

void x_free(void* p, int kind) {
    if (!p) return;
    XpuState& st = xpu_state();
    XpuAllocRec rec{ kind, 0, 0 };
    bool found = false;
    {
        std::lock_guard<std::mutex> lk(st.alloc_mu);
        auto it = st.allocs.find(p);
        if (it != st.allocs.end()) {
            rec = it->second;
            st.allocs.erase(it);
            found = true;
        }
    }
    const int k = found ? rec.kind : kind;
    if (k == RAD_MEM_DEVICE || k == RAD_MEM_HOST_PINNED || k == RAD_MEM_HOST_MAPPED) {
        try {
            sycl::free(p, *st.ctx);
        } catch (...) {}
        if (found && k == RAD_MEM_DEVICE)
            st.dev_used[(size_t)rec.dev].fetch_sub(rec.bytes, std::memory_order_relaxed);
    } else {
        std::free(p);
    }
}

void* x_host_ptr(void* p) {
    if (!p) return nullptr;
    XpuState& st = xpu_state();
    std::lock_guard<std::mutex> lk(st.alloc_mu);
    auto it = st.allocs.find(p);
    if (it != st.allocs.end() && it->second.kind == RAD_MEM_DEVICE) return nullptr;
    return p;
}

void* x_device_ptr(void* p) { return p; }

int x_stream_create(RadStream* out, int high_priority) {
    if (!out) return RAD_E_INVAL;
    XpuState& st = xpu_state();
    const int dev = cur_dev();
    sycl::queue* q = nullptr;
    (void)high_priority;
    try {
        q = new sycl::queue(*st.ctx, st.devs[(size_t)dev],
                            sycl::property_list{ sycl::property::queue::in_order{},
                                                 sycl::property::queue::enable_profiling{} });
    } catch (...) {
        try {
            q = new sycl::queue(*st.ctx, st.devs[(size_t)dev],
                                sycl::property_list{ sycl::property::queue::in_order{} });
        } catch (const std::exception& e) {
            device_set_error("xpu_stream_create: %s", e.what());
            return RAD_E_DEVICE;
        }
    }
    *out = reinterpret_cast<RadStream>(q);
    return RAD_OK;
}

void x_stream_destroy(RadStream s) {
    if (!s) return;
    auto* q = reinterpret_cast<sycl::queue*>(s);
    try { q->wait(); } catch (...) {}
    delete q;
}

int x_stream_sync(RadStream s) {
    if (!s) {
        device_set_error("xpu_stream_sync: null stream");
        return RAD_E_INVAL;
    }
    auto* q = reinterpret_cast<sycl::queue*>(s);
    try {
        q->wait_and_throw();
        return RAD_OK;
    } catch (const std::exception& e) {
        device_set_error("xpu_stream_sync: %s", e.what());
        return RAD_E_DEVICE;
    }
}

int x_event_create(RadEvent* out, unsigned flags) {
    if (!out) return RAD_E_INVAL;
    auto* ev = new XpuEvent();
    ev->flags = flags;
    *out = reinterpret_cast<RadEvent>(ev);
    return RAD_OK;
}

void x_event_destroy(RadEvent e) {
    delete reinterpret_cast<XpuEvent*>(e);
}

int x_event_record(RadEvent e, RadStream s) {
    if (!e || !s) {
        device_set_error("xpu_event_record: null event or stream");
        return RAD_E_INVAL;
    }
    auto* ev = reinterpret_cast<XpuEvent*>(e);
    auto* q = reinterpret_cast<sycl::queue*>(s);
    try {
        /* Submit a real 1-item marker task on this in-order queue rather than
         * ext_oneapi_submit_barrier(), which can yield a UR internal event on an empty queue
         * that aborts urEventWait and lacks profiling timestamps. */
        sycl::event ne = q->single_task([]() {});
        std::lock_guard<std::mutex> lk(ev->mu);
        ev->ev = std::move(ne);
        ev->recorded = true;
        return RAD_OK;
    } catch (const std::exception& ex) {
        device_set_error("xpu_event_record: %s", ex.what());
        return RAD_E_DEVICE;
    }
}

int x_event_wait(RadStream s, RadEvent e) {
    if (!s || !e) {
        device_set_error("xpu_event_wait: null stream or event");
        return RAD_E_INVAL;
    }
    auto* ev = reinterpret_cast<XpuEvent*>(e);
    auto* q = reinterpret_cast<sycl::queue*>(s);
    sycl::event snap;
    {
        std::lock_guard<std::mutex> lk(ev->mu);
        if (!ev->recorded) return RAD_OK;
        snap = ev->ev;
    }
    try {
        q->ext_oneapi_submit_barrier({ snap });
        return RAD_OK;
    } catch (const std::exception& ex) {
        device_set_error("xpu_event_wait: %s", ex.what());
        return RAD_E_DEVICE;
    }
}

int x_event_query(RadEvent e) {
    if (!e) return RAD_E_INVAL;
    auto* ev = reinterpret_cast<XpuEvent*>(e);
    sycl::event snap;
    {
        std::lock_guard<std::mutex> lk(ev->mu);
        if (!ev->recorded) return 1;
        snap = ev->ev;
    }
    try {
        const auto st = snap.get_info<sycl::info::event::command_execution_status>();
        return st == sycl::info::event_command_status::complete ? 1 : 0;
    } catch (...) {
        return RAD_E_DEVICE;
    }
}

int x_event_sync(RadEvent e) {
    if (!e) return RAD_E_INVAL;
    auto* ev = reinterpret_cast<XpuEvent*>(e);
    if (!(ev->flags & RAD_EVENT_HOST_WAIT)) {
        device_set_error("xpu_event_sync: event was not created with RAD_EVENT_HOST_WAIT");
        return RAD_E_INVAL;
    }
    sycl::event snap;
    {
        std::lock_guard<std::mutex> lk(ev->mu);
        if (!ev->recorded) return RAD_OK;
        snap = ev->ev;
    }
    try {
        snap.wait_and_throw();
        return RAD_OK;
    } catch (const std::exception& ex) {
        device_set_error("xpu_event_sync: %s", ex.what());
        return RAD_E_DEVICE;
    }
}

int x_event_elapsed_ms(RadEvent a, RadEvent b, float* out) {
    if (!a || !b || !out) return RAD_E_INVAL;
    auto* ea = reinterpret_cast<XpuEvent*>(a);
    auto* eb = reinterpret_cast<XpuEvent*>(b);
    sycl::event sa, sb;
    {
        std::lock_guard<std::mutex> lk(ea->mu);
        if (!ea->recorded) {
            device_set_error("xpu_event_elapsed_ms: start event has not been recorded");
            return RAD_E_STATE;
        }
        sa = ea->ev;
    }
    {
        std::lock_guard<std::mutex> lk(eb->mu);
        if (!eb->recorded) {
            device_set_error("xpu_event_elapsed_ms: end event has not been recorded");
            return RAD_E_STATE;
        }
        sb = eb->ev;
    }
    try {
        const uint64_t ta = sa.get_profiling_info<sycl::info::event_profiling::command_end>();
        const uint64_t tb = sb.get_profiling_info<sycl::info::event_profiling::command_end>();
        *out = tb >= ta ? (float)((double)(tb - ta) * 1e-6) : 0.0f;
        return RAD_OK;
    } catch (...) {
        *out = 0.0f;
        return RAD_OK;
    }
}

void x_host_wrote(void) {
    std::atomic_thread_fence(std::memory_order_seq_cst);
}

int x_memcpy_async(void* dst, const void* src, int64_t bytes, RadStream s) {
    if (!s) {
        device_set_error("xpu_memcpy_async: null stream");
        return RAD_E_INVAL;
    }
    if (bytes == 0) return RAD_OK;
    if (!dst || !src || bytes < 0) {
        device_set_error("xpu_memcpy_async: invalid arguments");
        return RAD_E_INVAL;
    }
    auto* q = reinterpret_cast<sycl::queue*>(s);
    try {
        q->memcpy(dst, src, (size_t)bytes);
        return RAD_OK;
    } catch (const std::exception& e) {
        device_set_error("xpu_memcpy_async(%lld): %s", (long long)bytes, e.what());
        return RAD_E_DEVICE;
    }
}

int x_memcpy_2d_async(void* dst, int64_t dpitch, const void* src, int64_t spitch,
                      int64_t width, int64_t height, RadStream s) {
    if (width == 0 || height == 0) return RAD_OK;
    if (!dst || !src || !s || width < 0 || height < 0 || dpitch < width || spitch < width)
        return RAD_E_INVAL;
    if (dpitch == width && spitch == width)
        return x_memcpy_async(dst, src, width * height, s);
    auto* q = reinterpret_cast<sycl::queue*>(s);
    /* If either pointer is ordinary (non-USM) host memory, copy row by row via q->memcpy;
     * if both are USM (device or host), launch one strided SYCL 2D copy kernel. */
    const auto dk = sycl::get_pointer_type(dst, *xpu_state().ctx);
    const auto sk = sycl::get_pointer_type(src, *xpu_state().ctx);
    if (dk == sycl::usm::alloc::unknown || sk == sycl::usm::alloc::unknown) {
        try {
            auto* dp = reinterpret_cast<uint8_t*>(dst);
            const auto* sp = reinterpret_cast<const uint8_t*>(src);
            for (int64_t r = 0; r < height; ++r)
                q->memcpy(dp + r * dpitch, sp + r * spitch, (size_t)width);
            return RAD_OK;
        } catch (const std::exception& e) {
            device_set_error("xpu_memcpy_2d_async: %s", e.what());
            return RAD_E_DEVICE;
        }
    }
    return rad_xpu_blit_copy2d(dst, (uint64_t)dpitch, src, (uint64_t)spitch,
                               (uint64_t)width, (uint64_t)height, s) == 0
               ? RAD_OK : RAD_E_DEVICE;
}

int x_memset_async(void* dst, int value, int64_t bytes, RadStream s) {
    if (!s) {
        device_set_error("xpu_memset_async: null stream");
        return RAD_E_INVAL;
    }
    if (bytes < 0) {
        device_set_error("xpu_memset_async: negative bytes %lld", (long long)bytes);
        return RAD_E_INVAL;
    }
    if (bytes == 0) return RAD_OK;
    if (!dst) {
        device_set_error("xpu_memset_async: null dst");
        return RAD_E_INVAL;
    }
    if (sycl::get_pointer_type(dst, *xpu_state().ctx) == sycl::usm::alloc::unknown) {
        device_set_error("xpu_memset_async: dst pointer is not device-accessible USM memory");
        return RAD_E_UNSUPPORTED;
    }
    auto* q = reinterpret_cast<sycl::queue*>(s);
    try {
        q->memset(dst, value, (size_t)bytes);
        return RAD_OK;
    } catch (const std::exception& e) {
        device_set_error("xpu_memset_async(%lld): %s", (long long)bytes, e.what());
        return RAD_E_DEVICE;
    }
}

int x_memcpy_ranges_async(void* dst, const void* src, int64_t prefix,
                          const RadCopyRange* ranges, int n, RadStream s) {
    if (!s) {
        device_set_error("xpu_memcpy_ranges_async: null stream");
        return RAD_E_INVAL;
    }
    if (prefix < 0 || n < 0 || (n > 0 && !ranges) || (prefix % 16) != 0) {
        device_set_error("xpu_memcpy_ranges_async: invalid prefix or ranges");
        return RAD_E_INVAL;
    }
    if (prefix == 0 && n == 0) return RAD_OK;
    if (!dst || !src) {
        device_set_error("xpu_memcpy_ranges_async: null dst or src");
        return RAD_E_INVAL;
    }
    if (((uintptr_t)dst & 15u) != 0 || ((uintptr_t)src & 15u) != 0) {
        device_set_error("xpu_memcpy_ranges_async: dst/src must be 16-byte aligned");
        return RAD_E_UNSUPPORTED;
    }
    return rad_xpu_blit_ranges(dst, src, (uint64_t)prefix, ranges, n, s) == 0
               ? RAD_OK : RAD_E_DEVICE;
}

int x_memcpy_list_async(const RadCopySeg* segs, int n, unsigned flags, RadStream s) {
    (void)flags;
    if (n <= 0) return RAD_OK;
    if (!segs || !s) return RAD_E_INVAL;
    auto* q = reinterpret_cast<sycl::queue*>(s);
    try {
        for (int i = 0; i < n; ++i) {
            if (segs[i].bytes > 0)
                q->memcpy(segs[i].dst, segs[i].src, (size_t)segs[i].bytes);
        }
        return RAD_OK;
    } catch (const std::exception& e) {
        device_set_error("xpu_memcpy_list_async: %s", e.what());
        return RAD_E_DEVICE;
    }
}

int x_memcpy_list_event(const RadCopySeg* segs, int n, unsigned flags, const RadEvent* after,
                        int n_after, const RadEvent* done, int n_done, RadStream s) {
    if (!s) return RAD_E_INVAL;
    for (int i = 0; i < n_after; ++i) {
        if (after && after[i]) {
            const int rc = x_event_wait(s, after[i]);
            if (rc != RAD_OK) return rc;
        }
    }
    const int rc = x_memcpy_list_async(segs, n, flags, s);
    if (rc != RAD_OK) return rc;
    for (int i = 0; i < n_done; ++i) {
        if (done && done[i]) {
            const int er = x_event_record(done[i], s);
            if (er != RAD_OK) return er;
        }
    }
    return RAD_OK;
}

int x_memcpy_2d_cvt_async(void* dst, int64_t dpitch, int dst_dtype, const void* src,
                          int64_t spitch, int src_dtype, int64_t n, int64_t height,
                          RadStream s) {
    if (!rad_cvt::pair_ok(dst_dtype, src_dtype)) return RAD_E_UNSUPPORTED;
    if (!s) {
        device_set_error("xpu_memcpy_2d_cvt_async: null stream");
        return RAD_E_INVAL;
    }
    if (n < 0 || height < 0) return RAD_E_INVAL;
    const int64_t dst_eb = (dst_dtype == RAD_F32) ? 4 : 2;
    const int64_t src_eb = (src_dtype == RAD_F32) ? 4 : 2;
    if (dpitch < n * dst_eb || (dpitch % dst_eb) != 0 ||
        spitch < n * src_eb || (spitch % src_eb) != 0) {
        device_set_error("xpu_memcpy_2d_cvt_async: misaligned or too-small pitch");
        return RAD_E_INVAL;
    }
    if (n == 0 || height == 0) return RAD_OK;
    if (!dst || !src) return RAD_E_INVAL;
    return rad_xpu_blit_cvt2d(dst, (uint64_t)dpitch, dst_dtype, src, (uint64_t)spitch, src_dtype,
                              (uint64_t)n, (uint64_t)height, s) == 0
               ? RAD_OK : RAD_E_DEVICE;
}

int x_link_hold(RadStream s, int on) { (void)s; (void)on; return RAD_OK; }
void* x_link_gate(RadStream s) { (void)s; return nullptr; }

int x_vram_used(int device, int64_t* out) {
    if (!out || device < 0 || device >= x_count()) return RAD_E_INVAL;
    const sycl::device& dev = xpu_state().devs[(size_t)device];
#ifdef SYCL_EXT_INTEL_DEVICE_INFO
    try {
        if (dev.has(sycl::aspect::ext_intel_free_memory)) {
            const int64_t tot = (int64_t)dev.get_info<sycl::info::device::global_mem_size>();
            const int64_t fr  = (int64_t)dev.get_info<sycl::ext::intel::info::device::free_memory>();
            *out = tot > fr ? (tot - fr) : 0;
            return RAD_OK;
        }
    } catch (...) {}
#endif
    *out = xpu_state().dev_used[(size_t)device].load(std::memory_order_relaxed);
    return RAD_OK;
}

int x_integrated(int device) {
    if (device < 0 || device >= x_count()) return 0;
    try {
#if defined(__clang__)
#  pragma clang diagnostic push
#  pragma clang diagnostic ignored "-Wdeprecated-declarations"
#endif
        return xpu_state().devs[(size_t)device].get_info<sycl::info::device::host_unified_memory>() ? 1 : 0;
#if defined(__clang__)
#  pragma clang diagnostic pop
#endif
    } catch (...) {
        return 0;
    }
}

int x_peer_access(int self, int peer) {
    if (self < 0 || self >= x_count() || peer < 0 || peer >= x_count()) return -1;
    if (self == peer) return 1;
#ifdef SYCL_EXT_ONEAPI_PEER_ACCESS
    try {
        return xpu_state().devs[(size_t)self].ext_oneapi_can_access_peer(
                   xpu_state().devs[(size_t)peer],
                   sycl::ext::oneapi::peer_access::access_supported)
                   ? 1 : 0;
    } catch (...) {}
#endif
    return 0;
}

int x_pci_address(int device, char* out, int cap) {
    if (!out || cap <= 0 || device < 0 || device >= x_count()) return RAD_E_INVAL;
#ifdef SYCL_EXT_INTEL_DEVICE_INFO
    try {
        const auto& dev = xpu_state().devs[(size_t)device];
        if (dev.has(sycl::aspect::ext_intel_pci_address)) {
            const std::string bdf = dev.get_info<sycl::ext::intel::info::device::pci_address>();
            if (!bdf.empty()) {
                std::snprintf(out, (size_t)cap, "%s", bdf.c_str());
                return RAD_OK;
            }
        }
    } catch (...) {}
#endif
    return RAD_E_UNSUPPORTED;
}

int x_runtime_version(char* out, int cap) {
    if (!out || cap <= 0) return RAD_E_INVAL;
    std::snprintf(out, (size_t)cap, "%s", xpu_state().runtime_ver.c_str());
    return RAD_OK;
}

int x_dma_lane(int device, char* out, int cap) {
    (void)device;
    if (!out || cap <= 0) return RAD_E_INVAL;
    std::snprintf(out, (size_t)cap, "SYCL USM queue copy engine");
    return RAD_OK;
}

const DeviceBackend g_xpu = {
    "xpu",
    x_count, x_set, x_props, x_enable_peer,
    x_alloc, x_free, x_host_ptr, x_device_ptr,
    x_stream_create, x_stream_destroy, x_stream_sync,
    x_event_create, x_event_destroy, x_event_record, x_event_wait,
    x_event_query, x_event_sync, x_event_elapsed_ms,
    x_host_wrote,
    x_memcpy_async, x_memcpy_2d_async, x_memset_async, x_memcpy_ranges_async,
    x_memcpy_list_async,
    x_link_hold, x_link_gate,
    /* Recorded passes (tapes): null in Phase 1 (explicitly supported by device.h). */
    nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
    /* Elastic VMem: null in Phase 1 (static startup pool sizing). */
    nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
    x_vram_used,
    nullptr, nullptr,   /* code_mark, code_runs: plugins validate arch via target_covers */
    x_integrated,
    x_peer_access,
    x_pci_address,
    x_runtime_version,
    x_dma_lane,
    /* Expert prefetch (xp_*): null. */
    nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
    /* Gates, event_dma, map_file, stuck_ms, vmem_*, peer_launch/cards_claim, stream_counts: null. */
    nullptr, nullptr, nullptr,
    nullptr,
    nullptr,
    nullptr,
    nullptr, nullptr,
    nullptr,
    nullptr,
    nullptr, nullptr,
    nullptr, nullptr,
    x_memcpy_2d_cvt_async,
    x_memcpy_list_event,
    nullptr,
    nullptr,
    nullptr,
};

}  // namespace

const DeviceBackend* xpu_backend_if_present(void) {
    if (!xpu_discover()) return nullptr;
    return &g_xpu;
}

}  // namespace rad

#endif /* RAD_HAVE_XPU */
