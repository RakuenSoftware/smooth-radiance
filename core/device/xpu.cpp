// SPDX-License-Identifier: Apache-2.0
/* core/device/xpu.cpp -- Intel XPU (SYCL / Level Zero) device backend.
 *
 * Implements the exact DeviceBackend vtable behind RAD_HAVE_XPU, mirroring core/device/cuda.cpp.
 * RadStream is an in-order sycl::queue* so ABI-52 plugins (libxpu) cast stream straight into
 * sycl::queue* for SYCL kernels and oneMKL SYCL BLAS calls with zero extra indirection. */
#if defined(RAD_HAVE_XPU) && RAD_HAVE_XPU

#include <sycl/sycl.hpp>
#if __has_include(<level_zero/ze_api.h>) && __has_include(<sycl/ext/oneapi/backend/level_zero.hpp>)
#  include <level_zero/ze_api.h>
#  include <sycl/ext/oneapi/backend/level_zero.hpp>
#  define RAD_XPU_HAVE_L0_HEADERS 1
#else
#  define RAD_XPU_HAVE_L0_HEADERS 0
#endif

#include <dlfcn.h>
#include <sys/mman.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cctype>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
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
extern "C" int rad_xpu_gate_wait(volatile uint32_t* flag, void* stream);
extern "C" int rad_xpu_blit_copy(void* dst, const void* src, uint64_t bytes, void* stream);

namespace rad {
namespace {

struct XpuEvent {
    std::mutex  mu;
    sycl::event ev;
    bool        recorded = false;
    bool        profiled = false;
    unsigned    flags = 0;
    std::chrono::steady_clock::time_point host_ts{};
};

struct XpuAllocRec {
    int     kind = RAD_MEM_DEVICE;
    int     dev = 0;
    int64_t bytes = 0;
};

struct XpuMappedFile {
    int64_t bytes = 0;
    bool    pinned = false;
};

struct XpuGateState {
    std::mutex              mu;
    std::condition_variable cv;
    bool                    open = false;
};

struct XpuGate {
    std::shared_ptr<XpuGateState> state;
    RadStream                     stream = nullptr;
};

struct XpuState {
    std::vector<sycl::device>       devs;
    std::unique_ptr<sycl::context>  ctx;
    std::string                     runtime_ver;
    std::mutex                      alloc_mu;
    std::unordered_map<void*, XpuAllocRec> allocs;
    std::mutex                      mapfile_mu;
    std::unordered_map<void*, XpuMappedFile> mapfiles;
    std::mutex                      gate_mu;
    std::unordered_map<RadStream, int> stream_gates;
    std::unique_ptr<std::atomic<int64_t>[]> dev_used;
    size_t                                  dev_used_n = 0;
    bool                            initialized = false;
};

/* ================================================================== Level Zero VMM
 * Adapted from vllm-project/vllm-xpu-kernels csrc/xpu/vmm.cpp (Apache-2.0).
 * Dynamically resolves Level Zero VMM symbols via dlopen("libze_loader.so.1") so there is no
 * hard link dependency on libze_loader and OpenCL-only systems fall back cleanly. */
#if RAD_XPU_HAVE_L0_HEADERS
struct ZeVmmFns {
    void* lib = nullptr;
    ze_result_t (*query_page_size)(ze_context_handle_t, ze_device_handle_t, size_t, size_t*) = nullptr;
    ze_result_t (*reserve)(ze_context_handle_t, const void*, size_t, void**) = nullptr;
    ze_result_t (*free_va)(ze_context_handle_t, const void*, size_t) = nullptr;
    ze_result_t (*phys_create)(ze_context_handle_t, ze_device_handle_t,
                               const ze_physical_mem_desc_t*, ze_physical_mem_handle_t*) = nullptr;
    ze_result_t (*phys_destroy)(ze_context_handle_t, ze_physical_mem_handle_t) = nullptr;
    ze_result_t (*map)(ze_context_handle_t, const void*, size_t, ze_physical_mem_handle_t,
                       size_t, ze_memory_access_attribute_t) = nullptr;
    ze_result_t (*unmap)(ze_context_handle_t, const void*, size_t) = nullptr;
    ze_result_t (*set_access)(ze_context_handle_t, const void*, size_t,
                              ze_memory_access_attribute_t) = nullptr;
    bool ok = false;
};

const ZeVmmFns& ze_vmm_fns() {
    static const ZeVmmFns f = [] {
        ZeVmmFns x;
        auto load_sym = [&](const char* name) -> void* {
            if (x.lib) {
                if (void* p = dlsym(x.lib, name)) return p;
            }
            return dlsym(RTLD_DEFAULT, name);
        };
        x.lib = dlopen("libze_loader.so.1", RTLD_LAZY | RTLD_LOCAL);
        x.query_page_size = reinterpret_cast<decltype(x.query_page_size)>(load_sym("zeVirtualMemQueryPageSize"));
        x.reserve         = reinterpret_cast<decltype(x.reserve)>(load_sym("zeVirtualMemReserve"));
        x.free_va         = reinterpret_cast<decltype(x.free_va)>(load_sym("zeVirtualMemFree"));
        x.phys_create     = reinterpret_cast<decltype(x.phys_create)>(load_sym("zePhysicalMemCreate"));
        x.phys_destroy    = reinterpret_cast<decltype(x.phys_destroy)>(load_sym("zePhysicalMemDestroy"));
        x.map             = reinterpret_cast<decltype(x.map)>(load_sym("zeVirtualMemMap"));
        x.unmap           = reinterpret_cast<decltype(x.unmap)>(load_sym("zeVirtualMemUnmap"));
        x.set_access      = reinterpret_cast<decltype(x.set_access)>(load_sym("zeVirtualMemSetAccessAttribute"));
        x.ok = x.query_page_size && x.reserve && x.free_va && x.phys_create &&
               x.phys_destroy && x.map && x.unmap && x.set_access;
        return x;
    }();
    return f;
}

struct XpuVmmMapping {
    ze_physical_mem_handle_t handle = nullptr;
    ze_context_handle_t      ctx    = nullptr;
    int64_t                  bytes  = 0;
    int                      device = 0;
};

std::mutex                          g_xpu_vmm_mu;
std::map<uintptr_t, XpuVmmMapping>  g_xpu_vmm_maps;

bool is_xpu_vmm_ptr(const void* p) {
    if (!p) return false;
    const uintptr_t addr = reinterpret_cast<uintptr_t>(p);
    std::lock_guard<std::mutex> lk(g_xpu_vmm_mu);
    auto it = g_xpu_vmm_maps.upper_bound(addr);
    if (it == g_xpu_vmm_maps.begin()) return false;
    --it;
    return addr >= it->first && addr < it->first + (uintptr_t)it->second.bytes;
}
#else
bool is_xpu_vmm_ptr(const void*) { return false; }
#endif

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
    /* Check rad_dev_map_file() entries first so RAD_MEM_HOST_MAPPED frees unmap/release cleanly. */
    if (kind == RAD_MEM_HOST_MAPPED) {
        XpuMappedFile mf{};
        bool is_mf = false;
        {
            std::lock_guard<std::mutex> lk(st.mapfile_mu);
            auto it = st.mapfiles.find(p);
            if (it != st.mapfiles.end()) {
                mf = it->second;
                st.mapfiles.erase(it);
                is_mf = true;
            }
        }
        if (is_mf) {
#if defined(SYCL_EXT_ONEAPI_PREPARE_FOR_DEVICE_COPY)
            if (mf.pinned) {
                try {
                    sycl::ext::oneapi::experimental::release_from_device_copy(p, *st.ctx);
                } catch (...) {}
            }
#endif
            ::munmap(p, (size_t)mf.bytes);
            return;
        }
    }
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

void* x_map_file(int fd, int64_t foff, int64_t bytes) {
    if (fd < 0 || foff < 0 || bytes <= 0) {
        device_set_error("xpu_map_file: invalid arguments (fd=%d foff=%lld bytes=%lld)",
                         fd, (long long)foff, (long long)bytes);
        return nullptr;
    }
    void* p = ::mmap(nullptr, (size_t)bytes, PROT_READ | PROT_WRITE, MAP_SHARED, fd, (off_t)foff);
    if (p == MAP_FAILED) {
        device_set_error("xpu_map_file: mmap(%lld bytes) failed", (long long)bytes);
        return nullptr;
    }
    XpuState& st = xpu_state();
    bool pinned = false;
#if defined(SYCL_EXT_ONEAPI_PREPARE_FOR_DEVICE_COPY)
    try {
        sycl::ext::oneapi::experimental::prepare_for_device_copy(p, (size_t)bytes, *st.ctx);
        pinned = true;
    } catch (...) {
        pinned = false;
    }
#endif
    {
        std::lock_guard<std::mutex> lk(st.mapfile_mu);
        st.mapfiles[p] = XpuMappedFile{ bytes, pinned };
    }
    return p;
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

bool xpu_profiling_enabled() {
    static const bool on = [] {
        const char* e = std::getenv("RADIANCE_XPU_PROFILE");
        return (e && e[0] == '1' && e[1] == '\0');
    }();
    return on;
}

std::mutex                              g_xpu_stream_mu;
std::unordered_map<int, sycl::queue*>   g_xpu_primary_q;

sycl::queue* xpu_primary_queue(int dev) {
    std::lock_guard<std::mutex> lk(g_xpu_stream_mu);
    auto it = g_xpu_primary_q.find(dev);
    return it != g_xpu_primary_q.end() ? it->second : nullptr;
}

int x_stream_create(RadStream* out, int high_priority) {
    if (!out) return RAD_E_INVAL;
    XpuState& st = xpu_state();
    const int dev = cur_dev();
    sycl::queue* q = nullptr;
    (void)high_priority;
    const bool prof = xpu_profiling_enabled();
    try {
        if (prof) {
            q = new sycl::queue(*st.ctx, st.devs[(size_t)dev],
                                sycl::property_list{ sycl::property::queue::in_order{},
                                                     sycl::property::queue::enable_profiling{} });
        } else {
            q = new sycl::queue(*st.ctx, st.devs[(size_t)dev],
                                sycl::property_list{ sycl::property::queue::in_order{} });
        }
    } catch (...) {
        try {
            q = new sycl::queue(*st.ctx, st.devs[(size_t)dev],
                                sycl::property_list{ sycl::property::queue::in_order{} });
        } catch (const std::exception& e) {
            device_set_error("xpu_stream_create: %s", e.what());
            return RAD_E_DEVICE;
        }
    }
    if (!high_priority) {
        std::lock_guard<std::mutex> lk(g_xpu_stream_mu);
        if (!g_xpu_primary_q[dev]) g_xpu_primary_q[dev] = q;
    }
    *out = reinterpret_cast<RadStream>(q);
    return RAD_OK;
}

void x_stream_destroy(RadStream s) {
    if (!s) return;
    auto* q = reinterpret_cast<sycl::queue*>(s);
    {
        std::lock_guard<std::mutex> lk(g_xpu_stream_mu);
        for (auto it = g_xpu_primary_q.begin(); it != g_xpu_primary_q.end(); ) {
            if (it->second == q) it = g_xpu_primary_q.erase(it);
            else ++it;
        }
    }
    try { q->wait(); } catch (...) {}
    delete q;
}

int x_stream_sync(RadStream s) {
    if (!s) {
        device_set_error("xpu_stream_sync: null stream");
        return RAD_E_INVAL;
    }
    {
        XpuState& st = xpu_state();
        std::lock_guard<std::mutex> lk(st.gate_mu);
        auto it = st.stream_gates.find(s);
        if (it != st.stream_gates.end() && it->second > 0) {
            device_set_error("rad_stream_sync: stream has a closed gate; open it with "
                             "rad_gate_open first");
            return RAD_E_STATE;
        }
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

int x_stream_gate(RadStream s, void** gate) {
    if (!s || !gate) return RAD_E_INVAL;
    *gate = nullptr;
    auto* q = reinterpret_cast<sycl::queue*>(s);
    auto gs = std::make_shared<XpuGateState>();
    auto* g = new (std::nothrow) XpuGate{ gs, s };
    if (!g) return RAD_E_NOMEM;
    try {
        /* Hold subsequent commands on this in-order SYCL queue behind a host_task instead of a
         * GPU spin-loop kernel, avoiding Linux i915/xe hangcheck resets on integrated GPUs. */
        q->submit([gs](sycl::handler& h) {
            h.host_task([gs]() {
                std::unique_lock<std::mutex> lk(gs->mu);
                gs->cv.wait(lk, [&] { return gs->open; });
            });
        });
    } catch (const std::exception& e) {
        delete g;
        device_set_error("xpu_stream_gate: %s", e.what());
        return RAD_E_DEVICE;
    }
    {
        XpuState& st = xpu_state();
        std::lock_guard<std::mutex> lk(st.gate_mu);
        st.stream_gates[s] += 1;
    }
    *gate = g;
    return RAD_OK;
}

int x_gate_open(void* gate) {
    if (!gate) return RAD_E_INVAL;
    auto* g = reinterpret_cast<XpuGate*>(gate);
    XpuState& st = xpu_state();
    {
        std::lock_guard<std::mutex> lk(st.gate_mu);
        auto it = st.stream_gates.find(g->stream);
        if (it != st.stream_gates.end() && it->second > 0) {
            if (--it->second == 0) st.stream_gates.erase(it);
        }
    }
    {
        std::lock_guard<std::mutex> lk(g->state->mu);
        g->state->open = true;
    }
    g->state->cv.notify_all();
    delete g;
    return RAD_OK;
}

int64_t x_gate_room(RadStream s) {
    return s ? 256 : 0;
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
        const bool has_prof = q->has_property<sycl::property::queue::enable_profiling>();
        std::lock_guard<std::mutex> lk(ev->mu);
        ev->ev = std::move(ne);
        ev->recorded = true;
        ev->profiled = has_prof;
        ev->host_ts = std::chrono::steady_clock::now();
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
    bool pa = false, pb = false;
    std::chrono::steady_clock::time_point hta{}, htb{};
    {
        std::lock_guard<std::mutex> lk(ea->mu);
        if (!ea->recorded) {
            device_set_error("xpu_event_elapsed_ms: start event has not been recorded");
            return RAD_E_STATE;
        }
        sa = ea->ev; pa = ea->profiled; hta = ea->host_ts;
    }
    {
        std::lock_guard<std::mutex> lk(eb->mu);
        if (!eb->recorded) {
            device_set_error("xpu_event_elapsed_ms: end event has not been recorded");
            return RAD_E_STATE;
        }
        sb = eb->ev; pb = eb->profiled; htb = eb->host_ts;
    }
    if (pa && pb) {
        try {
            const uint64_t ta = sa.get_profiling_info<sycl::info::event_profiling::command_end>();
            const uint64_t tb = sb.get_profiling_info<sycl::info::event_profiling::command_end>();
            *out = tb >= ta ? (float)((double)(tb - ta) * 1e-6) : 0.0f;
            return RAD_OK;
        } catch (...) {}
    }
    const double ms = std::chrono::duration<double, std::milli>(htb - hta).count();
    *out = ms > 0.0 ? (float)ms : 0.0f;
    return RAD_OK;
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
        /* When both ends are USM host memory and a stream gate may be closed, run an async GPU
         * copy kernel so UR/L0 does not execute a synchronous host memcpy ahead of the gate. */
        const auto dk = sycl::get_pointer_type(dst, *xpu_state().ctx);
        const auto sk = sycl::get_pointer_type(src, *xpu_state().ctx);
        if (dk == sycl::usm::alloc::host && sk == sycl::usm::alloc::host) {
            if (rad_xpu_blit_copy(dst, src, (uint64_t)bytes, s) == 0) return RAD_OK;
        }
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
    /* Both USM allocations and Level Zero VMM mappings are device-accessible. */
    const bool d_gpu = (sycl::get_pointer_type(dst, *xpu_state().ctx) != sycl::usm::alloc::unknown) ||
                       is_xpu_vmm_ptr(dst);
    const bool s_gpu = (sycl::get_pointer_type(src, *xpu_state().ctx) != sycl::usm::alloc::unknown) ||
                       is_xpu_vmm_ptr(src);
    if (!d_gpu || !s_gpu) {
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
    const bool dev_ok =
        (sycl::get_pointer_type(dst, *xpu_state().ctx) != sycl::usm::alloc::unknown) ||
        is_xpu_vmm_ptr(dst);
    if (!dev_ok) {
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

/* ------------------------------------------------------------------ elastic memory (Level Zero VMM)
 * Ported from vllm-project/vllm-xpu-kernels csrc/xpu/vmm.cpp (Apache-2.0). */
#if RAD_XPU_HAVE_L0_HEADERS
static bool x_l0_handles(int dev, ze_context_handle_t* out_ctx, ze_device_handle_t* out_dev) {
    XpuState& st = xpu_state();
    if (!st.ctx || dev < 0 || dev >= (int)st.devs.size()) return false;
    if (st.devs[(size_t)dev].get_backend() != sycl::backend::ext_oneapi_level_zero) return false;
    try {
        if (out_ctx) *out_ctx = sycl::get_native<sycl::backend::ext_oneapi_level_zero>(*st.ctx);
        if (out_dev) *out_dev = sycl::get_native<sycl::backend::ext_oneapi_level_zero>(st.devs[(size_t)dev]);
        return true;
    } catch (...) {
        return false;
    }
}

int64_t x_vmem_granularity(void) {
    const ZeVmmFns& v = ze_vmm_fns();
    if (!v.ok) return 0;
    ze_context_handle_t ctx = nullptr;
    ze_device_handle_t dev = nullptr;
    if (!x_l0_handles(cur_dev(), &ctx, &dev)) return 0;
    size_t g = 0;
    /* Query the page size for a 2 MiB region so chunked KV/paging allocations match L0 alignment. */
    if (v.query_page_size(ctx, dev, 2u * 1024u * 1024u, &g) != ZE_RESULT_SUCCESS || g == 0) {
        if (v.query_page_size(ctx, dev, 1u, &g) != ZE_RESULT_SUCCESS || g == 0) return 0;
    }
    return (int64_t)g;
}

void* x_vmem_reserve(int64_t bytes, int64_t align) {
    (void)align;
    const ZeVmmFns& v = ze_vmm_fns();
    if (!v.ok || bytes <= 0) return nullptr;
    ze_context_handle_t ctx = nullptr;
    if (!x_l0_handles(cur_dev(), &ctx, nullptr)) return nullptr;
    void* ptr = nullptr;
    const ze_result_t r = v.reserve(ctx, nullptr, (size_t)bytes, &ptr);
    if (r != ZE_RESULT_SUCCESS || !ptr) {
        device_set_error("zeVirtualMemReserve(%lld): 0x%x", (long long)bytes, (unsigned)r);
        return nullptr;
    }
    return ptr;
}

void x_vmem_release(void* base, int64_t bytes) {
    const ZeVmmFns& v = ze_vmm_fns();
    if (!v.ok || !base || bytes <= 0) return;
    ze_context_handle_t ctx = nullptr;
    if (!x_l0_handles(cur_dev(), &ctx, nullptr)) return;
    const ze_result_t r = v.free_va(ctx, base, (size_t)bytes);
    if (r != ZE_RESULT_SUCCESS)
        RAD_WARN("device: zeVirtualMemFree(%p, %lld): 0x%x", base, (long long)bytes, (unsigned)r);
}

static int x_vmem_map_one(void* addr, int64_t bytes, int dev) {
    const ZeVmmFns& v = ze_vmm_fns();
    if (!v.ok || !addr || bytes <= 0) return RAD_E_INVAL;
    ze_context_handle_t ctx = nullptr;
    ze_device_handle_t zdev = nullptr;
    if (!x_l0_handles(dev, &ctx, &zdev)) return RAD_E_UNSUPPORTED;
    ze_physical_mem_desc_t desc{};
    desc.stype = ZE_STRUCTURE_TYPE_PHYSICAL_MEM_DESC;
    desc.pNext = nullptr;
    desc.flags = 0;
    desc.size  = (size_t)bytes;
    ze_physical_mem_handle_t h = nullptr;
    ze_result_t r = v.phys_create(ctx, zdev, &desc, &h);
    if (r != ZE_RESULT_SUCCESS || !h) {
        device_set_error("zePhysicalMemCreate(%lld): 0x%x", (long long)bytes, (unsigned)r);
        return r == ZE_RESULT_ERROR_OUT_OF_DEVICE_MEMORY ? RAD_E_NOMEM : RAD_E_DEVICE;
    }
    r = v.map(ctx, addr, (size_t)bytes, h, 0, ZE_MEMORY_ACCESS_ATTRIBUTE_READWRITE);
    if (r != ZE_RESULT_SUCCESS) {
        v.phys_destroy(ctx, h);
        device_set_error("zeVirtualMemMap(%p, %lld): 0x%x", addr, (long long)bytes, (unsigned)r);
        return r == ZE_RESULT_ERROR_OUT_OF_DEVICE_MEMORY ? RAD_E_NOMEM : RAD_E_DEVICE;
    }
    {
        std::lock_guard<std::mutex> lk(g_xpu_vmm_mu);
        g_xpu_vmm_maps[reinterpret_cast<uintptr_t>(addr)] = XpuVmmMapping{ h, ctx, bytes, dev };
    }
    xpu_state().dev_used[(size_t)dev].fetch_add(bytes, std::memory_order_relaxed);
    return RAD_OK;
}

int x_vmem_protect(void* addr, int64_t bytes) {
    const ZeVmmFns& v = ze_vmm_fns();
    if (!v.ok || !addr || bytes <= 0) return RAD_E_INVAL;
    ze_context_handle_t ctx = nullptr;
    if (!x_l0_handles(cur_dev(), &ctx, nullptr)) return RAD_E_UNSUPPORTED;
    const ze_result_t r = v.set_access(ctx, addr, (size_t)bytes, ZE_MEMORY_ACCESS_ATTRIBUTE_READWRITE);
    if (r != ZE_RESULT_SUCCESS) {
        device_set_error("zeVirtualMemSetAccessAttribute(%p, %lld): 0x%x",
                         addr, (long long)bytes, (unsigned)r);
        return RAD_E_DEVICE;
    }
    return RAD_OK;
}

int x_vmem_decommit(void* addr, int64_t bytes);

int x_vmem_commit(void* addr, int64_t bytes) {
    const int dev = cur_dev();
    const int rc = x_vmem_map_one(addr, bytes, dev);
    if (rc < 0) return rc;
    const int pr = x_vmem_protect(addr, bytes);
    if (pr < 0) {
        (void)x_vmem_decommit(addr, bytes);
        return pr;
    }
    return 1;
}

int x_vmem_decommit(void* addr, int64_t bytes) {
    const ZeVmmFns& v = ze_vmm_fns();
    if (!v.ok || !addr || bytes <= 0) return RAD_E_INVAL;
    const uintptr_t lo = reinterpret_cast<uintptr_t>(addr);
    const uintptr_t hi = lo + (uintptr_t)bytes;
    std::vector<std::pair<uintptr_t, XpuVmmMapping>> drop;
    {
        std::lock_guard<std::mutex> lk(g_xpu_vmm_mu);
        for (auto it = g_xpu_vmm_maps.lower_bound(lo); it != g_xpu_vmm_maps.end() && it->first < hi;) {
            drop.emplace_back(it->first, it->second);
            it = g_xpu_vmm_maps.erase(it);
        }
    }
    int first_err = RAD_OK;
    for (const auto& kv : drop) {
        const ze_result_t ur = v.unmap(kv.second.ctx, reinterpret_cast<const void*>(kv.first),
                                       (size_t)kv.second.bytes);
        const ze_result_t rr = v.phys_destroy(kv.second.ctx, kv.second.handle);
        xpu_state().dev_used[(size_t)kv.second.device].fetch_sub(
            kv.second.bytes, std::memory_order_relaxed);
        if (ur != ZE_RESULT_SUCCESS && first_err == RAD_OK) {
            device_set_error("zeVirtualMemUnmap(%p, %lld): 0x%x",
                             (void*)kv.first, (long long)kv.second.bytes, (unsigned)ur);
            first_err = RAD_E_DEVICE;
        }
        if (rr != ZE_RESULT_SUCCESS && first_err == RAD_OK) {
            device_set_error("zePhysicalMemDestroy: 0x%x", (unsigned)rr);
            first_err = RAD_E_DEVICE;
        }
    }
    return first_err;
}

int x_vmem_swap(void* a, void* b, int64_t bytes) {
    const ZeVmmFns& v = ze_vmm_fns();
    if (!v.ok || !a || !b || bytes <= 0) return RAD_E_INVAL;
    if (a == b) return RAD_OK;
    const uintptr_t ua = reinterpret_cast<uintptr_t>(a);
    const uintptr_t ub = reinterpret_cast<uintptr_t>(b);
    XpuVmmMapping ma{}, mb{};
    {
        std::lock_guard<std::mutex> lk(g_xpu_vmm_mu);
        auto ita = g_xpu_vmm_maps.find(ua);
        auto itb = g_xpu_vmm_maps.find(ub);
        if (ita == g_xpu_vmm_maps.end() || itb == g_xpu_vmm_maps.end() ||
            ita->second.bytes != bytes || itb->second.bytes != bytes)
            return RAD_E_UNSUPPORTED;
        ma = ita->second;
        mb = itb->second;
    }
    if (v.unmap(ma.ctx, a, (size_t)bytes) != ZE_RESULT_SUCCESS ||
        v.unmap(mb.ctx, b, (size_t)bytes) != ZE_RESULT_SUCCESS)
        return RAD_E_DEVICE;
    if (v.map(ma.ctx, a, (size_t)bytes, mb.handle, 0, ZE_MEMORY_ACCESS_ATTRIBUTE_READWRITE) != ZE_RESULT_SUCCESS ||
        v.map(mb.ctx, b, (size_t)bytes, ma.handle, 0, ZE_MEMORY_ACCESS_ATTRIBUTE_READWRITE) != ZE_RESULT_SUCCESS)
        return RAD_E_DEVICE;
    {
        std::lock_guard<std::mutex> lk(g_xpu_vmm_mu);
        g_xpu_vmm_maps[ua] = mb;
        g_xpu_vmm_maps[ub] = ma;
    }
    RAD_TRY(x_vmem_protect(a, bytes));
    RAD_TRY(x_vmem_protect(b, bytes));
    return RAD_OK;
}

int x_vmem_commit_units(void* addr, int64_t bytes, int64_t unit) {
    if (!addr || bytes <= 0 || unit <= 0 || (bytes % unit) != 0) return RAD_E_INVAL;
    const int dev = cur_dev();
    int64_t done = 0;
    for (; done < bytes; done += unit) {
        const int rc = x_vmem_map_one(static_cast<char*>(addr) + done, unit, dev);
        if (rc < 0) {
            if (done > 0) (void)x_vmem_decommit(addr, done);
            return rc;
        }
    }
    const int pr = x_vmem_protect(addr, bytes);
    if (pr < 0) {
        (void)x_vmem_decommit(addr, bytes);
        return pr;
    }
    return 1;
}
#endif

/* ------------------------------------------------------------------ recorded passes (SYCL command_graph) */
#if defined(SYCL_EXT_ONEAPI_GRAPH)
namespace sycl_exp = sycl::ext::oneapi::experimental;

struct XpuTapeSeg {
    std::unique_ptr<sycl_exp::command_graph<sycl_exp::graph_state::executable>> exec;
    sycl::queue* stream  = nullptr;
    int          n_nodes = 0;
};

struct XpuTape {
    std::vector<XpuTapeSeg> segs;
};

struct XpuTapeRec {
    sycl::queue*                                                                stream = nullptr;
    std::unique_ptr<sycl_exp::command_graph<sycl_exp::graph_state::modifiable>> cur;
    bool                                                                        capturing = false;
    bool                                                                        failed = false;
    int                                                                         pause_depth = 0;
    std::vector<XpuTapeSeg>                                                     segs;
};

thread_local XpuTapeRec*  t_xpu_rec = nullptr;
thread_local sycl::queue* t_xpu_tape_stream = nullptr;

bool xpu_graphs_enabled() {
    static const bool on = [] {
        const char* e = std::getenv("RADIANCE_XPU_GRAPH");
        return !(e && e[0] == '0' && e[1] == '\0');
    }();
    return on;
}

void x_tape_set_stream(RadStream s) {
    t_xpu_tape_stream = reinterpret_cast<sycl::queue*>(s);
}

bool xpu_tape_close_seg(XpuTapeRec* rec, bool launch_live) {
    if (!rec || !rec->capturing || !rec->cur) return true;
    rec->capturing = false;
    try {
        rec->cur->end_recording(*rec->stream);
        auto exec = std::make_unique<sycl_exp::command_graph<sycl_exp::graph_state::executable>>(
            rec->cur->finalize());
        rec->cur.reset();
        if (launch_live) {
            rec->stream->ext_oneapi_graph(*exec);
        }
        rec->segs.push_back(XpuTapeSeg{ std::move(exec), rec->stream, 1 });
        return true;
    } catch (const std::exception& e) {
        rec->cur.reset();
        rec->failed = true;
        device_set_error("xpu_tape_close_seg: %s", e.what());
        return false;
    } catch (...) {
        rec->cur.reset();
        rec->failed = true;
        return false;
    }
}

int x_tape_begin(void) {
    if (!xpu_graphs_enabled()) return RAD_E_UNSUPPORTED;
    if (t_xpu_rec) return RAD_E_STATE;
    const int dev = cur_dev();
    sycl::queue* q = t_xpu_tape_stream ? t_xpu_tape_stream : xpu_primary_queue(dev);
    if (!q) return RAD_E_UNSUPPORTED;
    try {
        if (!q->get_device().has(sycl::aspect::ext_oneapi_graph)) return RAD_E_UNSUPPORTED;
        auto* rec = new (std::nothrow) XpuTapeRec{};
        if (!rec) return RAD_E_NOMEM;
        rec->stream = q;
        rec->cur = std::make_unique<sycl_exp::command_graph<sycl_exp::graph_state::modifiable>>(
            q->get_context(), q->get_device());
        rec->cur->begin_recording(*q);
        rec->capturing = true;
        t_xpu_rec = rec;
        return RAD_OK;
    } catch (const std::exception& e) {
        device_set_error("xpu_tape_begin: %s", e.what());
        return RAD_E_UNSUPPORTED;
    } catch (...) {
        return RAD_E_UNSUPPORTED;
    }
}

int x_tape_mark(void) {
    if (!t_xpu_rec) return 0;
    return (int)t_xpu_rec->segs.size() + (t_xpu_rec->capturing ? 1 : 0);
}

void x_tape_pause(int on) {
    XpuTapeRec* rec = t_xpu_rec;
    if (!rec) return;
    if (on) {
        if (++rec->pause_depth == 1 && rec->capturing) {
            (void)xpu_tape_close_seg(rec, /*launch_live=*/true);
        }
    } else if (rec->pause_depth > 0) {
        if (--rec->pause_depth == 0 && !rec->failed && !rec->capturing) {
            try {
                rec->cur = std::make_unique<sycl_exp::command_graph<sycl_exp::graph_state::modifiable>>(
                    rec->stream->get_context(), rec->stream->get_device());
                rec->cur->begin_recording(*rec->stream);
                rec->capturing = true;
            } catch (...) {
                rec->cur.reset();
                rec->failed = true;
            }
        }
    }
}

RadTape x_tape_end(int keep) {
    XpuTapeRec* rec = t_xpu_rec;
    t_xpu_rec = nullptr;
    if (!rec) return nullptr;
    if (rec->capturing) {
        (void)xpu_tape_close_seg(rec, /*launch_live=*/keep != 0 && !rec->failed);
    }
    bool has_real = false;
    for (const auto& s : rec->segs) {
        if (s.exec) { has_real = true; break; }
    }
    if (!keep || rec->failed || !has_real) {
        delete rec;
        return nullptr;
    }
    auto* tape = new (std::nothrow) XpuTape{};
    if (!tape) {
        delete rec;
        return nullptr;
    }
    tape->segs = std::move(rec->segs);
    delete rec;
    return reinterpret_cast<RadTape>(tape);
}

int x_tape_len(RadTape t) {
    return t ? (int)reinterpret_cast<XpuTape*>(t)->segs.size() : 0;
}

int x_tape_play(RadTape t, int from, int to) {
    if (!t) return RAD_E_INVAL;
    auto* tape = reinterpret_cast<XpuTape*>(t);
    if (from < 0 || to < from || to > (int)tape->segs.size()) return RAD_E_INVAL;
    try {
        for (int i = from; i < to; ++i) {
            const XpuTapeSeg& seg = tape->segs[(size_t)i];
            if (!seg.exec) continue;
            seg.stream->ext_oneapi_graph(*seg.exec);
        }
        return RAD_OK;
    } catch (const std::exception& e) {
        device_set_error("xpu_tape_play: %s", e.what());
        return RAD_E_DEVICE;
    } catch (...) {
        return RAD_E_DEVICE;
    }
}

int x_tape_diff(RadTape a, RadTape b, char* why, int cap) {
    auto* ta = reinterpret_cast<XpuTape*>(a);
    auto* tb = reinterpret_cast<XpuTape*>(b);
    if (!ta || !tb) {
        if (why && cap > 0) std::snprintf(why, (size_t)cap, "null tape");
        return 0;
    }
    if (ta->segs.size() != tb->segs.size()) {
        if (why && cap > 0)
            std::snprintf(why, (size_t)cap, "%zu SYCL graph segment(s) vs %zu",
                          ta->segs.size(), tb->segs.size());
        return (int)std::min(ta->segs.size(), tb->segs.size());
    }
    for (size_t i = 0; i < ta->segs.size(); ++i) {
        if (ta->segs[i].stream != tb->segs[i].stream ||
            ta->segs[i].n_nodes != tb->segs[i].n_nodes) {
            if (why && cap > 0)
                std::snprintf(why, (size_t)cap, "segment %zu: %d nodes vs %d",
                              i, ta->segs[i].n_nodes, tb->segs[i].n_nodes);
            return (int)i;
        }
    }
    return -1;
}

void x_tape_destroy(RadTape t) {
    delete reinterpret_cast<XpuTape*>(t);
}

int x_tape_record(RadTape t, int i, int* kind, uint32_t* queue) {
    if (!t || !kind || !queue) return RAD_E_INVAL;
    auto* tape = reinterpret_cast<XpuTape*>(t);
    if (i < 0 || i >= (int)tape->segs.size()) return RAD_E_INVAL;
    *kind = 0;
    *queue = (uint32_t)(uintptr_t)tape->segs[(size_t)i].stream;
    return RAD_OK;
}
#endif /* SYCL_EXT_ONEAPI_GRAPH */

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
#if defined(SYCL_EXT_ONEAPI_GRAPH)
    /* Recorded passes (tapes) via sycl_ext_oneapi_graph. */
    x_tape_begin, x_tape_mark, x_tape_pause, x_tape_end, x_tape_len,
    x_tape_play, x_tape_diff, x_tape_destroy, x_tape_record, nullptr,
#else
    nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
#endif
#if RAD_XPU_HAVE_L0_HEADERS
    /* Elastic VMem (Level Zero VMM, adapted from vllm-xpu-kernels). */
    x_vmem_granularity, x_vmem_reserve, x_vmem_release, x_vmem_commit, x_vmem_decommit,
    x_vmem_protect,
#else
    nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
#endif
    x_vram_used,
    nullptr, nullptr,   /* code_mark, code_runs: plugins validate arch via target_covers */
    x_integrated,
    x_peer_access,
    x_pci_address,
    x_runtime_version,
    x_dma_lane,
    /* Expert prefetch (xp_*): null. */
    nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
    /* Stream gates (for rad-kbench timing & device_test). */
    x_stream_gate, x_gate_open, x_gate_room,
    nullptr,                     /* event_dma */
    x_map_file,                  /* map_file (mmap + prepare_for_device_copy) */
    nullptr,                     /* stuck_ms */
#if RAD_XPU_HAVE_L0_HEADERS
    nullptr, x_vmem_swap,        /* vmem_commit_host, vmem_swap */
    x_vmem_commit_units,
#else
    nullptr, nullptr,
    nullptr,
#endif
    nullptr,                     /* vmem_trim */
    nullptr, nullptr,            /* peer_launch, cards_claim */
    nullptr, nullptr,            /* stream_counts, stream_trim */
    x_memcpy_2d_cvt_async,
    x_memcpy_list_event,
    nullptr,
    nullptr,
#if defined(SYCL_EXT_ONEAPI_GRAPH)
    x_tape_set_stream,
#else
    nullptr,
#endif
};

}  // namespace

const DeviceBackend* xpu_backend_if_present(void) {
    if (!xpu_discover()) return nullptr;
    return &g_xpu;
}

}  // namespace rad

#endif /* RAD_HAVE_XPU */
