// SPDX-License-Identifier: Apache-2.0
/* cuda.cpp -- native NVIDIA CUDA device backend for smooth-radiance.
 *
 * Implements the vendor-neutral DeviceBackend vtable (core/device/device.h) over the CUDA Runtime
 * API, with elastic virtual memory (VMem) resolved through the CUDA Driver API entry points
 * (cudaGetDriverEntryPointByVersion / cudaGetDriverEntryPoint) so there is zero link dependency on
 * libcuda.so. Adapted from Basalt's VMM and device probing layer (MIT, Copyright (c) 2026 Jesus
 * Gulfo).
 *
 * Compiles to nothing without RAD_HAVE_CUDA, keeping core/CMakeLists.txt free of backend splits.
 */
#include "device.h"

#if defined(RAD_HAVE_CUDA) && RAD_HAVE_CUDA

#include "cvt.h"
#include "../rad_internal.h"

#include <cuda.h>
#include <cuda_runtime.h>
#include <dlfcn.h>
#include <sys/mman.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <mutex>
#include <unordered_map>
#include <vector>

extern "C" {
int rad_cuda_blit_cvt2d(void* dst, uint64_t dpitch, int dst_dtype, const void* src,
                        uint64_t spitch, int src_dtype, uint64_t n, uint64_t height, void* stream);
int rad_cuda_blit_ranges(void* dst, const void* src, uint64_t prefix, const RadCopyRange* ranges,
                         int n, void* stream);
int rad_cuda_blit_copy(void* dst, const void* src, uint64_t bytes, void* stream);
int rad_cuda_gate_wait(volatile uint32_t* flag, void* stream);
int rad_cuda_link_gate_add(uint64_t* gate, int64_t delta, void* stream);
int rad_cuda_link_yield_wait(const volatile uint64_t* gate, void* stream);
}

namespace rad {
namespace {

int cuda_fail(cudaError_t e, const char* who) {
    /* Clear the thread-local sticky error so a recovered failure (such as an expected OOM) cannot
     * poison a subsequent kernel launch's cudaPeekAtLastError(). */
    (void)cudaGetLastError();
    device_set_error("%s: %s (%s)", who, cudaGetErrorString(e), cudaGetErrorName(e));
    switch (e) {
        case cudaErrorMemoryAllocation:     return RAD_E_NOMEM;
        case cudaErrorInvalidValue:
        case cudaErrorInvalidDevice:
        case cudaErrorInvalidResourceHandle:
        case cudaErrorInvalidDevicePointer: return RAD_E_INVAL;
        case cudaErrorNotSupported:         return RAD_E_UNSUPPORTED;
        default:                            return RAD_E_DEVICE;
    }
}

#define CUDA_TRY(call)                                                               \
    do {                                                                             \
        cudaError_t _e = (call);                                                     \
        if (_e != cudaSuccess) return cuda_fail(_e, #call);                          \
    } while (0)

void cuda_note(cudaError_t e, const char* who) {
    if (e != cudaSuccess) RAD_WARN("device: %s: %s", who, cudaGetErrorString(e));
}
#define CUDA_NOTE(call) cuda_note((call), #call)

int check_stream(RadStream s, const char* who) {
    if (!s) {
        device_set_error("%s: null RadStream is refused (engine never uses the default stream)",
                         who);
        return RAD_E_INVAL;
    }
    return RAD_OK;
}

/* ------------------------------------------------------------------ dynamic driver VMM
 * Adapted from Basalt (src/core/vmm.cpp, MIT): resolve cuMem* through the CUDA runtime so the
 * binary does not link libcuda.so directly. */
template <class Fn>
bool cuda_driver_entry(const char* name, Fn& out) {
    void* p = nullptr;
#if CUDART_VERSION >= 12050
    cudaDriverEntryPointQueryResult res = cudaDriverEntryPointSymbolNotFound;
    if (cudaGetDriverEntryPointByVersion(name, &p, 12000, cudaEnableDefault, &res) == cudaSuccess &&
        res == cudaDriverEntryPointSuccess && p) {
        out = reinterpret_cast<Fn>(p);
        return true;
    }
#else
    if (cudaGetDriverEntryPoint(name, &p, cudaEnableDefault) == cudaSuccess && p) {
        out = reinterpret_cast<Fn>(p);
        return true;
    }
#endif
    (void)cudaGetLastError();
    return false;
}

struct VmmFns {
    CUresult(CUDAAPI* device_get)(CUdevice*, int) = nullptr;
    CUresult(CUDAAPI* attribute)(int*, CUdevice_attribute, CUdevice) = nullptr;
    CUresult(CUDAAPI* granularity)(size_t*, const CUmemAllocationProp*,
                                   CUmemAllocationGranularity_flags) = nullptr;
    CUresult(CUDAAPI* reserve)(CUdeviceptr*, size_t, size_t, CUdeviceptr,
                               unsigned long long) = nullptr;
    CUresult(CUDAAPI* address_free)(CUdeviceptr, size_t) = nullptr;
    CUresult(CUDAAPI* create)(CUmemGenericAllocationHandle*, size_t, const CUmemAllocationProp*,
                              unsigned long long) = nullptr;
    CUresult(CUDAAPI* release)(CUmemGenericAllocationHandle) = nullptr;
    CUresult(CUDAAPI* map)(CUdeviceptr, size_t, size_t, CUmemGenericAllocationHandle,
                           unsigned long long) = nullptr;
    CUresult(CUDAAPI* unmap)(CUdeviceptr, size_t) = nullptr;
    CUresult(CUDAAPI* set_access)(CUdeviceptr, size_t, const CUmemAccessDesc*, size_t) = nullptr;
    CUresult(CUDAAPI* error_name)(CUresult, const char**) = nullptr;
    bool ok = false;
};

const VmmFns& vmm_fns() {
    static const VmmFns f = [] {
        VmmFns x;
        x.ok = cuda_driver_entry("cuDeviceGet", x.device_get) &&
               cuda_driver_entry("cuDeviceGetAttribute", x.attribute) &&
               cuda_driver_entry("cuMemGetAllocationGranularity", x.granularity) &&
               cuda_driver_entry("cuMemAddressReserve", x.reserve) &&
               cuda_driver_entry("cuMemAddressFree", x.address_free) &&
               cuda_driver_entry("cuMemCreate", x.create) &&
               cuda_driver_entry("cuMemRelease", x.release) &&
               cuda_driver_entry("cuMemMap", x.map) &&
               cuda_driver_entry("cuMemUnmap", x.unmap) &&
               cuda_driver_entry("cuMemSetAccess", x.set_access);
        (void)cuda_driver_entry("cuGetErrorName", x.error_name);
        return x;
    }();
    return f;
}

const char* cu_err_name(CUresult r) {
    const char* s = nullptr;
    const VmmFns& v = vmm_fns();
    return (v.error_name && v.error_name(r, &s) == CUDA_SUCCESS && s) ? s : "unknown";
}

int current_cuda_device() {
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) {
        (void)cudaGetLastError();
        return 0;
    }
    return dev;
}

CUmemAllocationProp vmm_dev_prop(int dev) {
    CUmemAllocationProp prop{};
    prop.type          = CU_MEM_ALLOCATION_TYPE_PINNED;
    prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    prop.location.id   = dev;
    return prop;
}

struct VmmMapping {
    CUmemGenericAllocationHandle handle = 0;
    int64_t                      bytes  = 0;
    int                          device = 0;
};

std::mutex                       g_vmm_mu;
std::map<uintptr_t, VmmMapping>  g_vmm_maps;

/* ------------------------------------------------------------------ mapped-file tracking
 * rad_dev_map_file maps a shared file and registers it with CUDA; rad_dev_free(...,
 * RAD_MEM_HOST_MAPPED) checks this table first so it unregisters and unmaps instead of calling
 * cudaFreeHost. */
struct MappedFile {
    int64_t bytes = 0;
};
std::mutex                            g_mapfile_mu;
std::unordered_map<void*, MappedFile> g_mapfiles;

/* ------------------------------------------------------------------ optional NVML vram_used
 * Loaded once via dlopen("libnvidia-ml.so.1") so there is no link dependency. */
struct NvmlState {
    void* lib = nullptr;
    int (*init)(void) = nullptr;
    int (*by_bus)(const char*, void**) = nullptr;
    int (*mem_info)(void*, void*) = nullptr;
    bool ok = false;
};

struct NvmlMemory {
    unsigned long long total;
    unsigned long long free;
    unsigned long long used;
};

const NvmlState& nvml() {
    static const NvmlState s = [] {
        NvmlState x;
        x.lib = dlopen("libnvidia-ml.so.1", RTLD_LAZY | RTLD_LOCAL);
        if (!x.lib) return x;
        x.init     = reinterpret_cast<int (*)(void)>(dlsym(x.lib, "nvmlInit_v2"));
        x.by_bus   = reinterpret_cast<int (*)(const char*, void**)>(
                         dlsym(x.lib, "nvmlDeviceGetHandleByPciBusId_v2"));
        x.mem_info = reinterpret_cast<int (*)(void*, void*)>(
                         dlsym(x.lib, "nvmlDeviceGetMemoryInfo"));
        if (x.init && x.by_bus && x.mem_info && x.init() == 0) x.ok = true;
        return x;
    }();
    return s;
}

constexpr int kMaxCudaDevices = 64;
std::atomic<void*> g_nvml_handle[kMaxCudaDevices] = {};
std::mutex         g_peer_mu;
bool               g_peer_enabled[kMaxCudaDevices][kMaxCudaDevices] = {};
uint64_t           g_claimed_cards_mask = 0;

/* ------------------------------------------------------------------ devices */

int c_count(void) {
    int n = 0;
    if (cudaGetDeviceCount(&n) != cudaSuccess) {
        (void)cudaGetLastError();
        return 0;
    }
    return n < 0 ? 0 : n;
}

int c_set(int device) {
    CUDA_TRY(cudaSetDevice(device));
    return RAD_OK;
}

int c_integrated(int device) {
    int v = 0;
    if (cudaDeviceGetAttribute(&v, cudaDevAttrIntegrated, device) != cudaSuccess) {
        (void)cudaGetLastError();
        return 0;
    }
    return v ? 1 : 0;
}

static int64_t host_mem_available() {
    FILE* f = std::fopen("/proc/meminfo", "r");
    if (!f) return -1;
    char line[256];
    long long kb = -1;
    while (std::fgets(line, (int)sizeof line, f))
        if (std::sscanf(line, "MemAvailable: %lld kB", &kb) == 1) break;
    std::fclose(f);
    return kb >= 0 ? (int64_t)kb * 1024 : -1;
}

int c_props(int device, RadDeviceProps* out) {
    if (!out) return RAD_E_INVAL;
    cudaDeviceProp p{};
    CUDA_TRY(cudaGetDeviceProperties(&p, device));
    std::memset(out, 0, sizeof *out);

    std::snprintf(out->name, sizeof out->name, "%.*s", (int)(sizeof out->name) - 1, p.name);
    std::snprintf(out->arch, sizeof out->arch, "sm_%d%d", p.major, p.minor);

    out->device_id       = device;
    out->n_cu            = p.multiProcessorCount;
    out->warp_size       = p.warpSize > 0 ? p.warpSize : 32;
    out->vram_bytes      = (int64_t)p.totalGlobalMem;
    out->lds_bytes       = (int64_t)(p.sharedMemPerBlockOptin > p.sharedMemPerBlock
                                         ? p.sharedMemPerBlockOptin
                                         : p.sharedMemPerBlock);
    out->is_host_backend = 0;
    out->unified         = c_integrated(device);

    int mem_clk_khz = 0;
    if (cudaDeviceGetAttribute(&mem_clk_khz, cudaDevAttrMemoryClockRate, device) != cudaSuccess) {
        (void)cudaGetLastError();
        mem_clk_khz = 0;
    }
    int bus_bits = 0;
    if (cudaDeviceGetAttribute(&bus_bits, cudaDevAttrGlobalMemoryBusWidth, device) != cudaSuccess) {
        (void)cudaGetLastError();
        bus_bits = p.memoryBusWidth;
    }
    if (mem_clk_khz > 0 && bus_bits > 0)
        out->mem_bw_bytes_per_s = (int64_t)mem_clk_khz * 1000LL * ((int64_t)bus_bits / 8) * 2;

    int prev = -1;
    const bool got_prev = cudaGetDevice(&prev) == cudaSuccess;
    bool moved = false;
    bool on_dev = got_prev && prev == device;
    if (!on_dev && cudaSetDevice(device) == cudaSuccess) {
        moved = got_prev;
        on_dev = true;
    }
    size_t freeb = 0, totalb = 0;
    if (on_dev && cudaMemGetInfo(&freeb, &totalb) == cudaSuccess) {
        out->vram_free = (int64_t)freeb;
        if (totalb) out->vram_bytes = (int64_t)totalb;
    } else {
        (void)cudaGetLastError();
    }
    if (out->unified) {
        const int64_t avail = host_mem_available();
        if (avail >= 0 && avail < out->vram_free) out->vram_free = avail;
    }
    if (moved) CUDA_NOTE(cudaSetDevice(prev));

    /* Cache NVML handle once for lock-free c_vram_used queries. */
    if (device >= 0 && device < kMaxCudaDevices &&
        g_nvml_handle[device].load(std::memory_order_acquire) == nullptr && nvml().ok) {
        char bus[64] = {};
        if (cudaDeviceGetPCIBusId(bus, (int)sizeof bus, device) == cudaSuccess && bus[0]) {
            void* h = nullptr;
            if (nvml().by_bus(bus, &h) == 0 && h) {
                void* expected = nullptr;
                g_nvml_handle[device].compare_exchange_strong(expected, h);
            }
        } else {
            (void)cudaGetLastError();
        }
    }

    const int n = c_count();
    for (int i = 0; i < n && !out->supports_p2p; ++i) {
        if (i == device) continue;
        int can = 0;
        if (cudaDeviceCanAccessPeer(&can, device, i) == cudaSuccess && can) out->supports_p2p = 1;
        else (void)cudaGetLastError();
    }
    return RAD_OK;
}

int c_vram_used(int device, int64_t* out) {
    if (!out || device < 0 || device >= kMaxCudaDevices) return RAD_E_INVAL;
    void* h = g_nvml_handle[device].load(std::memory_order_acquire);
    if (!h || !nvml().ok) return RAD_E_UNSUPPORTED;
    NvmlMemory m{};
    if (nvml().mem_info(h, &m) != 0) return RAD_E_IO;
    *out = (int64_t)m.used;
    return RAD_OK;
}

int c_peer_access(int self, int peer) {
    int can = 0;
    CUDA_TRY(cudaDeviceCanAccessPeer(&can, self, peer));
    return can ? 1 : 0;
}

int c_enable_peer(int self, int peer) {
    if (self == peer) return RAD_OK;
    int can = 0;
    CUDA_TRY(cudaDeviceCanAccessPeer(&can, self, peer));
    if (!can) {
        device_set_error("rad_dev_enable_peer(%d, %d): driver reports no peer access", self, peer);
        return RAD_E_UNSUPPORTED;
    }
    int prev = 0;
    CUDA_TRY(cudaGetDevice(&prev));
    CUDA_TRY(cudaSetDevice(self));
    cudaError_t e = cudaDeviceEnablePeerAccess(peer, 0);
    CUDA_NOTE(cudaSetDevice(prev));
    if (e != cudaSuccess && e != cudaErrorPeerAccessAlreadyEnabled)
        return cuda_fail(e, "cudaDeviceEnablePeerAccess");
    if (e == cudaErrorPeerAccessAlreadyEnabled) (void)cudaGetLastError();
    if (self >= 0 && self < kMaxCudaDevices && peer >= 0 && peer < kMaxCudaDevices) {
        std::lock_guard<std::mutex> lk(g_peer_mu);
        g_peer_enabled[self][peer] = true;
    }
    return RAD_OK;
}

int c_pci_address(int device, char* out, int cap) {
    if (!out || cap <= 0) return RAD_E_INVAL;
    char bus[64] = {};
    CUDA_TRY(cudaDeviceGetPCIBusId(bus, (int)sizeof bus, device));
    unsigned dom = 0, b = 0, d = 0, f = 0;
    if (std::sscanf(bus, "%x:%x:%x.%x", &dom, &b, &d, &f) != 4) {
        device_set_error("cudaDeviceGetPCIBusId(%d): '%s' is not a PCI address", device, bus);
        return RAD_E_IO;
    }
    std::snprintf(out, (size_t)cap, "%04x:%02x:%02x.%x", dom, b, d, f);
    return RAD_OK;
}

int c_runtime_version(char* out, int cap) {
    if (!out || cap <= 0) return RAD_E_INVAL;
    int v = 0;
    CUDA_TRY(cudaRuntimeGetVersion(&v));
    std::snprintf(out, (size_t)cap, "CUDA %d.%d", v / 1000, (v % 1000) / 10);
    return RAD_OK;
}

/* ------------------------------------------------------------------ memory */

void* c_alloc(int64_t bytes, int kind) {
    if (bytes <= 0) {
        device_set_error("rad_dev_alloc(%lld): size must be positive", (long long)bytes);
        return nullptr;
    }
    void* p = nullptr;
    cudaError_t e = cudaSuccess;
    switch (kind) {
        case RAD_MEM_DEVICE: {
            e = cudaMalloc(&p, (size_t)bytes);
            if (e != cudaSuccess || !p) {
                (void)cudaGetLastError();
                const int dev = current_cuda_device();
                size_t freeb = 0, totalb = 0;
                if (cudaMemGetInfo(&freeb, &totalb) != cudaSuccess) (void)cudaGetLastError();
                int64_t proc_b = 0;
                rad_dev_alloc_totals(RAD_MEM_DEVICE, &proc_b, nullptr);
                device_set_error(
                    "rad_dev_alloc(%lld B) failed on card %d: the driver has %.1f MiB free of "
                    "%.1f MiB (this process holds %.1f MiB): %s",
                    (long long)bytes, dev, (double)freeb / (1024.0 * 1024.0),
                    (double)totalb / (1024.0 * 1024.0), (double)proc_b / (1024.0 * 1024.0),
                    cudaGetErrorString(e == cudaSuccess ? cudaErrorMemoryAllocation : e));
                return nullptr;
            }
            return p;
        }
        case RAD_MEM_HOST_PINNED:
        case RAD_MEM_HOST_MAPPED:
            e = cudaHostAlloc(&p, (size_t)bytes, cudaHostAllocPortable | cudaHostAllocMapped);
            break;
        case RAD_MEM_HOST: {
            const size_t aligned = (size_t)((bytes + 4095) / 4096 * 4096);
            if (posix_memalign(&p, 4096, aligned) != 0) p = nullptr;
            if (!p) e = cudaErrorMemoryAllocation;
            break;
        }
        default:
            device_set_error("rad_dev_alloc: unknown memory kind %d", kind);
            return nullptr;
    }
    if (e != cudaSuccess || !p) {
        cuda_fail(e == cudaSuccess ? cudaErrorMemoryAllocation : e, "rad_dev_alloc");
        return nullptr;
    }
    return p;
}

void c_free(void* p, int kind) {
    if (!p) return;
    switch (kind) {
        case RAD_MEM_DEVICE:
            CUDA_NOTE(cudaFree(p));
            break;
        case RAD_MEM_HOST:
            std::free(p);
            break;
        case RAD_MEM_HOST_PINNED:
            CUDA_NOTE(cudaFreeHost(p));
            break;
        case RAD_MEM_HOST_MAPPED: {
            int64_t mf_bytes = 0;
            {
                std::lock_guard<std::mutex> lk(g_mapfile_mu);
                auto it = g_mapfiles.find(p);
                if (it != g_mapfiles.end()) {
                    mf_bytes = it->second.bytes;
                    g_mapfiles.erase(it);
                }
            }
            if (mf_bytes > 0) {
                CUDA_NOTE(cudaHostUnregister(p));
                ::munmap(p, (size_t)mf_bytes);
            } else {
                CUDA_NOTE(cudaFreeHost(p));
            }
            break;
        }
        default:
            RAD_WARN("rad_dev_free(%p): unknown memory kind %d; leaked", p, kind);
            break;
    }
}

void* c_map_file(int fd, int64_t foff, int64_t bytes) {
    if (fd < 0 || foff < 0 || bytes <= 0) {
        device_set_error("rad_dev_map_file: invalid arguments (fd=%d foff=%lld bytes=%lld)", fd,
                         (long long)foff, (long long)bytes);
        return nullptr;
    }
    void* p = ::mmap(nullptr, (size_t)bytes, PROT_READ | PROT_WRITE, MAP_SHARED, fd, (off_t)foff);
    if (p == MAP_FAILED) {
        device_set_error("rad_dev_map_file: mmap(%lld bytes) failed", (long long)bytes);
        return nullptr;
    }
    cudaError_t e = cudaHostRegister(p, (size_t)bytes, cudaHostRegisterPortable | cudaHostRegisterMapped);
    if (e != cudaSuccess) {
        ::munmap(p, (size_t)bytes);
        cuda_fail(e, "cudaHostRegister(map_file)");
        return nullptr;
    }
    {
        std::lock_guard<std::mutex> lk(g_mapfile_mu);
        g_mapfiles[p] = MappedFile{ bytes };
    }
    return p;
}

void* c_host_ptr(void* p) {
    if (!p) return nullptr;
    cudaPointerAttributes a{};
    if (cudaPointerGetAttributes(&a, p) != cudaSuccess) {
        (void)cudaGetLastError();
        return nullptr;
    }
    if (a.type == cudaMemoryTypeHost) return a.hostPointer ? a.hostPointer : p;
    return a.hostPointer;
}

void* c_device_ptr(void* p) {
    if (!p) return nullptr;
    cudaPointerAttributes a{};
    if (cudaPointerGetAttributes(&a, p) != cudaSuccess) {
        (void)cudaGetLastError();
        return nullptr;
    }
    if (a.devicePointer) return a.devicePointer;
    void* d = nullptr;
    if (cudaHostGetDevicePointer(&d, p, 0) == cudaSuccess) return d;
    (void)cudaGetLastError();
    return nullptr;
}

/* ------------------------------------------------------------------ streams & gates */

struct CudaGate {
    volatile uint32_t* flag = nullptr;
    RadStream          stream = nullptr;
};
std::mutex                         g_gate_mu;
std::unordered_map<RadStream, int> g_stream_gates;

std::mutex                         g_stream_meta_mu;
cudaStream_t                       g_primary_stream[kMaxCudaDevices] = {};
cudaStream_t                       g_dma_stream[kMaxCudaDevices]     = {};
uint64_t*                          g_link_gate[kMaxCudaDevices]      = {};
uint64_t*                          g_link_gate_host[kMaxCudaDevices] = {};
bool                               g_link_held[kMaxCudaDevices]      = {};
std::unordered_map<RadStream, int> g_stream_dev;
std::unordered_map<RadStream, int> g_stream_link_hold;

int stream_device(RadStream s) {
    std::lock_guard<std::mutex> lk(g_stream_meta_mu);
    auto it = g_stream_dev.find(s);
    return it != g_stream_dev.end() ? it->second : current_cuda_device();
}

cudaStream_t primary_stream_for(int dev) {
    if (dev < 0 || dev >= kMaxCudaDevices) return nullptr;
    std::lock_guard<std::mutex> lk(g_stream_meta_mu);
    return g_primary_stream[dev];
}

cudaStream_t dma_stream_for(int dev) {
    if (dev < 0 || dev >= kMaxCudaDevices) return nullptr;
    std::lock_guard<std::mutex> lk(g_stream_meta_mu);
    if (g_dma_stream[dev]) return g_dma_stream[dev];
    int prev = -1;
    (void)cudaGetDevice(&prev);
    (void)cudaSetDevice(dev);
    cudaStream_t st = nullptr;
    int lo = 0, hi = 0;
    if (cudaDeviceGetStreamPriorityRange(&lo, &hi) == cudaSuccess && hi < lo) {
        (void)cudaStreamCreateWithPriority(&st, cudaStreamNonBlocking, lo);
    } else {
        (void)cudaGetLastError();
        (void)cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking);
    }
    if (prev >= 0 && prev != dev) (void)cudaSetDevice(prev);
    g_dma_stream[dev] = st;
    return st;
}

uint64_t* link_gate_for(int dev, bool host_ptr = false) {
    if (dev < 0 || dev >= kMaxCudaDevices) return nullptr;
    std::lock_guard<std::mutex> lk(g_stream_meta_mu);
    if (g_link_gate[dev]) return host_ptr ? g_link_gate_host[dev] : g_link_gate[dev];
    void* mem = nullptr;
    if (cudaHostAlloc(&mem, 64, cudaHostAllocPortable | cudaHostAllocMapped) != cudaSuccess || !mem) {
        (void)cudaGetLastError();
        return nullptr;
    }
    *reinterpret_cast<uint64_t*>(mem) = 0ull;
    g_link_gate_host[dev] = reinterpret_cast<uint64_t*>(mem);
    void* dptr = nullptr;
    if (cudaHostGetDevicePointer(&dptr, mem, 0) == cudaSuccess && dptr) {
        g_link_gate[dev] = reinterpret_cast<uint64_t*>(dptr);
    } else {
        (void)cudaGetLastError();
        g_link_gate[dev] = reinterpret_cast<uint64_t*>(mem);
    }
    return host_ptr ? g_link_gate_host[dev] : g_link_gate[dev];
}

int c_stream_create(RadStream* out, int high_priority) {
    if (!out) return RAD_E_INVAL;
    *out = nullptr;
    cudaStream_t st = nullptr;
    if (high_priority) {
        int lo = 0, hi = 0;
        if (cudaDeviceGetStreamPriorityRange(&lo, &hi) == cudaSuccess && hi < lo) {
            CUDA_TRY(cudaStreamCreateWithPriority(&st, cudaStreamNonBlocking, hi));
        } else {
            (void)cudaGetLastError();
            CUDA_TRY(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));
        }
    } else {
        CUDA_TRY(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));
    }
    const int dev = current_cuda_device();
    *out = reinterpret_cast<RadStream>(st);
    {
        std::lock_guard<std::mutex> lk(g_stream_meta_mu);
        g_stream_dev[*out] = dev;
        if (!high_priority && dev >= 0 && dev < kMaxCudaDevices && !g_primary_stream[dev])
            g_primary_stream[dev] = st;
    }
    return RAD_OK;
}

void c_stream_destroy(RadStream s) {
    if (!s) return;
    {
        std::lock_guard<std::mutex> lk(g_gate_mu);
        g_stream_gates.erase(s);
    }
    {
        std::lock_guard<std::mutex> lk(g_stream_meta_mu);
        int dev = -1;
        auto it = g_stream_dev.find(s);
        if (it != g_stream_dev.end()) {
            dev = it->second;
            if (dev >= 0 && dev < kMaxCudaDevices &&
                g_primary_stream[dev] == reinterpret_cast<cudaStream_t>(s))
                g_primary_stream[dev] = nullptr;
            g_stream_dev.erase(it);
        }
        auto hit = g_stream_link_hold.find(s);
        if (hit != g_stream_link_hold.end()) {
            if (hit->second == 1 && dev >= 0 && dev < kMaxCudaDevices)
                g_link_held[dev] = false;
            g_stream_link_hold.erase(hit);
        }
    }
    CUDA_NOTE(cudaStreamDestroy(reinterpret_cast<cudaStream_t>(s)));
}

int c_stream_sync(RadStream s) {
    RAD_TRY(check_stream(s, "rad_stream_sync"));
    {
        std::lock_guard<std::mutex> lk(g_gate_mu);
        auto it = g_stream_gates.find(s);
        if (it != g_stream_gates.end() && it->second > 0) {
            device_set_error("rad_stream_sync: stream has a closed gate; open it with "
                             "rad_gate_open first");
            return RAD_E_STATE;
        }
    }
    CUDA_TRY(cudaStreamSynchronize(reinterpret_cast<cudaStream_t>(s)));
    return RAD_OK;
}

/* Event-guarded pinned gate-word pool: avoids leaking an OS pinned page per c_stream_gate() call
 * while guaranteeing the prior rad_cuda_gate_wait spin kernel has exited before reusing a word. */
struct RetiredGateWord {
    void*       mem = nullptr;
    cudaEvent_t ev  = nullptr;
};
static std::mutex                   g_gate_pool_mu;
static std::vector<RetiredGateWord> g_gate_pool;

int c_stream_gate(RadStream s, void** gate) {
    RAD_TRY(check_stream(s, "rad_stream_gate"));
    if (!gate) return RAD_E_INVAL;
    *gate = nullptr;
    void* mem = nullptr;
    {
        std::lock_guard<std::mutex> lk(g_gate_pool_mu);
        for (size_t i = 0; i < g_gate_pool.size(); ++i) {
            cudaEvent_t ev = g_gate_pool[i].ev;
            if (!ev) continue;
            cudaError_t q = cudaEventQuery(ev);
            if (q == cudaSuccess) {
                mem = g_gate_pool[i].mem;
                (void)cudaEventDestroy(ev);
                g_gate_pool.erase(g_gate_pool.begin() + (ptrdiff_t)i);
                break;
            }
            if (q != cudaErrorNotReady) (void)cudaGetLastError();
        }
    }
    if (!mem) {
        CUDA_TRY(cudaHostAlloc(&mem, 64, cudaHostAllocPortable | cudaHostAllocMapped));
    }
    auto* flag = reinterpret_cast<volatile uint32_t*>(mem);
    __atomic_store_n(const_cast<uint32_t*>(flag), 0u, __ATOMIC_RELEASE);
    void* dptr = nullptr;
    volatile uint32_t* dflag = flag;
    if (cudaHostGetDevicePointer(&dptr, mem, 0) == cudaSuccess && dptr) {
        dflag = reinterpret_cast<volatile uint32_t*>(dptr);
    } else {
        (void)cudaGetLastError();
    }
    if (rad_cuda_gate_wait(dflag, (void*)s) != 0) {
        cudaError_t e = cudaGetLastError();
        (void)cudaFreeHost(mem);
        return cuda_fail(e, "rad_cuda_gate_wait");
    }
    auto* g = new (std::nothrow) CudaGate{ flag, s };
    if (!g) {
        __atomic_store_n(const_cast<uint32_t*>(flag), 1u, __ATOMIC_RELEASE);
        (void)cudaStreamSynchronize(reinterpret_cast<cudaStream_t>(s));
        (void)cudaFreeHost(mem);
        return RAD_E_NOMEM;
    }
    {
        std::lock_guard<std::mutex> lk(g_gate_mu);
        g_stream_gates[s] += 1;
    }
    *gate = g;
    return RAD_OK;
}

int c_gate_open(void* gate) {
    if (!gate) return RAD_E_INVAL;
    auto* g = reinterpret_cast<CudaGate*>(gate);
    {
        std::lock_guard<std::mutex> lk(g_gate_mu);
        auto it = g_stream_gates.find(g->stream);
        if (it != g_stream_gates.end() && it->second > 0) {
            if (--it->second == 0) g_stream_gates.erase(it);
        }
    }
    __atomic_store_n(const_cast<uint32_t*>(g->flag), 1u, __ATOMIC_RELEASE);
    cudaEvent_t done_ev = nullptr;
    if (cudaEventCreateWithFlags(&done_ev, cudaEventDisableTiming) == cudaSuccess) {
        if (cudaEventRecord(done_ev, reinterpret_cast<cudaStream_t>(g->stream)) != cudaSuccess) {
            (void)cudaGetLastError();
            (void)cudaEventDestroy(done_ev);
            done_ev = nullptr;
        }
    } else {
        (void)cudaGetLastError();
        done_ev = nullptr;
    }
    {
        std::lock_guard<std::mutex> lk(g_gate_pool_mu);
        g_gate_pool.push_back(RetiredGateWord{ const_cast<uint32_t*>(g->flag), done_ev });
    }
    delete g;
    return RAD_OK;
}

int64_t c_gate_room(RadStream s) {
    if (!s) return 0;
    return 256;
}

/* ------------------------------------------------------------------ events */

struct CudaEvent {
    cudaEvent_t ev    = nullptr;
    unsigned    flags = 0;
};

int c_event_create(RadEvent* out, unsigned flags) {
    if (!out) return RAD_E_INVAL;
    *out = nullptr;
    cudaEvent_t ev = nullptr;
    /* Keep timing enabled (cudaEventDefault) so rad_event_elapsed_ms works on any event pair,
     * including local events queried for timing (device.h). */
    CUDA_TRY(cudaEventCreateWithFlags(&ev, cudaEventDefault));
    auto* wrap = new (std::nothrow) CudaEvent{ ev, flags };
    if (!wrap) {
        (void)cudaEventDestroy(ev);
        return RAD_E_NOMEM;
    }
    *out = reinterpret_cast<RadEvent>(wrap);
    return RAD_OK;
}

void c_event_destroy(RadEvent e) {
    if (!e) return;
    auto* wrap = reinterpret_cast<CudaEvent*>(e);
    if (wrap->ev) CUDA_NOTE(cudaEventDestroy(wrap->ev));
    delete wrap;
}

int c_event_record(RadEvent e, RadStream s) {
    if (!e) return RAD_E_INVAL;
    RAD_TRY(check_stream(s, "rad_event_record"));
    auto* wrap = reinterpret_cast<CudaEvent*>(e);
    cudaStream_t cs = reinterpret_cast<cudaStream_t>(s);
#if defined(CUDART_VERSION) && CUDART_VERSION >= 11010
    if (wrap->flags & RAD_EVENT_HOST_WAIT) {
        cudaStreamCaptureStatus cap_st = cudaStreamCaptureStatusNone;
        if (cudaStreamIsCapturing(cs, &cap_st) == cudaSuccess &&
            cap_st != cudaStreamCaptureStatusNone) {
            CUDA_TRY(cudaEventRecordWithFlags(wrap->ev, cs, cudaEventRecordExternal));
            return RAD_OK;
        }
    }
#endif
    CUDA_TRY(cudaEventRecord(wrap->ev, cs));
    return RAD_OK;
}

int c_event_wait(RadStream s, RadEvent e) {
    if (!e) return RAD_E_INVAL;
    RAD_TRY(check_stream(s, "rad_event_wait"));
    auto* wrap = reinterpret_cast<CudaEvent*>(e);
    cudaStream_t cs = reinterpret_cast<cudaStream_t>(s);
    unsigned int flags = 0;
#if defined(CUDART_VERSION) && CUDART_VERSION >= 11010
    if (wrap->flags & RAD_EVENT_HOST_WAIT) {
        cudaStreamCaptureStatus cap_st = cudaStreamCaptureStatusNone;
        if (cudaStreamIsCapturing(cs, &cap_st) == cudaSuccess &&
            cap_st != cudaStreamCaptureStatusNone) {
            flags = cudaEventWaitExternal;
        }
    }
#endif
    CUDA_TRY(cudaStreamWaitEvent(cs, wrap->ev, flags));
    return RAD_OK;
}

int c_event_query(RadEvent e) {
    if (!e) return RAD_E_INVAL;
    auto* wrap = reinterpret_cast<CudaEvent*>(e);
    const cudaError_t r = cudaEventQuery(wrap->ev);
    if (r == cudaSuccess) return 1;
    if (r == cudaErrorNotReady) return 0;
    return cuda_fail(r, "cudaEventQuery");
}

int c_event_sync(RadEvent e) {
    if (!e) return RAD_E_INVAL;
    auto* wrap = reinterpret_cast<CudaEvent*>(e);
    if (!(wrap->flags & RAD_EVENT_HOST_WAIT)) {
        device_set_error("rad_event_sync: the event was made without RAD_EVENT_HOST_WAIT");
        return RAD_E_INVAL;
    }
    CUDA_TRY(cudaEventSynchronize(wrap->ev));
    return RAD_OK;
}

int c_event_elapsed_ms(RadEvent a, RadEvent b, float* out) {
    if (!a || !b || !out) return RAD_E_INVAL;
    auto* ea = reinterpret_cast<CudaEvent*>(a);
    auto* eb = reinterpret_cast<CudaEvent*>(b);
    float ms = 0.0f;
    CUDA_TRY(cudaEventElapsedTime(&ms, ea->ev, eb->ev));
    *out = ms;
    return RAD_OK;
}

void c_host_wrote(void) {
    /* CUDA's stream launch flushes host writes before the device reads mapped/pinned memory. */
}

/* ------------------------------------------------------------------ copies and fills */

int c_memcpy_async(void* dst, const void* src, int64_t bytes, RadStream s) {
    RAD_TRY(check_stream(s, "rad_memcpy_async"));
    if (bytes == 0) return RAD_OK;
    if (!dst || !src || bytes < 0) {
        device_set_error("rad_memcpy_async(%p, %p, %lld): invalid argument", dst, src,
                         (long long)bytes);
        return RAD_E_INVAL;
    }
    /* cudaMemcpyAsync(Host->Host) blocks the host thread until `s` drains (violating spec §5.4
     * and deadlocking behind a closed stream gate). When both endpoints are registered/mapped host
     * memory, run an asynchronous GPU copy kernel on `s` instead. */
    cudaPointerAttributes da{}, sa{};
    const bool dh = cudaPointerGetAttributes(&da, dst) == cudaSuccess && da.type == cudaMemoryTypeHost;
    const bool sh = cudaPointerGetAttributes(&sa, src) == cudaSuccess && sa.type == cudaMemoryTypeHost;
    if (!dh || !sh) (void)cudaGetLastError();
    if (dh && sh && da.devicePointer && sa.devicePointer) {
        if (rad_cuda_blit_copy(da.devicePointer, sa.devicePointer, (uint64_t)bytes, (void*)s) != 0)
            return cuda_fail(cudaGetLastError(), "rad_cuda_blit_copy");
        return RAD_OK;
    }
    CUDA_TRY(cudaMemcpyAsync(dst, src, (size_t)bytes, cudaMemcpyDefault,
                             reinterpret_cast<cudaStream_t>(s)));
    return RAD_OK;
}

int c_memcpy_2d_async(void* dst, int64_t dpitch, const void* src, int64_t spitch,
                      int64_t width, int64_t height, RadStream s) {
    RAD_TRY(check_stream(s, "rad_memcpy_2d_async"));
    if (width == 0 || height == 0) return RAD_OK;
    if (!dst || !src || width < 0 || height < 0 || dpitch < width || spitch < width) {
        device_set_error("rad_memcpy_2d_async: invalid geometry w=%lld h=%lld dp=%lld sp=%lld",
                         (long long)width, (long long)height, (long long)dpitch,
                         (long long)spitch);
        return RAD_E_INVAL;
    }
    CUDA_TRY(cudaMemcpy2DAsync(dst, (size_t)dpitch, src, (size_t)spitch, (size_t)width,
                               (size_t)height, cudaMemcpyDefault,
                               reinterpret_cast<cudaStream_t>(s)));
    return RAD_OK;
}

int c_memset_async(void* dst, int value, int64_t bytes, RadStream s) {
    RAD_TRY(check_stream(s, "rad_memset_async"));
    if (bytes == 0) return RAD_OK;
    if (!dst || bytes < 0) {
        device_set_error("rad_memset_async(%p, %lld): invalid argument", dst, (long long)bytes);
        return RAD_E_INVAL;
    }
    /* Contract note #1 (core/device/device.h): rad_memset_async refuses pageable RAD_MEM_HOST. */
    cudaPointerAttributes a{};
    const cudaError_t pe = cudaPointerGetAttributes(&a, dst);
    if (pe != cudaSuccess || a.type == cudaMemoryTypeUnregistered) {
        if (pe != cudaSuccess) (void)cudaGetLastError();
        device_set_error("rad_memset_async(%p): pageable RAD_MEM_HOST is not device-accessible",
                         dst);
        return RAD_E_UNSUPPORTED;
    }
    CUDA_TRY(cudaMemsetAsync(dst, value & 0xff, (size_t)bytes, reinterpret_cast<cudaStream_t>(s)));
    return RAD_OK;
}

int c_memcpy_ranges_async(void* dst, const void* src, int64_t prefix, const RadCopyRange* ranges,
                          int n, RadStream s) {
    RAD_TRY(check_stream(s, "rad_memcpy_ranges_async"));
    if (prefix < 0 || (prefix & 15) != 0 || n < 0 || (n > 0 && !ranges)) {
        device_set_error("rad_memcpy_ranges_async: invalid arguments (prefix=%lld n=%d)",
                         (long long)prefix, n);
        return RAD_E_INVAL;
    }
    if (prefix == 0 && n == 0) return RAD_OK;
    if (!dst || !src) return RAD_E_INVAL;
    if (((uintptr_t)dst & 15u) != 0 || ((uintptr_t)src & 15u) != 0) {
        device_set_error("rad_memcpy_ranges_async: dst (%p) and src (%p) must be 16-byte aligned",
                         dst, src);
        return RAD_E_UNSUPPORTED;
    }
    if (rad_cuda_blit_ranges(dst, src, (uint64_t)prefix, ranges, n, (void*)s) != 0)
        return cuda_fail(cudaGetLastError(), "rad_cuda_blit_ranges");
    return RAD_OK;
}

constexpr int64_t kYieldChunkBytes = 2ll * 1024ll * 1024ll;

int enqueue_copy_list(const RadCopySeg* segs, int n, unsigned flags, int dev, cudaStream_t st) {
    const bool yield = (flags & RAD_COPY_YIELD) != 0u;
    uint64_t* gate = yield ? link_gate_for(dev) : nullptr;
    for (int i = 0; i < n; ++i) {
        if (segs[i].bytes == 0) continue;
        if (!segs[i].dst || !segs[i].src || segs[i].bytes < 0) return RAD_E_INVAL;
        if (gate && segs[i].bytes > kYieldChunkBytes) {
            int64_t off = 0;
            while (off < segs[i].bytes) {
                const int64_t chunk = std::min<int64_t>(kYieldChunkBytes, segs[i].bytes - off);
                if (rad_cuda_link_yield_wait(gate, (void*)st) != 0)
                    return cuda_fail(cudaGetLastError(), "rad_cuda_link_yield_wait");
                CUDA_TRY(cudaMemcpyAsync(static_cast<char*>(segs[i].dst) + off,
                                         static_cast<const char*>(segs[i].src) + off,
                                         (size_t)chunk, cudaMemcpyDefault, st));
                off += chunk;
            }
        } else {
            if (gate) {
                if (rad_cuda_link_yield_wait(gate, (void*)st) != 0)
                    return cuda_fail(cudaGetLastError(), "rad_cuda_link_yield_wait");
            }
            CUDA_TRY(cudaMemcpyAsync(segs[i].dst, segs[i].src, (size_t)segs[i].bytes,
                                     cudaMemcpyDefault, st));
        }
    }
    return RAD_OK;
}

int c_memcpy_list_async(const RadCopySeg* segs, int n, unsigned flags, RadStream s) {
    RAD_TRY(check_stream(s, "rad_memcpy_list_async"));
    if (n < 0 || (n > 0 && !segs)) return RAD_E_INVAL;
    if (n == 0) return RAD_OK;
    return enqueue_copy_list(segs, n, flags, stream_device(s), reinterpret_cast<cudaStream_t>(s));
}

int c_memcpy_list_event(const RadCopySeg* segs, int n, unsigned flags, const RadEvent* after,
                        int n_after, const RadEvent* done, int n_done, RadStream s) {
    RAD_TRY(check_stream(s, "rad_memcpy_list_event"));
    if (n < 0 || (n > 0 && !segs) || n_after < 0 || n_done < 1 || !done) return RAD_E_INVAL;
    const int dev = stream_device(s);
    cudaStream_t dst_st = dma_stream_for(dev);
    if (!dst_st) dst_st = reinterpret_cast<cudaStream_t>(s);
    for (int i = 0; i < n_after; ++i) {
        if (!after || !after[i]) return RAD_E_INVAL;
        auto* ev = reinterpret_cast<CudaEvent*>(after[i]);
        CUDA_TRY(cudaStreamWaitEvent(dst_st, ev->ev, 0));
    }
    if (n > 0) {
        RAD_TRY(enqueue_copy_list(segs, n, flags, dev, dst_st));
    }
    for (int i = 0; i < n_done; ++i) {
        if (!done[i]) return RAD_E_INVAL;
        auto* ev = reinterpret_cast<CudaEvent*>(done[i]);
        CUDA_TRY(cudaEventRecord(ev->ev, dst_st));
    }
    return RAD_OK;
}

int c_link_hold(RadStream s, int on) {
    RAD_TRY(check_stream(s, "rad_link_hold"));
    if (on < 0 || on > 2) return RAD_E_INVAL;
    cudaStreamCaptureStatus cap_st = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(reinterpret_cast<cudaStream_t>(s), &cap_st) == cudaSuccess &&
        cap_st != cudaStreamCaptureStatusNone) {
        /* Do not touch the host-observed parity word inside a CUDA Graph, and return > 0 on
         * acquire (`on == 1`) so the caller omits `link_gate` from collectives rather than
         * capturing an unbalanced decrement that stalls DMA on every odd replay. */
        return on == 1 ? 1 : RAD_OK;
    }
    const int dev = stream_device(s);
    if (dev < 0 || dev >= kMaxCudaDevices) return RAD_E_INVAL;
    uint64_t* gate = link_gate_for(dev);
    if (!gate) return RAD_E_NOMEM;
    std::lock_guard<std::mutex> lk(g_stream_meta_mu);
    int& shold = g_stream_link_hold[s];
    if (on == 1) {
        if (shold != 0) {
            device_set_error("rad_link_hold: card %d's link is already held by this stream", dev);
            return RAD_E_STATE;
        }
        /* The card's gate is a single parity word (odd while held) that collectives may also
         * decrement. If another stream already owns the gate, piggyback without touching the
         * parity word and return > 0 so the caller skips passing link_gate to the launch. */
        if (g_link_held[dev]) {
            shold = 2;
            return 1;
        }
        if (rad_cuda_link_gate_add(gate, 1ll, (void*)s) != 0)
            return cuda_fail(cudaGetLastError(), "rad_cuda_link_gate_add");
        g_link_held[dev] = true;
        shold = 1;
        return RAD_OK;
    }
    if (shold == 0) {
        device_set_error("rad_link_hold: card %d's link is not held", dev);
        return RAD_E_STATE;
    }
    if (shold == 2) {
        shold = 0;
        return RAD_OK;
    }
    if (on != 2) {
        if (rad_cuda_link_gate_add(gate, -1ll, (void*)s) != 0)
            return cuda_fail(cudaGetLastError(), "rad_cuda_link_gate_add");
    }
    shold = 0;
    g_link_held[dev] = false;
    return RAD_OK;
}

void* c_link_gate(RadStream s) {
    if (!s) return nullptr;
    return link_gate_for(stream_device(s), /*host_ptr=*/true);
}

int c_dma_lane(int device, char* out, int cap) {
    if (!out || cap <= 0 || device < 0 || device >= c_count()) return RAD_E_INVAL;
    std::snprintf(out, (size_t)cap,
                  "CUDA Copy Engine (dedicated non-blocking DMA stream with link-yield)");
    return RAD_OK;
}

/* ------------------------------------------------------------------ recorded passes (CUDA Graphs) */

struct CudaTapeSeg {
    cudaGraphExec_t exec    = nullptr;
    cudaStream_t    stream  = nullptr;
    int             n_nodes = 0;
};

struct CudaTape {
    std::vector<CudaTapeSeg> segs;
};

struct CudaTapeRec {
    cudaStream_t             stream      = nullptr;
    bool                     capturing   = false;
    bool                     failed      = false;
    int                      pause_depth = 0;
    std::vector<CudaTapeSeg> segs;
};

thread_local CudaTapeRec*  t_cuda_rec = nullptr;
thread_local cudaStream_t  t_cuda_tape_stream = nullptr;

void c_tape_set_stream(RadStream s) {
    t_cuda_tape_stream = reinterpret_cast<cudaStream_t>(s);
}

bool cuda_graphs_enabled() {
    static const bool on = [] {
        const char* e = std::getenv("RADIANCE_CUDA_GRAPH");
        return !(e && e[0] == '0' && e[1] == '\0');
    }();
    return on;
}

bool cuda_tape_close_seg(CudaTapeRec* rec, bool launch_live) {
    if (!rec || !rec->capturing) return true;
    rec->capturing = false;
    cudaGraph_t g = nullptr;
    const cudaError_t ee = cudaStreamEndCapture(rec->stream, &g);
    if (ee != cudaSuccess || !g) {
        (void)cudaGetLastError();
        if (g) (void)cudaGraphDestroy(g);
        rec->failed = true;
        device_set_error("cudaStreamEndCapture: %s", cudaGetErrorString(ee));
        return false;
    }
    size_t n_nodes = 0;
    (void)cudaGraphGetNodes(g, nullptr, &n_nodes);
    if (n_nodes == 0) {
        (void)cudaGraphDestroy(g);
        /* Keep segment indices aligned with c_tape_mark() calls made before tape_pause(true)
         * when zero GPU nodes were captured between two consecutive host/table pauses. */
        rec->segs.push_back(CudaTapeSeg{ nullptr, rec->stream, 0 });
        return true;
    }
    cudaGraphExec_t exec = nullptr;
#if defined(CUDART_VERSION) && CUDART_VERSION >= 12000
    const cudaError_t ie =
        cudaGraphInstantiateWithFlags(&exec, g, cudaGraphInstantiateFlagUseNodePriority);
#else
    const cudaError_t ie = cudaGraphInstantiate(&exec, g, nullptr, nullptr, 0);
#endif
    (void)cudaGraphDestroy(g);
    if (ie != cudaSuccess || !exec) {
        (void)cudaGetLastError();
        rec->failed = true;
        device_set_error("cudaGraphInstantiate: %s", cudaGetErrorString(ie));
        return false;
    }
#if defined(CUDART_VERSION) && CUDART_VERSION >= 11010
    (void)cudaGraphUpload(exec, rec->stream);
#endif
    if (launch_live) {
        const cudaError_t le = cudaGraphLaunch(exec, rec->stream);
        if (le != cudaSuccess) {
            (void)cudaGetLastError();
            (void)cudaGraphExecDestroy(exec);
            rec->failed = true;
            device_set_error("cudaGraphLaunch (initial): %s", cudaGetErrorString(le));
            return false;
        }
    }
    rec->segs.push_back(CudaTapeSeg{ exec, rec->stream, (int)n_nodes });
    return true;
}

int c_tape_begin(void) {
    if (!cuda_graphs_enabled()) return RAD_E_UNSUPPORTED;
    if (t_cuda_rec) return RAD_E_STATE;
    const int dev = current_cuda_device();
    cudaStream_t st = t_cuda_tape_stream ? t_cuda_tape_stream : primary_stream_for(dev);
    if (!st) return RAD_E_UNSUPPORTED;
    const cudaError_t be = cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal);
    if (be != cudaSuccess) return cuda_fail(be, "cudaStreamBeginCapture");
    auto* rec = new (std::nothrow) CudaTapeRec{};
    if (!rec) {
        cudaGraph_t g = nullptr;
        (void)cudaStreamEndCapture(st, &g);
        if (g) (void)cudaGraphDestroy(g);
        return RAD_E_NOMEM;
    }
    rec->stream = st;
    rec->capturing = true;
    t_cuda_rec = rec;
    return RAD_OK;
}

int c_tape_mark(void) {
    if (!t_cuda_rec) return 0;
    return (int)t_cuda_rec->segs.size() + (t_cuda_rec->capturing ? 1 : 0);
}

void c_tape_pause(int on) {
    CudaTapeRec* rec = t_cuda_rec;
    if (!rec) return;
    if (on) {
        if (++rec->pause_depth == 1 && rec->capturing) {
            (void)cuda_tape_close_seg(rec, /*launch_live=*/true);
        }
    } else if (rec->pause_depth > 0) {
        if (--rec->pause_depth == 0 && !rec->failed && !rec->capturing) {
            const cudaError_t be =
                cudaStreamBeginCapture(rec->stream, cudaStreamCaptureModeThreadLocal);
            if (be == cudaSuccess) {
                rec->capturing = true;
            } else {
                (void)cudaGetLastError();
                rec->failed = true;
                device_set_error("cudaStreamBeginCapture (resume): %s", cudaGetErrorString(be));
            }
        }
    }
}

RadTape c_tape_end(int keep) {
    CudaTapeRec* rec = t_cuda_rec;
    t_cuda_rec = nullptr;
    if (!rec) return nullptr;
    if (rec->capturing) {
        (void)cuda_tape_close_seg(rec, /*launch_live=*/keep != 0 && !rec->failed);
    }
    bool has_real_seg = false;
    for (const CudaTapeSeg& s : rec->segs) {
        if (s.exec) { has_real_seg = true; break; }
    }
    if (!keep || rec->failed || !has_real_seg) {
        for (CudaTapeSeg& s : rec->segs)
            if (s.exec) (void)cudaGraphExecDestroy(s.exec);
        delete rec;
        return nullptr;
    }
    auto* tape = new (std::nothrow) CudaTape{};
    if (!tape) {
        for (CudaTapeSeg& s : rec->segs)
            if (s.exec) (void)cudaGraphExecDestroy(s.exec);
        delete rec;
        return nullptr;
    }
    tape->segs = std::move(rec->segs);
    delete rec;
    return reinterpret_cast<RadTape>(tape);
}

int c_tape_len(RadTape t) {
    if (!t) return 0;
    return (int)reinterpret_cast<CudaTape*>(t)->segs.size();
}

int c_tape_play(RadTape t, int from, int to) {
    if (!t) return RAD_E_INVAL;
    auto* tape = reinterpret_cast<CudaTape*>(t);
    if (from < 0 || to < from || to > (int)tape->segs.size()) return RAD_E_INVAL;
    for (int i = from; i < to; ++i) {
        const CudaTapeSeg& seg = tape->segs[(size_t)i];
        if (!seg.exec) continue;
        CUDA_TRY(cudaGraphLaunch(seg.exec, seg.stream));
    }
    return RAD_OK;
}

int c_tape_diff(RadTape a, RadTape b, char* why, int cap) {
    auto* ta = reinterpret_cast<CudaTape*>(a);
    auto* tb = reinterpret_cast<CudaTape*>(b);
    if (!ta || !tb) {
        if (why && cap > 0) std::snprintf(why, (size_t)cap, "null tape");
        return 0;
    }
    if (ta->segs.size() != tb->segs.size()) {
        if (why && cap > 0)
            std::snprintf(why, (size_t)cap, "%zu CUDA graph segment(s) vs %zu",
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

void c_tape_destroy(RadTape t) {
    if (!t) return;
    auto* tape = reinterpret_cast<CudaTape*>(t);
    for (CudaTapeSeg& s : tape->segs)
        if (s.exec) CUDA_NOTE(cudaGraphExecDestroy(s.exec));
    delete tape;
}

int c_tape_record(RadTape t, int i, int* kind, uint32_t* queue) {
    if (!t || !kind || !queue) return RAD_E_INVAL;
    auto* tape = reinterpret_cast<CudaTape*>(t);
    if (i < 0 || i >= (int)tape->segs.size()) return RAD_E_INVAL;
    *kind = 0;
    *queue = (uint32_t)(uintptr_t)tape->segs[(size_t)i].stream;
    return RAD_OK;
}

int c_tape_set_overlap(RadTape /*t*/, int /*i*/, int /*on*/) {
    return RAD_OK;
}

void c_peer_launch(int /*on*/) {}

int c_cards_claim(const int* cards, int n, int on) {
    if (n < 0 || (n > 0 && !cards)) return RAD_E_INVAL;
    std::lock_guard<std::mutex> lk(g_peer_mu);
    for (int i = 0; i < n; ++i) {
        if (cards[i] >= 0 && cards[i] < kMaxCudaDevices) {
            if (on) g_claimed_cards_mask |= (1ull << (unsigned)cards[i]);
            else    g_claimed_cards_mask &= ~(1ull << (unsigned)cards[i]);
        }
    }
    return RAD_OK;
}

int c_memcpy_2d_cvt_async(void* dst, int64_t dpitch, int dst_dtype, const void* src,
                          int64_t spitch, int src_dtype, int64_t n, int64_t height, RadStream s) {
    RAD_TRY(check_stream(s, "rad_memcpy_2d_cvt_async"));
    if (!rad_cvt::pair_ok(dst_dtype, src_dtype)) {
        device_set_error("rad_memcpy_2d_cvt_async: no conversion from dtype %d to %d", src_dtype,
                         dst_dtype);
        return RAD_E_UNSUPPORTED;
    }
    if (n == 0 || height == 0) return RAD_OK;
    const int64_t dw = rad_dtype_bytes((uint32_t)dst_dtype, n);
    const int64_t sw = rad_dtype_bytes((uint32_t)src_dtype, n);
    if (!dst || !src || n < 0 || height < 0 || dpitch < dw || spitch < sw) {
        device_set_error("rad_memcpy_2d_cvt_async: invalid geometry n=%lld h=%lld dp=%lld sp=%lld",
                         (long long)n, (long long)height, (long long)dpitch, (long long)spitch);
        return RAD_E_INVAL;
    }
    /* Refuse pageable addresses (device.h): the kernel accesses both sides on the GPU. */
    auto check_gpu_ptr = [](const void* p, const char* side) -> int {
        cudaPointerAttributes a{};
        const cudaError_t e = cudaPointerGetAttributes(&a, p);
        if (e != cudaSuccess || a.type == cudaMemoryTypeUnregistered) {
            if (e != cudaSuccess) (void)cudaGetLastError();
            device_set_error("rad_memcpy_2d_cvt_async: %s pointer %p is pageable host memory", side,
                             p);
            return RAD_E_UNSUPPORTED;
        }
        return RAD_OK;
    };
    RAD_TRY(check_gpu_ptr(dst, "dst"));
    RAD_TRY(check_gpu_ptr(src, "src"));
    if (rad_cuda_blit_cvt2d(dst, (uint64_t)dpitch, dst_dtype, src, (uint64_t)spitch, src_dtype,
                            (uint64_t)n, (uint64_t)height, (void*)s) != 0)
        return cuda_fail(cudaGetLastError(), "rad_cuda_blit_cvt2d");
    return RAD_OK;
}

/* ------------------------------------------------------------------ elastic memory (CUDA VMM) */

int64_t c_vmem_granularity(void) {
    const VmmFns& v = vmm_fns();
    if (!v.ok) return 0;
    const int dev = current_cuda_device();
    CUdevice cu = 0;
    int supported = 0;
    if (v.device_get(&cu, dev) != CUDA_SUCCESS ||
        v.attribute(&supported, CU_DEVICE_ATTRIBUTE_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED, cu) !=
            CUDA_SUCCESS ||
        !supported)
        return 0;
    const CUmemAllocationProp prop = vmm_dev_prop(dev);
    size_t g = 0;
    if (v.granularity(&g, &prop, CU_MEM_ALLOC_GRANULARITY_RECOMMENDED) != CUDA_SUCCESS) return 0;
    return (int64_t)g;
}

void* c_vmem_reserve(int64_t bytes, int64_t align) {
    const VmmFns& v = vmm_fns();
    if (!v.ok || bytes <= 0) return nullptr;
    CUdeviceptr va = 0;
    const CUresult r = v.reserve(&va, (size_t)bytes, (size_t)(align > 0 ? align : 0), 0, 0);
    if (r != CUDA_SUCCESS) {
        device_set_error("cuMemAddressReserve(%lld): %s (%d)", (long long)bytes, cu_err_name(r),
                         (int)r);
        return nullptr;
    }
    return reinterpret_cast<void*>(va);
}

void c_vmem_release(void* base, int64_t bytes) {
    const VmmFns& v = vmm_fns();
    if (!v.ok || !base || bytes <= 0) return;
    const CUresult r = v.address_free(reinterpret_cast<CUdeviceptr>(base), (size_t)bytes);
    if (r != CUDA_SUCCESS)
        RAD_WARN("device: cuMemAddressFree(%p, %lld): %s (%d)", base, (long long)bytes,
                 cu_err_name(r), (int)r);
}

static int c_vmem_map_one(void* addr, int64_t bytes, int dev) {
    const VmmFns& v = vmm_fns();
    if (!v.ok || !addr || bytes <= 0) return RAD_E_INVAL;
    const CUmemAllocationProp prop = vmm_dev_prop(dev);
    CUmemGenericAllocationHandle h = 0;
    CUresult r = v.create(&h, (size_t)bytes, &prop, 0);
    if (r != CUDA_SUCCESS) {
        device_set_error("cuMemCreate(%lld): %s (%d)", (long long)bytes, cu_err_name(r), (int)r);
        return r == CUDA_ERROR_OUT_OF_MEMORY ? RAD_E_NOMEM : RAD_E_DEVICE;
    }
    r = v.map(reinterpret_cast<CUdeviceptr>(addr), (size_t)bytes, 0, h, 0);
    if (r != CUDA_SUCCESS) {
        v.release(h);
        device_set_error("cuMemMap(%p, %lld): %s (%d)", addr, (long long)bytes, cu_err_name(r),
                         (int)r);
        return r == CUDA_ERROR_OUT_OF_MEMORY ? RAD_E_NOMEM : RAD_E_DEVICE;
    }
    {
        std::lock_guard<std::mutex> lk(g_vmm_mu);
        g_vmm_maps[reinterpret_cast<uintptr_t>(addr)] = VmmMapping{ h, bytes, dev };
    }
    return RAD_OK;
}

int c_vmem_protect(void* addr, int64_t bytes) {
    const VmmFns& v = vmm_fns();
    if (!v.ok || !addr || bytes <= 0) return RAD_E_INVAL;
    int dev = current_cuda_device();
    {
        std::lock_guard<std::mutex> lk(g_vmm_mu);
        auto it = g_vmm_maps.find(reinterpret_cast<uintptr_t>(addr));
        if (it != g_vmm_maps.end() && it->second.device >= 0) dev = it->second.device;
    }
    CUmemAccessDesc access[kMaxCudaDevices]{};
    size_t n_acc = 0;
    access[n_acc].location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    access[n_acc].location.id   = dev;
    access[n_acc].flags         = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
    ++n_acc;
    if (dev >= 0 && dev < kMaxCudaDevices) {
        std::lock_guard<std::mutex> lk(g_peer_mu);
        for (int p = 0; p < kMaxCudaDevices; ++p) {
            if (p != dev && g_peer_enabled[p][dev]) {
                access[n_acc].location.type = CU_MEM_LOCATION_TYPE_DEVICE;
                access[n_acc].location.id   = p;
                access[n_acc].flags         = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
                ++n_acc;
            }
        }
    }
    const CUresult r =
        v.set_access(reinterpret_cast<CUdeviceptr>(addr), (size_t)bytes, access, n_acc);
    if (r != CUDA_SUCCESS) {
        device_set_error("cuMemSetAccess(%p, %lld): %s (%d)", addr, (long long)bytes,
                         cu_err_name(r), (int)r);
        return RAD_E_DEVICE;
    }
    return RAD_OK;
}

int c_vmem_swap(void* a, void* b, int64_t bytes) {
    const VmmFns& v = vmm_fns();
    if (!v.ok || !a || !b || bytes <= 0) return RAD_E_INVAL;
    if (a == b) return RAD_OK;
    const uintptr_t ua = reinterpret_cast<uintptr_t>(a);
    const uintptr_t ub = reinterpret_cast<uintptr_t>(b);
    VmmMapping ma{}, mb{};
    {
        std::lock_guard<std::mutex> lk(g_vmm_mu);
        auto ita = g_vmm_maps.find(ua);
        auto itb = g_vmm_maps.find(ub);
        if (ita == g_vmm_maps.end() || itb == g_vmm_maps.end() ||
            ita->second.bytes != bytes || itb->second.bytes != bytes)
            return RAD_E_UNSUPPORTED;
        ma = ita->second;
        mb = itb->second;
    }
    if (v.unmap(static_cast<CUdeviceptr>(ua), (size_t)bytes) != CUDA_SUCCESS)
        return RAD_E_DEVICE;
    if (v.unmap(static_cast<CUdeviceptr>(ub), (size_t)bytes) != CUDA_SUCCESS) {
        (void)v.map(static_cast<CUdeviceptr>(ua), (size_t)bytes, 0, ma.handle, 0);
        (void)c_vmem_protect(a, bytes);
        return RAD_E_DEVICE;
    }
    if (v.map(static_cast<CUdeviceptr>(ua), (size_t)bytes, 0, mb.handle, 0) != CUDA_SUCCESS) {
        (void)v.map(static_cast<CUdeviceptr>(ua), (size_t)bytes, 0, ma.handle, 0);
        (void)v.map(static_cast<CUdeviceptr>(ub), (size_t)bytes, 0, mb.handle, 0);
        (void)c_vmem_protect(a, bytes);
        (void)c_vmem_protect(b, bytes);
        return RAD_E_DEVICE;
    }
    if (v.map(static_cast<CUdeviceptr>(ub), (size_t)bytes, 0, ma.handle, 0) != CUDA_SUCCESS) {
        (void)v.unmap(static_cast<CUdeviceptr>(ua), (size_t)bytes);
        (void)v.map(static_cast<CUdeviceptr>(ua), (size_t)bytes, 0, ma.handle, 0);
        (void)v.map(static_cast<CUdeviceptr>(ub), (size_t)bytes, 0, mb.handle, 0);
        (void)c_vmem_protect(a, bytes);
        (void)c_vmem_protect(b, bytes);
        return RAD_E_DEVICE;
    }
    {
        std::lock_guard<std::mutex> lk(g_vmm_mu);
        g_vmm_maps[ua] = mb;
        g_vmm_maps[ub] = ma;
    }
    RAD_TRY(c_vmem_protect(a, bytes));
    RAD_TRY(c_vmem_protect(b, bytes));
    return RAD_OK;
}

int c_vmem_decommit(void* addr, int64_t bytes);

int c_vmem_commit(void* addr, int64_t bytes) {
    const int dev = current_cuda_device();
    const int rc = c_vmem_map_one(addr, bytes, dev);
    if (rc < 0) return rc;
    const int pr = c_vmem_protect(addr, bytes);
    if (pr < 0) {
        (void)c_vmem_decommit(addr, bytes);
        return pr;
    }
    /* Conservative: return 1 (may hold recycled contents) so callers zero if needed. */
    return 1;
}

int c_vmem_decommit(void* addr, int64_t bytes) {
    const VmmFns& v = vmm_fns();
    if (!v.ok || !addr || bytes <= 0) return RAD_E_INVAL;
    const uintptr_t lo = reinterpret_cast<uintptr_t>(addr);
    const uintptr_t hi = lo + (uintptr_t)bytes;
    std::vector<std::pair<uintptr_t, VmmMapping>> drop;
    {
        std::lock_guard<std::mutex> lk(g_vmm_mu);
        for (auto it = g_vmm_maps.lower_bound(lo); it != g_vmm_maps.end() && it->first < hi;) {
            drop.emplace_back(it->first, it->second);
            it = g_vmm_maps.erase(it);
        }
    }
    int first_err = RAD_OK;
    for (const auto& kv : drop) {
        const CUresult ur = v.unmap(static_cast<CUdeviceptr>(kv.first), (size_t)kv.second.bytes);
        const CUresult rr = v.release(kv.second.handle);
        if (ur != CUDA_SUCCESS && first_err == RAD_OK) {
            device_set_error("cuMemUnmap(%p, %lld): %s (%d)", (void*)kv.first,
                             (long long)kv.second.bytes, cu_err_name(ur), (int)ur);
            first_err = RAD_E_DEVICE;
        }
        if (rr != CUDA_SUCCESS && first_err == RAD_OK) {
            device_set_error("cuMemRelease: %s (%d)", cu_err_name(rr), (int)rr);
            first_err = RAD_E_DEVICE;
        }
    }
    return first_err;
}

int c_vmem_commit_units(void* addr, int64_t bytes, int64_t unit) {
    if (!addr || bytes <= 0 || unit <= 0 || (bytes % unit) != 0) return RAD_E_INVAL;
    const int dev = current_cuda_device();
    int64_t done = 0;
    for (; done < bytes; done += unit) {
        const int rc = c_vmem_map_one((char*)addr + done, unit, dev);
        if (rc < 0) {
            if (done > 0) (void)c_vmem_decommit(addr, done);
            return rc;
        }
    }
    const int pr = c_vmem_protect(addr, bytes);
    if (pr < 0) {
        (void)c_vmem_decommit(addr, bytes);
        return pr;
    }
    return 1;
}

/* ------------------------------------------------------------------ backend vtable */

const DeviceBackend g_cuda = {
    "cuda",
    c_count, c_set, c_props, c_enable_peer,
    c_alloc, c_free, c_host_ptr, c_device_ptr,
    c_stream_create, c_stream_destroy, c_stream_sync,
    c_event_create, c_event_destroy, c_event_record, c_event_wait,
    c_event_query, c_event_sync, c_event_elapsed_ms,
    c_host_wrote,
    c_memcpy_async, c_memcpy_2d_async, c_memset_async, c_memcpy_ranges_async,
    c_memcpy_list_async,
    c_link_hold, c_link_gate,
    /* Recorded passes (CUDA Graphs). */
    c_tape_begin, c_tape_mark, c_tape_pause, c_tape_end, c_tape_len,
    c_tape_play, c_tape_diff, c_tape_destroy, c_tape_record, c_tape_set_overlap,

    /* Elastic memory (CUDA Driver VMM). */
    c_vmem_granularity, c_vmem_reserve, c_vmem_release, c_vmem_commit, c_vmem_decommit,
    c_vmem_protect,

    c_vram_used,
    nullptr, nullptr,   /* code_mark, code_runs: plugins validate arch in rad_plugin_open */
    c_integrated,
    c_peer_access,
    c_pci_address,
    c_runtime_version,
    c_dma_lane,
    /* Expert prefetch (xp_*): null -> rad_xp_supported() == 0 cleanly until CUDA xp kernels land. */
    nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,

    c_stream_gate, c_gate_open, c_gate_room,
    nullptr,                     /* event_dma */
    c_map_file,                  /* map_file */
    nullptr,                     /* stuck_ms */
    nullptr, c_vmem_swap,        /* vmem_commit_host, vmem_swap */
    c_vmem_commit_units,
    nullptr,                     /* vmem_trim */
    c_peer_launch, c_cards_claim,
    nullptr, nullptr,            /* stream_counts, stream_trim */
    c_memcpy_2d_cvt_async,
    c_memcpy_list_event,
    nullptr,                     /* xp_after */
    nullptr,                     /* event_dma_complete */
    c_tape_set_stream,           /* tape_set_stream */
};

}  /* namespace */

const DeviceBackend* cuda_backend_if_present(void) {
    int n = 0;
    const cudaError_t e = cudaGetDeviceCount(&n);
    if (e != cudaSuccess || n <= 0) {
        (void)cudaGetLastError();
        RAD_DEBUG("device: cudaGetDeviceCount -> %s, %d device(s)", cudaGetErrorName(e), n);
        return nullptr;
    }
    return &g_cuda;
}

}  /* namespace rad */

#endif /* RAD_HAVE_CUDA */
