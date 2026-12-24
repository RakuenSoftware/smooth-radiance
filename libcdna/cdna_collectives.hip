// SPDX-License-Identifier: Apache-2.0
/* cdna_collectives.hip -- Wave64 multi-GPU collectives for AMD CDNA1/2/3 (gfx908/gfx90a/gfx942).
 *
 * Implements world_size 2..8 P2P fine-grained VRAM and pinned coherent host-memory collectives:
 *   - all_reduce                  (exact bf16 reduction in f32 ascending rank order)
 *   - all_gather                  (f32 / u32 / i32 flat or row-interleaved)
 *   - ar_rmsnorm                  (fused AR + optional residual add + RMSNorm -> bf16)
 *   - ar_rmsnorm_quant_fp8        (fused AR + optional residual add + RMSNorm + per-128 E4M3 quant)
 *   - ar_rmsnorm_had_quant_i8g    (fused AR + optional residual add + RMSNorm + FWHT-128 + i8g quant)
 *
 * Strictly Wave64 (GFX9), system-scope atomic release/acquire + __threadfence_system() coherence,
 * and graph-replay safe via device-resident per-block monotonic sequence counters & double-buffered
 * parity slots.
 */
#include "cdna_plugin.h"
#include "cdna_common.h"
#include "cdna_codecs.h"
#include "cdna_args.h"

#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <map>
#include <memory>
#include <mutex>
#include <vector>

namespace {

constexpr int                kMaxWorld   = 8;
constexpr int                kMaxBlocks  = 256;
constexpr size_t             kDefaultBuf = 16u * 1024u * 1024u; /* 16 MiB per slot */
constexpr unsigned long long kSpinMax    = 4000000000ULL;

struct CdnaRankShared {
    uint8_t*      buf[2] = { nullptr, nullptr };
    unsigned int* flags  = nullptr; /* [kMaxWorld * kMaxBlocks] */
    int           dev    = 0;
    bool          host   = false;
};

struct CdnaCommGroup {
    std::mutex              mu;
    std::condition_variable cv;
    int                     world  = 0;
    int                     joined = 0;
    int                     refs   = 0;
    bool                    failed = false;
    bool                    use_host = false;
    size_t                  slot_bytes = kDefaultBuf;
    CdnaRankShared          ranks[kMaxWorld];
};

struct CdnaCommInst {
    std::shared_ptr<CdnaCommGroup> grp;
    int           rank      = 0;
    int           world     = 0;
    int           dev       = 0;
    unsigned int* ctrs      = nullptr; /* [2 * kMaxBlocks]: seq[b], par[b] */
    uint8_t*      peer_buf[kMaxWorld][2];
    unsigned int* peer_flags[kMaxWorld];
    unsigned int* my_flags  = nullptr;
};

std::mutex g_comm_mu;
std::map<std::pair<int, int>, std::weak_ptr<CdnaCommGroup>> g_groups;

__device__ __forceinline__ void sys_store_rel(unsigned int* p, unsigned int v) {
    __hip_atomic_store(p, v, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
}

__device__ __forceinline__ unsigned int sys_load_acq(const unsigned int* p) {
    return __hip_atomic_load(p, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM);
}

__device__ __forceinline__ void seq_take(unsigned int* __restrict__ ctrs, unsigned int nbw,
                                         unsigned int& s_seq, unsigned int& s_slot) {
    const unsigned int b = blockIdx.x, nb = gridDim.x, tid = threadIdx.x, nt = blockDim.x;
    unsigned int* const par = ctrs + nbw;
    if (tid == 0u) {
        s_seq  = atomicAdd(&ctrs[b], 1u) + 1u;
        s_slot = (atomicAdd(&par[b], 1u) + 1u) & 1u;
    }
    for (unsigned int j = b + (tid + 1u) * nb; j < nbw; j += nt * nb) atomicAdd(&par[j], 1u);
    __syncthreads();
}

struct CommPtrs {
    uint8_t*      buf[kMaxWorld][2];
    unsigned int* flags[kMaxWorld];
    unsigned int* my_flags;
    unsigned int* ctrs;
    int           rank;
    int           world;
};

CommPtrs make_ptrs(const CdnaCommInst* inst) {
    CommPtrs p{};
    p.rank     = inst->rank;
    p.world    = inst->world;
    p.my_flags = inst->my_flags;
    p.ctrs     = inst->ctrs;
    for (int r = 0; r < inst->world; ++r) {
        p.buf[r][0] = inst->peer_buf[r][0];
        p.buf[r][1] = inst->peer_buf[r][1];
        p.flags[r]  = inst->peer_flags[r];
    }
    return p;
}

__device__ __forceinline__ void signal_and_wait(const CommPtrs& P, unsigned int b, unsigned int seq) {
    __threadfence_system();
    __syncthreads();
    if (threadIdx.x < (unsigned int)P.world) {
        const int r = (int)threadIdx.x;
        if (r != P.rank) {
            sys_store_rel(P.flags[r] + (size_t)P.rank * (size_t)kMaxBlocks + b, seq);
        }
    }
    if (threadIdx.x < (unsigned int)P.world) {
        const int r = (int)threadIdx.x;
        if (r != P.rank) {
            unsigned int* fp = P.my_flags + (size_t)r * (size_t)kMaxBlocks + b;
            unsigned long long spins = 0ULL;
            while ((int)(sys_load_acq(fp) - seq) < 0 && ++spins < kSpinMax) {}
        }
    }
    __syncthreads();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "");
}

/* ================================================================== all_reduce bf16 */

__global__ void __launch_bounds__(256)
cdna_all_reduce_bf16_kernel(CommPtrs P, const uint16_t* __restrict__ x, uint16_t* __restrict__ y,
                            int64_t n_elems) {
    __shared__ unsigned int s_seq, s_slot;
    seq_take(P.ctrs, (unsigned int)kMaxBlocks, s_seq, s_slot);
    const unsigned int slot = s_slot;
    const unsigned int b    = blockIdx.x;
    const unsigned int nb   = gridDim.x;
    const unsigned int tid  = threadIdx.x;

    const int64_t chunk = (n_elems + (int64_t)nb - 1) / (int64_t)nb;
    const int64_t beg   = (int64_t)b * chunk;
    const int64_t end   = (beg + chunk < n_elems) ? (beg + chunk) : n_elems;

    uint16_t* my_stage = (uint16_t*)P.buf[P.rank][slot];
    for (int64_t i = beg + tid; i < end; i += blockDim.x) my_stage[i] = x[i];

    signal_and_wait(P, b, s_seq);

    for (int64_t i = beg + tid; i < end; i += blockDim.x) {
        float acc = 0.0f;
        for (int r = 0; r < P.world; ++r) {
            const uint16_t* src = (r == P.rank) ? x : (const uint16_t*)P.buf[r][slot];
            acc += bf16_to_f32(src[i]);
        }
        y[i] = f32_to_bf16(acc);
    }
}

/* ================================================================== all_gather 32-bit */

__global__ void __launch_bounds__(256)
cdna_all_gather_u32_kernel(CommPtrs P, const uint32_t* __restrict__ x, uint32_t* __restrict__ y,
                           int64_t rows, int64_t cols_per_rank) {
    __shared__ unsigned int s_seq, s_slot;
    seq_take(P.ctrs, (unsigned int)kMaxBlocks, s_seq, s_slot);
    const unsigned int slot = s_slot;
    const unsigned int b    = blockIdx.x;
    const unsigned int nb   = gridDim.x;
    const unsigned int tid  = threadIdx.x;

    const int64_t total_local = rows * cols_per_rank;
    const int64_t chunk = (total_local + (int64_t)nb - 1) / (int64_t)nb;
    const int64_t beg   = (int64_t)b * chunk;
    const int64_t end   = (beg + chunk < total_local) ? (beg + chunk) : total_local;

    uint32_t* my_stage = (uint32_t*)P.buf[P.rank][slot];
    for (int64_t i = beg + tid; i < end; i += blockDim.x) my_stage[i] = x[i];

    signal_and_wait(P, b, s_seq);

    const int64_t out_cols = cols_per_rank * (int64_t)P.world;
    for (int64_t i = beg + tid; i < end; i += blockDim.x) {
        const int64_t row = i / cols_per_rank;
        const int64_t col = i - row * cols_per_rank;
        for (int r = 0; r < P.world; ++r) {
            const uint32_t* src = (r == P.rank) ? x : (const uint32_t*)P.buf[r][slot];
            y[row * out_cols + (int64_t)r * cols_per_rank + col] = src[i];
        }
    }
}

/* ================================================================== fused AR + RMSNorm (+ quant) */

/* Wave64 FWHT-128 over 128 floats in smem (2 elements per lane in a 64-thread wave). */
__device__ __forceinline__ void fwht128_wave64(float* s, int lane) {
    float a = s[lane];
    float b = s[lane + 64];
    /* Stage 0: stride 64 */
    { float u = a + b, v = a - b; a = u; b = v; }
    /* Stages 1..6: strides 32, 16, 8, 4, 2, 1 on each half independently */
    auto butterfly64 = [&](float v) -> float {
        auto step = [&](int d) {
            const float o = (d == 32) ? cdna_xor_lane<32>(v)
                          : (d == 16) ? cdna_xor_lane<16>(v)
                          : (d == 8)  ? cdna_xor_lane<8>(v)
                          : (d == 4)  ? cdna_xor_lane<4>(v)
                          : (d == 2)  ? cdna_xor_lane<2>(v)
                                      : cdna_xor_lane<1>(v);
            v = ((lane & d) == 0) ? (v + o) : (o - v);
        };
        step(32); step(16); step(8); step(4); step(2); step(1);
        return v;
    };
    a = butterfly64(a);
    b = butterfly64(b);
    /* Re-apply final cross-half? Wait: stages 64, 32, 16, 8, 4, 2, 1 already cover all 7 bits! */
    constexpr float kInvSqrt128 = 0.08838834764831845f;
    s[lane]      = a * kInvSqrt128;
    s[lane + 64] = b * kInvSqrt128;
}

/* MODE: 0 = ar_rmsnorm -> bf16, 1 = ar_rmsnorm_quant_fp8 (g=128), 2 = ar_rmsnorm_had_quant_i8g */
template <int MODE>
__global__ void __launch_bounds__(256)
cdna_ar_rmsnorm_kernel(CommPtrs P, uint16_t* __restrict__ x, uint16_t* __restrict__ res,
                       const uint16_t* __restrict__ w, int w_is_f32,
                       void* __restrict__ out0, float* __restrict__ out_scale,
                       uint16_t* __restrict__ out_bf16,
                       int64_t M, int64_t n, int group, float eps, float wadd) {
    __shared__ unsigned int s_seq, s_slot;
    __shared__ float s_red[16];
    __shared__ float s_had[4][128];

    seq_take(P.ctrs, (unsigned int)kMaxBlocks, s_seq, s_slot);
    const unsigned int slot = s_slot;
    const unsigned int b    = blockIdx.x;
    const unsigned int nb   = gridDim.x;
    const unsigned int tid  = threadIdx.x;

    const int64_t rows_per_blk = (M + (int64_t)nb - 1) / (int64_t)nb;
    const int64_t row_beg      = (int64_t)b * rows_per_blk;
    const int64_t row_end      = (row_beg + rows_per_blk < M) ? (row_beg + rows_per_blk) : M;
    const int64_t beg          = row_beg * n;
    const int64_t end          = row_end * n;

    uint16_t* my_stage = (uint16_t*)P.buf[P.rank][slot];
    for (int64_t i = beg + tid; i < end; i += blockDim.x) my_stage[i] = x[i];

    signal_and_wait(P, b, s_seq);

    /* Phase 1: each block reduces its whole rows into x (and adds residual if present). */
    for (int64_t i = beg + tid; i < end; i += blockDim.x) {
        float acc = 0.0f;
        for (int r = 0; r < P.world; ++r) {
            const uint16_t* src = (r == P.rank) ? x : (const uint16_t*)P.buf[r][slot];
            acc += bf16_to_f32(src[i]);
        }
        if (res) {
            acc += bf16_to_f32(res[i]);
            res[i] = f32_to_bf16(acc);
        }
        x[i] = f32_to_bf16(acc);
    }

    __syncthreads();

    const int warp = (int)tid >> 6;
    const int lane = (int)tid & 63;

    for (int64_t r = row_beg; r < row_end; ++r) {
        const uint16_t* xr = (res ? res : x) + r * n;
        float sq = 0.0f;
        for (int64_t c = tid; c < n; c += blockDim.x) {
            const float v = bf16_to_f32(xr[c]);
            sq += v * v;
        }
        const float sum_sq = block_sum<256>(sq, s_red);
        const float rsqrt_v = rsqrtf(sum_sq / (float)n + eps);

        if constexpr (MODE == 0) {
            uint16_t* yr = (uint16_t*)out0 + r * n;
            for (int64_t c = tid; c < n; c += blockDim.x) {
                const float wv = (w_is_f32 ? ((const float*)w)[c] : bf16_to_f32(w[c])) + wadd;
                yr[c] = f32_to_bf16(bf16_to_f32(xr[c]) * rsqrt_v * wv);
            }
        } else if constexpr (MODE == 1) {
            /* FP8 E4M3 per-128 group quantisation: 4 wave64s each handle groups g = warp, warp+4, ... */
            const int n_grp = (int)((n + group - 1) / group);
            uint8_t* qr = (uint8_t*)out0 + r * n;
            float*   sr = out_scale + r * n_grp;
            uint16_t* br = out_bf16 ? (out_bf16 + r * n) : nullptr;
            for (int g = warp; g < n_grp; g += 4) {
                const int64_t c0 = (int64_t)g * group;
                const int64_t rem = n - c0;
                const int cnt = (rem < group) ? (int)rem : group;
                float vals[2] = { 0.0f, 0.0f };
                float amax = 0.0f;
                for (int e = 0; e < 2; ++e) {
                    const int j = lane + e * 64;
                    if (j < cnt) {
                        const int64_t c = c0 + j;
                        const float wv = (w_is_f32 ? ((const float*)w)[c] : bf16_to_f32(w[c])) + wadd;
                        const float yv = bf16_to_f32(xr[c]) * rsqrt_v * wv;
                        vals[e] = yv;
                        amax = fmaxf(amax, fabsf(yv));
                        if (br) br[c] = f32_to_bf16(yv);
                    }
                }
                amax = wave_max(amax);
                const float sc = (amax > 0.0f) ? (amax / 448.0f) : 1.0f;
                const float inv = (amax > 0.0f) ? (448.0f / amax) : 0.0f;
                if (lane == 0) sr[g] = sc;
                for (int e = 0; e < 2; ++e) {
                    const int j = lane + e * 64;
                    if (j < cnt) qr[c0 + j] = f32_to_e4m3(vals[e] * inv);
                }
            }
        } else {
            /* MODE == 2: FWHT-128 + per-group (128 or 256) symmetric INT8 quantisation. */
            const int n_grp = (int)(n / group);
            int8_t*   qr = (int8_t*)out0 + r * n;
            float*    sr = out_scale + r * n_grp;
            uint16_t* br = out_bf16 ? (out_bf16 + r * n) : nullptr;
            const int n_h128 = group / 128; /* 1 or 2 */
            for (int g = warp; g < n_grp; g += 4) {
                float vals[4];
                float amax = 0.0f;
                for (int h = 0; h < n_h128; ++h) {
                    const int64_t c0 = (int64_t)g * group + (int64_t)h * 128;
                    for (int e = 0; e < 2; ++e) {
                        const int64_t c = c0 + lane + e * 64;
                        const float wv = (w_is_f32 ? ((const float*)w)[c] : bf16_to_f32(w[c])) + wadd;
                        const float yv = bf16_to_f32(xr[c]) * rsqrt_v * wv;
                        s_had[warp][lane + e * 64] = yv;
                        if (br) br[c] = f32_to_bf16(yv);
                    }
                    fwht128_wave64(s_had[warp], lane);
                    vals[2 * h + 0] = s_had[warp][lane];
                    vals[2 * h + 1] = s_had[warp][lane + 64];
                    amax = fmaxf(amax, fmaxf(fabsf(vals[2 * h + 0]), fabsf(vals[2 * h + 1])));
                }
                amax = wave_max(amax);
                const float sc  = (amax > 0.0f) ? (amax / 127.0f) : 1.0f;
                const float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
                if (lane == 0) sr[g] = sc;
                for (int h = 0; h < n_h128; ++h) {
                    const int64_t c0 = (int64_t)g * group + (int64_t)h * 128;
                    qr[c0 + lane]      = f32_to_i8_rne(vals[2 * h + 0] * inv);
                    qr[c0 + lane + 64] = f32_to_i8_rne(vals[2 * h + 1] * inv);
                }
            }
        }
    }
}

/* ================================================================== rendezvous / lifecycle */

int cdna_ar_init_common(const RadParam* /*p*/, int /*n_p*/, int rank, int world_size,
                        bool force_host, void** out) {
    if (!out || world_size < 2 || world_size > kMaxWorld || rank < 0 || rank >= world_size)
        return RAD_E_INVAL;

    int dev = 0;
    if (hipGetDevice(&dev) != hipSuccess) return RAD_E_DEVICE;

    std::shared_ptr<CdnaCommGroup> grp;
    {
        std::lock_guard<std::mutex> lk(g_comm_mu);
        auto key = std::make_pair(world_size, force_host ? 1 : 0);
        auto it = g_groups.find(key);
        if (it != g_groups.end()) grp = it->second.lock();
        if (!grp) {
            grp = std::make_shared<CdnaCommGroup>();
            grp->world = world_size;
            grp->use_host = force_host;
            g_groups[key] = grp;
        }
    }

    auto* inst = new (std::nothrow) CdnaCommInst();
    if (!inst) return RAD_E_NOMEM;
    inst->grp   = grp;
    inst->rank  = rank;
    inst->world = world_size;
    inst->dev   = dev;

    if (hipMalloc(&inst->ctrs, (size_t)(2 * kMaxBlocks) * sizeof(unsigned int)) != hipSuccess) {
        delete inst;
        return RAD_E_NOMEM;
    }
    (void)hipMemset(inst->ctrs, 0, (size_t)(2 * kMaxBlocks) * sizeof(unsigned int));

    bool use_host = force_host;
    uint8_t* b0 = nullptr;
    uint8_t* b1 = nullptr;
    unsigned int* fl = nullptr;
    const size_t flag_bytes = (size_t)(kMaxWorld * kMaxBlocks) * sizeof(unsigned int);

    auto alloc_rank_mem = [&](bool host_mode) -> bool {
        if (host_mode) {
            if (hipHostMalloc((void**)&b0, grp->slot_bytes, hipHostMallocCoherent | hipHostMallocMapped) != hipSuccess)
                return false;
            if (hipHostMalloc((void**)&b1, grp->slot_bytes, hipHostMallocCoherent | hipHostMallocMapped) != hipSuccess)
                return false;
            if (hipHostMalloc((void**)&fl, flag_bytes, hipHostMallocCoherent | hipHostMallocMapped) != hipSuccess)
                return false;
            std::memset(fl, 0, flag_bytes);
            return true;
        }
        if (hipExtMallocWithFlags((void**)&b0, grp->slot_bytes, hipDeviceMallocUncached) != hipSuccess &&
            hipMalloc((void**)&b0, grp->slot_bytes) != hipSuccess) return false;
        if (hipExtMallocWithFlags((void**)&b1, grp->slot_bytes, hipDeviceMallocUncached) != hipSuccess &&
            hipMalloc((void**)&b1, grp->slot_bytes) != hipSuccess) return false;
        if (hipExtMallocWithFlags((void**)&fl, flag_bytes, hipDeviceMallocUncached) != hipSuccess &&
            hipMalloc((void**)&fl, flag_bytes) != hipSuccess) return false;
        (void)hipMemset(fl, 0, flag_bytes);
        return true;
    };

    if (!alloc_rank_mem(use_host)) {
        if (!use_host) {
            if (b0) (void)hipFree(b0);
            if (b1) (void)hipFree(b1);
            if (fl) (void)hipFree(fl);
            b0 = b1 = nullptr; fl = nullptr;
            use_host = true;
            if (!alloc_rank_mem(true)) {
                (void)hipFree(inst->ctrs);
                delete inst;
                return RAD_E_NOMEM;
            }
        } else {
            (void)hipFree(inst->ctrs);
            delete inst;
            return RAD_E_NOMEM;
        }
    }

    {
        std::unique_lock<std::mutex> lk(grp->mu);
        grp->ranks[rank].buf[0] = b0;
        grp->ranks[rank].buf[1] = b1;
        grp->ranks[rank].flags  = fl;
        grp->ranks[rank].dev    = dev;
        grp->ranks[rank].host   = use_host;
        grp->joined++;
        grp->refs++;
        if (grp->joined == world_size) {
            grp->cv.notify_all();
        } else {
            const bool ok = grp->cv.wait_for(lk, std::chrono::seconds(30),
                                             [&] { return grp->joined == world_size || grp->failed; });
            if (!ok || grp->failed) {
                grp->failed = true;
                grp->cv.notify_all();
                (void)hipFree(inst->ctrs);
                delete inst;
                return RAD_E_DEVICE;
            }
        }
        for (int r = 0; r < world_size; ++r) {
            inst->peer_buf[r][0] = grp->ranks[r].buf[0];
            inst->peer_buf[r][1] = grp->ranks[r].buf[1];
            inst->peer_flags[r]  = grp->ranks[r].flags;
            if (!grp->ranks[r].host && r != rank && grp->ranks[r].dev != dev) {
                int can = 0;
                if (hipDeviceCanAccessPeer(&can, dev, grp->ranks[r].dev) == hipSuccess && can) {
                    (void)hipDeviceEnablePeerAccess(grp->ranks[r].dev, 0);
                    (void)hipGetLastError();
                }
            }
        }
        inst->my_flags = grp->ranks[rank].flags;
    }

    *out = inst;
    return RAD_OK;
}

}  // namespace

extern "C" int cdna_ar_init(const RadParam* p, int n_p, int rank, int world_size, void** out) {
    return cdna_ar_init_common(p, n_p, rank, world_size, false, out);
}

extern "C" int cdna_ar_host_init(const RadParam* p, int n_p, int rank, int world_size, void** out) {
    return cdna_ar_init_common(p, n_p, rank, world_size, true, out);
}

extern "C" void cdna_ar_fini(void* instance) {
    auto* inst = static_cast<CdnaCommInst*>(instance);
    if (!inst) return;
    if (inst->ctrs) (void)hipFree(inst->ctrs);
    auto grp = inst->grp;
    const int rank = inst->rank;
    delete inst;
    if (!grp) return;
    std::lock_guard<std::mutex> lk(grp->mu);
    auto& rs = grp->ranks[rank];
    if (rs.host) {
        if (rs.buf[0]) (void)hipHostFree(rs.buf[0]);
        if (rs.buf[1]) (void)hipHostFree(rs.buf[1]);
        if (rs.flags)  (void)hipHostFree(rs.flags);
    } else {
        if (rs.buf[0]) (void)hipFree(rs.buf[0]);
        if (rs.buf[1]) (void)hipFree(rs.buf[1]);
        if (rs.flags)  (void)hipFree(rs.flags);
    }
    rs.buf[0] = rs.buf[1] = nullptr;
    rs.flags = nullptr;
    grp->refs--;
}

extern "C" int cdna_rad_all_reduce_bf16(const RadArgs* a, RadStream stream) {
    if (!a || !a->instance || a->n_t < 1) return RAD_E_INVAL;
    auto* inst = static_cast<CdnaCommInst*>(a->instance);
    const RadTensor* x = cdna_opt(a, 0);
    const RadTensor* y = cdna_opt(a, 1);
    if (!x || !x->data) return RAD_E_INVAL;
    if (x->dtype != RAD_BF16) return RAD_E_DTYPE;
    if (y && y->data && y->dtype != RAD_BF16) return RAD_E_DTYPE;

    int64_t n = 1;
    for (int d = 0; d < x->rank; ++d) n *= x->shape[d];
    if (n <= 0) return RAD_OK;
    if ((size_t)n * 2u > inst->grp->slot_bytes) return RAD_E_SHAPE;

    const unsigned int nb = (unsigned int)((n + 4095) / 4096);
    const unsigned int blocks = (nb < 1u) ? 1u : (nb > (unsigned int)kMaxBlocks ? (unsigned int)kMaxBlocks : nb);
    uint16_t* dst = (y && y->data) ? (uint16_t*)y->data : (uint16_t*)x->data;

    cdna_all_reduce_bf16_kernel<<<blocks, 256, 0, (hipStream_t)stream>>>(
        make_ptrs(inst), (const uint16_t*)x->data, dst, n);
    return hipGetLastError() == hipSuccess ? RAD_OK : RAD_E_DEVICE;
}

extern "C" int cdna_rad_all_gather_f32(const RadArgs* a, RadStream stream) {
    if (!a || !a->instance || a->n_t < 2) return RAD_E_INVAL;
    auto* inst = static_cast<CdnaCommInst*>(a->instance);
    const RadTensor* x = cdna_opt(a, 0);
    const RadTensor* y = cdna_opt(a, 1);
    if (!x || !y || !x->data || !y->data) return RAD_E_INVAL;
    if (x->dtype != RAD_F32 && x->dtype != RAD_U32 && x->dtype != RAD_I32) return RAD_E_DTYPE;
    if (y->dtype != x->dtype) return RAD_E_DTYPE;

    int64_t rows = 1, cols = 1;
    if (x->rank >= 2) {
        for (int d = 0; d < x->rank - 1; ++d) rows *= x->shape[d];
        cols = x->shape[x->rank - 1];
    } else if (x->rank == 1) {
        cols = x->shape[0];
    }
    const int64_t total = rows * cols;
    if (total <= 0) return RAD_OK;
    if ((size_t)total * 4u > inst->grp->slot_bytes) return RAD_E_SHAPE;

    const unsigned int nb = (unsigned int)((total + 4095) / 4096);
    const unsigned int blocks = (nb < 1u) ? 1u : (nb > (unsigned int)kMaxBlocks ? (unsigned int)kMaxBlocks : nb);
    cdna_all_gather_u32_kernel<<<blocks, 256, 0, (hipStream_t)stream>>>(
        make_ptrs(inst), (const uint32_t*)x->data, (uint32_t*)y->data, rows, cols);
    return hipGetLastError() == hipSuccess ? RAD_OK : RAD_E_DEVICE;
}

template <int MODE>
static int cdna_ar_rmsnorm_dispatch(const RadArgs* a, RadStream stream) {
    if (!a || !a->instance || a->n_t < 4) return RAD_E_INVAL;
    auto* inst = static_cast<CdnaCommInst*>(a->instance);
    const RadTensor* x   = cdna_opt(a, 0);
    const RadTensor* res = cdna_opt(a, 1);
    const RadTensor* w   = cdna_opt(a, 2);
    const RadTensor* o0  = cdna_opt(a, 3);
    const RadTensor* os  = (MODE > 0) ? cdna_opt(a, 4) : nullptr;
    const RadTensor* ob  = (MODE > 0) ? cdna_opt(a, 5) : nullptr;
    if (!x || !w || !o0 || !x->data || !w->data || !o0->data) return RAD_E_INVAL;
    if (MODE > 0 && (!os || !os->data)) return RAD_E_INVAL;
    if (x->dtype != RAD_BF16) return RAD_E_DTYPE;
    if (res && res->data && res->dtype != RAD_BF16) return RAD_E_DTYPE;
    if (w->dtype != RAD_BF16 && w->dtype != RAD_F32) return RAD_E_DTYPE;

    const int64_t n = cdna_geti_or(a, "n", x->rank >= 2 ? x->shape[x->rank - 1] : 0);
    int64_t M = 1;
    if (x->rank >= 2) {
        for (int d = 0; d < x->rank - 1; ++d) M *= x->shape[d];
    }
    const int group = (int)cdna_geti_or(a, "group", 128);
    const float eps  = (float)cdna_getf_or(a, "eps", 1e-6);
    const float wadd = (float)cdna_getf_or(a, "wadd", 0.0);
    if (M <= 0 || n <= 0) return RAD_OK;
    if ((size_t)(M * n) * 2u > inst->grp->slot_bytes) return RAD_E_SHAPE;

    /* Assign whole rows per block so each block reduces & normalizes its own rows independently. */
    const unsigned int blocks = (unsigned int)((M < kMaxBlocks) ? M : kMaxBlocks);
    cdna_ar_rmsnorm_kernel<MODE><<<blocks, 256, 0, (hipStream_t)stream>>>(
        make_ptrs(inst), (uint16_t*)x->data, (res && res->data) ? (uint16_t*)res->data : nullptr,
        (const uint16_t*)w->data, (w->dtype == RAD_F32) ? 1 : 0,
        o0->data, os ? (float*)os->data : nullptr,
        (ob && ob->data) ? (uint16_t*)ob->data : nullptr,
        M, n, group, eps, wadd);
    return hipGetLastError() == hipSuccess ? RAD_OK : RAD_E_DEVICE;
}

extern "C" int cdna_rad_ar_rmsnorm(const RadArgs* a, RadStream stream) {
    return cdna_ar_rmsnorm_dispatch<0>(a, stream);
}

extern "C" int cdna_rad_ar_rmsnorm_quant_fp8(const RadArgs* a, RadStream stream) {
    return cdna_ar_rmsnorm_dispatch<1>(a, stream);
}

extern "C" int cdna_rad_ar_rmsnorm_had_quant_i8g(const RadArgs* a, RadStream stream) {
    return cdna_ar_rmsnorm_dispatch<2>(a, stream);
}
