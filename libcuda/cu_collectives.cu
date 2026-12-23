// SPDX-License-Identifier: Apache-2.0
/* cu_collectives.cu -- Native NVIDIA multi-GPU collectives for libcuda (Pascal sm_60 -> Blackwell sm_120).
 *
 * Implements:
 *   - all_reduce                (world_size 2..8, bf16/f16/f32, exact ascending-rank one-shot &
 *                                two-shot reduce-scatter + 1-hop direct-gather, ti8 compressed wire
 *                                when exact=0, overlap-aware narrow grid, automatic multi-windowing)
 *   - all_gather                (world_size 2..8, bf16/f16/f32/i32/u32, flat & row-interleaved,
 *                                optional dlopen("libnccl.so.2") fast-path for huge non-graph flat)
 *   - ar_rmsnorm                (world_size 2..8, fused exact AR + [residual] + RMSNorm -> bf16)
 *   - ar_sandwich_rmsnorm       (world_size 2..8, fused exact AR + [post-norm + residual + scalar] + RMSNorm)
 *   - ar_rmsnorm_quant_fp8      (world_size 2..8, fused exact AR + [residual] + RMSNorm + E4M3 g128)
 *   - ar_rmsnorm_post_quant_fp8 (world_size 2..8, fused exact AR + post-norm + residual + RMSNorm + E4M3 g128)
 *   - ar_rmsnorm_had_quant_i8g  (world_size 2..8, fused exact AR + [residual] + RMSNorm + FWHT128 + i8 g128/g256)
 *   - ar_rmsnorm_quant_i8g      (world_size 2..8, fused exact AR + [post-norm + residual + scalar] + RMSNorm + i8 g128)
 *
 * Transport modes (selected automatically by device.p2p):
 *   - P2P direct VRAM (`device.p2p == 1`): direct GPU-to-GPU writes over NVLink / PCIe P2P.
 *   - Pinned coherent host mailbox (`device.p2p == 0`, `_host` twin): portable mapped pinned host
 *     buffers (`cudaHostAllocPortable | cudaHostAllocMapped`) accessible coherently by all GPUs.
 *
 * Graph-capture safety:
 *   - Device-resident per-block sequence counters + double-buffered parity slots (zero host touch
 *     on replay -> 100% CUDA Graph capture/replay safe).
 *   - Buffer zeroing uses `cuda_sync_memset_safe` (private non-blocking stream) so init never
 *     aborts an active CUDA Graph capture on a sibling worker thread.
 */
#include "cu_args.h"
#include "cu_common.h"
#include "cu_nccl.h"
#include "cu_plugin.h"
#include "../core/device/split_gpu_guard.h"

#include <cuda_runtime.h>
#include <algorithm>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <memory>
#include <mutex>
#include <new>
#include <vector>

namespace {

using namespace cu;

constexpr int kMaxRanks    = 8;
constexpr int kMaxBlocks   = 64;
constexpr int kDefaultBlk  = 32;
constexpr int kOverlapBlk  = 8;
constexpr int kArThreads   = 256;
constexpr int kNormThreads = 512;  /* 16 warps per block for fused AR + RMSNorm + quant */

/* Cap per-slot mailbox capacity at 16 MiB (1M 16-byte words) so 8-rank double-buffered scratch
 * stays bounded while arbitrarily large prefills stream seamlessly in multi-window launches. */
constexpr int64_t kMaxSlotBytes = 16ll * 1024ll * 1024ll;
constexpr int64_t kTwoShotMinElems = 131072ll;
constexpr size_t  kNcclMinBytes    = 1024ull * 1024ull;

/* ================================================================== device memory ordering */

__device__ __forceinline__ void sys_store_release_u32(uint32_t* p, uint32_t v) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    asm volatile("st.release.sys.global.u32 [%0], %1;" :: "l"(p), "r"(v) : "memory");
#else
    __threadfence_system();
    atomicExch_system(p, v);
#endif
}

__device__ __forceinline__ uint32_t sys_load_acquire_u32(const uint32_t* p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    uint32_t v;
    asm volatile("ld.acquire.sys.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
    return v;
#else
    uint32_t v = atomicAdd_system(const_cast<uint32_t*>(p), 0u);
    __threadfence_system();
    return v;
#endif
}

/* Cache-volatile 16B load (bypasses local L1 so reused parity slots always see coherent peer writes). */
__device__ __forceinline__ int4 ld_cv_i4(const int4* p) {
    uint32_t x, y, z, w;
    asm volatile("ld.global.cv.v4.u32 {%0, %1, %2, %3}, [%4];"
                 : "=r"(x), "=r"(y), "=r"(z), "=r"(w)
                 : "l"(p)
                 : "memory");
    return make_int4((int)x, (int)y, (int)z, (int)w);
}

/* Write-through 16B store (pushes straight through L1 toward L2/NVLink/PCIe). */
__device__ __forceinline__ void st_wt_i4(int4* p, int4 v) {
    asm volatile("st.global.wt.v4.u32 [%0], {%1, %2, %3, %4};"
                 :: "l"(p), "r"((uint32_t)v.x), "r"((uint32_t)v.y),
                    "r"((uint32_t)v.z), "r"((uint32_t)v.w)
                 : "memory");
}

__device__ __forceinline__ void spin_pause() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    __nanosleep(64);
#endif
}

/* Device-resident per-block sequence counter + parity (CUDA Graph replay safe). */
__device__ __forceinline__ void seq_take(uint32_t* seq_ctrs, int b, uint32_t step,
                                         uint32_t& s_seq, uint32_t& s_parity) {
    if (threadIdx.x == 0) {
        const uint32_t prev = seq_ctrs[b];
        const uint32_t next = prev + step;
        seq_ctrs[b] = next;
        s_seq    = prev + 1u;
        s_parity = prev & 1u;
    }
    __syncthreads();
}

/* Per-rank pointer table passed by value to device kernels (fits in constant/param memory). */
struct CuPeerTable {
    int4*     scratch[kMaxRanks];
    uint32_t* flags[kMaxRanks];
};

/* System-scope per-block handshake with all peers.
 * Flags layout per rank: flags[b * kMaxRanks + src_rank]. */
__device__ __forceinline__ void block_handshake(const CuPeerTable& pt, int rank, int world,
                                                int b, uint32_t flag_val) {
    /* Every thread must fence its own prior P2P/host writes to system scope before CTA sync so
     * thread 0's release flag cannot overtake in-flight stores from sibling warps. */
    __threadfence_system();
    __syncthreads();
    if (threadIdx.x == 0) {
        const int base = b * kMaxRanks;
        for (int step = 1; step < world; ++step) {
            const int dst = (rank + step) % world;
            sys_store_release_u32(pt.flags[dst] + base + rank, flag_val);
        }
        uint32_t* my_f = pt.flags[rank] + base;
        for (int step = 1; step < world; ++step) {
            const int src = (rank + step) % world;
            while (sys_load_acquire_u32(my_f + src) < flag_val) {
                spin_pause();
            }
        }
    }
    __syncthreads();
}

/* Early link-gate release: the last block in the grid to finish its final handshake decrements
 * the card's link_gate word so yielding DMA copies resume while local VRAM reduction/epilogue runs. */
__device__ __forceinline__ void link_landed(uint64_t* gate, uint32_t* gate_ctr, uint32_t nb) {
    if (!gate || !gate_ctr) return;
    if (threadIdx.x == 0) {
        const uint32_t done = atomicAdd(gate_ctr, 1u) + 1u;
        if (done == nb) {
            *gate_ctr = 0u;
            __threadfence_system();
            atomicAdd_system(reinterpret_cast<unsigned long long*>(gate),
                             (unsigned long long)-1ll);
        }
    }
}

/* ================================================================== element helpers */

template <int DTYPE>
__device__ __forceinline__ float elem_to_f32(uint32_t raw);

template <> __device__ __forceinline__ float elem_to_f32<0>(uint32_t raw) {
    return bf16_to_f32((uint16_t)raw);
}
template <> __device__ __forceinline__ float elem_to_f32<1>(uint32_t raw) {
    return f16_to_f32((uint16_t)raw);
}

template <int DTYPE>
__device__ __forceinline__ uint32_t f32_to_elem(float f);

template <> __device__ __forceinline__ uint32_t f32_to_elem<0>(float f) {
    return (uint32_t)f32_to_bf16(f);
}
template <> __device__ __forceinline__ uint32_t f32_to_elem<1>(float f) {
    return (uint32_t)f32_to_f16(f);
}

/* Ascending-rank-order FP32 reduction of one 16-byte word across `world` ranks. */
template <int DTYPE>
__device__ __forceinline__ int4 vsum_i4(const int4* const* src, int rank, int world,
                                        int64_t idx_local, int64_t idx_slot) {
    if constexpr (DTYPE == 2) {
        float acc[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
        for (int r = 0; r < world; ++r) {
            const int4 v = (r == rank) ? src[r][idx_local] : ld_cv_i4(src[r] + idx_slot);
            acc[0] += __int_as_float(v.x);
            acc[1] += __int_as_float(v.y);
            acc[2] += __int_as_float(v.z);
            acc[3] += __int_as_float(v.w);
        }
        return make_int4(__float_as_int(acc[0]), __float_as_int(acc[1]),
                         __float_as_int(acc[2]), __float_as_int(acc[3]));
    } else {
        float acc[8] = { 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f };
        for (int r = 0; r < world; ++r) {
            const int4 v = (r == rank) ? src[r][idx_local] : ld_cv_i4(src[r] + idx_slot);
            const uint32_t u[4] = { (uint32_t)v.x, (uint32_t)v.y, (uint32_t)v.z, (uint32_t)v.w };
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                acc[2 * j + 0] += elem_to_f32<DTYPE>(u[j] & 0xffffu);
                acc[2 * j + 1] += elem_to_f32<DTYPE>(u[j] >> 16);
            }
        }
        uint32_t o[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            o[j] = f32_to_elem<DTYPE>(acc[2 * j + 0]) |
                   (f32_to_elem<DTYPE>(acc[2 * j + 1]) << 16);
        }
        return make_int4((int)o[0], (int)o[1], (int)o[2], (int)o[3]);
    }
}

/* ================================================================== 1. One-shot exact all_reduce */

template <int DTYPE>
__global__ __launch_bounds__(kArThreads) void cu_ar_oneshot_exact_kernel(
    const uint8_t* __restrict__ in_bytes, uint8_t* __restrict__ out_bytes,
    CuPeerTable pt, uint32_t* __restrict__ seq_ctrs,
    int64_t numel, int64_t slot16, int rank, int world,
    uint64_t* gate, uint32_t* gate_ctr) {
    constexpr int kElemBytes = (DTYPE == 2) ? 4 : 2;
    constexpr int kPerWord   = 16 / kElemBytes;
    const int64_t full_words = numel / kPerWord;
    const int64_t total_words = (numel + kPerWord - 1) / kPerWord;
    const int b = (int)blockIdx.x, nb = (int)gridDim.x;
    const int tid = (int)threadIdx.x, nt = (int)blockDim.x;

    __shared__ uint32_t s_seq, s_parity;
    seq_take(seq_ctrs, b, 1u, s_seq, s_parity);
    const uint32_t flag_val = 2u * s_seq;
    const int64_t slot_off_me = ((int64_t)s_parity * world + rank) * slot16;

    const int64_t w = (total_words + nb - 1) / nb;
    const int64_t start = (int64_t)b * w;
    const int64_t end   = (start + w < total_words) ? (start + w) : total_words;

    const int4* in4 = reinterpret_cast<const int4*>(in_bytes);
    int4*       out4 = reinterpret_cast<int4*>(out_bytes);

    /* Push local slice to every peer's (parity, my_rank) slot in ring-staggered order. */
    for (int64_t k = start + tid; k < end; k += nt) {
        int4 v{};
        if (k < full_words) {
            v = in4[k];
        } else {
            uint8_t tmp[16] = { 0 };
            const int64_t rem = (numel - k * kPerWord) * kElemBytes;
            const uint8_t* sp = in_bytes + k * 16;
            for (int64_t i = 0; i < rem; ++i) tmp[i] = sp[i];
            std::memcpy(&v, tmp, 16);
        }
        for (int step = 1; step < world; ++step) {
            const int dst = (rank + step) % world;
            st_wt_i4(pt.scratch[dst] + slot_off_me + k, v);
        }
    }

    block_handshake(pt, rank, world, b, flag_val);
    link_landed(gate, gate_ctr, (uint32_t)nb);

    /* Reduce in strictly ascending rank order 0 .. world-1. */
    const int4* src[kMaxRanks];
    for (int r = 0; r < world; ++r) {
        src[r] = (r == rank) ? in4 : (pt.scratch[rank] + ((int64_t)s_parity * world + r) * slot16);
    }

    for (int64_t k = start + tid; k < end; k += nt) {
        if (k < full_words) {
            out4[k] = vsum_i4<DTYPE>(src, rank, world, k, k);
        } else {
            /* Tail partial word (numel not a multiple of kPerWord). */
            const int rem_elems = (int)(numel - k * kPerWord);
            float acc[8] = { 0 };
            for (int r = 0; r < world; ++r) {
                int4 v{};
                if (r == rank) {
                    uint8_t tmp[16] = { 0 };
                    const uint8_t* sp = in_bytes + k * 16;
                    for (int i = 0; i < rem_elems * kElemBytes; ++i) tmp[i] = sp[i];
                    std::memcpy(&v, tmp, 16);
                } else {
                    v = ld_cv_i4(src[r] + k);
                }
                if constexpr (DTYPE == 2) {
                    const uint32_t u[4] = { (uint32_t)v.x, (uint32_t)v.y, (uint32_t)v.z, (uint32_t)v.w };
                    for (int j = 0; j < rem_elems; ++j) acc[j] += __uint_as_float(u[j]);
                } else {
                    uint16_t h[8];
                    std::memcpy(h, &v, 16);
                    for (int j = 0; j < rem_elems; ++j) acc[j] += elem_to_f32<DTYPE>(h[j]);
                }
            }
            if constexpr (DTYPE == 2) {
                float* op = reinterpret_cast<float*>(out_bytes + k * 16);
                for (int j = 0; j < rem_elems; ++j) op[j] = acc[j];
            } else {
                uint16_t* op = reinterpret_cast<uint16_t*>(out_bytes + k * 16);
                for (int j = 0; j < rem_elems; ++j) op[j] = (uint16_t)f32_to_elem<DTYPE>(acc[j]);
            }
        }
    }
}

/* ================================================================== 2. Two-shot exact all_reduce
 *
 * Phase 1 (reduce-scatter): rank r pushes shard `owner` into `owner`'s region A [0, sh_max),
 *   handshakes with flag `2*s - 1`, reduces own shard in strictly ascending rank order FP32.
 * Phase 2 (1-hop direct-gather, Strata plan_direct_gather_ring schedule): rank r writes its
 *   reduced shard to local out + every peer `(r + step) % W`'s region B [sh_max, 2*sh_max),
 *   handshakes with flag `2*s`, and copies peers' reduced shards from region B into out.
 * Total link traffic per rank: 2*(W-1)/W * N bytes (vs (W-1)*N for one-shot). */
template <int DTYPE>
__global__ __launch_bounds__(kArThreads) void cu_ar_twoshot_exact_kernel(
    const int4* __restrict__ in4, int4* __restrict__ out4,
    CuPeerTable pt, uint32_t* __restrict__ seq_ctrs,
    int64_t n16, int64_t slot16, int rank, int world,
    uint64_t* gate, uint32_t* gate_ctr) {
    const int b = (int)blockIdx.x, nb = (int)gridDim.x;
    const int tid = (int)threadIdx.x, nt = (int)blockDim.x;

    __shared__ uint32_t s_seq, s_parity;
    seq_take(seq_ctrs, b, 1u, s_seq, s_parity);
    const uint32_t f1 = 2u * s_seq - 1u;
    const uint32_t f2 = 2u * s_seq;
    const int64_t base_me = ((int64_t)s_parity * world + rank) * slot16;

    /* Shard partition across `world` ranks: first (n16 % world) ranks take ceil(n16/world). */
    const int64_t q = n16 / world;
    const int64_t rem = n16 % world;
    auto sh_off = [&](int r) -> int64_t {
        return (int64_t)r * q + ((r < rem) ? (int64_t)r : rem);
    };
    auto sh_len = [&](int r) -> int64_t {
        return q + ((r < rem) ? 1 : 0);
    };
    const int64_t sh_max = q + (rem > 0 ? 1 : 0);

    const int64_t w = (sh_max + nb - 1) / nb;
    const int64_t w0 = (int64_t)b * w;
    const int64_t w1 = (w0 + w < sh_max) ? (w0 + w) : sh_max;

    /* Phase 1: push my contribution for each peer's shard -> owner's region A. */
    for (int step = 1; step < world; ++step) {
        const int owner = (rank + step) % world;
        const int64_t o_off = sh_off(owner);
        const int64_t o_len = sh_len(owner);
        const int64_t lim = (w1 < o_len) ? w1 : o_len;
        int4* dst = pt.scratch[owner] + base_me;
        for (int64_t k = w0 + tid; k < lim; k += nt) {
            st_wt_i4(dst + k, in4[o_off + k]);
        }
    }

    block_handshake(pt, rank, world, b, f1);

    /* Phase 2 fused reduce + 1-hop direct-gather push to region B (+sh_max). */
    const int64_t my_off = sh_off(rank);
    const int64_t my_len = sh_len(rank);
    const int64_t my_lim = (w1 < my_len) ? w1 : my_len;

    const int4* src[kMaxRanks];
    for (int r = 0; r < world; ++r) {
        src[r] = (r == rank) ? (in4 + my_off)
                             : (pt.scratch[rank] + ((int64_t)s_parity * world + r) * slot16);
    }

    for (int64_t k = w0 + tid; k < my_lim; k += nt) {
        const int4 reduced = vsum_i4<DTYPE>(src, rank, world, k, k);
        out4[my_off + k] = reduced;
        for (int step = 1; step < world; ++step) {
            const int dst = (rank + step) % world;
            st_wt_i4(pt.scratch[dst] + base_me + sh_max + k, reduced);
        }
    }

    block_handshake(pt, rank, world, b, f2);
    link_landed(gate, gate_ctr, (uint32_t)nb);

    /* Assemble peers' reduced shards from our region B. */
    for (int step = 1; step < world; ++step) {
        const int owner = (rank + step) % world;
        const int64_t o_off = sh_off(owner);
        const int64_t o_len = sh_len(owner);
        const int64_t lim = (w1 < o_len) ? w1 : o_len;
        const int4* reg_b = pt.scratch[rank] + ((int64_t)s_parity * world + owner) * slot16 + sh_max;
        for (int64_t k = w0 + tid; k < lim; k += nt) {
            out4[o_off + k] = ld_cv_i4(reg_b + k);
        }
    }
}

/* ================================================================== 3. Compressed ti8 all_reduce
 *
 * Per-32-element block symmetric int8 + FP16 scale wire packet (36 bytes padded to 48 bytes ->
 * 3x int4 = 48 B? Better: pack 32 int8 (32 B) + 1 f16 scale (2 B) -> 2 blocks = 64 elems in
 * 4 x int4 (64 B) + 1 x uint32 (two f16 scales) = 68 bytes vs 128 bytes raw BF16 = 1.88x PCIe
 * bandwidth compression! Layout: per 32-element group, store 32 int8 codes in slot_q and fp16
 * scale in slot_s (separated regions in the same slot -> 100% 16B aligned int4 loads/stores!). */
__global__ __launch_bounds__(kArThreads) void cu_ar_oneshot_ti8_bf16_kernel(
    const uint16_t* __restrict__ in_bf16, uint16_t* __restrict__ out_bf16,
    CuPeerTable pt, uint32_t* __restrict__ seq_ctrs,
    int64_t numel, int64_t slot16, int rank, int world,
    uint64_t* gate, uint32_t* gate_ctr) {
    /* Each group is 32 BF16 values -> 2 int4 words of int8 codes + 2 bytes of fp16 scale.
     * In a slot of `slot16` 16-byte words:
     *   codes region:  [0, n_grp * 2) int4 words (32 bytes per group)
     *   scales region: starts at `scale_off16 = n_grp * 2`, packed as uint16_t fp16 scales. */
    const int64_t n_grp = numel >> 5;
    const int64_t scale_off16 = n_grp * 2;
    const int b = (int)blockIdx.x, nb = (int)gridDim.x;
    const int tid = (int)threadIdx.x, nt = (int)blockDim.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int nwarps = nt >> 5;

    __shared__ uint32_t s_seq, s_parity;
    seq_take(seq_ctrs, b, 1u, s_seq, s_parity);
    const uint32_t flag_val = 2u * s_seq;
    const int64_t base_me = ((int64_t)s_parity * world + rank) * slot16;

    const int64_t g_per_blk = (n_grp + nb - 1) / nb;
    const int64_t g0 = (int64_t)b * g_per_blk;
    const int64_t g1 = (g0 + g_per_blk < n_grp) ? (g0 + g_per_blk) : n_grp;

    /* Compress each 32-element group (1 warp per group -> 1 element per lane) and push. */
    for (int64_t g = g0 + warp; g < g1; g += nwarps) {
        const float x = bf16_to_f32(in_bf16[g * 32 + lane]);
        const float amax = wave_max(fabsf(x));
        const float sc = amax > 0.0f ? (amax * (1.0f / 127.0f)) : 0.0f;
        const uint16_t sc_h = f32_to_f16(sc);
        const float sc_q = f16_to_f32(sc_h);
        const float inv = sc_q > 0.0f ? (1.0f / sc_q) : 0.0f;
        int qi = (int)rintf(fminf(fmaxf(x * inv, -127.0f), 127.0f));
        const uint8_t qb = (uint8_t)(int8_t)qi;

        /* Gather 4 lanes into 1 uint32 via warp shuffle, then lanes 0..7 hold 8 uint32s = 2 int4s. */
        const uint32_t b0 = __shfl_sync(0xffffffffu, (uint32_t)qb, (lane & 7) * 4 + 0);
        const uint32_t b1 = __shfl_sync(0xffffffffu, (uint32_t)qb, (lane & 7) * 4 + 1);
        const uint32_t b2 = __shfl_sync(0xffffffffu, (uint32_t)qb, (lane & 7) * 4 + 2);
        const uint32_t b3 = __shfl_sync(0xffffffffu, (uint32_t)qb, (lane & 7) * 4 + 3);
        const uint32_t pk = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
        const uint32_t w0 = __shfl_sync(0xffffffffu, pk, 0);
        const uint32_t w1 = __shfl_sync(0xffffffffu, pk, 1);
        const uint32_t w2 = __shfl_sync(0xffffffffu, pk, 2);
        const uint32_t w3 = __shfl_sync(0xffffffffu, pk, 3);
        const uint32_t w4 = __shfl_sync(0xffffffffu, pk, 4);
        const uint32_t w5 = __shfl_sync(0xffffffffu, pk, 5);
        const uint32_t w6 = __shfl_sync(0xffffffffu, pk, 6);
        const uint32_t w7 = __shfl_sync(0xffffffffu, pk, 7);

        if (lane == 0) {
            const int4 c0 = make_int4((int)w0, (int)w1, (int)w2, (int)w3);
            const int4 c1 = make_int4((int)w4, (int)w5, (int)w6, (int)w7);
            for (int step = 1; step < world; ++step) {
                const int dst = (rank + step) % world;
                int4* ds = pt.scratch[dst] + base_me;
                st_wt_i4(ds + g * 2 + 0, c0);
                st_wt_i4(ds + g * 2 + 1, c1);
                uint16_t* dsc = reinterpret_cast<uint16_t*>(ds + scale_off16);
                dsc[g] = sc_h;
            }
        }
    }

    block_handshake(pt, rank, world, b, flag_val);
    link_landed(gate, gate_ctr, (uint32_t)nb);

    /* Decompress and sum in strictly ascending rank order (using our own quantized decode so
     * every rank produces bit-identical output!). */
    for (int64_t g = g0 + warp; g < g1; g += nwarps) {
        float acc = 0.0f;
        for (int r = 0; r < world; ++r) {
            if (r == rank) {
                const float x = bf16_to_f32(in_bf16[g * 32 + lane]);
                const float amax = wave_max(fabsf(x));
                const float sc_q = f16_to_f32(f32_to_f16(amax > 0.0f ? (amax * (1.0f / 127.0f)) : 0.0f));
                const float inv = sc_q > 0.0f ? (1.0f / sc_q) : 0.0f;
                const int qi = (int)rintf(fminf(fmaxf(x * inv, -127.0f), 127.0f));
                acc += (float)qi * sc_q;
            } else {
                const int4* rs = pt.scratch[rank] + ((int64_t)s_parity * world + r) * slot16;
                const int4 c = ld_cv_i4(rs + g * 2 + (lane >> 4));
                const uint32_t u[4] = { (uint32_t)c.x, (uint32_t)c.y, (uint32_t)c.z, (uint32_t)c.w };
                const int sub = lane & 15;
                const int8_t qi = (int8_t)((u[sub >> 2] >> ((sub & 3) * 8)) & 0xffu);
                const uint16_t* rsc = reinterpret_cast<const uint16_t*>(rs + scale_off16);
                const float sc_q = f16_to_f32(rsc[g]);
                acc += (float)qi * sc_q;
            }
        }
        out_bf16[g * 32 + lane] = f32_to_bf16(acc);
    }
}

/* Two-shot compressed ti8 all-reduce (world_size >= 3):
 * Phase 1: compress each peer's shard (32-elem groups -> 32 int8 codes + 1 f16 scale) and push to
 *          owner's region A -> handshake 2*s-1.
 * Phase 2: owner decompresses & reduces its shard in ascending rank order FP32, re-compresses into
 *          ti8 and 1-hop direct-gathers to every peer's region B while writing its own decoded
 *          bf16 locally -> handshake 2*s -> peers decompress from region B.
 * Total link bytes/rank: 2*(W-1)/W * N / 1.88 (up to 2.5x PCIe bandwidth savings on 4-8 GPUs) and
 * 100% bit-identical across all ranks! */
__device__ __forceinline__ void ti8_encode_push_group(
    float x, int lane, int64_t dst_g, int64_t scale_off16,
    int4* dst_slot, uint16_t* out_sc_h, int* out_qi) {
    const float amax = wave_max(fabsf(x));
    const float sc = amax > 0.0f ? (amax * (1.0f / 127.0f)) : 0.0f;
    const uint16_t sc_h = f32_to_f16(sc);
    const float sc_q = f16_to_f32(sc_h);
    const float inv = sc_q > 0.0f ? (1.0f / sc_q) : 0.0f;
    const int qi = (int)rintf(fminf(fmaxf(x * inv, -127.0f), 127.0f));
    if (out_sc_h) *out_sc_h = sc_h;
    if (out_qi)   *out_qi   = qi;

    const uint8_t qb = (uint8_t)(int8_t)qi;
    const uint32_t b0 = __shfl_sync(0xffffffffu, (uint32_t)qb, (lane & 7) * 4 + 0);
    const uint32_t b1 = __shfl_sync(0xffffffffu, (uint32_t)qb, (lane & 7) * 4 + 1);
    const uint32_t b2 = __shfl_sync(0xffffffffu, (uint32_t)qb, (lane & 7) * 4 + 2);
    const uint32_t b3 = __shfl_sync(0xffffffffu, (uint32_t)qb, (lane & 7) * 4 + 3);
    const uint32_t pk = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
    const uint32_t w0 = __shfl_sync(0xffffffffu, pk, 0);
    const uint32_t w1 = __shfl_sync(0xffffffffu, pk, 1);
    const uint32_t w2 = __shfl_sync(0xffffffffu, pk, 2);
    const uint32_t w3 = __shfl_sync(0xffffffffu, pk, 3);
    const uint32_t w4 = __shfl_sync(0xffffffffu, pk, 4);
    const uint32_t w5 = __shfl_sync(0xffffffffu, pk, 5);
    const uint32_t w6 = __shfl_sync(0xffffffffu, pk, 6);
    const uint32_t w7 = __shfl_sync(0xffffffffu, pk, 7);
    if (lane == 0 && dst_slot) {
        st_wt_i4(dst_slot + dst_g * 2 + 0, make_int4((int)w0, (int)w1, (int)w2, (int)w3));
        st_wt_i4(dst_slot + dst_g * 2 + 1, make_int4((int)w4, (int)w5, (int)w6, (int)w7));
        reinterpret_cast<uint16_t*>(dst_slot + scale_off16)[dst_g] = sc_h;
    }
}

__device__ __forceinline__ float ti8_decode_elem(const int4* slot, int64_t g,
                                                 int64_t scale_off16, int lane) {
    const int4 c = ld_cv_i4(slot + g * 2 + (lane >> 4));
    const uint32_t u[4] = { (uint32_t)c.x, (uint32_t)c.y, (uint32_t)c.z, (uint32_t)c.w };
    const int sub = lane & 15;
    const int8_t qi = (int8_t)((u[sub >> 2] >> ((sub & 3) * 8)) & 0xffu);
    const float sc_q = f16_to_f32(reinterpret_cast<const uint16_t*>(slot + scale_off16)[g]);
    return (float)qi * sc_q;
}

__global__ __launch_bounds__(kArThreads) void cu_ar_twoshot_ti8_bf16_kernel(
    const uint16_t* __restrict__ in_bf16, uint16_t* __restrict__ out_bf16,
    CuPeerTable pt, uint32_t* __restrict__ seq_ctrs,
    int64_t numel, int64_t slot16, int rank, int world,
    uint64_t* gate, uint32_t* gate_ctr) {
    const int64_t n_grp = numel >> 5;
    const int64_t q = n_grp / world;
    const int64_t rem = n_grp % world;
    auto sh_off = [&](int r) -> int64_t { return (int64_t)r * q + ((r < rem) ? (int64_t)r : rem); };
    auto sh_len = [&](int r) -> int64_t { return q + ((r < rem) ? 1 : 0); };
    const int64_t sh_max = q + (rem > 0 ? 1 : 0);
    /* Each half-slot (region A or B) stores sh_max*2 int4 code words + ceil(sh_max*2/16) scale words. */
    const int64_t scale_off16 = sh_max * 2;
    const int64_t reg_stride16 = scale_off16 + ((sh_max * 2 + 15) >> 4);

    const int b = (int)blockIdx.x, nb = (int)gridDim.x;
    const int tid = (int)threadIdx.x, nt = (int)blockDim.x;
    const int lane = tid & 31, warp = tid >> 5, nwarps = nt >> 5;

    __shared__ uint32_t s_seq, s_parity;
    seq_take(seq_ctrs, b, 1u, s_seq, s_parity);
    const uint32_t f1 = 2u * s_seq - 1u;
    const uint32_t f2 = 2u * s_seq;
    const int64_t base_me = ((int64_t)s_parity * world + rank) * slot16;

    const int64_t g_per_blk = (sh_max + nb - 1) / nb;
    const int64_t g0 = (int64_t)b * g_per_blk;
    const int64_t g1 = (g0 + g_per_blk < sh_max) ? (g0 + g_per_blk) : sh_max;

    /* Phase 1: push compressed shard `owner` into owner's region A. */
    for (int step = 1; step < world; ++step) {
        const int owner = (rank + step) % world;
        const int64_t o_off = sh_off(owner);
        const int64_t o_len = sh_len(owner);
        const int64_t lim = (g1 < o_len) ? g1 : o_len;
        int4* dst = pt.scratch[owner] + base_me;
        for (int64_t g = g0 + warp; g < lim; g += nwarps) {
            const float x = bf16_to_f32(in_bf16[(o_off + g) * 32 + lane]);
            ti8_encode_push_group(x, lane, g, scale_off16, dst, nullptr, nullptr);
        }
    }

    block_handshake(pt, rank, world, b, f1);

    /* Phase 2: reduce own shard in ascending rank order, re-encode ti8 & 1-hop direct-gather to region B. */
    const int64_t my_off = sh_off(rank);
    const int64_t my_len = sh_len(rank);
    const int64_t my_lim = (g1 < my_len) ? g1 : my_len;
    for (int64_t g = g0 + warp; g < my_lim; g += nwarps) {
        float acc = 0.0f;
        for (int r = 0; r < world; ++r) {
            if (r == rank) {
                const float x = bf16_to_f32(in_bf16[(my_off + g) * 32 + lane]);
                uint16_t sc_h = 0;
                int qi = 0;
                ti8_encode_push_group(x, lane, 0, 0, nullptr, &sc_h, &qi);
                acc += (float)qi * f16_to_f32(sc_h);
            } else {
                const int4* rs = pt.scratch[rank] + ((int64_t)s_parity * world + r) * slot16;
                acc += ti8_decode_elem(rs, g, scale_off16, lane);
            }
        }
        /* Re-quantize reduced sum identically for all ranks (including self!) so outputs match bit-for-bit. */
        uint16_t rsc_h = 0;
        int rqi = 0;
        ti8_encode_push_group(acc, lane, 0, 0, nullptr, &rsc_h, &rqi);
        out_bf16[(my_off + g) * 32 + lane] = f32_to_bf16((float)rqi * f16_to_f32(rsc_h));

        const uint8_t qb = (uint8_t)(int8_t)rqi;
        const uint32_t b0 = __shfl_sync(0xffffffffu, (uint32_t)qb, (lane & 7) * 4 + 0);
        const uint32_t b1 = __shfl_sync(0xffffffffu, (uint32_t)qb, (lane & 7) * 4 + 1);
        const uint32_t b2 = __shfl_sync(0xffffffffu, (uint32_t)qb, (lane & 7) * 4 + 2);
        const uint32_t b3 = __shfl_sync(0xffffffffu, (uint32_t)qb, (lane & 7) * 4 + 3);
        const uint32_t pk = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
        const uint32_t w0 = __shfl_sync(0xffffffffu, pk, 0);
        const uint32_t w1 = __shfl_sync(0xffffffffu, pk, 1);
        const uint32_t w2 = __shfl_sync(0xffffffffu, pk, 2);
        const uint32_t w3 = __shfl_sync(0xffffffffu, pk, 3);
        const uint32_t w4 = __shfl_sync(0xffffffffu, pk, 4);
        const uint32_t w5 = __shfl_sync(0xffffffffu, pk, 5);
        const uint32_t w6 = __shfl_sync(0xffffffffu, pk, 6);
        const uint32_t w7 = __shfl_sync(0xffffffffu, pk, 7);
        if (lane == 0) {
            const int4 c0 = make_int4((int)w0, (int)w1, (int)w2, (int)w3);
            const int4 c1 = make_int4((int)w4, (int)w5, (int)w6, (int)w7);
            for (int step = 1; step < world; ++step) {
                const int dst = (rank + step) % world;
                int4* ds = pt.scratch[dst] + base_me + reg_stride16;
                st_wt_i4(ds + g * 2 + 0, c0);
                st_wt_i4(ds + g * 2 + 1, c1);
                reinterpret_cast<uint16_t*>(ds + scale_off16)[g] = rsc_h;
            }
        }
    }

    block_handshake(pt, rank, world, b, f2);
    link_landed(gate, gate_ctr, (uint32_t)nb);

    /* Assemble peers' reduced shards from region B. */
    for (int step = 1; step < world; ++step) {
        const int owner = (rank + step) % world;
        const int64_t o_off = sh_off(owner);
        const int64_t o_len = sh_len(owner);
        const int64_t lim = (g1 < o_len) ? g1 : o_len;
        const int4* reg_b =
            pt.scratch[rank] + ((int64_t)s_parity * world + owner) * slot16 + reg_stride16;
        for (int64_t g = g0 + warp; g < lim; g += nwarps) {
            out_bf16[(o_off + g) * 32 + lane] =
                f32_to_bf16(ti8_decode_elem(reg_b, g, scale_off16, lane));
        }
    }
}

/* ================================================================== 4. All-gather (flat & row-interleaved) */

__global__ __launch_bounds__(kArThreads) void cu_all_gather_kernel(
    const uint8_t* __restrict__ in_bytes, uint8_t* __restrict__ out_bytes,
    CuPeerTable pt, uint32_t* __restrict__ seq_ctrs,
    int64_t nbytes, int64_t flat_rank_stride, int64_t row_bytes,
    int64_t slot16, int rank, int world,
    uint64_t* gate, uint32_t* gate_ctr) {
    const int64_t full_words  = nbytes >> 4;
    const int64_t total_words = (nbytes + 15) >> 4;
    const int b = (int)blockIdx.x, nb = (int)gridDim.x;
    const int tid = (int)threadIdx.x, nt = (int)blockDim.x;

    __shared__ uint32_t s_seq, s_parity;
    seq_take(seq_ctrs, b, 1u, s_seq, s_parity);
    const uint32_t flag_val = 2u * s_seq;
    const int64_t base_me = ((int64_t)s_parity * world + rank) * slot16;

    const int64_t w = (total_words + nb - 1) / nb;
    const int64_t start = (int64_t)b * w;
    const int64_t end   = (start + w < total_words) ? (start + w) : total_words;

    const int4* in4 = reinterpret_cast<const int4*>(in_bytes);

    /* Push our slice to every peer's (parity, my_rank) slot. */
    for (int64_t k = start + tid; k < end; k += nt) {
        int4 v{};
        if (k < full_words) {
            v = in4[k];
        } else {
            uint8_t tmp[16] = { 0 };
            const int64_t rem = nbytes - k * 16;
            const uint8_t* sp = in_bytes + k * 16;
            for (int64_t i = 0; i < rem; ++i) tmp[i] = sp[i];
            std::memcpy(&v, tmp, 16);
        }
        for (int step = 1; step < world; ++step) {
            const int dst = (rank + step) % world;
            st_wt_i4(pt.scratch[dst] + base_me + k, v);
        }
    }

    block_handshake(pt, rank, world, b, flag_val);
    link_landed(gate, gate_ctr, (uint32_t)nb);

    if (row_bytes <= 0) {
        /* Flat contiguous placement: rank r at byte offset r * flat_rank_stride. */
        const bool aligned_out = (nbytes & 15) == 0 && (flat_rank_stride & 15) == 0 &&
                                 (((uintptr_t)out_bytes & 15u) == 0u);
        for (int r = 0; r < world; ++r) {
            const int4* src4 = (r == rank) ? in4
                                           : (pt.scratch[rank] + ((int64_t)s_parity * world + r) * slot16);
            uint8_t* dst_r = out_bytes + (int64_t)r * flat_rank_stride;
            if (aligned_out) {
                int4* dst4 = reinterpret_cast<int4*>(dst_r);
                for (int64_t k = start + tid; k < end; k += nt) {
                    dst4[k] = (r == rank) ? src4[k] : ld_cv_i4(src4 + k);
                }
            } else {
                const int64_t b0 = start * 16;
                const int64_t b1 = (end * 16 < nbytes) ? (end * 16) : nbytes;
                const uint8_t* src_b = reinterpret_cast<const uint8_t*>(src4);
                for (int64_t i = b0 + tid; i < b1; i += nt) dst_r[i] = src_b[i];
            }
        }
    } else {
        /* Row-interleaved placement: x is [rows][row_bytes], y is [rows][world][row_bytes]. */
        const int64_t b0 = start * 16;
        const int64_t b1 = (end * 16 < nbytes) ? (end * 16) : nbytes;
        const bool fast16 = (row_bytes & 15) == 0 && (((uintptr_t)out_bytes & 15u) == 0u);
        for (int r = 0; r < world; ++r) {
            const int4* src4 = (r == rank) ? in4
                                           : (pt.scratch[rank] + ((int64_t)s_parity * world + r) * slot16);
            if (fast16) {
                const int64_t row_w = row_bytes >> 4;
                int4* out4 = reinterpret_cast<int4*>(out_bytes);
                for (int64_t k = start + tid; k < end; k += nt) {
                    const int64_t rr = k / row_w;
                    const int64_t cc = k % row_w;
                    const int4 v = (r == rank) ? src4[k] : ld_cv_i4(src4 + k);
                    out4[(rr * world + r) * row_w + cc] = v;
                }
            } else {
                const uint8_t* src_b = reinterpret_cast<const uint8_t*>(src4);
                for (int64_t i = b0 + tid; i < b1; i += nt) {
                    const int64_t rr = i / row_bytes;
                    const int64_t cc = i % row_bytes;
                    out_bytes[(rr * world + r) * row_bytes + cc] = src_b[i];
                }
            }
        }
    }
}

/* ================================================================== 5. Fused AR + RMSNorm (+ quant)
 *
 * Epilogue modes:
 *   0 = bf16 output (ar_rmsnorm / ar_sandwich_rmsnorm)
 *   1 = E4M3 group-128 quant + optional out_bf16 (ar_rmsnorm_quant_fp8 / ar_rmsnorm_post_quant_fp8)
 *   2 = FWHT-128 + group-128 int8 quant + optional out_bf16 (ar_rmsnorm_had_quant_i8g group=128)
 *   3 = FWHT-128 + group-256 int8 quant + optional out_bf16 (ar_rmsnorm_had_quant_i8g group=256)
 *   4 = unrotated group-128 int8 quant + optional out_bf16 (ar_rmsnorm_quant_i8g)
 *   5 = per-row symmetric int8 quant in w4a8 fragment order + optional out_bf16 (ar_rmsnorm_quant_i8)
 *
 * Wire mode:
 *   TI8 = false -> exact ascending-rank BF16/FP32 peer exchange (wire=0)
 *   TI8 = true  -> compressed 32-elem int8+f16 peer exchange (wire=6, 1.88x PCIe BW savings)
 */
__device__ __forceinline__ float load_weight_f(const void* w, bool wf32, int col, float wadd) {
    return (wf32 ? reinterpret_cast<const float*>(w)[col]
                 : bf16_to_f32(reinterpret_cast<const uint16_t*>(w)[col])) + wadd;
}

template <int MODE, bool TI8 = false>
__global__ __launch_bounds__(kNormThreads) void cu_ar_rmsnorm_fused_kernel(
    uint16_t* __restrict__ x, uint16_t* __restrict__ residual,
    const void* __restrict__ w, bool wf32,
    const void* __restrict__ w_post, bool wpost_f32,
    const void* __restrict__ scalar_ptr, bool scalar_f32,
    uint16_t* __restrict__ out_bf16,
    void* __restrict__ q_out, float* __restrict__ s_out,
    CuPeerTable pt, uint32_t* __restrict__ seq_ctrs,
    int M, int n, float eps, float wadd,
    int rp, int yp, int qp, int sp,
    int64_t slot16, int rank, int world) {
    constexpr int kNW = kNormThreads / 32;
    __shared__ float    red[kNW];
    __shared__ uint32_t s_seq, s_parity;

    const int b    = (int)blockIdx.x;
    const int nb   = (int)gridDim.x;
    const int tid  = (int)threadIdx.x;
    const int nt   = (int)blockDim.x;
    const int lane = tid & 31;
    const int wave = tid >> 5;
    const int64_t row_w16 = n >> 3;  /* n is a multiple of 8 -> 16B words per row */

    const float sc_mul = scalar_ptr
        ? (scalar_f32 ? *reinterpret_cast<const float*>(scalar_ptr)
                      : bf16_to_f32(*reinterpret_cast<const uint16_t*>(scalar_ptr)))
        : 1.0f;

    /* Each block processes rows b, b + nb, ...; per-block slot slice is [b * row_w16, +row_w16). */
    for (int row = b; row < M; row += nb) {
        seq_take(seq_ctrs, b, 1u, s_seq, s_parity);
        const uint32_t flag_val = 2u * s_seq;
        const int64_t blk_off   = (int64_t)b * row_w16;
        const int64_t base_me   = ((int64_t)s_parity * world + rank) * slot16 + blk_off;

        uint16_t* xr = x + (int64_t)row * n;
        int4* xr4 = reinterpret_cast<int4*>(xr);
        uint16_t* rr = residual ? (residual + (int64_t)row * rp) : nullptr;
        float ss_post = 0.0f;
        float ss = 0.0f;

        if constexpr (TI8) {
            /* Compressed 32-element ti8 wire (n % 32 == 0): codes [0, n_grp*2) + f16 scales at n_grp*2. */
            const int64_t n_grp = n >> 5;
            const int64_t scale_off16 = n_grp * 2;
            for (int64_t g = wave; g < n_grp; g += kNW) {
                const float xv = bf16_to_f32(xr[g * 32 + lane]);
                for (int step = 1; step < world; ++step) {
                    const int dst = (rank + step) % world;
                    ti8_encode_push_group(xv, lane, g, scale_off16,
                                          pt.scratch[dst] + base_me, nullptr, nullptr);
                }
            }
            block_handshake(pt, rank, world, b, flag_val);

            for (int64_t g = wave; g < n_grp; g += kNW) {
                float acc = 0.0f;
                for (int r = 0; r < world; ++r) {
                    if (r == rank) {
                        const float xv = bf16_to_f32(xr[g * 32 + lane]);
                        uint16_t sc_h = 0;
                        int qi = 0;
                        ti8_encode_push_group(xv, lane, 0, 0, nullptr, &sc_h, &qi);
                        acc += (float)qi * f16_to_f32(sc_h);
                    } else {
                        const int4* rs =
                            pt.scratch[rank] + ((int64_t)s_parity * world + r) * slot16 + blk_off;
                        acc += ti8_decode_elem(rs, g, scale_off16, lane);
                    }
                }
                const int col = (int)(g * 32 + lane);
                const uint16_t hb = f32_to_bf16(acc);
                xr[col] = hb;
                const float fv = bf16_to_f32(hb);
                if (w_post) {
                    ss_post += fv * fv;
                } else if (rr) {
                    const uint16_t rh = f32_to_bf16(bf16_to_f32(rr[col]) + fv);
                    rr[col] = rh;
                    const float nv = bf16_to_f32(rh) * sc_mul;
                    ss += nv * nv;
                } else {
                    const float nv = fv * sc_mul;
                    ss += nv * nv;
                }
            }
            __syncthreads();
        } else {
            /* Step 1: exact push row to all peers. */
            for (int64_t k = tid; k < row_w16; k += nt) {
                const int4 v = xr4[k];
                for (int step = 1; step < world; ++step) {
                    const int dst = (rank + step) % world;
                    st_wt_i4(pt.scratch[dst] + base_me + k, v);
                }
            }

            block_handshake(pt, rank, world, b, flag_val);

            /* Step 2: ascending-rank FP32 sum -> round to BF16 -> write x in place.
             * If there is no post-norm and no residual, accumulate sum-of-squares in the same pass! */
            const int4* src[kMaxRanks];
            for (int r = 0; r < world; ++r) {
                src[r] = (r == rank) ? xr4
                                     : (pt.scratch[rank] + ((int64_t)s_parity * world + r) * slot16 + blk_off);
            }

            for (int64_t k = tid; k < row_w16; k += nt) {
                const int4 sum4 = vsum_i4<0>(src, rank, world, k, k);
                xr4[k] = sum4;
                uint16_t h[8];
                std::memcpy(h, &sum4, 16);
                if (w_post) {
#pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        const float fv = bf16_to_f32(h[j]);
                        ss_post += fv * fv;
                    }
                } else if (rr) {
                    uint16_t rh[8];
                    const int4 r4 = reinterpret_cast<const int4*>(rr)[k];
                    std::memcpy(rh, &r4, 16);
#pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        const float sv = bf16_to_f32(rh[j]) + bf16_to_f32(h[j]);
                        rh[j] = f32_to_bf16(sv);
                        const float nv = bf16_to_f32(rh[j]) * sc_mul;
                        ss += nv * nv;
                    }
                    int4 r_out;
                    std::memcpy(&r_out, rh, 16);
                    reinterpret_cast<int4*>(rr)[k] = r_out;
                } else {
#pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        const float nv = bf16_to_f32(h[j]) * sc_mul;
                        ss += nv * nv;
                    }
                }
            }
        }

        /* Optional Step 2b: post-norm (Gemma sandwich-norm) -> optional residual add -> ss. */
        if (w_post) {
            ss_post = wave_sum(ss_post);
            if (lane == 0) red[wave] = ss_post;
            __syncthreads();
            if (wave == 0) {
                float t = lane < kNW ? red[lane] : 0.0f;
                t = wave_sum(t);
                if (lane == 0) red[0] = rsqrtf(t / (float)n + eps);
            }
            __syncthreads();
            const float inv_post = red[0];

            for (int64_t k = tid; k < row_w16; k += nt) {
                uint16_t h[8];
                const int4 x4 = xr4[k];
                std::memcpy(h, &x4, 16);
                const int col0 = (int)(k * 8);
                uint16_t ph[8];
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const float pv = bf16_to_f32(h[j]) * inv_post *
                                     load_weight_f(w_post, wpost_f32, col0 + j, wadd);
                    ph[j] = f32_to_bf16(pv);
                }
                if (rr) {
                    uint16_t rh[8];
                    const int4 r4 = reinterpret_cast<const int4*>(rr)[k];
                    std::memcpy(rh, &r4, 16);
#pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        const float sv = bf16_to_f32(rh[j]) + bf16_to_f32(ph[j]);
                        rh[j] = f32_to_bf16(sv);
                        const float nv = bf16_to_f32(rh[j]) * sc_mul;
                        ss += nv * nv;
                    }
                    int4 r_out;
                    std::memcpy(&r_out, rh, 16);
                    reinterpret_cast<int4*>(rr)[k] = r_out;
                } else {
                    int4 p_out;
                    std::memcpy(&p_out, ph, 16);
                    xr4[k] = p_out;
#pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        const float nv = bf16_to_f32(ph[j]) * sc_mul;
                        ss += nv * nv;
                    }
                }
            }
        }

        /* Step 3: final RMSNorm inv_rms across the block. */
        ss = wave_sum(ss);
        if (lane == 0) red[wave] = ss;
        __syncthreads();
        if (wave == 0) {
            float t = lane < kNW ? red[lane] : 0.0f;
            t = wave_sum(t);
            if (lane == 0) red[0] = rsqrtf(t / (float)n + eps);
        }
        __syncthreads();
        const float inv_rms = red[0];

        const uint16_t* nr = rr ? rr : xr;
        uint16_t* yr = out_bf16 ? (out_bf16 + (int64_t)row * yp) : nullptr;

        /* Step 4: epilogue by MODE. */
        if constexpr (MODE == 0) {
            /* Plain BF16 output. */
            for (int64_t k = tid; k < row_w16; k += nt) {
                uint16_t h[8], oh[8];
                const int4 n4 = reinterpret_cast<const int4*>(nr)[k];
                std::memcpy(h, &n4, 16);
                const int col0 = (int)(k * 8);
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const float nv = bf16_to_f32(h[j]) * sc_mul * inv_rms *
                                     load_weight_f(w, wf32, col0 + j, wadd);
                    oh[j] = f32_to_bf16(nv);
                }
                int4 y4;
                std::memcpy(&y4, oh, 16);
                reinterpret_cast<int4*>(yr)[k] = y4;
            }
        } else if constexpr (MODE == 1) {
            /* OCP E4M3 group-128 quantizer (1 warp = 32 lanes x 4 elems = 128 cols). */
            const int ng = n >> 7;
            uint8_t* qr = reinterpret_cast<uint8_t*>(q_out) + (int64_t)row * qp;
            float*   sr = s_out + (int64_t)row * sp;
            for (int g = wave; g < ng; g += kNW) {
                const int col = g * 128 + lane * 4;
                float v[4];
                uint16_t oh[4];
                float m = 0.0f;
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const float nv = bf16_to_f32(nr[col + j]) * sc_mul * inv_rms *
                                     load_weight_f(w, wf32, col + j, wadd);
                    oh[j] = f32_to_bf16(nv);
                    v[j]  = bf16_to_f32(oh[j]);
                    m     = fmaxf(m, fabsf(v[j]));
                }
                if (yr) {
                    *reinterpret_cast<uint32_t*>(yr + col)     = (uint32_t)oh[0] | ((uint32_t)oh[1] << 16);
                    *reinterpret_cast<uint32_t*>(yr + col + 2) = (uint32_t)oh[2] | ((uint32_t)oh[3] << 16);
                }
                m = wave_max(m);
                const float sc  = m > 0.0f ? m * (1.0f / 448.0f) : 1.0f;
                const float inv = 1.0f / sc;
                if (lane == 0) sr[g] = sc;
                uint32_t pk = 0u;
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    pk |= (f32_to_e4m3(v[j] * inv) & 0xffu) << (8 * j);
                }
                *reinterpret_cast<uint32_t*>(qr + col) = pk;
            }
        } else if constexpr (MODE == 2 || MODE == 3) {
            /* FWHT-128 + group-128 (SUB=1) or group-256 (SUB=2) int8 quantizer. */
            constexpr int SUB = (MODE == 3) ? 2 : 1;
            const int nkb = n / (128 * SUB);
            int8_t* qr = reinterpret_cast<int8_t*>(q_out) + (int64_t)row * qp;
            float*  sr = s_out + (int64_t)row * sp;
            for (int g = wave; g < nkb; g += kNW) {
                float v[SUB][4];
                int col_arr[SUB];
                float m = 0.0f;
#pragma unroll
                for (int sb = 0; sb < SUB; ++sb) {
                    const int col = (g * SUB + sb) * 128 + lane * 4;
                    col_arr[sb] = col;
                    uint16_t oh[4];
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const float nv = bf16_to_f32(nr[col + j]) * sc_mul * inv_rms *
                                         load_weight_f(w, wf32, col + j, wadd);
                        oh[j]   = f32_to_bf16(nv);
                        v[sb][j] = bf16_to_f32(oh[j]);
                    }
                    if (yr) {
                        *reinterpret_cast<uint32_t*>(yr + col)     = (uint32_t)oh[0] | ((uint32_t)oh[1] << 16);
                        *reinterpret_cast<uint32_t*>(yr + col + 2) = (uint32_t)oh[2] | ((uint32_t)oh[3] << 16);
                    }
                    fwht128_lane4(v[sb], lane);
#pragma unroll
                    for (int j = 0; j < 4; ++j) m = fmaxf(m, fabsf(v[sb][j]));
                }
                m = wave_max(m);
                const float sc  = m > 0.0f ? m * (1.0f / 127.0f) : 1.0f;
                const float inv = 1.0f / sc;
                if (lane == 0) sr[g] = sc;
#pragma unroll
                for (int sb = 0; sb < SUB; ++sb) {
                    uint32_t pk = 0u;
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const int c = (int)rintf(fminf(fmaxf(v[sb][j] * inv, -127.0f), 127.0f));
                        pk |= (uint32_t)(c & 0xff) << (8 * j);
                    }
                    *reinterpret_cast<uint32_t*>(qr + col_arr[sb]) = pk;
                }
            }
        } else if constexpr (MODE == 4) {
            /* MODE == 4: unrotated group-128 int8 quantizer (ar_rmsnorm_quant_i8g). */
            const int ng = n >> 7;
            int8_t* qr = reinterpret_cast<int8_t*>(q_out) + (int64_t)row * qp;
            float*  sr = s_out + (int64_t)row * sp;
            for (int g = wave; g < ng; g += kNW) {
                const int col = g * 128 + lane * 4;
                float v[4];
                uint16_t oh[4];
                float m = 0.0f;
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const float nv = bf16_to_f32(nr[col + j]) * sc_mul * inv_rms *
                                     load_weight_f(w, wf32, col + j, wadd);
                    oh[j] = f32_to_bf16(nv);
                    v[j]  = bf16_to_f32(oh[j]);
                    m     = fmaxf(m, fabsf(v[j]));
                }
                if (yr) {
                    *reinterpret_cast<uint32_t*>(yr + col)     = (uint32_t)oh[0] | ((uint32_t)oh[1] << 16);
                    *reinterpret_cast<uint32_t*>(yr + col + 2) = (uint32_t)oh[2] | ((uint32_t)oh[3] << 16);
                }
                m = wave_max(m);
                const float sc  = m > 0.0f ? m * (1.0f / 127.0f) : 1.0f;
                const float inv = 1.0f / sc;
                if (lane == 0) sr[g] = sc;
                uint32_t pk = 0u;
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const int c = (int)rintf(fminf(fmaxf(v[j] * inv, -127.0f), 127.0f));
                    pk |= (uint32_t)(c & 0xff) << (8 * j);
                }
                *reinterpret_cast<uint32_t*>(qr + col) = pk;
            }
        } else {
            /* MODE == 5: per-row symmetric int8 quantizer in w4a8 fragment order
             * (ar_rmsnorm_quant_i8), matching quant_act_i8 bit-for-bit. */
            const int n16 = n >> 4;
            float amax = 0.0f;
            for (int col = tid; col < n; col += nt) {
                const float nv = bf16_to_f32(nr[col]) * sc_mul * inv_rms *
                                 load_weight_f(w, wf32, col, wadd);
                const float r = bf16_to_f32(f32_to_bf16(nv));
                amax = fmaxf(amax, fabsf(r));
            }
            amax = wave_max(amax);
            if (lane == 0) red[wave] = amax;
            __syncthreads();
            if (wave == 0) {
                float t = lane < kNW ? red[lane] : 0.0f;
                t = wave_max(t);
                if (lane == 0) red[0] = fmaxf(t, 1e-8f) * (1.0f / 127.0f);
            }
            __syncthreads();
            const float sc  = red[0];
            const float inv = 1.0f / sc;
            if (tid == 0) s_out[row] = sc;

            int8_t* qr = reinterpret_cast<int8_t*>(q_out) + (int64_t)row * qp;
            for (int s = tid; s < n16; s += nt) {
                const int base = s << 4;
                float    rv[16];
                uint16_t oh[16];
#pragma unroll
                for (int j = 0; j < 16; ++j) {
                    const float nv = bf16_to_f32(nr[base + j]) * sc_mul * inv_rms *
                                     load_weight_f(w, wf32, base + j, wadd);
                    oh[j] = f32_to_bf16(nv);
                    rv[j] = bf16_to_f32(oh[j]);
                }
                if (yr) {
#pragma unroll
                    for (int j = 0; j < 16; ++j) yr[base + j] = oh[j];
                }
                uint32_t pk[4] = { 0u, 0u, 0u, 0u };
#pragma unroll
                for (int j = 0; j < 16; ++j) {
                    const int src = 8 * ((j & 7) >> 2) + 4 * (j >> 3) + (j & 3);
                    const int t = __float2int_rn(rv[src] * inv);
                    const int c = t < -128 ? -128 : (t > 127 ? 127 : t);
                    pk[j >> 2] |= (uint32_t)(c & 0xff) << ((j & 3) * 8);
                }
                reinterpret_cast<int4*>(qr)[s] =
                    make_int4((int)pk[0], (int)pk[1], (int)pk[2], (int)pk[3]);
            }
        }
    }
}

/* ================================================================== 6. Fused MoE-Gather + AR + HC/mHC/RMSNorm */

__global__ __launch_bounds__(256) void cu_moe_build_inv_kernel(
    const int32_t* __restrict__ sorted_tok, int32_t* __restrict__ inv, int T) {
    for (int s = (int)blockIdx.x * (int)blockDim.x + (int)threadIdx.x; s < T;
         s += (int)gridDim.x * (int)blockDim.x) {
        const int32_t flat = sorted_tok[s];
        if (flat >= 0 && flat < T) inv[flat] = s;
    }
}

/* Fused exact AR of `y` [M, n] + gated multi-stream residual write h[s] += inj[s] * y (optional
 * MoE gather prologue when `y_expert != nullptr`). */
__global__ __launch_bounds__(kArThreads) void cu_ar_hc_write_kernel(
    const uint16_t* __restrict__ y_expert, const void* __restrict__ ew, bool ew_f32,
    const int32_t* __restrict__ inv,
    const uint16_t* __restrict__ shared, const uint16_t* __restrict__ shared_gate,
    int ye_ld, int ew_ld, int sh_ld, int sg_ld, int top_k, bool act_sig,
    uint16_t* __restrict__ y, const uint16_t* __restrict__ inj, uint16_t* __restrict__ h,
    CuPeerTable pt, uint32_t* __restrict__ seq_ctrs,
    int M, int n, int hc, int irow, int hrow,
    int64_t slot16, int rank, int world) {
    const int b   = (int)blockIdx.x;
    const int nb  = (int)gridDim.x;
    const int tid = (int)threadIdx.x;
    const int nt  = (int)blockDim.x;
    const int64_t row_w16 = n >> 3;
    __shared__ uint32_t s_seq, s_parity;

    for (int row = b; row < M; row += nb) {
        seq_take(seq_ctrs, b, 1u, s_seq, s_parity);
        const uint32_t flag_val = 2u * s_seq;
        const int64_t blk_off   = (int64_t)b * row_w16;
        const int64_t base_me   = ((int64_t)s_parity * world + rank) * slot16 + blk_off;

        uint16_t* yr = y + (int64_t)row * n;
        int4* yr4 = reinterpret_cast<int4*>(yr);

        /* Step 1: optional MoE gather -> local y[row] + push to all peers. */
        if (y_expert) {
            const float sg_val = (shared && shared_gate)
                ? ([&] {
                    const float g = bf16_to_f32(shared_gate[(int64_t)row * sg_ld]);
                    return act_sig ? (1.0f / (1.0f + expf(-g))) : g;
                }())
                : 0.0f;
            const uint16_t* sh_row = shared ? (shared + (int64_t)row * sh_ld) : nullptr;
            for (int64_t k = tid; k < row_w16; k += nt) {
                float acc[8] = { 0, 0, 0, 0, 0, 0, 0, 0 };
                const int col0 = (int)(k * 8);
                for (int slot = 0; slot < top_k; ++slot) {
                    const int s_idx = inv[(int64_t)row * top_k + slot];
                    if (s_idx < 0) continue;
                    const float wv = ew_f32
                        ? reinterpret_cast<const float*>(ew)[(int64_t)row * ew_ld + slot]
                        : bf16_to_f32(reinterpret_cast<const uint16_t*>(ew)[(int64_t)row * ew_ld + slot]);
                    const uint16_t* er = y_expert + (int64_t)s_idx * ye_ld + col0;
#pragma unroll
                    for (int j = 0; j < 8; ++j) acc[j] += wv * bf16_to_f32(er[j]);
                }
                if (sh_row) {
#pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        const float sp = bf16_to_f32(f32_to_bf16(sg_val * bf16_to_f32(sh_row[col0 + j])));
                        acc[j] += sp;
                    }
                }
                uint16_t hh[8];
#pragma unroll
                for (int j = 0; j < 8; ++j) hh[j] = f32_to_bf16(acc[j]);
                int4 v;
                std::memcpy(&v, hh, 16);
                yr4[k] = v;
                for (int step = 1; step < world; ++step) {
                    const int dst = (rank + step) % world;
                    st_wt_i4(pt.scratch[dst] + base_me + k, v);
                }
            }
        } else {
            for (int64_t k = tid; k < row_w16; k += nt) {
                const int4 v = yr4[k];
                for (int step = 1; step < world; ++step) {
                    const int dst = (rank + step) % world;
                    st_wt_i4(pt.scratch[dst] + base_me + k, v);
                }
            }
        }

        block_handshake(pt, rank, world, b, flag_val);

        const int4* src[kMaxRanks];
        for (int r = 0; r < world; ++r) {
            src[r] = (r == rank) ? yr4
                                 : (pt.scratch[rank] + ((int64_t)s_parity * world + r) * slot16 + blk_off);
        }

        const uint16_t* ir = inj + (int64_t)row * irow;
        uint16_t* hr = h + (int64_t)row * hrow;
        float iv[8];
        for (int s = 0; s < hc; ++s) iv[s] = bf16_to_f32(ir[s]);

        for (int64_t k = tid; k < row_w16; k += nt) {
            const int4 sum4 = vsum_i4<0>(src, rank, world, k, k);
            yr4[k] = sum4;
            uint16_t yh[8];
            std::memcpy(yh, &sum4, 16);
            const int col0 = (int)(k * 8);
            for (int s = 0; s < hc; ++s) {
                uint16_t* hs = hr + (int64_t)s * n + col0;
                uint16_t hcur[8];
                const int4 h4 = *reinterpret_cast<const int4*>(hs);
                std::memcpy(hcur, &h4, 16);
#pragma unroll
                for (int j = 0; j < 8; ++j)
                    hcur[j] = f32_to_bf16(bf16_to_f32(hcur[j]) + iv[s] * bf16_to_f32(yh[j]));
                int4 ho;
                std::memcpy(&ho, hcur, 16);
                *reinterpret_cast<int4*>(hs) = ho;
            }
        }
    }
}

/* Fused MoE gather + exact AR + RMSNorm + FWHT128 + group-128/256 int8 quant. */
template <int SUB>
__global__ __launch_bounds__(kNormThreads) void cu_ar_gather_rmsnorm_had_i8g_kernel(
    const uint16_t* __restrict__ y_expert, const void* __restrict__ ew, bool ew_f32,
    const int32_t* __restrict__ inv, int ye_ld, int ew_ld, int top_k,
    const void* __restrict__ w, bool wf32,
    int8_t* __restrict__ q_out, float* __restrict__ s_out,
    uint16_t* __restrict__ out_bf16, uint16_t* __restrict__ x_out,
    CuPeerTable pt, uint32_t* __restrict__ seq_ctrs,
    int M, int n, float eps, float wadd, int qp, int sp, int yp, int xp,
    int64_t slot16, int rank, int world) {
    constexpr int kNW = kNormThreads / 32;
    __shared__ float    red[kNW];
    __shared__ uint32_t s_seq, s_parity;

    const int b    = (int)blockIdx.x;
    const int nb   = (int)gridDim.x;
    const int tid  = (int)threadIdx.x;
    const int nt   = (int)blockDim.x;
    const int lane = tid & 31;
    const int wave = tid >> 5;
    const int64_t row_w16 = n >> 3;
    const int nkb = n / (128 * SUB);

    for (int row = b; row < M; row += nb) {
        seq_take(seq_ctrs, b, 1u, s_seq, s_parity);
        const uint32_t flag_val = 2u * s_seq;
        const int64_t blk_off   = (int64_t)b * row_w16;
        const int64_t base_me   = ((int64_t)s_parity * world + rank) * slot16 + blk_off;

        /* Gather into our own scratch slot (parity, rank) AND push to all peers! */
        int4* my_local = pt.scratch[rank] + base_me;
        for (int64_t k = tid; k < row_w16; k += nt) {
            float acc[8] = { 0, 0, 0, 0, 0, 0, 0, 0 };
            const int col0 = (int)(k * 8);
            for (int slot = 0; slot < top_k; ++slot) {
                const int s_idx = inv[(int64_t)row * top_k + slot];
                if (s_idx < 0) continue;
                const float wv = ew_f32
                    ? reinterpret_cast<const float*>(ew)[(int64_t)row * ew_ld + slot]
                    : bf16_to_f32(reinterpret_cast<const uint16_t*>(ew)[(int64_t)row * ew_ld + slot]);
                const uint16_t* er = y_expert + (int64_t)s_idx * ye_ld + col0;
#pragma unroll
                for (int j = 0; j < 8; ++j) acc[j] += wv * bf16_to_f32(er[j]);
            }
            uint16_t hh[8];
#pragma unroll
            for (int j = 0; j < 8; ++j) hh[j] = f32_to_bf16(acc[j]);
            int4 v;
            std::memcpy(&v, hh, 16);
            my_local[k] = v;
            for (int step = 1; step < world; ++step) {
                const int dst = (rank + step) % world;
                st_wt_i4(pt.scratch[dst] + base_me + k, v);
            }
        }

        block_handshake(pt, rank, world, b, flag_val);

        const int4* src[kMaxRanks];
        for (int r = 0; r < world; ++r) {
            src[r] = pt.scratch[rank] + ((int64_t)s_parity * world + r) * slot16 + blk_off;
        }

        /* Reduce into our own scratch slot (my_local), accumulate ss, and optionally store x_out. */
        float ss = 0.0f;
        uint16_t* xr_out = x_out ? (x_out + (int64_t)row * xp) : nullptr;
        for (int64_t k = tid; k < row_w16; k += nt) {
            const int4 sum4 = vsum_i4<0>(src, rank, world, k, k);
            my_local[k] = sum4;
            if (xr_out) reinterpret_cast<int4*>(xr_out)[k] = sum4;
            uint16_t hh[8];
            std::memcpy(hh, &sum4, 16);
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const float fv = bf16_to_f32(hh[j]);
                ss += fv * fv;
            }
        }

        ss = wave_sum(ss);
        if (lane == 0) red[wave] = ss;
        __syncthreads();
        if (wave == 0) {
            float t = lane < kNW ? red[lane] : 0.0f;
            t = wave_sum(t);
            if (lane == 0) red[0] = rsqrtf(t / (float)n + eps);
        }
        __syncthreads();
        const float inv_rms = red[0];

        const uint16_t* nr = reinterpret_cast<const uint16_t*>(my_local);
        uint16_t* yr = out_bf16 ? (out_bf16 + (int64_t)row * yp) : nullptr;
        int8_t*   qr = q_out + (int64_t)row * qp;
        float*    sr = s_out + (int64_t)row * sp;

        for (int g = wave; g < nkb; g += kNW) {
            float v[SUB][4];
            int col_arr[SUB];
            float m = 0.0f;
#pragma unroll
            for (int sb = 0; sb < SUB; ++sb) {
                const int col = (g * SUB + sb) * 128 + lane * 4;
                col_arr[sb] = col;
                uint16_t oh[4];
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const float nv = bf16_to_f32(nr[col + j]) * inv_rms *
                                     load_weight_f(w, wf32, col + j, wadd);
                    oh[j]    = f32_to_bf16(nv);
                    v[sb][j] = bf16_to_f32(oh[j]);
                }
                if (yr) {
                    *reinterpret_cast<uint32_t*>(yr + col)     = (uint32_t)oh[0] | ((uint32_t)oh[1] << 16);
                    *reinterpret_cast<uint32_t*>(yr + col + 2) = (uint32_t)oh[2] | ((uint32_t)oh[3] << 16);
                }
                fwht128_lane4(v[sb], lane);
#pragma unroll
                for (int j = 0; j < 4; ++j) m = fmaxf(m, fabsf(v[sb][j]));
            }
            m = wave_max(m);
            const float sc  = m > 0.0f ? m * (1.0f / 127.0f) : 1.0f;
            const float inv_s = 1.0f / sc;
            if (lane == 0) sr[g] = sc;
#pragma unroll
            for (int sb = 0; sb < SUB; ++sb) {
                uint32_t pk = 0u;
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const int c = (int)rintf(fminf(fmaxf(v[sb][j] * inv_s, -127.0f), 127.0f));
                    pk |= (uint32_t)(c & 0xff) << (8 * j);
                }
                *reinterpret_cast<uint32_t*>(qr + col_arr[sb]) = pk;
            }
        }
    }
}

/* Fused exact AR of `x` [M, n] + mhc_post into `out` [M, hc*n] (matches libref/ref_mhc.cpp:247). */
__global__ __launch_bounds__(kArThreads) void cu_ar_mhc_post_kernel(
    uint16_t* __restrict__ x, const uint16_t* __restrict__ h,
    const float* __restrict__ post, const float* __restrict__ comb,
    uint16_t* __restrict__ out,
    CuPeerTable pt, uint32_t* __restrict__ seq_ctrs,
    int M, int n, int hc, int hrow, int orow, int prow, int crow,
    int64_t slot16, int rank, int world) {
    const int b   = (int)blockIdx.x;
    const int nb  = (int)gridDim.x;
    const int tid = (int)threadIdx.x;
    const int nt  = (int)blockDim.x;
    const int64_t row_w16 = n >> 3;
    __shared__ uint32_t s_seq, s_parity;

    for (int row = b; row < M; row += nb) {
        seq_take(seq_ctrs, b, 1u, s_seq, s_parity);
        const uint32_t flag_val = 2u * s_seq;
        const int64_t blk_off   = (int64_t)b * row_w16;
        const int64_t base_me   = ((int64_t)s_parity * world + rank) * slot16 + blk_off;

        uint16_t* xr = x + (int64_t)row * n;
        int4* xr4 = reinterpret_cast<int4*>(xr);
        for (int64_t k = tid; k < row_w16; k += nt) {
            const int4 v = xr4[k];
            for (int step = 1; step < world; ++step) {
                const int dst = (rank + step) % world;
                st_wt_i4(pt.scratch[dst] + base_me + k, v);
            }
        }

        block_handshake(pt, rank, world, b, flag_val);

        const int4* src[kMaxRanks];
        for (int r = 0; r < world; ++r) {
            src[r] = (r == rank) ? xr4
                                 : (pt.scratch[rank] + ((int64_t)s_parity * world + r) * slot16 + blk_off);
        }

        const uint16_t* hr = h + (int64_t)row * hrow;
        uint16_t* or_ = out + (int64_t)row * orow;
        const float* pr = post + (int64_t)row * prow;
        const float* cr = comb + (int64_t)row * crow;

        for (int64_t k = tid; k < row_w16; k += nt) {
            const int4 sum4 = vsum_i4<0>(src, rank, world, k, k);
            xr4[k] = sum4;
            uint16_t xh[8];
            std::memcpy(xh, &sum4, 16);
            const int col0 = (int)(k * 8);
            float hv[8][8];
            for (int j = 0; j < hc; ++j) {
                uint16_t tmp[8];
                const int4 h4 = *reinterpret_cast<const int4*>(hr + (int64_t)j * n + col0);
                std::memcpy(tmp, &h4, 16);
#pragma unroll
                for (int e = 0; e < 8; ++e) hv[j][e] = bf16_to_f32(tmp[e]);
            }
            for (int s = 0; s < hc; ++s) {
                const float ps = pr[s];
                uint16_t oh[8];
#pragma unroll
                for (int e = 0; e < 8; ++e) {
                    float v = 0.0f;
                    for (int j = 0; j < hc; ++j) v += cr[j * hc + s] * hv[j][e];
                    v += ps * bf16_to_f32(xh[e]);
                    oh[e] = f32_to_bf16(v);
                }
                int4 o4;
                std::memcpy(&o4, oh, 16);
                *reinterpret_cast<int4*>(or_ + (int64_t)s * n + col0) = o4;
            }
        }
    }
}

/* ================================================================== host rendezvous & lifecycle */

struct CuRendezvous {
    std::mutex              mu;
    std::condition_variable cv;
    uint32_t                arrived_mask = 0;
    int                     epoch        = 0;
    int                     failed       = 0;
    int                     failed_epoch = -1;
    void*                   scratch[kMaxRanks] = {};
    uint32_t*               flags[kMaxRanks]   = {};
    int                     dev[kMaxRanks]     = {};
    int                     sms[kMaxRanks]     = {};
};

std::mutex g_rv_mu;
std::map<long long, std::unique_ptr<CuRendezvous>> g_rvs;

CuRendezvous& rv_for(long long group) {
    std::lock_guard<std::mutex> lk(g_rv_mu);
    auto& p = g_rvs[group];
    if (!p) p.reset(new CuRendezvous());
    return *p;
}

int rv_barrier(CuRendezvous& rv, int rank, int world) {
    if (world <= 0 || world > kMaxRanks || rank < 0 || rank >= world) return RAD_E_INVAL;
    const uint32_t bit = 1u << (unsigned)rank;
    const uint32_t all = (1u << (unsigned)world) - 1u;
    std::unique_lock<std::mutex> lk(rv.mu);
    const int e = rv.epoch;
    rv.arrived_mask |= bit;
    if (rv.arrived_mask == all) {
        const bool bad = rv.failed != 0;
        if (bad) rv.failed_epoch = e;
        rv.arrived_mask = 0;
        rv.failed = 0;
        rv.epoch++;
        rv.cv.notify_all();
        return bad ? RAD_E_STATE : RAD_OK;
    }
    const bool ok = rv.cv.wait_for(lk, std::chrono::seconds(60),
                                   [&] { return rv.epoch != e; });
    if (!ok) {
        rv.arrived_mask &= ~bit;
        return RAD_E_STATE;
    }
    return rv.failed_epoch == e ? RAD_E_STATE : RAD_OK;
}

void rv_fail(CuRendezvous& rv, int rank, int world) {
    if (world <= 0 || world > kMaxRanks || rank < 0 || rank >= world) return;
    const uint32_t bit = 1u << (unsigned)rank;
    const uint32_t all = (1u << (unsigned)world) - 1u;
    std::lock_guard<std::mutex> lk(rv.mu);
    rv.failed = 1;
    rv.arrived_mask |= bit;
    if (rv.arrived_mask == all) {
        rv.failed_epoch = rv.epoch;
        rv.arrived_mask = 0;
        rv.failed = 0;
        rv.epoch++;
        rv.cv.notify_all();
    }
}

struct RvFailGuard {
    CuRendezvous* rv;
    int           rank;
    int           world;
    RvFailGuard(CuRendezvous& r, int rk, int w) : rv(&r), rank(rk), world(w) {}
    void disarm() { rv = nullptr; }
    ~RvFailGuard() { if (rv) rv_fail(*rv, rank, world); }
};

struct CuArInst {
    int          rank        = 0;
    int          world       = 0;
    int          dev         = 0;
    int          host        = 0;
    int          max_blocks  = kMaxBlocks;
    int          dtype       = 0;  /* 0=bf16, 1=f16, 2=f32/i32/u32 */
    int          esize       = 2;
    long long    tp_group    = 0;
    int64_t      slot_bytes  = 0;
    int64_t      slot16      = 0;
    void*        my_scratch  = nullptr;
    uint32_t*    my_flags    = nullptr;
    uint32_t*    my_seq      = nullptr;
    uint32_t*    my_gate_ctr = nullptr;
    CuPeerTable  peers{};
    CuNcclComm*  nccl        = nullptr;
    std::vector<rad::split_gpu::DirectGatherTransfer> gather_ring;
};

int64_t pgeti_hi(const RadParam* p, int n_p, const char* k, int64_t dflt) {
    if (!p || !k) return dflt;
    for (int i = 0; i < n_p; ++i) {
        if (std::strcmp(p[i].key, k) != 0) continue;
        if (p[i].kind == RAD_P_INT)   return p[i].ival;
        if (p[i].kind == RAD_P_RANGE) return p[i].ihi;
    }
    return dflt;
}

int parse_dtype(const RadParam* p, int n_p, int* dtype_out, int* esize_out) {
    const char* s = rad_param_gets(p, n_p, "dtype", "bf16");
    if (!s || std::strcmp(s, "bf16") == 0) { *dtype_out = 0; *esize_out = 2; return RAD_OK; }
    if (std::strcmp(s, "f16") == 0)        { *dtype_out = 1; *esize_out = 2; return RAD_OK; }
    if (std::strcmp(s, "f32") == 0 || std::strcmp(s, "i32") == 0 || std::strcmp(s, "u32") == 0) {
        *dtype_out = 2; *esize_out = 4; return RAD_OK;
    }
    return RAD_E_DTYPE;
}

int cu_ar_build(const RadParam* p, int n_p, int rank, int world, int host_mode, int is_norm,
                void** state) {
    if (!state) return RAD_E_INVAL;
    *state = nullptr;

    const long long ws_param = pgeti_hi(p, n_p, "world_size", world);
    const long long tp_group = (long long)rad_param_geti(p, n_p, "tp_group", 0);
    if (ws_param != world) return RAD_E_SHAPE;
    if (world < 2 || world > kMaxRanks || rank < 0 || rank >= world) return RAD_E_INVAL;

    int dtype = 0, esize = 2;
    if (const int rc = parse_dtype(p, n_p, &dtype, &esize); rc < 0) return rc;

    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) {
        (void)cudaGetLastError();
        return RAD_E_DEVICE;
    }

    int64_t need_bytes = 0;
    if (is_norm) {
        const int64_t n_hi = pgeti_hi(p, n_p, "n", 0);
        const int64_t m_hi = pgeti_hi(p, n_p, "M", kMaxBlocks);
        const int64_t row_b = ((n_hi * esize + 15) & ~15ll);
        const int64_t rows  = std::min<int64_t>(std::max<int64_t>(m_hi, 1), kMaxBlocks);
        need_bytes = std::max<int64_t>(row_b * rows, 65536ll);
    } else {
        const int64_t numel_hi = pgeti_hi(p, n_p, "numel", 0);
        need_bytes = numel_hi > 0 ? ((numel_hi * esize + 15) & ~15ll) : (4ll * 1024ll * 1024ll);
    }
    const int64_t slot_bytes = std::min<int64_t>(std::max<int64_t>(need_bytes, 4096ll), kMaxSlotBytes);
    const int64_t slot16     = slot_bytes >> 4;
    const size_t  scratch_sz = (size_t)2 * (size_t)world * (size_t)slot_bytes;
    const size_t  flags_sz   = (size_t)kMaxBlocks * (size_t)kMaxRanks * sizeof(uint32_t);
    const size_t  seq_sz     = (size_t)(kMaxBlocks + 4) * sizeof(uint32_t);

    auto inst = std::make_unique<CuArInst>();
    inst->rank       = rank;
    inst->world      = world;
    inst->dev        = dev;
    inst->host       = host_mode;
    inst->dtype      = dtype;
    inst->esize      = esize;
    inst->tp_group   = tp_group;
    inst->slot_bytes = slot_bytes;
    inst->slot16     = slot16;
    inst->gather_ring = rad::split_gpu::plan_direct_gather_ring(world);

    CuRendezvous& rv = rv_for(tp_group);
    RvFailGuard guard(rv, rank, world);

    auto cleanup = [&]() {
        if (inst->my_seq)     (void)cudaFree(inst->my_seq);
        if (inst->my_flags)   { if (host_mode) (void)cudaFreeHost(inst->my_flags); else (void)cudaFree(inst->my_flags); }
        if (inst->my_scratch) { if (host_mode) (void)cudaFreeHost(inst->my_scratch); else (void)cudaFree(inst->my_scratch); }
    };

    if (host_mode) {
        if (cudaHostAlloc(&inst->my_scratch, scratch_sz,
                          cudaHostAllocPortable | cudaHostAllocMapped) != cudaSuccess ||
            cudaHostAlloc(&inst->my_flags, flags_sz,
                          cudaHostAllocPortable | cudaHostAllocMapped) != cudaSuccess) {
            (void)cudaGetLastError();
            cleanup();
            return RAD_E_NOMEM;
        }
        std::memset(inst->my_flags, 0, flags_sz);
    } else {
        if (cudaMalloc(&inst->my_scratch, scratch_sz) != cudaSuccess ||
            cudaMalloc(&inst->my_flags, flags_sz) != cudaSuccess) {
            (void)cudaGetLastError();
            cleanup();
            return RAD_E_NOMEM;
        }
        if (rad::split_gpu::cuda_sync_memset_safe(inst->my_flags, 0, flags_sz, dev) != cudaSuccess) {
            (void)cudaGetLastError();
            cleanup();
            return RAD_E_DEVICE;
        }
    }

    if (cudaMalloc(&inst->my_seq, seq_sz) != cudaSuccess ||
        rad::split_gpu::cuda_sync_memset_safe(inst->my_seq, 0, seq_sz, dev) != cudaSuccess) {
        (void)cudaGetLastError();
        cleanup();
        return RAD_E_NOMEM;
    }
    inst->my_gate_ctr = inst->my_seq + kMaxBlocks;

    /* Exchange buffer pointers and device ordinals across all ranks in this tp_group. */
    void*     my_s_dev = inst->my_scratch;
    uint32_t* my_f_dev = inst->my_flags;
    if (host_mode) {
        void* sd = nullptr;
        void* fd = nullptr;
        if (cudaHostGetDevicePointer(&sd, inst->my_scratch, 0) == cudaSuccess && sd) my_s_dev = sd;
        else (void)cudaGetLastError();
        if (cudaHostGetDevicePointer(&fd, inst->my_flags, 0) == cudaSuccess && fd)
            my_f_dev = reinterpret_cast<uint32_t*>(fd);
        else (void)cudaGetLastError();
    }

    int my_sms = 0;
    if (cudaDeviceGetAttribute(&my_sms, cudaDevAttrMultiProcessorCount, dev) != cudaSuccess || my_sms <= 0) {
        (void)cudaGetLastError();
        my_sms = 16;
    }
    {
        std::lock_guard<std::mutex> lk(rv.mu);
        rv.scratch[rank] = my_s_dev;
        rv.flags[rank]   = my_f_dev;
        rv.dev[rank]     = dev;
        rv.sms[rank]     = my_sms;
    }

    guard.disarm();
    if (const int rc = rv_barrier(rv, rank, world); rc < 0) {
        cleanup();
        return rc;
    }

    bool distinct_devs = true;
    int peer_devs[kMaxRanks] = {};
    int min_sms = kMaxBlocks;
    {
        std::lock_guard<std::mutex> lk(rv.mu);
        for (int r = 0; r < world; ++r) {
            inst->peers.scratch[r] = reinterpret_cast<int4*>(rv.scratch[r]);
            inst->peers.flags[r]   = rv.flags[r];
            peer_devs[r]           = rv.dev[r];
            if (rv.sms[r] > 0 && rv.sms[r] < min_sms) min_sms = rv.sms[r];
        }
    }
    /* Cap co-resident handshake blocks to the smallest peer SM count so persistent cross-GPU
     * block_handshake kernels never deadlock on low-SM GPUs (e.g. RTX 4060/3060, GTX 1080, Orin). */
    inst->max_blocks = std::max(1, std::min(kMaxBlocks, min_sms));
    for (int i = 0; i < world; ++i) {
        for (int j = i + 1; j < world; ++j) {
            if (peer_devs[i] == peer_devs[j]) distinct_devs = false;
        }
    }

    /* Enable peer access for distinct physical GPUs in P2P mode. */
    if (!host_mode) {
        for (int r = 0; r < world; ++r) {
            if (r == rank || peer_devs[r] == dev) continue;
            int can = 0;
            if (cudaDeviceCanAccessPeer(&can, dev, peer_devs[r]) == cudaSuccess && can) {
                cudaError_t pe = cudaDeviceEnablePeerAccess(peer_devs[r], 0);
                if (pe != cudaSuccess && pe != cudaErrorPeerAccessAlreadyEnabled) {
                    (void)cudaGetLastError();
                    cleanup();
                    return RAD_E_UNSUPPORTED;
                }
            } else {
                (void)cudaGetLastError();
                cleanup();
                return RAD_E_UNSUPPORTED;
            }
        }
    }

    /* Final barrier ensures every peer has enabled P2P before any rank launches a collective. */
    if (const int rc = rv_barrier(rv, rank, world); rc < 0) {
        cleanup();
        return rc;
    }

    /* Optional dynamic NCCL communicator for huge non-graph flat all_gather / non-exact AR
     * (only when distinct physical devices exist and libnccl.so.2 is installed). */
    if (!is_norm && distinct_devs && cu_nccl_available()) {
        inst->nccl = cu_nccl_comm_acquire(tp_group, rank, world, dev);
    }

    *state = inst.release();
    return RAD_OK;
}

int choose_blocks(int64_t words16, int overlap, int max_blocks) {
    const int cap = std::min(overlap ? kOverlapBlk : kDefaultBlk, std::max(1, max_blocks));
    int nb = (int)((words16 + 255) / 256);
    if (nb < 1) nb = 1;
    if (nb > cap) nb = cap;
    return nb;
}

}  // namespace

/* ================================================================== C ABI init / fini */

extern "C" int cu_ar_init(const RadParam* p, int n_p, int rank, int world, void** state) {
    return cu_ar_build(p, n_p, rank, world, 0, 0, state);
}
extern "C" int cu_ar_host_init(const RadParam* p, int n_p, int rank, int world, void** state) {
    return cu_ar_build(p, n_p, rank, world, 1, 0, state);
}
extern "C" int cu_ar_ln_init(const RadParam* p, int n_p, int rank, int world, void** state) {
    return cu_ar_build(p, n_p, rank, world, 0, 1, state);
}
extern "C" int cu_ar_ln_host_init(const RadParam* p, int n_p, int rank, int world, void** state) {
    return cu_ar_build(p, n_p, rank, world, 1, 1, state);
}

extern "C" void cu_ar_fini(void* state) {
    auto* inst = reinterpret_cast<CuArInst*>(state);
    if (!inst) return;
    if (inst->nccl) cu_nccl_comm_release(inst->nccl);
    int prev = -1;
    (void)cudaGetDevice(&prev);
    (void)cudaSetDevice(inst->dev);
    if (inst->my_seq) (void)cudaFree(inst->my_seq);
    if (inst->my_flags) {
        if (inst->host) (void)cudaFreeHost(inst->my_flags);
        else            (void)cudaFree(inst->my_flags);
    }
    if (inst->my_scratch) {
        if (inst->host) (void)cudaFreeHost(inst->my_scratch);
        else            (void)cudaFree(inst->my_scratch);
    }
    if (prev >= 0 && prev != inst->dev) (void)cudaSetDevice(prev);
    delete inst;
}

extern "C" void cu_collectives_close(void) {
    cu_nccl_shutdown();
    std::lock_guard<std::mutex> lk(g_rv_mu);
    g_rvs.clear();
}

/* ================================================================== C ABI launches */

extern "C" int cu_rad_all_reduce(const RadArgs* a, RadStream s) {
    const auto* inst = reinterpret_cast<const CuArInst*>(a ? a->instance : nullptr);
    if (!inst) return RAD_E_STATE;
    if (!a || a->n_t < 1 || !a->t[0].data) return RAD_E_INVAL;

    const RadTensor& X = a->t[0];
    const RadTensor* Y = (a->n_t >= 2 && a->t[1].data) ? &a->t[1] : &X;
    const int64_t numel = rad_param_geti(a->p, a->n_p, "numel", 0);
    if (numel <= 0) return RAD_OK;

    const int exact     = (int)rad_param_geti(a->p, a->n_p, "exact", 1);
    const int64_t min_b = rad_param_geti(a->p, a->n_p, "min_bytes", 65536);
    const int hops      = (int)rad_param_geti(a->p, a->n_p, "hops", 0);
    const int overlap   = (int)rad_param_geti(a->p, a->n_p, "overlap", 0);
    const int64_t lg    = rad_param_geti(a->p, a->n_p, "link_gate", 0);
    uint64_t* const early_gate = (!inst->host && lg != 0) ? reinterpret_cast<uint64_t*>((uintptr_t)lg) : nullptr;
    const cudaStream_t stream = reinterpret_cast<cudaStream_t>(s);

    const int64_t total_bytes = numel * inst->esize;
    if (!exact && cu_nccl_ar_enabled() && inst->nccl && (size_t)total_bytes >= kNcclMinBytes) {
        if (cu_nccl_all_reduce_sum(inst->nccl, X.data, Y->data, (size_t)numel, inst->dtype,
                                   stream) == 0)
            return RAD_OK;
    }

    const int elems_per_16 = 16 / inst->esize;
    const bool aligned_io = (((uintptr_t)X.data & 15u) == 0u) && (((uintptr_t)Y->data & 15u) == 0u);

    /* Compressed ti8 wire (exact=0, bf16, numel%32==0, bytes >= min_bytes).
     * Uses two-shot reduce-scatter + 1-hop direct-gather for world >= 3 and large messages! */
    const bool use_ti8 = (!exact && inst->dtype == 0 && (numel & 31) == 0 && total_bytes >= min_b);
    if (use_ti8) {
        const bool ti8_twoshot = (inst->world >= 3) && ((numel >> 5) >= inst->world) &&
                                 (hops == 2 || (hops != 1 && numel >= 65536));
        if (ti8_twoshot) {
            /* Each slot holds 2 regions of (ceil(n_grp/W) * (32 + 2) + 16) bytes. */
            const int64_t max_sh_grp = std::max<int64_t>(1, ((inst->slot16 / 2) * 16 - 16) / 34);
            const int64_t max_el_win = max_sh_grp * inst->world * 32;
            for (int64_t off = 0; off < numel; off += max_el_win) {
                const int64_t chunk = std::min<int64_t>(max_el_win, numel - off);
                const bool last = (off + chunk >= numel);
                const int nb = choose_blocks(((chunk * 2 + 15) >> 4) / inst->world, overlap, inst->max_blocks);
                cu_ar_twoshot_ti8_bf16_kernel<<<nb, kArThreads, 0, stream>>>(
                    reinterpret_cast<const uint16_t*>(X.data) + off,
                    reinterpret_cast<uint16_t*>(Y->data) + off,
                    inst->peers, inst->my_seq, chunk, inst->slot16, inst->rank, inst->world,
                    last ? early_gate : nullptr, last ? inst->my_gate_ctr : nullptr);
            }
            return early_gate ? RAD_LINK_ENDED : RAD_OK;
        }
        /* One-shot ti8 for W == 2 or smaller messages. */
        const int64_t max_grp_win = (inst->slot16 * 16) / 34;
        const int64_t max_el_win  = (max_grp_win > 0 ? max_grp_win : 1) * 32;
        for (int64_t off = 0; off < numel; off += max_el_win) {
            const int64_t chunk = std::min<int64_t>(max_el_win, numel - off);
            const bool last = (off + chunk >= numel);
            const int nb = choose_blocks((chunk * 2 + 15) >> 4, overlap, inst->max_blocks);
            cu_ar_oneshot_ti8_bf16_kernel<<<nb, kArThreads, 0, stream>>>(
                reinterpret_cast<const uint16_t*>(X.data) + off,
                reinterpret_cast<uint16_t*>(Y->data) + off,
                inst->peers, inst->my_seq, chunk, inst->slot16, inst->rank, inst->world,
                last ? early_gate : nullptr, last ? inst->my_gate_ctr : nullptr);
        }
        return early_gate ? RAD_LINK_ENDED : RAD_OK;
    }

    /* Two-shot reduce-scatter + 1-hop direct-gather for world >= 3 and large aligned messages. */
    const bool can_twoshot = (inst->world >= 3) && aligned_io && ((numel % elems_per_16) == 0) &&
                             ((numel / elems_per_16) >= inst->world);
    const bool want_twoshot = can_twoshot && (hops == 2 || (hops != 1 && numel > kTwoShotMinElems));

    if (want_twoshot) {
        const int64_t max_w16_win = std::max<int64_t>((inst->slot16 / 2) * inst->world,
                                                      (int64_t)inst->world);
        const int64_t max_el_win  = max_w16_win * elems_per_16;
        for (int64_t off = 0; off < numel; off += max_el_win) {
            const int64_t chunk = std::min<int64_t>(max_el_win, numel - off);
            const bool last = (off + chunk >= numel);
            const int64_t n16   = chunk / elems_per_16;
            const int nb = choose_blocks((n16 + inst->world - 1) / inst->world, overlap, inst->max_blocks);
            const int4* in4 = reinterpret_cast<const int4*>(
                reinterpret_cast<const uint8_t*>(X.data) + off * inst->esize);
            int4* out4 = reinterpret_cast<int4*>(
                reinterpret_cast<uint8_t*>(Y->data) + off * inst->esize);
            uint64_t* gptr = last ? early_gate : nullptr;
            uint32_t* gctr = last ? inst->my_gate_ctr : nullptr;
            if (inst->dtype == 0) {
                cu_ar_twoshot_exact_kernel<0><<<nb, kArThreads, 0, stream>>>(
                    in4, out4, inst->peers, inst->my_seq, n16, inst->slot16,
                    inst->rank, inst->world, gptr, gctr);
            } else if (inst->dtype == 1) {
                cu_ar_twoshot_exact_kernel<1><<<nb, kArThreads, 0, stream>>>(
                    in4, out4, inst->peers, inst->my_seq, n16, inst->slot16,
                    inst->rank, inst->world, gptr, gctr);
            } else {
                cu_ar_twoshot_exact_kernel<2><<<nb, kArThreads, 0, stream>>>(
                    in4, out4, inst->peers, inst->my_seq, n16, inst->slot16,
                    inst->rank, inst->world, gptr, gctr);
            }
        }
        return early_gate ? RAD_LINK_ENDED : RAD_OK;
    }

    /* One-shot exact (windowed automatically if numel exceeds slot capacity). */
    const int64_t max_el_win = inst->slot16 * elems_per_16;
    for (int64_t off = 0; off < numel; off += max_el_win) {
        const int64_t chunk = std::min<int64_t>(max_el_win, numel - off);
        const bool last = (off + chunk >= numel);
        const int64_t w16   = (chunk * inst->esize + 15) >> 4;
        const int nb = choose_blocks(w16, overlap, inst->max_blocks);
        const uint8_t* inp = reinterpret_cast<const uint8_t*>(X.data) + off * inst->esize;
        uint8_t*       out = reinterpret_cast<uint8_t*>(Y->data) + off * inst->esize;
        uint64_t* gptr = last ? early_gate : nullptr;
        uint32_t* gctr = last ? inst->my_gate_ctr : nullptr;
        if (inst->dtype == 0) {
            cu_ar_oneshot_exact_kernel<0><<<nb, kArThreads, 0, stream>>>(
                inp, out, inst->peers, inst->my_seq, chunk, inst->slot16,
                inst->rank, inst->world, gptr, gctr);
        } else if (inst->dtype == 1) {
            cu_ar_oneshot_exact_kernel<1><<<nb, kArThreads, 0, stream>>>(
                inp, out, inst->peers, inst->my_seq, chunk, inst->slot16,
                inst->rank, inst->world, gptr, gctr);
        } else {
            cu_ar_oneshot_exact_kernel<2><<<nb, kArThreads, 0, stream>>>(
                inp, out, inst->peers, inst->my_seq, chunk, inst->slot16,
                inst->rank, inst->world, gptr, gctr);
        }
    }
    return early_gate ? RAD_LINK_ENDED : RAD_OK;
}

extern "C" int cu_rad_all_gather(const RadArgs* a, RadStream s) {
    const auto* inst = reinterpret_cast<const CuArInst*>(a ? a->instance : nullptr);
    if (!inst) return RAD_E_STATE;
    if (!a || a->n_t < 2 || !a->t[0].data || !a->t[1].data) return RAD_E_INVAL;

    const int64_t numel = rad_param_geti(a->p, a->n_p, "numel", 0);
    if (numel <= 0) return RAD_OK;
    const int64_t row = rad_param_geti(a->p, a->n_p, "row", 0);
    const int64_t lg  = rad_param_geti(a->p, a->n_p, "link_gate", 0);
    uint64_t* const early_gate = (!inst->host && lg != 0) ? reinterpret_cast<uint64_t*>((uintptr_t)lg) : nullptr;
    const int64_t nbytes = numel * inst->esize;
    const int64_t row_bytes = row > 0 ? (row * inst->esize) : 0;
    const cudaStream_t stream = reinterpret_cast<cudaStream_t>(s);

    /* Bit-identical NCCL fast-path for huge flat contiguous all_gather when installed. */
    if (row_bytes == 0 && !early_gate && inst->nccl && (size_t)nbytes >= kNcclMinBytes) {
        if (cu_nccl_all_gather_bytes(inst->nccl, a->t[0].data, a->t[1].data, (size_t)nbytes,
                                     stream) == 0)
            return RAD_OK;
    }

    if (row_bytes == 0) {
        for (int64_t off = 0; off < nbytes; off += inst->slot_bytes) {
            const int64_t chunk = std::min<int64_t>(inst->slot_bytes, nbytes - off);
            const bool last = (off + chunk >= nbytes);
            const int nb = choose_blocks((chunk + 15) >> 4, 0, inst->max_blocks);
            cu_all_gather_kernel<<<nb, kArThreads, 0, stream>>>(
                reinterpret_cast<const uint8_t*>(a->t[0].data) + off,
                reinterpret_cast<uint8_t*>(a->t[1].data) + off,
                inst->peers, inst->my_seq, chunk, nbytes, 0, inst->slot16,
                inst->rank, inst->world,
                last ? early_gate : nullptr, last ? inst->my_gate_ctr : nullptr);
        }
        return early_gate ? RAD_LINK_ENDED : RAD_OK;
    }

    /* Row-interleaved gather: window on whole rows so output offsets align cleanly. */
    if (nbytes % row_bytes != 0) return RAD_E_SHAPE;
    const int64_t total_rows = nbytes / row_bytes;
    const int64_t rows_per_win = std::max<int64_t>(1, inst->slot_bytes / row_bytes);
    for (int64_t r0 = 0; r0 < total_rows; r0 += rows_per_win) {
        const int64_t rc = std::min<int64_t>(rows_per_win, total_rows - r0);
        const bool last = (r0 + rc >= total_rows);
        const int64_t cb = rc * row_bytes;
        const int nb = choose_blocks((cb + 15) >> 4, 0, inst->max_blocks);
        cu_all_gather_kernel<<<nb, kArThreads, 0, stream>>>(
            reinterpret_cast<const uint8_t*>(a->t[0].data) + r0 * row_bytes,
            reinterpret_cast<uint8_t*>(a->t[1].data) + r0 * (int64_t)inst->world * row_bytes,
            inst->peers, inst->my_seq, cb, 0, row_bytes, inst->slot16, inst->rank, inst->world,
            last ? early_gate : nullptr, last ? inst->my_gate_ctr : nullptr);
    }
    return early_gate ? RAD_LINK_ENDED : RAD_OK;
}

namespace {

template <int MODE>
int launch_ar_rmsnorm_common(const RadArgs* a, RadStream s,
                             const RadTensor* x, const RadTensor* res, const RadTensor* w,
                             const RadTensor* w_post, const RadTensor* scalar,
                             const RadTensor* out_bf16,
                             const RadTensor* q, const RadTensor* sc) {
    const auto* inst = reinterpret_cast<const CuArInst*>(a ? a->instance : nullptr);
    if (!inst) return RAD_E_STATE;
    if (!x || !x->data || !w || !w->data) return RAD_E_INVAL;
    if (x->dtype != RAD_BF16) return RAD_E_DTYPE;
    if (w->dtype != RAD_BF16 && w->dtype != RAD_F32) return RAD_E_DTYPE;
    if (res && res->data && res->dtype != RAD_BF16) return RAD_E_DTYPE;
    if (w_post && w_post->data && w_post->dtype != RAD_BF16 && w_post->dtype != RAD_F32)
        return RAD_E_DTYPE;

    const int64_t M = rad_param_geti(a->p, a->n_p, "M", x->rank >= 2 ? x->shape[0] : 1);
    const int64_t n = rad_param_geti(a->p, a->n_p, "n", x->rank >= 2 ? x->shape[1] : x->shape[0]);
    if (M <= 0) return RAD_OK;
    if (n <= 0 || (n & 7) != 0) return RAD_E_SHAPE;
    if constexpr (MODE == 1 || MODE == 2 || MODE == 4) {
        if ((n & 127) != 0) return RAD_E_SHAPE;
    } else if constexpr (MODE == 3) {
        if ((n & 255) != 0) return RAD_E_SHAPE;
    } else if constexpr (MODE == 5) {
        if ((n & 15) != 0) return RAD_E_SHAPE;
    }

    const int64_t row_w16 = n >> 3;
    const int max_blk_by_slot = (int)std::min<int64_t>(inst->slot16 / row_w16, inst->max_blocks);
    if (max_blk_by_slot < 1) return RAD_E_SCRATCH;

    const int overlap = (int)rad_param_geti(a->p, a->n_p, "overlap", 0);
    const int wire    = (int)rad_param_geti(a->p, a->n_p, "wire", 0);
    const int nb_cap  = std::min<int>(max_blk_by_slot, overlap ? kOverlapBlk : inst->max_blocks);
    const int nb      = (int)std::min<int64_t>(M, nb_cap);

    const float eps  = (float)rad_param_getf(a->p, a->n_p, "eps", 1e-6);
    const float wadd = (float)rad_param_getf(a->p, a->n_p, "wadd", 0.0);

    const int rp = (res && res->data && res->rank >= 2 && res->stride[0] > 0)
                       ? (int)res->stride[0] : (int)n;
    const int yp = (out_bf16 && out_bf16->data && out_bf16->rank >= 2 && out_bf16->stride[0] > 0)
                       ? (int)out_bf16->stride[0] : (int)n;
    const int qp = (q && q->data && q->rank >= 2 && q->stride[0] > 0)
                       ? (int)q->stride[0] : (int)n;
    const int grp = (MODE == 3) ? 256 : 128;
    const int sp = (MODE == 5) ? 1
                 : ((sc && sc->data && sc->rank >= 2 && sc->stride[0] > 0)
                        ? (int)sc->stride[0] : (int)(n / grp));

    const cudaStream_t stream = reinterpret_cast<cudaStream_t>(s);
    const bool use_ti8 = (wire == 6) && ((n & 31) == 0);
    if (use_ti8) {
        cu_ar_rmsnorm_fused_kernel<MODE, true><<<nb, kNormThreads, 0, stream>>>(
            reinterpret_cast<uint16_t*>(x->data),
            (res && res->data) ? reinterpret_cast<uint16_t*>(res->data) : nullptr,
            w->data, w->dtype == RAD_F32,
            (w_post && w_post->data) ? w_post->data : nullptr,
            (w_post && w_post->data && w_post->dtype == RAD_F32),
            (scalar && scalar->data) ? scalar->data : nullptr,
            (scalar && scalar->data && scalar->dtype == RAD_F32),
            (out_bf16 && out_bf16->data) ? reinterpret_cast<uint16_t*>(out_bf16->data) : nullptr,
            (q && q->data) ? q->data : nullptr,
            (sc && sc->data) ? reinterpret_cast<float*>(sc->data) : nullptr,
            inst->peers, inst->my_seq,
            (int)M, (int)n, eps, wadd, rp, yp, qp, sp,
            inst->slot16, inst->rank, inst->world);
    } else {
        cu_ar_rmsnorm_fused_kernel<MODE, false><<<nb, kNormThreads, 0, stream>>>(
            reinterpret_cast<uint16_t*>(x->data),
            (res && res->data) ? reinterpret_cast<uint16_t*>(res->data) : nullptr,
            w->data, w->dtype == RAD_F32,
            (w_post && w_post->data) ? w_post->data : nullptr,
            (w_post && w_post->data && w_post->dtype == RAD_F32),
            (scalar && scalar->data) ? scalar->data : nullptr,
            (scalar && scalar->data && scalar->dtype == RAD_F32),
            (out_bf16 && out_bf16->data) ? reinterpret_cast<uint16_t*>(out_bf16->data) : nullptr,
            (q && q->data) ? q->data : nullptr,
            (sc && sc->data) ? reinterpret_cast<float*>(sc->data) : nullptr,
            inst->peers, inst->my_seq,
            (int)M, (int)n, eps, wadd, rp, yp, qp, sp,
            inst->slot16, inst->rank, inst->world);
    }
    return RAD_OK;
}

}  // namespace

extern "C" int cu_rad_ar_rmsnorm(const RadArgs* a, RadStream s) {
    if (!a || a->n_t < 4) return RAD_E_INVAL;
    return launch_ar_rmsnorm_common<0>(a, s, &a->t[0], &a->t[1], &a->t[2], nullptr, nullptr,
                                       &a->t[3], nullptr, nullptr);
}

extern "C" int cu_rad_ar_sandwich_rmsnorm(const RadArgs* a, RadStream s) {
    if (!a || a->n_t < 4) return RAD_E_INVAL;
    const RadTensor* w_post = a->n_t >= 5 ? &a->t[4] : nullptr;
    const RadTensor* scalar = a->n_t >= 6 ? &a->t[5] : nullptr;
    return launch_ar_rmsnorm_common<0>(a, s, &a->t[0], &a->t[1], &a->t[2], w_post, scalar,
                                       &a->t[3], nullptr, nullptr);
}

extern "C" int cu_rad_ar_rmsnorm_quant_fp8(const RadArgs* a, RadStream s) {
    if (!a || a->n_t < 5) return RAD_E_INVAL;
    const RadTensor* ob = a->n_t >= 6 ? &a->t[5] : nullptr;
    return launch_ar_rmsnorm_common<1>(a, s, &a->t[0], &a->t[1], &a->t[2], nullptr, nullptr,
                                       ob, &a->t[3], &a->t[4]);
}

extern "C" int cu_rad_ar_rmsnorm_post_quant_fp8(const RadArgs* a, RadStream s) {
    if (!a || a->n_t < 7) return RAD_E_INVAL;
    return launch_ar_rmsnorm_common<1>(a, s, &a->t[0], &a->t[1], &a->t[2], &a->t[6], nullptr,
                                       &a->t[5], &a->t[3], &a->t[4]);
}

extern "C" int cu_rad_ar_rmsnorm_had_quant_i8g(const RadArgs* a, RadStream s) {
    if (!a || a->n_t < 5) return RAD_E_INVAL;
    const int64_t group = rad_param_geti(a->p, a->n_p, "group", 128);
    const RadTensor* ob = a->n_t >= 6 ? &a->t[5] : nullptr;
    if (group == 256) {
        return launch_ar_rmsnorm_common<3>(a, s, &a->t[0], &a->t[1], &a->t[2], nullptr, nullptr,
                                           ob, &a->t[3], &a->t[4]);
    }
    if (group == 128) {
        return launch_ar_rmsnorm_common<2>(a, s, &a->t[0], &a->t[1], &a->t[2], nullptr, nullptr,
                                           ob, &a->t[3], &a->t[4]);
    }
    return RAD_E_UNSUPPORTED;
}

extern "C" int cu_rad_ar_rmsnorm_quant_i8g(const RadArgs* a, RadStream s) {
    if (!a || a->n_t < 5) return RAD_E_INVAL;
    const RadTensor* ob     = a->n_t >= 6 ? &a->t[5] : nullptr;
    const RadTensor* w_post = a->n_t >= 7 ? &a->t[6] : nullptr;
    const RadTensor* scalar = a->n_t >= 8 ? &a->t[7] : nullptr;
    return launch_ar_rmsnorm_common<4>(a, s, &a->t[0], &a->t[1], &a->t[2], w_post, scalar,
                                       ob, &a->t[3], &a->t[4]);
}

extern "C" int cu_rad_ar_rmsnorm_quant_i8(const RadArgs* a, RadStream s) {
    if (!a || a->n_t < 5) return RAD_E_INVAL;
    const RadTensor* ob     = a->n_t >= 6 ? &a->t[5] : nullptr;
    const RadTensor* w_post = a->n_t >= 7 ? &a->t[6] : nullptr;
    const RadTensor* scalar = a->n_t >= 8 ? &a->t[7] : nullptr;
    return launch_ar_rmsnorm_common<5>(a, s, &a->t[0], &a->t[1], &a->t[2], w_post, scalar,
                                       ob, &a->t[3], &a->t[4]);
}

/* ---- Fused MoE-Gather + AR + HC / RMSNorm+FWHT128 / mHC launches ---- */

extern "C" int64_t cu_rad_ar_gather_inv_scratch(const RadArgs* a) {
    if (!a) return 0;
    const int64_t M     = rad_param_geti(a->p, a->n_p, "M", 0);
    const int64_t top_k = rad_param_geti(a->p, a->n_p, "top_k", 0);
    if (M <= 0 || top_k <= 0) return 0;
    const int64_t raw = M * top_k * (int64_t)sizeof(int32_t);
    return (raw + 255) & ~255ll;
}

extern "C" int cu_rad_ar_hc_write(const RadArgs* a, RadStream s) {
    const auto* inst = reinterpret_cast<const CuArInst*>(a ? a->instance : nullptr);
    if (!inst) return RAD_E_STATE;
    if (!a || a->n_t < 3 || !a->t[0].data || !a->t[1].data || !a->t[2].data) return RAD_E_INVAL;
    const RadTensor &Y = a->t[0], &Inj = a->t[1], &H = a->t[2];
    if (Y.dtype != RAD_BF16 || Inj.dtype != RAD_BF16 || H.dtype != RAD_BF16) return RAD_E_DTYPE;
    const int64_t M  = rad_param_geti(a->p, a->n_p, "M", Y.rank >= 2 ? Y.shape[0] : 1);
    const int64_t n  = rad_param_geti(a->p, a->n_p, "n", Y.rank >= 2 ? Y.shape[1] : Y.shape[0]);
    const int64_t hc = rad_param_geti(a->p, a->n_p, "hc", 2);
    if (M <= 0) return RAD_OK;
    if (n <= 0 || (n & 7) != 0 || hc < 2 || hc > 8) return RAD_E_SHAPE;
    const int64_t row_w16 = n >> 3;
    const int nb_cap = (int)std::min<int64_t>(inst->slot16 / row_w16, inst->max_blocks);
    if (nb_cap < 1) return RAD_E_SCRATCH;
    const int nb = (int)std::min<int64_t>(M, nb_cap);
    const int irow = (Inj.rank >= 2 && Inj.stride[0] > 0) ? (int)Inj.stride[0] : (int)hc;
    const int hrow = (H.rank >= 2 && H.stride[0] > 0) ? (int)H.stride[0] : (int)(hc * n);
    cu_ar_hc_write_kernel<<<nb, kArThreads, 0, reinterpret_cast<cudaStream_t>(s)>>>(
        nullptr, nullptr, false, nullptr, nullptr, nullptr, 0, 0, 0, 0, 0, false,
        reinterpret_cast<uint16_t*>(Y.data), reinterpret_cast<const uint16_t*>(Inj.data),
        reinterpret_cast<uint16_t*>(H.data), inst->peers, inst->my_seq,
        (int)M, (int)n, (int)hc, irow, hrow, inst->slot16, inst->rank, inst->world);
    return RAD_OK;
}

extern "C" int cu_rad_ar_gather_hc_write(const RadArgs* a, RadStream s) {
    const auto* inst = reinterpret_cast<const CuArInst*>(a ? a->instance : nullptr);
    if (!inst) return RAD_E_STATE;
    if (!a || a->n_t < 8) return RAD_E_INVAL;
    const RadTensor &YE = a->t[0], &EW = a->t[1], &SO = a->t[2];
    const RadTensor &SH = a->t[3], &SG = a->t[4];
    const RadTensor &Y  = a->t[5], &Inj = a->t[6], &H = a->t[7];
    if (!YE.data || !EW.data || !SO.data || !Y.data || !Inj.data || !H.data) return RAD_E_INVAL;
    if (YE.dtype != RAD_BF16 || Y.dtype != RAD_BF16 || Inj.dtype != RAD_BF16 || H.dtype != RAD_BF16)
        return RAD_E_DTYPE;
    if ((EW.dtype != RAD_BF16 && EW.dtype != RAD_F32) || SO.dtype != RAD_I32) return RAD_E_DTYPE;

    const int64_t M     = rad_param_geti(a->p, a->n_p, "M", Y.rank >= 2 ? Y.shape[0] : 1);
    const int64_t n     = rad_param_geti(a->p, a->n_p, "n", Y.rank >= 2 ? Y.shape[1] : Y.shape[0]);
    const int64_t hc    = rad_param_geti(a->p, a->n_p, "hc", 2);
    const int64_t top_k = rad_param_geti(a->p, a->n_p, "top_k", 1);
    if (M <= 0) return RAD_OK;
    if (n <= 0 || (n & 7) != 0 || hc < 2 || hc > 8 || top_k < 1 || top_k > 64) return RAD_E_SHAPE;

    const int64_t T = M * top_k;
    const int64_t inv_bytes = (T * (int64_t)sizeof(int32_t) + 255) & ~255ll;
    if (!a->scratch || a->scratch_bytes < inv_bytes) return RAD_E_SCRATCH;

    const int64_t row_w16 = n >> 3;
    const int nb_cap = (int)std::min<int64_t>(inst->slot16 / row_w16, inst->max_blocks);
    if (nb_cap < 1) return RAD_E_SCRATCH;
    const int nb = (int)std::min<int64_t>(M, nb_cap);

    const cudaStream_t stream = reinterpret_cast<cudaStream_t>(s);
    auto* inv = reinterpret_cast<int32_t*>(a->scratch);
    if (cudaMemsetAsync(inv, 0xff, (size_t)T * sizeof(int32_t), stream) != cudaSuccess) {
        (void)cudaGetLastError();
        return RAD_E_DEVICE;
    }
    const unsigned igrid = (unsigned)((T + 255) / 256);
    cu_moe_build_inv_kernel<<<igrid > 0 ? igrid : 1u, 256, 0, stream>>>(
        reinterpret_cast<const int32_t*>(SO.data), inv, (int)T);

    const char* act = rad_param_gets(a->p, a->n_p, "act", "none");
    const bool act_sig = act && std::strcmp(act, "sigmoid") == 0;
    const int ye_ld = (YE.rank >= 2 && YE.stride[0] > 0) ? (int)YE.stride[0] : (int)n;
    const int ew_ld = (EW.rank >= 2 && EW.stride[0] > 0) ? (int)EW.stride[0] : (int)top_k;
    const int sh_ld = (SH.data && SH.rank >= 2 && SH.stride[0] > 0) ? (int)SH.stride[0] : (int)n;
    const int sg_ld = (SG.data && SG.rank >= 2 && SG.stride[0] > 0) ? (int)SG.stride[0] : 1;
    const int irow  = (Inj.rank >= 2 && Inj.stride[0] > 0) ? (int)Inj.stride[0] : (int)hc;
    const int hrow  = (H.rank >= 2 && H.stride[0] > 0) ? (int)H.stride[0] : (int)(hc * n);

    cu_ar_hc_write_kernel<<<nb, kArThreads, 0, stream>>>(
        reinterpret_cast<const uint16_t*>(YE.data), EW.data, EW.dtype == RAD_F32, inv,
        SH.data ? reinterpret_cast<const uint16_t*>(SH.data) : nullptr,
        SG.data ? reinterpret_cast<const uint16_t*>(SG.data) : nullptr,
        ye_ld, ew_ld, sh_ld, sg_ld, (int)top_k, act_sig,
        reinterpret_cast<uint16_t*>(Y.data), reinterpret_cast<const uint16_t*>(Inj.data),
        reinterpret_cast<uint16_t*>(H.data), inst->peers, inst->my_seq,
        (int)M, (int)n, (int)hc, irow, hrow, inst->slot16, inst->rank, inst->world);
    return RAD_OK;
}

extern "C" int cu_rad_ar_gather_rmsnorm_had_quant_i8g(const RadArgs* a, RadStream s) {
    const auto* inst = reinterpret_cast<const CuArInst*>(a ? a->instance : nullptr);
    if (!inst) return RAD_E_STATE;
    if (!a || a->n_t < 6) return RAD_E_INVAL;
    const RadTensor &YE = a->t[0], &EW = a->t[1], &SO = a->t[2];
    const RadTensor &W  = a->t[3], &Q  = a->t[4], &SC = a->t[5];
    const RadTensor* OB = a->n_t >= 7 ? &a->t[6] : nullptr;
    const RadTensor* XO = a->n_t >= 8 ? &a->t[7] : nullptr;
    if (!YE.data || !EW.data || !SO.data || !W.data || !Q.data || !SC.data) return RAD_E_INVAL;
    if (YE.dtype != RAD_BF16 || (W.dtype != RAD_BF16 && W.dtype != RAD_F32) ||
        (EW.dtype != RAD_BF16 && EW.dtype != RAD_F32) || SO.dtype != RAD_I32)
        return RAD_E_DTYPE;

    const int64_t M     = rad_param_geti(a->p, a->n_p, "M", Q.rank >= 2 ? Q.shape[0] : 1);
    const int64_t n     = rad_param_geti(a->p, a->n_p, "n", Q.rank >= 2 ? Q.shape[1] : Q.shape[0]);
    const int64_t top_k = rad_param_geti(a->p, a->n_p, "top_k", 1);
    const int64_t group = rad_param_geti(a->p, a->n_p, "group", 128);
    const int inv_given = (int)rad_param_geti(a->p, a->n_p, "inv_given", 0);
    if (M <= 0) return RAD_OK;
    if (n <= 0 || (group != 128 && group != 256) || (n % group) != 0 || top_k < 1 || top_k > 64)
        return RAD_E_SHAPE;

    const int64_t row_w16 = n >> 3;
    const int nb_cap = (int)std::min<int64_t>(inst->slot16 / row_w16, inst->max_blocks);
    if (nb_cap < 1) return RAD_E_SCRATCH;
    const int overlap = (int)rad_param_geti(a->p, a->n_p, "overlap", 0);
    const int nb = (int)std::min<int64_t>(M, std::min<int>(nb_cap, overlap ? kOverlapBlk : kMaxBlocks));

    const cudaStream_t stream = reinterpret_cast<cudaStream_t>(s);
    const int32_t* inv = nullptr;
    if (inv_given) {
        inv = reinterpret_cast<const int32_t*>(SO.data);
    } else {
        const int64_t T = M * top_k;
        const int64_t inv_bytes = (T * (int64_t)sizeof(int32_t) + 255) & ~255ll;
        if (!a->scratch || a->scratch_bytes < inv_bytes) return RAD_E_SCRATCH;
        auto* inv_w = reinterpret_cast<int32_t*>(a->scratch);
        if (cudaMemsetAsync(inv_w, 0xff, (size_t)T * sizeof(int32_t), stream) != cudaSuccess) {
            (void)cudaGetLastError();
            return RAD_E_DEVICE;
        }
        const unsigned igrid = (unsigned)((T + 255) / 256);
        cu_moe_build_inv_kernel<<<igrid > 0 ? igrid : 1u, 256, 0, stream>>>(
            reinterpret_cast<const int32_t*>(SO.data), inv_w, (int)T);
        inv = inv_w;
    }

    const float eps  = (float)rad_param_getf(a->p, a->n_p, "eps", 1e-6);
    const float wadd = (float)rad_param_getf(a->p, a->n_p, "wadd", 0.0);
    const int ye_ld = (YE.rank >= 2 && YE.stride[0] > 0) ? (int)YE.stride[0] : (int)n;
    const int ew_ld = (EW.rank >= 2 && EW.stride[0] > 0) ? (int)EW.stride[0] : (int)top_k;
    const int qp = (Q.rank >= 2 && Q.stride[0] > 0) ? (int)Q.stride[0] : (int)n;
    const int sp = (SC.rank >= 2 && SC.stride[0] > 0) ? (int)SC.stride[0] : (int)(n / group);
    const int yp = (OB && OB->data && OB->rank >= 2 && OB->stride[0] > 0) ? (int)OB->stride[0] : (int)n;
    const int xp = (XO && XO->data && XO->rank >= 2 && XO->stride[0] > 0) ? (int)XO->stride[0] : (int)n;

    if (group == 256) {
        cu_ar_gather_rmsnorm_had_i8g_kernel<2><<<nb, kNormThreads, 0, stream>>>(
            reinterpret_cast<const uint16_t*>(YE.data), EW.data, EW.dtype == RAD_F32,
            inv, ye_ld, ew_ld, (int)top_k, W.data, W.dtype == RAD_F32,
            reinterpret_cast<int8_t*>(Q.data), reinterpret_cast<float*>(SC.data),
            (OB && OB->data) ? reinterpret_cast<uint16_t*>(OB->data) : nullptr,
            (XO && XO->data) ? reinterpret_cast<uint16_t*>(XO->data) : nullptr,
            inst->peers, inst->my_seq, (int)M, (int)n, eps, wadd, qp, sp, yp, xp,
            inst->slot16, inst->rank, inst->world);
    } else {
        cu_ar_gather_rmsnorm_had_i8g_kernel<1><<<nb, kNormThreads, 0, stream>>>(
            reinterpret_cast<const uint16_t*>(YE.data), EW.data, EW.dtype == RAD_F32,
            inv, ye_ld, ew_ld, (int)top_k, W.data, W.dtype == RAD_F32,
            reinterpret_cast<int8_t*>(Q.data), reinterpret_cast<float*>(SC.data),
            (OB && OB->data) ? reinterpret_cast<uint16_t*>(OB->data) : nullptr,
            (XO && XO->data) ? reinterpret_cast<uint16_t*>(XO->data) : nullptr,
            inst->peers, inst->my_seq, (int)M, (int)n, eps, wadd, qp, sp, yp, xp,
            inst->slot16, inst->rank, inst->world);
    }
    return RAD_OK;
}

extern "C" int cu_rad_ar_mhc_post(const RadArgs* a, RadStream s) {
    const auto* inst = reinterpret_cast<const CuArInst*>(a ? a->instance : nullptr);
    if (!inst) return RAD_E_STATE;
    if (!a || a->n_t < 5) return RAD_E_INVAL;
    const RadTensor &X = a->t[0], &H = a->t[1], &P = a->t[2], &C = a->t[3], &O = a->t[4];
    if (!X.data || !H.data || !P.data || !C.data || !O.data) return RAD_E_INVAL;
    if (X.dtype != RAD_BF16 || H.dtype != RAD_BF16 || O.dtype != RAD_BF16 ||
        P.dtype != RAD_F32 || C.dtype != RAD_F32)
        return RAD_E_DTYPE;
    const int64_t M  = rad_param_geti(a->p, a->n_p, "M", X.rank >= 2 ? X.shape[0] : 1);
    const int64_t n  = rad_param_geti(a->p, a->n_p, "n", X.rank >= 2 ? X.shape[1] : X.shape[0]);
    const int64_t hc = rad_param_geti(a->p, a->n_p, "hc", 2);
    if (M <= 0) return RAD_OK;
    if (n <= 0 || (n & 7) != 0 || hc < 2 || hc > 8) return RAD_E_SHAPE;
    const int64_t row_w16 = n >> 3;
    const int nb_cap = (int)std::min<int64_t>(inst->slot16 / row_w16, inst->max_blocks);
    if (nb_cap < 1) return RAD_E_SCRATCH;
    const int nb = (int)std::min<int64_t>(M, nb_cap);
    const int hrow = (H.rank >= 2 && H.stride[0] > 0) ? (int)H.stride[0] : (int)(hc * n);
    const int orow = (O.rank >= 2 && O.stride[0] > 0) ? (int)O.stride[0] : (int)(hc * n);
    const int prow = (P.rank >= 2 && P.stride[0] > 0) ? (int)P.stride[0] : (int)hc;
    const int crow = (C.rank >= 2 && C.stride[0] > 0) ? (int)C.stride[0] : (int)(hc * hc);
    cu_ar_mhc_post_kernel<<<nb, kArThreads, 0, reinterpret_cast<cudaStream_t>(s)>>>(
        reinterpret_cast<uint16_t*>(X.data), reinterpret_cast<const uint16_t*>(H.data),
        reinterpret_cast<const float*>(P.data), reinterpret_cast<const float*>(C.data),
        reinterpret_cast<uint16_t*>(O.data), inst->peers, inst->my_seq,
        (int)M, (int)n, (int)hc, hrow, orow, prow, crow,
        inst->slot16, inst->rank, inst->world);
    return RAD_OK;
}
