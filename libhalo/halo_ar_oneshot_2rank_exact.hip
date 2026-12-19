// halo_ar_oneshot_2rank_exact.hip: halo_ar_oneshot_2rank_exact -- multi-block one-shot P2P-BAR
// all-reduce, exactly two ranks, for gfx11 (RDNA3 / RDNA3.5, PCIe). One-shot: each rank pushes
// its whole input, so scratch is sized by the full message and there is no ring or reduce-scatter
// stage. Two ranks is a hard constraint: the handshake is one peer flag per block. Pure HIP behind
// the C ABI in halo.h; the caller passes raw pointers, element count, dtype and stream.
//
// Design:
//  * Push: each rank writes its input into the peer's IPC scratch, then reduces local input +
//    peer data (now in its own scratch) into out. Only scratch and flags are IPC-shared; input and
//    output stay local, so graph capture needs no buffer registration.
//  * Multi-block with per-chunk flags and no grid barrier: block b owns a contiguous chunk of 16B
//    words, pushes it, sets peer_flags[b], spins on my_flags[b] and reduces its chunk.
//  * Decode/verify register form (ar_oneshot_2rank_exact_reg, ar_hc_write_reg,
//    ar_gather_hc_write_reg): wakes the idle PCIe P2P link up front, preloads local operands before
//    the sequence atomic returns, and uses halo_ar_word_handshake (LDS-only barriers, relaxed flag
//    poll, register-cached peer word so uncached scratch is read once instead of twice).
//  * Prefill lossless coded + staged form (ar_hc_write_coded, ar_hc_write_coded_staged): packs
//    bf16 chunks to ~12.1 bits/value losslessly (bit-identical) and pipelines S stages per block
//    so PCIe P2P pushes overlap local VRAM reduce + HC stream updates.
//  * Chained launch forms (r4dchain) drop AQL hardware barriers at decode heights.
#include "halo.h"
#include "halo_chain.h"
#include "halo_ar_seq.h"
#include "halo_ar_hc.h"      // the gather word and the hc write word, shared with the rotated wire
#include "halo_ar_arc.h"     // lossless 12.1-bit/bf16 chunk codec for coded pushes
#include <hip/hip_fp16.h>
#include <hip/hip_bf16.h>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <new>
#include <stdexcept>
#include <string>

#define HALO_AR_SPIN_MAX 4000000000ULL
#define HALO_AR_MAX_BLOCKS 512
#define HIPOK(e) do { hipError_t _e = (e); if (_e == hipErrorOutOfMemory) throw std::bad_alloc(); \
    if (_e != hipSuccess) \
        throw std::runtime_error(std::string("hip: ") + hipGetErrorString(_e)); } while (0)

__device__ __forceinline__ void store_sys_rel(unsigned int* p, unsigned int v) {
  __hip_atomic_store(p, v, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
}
__device__ __forceinline__ unsigned int load_sys_acq(const unsigned int* p) {
  return __hip_atomic_load(p, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM);
}
__device__ __forceinline__ float rd_to_f(const float& x) { return x; }
__device__ __forceinline__ float rd_to_f(const __half& x) { return __half2float(x); }
__device__ __forceinline__ float rd_to_f(const __hip_bfloat16& x) { return (float)x; }
__device__ __forceinline__ void rd_from_f(float v, float& o) { o = v; }
__device__ __forceinline__ void rd_from_f(float v, __half& o) { o = __float2half(v); }
__device__ __forceinline__ void rd_from_f(float v, __hip_bfloat16& o) { o = (__hip_bfloat16)v; }

// Vectorised 128-bit add: an int4 packs LANES elements of T, summed in fp32.
template <typename T, int LANES>
__device__ __forceinline__ int4 vadd(const int4& a, const int4& b) {
  int4 r;
  const T* pa = reinterpret_cast<const T*>(&a);
  const T* pb = reinterpret_cast<const T*>(&b);
  T* pr = reinterpret_cast<T*>(&r);
#pragma unroll
  for (int j = 0; j < LANES; ++j) rd_from_f(rd_to_f(pa[j]) + rd_to_f(pb[j]), pr[j]);
  return r;
}

// Multi-block one-shot all-reduce (general form).
template <typename T, int LANES, class CH>
__global__ void halo_ar_oneshot_2rank_exact_kernel(
    const int4* __restrict__ in4, int4* peer_base, const int4* my_base, int4* __restrict__ out4,
    unsigned int* peer_flags, unsigned int* my_flags, unsigned int* seq_ctrs,
    int n16, int slot_stride16, int drain, int acq, unsigned int nbw) {
  if (CH::on) halo_chain_wait();
  const int b = blockIdx.x, nb = gridDim.x, tid = threadIdx.x, nt = blockDim.x;
  __shared__ unsigned int s_seq, s_slot;
  halo_ar_seq_take(seq_ctrs, nbw, s_seq, s_slot);   // device-resident, replay-safe
  const unsigned int s = s_seq;
  const int slot = (int)s_slot;
  int4* ps = peer_base + (size_t)slot * slot_stride16;
  const int4* ms = my_base + (size_t)slot * slot_stride16;

  const int w = (n16 + nb - 1) / nb;      // 16B words per block
  const int start = b * w;
  int end = start + w; if (end > n16) end = n16;
  unsigned int hck = 0u;   // the push check (halo_ar_seq.h)

  if (drain == 4) {
    if (tid == 0) store_sys_rel(&peer_flags[b], s);
    const unsigned long long t0 = wall_clock64();
    while (wall_clock64() - t0 < 2000ull) __builtin_amdgcn_s_sleep(8);   // 100 MHz: 20 us
  }
  {
    int k = start + tid;
    for (; k + 3 * nt < end; k += 4 * nt) {
      int4 v0 = in4[k], v1 = in4[k + nt], v2 = in4[k + 2 * nt], v3 = in4[k + 3 * nt];
      ps[k] = v0; ps[k + nt] = v1; ps[k + 2 * nt] = v2; ps[k + 3 * nt] = v3;
      hck += halo_archk_u4(v0, 4u * (unsigned)k) + halo_archk_u4(v1, 4u * (unsigned)(k + nt)) +
             halo_archk_u4(v2, 4u * (unsigned)(k + 2 * nt)) + halo_archk_u4(v3, 4u * (unsigned)(k + 3 * nt));
    }
    for (; k < end; k += nt) { const int4 v = in4[k]; ps[k] = v; hck += halo_archk_u4(v, 4u * (unsigned)k); }
  }
  halo_archk_put(hck, peer_flags, nbw, (unsigned)slot, (unsigned)b, s, drain == 4);
  if (drain == 1) __threadfence_system();
  else if (drain == 3) halo_ar_wait_stores();
  __syncthreads();
  if (tid == 0) {
    if (drain == 2) __threadfence_system();
    if (drain != 4) store_sys_rel(&peer_flags[b], s);
    unsigned long long z = 0;
    while (halo_ar_seq_behind(load_sys_acq(&my_flags[b]), s)) {
      if (++z > HALO_AR_SPIN_MAX) __builtin_trap();
    }
  }
  __syncthreads();
  if (acq) __threadfence_system();
  halo_archk_wait(my_flags, nbw, (unsigned)slot, (unsigned)b, s, [&](unsigned int& h) {
    for (int k = start + tid; k < end; k += nt) h += halo_archk_u4(ms[k], 4u * (unsigned)k);
  });
  {
    int k = start + tid;
    for (; k + 3 * nt < end; k += 4 * nt) {
      out4[k]          = vadd<T, LANES>(in4[k],          ms[k]);
      out4[k + nt]     = vadd<T, LANES>(in4[k + nt],     ms[k + nt]);
      out4[k + 2 * nt] = vadd<T, LANES>(in4[k + 2 * nt], ms[k + 2 * nt]);
      out4[k + 3 * nt] = vadd<T, LANES>(in4[k + 3 * nt], ms[k + 3 * nt]);
    }
    for (; k < end; k += nt) out4[k] = vadd<T, LANES>(in4[k], ms[k]);
  }
  if (CH::on) halo_chain_done();
}

// Register-cached one-shot all-reduce for decode/verify messages where each thread owns <= 1 word:
// wakes the P2P link, preloads local input, and reads uncached peer scratch once via
// halo_ar_word_handshake.
template <typename T, int LANES, class CH>
__global__ void halo_ar_oneshot_2rank_exact_reg_kernel(
    const int4* __restrict__ in4, int4* peer_base, const int4* my_base, int4* __restrict__ out4,
    unsigned int* peer_flags, unsigned int* my_flags, unsigned int* seq_ctrs,
    int n16, int slot_stride16, int drain, unsigned int nbw) {
  halo_ar_link_wake(peer_flags, nbw);
  if (CH::on) halo_chain_wait();
  const int b = blockIdx.x, nb = gridDim.x, tid = threadIdx.x;
  __shared__ unsigned int s_seq, s_slot;
  const int w = (n16 + nb - 1) / nb;
  const int start = b * w;
  int end = start + w; if (end > n16) end = n16;
  const int k = start + tid;
  const bool live = k < end;
  const int4 v = live ? in4[k] : make_int4(0, 0, 0, 0);

  halo_ar_seq_take(seq_ctrs, nbw, s_seq, s_slot);
  const unsigned int s = s_seq;
  const int slot = (int)s_slot;
  int4* ps = peer_base + (size_t)slot * slot_stride16;
  const int4* ms = my_base + (size_t)slot * slot_stride16;

  int4 m = make_int4(0, 0, 0, 0);
  halo_ar_word_handshake(peer_flags, my_flags, nbw, (unsigned)slot, (unsigned)b, s, drain,
      [&](unsigned int& hh) {
        if (live) { ps[k] = v; hh = halo_archk_u4(v, 4u * (unsigned)k); }
      },
      [&](unsigned int& hh) {
        if (live) { m = ms[k]; hh += halo_archk_u4(m, 4u * (unsigned)k); }
      });

  if (live) out4[k] = vadd<T, LANES>(v, m);
  if (CH::on) halo_chain_done();
}

// Plain ar_hc_write kernel (general fallback).
template <class CH>
__global__ void halo_ar_hc_write_kernel(
    int4* __restrict__ y4, int4* peer_base, const int4* my_base, unsigned int* peer_flags,
    unsigned int* my_flags, unsigned int* seq_ctrs, const unsigned short* __restrict__ inj,
    unsigned short* __restrict__ h, int n16, int n, int hc, long irow, long hrow,
    int slot_stride16, int drain, int acq, unsigned int nbw, long long* gate,
    unsigned int* gate_ctr) {
  if (CH::on) halo_chain_wait();
  const int b = blockIdx.x, nb = gridDim.x, tid = threadIdx.x, nt = blockDim.x;
  __shared__ unsigned int s_seq, s_slot;
  const long long gate_word = halo_ar_link_word(gate, (unsigned int)tid);
  halo_ar_seq_take(seq_ctrs, nbw, s_seq, s_slot);   // device-resident, replay-safe
  const unsigned int s = s_seq;
  const int slot = (int)s_slot;
  int4* ps = peer_base + (size_t)slot * slot_stride16;
  const int4* ms = my_base + (size_t)slot * slot_stride16;

  const int w = (n16 + nb - 1) / nb;      // 16B words per block
  const int start = b * w;
  int end = start + w; if (end > n16) end = n16;
  unsigned int hck = 0u;   // the push check (halo_ar_seq.h)

  {
    int k = start + tid;
    for (; k + 3 * nt < end; k += 4 * nt) {
      int4 v0 = y4[k], v1 = y4[k + nt], v2 = y4[k + 2 * nt], v3 = y4[k + 3 * nt];
      ps[k] = v0; ps[k + nt] = v1; ps[k + 2 * nt] = v2; ps[k + 3 * nt] = v3;
      hck += halo_archk_u4(v0, 4u * (unsigned)k) + halo_archk_u4(v1, 4u * (unsigned)(k + nt)) +
             halo_archk_u4(v2, 4u * (unsigned)(k + 2 * nt)) + halo_archk_u4(v3, 4u * (unsigned)(k + 3 * nt));
    }
    for (; k < end; k += nt) { const int4 v = y4[k]; ps[k] = v; hck += halo_archk_u4(v, 4u * (unsigned)k); }
  }
  halo_archk_put(hck, peer_flags, nbw, (unsigned)slot, (unsigned)b, s);
  if (drain == 1) __threadfence_system();
  else if (drain == 3) halo_ar_wait_stores();
  __syncthreads();
  if (tid == 0) {
    if (drain == 2) __threadfence_system();
    store_sys_rel(&peer_flags[b], s);
    unsigned long long z = 0;
    while (halo_ar_seq_behind(load_sys_acq(&my_flags[b]), s)) {
      if (++z > HALO_AR_SPIN_MAX) __builtin_trap();
    }
  }
  __syncthreads();
  if (acq) __threadfence_system();
  halo_archk_wait(my_flags, nbw, (unsigned)slot, (unsigned)b, s, [&](unsigned int& h) {
    for (int k = start + tid; k < end; k += nt) h += halo_archk_u4(ms[k], 4u * (unsigned)k);
  });
  halo_ar_link_landed(gate, gate_word, gate_ctr, (unsigned int)nb, (unsigned int)tid);

  const int wpr = n >> 3;                 // 16B words a row
  for (int k = start + tid; k < end; k += nt) {
    const int4 r = vadd<__hip_bfloat16, 8>(y4[k], ms[k]);
    y4[k] = r;
    const int row = k / wpr, i0 = (k - row * wpr) * 8;
    halo_ar_hc_write_word(inj, h, row, i0, n, hc, irow, hrow,
                          reinterpret_cast<const unsigned short*>(&r));
  }
  if (CH::on) halo_chain_done();
}

/* inv[f] = i for every sorted row i holding slot f, -1 for a slot no row holds. */
__global__ void halo_ar_gather_inv_kernel(int* __restrict__ inv, const int* __restrict__ sorted,
                                          int T) {
  for (int x = threadIdx.x; x < T; x += blockDim.x) inv[x] = -1;
  __syncthreads();
  for (int i = threadIdx.x; i < T; i += blockDim.x) {
    const int f = sorted[i];
    if (f >= 0 && f < T) inv[f] = i;
  }
}

__global__ void halo_ar_gather_inv_clear_kernel(int* __restrict__ inv, int T) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < T) inv[i] = -1;
}

__global__ void halo_ar_gather_inv_scatter_kernel(int* __restrict__ inv,
                                                  const int* __restrict__ sorted, int T) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < T) {
    const int f = sorted[i];
    if (f >= 0 && f < T) inv[f] = i;
  }
}

static inline void halo_launch_gather_inv(int* inv, const int* sorted, int T, hipStream_t st) {
  if (T > 4096) {
    const int nb = (T + 255) / 256;
    halo_ar_gather_inv_clear_kernel<<<nb, 256, 0, st>>>(inv, T);
    halo_ar_gather_inv_scatter_kernel<<<nb, 256, 0, st>>>(inv, sorted, T);
  } else {
    halo_ar_gather_inv_kernel<<<1, 1024, 0, st>>>(inv, sorted, T);
  }
}

template <bool INV, class CH>
__global__ void halo_ar_gather_hc_write_kernel(
    int4* __restrict__ y4, int4* peer_base, const int4* my_base, unsigned int* peer_flags,
    unsigned int* my_flags, unsigned int* seq_ctrs, const unsigned short* __restrict__ inj,
    unsigned short* __restrict__ h, int n16, int n, int hc, long irow, long hrow,
    int slot_stride16, int drain, int acq, unsigned int nbw, HaloArGather G,
    const int* __restrict__ inv, long long* gate, unsigned int* gate_ctr) {
  if (CH::on) halo_chain_wait();
  const int b = blockIdx.x, nb = gridDim.x, tid = threadIdx.x, nt = blockDim.x;
  __shared__ unsigned int s_seq, s_slot;
  __shared__ int   s_i[HALO_ARG_ROWS * HALO_ARG_SLOTS];
  __shared__ float s_w[HALO_ARG_ROWS * HALO_ARG_SLOTS];
  __shared__ float s_g[HALO_ARG_ROWS];
  const long long gate_word = halo_ar_link_word(gate, (unsigned int)tid);
  halo_ar_seq_take(seq_ctrs, nbw, s_seq, s_slot);   // device-resident, replay-safe
  const unsigned int s = s_seq;
  const int slot = (int)s_slot;
  int4* ps = peer_base + (size_t)slot * slot_stride16;
  const int4* ms = my_base + (size_t)slot * slot_stride16;

  const int w = (n16 + nb - 1) / nb;      // 16B words per block
  const int start = b * w;
  int end = start + w; if (end > n16) end = n16;
  unsigned int hck = 0u;   // the push check (halo_ar_seq.h)
  const int wpr = n >> 3;                 // 16B words a row
  const int row_lo = start / wpr;
  const int nrow = end > start ? (end - 1) / wpr - row_lo + 1 : 0;
  const int K = G.top_k;

  if (!INV) {
    for (int x = tid; x < nrow * K; x += nt) s_i[x] = -1;
    __syncthreads();
    {
      const int lo = row_lo * K, hi = (row_lo + nrow) * K;
      for (int i = tid; i < G.T; i += nt) {
        const int f = G.sorted[i];
        if (f >= lo && f < hi) s_i[f - lo] = i;
      }
    }
    for (int x = tid; x < nrow * K; x += nt)
      s_w[x] = bf2f(G.ew[(long)(row_lo + x / K) * G.ew_ld + x % K]);
    if (G.sh)
      for (int r = tid; r < nrow; r += nt) {
        const float v0 = bf2f(G.sg[(long)(row_lo + r) * G.sg_ld]);
        s_g[r] = G.sig ? (1.0f / (1.0f + __expf(-v0))) : v0;
      }
    __syncthreads();
  }

  for (int k = start + tid; k < end; k += nt) {
    const int row = k / wpr, i0 = (k - row * wpr) * 8;
    const int4 out = halo_ar_gather_word<INV>(G, inv, s_i, s_w, s_g, row, row - row_lo, i0);
    y4[k] = out;
    ps[k] = out;
    hck += halo_archk_u4(out, 4u * (unsigned)k);
  }
  halo_archk_put(hck, peer_flags, nbw, (unsigned)slot, (unsigned)b, s);
  if (drain == 1) __threadfence_system();
  else if (drain == 3) halo_ar_wait_stores();
  __syncthreads();
  if (tid == 0) {
    if (drain == 2) __threadfence_system();
    store_sys_rel(&peer_flags[b], s);
    unsigned long long z = 0;
    while (halo_ar_seq_behind(load_sys_acq(&my_flags[b]), s)) {
      if (++z > HALO_AR_SPIN_MAX) __builtin_trap();
    }
  }
  __syncthreads();
  if (acq) __threadfence_system();
  halo_archk_wait(my_flags, nbw, (unsigned)slot, (unsigned)b, s, [&](unsigned int& h) {
    for (int k = start + tid; k < end; k += nt) h += halo_archk_u4(ms[k], 4u * (unsigned)k);
  });
  halo_ar_link_landed(gate, gate_word, gate_ctr, (unsigned int)nb, (unsigned int)tid);

  for (int k = start + tid; k < end; k += nt) {
    const int4 r = vadd<__hip_bfloat16, 8>(y4[k], ms[k]);
    y4[k] = r;
    const int row = k / wpr, i0 = (k - row * wpr) * 8;
    halo_ar_hc_write_word(inj, h, row, i0, n, hc, irow, hrow,
                          reinterpret_cast<const unsigned short*>(&r));
  }
  if (CH::on) halo_chain_done();
}

// Register-cached decode/verify form of ar_hc_write: wakes P2P link, preloads y/inj/h before the
// sequence atomic returns, uses halo_ar_word_handshake (LDS-only barriers, relaxed flag poll,
// single read of uncached peer scratch).
template <class CH>
__global__ void halo_ar_hc_write_reg_kernel(
    int4* __restrict__ y4, int4* peer_base, const int4* my_base, unsigned int* peer_flags,
    unsigned int* my_flags, unsigned int* seq_ctrs, const unsigned short* __restrict__ inj,
    unsigned short* __restrict__ h, int n16, int n, int hc, long irow, long hrow,
    int slot_stride16, int drain, unsigned int nbw, long long* gate, unsigned int* gate_ctr) {
  halo_ar_link_wake(peer_flags, nbw);
  if (CH::on) halo_chain_wait();
  const int b = blockIdx.x, nb = gridDim.x, tid = threadIdx.x;
  __shared__ unsigned int s_seq, s_slot;
  const long long gate_word = halo_ar_link_word(gate, (unsigned int)tid);
  const int w = (n16 + nb - 1) / nb;
  const int start = b * w;
  int end = start + w; if (end > n16) end = n16;
  const int k = start + tid;
  const bool live = k < end;
  const int kk = live ? k : 0;
  const int wpr = n >> 3;
  const int row = kk / wpr, i0 = (kk - row * wpr) * 8;

  const int4 v = y4[kk];
  HaloArHcPre pre;
  halo_ar_hc_write_load(inj, h, row, i0, n, hc, irow, hrow, pre);

  halo_ar_seq_take(seq_ctrs, nbw, s_seq, s_slot);
  const unsigned int s = s_seq;
  const int slot = (int)s_slot;
  int4* ps = peer_base + (size_t)slot * slot_stride16;
  const int4* ms = my_base + (size_t)slot * slot_stride16;

  int4 m = make_int4(0, 0, 0, 0);
  halo_ar_word_handshake(peer_flags, my_flags, nbw, (unsigned)slot, (unsigned)b, s, drain,
      [&](unsigned int& hh) {
        if (live) { ps[k] = v; hh = halo_archk_u4(v, 4u * (unsigned)k); }
      },
      [&](unsigned int& hh) {
        if (live) { m = ms[k]; hh += halo_archk_u4(m, 4u * (unsigned)k); }
      });
  halo_ar_link_landed(gate, gate_word, gate_ctr, (unsigned int)nb, (unsigned int)tid);

  if (live) {
    const int4 r = vadd<__hip_bfloat16, 8>(v, m);
    y4[k] = r;
    halo_ar_hc_write_apply(h, row, i0, n, hc, hrow, reinterpret_cast<const unsigned short*>(&r),
                           pre);
  }
  if (CH::on) halo_chain_done();
}

// Register-cached decode/verify form of ar_gather_hc_write.
template <class CH>
__global__ void halo_ar_gather_hc_write_reg_kernel(
    int4* __restrict__ y4, int4* peer_base, const int4* my_base, unsigned int* peer_flags,
    unsigned int* my_flags, unsigned int* seq_ctrs, const unsigned short* __restrict__ inj,
    unsigned short* __restrict__ h, int n16, int n, int hc, long irow, long hrow,
    int slot_stride16, int drain, unsigned int nbw, HaloArGather G, long long* gate,
    unsigned int* gate_ctr) {
  halo_ar_link_wake(peer_flags, nbw);
  if (CH::on) halo_chain_wait();
  const int b = blockIdx.x, nb = gridDim.x, tid = threadIdx.x, nt = blockDim.x;
  __shared__ unsigned int s_seq, s_slot;
  __shared__ int   s_i[HALO_ARG_ROWS * HALO_ARG_SLOTS];
  __shared__ float s_w[HALO_ARG_ROWS * HALO_ARG_SLOTS];
  __shared__ float s_g[HALO_ARG_ROWS];
  const long long gate_word = halo_ar_link_word(gate, (unsigned int)tid);
  const int w = (n16 + nb - 1) / nb;
  const int start = b * w;
  int end = start + w; if (end > n16) end = n16;
  const int wpr = n >> 3;
  const int row_lo = start / wpr;
  const int nrow = end > start ? (end - 1) / wpr - row_lo + 1 : 0;
  const int K = G.top_k;
  const int k = start + tid;
  const bool live = k < end;
  const int kk = live ? k : (end > start ? start : 0);
  const int row = kk / wpr, i0 = (kk - row * wpr) * 8;

  HaloArHcPre pre;
  halo_ar_hc_write_load(inj, h, row, i0, n, hc, irow, hrow, pre);

  halo_ar_seq_take(seq_ctrs, nbw, s_seq, s_slot);
  const unsigned int s = s_seq;
  const int slot = (int)s_slot;
  int4* ps = peer_base + (size_t)slot * slot_stride16;
  const int4* ms = my_base + (size_t)slot * slot_stride16;

  for (int x = tid; x < nrow * K; x += nt) s_i[x] = -1;
  halo_lds_barrier();
  {
    const int lo = row_lo * K, hi = (row_lo + nrow) * K;
    for (int i = tid; i < G.T; i += nt) {
      const int f = G.sorted[i];
      if (f >= lo && f < hi) s_i[f - lo] = i;
    }
  }
  for (int x = tid; x < nrow * K; x += nt)
    s_w[x] = bf2f(G.ew[(long)(row_lo + x / K) * G.ew_ld + x % K]);
  if (G.sh)
    for (int r = tid; r < nrow; r += nt) {
      const float v0 = bf2f(G.sg[(long)(row_lo + r) * G.sg_ld]);
      s_g[r] = G.sig ? (1.0f / (1.0f + __expf(-v0))) : v0;
    }
  halo_lds_barrier();

  int4 v = make_int4(0, 0, 0, 0);
  if (live) v = halo_ar_gather_word<false>(G, nullptr, s_i, s_w, s_g, row, row - row_lo, i0);
  int4 m = make_int4(0, 0, 0, 0);
  halo_ar_word_handshake(peer_flags, my_flags, nbw, (unsigned)slot, (unsigned)b, s, drain,
      [&](unsigned int& hh) {
        if (live) { ps[k] = v; hh = halo_archk_u4(v, 4u * (unsigned)k); }
      },
      [&](unsigned int& hh) {
        if (live) { m = ms[k]; hh += halo_archk_u4(m, 4u * (unsigned)k); }
      });
  halo_ar_link_landed(gate, gate_word, gate_ctr, (unsigned int)nb, (unsigned int)tid);

  if (live) {
    const int4 r = vadd<__hip_bfloat16, 8>(v, m);
    y4[k] = r;
    halo_ar_hc_write_apply(h, row, i0, n, hc, hrow, reinterpret_cast<const unsigned short*>(&r),
                           pre);
  }
  if (CH::on) halo_chain_done();
}

// ---- Lossless coded 2-rank slot layout (~12.1 bits/bf16, 100% bit-identical) ----
struct HaloArc2 { unsigned* packed; unsigned* bases; unsigned* spill; };
__host__ __device__ constexpr size_t halo_arc2_spill_off(long n16) {
  return ((size_t)12 * n16 + (size_t)n16 / 8 + 15) & ~(size_t)15;
}
__host__ __device__ constexpr size_t halo_arc2_bytes(long n16) {
  return halo_arc2_spill_off(n16) + (size_t)4 * n16;
}
__device__ __forceinline__ HaloArc2 halo_arc2_at(const void* p, int n16) {
  char* b = (char*)p;
  return HaloArc2{(unsigned*)b, (unsigned*)(b + (size_t)12 * n16),
                  (unsigned*)(b + halo_arc2_spill_off(n16))};
}
#define HALO_ARC2_BASES 0x40000000u
#define HALO_ARC2_SPILL 0x80000000u

__device__ __forceinline__ unsigned halo_arc2_put(const HaloArc2& d, int k0, int4 v) {
  const int lane = (int)(threadIdx.x & 31u);
  HaloArcEnc e = halo_arc_enc(v, true);
  const bool raw = e.base == 0xFFu;
  if (raw) { e.w[0] = (unsigned)v.x; e.w[1] = (unsigned)v.y; e.w[2] = (unsigned)v.z; }
  unsigned h = 0u;
#pragma unroll
  for (int j = 0; j < 3; ++j) {
    const int p = 32 * j + lane, sl = p / 3, wi = p - sl * 3;
    const unsigned a0 = halo_arc_shfl(e.w[0], sl), a1 = halo_arc_shfl(e.w[1], sl);
    const unsigned a2 = halo_arc_shfl(e.w[2], sl);
    const unsigned val = wi == 0 ? a0 : wi == 1 ? a1 : a2;
    const unsigned at = 3u * (unsigned)k0 + (unsigned)p;
    d.packed[at] = val;
    h += halo_archk_mix(val, at);
  }
  const unsigned b0 = halo_arc_shfl(e.base, 0), b1 = halo_arc_shfl(e.base, 8);
  const unsigned b2 = halo_arc_shfl(e.base, 16), b3 = halo_arc_shfl(e.base, 24);
  if (lane == 0) {
    const unsigned bw = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
    d.bases[k0 >> 5] = bw;
    h += halo_archk_mix(bw, HALO_ARC2_BASES + (unsigned)(k0 >> 5));
  }
  if (raw) {
    d.spill[k0 + lane] = (unsigned)v.w;
    h += halo_archk_mix((unsigned)v.w, HALO_ARC2_SPILL + (unsigned)(k0 + lane));
  }
  return h;
}

__device__ __forceinline__ unsigned halo_arc2_sum(const HaloArc2& s, int k0) {
  const int lane = (int)(threadIdx.x & 31u);
  const unsigned bw = s.bases[k0 >> 5];
  unsigned h = lane == 0 ? halo_archk_mix(bw, HALO_ARC2_BASES + (unsigned)(k0 >> 5)) : 0u;
#pragma unroll
  for (int j = 0; j < 3; ++j) {
    const unsigned at = 3u * (unsigned)k0 + (unsigned)(32 * j + lane);
    h += halo_archk_mix(s.packed[at], at);
  }
  if (((bw >> ((lane >> 3) * 8)) & 0xffu) == 0xFFu)
    h += halo_archk_mix(s.spill[k0 + lane], HALO_ARC2_SPILL + (unsigned)(k0 + lane));
  return h;
}

__device__ __forceinline__ int4 halo_arc2_get(const HaloArc2& s, int k0) {
  const int lane = (int)(threadIdx.x & 31u);
  unsigned ld[3];
#pragma unroll
  for (int j = 0; j < 3; ++j) ld[j] = s.packed[3u * (unsigned)k0 + (unsigned)(32 * j + lane)];
  const unsigned base = (s.bases[k0 >> 5] >> ((lane >> 3) * 8)) & 0xffu;
  unsigned w[3];
#pragma unroll
  for (int i = 0; i < 3; ++i) {
    const int q = 3 * lane + i, sl = q & 31, j = q >> 5;
    const unsigned a0 = halo_arc_shfl(ld[0], sl), a1 = halo_arc_shfl(ld[1], sl);
    const unsigned a2 = halo_arc_shfl(ld[2], sl);
    w[i] = j == 0 ? a0 : j == 1 ? a1 : a2;
  }
  if (base == 0xFFu)
    return make_int4((int)w[0], (int)w[1], (int)w[2], (int)s.spill[k0 + lane]);
  return halo_arc_dec(w, base);
}

// Single-phase coded ar_hc_write / ar_gather_hc_write. MODE 0: plain write; 1: gather LDS; 2: gather inv.
template <int MODE, class CH>
__global__ void halo_ar_hc_write_coded_kernel(
    int4* __restrict__ y4, int4* peer_base, const int4* my_base, unsigned int* peer_flags,
    unsigned int* my_flags, unsigned int* seq_ctrs, const unsigned short* __restrict__ inj,
    unsigned short* __restrict__ h, int n16, int n, int hc, long irow, long hrow,
    int slot_stride16, int drain, int acq, unsigned int nbw, HaloArGather G,
    const int* __restrict__ inv, long long* gate, unsigned int* gate_ctr) {
  if (CH::on) halo_chain_wait();
  const int b = blockIdx.x, nb = gridDim.x, tid = threadIdx.x, nt = blockDim.x;
  __shared__ unsigned int s_seq, s_slot;
  __shared__ int   s_i[HALO_ARG_ROWS * HALO_ARG_SLOTS];
  __shared__ float s_w[HALO_ARG_ROWS * HALO_ARG_SLOTS];
  __shared__ float s_g[HALO_ARG_ROWS];
  const long long gate_word = halo_ar_link_word(gate, (unsigned int)tid);
  halo_ar_seq_take(seq_ctrs, nbw, s_seq, s_slot);
  const unsigned int s = s_seq;
  const int slot = (int)s_slot;
  const HaloArc2 ps = halo_arc2_at(peer_base + (size_t)slot * slot_stride16, n16);
  const HaloArc2 ms = halo_arc2_at(my_base + (size_t)slot * slot_stride16, n16);

  const int w = ((n16 + nb - 1) / nb + 31) & ~31;
  int start = b * w; if (start > n16) start = n16;
  int end = start + w; if (end > n16) end = n16;
  const int lane = tid & 31;
  unsigned int hck = 0u;
  const int wpr = n >> 3;
  const int row_lo = start / wpr;
  const int nrow = end > start ? (end - 1) / wpr - row_lo + 1 : 0;

  if (MODE == 1) {
    const int K = G.top_k;
    for (int x = tid; x < nrow * K; x += nt) s_i[x] = -1;
    __syncthreads();
    {
      const int lo = row_lo * K, hi = (row_lo + nrow) * K;
      for (int i = tid; i < G.T; i += nt) {
        const int f = G.sorted[i];
        if (f >= lo && f < hi) s_i[f - lo] = i;
      }
    }
    for (int x = tid; x < nrow * K; x += nt)
      s_w[x] = bf2f(G.ew[(long)(row_lo + x / K) * G.ew_ld + x % K]);
    if (G.sh)
      for (int r = tid; r < nrow; r += nt) {
        const float v0 = bf2f(G.sg[(long)(row_lo + r) * G.sg_ld]);
        s_g[r] = G.sig ? (1.0f / (1.0f + __expf(-v0))) : v0;
      }
    __syncthreads();
  }

  if (drain == 4) {
    if (tid == 0) store_sys_rel(&peer_flags[b], s);
    const unsigned long long t0 = wall_clock64();
    while (wall_clock64() - t0 < 2000ull) __builtin_amdgcn_s_sleep(8);
  }
  for (int k = start + tid; k < end; k += nt) {
    int4 v;
    if (MODE == 0) {
      v = y4[k];
    } else {
      const int row = k / wpr, i0 = (k - row * wpr) * 8;
      v = halo_ar_gather_word<MODE == 2>(G, inv, s_i, s_w, s_g, row, row - row_lo, i0);
      y4[k] = v;
    }
    hck += halo_arc2_put(ps, k - lane, v);
  }
  halo_archk_put(hck, peer_flags, nbw, (unsigned)slot, (unsigned)b, s, drain == 4);
  if (drain == 1) __threadfence_system();
  else if (drain == 3) halo_ar_wait_stores();
  __syncthreads();
  if (tid == 0) {
    if (drain == 2) __threadfence_system();
    if (drain != 4) store_sys_rel(&peer_flags[b], s);
    unsigned long long z = 0;
    while (halo_ar_seq_behind(__hip_atomic_load(&my_flags[b], __ATOMIC_RELAXED,
                                                __HIP_MEMORY_SCOPE_SYSTEM), s)) {
      if (++z > HALO_AR_SPIN_MAX) __builtin_trap();
      __builtin_amdgcn_s_sleep(1);
    }
  }
  __syncthreads();
  if (acq) __threadfence_system();
  halo_archk_wait(my_flags, nbw, (unsigned)slot, (unsigned)b, s, [&](unsigned int& hh) {
    for (int k = start + tid; k < end; k += nt) hh += halo_arc2_sum(ms, k - lane);
  });
  halo_ar_link_landed(gate, gate_word, gate_ctr, (unsigned int)nb, (unsigned int)tid);

  for (int k = start + tid; k < end; k += nt) {
    const int4 r = vadd<__hip_bfloat16, 8>(y4[k], halo_arc2_get(ms, k - lane));
    y4[k] = r;
    const int row = k / wpr, i0 = (k - row * wpr) * 8;
    halo_ar_hc_write_word(inj, h, row, i0, n, hc, irow, hrow,
                          reinterpret_cast<const unsigned short*>(&r));
  }
  if (CH::on) halo_chain_done();
}

// Staged coded ar_hc_write / ar_gather_hc_write: overlaps PCIe P2P push of stage j with local
// VRAM decode + reduce + HC stream write of stage j - 1.
#define HALO_ARC_STAGES_MAX 16
template <int MODE, class CH>
__global__ void halo_ar_hc_write_coded_staged_kernel(
    int4* __restrict__ y4, int4* peer_base, const int4* my_base, unsigned int* peer_flags,
    unsigned int* my_flags, unsigned int* seq_ctrs, const unsigned short* __restrict__ inj,
    unsigned short* __restrict__ h, int n16, int n, int hc, long irow, long hrow,
    int slot_stride16, int drain, int acq, unsigned int nbw, HaloArGather G,
    const int* __restrict__ inv, long long* gate, unsigned int* gate_ctr, int S) {
  if (CH::on) halo_chain_wait();
  const int b = blockIdx.x, nb = gridDim.x, tid = threadIdx.x, nt = blockDim.x;
  __shared__ unsigned int s_seqv[HALO_ARC_STAGES_MAX], s_slot;
  __shared__ int   s_i[HALO_ARG_ROWS * HALO_ARG_SLOTS];
  __shared__ float s_w[HALO_ARG_ROWS * HALO_ARG_SLOTS];
  __shared__ float s_g[HALO_ARG_ROWS];
  const long long gate_word = halo_ar_link_word(gate, (unsigned int)tid);
  {
    unsigned int* const par = seq_ctrs + nbw;
    const unsigned int pt = nt > 32 ? 32u : 0u;
    if (tid < S) s_seqv[tid] = atomicAdd(&seq_ctrs[b * S + tid], 1u) + 1u;
    if ((unsigned)tid == pt) s_slot = (atomicAdd(&par[b], 1u) + 1u) & 1u;
    for (unsigned int j = b + (tid + 1u) * nb; j < nbw; j += nt * nb) atomicAdd(&par[j], 1u);
    halo_lds_barrier();
  }
  const int slot = (int)s_slot;
  const HaloArc2 ps = halo_arc2_at(peer_base + (size_t)slot * slot_stride16, n16);
  const HaloArc2 ms = halo_arc2_at(my_base + (size_t)slot * slot_stride16, n16);

  const int w = ((n16 + nb - 1) / nb + 31) & ~31;
  int start = b * w; if (start > n16) start = n16;
  int end = start + w; if (end > n16) end = n16;
  const int ws = ((w + S - 1) / S + 31) & ~31;
  const int lane = tid & 31;
  const int wpr = n >> 3;
  const int row_lo = start / wpr;
  const int nrow = end > start ? (end - 1) / wpr - row_lo + 1 : 0;

  if (MODE == 1) {
    const int K = G.top_k;
    for (int x = tid; x < nrow * K; x += nt) s_i[x] = -1;
    __syncthreads();
    {
      const int lo = row_lo * K, hi = (row_lo + nrow) * K;
      for (int i = tid; i < G.T; i += nt) {
        const int f = G.sorted[i];
        if (f >= lo && f < hi) s_i[f - lo] = i;
      }
    }
    for (int x = tid; x < nrow * K; x += nt)
      s_w[x] = bf2f(G.ew[(long)(row_lo + x / K) * G.ew_ld + x % K]);
    if (G.sh)
      for (int r = tid; r < nrow; r += nt) {
        const float v0 = bf2f(G.sg[(long)(row_lo + r) * G.sg_ld]);
        s_g[r] = G.sig ? (1.0f / (1.0f + __expf(-v0))) : v0;
      }
    __syncthreads();
  }
  auto lo_of = [&](int j) { const int x = start + j * ws; return x < end ? x : end; };

  auto push = [&](int j) -> unsigned int {
    unsigned int hck = 0u;
    const int e = lo_of(j + 1);
    for (int k = lo_of(j) + tid; k < e; k += nt) {
      int4 v;
      if (MODE == 0) {
        v = y4[k];
      } else {
        const int row = k / wpr, i0 = (k - row * wpr) * 8;
        v = halo_ar_gather_word<MODE == 2>(G, inv, s_i, s_w, s_g, row, row - row_lo, i0);
        y4[k] = v;
      }
      hck += halo_arc2_put(ps, k - lane, v);
    }
    return hck;
  };
  auto publish = [&](int j, unsigned int hck) {
    const unsigned int v = (unsigned)(b * S + j);
    halo_archk_put(hck, peer_flags, nbw, (unsigned)slot, v, s_seqv[j]);
    if (drain == 1) __threadfence_system();
    else if (drain == 3) halo_ar_wait_stores();
    __syncthreads();
    if (tid == 0) {
      if (drain == 2) __threadfence_system();
      store_sys_rel(&peer_flags[v], s_seqv[j]);
    }
  };
  auto fold = [&](int j) {
    const unsigned int v = (unsigned)(b * S + j);
    const unsigned int sq = s_seqv[j];
    const int s0 = lo_of(j), e = lo_of(j + 1);
    if (tid == 0) {
      unsigned long long z = 0;
      while (halo_ar_seq_behind(__hip_atomic_load(&my_flags[v], __ATOMIC_RELAXED,
                                                  __HIP_MEMORY_SCOPE_SYSTEM), sq)) {
        if (++z > HALO_AR_SPIN_MAX) __builtin_trap();
        __builtin_amdgcn_s_sleep(1);
      }
    }
    __syncthreads();
    if (acq) __threadfence_system();
    halo_archk_wait(my_flags, nbw, (unsigned)slot, v, sq, [&](unsigned int& hh) {
      for (int k = s0 + tid; k < e; k += nt) hh += halo_arc2_sum(ms, k - lane);
    });
    if (j == S - 1)
      halo_ar_link_landed(gate, gate_word, gate_ctr, (unsigned int)nb, (unsigned int)tid);
    for (int k = s0 + tid; k < e; k += nt) {
      const int4 r = vadd<__hip_bfloat16, 8>(y4[k], halo_arc2_get(ms, k - lane));
      y4[k] = r;
      const int row = k / wpr, i0 = (k - row * wpr) * 8;
      halo_ar_hc_write_word(inj, h, row, i0, n, hc, irow, hrow,
                            reinterpret_cast<const unsigned short*>(&r));
    }
  };

  publish(0, push(0));
  for (int j = 1; j < S; ++j) {
    const unsigned int hck = push(j);
    fold(j - 1);
    publish(j, hck);
  }
  fold(S - 1);
  if (CH::on) halo_chain_done();
}

static int g_ar_stages_pin = -1;
extern "C" void halo_ar_coded_stages_pin(int stages) { g_ar_stages_pin = stages; }
static int ar_coded_stages(int n16, int nb, unsigned nbw, bool gather = false) {
  constexpr int  kStages = 8, kStagesG = 6;
  constexpr long kMin16 = 4096L * 1024L / 16L, kMin16G = 6144L * 1024L / 16L;
  static_assert(kStages <= HALO_ARC_STAGES_MAX && kStagesG <= HALO_ARC_STAGES_MAX,
                "the staged form's parts fit its flag layout");
  int s;
  if (g_ar_stages_pin >= 0) s = g_ar_stages_pin > HALO_ARC_STAGES_MAX ? HALO_ARC_STAGES_MAX
                                                                      : g_ar_stages_pin;
  else if (gather) s = n16 >= kMin16G ? kStagesG : 0;
  else s = n16 >= kMin16 ? kStages : 0;
  int S = s;
  while (S > 1 && (long)nb * S > (long)nbw) --S;
  return S >= 2 ? S : 0;
}

int halo_ar_coded2_ok(long n16, long slot_stride16, long stage) {
  return n16 > 0 && n16 % 32 == 0 && !stage &&
         halo_arc2_bytes(n16) <= (size_t)slot_stride16 * 16;
}
long halo_ar_coded2_bytes(long n16) { return (long)halo_arc2_bytes((n16 + 31) / 32 * 32); }

static int g_ar_form = -1;
extern "C" void halo_ar_form_pin(int form) { g_ar_form = form; }

static int g_ar_late_push = 0;
extern "C" void halo_ar_late_push_pin(int on) { g_ar_late_push = on; }

static bool ar_reg_form(int n16, int nb, int nt, long hc, long stage) {
  return g_ar_form != 0 && (n16 + nb - 1) / nb <= nt && hc <= HALO_ARHC_MAX && !stage;
}

// The IPC handle goes into a caller-owned buffer of HALO_AR_HANDLE_BYTES so this stays a C ABI.
static_assert(sizeof(hipIpcMemHandle_t) <= HALO_AR_HANDLE_BYTES, "ipc handle larger than the ABI buffer");

// The memory class of the peer scratch and flags. Fine-grained everywhere but gfx110x. On gfx110x
// (RDNA 3 discrete) the first request of a two-card run hung both cards spinning on the peer flag
// (issue #742, 2x RX 7900 XTX, tp 2); hipDeviceMallocUncached keeps the P2P all-reduce working.
static unsigned int halo_ar_peer_flags() {
  int dev = 0;
  hipDeviceProp_t pr;
  if (hipGetDevice(&dev) == hipSuccess && hipGetDeviceProperties(&pr, dev) == hipSuccess &&
      std::strncmp(pr.gcnArchName, "gfx110", 6) == 0)
    return hipDeviceMallocUncached;
  return hipDeviceMallocFinegrained;
}

long halo_ar_ipc_alloc(long size, int finegrained, char* out_handle, int* out_len) {
  void* p = nullptr;
  if (finegrained) HIPOK(hipExtMallocWithFlags(&p, size, halo_ar_peer_flags()));
  else HIPOK(hipMalloc(&p, size));
  HIPOK(hipMemset(p, 0, size));
  HIPOK(hipStreamSynchronize(nullptr));
  if (out_handle && out_len) {
    hipIpcMemHandle_t h;
    if (hipIpcGetMemHandle(&h, p) == hipSuccess) {
      std::memcpy(out_handle, &h, sizeof(h));
      *out_len = (int)sizeof(h);
    } else {
      (void)hipGetLastError();
      std::memset(out_handle, 0, HALO_AR_HANDLE_BYTES);
      *out_len = 0;
    }
  }
  return (long)p;
}

void halo_ar_hc_write(long peer_scratch, long my_scratch, long peer_flags, long my_flags,
                      long seq_ctrs, long slot_stride16, long y, long inj, long h, long M, long n,
                      long hc, long irow, long hrow, long stream_i, long nblocks, long nthreads,
                      long drain, long acq, long gate, long gate_ctr, long stage, long chain,
                      long coded) {
  hipStream_t st = (hipStream_t)stream_i;
  if (n <= 0 || M <= 0 || n % 8) throw std::runtime_error("ar_hc_write: n must be a positive multiple of 8");
  if (hc < 1 || hrow % 8) throw std::runtime_error("ar_hc_write: the streams must be whole 16B words");
  if (M * n * 2 / 16 > slot_stride16) throw std::runtime_error("ar_hc_write: message larger than a slot");
  const int n16 = (int)(M * n * 2 / 16);
  int nb = (int)nblocks;
  if (nb < 1) nb = 1;
  if (nb > n16) nb = n16;
  if (nb > HALO_AR_MAX_BLOCKS) nb = HALO_AR_MAX_BLOCKS;
  const unsigned nbw = (unsigned)halo_ar_max_blocks();
  if ((unsigned)nb > nbw) nb = (int)nbw;
  int nt = (int)nthreads;
  if (nt < 64) nt = 64;
  if (nt > 1024) nt = 1024;
  nt &= ~31;
  if (coded && halo_ar_coded2_ok(n16, slot_stride16, stage)) {
    if (nb > n16 / 32) nb = n16 / 32;
    if (g_ar_late_push) drain = 4;
    HaloArGather G;
    std::memset(&G, 0, sizeof G);
    if (const int S = drain == 4 ? 0 : ar_coded_stages(n16, nb, nbw)) {
#define HALO_ARHWS(CH_)                                                                          \
  halo_ar_hc_write_coded_staged_kernel<0, CH_><<<nb, nt, 0, st>>>(                               \
      (int4*)y, (int4*)peer_scratch, (const int4*)my_scratch, (unsigned*)peer_flags,             \
      (unsigned*)my_flags, (unsigned*)seq_ctrs, (const unsigned short*)inj, (unsigned short*)h,  \
      n16, (int)n, (int)hc, irow, hrow, (int)slot_stride16, (int)drain, (int)acq, nbw, G,        \
      nullptr, (long long*)gate, (unsigned int*)gate_ctr, S)
      if (chain) HALO_ARHWS(r4dchain); else HALO_ARHWS(HaloUnchained);
#undef HALO_ARHWS
      return;
    }
#define HALO_ARHWC(CH_)                                                                          \
  halo_ar_hc_write_coded_kernel<0, CH_><<<nb, nt, 0, st>>>(                                      \
      (int4*)y, (int4*)peer_scratch, (const int4*)my_scratch, (unsigned*)peer_flags,             \
      (unsigned*)my_flags, (unsigned*)seq_ctrs, (const unsigned short*)inj, (unsigned short*)h,  \
      n16, (int)n, (int)hc, irow, hrow, (int)slot_stride16, (int)drain, (int)acq, nbw, G,        \
      nullptr, (long long*)gate, (unsigned int*)gate_ctr)
    if (chain) HALO_ARHWC(r4dchain); else HALO_ARHWC(HaloUnchained);
#undef HALO_ARHWC
    return;
  }
  if (ar_reg_form(n16, nb, nt, hc, stage)) {
    const int dr = g_ar_late_push ? 4 : (int)drain;
#define HALO_ARHWR(CH_)                                                                          \
  halo_ar_hc_write_reg_kernel<CH_><<<nb, nt, 0, st>>>(                                           \
      (int4*)y, (int4*)peer_scratch, (const int4*)my_scratch, (unsigned*)peer_flags,             \
      (unsigned*)my_flags, (unsigned*)seq_ctrs, (const unsigned short*)inj, (unsigned short*)h,  \
      n16, (int)n, (int)hc, irow, hrow, (int)slot_stride16, dr, nbw, (long long*)gate,           \
      (unsigned int*)gate_ctr)
    if (chain) HALO_ARHWR(r4dchain); else HALO_ARHWR(HaloUnchained);
#undef HALO_ARHWR
    return;
  }
#define HALO_ARHW(CH_)                                                                           \
  halo_ar_hc_write_kernel<CH_><<<nb, nt, 0, st>>>(                                               \
      (int4*)y, (int4*)peer_scratch, (const int4*)my_scratch, (unsigned*)peer_flags,             \
      (unsigned*)my_flags, (unsigned*)seq_ctrs, (const unsigned short*)inj, (unsigned short*)h,  \
      n16, (int)n, (int)hc, irow, hrow, (int)slot_stride16, (int)drain, (int)acq, nbw,           \
      (long long*)gate, (unsigned int*)gate_ctr)
  if (chain) HALO_ARHW(r4dchain); else HALO_ARHW(HaloUnchained);
#undef HALO_ARHW
}

int halo_ar_gather_hc_write(long peer_scratch, long my_scratch, long peer_flags, long my_flags,
                            long seq_ctrs, long slot_stride16, long y, long inj, long h, long M,
                            long n, long hc, long irow, long hrow, long ye, long ew, long sorted,
                            long sh, long sg, long ye_ld, long ew_ld, long sh_ld, long sg_ld,
                            long top_k, long sig, long stream_i, long nblocks, long nthreads,
                            long drain, long acq, long inv, long gate, long gate_ctr, long stage,
                            long chain, long coded) {
  hipStream_t st = (hipStream_t)stream_i;
  if (n <= 0 || M <= 0 || n % 8 || hc < 1 || hrow % 8) return -1;
  if (top_k < 1 || top_k > HALO_ARG_SLOTS) return -2;
  if (ye_ld % 8 || (sh && sh_ld < n)) return -3;
  if (M * n * 2 / 16 > slot_stride16) return -5;
  const int n16 = (int)(M * n * 2 / 16);
  const int wpr = (int)(n / 8);
  const unsigned nbw = (unsigned)halo_ar_max_blocks();
  int nb = (int)nblocks;
  if (nb < 1) nb = 1;
  int wmax = (HALO_ARG_ROWS - 1) * wpr;
  const int wmax_c = ((HALO_ARG_ROWS - 1) * wpr) & ~31;
  bool cod = coded && halo_ar_coded2_ok(n16, slot_stride16, stage);
  if (cod && wmax_c >= 32) wmax = wmax_c;
  else if (cod && inv != 0 && n16 > nb) wmax = 1;
  else cod = false;
  const int nb_min = (n16 + wmax - 1) / wmax;
  const int nb_lim = HALO_AR_MAX_BLOCKS < (int)nbw ? HALO_AR_MAX_BLOCKS : (int)nbw;
  const bool by_inv = inv != 0 && nb_min > nb && (!chain || cod || M > 64 || nb_min > nb_lim);
  if (!by_inv && nb < nb_min) nb = nb_min;
  if (nb > n16) nb = n16;
  if (cod && nb > n16 / 32) nb = n16 / 32;
  if (nb > HALO_AR_MAX_BLOCKS || (unsigned)nb > nbw) return -4;
  int nt = (int)nthreads;
  if (nt < 64) nt = 64;
  if (nt > 1024) nt = 1024;
  nt &= ~31;
  HaloArGather G;
  std::memset(&G, 0, sizeof G);
  G.ye = (const unsigned short*)ye;
  G.ew = (const unsigned short*)ew;
  G.sorted = (const int*)sorted;
  G.sh = (const unsigned short*)sh;
  G.sg = (const unsigned short*)sg;
  G.ye_ld = ye_ld; G.ew_ld = ew_ld; G.sh_ld = sh_ld; G.sg_ld = sg_ld;
  G.top_k = (int)top_k; G.T = (int)(M * top_k); G.sig = (int)sig;
#define HALO_ARGHW(INV_, CH_, inv_)                                                              \
    halo_ar_gather_hc_write_kernel<INV_, CH_><<<nb, nt, 0, st>>>(                                \
        (int4*)y, (int4*)peer_scratch, (const int4*)my_scratch, (unsigned*)peer_flags,           \
        (unsigned*)my_flags, (unsigned*)seq_ctrs, (const unsigned short*)inj, (unsigned short*)h,\
        n16, (int)n, (int)hc, irow, hrow, (int)slot_stride16, (int)drain, (int)acq, nbw, G,      \
        inv_, (long long*)gate, (unsigned int*)gate_ctr)
  const int stg = cod && !g_ar_late_push ? ar_coded_stages(n16, nb, nbw, true) : 0;
  if (stg) {
#define HALO_ARGHWS(MODE_, CH_, inv_)                                                            \
    halo_ar_hc_write_coded_staged_kernel<MODE_, CH_><<<nb, nt, 0, st>>>(                         \
        (int4*)y, (int4*)peer_scratch, (const int4*)my_scratch, (unsigned*)peer_flags,           \
        (unsigned*)my_flags, (unsigned*)seq_ctrs, (const unsigned short*)inj, (unsigned short*)h,\
        n16, (int)n, (int)hc, irow, hrow, (int)slot_stride16, (int)drain, (int)acq, nbw, G,      \
        inv_, (long long*)gate, (unsigned int*)gate_ctr, stg)
    if (by_inv) {
      halo_launch_gather_inv((int*)inv, (const int*)sorted, G.T, st);
      HALO_ARGHWS(2, HaloUnchained, (const int*)inv);
    } else if (chain) {
      HALO_ARGHWS(1, r4dchain, nullptr);
    } else {
      HALO_ARGHWS(1, HaloUnchained, nullptr);
    }
#undef HALO_ARGHWS
  } else if (cod) {
    if (g_ar_late_push) drain = 4;
#define HALO_ARGHWC(MODE_, CH_, inv_)                                                            \
    halo_ar_hc_write_coded_kernel<MODE_, CH_><<<nb, nt, 0, st>>>(                                \
        (int4*)y, (int4*)peer_scratch, (const int4*)my_scratch, (unsigned*)peer_flags,           \
        (unsigned*)my_flags, (unsigned*)seq_ctrs, (const unsigned short*)inj, (unsigned short*)h,\
        n16, (int)n, (int)hc, irow, hrow, (int)slot_stride16, (int)drain, (int)acq, nbw, G,      \
        inv_, (long long*)gate, (unsigned int*)gate_ctr)
    if (by_inv) {
      halo_launch_gather_inv((int*)inv, (const int*)sorted, G.T, st);
      HALO_ARGHWC(2, HaloUnchained, (const int*)inv);
    } else if (chain) {
      HALO_ARGHWC(1, r4dchain, nullptr);
    } else {
      HALO_ARGHWC(1, HaloUnchained, nullptr);
    }
#undef HALO_ARGHWC
  } else if (!by_inv && ar_reg_form(n16, nb, nt, hc, stage)) {
    const int dr = g_ar_late_push ? 4 : (int)drain;
#define HALO_ARGHWR(CH_)                                                                         \
    halo_ar_gather_hc_write_reg_kernel<CH_><<<nb, nt, 0, st>>>(                                  \
        (int4*)y, (int4*)peer_scratch, (const int4*)my_scratch, (unsigned*)peer_flags,           \
        (unsigned*)my_flags, (unsigned*)seq_ctrs, (const unsigned short*)inj, (unsigned short*)h,\
        n16, (int)n, (int)hc, irow, hrow, (int)slot_stride16, dr, nbw, G, (long long*)gate,      \
        (unsigned int*)gate_ctr)
    if (chain) HALO_ARGHWR(r4dchain); else HALO_ARGHWR(HaloUnchained);
#undef HALO_ARGHWR
  } else if (by_inv) {
    halo_launch_gather_inv((int*)inv, (const int*)sorted, G.T, st);
    HALO_ARGHW(true, HaloUnchained, (const int*)inv);
  } else if (chain) {
    HALO_ARGHW(false, r4dchain, nullptr);
  } else {
    HALO_ARGHW(false, HaloUnchained, nullptr);
  }
#undef HALO_ARGHW
  return (int)hipGetLastError();
}

int halo_ar_gather_inv(long inv, long sorted, long T, long stream_i) {
  if (!inv || !sorted || T < 1) return -1;
  halo_launch_gather_inv((int*)inv, (const int*)sorted, (int)T, (hipStream_t)stream_i);
  return (int)hipGetLastError();
}

void halo_ar_ipc_free(long p) { if (p) (void)hipFree((void*)p); }

long halo_ar_host_alloc(long size) {
  void* p = nullptr;
  HIPOK(hipHostMalloc(&p, size, hipHostMallocCoherent | hipHostMallocMapped |
                                    hipHostMallocPortable));
  std::memset(p, 0, (size_t)size);
  void* d = nullptr;
  const hipError_t e = hipHostGetDevicePointer(&d, p, 0);
  if (e != hipSuccess || d != p) {
    (void)hipHostFree(p);
    throw std::runtime_error(e != hipSuccess
        ? std::string("host mailbox: no card address: ") + hipGetErrorString(e)
        : std::string("host mailbox: the card address differs from the CPU address"));
  }
  return (long)p;
}
void halo_ar_host_free(long p) { if (p) (void)hipHostFree((void*)p); }

void halo_ar_ipc_enable_peer(long peer) {
  hipError_t e = hipDeviceEnablePeerAccess((int)peer, 0);
  if (e == hipErrorPeerAccessAlreadyEnabled) { (void)hipGetLastError(); return; }
  if (e != hipSuccess)
    throw std::runtime_error(std::string("enable_peer: ") + hipGetErrorString(e));
}

void halo_ar_oneshot_2rank_exact(long peer_scratch, long my_scratch, long peer_flags,
                                 long my_flags, long seq_ctrs, long slot_stride16,
                                 long inp, long out, long n_elem, long dtype,
                                 long stream_i, long nblocks, long nthreads,
                                 long drain, long acq, long stage, long chain) {
  hipStream_t st = (hipStream_t)stream_i;
  const int esize = (dtype == 2) ? 4 : 2;
  const long nbytes = (long)n_elem * esize;
  if (nbytes % 16 != 0) throw std::runtime_error("all_reduce: n_elem*esize not 16B-aligned");
  if (nbytes / 16 > slot_stride16) throw std::runtime_error("all_reduce: message larger than a slot");
  const int n16 = (int)(nbytes / 16);
  int nb = (int)nblocks;
  if (nb < 1) nb = 1;
  if (nb > n16) nb = n16;
  if (nb > HALO_AR_MAX_BLOCKS) nb = HALO_AR_MAX_BLOCKS;
  const unsigned nbw = (unsigned)halo_ar_max_blocks();
  if ((unsigned)nb > nbw) nb = (int)nbw;
  int nt = (int)nthreads;
  if (nt < 64) nt = 64;
  if (nt > 1024) nt = 1024;
  nt &= ~31;
  if (g_ar_late_push) drain = 4;
  if (g_ar_form != 0 && (n16 + nb - 1) / nb <= nt && !stage) {
#define LR(T, LN, CH_) halo_ar_oneshot_2rank_exact_reg_kernel<T, LN, CH_><<<nb, nt, 0, st>>>(   \
    (const int4*)inp, (int4*)peer_scratch, (const int4*)my_scratch, (int4*)out,                 \
    (unsigned*)peer_flags, (unsigned*)my_flags, (unsigned*)seq_ctrs, n16,                       \
    (int)slot_stride16, (int)drain, nbw)
    if (chain) {
      if (dtype == 0) LR(__hip_bfloat16, 8, r4dchain);
      else if (dtype == 1) LR(__half, 8, r4dchain);
      else if (dtype == 2) LR(float, 4, r4dchain);
      else throw std::runtime_error("all_reduce: bad dtype");
    } else {
      if (dtype == 0) LR(__hip_bfloat16, 8, HaloUnchained);
      else if (dtype == 1) LR(__half, 8, HaloUnchained);
      else if (dtype == 2) LR(float, 4, HaloUnchained);
      else throw std::runtime_error("all_reduce: bad dtype");
    }
#undef LR
    return;
  }
#define L(T, LN, CH_) halo_ar_oneshot_2rank_exact_kernel<T, LN, CH_><<<nb, nt, 0, st>>>(        \
    (const int4*)inp, (int4*)peer_scratch, (const int4*)my_scratch, (int4*)out,                 \
    (unsigned*)peer_flags, (unsigned*)my_flags, (unsigned*)seq_ctrs, n16,                       \
    (int)slot_stride16, (int)drain, (int)acq, nbw)
  if (chain) {
    if (dtype == 0) L(__hip_bfloat16, 8, r4dchain);
    else if (dtype == 1) L(__half, 8, r4dchain);
    else if (dtype == 2) L(float, 4, r4dchain);
    else throw std::runtime_error("all_reduce: bad dtype");
  } else {
    if (dtype == 0) L(__hip_bfloat16, 8, HaloUnchained);
    else if (dtype == 1) L(__half, 8, HaloUnchained);
    else if (dtype == 2) L(float, 4, HaloUnchained);
    else throw std::runtime_error("all_reduce: bad dtype");
  }
#undef L
}

/* ================================================================ ar_wres_write (2-rank) */
namespace {

__device__ __forceinline__ float arw_sigm(float x) {
  return __builtin_amdgcn_rcpf(1.0f + __builtin_amdgcn_exp2f(-x * 1.4426950408889634074f));
}
__device__ __forceinline__ float arw_bf16_rnd(float x) {
  return __uint_as_float((uint32_t)f32_to_bf16(x) << 16);
}
__device__ __forceinline__ float arw_coef_at(const void* p, int is_bf16, long st, int k) {
  if (is_bf16) return __uint_as_float((uint32_t)((const uint16_t*)p)[(size_t)k * st] << 16);
  return ((const float*)p)[(size_t)k * st];
}
__device__ __forceinline__ int4 arw_u_word(const int4* u4, const int4* u2_4, int k) {
  const int4 a = u4[k];
  return u2_4 ? vadd<__hip_bfloat16, 8>(a, u2_4[k]) : a;
}
__device__ __forceinline__ void arw_apply_word(
    uint16_t* __restrict__ s_buf, int row, int i0, int n, int ns, long sld,
    int4 r, const float s_cf[2][8]) {
  const uint16_t* ru = reinterpret_cast<const uint16_t*>(&r);
  float uv[8];
#pragma unroll
  for (int q = 0; q < 8; ++q) uv[q] = __uint_as_float((uint32_t)ru[q] << 16);
  uint16_t* srow = s_buf + (size_t)row * sld;
  for (int s = 0; s < ns; ++s) {
    const float b = s_cf[0][s], g = s_cf[1][s];
    int4* sp = reinterpret_cast<int4*>(srow + (size_t)s * n + i0);
    const int4 in_s = *sp;
    const uint16_t* su = reinterpret_cast<const uint16_t*>(&in_s);
    int4 out_s;
    uint16_t* ou = reinterpret_cast<uint16_t*>(&out_s);
#pragma unroll
    for (int q = 0; q < 8; ++q) {
      const float sv = __uint_as_float((uint32_t)su[q] << 16);
      const float kept = arw_bf16_rnd(sv * g);
      ou[q] = f32_to_bf16(kept + uv[q] * b);
    }
    *sp = out_s;
  }
}

template <class CH>
__global__ __launch_bounds__(1024) void halo_ar_wres_write_kernel(
    const int4* __restrict__ u4, const int4* __restrict__ u2_4,
    const void* __restrict__ wl, const void* __restrict__ rl,
    uint16_t* __restrict__ s_buf, int4* peer_base, const int4* my_base,
    unsigned int* peer_flags, unsigned int* my_flags, unsigned int* seq_ctrs,
    int n16, int n, int ns, long sld, int wbf16, long wst, int rbf16, long rst,
    float mf, int slot_stride16, int drain, int acq, unsigned int nbw,
    long long* gate, unsigned int* gate_ctr, int stage) {
  if (!stage) halo_ar_link_wake(peer_flags, nbw);
  if (CH::on) halo_chain_wait();
  const int b = blockIdx.x, nb = gridDim.x, tid = threadIdx.x, nt = blockDim.x;
  __shared__ unsigned int s_seq, s_slot;
  __shared__ float s_cf[2][8];
  const long long gate_word = halo_ar_link_word(gate, (unsigned int)tid);
  if (tid < 16) {
    const int which = tid >> 3, k = tid & 7;
    float v = 0.0f;
    if (k < ns) {
      if (which == 0) v = arw_bf16_rnd(2.0f * arw_sigm(arw_coef_at(wl, wbf16, wst, k)));
      else            v = arw_bf16_rnd(1.0f - mf * arw_sigm(-arw_coef_at(rl, rbf16, rst, k)));
    }
    s_cf[which][k] = v;
  }
  halo_ar_seq_take(seq_ctrs, nbw, s_seq, s_slot);
  const unsigned int sq = s_seq;
  const int slot = (int)s_slot;
  int4* ps = peer_base + (size_t)slot * slot_stride16;
  const int4* ms = my_base + (size_t)slot * slot_stride16;

  const int w = (n16 + nb - 1) / nb;
  const int start = b * w;
  int end = start + w; if (end > n16) end = n16;
  unsigned int hck = 0u;

  for (int k = start + tid; k < end; k += nt) {
    const int4 v = arw_u_word(u4, u2_4, k);
    ps[k] = v;
    hck += halo_archk_u4(v, 4u * (unsigned)k);
  }
  halo_archk_put(hck, peer_flags, nbw, (unsigned)slot, (unsigned)b, sq);
  if (drain == 1) __threadfence_system();
  else if (drain == 3) halo_ar_wait_stores();
  __syncthreads();
  if (tid == 0) {
    if (drain == 2) __threadfence_system();
    store_sys_rel(&peer_flags[b], sq);
    unsigned long long z = 0;
    while (halo_ar_seq_behind(load_sys_acq(&my_flags[b]), sq)) {
      if (++z > HALO_AR_SPIN_MAX) __builtin_trap();
    }
  }
  __syncthreads();
  if (acq) __threadfence_system();
  halo_archk_wait(my_flags, nbw, (unsigned)slot, (unsigned)b, sq, [&](unsigned int& h) {
    for (int k = start + tid; k < end; k += nt) h += halo_archk_u4(ms[k], 4u * (unsigned)k);
  });
  halo_ar_link_landed(gate, gate_word, gate_ctr, (unsigned int)nb, (unsigned int)tid);

  const int wpr = n >> 3;
  for (int k = start + tid; k < end; k += nt) {
    const int4 lv = arw_u_word(u4, u2_4, k);
    const int4 r = vadd<__hip_bfloat16, 8>(lv, ms[k]);
    const int row = k / wpr, i0 = (k - row * wpr) * 8;
    arw_apply_word(s_buf, row, i0, n, ns, sld, r, s_cf);
  }
  if (CH::on) halo_chain_done();
}

template <class CH>
__global__ __launch_bounds__(1024) void halo_ar_wres_write_reg_kernel(
    const int4* __restrict__ u4, const int4* __restrict__ u2_4,
    const void* __restrict__ wl, const void* __restrict__ rl,
    uint16_t* __restrict__ s_buf, int4* peer_base, const int4* my_base,
    unsigned int* peer_flags, unsigned int* my_flags, unsigned int* seq_ctrs,
    int n16, int n, int ns, long sld, int wbf16, long wst, int rbf16, long rst,
    float mf, int slot_stride16, int drain, unsigned int nbw,
    long long* gate, unsigned int* gate_ctr) {
  halo_ar_link_wake(peer_flags, nbw);
  if (CH::on) halo_chain_wait();
  const int b = blockIdx.x, nb = gridDim.x, tid = threadIdx.x;
  __shared__ unsigned int s_seq, s_slot;
  __shared__ float s_cf[2][8];
  const long long gate_word = halo_ar_link_word(gate, (unsigned int)tid);
  if (tid < 16) {
    const int which = tid >> 3, k = tid & 7;
    float v = 0.0f;
    if (k < ns) {
      if (which == 0) v = arw_bf16_rnd(2.0f * arw_sigm(arw_coef_at(wl, wbf16, wst, k)));
      else            v = arw_bf16_rnd(1.0f - mf * arw_sigm(-arw_coef_at(rl, rbf16, rst, k)));
    }
    s_cf[which][k] = v;
  }
  const int w = (n16 + nb - 1) / nb;
  const int start = b * w;
  int end = start + w; if (end > n16) end = n16;
  const int k = start + tid;
  const bool live = k < end;
  const int wpr = n >> 3;
  const int row = live ? (k / wpr) : 0;
  const int i0  = live ? ((k - row * wpr) * 8) : 0;

  /* Preload local u (+ u2) and all ns residual streams into registers before the
   * sequence atomic + PCIe RTT so HBM reads overlap the P2P round-trip and u is read once. */
  const int4 v = live ? arw_u_word(u4, u2_4, k) : make_int4(0, 0, 0, 0);
  int4 s_pre[8];
  uint16_t* srow = s_buf + (size_t)row * sld;
  if (live) {
    for (int s = 0; s < ns; ++s)
      s_pre[s] = *reinterpret_cast<const int4*>(srow + (size_t)s * n + i0);
  }

  halo_ar_seq_take(seq_ctrs, nbw, s_seq, s_slot);
  const unsigned int sq = s_seq;
  const int slot = (int)s_slot;
  int4* ps = peer_base + (size_t)slot * slot_stride16;
  const int4* ms = my_base + (size_t)slot * slot_stride16;

  int4 m = make_int4(0, 0, 0, 0);
  halo_ar_word_handshake(peer_flags, my_flags, nbw, (unsigned)slot, (unsigned)b, sq, drain,
      [&](unsigned int& hh) {
        if (live) { ps[k] = v; hh = halo_archk_u4(v, 4u * (unsigned)k); }
      },
      [&](unsigned int& hh) {
        if (live) { m = ms[k]; hh += halo_archk_u4(m, 4u * (unsigned)k); }
      });
  halo_ar_link_landed(gate, gate_word, gate_ctr, (unsigned int)nb, (unsigned int)tid);

  if (live) {
    const int4 r = vadd<__hip_bfloat16, 8>(v, m);
    const uint16_t* ru = reinterpret_cast<const uint16_t*>(&r);
    float uv[8];
#pragma unroll
    for (int q = 0; q < 8; ++q) uv[q] = __uint_as_float((uint32_t)ru[q] << 16);
    for (int s = 0; s < ns; ++s) {
      const float bv = s_cf[0][s], gv = s_cf[1][s];
      const uint16_t* su = reinterpret_cast<const uint16_t*>(&s_pre[s]);
      int4 out_s;
      uint16_t* ou = reinterpret_cast<uint16_t*>(&out_s);
#pragma unroll
      for (int q = 0; q < 8; ++q) {
        const float sv = __uint_as_float((uint32_t)su[q] << 16);
        const float kept = arw_bf16_rnd(sv * gv);
        ou[q] = f32_to_bf16(kept + uv[q] * bv);
      }
      *reinterpret_cast<int4*>(srow + (size_t)s * n + i0) = out_s;
    }
  }
  if (CH::on) halo_chain_done();
}

}  // namespace

void halo_ar_wres_write(long peer_scratch, long my_scratch, long peer_flags, long my_flags,
                        long seq_ctrs, long slot_stride16, long u, long u2, long wl, long rl,
                        long st_buf, long M, long n, long ns, long sld, long wbf16, long wst,
                        long rbf16, long rst, double max_forget, long stream_i, long nblocks,
                        long nthreads, long drain, long acq, long gate, long gate_ctr,
                        long stage, long chain) {
  hipStream_t st = (hipStream_t)stream_i;
  if (n <= 0 || M <= 0 || (n & 7) || ns < 1 || ns > 8 || (sld & 7))
    throw std::runtime_error("ar_wres_write: bad geometry");
  const long words = M * n * 2 / 16;
  if (words > slot_stride16) throw std::runtime_error("ar_wres_write: message larger than slot");
  const int n16 = (int)words;
  const unsigned nbw = (unsigned)halo_ar_max_blocks();
  int nb = (int)nblocks;
  if (nb < 1) nb = 1;
  if (nb > n16) nb = n16;
  if (nb > HALO_AR_MAX_BLOCKS || (unsigned)nb > nbw)
    throw std::runtime_error("ar_wres_write: too many blocks");
  int nt = (int)nthreads;
  if (nt < 64) nt = 64;
  if (nt > 1024) nt = 1024;
  nt &= ~31;
  if (g_ar_form != 0 && (n16 + nb - 1) / nb <= nt && !stage) {
#define HALO_ARWWR(CH_)                                                                          \
    halo_ar_wres_write_reg_kernel<CH_><<<nb, nt, 0, st>>>(                                       \
        (const int4*)u, (const int4*)u2, (const void*)wl, (const void*)rl,                       \
        (uint16_t*)st_buf, (int4*)peer_scratch, (const int4*)my_scratch,                         \
        (unsigned int*)peer_flags, (unsigned int*)my_flags, (unsigned int*)seq_ctrs,             \
        n16, (int)n, (int)ns, sld, (int)wbf16, wst, (int)rbf16, rst, (float)max_forget,          \
        (int)slot_stride16, (int)drain, nbw, (long long*)gate, (unsigned int*)gate_ctr)
    if (chain) HALO_ARWWR(r4dchain); else HALO_ARWWR(HaloUnchained);
#undef HALO_ARWWR
    return;
  }
#define HALO_ARWW(CH_)                                                                           \
  halo_ar_wres_write_kernel<CH_><<<nb, nt, 0, st>>>(                                             \
      (const int4*)u, (const int4*)u2, (const void*)wl, (const void*)rl,                         \
      (uint16_t*)st_buf, (int4*)peer_scratch, (const int4*)my_scratch,                           \
      (unsigned int*)peer_flags, (unsigned int*)my_flags, (unsigned int*)seq_ctrs,               \
      n16, (int)n, (int)ns, sld, (int)wbf16, wst, (int)rbf16, rst, (float)max_forget,            \
      (int)slot_stride16, (int)drain, (int)acq, nbw, (long long*)gate, (unsigned int*)gate_ctr,  \
      (int)stage)
  if (chain) HALO_ARWW(r4dchain); else HALO_ARWW(HaloUnchained);
#undef HALO_ARWW
}
