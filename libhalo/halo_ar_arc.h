#pragma once
// halo_ar_arc.h: the lossless chunk codec of the coded all-reduce pushes, ~12.1 bits a bf16 value
// instead of 16. Used by the two-rank coded fused writes and standalone all-reduce
// (halo_ar_oneshot_2rank_exact.hip).
//
// A chunk is one int4 word (8 bf16 values); 8 consecutive chunks (64 values, 8 adjacent lanes of a
// wave) form a group that shares a base exponent, and each value keeps its sign, its 7 mantissa
// bits and a 4-bit exponent offset (0 = an exact zero, 1..15 = base .. base + 14): 8 values to 3
// dwords. A group holding a subnormal, an inf or NaN, or an exponent range past 14 codes to base
// 0xFF and its chunks travel raw. Decoding gives back the same 16 bits of every value.
#include <hip/hip_runtime.h>
#include "halo_common.h"

__device__ __forceinline__ unsigned halo_arc_shfl(unsigned v, int src) {
  return (unsigned)__builtin_amdgcn_ds_bpermute(src << 2, (int)v);
}

struct HaloArcEnc { unsigned w[3]; unsigned base; };

// Code this lane's chunk; every lane of the wave calls (a lane past the end with valid false).
__device__ __forceinline__ HaloArcEnc halo_arc_enc(int4 v, bool valid) {
  const unsigned d[4] = {(unsigned)v.x, (unsigned)v.y, (unsigned)v.z, (unsigned)v.w};
  unsigned emin = 255u, emax = 0u, bad = 0u;
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const unsigned u = (d[i >> 1] >> ((i & 1) * 16)) & 0xffffu;
    const unsigned e = (u >> 7) & 0xffu, m = u & 0x7fu;
    if (e) { emin = e < emin ? e : emin; emax = e > emax ? e : emax; }
    bad |= (unsigned)(e == 0u && m != 0u) | (unsigned)(e == 255u);
  }
  if (!valid) { emin = 255u; emax = 0u; bad = 0u; }
  // 8-lane XOR butterfly on DPP (halo_xor_lane_u32) instead of ds_bpermute.
  {
    const unsigned a1 = halo_xor_lane_u32<1>(emin), b1 = halo_xor_lane_u32<1>(emax), c1 = halo_xor_lane_u32<1>(bad);
    emin = a1 < emin ? a1 : emin; emax = b1 > emax ? b1 : emax; bad |= c1;
    const unsigned a2 = halo_xor_lane_u32<2>(emin), b2 = halo_xor_lane_u32<2>(emax), c2 = halo_xor_lane_u32<2>(bad);
    emin = a2 < emin ? a2 : emin; emax = b2 > emax ? b2 : emax; bad |= c2;
    const unsigned a4 = halo_xor_lane_u32<4>(emin), b4 = halo_xor_lane_u32<4>(emax), c4 = halo_xor_lane_u32<4>(bad);
    emin = a4 < emin ? a4 : emin; emax = b4 > emax ? b4 : emax; bad |= c4;
  }
  HaloArcEnc r;
  const unsigned base = emin == 255u ? 1u : emin;
  r.base = (bad || emax > base + 14u) ? 0xFFu : base;
  unsigned c[8];
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const unsigned u = (d[i >> 1] >> ((i & 1) * 16)) & 0xffffu;
    const unsigned e = (u >> 7) & 0xffu, m = u & 0x7fu, sg = u >> 15;
    c[i] = (sg << 11) | (m << 4) | (e ? (e - base + 1u) & 15u : 0u);
  }
  r.w[0] = c[0] | (c[1] << 12) | (c[2] << 24);
  r.w[1] = (c[2] >> 8) | (c[3] << 4) | (c[4] << 16) | (c[5] << 28);
  r.w[2] = (c[5] >> 4) | (c[6] << 8) | (c[7] << 20);
  return r;
}

__device__ __forceinline__ int4 halo_arc_dec(const unsigned (&w)[3], unsigned base) {
  unsigned c[8];
  c[0] = w[0] & 0xfffu; c[1] = (w[0] >> 12) & 0xfffu; c[2] = (w[0] >> 24) | ((w[1] & 0xfu) << 8);
  c[3] = (w[1] >> 4) & 0xfffu; c[4] = (w[1] >> 16) & 0xfffu; c[5] = (w[1] >> 28) | ((w[2] & 0xffu) << 4);
  c[6] = (w[2] >> 8) & 0xfffu; c[7] = w[2] >> 20;
  unsigned u[8];
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const unsigned off = c[i] & 15u;
    u[i] = ((c[i] >> 11) << 15) | ((off ? base + off - 1u : 0u) << 7) | ((c[i] >> 4) & 0x7fu);
  }
  int4 v;
  v.x = (int)(u[0] | (u[1] << 16)); v.y = (int)(u[2] | (u[3] << 16));
  v.z = (int)(u[4] | (u[5] << 16)); v.w = (int)(u[6] | (u[7] << 16));
  return v;
}
