/* Derived from libr4d/r4d_gdn_kkt_solve_k128_c64_bf16.hip by the libr2d rename transform (2026-10-26),
 * then ported to gfx1151; see libr2d/README.md. */
// r2d_gdn_kkt_solve_k128_c64_bf16.hip -- the gated-delta-net chunk preamble in one kernel:
//
//     A = (I + strict_lower(diag(beta) . K K^T . e^{g_i - g_j}))^{-1}     per chunk of 64
//
// Replaces FLA's chunk_scaled_dot_kkt_fwd + solve_tril, whose 64x64 fp32 intermediate per
// (chunk, head) round-trips through HBM. Here the gram stays in LDS and only the bf16 inverse is
// stored. Also:
//
//   * The gram is computed once per k head, not per v head: K K^T does not depend on beta or g,
//     so one workgroup owns a (chunk, k head) and applies each v head's scales to it.
//   * The gram is computed as its upper-triangle tiles. K K^T is symmetric, and read transposed
//     into A's strictly lower half each accumulator holds eight consecutive columns of one row:
//     one 16-byte LDS store instead of eight 2-byte ones.
//
// The decay is applied per element as e^{g_i-g_j}, not split about a per-chunk reference c: each
// half of e^{g_i-c} * e^{c-g_j} can overflow fp32 on its own. Here the exponent is always <= 0
// (g decreases along the chunk and only i > j is kept), and the eight exps per tile are cheap in
// a memory-bound kernel.
//
// The inverse is blocked 16 -> 32 -> 64. The four diagonal blocks use fp32 forward substitution
// (one wave each, one lane per column), cheaper than a WMMA Neumann series at this size and exact
// in fp32, as in FLA. The 32-merges and the 64-merge are WMMA, using
//
//     [[P, 0], [R, Q]]^-1 = [[P^-1, 0], [-Q^-1 R P^-1, Q^-1]]
//
// mma(X, Y) computes X . Y^T from two k-contiguous operands, so a left operand is row-major and a
// right operand is stored transposed. An accumulator writes its transpose contiguously, so the
// intermediates are staged transposed; the final inverse is assembled row-major for the HBM store.
//
// ---- gfx1151 port notes (everything below the gram loop is unchanged in arithmetic) -----------
// A gfx11 accumulator element e is D[2e + (lane>>4)][lane & 15], not gfx12's D[8*(lane>>4) + e]
// [lane & 15], so NO write-out here can keep libr4d's store arithmetic (r2d_gdn_wmma.h). Two
// cases, and the kernel is split between them by where the value has to land:
//
//   * a TRANSPOSED stage (TMP, and the gram's slice of A) -- eight consecutive rows of one column.
//     accPack() reassembles exactly that from the half-pair, so the store is libr4d's (dst[lo]
//     [8*hi]) with the eight values coming from accPack instead of f2bf4. The per-element scale
//     and mask must be applied BEFORE the exchange: the two halves scale different rows.
//   * a ROW-MAJOR stage into A (the two merge results), eight consecutive columns of one row.
//     accPack() of the gfx11 accumulator gives rows, so the merge is taken with its two operands
//     swapped -- mma is X.Y^T, so swapping them transposes the result and accPack then hands out
//     C[lo][8*hi + 0..7]. Same two fragments, read on the other side.
#include <hip/hip_runtime.h>
#include "r2d.h"
#include "r2d_common.h"   // lds_barrier
#include "r2d_gdn_args.h"

__device__ __forceinline__ uint16_t kkt_f32_to_bf16(float x) { return f32_to_bf16(x); }
__device__ __forceinline__ uint32_t kkt_pk_bf16(float a, float b) {
  return (uint32_t)f32_to_bf16(a) | ((uint32_t)f32_to_bf16(b) << 16);
}

__device__ __forceinline__ float kkt_bf2f_u16(unsigned short x) {
  return __uint_as_float((uint32_t)x << 16);
}
__device__ __forceinline__ float kkt_bf2f_lo(uint32_t w) {
  return __uint_as_float(w << 16);
}
__device__ __forceinline__ float kkt_bf2f_hi(uint32_t w) {
  return __uint_as_float(w & 0xFFFF0000u);
}
typedef _Float16 gdn_f16x2 __attribute__((ext_vector_type(2)));
__device__ __forceinline__ uint32_t gdn_f16x2_pk(float a, float b) {
  return __builtin_bit_cast(uint32_t, (gdn_f16x2)__builtin_amdgcn_cvt_pkrtz(a, b));
}
__device__ __forceinline__ uint32_t gdn_bf2_to_f16x2(uint32_t bf2) {
  return gdn_f16x2_pk(__uint_as_float(bf2 << 16), __uint_as_float(bf2 & 0xffff0000u));
}
__device__ __forceinline__ float gdn_fdot2(uint32_t a, uint32_t b, float c) {
  return __builtin_amdgcn_fdot2(__builtin_bit_cast(gdn_f16x2, a),
                                __builtin_bit_cast(gdn_f16x2, b), c, false);
}

#define BT   64                 // chunk
#define KD  128                 // head_k
#define NBK   4                 // 16x16 blocks per chunk edge
#define AP   72                 // row pitch of A in shorts (144 B), 16B-aligned rows
#define NW    4
#define NTHR (NW * 32)

// LDS layout (13,824 B -> 4 blocks/CU = 16 waves/CU on gfx1030):
//   - sK[16][64] (4,096 B) holds 32-element K tiles for the non-DPP Gram computation P = K K^T.
//   - A[64][72] (9,216 B) + TMP[32][32] (4,096 B) are formed in-place per v head.
struct __attribute__((aligned(16))) KkSmem {
  union {
    uint32_t sK[16][64];
    struct {
      unsigned short A[BT][AP];
      float TMP[32][32];
    };
  };
  float gb[BT], bt[BT];
};

template <int HG_RATIO>
__global__
__launch_bounds__(NTHR)
__attribute__((amdgpu_waves_per_eu(4, 8)))
void r2d_gdn_kkt_solve_kernel(const unsigned short* __restrict__ k,
                              const float* __restrict__ beta,
                              const float* __restrict__ g,
                              unsigned short* __restrict__ Ao,
                              const int* __restrict__ cu,
                              int N, int H, int Hg)
{
  __shared__ KkSmem s;
  const int tid = (int)threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int wm = warp >> 1, wn = warp & 1;
  const int lm = lane >> 2, ln = lane & 3, lo = lane & 15;
  const int hg = (int)blockIdx.y;

  // Resolve the flat chunk id to (sequence, chunk).
  int n = -1, t0 = 0, bos = 0, rows = 0;
  {
    int acc = 0, want = (int)blockIdx.x;
    for (int i = 0; i < N; ++i) {
      const int b = cu[i], e = cu[i + 1];
      const int nc = (e - b + BT - 1) / BT;
      if (want < acc + nc) { n = i; bos = b; t0 = (want - acc) * BT;
                             rows = min(BT, e - b - t0); break; }
      acc += nc;
    }
    if (n < 0) return;
  }

  // ---- 1. Gram P = K @ K^T, once for all HG_RATIO v heads (2x2 waves, 4x8 tile) ----
  const unsigned short* kp = k + ((size_t)(bos + t0) * Hg + hg) * KD;
  const size_t krow = (size_t)Hg * KD;
  const int a_col = wm * 32 + lm * 4;
  const int b_col0 = wn * 32 + ln * 4;
  const int b_col1 = b_col0 + 16;
  const bool tri_active = !(wm == 0 && wn == 1);

  float P[4][8];
#pragma unroll
  for (int im = 0; im < 4; ++im)
#pragma unroll
    for (int in = 0; in < 8; ++in) P[im][in] = 0.0f;

  const int ld_r0 = tid >> 2, ld_r1 = ld_r0 + 32, ld_kg = tid & 3;
  const int sw_ld = ld_kg << 3;
  for (int kt = 0; kt < 4; ++kt) {
    const int k0 = kt * 32;
    const uint4 kv0 = (ld_r0 < rows)
        ? *(const uint4*)(kp + (size_t)ld_r0 * krow + k0 + ld_kg * 8)
        : make_uint4(0u, 0u, 0u, 0u);
    const uint4 kv1 = (ld_r1 < rows)
        ? *(const uint4*)(kp + (size_t)ld_r1 * krow + k0 + ld_kg * 8)
        : make_uint4(0u, 0u, 0u, 0u);
    const uint32_t kd0[4] = { kv0.x, kv0.y, kv0.z, kv0.w };
    const uint32_t kd1[4] = { kv1.x, kv1.y, kv1.z, kv1.w };
#pragma unroll
    for (int d = 0; d < 4; ++d) {
      s.sK[ld_kg * 4 + d][ld_r0 ^ sw_ld] = gdn_bf2_to_f16x2(kd0[d]);
      s.sK[ld_kg * 4 + d][ld_r1 ^ sw_ld] = gdn_bf2_to_f16x2(kd1[d]);
    }
    lds_barrier();

    if (tri_active) {
#pragma unroll 1
      for (int kg = 0; kg < 4; ++kg) {
        const int sw = kg << 3;
        const uint32_t* pa  = &s.sK[kg * 4][a_col ^ sw];
        const uint32_t* pb0 = &s.sK[kg * 4][b_col0 ^ sw];
        const uint32_t* pb1 = &s.sK[kg * 4][b_col1 ^ sw];
#pragma unroll 1
        for (int d = 0; d < 4; ++d) {
          const uint4 av  = *(const uint4*)(pa + d * 64);
          const uint4 bv0 = *(const uint4*)(pb0 + d * 64);
          const uint4 bv1 = *(const uint4*)(pb1 + d * 64);
          const uint32_t au[4] = { av.x, av.y, av.z, av.w };
          const uint32_t bu[8] = { bv0.x, bv0.y, bv0.z, bv0.w, bv1.x, bv1.y, bv1.z, bv1.w };
#pragma unroll
          for (int im = 0; im < 4; ++im)
#pragma unroll
            for (int in = 0; in < 8; ++in)
              P[im][in] = gdn_fdot2(au[im], bu[in], P[im][in]);
        }
      }
    }
    lds_barrier();
  }

  // Zero A once after sK is retired (strictly-upper 32x32 stays 0 across all v heads).
  for (int i = tid; i < BT * AP / 8; i += NTHR) ((uint4*)&s.A[0][0])[i] = make_uint4(0u, 0u, 0u, 0u);

  const int blk = warp >> 1, wh = warp & 1, r0_32 = blk * 32;
  const int i_loc = wh * 8 + lm, j_base = ln * 4;
  const int r_a0 = wm * 16 + lm * 2, r_a1 = r_a0 + 1, c_a = wn * 16 + ln * 4;

  for (int hh = 0; hh < HG_RATIO; ++hh) {
    const int hv = hg * HG_RATIO + hh;

    // ---- per-head gate and beta for this chunk
    if (tid < BT) {
      const int t = min(tid, rows - 1);
      s.gb[tid] = g[(size_t)(bos + t0 + t) * H + hv];
      s.bt[tid] = beta[(size_t)(bos + t0 + t) * H + hv];
    }
    lds_barrier();

    // ---- scale, mask and place the gram as the strictly lower half of A ----
    if (tri_active) {
#pragma unroll
      for (int im = 0; im < 4; ++im) {
        const int i = a_col + im;
        const bool live = (i < rows);
        const float bi = live ? s.bt[i] : 0.0f;
        const float gi = live ? s.gb[i] : 0.0f;
        float v0_4[4], v4_8[4];
#pragma unroll
        for (int in = 0; in < 4; ++in) {
          const int j0 = b_col0 + in;
          v0_4[in] = (live && i > j0 && j0 < rows) ? (bi * __expf(gi - s.gb[j0]) * P[im][in]) : 0.0f;
          const int j1 = b_col1 + in;
          v4_8[in] = (live && i > j1 && j1 < rows) ? (bi * __expf(gi - s.gb[j1]) * P[im][in + 4]) : 0.0f;
        }
        *(uint2*)&s.A[i][b_col0] = make_uint2(kkt_pk_bf16(v0_4[0], v0_4[1]),
                                              kkt_pk_bf16(v0_4[2], v0_4[3]));
        *(uint2*)&s.A[i][b_col1] = make_uint2(kkt_pk_bf16(v4_8[0], v4_8[1]),
                                              kkt_pk_bf16(v4_8[2], v4_8[3]));
      }
    }
    lds_barrier();

    // ---- 1. the four diagonal blocks, by fp32 forward substitution ----
    for (int p = warp; p < NBK; p += NW) {
      const int b0 = p * 16;
      if (b0 >= rows) continue;
      float d[16];
#pragma unroll
      for (int i = 0; i < 16; ++i) {
        float acc = 0.0f;
#pragma unroll
        for (int j = 0; j < 16; ++j)
          if (j < i) acc = fmaf(kkt_bf2f_u16(s.A[b0 + i][b0 + j]), d[j], acc);
        d[i] = ((lo == i) ? 1.0f : 0.0f) - acc;
      }
      if (lane < 16) {
#pragma unroll
        for (int i = 0; i < 16; ++i) s.A[b0 + i][b0 + lo] = kkt_f32_to_bf16(d[i]);
      }
    }
    lds_barrier();

    // ---- 2. the two 32-merges: M10 = -D1 @ A10 @ D0 ----
    if (rows > 16) {
      if (r0_32 + 16 < rows) {
        float x[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
#pragma unroll 1
        for (int kk = 0; kk < 16; ++kk) {
          const float a = kkt_bf2f_u16(s.A[r0_32 + 16 + i_loc][r0_32 + kk]);
          const uint2 d0 = *(const uint2*)&s.A[r0_32 + kk][r0_32 + j_base];
          x[0] = fmaf(a, kkt_bf2f_lo(d0.x), x[0]);
          x[1] = fmaf(a, kkt_bf2f_hi(d0.x), x[1]);
          x[2] = fmaf(a, kkt_bf2f_lo(d0.y), x[2]);
          x[3] = fmaf(a, kkt_bf2f_hi(d0.y), x[3]);
        }
        *(float4*)&s.TMP[blk * 16 + i_loc][j_base] = make_float4(x[0], x[1], x[2], x[3]);
      }
      lds_barrier();

      if (r0_32 + 16 < rows) {
        float y[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
#pragma unroll 1
        for (int kk = 0; kk < 16; ++kk) {
          const float d1 = kkt_bf2f_u16(s.A[r0_32 + 16 + i_loc][r0_32 + 16 + kk]);
          const float4 xv = *(const float4*)&s.TMP[blk * 16 + kk][j_base];
          y[0] = fmaf(d1, xv.x, y[0]);
          y[1] = fmaf(d1, xv.y, y[1]);
          y[2] = fmaf(d1, xv.z, y[2]);
          y[3] = fmaf(d1, xv.w, y[3]);
        }
        *(uint2*)&s.A[r0_32 + 16 + i_loc][r0_32 + j_base] = make_uint2(
            kkt_pk_bf16(-y[0], -y[1]), kkt_pk_bf16(-y[2], -y[3]));
      }
      lds_barrier();
    }

    // ---- 3. the 64-merge: M[32:,:32] = -Q^-1 @ (R @ P^-1) ----
    if (rows > 32) {
      {
        float y0[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
        float y1[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
#pragma unroll 1
        for (int kk = wn * 16; kk < 32; ++kk) {
          const float a0 = kkt_bf2f_u16(s.A[32 + r_a0][kk]);
          const float a1 = kkt_bf2f_u16(s.A[32 + r_a1][kk]);
          const uint2 pv = *(const uint2*)&s.A[kk][c_a];
          const float p0 = kkt_bf2f_lo(pv.x), p1 = kkt_bf2f_hi(pv.x);
          const float p2 = kkt_bf2f_lo(pv.y), p3 = kkt_bf2f_hi(pv.y);
          y0[0] = fmaf(a0, p0, y0[0]); y0[1] = fmaf(a0, p1, y0[1]);
          y0[2] = fmaf(a0, p2, y0[2]); y0[3] = fmaf(a0, p3, y0[3]);
          y1[0] = fmaf(a1, p0, y1[0]); y1[1] = fmaf(a1, p1, y1[1]);
          y1[2] = fmaf(a1, p2, y1[2]); y1[3] = fmaf(a1, p3, y1[3]);
        }
        *(float4*)&s.TMP[r_a0][c_a] = make_float4(y0[0], y0[1], y0[2], y0[3]);
        *(float4*)&s.TMP[r_a1][c_a] = make_float4(y1[0], y1[1], y1[2], y1[3]);
      }
      lds_barrier();

      {
        float z0[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
        float z1[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
#pragma unroll 1
        for (int kk = 0; kk < (wm + 1) * 16; ++kk) {
          const float q0 = kkt_bf2f_u16(s.A[32 + r_a0][32 + kk]);
          const float q1 = kkt_bf2f_u16(s.A[32 + r_a1][32 + kk]);
          const float4 yv = *(const float4*)&s.TMP[kk][c_a];
          z0[0] = fmaf(q0, yv.x, z0[0]); z0[1] = fmaf(q0, yv.y, z0[1]);
          z0[2] = fmaf(q0, yv.z, z0[2]); z0[3] = fmaf(q0, yv.w, z0[3]);
          z1[0] = fmaf(q1, yv.x, z1[0]); z1[1] = fmaf(q1, yv.y, z1[1]);
          z1[2] = fmaf(q1, yv.z, z1[2]); z1[3] = fmaf(q1, yv.w, z1[3]);
        }
        *(uint2*)&s.A[32 + r_a0][c_a] = make_uint2(
            kkt_pk_bf16(-z0[0], -z0[1]), kkt_pk_bf16(-z0[2], -z0[3]));
        *(uint2*)&s.A[32 + r_a1][c_a] = make_uint2(
            kkt_pk_bf16(-z1[0], -z1[1]), kkt_pk_bf16(-z1[2], -z1[3]));
      }
      lds_barrier();
    }

    // ---- store: one row of the inverse is 64 bf16, contiguous in HBM ----
    {
      unsigned short* op = Ao + ((size_t)(bos + t0) * H + hv) * BT;
      const size_t orow = (size_t)H * BT;
      for (int r = tid / 8; r < rows; r += NTHR / 8) {
        const int c8 = (tid & 7) * 8;
        *(uint4*)(op + (size_t)r * orow + c8) = *(const uint4*)(&s.A[r][c8]);
      }
    }
    if (hh + 1 < HG_RATIO) lds_barrier();
  }
}

extern "C" int r2d_gdn_kkt_solve_k128_c64_bf16(const void* k, const void* beta, const void* g,
                                               void* A, const void* cu, int N, int T, int H,
                                               int Hg, int K, int bt, void* stream)
{
  if (K != KD || bt != BT) return -1;
  if (H % Hg) return -2;
  const int nchunk_ub = (T + BT - 1) / BT + N;   // sum of per-sequence chunk counts, bounded
  dim3 grid(nchunk_ub, Hg), blk(NTHR);
#define KK_LAUNCH(R)                                                                          \
  hipLaunchKernelGGL((r2d_gdn_kkt_solve_kernel<R>), grid, blk, 0, (hipStream_t)stream,        \
                     (const unsigned short*)k, (const float*)beta, (const float*)g,           \
                     (unsigned short*)A, (const int*)cu, N, H, Hg)
  switch (H / Hg) {
    case 1: KK_LAUNCH(1); break;
    case 2: KK_LAUNCH(2); break;
    case 3: KK_LAUNCH(3); break;
    case 4: KK_LAUNCH(4); break;
    case 6: KK_LAUNCH(6); break;
    case 8: KK_LAUNCH(8); break;
    default: return -3;
  }
#undef KK_LAUNCH
  return (int)hipGetLastError();
}

// ============================================================== the plugin ABI entry points
// Shared operand helpers: r2d_gdn_args.h.
/* ------------------------------------------------------------------ kkt solve */

enum { KS_K = 0, KS_BETA, KS_G, KS_CU, KS_A };

extern "C" int r2d_rad_gdn_kkt_solve(const RadArgs* a, RadStream s) {
    if (gdn_dims_ok() != RAD_OK) return R2D_NO(RAD_E_SHAPE);
    const RadTensor* k  = r2d_opt(a, KS_K);
    const RadTensor* bt = r2d_opt(a, KS_BETA);
    const RadTensor* g  = r2d_opt(a, KS_G);
    const RadTensor* cu = r2d_opt(a, KS_CU);
    const RadTensor* A  = r2d_opt(a, KS_A);
    if (!k || !bt || !g || !cu || !A) return R2D_NO(RAD_E_INVAL);
    if (k->rank != 3 || bt->rank != 2 || g->rank != 2 || A->rank != 3) return R2D_NO(RAD_E_SHAPE);
    if (!r2d_contig(k) || !r2d_contig(bt) || !r2d_contig(g) || !r2d_contig(A))
        return R2D_NO(RAD_E_STRIDE);
    /* bf16 k and A (the output, written as bf16); fp32 beta and gate. */
    R2D_DT(k, RAD_BF16); R2D_DT(A, RAD_BF16); R2D_DT(bt, RAD_F32); R2D_DT(g, RAD_F32);

    int N = 0;
    int rc = seqs_of(cu, &N);
    if (rc != RAD_OK) return rc;

    const long long T  = k->shape[0];
    const long long Hg = k->shape[1];
    const long long K  = k->shape[2];
    const long long H  = bt->shape[1];
    const long long chunk = A->shape[2];
    if (g->shape[0] != T || g->shape[1] != H || bt->shape[0] != T) return R2D_NO(RAD_E_SHAPE);
    if (A->shape[0] != T || A->shape[1] != H) return R2D_NO(RAD_E_SHAPE);
    if (H == 0 || Hg == 0 || H % Hg) return R2D_NO(RAD_E_SHAPE);

    return R2D_RAW(r2d_gdn_kkt_solve_k128_c64_bf16(k->data, bt->data, g->data, A->data,
                                                   cu->data, N, (int)T, (int)H, (int)Hg, (int)K,
                                                   (int)chunk, s));
}

