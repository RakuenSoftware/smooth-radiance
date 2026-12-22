/* Derived from libr4d/r4d_gemm_mxfp4a8_gemv.hip by the libr2d rename transform (2026-10-26),
 * then ported to gfx1151; see libr2d/README.md. */
// r2d_gemm_mxfp4a8_gated.hip - gemm_mxfp4a8_gated_gemv: the m64 kernel's WMMA form over a gate_up
// weight with gated_quant_fp8's pass in its epilogue, gfx1151. The row's constraint set is M <= 8,
// K a multiple of 128, N a multiple of 256. A block is one 16-column tile of the gated output:
// sixteen waves, eight K waves over the gate tile (weight rows 16 j ..) and eight over the up tile
// (rows n + 16 j ..), each tile's partials met in LDS in the m64 kernel's order.
//
// The block forms silu(gate) * up in bf16 for its sixteen columns and each row's amax over them.
// The quantiser's scale is per 128 columns (one activation scale group of the down projection's
// input), so the eight blocks of a group leave their products and amaxes in the op's scratch (a
// bf16 product plane [M, n] and amax tiles [n/16][M]) and the last of a group's eight blocks to
// arrive (an agent-scope counter per group, keyed on the output as the decode row's) takes the
// group's amax and writes its codes and scales.
//
// Byte-identical to the m64 kernel (r2d_gemm_mxfp4a8_nt_m64.hip, the row `gemm_mxfp4a8_gemv`
// resolves to at every M) followed by gated_quant_fp8 on gfx1151, because the m64 kernel's
// accumulation order is shape-deterministic and M-independent:
//   - A and W both dequantise to exact bf16 and take r2d::mma (the bf16 WMMA, exact products),
//     the e2m1 fold per 32-block against the per-row reference, exactly m64's fragment arithmetic;
//   - a chunk is a whole 32-block pair (the m64 k-loop step), one (row, 128) activation scale per
//     chunk on the block-scaled grid, fmaf'd into the running total exactly as m64's fold; the
//     per-32 fold d = ref - e8 reads N and K only (never M), so wave v of a tile runs chunk
//     v, v+16, ... of the same block's chunk order, and the LDS partials are summed v = 0, 1, ...
//     from zero, as the m64 kernel's epilogue adds its waves' rows of red[] in split order;
//   - on the per-row grid the m64 kernel scales the total once at the store; here the scale
//     multiplies into the bf16 round before silu, which is what the pair (m64 then
//     gated_quant_fp8) does too;
//   - from there the arithmetic is r2d_fused_quant_fp8.hip's gated_quant_fp8_kernel: silu(gate)
//     * up rounded to bf16, the group's amax (a max, so the blocks' order does not matter), scale
//     amax / 448, codes through q8_pack4. ACT 1 is the GeGLU form: gelu_mul's tanh GELU with its
//     constants (r2d_model_bf16.hip), the product rounded to bf16 as gelu_mul stores it, then
//     quant_act_fp8's quantiser, the same arithmetic as gated_quant_fp8's.
//
// gfx1151 differences from the reference form: both fragments are the gfx11 layout (a lane holds
// its one row's whole 16-wide k run of exact bf16), and the LDS partial is written at the gfx11
// accumulator mapping sP[half][kv][2e + (lane>>4)][lane & 15] -- for each (m, c) exactly one
// (lane, slot) writes, so the m64-order reduction over kv is unchanged. The A fragment is the
// row's full sixteen bytes (gfx12's khalf split of the load is gone with the half-split fragment).
#include "r2d.h"
#include "r2d_gemm_args.h"
#include "r2d_common.h"
#include "r2d_gdn_wmma.h"
#include "r2d_fp8_wmma.h"
#include "r2d_wmma.h"
#include "r2d_mxfp4.h"
#include "r2d_q8.h"
#include <hip/hip_bf16.h>
#include <cstdint>
#include <map>
#include <mutex>
#include <utility>

#define R2D_MXG_MAX_M 8           // the row's band (gemv's: M <= 8)
#define R2D_MXGG_MAX_GROUPS 1024  // the gated fold's counter block: a gated width up to 131072

__device__ __forceinline__ float mxg_bf2f(uint16_t h) { return __uint_as_float((uint32_t)h << 16); }
__device__ __forceinline__ uint16_t mxg_f2bf(float f) {   // as r2d_fused_quant_fp8.hip's f2bf
  const uint32_t u = __float_as_uint(f);
  return (uint16_t)((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}

template <int MR, bool ABLK, int ACT>
__global__ __launch_bounds__(512) void r2d_gemm_mxfp4a8_gated_kernel(
    const unsigned char* __restrict__ A, const float* __restrict__ As,
    const unsigned char* __restrict__ W, const unsigned char* __restrict__ Ws,
    const unsigned char* __restrict__ Wref, uint8_t* __restrict__ Q, float* __restrict__ S,
    uint16_t* __restrict__ Y, uint16_t* __restrict__ H, unsigned* __restrict__ cnt, int M, int K,
    int n, int SK, int as_rs, int lda, int ldws, int q_ld, int s_ld, int y_ld) {
  // One block per 16-column tile of the gated output: SK waves, each a contiguous K split, as
  // r2d_gemm_mxfp4a8_m8_kernel's geometry, reproducing its accumulation order bit for bit.
  // Lanes 0..15 hold the gate tile (nt = j); lanes 16..31 hold the up tile (nt = n/16 + j).
  extern __shared__ float red[];
  __shared__ unsigned s_last;
  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int nwaves = __builtin_amdgcn_readfirstlane(blockDim.x >> 5);
  const int ksplit = __builtin_amdgcn_readfirstlane(tid >> 5);
  const int j = blockIdx.x;
  const int r = lane & 15, half = lane >> 4;
  (void)Wref;
  const int nt = (half ? (n >> 4) : 0) + j;
  const int wrow = nt * 16 + r;
  const int Ks = K / SK, kbase = ksplit * Ks, ksteps = K >> 4, nblk = Ks >> 5;

  const int a_row = lane >> 2, a_row_c = a_row < M ? a_row : M - 1, a_col = (lane & 3) * 4;
  const unsigned* wp = (const unsigned*)W + ((size_t)nt * ksteps + (kbase >> 4)) * 32 + r;
  const unsigned char* wsp = Ws + (size_t)(kbase >> 5) * ldws + wrow;
  const unsigned char* ap = A + (size_t)a_row_c * lda + kbase + a_col;

  float acc[MR];
#pragma unroll
  for (int m = 0; m < MR; ++m) acc[m] = 0.f;

  for (int b = 0; b < nblk; ++b) {
    const unsigned dw0 = __builtin_nontemporal_load(wp + 0);
    const unsigned dw1 = __builtin_nontemporal_load(wp + 16);
    const unsigned dw2 = __builtin_nontemporal_load(wp + 32);
    const unsigned dw3 = __builtin_nontemporal_load(wp + 48);
    const uint32_t a4_0 = *(const uint32_t*)(ap + 0);
    const uint32_t a4_1 = *(const uint32_t*)(ap + 16);
    const int e8 = (int)(*wsp);
    wp += 64; ap += 32; wsp += ldws;

    float tmp[MR];
#pragma unroll
    for (int m = 0; m < MR; ++m) tmp[m] = 0.f;

    {
      uint32_t alo, ahi, b0[4], b1[4];
      r2d_e4m3x4_to_f16x2(a4_0, alo, ahi);
      r2d_mx_frag8_f16(dw0, b0);
      r2d_mx_frag8_f16(dw1, b1);
#pragma unroll
      for (int m = 0; m < MR; ++m) {
#pragma unroll
        for (int d = 0; d < 4; ++d) {
          const uint32_t s0 = __builtin_amdgcn_readlane(alo, m * 4 + d);
          const uint32_t s1 = __builtin_amdgcn_readlane(ahi, m * 4 + d);
          const uint32_t bv0 = (d < 2) ? b0[2 * d]     : b1[2 * (d - 2)];
          const uint32_t bv1 = (d < 2) ? b0[2 * d + 1] : b1[2 * (d - 2) + 1];
          tmp[m] = r2d_mx_fdot2(s0, bv0, tmp[m]);
          tmp[m] = r2d_mx_fdot2(s1, bv1, tmp[m]);
        }
      }
    }
    {
      uint32_t alo, ahi, b0[4], b1[4];
      r2d_e4m3x4_to_f16x2(a4_1, alo, ahi);
      r2d_mx_frag8_f16(dw2, b0);
      r2d_mx_frag8_f16(dw3, b1);
#pragma unroll
      for (int m = 0; m < MR; ++m) {
#pragma unroll
        for (int d = 0; d < 4; ++d) {
          const uint32_t s0 = __builtin_amdgcn_readlane(alo, m * 4 + d);
          const uint32_t s1 = __builtin_amdgcn_readlane(ahi, m * 4 + d);
          const uint32_t bv0 = (d < 2) ? b0[2 * d]     : b1[2 * (d - 2)];
          const uint32_t bv1 = (d < 2) ? b0[2 * d + 1] : b1[2 * (d - 2) + 1];
          tmp[m] = r2d_mx_fdot2(s0, bv0, tmp[m]);
          tmp[m] = r2d_mx_fdot2(s1, bv1, tmp[m]);
        }
      }
    }

    const float ef = r2d_mx_e8m0_f32(e8);
    const int kg128 = (kbase + b * 32) >> 7;
#pragma unroll
    for (int m = 0; m < MR; ++m) {
      float f = ef;
      if constexpr (ABLK) {
        const int rm = m < M ? m : M - 1;
        f *= As[(size_t)rm * as_rs + kg128];
      }
      acc[m] = fmaf(tmp[m], f, acc[m]);
    }
  }

  // Store each split's partials to LDS, then reduce in ascending split order (lanes 0..15).
#pragma unroll
  for (int m = 0; m < MR; ++m) red[(ksplit * MR + m) * 32 + lane] = acc[m];
  __syncthreads();
  const int g = j >> 3;                          // the 128-column group
  for (int m = ksplit; m < M; m += SK) {
    if (lane < 16) {
      float vg = 0.f, vu = 0.f;
      for (int s = 0; s < SK; ++s) {
        vg += red[(s * MR + m) * 32 + lane];
        vu += red[(s * MR + m) * 32 + 16 + lane];
      }
      if constexpr (!ABLK) {
        const float am = As[(size_t)m * as_rs];
        vg *= am;
        vu *= am;
      }
      const uint16_t hg = mxg_f2bf(vg), hu = mxg_f2bf(vu);
      const float gv = mxg_bf2f(hg);
      float a_;
      if constexpr (ACT == 0)
        a_ = gv / (1.0f + __expf(-gv));
      else {
        const float k0 = 0.7978845608028654f, k1 = 0.044715f;
        a_ = 0.5f * gv * (1.0f + tanhf(k0 * (gv + k1 * gv * gv * gv)));
      }
      const uint16_t h = mxg_f2bf(a_ * mxg_bf2f(hu));
      const int cg = j * 16 + lane;
      if (Y) Y[(size_t)m * y_ld + cg] = h;
      H[(size_t)m * n + cg] = h;
    }
  }
  // Every thread's stores are ordered before the counter; then the group's last arriver quantises.
  __threadfence();
  __syncthreads();
  if (tid == 0)
    s_last = __hip_atomic_fetch_add(&cnt[g], 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);
  __syncthreads();
  if (s_last != 7u) return;                      // the group's eight blocks all landed
  if (tid == 0) cnt[g] = 0u;                     // reset for the next launch
  __threadfence();                               // acquire, before reading the other blocks'
  // gated_quant_fp8's quantiser: one wave a row's group, a lane four consecutive columns.
  for (int m = __builtin_amdgcn_readfirstlane(tid >> 5); m < M; m += nwaves) {
    const int c0 = g * 128 + lane * 4;
    float v[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) v[i] = mxg_bf2f(H[(size_t)m * n + c0 + i]);
    float mx = fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3])));
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor(mx, o));
    const float sc = mx > 0.0f ? mx * (1.0f / q8_top<false>()) : 1.0f;
    if (lane == 0) S[(size_t)m * s_ld + g] = sc;
    const float inv = 1.0f / sc;
    *(uint32_t*)(Q + (size_t)m * q_ld + c0) = q8_pack4<false>(v[0], v[1], v[2], v[3], inv);
  }
}

namespace {
// The arrival counters, one block per output buffer, as the decode row's (mxd_out_ctr): not in the
// scratch, which other ops overwrite, since they must be zero at entry. One allocation per (device,
// output), kept zero by the reducer and never freed (a recorded pass replays the pointer).
unsigned* mxgg_out_ctr(const void* out) {
  static std::mutex mu;
  static std::map<std::pair<int, const void*>, unsigned*> blocks;
  int dev = 0;
  if (hipGetDevice(&dev) != hipSuccess) return nullptr;
  std::lock_guard<std::mutex> lk(mu);
  const auto key = std::make_pair(dev, out);
  if (auto it = blocks.find(key); it != blocks.end()) return it->second;
  unsigned* p = nullptr;
  if (hipMalloc((void**)&p, R2D_MXGG_MAX_GROUPS * sizeof(unsigned)) != hipSuccess) return nullptr;
  // Zero before any launch reads it: the memset is on the null stream, which the engine's streams
  // need not wait for, so wait here (as mxd_out_ctr and the MoE router counters do).
  if (hipMemset(p, 0, R2D_MXGG_MAX_GROUPS * sizeof(unsigned)) != hipSuccess ||
      hipDeviceSynchronize() != hipSuccess) {
    (void)hipFree(p);
    return nullptr;
  }
  blocks.emplace(key, p);
  return p;
}

// The scratch: the gated product [M, n] in bf16. The quantiser reads it back after the group's
// last block arrives (it needs all 128 columns' values for the amax), so it cannot live in LDS.
long long mxgg_h_bytes(long long M, long long n) { return (M * n * 2 + 255) / 256 * 256; }
long long mxgg_scratch_bytes(long long M, long long n) { return mxgg_h_bytes(M, n); }

void mxgg_launch(bool ablk, int act, const void* a, const void* as, const void* w, const void* ws,
                 const void* wr, void* q, void* s, void* y, void* scratch,
                 unsigned* cnt, int M, int K, int n, int SK, int as_rs, int lda, int ldws, int q_ld,
                 int s_ld, int y_ld, RadStream stream) {
  const int mr = (M == 1) ? 1 : (M == 2 ? 2 : (M <= 4 ? 4 : 8));
  const dim3 grid((uint32_t)(n / 16)), block((uint32_t)(SK * 32));
  const size_t smem = (size_t)SK * mr * 32 * sizeof(float);
  hipStream_t st = (hipStream_t)stream;
  uint16_t* h = (uint16_t*)scratch;
#define MXGG_G(MR_, AB_, ACT_)                                                                     \
  hipLaunchKernelGGL((r2d_gemm_mxfp4a8_gated_kernel<MR_, AB_, ACT_>), grid, block, smem, st,       \
                     (const unsigned char*)a, (const float*)as, (const unsigned char*)w,           \
                     (const unsigned char*)ws, (const unsigned char*)wr, (uint8_t*)q, (float*)s,   \
                     (uint16_t*)y, h, cnt, M, K, n, SK, as_rs, lda, ldws, q_ld, s_ld, y_ld)
#define MXGG_L(MR_, AB_) do { if (act == 0) MXGG_G(MR_, AB_, 0); else MXGG_G(MR_, AB_, 1); } while (0)
#define MXGG_M(MR_) do { if (ablk) MXGG_L(MR_, true); else MXGG_L(MR_, false); } while (0)
  switch (mr) {
    case 1: MXGG_M(1); break;
    case 2: MXGG_M(2); break;
    case 4: MXGG_M(4); break;
    default: MXGG_M(8); break;
  }
#undef MXGG_M
#undef MXGG_L
#undef MXGG_G
}
}  // namespace


/* The gated GEMM's shim. Operand indices are `gemm_nt_q_gated_mx`'s (oGemmNtQGatedMx in
 * r2d_rows.cpp): gemm_nt_q_gated's with the per-row reference `b_ref` after `b_scale`. The weight
 * is one [N, K] plane, gate rows then up rows, N = 2 * the gated width; no parts. */
enum { MXGG_A = 0, MXGG_AS = 1, MXGG_B = 2, MXGG_BS = 3, MXGG_BR = 4, MXGG_Q = 5, MXGG_S = 6,
       MXGG_Y = 7 };

extern "C" int r2d_rad_gemm_mxfp4a8_gated(const RadArgs* a, RadStream s) {
    const RadTensor* x  = r2d_opt(a, MXGG_A);
    const RadTensor* xs = r2d_opt(a, MXGG_AS);
    const RadTensor* w  = r2d_opt(a, MXGG_B);
    const RadTensor* ws = r2d_opt(a, MXGG_BS);
    const RadTensor* wr = r2d_opt(a, MXGG_BR);
    const RadTensor* q  = r2d_opt(a, MXGG_Q);
    const RadTensor* sc = r2d_opt(a, MXGG_S);
    const RadTensor* y  = r2d_opt(a, MXGG_Y);
    if (!x || !xs || !w || !ws || !wr || !q || !sc) return R2D_NO(RAD_E_INVAL);
    if (x->dtype != RAD_F8E4M3 || xs->dtype != RAD_F32 || q->dtype != RAD_F8E4M3 ||
        sc->dtype != RAD_F32 || (y && y->dtype != RAD_BF16))
        return R2D_NO(RAD_E_DTYPE);
    if (q->rank != 2 || sc->rank != 2 || x->rank != 2) return R2D_NO(RAD_E_SHAPE);
    if (y && y->rank != 2) return R2D_NO(RAD_E_SHAPE);
    if (r2d_geti_or(a, "group", 32) != 32) return R2D_NO(RAD_E_SHAPE);
    /* silu (the SwiGLU MLP) or gelu_tanh (GeGLU, gelu_mul's). The GeGLU chain's bf16 plane is
     * gelu_mul's output, which the fold's replaces-hook cannot hand to the optional `out_bf16`, so
     * that form writes none. */
    const char* act = r2d_gets(a, "act");
    const int actm = !act ? -1 : !std::strcmp(act, "silu") ? 0 : !std::strcmp(act, "gelu_tanh") ? 1 : -1;
    if (actm < 0) return R2D_NO(RAD_E_UNSUPPORTED);
    if (actm == 1 && y) return R2D_NO(RAD_E_UNSUPPORTED);

    /* The gated width from `q`, the buffer written; N and K from the op's parameters, since the
     * weight operands are packed bytes. */
    const long long M = q->shape[0], nout = q->shape[1];
    const long long N = r2d_geti_or(a, "N", 0), K = r2d_geti_or(a, "K", 0);
    if (M < 1 || M > R2D_MXG_MAX_M || nout < 128 || nout % 128 || nout / 128 > R2D_MXGG_MAX_GROUPS)
        return R2D_NO(RAD_E_SHAPE);
    if (N != 2 * nout || K < 128 || K % 128) return R2D_NO(RAD_E_SHAPE);
    if (x->shape[0] != M || r2d_numel(x) != M * K) return R2D_NO(RAD_E_SHAPE);
    if (sc->shape[0] != M || sc->shape[1] != nout / 128) return R2D_NO(RAD_E_SHAPE);
    if (y && (y->shape[0] != M || y->shape[1] != nout)) return R2D_NO(RAD_E_SHAPE);
    /* The activation scale grid as the gemm_nt_q rows read it (mx_ascale_grid), so the fold and the
     * GEMM it replaces take every scale plane the same way. */
    GemmOps go{};
    go.ascale = xs; go.M = M; go.K = K;
    int as_group = 0, as_rs_i = 1;
    if (mx_ascale_grid(go, &as_group, &as_rs_i) != RAD_OK) return R2D_NO(RAD_E_SHAPE);
    const bool ablk = as_group == 128;
    const long long as_rs = as_rs_i;
    /* Row pitches; r2d_row_pitch is -1 for a tensor not contiguous past its leading axis. A is read
     * a dword at a time. */
    const long long lda = r2d_row_pitch(x), qp = r2d_row_pitch(q), sp = r2d_row_pitch(sc);
    const long long yp = y ? r2d_row_pitch(y) : 0;
    if (lda < K || lda % 4 || qp < nout || sp < nout / 128 || (y && yp < nout))
        return R2D_NO(RAD_E_STRIDE);
    if (!r2d_aligned(x->data, 16) || !r2d_aligned(w->data, 16) || !r2d_aligned(q->data, 4) ||
        !r2d_aligned(ws->data, 4) || !r2d_aligned(wr->data, 4) || qp % 4)
        return R2D_NO(RAD_E_ALIGN);
    /* The split law. This row must reproduce gemv's accumulation order bit for bit, and gemv
     * resolves to gemm_mxfp4a8_nt_m64 with cfg_for(K, M, 32, BR_FLAT) (r2d_gemm_mxfp4a8_gemv.hip).
     * Asking the same law the same question gets the same SK, hence the same contiguous splits in
     * the same order. A tuned cfg that widens WV or NPW would change m64's geometry, so it is
     * refused here rather than silently differing. */
    Cfg cfg{};
    if (cfg_for(a, K, M, R2D_MXFP4_GROUP, BR_FLAT, &cfg, 0, 1, 16) != RAD_OK) return R2D_NO(RAD_E_SHAPE);
    if (cfg.wv != 1 || cfg.npw != 1) return R2D_NO(RAD_E_UNSUPPORTED);
    const int SK = cfg.sk;
    if (SK > 16) return R2D_NO(RAD_E_UNSUPPORTED);
    /* The cross-block product plane is the op's scratch (sized by the hook below); a shorter one is
     * refused. */
    if (!a->scratch || a->scratch_bytes < mxgg_scratch_bytes(M, nout)) return R2D_NO(RAD_E_SCRATCH);
    unsigned* cnt = mxgg_out_ctr(q->data);
    if (!cnt) return R2D_NO(RAD_E_NOMEM);

    R2D_TRY("gemm_mxfp4a8_gated",
        mxgg_launch(ablk, actm, x->data, xs->data, w->data, ws->data, wr->data, q->data, sc->data,
                    y ? y->data : nullptr, a->scratch, cnt, (int)M, (int)K, (int)nout, SK,
                    (int)as_rs, (int)lda, (int)N, (int)qp, (int)sp, (int)yp, s));
    return RAD_OK;
}

/* The op's scratch: the product plane at the band's widest M, from N (twice the gated width). */
extern "C" int64_t r2d_rad_gemm_mxfp4a8_gated_scratch(const RadArgs* a) {
    const long long M = r2d_geti_or(a, "M", 0), N = r2d_geti_or(a, "N", 0);
    if (M < 1 || M > R2D_MXG_MAX_M || N < 256 || N % 256) return 0;
    return (int64_t)mxgg_scratch_bytes(M, N / 2);
}
