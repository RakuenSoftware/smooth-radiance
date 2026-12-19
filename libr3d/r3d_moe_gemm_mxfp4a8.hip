/* r3d_moe_gemm_mxfp4a8.hip -- moe_gemm_mxfp4a8 & moe_mxfp4_relu2_fp8 (fused up + relu2 + fp8):
 * grouped MXFP4 experts for RDNA3 (gfx11).
 *
 *   y[i, n] = sum_k a[tok(i), k] * w_e[n, k],   e = the expert of sorted row i
 *
 * Two execution paths:
 *   1. Parallel-expert GEMV (T <= 64 && K <= 8192):
 *      grid = ((N + 63) / 64, T), 256 threads (8 waves, 8 cols/wave, 4 K-lanes/col).
 *      Every active expert slot t = 0..T-1 runs in parallel across all CUs (60..640 blocks on
 *      96-CU 7900 XTX vs 6 blocks in the old tiled path), saturating both HBM and PCIe host-pool
 *      reads. The single token's activation a[tok] is pre-decoded once from E4M3 -> FP16x2 into
 *      LDS (1.5 KiB for K=768, 8 KiB for K=4096), and each lane streams 16-byte global_load_b128
 *      E2M1 weight chunks directly into registers via Caldera 1-perm E2M1 -> FP16x2 + v_dot2acc.
 *   2. Tiled WMMA (T > 64 || K > 8192):
 *      16 sorted rows x 128 cols per block on f16 WMMA with direct 1-perm E2M1 -> FP16x2,
 *      Caldera 1-perm ALU E4M3 decode, and LDS-only barriers.
 *
 * Both paths support a_group=32 and a_group=128, r4dchain AQL barrier chaining, and the fused
 * moe_gemm_q_relu2_fp8 epilogue (clamped relu^2 + per-32 E4M3 quantisation with optional ue8m0).
 */
#include "r3d_moe_gemm_common.h"
#include "r3d_fp8_dequant.h"
#include "r3dh_chain.h"

#include <cmath>

namespace {

constexpr int kThreads     = 256;       // eight waves
constexpr int kWaves       = kThreads / kWave;
constexpr int kGemvNBlock  = 64;        // GEMV: 8 waves x 8 cols/wave (2 groups of 32 cols)
constexpr int kTileNBlock  = 128;       // Tiled: 8 waves x 16 cols/wave
constexpr int kGroup       = 128;       // 128-wide K tile (four 32-wide E8M0 groups)
constexpr int kAPitch      = 33;        // dwords a staged activation row: 32 (128 E4M3) + 1
constexpr int kWPitch      = 17;        // dwords a staged weight row: 16 (128 E2M1 = 64 B) + 1
constexpr int kGemvMaxK    = 8192;      // max K for LDS pre-decoded f16x2 activation (16 KiB)
constexpr int kGemvMaxT    = 64;        // GEMV up to T=64 (covers C1..C4 decode)

/* LDS-only barrier (no global L0/L1 invalidation). */
__device__ __forceinline__ void mx_lds_barrier()
{
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup", "local");
    __builtin_amdgcn_s_barrier();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup", "local");
}

/* Caldera direct 1-perm E2M1 -> FP16x2 unpack (zero LDS LUT, zero E4M3 intermediate).
 * Unpacks 8 E2M1 nibbles (one uint32_t `wv`, element 2j in low nibble of byte j) into
 * 4 packed FP16x2 words `w[0..3]`. Bit-exact for all 16 E2M1 codes. */
__device__ __forceinline__ void mx_unpack8_f16(uint32_t wv, uint32_t* w)
{
#pragma unroll
    for (int b_idx = 0; b_idx < 4; ++b_idx) {
        const uint32_t b = (wv >> (b_idx * 8)) & 0xFFu;
        const uint32_t sel = 0x000C000Cu | ((b & 0x07u) << 8) | ((b & 0x70u) << 20);
        w[b_idx] = __builtin_amdgcn_perm(0x46444240u, 0x3E3C3800u, sel)
                 | ((b & 0x08u) << 12) | ((b & 0x80u) << 24);
    }
}

/* An E8M0 byte to f32: the byte is the f32 exponent field (bias 127). */
__device__ __forceinline__ float e8m0_to_f32(uint32_t e)
{
    return __uint_as_float(e == 255u ? 0x7fc00000u : e ? (e << 23) : 0x00200000u);
}

__device__ __forceinline__ _Float16 h16(uint32_t w) { return __builtin_bit_cast(_Float16, (uint16_t)w); }

__device__ __forceinline__ float mx_fast_tanh_pos(float x)
{
    const float e = __builtin_amdgcn_exp2f(x * (-2.8853900817779268147f));
    const float big_t = (1.0f - e) * __builtin_amdgcn_rcpf(1.0f + e);
    return x < 0.004f ? x : big_t;
}

__device__ __forceinline__ float mx_bf16_round(float x)
{
    return bf16_to_f32(f32_to_bf16(x));
}

__device__ __forceinline__ float mx_relu2_clamped(float acc, float limit, float inv_limit, int round)
{
    const float v = mx_bf16_round(acc);
    const float vp = (v <= 0.0f) ? 0.0f : v;
    const float x = (inv_limit != 0.0f) ? (vp * inv_limit) : (vp / limit);
    float t = limit * mx_fast_tanh_pos(x);
    if (round) t = mx_bf16_round(t);
    return t * t;
}

__device__ __forceinline__ float mx_ue8m0_ceil(float raw)
{
    if (raw < 1.17549435e-38f) raw = 1.17549435e-38f;
    const uint32_t bits = __float_as_uint(raw);
    uint32_t e = (bits + 0x7fffffu) & 0x7f800000u;
    if (e > 0x7f000000u) e = 0x7f000000u;
    return __uint_as_float(e);
}

__device__ __forceinline__ float mx_ue8m0_inv(float sc)
{
    const uint32_t sb = __float_as_uint(sc);
    return __uint_as_float(sb == 0x7f000000u ? 0x00400000u : (0x7f000000u - sb));
}

__device__ __forceinline__ float mx_clamp448(float c)
{
    if (c > 448.0f) c = 448.0f;
    if (c < -448.0f) c = -448.0f;
    return c;
}

/* Binary search expert e in off[0..n_expert] such that off[e] <= t < off[e+1]; -1 if none. */
__device__ __forceinline__ int find_expert_for_row(const int32_t* __restrict__ off,
                                                   int n_expert, int t)
{
    if (t >= off[n_expert]) return -1;
    int lo = 0, hi = n_expert;
    while (lo + 1 < hi) {
        const int mid = (lo + hi) >> 1;
        if (off[mid] <= t) lo = mid;
        else hi = mid;
    }
    return (t >= off[lo] && t < off[lo + 1]) ? lo : -1;
}

/* ================================================================ Fast Path 1: Parallel-Expert GEMV */
template <bool FUSED_RELU2, bool MX8, int KL, class CH>
__global__ __launch_bounds__(kThreads) R3D_WAVES(8) void moe_mx_gemv_kernel(
    const uint8_t* __restrict__ a, const float* __restrict__ a_scale,
    const int32_t* __restrict__ sorted, const int32_t* __restrict__ off, R3dMoeTabs tw,
    uint16_t* __restrict__ y_bf16, uint8_t* __restrict__ y_q, float* __restrict__ y_qs,
    int T, int N, int K, int a_ld, int as_ld, int y_ld, int qs_ld,
    int n_expert, int top_k, int a_sorted, int a_group32,
    float limit, float inv_limit, int relu2_round, int ue8m0)
{
    static_assert(KL == 4 || KL == 8, "KL must be 4 or 8");
    constexpr int kColsPerWave = kWave / KL;        // 8 (KL=4) or 4 (KL=8)
    constexpr int kNBlock      = kWaves * kColsPerWave; // 64 (KL=4) or 32 (KL=8)
    constexpr int kStep        = KL * 32;           // 128 (KL=4) or 256 (KL=8)
    constexpr uint32_t kGroups = kNBlock / 32;      // 2 (KL=4) or 1 (KL=8)

    if constexpr (CH::on) r3dh_chain_wait();

    extern __shared__ uint32_t s_dyn[];
    /* s_a_f16[K/2] (f16x2 pairs), s_as[K/32] (f32 scales), s_out[kNBlock] (for FUSED_RELU2). */
    uint32_t* s_a_f16 = s_dyn;
    float*    s_as    = reinterpret_cast<float*>(s_a_f16 + (K >> 1));
    float*    s_out   = s_as + (K >> 5);

    const uint32_t tid  = threadIdx.x;
    const uint32_t lane = tid & (kWave - 1);
    const uint32_t wv   = tid / kWave;
    const int      t    = (int)blockIdx.y;
    const int      n0   = (int)blockIdx.x * kNBlock;

    if (t < T) {
        const int e = find_expert_for_row(off, n_expert, t);
        const int slot = sorted[t];
        const int src  = (slot < 0) ? -1 : (a_sorted ? t : (slot / top_k));

        if (e < 0 || src < 0) {
            /* Zero-fill inactive / empty slot output. */
            if constexpr (!FUSED_RELU2) {
                if (tid < (uint32_t)kNBlock && n0 + (int)tid < N)
                    y_bf16[(size_t)t * y_ld + n0 + tid] = 0u;
            } else {
                if (tid < (uint32_t)kNBlock && n0 + (int)tid < N)
                    y_q[(size_t)t * y_ld + n0 + tid] = 0u;
                if (tid < kGroups && (n0 / 32) + (int)tid < (N / 32))
                    y_qs[(size_t)t * qs_ld + (n0 / 32) + tid] = 1.0f;
            }
        } else {
            /* Cooperatively load & pre-decode a[src, 0..K] (E4M3 -> f16x2) into LDS once. */
            const uint8_t* arow = a + (size_t)src * a_ld;
            const int n_dwords = K >> 2;
            for (int d = (int)tid; d < n_dwords; d += kThreads) {
                const uint32_t pk = *(const uint32_t*)(arow + d * 4);
                s_a_f16[2 * d + 0] = r3d_e4m3x2_to_f16x2_alu(pk & 0xffffu);
                s_a_f16[2 * d + 1] = r3d_e4m3x2_to_f16x2_alu(pk >> 16);
            }
            const int n_scales = a_group32 ? (K >> 5) : (K >> 7);
            const float* asrow = a_scale + (size_t)src * as_ld;
            for (int si = (int)tid; si < n_scales; si += kThreads)
                s_as[si] = asrow[si];

            mx_lds_barrier();

            const int col = n0 + (int)wv * kColsPerWave + (int)(lane / KL);
            const int kl  = (int)(lane & (KL - 1));
            const int cls = e & 1, e2 = e >> 1;
            const uint8_t* wbase = r3d_tab_at(tw.w[cls], e2);
            const int w_ld_b     = MX8 ? tw.w[cls].ld : (tw.w[cls].ld / 2);
            const uint8_t* wsb   = r3d_tab_at(tw.s[cls], e2);
            const int ws_ld      = tw.s[cls].ld;

            float acc = 0.0f;
            if (col < N) {
                const uint8_t* wrow  = wbase + (size_t)col * w_ld_b;
                const uint8_t* wsrow = wsb   + (size_t)col * ws_ld;
                const int k0 = kl * 32;
                if (k0 < K) {
                    if constexpr (!MX8) {
                        /* Software-pipelined MXFP4 weight + scale prefetch. */
                        uint4    wq_cur = *(const uint4*)(wrow + (k0 >> 1));
                        uint32_t ws_cur = (uint32_t)wsrow[k0 >> 5];
                        for (int k = k0; k < K; k += kStep) {
                            const int kn = k + kStep;
                            uint4    wq_nxt;
                            uint32_t ws_nxt = 0u;
                            if (kn < K) {
                                wq_nxt = *(const uint4*)(wrow + (kn >> 1));
                                ws_nxt = (uint32_t)wsrow[kn >> 5];
                            }
                            const float sw = e8m0_to_f32(ws_cur);
                            const float sa = s_as[a_group32 ? (k >> 5) : (k >> 7)];
                            const uint32_t* ap = s_a_f16 + (k >> 1);
                            uint32_t wf[4];
                            float blk = 0.0f;
                            mx_unpack8_f16(wq_cur.x, wf);
                            blk = dot2_f16x2(ap[0], wf[0], blk);
                            blk = dot2_f16x2(ap[1], wf[1], blk);
                            blk = dot2_f16x2(ap[2], wf[2], blk);
                            blk = dot2_f16x2(ap[3], wf[3], blk);
                            mx_unpack8_f16(wq_cur.y, wf);
                            blk = dot2_f16x2(ap[4], wf[0], blk);
                            blk = dot2_f16x2(ap[5], wf[1], blk);
                            blk = dot2_f16x2(ap[6], wf[2], blk);
                            blk = dot2_f16x2(ap[7], wf[3], blk);
                            mx_unpack8_f16(wq_cur.z, wf);
                            blk = dot2_f16x2(ap[8],  wf[0], blk);
                            blk = dot2_f16x2(ap[9],  wf[1], blk);
                            blk = dot2_f16x2(ap[10], wf[2], blk);
                            blk = dot2_f16x2(ap[11], wf[3], blk);
                            mx_unpack8_f16(wq_cur.w, wf);
                            blk = dot2_f16x2(ap[12], wf[0], blk);
                            blk = dot2_f16x2(ap[13], wf[1], blk);
                            blk = dot2_f16x2(ap[14], wf[2], blk);
                            blk = dot2_f16x2(ap[15], wf[3], blk);
                            acc += blk * (sw * sa);
                            wq_cur = wq_nxt;
                            ws_cur = ws_nxt;
                        }
                    } else {
                        /* Software-pipelined MXFP8 (32 E4M3 bytes = 2x uint4 + E8M0 scale). */
                        uint4    wq0_cur = *(const uint4*)(wrow + k0);
                        uint4    wq1_cur = *(const uint4*)(wrow + k0 + 16);
                        uint32_t ws_cur  = (uint32_t)wsrow[k0 >> 5];
                        for (int k = k0; k < K; k += kStep) {
                            const int kn = k + kStep;
                            uint4    wq0_nxt, wq1_nxt;
                            uint32_t ws_nxt = 0u;
                            if (kn < K) {
                                wq0_nxt = *(const uint4*)(wrow + kn);
                                wq1_nxt = *(const uint4*)(wrow + kn + 16);
                                ws_nxt  = (uint32_t)wsrow[kn >> 5];
                            }
                            const float sw = e8m0_to_f32(ws_cur);
                            const float sa = s_as[a_group32 ? (k >> 5) : (k >> 7)];
                            const uint32_t* ap = s_a_f16 + (k >> 1);
                            float blk = 0.0f;
                            const uint32_t ws8[8] = {
                                wq0_cur.x, wq0_cur.y, wq0_cur.z, wq0_cur.w,
                                wq1_cur.x, wq1_cur.y, wq1_cur.z, wq1_cur.w
                            };
#pragma unroll
                            for (int i = 0; i < 8; ++i) {
                                blk = dot2_f16x2(ap[2 * i + 0], r3d_e4m3x2_to_f16x2_alu(ws8[i] & 0xffffu), blk);
                                blk = dot2_f16x2(ap[2 * i + 1], r3d_e4m3x2_to_f16x2_alu(ws8[i] >> 16), blk);
                            }
                            acc += blk * (sw * sa);
                            wq0_cur = wq0_nxt;
                            wq1_cur = wq1_nxt;
                            ws_cur  = ws_nxt;
                        }
                    }
                }
            }

            /* KL-lane DPP reduction across K-lanes kl=0..KL-1. */
            acc += r3d_xor_lane<1>(acc);
            acc += r3d_xor_lane<2>(acc);
            if constexpr (KL == 8) acc += r3d_xor_lane<4>(acc);

            if constexpr (!FUSED_RELU2) {
                if (kl == 0 && col < N)
                    y_bf16[(size_t)t * y_ld + col] = f32_to_bf16(acc);
            } else {
                if (kl == 0)
                    s_out[wv * kColsPerWave + (lane / KL)] = (col < N) ? acc : 0.0f;
                mx_lds_barrier();
                /* Waves 0..kGroups-1 each own one 32-column output group. */
                if (wv < kGroups) {
                    const int g = (int)wv;
                    const int gcol = n0 + g * 32 + (int)lane;
                    const float val = (gcol < N)
                        ? mx_relu2_clamped(s_out[g * 32 + (int)lane], limit, inv_limit, relu2_round)
                        : 0.0f;
                    const float am = r3d_xor_max<32>(fabsf(val));
                    const float raw_sc = am > 0.0f ? am * (1.0f / 448.0f) : 1.0f;
                    const float sc = (ue8m0 && am > 0.0f) ? mx_ue8m0_ceil(raw_sc) : raw_sc;
                    const float inv = (ue8m0 && am > 0.0f) ? mx_ue8m0_inv(sc) : (1.0f / sc);
                    if (lane == 0u && (n0 / 32) + g < (N / 32))
                        y_qs[(size_t)t * qs_ld + (n0 / 32) + g] = sc;
                    if (gcol < N) {
                        const uint8_t code = (uint8_t)(e4m3x2_pack(mx_clamp448(val * inv), 0.0f) & 0xffu);
                        y_q[(size_t)t * y_ld + gcol] = code;
                    }
                }
            }
        }
    }

    if constexpr (CH::on) r3dh_chain_done();
}

/* ================================================================ Fast Path 2: Tiled WMMA (T > 64) */
template <bool FUSED_RELU2, bool MX8, class CH>
__global__ __launch_bounds__(kThreads) R3D_WAVES(kWaves) void moe_mx_tiled_kernel(
    const uint8_t* __restrict__ a, const float* __restrict__ a_scale,
    const int32_t* __restrict__ sorted, const int32_t* __restrict__ off, R3dMoeTabs tw,
    uint16_t* __restrict__ y_bf16, uint8_t* __restrict__ y_q, float* __restrict__ y_qs,
    int T, int N, int K, int a_ld, int as_ld, int y_ld, int qs_ld,
    int n_expert, int top_k, int a_sorted, int a_group32,
    float limit, float inv_limit, int relu2_round, int ue8m0)
{
    if constexpr (CH::on) r3dh_chain_wait();

    constexpr int kWStagePitch = MX8 ? 33 : kWPitch;
    __shared__ __align__(16) uint32_t s_a[16 * kAPitch];
    __shared__ __align__(16) uint32_t s_w[kTileNBlock * kWStagePitch];
    __shared__ int32_t s_tok[16];
    __shared__ int32_t s_nruns;
    __shared__ int32_t s_rs[16], s_re[16], s_e[16];
    /* Reuse a small 16x128 float tile only when FUSED_RELU2 is active. */
    __shared__ __align__(16) float s_y[FUSED_RELU2 ? (16 * kTileNBlock) : 1];

    const uint32_t tid  = threadIdx.x;
    const uint32_t lane = tid & (kWave - 1);
    const uint32_t wv   = tid / kWave;
    const uint32_t r    = lane & 15;

    const uint32_t r0 = (uint32_t)blockIdx.y * 16;
    const uint32_t n0 = (uint32_t)blockIdx.x * kTileNBlock;
    const uint32_t r1 = (r0 + 16 < (uint32_t)T) ? r0 + 16 : (uint32_t)T;

    r3d_moe::setup_runs(sorted, off, r0, r1, tid, 16, T, n_expert, top_k, a_sorted,
                        s_tok, &s_nruns, s_rs, s_re, s_e);
    const int nruns = s_nruns;

    const uint32_t nc = n0 + wv * 16 + r;
    const int n_real = (int)(nc < (uint32_t)N ? nc : (uint32_t)N - 1);

    for (int run = 0; run < nruns; ++run) {
        const int rs = s_rs[run], re = s_re[run], e = s_e[run];
        v8float acc = v8float{ 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f };
        if (e >= 0) {
            const int cls = e & 1, e2 = e >> 1;
            const uint8_t* wbase = r3d_tab_at(tw.w[cls], e2);
            const int w_ld_b     = MX8 ? tw.w[cls].ld : (tw.w[cls].ld / 2);
            const uint8_t* wsb   = r3d_tab_at(tw.s[cls], e2);
            const int ws_ld      = tw.s[cls].ld;

            for (int b = 0; b < K / kGroup; ++b) {
                const int kt = b * kGroup;
                for (int i = (int)tid; i < 16 * (kGroup / 4); i += kThreads) {
                    const int row = i / (kGroup / 4), d = i % (kGroup / 4);
                    const int src = (rs <= (int)(r0 + row) && (int)(r0 + row) < re)
                                        ? s_tok[row]
                                        : s_tok[rs - (int)r0];
                    const int rr = (src < 0) ? 0 : src;
                    s_a[(size_t)row * kAPitch + d] =
                        *(const uint32_t*)(a + (size_t)rr * a_ld + kt + 4 * d);
                }
                constexpr int kWDwords = MX8 ? (kGroup / 4) : (kGroup / 8);
                for (int i = (int)tid; i < kTileNBlock * kWDwords; i += kThreads) {
                    const int col = i / kWDwords, d = i % kWDwords;
                    const int nn = (int)(n0 + col < (uint32_t)N ? n0 + col : (uint32_t)N - 1);
                    const int kbyte = MX8 ? kt : (kt / 2);
                    s_w[(size_t)col * kWStagePitch + d] =
                        *(const uint32_t*)(wbase + (size_t)nn * w_ld_b + kbyte + 4 * d);
                }
                mx_lds_barrier();

                const uint32_t* ap = s_a + (size_t)r * kAPitch;
                const uint32_t* wp = s_w + (size_t)(wv * 16 + r) * kWStagePitch;
                const int wn = n_real;
#pragma unroll
                for (int g32 = 0; g32 < 4; ++g32) {
                    v8float blk = v8float{ 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f };
#pragma unroll
                    for (int k = g32 * 32; k < g32 * 32 + 32; k += 16) {
                        uint32_t af[8], bf[8];
                        r3d_e4m3x8_decode<1>(nullptr, uint2{ ap[k / 4],     ap[k / 4 + 1] }, af);
                        r3d_e4m3x8_decode<1>(nullptr, uint2{ ap[k / 4 + 2], ap[k / 4 + 3] }, af + 4);
                        if constexpr (!MX8) {
                            mx_unpack8_f16(wp[k / 8],     bf);
                            mx_unpack8_f16(wp[k / 8 + 1], bf + 4);
                        } else {
                            r3d_e4m3x8_decode<1>(nullptr, uint2{ wp[k / 4],     wp[k / 4 + 1] }, bf);
                            r3d_e4m3x8_decode<1>(nullptr, uint2{ wp[k / 4 + 2], wp[k / 4 + 3] }, bf + 4);
                        }
                        v16half fa, fb;
#pragma unroll
                        for (int q = 0; q < 8; ++q) {
                            fa[2 * q]     = h16(af[q] & 0xffffu);
                            fa[2 * q + 1] = h16(af[q] >> 16);
                            fb[2 * q]     = h16(bf[q] & 0xffffu);
                            fb[2 * q + 1] = h16(bf[q] >> 16);
                        }
                        blk = wmma_f16(fa, fb, blk);
                    }
                    const float sw = e8m0_to_f32((uint32_t)wsb[(size_t)wn * ws_ld + b * 4 + g32]);
                    const int as_col = a_group32 ? (b * 4 + g32) : b;
                    r3d_moe::fold_scales(acc, blk, a_scale, sw, s_tok, r0, rs, re, as_ld, as_col, lane);
                }
                mx_lds_barrier();
            }
        }

        if constexpr (!FUSED_RELU2) {
            r3d_moe::store_run(y_bf16, acc, r0, rs, re, nc, N, y_ld, lane);
        } else {
            /* Stage this run's rows into s_y, then quantise per 32-col group. */
            const uint32_t half = lane >> 4;
            const uint32_t lcol = wv * 16 + r;
#pragma unroll
            for (uint32_t g = 0; g < 8; ++g) {
                const uint32_t rr = g * 2 + half;
                const int row = (int)(r0 + rr);
                if (row >= rs && row < re)
                    s_y[rr * kTileNBlock + lcol] = (nc < (uint32_t)N) ? acc[g] : 0.0f;
            }
            mx_lds_barrier();
            /* 8 waves process (row, g32) pairs for rows in [rs, re). */
            const int n_rows = re - rs;
            const int total_g = n_rows * 4;
            for (int gi = (int)wv; gi < total_g; gi += kWaves) {
                const int dr   = gi >> 2;
                const int g32  = gi & 3;
                const int row  = rs + dr;
                const int rr   = row - (int)r0;
                const int gcol = (int)n0 + g32 * 32 + (int)lane;
                const float val = (gcol < N)
                    ? mx_relu2_clamped(s_y[rr * kTileNBlock + g32 * 32 + (int)lane],
                                       limit, inv_limit, relu2_round)
                    : 0.0f;
                const float am = r3d_xor_max<32>(fabsf(val));
                const float raw_sc = am > 0.0f ? am * (1.0f / 448.0f) : 1.0f;
                const float sc = (ue8m0 && am > 0.0f) ? mx_ue8m0_ceil(raw_sc) : raw_sc;
                const float inv = (ue8m0 && am > 0.0f) ? mx_ue8m0_inv(sc) : (1.0f / sc);
                if (lane == 0u && ((int)n0 / 32) + g32 < (N / 32))
                    y_qs[(size_t)row * qs_ld + ((int)n0 / 32) + g32] = sc;
                if (gcol < N) {
                    const uint8_t code = (uint8_t)(e4m3x2_pack(mx_clamp448(val * inv), 0.0f) & 0xffu);
                    y_q[(size_t)row * y_ld + gcol] = code;
                }
            }
            mx_lds_barrier();
        }
    }

    if constexpr (CH::on) r3dh_chain_done();
}

template <bool MX8>
static int moe_mx_launch_plain(const RadArgs* a, RadStream s)
{
    R3dMoeCall c;
    int rc = r3d_moe_call(a, true, &c);
    if (rc != RAD_OK) return rc;
    if (!c.a_scale) return R3D_NO(RAD_E_INVAL);
    if (c.a->dtype != RAD_F8E4M3 || c.a_scale->dtype != RAD_F32 || c.y->dtype != RAD_BF16)
        return R3D_NO(RAD_E_DTYPE);
    if (c.K % kGroup) return R3D_NO(RAD_E_SHAPE);
    const long long a_group = r3d_geti_or(a, "a_group", 128);
    if (a_group != 32 && a_group != 128) return R3D_NO(RAD_E_UNSUPPORTED);
    const int a_group32 = (a_group == 32) ? 1 : 0;

    R3dMoeTabs tw;
    rc = r3d_moe_q_tabs(c, MX8 ? RAD_F8E4M3 : RAD_FP4E2M1, MX8 ? 8 : 4, RAD_E8M0, 8, c.N, c.K / 32, &tw);
    if (rc != RAD_OK) return rc;
    if (!MX8 && ((tw.w[0].ld | tw.w[1].ld) & 1)) return R3D_NO(RAD_E_STRIDE);

    const int a_ld  = (int)c.a->stride[0];
    const int as_ld = (int)c.a_scale->stride[0];
    const int y_ld  = (int)c.y->stride[0];
    const bool chain = (r3d_geti_or(a, "chain", 0) != 0) && (c.T <= kGemvMaxT);

    if (c.T <= kGemvMaxT && c.K <= kGemvMaxK) {
        const bool use_kl8 = (c.N <= 1024 && c.K >= 2048);
        const int nblk = use_kl8 ? 32 : kGemvNBlock;
        const size_t lds = ((size_t)(c.K >> 1) + (size_t)(c.K >> 5)) * sizeof(uint32_t);
        dim3 grid((unsigned)((c.N + nblk - 1) / nblk), (unsigned)c.T);
        dim3 blk(kThreads);
#define LAUNCH_MX_GEMV(KL_, CH_) \
        moe_mx_gemv_kernel<false, MX8, KL_, CH_><<<grid, blk, lds, (hipStream_t)s>>>( \
            (const uint8_t*)r3d_p(c.a), (const float*)r3d_p(c.a_scale), \
            (const int32_t*)r3d_p(c.sorted), (const int32_t*)r3d_p(c.off), tw, \
            (uint16_t*)r3d_wp(c.y), nullptr, nullptr, \
            (int)c.T, (int)c.N, (int)c.K, a_ld, as_ld, y_ld, 0, \
            (int)c.n_expert, (int)c.top_k, c.a_sorted, a_group32, \
            0.0f, 0.0f, 0, 0)
        if (use_kl8) {
            if (chain) LAUNCH_MX_GEMV(8, r4dchain);
            else       LAUNCH_MX_GEMV(8, HaloUnchained);
        } else {
            if (chain) LAUNCH_MX_GEMV(4, r4dchain);
            else       LAUNCH_MX_GEMV(4, HaloUnchained);
        }
#undef LAUNCH_MX_GEMV
    } else {
        dim3 grid((unsigned)((c.N + kTileNBlock - 1) / kTileNBlock), (unsigned)((c.T + 15) / 16));
        dim3 blk(kThreads);
        moe_mx_tiled_kernel<false, MX8, HaloUnchained><<<grid, blk, 0, (hipStream_t)s>>>(
            (const uint8_t*)r3d_p(c.a), (const float*)r3d_p(c.a_scale),
            (const int32_t*)r3d_p(c.sorted), (const int32_t*)r3d_p(c.off), tw,
            (uint16_t*)r3d_wp(c.y), nullptr, nullptr,
            (int)c.T, (int)c.N, (int)c.K, a_ld, as_ld, y_ld, 0,
            (int)c.n_expert, (int)c.top_k, c.a_sorted, a_group32,
            0.0f, 0.0f, 0, 0);
    }
    return hipGetLastError() == hipSuccess ? RAD_OK : R3D_NO(RAD_E_DEVICE);
}

template <bool MX8>
static int moe_mx_launch_relu2_fp8(const RadArgs* a, RadStream s)
{
    if (!a || a->n_t < 10) return R3D_NO(RAD_E_INVAL);
    R3dMoeCall c;
    /* Slot 8 is y_q (E4M3 [T, N]), slot 9 is y_qs (f32 [T, N/32]). */
    int rc = r3d_moe_call(a, true, &c);
    if (rc != RAD_OK) return rc;
    const RadTensor* y_qs = r3d_opt(a, 9);
    if (!c.a_scale || !y_qs) return R3D_NO(RAD_E_INVAL);
    if (c.a->dtype != RAD_F8E4M3 || c.a_scale->dtype != RAD_F32 ||
        c.y->dtype != RAD_F8E4M3 || y_qs->dtype != RAD_F32)
        return R3D_NO(RAD_E_DTYPE);
    if (c.K % kGroup || c.N % 32) return R3D_NO(RAD_E_SHAPE);
    if (r3d_geti_or(a, "out_group", 32) != 32) return R3D_NO(RAD_E_SHAPE);
    const long long a_group = r3d_geti_or(a, "a_group", 128);
    if (a_group != 32 && a_group != 128) return R3D_NO(RAD_E_UNSUPPORTED);
    const int a_group32 = (a_group == 32) ? 1 : 0;

    const double limit_d = r3d_getf(a, "limit", 0.0);
    if (!std::isfinite(limit_d) || !(limit_d > 0.0)) return R3D_NO(RAD_E_SHAPE);
    const float limit = (float)limit_d;
    int ex = 0;
    const float inv_limit = (std::frexp(limit, &ex) == 0.5f && ex > -125 && ex < 126)
                                ? std::ldexp(1.0f, 1 - ex)
                                : 0.0f;
    const int relu2_round = r3d_geti_or(a, "round", 1) != 0 ? 1 : 0;
    const int ue8m0       = r3d_geti_or(a, "ue8m0", 1) != 0 ? 1 : 0;

    R3dMoeTabs tw;
    rc = r3d_moe_q_tabs(c, MX8 ? RAD_F8E4M3 : RAD_FP4E2M1, MX8 ? 8 : 4, RAD_E8M0, 8, c.N, c.K / 32, &tw);
    if (rc != RAD_OK) return rc;
    if (!MX8 && ((tw.w[0].ld | tw.w[1].ld) & 1)) return R3D_NO(RAD_E_STRIDE);

    const int a_ld  = (int)c.a->stride[0];
    const int as_ld = (int)c.a_scale->stride[0];
    const int y_ld  = (int)c.y->stride[0];
    const int qs_ld = (int)y_qs->stride[0];
    const bool chain = (r3d_geti_or(a, "chain", 0) != 0) && (c.T <= kGemvMaxT);

    if (c.T <= kGemvMaxT && c.K <= kGemvMaxK) {
        const bool use_kl8 = (c.N <= 1024 && c.K >= 2048);
        const int nblk = use_kl8 ? 32 : kGemvNBlock;
        const size_t lds = ((size_t)(c.K >> 1) + (size_t)(c.K >> 5) + (size_t)nblk) * sizeof(uint32_t);
        dim3 grid((unsigned)((c.N + nblk - 1) / nblk), (unsigned)c.T);
        dim3 blk(kThreads);
#define LAUNCH_MX_GEMV_R2(KL_, CH_) \
        moe_mx_gemv_kernel<true, MX8, KL_, CH_><<<grid, blk, lds, (hipStream_t)s>>>( \
            (const uint8_t*)r3d_p(c.a), (const float*)r3d_p(c.a_scale), \
            (const int32_t*)r3d_p(c.sorted), (const int32_t*)r3d_p(c.off), tw, \
            nullptr, (uint8_t*)r3d_wp(c.y), (float*)r3d_wp(y_qs), \
            (int)c.T, (int)c.N, (int)c.K, a_ld, as_ld, y_ld, qs_ld, \
            (int)c.n_expert, (int)c.top_k, c.a_sorted, a_group32, \
            limit, inv_limit, relu2_round, ue8m0)
        if (use_kl8) {
            if (chain) LAUNCH_MX_GEMV_R2(8, r4dchain);
            else       LAUNCH_MX_GEMV_R2(8, HaloUnchained);
        } else {
            if (chain) LAUNCH_MX_GEMV_R2(4, r4dchain);
            else       LAUNCH_MX_GEMV_R2(4, HaloUnchained);
        }
#undef LAUNCH_MX_GEMV_R2
    } else {
        dim3 grid((unsigned)((c.N + kTileNBlock - 1) / kTileNBlock), (unsigned)((c.T + 15) / 16));
        dim3 blk(kThreads);
        moe_mx_tiled_kernel<true, MX8, HaloUnchained><<<grid, blk, 0, (hipStream_t)s>>>(
            (const uint8_t*)r3d_p(c.a), (const float*)r3d_p(c.a_scale),
            (const int32_t*)r3d_p(c.sorted), (const int32_t*)r3d_p(c.off), tw,
            nullptr, (uint8_t*)r3d_wp(c.y), (float*)r3d_wp(y_qs),
            (int)c.T, (int)c.N, (int)c.K, a_ld, as_ld, y_ld, qs_ld,
            (int)c.n_expert, (int)c.top_k, c.a_sorted, a_group32,
            limit, inv_limit, relu2_round, ue8m0);
    }
    return hipGetLastError() == hipSuccess ? RAD_OK : R3D_NO(RAD_E_DEVICE);
}

}  // namespace

extern "C" {

int r3d_rad_moe_gemm_mxfp4a8(const RadArgs* a, RadStream s)
{
    return moe_mx_launch_plain<false>(a, s);
}

int r3d_rad_moe_gemm_mxfp8a8(const RadArgs* a, RadStream s)
{
    return moe_mx_launch_plain<true>(a, s);
}

int r3d_rad_moe_mxfp4_relu2_fp8(const RadArgs* a, RadStream s)
{
    return moe_mx_launch_relu2_fp8<false>(a, s);
}

int r3d_rad_moe_mxfp8_relu2_fp8(const RadArgs* a, RadStream s)
{
    return moe_mx_launch_relu2_fp8<true>(a, s);
}

}  // extern "C"
