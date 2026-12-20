/* r3d_moe_gemm_int.hip -- grouped integer MoE GEMMs over expert-sorted rows:
 *   - r3d_rad_moe_gemm_w4a4  (i4 x i4 -> i8 WMMA, i32 accumulate)
 *   - r3d_rad_moe_gemm_w4a8  (i8 x i4 -> i8 WMMA; E4M3 x i4 -> f16 WMMA)
 *   - r3d_rad_moe_gemm_i8a8  (i8 x i8 -> i8 WMMA, i32 accumulate)
 *
 * All three i8-WMMA paths share one templated kernel parameterized by a compile-time codec policy
 * (A staging + B fragment load), preserving identical ISA, launch bounds, and scale-fold order.
 */
#include "r3d_moe_gemm_common.h"
#include "r3d_fp8_dequant.h"
#include "r3d_fwht.h"
#include "r3dh_chain.h"

namespace {

constexpr int kThreads = 256;
constexpr int kWaves   = kThreads / kWave;
constexpr int kGroup   = r3d_moe::kGroup;
constexpr int kPitch   = r3d_moe::kPitch;

struct PolicyW4A4 {
    using APtr = const uint8_t*;
    static __device__ __forceinline__ const uint8_t* wrow_at(const R3dTab& tab, int e2, int n_real)
    {
        return r3d_tab_at(tab, e2) + (size_t)n_real * tab.ld / 2;
    }
    static __device__ __forceinline__ uint32_t stage_a_dword(const uint8_t* a, int rr, int a_ld,
                                                             int kt, int d)
    {
        const uint32_t w = *(const uint16_t*)(a + (size_t)rr * a_ld + (kt + 4 * d) / 2);
        int32_t v[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const uint32_t byte = (w >> (8 * (j / 2))) & 0xFFu;
            v[j] = r3d_moe::nib_i8((j & 1) ? (byte >> 4) : (byte & 0xFu));
        }
        return (uint32_t)(v[0] & 0xFF) | (uint32_t)(v[1] & 0xFF) << 8 |
               (uint32_t)(v[2] & 0xFF) << 16 | (uint32_t)(v[3] & 0xFF) << 24;
    }
    static __device__ __forceinline__ v4int load_b_frag(const uint8_t* wrow, int kt, int k)
    {
        return r3d_moe::unpack_i4x16(*(const uint2*)(wrow + (kt + k) / 2));
    }
};

struct PolicyW4A8I8 {
    using APtr = const int8_t*;
    static __device__ __forceinline__ const uint8_t* wrow_at(const R3dTab& tab, int e2, int n_real)
    {
        return r3d_tab_at(tab, e2) + (size_t)n_real * tab.ld / 2;
    }
    static __device__ __forceinline__ uint32_t stage_a_dword(const int8_t* a, int rr, int a_ld,
                                                             int kt, int d)
    {
        return *(const uint32_t*)(a + (size_t)rr * a_ld + kt + 4 * d);
    }
    static __device__ __forceinline__ v4int load_b_frag(const uint8_t* wrow, int kt, int k)
    {
        return r3d_moe::unpack_i4x16(*(const uint2*)(wrow + (kt + k) / 2));
    }
};

struct PolicyI8A8 {
    using APtr = const int8_t*;
    static __device__ __forceinline__ const uint8_t* wrow_at(const R3dTab& tab, int e2, int n_real)
    {
        return r3d_tab_at(tab, e2) + (size_t)n_real * tab.ld;
    }
    static __device__ __forceinline__ uint32_t stage_a_dword(const int8_t* a, int rr, int a_ld,
                                                             int kt, int d)
    {
        return *(const uint32_t*)(a + (size_t)rr * a_ld + kt + 4 * d);
    }
    static __device__ __forceinline__ v4int load_b_frag(const uint8_t* wrow, int kt, int k)
    {
        const r3d_u32x4 wq = *(const r3d_u32x4*)(wrow + kt + k);
        return v4int{ (int)wq.x, (int)wq.y, (int)wq.z, (int)wq.w };
    }
};

template <typename Policy, int MR, int WV, class CH = HaloUnchained>
__global__ __launch_bounds__(WV * kWave) R3D_WAVES(WV) void moe_int_i8_kernel(
    typename Policy::APtr __restrict__ a, const float* __restrict__ a_scale,
    const int32_t* __restrict__ sorted, const int32_t* __restrict__ off, R3dMoeTabs tw,
    uint16_t* __restrict__ y, int T, int N, int K, int a_ld, int as_ld, int y_ld,
    int n_expert, int top_k, int a_sorted, int agsh)
{
    if (CH::on) r3dh_chain_wait();
    __shared__ __align__(16) uint32_t s_a[MR * kPitch];
    __shared__ int32_t s_tok[MR];
    __shared__ int32_t s_nruns;
    __shared__ int32_t s_rs[MR], s_re[MR], s_e[MR];

    const uint32_t tid  = threadIdx.x;
    const uint32_t lane = tid & (kWave - 1);
    const uint32_t wave = tid / kWave;
    const uint32_t r    = lane & 15;

    const uint32_t r0   = (uint32_t)blockIdx.y * MR;
    const uint32_t ncol = ((uint32_t)blockIdx.x * WV + wave) * 16;
    const uint32_t r1   = (r0 + MR < (uint32_t)T) ? r0 + MR : (uint32_t)T;

    r3d_moe::setup_runs(sorted, off, r0, r1, tid, MR, T, n_expert, top_k, a_sorted,
                        s_tok, &s_nruns, s_rs, s_re, s_e);
    const int nruns = s_nruns;

    const uint32_t nc = ncol + r;
    const int n_real = (int)(nc < (uint32_t)N ? nc : (uint32_t)N - 1);

    for (int run = 0; run < nruns; ++run) {
        const int rs = s_rs[run], re = s_re[run], e = s_e[run];
        v8float acc = v8float{ 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f };
        if (e >= 0) {
            const int cls = e & 1, e2 = e >> 1;
            const uint8_t* wrow = Policy::wrow_at(tw.w[cls], e2, n_real);
            const uint16_t* wsb = (const uint16_t*)r3d_tab_at(tw.s[cls], e2);
            const int ws_ld = tw.s[cls].ld;

            for (int b = 0; b < K / kGroup; ++b) {
                const int kt = b * kGroup;
                for (int i = (int)tid; i < MR * (kGroup / 4); i += (WV * kWave)) {
                    const int row = i / (kGroup / 4), d = i % (kGroup / 4);
                    const int src = (rs <= (int)(r0 + row) && (int)(r0 + row) < re)
                                    ? s_tok[row] : s_tok[rs - (int)r0];
                    const int rr = (src < 0) ? 0 : src;
                    s_a[(size_t)row * kPitch + d] = Policy::stage_a_dword(a, rr, a_ld, kt, d);
                }
                group_barrier();

                const uint32_t ar = (r < (uint32_t)MR) ? r : 0u;
                const uint32_t* ap = s_a + (size_t)ar * kPitch;
                v8int sub = v8int{ 0, 0, 0, 0, 0, 0, 0, 0 };
#pragma unroll
                for (int k = 0; k < kGroup; k += 16) {
                    const r3d_u32x4 aq = *(const r3d_u32x4*)(ap + k / 4);
                    const v4int bf = Policy::load_b_frag(wrow, kt, k);
                    sub = wmma_i8(v4int{ (int)aq.x, (int)aq.y, (int)aq.z, (int)aq.w }, bf, sub);
                }

                const float sw = r3d_moe::bf16_f32(wsb[(size_t)n_real * ws_ld + b]);
                /* agsh 1: one activation scale per 256 of K (a_group 256, IQ8R's activation),
                 * so 128-block b reads scale b / 2; the weight's scale stays per 128 */
                r3d_moe::fold_scales(acc, sub, a_scale, sw, s_tok, r0, rs, re, as_ld, b >> agsh,
                                     lane);
                group_barrier();
            }
        }
        r3d_moe::store_run(y, acc, r0, rs, re, nc, N, y_ld, lane);
    }
    if (CH::on) r3dh_chain_done();
}

/* Parallel-expert grouped decode path for moe_gemm_{i8a8,w4a8,w4a4} (T <= 256):
 * One workgroup per (64-col tile, up to 4 consecutive rows of the same expert), 4 waves x 16 cols.
 * - At M=1 (T=8, N=2048): launches 256 WGs across all 96 CUs (vs 16 WGs in MR=16 tiled kernel).
 * - At verify/batch (M=4..16): groups up to 4 rows hitting the same expert into one WG, reading
 *   the expert's weights ONCE instead of cnt times and consuming 4 WMMA M-rows per weight fetch. */
template <typename Policy, class CH>
__global__ __launch_bounds__(4 * kWave) R3D_WAVES(4) void moe_int_i8_dec_kernel(
    typename Policy::APtr __restrict__ a, const float* __restrict__ a_scale,
    const int32_t* __restrict__ sorted, const int32_t* __restrict__ off, R3dMoeTabs tw,
    uint16_t* __restrict__ y, int T, int N, int K, int a_ld, int as_ld, int y_ld,
    int n_expert, int top_k, int a_sorted, int agsh)
{
    if (CH::on) r3dh_chain_wait();
    constexpr int kGrp = 4;
    __shared__ __align__(16) uint32_t s_a[kGrp * kPitch];
    __shared__ int32_t s_tok[kGrp];

    const uint32_t tid  = threadIdx.x;
    const uint32_t lane = tid & (kWave - 1);
    const uint32_t wave = tid / kWave;
    const uint32_t r    = lane & 15;

    const int m0 = (int)blockIdx.y;
    const uint32_t nc = ((uint32_t)blockIdx.x * 4u + wave) * 16u + r;

    if (m0 >= off[0] && m0 < T) {
        int e = -1;
        int lo = 0, hi = n_expert;
        while (lo < hi) {
            const int mid = (lo + hi) >> 1;
            if (off[mid + 1] <= m0) lo = mid + 1;
            else hi = mid;
        }
        if (lo < n_expert && off[lo] <= m0 && m0 < off[lo + 1]) e = lo;

        if (e >= 0) {
            const int e_start = off[e];
            const int e_end   = off[e + 1] < T ? off[e + 1] : T;
            /* Only chunk-start rows within an expert run execute; up to 4 rows share 1 weight fetch. */
            if (((m0 - e_start) & (kGrp - 1)) == 0) {
                const int cnt = (e_end - m0) < kGrp ? (e_end - m0) : kGrp;
                if (tid < (uint32_t)kGrp) {
                    const int mi = m0 + (int)tid;
                    if ((int)tid < cnt) {
                        const int s = sorted[mi];
                        s_tok[tid] = (s < 0) ? -1 : (a_sorted ? mi : s / top_k);
                    } else {
                        s_tok[tid] = -1;
                    }
                }
                group_barrier();

                const int n_real = (int)(nc < (uint32_t)N ? nc : (uint32_t)N - 1);
                const int cls = e & 1, e2 = e >> 1;
                const uint8_t* wrow = Policy::wrow_at(tw.w[cls], e2, n_real);
                const uint16_t* wsb = (const uint16_t*)r3d_tab_at(tw.s[cls], e2);
                const int ws_ld = tw.s[cls].ld;

                float acc0 = 0.0f, acc1 = 0.0f;
                const int row_id0 = (int)(lane >> 4);       /* 0 for lanes 0..15, 1 for lanes 16..31 */
                const int row_id1 = 2 + (int)(lane >> 4);   /* 2 for lanes 0..15, 3 for lanes 16..31 */
                const int tok0 = s_tok[row_id0];
                const int tok1 = s_tok[row_id1];
                const float* as0 = (tok0 >= 0) ? (a_scale + (size_t)tok0 * as_ld) : nullptr;
                const float* as1 = (tok1 >= 0) ? (a_scale + (size_t)tok1 * as_ld) : nullptr;

                for (int b = 0; b < K / kGroup; ++b) {
                    const int kt = b * kGroup;
                    /* Stage up to 4 activation rows (4 * 32 = 128 dwords = 1 dword/thread!). */
                    const int srow = (int)(tid >> 5);
                    const int d    = (int)(tid & 31u);
                    const int rr   = (srow < cnt && s_tok[srow] >= 0) ? s_tok[srow] : 0;
                    s_a[(size_t)srow * kPitch + d] = Policy::stage_a_dword(a, rr, a_ld, kt, d);
                    group_barrier();

                    const uint32_t ar = (r < (uint32_t)kGrp) ? r : 0u;
                    const uint32_t* ap = s_a + (size_t)ar * kPitch;
                    v8int sub = v8int{ 0, 0, 0, 0, 0, 0, 0, 0 };
#pragma unroll
                    for (int k = 0; k < kGroup; k += 16) {
                        const r3d_u32x4 aq = *(const r3d_u32x4*)(ap + k / 4);
                        const v4int af = v4int{ (int)aq.x, (int)aq.y, (int)aq.z, (int)aq.w };
                        sub = wmma_i8(af, Policy::load_b_frag(wrow, kt, k), sub);
                    }
                    const float sw = r3d_moe::bf16_f32(wsb[(size_t)n_real * ws_ld + b]);
                    if (as0) acc0 += ((float)sub[0] * as0[b >> agsh]) * sw;
                    if (as1) acc1 += ((float)sub[1] * as1[b >> agsh]) * sw;
                    group_barrier();
                }
                if (nc < (uint32_t)N) {
                    if (row_id0 < cnt) y[(size_t)(m0 + row_id0) * y_ld + nc] = f32_to_bf16(acc0);
                    if (row_id1 < cnt) y[(size_t)(m0 + row_id1) * y_ld + nc] = f32_to_bf16(acc1);
                }
            }
        }
    }
    if (CH::on) r3dh_chain_done();
}

/* E4M3 activation x int4 weight arm (f16 wave-matrix). */
template <int MR, int WV>
__global__ __launch_bounds__(WV * kWave) R3D_WAVES(WV) void moe_w4a8_e4m3_kernel(
    const uint8_t* __restrict__ a, const float* __restrict__ a_scale,
    const int32_t* __restrict__ sorted, const int32_t* __restrict__ off, R3dMoeTabs tw,
    uint16_t* __restrict__ y, int T, int N, int K, int a_ld, int as_ld, int y_ld,
    int n_expert, int top_k, int a_sorted)
{
    __shared__ __align__(16) uint32_t s_a[MR * kPitch];
    __shared__ __align__(16) uint32_t s_w[(WV * 16) * kPitch];
    __shared__ __align__(16) uint16_t s_tbl[R3D_E4M3_TBL];
    __shared__ int32_t s_tok[MR];
    __shared__ int32_t s_nruns;
    __shared__ int32_t s_rs[MR], s_re[MR], s_e[MR];

    const uint32_t tid  = threadIdx.x;
    const uint32_t lane = tid & (kWave - 1);
    const uint32_t wave = tid / kWave;
    const uint32_t r    = lane & 15;

    r3d_e4m3_f16_init(s_tbl, (int)tid, WV * kWave);

    const uint32_t r0 = (uint32_t)blockIdx.y * MR;
    const uint32_t n0 = (uint32_t)blockIdx.x * (WV * 16);
    const uint32_t r1 = (r0 + MR < (uint32_t)T) ? r0 + MR : (uint32_t)T;

    r3d_moe::setup_runs(sorted, off, r0, r1, tid, MR, T, n_expert, top_k, a_sorted,
                        s_tok, &s_nruns, s_rs, s_re, s_e);
    const int nruns = s_nruns;

    const uint32_t nc = n0 + wave * 16 + r;
    const int n_real = (int)(nc < (uint32_t)N ? nc : (uint32_t)N - 1);

    for (int run = 0; run < nruns; ++run) {
        const int rs = s_rs[run], re = s_re[run], e = s_e[run];
        v8float acc = v8float{ 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f };
        if (e >= 0) {
            const int cls = e & 1, e2 = e >> 1;
            const uint8_t* wbase = r3d_tab_at(tw.w[cls], e2);
            const int w_ld = tw.w[cls].ld;
            const uint16_t* wsb = (const uint16_t*)r3d_tab_at(tw.s[cls], e2);
            const int ws_ld = tw.s[cls].ld;

            for (int b = 0; b < K / kGroup; ++b) {
                const int kt = b * kGroup;
                for (int i = (int)tid; i < MR * (kGroup / 4); i += (WV * kWave)) {
                    const int row = i / (kGroup / 4), d = i % (kGroup / 4);
                    const int src = (rs <= (int)(r0 + row) && (int)(r0 + row) < re)
                                    ? s_tok[row] : s_tok[rs - (int)r0];
                    const int rr = (src < 0) ? 0 : src;
                    s_a[(size_t)row * kPitch + d] =
                        *(const uint32_t*)(a + (size_t)rr * a_ld + kt + 4 * d);
                }
                for (int i = (int)tid; i < (WV * 16) * (kGroup / 8); i += (WV * kWave)) {
                    const int col = i / (kGroup / 8), d = i % (kGroup / 8);
                    const int nn = (int)(n0 + col < (uint32_t)N ? n0 + col : (uint32_t)N - 1);
                    s_w[(size_t)col * kPitch + d] =
                        *(const uint32_t*)(wbase + (size_t)nn * w_ld / 2 + kt / 2 + 4 * d);
                }
                group_barrier();

                const uint32_t ar = (r < (uint32_t)MR) ? r : 0u;
                const uint32_t* ap = s_a + (size_t)ar * kPitch;
                const uint32_t* wp = s_w + (size_t)(wave * 16 + r) * kPitch;
                v8float blk = v8float{ 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f };
#pragma unroll
                for (int k = 0; k < kGroup; k += 16) {
                    uint32_t ain[4], af[8], bf[8];
#pragma unroll
                    for (int g = 0; g < 4; ++g) ain[g] = ap[k / 4 + g];
                    r3d_e4m3x16_decode<0>(s_tbl, ain, af);
                    const uint2 wq = *(const uint2*)(wp + k / 8);
#pragma unroll
                    for (int g = 0; g < 8; ++g) {
                        const uint32_t byte = (g < 4) ? ((wq.x >> (8 * g)) & 0xFFu)
                                                      : ((wq.y >> (8 * (g - 4))) & 0xFFu);
                        const _Float16 h0 = (_Float16)(float)r3d_moe::nib_i8(byte & 0xFu);
                        const _Float16 h1 = (_Float16)(float)r3d_moe::nib_i8((byte >> 4) & 0xFu);
                        bf[g] = (uint32_t)__builtin_bit_cast(uint16_t, h0)
                              | ((uint32_t)__builtin_bit_cast(uint16_t, h1) << 16);
                    }
                    v16half fa, fb;
#pragma unroll
                    for (int g = 0; g < 8; ++g) {
                        fa[2 * g]     = r3d_moe::h16(af[g] & 0xffffu);
                        fa[2 * g + 1] = r3d_moe::h16(af[g] >> 16);
                    }
#pragma unroll
                    for (int g = 0; g < 8; ++g) {
                        fb[2 * g]     = r3d_moe::h16(bf[g] & 0xffffu);
                        fb[2 * g + 1] = r3d_moe::h16(bf[g] >> 16);
                    }
                    blk = wmma_f16(fa, fb, blk);
                }
                group_barrier();

                const float sw = r3d_moe::bf16_f32(wsb[(size_t)n_real * ws_ld + b]);
                r3d_moe::fold_scales(acc, blk, a_scale, sw, s_tok, r0, rs, re, as_ld, b, lane);
            }
        }
        r3d_moe::store_run(y, acc, r0, rs, re, nc, N, y_ld, lane);
    }
}

template <typename Policy, class CH>
void launch_int_i8_ch(const R3dMoeCall& c, const R3dMoeTabs& tw, int a_ld, int as_ld, int y_ld,
                      int mrows, int wv, RadStream s, int agsh)
{
    const int ctile = wv * 16;
    dim3 grid((unsigned)((c.N + ctile - 1) / ctile), (unsigned)((c.T + mrows - 1) / mrows));
    dim3 blk(wv * kWave);
    auto pa = (typename Policy::APtr)r3d_p(c.a);
    const float* psa  = (const float*)r3d_p(c.a_scale);
    const int32_t* ps = (const int32_t*)r3d_p(c.sorted);
    const int32_t* po = (const int32_t*)r3d_p(c.off);
    uint16_t* py      = (uint16_t*)r3d_wp(c.y);
    if (mrows == 8 && wv == 4)
        moe_int_i8_kernel<Policy, 8, 4, CH><<<grid, blk, 0, (hipStream_t)s>>>(
            pa, psa, ps, po, tw, py, (int)c.T, (int)c.N, (int)c.K, a_ld, as_ld, y_ld,
            (int)c.n_expert, (int)c.top_k, c.a_sorted, agsh);
    else if (mrows == 8)
        moe_int_i8_kernel<Policy, 8, 8, CH><<<grid, blk, 0, (hipStream_t)s>>>(
            pa, psa, ps, po, tw, py, (int)c.T, (int)c.N, (int)c.K, a_ld, as_ld, y_ld,
            (int)c.n_expert, (int)c.top_k, c.a_sorted, agsh);
    else if (wv == 4)
        moe_int_i8_kernel<Policy, 16, 4, CH><<<grid, blk, 0, (hipStream_t)s>>>(
            pa, psa, ps, po, tw, py, (int)c.T, (int)c.N, (int)c.K, a_ld, as_ld, y_ld,
            (int)c.n_expert, (int)c.top_k, c.a_sorted, agsh);
    else
        moe_int_i8_kernel<Policy, 16, 8, CH><<<grid, blk, 0, (hipStream_t)s>>>(
            pa, psa, ps, po, tw, py, (int)c.T, (int)c.N, (int)c.K, a_ld, as_ld, y_ld,
            (int)c.n_expert, (int)c.top_k, c.a_sorted, agsh);
}

template <typename Policy>
int launch_int_i8(const RadArgs* a, const R3dMoeCall& c, const R3dMoeTabs& tw, int a_ld,
                  RadStream s, int agsh = 0)
{
    const int as_ld = (int)c.a_scale->stride[0], y_ld = (int)c.y->stride[0];
    const bool ch   = r3d_geti_or(a, "chain", 0) != 0;
    if (c.T <= 256) {
        dim3 grid((unsigned)((c.N + 63) / 64), (unsigned)c.T);
        dim3 blk(4 * kWave);
        auto pa           = (typename Policy::APtr)r3d_p(c.a);
        const float* psa  = (const float*)r3d_p(c.a_scale);
        const int32_t* ps = (const int32_t*)r3d_p(c.sorted);
        const int32_t* po = (const int32_t*)r3d_p(c.off);
        uint16_t* py      = (uint16_t*)r3d_wp(c.y);
        if (ch)
            moe_int_i8_dec_kernel<Policy, r4dchain><<<grid, blk, 0, (hipStream_t)s>>>(
                pa, psa, ps, po, tw, py, (int)c.T, (int)c.N, (int)c.K, a_ld, as_ld, y_ld,
                (int)c.n_expert, (int)c.top_k, c.a_sorted, agsh);
        else
            moe_int_i8_dec_kernel<Policy, HaloUnchained><<<grid, blk, 0, (hipStream_t)s>>>(
                pa, psa, ps, po, tw, py, (int)c.T, (int)c.N, (int)c.K, a_ld, as_ld, y_ld,
                (int)c.n_expert, (int)c.top_k, c.a_sorted, agsh);
        return hipGetLastError() == hipSuccess ? RAD_OK : R3D_NO(RAD_E_DEVICE);
    }
    const int mrows = (int)r3d_geti_or(a, "mrows", 16);
    const int wv    = (int)r3d_geti_or(a, "wv", 8);
    if (ch) launch_int_i8_ch<Policy, r4dchain>(c, tw, a_ld, as_ld, y_ld, mrows, wv, s, agsh);
    else    launch_int_i8_ch<Policy, HaloUnchained>(c, tw, a_ld, as_ld, y_ld, mrows, wv, s, agsh);
    return hipGetLastError() == hipSuccess ? RAD_OK : R3D_NO(RAD_E_DEVICE);
}

}  // namespace

extern "C" {

int r3d_rad_moe_gemm_w4a4(const RadArgs* a, RadStream s)
{
    R3dMoeCall c;
    int rc = r3d_moe_call(a, true, &c);
    if (rc != RAD_OK) return rc;
    if (!c.a_scale) return R3D_NO(RAD_E_INVAL);
    if (c.a->dtype != RAD_I4) return R3D_NO(RAD_E_DTYPE);
    if (c.a_scale->dtype != RAD_F32 || c.y->dtype != RAD_BF16) return R3D_NO(RAD_E_DTYPE);
    if (c.K % kGroup) return R3D_NO(RAD_E_SHAPE);

    R3dMoeTabs tw;
    rc = r3d_moe_q_tabs(c, RAD_I4, 4, RAD_BF16, 16, c.N, c.K / kGroup, &tw);
    if (rc != RAD_OK) return rc;
    return launch_int_i8<PolicyW4A4>(a, c, tw, (int)c.a->stride[0] / 2, s);
}

int r3d_rad_moe_gemm_w4a8(const RadArgs* a, RadStream s)
{
    R3dMoeCall c;
    int rc = r3d_moe_call(a, true, &c);
    if (rc != RAD_OK) return rc;
    if (!c.a_scale) return R3D_NO(RAD_E_INVAL);
    if (c.a->dtype != RAD_I8 && c.a->dtype != RAD_F8E4M3) return R3D_NO(RAD_E_DTYPE);
    if (c.a_scale->dtype != RAD_F32 || c.y->dtype != RAD_BF16) return R3D_NO(RAD_E_DTYPE);
    if (c.K % kGroup) return R3D_NO(RAD_E_SHAPE);

    R3dMoeTabs tw;
    rc = r3d_moe_q_tabs(c, RAD_I4, 4, RAD_BF16, 16, c.N, c.K / kGroup, &tw);
    if (rc != RAD_OK) return rc;
    if (c.a->dtype == RAD_I8)
        return launch_int_i8<PolicyW4A8I8>(a, c, tw, (int)c.a->stride[0], s);

    const int a_ld = (int)c.a->stride[0], as_ld = (int)c.a_scale->stride[0];
    const int y_ld = (int)c.y->stride[0];
    const int mrows = (int)r3d_geti_or(a, "mrows", 16);
    const int wv    = (int)r3d_geti_or(a, "wv", 8);
    const int ctile = wv * 16;
    dim3 grid((unsigned)((c.N + ctile - 1) / ctile), (unsigned)((c.T + mrows - 1) / mrows));
    dim3 blk(wv * kWave);
    R3D_MOE_LAUNCH_MR_WV(moe_w4a8_e4m3_kernel, grid, blk, s, mrows, wv,
                         (const uint8_t*)r3d_p(c.a), (const float*)r3d_p(c.a_scale),
                         (const int32_t*)r3d_p(c.sorted), (const int32_t*)r3d_p(c.off), tw,
                         (uint16_t*)r3d_wp(c.y), (int)c.T, (int)c.N, (int)c.K, a_ld, as_ld, y_ld,
                         (int)c.n_expert, (int)c.top_k, c.a_sorted);
    return hipGetLastError() == hipSuccess ? RAD_OK : R3D_NO(RAD_E_DEVICE);
}

int r3d_rad_moe_gemm_i8a8(const RadArgs* a, RadStream s)
{
    R3dMoeCall c;
    int rc = r3d_moe_call(a, true, &c);
    if (rc != RAD_OK) return rc;
    if (!c.a_scale) return R3D_NO(RAD_E_INVAL);
    if (c.a->dtype != RAD_I8 || c.a_scale->dtype != RAD_F32 || c.y->dtype != RAD_BF16)
        return R3D_NO(RAD_E_DTYPE);
    const char* wdt = r3d_gets(a, "dtype");
    if (!wdt || (std::strcmp(wdt, "i8a8") && std::strcmp(wdt, "i8a8h")))
        return R3D_NO(RAD_E_DTYPE);
    /* a_group: the K one activation scale covers, 128 or 256 (an activation quantised as
     * IQ8R's are; libhalo's and libr4d's rows take both) */
    const long long a_group = r3d_geti_or(a, "a_group", kGroup);
    if (a_group != kGroup && a_group != 2 * kGroup) return R3D_NO(RAD_E_UNSUPPORTED);
    if (c.K % a_group || c.N % 64) return R3D_NO(RAD_E_SHAPE);

    R3dMoeTabs tw;
    rc = r3d_moe_q_tabs(c, RAD_I8, 8, RAD_BF16, 16, c.N, c.K / kGroup, &tw);
    if (rc != RAD_OK) return rc;
    for (int i = 0; i < 2; ++i)
        if ((tw.w[i].ld & 15) || (tw.w[i].s0 & 15)) return R3D_NO(RAD_E_STRIDE);
    return launch_int_i8<PolicyI8A8>(a, c, tw, (int)c.a->stride[0], s, a_group != kGroup);
}

}  // extern "C"

namespace {

/* Fused moe_gemm_i8a8 gate_up + SiLU + FWHT-128 + int8 group-128 quantisation:
 *
 * Decode path (moe_i8a8_gated_dec_kernel, T <= 512): one workgroup per (128-col group, sorted row)
 * so small decode batches fill all 96 CUs instead of serialising up to 8 experts per block.
 * Reads the single activation row directly from L1 (zero LDS A-staging, zero K-loop barriers),
 * runs 8 waves x 16 cols on the exact same wmma_i8 / scale-fold order, then 1 barrier + wave 0
 * FWHT-128 + int8 quantisation.
 *
 * Prefill path (moe_i8a8_gated_kernel, T > 512): 8 waves own one 128-col group across MR = 8
 * sorted rows, reusing each expert's weights across rows in the same run. */
template <class CH>
__global__ __launch_bounds__(8 * kWave) R3D_WAVES(8) void moe_i8a8_gated_dec_kernel(
    const int8_t* __restrict__ a, const float* __restrict__ a_scale,
    const int32_t* __restrict__ sorted, const int32_t* __restrict__ off, R3dMoeTabs tw,
    int8_t* __restrict__ q_out, float* __restrict__ qs_out,
    int T, int N, int K, int a_ld, int as_ld, int q_ld, int qs_ld,
    int n_expert, int top_k, int agsh)
{
    if (CH::on) r3dh_chain_wait();
    __shared__ __align__(16) float s_g[128];

    const uint32_t tid  = threadIdx.x;
    const uint32_t lane = tid & (kWave - 1);
    const uint32_t wave = tid / kWave;
    const uint32_t r    = lane & 15;

    const int m   = (int)blockIdx.y;
    const int grp = (int)blockIdx.x;
    const int ff  = N >> 1;

    const int s = sorted[m];
    int e = -1;
    int tok = -1;
    if (s >= 0) {
        tok = s / top_k;
        int lo = 0, hi = n_expert;
        while (lo < hi) {
            const int mid = (lo + hi) >> 1;
            if (off[mid + 1] <= m) lo = mid + 1;
            else hi = mid;
        }
        if (lo < n_expert && off[lo] <= m && m < off[lo + 1]) e = lo;
    }

    const uint32_t col_in_grp = wave * 16 + r;
    const int ng_col = grp * 128 + (int)col_in_grp;
    const int nu_col = ng_col + ff;

    float acc_g = 0.0f;
    float acc_u = 0.0f;
    if (e >= 0) {
        const int cls = e & 1, e2 = e >> 1;
        const uint8_t* wg = PolicyI8A8::wrow_at(tw.w[cls], e2, ng_col);
        const uint8_t* wu = PolicyI8A8::wrow_at(tw.w[cls], e2, nu_col);
        const uint16_t* wsb = (const uint16_t*)r3d_tab_at(tw.s[cls], e2);
        const int ws_ld = tw.s[cls].ld;
        const int8_t* a_row = a + (size_t)tok * a_ld;
        const float*  as_row = a_scale + (size_t)tok * as_ld;

        for (int b = 0; b < K / kGroup; ++b) {
            const int kt = b * kGroup;
            v8int sub_g = v8int{ 0, 0, 0, 0, 0, 0, 0, 0 };
            v8int sub_u = v8int{ 0, 0, 0, 0, 0, 0, 0, 0 };
#pragma unroll
            for (int k = 0; k < kGroup; k += 16) {
                const r3d_u32x4 aq = *(const r3d_u32x4*)(a_row + kt + k);
                const v4int af = v4int{ (int)aq.x, (int)aq.y, (int)aq.z, (int)aq.w };
                sub_g = wmma_i8(af, PolicyI8A8::load_b_frag(wg, kt, k), sub_g);
                sub_u = wmma_i8(af, PolicyI8A8::load_b_frag(wu, kt, k), sub_u);
            }
            const float sa   = as_row[b >> agsh];
            const float sw_g = r3d_moe::bf16_f32(wsb[(size_t)ng_col * ws_ld + b]);
            const float sw_u = r3d_moe::bf16_f32(wsb[(size_t)nu_col * ws_ld + b]);
            acc_g += (float)sub_g[0] * sa * sw_g;
            acc_u += (float)sub_u[0] * sa * sw_u;
        }
    }

    if (lane < 16) {
        const float gv = r3d_moe::bf16_f32(f32_to_bf16(acc_g));
        const float uv = r3d_moe::bf16_f32(f32_to_bf16(acc_u));
        const float sv = gv / (1.0f + __expf(-gv));
        s_g[col_in_grp] = r3d_moe::bf16_f32(f32_to_bf16(sv * uv));
    }
    group_barrier();

    if (wave == 0) {
        float v[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) v[j] = s_g[lane * 4 + j];
        r3d_fwht_wave<128>(v, (int)lane);
        float amax = 0.0f;
#pragma unroll
        for (int j = 0; j < 4; ++j) amax = fmaxf(amax, fabsf(v[j]));
        amax = fmaxf(amax, r3d_xor_lane<1>(amax));
        amax = fmaxf(amax, r3d_xor_lane<2>(amax));
        amax = fmaxf(amax, r3d_xor_lane<4>(amax));
        amax = fmaxf(amax, r3d_xor_lane<8>(amax));
        amax = fmaxf(amax, r3d_xor_lane<16>(amax));
        const float sc  = amax > 0.0f ? (amax / 127.0f) : 1.0f;
        const float inv = amax > 0.0f ? (127.0f / amax) : 0.0f;
        uint32_t packed = 0u;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            int qi = (int)rintf(v[j] * inv);
            if (qi < -127) qi = -127;
            if (qi >  127) qi =  127;
            packed |= ((uint32_t)(qi & 0xFF)) << (8 * j);
        }
        *(uint32_t*)(q_out + (size_t)m * q_ld + grp * 128 + lane * 4) = packed;
        if (lane == 0) qs_out[(size_t)m * qs_ld + grp] = sc;
    }
    if (CH::on) r3dh_chain_done();
}

template <class CH>
__global__ __launch_bounds__(8 * kWave) R3D_WAVES(8) void moe_i8a8_gated_kernel(
    const int8_t* __restrict__ a, const float* __restrict__ a_scale,
    const int32_t* __restrict__ sorted, const int32_t* __restrict__ off, R3dMoeTabs tw,
    int8_t* __restrict__ q_out, float* __restrict__ qs_out,
    int T, int N, int K, int a_ld, int as_ld, int q_ld, int qs_ld,
    int n_expert, int top_k, int agsh)
{
    if (CH::on) r3dh_chain_wait();
    constexpr int MR = 8;
    constexpr int WV = 8;
    __shared__ __align__(16) uint32_t s_a[MR * kPitch];
    __shared__ __align__(16) float    s_g[MR * 128];
    __shared__ int32_t s_tok[MR];
    __shared__ int32_t s_nruns;
    __shared__ int32_t s_rs[MR], s_re[MR], s_e[MR];

    const uint32_t tid  = threadIdx.x;
    const uint32_t lane = tid & (kWave - 1);
    const uint32_t wave = tid / kWave;
    const uint32_t r    = lane & 15;

    const int ff = N >> 1;
    const uint32_t r0 = (uint32_t)blockIdx.y * MR;
    const uint32_t grp = (uint32_t)blockIdx.x;
    const uint32_t r1 = (r0 + MR < (uint32_t)T) ? r0 + MR : (uint32_t)T;

    r3d_moe::setup_runs(sorted, off, r0, r1, tid, MR, T, n_expert, top_k, 0,
                        s_tok, &s_nruns, s_rs, s_re, s_e);
    const int nruns = s_nruns;

    const uint32_t col_in_grp = wave * 16 + r;
    const int ng_col = (int)(grp * 128 + col_in_grp);
    const int nu_col = ng_col + ff;

    for (int run = 0; run < nruns; ++run) {
        const int rs = s_rs[run], re = s_re[run], e = s_e[run];
        v8float acc_g = v8float{ 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f };
        v8float acc_u = v8float{ 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f };
        if (e >= 0) {
            const int cls = e & 1, e2 = e >> 1;
            const uint8_t* wg = PolicyI8A8::wrow_at(tw.w[cls], e2, ng_col);
            const uint8_t* wu = PolicyI8A8::wrow_at(tw.w[cls], e2, nu_col);
            const uint16_t* wsb = (const uint16_t*)r3d_tab_at(tw.s[cls], e2);
            const int ws_ld = tw.s[cls].ld;

            for (int b = 0; b < K / kGroup; ++b) {
                const int kt = b * kGroup;
                for (int i = (int)tid; i < MR * (kGroup / 4); i += (WV * kWave)) {
                    const int row = i / (kGroup / 4), d = i % (kGroup / 4);
                    const int src = (rs <= (int)(r0 + row) && (int)(r0 + row) < re)
                                    ? s_tok[row] : s_tok[rs - (int)r0];
                    const int rr = (src < 0) ? 0 : src;
                    s_a[(size_t)row * kPitch + d] = PolicyI8A8::stage_a_dword(a, rr, a_ld, kt, d);
                }
                group_barrier();

                const uint32_t ar = (r < (uint32_t)MR) ? r : 0u;
                const uint32_t* ap = s_a + (size_t)ar * kPitch;
                v8int sub_g = v8int{ 0, 0, 0, 0, 0, 0, 0, 0 };
                v8int sub_u = v8int{ 0, 0, 0, 0, 0, 0, 0, 0 };
#pragma unroll
                for (int k = 0; k < kGroup; k += 16) {
                    const r3d_u32x4 aq = *(const r3d_u32x4*)(ap + k / 4);
                    const v4int af = v4int{ (int)aq.x, (int)aq.y, (int)aq.z, (int)aq.w };
                    sub_g = wmma_i8(af, PolicyI8A8::load_b_frag(wg, kt, k), sub_g);
                    sub_u = wmma_i8(af, PolicyI8A8::load_b_frag(wu, kt, k), sub_u);
                }

                const float sw_g = r3d_moe::bf16_f32(wsb[(size_t)ng_col * ws_ld + b]);
                const float sw_u = r3d_moe::bf16_f32(wsb[(size_t)nu_col * ws_ld + b]);
                r3d_moe::fold_scales(acc_g, sub_g, a_scale, sw_g, s_tok, r0, rs, re, as_ld, b >> agsh, lane);
                r3d_moe::fold_scales(acc_u, sub_u, a_scale, sw_u, s_tok, r0, rs, re, as_ld, b >> agsh, lane);
                group_barrier();
            }
        }
#pragma unroll
        for (int g = 0; g < 4; ++g) {
            const int row = (int)(g * 2 + (lane >> 4));
            const int m = (int)(r0 + row);
            if (rs <= m && m < re) {
                const float gv = r3d_moe::bf16_f32(f32_to_bf16(acc_g[g]));
                const float uv = r3d_moe::bf16_f32(f32_to_bf16(acc_u[g]));
                const float sv = gv / (1.0f + __expf(-gv));
                s_g[row * 128 + col_in_grp] = r3d_moe::bf16_f32(f32_to_bf16(sv * uv));
            }
        }
        group_barrier();

        const int m = (int)(r0 + wave);
        if (rs <= m && m < re) {
            float v[4];
#pragma unroll
            for (int j = 0; j < 4; ++j) v[j] = s_g[wave * 128 + lane * 4 + j];
            r3d_fwht_wave<128>(v, (int)lane);
            float amax = 0.0f;
#pragma unroll
            for (int j = 0; j < 4; ++j) amax = fmaxf(amax, fabsf(v[j]));
            amax = fmaxf(amax, r3d_xor_lane<1>(amax));
            amax = fmaxf(amax, r3d_xor_lane<2>(amax));
            amax = fmaxf(amax, r3d_xor_lane<4>(amax));
            amax = fmaxf(amax, r3d_xor_lane<8>(amax));
            amax = fmaxf(amax, r3d_xor_lane<16>(amax));
            const float sc  = amax > 0.0f ? (amax / 127.0f) : 1.0f;
            const float inv = amax > 0.0f ? (127.0f / amax) : 0.0f;
            uint32_t packed = 0u;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                int qi = (int)rintf(v[j] * inv);
                if (qi < -127) qi = -127;
                if (qi >  127) qi =  127;
                packed |= ((uint32_t)(qi & 0xFF)) << (8 * j);
            }
            *(uint32_t*)(q_out + (size_t)m * q_ld + grp * 128 + lane * 4) = packed;
            if (lane == 0) qs_out[(size_t)m * qs_ld + grp] = sc;
        }
        group_barrier();
    }
    if (CH::on) r3dh_chain_done();
}

/* Split-K bit-exact decode path for very small T * (ff / 128) <= 32 (e.g. M=1 MTP draft:
 * T=8, ff=256 -> only 16 non-split blocks on 96 CUs). Stage 1 launches (ff/128, T, K/128)
 * workgroups (256 blocks at M=1, K=2048) with zero LDS and zero barriers, writing each
 * 128-K-block's scaled float term into scratch. Stage 2 launches (ff/128, T) single-wave
 * blocks (zero LDS, zero barriers) that sum b = 0..nb-1 in exact left-to-right order and
 * apply SiLU + FWHT-128 + int8 quantisation in registers. */
template <class CH>
__global__ __launch_bounds__(8 * kWave) R3D_WAVES(8) void moe_i8a8_gated_sk_kernel(
    const int8_t* __restrict__ a, const float* __restrict__ a_scale,
    const int32_t* __restrict__ sorted, const int32_t* __restrict__ off, R3dMoeTabs tw,
    float* __restrict__ partials, int T, int N, int K, int a_ld, int as_ld,
    int n_expert, int top_k, int agsh)
{
    if (CH::on) r3dh_chain_wait();
    const uint32_t tid  = threadIdx.x;
    const uint32_t lane = tid & (kWave - 1);
    const uint32_t wave = tid / kWave;
    const uint32_t r    = lane & 15;

    const int grp = (int)blockIdx.x;
    const int m   = (int)blockIdx.y;
    const int b   = (int)blockIdx.z;
    const int nb  = K / kGroup;
    const int ff  = N >> 1;

    const int s = sorted[m];
    int e = -1;
    int tok = -1;
    if (s >= 0) {
        tok = s / top_k;
        int lo = 0, hi = n_expert;
        while (lo < hi) {
            const int mid = (lo + hi) >> 1;
            if (off[mid + 1] <= m) lo = mid + 1;
            else hi = mid;
        }
        if (lo < n_expert && off[lo] <= m && m < off[lo + 1]) e = lo;
    }

    const int ng_col = grp * 128 + (int)(wave * 16 + r);
    const int nu_col = ng_col + ff;
    float tg = 0.0f, tu = 0.0f;
    if (e >= 0) {
        const int cls = e & 1, e2 = e >> 1;
        const uint8_t* wg = PolicyI8A8::wrow_at(tw.w[cls], e2, ng_col);
        const uint8_t* wu = PolicyI8A8::wrow_at(tw.w[cls], e2, nu_col);
        const uint16_t* wsb = (const uint16_t*)r3d_tab_at(tw.s[cls], e2);
        const int ws_ld = tw.s[cls].ld;
        const int rr = (tok < 0) ? 0 : tok;
        const int8_t* arow = a + (size_t)rr * a_ld;
        const float* asrow = a_scale + (size_t)rr * as_ld;
        const int kt = b * kGroup;
        v8int sub_g = v8int{ 0, 0, 0, 0, 0, 0, 0, 0 };
        v8int sub_u = v8int{ 0, 0, 0, 0, 0, 0, 0, 0 };
#pragma unroll
        for (int k = 0; k < kGroup; k += 16) {
            const r3d_u32x4 aq = *(const r3d_u32x4*)(arow + kt + k);
            const v4int af = v4int{ (int)aq.x, (int)aq.y, (int)aq.z, (int)aq.w };
            sub_g = wmma_i8(af, PolicyI8A8::load_b_frag(wg, kt, k), sub_g);
            sub_u = wmma_i8(af, PolicyI8A8::load_b_frag(wu, kt, k), sub_u);
        }
        const float sw_g = r3d_moe::bf16_f32(wsb[(size_t)ng_col * ws_ld + b]);
        const float sw_u = r3d_moe::bf16_f32(wsb[(size_t)nu_col * ws_ld + b]);
        const float sa   = asrow[b >> agsh];
        tg = ((float)sub_g[0] * sa) * sw_g;
        tu = ((float)sub_u[0] * sa) * sw_u;
    }
    if (lane < 16) {
        const size_t base = ((size_t)m * nb + b) * N;
        partials[base + ng_col] = tg;
        partials[base + nu_col] = tu;
    }
    if (CH::on) r3dh_chain_done();
}

template <class CH>
__global__ __launch_bounds__(kWave) R3D_WAVES(1) void moe_i8a8_gated_sk_reduce_kernel(
    const float* __restrict__ partials, int8_t* __restrict__ q_out, float* __restrict__ qs_out,
    int N, int nb, int q_ld, int qs_ld)
{
    if (CH::on) r3dh_chain_wait();
    const uint32_t lane = threadIdx.x;
    const int grp = (int)blockIdx.x;
    const int m   = (int)blockIdx.y;
    const int ff  = N >> 1;

    float ag[4] = { 0.f, 0.f, 0.f, 0.f };
    float au[4] = { 0.f, 0.f, 0.f, 0.f };
    const size_t col_off = (size_t)grp * 128 + lane * 4;
    for (int b = 0; b < nb; ++b) {
        const float* pg = partials + ((size_t)m * nb + b) * N + col_off;
        const float4 vg = *(const float4*)pg;
        const float4 vu = *(const float4*)(pg + ff);
        ag[0] += vg.x; ag[1] += vg.y; ag[2] += vg.z; ag[3] += vg.w;
        au[0] += vu.x; au[1] += vu.y; au[2] += vu.z; au[3] += vu.w;
    }
    float v[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const float gv = r3d_moe::bf16_f32(f32_to_bf16(ag[j]));
        const float uv = r3d_moe::bf16_f32(f32_to_bf16(au[j]));
        const float sv = gv / (1.0f + __expf(-gv));
        v[j] = r3d_moe::bf16_f32(f32_to_bf16(sv * uv));
    }
    r3d_fwht_wave<128>(v, (int)lane);
    float amax = 0.0f;
#pragma unroll
    for (int j = 0; j < 4; ++j) amax = fmaxf(amax, fabsf(v[j]));
    amax = fmaxf(amax, r3d_xor_lane<1>(amax));
    amax = fmaxf(amax, r3d_xor_lane<2>(amax));
    amax = fmaxf(amax, r3d_xor_lane<4>(amax));
    amax = fmaxf(amax, r3d_xor_lane<8>(amax));
    amax = fmaxf(amax, r3d_xor_lane<16>(amax));
    const float sc  = amax > 0.0f ? (amax / 127.0f) : 1.0f;
    const float inv = amax > 0.0f ? (127.0f / amax) : 0.0f;
    uint32_t packed = 0u;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        int qi = (int)rintf(v[j] * inv);
        if (qi < -127) qi = -127;
        if (qi >  127) qi =  127;
        packed |= ((uint32_t)(qi & 0xFF)) << (8 * j);
    }
    *(uint32_t*)(q_out + (size_t)m * q_ld + grp * 128 + lane * 4) = packed;
    if (lane == 0) qs_out[(size_t)m * qs_ld + grp] = sc;
    if (CH::on) r3dh_chain_done();
}

}  // namespace

extern "C" {

int64_t r3d_rad_moe_gemm_i8a8_gated_scratch(const RadArgs* a)
{
    if (!a) return 0;
    const long long N = r3d_geti_or(a, "N", 0), K = r3d_geti_or(a, "K", 0);
    if (N <= 0 || (N % 256) || K <= 0 || (K % kGroup)) return 0;
    const long long nb = K / kGroup;
    if (nb < 4 || nb > 64) return 0;
    /* Band planning passes max M (e.g. 28), while decode launches the same band at M=1 (T=8).
     * Reserve enough scratch for any launch that takes the split-K path (T * (ff / 128) <= 32):
     * T * N * nb * 4 <= 32 * 256 * nb * 4 (<= 2 MiB; 512 KiB at K=2048). */
    const long long max_T = 32 / (N / 256);
    if (max_T <= 0) return 0;
    return (int64_t)((size_t)max_T * (size_t)N * (size_t)nb * sizeof(float));
}

int r3d_rad_moe_gemm_i8a8_gated(const RadArgs* a, RadStream s)
{
    if (!a || a->n_t < 10) return R3D_NO(RAD_E_INVAL);
    const RadTensor* Aq = r3d_opt(a, 0), *As = r3d_opt(a, 1);
    const RadTensor* w0 = r3d_opt(a, 2), *ws0 = r3d_opt(a, 3);
    const RadTensor* sorted = r3d_opt(a, 4), *off = r3d_opt(a, 5);
    const RadTensor* w1 = r3d_opt(a, 6), *ws1 = r3d_opt(a, 7);
    const RadTensor* Q = r3d_opt(a, 8), *Qs = r3d_opt(a, 9);
    if (!r3d_p(Aq) || !r3d_p(As) || !w0 || !ws0 || !r3d_p(sorted) || !r3d_p(off) ||
        !w1 || !ws1 || !r3d_wp(Q) || !r3d_wp(Qs))
        return R3D_NO(RAD_E_INVAL);
    if (Aq->dtype != RAD_I8 || As->dtype != RAD_F32 || Q->dtype != RAD_I8 || Qs->dtype != RAD_F32 ||
        sorted->dtype != RAD_I32 || off->dtype != RAD_I32)
        return R3D_NO(RAD_E_DTYPE);

    const char* wdt = r3d_gets(a, "dtype");
    if (!wdt || std::strcmp(wdt, "i8a8h") != 0) return R3D_NO(RAD_E_DTYPE);
    const char* ord = r3d_gets(a, "a_order");
    if (ord && std::strcmp(ord, "token") != 0) return R3D_NO(RAD_E_UNSUPPORTED);

    const long long N = r3d_geti_or(a, "N", 0), K = r3d_geti_or(a, "K", 0);
    const long long N1 = r3d_geti_or(a, "N_odd", N), K1 = r3d_geti_or(a, "K_odd", K);
    const long long parts = r3d_geti_or(a, "parts", 2);
    const long long n_expert = r3d_geti_or(a, "n_expert", 0);
    const long long top_k = r3d_geti_or(a, "top_k", 0);
    const long long group = r3d_geti_or(a, "group", kGroup);
    const long long a_group = r3d_geti_or(a, "a_group", kGroup);
    if (parts != 2 || N != N1 || K != K1 || group != kGroup ||
        n_expert <= 0 || n_expert > 512 || top_k <= 0)
        return R3D_NO(RAD_E_SHAPE);
    if (a_group != kGroup && a_group != 2 * kGroup) return R3D_NO(RAD_E_UNSUPPORTED);
    if (N <= 0 || (N % 256) || K <= 0 || (K % a_group)) return R3D_NO(RAD_E_SHAPE);

    const long long ff = N / 2;
    long long T = 0, Tqs = 0, M = 0, Ms = 0;
    const long long q_ld  = r3d_rows_pitch(Q, ff, &T);
    const long long qs_ld = r3d_rows_pitch(Qs, ff / 128, &Tqs);
    const long long a_ld  = r3d_rows_pitch(Aq, K, &M);
    const long long as_ld = r3d_rows_pitch(As, K / a_group, &Ms);
    if (q_ld < ff || qs_ld < ff / 128 || a_ld < K || as_ld < K / a_group ||
        T <= 0 || Tqs < T || M <= 0 || Ms < M)
        return R3D_NO(RAD_E_STRIDE);
    if ((a_ld & 3) || (q_ld & 3)) return R3D_NO(RAD_E_STRIDE);
    if (!r3d_contig(sorted) || !r3d_contig(off)) return R3D_NO(RAD_E_STRIDE);
    if (r3d_numel(sorted) < T || r3d_numel(off) < n_expert + 1) return R3D_NO(RAD_E_SHAPE);

    R3dMoeCall c{};
    c.a = Aq; c.a_scale = As; c.w = w0; c.w_scale = ws0; c.w_odd = w1; c.w_odd_scale = ws1;
    c.sorted = sorted; c.off = off; c.y = Q;
    c.T = T; c.N = N; c.K = K; c.n_expert = n_expert; c.top_k = top_k;
    R3dMoeTabs tw;
    int rc = r3d_moe_q_tabs(c, RAD_I8, 8, RAD_BF16, 16, N, K / kGroup, &tw);
    if (rc != RAD_OK) return rc;
    for (int i = 0; i < 2; ++i)
        if ((tw.w[i].ld & 15) || (tw.w[i].s0 & 15)) return R3D_NO(RAD_E_STRIDE);

    const dim3 blk(8 * kWave);
    const bool ch = r3d_geti_or(a, "chain", 0) != 0;
    const long long nb = K / kGroup;
    const size_t sk_bytes = (size_t)T * (size_t)N * (size_t)nb * sizeof(float);
    if (T * (ff / 128) <= 32 && nb >= 4 && nb <= 64 &&
        a->scratch && (size_t)a->scratch_bytes >= sk_bytes) {
        const dim3 grid1((unsigned)(ff / 128), (unsigned)T, (unsigned)nb);
        const dim3 grid2((unsigned)(ff / 128), (unsigned)T);
        auto launch_sk = [&](auto tag) {
            using CH = decltype(tag);
            moe_i8a8_gated_sk_kernel<CH><<<grid1, blk, 0, (hipStream_t)s>>>(
                (const int8_t*)r3d_p(Aq), (const float*)r3d_p(As),
                (const int32_t*)r3d_p(sorted), (const int32_t*)r3d_p(off), tw,
                (float*)a->scratch, (int)T, (int)N, (int)K, (int)a_ld, (int)as_ld,
                (int)n_expert, (int)top_k, a_group != kGroup ? 1 : 0);
            moe_i8a8_gated_sk_reduce_kernel<CH><<<grid2, dim3(kWave), 0, (hipStream_t)s>>>(
                (const float*)a->scratch, (int8_t*)r3d_wp(Q), (float*)r3d_wp(Qs),
                (int)N, (int)nb, (int)q_ld, (int)qs_ld);
        };
        if (ch) launch_sk(r4dchain{}); else launch_sk(HaloUnchained{});
    } else if (T <= 512) {
        const dim3 grid((unsigned)(ff / 128), (unsigned)T);
        if (ch) {
            moe_i8a8_gated_dec_kernel<r4dchain><<<grid, blk, 0, (hipStream_t)s>>>(
                (const int8_t*)r3d_p(Aq), (const float*)r3d_p(As),
                (const int32_t*)r3d_p(sorted), (const int32_t*)r3d_p(off), tw,
                (int8_t*)r3d_wp(Q), (float*)r3d_wp(Qs),
                (int)T, (int)N, (int)K, (int)a_ld, (int)as_ld, (int)q_ld, (int)qs_ld,
                (int)n_expert, (int)top_k, a_group != kGroup ? 1 : 0);
        } else {
            moe_i8a8_gated_dec_kernel<HaloUnchained><<<grid, blk, 0, (hipStream_t)s>>>(
                (const int8_t*)r3d_p(Aq), (const float*)r3d_p(As),
                (const int32_t*)r3d_p(sorted), (const int32_t*)r3d_p(off), tw,
                (int8_t*)r3d_wp(Q), (float*)r3d_wp(Qs),
                (int)T, (int)N, (int)K, (int)a_ld, (int)as_ld, (int)q_ld, (int)qs_ld,
                (int)n_expert, (int)top_k, a_group != kGroup ? 1 : 0);
        }
    } else {
        const dim3 grid((unsigned)(ff / 128), (unsigned)((T + 7) / 8));
        if (ch) {
            moe_i8a8_gated_kernel<r4dchain><<<grid, blk, 0, (hipStream_t)s>>>(
                (const int8_t*)r3d_p(Aq), (const float*)r3d_p(As),
                (const int32_t*)r3d_p(sorted), (const int32_t*)r3d_p(off), tw,
                (int8_t*)r3d_wp(Q), (float*)r3d_wp(Qs),
                (int)T, (int)N, (int)K, (int)a_ld, (int)as_ld, (int)q_ld, (int)qs_ld,
                (int)n_expert, (int)top_k, a_group != kGroup ? 1 : 0);
        } else {
            moe_i8a8_gated_kernel<HaloUnchained><<<grid, blk, 0, (hipStream_t)s>>>(
                (const int8_t*)r3d_p(Aq), (const float*)r3d_p(As),
                (const int32_t*)r3d_p(sorted), (const int32_t*)r3d_p(off), tw,
                (int8_t*)r3d_wp(Q), (float*)r3d_wp(Qs),
                (int)T, (int)N, (int)K, (int)a_ld, (int)as_ld, (int)q_ld, (int)qs_ld,
                (int)n_expert, (int)top_k, a_group != kGroup ? 1 : 0);
        }
    }
    return hipGetLastError() == hipSuccess ? RAD_OK : R3D_NO(RAD_E_DEVICE);
}

}  // extern "C"
