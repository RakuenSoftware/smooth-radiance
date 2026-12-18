/* r3dh_qsa_work_bkey_tail_bf16.hip -- fused QSA indexer key-side pass on RDNA3 (gfx11xx).
 *
 * Ported from libr4d/r4d_qsa_work_bkey_tail_bf16.hip. Fuses `qsa_work`, `qsa_block_key`, and
 * bounded `qsa_tail_store` into one launch (`qsa_work_bkey_tail`), eliminating the staging buffer
 * round-trip and two dispatch barriers.
 *
 * Chainable via `r4dchain` at decode and verify heights (`T <= 64`). The body lives in a device
 * helper so no early return can bypass `r3dh_chain_done()`.
 */

#include "r3dh.h"
#include "r3dh_args.h"
#include "r3dh_chain.h"
#include "r3dh_common.h"
#include "r3dh_emit.h"
#include "rad_yarn.h"

#include <hip/hip_runtime.h>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace {

constexpr int kMaxSeq     = 256;
constexpr int kRatio      = 4;
constexpr int kWave       = 32;
constexpr int kWideGroups = 4;
constexpr int kWideMinW   = 16;

template <int NW>
__device__ __forceinline__ float qbt_block_sum(float v, float* lds) {
    v = r3dh_wave_sum(v);
    const int lane = (int)(threadIdx.x & (kWave - 1));
    const int wave = (int)(threadIdx.x >> 5);
    if (lane == 0) lds[wave] = v;
    __syncthreads();
    float s = 0.0f;
#pragma unroll
    for (int w = 0; w < NW; ++w) s += lds[w];
    return s;
}

#define QBT_PARAMS                                                                              \
    const uint16_t* __restrict__ k, const int32_t* __restrict__ pos,                            \
    const int32_t* __restrict__ cu, uint16_t* __restrict__ state,                               \
    const int32_t* __restrict__ sidx, const int32_t* __restrict__ bt,                           \
    const void* __restrict__ w_norm, const int32_t* __restrict__ rope,                          \
    int32_t* __restrict__ page, int32_t* __restrict__ bpos, int32_t* __restrict__ nc,           \
    uint16_t* __restrict__ cache, int T, int ring, int seqs, int slots, int W, int rd,          \
    float eps, float wadd, float theta, float rdiv, int mode_id, int sec0, int sec1, int sec2,  \
    RadYarn yarn, int k_ld, int s_slot, int s_row, int sidx_ld, int bt_ld, int bstep,           \
    int rplane, long cache_pitch, int pages

template <int N, int GPW, bool WF32>
__device__ __forceinline__ void qsa_work_bkey_tail_body(QBT_PARAMS) {
    __shared__ float   ym[N];
    __shared__ float   rds[N / kWave];
    __shared__ int32_t ps[GPW][3];
    __shared__ int32_t pw[GPW];
    __shared__ int32_t gs[GPW];
    __shared__ int32_t gp[GPW];
    __shared__ int32_t gt[GPW];
    __shared__ int32_t gq[GPW];
    __shared__ int     closed;

    const int  c        = (int)threadIdx.x;
    const int  g0       = (int)blockIdx.x * GPW;
    const bool has_rope = (rope != nullptr);

    /* 1. Tail store for every sequence within the alias-free bound (t1 - t0 <= ring - ratio + 1). */
    for (int t = (int)blockIdx.x; t < T; t += (int)gridDim.x) {
        int s = -1;
        for (int i = 0; i < seqs && i < kMaxSeq; ++i) {
            if (t >= cu[i] && t < cu[i + 1]) { s = i; break; }
        }
        if (s < 0) continue;
        const int t0 = cu[s], t1 = cu[s + 1];
        if (t1 - t0 > ring - kRatio + 1) continue;
        if (t < t1 - ring) continue;
        const int sl = sidx[(size_t)s * sidx_ld];
        if (sl < 0 || sl >= slots) continue;
        const size_t src_off = (size_t)t * k_ld;
        const size_t dst_off = (size_t)sl * s_slot + (size_t)(pos[t] % ring) * s_row;
        state[dst_off + c] = k[src_off + c];
    }

    /* 2. Work list resolution (thread 0), publishing page, bpos, and nc. */
    if (c == 0) {
        int run = 0;
        const int wend = W < g0 + GPW ? W : g0 + GPW;
        const int ncomp = has_rope ? 3 : 1;
        for (int w = g0; w < wend; ++w) {
            page[w] = -1;
            for (int j = 0; j < ncomp; ++j) bpos[(size_t)w * bstep + j] = 0;
        }
        for (int i = g0; i < seqs && i < kMaxSeq && i < wend; ++i)
            nc[i] = cu[i + 1] > cu[i] ? (pos[cu[i + 1] - 1] + 1) / kRatio : 0;
#pragma unroll
        for (int g = 0; g < GPW; ++g) {
            pw[g] = -1;
            gs[g] = -1;
            gp[g] = 0;
            gt[g] = 0;
            gq[g] = 0;
            ps[g][0] = 0;
            ps[g][1] = 0;
            ps[g][2] = 0;
        }
        int any = 0;
        for (int i = 0; i < seqs && i < kMaxSeq; ++i) {
            const int t0 = cu[i], t1 = cu[i + 1];
            if (t1 <= t0) continue;
            const int p0 = pos[t0], p1 = pos[t1 - 1];
            const int lo = p0 / kRatio;
            const int hi = (p1 + 1) / kRatio - 1;
            for (int b = lo; b <= hi; ++b) {
                const int w = run + (b - lo);
                if (w < g0) continue;
                if (w >= g0 + GPW) break;
                const int g = w - g0;
                const int first = b * kRatio;
                const int sl = sidx[(size_t)i * sidx_ld];
                pw[g] = sl < 0 ? -1 : bt[(size_t)i * bt_ld + b];
                any |= (pw[g] >= 0 && pw[g] < pages);
                gs[g] = sl;
                const int from = p0 - first;
                gp[g] = from > 0 ? (from < kRatio ? from : kRatio) : 0;
                gt[g] = t0 + first - p0;
                gq[g] = first % ring;
                if (has_rope) {
                    for (int j = 0; j < 3; ++j) {
                        ps[g][j] = first >= p0
                            ? rope[(size_t)j * rplane + t0 + (first - p0)]
                            : first + (rope[t0] - p0);
                    }
                } else {
                    ps[g][0] = first;
                    ps[g][1] = first;
                    ps[g][2] = first;
                }
                page[w] = pw[g];
                for (int j = 0; j < ncomp; ++j) bpos[(size_t)w * bstep + j] = ps[g][j];
            }
            run += hi >= lo ? hi - lo + 1 : 0;
        }
        closed = any;
    }
    __syncthreads();
    if (!closed) return;

    /* 3. Mean pool (f32 -> bf16) + RMSNorm (w + wadd, kept in f32) + rotation -> bf16 cache. */
    const float gain = (WF32 ? ((const float*)w_norm)[c]
                             : bf16_to_f32(((const uint16_t*)w_norm)[c])) + wadd;
    const int half = rd >> 1;
    const int pair = c < half ? c : (c - half);
    float inv_freq = 0.0f;
    int   comp     = 0;
    if (c < rd) {
        inv_freq = 1.0f / powf(theta, (float)(2 * pair) / (float)rd);
        inv_freq = yarn.frequency(inv_freq, pair);
        if (has_rope) {
            if (mode_id == 3) {
                if (pair % 3 == 1 && pair < 3 * sec1) comp = 1;
                else if (pair % 3 == 2 && pair < 3 * sec2) comp = 2;
            } else if (mode_id == 2) {
                comp = pair < sec0 ? 0 : (pair < sec0 + sec1 ? 1 : 2);
            }
        }
    }

#pragma unroll
    for (int g = 0; g < GPW; ++g) {
        const int w_idx = g0 + g;
        const int pg    = pw[g];
        if (w_idx >= W || pg < 0 || pg >= pages) continue;

        float sum = 0.0f;
#pragma unroll
        for (int r = 0; r < kRatio; ++r) {
            const uint16_t* src_p = nullptr;
            if (gs[g] >= 0) {
                src_p = r >= gp[g]
                    ? k + (size_t)(gt[g] + r) * k_ld
                    : state + (size_t)gs[g] * s_slot + (size_t)((gq[g] + r) % ring) * s_row;
            }
            sum += src_p ? bf16_to_f32(src_p[c]) : 0.0f;
        }
        const float mean = bf16_to_f32(f32_to_bf16(sum * (1.0f / (float)kRatio)));

        const float ss      = qbt_block_sum<N / kWave>(mean * mean, rds);
        const float inv_rms = rsqrtf(ss / (float)N + eps);
        const float normed  = mean * inv_rms * gain;
        ym[c] = normed;
        __syncthreads();

        uint16_t out_h;
        if (c < rd) {
            const float ang = ((float)ps[g][comp] / rdiv) * inv_freq;
            float sn, cs;
            sincosf(ang, &sn, &cs);
            if (yarn.factor != 0.0f) { cs *= yarn.magnitude; sn *= yarn.magnitude; }
            const float x0 = ym[pair];
            const float x1 = ym[pair + half];
            const float rv = c < half ? (x0 * cs - x1 * sn) : (x0 * sn + x1 * cs);
            out_h = f32_to_bf16(rv);
        } else {
            out_h = f32_to_bf16(normed);
        }
        cache[(size_t)pg * cache_pitch + c] = out_h;
        if constexpr (GPW > 1) __syncthreads();
    }
}

template <int N, int GPW, bool WF32, class CH>
__global__ __launch_bounds__(N) void qsa_work_bkey_tail_kernel(QBT_PARAMS) {
    if constexpr (CH::on) r3dh_chain_wait();
    qsa_work_bkey_tail_body<N, GPW, WF32>(
        k, pos, cu, state, sidx, bt, w_norm, rope, page, bpos, nc, cache,
        T, ring, seqs, slots, W, rd, eps, wadd, theta, rdiv, mode_id, sec0, sec1, sec2, yarn,
        k_ld, s_slot, s_row, sidx_ld, bt_ld, bstep, rplane, cache_pitch, pages);
    if constexpr (CH::on) r3dh_chain_done();
}
#undef QBT_PARAMS

}  /* namespace */

/* ============================================================ ABI entry point */

enum {
    QBT_K = 0, QBT_POS, QBT_CU, QBT_STATE, QBT_SIDX, QBT_BT, QBT_W,
    QBT_ROPE, QBT_PAGE, QBT_BPOS, QBT_NC, QBT_CACHE
};

extern "C" int r3d_rad_qsa_work_bkey_tail(const RadArgs* a, RadStream stream) {
    if (!a) return R3DH_NO(RAD_E_INVAL);
    const char* dtype = r3dh_gets(a, "dtype");
    if (dtype && std::strcmp(dtype, "bf16") != 0) return R3DH_NO(RAD_E_DTYPE);

    const RadTensor* k  = r3dh_opt(a, QBT_K);
    const RadTensor* po = r3dh_opt(a, QBT_POS);
    const RadTensor* cu = r3dh_opt(a, QBT_CU);
    const RadTensor* tl = r3dh_opt(a, QBT_STATE);
    const RadTensor* sx = r3dh_opt(a, QBT_SIDX);
    const RadTensor* bt = r3dh_opt(a, QBT_BT);
    const RadTensor* wn = r3dh_opt(a, QBT_W);
    const RadTensor* rp = r3dh_opt(a, QBT_ROPE);
    const RadTensor* pg = r3dh_opt(a, QBT_PAGE);
    const RadTensor* bp = r3dh_opt(a, QBT_BPOS);
    const RadTensor* nc = r3dh_opt(a, QBT_NC);
    const RadTensor* ca = r3dh_opt(a, QBT_CACHE);
    if (!k || !po || !cu || !tl || !sx || !bt || !wn || !pg || !bp || !nc || !ca)
        return R3DH_NO(RAD_E_INVAL);

    if (k->rank != 2 || bt->rank != 2) return R3DH_NO(RAD_E_SHAPE);
    if (tl->rank != 4 || tl->shape[1] != 1) return R3DH_NO(RAD_E_SHAPE);
    if (tl->stride[3] != 1) return R3DH_NO(RAD_E_STRIDE);

    const long long n     = r3dh_geti_or(a, "n", 0);
    const long long ratio = r3dh_geti_or(a, "ratio", 0);
    const long long ring  = r3dh_geti_or(a, "ring", 0);
    const long long rd    = r3dh_geti_or(a, "rotary_dim", 0);
    if ((n != 128 && n != 256) || ratio != kRatio || ring < ratio ||
        rd < 0 || rd > n || (rd & 1) != 0)
        return R3DH_NO(RAD_E_SHAPE);

    const float eps    = (float)r3dh_getf(a, "eps", 1e-6);
    const float wadd   = (float)r3dh_getf(a, "wadd", 1.0);
    const float theta  = (float)r3dh_getf(a, "theta", 10000.0);
    const float rscale = (float)r3dh_getf(a, "scale", 1.0);
    if (!(eps >= 0.0f) || !std::isfinite(eps) || !std::isfinite(wadd) ||
        !(theta > 1.0f) || !std::isfinite(theta) || !std::isfinite(rscale) || rscale < 0.0f)
        return R3DH_NO(RAD_E_INVAL);
    const float rdiv = rscale != 0.0f ? rscale : 1.0f;

    const RadYarn yarn = rad_yarn_args(a);
    if (!rad_yarn_valid(yarn) ||
        (yarn.factor != 0.0f && (rd <= 0 || rscale != 1.0f)))
        return R3DH_NO(RAD_E_INVAL);

    const char* mode = r3dh_gets(a, "mode");
    int mode_id = 0;
    long sec0 = 0, sec1 = 0, sec2 = 0;
    if (!mode || std::strcmp(mode, "neox") == 0) {
        mode_id = 0;
    } else if (std::strcmp(mode, "mrope") == 0) {
        mode_id = 2;
    } else if (std::strcmp(mode, "imrope") == 0) {
        mode_id = 3;
    } else {
        return R3DH_NO(RAD_E_INVAL);
    }
    if ((mode_id == 2 || mode_id == 3) && rd > 0) {
        const char* s = r3dh_gets(a, "sections");
        if (!s || std::sscanf(s, "%ld %ld %ld", &sec0, &sec1, &sec2) != 3 ||
            sec0 < 0 || sec1 < 0 || sec2 < 0 || sec0 + sec1 + sec2 != rd / 2)
            return R3DH_NO(RAD_E_SHAPE);
    }

    if (k->dtype != RAD_BF16 || tl->dtype != RAD_BF16 || ca->dtype != RAD_BF16)
        return R3DH_NO(RAD_E_DTYPE);
    if (wn->dtype != RAD_F32 && wn->dtype != RAD_BF16) return R3DH_NO(RAD_E_DTYPE);
    if (po->dtype != RAD_I32 || cu->dtype != RAD_I32 || sx->dtype != RAD_I32 ||
        bt->dtype != RAD_I32 || pg->dtype != RAD_I32 || bp->dtype != RAD_I32 ||
        nc->dtype != RAD_I32)
        return R3DH_NO(RAD_E_DTYPE);

    if (!r3dh_contig(po) || !r3dh_contig(cu) || !r3dh_contig(nc) || !r3dh_contig(tl) ||
        !r3dh_contig(wn))
        return R3DH_NO(RAD_E_STRIDE);

    const long long T    = k->shape[0];
    const long long seqs = r3dh_numel(cu) - 1;
    if (seqs < 1 || seqs > kMaxSeq || T < 1 || r3dh_numel(po) < T) return R3DH_NO(RAD_E_SHAPE);
    if (k->shape[1] != n || tl->shape[2] < ring || tl->shape[3] != n) return R3DH_NO(RAD_E_SHAPE);
    if (bt->shape[0] < seqs || r3dh_numel(nc) < seqs) return R3DH_NO(RAD_E_SHAPE);
    if (wn->rank != 1 || wn->shape[0] != n) return R3DH_NO(RAD_E_SHAPE);

    const long long sxp = sx->rank >= 2 ? r3dh_row_pitch(sx) : 1;
    if (sxp < 1 || r3dh_dim(sx, 0) < seqs) return R3DH_NO(RAD_E_SHAPE);

    const long long W = r3dh_numel(pg);
    if (W < 1 || W > (1LL << 30) || pg->rank != 1 || pg->stride[0] != 1) return R3DH_NO(RAD_E_SHAPE);
    if (W < seqs) return R3DH_NO(RAD_E_SHAPE);

    const bool has_rope = (rp != nullptr);
    if (has_rope) {
        if (rp->rank != 2 || rp->shape[0] < 3 || rp->shape[1] < T || !r3dh_contig(rp) ||
            rp->dtype != RAD_I32)
            return R3DH_NO(RAD_E_SHAPE);
    }

    long long bstep = 1;
    if (bp->rank == 2) {
        if (bp->shape[0] < W || bp->stride[1] != 1 || bp->stride[0] < bp->shape[1] ||
            (has_rope && bp->shape[1] < 3) || (!has_rope && bp->shape[1] < 1))
            return R3DH_NO(RAD_E_SHAPE);
        bstep = bp->stride[0];
    } else if (has_rope || bp->rank != 1 || bp->stride[0] != 1 || bp->shape[0] < W) {
        return R3DH_NO(RAD_E_SHAPE);
    }

    if (ca->rank < 2 || ca->shape[0] < 1 || r3dh_numel(ca) / ca->shape[0] != n)
        return R3DH_NO(RAD_E_SHAPE);
    const long long cache_pitch = r3dh_row_pitch(ca);
    if (cache_pitch < n) return R3DH_NO(RAD_E_STRIDE);
    const long long pages = ca->shape[0];

    const long long kp = r3dh_row_pitch(k), btp = r3dh_row_pitch(bt);
    if (kp < n || btp < 1) return R3DH_NO(RAD_E_STRIDE);

    const bool wf32  = wn->dtype == RAD_F32;
    const bool wide  = W >= kWideMinW;
    const int  gpw   = wide ? kWideGroups : 1;
    const unsigned grid = (unsigned)((W + gpw - 1) / gpw);
    const bool chain = r3dh_geti_or(a, "chain", 0) != 0 && T <= 64;

#define R3DH_QBT_EMIT(N_, G_, WF_, CH_)                                                         \
    R3DH_EMIT(stream, (qsa_work_bkey_tail_kernel<N_, G_, WF_, CH_>), dim3(grid), dim3(N_), 0,   \
              (const uint16_t*)r3dh_p(k), (const int32_t*)r3dh_p(po), (const int32_t*)r3dh_p(cu), \
              (uint16_t*)r3dh_wp(tl), (const int32_t*)r3dh_p(sx), (const int32_t*)r3dh_p(bt),   \
              r3dh_p(wn), (const int32_t*)r3dh_p(rp), (int32_t*)r3dh_wp(pg), (int32_t*)r3dh_wp(bp), \
              (int32_t*)r3dh_wp(nc), (uint16_t*)r3dh_wp(ca), (int)T, (int)ring, (int)seqs,      \
              (int)tl->shape[0], (int)W, (int)rd, eps, wadd, theta, rdiv, mode_id,              \
              (int)sec0, (int)sec1, (int)sec2, yarn, (int)kp, (int)tl->stride[0],               \
              (int)tl->stride[2], (int)sxp, (int)btp, (int)bstep,                               \
              rp ? (int)rp->shape[1] : 0, (long)cache_pitch, (int)pages)
#define R3DH_QBT_CH(N_, G_, WF_)                                                                \
    (chain ? R3DH_QBT_EMIT(N_, G_, WF_, r4dchain) : R3DH_QBT_EMIT(N_, G_, WF_, HaloUnchained))
#define R3DH_QBT_WF(N_, G_) (wf32 ? R3DH_QBT_CH(N_, G_, true) : R3DH_QBT_CH(N_, G_, false))
#define R3DH_QBT_N(N_)      (wide ? R3DH_QBT_WF(N_, kWideGroups) : R3DH_QBT_WF(N_, 1))

    return n == 128 ? R3DH_QBT_N(128) : R3DH_QBT_N(256);
#undef R3DH_QBT_N
#undef R3DH_QBT_WF
#undef R3DH_QBT_CH
#undef R3DH_QBT_EMIT
}
