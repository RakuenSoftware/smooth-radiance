/* gen_qsa_score.hip -- the QSA indexer's block score on any AMD GPU (qsa_score).
 *
 *   score[m][b] = ( sum over heads h of relu( q[m][h] . bk[bt[seq(m)][b]] ) ) / sqrt(n)
 *
 * for b below min(nc[seq], the table's width, the score plane's width); a negative page id scores
 * -inf, and rows no sequence of `cu` holds are not written (libref/ref_qsa.cpp). A page id at or
 * past the key store's end also scores -inf rather than reading outside it.
 *
 * One 32-lane group a block: the row's queries sit in LDS for the workgroup, each lane reads its
 * n/32 of the block key once for all heads, and a head's dot is one 32-lane reduction. The groups
 * of a workgroup take consecutive blocks of one query row, and the grid strides over the rest, so
 * a long history is not one workgroup a block. Nothing depends on the hardware wave width: the
 * reductions are gen_wave_sum32's xor steps inside a 32-lane group.
 */
#include "gen_plugin.h"
#include "gen_common.h"

#include <cmath>
#include <cstdint>

namespace {

constexpr int kThr = 256;
constexpr int kGroups = kThr / 32;
constexpr int kMaxH = 8;
constexpr int kMaxGridX = 128;

struct ScoreP {
    const uint16_t* q; long q_rs;
    const uint16_t* bk; long bk_rs; long pages;
    const int32_t* bt; long bt_rs, bt_cs;
    const int32_t* cu; int n_seq;
    const int32_t* nc; long nc_s;
    float* o; long o_rs, o_cs;
    long M, nb;
    int heads;
    float rn;
};

template <int V>
__global__ __launch_bounds__(kThr) void qsa_score_kernel(ScoreP P) {
    __shared__ float qs[kMaxH * 256];
    const long m = blockIdx.y;
    const int lane = threadIdx.x & 31, grp = threadIdx.x >> 5;
    /* The sequence holding row m: cu is ascending, so the last start at or below m. Uniform
     * across the workgroup, so the exit is before the barrier for every thread or none. */
    if (m < P.cu[0] || m >= P.cu[P.n_seq]) return;
    int lo = 0, hi = P.n_seq;              /* invariant: cu[lo] <= m, answer in [lo, hi) */
    while (hi - lo > 1) {
        const int mid = (lo + hi) >> 1;
        if (P.cu[mid] <= m) lo = mid; else hi = mid;
    }
    const int s = lo;
    long nbs = P.nc[s * P.nc_s];
    if (nbs > P.nb) nbs = P.nb;
    if (nbs <= 0) return;

    /* The row's queries, every head, in LDS: lane l of a group reads element v * 32 + l. */
    const uint16_t* qr = P.q + m * P.q_rs;
    for (int i = threadIdx.x; i < P.heads * V * 32; i += kThr) qs[i] = gen_bf2f(qr[i]);
    __syncthreads();

    const long stride = (long)gridDim.x * kGroups;
    for (long b = (long)blockIdx.x * kGroups + grp; b < nbs; b += stride) {
        const long pg = P.bt[s * P.bt_rs + b * P.bt_cs];
        float* out = P.o + m * P.o_rs + b * P.o_cs;
        if (pg < 0 || pg >= P.pages) {
            if (lane == 0) *out = -INFINITY;
            continue;
        }
        const uint16_t* kr = P.bk + pg * P.bk_rs;
        float kv[V];
#pragma unroll
        for (int v = 0; v < V; ++v) kv[v] = gen_bf2f(kr[v * 32 + lane]);
        float sum = 0.0f;
        for (int h = 0; h < P.heads; ++h) {
            const float* qh = qs + h * (V * 32);
            float d = 0.0f;
#pragma unroll
            for (int v = 0; v < V; ++v) d = __fadd_rn(d, __fmul_rn(qh[v * 32 + lane], kv[v]));
            d = gen_wave_sum32(d);
            sum = __fadd_rn(sum, fmaxf(d, 0.0f));
        }
        if (lane == 0) *out = __fdiv_rn(sum, P.rn);
    }
}

/* 32-query x 32-key-block LDS-tiled long-prompt QSA scorer (Strata qsa_select.cu pattern).
 * 256 threads = 32 queries x 8 lanes/query. Each block stages 32 key blocks as BF16 in LDS
 * (at most 32 * 128 * 2 = 8 KiB), giving 32x HBM key-block bandwidth reuse over single-query CTAs.
 * Handles multi-sequence batches safely: when all 32 queries belong to the same sequence (common
 * during long-prompt prefill), key blocks are fetched once per tile; straddling boundary tiles
 * fall back cleanly to per-query sequence lookup. */
template <int V>
__global__ __launch_bounds__(kThr) void qsa_score_tiled32_kernel(ScoreP P) {
    constexpr int kN = V * 32;            /* 32, 64, 96, or 128 */
    constexpr int kPerLane = V * 4;       /* elements per lane across 8 lanes */
    constexpr int kQTile = 32;
    constexpr int kKTile = 32;

    __shared__ uint16_t ks[kKTile][kN];
    __shared__ uint8_t  kvalid[kKTile];

    const int tid = (int)threadIdx.x;
    const int q_local = tid >> 3;         /* 0..31 */
    const int sublane = tid & 7;          /* 0..7 */
    const long m0 = (long)blockIdx.y * kQTile;
    const long m = m0 + q_local;
    const bool q_in = (m < P.M && m >= P.cu[0] && m < P.cu[P.n_seq]);

    /* Determine sequence index for m0 and m_last (uniform across CTA). */
    auto find_seq = [&](long row) -> int {
        if (row < P.cu[0] || row >= P.cu[P.n_seq]) return -1;
        int lo = 0, hi = P.n_seq;
        while (hi - lo > 1) {
            const int mid = (lo + hi) >> 1;
            if (P.cu[mid] <= row) lo = mid; else hi = mid;
        }
        return lo;
    };

    const long m_last = (m0 + kQTile - 1 < P.M) ? (m0 + kQTile - 1) : (P.M - 1);
    const int s_first = find_seq(m0);
    const int s_last  = find_seq(m_last);
    const bool uniform_seq = (s_first >= 0 && s_first == s_last);

    if (!uniform_seq) {
        /* Rare tile straddling a sequence boundary: run per-query lookup directly. */
        if (!q_in) return;
        const int s = find_seq(m);
        if (s < 0) return;
        long nbs = P.nc[s * P.nc_s];
        if (nbs > P.nb) nbs = P.nb;
        if (nbs <= 0) return;
        float qreg[4][kPerLane];
        const uint16_t* qr = P.q + m * P.q_rs;
        for (int h = 0; h < P.heads; ++h) {
#pragma unroll
            for (int v = 0; v < kPerLane; ++v)
                qreg[h][v] = gen_bf2f(qr[h * kN + v * 8 + sublane]);
        }
        const long b_stride = (long)gridDim.x * kKTile;
        for (long b0 = (long)blockIdx.x * kKTile; b0 < nbs; b0 += b_stride) {
            const long b_end = (b0 + kKTile < nbs) ? (b0 + kKTile) : nbs;
            for (long b = b0; b < b_end; ++b) {
                const long pg = P.bt[s * P.bt_rs + b * P.bt_cs];
                float* out = P.o + m * P.o_rs + b * P.o_cs;
                if (pg < 0 || pg >= P.pages) {
                    if (sublane == 0) *out = -INFINITY;
                    continue;
                }
                const uint16_t* kr = P.bk + pg * P.bk_rs;
                float kv[kPerLane];
#pragma unroll
                for (int v = 0; v < kPerLane; ++v) kv[v] = gen_bf2f(kr[v * 8 + sublane]);
                float sum = 0.0f;
                for (int h = 0; h < P.heads; ++h) {
                    float d = 0.0f;
#pragma unroll
                    for (int v = 0; v < kPerLane; ++v)
                        d = __fadd_rn(d, __fmul_rn(qreg[h][v], kv[v]));
                    d = __fadd_rn(d, __shfl_xor(d, 4, 32));
                    d = __fadd_rn(d, __shfl_xor(d, 2, 32));
                    d = __fadd_rn(d, __shfl_xor(d, 1, 32));
                    sum = __fadd_rn(sum, fmaxf(d, 0.0f));
                }
                if (sublane == 0) *out = __fdiv_rn(sum, P.rn);
            }
        }
        return;
    }

    const int s = s_first;
    long nbs = P.nc[s * P.nc_s];
    if (nbs > P.nb) nbs = P.nb;
    if (nbs <= 0) return;

    /* Load all heads of this query's 8-lane slice into registers once. */
    float qreg[4][kPerLane];
    if (q_in) {
        const uint16_t* qr = P.q + m * P.q_rs;
        for (int h = 0; h < P.heads; ++h) {
#pragma unroll
            for (int v = 0; v < kPerLane; ++v)
                qreg[h][v] = gen_bf2f(qr[h * kN + v * 8 + sublane]);
        }
    }

    const long b_stride = (long)gridDim.x * kKTile;
    for (long b0 = (long)blockIdx.x * kKTile; b0 < nbs; b0 += b_stride) {
        const int tile_k = (int)((nbs - b0 < kKTile) ? (nbs - b0) : kKTile);
        /* Cooperatively stage tile_k key blocks into LDS (all 256 threads). */
        if (tid < kKTile) {
            if (tid < tile_k) {
                const long pg = P.bt[s * P.bt_rs + (b0 + tid) * P.bt_cs];
                kvalid[tid] = (pg >= 0 && pg < P.pages) ? 1u : 0u;
            } else {
                kvalid[tid] = 0u;
            }
        }
        __syncthreads();

        for (int idx = tid; idx < tile_k * kN; idx += kThr) {
            const int kb = idx / kN;
            const int kc = idx - kb * kN;
            if (kvalid[kb]) {
                const long pg = P.bt[s * P.bt_rs + (b0 + kb) * P.bt_cs];
                ks[kb][kc] = P.bk[pg * P.bk_rs + kc];
            }
        }
        __syncthreads();

        if (q_in) {
            for (int kb = 0; kb < tile_k; ++kb) {
                float* out = P.o + m * P.o_rs + (b0 + kb) * P.o_cs;
                if (!kvalid[kb]) {
                    if (sublane == 0) *out = -INFINITY;
                    continue;
                }
                float kv[kPerLane];
#pragma unroll
                for (int v = 0; v < kPerLane; ++v)
                    kv[v] = gen_bf2f(ks[kb][v * 8 + sublane]);
                float sum = 0.0f;
                for (int h = 0; h < P.heads; ++h) {
                    float d = 0.0f;
#pragma unroll
                    for (int v = 0; v < kPerLane; ++v)
                        d = __fadd_rn(d, __fmul_rn(qreg[h][v], kv[v]));
                    d = __fadd_rn(d, __shfl_xor(d, 4, 32));
                    d = __fadd_rn(d, __shfl_xor(d, 2, 32));
                    d = __fadd_rn(d, __shfl_xor(d, 1, 32));
                    sum = __fadd_rn(sum, fmaxf(d, 0.0f));
                }
                if (sublane == 0) *out = __fdiv_rn(sum, P.rn);
            }
        }
        __syncthreads();
    }
}

bool rows_dense(const RadTensor* t) {
    long long acc = 1;
    for (int i = (int)t->rank - 1; i >= 1; --i) {
        if (t->shape[i] != 1 && t->stride[i] != acc) return false;
        acc *= t->shape[i];
    }
    return true;
}

}  // namespace

extern "C" int gen_rad_qsa_score(const RadArgs* a, RadStream stream) {
    if (a->n_t < 6) return GEN_NO(RAD_E_INVAL);
    const RadTensor *q = &a->t[0], *bk = &a->t[1], *bt = &a->t[2], *cu = &a->t[3];
    const RadTensor *nc = &a->t[4], *o = &a->t[5];
    for (int i = 0; i < 6; ++i)
        if (!a->t[i].data) return GEN_NO(RAD_E_INVAL);
    const long long n = gen_geti_or(a, "n", 0), heads = gen_geti_or(a, "heads", 0);
    if (n <= 0 || n % 32 || n > 256 || heads <= 0 || heads > kMaxH) return GEN_NO(RAD_E_SHAPE);
    if (q->dtype != RAD_BF16 || bk->dtype != RAD_BF16 || o->dtype != RAD_F32 ||
        bt->dtype != RAD_I32 || cu->dtype != RAD_I32 || nc->dtype != RAD_I32)
        return GEN_NO(RAD_E_DTYPE);
    if (bt->rank != 2 || o->rank != 2 || bk->rank < 2) return GEN_NO(RAD_E_SHAPE);
    const long long M = o->shape[0];
    const long long nb = bt->shape[1] < o->shape[1] ? bt->shape[1] : o->shape[1];
    const long long n_seq = gen_numel(cu) - 1, pages = bk->shape[0];
    if (M <= 0 || nb <= 0 || n_seq <= 0 || pages <= 0) return GEN_NO(RAD_E_SHAPE);
    if (bt->shape[0] < n_seq || gen_numel(nc) < n_seq || gen_numel(bk) / pages != n)
        return GEN_NO(RAD_E_SHAPE);
    if (!rows_dense(bk) || !gen_contig(cu)) return GEN_NO(RAD_E_STRIDE);
    long long qrows = 0;
    const long long q_rs = gen_rows_pitch(q, heads * n, &qrows);
    if (q_rs < 0 || qrows < M) return GEN_NO(RAD_E_STRIDE);
    if (M > 65535 || n_seq > 0x7fffffffLL) return GEN_NO(RAD_E_SHAPE);

    ScoreP P{};
    P.q = (const uint16_t*)q->data; P.q_rs = (long)q_rs;
    P.bk = (const uint16_t*)bk->data; P.bk_rs = (long)bk->stride[0]; P.pages = (long)pages;
    P.bt = (const int32_t*)bt->data; P.bt_rs = (long)bt->stride[0]; P.bt_cs = (long)bt->stride[1];
    P.cu = (const int32_t*)cu->data; P.n_seq = (int)n_seq;
    P.nc = (const int32_t*)nc->data; P.nc_s = nc->rank >= 1 ? (long)nc->stride[nc->rank - 1] : 1;
    P.o = (float*)o->data; P.o_rs = (long)o->stride[0]; P.o_cs = (long)o->stride[1];
    P.M = (long)M; P.nb = (long)nb; P.heads = (int)heads;
    P.rn = std::sqrt((float)n);

    hipStream_t st = (hipStream_t)stream;
    /* Long-prompt tiled path: 32x key-block LDS reuse when M >= 32, nb >= 64, heads <= 4, n <= 128. */
    if (M >= 32 && nb >= 64 && heads <= 4 && n <= 128) {
        long long gx = (nb + 31) / 32;
        if (gx > kMaxGridX) gx = kMaxGridX;
        const dim3 grid((unsigned)gx, (unsigned)((M + 31) / 32));
        switch (n / 32) {
            case 1: GEN_KLAUNCH(GEN_KNAME(qsa_score_tiled32_kernel<1>), grid, dim3(kThr), st, P); break;
            case 2: GEN_KLAUNCH(GEN_KNAME(qsa_score_tiled32_kernel<2>), grid, dim3(kThr), st, P); break;
            case 3: GEN_KLAUNCH(GEN_KNAME(qsa_score_tiled32_kernel<3>), grid, dim3(kThr), st, P); break;
            default: GEN_KLAUNCH(GEN_KNAME(qsa_score_tiled32_kernel<4>), grid, dim3(kThr), st, P); break;
        }
        return hipGetLastError() == hipSuccess ? RAD_OK : GEN_NO(RAD_E_DEVICE);
    }

    long long gx = (nb + kGroups - 1) / kGroups;
    if (gx > kMaxGridX) gx = kMaxGridX;
    const dim3 grid((unsigned)gx, (unsigned)M);
    switch (n / 32) {
        case 1: GEN_KLAUNCH(GEN_KNAME(qsa_score_kernel<1>), grid, dim3(kThr), st, P); break;
        case 2: GEN_KLAUNCH(GEN_KNAME(qsa_score_kernel<2>), grid, dim3(kThr), st, P); break;
        case 3: GEN_KLAUNCH(GEN_KNAME(qsa_score_kernel<3>), grid, dim3(kThr), st, P); break;
        case 4: GEN_KLAUNCH(GEN_KNAME(qsa_score_kernel<4>), grid, dim3(kThr), st, P); break;
        case 5: GEN_KLAUNCH(GEN_KNAME(qsa_score_kernel<5>), grid, dim3(kThr), st, P); break;
        case 6: GEN_KLAUNCH(GEN_KNAME(qsa_score_kernel<6>), grid, dim3(kThr), st, P); break;
        case 7: GEN_KLAUNCH(GEN_KNAME(qsa_score_kernel<7>), grid, dim3(kThr), st, P); break;
        default: GEN_KLAUNCH(GEN_KNAME(qsa_score_kernel<8>), grid, dim3(kThr), st, P); break;
    }
    return hipGetLastError() == hipSuccess ? RAD_OK : GEN_NO(RAD_E_DEVICE);
}
