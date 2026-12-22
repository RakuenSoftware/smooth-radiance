/* Derived from libr4d/r4d_qsa_score_bf16.hip by the libr2d rename transform (2026-10-26),
 * then ported to gfx1151; see libr2d/README.md. */
// The QSA indexer's block score: how much one query wants each compressed block of key history.
//
//   score[m][b] = ( sum over heads h of relu( q[m][h] . bk[bt[seq(m)][b]] ) ) / sqrt(n)
//
// The top budget/ratio scores per query select the blocks attention reads (docs/QSA.md;
// r2d_qsa_block_key_bf16.hip builds `bk`).
//
// The relu is per (block, head), then summed over heads, as in the reference
// (`relu(scores).sum(dim=-1)`); summing first would let one head's negative cancel another's
// positive and still rank plausibly.
//
// `bt` holds page ids, not block indices: the attention KV group is paged at `ratio` tokens, so a
// compress block is a page, block keys are stored per page, and the sequence's attention block
// table is the list scored. The top-k is then directly the block table attention reads.
//
// An absent entry scores -inf, not zero: tables are padded, and a real score can be zero.
//
// Returns a RAD status rather than throwing, for the reason given in r2d_gemm_fp8a8.hip.

#include "r2d.h"
#include "r2d_args.h"
#include "r2d_emit.h"
#include "r2d_common.h"
#include "r2d_chain.h"
#include "r2d_gdn_wmma.h"

#include <hip/hip_runtime.h>
#include <hip/hip_bf16.h>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <algorithm>

namespace {

constexpr int kWave    = 32;
constexpr int kThreads = 256;
constexpr int kWaves   = kThreads / kWave;
constexpr int kMaxH    = 8;               // indexer query heads; 4 on this model
constexpr int kMaxVPL  = 8;               // n / kWave, so n <= 256
// Scalar form: one wave per block, and a workgroup covers a tile of queries, so the key history
// (the only real traffic) is read once per tile instead of once per query row.
//
// kQT = 4 matches a decode row group (1 + n_spec rows at depth 3), so tiles usually align with
// sequences; a tile straddling two sequences is processed per part, reading the keys once per
// part. The tile lives in registers (see the scoring loop).
constexpr int kBPW     = 4;               // blocks a WAVE; a workgroup owns kWaves * kBPW = 32
constexpr int kQT      = 4;               // query rows a workgroup, and the grid's third axis

/* The scoring loop spells out r2d_wave_sum's five butterfly steps so they can be hoisted out of
 * the head loop (see there); same lanes, order and bits. */

// `m` is a query row, not a sequence: a prefill chunk has many queries over one history, each
// selecting its own set (docs/QSA.md, "Per-query selection"). A query finds its sequence's block-table row by
// scanning `cu`.
//
// A lane owns n / 32 consecutive dims of the query heads and the block key, so a head's dot is one
// wave reduction and each block key is read once for all heads and all kQT queries.
//
// `nc` (complete blocks per sequence) bounds the block loop; nb is a declared width sized for
// max_ctx and would mostly score padding. nc is an upper bound for every query in the chunk;
// qsa_select applies the exact per-query bound from `pos`.
template <int VPL, int HEADS>
__global__ __launch_bounds__(kThreads) void qsa_score_kernel(
    const __hip_bfloat16* __restrict__ q, const __hip_bfloat16* __restrict__ bk,
    const int32_t* __restrict__ bt, const int32_t* __restrict__ cu,
    const int32_t* __restrict__ nc, float* __restrict__ out,
    int n, int heads, int nb, int nseq, int q_ld, int bk_ld, int bt_ld, int out_ld) {

    __shared__ int sh_seq;
    const int lane = threadIdx.x & (kWave - 1), wave = threadIdx.x >> 5;
    const float inv = rsqrtf((float)n);
    /* Load width: the widest vector dividing both VPL and the row pitch (a KV cache row pitch
     * need not be a multiple of anything). */
    const int kvec = ((VPL & 3) == 0 && (bk_ld & 3) == 0) ? 4
                   : ((VPL & 1) == 0 && (bk_ld & 1) == 0) ? 2 : 1;
    const int m0 = (int)blockIdx.y * kQT;

    /* The tile walks its queries one sequence at a time (block table row, complete-block count
     * and block bound are per sequence). Usually one iteration. */
    for (int m = m0; m < m0 + kQT; ) {
        /* The sequence of query `m`. Exactly one i matches, so the store is deterministic. A query
         * past the batch matches nothing and ends the tile. */
        if (threadIdx.x == 0) sh_seq = -1;
        __syncthreads();
        for (int i = (int)threadIdx.x; i < nseq; i += kThreads)
            if (m >= cu[i] && m < cu[i + 1]) sh_seq = i;
        __syncthreads();
        const int seq = sh_seq;
        if (seq < 0) return;
        const int mend = cu[seq + 1] < m0 + kQT ? cu[seq + 1] : m0 + kQT;
        const int nq   = mend - m;

        const int nbs = nc[seq] < nb ? nc[seq] : nb;
        /* The block axis is sized from the declared width, so most workgroups on a short context
         * skip here, before the query load. A skip, not a return: a straddling tile may be past
         * the first sequence's blocks but inside the second's. The bound is uniform, so barriers
         * stay matched.
         *
         * The skip path still needs the barrier: the next part starts with thread 0 resetting
         * sh_seq, and a wave that has not read this part's value would leave early. */
        const int b0 = (int)blockIdx.x * (kWaves * kBPW);
        if (nbs <= 0 || b0 >= nbs) {
            m = mend;
            if (m < m0 + kQT) __syncthreads();
            continue;
        }
        const int b1 = (b0 + kWaves * kBPW) < nbs ? (b0 + kWaves * kBPW) : nbs;

        /* The query tile in registers (kQT * HEADS * VPL, 64 at this model's shape), loaded once
         * for all of this workgroup's blocks; in LDS every block would re-read it, and LDS issue
         * is this kernel's bottleneck. A query past the part reads its last row, unscored. */
        float qv[kQT][HEADS][VPL];
#pragma unroll
        for (int mi = 0; mi < kQT; ++mi) {
            const int row = m + (mi < nq ? mi : nq - 1);
#pragma unroll
            for (int h = 0; h < HEADS; ++h) {
                const __hip_bfloat16* qp = q + (size_t)row * q_ld + (size_t)h * n + lane * VPL;
#pragma unroll
                for (int jj = 0; jj < VPL; ++jj) qv[mi][h][jj] = __bfloat162float(qp[jj]);
            }
        }

        /* Issue all of this wave's loads before scoring: each block is two dependent reads (page
         * id, then key), so all page ids are read first, then all keys, instead of 2 * kBPW
         * serial latencies. A block past the end or without a page reads page 0's key (always
         * present) and is skipped below. */
        int   pg[kBPW];
        float kvs[kBPW][VPL];
#pragma unroll
        for (int i = 0; i < kBPW; ++i) {
            const int b = b0 + wave + i * kWaves;
            pg[i] = b < b1 ? bt[(size_t)seq * bt_ld + b] : -1;
        }
#pragma unroll
        for (int i = 0; i < kBPW; ++i) {
            float* kv = kvs[i];
            /* One vector load per lane instead of VPL two-byte loads, each of which would touch
             * the wave's whole 256-byte row (about 145 GB/s on a 621 GB/s part). Same bytes and
             * registers, so the sum is bit-identical. */
            const uint16_t* kp = (const uint16_t*)bk + (size_t)(pg[i] >= 0 ? pg[i] : 0) * bk_ld
                               + lane * VPL;
            if (kvec == 4) {
#pragma unroll
                for (int j = 0; j < VPL; j += 4) {
                    const uint2 v = *(const uint2*)(kp + j);
                    kv[j + 0] = __uint_as_float((v.x & 0xFFFFu) << 16);
                    kv[j + 1] = __uint_as_float(v.x & 0xFFFF0000u);
                    kv[j + 2] = __uint_as_float((v.y & 0xFFFFu) << 16);
                    kv[j + 3] = __uint_as_float(v.y & 0xFFFF0000u);
                }
            } else if (kvec == 2) {
#pragma unroll
                for (int j = 0; j < VPL; j += 2) {
                    const uint32_t v = *(const uint32_t*)(kp + j);
                    kv[j + 0] = __uint_as_float((v & 0xFFFFu) << 16);
                    kv[j + 1] = __uint_as_float(v & 0xFFFF0000u);
                }
            } else {
#pragma unroll
                for (int j = 0; j < VPL; ++j)
                    kv[j] = __uint_as_float((uint32_t)kp[j] << 16);
            }
        }

#pragma unroll
        for (int i = 0; i < kBPW; ++i) {
            const int b = b0 + wave + i * kWaves;
            if (b >= b1) break;
            if (pg[i] < 0) {
                if (lane == 0)
                    for (int mi = 0; mi < nq; ++mi)
                        out[(size_t)(m + mi) * out_ld + b] = -INFINITY;
                continue;
            }
            const float* kv = kvs[i];
#pragma unroll
            for (int mi = 0; mi < kQT; ++mi) {
                if (mi >= nq) break;
                /* Every head's dot first, then one butterfly over all of them: five dependent steps
                 * with HEADS independent shuffles each, instead of a HEADS * 5 chain. Same values in
                 * the same order, so bit-identical. HEADS is a template parameter so dv[] and qv
                 * stay in registers. */
                float dv[HEADS];
#pragma unroll
                for (int h = 0; h < HEADS; ++h) {
                    float d = 0.0f;
#pragma unroll
                    for (int j = 0; j < VPL; ++j) d = fmaf(qv[mi][h][j], kv[j], d);
                    dv[h] = d;
                }
#pragma unroll
                for (int h = 0; h < HEADS; ++h) dv[h] += swap16(dv[h]);       /* xor 16 */
#pragma unroll
                for (int h = 0; h < HEADS; ++h) dv[h] = r2d_dpp_xor_add<0x168>(dv[h]);   /* xor 8 */
#pragma unroll
                for (int h = 0; h < HEADS; ++h) dv[h] = r2d_dpp_xor_add<0x164>(dv[h]);   /* xor 4 */
#pragma unroll
                for (int h = 0; h < HEADS; ++h) dv[h] = r2d_dpp_xor_add<0x162>(dv[h]);   /* xor 2 */
#pragma unroll
                for (int h = 0; h < HEADS; ++h) dv[h] = r2d_dpp_xor_add<0x161>(dv[h]);   /* xor 1 */
                /* Every lane holds the full reduction; lane 0 stores. */
                float s = 0.0f;
#pragma unroll
                for (int h = 0; h < HEADS; ++h) s += fmaxf(dv[h], 0.0f);
                if (lane == 0) out[(size_t)(m + mi) * out_ld + b] = s * inv;
            }
        }
        m = mend;
        /* The next part resets sh_seq, so all reads of it must be done. */
        __syncthreads();
    }
}

/* ================================================================== the matrix form
 *
 * The same score as a matrix product. Per head, 16 queries x 16 blocks is one 16x16 tile of
 * K_tile . Q_h^T (eight bf16 WMMA steps over 128 dims); a lane then holds one query against eight
 * consecutive blocks of every head's tile, so relu and head sum happen in registers.
 *
 * The scalar form reads the key history once per four query rows and does a lane reduction per
 * head per block, so it is linear in M (a 2048-row chunk at 80K context: 9.3 ms per call). Here
 * the history is read once per 16 queries with no reductions. It is used for every batch it fits,
 * since it was faster at every measured shape except a single short-context query (by ~0.25 us),
 * e.g. at 200K context: M=1 29.9 -> 12.7 us, M=32 437 -> 27.2 us, M=2048 27.7 -> 1.36 ms.
 *
 * One form for all batch sizes also keeps a score a function of its query: the two forms sum in
 * different orders and differ in the last bit (rel_l2 ~4e-8), which could flip an exact tie.
 *
 * One wave owns 16 query rows (in registers: HEADS x 8 fragments, 128 VGPRs at four heads) and a
 * range of `tpw` block tiles, each one page-id read and eight fragment loads. A workgroup is four
 * waves on consecutive block ranges of the same query rows, sharing them through the WGP cache.
 * No LDS, no barrier. A tile with rows of two sequences is scored per sequence, as in the scalar
 * form (decode rows next to a prefill chunk). */
constexpr int kMxWaves = 4;     // waves a workgroup, each on its own block range
constexpr int kMxQ     = 16;    // query rows a wave: the WMMA tile's N
constexpr int kMxKS    = 8;     // 16-wide K steps: n = 128, the only width this form is built for
/* Target grid size in waves for sizing a wave's block range: a couple of rounds of resident
 * capacity (64 CUs x 4 SIMDs x ~6 waves at this form's register count) ... */
constexpr long long kMxWavesTarget = 4096;
/* ... and at least this many tiles per wave, since loading the 16 query rows (16 KiB at four
 * heads) would otherwise dominate. */
constexpr long long kMxMinTiles    = 4;

typedef _Float16 qsa_f16x2 __attribute__((ext_vector_type(2)));
typedef __fp16   qsa_h2    __attribute__((ext_vector_type(2)));

__device__ __forceinline__ uint32_t qsa_bf2_to_f16x2(uint32_t w) {
    return __builtin_bit_cast(uint32_t,
        (qsa_f16x2)__builtin_amdgcn_cvt_pkrtz(
            __uint_as_float(w << 16), __uint_as_float(w & 0xFFFF0000u)));
}
__device__ __forceinline__ uint4 qsa_bf8_to_f16x8(uint4 v) {
    return make_uint4(qsa_bf2_to_f16x2(v.x), qsa_bf2_to_f16x2(v.y),
                      qsa_bf2_to_f16x2(v.z), qsa_bf2_to_f16x2(v.w));
}
__device__ __forceinline__ v16hf qsa_frag_f16(const unsigned short* p) {
    const uint4 u0 = *(const uint4*)p;
    const uint4 u1 = *((const uint4*)p + 1);
    union { uint4 w[2]; v16hf f; } x;
    x.w[0] = u0;
    x.w[1] = u1;
    return x.f;
}
__device__ __forceinline__ v16hf qsa_frag_bf_to_f16(const unsigned short* p) {
    const uint4 u0 = qsa_bf8_to_f16x8(*(const uint4*)p);
    const uint4 u1 = qsa_bf8_to_f16x8(*((const uint4*)p + 1));
    union { uint4 w[2]; v16hf f; } x;
    x.w[0] = u0;
    x.w[1] = u1;
    return x.f;
}

template <int HEADS>
__device__ __forceinline__ void qsa_score_mx_kernel_body(
    const unsigned short* __restrict__ q, const unsigned short* __restrict__ bk,
    const int32_t* __restrict__ bt, const int32_t* __restrict__ cu,
    const int32_t* __restrict__ nc, float* __restrict__ out,
    int M, int nb, int nseq, int tpw, int q_ld, int bk_ld, int bt_ld, int out_ld, int vec) {

    constexpr int kQStride = kMxKS * 16 + 8;   // +8 bf16 (16 B) avoids 16-way LDS bank conflicts
    __shared__ unsigned short sh_q[HEADS][kMxQ][kQStride];
    const int m0 = (int)blockIdx.y * kMxQ;
    if (m0 >= M) return;                       // workgroup-uniform before barrier
    {
        const int tid = (int)threadIdx.x;
        const int total_u4 = HEADS * kMxQ * (kMxKS * 2);   // 8 bf16 (16 B) per uint4
        for (int idx = tid; idx < total_u4; idx += kMxWaves * kWave) {
            const int k8 = idx & (kMxKS * 2 - 1);
            const int hr = idx >> 4;           // kMxKS * 2 == 16
            const int r  = hr & (kMxQ - 1);
            const int h  = hr >> 4;            // kMxQ == 16
            const int qr = m0 + r < M ? m0 + r : M - 1;
            *(uint4*)(&sh_q[h][r][k8 * 8]) =
                qsa_bf8_to_f16x8(*(const uint4*)(q + (size_t)qr * q_ld + (size_t)h * (kMxKS * 16) + k8 * 8));
        }
    }
    __syncthreads();

    const int lane = threadIdx.x & (kWave - 1), wave = threadIdx.x >> 5;
    const int half = lane >> 4, col = lane & 15;
    const int wb0 = ((int)blockIdx.x * kMxWaves + wave) * tpw * 16;
    if (wb0 >= nb) return;       /* wave-uniform after the sole barrier */
    const float inv = rsqrtf((float)(kMxKS * 16));

    const int mlim = m0 + kMxQ < M ? m0 + kMxQ : M;
    const int row = m0 + col;
    for (int m = m0; m < mlim; ) {
        /* The sequence of query `m`: exactly one entry of `cu` brackets it. */
        int seq = -1;
        for (int i0 = 0; i0 < nseq; i0 += kWave) {
            const int i = i0 + lane;
            const unsigned long long hit = __ballot(i < nseq && m >= cu[i] && m < cu[i + 1]);
            if (hit) { seq = i0 + __ffsll((long long)hit) - 1; break; }
        }
        if (seq < 0) return;                /* past the batch: so is every later row */
        const int mend = cu[seq + 1] < mlim ? cu[seq + 1] : mlim;
        const bool live = row >= m && row < mend;
        const int nbs  = nc[seq] < nb ? nc[seq] : nb;
        const int bend = wb0 + tpw * 16 < nbs ? wb0 + tpw * 16 : nbs;
        const int32_t* tab = bt + (size_t)seq * bt_ld;

        /* Read the next tile's page id while this tile's key loads, hiding one dependent latency
         * per tile. */
        int pg_next = wb0 + col < bend ? tab[wb0 + col] : -1;
        for (int b0 = wb0; b0 < bend; b0 += 16) {
            /* A operand: block b0 + col's key. A block past the end or without a page reads page
             * 0's key (always present) and is masked or skipped at the store. */
            const int b  = b0 + col;
            const int pg = pg_next;
            const unsigned short* kp = bk + (size_t)(pg >= 0 ? pg : 0) * bk_ld;
            v16hf kf[kMxKS];
#pragma unroll
            for (int ks = 0; ks < kMxKS; ++ks) kf[ks] = qsa_frag_bf_to_f16(kp + ks * 16);
            pg_next = b + 16 < bend ? tab[b + 16] : -1;
            /* Which of the tile's sixteen blocks have no page: lanes 0-15 each read one. */
            const unsigned absent = (unsigned)__ballot(pg < 0) & 0xFFFFu;

            v8f acc[HEADS];
#pragma unroll
            for (int h = 0; h < HEADS; ++h)
#pragma unroll
                for (int e = 0; e < 8; ++e) acc[h][e] = 0.0f;
#pragma unroll
            for (int ks = 0; ks < kMxKS; ++ks)
#pragma unroll
                for (int h = 0; h < HEADS; ++h)
                    acc[h] = r2d_wmma_f16(kf[ks], qsa_frag_f16(&sh_q[h][col][ks * 16]), acc[h]);

            /* D[block][query]: this lane holds query `col` against blocks b0 + 2*e + half on
             * gfx1151 (D[2*e + (lane>>4)][lane & 15], r2d_wmma.h) -- the even (or odd) blocks
             * of the tile, so these are eight strided f32 stores rather than gfx12's two
             * contiguous float4s. The wave's stores go to sixteen different query rows anyway
             * (out_ld apart), so the vector width buys nothing here. */
            (void)vec;
            if (!live) continue;
            float* op = out + (size_t)row * out_ld + b0;
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const int bb = 2 * e + half;                 /* the block within the tile */
                if (b0 + bb >= bend) continue;
                float s = 0.0f;
#pragma unroll
                for (int h = 0; h < HEADS; ++h) s += fmaxf(acc[h][e], 0.0f);
                op[bb] = ((absent >> bb) & 1u) ? -INFINITY : s * inv;
            }
        }
        m = mend;
    }
}

/* qsa_score_mx_kernel's chained form (r2d_chain.h): the body above, bracketed so every block waits once and adds once. */
template <int HEADS, class CH = R2dUnchained>
__global__ __launch_bounds__(kMxWaves * kWave)
void qsa_score_mx_kernel(
    const unsigned short* __restrict__ q, const unsigned short* __restrict__ bk,
    const int32_t* __restrict__ bt, const int32_t* __restrict__ cu,
    const int32_t* __restrict__ nc, float* __restrict__ out,
    int M, int nb, int nseq, int tpw, int q_ld, int bk_ld, int bt_ld, int out_ld, int vec) {
    if (CH::on) r2d_chain_wait();
    qsa_score_mx_kernel_body<HEADS>(q, bk, bt, cu, nc, out, M, nb, nseq, tpw, q_ld, bk_ld, bt_ld, out_ld, vec);
    if (CH::on) r2d_chain_done();
}

/* Non-DPP fp32-FMA matrix prefill kernel for gfx1030 (`n == 128`, `heads <= 4`, `M >= 16`).
 * 128 threads (2x2 waves) compute a 32-query x 64-block tile with 4x4 per-thread accumulators,
 * staging K[64][64] (16 KB) once per block tile and Q[64][32] (8 KB) per head with XOR swizzle. */
template <int HEADS>
__device__ __forceinline__ void qsa_score_pf_kernel_body(
    const unsigned short* __restrict__ q, const unsigned short* __restrict__ bk,
    const int32_t* __restrict__ bt, const int32_t* __restrict__ cu,
    const int32_t* __restrict__ nc, float* __restrict__ out,
    int M, int nb, int nseq, int q_ld, int bk_ld, int bt_ld, int out_ld, int vec) {
    __shared__ uint32_t sK[64][64];
    __shared__ uint32_t sQ[64][32];
    __shared__ int32_t  sh_pg[64];

    const int m0 = (int)blockIdx.y * 32;
    if (m0 >= M) return;
    const int mlim = (m0 + 32 < M) ? (m0 + 32) : M;

    const int tid  = (int)threadIdx.x;
    const int lane = tid & 31;
    const int wave = (int)__builtin_amdgcn_readfirstlane(tid >> 5);
    const int wm   = wave >> 1;
    const int wn   = wave & 1;
    const int lm   = lane >> 3;
    const int ln   = lane & 7;
    const int bl   = lane >> 3;   /* 0..3: 4 consecutive blocks / rows */
    const int o    = lane & 7;    /* 0..7: 4-dword k-chunk index */
    const float inv = rsqrtf(128.0f);

    for (int m = m0; m < mlim; ) {
        int seq = -1;
        for (int i0 = 0; i0 < nseq; i0 += 32) {
            const int i = i0 + lane;
            const unsigned long long hit = __ballot(i < nseq && m >= cu[i] && m < cu[i + 1]);
            if (hit) { seq = i0 + __ffsll((long long)hit) - 1; break; }
        }
        if (seq < 0) return;
        const int mend = (cu[seq + 1] < mlim) ? cu[seq + 1] : mlim;
        const int nbs  = (nc[seq] < nb) ? nc[seq] : nb;
        const int32_t* __restrict__ tab = bt + (size_t)seq * bt_ld;

        for (int b0 = (int)blockIdx.x * 64; b0 < nbs; b0 += (int)gridDim.x * 64) {
            if (tid < 64)
                sh_pg[tid] = (b0 + tid < nbs) ? tab[b0 + tid] : -1;
            __syncthreads();

#pragma unroll
            for (int iter = 0; iter < 4; ++iter) {
                const int b  = (wave + iter * 4) * 4 + bl;
                const int pg = sh_pg[b];
#pragma unroll
                for (int pass = 0; pass < 2; ++pass) {
                    const int kp0 = (pass * 8 + o) * 4;
                    const int col = b ^ (((kp0 >> 2) & 7) << 2);
                    const uint4 v = (pg >= 0)
                        ? *(const uint4*)(bk + (size_t)pg * bk_ld + kp0 * 2)
                        : make_uint4(0u, 0u, 0u, 0u);
                    sK[kp0 + 0][col] = qsa_bf2_to_f16x2(v.x);
                    sK[kp0 + 1][col] = qsa_bf2_to_f16x2(v.y);
                    sK[kp0 + 2][col] = qsa_bf2_to_f16x2(v.z);
                    sK[kp0 + 3][col] = qsa_bf2_to_f16x2(v.w);
                }
            }

            float score[4][4];
#pragma unroll
            for (int mi = 0; mi < 4; ++mi)
#pragma unroll
                for (int ni = 0; ni < 4; ++ni) score[mi][ni] = 0.0f;

#pragma unroll 1
            for (int h = 0; h < HEADS; ++h) {
#pragma unroll
                for (int iter = 0; iter < 2; ++iter) {
                    const int q_row = (wave + iter * 4) * 4 + bl;
                    int qr = m0 + q_row;
                    if (qr < m) qr = m;
                    else if (qr >= mend) qr = mend - 1;
#pragma unroll
                    for (int pass = 0; pass < 2; ++pass) {
                        const int kp0 = (pass * 8 + o) * 4;
                        const int col = q_row ^ (((kp0 >> 2) & 7) << 2);
                        const uint4 v = *(const uint4*)(q + (size_t)qr * q_ld + (size_t)h * 128 + kp0 * 2);
                        sQ[kp0 + 0][col] = qsa_bf2_to_f16x2(v.x);
                        sQ[kp0 + 1][col] = qsa_bf2_to_f16x2(v.y);
                        sQ[kp0 + 2][col] = qsa_bf2_to_f16x2(v.z);
                        sQ[kp0 + 3][col] = qsa_bf2_to_f16x2(v.w);
                    }
                }
                __syncthreads();

                float dot[4][4];
#pragma unroll
                for (int mi = 0; mi < 4; ++mi)
#pragma unroll
                    for (int ni = 0; ni < 4; ++ni) dot[mi][ni] = 0.0f;

                const int q_base = wm * 16 + lm * 4;
                const int b_base = wn * 32 + ln * 4;
#pragma unroll 2
                for (int kp = 0; kp < 64; ++kp) {
                    const int sw = ((kp >> 2) & 7) << 2;
                    const uint4 q4 = *(const uint4*)&sQ[kp][q_base ^ sw];
                    const uint4 k4 = *(const uint4*)&sK[kp][b_base ^ sw];
                    const qsa_h2 qa[4] = {
                        __builtin_bit_cast(qsa_h2, q4.x), __builtin_bit_cast(qsa_h2, q4.y),
                        __builtin_bit_cast(qsa_h2, q4.z), __builtin_bit_cast(qsa_h2, q4.w)
                    };
                    const qsa_h2 kb[4] = {
                        __builtin_bit_cast(qsa_h2, k4.x), __builtin_bit_cast(qsa_h2, k4.y),
                        __builtin_bit_cast(qsa_h2, k4.z), __builtin_bit_cast(qsa_h2, k4.w)
                    };
#pragma unroll
                    for (int mi = 0; mi < 4; ++mi)
#pragma unroll
                        for (int ni = 0; ni < 4; ++ni)
                            dot[mi][ni] = __builtin_amdgcn_fdot2(qa[mi], kb[ni], dot[mi][ni], false);
                }

#pragma unroll
                for (int mi = 0; mi < 4; ++mi)
#pragma unroll
                    for (int ni = 0; ni < 4; ++ni)
                        score[mi][ni] += fmaxf(dot[mi][ni], 0.0f);
                lds_barrier();
            }

            const int b_col = wn * 32 + ln * 4;
            const bool full4 = (vec != 0) && (b0 + b_col + 3 < nbs);
#pragma unroll
            for (int mi = 0; mi < 4; ++mi) {
                const int row = m0 + wm * 16 + lm * 4 + mi;
                if (row < m || row >= mend) continue;
                float* __restrict__ op = out + (size_t)row * out_ld + b0 + b_col;
                float ov[4];
#pragma unroll
                for (int ni = 0; ni < 4; ++ni) {
                    const int pg = sh_pg[b_col + ni];
                    ov[ni] = (pg < 0) ? -INFINITY : score[mi][ni] * inv;
                }
                if (full4) {
                    *(float4*)op = make_float4(ov[0], ov[1], ov[2], ov[3]);
                } else {
#pragma unroll
                    for (int ni = 0; ni < 4; ++ni)
                        if (b0 + b_col + ni < nbs) op[ni] = ov[ni];
                }
            }
            lds_barrier();
        }

        m = mend;
    }
}

template <int HEADS, class CH = R2dUnchained>
__global__ __launch_bounds__(128)
__attribute__((amdgpu_waves_per_eu(4, 5)))
void qsa_score_pf_kernel(
    const unsigned short* __restrict__ q, const unsigned short* __restrict__ bk,
    const int32_t* __restrict__ bt, const int32_t* __restrict__ cu,
    const int32_t* __restrict__ nc, float* __restrict__ out,
    int M, int nb, int nseq, int q_ld, int bk_ld, int bt_ld, int out_ld, int vec) {
    if (CH::on) r2d_chain_wait();
    qsa_score_pf_kernel_body<HEADS>(q, bk, bt, cu, nc, out, M, nb, nseq, q_ld, bk_ld, bt_ld, out_ld, vec);
    if (CH::on) r2d_chain_done();
}

/* Form override for tests (r2d_selftest compares the two): 0 = automatic, 1 = scalar,
 * 2 = matrix. Like r2d_gemm_fp8a8_pin_mw. */
int g_qsa_form = 0;

}  // namespace

extern "C" void r2d_qsa_score_pin_form(int form) { g_qsa_form = form; }

//   q    [M][heads*n]    bf16, `q_ld` elements a row (0 = heads*n); M is query rows
//   bk   [pages][n]      bf16, `bk_ld` elements a row (0 = n)
//   bt   [nseq][nb]      i32, `bt_ld` elements a row (0 = nb); negative = no block
//   cu   [nseq+1]        i32, cumulative query counts: which sequence a query row belongs to
//   nc   [nseq]          i32, complete blocks a sequence; the block loop's bound
//   out  [M][nb]         f32, `out_ld` elements a row (0 = nb)
static int r2d_qsa_score_bf16_emit(long q, long bk, long bt, long cu, long nc, long out,
                                  int M, int n, int heads, int nb, int nseq,
                                  int q_ld, int bk_ld, int bt_ld, int out_ld, RadStream stream) {
    int emit_rc = RAD_OK;
    if (!q || !bk || !bt || !cu || !nc || !out) return R2D_NO(RAD_E_INVAL);
    if (M <= 0 || n <= 0 || heads <= 0 || nb <= 0 || nseq <= 0) return R2D_NO(RAD_E_SHAPE);
    /* A lane owns n/32 dims, at most 8. */
    if (n % kWave || n / kWave > kMaxVPL || heads > kMaxH) return R2D_NO(RAD_E_SHAPE);
    if (!q_ld) q_ld = heads * n;
    if (!bk_ld) bk_ld = n;
    if (!bt_ld) bt_ld = nb;
    if (!out_ld) out_ld = nb;
    /* Grid axes are sized from declared widths (live counts are device data); surplus workgroups
     * exit early. The matrix form is used whenever it fits (n = 128, at most four heads, so the
     * query rows fit in registers); the scalar form serves the rest. */
    const bool mx_fits = n == kMxKS * 16 && heads <= 4;
    if (g_qsa_form == 2 && !mx_fits) return R2D_NO(RAD_E_SHAPE);
    const bool mx = g_qsa_form == 2 ? mx_fits : (g_qsa_form == 1 ? false : (mx_fits && M >= 16));
    if (mx) {
        const int vec = (out_ld % 4 == 0) && ((out & 15) == 0);
        if (M >= 16 && (q_ld & 1) == 0 && (bk_ld & 1) == 0 &&
            (q & 3) == 0 && (bk & 3) == 0) {
            const long long qt = (M + 31) / 32;
            const long long btiles = (nb + 63) / 64;
            const long long max_gx = std::max(128LL, 4096LL / std::max(qt, 1LL));
            const unsigned gx = (unsigned)std::min(btiles, max_gx);
#define RAD_QSA_PF(H)                                                                             \
            emit_rc = R2D_EMIT(stream, (r2d_chain_flag() ? qsa_score_pf_kernel<H, r4dchain> : qsa_score_pf_kernel<H, R2dUnchained>), dim3(gx, (unsigned)qt), \
                               dim3(128), 0, (const unsigned short*)q, (const unsigned short*)bk, \
                               (const int32_t*)bt, (const int32_t*)cu, (const int32_t*)nc,        \
                               (float*)out, M, nb, nseq, q_ld, bk_ld, bt_ld, out_ld, vec)
            switch (heads) {
                case 1: RAD_QSA_PF(1); break;
                case 2: RAD_QSA_PF(2); break;
                case 3: RAD_QSA_PF(3); break;
                case 4: RAD_QSA_PF(4); break;
                default: return R2D_NO(RAD_E_SHAPE);
            }
#undef RAD_QSA_PF
            return emit_rc;
        }
        /* Tiles per wave: about kMxWavesTarget waves in the grid, at least kMxMinTiles each. */
        const long long qt = (M + kMxQ - 1) / kMxQ, tiles = (nb + 15) / 16;
        long long tpw = (tiles * qt + kMxWavesTarget - 1) / kMxWavesTarget;
        if (tpw < kMxMinTiles) tpw = kMxMinTiles;
        const unsigned gx = (unsigned)((tiles + tpw * kMxWaves - 1) / (tpw * kMxWaves));
#define RAD_QSA_MX(H)                                                                             \
        emit_rc = R2D_EMIT(stream, (r2d_chain_flag() ? qsa_score_mx_kernel<H, r4dchain> : qsa_score_mx_kernel<H, R2dUnchained>), dim3(gx, (unsigned)qt),          \
                           dim3(kMxWaves * kWave), 0, (const unsigned short*)q,                   \
                           (const unsigned short*)bk,                                             \
                           (const int32_t*)bt, (const int32_t*)cu, (const int32_t*)nc,            \
                           (float*)out, M, nb, nseq, (int)tpw, q_ld, bk_ld, bt_ld, out_ld, vec)
        switch (heads) {
            case 1: RAD_QSA_MX(1); break;
            case 2: RAD_QSA_MX(2); break;
            case 3: RAD_QSA_MX(3); break;
            case 4: RAD_QSA_MX(4); break;
            default: return R2D_NO(RAD_E_SHAPE);
        }
#undef RAD_QSA_MX
        return emit_rc;
    }
    const unsigned nbg = (unsigned)((nb + kWaves * kBPW - 1) / (kWaves * kBPW));
    const unsigned nmg = (unsigned)((M + kQT - 1) / kQT);
    /* Dims per lane (n / 32) are a template parameter: as a runtime value the dot is a rolled loop
     * and the block key a runtime-indexed array in scratch. The instantiations cover every n and
     * head count the checks admit (n % 32 == 0, n <= 256, heads <= 8). */
#define RAD_QSA_GO(V, H)                                                                       \
    emit_rc = R2D_EMIT(stream, (qsa_score_kernel<V, H>), dim3(nbg, nmg), dim3(kThreads), 0,      \
                       (const __hip_bfloat16*)q, (const __hip_bfloat16*)bk, (const int32_t*)bt, \
                       (const int32_t*)cu, (const int32_t*)nc,                                  \
                       (float*)out, n, heads, nb, nseq, q_ld, bk_ld, bt_ld, out_ld)
#define RAD_QSA_HEADS(V)                                        \
    switch (heads) {                                            \
        case 1: RAD_QSA_GO(V, 1); break;                        \
        case 2: RAD_QSA_GO(V, 2); break;                        \
        case 3: RAD_QSA_GO(V, 3); break;                        \
        case 4: RAD_QSA_GO(V, 4); break;                        \
        case 5: RAD_QSA_GO(V, 5); break;                        \
        case 6: RAD_QSA_GO(V, 6); break;                        \
        case 7: RAD_QSA_GO(V, 7); break;                        \
        case 8: RAD_QSA_GO(V, 8); break;                        \
        default: return R2D_NO(RAD_E_SHAPE);                    \
    }
    switch (n / kWave) {
        case 1: RAD_QSA_HEADS(1); break;
        case 2: RAD_QSA_HEADS(2); break;
        case 3: RAD_QSA_HEADS(3); break;
        case 4: RAD_QSA_HEADS(4); break;
        case 5: RAD_QSA_HEADS(5); break;
        case 6: RAD_QSA_HEADS(6); break;
        case 7: RAD_QSA_HEADS(7); break;
        case 8: RAD_QSA_HEADS(8); break;
        default: return R2D_NO(RAD_E_SHAPE);
    }
#undef RAD_QSA_HEADS
#undef RAD_QSA_GO
    return emit_rc;
}

// ============================================================== the plugin ABI entry point

enum { QS_Q = 0, QS_BK = 1, QS_BT = 2, QS_CU = 3, QS_NC = 4, QS_OUT = 5 };

extern "C" int r2d_rad_qsa_score(const RadArgs* a, RadStream stream) {
    R2dChainScope r2d_chs_(r2d_chain_small(a, 64));   /* r2d_chain.h */
    const RadTensor* q  = r2d_opt(a, QS_Q);
    const RadTensor* bk = r2d_opt(a, QS_BK);
    const RadTensor* bt = r2d_opt(a, QS_BT);
    const RadTensor* cu = r2d_opt(a, QS_CU);
    const RadTensor* nc = r2d_opt(a, QS_NC);
    const RadTensor* o  = r2d_opt(a, QS_OUT);
    if (!q || !bk || !bt || !cu || !nc || !o) return R2D_NO(RAD_E_INVAL);
    /* bk may be a rank-4 KV cache (see r2d_qsa_block_key_bf16.hip); a page holds n contiguous
     * values either way. */
    if (bk->rank < 2 || bt->rank != 2 || o->rank != 2) return R2D_NO(RAD_E_SHAPE);
    const long long n     = r2d_geti_or(a, "n", 0);
    const long long heads = r2d_geti_or(a, "heads", 0);
    if (n <= 0 || heads <= 0) return R2D_NO(RAD_E_INVAL);
    const long long M = o->shape[0];
    /* nb = min(table width, score-plane width). Both are sized for max_ctx / ratio (by the KV
     * manager and the architecture respectively, and may round differently), so the minimum is
     * never below the live count. qsa_select bounds its reads by nc regardless. */
    const long long nb = bt->shape[1] < o->shape[1] ? bt->shape[1] : o->shape[1];
    if (M < 1 || nb < 1) return R2D_NO(RAD_E_SHAPE);
    /* The sequence count comes from cu, not the table height (max_seqs), as in qsa_work and
     * qsa_tail_store. */
    if (cu->rank != 1 || cu->shape[0] < 2) return R2D_NO(RAD_E_SHAPE);
    const long long nseq = cu->shape[0] - 1;
    if (bt->shape[0] < nseq || r2d_numel(nc) < nseq) return R2D_NO(RAD_E_SHAPE);
    if (bk->shape[0] < 1 || r2d_numel(bk) / bk->shape[0] != n) return R2D_NO(RAD_E_SHAPE);
    if (r2d_numel(q) < M * heads * n) return R2D_NO(RAD_E_SHAPE);
    const long long qp = r2d_row_pitch(q), kp = r2d_row_pitch(bk);
    const long long tp = r2d_row_pitch(bt), op = r2d_row_pitch(o);
    if (qp < 0 || kp < 0 || tp < 0 || op < 0) return R2D_NO(RAD_E_STRIDE);
    return r2d_qsa_score_bf16_emit(r2d_addr(q), r2d_addr(bk), r2d_addr(bt), r2d_addr(cu),
                                   r2d_addr(nc), r2d_addr(o),
                                   (int)M, (int)n, (int)heads, (int)nb, (int)nseq,
                                   (int)qp, (int)kp, (int)tp, (int)op, stream);
}

