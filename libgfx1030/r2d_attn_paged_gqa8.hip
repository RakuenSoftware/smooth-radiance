/* Derived from libr4d/r4d_attn_paged_gqa8.hip by the libr2d rename transform (2026-10-26), then
 * ported to gfx1151; see libr2d/README.md. */
// R2d paged attention dispatch at eight queries per KV head, head_dim 256 and 128.
//
// Instantiations of the h256/gqa6 kernel templates (templated on head_dim and gqa), for the gqa-8
// models; the constraint tables gate on the exact ratio:
//
//   Qwen3.6-35B-A3B   16 query heads over 2 KV heads, head_dim 256
//   MiniCPM5-2B       16 query heads over 2 KV heads, head_dim 128
//
// Gqa changes only two bounds. A decode workgroup holds 64 rows of q_len * gqa, so the verify
// width is 8 here (10 at gqa 6); the selector bands on that value, stated in the row. A prefill
// block carries NWARPS * 16 / gqa query positions (48 here, 64 at gqa 6).
//
// Head_dim changes how K is fetched. O_KWIDE's thread-to-(key, channel) map covers exactly 16 x 16
// channels (head_dim 256); at 128 it would stage past the tile, so the h128 prefill runs without it.
// All other option bits are as defined in r2d_attn_prefill_h256_gqa6.hip.
//
// gfx1151: both bands. The split-KV decode kernel is a body of its own
// (r2d_attn_decode_h256_gqa6.hip); this unit includes it, instantiates it at this ratio and defines
// the ratio's decode entry points, plain and gated.
//
// No r2d_attn_dims here: that entry point belongs to the h256/gqa6 unit, and a second definition
// would not link. Geometry is gated by the row constraints and the launchers below.
#include "r2d.h"
#include "r2d_args.h"
#include "r2d_attn_args.h"
#include "r2d_common.h"
#include <cmath>
#include <algorithm>
using std::max;
#include "r2d_attn_prefill_h256_gqa6.hip"
// The split-KV decode body. Both bands of a geometry belong to its unit, and this one is the unit
// for every ratio that does not have a file of its own (this one, and the wrappers that define
// R2D_ATTN_GQA before including it).
#include "r2d_attn_decode_h256_gqa6.hip"

#define CHK8() do { hipError_t e_ = hipGetLastError(); if (e_ != hipSuccess) return -100 - (int)e_; } while (0)

/* Queries per KV head, and the symbol names built from it.
 *
 * Another ratio reuses this file: it defines these macros and includes this one (e.g.
 * r2d_attn_paged_h256_gqa12.hip), and the entry points paste the ratio into their names. Only
 * the two bounds change: decode verify width 64/gqa and prefill block 384/gqa query positions.
 * Both must divide, and both are stated in the row so the selector bands on them. */
#ifndef R2D_ATTN_GQA
#define R2D_ATTN_GQA  8
#define R2D_ATTN_H128 1      /* this ratio also serves head_dim 128 -- MiniCPM5-2B is 16 over 2 */
#endif
/* Head_dim 64 prefill leg, off unless the including unit enables it (LFM2: 32 query heads over 8,
 * r2d_attn_paged_h256_gqa4.hip). Uses the h128 option set (no O_KWIDE). */
#ifndef R2D_ATTN_H64
#define R2D_ATTN_H64 0
#endif
/* Head_dim 256 leg, on unless the including unit serves only head_dim 128. */
#ifndef R2D_ATTN_H256
#define R2D_ATTN_H256 1
#endif
/* The fp8_v4 and k6_v4 caches at head_dim 256, off unless the including unit serves a model whose
 * plugin offers them: Qwen3.8-Flash-Next's QSA layers (gqa12, and gqa6 at four ranks). */
#ifndef R2D_ATTN_V4
#define R2D_ATTN_V4 0
#endif
/* The fused attn_paged_gate_quant rows on the decode leg (gate, codes and scales as the merge's
 * epilogue), off unless the including unit's model declares them beside its unfused pair: the QSA
 * layers above, at both ratios. */
#ifndef R2D_ATTN_GQ
#define R2D_ATTN_GQ 0
#endif
/* The union form of the gated decode rows at prefill (g8_union_launch below), off unless the
 * including unit serves the QSA sparse attention (gqa12 over 4-token pages). */
#ifndef G8_UNION
#define G8_UNION 0
#endif
#ifndef G8_SYM_TAG
#define G8_SYM_TAG
#endif
#define GQ_JOIN_(a, b, c, d) a##b##c##d
#define GQ_JOIN(a, b, c, d)  GQ_JOIN_(a, b, c, d)
#define GQ_SYM(pre, suf)     GQ_JOIN(pre, R2D_ATTN_GQA, G8_SYM_TAG, suf)

#define G8_GQA         R2D_ATTN_GQA
/* KV page size in tokens; the kernel body is generic in it, so an including unit may override.
 * Qwen4-Exp's QSA uses 4: its indexer selects 4-token blocks, so the selection is just a block
 * table (docs/QSA.md). */
#ifndef G8_BLOCK_SIZE
#define G8_BLOCK_SIZE 16
#endif

/* Prefill warps a workgroup; a unit whose ratio does not divide 384 rows lowers it (the gqa7
 * unit: 21 warps, 48 query positions). */
#ifndef G8_P_NWARPS
#if (256 % R2D_ATTN_GQA) == 0
#define G8_P_NWARPS 16
#define G8_P_TILE   32
#else
#define G8_P_NWARPS 12
#define G8_P_TILE   16
#endif
#else
#ifndef G8_P_TILE
#define G8_P_TILE   48
#endif
#endif
#if (256 % R2D_ATTN_GQA) == 0
#define G8_P_NWARPS_256 16
#define G8_P_TILE_256   32
#else
#define G8_P_NWARPS_256 12
#define G8_P_TILE_256   16
#endif
// K prefetch 2 at head_dim 256, as in the h256/gqa6 prefill (P_OPT there): 4 spills the m-tile
// loop. The head_dim-128 set keeps prefetch 4, which fits.
#define G8_P_OPT_256 3954187
#define G8_P_OPT_128 3430923        // without O_KWIDE, prefetch 4
#define G8_P_OPT_64  G8_P_OPT_128

// ---- prefill -----------------------------------------------------------------------------------
template <int HEAD_DIM, int OPT, int KVP>
static int g8_prefill_launch(const R2dArgs* a, hipStream_t s) {
    if (a->head_dim != HEAD_DIM || a->block_size != G8_BLOCK_SIZE) return -1;
    if (a->q_heads / a->kv_heads != G8_GQA) return -2;
    // Split-KV when the caller set a->splits > 1 with scratch (r2d_prefill_split_setup).
    constexpr int NW = (HEAD_DIM == 256) ? G8_P_NWARPS_256 : G8_P_NWARPS;
    constexpr int TL = (HEAD_DIM == 256) ? G8_P_TILE_256   : G8_P_TILE;
    return r2d_prefill_launch<NW, TL, HEAD_DIM, G8_GQA, G8_BLOCK_SIZE, KVP, OPT>(a, s);
}
#define G8_SPLIT(HD, a, r)                                                                         \
    r2d_prefill_split_setup<((HD) == 256 ? G8_P_NWARPS_256 : G8_P_NWARPS),                         \
                            ((HD) == 256 ? G8_P_TILE_256   : G8_P_TILE), HD, G8_GQA>((a), (r))

// ============================================================== the plugin ABI entry points

/* The split-KV partials of the prefill rows (r2d_prefill_scratch in the body). */
#if R2D_ATTN_H256
extern "C" int64_t GQ_SYM(r2d_rad_attn_prefill_h256_gqa, _scratch)(const RadArgs* a) {
    return r2d_prefill_scratch<G8_P_NWARPS_256, G8_P_TILE_256, 256, G8_GQA>(a);
}
#endif
#if R2D_ATTN_H128
extern "C" int64_t GQ_SYM(r2d_rad_attn_prefill_h128_gqa, _scratch)(const RadArgs* a) {
    return r2d_prefill_scratch<G8_P_NWARPS, G8_P_TILE, 128, G8_GQA>(a);
}
#endif
#if R2D_ATTN_H64
extern "C" int64_t GQ_SYM(r2d_rad_attn_prefill_h64_gqa, _scratch)(const RadArgs* a) {
    return r2d_prefill_scratch<G8_P_NWARPS, G8_P_TILE, 64, G8_GQA>(a);
}
#endif

#if R2D_ATTN_H256
extern "C" int GQ_SYM(r2d_rad_attn_prefill_h256_gqa, _fp8)(const RadArgs* a, RadStream s) {
    R2dArgs r;
    const int rc = fill_paged(a, &r, 256);
    if (rc != RAD_OK) return rc;
    G8_SPLIT(256, a, &r);
    /* Absent descales mean 1.0, as on the gqa6 leg. */
    return g8_prefill_launch<256, G8_P_OPT_256, 0>(&r, (hipStream_t)s);
}
extern "C" int GQ_SYM(r2d_rad_attn_prefill_h256_gqa, _bf16)(const RadArgs* a, RadStream s) {
    R2dArgs r;
    const int rc = fill_paged(a, &r, 256);
    if (rc != RAD_OK) return rc;
    G8_SPLIT(256, a, &r);
    return g8_prefill_launch<256, G8_P_OPT_256, 1>(&r, (hipStream_t)s);
}
#endif
#if R2D_ATTN_H128
extern "C" int GQ_SYM(r2d_rad_attn_prefill_h128_gqa, _fp8)(const RadArgs* a, RadStream s) {
    R2dArgs r;
    const int rc = fill_paged(a, &r, 128);
    if (rc != RAD_OK) return rc;
    G8_SPLIT(128, a, &r);
    return g8_prefill_launch<128, G8_P_OPT_128, 0>(&r, (hipStream_t)s);
}
extern "C" int GQ_SYM(r2d_rad_attn_prefill_h128_gqa, _bf16)(const RadArgs* a, RadStream s) {
    R2dArgs r;
    const int rc = fill_paged(a, &r, 128);
    if (rc != RAD_OK) return rc;
    G8_SPLIT(128, a, &r);
    return g8_prefill_launch<128, G8_P_OPT_128, 1>(&r, (hipStream_t)s);
}
#endif
#if R2D_ATTN_H64
extern "C" int GQ_SYM(r2d_rad_attn_prefill_h64_gqa, _fp8)(const RadArgs* a, RadStream s) {
    R2dArgs r;
    const int rc = fill_paged(a, &r, 64);
    if (rc != RAD_OK) return rc;
    G8_SPLIT(64, a, &r);
    return g8_prefill_launch<64, G8_P_OPT_64, 0>(&r, (hipStream_t)s);
}
extern "C" int GQ_SYM(r2d_rad_attn_prefill_h64_gqa, _bf16)(const RadArgs* a, RadStream s) {
    R2dArgs r;
    const int rc = fill_paged(a, &r, 64);
    if (rc != RAD_OK) return rc;
    G8_SPLIT(64, a, &r);
    return g8_prefill_launch<64, G8_P_OPT_64, 1>(&r, (hipStream_t)s);
}
#endif

#if R2D_ATTN_H256 && R2D_ATTN_V4
/* ---- the fp8_v4 cache (a token's row 25 * 256 / 16 = 400 bytes: E4M3 K, int4 V, f16 scales) and
 * the k6_v4 cache (352 bytes: int6 K, int4 V), prefill. */
#define G8_V4_ENTRIES(TAG, ROWB, XOPT)                                                         \
extern "C" int GQ_SYM(r2d_rad_attn_prefill_h256_gqa, _##TAG)(const RadArgs* a, RadStream s) { \
    R2dArgs r;                                                                                \
    const int rc = fill_paged_row(a, &r, 256, ROWB);                                           \
    if (rc != RAD_OK) return rc;                                                               \
    G8_SPLIT(256, a, &r);                                                                      \
    return g8_prefill_launch<256, G8_P_OPT_256 | (XOPT), 0>(&r, (hipStream_t)s);               \
}                                                                                              \
extern "C" int64_t GQ_SYM(r2d_rad_attn_prefill_h256_gqa, _##TAG##_scratch)(const RadArgs* a) {\
    return r2d_prefill_scratch<G8_P_NWARPS_256, G8_P_TILE_256, 256, G8_GQA>(a, ROWB);         \
}
G8_V4_ENTRIES(fp8v4, 400, O_V4)
G8_V4_ENTRIES(k6v4, 352, O_V4 | O_K6)
#undef G8_V4_ENTRIES
#endif

// ============================================================== the split-KV decode leg
//
// The h256/gqa6 split law and its merge constants (r2d_attn_decode_h256_gqa6.hip). Gqa changes two
// things here: the decode verify width (64 / gqa query rows a workgroup) and the ratio the launch
// gates on. The option set is the h256 decode set for every geometry: libr4d's h128 decode set adds
// O_KRAW, a gfx12 K round the port does not instantiate, and its GPREV turns itself off at head_dim
// 128 anyway (a V prefetch there is past the three registers it fits in).
#define G8_D_OPT    R2D_D_OPT
/* q_len * gqa a single decode workgroup can hold: 64 unless the including unit raises it to 128
 * (eight row tiles: gqa 16 verifies seven drafts in the decode kernel) or lowers it (gqa 7: 63). */
#ifndef G8_MAX_DECODE_ROWS
#define G8_MAX_DECODE_ROWS 64
#endif

template <int HEAD_DIM, int KVP, int XOPT = 0>
/* The attention kernel and the merge; `gq` non-null adds the output gate and the quantiser to the
 * merge's epilogue (attn_paged_gate_quant). XOPT adds the cache-layout bits (O_V4, O_K6). */
static int g8_decode_launch(const R2dArgs* a, RadStream stream,
                            const R2dGateQuant* gq = nullptr) {
    return decode_launch<HEAD_DIM, G8_GQA, G8_BLOCK_SIZE, G8_D_OPT | XOPT, KVP, 0,
                         G8_MAX_DECODE_ROWS>(a, (hipStream_t)stream, gq);
}

/* Split-KV partial buffer size at declare time, from the band's upper bound (decode_scratch in the
 * body): parameters first, tensors the fallback. */
#if G8_UNION
static int64_t g8_union_scratch(const RadArgs* a);
#endif
static int64_t g8_decode_scratch(const RadArgs* a, int head_dim, long long row = 0) {
#if G8_UNION
    {
        const int64_t base = decode_scratch<256, G8_GQA, G8_BLOCK_SIZE, G8_D_OPT>(a, row);
        if (base < 0 || head_dim != 256) return base;
        return std::max<int64_t>(base, g8_union_scratch(a));
    }
#endif
#if R2D_ATTN_H256 && R2D_ATTN_H128
    return head_dim == 256 ? decode_scratch<256, G8_GQA, G8_BLOCK_SIZE, G8_D_OPT>(a, row)
                           : decode_scratch<128, G8_GQA, G8_BLOCK_SIZE, G8_D_OPT>(a, row);
#elif R2D_ATTN_H256
    (void)head_dim;
    return decode_scratch<256, G8_GQA, G8_BLOCK_SIZE, G8_D_OPT>(a, row);
#else
    (void)head_dim;
    return decode_scratch<128, G8_GQA, G8_BLOCK_SIZE, G8_D_OPT>(a, row);
#endif
}

static int g8_decode_common(const RadArgs* a, R2dArgs* r, int head_dim, long long row = 0) {
#if R2D_ATTN_H256 && R2D_ATTN_H128
    return head_dim == 256 ? decode_common<256, G8_GQA, G8_BLOCK_SIZE, G8_D_OPT>(a, r, row)
                           : decode_common<128, G8_GQA, G8_BLOCK_SIZE, G8_D_OPT>(a, r, row);
#elif R2D_ATTN_H256
    (void)head_dim;
    return decode_common<256, G8_GQA, G8_BLOCK_SIZE, G8_D_OPT>(a, r, row);
#else
    (void)head_dim;
    return decode_common<128, G8_GQA, G8_BLOCK_SIZE, G8_D_OPT>(a, r, row);
#endif
}

#if R2D_ATTN_H256
/* ---- attn_paged_gate_quant: attn_paged's eight operands, then the gate, the codes and their
 * per-128-column scales. A gated row's merge row is one (token, head) pair, so the gate is a
 * [T, n_head, head_dim] view of the [q|gate] projection whose (token, head) rows are one pitch
 * apart when the view narrowed the last axis alone (gate_quant_fp8's test, repeated here because
 * this unit cannot link that unit). */
enum { AP_GQ_G = AP_OUT + 1, AP_GQ_Q, AP_GQ_S };

[[maybe_unused]] static long long g8_gq_row_pitch(const RadTensor* t, long long width) {
    if (!t || t->rank < 1) return -1;
    if (t->shape[t->rank - 1] != width) return r2d_contig(t) ? width : -1;
    if (t->stride[t->rank - 1] != 1) return -1;
    if (t->rank == 1) return width;
    for (int i = (int)t->rank - 2; i >= 1; --i)
        if (t->stride[i - 1] != t->shape[i] * t->stride[i]) return -1;
    return t->stride[t->rank - 2];
}

/* The gate/codes/scales operands, validated as gate_quant_fp8 validates them: a bf16 gate, E4M3 (or
 * int8, for an int8 out projection) codes, f32 scales, act sigmoid, a scale group of 128. */
/* `rot`: attn_paged_gate_had_quant, whose codes are int8 in the rotated domain. */
[[maybe_unused]] static int g8_gate_quant_args(const RadArgs* a, const R2dArgs& r,
                                               R2dGateQuant* gq, bool rot = false) {
    const RadTensor* g = r2d_opt(a, AP_GQ_G);
    const RadTensor* q = r2d_opt(a, AP_GQ_Q);
    const RadTensor* s = r2d_opt(a, AP_GQ_S);
    if (!g || !q || !s) return R2D_NO(RAD_E_INVAL);
    if (g->dtype != RAD_BF16 || (q->dtype != RAD_F8E4M3 && q->dtype != RAD_I8) ||
        s->dtype != RAD_F32)
        return R2D_NO(RAD_E_DTYPE);
    if (rot && q->dtype != RAD_I8) return R2D_NO(RAD_E_DTYPE);
    const char* act = r2d_gets(a, "act");
    if (!act || std::strcmp(act, "sigmoid")) return R2D_NO(RAD_E_UNSUPPORTED);
    if (r2d_geti_or(a, "group", kR2dGqGroup) != kR2dGqGroup) return R2D_NO(RAD_E_SHAPE);
    const long long n = r.head_dim;
    if (n % kR2dGqGroup) return R2D_NO(RAD_E_SHAPE);
    const long long nkb  = n / kR2dGqGroup;
    const long long rows = (long long)r2d_q_total(r) * r.q_heads;
    if (r2d_numel(g) < rows * n || r2d_numel(q) < rows * n || r2d_numel(s) < rows * nkb)
        return R2D_NO(RAD_E_SHAPE);
    const long long gp = g8_gq_row_pitch(g, n), qp = g8_gq_row_pitch(q, n),
                    sp = g8_gq_row_pitch(s, nkb);
    if (gp < 0 || qp < 0 || sp < 0) return R2D_NO(RAD_E_STRIDE);
    /* The vector merge reads a lane's gate in one 16-byte access and stores its codes in one 8-byte
     * access. */
    if ((r2d_addr(g) & 15) || (gp % 8) || (r2d_addr(q) & 7) || (qp % 8))
        return R2D_NO(RAD_E_STRIDE);
    gq->g    = (const uint16_t*)r2d_addr(g);
    gq->q    = (uint8_t*)r2d_addr(q);
    gq->s    = (float*)r2d_addr(s);
    gq->g_ld = (unsigned)gp;
    gq->q_ld = (unsigned)qp;
    gq->s_ld = (unsigned)sp;
    gq->i8   = q->dtype == RAD_I8 ? 1 : 0;
    gq->rot  = rot ? 1 : 0;
    return RAD_OK;
}
#endif  /* R2D_ATTN_H256 */


#if G8_UNION && R2D_ATTN_GQ && R2D_ATTN_H256
/* ---- the QSA prefill form: query rows in groups, each group's pages read once -------------------
 *
 * At prefill the sparse attention is issued one row per query (docs/QSA.md), each row with its own
 * 513-entry selection, and the decode kernel serves a row alone: 12 live rows of a 32-row tile pair
 * and every selected page widened for them, so a 2048-row launch moved ~4.3 GB of K/V through the
 * caches for 103 GFLOP. Consecutive queries select mostly the same pages (on Flash-Next prose, five
 * consecutive rows' selections have ~1.5x one row's pages in their union), so here five rows are
 * one workgroup's "sequence" (60 of the kernel's 64 rows) over the union of their pages:
 *
 *   1. g8_union_plan_kernel, a block a group: the union in a fixed order (the rows in turn, each
 *      row's pages not yet in it in that row's table order; an LDS hash maps page -> union index)
 *      and a word a union page, four bits a row: the tokens of the page the row attends to (4, the
 *      row's own count of its last, partial page, or 0 when it did not select the page).
 *   2. r2d_attn_decode_kernel under O_UNION over (group, kv head), one split: the mask replaces
 *      the causal limit. 13.6 -> 6.5 ms a 2048-row call on an 8.9K prompt.
 *   3. the gated merge, per row, unchanged (each row's one partial).
 *
 * A row's softmax runs over its selected keys in union order rather than table order, so the bits
 * differ from the per-row form within rounding; the set, the scale and the epilogue are the same.
 * The page ids need not be ordered (a pool's free list need not be): the union is by lookup. */
constexpr int kG8UnionR = (G8_GQA == 6 || G8_GQA == 4) ? 8 : 5; /* rows/group: 48 at gqa 6 (8*6), 32 at gqa 4 (8*4), 60 at gqa 12 (5*12) */
constexpr int kG8UnionMinRows = 64;     /* below this the per-row form (decode) */
constexpr int kG8UnionMaxSp = 520;      /* the selection's pitch it plans for (topk + 1 = 513) */
constexpr int kG8UnionHashBits = (kG8UnionR > 5) ? 13 : 12;
constexpr int kG8UnionHash = 1 << kG8UnionHashBits; /* >= 1.5x largest union (8192 for R=8, 4096 for R=5) */
/* Keys a staging round: 32 ran ~1% faster end to end than 16 (8.9K prefill, 1590 against 1580
 * tok/s); in isolation the two are within 2%. */
#ifndef G8_UNION_TILE
#define G8_UNION_TILE 32
#endif
constexpr int kG8UnionTile = G8_UNION_TILE;
constexpr int kG8UnionUp = (kG8UnionR * kG8UnionMaxSp + 7) & ~7;

struct G8UnionPlan {
    int* u; uint32_t* m; int* gctx; int* cu; int* fs;
    long long bytes;
};
static G8UnionPlan g8_union_plan(void* base, long long rows, int up) {
    const long long G = (rows + kG8UnionR - 1) / kG8UnionR;
    G8UnionPlan p;
    int* w = (int*)base;
    p.u = w;                       w += G * up;
    p.m = (uint32_t*)w;            w += G * up;
    p.gctx = w;                    w += G;
    p.cu = w;                      w += G + 1;
    p.fs = w;                      w += rows;
    p.bytes = (long long)((char*)w - (char*)base);
    return p;
}

template <int HASH_BITS>
__device__ __forceinline__ uint32_t g8_union_hash(int pg) {
    return ((uint32_t)pg * 2654435761u) >> (32 - HASH_BITS);
}

template <int UNION_R, int HASH_BITS, int TILE>
__global__ __launch_bounds__(256) void g8_union_plan_kernel(
    const int* __restrict__ sel, int sp, const int* __restrict__ su, int rows, int up,
    int* __restrict__ U, uint32_t* __restrict__ M, int* __restrict__ gctx, int* __restrict__ cu,
    int* __restrict__ fs, int fsv) {
    constexpr int kHash = 1 << HASH_BITS;
    constexpr int kMaxUp = (UNION_R * kG8UnionMaxSp + 7) & ~7;
    constexpr bool kUseSm = (UNION_R <= 5);
    constexpr int kSmCap = 2048;
    __shared__ int hk[kHash];
    __shared__ uint16_t hv[kHash];
    __shared__ uint32_t sm[kUseSm ? kMaxUp : 1];
    __shared__ uint32_t sm_lo[kUseSm ? 1 : kSmCap];
    __shared__ int wcnt[8];
    __shared__ int s_base;
    const int g = blockIdx.x, tid = threadIdx.x, lane = tid & 31, wave = tid >> 5;
    for (int i = tid; i < kHash; i += 256) hk[i] = -1;
    if constexpr (kUseSm) {
        for (int i = tid; i < up; i += 256) sm[i] = 0u;
    }
    if (tid == 0) s_base = 0;
    __syncthreads();
    auto lookup = [&](int pg) {
        uint32_t h = g8_union_hash<HASH_BITS>(pg);
        for (;;) {
            const int k = hk[h];
            if (k == pg) return (int)hv[h];
            if (k == -1) return -1;
            h = (h + 1) & (kHash - 1);
        }
    };
    /* The union, row by row: a chunk's new pages are numbered by a block scan in table order. */
    for (int r = 0; r < UNION_R; ++r) {
        const int row = g * UNION_R + r;
        if (row >= rows) break;
        const int c = su[row];
        const int n = c > 0 ? min((c + 3) / 4, sp) : 0;
        for (int j0 = 0; j0 < n; j0 += 256) {
            const int j = j0 + tid;
            const int pg = j < n ? sel[(size_t)row * sp + j] : -1;
            const bool isnew = pg >= 0 && lookup(pg) < 0;
            const unsigned bal = (unsigned)__ballot(isnew);
            if (lane == 0) wcnt[wave] = __popc(bal);
            __syncthreads();
            int pre = 0, tot = 0;
#pragma unroll
            for (int w = 0; w < 8; ++w) { pre += w < wave ? wcnt[w] : 0; tot += wcnt[w]; }
            if (isnew) {
                const int idx = s_base + pre + __popc(bal & ((1u << lane) - 1u));
                U[(size_t)g * up + idx] = pg;
                uint32_t h = g8_union_hash<HASH_BITS>(pg);
                for (;;) {
                    const int prev = atomicCAS(&hk[h], -1, pg);
                    if (prev == -1) { hv[h] = (uint16_t)idx; break; }
                    if (prev == pg) break;
                    h = (h + 1) & (kHash - 1);
                }
            }
            __syncthreads();
            if (tid == 0) s_base += tot;
            __syncthreads();
        }
    }
    const int cnt = s_base;
    const int padded = (cnt + TILE / 4 - 1) & ~(TILE / 4 - 1);
    const int sm_lim = kUseSm ? 0 : min(padded, kSmCap);
    if constexpr (!kUseSm) {
        for (int i = tid; i < sm_lim; i += 256) sm_lo[i] = 0u;
        if (padded > kSmCap) {
            for (int i = kSmCap + tid; i < padded; i += 256) M[(size_t)g * up + i] = 0u;
            __threadfence();
        }
        __syncthreads();
    }
    /* Each row's tokens of each of its pages, four bits a row. */
    for (int r = 0; r < UNION_R; ++r) {
        const int row = g * UNION_R + r;
        if (row >= rows) break;
        const int c = su[row];
        const int n = c > 0 ? min((c + 3) / 4, sp) : 0;
        for (int j = tid; j < n; j += 256) {
            const int pg = sel[(size_t)row * sp + j];
            if (pg < 0) continue;
            const int u = lookup(pg);
            const int tk = j == n - 1 ? min(c - 4 * j, 4) : 4;
            if constexpr (kUseSm)
                atomicOr(&sm[u], (uint32_t)tk << (4 * r));
            else if (u < kSmCap)
                atomicOr(&sm_lo[u], (uint32_t)tk << (4 * r));
            else
                atomicOr(&M[(size_t)g * up + u], (uint32_t)tk << (4 * r));
        }
        if (tid == 0) fs[row] = c > 0 ? fsv : 0;
    }
    if constexpr (kUseSm) {
        __syncthreads();
        for (int i = tid; i < padded; i += 256) M[(size_t)g * up + i] = i < cnt ? sm[i] : 0u;
    } else {
        __syncthreads();
        for (int i = tid; i < sm_lim; i += 256) M[(size_t)g * up + i] = sm_lo[i];
    }
    if (tid == 0) {
        gctx[g] = 4 * cnt;
        cu[g] = g * UNION_R;
        if (g == (int)gridDim.x - 1) cu[g + 1] = rows;
    }
}

/* Declare-time bytes: the per-row partials at one split for max_seqs rows, the plan after them. */
static int64_t g8_union_scratch(const RadArgs* a) {
    const long long n_head = r2d_geti_or(a, "n_head", 0), rows = r2d_geti_or(a, "max_seqs", 0);
    if (n_head <= 0 || rows < kG8UnionMinRows) return 0;
    const long long part = rows * n_head * (256 * 2 + 8);
    return (int64_t)(((part + 255) & ~255LL) + g8_union_plan(nullptr, rows, kG8UnionUp).bytes);
}

/* 1 when the launch is not the union form's (the per-row form takes it), else 0 or the error. */
static int g8_union_launch(const R2dArgs* a, long long scratch_bytes, RadStream stream,
                           const R2dGateQuant* gq) {
    if (a->cu_q || a->q_len != 1 || a->num_seqs < kG8UnionMinRows || a->k_descale ||
        a->v_descale || a->window != 0 || a->kv_rep > 1 || a->q_ld != 0 || a->chain ||
        a->head_dim != 256 || a->block_size != 4 || a->kv_heads <= 0 ||
        a->q_heads / a->kv_heads != G8_GQA || a->max_blocks > kG8UnionMaxSp || a->splits > 1)
        return 1;
    constexpr int TILE = R2D_D_TILE, JPB = R2D_D_JPB;
    constexpr int PF16 = (G8_D_OPT & O_PF16) ? 1 : 0;
    static_assert(PF16, "the partials are f16");
    const long long rows = a->num_seqs, G = (rows + kG8UnionR - 1) / kG8UnionR;
    const int up = (kG8UnionR * a->max_blocks + 7) & ~7;
    const long long part = rows * a->q_heads * (256 * 2 + 8);
    const long long off = (part + 255) & ~255LL;
    G8UnionPlan pl = g8_union_plan((char*)a->scratch + off, rows, up);
    if (!a->scratch || off + pl.bytes > scratch_bytes) return 1;
    hipStream_t s = (hipStream_t)stream;

    hipLaunchKernelGGL((g8_union_plan_kernel<kG8UnionR, kG8UnionHashBits, kG8UnionTile>),
                       dim3((unsigned)G), dim3(256), 0, s, a->block_table,
                       a->max_blocks, a->seqused_k, (int)rows, up, pl.u, pl.m, pl.gctx, pl.cu, pl.fs,
                       TILE);
    CHK8();
    R2dArgs u = *a;
    u.num_seqs = (int)G;
    u.q_len = kG8UnionR;
    u.cu_q = pl.cu;
    u.total_q = (int)rows;
    u.block_table = pl.u;
    u.max_blocks = up;
    u.seqused_k = pl.gctx;
    u.umask = pl.m;
    u.splits = 1;
    hipLaunchKernelGGL((r2d_attn_decode_kernel<4, kG8UnionTile, 256, G8_GQA, 4, 0, G8_D_OPT | O_UNION>),
                       dim3(1, a->kv_heads, (unsigned)G), dim3(4 * r2d_dec_ds(256) * 32), 0, s, u, 1);
    CHK8();
    /* The merge reads one partial a row: `fs` gives a live row one tile of context. */
    R2dArgs m = *a;
    m.seqused_k = pl.fs;
    const int jobs = (int)rows * a->q_heads, blocks = (jobs + JPB - 1) / JPB;
    if (gq->i8)
        hipLaunchKernelGGL((r2d_attn_splitkv_combine_vec_gq_kernel<256, 4, PF16, JPB, 0, 2>),
                           dim3(blocks), dim3(32 * JPB), 0, s, m, 1, TILE, *gq);
    else
        hipLaunchKernelGGL((r2d_attn_splitkv_combine_vec_gq_kernel<256, 4, PF16, JPB, 0, 1>),
                           dim3(blocks), dim3(32 * JPB), 0, s, m, 1, TILE, *gq);
    CHK8();
    return 0;
}

#if (G8_GQA == 6 || G8_GQA == 4) && G8_BLOCK_SIZE == 4
/* Native non-DPP i8 union kernel for gfx1030 (gqa6 or gqa4, bs4, head_dim 256):
 * 8 waves per 8-row group = 1 token per wave, R_QH = G8_GQA/2 Q-heads per half-wave,
 * lane owns 16 dims of head_dim=256 so epilogue gate + FWHT + quant run directly in registers. */
template <int GQ, int GQA = G8_GQA>
__global__ __launch_bounds__(256)
__attribute__((amdgpu_waves_per_eu(4, 8)))
void r2d_attn_qsa_union_i8_kernel(const R2dArgs a, const R2dGateQuant gq) {
    static_assert(kG8UnionR == 8, "8 waves serves 8 query rows x G8_GQA heads");
    constexpr int R_QH = GQA / 2;
    __shared__ uint4 sK[2][16][32];
    __shared__ uint4 sV0[2][8][32];
    __shared__ uint4 sV1[2][8][32];

    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int w = (int)__builtin_amdgcn_readfirstlane((int)(tid >> 5)); /* wave-uniform SGPR 0..7 */
    const int kvh = blockIdx.y;
    const int g = blockIdx.z;
    const int rows = a.total_q;
    const int cnt = a.seqused_k[g] >> 2;
    const int ntiles = (cnt + 3) >> 2;

    const int tok_g = g * 8 + w;
    const int tok = min(tok_g, rows - 1);
    const int h16 = (lane >> 4) & 1;
    const int l16 = lane & 15;
    const float mul = a.scale * 1.44269504089f;

    uint32_t qf[R_QH][8];
#pragma unroll
    for (int r = 0; r < R_QH; ++r) {
        const int qhead = kvh * GQA + h16 * R_QH + r;
        const size_t job = (size_t)tok * a.q_heads + qhead;
        const uint4 qraw0 = *(const uint4*)((const uint16_t*)a.q + job * 256 + l16 * 8);
        const uint4 qraw1 = *(const uint4*)((const uint16_t*)a.q + job * 256 + (l16 + 16) * 8);
        qf[r][0] = r2d_attn_qcvt<DT16<1>, 1, 1>(qraw0.x, mul);
        qf[r][1] = r2d_attn_qcvt<DT16<1>, 1, 1>(qraw0.y, mul);
        qf[r][2] = r2d_attn_qcvt<DT16<1>, 1, 1>(qraw0.z, mul);
        qf[r][3] = r2d_attn_qcvt<DT16<1>, 1, 1>(qraw0.w, mul);
        qf[r][4] = r2d_attn_qcvt<DT16<1>, 1, 1>(qraw1.x, mul);
        qf[r][5] = r2d_attn_qcvt<DT16<1>, 1, 1>(qraw1.y, mul);
        qf[r][6] = r2d_attn_qcvt<DT16<1>, 1, 1>(qraw1.z, mul);
        qf[r][7] = r2d_attn_qcvt<DT16<1>, 1, 1>(qraw1.w, mul);
    }

    float acc[R_QH][16];
    float m_ref[R_QH], l_i[R_QH], off[R_QH];
#pragma unroll
    for (int r = 0; r < R_QH; ++r) {
#pragma unroll
        for (int d = 0; d < 16; ++d) acc[r][d] = 0.0f;
        m_ref[r] = -3.0e38f;
        l_i[r]   = 0.0f;
        off[r]   = DT16<1>::SHIFT + 3.0e38f;
    }

    if (ntiles > 0) {
        const uint8_t* kv_base = (const uint8_t*)a.kv + (size_t)kvh * a.kv_head_stride;
        const int* U = a.block_table + (size_t)g * a.max_blocks;
        const int h8 = (l16 >> 3) & 1;
        const int h4 = (l16 >> 2) & 1;

        auto load_kv = [&](int ti, uint2& ka, uint2& kb, uint2& kc, uint2& kd,
                           uint32_t& ksa, uint32_t& ksb, uint32_t& ks_v) {
            const int p0 = ti << 2;
            const int pg = U[min(p0 + (w >> 1), cnt - 1)];
            const size_t slot0 = (size_t)pg * a.kv_block_stride + (size_t)(2 * (w & 1)) * 516;
            const size_t slot1 = slot0 + 516;
            ka = *(const uint2*)(kv_base + slot0 + lane * 8);
            ksa = *(const uint16_t*)(kv_base + slot0 + 512);
            kb = *(const uint2*)(kv_base + slot1 + lane * 8);
            ksb = *(const uint16_t*)(kv_base + slot1 + 512);
            kc = *(const uint2*)(kv_base + slot0 + 256 + lane * 8);
            const uint32_t vsc = *(const uint16_t*)(kv_base + slot0 + 514);
            kd = *(const uint2*)(kv_base + slot1 + 256 + lane * 8);
            const uint32_t vsd = *(const uint16_t*)(kv_base + slot1 + 514);
            ks_v = vsc | (vsd << 16);
        };

        auto store_kv = [&](int buf, const uint2& ka, const uint2& kb, const uint2& kc, const uint2& kd,
                            uint32_t ksa, uint32_t ksb, uint32_t ks_v) {
            uint32_t wk0[4], wk1[4];
            i8x8_to_f16x4w(ka, ksa | (ksa << 16), wk0);
            i8x8_to_f16x4w(kb, ksb | (ksb << 16), wk1);
            sK[buf][2 * w + 0][lane] = make_uint4(wk0[0], wk0[1], wk0[2], wk0[3]);
            sK[buf][2 * w + 1][lane] = make_uint4(wk1[0], wk1[1], wk1[2], wk1[3]);

            const uint32_t vsc = ks_v & 0xFFFFu;
            const uint32_t vsd = ks_v >> 16;
            uint32_t ve[4], vo[4];
            i8x8_to_f16x4w(kc, vsc | (vsc << 16), ve);
            i8x8_to_f16x4w(kd, vsd | (vsd << 16), vo);
            sV0[buf][w][lane] = make_uint4(
                __builtin_amdgcn_perm(vo[0], ve[0], 0x05040100u),
                __builtin_amdgcn_perm(vo[0], ve[0], 0x07060302u),
                __builtin_amdgcn_perm(vo[1], ve[1], 0x05040100u),
                __builtin_amdgcn_perm(vo[1], ve[1], 0x07060302u));
            sV1[buf][w][lane] = make_uint4(
                __builtin_amdgcn_perm(vo[2], ve[2], 0x05040100u),
                __builtin_amdgcn_perm(vo[2], ve[2], 0x07060302u),
                __builtin_amdgcn_perm(vo[3], ve[3], 0x05040100u),
                __builtin_amdgcn_perm(vo[3], ve[3], 0x07060302u));
        };

        uint2 ka{}, kb{}, kc{}, kd{};
        uint32_t ksa = 0, ksb = 0, ks_v = 0;
        load_kv(0, ka, kb, kc, kd, ksa, ksb, ks_v);
        store_kv(0, ka, kb, kc, kd, ksa, ksb, ks_v);
        lds_barrier();
        if (ntiles > 1)
            load_kv(1, ka, kb, kc, kd, ksa, ksb, ks_v);

#pragma unroll 1
        for (int ti = 0; ti < ntiles; ++ti) {
            const int buf = ti & 1;
            const uint32_t* ump = a.umask + (size_t)g * a.max_blocks + (ti << 2);
            const uint32_t um0 = (uint32_t)__builtin_amdgcn_readfirstlane((int)ump[0]);
            const uint32_t um1 = (uint32_t)__builtin_amdgcn_readfirstlane((int)ump[1]);
            const uint32_t um2 = (uint32_t)__builtin_amdgcn_readfirstlane((int)ump[2]);
            const uint32_t um3 = (uint32_t)__builtin_amdgcn_readfirstlane((int)ump[3]);
            const uint32_t sh = 4u * (uint32_t)w;
            const uint32_t tk0 = (uint32_t)__builtin_amdgcn_readfirstlane((int)((um0 >> sh) & 15u));
            const uint32_t tk1 = (uint32_t)__builtin_amdgcn_readfirstlane((int)((um1 >> sh) & 15u));
            const uint32_t tk2 = (uint32_t)__builtin_amdgcn_readfirstlane((int)((um2 >> sh) & 15u));
            const uint32_t tk3 = (uint32_t)__builtin_amdgcn_readfirstlane((int)((um3 >> sh) & 15u));

            if ((tk0 | tk1 | tk2 | tk3) != 0u) {
                float sc[R_QH];
#pragma unroll
                for (int r = 0; r < R_QH; ++r) sc[r] = -INFINITY;

                auto qk_page = [&](int pg, uint32_t tk) {
                    float p[R_QH][4];
#pragma unroll
                    for (int k = 0; k < 4; ++k) {
                        const uint4 kd0 = sK[buf][pg * 4 + k][l16];
#pragma unroll
                        for (int r = 0; r < R_QH; ++r) {
                            float d = 0.0f;
                            d = __builtin_amdgcn_fdot2(__builtin_bit_cast(v2hf_dt, qf[r][0]), __builtin_bit_cast(v2hf_dt, kd0.x), d, false);
                            d = __builtin_amdgcn_fdot2(__builtin_bit_cast(v2hf_dt, qf[r][1]), __builtin_bit_cast(v2hf_dt, kd0.y), d, false);
                            d = __builtin_amdgcn_fdot2(__builtin_bit_cast(v2hf_dt, qf[r][2]), __builtin_bit_cast(v2hf_dt, kd0.z), d, false);
                            d = __builtin_amdgcn_fdot2(__builtin_bit_cast(v2hf_dt, qf[r][3]), __builtin_bit_cast(v2hf_dt, kd0.w), d, false);
                            p[r][k] = d;
                        }
                        const uint4 kd1 = sK[buf][pg * 4 + k][l16 + 16];
#pragma unroll
                        for (int r = 0; r < R_QH; ++r) {
                            float d = p[r][k];
                            d = __builtin_amdgcn_fdot2(__builtin_bit_cast(v2hf_dt, qf[r][4]), __builtin_bit_cast(v2hf_dt, kd1.x), d, false);
                            d = __builtin_amdgcn_fdot2(__builtin_bit_cast(v2hf_dt, qf[r][5]), __builtin_bit_cast(v2hf_dt, kd1.y), d, false);
                            d = __builtin_amdgcn_fdot2(__builtin_bit_cast(v2hf_dt, qf[r][6]), __builtin_bit_cast(v2hf_dt, kd1.z), d, false);
                            d = __builtin_amdgcn_fdot2(__builtin_bit_cast(v2hf_dt, qf[r][7]), __builtin_bit_cast(v2hf_dt, kd1.w), d, false);
                            p[r][k] = d;
                        }
                    }
#pragma unroll
                    for (int r = 0; r < R_QH; ++r) {
                        float q2[2];
#pragma unroll
                        for (int j = 0; j < 2; ++j) {
                            const float keep = h8 ? p[r][2 + j] : p[r][j];
                            const float send = h8 ? p[r][j] : p[r][2 + j];
                            q2[j] = keep + r2d_xor_lane<8>(send);
                        }
                        float q1 = (h4 ? q2[1] : q2[0]) + r2d_xor_lane<4>(h4 ? q2[0] : q2[1]);
                        q1 += r2d_xor_lane<2>(q1);
                        q1 += r2d_xor_lane<1>(q1);
                        if ((l16 & 3) == pg && (uint32_t)(l16 >> 2) < tk) sc[r] = q1;
                    }
                };

                if (tk0) qk_page(0, tk0);
                if (tk1) qk_page(1, tk1);
                if (tk2) qk_page(2, tk2);
                if (tk3) qk_page(3, tk3);

                uint32_t p_pk[R_QH];
#pragma unroll
                for (int r = 0; r < R_QH; ++r) {
                    float rmax = sc[r];
                    rmax = fmaxf(rmax, r2d_xor_lane<8>(rmax));
                    rmax = fmaxf(rmax, r2d_xor_lane<4>(rmax));
                    rmax = fmaxf(rmax, r2d_xor_lane<2>(rmax));
                    rmax = fmaxf(rmax, r2d_xor_lane<1>(rmax));
                    if (rmax > m_ref[r] + DT16<1>::GROW) {
                        const float mnew = fmaxf(rmax, -3.0e38f);
                        const float alpha = ex2(m_ref[r] - mnew);
#pragma unroll
                        for (int d = 0; d < 16; ++d) acc[r][d] *= alpha;
                        l_i[r] *= alpha;
                        m_ref[r] = mnew;
                        off[r]   = DT16<1>::SHIFT - mnew;
                    }
                    const float pv = ex2(sc[r] + off[r]);
                    float lsum = pv;
                    lsum += r2d_xor_lane<8>(lsum);
                    lsum += r2d_xor_lane<4>(lsum);
                    lsum += r2d_xor_lane<2>(lsum);
                    lsum += r2d_xor_lane<1>(lsum);
                    l_i[r] += lsum;
                    p_pk[r] = DT16<1>::pk(pv, r2d_xor_lane<4>(pv));
                }
                __builtin_amdgcn_sched_barrier(0);

                auto pv_pair = [&](int m, int src_lane) {
                    v2hf_dt ps[R_QH];
#pragma unroll
                    for (int r = 0; r < R_QH; ++r)
                        ps[r] = __builtin_bit_cast(v2hf_dt, (uint32_t)__shfl((int)p_pk[r], src_lane));
                    {
                        const uint4 vp0a = sV0[buf][m][l16];
                        const uint4 vp1a = sV1[buf][m][l16];
#pragma unroll
                        for (int r = 0; r < R_QH; ++r) {
                            acc[r][0] = __builtin_amdgcn_fdot2(ps[r], __builtin_bit_cast(v2hf_dt, vp0a.x), acc[r][0], false);
                            acc[r][1] = __builtin_amdgcn_fdot2(ps[r], __builtin_bit_cast(v2hf_dt, vp0a.y), acc[r][1], false);
                            acc[r][2] = __builtin_amdgcn_fdot2(ps[r], __builtin_bit_cast(v2hf_dt, vp0a.z), acc[r][2], false);
                            acc[r][3] = __builtin_amdgcn_fdot2(ps[r], __builtin_bit_cast(v2hf_dt, vp0a.w), acc[r][3], false);
                            acc[r][4] = __builtin_amdgcn_fdot2(ps[r], __builtin_bit_cast(v2hf_dt, vp1a.x), acc[r][4], false);
                            acc[r][5] = __builtin_amdgcn_fdot2(ps[r], __builtin_bit_cast(v2hf_dt, vp1a.y), acc[r][5], false);
                            acc[r][6] = __builtin_amdgcn_fdot2(ps[r], __builtin_bit_cast(v2hf_dt, vp1a.z), acc[r][6], false);
                            acc[r][7] = __builtin_amdgcn_fdot2(ps[r], __builtin_bit_cast(v2hf_dt, vp1a.w), acc[r][7], false);
                        }
                    }
                    {
                        const uint4 vp0b = sV0[buf][m][l16 + 16];
                        const uint4 vp1b = sV1[buf][m][l16 + 16];
#pragma unroll
                        for (int r = 0; r < R_QH; ++r) {
                            acc[r][8]  = __builtin_amdgcn_fdot2(ps[r], __builtin_bit_cast(v2hf_dt, vp0b.x), acc[r][8], false);
                            acc[r][9]  = __builtin_amdgcn_fdot2(ps[r], __builtin_bit_cast(v2hf_dt, vp0b.y), acc[r][9], false);
                            acc[r][10] = __builtin_amdgcn_fdot2(ps[r], __builtin_bit_cast(v2hf_dt, vp0b.z), acc[r][10], false);
                            acc[r][11] = __builtin_amdgcn_fdot2(ps[r], __builtin_bit_cast(v2hf_dt, vp0b.w), acc[r][11], false);
                            acc[r][12] = __builtin_amdgcn_fdot2(ps[r], __builtin_bit_cast(v2hf_dt, vp1b.x), acc[r][12], false);
                            acc[r][13] = __builtin_amdgcn_fdot2(ps[r], __builtin_bit_cast(v2hf_dt, vp1b.y), acc[r][13], false);
                            acc[r][14] = __builtin_amdgcn_fdot2(ps[r], __builtin_bit_cast(v2hf_dt, vp1b.z), acc[r][14], false);
                            acc[r][15] = __builtin_amdgcn_fdot2(ps[r], __builtin_bit_cast(v2hf_dt, vp1b.w), acc[r][15], false);
                        }
                    }
                };

                if (tk0) {
                    pv_pair(0, (lane & 16) + 0);
                    if (tk0 > 2u) pv_pair(1, (lane & 16) + 8);
                }
                if (tk1) {
                    pv_pair(2, (lane & 16) + 1);
                    if (tk1 > 2u) pv_pair(3, (lane & 16) + 9);
                }
                if (tk2) {
                    pv_pair(4, (lane & 16) + 2);
                    if (tk2 > 2u) pv_pair(5, (lane & 16) + 10);
                }
                if (tk3) {
                    pv_pair(6, (lane & 16) + 3);
                    if (tk3 > 2u) pv_pair(7, (lane & 16) + 11);
                }
            }
            if (ti + 1 < ntiles) {
                store_kv(buf ^ 1, ka, kb, kc, kd, ksa, ksb, ks_v);
                lds_barrier();
                if (ti + 2 < ntiles)
                    load_kv(ti + 2, ka, kb, kc, kd, ksa, ksb, ks_v);
            }
        }
    }

    if (tok_g >= rows) return;
#pragma unroll
    for (int r = 0; r < R_QH; ++r) {
        const int qhead = kvh * GQA + h16 * R_QH + r;
        const size_t job = (size_t)tok_g * a.q_heads + qhead;
        const float lr = l_i[r];
        const float inv = lr > 0.0f ? (1.0f / lr) : 0.0f;
        uint16_t ob0[8], ob1[8];
#pragma unroll
        for (int d = 0; d < 8; ++d) {
            ob0[d] = f32_to_bf16(lr > 0.0f ? acc[r][d] * inv : 0.0f);
            ob1[d] = f32_to_bf16(lr > 0.0f ? acc[r][8 + d] * inv : 0.0f);
        }
        uint16_t* outp0 = (uint16_t*)a.out + job * 256 + l16 * 8;
        uint16_t* outp1 = (uint16_t*)a.out + job * 256 + (l16 + 16) * 8;
        if constexpr (!GQ) {
            *(uint4*)outp0 = make_uint4(
                (uint32_t)ob0[0] | ((uint32_t)ob0[1] << 16),
                (uint32_t)ob0[2] | ((uint32_t)ob0[3] << 16),
                (uint32_t)ob0[4] | ((uint32_t)ob0[5] << 16),
                (uint32_t)ob0[6] | ((uint32_t)ob0[7] << 16));
            *(uint4*)outp1 = make_uint4(
                (uint32_t)ob1[0] | ((uint32_t)ob1[1] << 16),
                (uint32_t)ob1[2] | ((uint32_t)ob1[3] << 16),
                (uint32_t)ob1[4] | ((uint32_t)ob1[5] << 16),
                (uint32_t)ob1[6] | ((uint32_t)ob1[7] << 16));
        } else {
            const uint4 gi0 = *(const uint4*)(gq.g + job * gq.g_ld + l16 * 8);
            const uint4 gi1 = *(const uint4*)(gq.g + job * gq.g_ld + (l16 + 16) * 8);
            const uint16_t gw0[8] = {
                (uint16_t)(gi0.x & 0xFFFFu), (uint16_t)(gi0.x >> 16),
                (uint16_t)(gi0.y & 0xFFFFu), (uint16_t)(gi0.y >> 16),
                (uint16_t)(gi0.z & 0xFFFFu), (uint16_t)(gi0.z >> 16),
                (uint16_t)(gi0.w & 0xFFFFu), (uint16_t)(gi0.w >> 16)
            };
            const uint16_t gw1[8] = {
                (uint16_t)(gi1.x & 0xFFFFu), (uint16_t)(gi1.x >> 16),
                (uint16_t)(gi1.y & 0xFFFFu), (uint16_t)(gi1.y >> 16),
                (uint16_t)(gi1.z & 0xFFFFu), (uint16_t)(gi1.z >> 16),
                (uint16_t)(gi1.w & 0xFFFFu), (uint16_t)(gi1.w >> 16)
            };
            uint16_t ow0[8], ow1[8];
            float v0[8], v1[8];
            float m0 = 0.0f, m1 = 0.0f;
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                ow0[j] = r2d_gq_gate(gw0[j], ob0[j]);
                ow1[j] = r2d_gq_gate(gw1[j], ob1[j]);
                v0[j] = bf16_to_f32(ow0[j]);
                v1[j] = bf16_to_f32(ow1[j]);
                if constexpr (GQ != 3) {
                    m0 = fmaxf(m0, fabsf(v0[j]));
                    m1 = fmaxf(m1, fabsf(v1[j]));
                }
            }
            *(uint4*)outp0 = make_uint4(
                (uint32_t)ow0[0] | ((uint32_t)ow0[1] << 16),
                (uint32_t)ow0[2] | ((uint32_t)ow0[3] << 16),
                (uint32_t)ow0[4] | ((uint32_t)ow0[5] << 16),
                (uint32_t)ow0[6] | ((uint32_t)ow0[7] << 16));
            *(uint4*)outp1 = make_uint4(
                (uint32_t)ow1[0] | ((uint32_t)ow1[1] << 16),
                (uint32_t)ow1[2] | ((uint32_t)ow1[3] << 16),
                (uint32_t)ow1[4] | ((uint32_t)ow1[5] << 16),
                (uint32_t)ow1[6] | ((uint32_t)ow1[7] << 16));
            if constexpr (GQ == 3) {
                r2d_fwht_part<8, 16>(v0, l16);
                r2d_fwht_part<8, 16>(v1, l16);
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    m0 = fmaxf(m0, fabsf(v0[j]));
                    m1 = fmaxf(m1, fabsf(v1[j]));
                }
            }
            m0 = fmaxf(m0, r2d_xor_lane<8>(m0));
            m0 = fmaxf(m0, r2d_xor_lane<4>(m0));
            m0 = fmaxf(m0, r2d_xor_lane<2>(m0));
            m0 = fmaxf(m0, r2d_xor_lane<1>(m0));
            m1 = fmaxf(m1, r2d_xor_lane<8>(m1));
            m1 = fmaxf(m1, r2d_xor_lane<4>(m1));
            m1 = fmaxf(m1, r2d_xor_lane<2>(m1));
            m1 = fmaxf(m1, r2d_xor_lane<1>(m1));
            const float sc0 = m0 > 0.0f ? m0 * (1.0f / q8_top<GQ >= 2>()) : 1.0f;
            const float sc1 = m1 > 0.0f ? m1 * (1.0f / q8_top<GQ >= 2>()) : 1.0f;
            if (l16 == 0) {
                gq.s[job * gq.s_ld + 0] = sc0;
                gq.s[job * gq.s_ld + 1] = sc1;
            }
            const float qinv0 = 1.0f / sc0, qinv1 = 1.0f / sc1;
            *(uint2*)(gq.q + job * gq.q_ld + l16 * 8) = make_uint2(
                q8_pack4<GQ >= 2>(v0[0], v0[1], v0[2], v0[3], qinv0),
                q8_pack4<GQ >= 2>(v0[4], v0[5], v0[6], v0[7], qinv0));
            *(uint2*)(gq.q + job * gq.q_ld + (l16 + 16) * 8) = make_uint2(
                q8_pack4<GQ >= 2>(v1[0], v1[1], v1[2], v1[3], qinv1),
                q8_pack4<GQ >= 2>(v1[4], v1[5], v1[6], v1[7], qinv1));
        }
    }
}

static int g8_union_i8_launch(const R2dArgs* a, long long scratch_bytes, RadStream stream,
                              const R2dGateQuant* gq) {
    if (!gq || a->cu_q || a->q_len != 1 || a->num_seqs < kG8UnionMinRows || a->k_descale ||
        a->v_descale || a->window != 0 || a->kv_rep > 1 || a->q_ld != 0 || a->chain ||
        a->head_dim != 256 || a->block_size != 4 || a->kv_heads <= 0 ||
        a->q_heads / a->kv_heads != G8_GQA || a->max_blocks > kG8UnionMaxSp || a->splits > 1)
        return 1;
    const long long rows = a->num_seqs, G = (rows + kG8UnionR - 1) / kG8UnionR;
    const int up = (kG8UnionR * a->max_blocks + 7) & ~7;
    G8UnionPlan pl = g8_union_plan(a->scratch, rows, up);
    if (!a->scratch || pl.bytes > scratch_bytes) return 1;
    hipStream_t s = (hipStream_t)stream;

    hipLaunchKernelGGL((g8_union_plan_kernel<kG8UnionR, kG8UnionHashBits, kG8UnionTile>),
                       dim3((unsigned)G), dim3(256), 0, s, a->block_table,
                       a->max_blocks, a->seqused_k, (int)rows, up, pl.u, pl.m, pl.gctx, pl.cu,
                       pl.fs, kG8UnionTile);
    CHK8();
    R2dArgs u = *a;
    u.num_seqs = (int)G;
    u.total_q = (int)rows;
    u.block_table = pl.u;
    u.max_blocks = up;
    u.seqused_k = pl.gctx;
    u.umask = pl.m;
    u.splits = 1;
    if (gq->rot)
        hipLaunchKernelGGL((r2d_attn_qsa_union_i8_kernel<3, G8_GQA>), dim3(1, a->kv_heads, (unsigned)G),
                           dim3(256), 0, s, u, *gq);
    else if (gq->i8)
        hipLaunchKernelGGL((r2d_attn_qsa_union_i8_kernel<2, G8_GQA>), dim3(1, a->kv_heads, (unsigned)G),
                           dim3(256), 0, s, u, *gq);
    else
        hipLaunchKernelGGL((r2d_attn_qsa_union_i8_kernel<1, G8_GQA>), dim3(1, a->kv_heads, (unsigned)G),
                           dim3(256), 0, s, u, *gq);
    CHK8();
    return 0;
}
#endif  /* (G8_GQA == 6 || G8_GQA == 4) && G8_BLOCK_SIZE == 4 */
#endif  /* G8_UNION && R2D_ATTN_GQ && R2D_ATTN_H256 */

#if R2D_ATTN_GQ && R2D_ATTN_H256 && (G8_GQA == 6 || G8_GQA == 4) && G8_BLOCK_SIZE == 4
/* Native non-DPP v_dot2c_f32_f16 split-KV paged decode for i8 KV (head_dim=256, bs=4, gqa=4/6):
 * reuses r2d_attn_qsa_union_i8_kernel's 16 KiB double-buffered sK/sV0/sV1 and fdot2 QK/PV math
 * across q_len = 1..8, num_seqs >= 1, causal + spec_parent tree masks, and chain. */
template <int GQ, bool SPLIT>
__device__ __forceinline__
void r2d_attn_decode_i8_fdot2_body(const R2dArgs& a, int splits, const R2dGateQuant& gq) {
    __shared__ uint4 sK[2][16][32];
    __shared__ uint4 sV0[2][8][32];
    __shared__ uint4 sV1[2][8][32];
    __shared__ int s_tpar[8];

    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int w = (int)__builtin_amdgcn_readfirstlane((int)(tid >> 5));
    const int sp = blockIdx.x;
    const int kvh = blockIdx.y;
    const int seq = blockIdx.z;
    const int ctx = a.seqused_k[seq];
    if (ctx <= 0) return;

    const int qoff = r2d_q_off(a.cu_q, seq, a.q_len);
    const int qlen = r2d_q_len(a.cu_q, seq, a.q_len);
    if (qlen <= 0) return;

    const int ntl = r2d_attn_tiles(ctx, R2D_D_TILE);
    const int tps = (ntl + splits - 1) / splits;
    const int t_lo = sp * tps;
    if (t_lo >= ntl) return;
    const int t_hi = min(t_lo + tps, ntl);
    const int ntiles = t_hi - t_lo;
    const int cnt = (ctx + 3) >> 2;

    if (a.spec_parent) {
        for (int r = tid; r < qlen && r < 8; r += (G8_GQA * 2 * 32))
            s_tpar[r] = a.spec_parent[qoff + r];
        __syncthreads();
    }

    const int qh = w >> 1;
    const int r_half = w & 1;
    const int qhead = kvh * G8_GQA + qh;
    const float mul = a.scale * 1.44269504089f;
    const int cz = a.causal_seq ? (int)((const unsigned char*)a.causal_seq)[seq] : a.causal;
    const int tbase = ctx - qlen;
    const bool wave_live = (r_half == 0) || (qlen > 4);

    uint32_t qf[4][4];
    int klimit[4];
    uint8_t tmask[4];
    bool trow[4];
#pragma unroll 1
    for (int r = 0; r < 4; ++r) {
        const int qr = r_half * 4 + r;
        const int qrow = (qr < qlen) ? qr : (qlen - 1);
        const size_t job = (size_t)(qoff + qrow) * a.q_heads + qhead;
        const uint4 qraw = *(const uint4*)((const uint16_t*)a.q + job * 256 + lane * 8);
        qf[r][0] = r2d_attn_qcvt<DT16<1>, 1, 1>(qraw.x, mul);
        qf[r][1] = r2d_attn_qcvt<DT16<1>, 1, 1>(qraw.y, mul);
        qf[r][2] = r2d_attn_qcvt<DT16<1>, 1, 1>(qraw.z, mul);
        qf[r][3] = r2d_attn_qcvt<DT16<1>, 1, 1>(qraw.w, mul);
        const int pos = ctx - qlen + qrow;
        klimit[r] = cz ? pos : (ctx - 1);
        trow[r] = false;
        tmask[r] = 0;
        if (a.spec_parent && qrow < 8) {
            int pj = s_tpar[qrow];
            if (pj != -2) {
                trow[r] = true;
                tmask[r] = (uint8_t)(1u << qrow);
                for (int at = qrow; pj >= 0 && pj < at; ) {
                    tmask[r] |= (uint8_t)(1u << pj);
                    at = pj;
                    pj = s_tpar[pj];
                }
            }
        }
    }

    float acc[4][8];
    float m_ref[4], l_i[4], off[4];
#pragma unroll 1
    for (int r = 0; r < 4; ++r) {
#pragma unroll
        for (int d = 0; d < 8; ++d) acc[r][d] = 0.0f;
        m_ref[r] = -3.0e38f;
        l_i[r]   = 0.0f;
        off[r]   = DT16<1>::SHIFT + 3.0e38f;
    }

    {
        const uint8_t* kv_base = (const uint8_t*)a.kv + (size_t)kvh * a.kv_head_stride;
        const int* U = a.block_table + (size_t)seq * a.max_blocks;
        const int k_id = (lane >> 2) & 7;
        const int h16 = (lane >> 4) & 1;
        const int h8  = (lane >> 3) & 1;
        const int h4  = (lane >> 2) & 1;

        auto load_kv = [&](int ti, uint2& ka, uint2& kb, uint2& kc, uint2& kd,
                           uint32_t& ksa, uint32_t& ksb, uint32_t& ks_v) {
            const int p0 = (t_lo + ti) << 2;
            if constexpr (G8_GQA == 6) {
                uint32_t sa = 0u, sb = 0u, sc = 0u;
                if (w < 8) {
                    const int pg_k = U[min(p0 + (w >> 2), cnt - 1)];
                    const size_t slot_k = (size_t)pg_k * a.kv_block_stride + (size_t)(w & 3) * 516;
                    ka = *(const uint2*)(kv_base + slot_k + lane * 8);
                    sa = *(const uint16_t*)(kv_base + slot_k + 512);

                    const int pg_v = U[min(p0 + (w >> 1), cnt - 1)];
                    const size_t slot_v0 = (size_t)pg_v * a.kv_block_stride
                                         + (size_t)(2 * (w & 1)) * 516;
                    const size_t slot_v1 = slot_v0 + 516;
                    kb = *(const uint2*)(kv_base + slot_v0 + 256 + lane * 8);
                    sb = *(const uint16_t*)(kv_base + slot_v0 + 514);
                    kc = *(const uint2*)(kv_base + slot_v1 + 256 + lane * 8);
                    sc = *(const uint16_t*)(kv_base + slot_v1 + 514);
                } else {
                    const int wm = w - 8;
                    const int pg_k = U[min(p0 + 2 + (wm >> 1), cnt - 1)];
                    const size_t slot_k0 = (size_t)pg_k * a.kv_block_stride
                                         + (size_t)(2 * (wm & 1)) * 516;
                    const size_t slot_k1 = slot_k0 + 516;
                    ka = *(const uint2*)(kv_base + slot_k0 + lane * 8);
                    sa = *(const uint16_t*)(kv_base + slot_k0 + 512);
                    kb = *(const uint2*)(kv_base + slot_k1 + lane * 8);
                    sb = *(const uint16_t*)(kv_base + slot_k1 + 512);
                }
                ksa  = sa;
                ksb  = 0u;
                ks_v = sb | (sc << 16);
            } else {
                const int pg = U[min(p0 + (w >> 1), cnt - 1)];
                const size_t slot0 = (size_t)pg * a.kv_block_stride + (size_t)(2 * (w & 1)) * 516;
                const size_t slot1 = slot0 + 516;
                ka = *(const uint2*)(kv_base + slot0 + lane * 8);
                ksa = *(const uint16_t*)(kv_base + slot0 + 512);
                kb = *(const uint2*)(kv_base + slot1 + lane * 8);
                ksb = *(const uint16_t*)(kv_base + slot1 + 512);
                kc = *(const uint2*)(kv_base + slot0 + 256 + lane * 8);
                const uint32_t vsc = *(const uint16_t*)(kv_base + slot0 + 514);
                kd = *(const uint2*)(kv_base + slot1 + 256 + lane * 8);
                const uint32_t vsd = *(const uint16_t*)(kv_base + slot1 + 514);
                ks_v = vsc | (vsd << 16);
            }
        };

        auto store_kv = [&](int buf, const uint2& ka, const uint2& kb, const uint2& kc, const uint2& kd,
                            uint32_t ksa, uint32_t ksb, uint32_t ks_v) {
            if constexpr (G8_GQA == 6) {
                if (w < 8) {
                    uint32_t wk[4];
                    i8x8_to_f16x4w(ka, ksa | (ksa << 16), wk);
                    sK[buf][w][lane] = make_uint4(wk[0], wk[1], wk[2], wk[3]);

                    const uint32_t ksb_v = ks_v & 0xFFFFu;
                    const uint32_t ksc_v = ks_v >> 16;
                    uint32_t ve[4], vo[4];
                    i8x8_to_f16x4w(kb, ksb_v | (ksb_v << 16), ve);
                    i8x8_to_f16x4w(kc, ksc_v | (ksc_v << 16), vo);
                    sV0[buf][w][lane] = make_uint4(
                        __builtin_amdgcn_perm(vo[0], ve[0], 0x05040100u),
                        __builtin_amdgcn_perm(vo[0], ve[0], 0x07060302u),
                        __builtin_amdgcn_perm(vo[1], ve[1], 0x05040100u),
                        __builtin_amdgcn_perm(vo[1], ve[1], 0x07060302u));
                    sV1[buf][w][lane] = make_uint4(
                        __builtin_amdgcn_perm(vo[2], ve[2], 0x05040100u),
                        __builtin_amdgcn_perm(vo[2], ve[2], 0x07060302u),
                        __builtin_amdgcn_perm(vo[3], ve[3], 0x05040100u),
                        __builtin_amdgcn_perm(vo[3], ve[3], 0x07060302u));
                } else {
                    const int kbase = 8 + 2 * (w - 8);
                    const uint32_t ksb_v = ks_v & 0xFFFFu;
                    uint32_t wk0[4], wk1[4];
                    i8x8_to_f16x4w(ka, ksa | (ksa << 16), wk0);
                    i8x8_to_f16x4w(kb, ksb_v | (ksb_v << 16), wk1);
                    sK[buf][kbase + 0][lane] = make_uint4(wk0[0], wk0[1], wk0[2], wk0[3]);
                    sK[buf][kbase + 1][lane] = make_uint4(wk1[0], wk1[1], wk1[2], wk1[3]);
                }
            } else {
                uint32_t wk0[4], wk1[4];
                i8x8_to_f16x4w(ka, ksa | (ksa << 16), wk0);
                i8x8_to_f16x4w(kb, ksb | (ksb << 16), wk1);
                sK[buf][2 * w + 0][lane] = make_uint4(wk0[0], wk0[1], wk0[2], wk0[3]);
                sK[buf][2 * w + 1][lane] = make_uint4(wk1[0], wk1[1], wk1[2], wk1[3]);

                const uint32_t vsc = ks_v & 0xFFFFu;
                const uint32_t vsd = ks_v >> 16;
                uint32_t ve[4], vo[4];
                i8x8_to_f16x4w(kc, vsc | (vsc << 16), ve);
                i8x8_to_f16x4w(kd, vsd | (vsd << 16), vo);
                sV0[buf][w][lane] = make_uint4(
                    __builtin_amdgcn_perm(vo[0], ve[0], 0x05040100u),
                    __builtin_amdgcn_perm(vo[0], ve[0], 0x07060302u),
                    __builtin_amdgcn_perm(vo[1], ve[1], 0x05040100u),
                    __builtin_amdgcn_perm(vo[1], ve[1], 0x07060302u));
                sV1[buf][w][lane] = make_uint4(
                    __builtin_amdgcn_perm(vo[2], ve[2], 0x05040100u),
                    __builtin_amdgcn_perm(vo[2], ve[2], 0x07060302u),
                    __builtin_amdgcn_perm(vo[3], ve[3], 0x05040100u),
                    __builtin_amdgcn_perm(vo[3], ve[3], 0x07060302u));
            }
        };

        uint2 ka{}, kb{}, kc{}, kd{};
        uint32_t ksa = 0, ksb = 0, ks_v = 0;
        load_kv(0, ka, kb, kc, kd, ksa, ksb, ks_v);
        store_kv(0, ka, kb, kc, kd, ksa, ksb, ks_v);
        lds_barrier();
        if (ntiles > 1)
            load_kv(1, ka, kb, kc, kd, ksa, ksb, ks_v);

#pragma unroll 1
        for (int ti = 0; ti < ntiles; ++ti) {
            const int buf = ti & 1;
            const int tile_idx = t_lo + ti;
            if (wave_live) {
#pragma unroll 1
                for (int sub = 0; sub < 2; ++sub) {
                    const int k_base = tile_idx * 16 + sub * 8;
                    if (k_base >= ctx) break;

                    const int k_off = sub * 8;
                    float p[4][8];
#pragma unroll
                    for (int r = 0; r < 4; ++r)
#pragma unroll
                        for (int k = 0; k < 8; ++k) p[r][k] = 0.0f;

#pragma unroll
                    for (int k = 0; k < 8; ++k) {
                        const uint4 kd_k = sK[buf][k_off + k][lane];
#pragma unroll
                        for (int r = 0; r < 4; ++r) {
                            if (r_half * 4 + r < qlen) {
                                float d = p[r][k];
                                d = __builtin_amdgcn_fdot2(__builtin_bit_cast(v2hf_dt, qf[r][0]),
                                                           __builtin_bit_cast(v2hf_dt, kd_k.x), d, false);
                                d = __builtin_amdgcn_fdot2(__builtin_bit_cast(v2hf_dt, qf[r][1]),
                                                           __builtin_bit_cast(v2hf_dt, kd_k.y), d, false);
                                d = __builtin_amdgcn_fdot2(__builtin_bit_cast(v2hf_dt, qf[r][2]),
                                                           __builtin_bit_cast(v2hf_dt, kd_k.z), d, false);
                                d = __builtin_amdgcn_fdot2(__builtin_bit_cast(v2hf_dt, qf[r][3]),
                                                           __builtin_bit_cast(v2hf_dt, kd_k.w), d, false);
                                p[r][k] = d;
                            }
                        }
                    }

                    uint32_t p_sgpr[4][4];
                    const int key = k_base + k_id;
#pragma unroll
                    for (int r = 0; r < 4; ++r) {
                        if (r_half * 4 + r >= qlen) {
#pragma unroll
                            for (int m = 0; m < 4; ++m) p_sgpr[r][m] = 0u;
                            continue;
                        }
                        float q4[4];
#pragma unroll
                        for (int j = 0; j < 4; ++j) {
                            const float keep = h16 ? p[r][4 + j] : p[r][j];
                            const float send = h16 ? p[r][j] : p[r][4 + j];
                            q4[j] = keep + r2d_xor_lane<16>(send);
                        }
                        float q2[2];
#pragma unroll
                        for (int j = 0; j < 2; ++j) {
                            const float keep = h8 ? q4[2 + j] : q4[j];
                            const float send = h8 ? q4[j] : q4[2 + j];
                            q2[j] = keep + r2d_xor_lane<8>(send);
                        }
                        float sc = (h4 ? q2[1] : q2[0]) + r2d_xor_lane<4>(h4 ? q2[0] : q2[1]);
                        sc += r2d_xor_lane<2>(sc);
                        sc += r2d_xor_lane<1>(sc);

                        const bool valid = (key <= klimit[r]) &&
                                           (!trow[r] || key < tbase || ((tmask[r] >> (key - tbase)) & 1u));
                        sc = valid ? sc : -INFINITY;

                        float rmax = sc;
                        rmax = fmaxf(rmax, r2d_xor_lane<16>(rmax));
                        rmax = fmaxf(rmax, r2d_xor_lane<8>(rmax));
                        rmax = fmaxf(rmax, r2d_xor_lane<4>(rmax));
                        rmax = __builtin_bit_cast(float,
                            __builtin_amdgcn_readfirstlane(__builtin_bit_cast(int, rmax)));
                        if (rmax > m_ref[r] + DT16<1>::GROW) {
                            const float mnew = fmaxf(rmax, -3.0e38f);
                            const float alpha = ex2(m_ref[r] - mnew);
#pragma unroll
                            for (int d = 0; d < 8; ++d) acc[r][d] *= alpha;
                            l_i[r] *= alpha;
                            m_ref[r] = mnew;
                            off[r]   = DT16<1>::SHIFT - mnew;
                        }
                        const float p_f32 = ex2(sc + off[r]);
                        float lsum = p_f32;
                        lsum += r2d_xor_lane<16>(lsum);
                        lsum += r2d_xor_lane<8>(lsum);
                        lsum += r2d_xor_lane<4>(lsum);
                        lsum = __builtin_bit_cast(float,
                            __builtin_amdgcn_readfirstlane(__builtin_bit_cast(int, lsum)));
                        l_i[r] += lsum;

                        const float p_next = r2d_xor_lane<4>(p_f32);
                        const uint32_t p_pk = DT16<1>::pk(p_f32, p_next);
#pragma unroll
                        for (int m = 0; m < 4; ++m)
                            p_sgpr[r][m] = (uint32_t)__builtin_amdgcn_readlane((int)p_pk, m * 8);
                    }
                    __builtin_amdgcn_sched_barrier(0);

#pragma unroll
                    for (int m = 0; m < 4; ++m) {
                        const uint4 vp0 = sV0[buf][sub * 4 + m][lane];
                        const uint4 vp1 = sV1[buf][sub * 4 + m][lane];
#pragma unroll
                        for (int r = 0; r < 4; ++r) {
                            if (r_half * 4 + r >= qlen) continue;
                            const v2hf_dt ps = __builtin_bit_cast(v2hf_dt, p_sgpr[r][m]);
                            acc[r][0] = __builtin_amdgcn_fdot2(ps, __builtin_bit_cast(v2hf_dt, vp0.x), acc[r][0], false);
                            acc[r][1] = __builtin_amdgcn_fdot2(ps, __builtin_bit_cast(v2hf_dt, vp0.y), acc[r][1], false);
                            acc[r][2] = __builtin_amdgcn_fdot2(ps, __builtin_bit_cast(v2hf_dt, vp0.z), acc[r][2], false);
                            acc[r][3] = __builtin_amdgcn_fdot2(ps, __builtin_bit_cast(v2hf_dt, vp0.w), acc[r][3], false);
                            acc[r][4] = __builtin_amdgcn_fdot2(ps, __builtin_bit_cast(v2hf_dt, vp1.x), acc[r][4], false);
                            acc[r][5] = __builtin_amdgcn_fdot2(ps, __builtin_bit_cast(v2hf_dt, vp1.y), acc[r][5], false);
                            acc[r][6] = __builtin_amdgcn_fdot2(ps, __builtin_bit_cast(v2hf_dt, vp1.z), acc[r][6], false);
                            acc[r][7] = __builtin_amdgcn_fdot2(ps, __builtin_bit_cast(v2hf_dt, vp1.w), acc[r][7], false);
                        }
                    }
                }
            }

            if (ti + 1 < ntiles) {
                store_kv(buf ^ 1, ka, kb, kc, kd, ksa, ksb, ks_v);
                lds_barrier();
                if (ti + 2 < ntiles)
                    load_kv(ti + 2, ka, kb, kc, kd, ksa, ksb, ks_v);
            }
        }
    }

    if (!wave_live) return;
#pragma unroll 1
    for (int r = 0; r < 4; ++r) {
        const int qr = r_half * 4 + r;
        if (qr >= qlen) continue;
        const int tok = qoff + qr;
        const float lr = l_i[r];
        const float inv = lr > 0.0f ? (1.0f / lr) : 0.0f;
        if constexpr (SPLIT) {
            const size_t idx = ((size_t)tok * a.q_heads + qhead) * splits + sp;
            const size_t nrow = (size_t)r2d_q_total(a) * a.q_heads * splits;
            uint16_t* so = (uint16_t*)a.scratch;
            float* sm = (float*)(so + nrow * 256);
            float* sl = sm + nrow;
            uint16_t* op = so + idx * 256 + lane * 8;
            *(uint4*)op = make_uint4(
                DT16<1>::pk(acc[r][0] * inv, acc[r][1] * inv),
                DT16<1>::pk(acc[r][2] * inv, acc[r][3] * inv),
                DT16<1>::pk(acc[r][4] * inv, acc[r][5] * inv),
                DT16<1>::pk(acc[r][6] * inv, acc[r][7] * inv));
            if (lane == 0) { sm[idx] = m_ref[r]; sl[idx] = lr; }
        } else {
            const size_t job = (size_t)tok * a.q_heads + qhead;
            uint16_t ob[8];
#pragma unroll
            for (int d = 0; d < 8; ++d) ob[d] = f32_to_bf16(lr > 0.0f ? acc[r][d] * inv : 0.0f);
            uint16_t* outp = (uint16_t*)a.out + job * 256 + lane * 8;
            if constexpr (!GQ) {
                *(uint4*)outp = make_uint4(
                    (uint32_t)ob[0] | ((uint32_t)ob[1] << 16),
                    (uint32_t)ob[2] | ((uint32_t)ob[3] << 16),
                    (uint32_t)ob[4] | ((uint32_t)ob[5] << 16),
                    (uint32_t)ob[6] | ((uint32_t)ob[7] << 16));
            } else {
                const uint16_t* gp = gq.g + job * gq.g_ld + lane * 8;
                const uint4 gi = *(const uint4*)gp;
                const uint16_t gw[8] = {
                    (uint16_t)(gi.x & 0xFFFFu), (uint16_t)(gi.x >> 16),
                    (uint16_t)(gi.y & 0xFFFFu), (uint16_t)(gi.y >> 16),
                    (uint16_t)(gi.z & 0xFFFFu), (uint16_t)(gi.z >> 16),
                    (uint16_t)(gi.w & 0xFFFFu), (uint16_t)(gi.w >> 16)
                };
                uint16_t ow[8];
                float v[8];
                float m = 0.0f;
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    ow[j] = r2d_gq_gate(gw[j], ob[j]);
                    v[j] = bf16_to_f32(ow[j]);
                    if constexpr (GQ != 3) m = fmaxf(m, fabsf(v[j]));
                }
                *(uint4*)outp = make_uint4(
                    (uint32_t)ow[0] | ((uint32_t)ow[1] << 16),
                    (uint32_t)ow[2] | ((uint32_t)ow[3] << 16),
                    (uint32_t)ow[4] | ((uint32_t)ow[5] << 16),
                    (uint32_t)ow[6] | ((uint32_t)ow[7] << 16));
                if constexpr (GQ == 3) {
                    r2d_fwht_part<8, 16>(v, lane);
#pragma unroll
                    for (int j = 0; j < 8; ++j) m = fmaxf(m, fabsf(v[j]));
                }
                m = fmaxf(m, r2d_xor_lane<8>(m));
                m = fmaxf(m, r2d_xor_lane<4>(m));
                m = fmaxf(m, r2d_xor_lane<2>(m));
                m = fmaxf(m, r2d_xor_lane<1>(m));
                const float sc = m > 0.0f ? m * (1.0f / q8_top<GQ >= 2>()) : 1.0f;
                const float qinv = 1.0f / sc;
                if ((lane & 15) == 0) gq.s[job * gq.s_ld + (lane >> 4)] = sc;
                const uint32_t pk0 = q8_pack4<GQ >= 2>(v[0], v[1], v[2], v[3], qinv);
                const uint32_t pk1 = q8_pack4<GQ >= 2>(v[4], v[5], v[6], v[7], qinv);
                *(uint2*)(gq.q + job * gq.q_ld + lane * 8) = make_uint2(pk0, pk1);
            }
        }
    }
}

template <int GQ, bool SPLIT, class CH = R2dUnchained, int GQA = G8_GQA>
__global__ __launch_bounds__(GQA * 2 * 32)
__attribute__((amdgpu_waves_per_eu(8, 8)))
void r2d_attn_decode_i8_fdot2_kernel(const R2dArgs a, int splits, const R2dGateQuant gq) {
    if (CH::on) r2d_chain_wait();
    r2d_attn_decode_i8_fdot2_body<GQ, SPLIT>(a, splits, gq);
    if (CH::on) r2d_chain_done();
}

static int g8_decode_i8_fdot2_launch(const R2dArgs* a, RadStream stream,
                                     const R2dGateQuant* gq = nullptr) {
    if (a->k_descale || a->v_descale || a->window != 0 || a->kv_rep > 1 || a->q_ld != 0 ||
        a->cu_q || a->q_len < 1 || a->q_len > 8 || a->head_dim != 256 || a->block_size != 4 ||
        a->kv_heads <= 0 || a->q_heads / a->kv_heads != G8_GQA)
        return 1;
    const int splits = r2d_decode_splits(a, R2D_D_TILE);
    hipStream_t s = (hipStream_t)stream;
    const R2dGateQuant gq0 = gq ? *gq : R2dGateQuant{};
    const dim3 grid(splits, a->kv_heads, a->num_seqs);
    const dim3 blk(G8_GQA * 2 * 32);
    if (splits == 1) {
        if (!gq) {
            if (a->chain)
                hipLaunchKernelGGL((r2d_attn_decode_i8_fdot2_kernel<0, false, r4dchain, G8_GQA>),
                                   grid, blk, 0, s, *a, 1, gq0);
            else
                hipLaunchKernelGGL((r2d_attn_decode_i8_fdot2_kernel<0, false, R2dUnchained, G8_GQA>),
                                   grid, blk, 0, s, *a, 1, gq0);
        } else if (gq->rot) {
            hipLaunchKernelGGL((r2d_attn_decode_i8_fdot2_kernel<3, false, R2dUnchained, G8_GQA>),
                               grid, blk, 0, s, *a, 1, gq0);
        } else if (gq->i8) {
            hipLaunchKernelGGL((r2d_attn_decode_i8_fdot2_kernel<2, false, R2dUnchained, G8_GQA>),
                               grid, blk, 0, s, *a, 1, gq0);
        } else {
            hipLaunchKernelGGL((r2d_attn_decode_i8_fdot2_kernel<1, false, R2dUnchained, G8_GQA>),
                               grid, blk, 0, s, *a, 1, gq0);
        }
        CHK8();
        return 0;
    }
    if (!gq && a->chain)
        hipLaunchKernelGGL((r2d_attn_decode_i8_fdot2_kernel<0, true, r4dchain, G8_GQA>),
                           grid, blk, 0, s, *a, splits, gq0);
    else
        hipLaunchKernelGGL((r2d_attn_decode_i8_fdot2_kernel<0, true, R2dUnchained, G8_GQA>),
                           grid, blk, 0, s, *a, splits, gq0);
    CHK8();
    return decode_merge_launch<256, 1, 0>(a, splits, s, gq);
}

/* Native non-DPP v_dot2c_f32_f16 dense prefill for i8 KV (head_dim=256, bs=4, gqa=4/6):
 * reuses the 16 KiB double-buffered sK/sV0/sV1 layout and fdot2 QK/PV math across
 * 8 query positions per block without VGPR spills. */
template <int GQA_T>
__global__ __launch_bounds__(GQA_T * 2 * 32)
void r2d_attn_prefill_i8_fdot2_kernel(const R2dArgs a) {
    __shared__ uint4 sK[2][16][32];
    __shared__ uint4 sV0[2][8][32];
    __shared__ uint4 sV1[2][8][32];

    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int w = (int)__builtin_amdgcn_readfirstlane((int)(tid >> 5));
    const int qpos0 = (int)blockIdx.x * 8;
    const int kvh = (int)blockIdx.y;
    const int seq = (int)blockIdx.z;
    const int qoff = r2d_q_off(a.cu_q, seq, a.q_len);
    const int qlen = r2d_q_len(a.cu_q, seq, a.q_len);
    if (qpos0 >= qlen) return;
    const int ctx = a.seqused_k[seq];

    const int qh = w >> 1;
    const int r_half = w & 1;
    const int qhead = kvh * G8_GQA + qh;
    const float mul = a.scale * 1.44269504089f;
    const int cz = a.causal_seq ? (int)((const unsigned char*)a.causal_seq)[seq] : a.causal;
    const int max_qrow = min(qpos0 + 7, qlen - 1);
    const int max_k = cz ? (ctx - qlen + max_qrow) : (ctx - 1);
    const int ntiles = (ctx > 0 && max_k >= 0) ? ((min(max_k + 1, ctx) + 15) >> 4) : 0;
    const int cnt = (ctx > 0) ? ((ctx + 3) >> 2) : 1;
    const bool wave_live = (qpos0 + r_half * 4) < qlen;
    const int wave_max_q = min(qpos0 + r_half * 4 + 3, qlen - 1);
    const int wave_max_k = cz ? (ctx - qlen + wave_max_q) : (ctx - 1);

    uint32_t qf[4][4];
    int klimit[4];
#pragma unroll 1
    for (int r = 0; r < 4; ++r) {
        const int qr = qpos0 + r_half * 4 + r;
        const int qrow = (qr < qlen) ? qr : (qlen - 1);
        const size_t job = (size_t)(qoff + qrow) * a.q_heads + qhead;
        const uint4 qraw = *(const uint4*)((const uint16_t*)a.q + job * 256 + lane * 8);
        qf[r][0] = r2d_attn_qcvt<DT16<1>, 1, 1>(qraw.x, mul);
        qf[r][1] = r2d_attn_qcvt<DT16<1>, 1, 1>(qraw.y, mul);
        qf[r][2] = r2d_attn_qcvt<DT16<1>, 1, 1>(qraw.z, mul);
        qf[r][3] = r2d_attn_qcvt<DT16<1>, 1, 1>(qraw.w, mul);
        klimit[r] = cz ? (ctx - qlen + qrow) : (ctx - 1);
    }

    float acc[4][8];
    float m_ref[4], l_i[4], off[4];
#pragma unroll 1
    for (int r = 0; r < 4; ++r) {
#pragma unroll
        for (int d = 0; d < 8; ++d) acc[r][d] = 0.0f;
        m_ref[r] = -3.0e38f;
        l_i[r]   = 0.0f;
        off[r]   = DT16<1>::SHIFT + 3.0e38f;
    }

    if (ntiles > 0) {
        const uint8_t* kv_base = (const uint8_t*)a.kv + (size_t)kvh * a.kv_head_stride;
        const int* U = a.block_table + (size_t)seq * a.max_blocks;
        const int k_id = (lane >> 2) & 7;
        const int h16 = (lane >> 4) & 1;
        const int h8  = (lane >> 3) & 1;
        const int h4  = (lane >> 2) & 1;

        auto load_kv = [&](int ti, uint2& ka, uint2& kb, uint2& kc, uint2& kd,
                           uint32_t& ksa, uint32_t& ksb, uint32_t& ks_v) {
            const int p0 = ti << 2;
            if constexpr (G8_GQA == 6) {
                uint32_t sa = 0u, sb = 0u, sc = 0u;
                if (w < 8) {
                    const int pg_k = U[min(p0 + (w >> 2), cnt - 1)];
                    const size_t slot_k = (size_t)pg_k * a.kv_block_stride + (size_t)(w & 3) * 516;
                    ka = *(const uint2*)(kv_base + slot_k + lane * 8);
                    sa = *(const uint16_t*)(kv_base + slot_k + 512);

                    const int pg_v = U[min(p0 + (w >> 1), cnt - 1)];
                    const size_t slot_v0 = (size_t)pg_v * a.kv_block_stride
                                         + (size_t)(2 * (w & 1)) * 516;
                    const size_t slot_v1 = slot_v0 + 516;
                    kb = *(const uint2*)(kv_base + slot_v0 + 256 + lane * 8);
                    sb = *(const uint16_t*)(kv_base + slot_v0 + 514);
                    kc = *(const uint2*)(kv_base + slot_v1 + 256 + lane * 8);
                    sc = *(const uint16_t*)(kv_base + slot_v1 + 514);
                } else {
                    const int wm = w - 8;
                    const int pg_k = U[min(p0 + 2 + (wm >> 1), cnt - 1)];
                    const size_t slot_k0 = (size_t)pg_k * a.kv_block_stride
                                         + (size_t)(2 * (wm & 1)) * 516;
                    const size_t slot_k1 = slot_k0 + 516;
                    ka = *(const uint2*)(kv_base + slot_k0 + lane * 8);
                    sa = *(const uint16_t*)(kv_base + slot_k0 + 512);
                    kb = *(const uint2*)(kv_base + slot_k1 + lane * 8);
                    sb = *(const uint16_t*)(kv_base + slot_k1 + 512);
                }
                ksa  = sa;
                ksb  = 0u;
                ks_v = sb | (sc << 16);
            } else {
                const int pg = U[min(p0 + (w >> 1), cnt - 1)];
                const size_t slot0 = (size_t)pg * a.kv_block_stride + (size_t)(2 * (w & 1)) * 516;
                const size_t slot1 = slot0 + 516;
                ka = *(const uint2*)(kv_base + slot0 + lane * 8);
                ksa = *(const uint16_t*)(kv_base + slot0 + 512);
                kb = *(const uint2*)(kv_base + slot1 + lane * 8);
                ksb = *(const uint16_t*)(kv_base + slot1 + 512);
                kc = *(const uint2*)(kv_base + slot0 + 256 + lane * 8);
                const uint32_t vsc = *(const uint16_t*)(kv_base + slot0 + 514);
                kd = *(const uint2*)(kv_base + slot1 + 256 + lane * 8);
                const uint32_t vsd = *(const uint16_t*)(kv_base + slot1 + 514);
                ks_v = vsc | (vsd << 16);
            }
        };

        auto store_kv = [&](int buf, const uint2& ka, const uint2& kb, const uint2& kc, const uint2& kd,
                            uint32_t ksa, uint32_t ksb, uint32_t ks_v) {
            if constexpr (G8_GQA == 6) {
                if (w < 8) {
                    uint32_t wk[4];
                    i8x8_to_f16x4w(ka, ksa | (ksa << 16), wk);
                    sK[buf][w][lane] = make_uint4(wk[0], wk[1], wk[2], wk[3]);

                    const uint32_t ksb_v = ks_v & 0xFFFFu;
                    const uint32_t ksc_v = ks_v >> 16;
                    uint32_t ve[4], vo[4];
                    i8x8_to_f16x4w(kb, ksb_v | (ksb_v << 16), ve);
                    i8x8_to_f16x4w(kc, ksc_v | (ksc_v << 16), vo);
                    sV0[buf][w][lane] = make_uint4(
                        __builtin_amdgcn_perm(vo[0], ve[0], 0x05040100u),
                        __builtin_amdgcn_perm(vo[0], ve[0], 0x07060302u),
                        __builtin_amdgcn_perm(vo[1], ve[1], 0x05040100u),
                        __builtin_amdgcn_perm(vo[1], ve[1], 0x07060302u));
                    sV1[buf][w][lane] = make_uint4(
                        __builtin_amdgcn_perm(vo[2], ve[2], 0x05040100u),
                        __builtin_amdgcn_perm(vo[2], ve[2], 0x07060302u),
                        __builtin_amdgcn_perm(vo[3], ve[3], 0x05040100u),
                        __builtin_amdgcn_perm(vo[3], ve[3], 0x07060302u));
                } else {
                    const int kbase = 8 + 2 * (w - 8);
                    const uint32_t ksb_v = ks_v & 0xFFFFu;
                    uint32_t wk0[4], wk1[4];
                    i8x8_to_f16x4w(ka, ksa | (ksa << 16), wk0);
                    i8x8_to_f16x4w(kb, ksb_v | (ksb_v << 16), wk1);
                    sK[buf][kbase + 0][lane] = make_uint4(wk0[0], wk0[1], wk0[2], wk0[3]);
                    sK[buf][kbase + 1][lane] = make_uint4(wk1[0], wk1[1], wk1[2], wk1[3]);
                }
            } else {
                uint32_t wk0[4], wk1[4];
                i8x8_to_f16x4w(ka, ksa | (ksa << 16), wk0);
                i8x8_to_f16x4w(kb, ksb | (ksb << 16), wk1);
                sK[buf][2 * w + 0][lane] = make_uint4(wk0[0], wk0[1], wk0[2], wk0[3]);
                sK[buf][2 * w + 1][lane] = make_uint4(wk1[0], wk1[1], wk1[2], wk1[3]);

                const uint32_t vsc = ks_v & 0xFFFFu;
                const uint32_t vsd = ks_v >> 16;
                uint32_t ve[4], vo[4];
                i8x8_to_f16x4w(kc, vsc | (vsc << 16), ve);
                i8x8_to_f16x4w(kd, vsd | (vsd << 16), vo);
                sV0[buf][w][lane] = make_uint4(
                    __builtin_amdgcn_perm(vo[0], ve[0], 0x05040100u),
                    __builtin_amdgcn_perm(vo[0], ve[0], 0x07060302u),
                    __builtin_amdgcn_perm(vo[1], ve[1], 0x05040100u),
                    __builtin_amdgcn_perm(vo[1], ve[1], 0x07060302u));
                sV1[buf][w][lane] = make_uint4(
                    __builtin_amdgcn_perm(vo[2], ve[2], 0x05040100u),
                    __builtin_amdgcn_perm(vo[2], ve[2], 0x07060302u),
                    __builtin_amdgcn_perm(vo[3], ve[3], 0x05040100u),
                    __builtin_amdgcn_perm(vo[3], ve[3], 0x07060302u));
            }
        };

        uint2 ka{}, kb{}, kc{}, kd{};
        uint32_t ksa = 0, ksb = 0, ks_v = 0;
        load_kv(0, ka, kb, kc, kd, ksa, ksb, ks_v);
        store_kv(0, ka, kb, kc, kd, ksa, ksb, ks_v);
        lds_barrier();
        if (ntiles > 1)
            load_kv(1, ka, kb, kc, kd, ksa, ksb, ks_v);

#pragma unroll 1
        for (int ti = 0; ti < ntiles; ++ti) {
            const int buf = ti & 1;
            if (wave_live) {
#pragma unroll 1
                for (int sub = 0; sub < 2; ++sub) {
                    const int k_base = ti * 16 + sub * 8;
                    if (k_base >= ctx || k_base > wave_max_k) break;

                    const int k_off = sub * 8;
                    float p[4][8];
#pragma unroll
                    for (int r = 0; r < 4; ++r)
#pragma unroll
                        for (int k = 0; k < 8; ++k) p[r][k] = 0.0f;

#pragma unroll
                    for (int k = 0; k < 8; ++k) {
                        const uint4 kd_k = sK[buf][k_off + k][lane];
#pragma unroll
                        for (int r = 0; r < 4; ++r) {
                            if (qpos0 + r_half * 4 + r < qlen && k_base <= klimit[r]) {
                                float d = p[r][k];
                                d = __builtin_amdgcn_fdot2(__builtin_bit_cast(v2hf_dt, qf[r][0]),
                                                           __builtin_bit_cast(v2hf_dt, kd_k.x), d, false);
                                d = __builtin_amdgcn_fdot2(__builtin_bit_cast(v2hf_dt, qf[r][1]),
                                                           __builtin_bit_cast(v2hf_dt, kd_k.y), d, false);
                                d = __builtin_amdgcn_fdot2(__builtin_bit_cast(v2hf_dt, qf[r][2]),
                                                           __builtin_bit_cast(v2hf_dt, kd_k.z), d, false);
                                d = __builtin_amdgcn_fdot2(__builtin_bit_cast(v2hf_dt, qf[r][3]),
                                                           __builtin_bit_cast(v2hf_dt, kd_k.w), d, false);
                                p[r][k] = d;
                            }
                        }
                    }

                    uint32_t p_sgpr[4][4];
                    const int key = k_base + k_id;
#pragma unroll
                    for (int r = 0; r < 4; ++r) {
                        if (qpos0 + r_half * 4 + r >= qlen || k_base > klimit[r]) {
#pragma unroll
                            for (int m = 0; m < 4; ++m) p_sgpr[r][m] = 0u;
                            continue;
                        }
                        float q4[4];
#pragma unroll
                        for (int j = 0; j < 4; ++j) {
                            const float keep = h16 ? p[r][4 + j] : p[r][j];
                            const float send = h16 ? p[r][j] : p[r][4 + j];
                            q4[j] = keep + r2d_xor_lane<16>(send);
                        }
                        float q2[2];
#pragma unroll
                        for (int j = 0; j < 2; ++j) {
                            const float keep = h8 ? q4[2 + j] : q4[j];
                            const float send = h8 ? q4[j] : q4[2 + j];
                            q2[j] = keep + r2d_xor_lane<8>(send);
                        }
                        float sc = (h4 ? q2[1] : q2[0]) + r2d_xor_lane<4>(h4 ? q2[0] : q2[1]);
                        sc += r2d_xor_lane<2>(sc);
                        sc += r2d_xor_lane<1>(sc);
                        sc = (key <= klimit[r]) ? sc : -INFINITY;

                        float rmax = sc;
                        rmax = fmaxf(rmax, r2d_xor_lane<16>(rmax));
                        rmax = fmaxf(rmax, r2d_xor_lane<8>(rmax));
                        rmax = fmaxf(rmax, r2d_xor_lane<4>(rmax));
                        rmax = __builtin_bit_cast(float,
                            __builtin_amdgcn_readfirstlane(__builtin_bit_cast(int, rmax)));
                        if (rmax > m_ref[r] + DT16<1>::GROW) {
                            const float mnew = fmaxf(rmax, -3.0e38f);
                            const float alpha = ex2(m_ref[r] - mnew);
#pragma unroll
                            for (int d = 0; d < 8; ++d) acc[r][d] *= alpha;
                            l_i[r] *= alpha;
                            m_ref[r] = mnew;
                            off[r]   = DT16<1>::SHIFT - mnew;
                        }
                        const float p_f32 = ex2(sc + off[r]);
                        float lsum = p_f32;
                        lsum += r2d_xor_lane<16>(lsum);
                        lsum += r2d_xor_lane<8>(lsum);
                        lsum += r2d_xor_lane<4>(lsum);
                        lsum = __builtin_bit_cast(float,
                            __builtin_amdgcn_readfirstlane(__builtin_bit_cast(int, lsum)));
                        l_i[r] += lsum;

                        const float p_next = r2d_xor_lane<4>(p_f32);
                        const uint32_t p_pk = DT16<1>::pk(p_f32, p_next);
#pragma unroll
                        for (int m = 0; m < 4; ++m)
                            p_sgpr[r][m] = (uint32_t)__builtin_amdgcn_readlane((int)p_pk, m * 8);
                    }
                    __builtin_amdgcn_sched_barrier(0);

#pragma unroll
                    for (int m = 0; m < 4; ++m) {
                        const uint4 vp0 = sV0[buf][sub * 4 + m][lane];
                        const uint4 vp1 = sV1[buf][sub * 4 + m][lane];
#pragma unroll
                        for (int r = 0; r < 4; ++r) {
                            if (qpos0 + r_half * 4 + r >= qlen || k_base > klimit[r]) continue;
                            const v2hf_dt ps = __builtin_bit_cast(v2hf_dt, p_sgpr[r][m]);
                            acc[r][0] = __builtin_amdgcn_fdot2(ps, __builtin_bit_cast(v2hf_dt, vp0.x), acc[r][0], false);
                            acc[r][1] = __builtin_amdgcn_fdot2(ps, __builtin_bit_cast(v2hf_dt, vp0.y), acc[r][1], false);
                            acc[r][2] = __builtin_amdgcn_fdot2(ps, __builtin_bit_cast(v2hf_dt, vp0.z), acc[r][2], false);
                            acc[r][3] = __builtin_amdgcn_fdot2(ps, __builtin_bit_cast(v2hf_dt, vp0.w), acc[r][3], false);
                            acc[r][4] = __builtin_amdgcn_fdot2(ps, __builtin_bit_cast(v2hf_dt, vp1.x), acc[r][4], false);
                            acc[r][5] = __builtin_amdgcn_fdot2(ps, __builtin_bit_cast(v2hf_dt, vp1.y), acc[r][5], false);
                            acc[r][6] = __builtin_amdgcn_fdot2(ps, __builtin_bit_cast(v2hf_dt, vp1.z), acc[r][6], false);
                            acc[r][7] = __builtin_amdgcn_fdot2(ps, __builtin_bit_cast(v2hf_dt, vp1.w), acc[r][7], false);
                        }
                    }
                }
            }

            if (ti + 1 < ntiles) {
                store_kv(buf ^ 1, ka, kb, kc, kd, ksa, ksb, ks_v);
                lds_barrier();
                if (ti + 2 < ntiles)
                    load_kv(ti + 2, ka, kb, kc, kd, ksa, ksb, ks_v);
            }
        }
    }

    if (!wave_live) return;
#pragma unroll 1
    for (int r = 0; r < 4; ++r) {
        const int qr = qpos0 + r_half * 4 + r;
        if (qr >= qlen) continue;
        const int tok = qoff + qr;
        const float lr = l_i[r];
        const float inv = lr > 0.0f ? (1.0f / lr) : 0.0f;
        const size_t job = (size_t)tok * a.q_heads + qhead;
        uint16_t ob[8];
#pragma unroll
        for (int d = 0; d < 8; ++d) ob[d] = f32_to_bf16(lr > 0.0f ? acc[r][d] * inv : 0.0f);
        uint16_t* outp = (uint16_t*)a.out + job * 256 + lane * 8;
        *(uint4*)outp = make_uint4(
            (uint32_t)ob[0] | ((uint32_t)ob[1] << 16),
            (uint32_t)ob[2] | ((uint32_t)ob[3] << 16),
            (uint32_t)ob[4] | ((uint32_t)ob[5] << 16),
            (uint32_t)ob[6] | ((uint32_t)ob[7] << 16));
    }
}

static int g8_prefill_i8_fdot2_launch(const R2dArgs* a, RadStream stream) {
    if (a->k_descale || a->v_descale || a->window != 0 || a->kv_rep > 1 || a->q_ld != 0 ||
        a->spec_parent || a->chain || a->head_dim != 256 || a->block_size != 4 ||
        a->kv_heads <= 0 || a->q_heads / a->kv_heads != G8_GQA || a->num_seqs <= 0 || a->q_len <= 0)
        return 1;
    const int q_tiles = (a->q_len + 7) / 8;
    const long long blocks = (long long)q_tiles * a->kv_heads * a->num_seqs;
    if (blocks < 64 && a->splits > 1) return 1;
    hipLaunchKernelGGL((r2d_attn_prefill_i8_fdot2_kernel<G8_GQA>),
                       dim3((unsigned)q_tiles, (unsigned)a->kv_heads, (unsigned)a->num_seqs),
                       dim3(G8_GQA * 2 * 32), 0, (hipStream_t)stream, *a);
    CHK8();
    return 0;
}
#endif  /* R2D_ATTN_GQ && R2D_ATTN_H256 && (G8_GQA == 6 || G8_GQA == 4) && G8_BLOCK_SIZE == 4 */

// ---- decode entry points ------------------------------------------------------------------------
#if R2D_ATTN_H256
extern "C" int64_t GQ_SYM(r2d_rad_attn_decode_h256_gqa, _scratch)(const RadArgs* a) {
    return g8_decode_scratch(a, 256);
}
extern "C" int GQ_SYM(r2d_rad_attn_decode_h256_gqa, _fp8)(const RadArgs* a, RadStream s) {
    R2dArgs r;
    const int rc = g8_decode_common(a, &r, 256);
    if (rc != RAD_OK) return rc;
    return g8_decode_launch<256, 0>(&r, s);
}
extern "C" int GQ_SYM(r2d_rad_attn_decode_h256_gqa, _bf16)(const RadArgs* a, RadStream s) {
    R2dArgs r;
    const int rc = g8_decode_common(a, &r, 256);
    if (rc != RAD_OK) return rc;
    return g8_decode_launch<256, 1>(&r, s);
}
#if R2D_ATTN_GQ
/* Gated: the merge's epilogue carries the gate and the quantiser. */
extern "C" int GQ_SYM(r2d_rad_attn_decode_gq_h256_gqa, _fp8)(const RadArgs* a, RadStream s) {
    R2dArgs r;
    const int rc = g8_decode_common(a, &r, 256);
    if (rc != RAD_OK) return rc;
    R2dGateQuant gq{};
    const int gc = g8_gate_quant_args(a, r, &gq);
    if (gc != RAD_OK) return gc;
#if G8_UNION
    const int uc = g8_union_launch(&r, (long long)a->scratch_bytes, s, &gq);
    if (uc <= 0) return uc;
#endif
    return g8_decode_launch<256, 0>(&r, s, &gq);
}
extern "C" int GQ_SYM(r2d_rad_attn_decode_gq_h256_gqa, _bf16)(const RadArgs* a, RadStream s) {
    R2dArgs r;
    const int rc = g8_decode_common(a, &r, 256);
    if (rc != RAD_OK) return rc;
    R2dGateQuant gq{};
    const int gc = g8_gate_quant_args(a, r, &gq);
    if (gc != RAD_OK) return gc;
    return g8_decode_launch<256, 1>(&r, s, &gq);
}
/* The same with the rotated int8 quantiser in the merge (attn_paged_gate_had_quant), for an out
 * projection stored rotated. */
extern "C" int GQ_SYM(r2d_rad_attn_decode_ghq_h256_gqa, _bf16)(const RadArgs* a, RadStream s) {
    R2dArgs r;
    const int rc = g8_decode_common(a, &r, 256);
    if (rc != RAD_OK) return rc;
    R2dGateQuant gq{};
    const int gc = g8_gate_quant_args(a, r, &gq, true);
    if (gc != RAD_OK) return gc;
    return g8_decode_launch<256, 1>(&r, s, &gq);
}
#endif  /* R2D_ATTN_GQ */
#endif  /* R2D_ATTN_H256 */

#if R2D_ATTN_H128
extern "C" int64_t GQ_SYM(r2d_rad_attn_decode_h128_gqa, _scratch)(const RadArgs* a) {
    return g8_decode_scratch(a, 128);
}
extern "C" int GQ_SYM(r2d_rad_attn_decode_h128_gqa, _fp8)(const RadArgs* a, RadStream s) {
    R2dArgs r;
    const int rc = g8_decode_common(a, &r, 128);
    if (rc != RAD_OK) return rc;
    return g8_decode_launch<128, 0>(&r, s);
}
extern "C" int GQ_SYM(r2d_rad_attn_decode_h128_gqa, _bf16)(const RadArgs* a, RadStream s) {
    R2dArgs r;
    const int rc = g8_decode_common(a, &r, 128);
    if (rc != RAD_OK) return rc;
    return g8_decode_launch<128, 1>(&r, s);
}
#endif  /* R2D_ATTN_H128 */

#if R2D_ATTN_H256 && R2D_ATTN_V4
/* The fp8_v4 (a token's row 400 bytes: E4M3 K, int4 V, f16 scales) and k6_v4 (352 bytes: int6 K,
 * int4 V) caches on the decode leg, plain and gated. */
#define G8_V4_DECODE(TAG, ROWB, XOPT)                                                          \
extern "C" int64_t GQ_SYM(r2d_rad_attn_decode_h256_gqa, _##TAG##_scratch)(const RadArgs* a) { \
    return g8_decode_scratch(a, 256, ROWB);                                                    \
}                                                                                              \
extern "C" int GQ_SYM(r2d_rad_attn_decode_h256_gqa, _##TAG)(const RadArgs* a, RadStream s) {  \
    R2dArgs r;                                                                                \
    const int rc = g8_decode_common(a, &r, 256, ROWB);                                         \
    if (rc != RAD_OK) return rc;                                                               \
    return g8_decode_launch<256, 0, (XOPT)>(&r, s);                                            \
}                                                                                              \
extern "C" int GQ_SYM(r2d_rad_attn_decode_gq_h256_gqa, _##TAG)(const RadArgs* a, RadStream s) { \
    R2dArgs r;                                                                                \
    const int rc = g8_decode_common(a, &r, 256, ROWB);                                         \
    if (rc != RAD_OK) return rc;                                                               \
    R2dGateQuant gq{};                                                                        \
    const int gc = g8_gate_quant_args(a, r, &gq);                                              \
    if (gc != RAD_OK) return gc;                                                               \
    return g8_decode_launch<256, 0, (XOPT)>(&r, s, &gq);                                       \
}
G8_V4_DECODE(fp8v4, 400, O_V4)
G8_V4_DECODE(k6v4, 352, O_V4 | O_K6)
#undef G8_V4_DECODE
#endif  /* R2D_ATTN_H256 && R2D_ATTN_V4 */

// ============================================================== the int8 cache
//
// K and V as int8 codes with one f16 scale each per token and head (kv_store_i8): a token's row is
// 2 * head_dim + 4 bytes. The kernels are the templates' O_KVI8 forms, as libr4d's: the codes widen
// to f16 times their scale where the fp8_v4 / k6_v4 forms widen theirs (r2d_dt16.h,
// i8x8_to_f16x4w), so the prefill (K staged eight dims a thread at head_dim 128 and 64, having no
// wide fetch there) and the split-KV decode serve every ratio this body is instantiated at.
#if R2D_ATTN_H64
/* The int8 cache at this width: a token's row is 2 * 64 + 4 = 132 bytes. */
extern "C" int GQ_SYM(r2d_rad_attn_prefill_h64_gqa, _i8)(const RadArgs* a, RadStream s) {
    R2dArgs r;
    const int rc = fill_paged_row(a, &r, 64, 2 * 64 + 4);
    if (rc != RAD_OK) return rc;
    G8_SPLIT(64, a, &r);
    return g8_prefill_launch<64, G8_P_OPT_64 | O_KVI8, 0>(&r, (hipStream_t)s);
}
extern "C" int64_t GQ_SYM(r2d_rad_attn_prefill_h64_gqa, _i8_scratch)(const RadArgs* a) {
    return r2d_prefill_scratch<G8_P_NWARPS, G8_P_TILE, 64, G8_GQA>(a, 2 * 64 + 4);
}
#endif
#if R2D_ATTN_H128
/* ---- head_dim 128: a token's row is 2 * 128 + 4 = 260 bytes. Prefill, and the decode that also
 * serves a drafter's non-causal block. */
extern "C" int GQ_SYM(r2d_rad_attn_prefill_h128_gqa, _i8)(const RadArgs* a, RadStream s) {
    R2dArgs r;
    const int rc = fill_paged_row(a, &r, 128, 2 * 128 + 4);
    if (rc != RAD_OK) return rc;
    G8_SPLIT(128, a, &r);
    return g8_prefill_launch<128, G8_P_OPT_128 | O_KVI8, 0>(&r, (hipStream_t)s);
}
extern "C" int64_t GQ_SYM(r2d_rad_attn_prefill_h128_gqa, _i8_scratch)(const RadArgs* a) {
    return r2d_prefill_scratch<G8_P_NWARPS, G8_P_TILE, 128, G8_GQA>(a, 2 * 128 + 4);
}
extern "C" int64_t GQ_SYM(r2d_rad_attn_decode_h128_gqa, _i8_scratch)(const RadArgs* a) {
    return g8_decode_scratch(a, 128, 2 * 128 + 4);
}
extern "C" int GQ_SYM(r2d_rad_attn_decode_h128_gqa, _i8)(const RadArgs* a, RadStream s) {
    R2dArgs r;
    const int rc = g8_decode_common(a, &r, 128, 2 * 128 + 4);
    if (rc != RAD_OK) return rc;
    return g8_decode_launch<128, 0, O_KVI8>(&r, s);
}
#endif  /* R2D_ATTN_H128 */
#if R2D_ATTN_H256
/* ---- head_dim 256 (a token's row 2 * 256 + 4 = 516 bytes): prefill, decode and decode with the
 * gate and quantiser in the merge. */
static inline int g8_maybe_union_i8_launch(const R2dArgs* a, long long scratch_bytes,
                                           RadStream s, const R2dGateQuant* gq) {
#if G8_UNION && R2D_ATTN_GQ && R2D_ATTN_H256 && (G8_GQA == 6 || G8_GQA == 4) && G8_BLOCK_SIZE == 4
    return g8_union_i8_launch(a, scratch_bytes, s, gq);
#else
    (void)a; (void)scratch_bytes; (void)s; (void)gq;
    return 1;
#endif
}

static inline int g8_maybe_decode_i8_fdot2_launch(const R2dArgs* a, RadStream s,
                                                  const R2dGateQuant* gq = nullptr) {
#if R2D_ATTN_GQ && R2D_ATTN_H256 && (G8_GQA == 6 || G8_GQA == 4) && G8_BLOCK_SIZE == 4
    return g8_decode_i8_fdot2_launch(a, s, gq);
#else
    (void)a; (void)s; (void)gq;
    return 1;
#endif
}

static inline int g8_maybe_prefill_i8_fdot2_launch(const R2dArgs* a, RadStream s) {
#if R2D_ATTN_GQ && R2D_ATTN_H256 && (G8_GQA == 6 || G8_GQA == 4) && G8_BLOCK_SIZE == 4
    return g8_prefill_i8_fdot2_launch(a, s);
#else
    (void)a; (void)s;
    return 1;
#endif
}

#define G8_I8_ENTRIES(TAG, ROWB, XOPT)                                                         \
extern "C" int64_t GQ_SYM(r2d_rad_attn_prefill_h256_gqa, _##TAG##_scratch)(const RadArgs* a) {\
    return r2d_prefill_scratch<G8_P_NWARPS_256, G8_P_TILE_256, 256, G8_GQA>(a, ROWB);         \
}                                                                                              \
extern "C" int GQ_SYM(r2d_rad_attn_prefill_h256_gqa, _##TAG)(const RadArgs* a, RadStream s) { \
    R2dArgs r;                                                                                \
    const int rc = fill_paged_row(a, &r, 256, ROWB);                                           \
    if (rc != RAD_OK) return rc;                                                               \
    G8_SPLIT(256, a, &r);                                                                      \
    const int fc = g8_maybe_prefill_i8_fdot2_launch(&r, s);                                    \
    if (fc <= 0) return fc;                                                                    \
    return g8_prefill_launch<256, G8_P_OPT_256 | (XOPT), 0>(&r, (hipStream_t)s);               \
}                                                                                              \
extern "C" int64_t GQ_SYM(r2d_rad_attn_decode_h256_gqa, _##TAG##_scratch)(const RadArgs* a) { \
    return g8_decode_scratch(a, 256, ROWB);                                                    \
}                                                                                              \
extern "C" int GQ_SYM(r2d_rad_attn_decode_h256_gqa, _##TAG)(const RadArgs* a, RadStream s) {  \
    R2dArgs r;                                                                                \
    const int rc = g8_decode_common(a, &r, 256, ROWB);                                         \
    if (rc != RAD_OK) return rc;                                                               \
    const int fc = g8_maybe_decode_i8_fdot2_launch(&r, s);                                     \
    if (fc <= 0) return fc;                                                                    \
    return g8_decode_launch<256, 0, (XOPT)>(&r, s);                                            \
}                                                                                              \
extern "C" int GQ_SYM(r2d_rad_attn_decode_gq_h256_gqa, _##TAG)(const RadArgs* a, RadStream s) { \
    R2dArgs r;                                                                                \
    const int rc = g8_decode_common(a, &r, 256, ROWB);                                         \
    if (rc != RAD_OK) return rc;                                                               \
    R2dGateQuant gq{};                                                                        \
    const int gc = g8_gate_quant_args(a, r, &gq);                                              \
    if (gc != RAD_OK) return gc;                                                               \
    const int uc = g8_maybe_union_i8_launch(&r, (long long)a->scratch_bytes, s, &gq);         \
    if (uc <= 0) return uc;                                                                    \
    const int fc = g8_maybe_decode_i8_fdot2_launch(&r, s, &gq);                                \
    if (fc <= 0) return fc;                                                                    \
    return g8_decode_launch<256, 0, (XOPT)>(&r, s, &gq);                                       \
}                                                                                              \
extern "C" int GQ_SYM(r2d_rad_attn_decode_ghq_h256_gqa, _##TAG)(const RadArgs* a, RadStream s) { \
    R2dArgs r;                                                                                \
    const int rc = g8_decode_common(a, &r, 256, ROWB);                                         \
    if (rc != RAD_OK) return rc;                                                               \
    R2dGateQuant gq{};                                                                        \
    const int gc = g8_gate_quant_args(a, r, &gq, true);                                        \
    if (gc != RAD_OK) return gc;                                                               \
    const int uc = g8_maybe_union_i8_launch(&r, (long long)a->scratch_bytes, s, &gq);         \
    if (uc <= 0) return uc;                                                                    \
    const int fc = g8_maybe_decode_i8_fdot2_launch(&r, s, &gq);                                \
    if (fc <= 0) return fc;                                                                    \
    return g8_decode_launch<256, 0, (XOPT)>(&r, s, &gq);                                       \
}
G8_I8_ENTRIES(i8, 516, O_KVI8)
#undef G8_I8_ENTRIES
#endif  /* R2D_ATTN_H256 */
