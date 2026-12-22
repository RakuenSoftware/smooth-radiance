/* Derived from libr4d/r4d_attn_paged_h128_gqa4.hip by the libr2d rename transform (2026-10-27),
 * then ported to gfx1151; see libr2d/README.md. */
// R2d attention dispatch for the DFlash2 drafter: head_dim 128, 4 queries per KV head, paged
// block 16, sliding window. Instantiations of the split-KV decode body
// (r2d_attn_decode_h256_gqa6.hip) with WIN = 1, as the Gemma 4 and Gemma 3 legs do at h256/gqa2
// and h128/gqa2w.
//
// Decode only. Queries long enough for the query-tiled prefill kernel occur on a drafter only in
// prefill steps; the decode rows declare the decode band (q_len * gqa <= 64), so those steps
// resolve to the prefill kernel of another geometry's unit.
//
// Rationale: a general unified-attention kernel (vLLM's) launches (q_blocks, kv_heads, segments)
// with q_blocks padded for capture, so most workgroups return immediately; on this shape it is
// 8-9x slower than the window-capped DRAM bound. halo keeps the query inside the workgroup (up to
// 64 rows of q_len * gqa), so its grid is (splits, kv_heads, num_seqs) with no dead workgroups.
//
// The same geometry serves attn_paged_qrow: the gqa-4 kernel with each kv head mapped onto two
// query groups (R2dArgs::kv_rep = 2) is the 31B drafter's gqa 8 over a cache that holds each kv
// head once, and q read at its own row pitch (R2dArgs::q_ld). The workgroup then holds q_len * 4
// rows, so a draft block of 16 fits where gqa 8's own decode (q_len <= 8) does not.
#include "r2d.h"
#include "r2d_args.h"
#include "r2d_attn_args.h"
#include "r2d_common.h"
#include <cmath>
#include <algorithm>
using std::max;
#include "r2d_attn_decode_h256_gqa6.hip"

#define B_HEAD_DIM   128
#define B_GQA          4
#define B_BLOCK_SIZE  16

// The h256/gqa6 decode option set (R2D_D_OPT). libr4d's h128 set adds O_KRAW, one-round raw K,
// which is a gfx12 shape the port does not instantiate (r2d_attn_decode_h256_gqa6.hip asserts it
// off), and the set's GPREV turns itself off here: at head_dim 128 a V prefetch is 4 registers more
// than the three it fits in.
#define B_OPT  R2D_D_OPT

extern "C" long r2d_attn_decode_h128_gqa4_scratch_bytes(const R2dArgs* a) {
    return decode_scratch_bytes<B_OPT, 1>(a);
}

extern "C" int r2d_attn_decode_h128_gqa4_fp8kv(const R2dArgs* a, hipStream_t s) {
    return decode_launch<B_HEAD_DIM, B_GQA, B_BLOCK_SIZE, B_OPT, 0, 1>(a, s);
}
extern "C" int r2d_attn_decode_h128_gqa4_bf16kv(const R2dArgs* a, hipStream_t s) {
    return decode_launch<B_HEAD_DIM, B_GQA, B_BLOCK_SIZE, B_OPT, 1, 1>(a, s);
}
// The int8 cache (int8 K and V, an f16 scale each per token and head): K is widened from the paged
// cache a fragment at a time.
extern "C" int r2d_attn_decode_h128_gqa4_i8kv(const R2dArgs* a, hipStream_t s) {
    return decode_launch<B_HEAD_DIM, B_GQA, B_BLOCK_SIZE, B_OPT | O_KVI8, 0, 1>(a, s);
}
// The same over a cache holding each kv head once for kv_rep query groups (O_KVREP), q at
// R2dArgs::q_ld (O_QLD): gqa 8 on this gqa-4 kernel, under attn_paged_qrow.
extern "C" int r2d_attn_decode_h128_gqa4_rep_fp8kv(const R2dArgs* a, hipStream_t s) {
    return decode_launch<B_HEAD_DIM, B_GQA, B_BLOCK_SIZE, B_OPT | O_QLD | O_KVREP, 0, 1>(a, s);
}
extern "C" int r2d_attn_decode_h128_gqa4_rep_bf16kv(const R2dArgs* a, hipStream_t s) {
    return decode_launch<B_HEAD_DIM, B_GQA, B_BLOCK_SIZE, B_OPT | O_QLD | O_KVREP, 1, 1>(a, s);
}
extern "C" int r2d_attn_decode_h128_gqa4_rep_i8kv(const R2dArgs* a, hipStream_t s) {
    return decode_launch<B_HEAD_DIM, B_GQA, B_BLOCK_SIZE, B_OPT | O_KVI8 | O_QLD | O_KVREP, 0, 1>(a,
                                                                                               s);
}

// ============================================================== the plugin ABI entry points

extern "C" int64_t r2d_rad_attn_decode_h128_scratch(const RadArgs* a) {
    return decode_scratch<B_HEAD_DIM, B_GQA, B_BLOCK_SIZE, B_OPT, 1>(a);
}
extern "C" int r2d_rad_attn_decode_h128_fp8(const RadArgs* a, RadStream s) {
    R2dArgs r;
    int rc = decode_common<B_HEAD_DIM, B_GQA, B_BLOCK_SIZE, B_OPT, 1>(a, &r);
    if (rc != RAD_OK) return rc;
    /* Absent descales mean 1.0; see the prefill twins. */
    return r2d_attn_decode_h128_gqa4_fp8kv(&r, (hipStream_t)s);
}
extern "C" int r2d_rad_attn_decode_h128_bf16(const RadArgs* a, RadStream s) {
    R2dArgs r;
    int rc = decode_common<B_HEAD_DIM, B_GQA, B_BLOCK_SIZE, B_OPT, 1>(a, &r);
    if (rc != RAD_OK) return rc;
    return r2d_attn_decode_h128_gqa4_bf16kv(&r, (hipStream_t)s);
}

/* Head_dim 128 at 8 queries per kv head under attn_paged_qrow: the gqa-4 kernel, each kv head
 * mapped onto two query groups (kv_rep 2), q at its own row pitch. */
extern "C" int64_t r2d_rad_attn_qrow_h128_gqa8_scratch(const RadArgs* a) {
    return decode_scratch<B_HEAD_DIM, B_GQA, B_BLOCK_SIZE, B_OPT, 1>(a, 0, 2, true);
}
extern "C" int r2d_rad_attn_qrow_h128_gqa8_fp8(const RadArgs* a, RadStream s) {
    R2dArgs r;
    int rc = decode_common<B_HEAD_DIM, B_GQA, B_BLOCK_SIZE, B_OPT, 1>(a, &r, 0, 2, true);
    if (rc != RAD_OK) return rc;
    return r2d_attn_decode_h128_gqa4_rep_fp8kv(&r, (hipStream_t)s);
}
extern "C" int r2d_rad_attn_qrow_h128_gqa8_bf16(const RadArgs* a, RadStream s) {
    R2dArgs r;
    int rc = decode_common<B_HEAD_DIM, B_GQA, B_BLOCK_SIZE, B_OPT, 1>(a, &r, 0, 2, true);
    if (rc != RAD_OK) return rc;
    return r2d_attn_decode_h128_gqa4_rep_bf16kv(&r, (hipStream_t)s);
}

/* The int8 cache at this geometry: a token's row is 2 * 128 + 4 = 260 bytes. */
extern "C" int64_t r2d_rad_attn_decode_h128_i8_scratch(const RadArgs* a) {
    return decode_scratch<B_HEAD_DIM, B_GQA, B_BLOCK_SIZE, B_OPT, 1>(a, 2 * B_HEAD_DIM + 4);
}
extern "C" int r2d_rad_attn_decode_h128_i8(const RadArgs* a, RadStream s) {
    R2dArgs r;
    int rc = decode_common<B_HEAD_DIM, B_GQA, B_BLOCK_SIZE, B_OPT, 1>(a, &r, 2 * B_HEAD_DIM + 4);
    if (rc != RAD_OK) return rc;
    return r2d_attn_decode_h128_gqa4_i8kv(&r, (hipStream_t)s);
}
extern "C" int64_t r2d_rad_attn_qrow_h128_gqa8_i8_scratch(const RadArgs* a) {
    return decode_scratch<B_HEAD_DIM, B_GQA, B_BLOCK_SIZE, B_OPT, 1>(a, 2 * B_HEAD_DIM + 4, 2, true);
}
extern "C" int r2d_rad_attn_qrow_h128_gqa8_i8(const RadArgs* a, RadStream s) {
    R2dArgs r;
    int rc = decode_common<B_HEAD_DIM, B_GQA, B_BLOCK_SIZE, B_OPT, 1>(a, &r, 2 * B_HEAD_DIM + 4, 2,
                                                                       true);
    if (rc != RAD_OK) return rc;
    return r2d_attn_decode_h128_gqa4_rep_i8kv(&r, (hipStream_t)s);
}
