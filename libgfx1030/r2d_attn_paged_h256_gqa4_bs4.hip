// R2d attention at 4 queries per KV head, head_dim 256, KV page of 4 tokens:
// Qwen4-35B-A3B's QSA layers at four ranks (16 query heads over 2 KV heads).
// Geometry only; r2d_attn_paged_gqa8.hip is the body.
#define R2D_ATTN_GQA  4
#define R2D_ATTN_H128 0
#define R2D_ATTN_H64  0
#define G8_BLOCK_SIZE 4
#define G8_SYM_TAG    _bs4
#define R2D_ATTN_GQ   1
#define G8_UNION      1

#include "r2d_attn_paged_gqa8.hip"
