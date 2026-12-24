/* v20_attn_paged.hip -- paged attention (bf16 and i8 KV cache) for Vega 20 (MI60, gfx906, wave64).
 *
 * Implements:
 *   v20_rad_attn_paged(const RadArgs*, RadStream)
 *   v20_attn_paged_tree(const RadArgs*, RadStream)
 *   v20_attn_scratch(const RadArgs*)
 *
 * Design tailored for gfx906 wave64 (64 CUs, 256 VGPRs/SIMD, 16 KiB L1/CU, ~1 TB/s HBM2):
 *   - 1 wave64 owns 1 (query_token, query_head, kv_split) slice:
 *       HD =  64 -> 1 float/lane ( 2 VGPRs for Q+O)
 *       HD = 128 -> 2 floats/lane ( 4 VGPRs for Q+O)
 *       HD = 256 -> 4 floats/lane ( 8 VGPRs for Q+O)
 *       HD = 512 -> 8 floats/lane (16 VGPRs for Q+O)
 *     Total VGPR footprint stays ~32-48 VGPRs -> high occupancy (5-6 wave64s/SIMD) with zero spills
 *     and zero LDS usage.
 *   - Multiple query heads sharing the same (seq, tok, kv_head, split) are grouped into one
 *     workgroup (up to 4 waves = 256 threads) so they hit the same KV blocks in L1 cache.
 *   - Supports ANY gqa >= 1, block_size >= 1 (16), head_dim in {64, 128, 256, 512}, causal in {0,1},
 *     window >= 0, ragged cu_seqlens, pitched q and out, and both bf16 and i8 KV caches.
 *   - Exact byte-for-byte compatibility with libr4d and libref KV cache layouts:
 *       bf16: [num_blocks, kv_heads, block_size, >= 2*HD] uint16_t (K then V)
 *       i8:   [num_blocks, kv_heads, block_size, 2*HD+4]  int8_t
 *             (HD bytes K codes, HD bytes V codes, f16 K scale at +2*HD, f16 V scale at +2*HD+2).
 *   - Split-KV (FlashDecoding) when scratch is supplied and decode parallelism is low, merging
 *     full-f32 partials in a lightweight wave64 combine pass.
 */
#include "v20_plugin.h"
#include "v20_args.h"
#include "v20_common.h"
#include "v20_fwht.h"

#include <cmath>
#include <cstdint>
#include <cstring>

namespace {

enum : int {
    AP_Q = 0, AP_KV, AP_BT, AP_SEQ, AP_KDS, AP_VDS, AP_CU, AP_OUT,
    AP_TPAR = 8,
    AP_GQ_GATE = 8, AP_GQ_Q8 = 9, AP_GQ_SC = 10,
    AP_Q8_Q = 8, AP_Q8_S = 9
};

constexpr float kTopI8   = 127.0f;
constexpr float kI8Floor = 1e-8f;

__device__ __forceinline__ uint32_t attn_i8_step_pos(uint32_t c) {
    return (c & ~12u) | ((c & 4u) << 1) | ((c & 8u) >> 1);
}

constexpr int kMaxSplits = 32;
constexpr size_t kScratchCap = 32ULL << 20;      /* 32 MiB cap for split-KV partials */
constexpr float kLog2e = 1.4426950408889634f;

__device__ __forceinline__ int32_t ldg_i32(const int32_t* p) {
    return *(const __attribute__((address_space(1))) int32_t*)p;
}
__device__ __forceinline__ uint16_t ldg_u16_at(const uint16_t* p, size_t i) {
    return (uint16_t)ldg_u16(p + i);
}

static inline size_t align_up_256(size_t x) { return (x + 255u) & ~size_t(255u); }

/* Split-KV scratch layout:
 *   [0 .. ml_bytes): float2 part_ml[total_q * q_heads * splits]   (.x = max, .y = sum)
 *   [ml_bytes ..  ): float  part_o [total_q * q_heads * splits * head_dim]
 */
static inline size_t attn_ml_bytes(int total_q, int q_heads, int splits) {
    return align_up_256((size_t)total_q * (size_t)q_heads * (size_t)splits * sizeof(float2));
}

static inline size_t attn_scratch_bytes(int total_q, int q_heads, int head_dim, int splits) {
    if (splits <= 1) return 0;
    const size_t ml = attn_ml_bytes(total_q, q_heads, splits);
    const size_t po = (size_t)total_q * (size_t)q_heads * (size_t)splits *
                      (size_t)head_dim * sizeof(float);
    return ml + po;
}

static inline int pick_splits(int total_q, int q_heads, int head_dim, int ctx_bound,
                              int window, void* scratch, int64_t scratch_bytes,
                              int min_ctx = 256) {
    if (!scratch || scratch_bytes <= 0) return 1;
    const int eff_ctx = (window > 0 && window < ctx_bound) ? window : ctx_bound;
    if (eff_ctx < min_ctx) return 1;
    const long long base_waves = (long long)total_q * (long long)q_heads;
    if (base_waves >= 512) return 1;
    int target = (int)((512 + base_waves - 1) / base_waves);
    int by_ctx = eff_ctx / 32;
    if (min_ctx >= 256) by_ctx = eff_ctx / 64;
    int sp = target < by_ctx ? target : by_ctx;
    if (sp > kMaxSplits) sp = kMaxSplits;
    if (sp < 1) sp = 1;
    while (sp > 1 && attn_scratch_bytes(total_q, q_heads, head_dim, sp) > (size_t)scratch_bytes)
        --sp;
    return sp;
}

static inline int pick_waves_for_gqa(int gqa) {
    if (gqa <= 1) return 1;
    if (gqa == 2) return 2;
    if (gqa == 3 || gqa == 6) return 3;
    return 4;
}

/* Kernel arguments passed by value in kernarg memory. */
struct AttnArgs {
    const uint16_t* q;
    const void*     kv;
    const int32_t*  bt;
    const int32_t*  su;
    const float*    kds;
    const float*    vds;
    const int32_t*  cu;
    const int32_t*  tpar;
    uint16_t*       out;
    float2*         part_ml;
    float*          part_o;

    int32_t total_q;
    int32_t num_seqs;
    int32_t uniform_qlen;
    int32_t q_heads;
    int32_t kv_heads;
    int32_t gqa;
    int32_t g_groups;
    int32_t waves_per_blk;
    int32_t block_size;
    int32_t max_blocks;
    int32_t window;
    int32_t causal;
    int32_t splits;
    float   scale;

    int64_t q_rs;
    int64_t q_hs;
    int64_t o_rs;
    int64_t o_hs;
    int64_t kv_sb;
    int64_t kv_sh;
    int64_t kv_so;
    int64_t bt_rs;
    int64_t bt_cs;

    /* Optional fused gate + FWHT-128 i8g quantisation (attn_paged_gate_had_quant) */
    const uint16_t* gate;
    uint8_t*        q8;
    float*          q8_scale;
    int64_t         g_ld;
    int64_t         q8_ld;
    int64_t         s_ld;
    int32_t         q8_align4;
    int32_t         q8_align2;
};

/* ================================================================== lane-dimension helpers
 * Fixed mapping between (wave64 lane, local element e in [0, HD/64)) and head dimension d:
 *   HD =  64 (E=1): d = lane
 *   HD = 128 (E=2): d = lane * 2 + e
 *   HD = 256 (E=4): d = lane * 4 + e
 *   HD = 512 (E=8): e < 4 -> lane * 4 + e; e >= 4 -> 256 + lane * 4 + (e - 4)
 *
 * This layout gives 100% coalesced, naturally aligned loads on every KV cache slot for BOTH
 * bf16 (uint16 / uint32 / u32x2) and i8 (int8 / uint16 / uint32, 4-byte aligned on all slots
 * because 2*HD+4 is a multiple of 4).
 */
template <int HD>
__device__ __forceinline__ void load_q_lane(const uint16_t* __restrict__ qp, uint32_t lane,
                                            float (&qf)[HD / kWave]) {
    if constexpr (HD == 64) {
        qf[0] = bf16_to_f32(ldg_u16_at(qp, lane));
    } else if constexpr (HD == 128) {
        const uint32_t d0 = lane * 2u;
        qf[0] = bf16_to_f32(ldg_u16_at(qp, d0));
        qf[1] = bf16_to_f32(ldg_u16_at(qp, d0 + 1u));
    } else if constexpr (HD == 256) {
        const uint32_t d0 = lane * 4u;
#pragma unroll
        for (int e = 0; e < 4; ++e) qf[e] = bf16_to_f32(ldg_u16_at(qp, d0 + (uint32_t)e));
    } else {
        static_assert(HD == 512, "HD must be 64, 128, 256, or 512");
        const uint32_t d0 = lane * 4u;
#pragma unroll
        for (int e = 0; e < 4; ++e) qf[e]     = bf16_to_f32(ldg_u16_at(qp, d0 + (uint32_t)e));
#pragma unroll
        for (int e = 0; e < 4; ++e) qf[4 + e] = bf16_to_f32(ldg_u16_at(qp, 256u + d0 + (uint32_t)e));
    }
}

template <int HD>
__device__ __forceinline__ void store_out_lane(uint16_t* __restrict__ op, uint32_t lane,
                                               const float (&ov)[HD / kWave]) {
    const bool aligned4 = (((uintptr_t)op & 3u) == 0u);
    if constexpr (HD == 64) {
        op[lane] = f32_to_bf16(ov[0]);
    } else if constexpr (HD == 128) {
        const uint32_t d0 = lane * 2u;
        if (aligned4) {
            *(uint32_t*)(op + d0) = bf16x2_rne(ov[0], ov[1]);
        } else {
            op[d0]      = f32_to_bf16(ov[0]);
            op[d0 + 1u] = f32_to_bf16(ov[1]);
        }
    } else if constexpr (HD == 256) {
        const uint32_t d0 = lane * 4u;
        if (aligned4) {
            *(uint32_t*)(op + d0)      = bf16x2_rne(ov[0], ov[1]);
            *(uint32_t*)(op + d0 + 2u) = bf16x2_rne(ov[2], ov[3]);
        } else {
#pragma unroll
            for (int e = 0; e < 4; ++e) op[d0 + (uint32_t)e] = f32_to_bf16(ov[e]);
        }
    } else {
        static_assert(HD == 512, "HD must be 64, 128, 256, or 512");
        const uint32_t d0 = lane * 4u;
        if (aligned4) {
            *(uint32_t*)(op + d0)             = bf16x2_rne(ov[0], ov[1]);
            *(uint32_t*)(op + d0 + 2u)        = bf16x2_rne(ov[2], ov[3]);
            *(uint32_t*)(op + 256u + d0)      = bf16x2_rne(ov[4], ov[5]);
            *(uint32_t*)(op + 256u + d0 + 2u) = bf16x2_rne(ov[6], ov[7]);
        } else {
#pragma unroll
            for (int e = 0; e < 4; ++e) op[d0 + (uint32_t)e]        = f32_to_bf16(ov[e]);
#pragma unroll
            for (int e = 0; e < 4; ++e) op[256u + d0 + (uint32_t)e] = f32_to_bf16(ov[4 + e]);
        }
    }
}

template <int HD>
__device__ __forceinline__ void store_out_zero(uint16_t* __restrict__ op, uint32_t lane) {
    float z[HD / kWave];
#pragma unroll
    for (int e = 0; e < HD / kWave; ++e) z[e] = 0.0f;
    store_out_lane<HD>(op, lane, z);
}

/* Fused sigmoid(gate) * bf16(attn_out) -> bf16 out + FWHT-128 per-128-group symmetric i8 quant.
 * Exact byte-for-byte match to attn_paged followed by v20_rad_gate_had_quant_i8g (HD in {128, 256}). */
template <int HD>
__device__ __forceinline__ void store_out_ghq_lane(
    uint16_t* __restrict__ op, const uint16_t* __restrict__ gp,
    uint8_t* __restrict__ qp, float* __restrict__ sp, uint32_t lane,
    const float (&ov)[HD / kWave], int q_align4, int q_align2) {
    if constexpr (HD == 128) {
        const uint32_t d0 = lane * 2u;
        float v[2];
        uint16_t yb[2];
#pragma unroll
        for (int e = 0; e < 2; ++e) {
            const float x  = bf16_to_f32(f32_to_bf16(ov[e]));
            const float g  = bf16_to_f32(ldg_u16_at(gp, d0 + (uint32_t)e));
            const float sg = 1.0f / (1.0f + expf(-g));
            yb[e] = f32_to_bf16(sg * x);
            v[e]  = bf16_to_f32(yb[e]);
        }
        if (((uintptr_t)op & 3u) == 0u) {
            *(uint32_t*)(op + d0) = (uint32_t)yb[0] | ((uint32_t)yb[1] << 16);
        } else {
            op[d0] = yb[0]; op[d0 + 1u] = yb[1];
        }
        v20_fwht128_wave64(v, (int)lane);
        const float m  = wave_max(fmaxf(fabsf(v[0]), fabsf(v[1])));
        const float sc = (m > 0.0f) ? m * (1.0f / kTopI8) : 1.0f;
        if (lane == 0u) sp[0] = sc;
        const float inv = 1.0f / sc;
        const uint8_t b0 = (uint8_t)f32_to_i8_sym_rtne(v[0] * inv);
        const uint8_t b1 = (uint8_t)f32_to_i8_sym_rtne(v[1] * inv);
        if (q_align2) {
            *(uint16_t*)(qp + d0) = (uint16_t)((uint16_t)b0 | ((uint16_t)b1 << 8));
        } else {
            qp[d0] = b0; qp[d0 + 1u] = b1;
        }
    } else if constexpr (HD == 256) {
        const uint32_t half  = (lane >> 5) & 1u;
        const uint32_t hlane = lane & 31u;
        const uint32_t d0    = half * 128u + hlane * 4u;
        float v[4];
        uint16_t yb[4];
#pragma unroll
        for (int e = 0; e < 4; ++e) {
            const float x  = bf16_to_f32(f32_to_bf16(ov[e]));
            const float g  = bf16_to_f32(ldg_u16_at(gp, d0 + (uint32_t)e));
            const float sg = 1.0f / (1.0f + expf(-g));
            yb[e] = f32_to_bf16(sg * x);
            v[e]  = bf16_to_f32(yb[e]);
        }
        if (((uintptr_t)op & 3u) == 0u) {
            *(uint32_t*)(op + d0)      = (uint32_t)yb[0] | ((uint32_t)yb[1] << 16);
            *(uint32_t*)(op + d0 + 2u) = (uint32_t)yb[2] | ((uint32_t)yb[3] << 16);
        } else {
#pragma unroll
            for (int e = 0; e < 4; ++e) op[d0 + (uint32_t)e] = yb[e];
        }
        v20_fwht128_half32(v, (int)hlane);
        float m = fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3])));
        m = v20_xor_max<32>(m);
        const float sc = (m > 0.0f) ? m * (1.0f / kTopI8) : 1.0f;
        if (hlane == 0u) sp[half] = sc;
        const float inv = 1.0f / sc;
        const uint32_t b0 = (uint32_t)(uint8_t)f32_to_i8_sym_rtne(v[0] * inv);
        const uint32_t b1 = (uint32_t)(uint8_t)f32_to_i8_sym_rtne(v[1] * inv);
        const uint32_t b2 = (uint32_t)(uint8_t)f32_to_i8_sym_rtne(v[2] * inv);
        const uint32_t b3 = (uint32_t)(uint8_t)f32_to_i8_sym_rtne(v[3] * inv);
        const uint32_t pk = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
        if (q_align4) {
            *(uint32_t*)(qp + d0) = pk;
        } else {
            qp[d0 + 0u] = (uint8_t)b0; qp[d0 + 1u] = (uint8_t)b1;
            qp[d0 + 2u] = (uint8_t)b2; qp[d0 + 3u] = (uint8_t)b3;
        }
    }
}

template <int HD>
__device__ __forceinline__ void store_out_zero_ghq(
    uint16_t* __restrict__ op, uint8_t* __restrict__ qp, float* __restrict__ sp, uint32_t lane) {
    store_out_zero<HD>(op, lane);
    if constexpr (HD == 128) {
        qp[lane * 2u] = 0; qp[lane * 2u + 1u] = 0;
        if (lane == 0u) sp[0] = 1.0f;
    } else if constexpr (HD == 256) {
        const uint32_t d0 = lane * 4u;
#pragma unroll
        for (int e = 0; e < 4; ++e) qp[d0 + (uint32_t)e] = 0;
        if (lane == 0u) sp[0] = 1.0f;
        if (lane == 32u) sp[1] = 1.0f;
    }
}

/* Sequence lookup matching libref's seq_of(cu, n_seq, tok):
 * largest s in [0, num_seqs - 1] such that cu[s] <= tok (or 0 if tok < cu[1]). */
__device__ __forceinline__ int find_seq(const int32_t* __restrict__ cu, int num_seqs, int tok) {
    int lo = 0, hi = num_seqs - 1;
    while (lo < hi) {
        const int mid = (lo + hi + 1) >> 1;
        if (ldg_i32(cu + mid) <= tok) lo = mid;
        else                          hi = mid - 1;
    }
    return lo;
}

/* ================================================================== main paged attention kernel */
enum KvFmt : int { KV_BF16 = 0, KV_I8 = 1, KV_FP8 = 2 };

template <int HD, int KV_FMT, bool SPLIT, bool TREE, bool GHQ = false>
__global__ __launch_bounds__(256) void attn_paged_kernel(const AttnArgs A) {
    constexpr int E = HD / kWave;

    const uint32_t lane = threadIdx.x & (kWave - 1);
    const uint32_t wave = threadIdx.x / kWave;

    const int tok   = (int)blockIdx.x;
    if (A.cu && (tok < ldg_i32(A.cu) || tok >= ldg_i32(A.cu + A.num_seqs))) return;
    const int kh    = (int)blockIdx.y / A.g_groups;
    const int g_grp = (int)blockIdx.y - kh * A.g_groups;
    const int g     = g_grp * A.waves_per_blk + (int)wave;
    if (g >= A.gqa) return;

    const int h  = kh * A.gqa + g;
    const int sp = SPLIT ? (int)blockIdx.z : 0;

    int seq, c0, qlen, qi;
    if (A.cu) {
        seq  = find_seq(A.cu, A.num_seqs, tok);
        c0   = ldg_i32(A.cu + seq);
        const int c1 = ldg_i32(A.cu + seq + 1);
        qlen = c1 - c0;
        qi   = tok - c0;
    } else {
        seq  = tok / A.uniform_qlen;
        c0   = seq * A.uniform_qlen;
        qlen = A.uniform_qlen;
        qi   = tok - c0;
    }

    const size_t part_idx = SPLIT
        ? (((size_t)tok * (size_t)A.q_heads + (size_t)h) * (size_t)A.splits + (size_t)sp)
        : 0u;

    if (qlen <= 0) {
        if constexpr (SPLIT) {
            if (lane == 0u) A.part_ml[part_idx] = make_float2(-INFINITY, 0.0f);
        } else {
            store_out_zero<HD>(A.out + (size_t)tok * (size_t)A.o_rs + (size_t)h * (size_t)A.o_hs, lane);
        }
        return;
    }

    const int ctx  = ldg_i32(A.su + seq);
    const int jcap = A.max_blocks * A.block_size;
    const int jend = ctx < jcap ? ctx : jcap;
    const int base = ctx - qlen;
    const int pos  = base + qi;

    /* Speculative tree verify mask (all wave-uniform -> stays in SGPRs, 0 extra VGPRs):
     *   pj == -2 or qi >= 64 -> ordinary causal row (is_tree = false, wpos = pos, tmask = ~0ull).
     *   otherwise            -> bitmask of self + ancestors within block, window measured from
     *                           wpos = base + depth. */
    bool     is_tree = false;
    uint64_t tmask   = ~0ull;
    int      wpos    = pos;
    if constexpr (TREE) {
        if (qi < 64) {
            int pj = ldg_i32(A.tpar + tok);
            if (pj != -2) {
                is_tree = true;
                tmask   = 1ull << (uint32_t)qi;
                int tdep = 0;
                for (int at = qi; pj >= 0 && pj < at; ) {
                    tmask |= 1ull << (uint32_t)pj;
                    ++tdep;
                    at = pj;
                    pj = ldg_i32(A.tpar + c0 + pj);
                }
                wpos = base + tdep;
            }
        }
    }

    /* Exact visible key interval [j_lo, j_hi) matching libref/ref_attn.cpp:
     *   causal=1: j <= pos;   window>0: wpos - j < window
     *   causal=0: j < ctx;    window>0: |wpos - j| < window */
    int j_lo = 0;
    int j_hi = jend;
    if (A.causal) {
        if (pos + 1 < j_hi) j_hi = pos + 1;
    }
    if (A.window > 0) {
        const int wlo = wpos - A.window + 1;
        if (wlo > j_lo) j_lo = wlo;
        if (!A.causal) {
            const int whi = wpos + A.window;
            if (whi < j_hi) j_hi = whi;
        }
    }
    if (j_lo < 0) j_lo = 0;

    int s_lo = j_lo;
    int s_hi = j_hi;
    if constexpr (SPLIT) {
        const int nkeys = j_hi - j_lo;
        if (nkeys <= 0) {
            if (lane == 0u) A.part_ml[part_idx] = make_float2(-INFINITY, 0.0f);
            return;
        }
        int chunk = (nkeys + A.splits - 1) / A.splits;
        if (nkeys >= A.splits * A.block_size) {
            chunk = ((chunk + A.block_size - 1) / A.block_size) * A.block_size;
        }
        s_lo = j_lo + sp * chunk;
        s_hi = (s_lo + chunk < j_hi) ? (s_lo + chunk) : j_hi;
        if (s_lo >= s_hi) {
            if (lane == 0u) A.part_ml[part_idx] = make_float2(-INFINITY, 0.0f);
            return;
        }
    } else {
        if (s_lo >= s_hi) {
            uint16_t* __restrict__ op = A.out + (size_t)tok * (size_t)A.o_rs + (size_t)h * (size_t)A.o_hs;
            if constexpr (GHQ) {
                const size_t row_id = (size_t)tok * (size_t)A.q_heads + (size_t)h;
                uint8_t* __restrict__ qp = A.q8 + row_id * (size_t)A.q8_ld;
                float*   __restrict__ sp = A.q8_scale + row_id * (size_t)A.s_ld;
                store_out_zero_ghq<HD>(op, qp, sp, lane);
            } else {
                store_out_zero<HD>(op, lane);
            }
            return;
        }
    }

    /* Load Q into lane registers once. */
    float qf[E];
    load_q_lane<HD>(A.q + (size_t)tok * (size_t)A.q_rs + (size_t)h * (size_t)A.q_hs, lane, qf);

    const float kds = (KV_FMT != KV_I8 && A.kds) ? ldg_f32(A.kds + (size_t)seq * (size_t)A.kv_heads + (size_t)kh) : 1.0f;
    const float vds = (KV_FMT != KV_I8 && A.vds) ? ldg_f32(A.vds + (size_t)seq * (size_t)A.kv_heads + (size_t)kh) : 1.0f;
    const int32_t* __restrict__ bt_row = A.bt + (size_t)seq * (size_t)A.bt_rs;

    float acc[E];
#pragma unroll
    for (int e = 0; e < E; ++e) acc[e] = 0.0f;
    float m = -INFINITY;
    float l = 0.0f;

    /* Walk KV blocks over [s_lo, s_hi) with one block-table read per block. */
    int blk_idx = s_lo / A.block_size;
    int off     = s_lo - blk_idx * A.block_size;
    int j       = s_lo;

    while (j < s_hi) {
        const int rem = A.block_size - off;
        const int cnt = (s_hi - j < rem) ? (s_hi - j) : rem;
        const int blk = ldg_i32(bt_row + (size_t)blk_idx * (size_t)A.bt_cs);

        if (blk >= 0) {
            size_t slot_off = (size_t)blk * (size_t)A.kv_sb + (size_t)kh * (size_t)A.kv_sh +
                              (size_t)off * (size_t)A.kv_so;

            for (int u = 0; u < cnt; ++u, slot_off += (size_t)A.kv_so) {
                if constexpr (TREE) {
                    const int cur_j = j + u;
                    if (is_tree && cur_j >= base &&
                        !((tmask >> (uint32_t)(cur_j - base)) & 1ull))
                        continue;
                }
                float local_dot = 0.0f;
                float km, vm;
                float vf[E];

                if constexpr (KV_FMT == KV_I8) {
                    const int8_t* __restrict__ row = (const int8_t*)A.kv + slot_off;
                    /* Uniform 4-byte scale load: f16 K scale (lo16), f16 V scale (hi16). */
                    const uint32_t sc_pk = ldg_u32((const uint32_t*)(row + 2 * HD));
                    km = f16_to_f32((uint16_t)(sc_pk & 0xffffu));
                    vm = f16_to_f32((uint16_t)(sc_pk >> 16));

                    if constexpr (HD == 64) {
                        const float k0 = (float)row[lane];
                        const float v0 = (float)row[64u + lane];
                        local_dot = qf[0] * k0;
                        vf[0] = v0;
                    } else if constexpr (HD == 128) {
                        const uint32_t d0 = lane * 2u;
                        const uint16_t k2 = ldg_u16_at((const uint16_t*)(row + d0), 0);
                        const uint16_t v2 = ldg_u16_at((const uint16_t*)(row + 128u + d0), 0);
                        typedef __fp16 v20_h2 __attribute__((ext_vector_type(2)));
                        const v20_h2 qh = { (__fp16)qf[0], (__fp16)qf[1] };
                        const v20_h2 kh_v = { (__fp16)(int8_t)(k2 & 0xffu), (__fp16)(int8_t)(k2 >> 8) };
                        local_dot = __builtin_amdgcn_fdot2(qh, kh_v, 0.0f, false);
                        vf[0] = (float)(int8_t)(v2 & 0xffu);
                        vf[1] = (float)(int8_t)(v2 >> 8);
                    } else if constexpr (HD == 256) {
                        const uint32_t d0 = lane * 4u;
                        const uint32_t k4 = ldg_u32((const uint32_t*)(row + d0));
                        const uint32_t v4 = ldg_u32((const uint32_t*)(row + 256u + d0));
                        typedef __fp16 v20_h2 __attribute__((ext_vector_type(2)));
                        const v20_h2 q0 = { (__fp16)qf[0], (__fp16)qf[1] };
                        const v20_h2 q1 = { (__fp16)qf[2], (__fp16)qf[3] };
                        const v20_h2 k0 = { (__fp16)(int8_t)(k4 & 0xffu), (__fp16)(int8_t)((k4 >> 8) & 0xffu) };
                        const v20_h2 k1 = { (__fp16)(int8_t)((k4 >> 16) & 0xffu), (__fp16)(int8_t)(k4 >> 24) };
                        local_dot = __builtin_amdgcn_fdot2(q1, k1, __builtin_amdgcn_fdot2(q0, k0, 0.0f, false), false);
                        vf[0] = (float)(int8_t)(v4 & 0xffu);
                        vf[1] = (float)(int8_t)((v4 >> 8) & 0xffu);
                        vf[2] = (float)(int8_t)((v4 >> 16) & 0xffu);
                        vf[3] = (float)(int8_t)(v4 >> 24);
                    } else {
                        const uint32_t d0 = lane * 4u;
                        const uint32_t k4a = ldg_u32((const uint32_t*)(row + d0));
                        const uint32_t k4b = ldg_u32((const uint32_t*)(row + 256u + d0));
                        const uint32_t v4a = ldg_u32((const uint32_t*)(row + 512u + d0));
                        const uint32_t v4b = ldg_u32((const uint32_t*)(row + 768u + d0));
                        typedef __fp16 v20_h2 __attribute__((ext_vector_type(2)));
                        const v20_h2 q0 = { (__fp16)qf[0], (__fp16)qf[1] };
                        const v20_h2 q1 = { (__fp16)qf[2], (__fp16)qf[3] };
                        const v20_h2 q2 = { (__fp16)qf[4], (__fp16)qf[5] };
                        const v20_h2 q3 = { (__fp16)qf[6], (__fp16)qf[7] };
                        const v20_h2 k0 = { (__fp16)(int8_t)(k4a & 0xffu), (__fp16)(int8_t)((k4a >> 8) & 0xffu) };
                        const v20_h2 k1 = { (__fp16)(int8_t)((k4a >> 16) & 0xffu), (__fp16)(int8_t)(k4a >> 24) };
                        const v20_h2 k2 = { (__fp16)(int8_t)(k4b & 0xffu), (__fp16)(int8_t)((k4b >> 8) & 0xffu) };
                        const v20_h2 k3 = { (__fp16)(int8_t)((k4b >> 16) & 0xffu), (__fp16)(int8_t)(k4b >> 24) };
                        float s0 = __builtin_amdgcn_fdot2(q1, k1, __builtin_amdgcn_fdot2(q0, k0, 0.0f, false), false);
                        local_dot = __builtin_amdgcn_fdot2(q3, k3, __builtin_amdgcn_fdot2(q2, k2, s0, false), false);
                        vf[0] = (float)(int8_t)(v4a & 0xffu);
                        vf[1] = (float)(int8_t)((v4a >> 8) & 0xffu);
                        vf[2] = (float)(int8_t)((v4a >> 16) & 0xffu);
                        vf[3] = (float)(int8_t)(v4a >> 24);
                        vf[4] = (float)(int8_t)(v4b & 0xffu);
                        vf[5] = (float)(int8_t)((v4b >> 8) & 0xffu);
                        vf[6] = (float)(int8_t)((v4b >> 16) & 0xffu);
                        vf[7] = (float)(int8_t)(v4b >> 24);
                    }
                } else if constexpr (KV_FMT == KV_FP8) {
                    const uint8_t* __restrict__ row = (const uint8_t*)A.kv + slot_off;
                    km = kds;
                    vm = vds;

                    if constexpr (HD == 64) {
                        local_dot = qf[0] * e4m3_to_f32(row[lane]);
                        vf[0] = e4m3_to_f32(row[64u + lane]);
                    } else if constexpr (HD == 128) {
                        const uint32_t d0 = lane * 2u;
                        const uint16_t k2 = ldg_u16_at((const uint16_t*)(row + d0), 0);
                        const uint16_t v2 = ldg_u16_at((const uint16_t*)(row + 128u + d0), 0);
                        local_dot = qf[0] * e4m3_to_f32((uint8_t)(k2 & 0xffu)) +
                                    qf[1] * e4m3_to_f32((uint8_t)(k2 >> 8));
                        vf[0] = e4m3_to_f32((uint8_t)(v2 & 0xffu));
                        vf[1] = e4m3_to_f32((uint8_t)(v2 >> 8));
                    } else if constexpr (HD == 256) {
                        const uint32_t d0 = lane * 4u;
                        const uint32_t k4 = ldg_u32((const uint32_t*)(row + d0));
                        const uint32_t v4 = ldg_u32((const uint32_t*)(row + 256u + d0));
                        local_dot = (qf[0] * e4m3_to_f32((uint8_t)(k4 & 0xffu)) +
                                     qf[1] * e4m3_to_f32((uint8_t)((k4 >> 8) & 0xffu))) +
                                    (qf[2] * e4m3_to_f32((uint8_t)((k4 >> 16) & 0xffu)) +
                                     qf[3] * e4m3_to_f32((uint8_t)(k4 >> 24)));
                        vf[0] = e4m3_to_f32((uint8_t)(v4 & 0xffu));
                        vf[1] = e4m3_to_f32((uint8_t)((v4 >> 8) & 0xffu));
                        vf[2] = e4m3_to_f32((uint8_t)((v4 >> 16) & 0xffu));
                        vf[3] = e4m3_to_f32((uint8_t)(v4 >> 24));
                    } else {
                        const uint32_t d0 = lane * 4u;
                        const uint32_t k4a = ldg_u32((const uint32_t*)(row + d0));
                        const uint32_t k4b = ldg_u32((const uint32_t*)(row + 256u + d0));
                        const uint32_t v4a = ldg_u32((const uint32_t*)(row + 512u + d0));
                        const uint32_t v4b = ldg_u32((const uint32_t*)(row + 768u + d0));
                        const float s0 = (qf[0] * e4m3_to_f32((uint8_t)(k4a & 0xffu)) +
                                          qf[1] * e4m3_to_f32((uint8_t)((k4a >> 8) & 0xffu))) +
                                         (qf[2] * e4m3_to_f32((uint8_t)((k4a >> 16) & 0xffu)) +
                                          qf[3] * e4m3_to_f32((uint8_t)(k4a >> 24)));
                        const float s1 = (qf[4] * e4m3_to_f32((uint8_t)(k4b & 0xffu)) +
                                          qf[5] * e4m3_to_f32((uint8_t)((k4b >> 8) & 0xffu))) +
                                         (qf[6] * e4m3_to_f32((uint8_t)((k4b >> 16) & 0xffu)) +
                                          qf[7] * e4m3_to_f32((uint8_t)(k4b >> 24)));
                        local_dot = s0 + s1;
                        vf[0] = e4m3_to_f32((uint8_t)(v4a & 0xffu));
                        vf[1] = e4m3_to_f32((uint8_t)((v4a >> 8) & 0xffu));
                        vf[2] = e4m3_to_f32((uint8_t)((v4a >> 16) & 0xffu));
                        vf[3] = e4m3_to_f32((uint8_t)(v4a >> 24));
                        vf[4] = e4m3_to_f32((uint8_t)(v4b & 0xffu));
                        vf[5] = e4m3_to_f32((uint8_t)((v4b >> 8) & 0xffu));
                        vf[6] = e4m3_to_f32((uint8_t)((v4b >> 16) & 0xffu));
                        vf[7] = e4m3_to_f32((uint8_t)(v4b >> 24));
                    }
                } else {
                    const uint16_t* __restrict__ row = (const uint16_t*)A.kv + slot_off;
                    km = kds;
                    vm = vds;

                    if constexpr (HD == 64) {
                        local_dot = qf[0] * bf16_to_f32(ldg_u16_at(row, lane));
                        vf[0] = bf16_to_f32(ldg_u16_at(row, 64u + lane));
                    } else if constexpr (HD == 128) {
                        const uint32_t d0 = lane * 2u;
                        const uint32_t k2 = ldg_u32((const uint32_t*)(row + d0));
                        const uint32_t v2 = ldg_u32((const uint32_t*)(row + 128u + d0));
                        local_dot = qf[0] * bf16w_lo(k2) + qf[1] * bf16w_hi(k2);
                        vf[0] = bf16w_lo(v2);
                        vf[1] = bf16w_hi(v2);
                    } else if constexpr (HD == 256) {
                        const uint32_t d0 = lane * 4u;
                        const v20_u32x2 k4 = *(const __attribute__((address_space(1))) v20_u32x2*)(row + d0);
                        const v20_u32x2 v4 = *(const __attribute__((address_space(1))) v20_u32x2*)(row + 256u + d0);
                        local_dot = (qf[0] * bf16w_lo(k4.x) + qf[1] * bf16w_hi(k4.x)) +
                                    (qf[2] * bf16w_lo(k4.y) + qf[3] * bf16w_hi(k4.y));
                        vf[0] = bf16w_lo(v4.x);
                        vf[1] = bf16w_hi(v4.x);
                        vf[2] = bf16w_lo(v4.y);
                        vf[3] = bf16w_hi(v4.y);
                    } else {
                        const uint32_t d0 = lane * 4u;
                        const v20_u32x2 k4a = *(const __attribute__((address_space(1))) v20_u32x2*)(row + d0);
                        const v20_u32x2 k4b = *(const __attribute__((address_space(1))) v20_u32x2*)(row + 256u + d0);
                        const v20_u32x2 v4a = *(const __attribute__((address_space(1))) v20_u32x2*)(row + 512u + d0);
                        const v20_u32x2 v4b = *(const __attribute__((address_space(1))) v20_u32x2*)(row + 768u + d0);
                        const float s0 = (qf[0] * bf16w_lo(k4a.x) + qf[1] * bf16w_hi(k4a.x)) +
                                         (qf[2] * bf16w_lo(k4a.y) + qf[3] * bf16w_hi(k4a.y));
                        const float s1 = (qf[4] * bf16w_lo(k4b.x) + qf[5] * bf16w_hi(k4b.x)) +
                                         (qf[6] * bf16w_lo(k4b.y) + qf[7] * bf16w_hi(k4b.y));
                        local_dot = s0 + s1;
                        vf[0] = bf16w_lo(v4a.x);
                        vf[1] = bf16w_hi(v4a.x);
                        vf[2] = bf16w_lo(v4a.y);
                        vf[3] = bf16w_hi(v4a.y);
                        vf[4] = bf16w_lo(v4b.x);
                        vf[5] = bf16w_hi(v4b.x);
                        vf[6] = bf16w_lo(v4b.y);
                        vf[7] = bf16w_hi(v4b.y);
                    }
                }

                const float dot   = wave_sum(local_dot);
                const float score = (dot * km) * A.scale;

                float w;
                if (score > m) {
                    const float alpha = (m == -INFINITY) ? 0.0f : ex2((m - score) * kLog2e);
                    l *= alpha;
#pragma unroll
                    for (int e = 0; e < E; ++e) acc[e] *= alpha;
                    m = score;
                    w = 1.0f;
                } else {
                    w = (m == -INFINITY) ? 0.0f : ex2((score - m) * kLog2e);
                }
                l += w;
                const float wv = w * vm;
#pragma unroll
                for (int e = 0; e < E; ++e) acc[e] += wv * vf[e];
            }
        }

        j += cnt;
        ++blk_idx;
        off = 0;
    }

    if constexpr (SPLIT) {
        if (lane == 0u) A.part_ml[part_idx] = make_float2(m, l);
        if (m > -INFINITY) {
            float* __restrict__ po = A.part_o + part_idx * (size_t)HD;
#pragma unroll
            for (int e = 0; e < E; ++e) po[(size_t)e * kWave + lane] = acc[e];
        }
    } else {
        uint16_t* __restrict__ op = A.out + (size_t)tok * (size_t)A.o_rs + (size_t)h * (size_t)A.o_hs;
        if constexpr (GHQ) {
            const size_t row_id = (size_t)tok * (size_t)A.q_heads + (size_t)h;
            const uint16_t* __restrict__ gp = A.gate + row_id * (size_t)A.g_ld;
            uint8_t*        __restrict__ qp = A.q8   + row_id * (size_t)A.q8_ld;
            float*          __restrict__ sp = A.q8_scale + row_id * (size_t)A.s_ld;
            if (m == -INFINITY || !(l > 0.0f)) {
                store_out_zero_ghq<HD>(op, qp, sp, lane);
                return;
            }
            const float inv_l = 1.0f / l;
#pragma unroll
            for (int e = 0; e < E; ++e) acc[e] *= inv_l;
            store_out_ghq_lane<HD>(op, gp, qp, sp, lane, acc, A.q8_align4, A.q8_align2);
        } else {
            if (m == -INFINITY || !(l > 0.0f)) {
                store_out_zero<HD>(op, lane);
                return;
            }
            const float inv_l = 1.0f / l;
#pragma unroll
            for (int e = 0; e < E; ++e) acc[e] *= inv_l;
            store_out_lane<HD>(op, lane, acc);
        }
    }
}

/* ================================================================== split-KV combine kernel */
template <int HD, bool GHQ = false>
__global__ __launch_bounds__(kWave) void attn_combine_kernel(
    const float2* __restrict__ part_ml, const float* __restrict__ part_o,
    uint16_t* __restrict__ out, const int32_t* __restrict__ cu, int32_t num_seqs,
    int32_t q_heads, int32_t splits, int64_t o_rs, int64_t o_hs,
    const uint16_t* __restrict__ gate, uint8_t* __restrict__ q8, float* __restrict__ q8_scale,
    int64_t g_ld, int64_t q8_ld, int64_t s_ld, int32_t q8_align4, int32_t q8_align2) {
    constexpr int E = HD / kWave;
    const uint32_t lane = threadIdx.x;
    const int tok = (int)blockIdx.x;
    if (cu && (tok < ldg_i32(cu) || tok >= ldg_i32(cu + num_seqs))) return;
    const int h   = (int)blockIdx.y;

    const size_t base = ((size_t)tok * (size_t)q_heads + (size_t)h) * (size_t)splits;
    uint16_t* __restrict__ op = out + (size_t)tok * (size_t)o_rs + (size_t)h * (size_t)o_hs;
    const size_t row_id = (size_t)tok * (size_t)q_heads + (size_t)h;
    const uint16_t* __restrict__ gp = GHQ ? (gate + row_id * (size_t)g_ld) : nullptr;
    uint8_t*        __restrict__ qp = GHQ ? (q8   + row_id * (size_t)q8_ld) : nullptr;
    float*          __restrict__ sp_out = GHQ ? (q8_scale + row_id * (size_t)s_ld) : nullptr;

    float m_max = -INFINITY;
    for (int sp = 0; sp < splits; ++sp) {
        const float2 ml = part_ml[base + (size_t)sp];
        if (ml.x > m_max) m_max = ml.x;
    }
    if (m_max == -INFINITY) {
        if constexpr (GHQ) store_out_zero_ghq<HD>(op, qp, sp_out, lane);
        else               store_out_zero<HD>(op, lane);
        return;
    }

    float l_tot = 0.0f;
    float o_tot[E];
#pragma unroll
    for (int e = 0; e < E; ++e) o_tot[e] = 0.0f;

    for (int sp = 0; sp < splits; ++sp) {
        const float2 ml = part_ml[base + (size_t)sp];
        if (ml.x == -INFINITY || !(ml.y > 0.0f)) continue;
        const float w = ex2((ml.x - m_max) * kLog2e);
        l_tot += ml.y * w;
        const float* __restrict__ po = part_o + (base + (size_t)sp) * (size_t)HD;
#pragma unroll
        for (int e = 0; e < E; ++e) o_tot[e] += ldg_f32(po + (size_t)e * kWave + lane) * w;
    }

    if (!(l_tot > 0.0f)) {
        if constexpr (GHQ) store_out_zero_ghq<HD>(op, qp, sp_out, lane);
        else               store_out_zero<HD>(op, lane);
        return;
    }
    const float inv_l = 1.0f / l_tot;
#pragma unroll
    for (int e = 0; e < E; ++e) o_tot[e] *= inv_l;
    if constexpr (GHQ) store_out_ghq_lane<HD>(op, gp, qp, sp_out, lane, o_tot, q8_align4, q8_align2);
    else               store_out_lane<HD>(op, lane, o_tot);
}

/* ================================================================== fused split-KV combine + per-row step-order i8 quant (Gemma 4) */
template <int HD, uint32_t THR>
__global__ __launch_bounds__(THR) void attn_combine_quant_i8_kernel(
    const float2* __restrict__ part_ml, const float* __restrict__ part_o,
    uint16_t* __restrict__ out, signed char* __restrict__ q8, float* __restrict__ S,
    const int32_t* __restrict__ cu, int32_t num_seqs,
    int32_t q_heads, int32_t splits, int64_t o_rs, int64_t o_hs) {
    constexpr int E = HD / kWave;
    constexpr uint32_t NW = THR / kWave;
    extern __shared__ uint16_t ybuf[];
    __shared__ float lm[NW];

    const uint32_t tid  = threadIdx.x;
    const uint32_t wave = tid / kWave;
    const uint32_t lane = tid & (kWave - 1u);
    const int tok = (int)blockIdx.x;
    if (cu && (tok < ldg_i32(cu) || tok >= ldg_i32(cu + num_seqs))) return;

    const uint32_t q_dim = (uint32_t)q_heads * (uint32_t)HD;
    float am = 0.0f;

    for (int h = (int)wave; h < q_heads; h += (int)NW) {
        const size_t base = ((size_t)tok * (size_t)q_heads + (size_t)h) * (size_t)splits;
        uint16_t* __restrict__ op = out ? (out + (size_t)tok * (size_t)o_rs + (size_t)h * (size_t)o_hs) : nullptr;
        uint16_t* __restrict__ yb = ybuf + (size_t)h * (size_t)HD;

        float m_max = -INFINITY;
        for (int sp = 0; sp < splits; ++sp) {
            const float2 ml = part_ml[base + (size_t)sp];
            if (ml.x > m_max) m_max = ml.x;
        }
        float o_tot[E];
#pragma unroll
        for (int e = 0; e < E; ++e) o_tot[e] = 0.0f;

        if (m_max > -INFINITY) {
            float l_tot = 0.0f;
            for (int sp = 0; sp < splits; ++sp) {
                const float2 ml = part_ml[base + (size_t)sp];
                if (ml.x == -INFINITY || !(ml.y > 0.0f)) continue;
                const float w = ex2((ml.x - m_max) * kLog2e);
                l_tot += ml.y * w;
                const float* __restrict__ po = part_o + (base + (size_t)sp) * (size_t)HD;
#pragma unroll
                for (int e = 0; e < E; ++e) o_tot[e] += ldg_f32(po + (size_t)e * kWave + lane) * w;
            }
            if (l_tot > 0.0f) {
                const float inv_l = 1.0f / l_tot;
#pragma unroll
                for (int e = 0; e < E; ++e) o_tot[e] *= inv_l;
            } else {
#pragma unroll
                for (int e = 0; e < E; ++e) o_tot[e] = 0.0f;
            }
        }

        if constexpr (HD == 64) {
            const uint16_t b0 = f32_to_bf16(o_tot[0]);
            yb[lane] = b0;
            if (op) op[lane] = b0;
            am = fmaxf(am, fabsf(bf16_to_f32(b0)));
        } else if constexpr (HD == 128) {
            const uint32_t d0 = lane * 2u;
            const uint32_t pk = bf16x2_rne(o_tot[0], o_tot[1]);
            *(uint32_t*)(yb + d0) = pk;
            if (op) *(uint32_t*)(op + d0) = pk;
            am = fmaxf(am, fmaxf(fabsf(bf16w_lo(pk)), fabsf(bf16w_hi(pk))));
        } else if constexpr (HD == 256) {
            const uint32_t d0 = lane * 4u;
            const uint32_t p0 = bf16x2_rne(o_tot[0], o_tot[1]);
            const uint32_t p1 = bf16x2_rne(o_tot[2], o_tot[3]);
            const v20_u32x2 pk = {p0, p1};
            *(v20_u32x2*)(yb + d0) = pk;
            if (op) *(v20_u32x2*)(op + d0) = pk;
            am = fmaxf(am, fmaxf(fmaxf(fabsf(bf16w_lo(p0)), fabsf(bf16w_hi(p0))),
                                 fmaxf(fabsf(bf16w_lo(p1)), fabsf(bf16w_hi(p1)))));
        } else {
            const uint32_t d0 = lane * 4u;
            const uint32_t p0 = bf16x2_rne(o_tot[0], o_tot[1]);
            const uint32_t p1 = bf16x2_rne(o_tot[2], o_tot[3]);
            const uint32_t p2 = bf16x2_rne(o_tot[4], o_tot[5]);
            const uint32_t p3 = bf16x2_rne(o_tot[6], o_tot[7]);
            const v20_u32x2 pk0 = {p0, p1};
            const v20_u32x2 pk1 = {p2, p3};
            *(v20_u32x2*)(yb + d0)        = pk0;
            *(v20_u32x2*)(yb + 256u + d0) = pk1;
            if (op) {
                *(v20_u32x2*)(op + d0)        = pk0;
                *(v20_u32x2*)(op + 256u + d0) = pk1;
            }
            const float m0 = fmaxf(fmaxf(fabsf(bf16w_lo(p0)), fabsf(bf16w_hi(p0))),
                                   fmaxf(fabsf(bf16w_lo(p1)), fabsf(bf16w_hi(p1))));
            const float m1 = fmaxf(fmaxf(fabsf(bf16w_lo(p2)), fabsf(bf16w_hi(p2))),
                                   fmaxf(fabsf(bf16w_lo(p3)), fabsf(bf16w_hi(p3))));
            am = fmaxf(am, fmaxf(m0, m1));
        }
    }

    /* block_max issues __syncthreads(), publishing ybuf[] to all threads for step-order quant. */
    const float scale = fmaxf(block_max<THR>(am, lm), kI8Floor) / kTopI8;
    const float inv   = 1.0f / scale;
    if (tid == 0u) S[tok] = scale;

    /* Vectorized 4-column step-order i8 pack (i8_step_pos preserves c % 4). */
    uint8_t* __restrict__ qr = (uint8_t*)q8 + (size_t)tok * (size_t)q_dim;
    for (uint32_t c = tid * 4u; c < q_dim; c += THR * 4u) {
        const v20_u32x2 p = *(const v20_u32x2*)(ybuf + c);
        const int8_t c0 = f32_to_i8_rtne(bf16w_lo(p.x) * inv);
        const int8_t c1 = f32_to_i8_rtne(bf16w_hi(p.x) * inv);
        const int8_t c2 = f32_to_i8_rtne(bf16w_lo(p.y) * inv);
        const int8_t c3 = f32_to_i8_rtne(bf16w_hi(p.y) * inv);
        const uint32_t w = (uint32_t)(uint8_t)c0
                         | ((uint32_t)(uint8_t)c1 << 8)
                         | ((uint32_t)(uint8_t)c2 << 16)
                         | ((uint32_t)(uint8_t)c3 << 24);
        *(uint32_t*)(qr + attn_i8_step_pos(c)) = w;
    }
}

/* Vectorized per-row step-order quantiser when splits == 1 (L2-resident after attn_paged_kernel). */
template <uint32_t THR>
__global__ __launch_bounds__(THR) void attn_quant_i8_tail_kernel(
    const uint16_t* __restrict__ out, signed char* __restrict__ q8, float* __restrict__ S,
    const int32_t* __restrict__ cu, int32_t num_seqs, uint32_t q_dim, int64_t o_rs) {
    __shared__ float lm[THR / kWave];
    const uint32_t tid = threadIdx.x;
    const int tok = (int)blockIdx.x;
    if (cu && (tok < ldg_i32(cu) || tok >= ldg_i32(cu + num_seqs))) return;

    const uint16_t* __restrict__ xr = out + (size_t)tok * (size_t)o_rs;
    float am = 0.0f;
    for (uint32_t c = tid * 4u; c < q_dim; c += THR * 4u) {
        const v20_u32x2 p = *(const __attribute__((address_space(1))) v20_u32x2*)(xr + c);
        am = fmaxf(am, fmaxf(fmaxf(fabsf(bf16w_lo(p.x)), fabsf(bf16w_hi(p.x))),
                             fmaxf(fabsf(bf16w_lo(p.y)), fabsf(bf16w_hi(p.y)))));
    }
    const float scale = fmaxf(block_max<THR>(am, lm), kI8Floor) / kTopI8;
    const float inv   = 1.0f / scale;
    if (tid == 0u) S[tok] = scale;

    uint8_t* __restrict__ qr = (uint8_t*)q8 + (size_t)tok * (size_t)q_dim;
    for (uint32_t c = tid * 4u; c < q_dim; c += THR * 4u) {
        const v20_u32x2 p = *(const __attribute__((address_space(1))) v20_u32x2*)(xr + c);
        const int8_t c0 = f32_to_i8_rtne(bf16w_lo(p.x) * inv);
        const int8_t c1 = f32_to_i8_rtne(bf16w_hi(p.x) * inv);
        const int8_t c2 = f32_to_i8_rtne(bf16w_lo(p.y) * inv);
        const int8_t c3 = f32_to_i8_rtne(bf16w_hi(p.y) * inv);
        const uint32_t w = (uint32_t)(uint8_t)c0
                         | ((uint32_t)(uint8_t)c1 << 8)
                         | ((uint32_t)(uint8_t)c2 << 16)
                         | ((uint32_t)(uint8_t)c3 << 24);
        *(uint32_t*)(qr + attn_i8_step_pos(c)) = w;
    }
}

/* ================================================================== tensor stride extraction */
static int extract_qo_layout(const RadTensor* t, long long q_heads, long long head_dim,
                             long long* rows, long long* rs, long long* hs) {
    if (!t || t->rank < 2) return RAD_E_SHAPE;
    if (t->stride[t->rank - 1] != 1) return RAD_E_STRIDE;
    const long long width = q_heads * head_dim;
    if (t->rank == 2) {
        if (t->shape[1] != width) return RAD_E_SHAPE;
        *rows = t->shape[0];
        *rs   = t->stride[0];
        *hs   = head_dim;
        return (*rows > 0 && *rs >= width) ? RAD_OK : RAD_E_STRIDE;
    }
    if (t->rank == 3) {
        if (t->shape[1] != q_heads || t->shape[2] != head_dim) return RAD_E_SHAPE;
        *rows = t->shape[0];
        *hs   = t->stride[1];
        *rs   = t->stride[0];
        if (*rows <= 0 || *hs < head_dim || *rs < q_heads * (*hs)) return RAD_E_STRIDE;
        return RAD_OK;
    }
    /* Higher rank: must flatten cleanly via v20_rows_pitch. */
    const long long pitch = v20_rows_pitch(t, width, rows);
    if (pitch < 0) return RAD_E_STRIDE;
    *rs = pitch;
    *hs = head_dim;
    return (*rows > 0) ? RAD_OK : RAD_E_SHAPE;
}

static long long gq_row_pitch(const RadTensor* t, long long width) {
    if (!t || t->rank < 1) return -1;
    if (t->shape[t->rank - 1] != width) return v20_contig(t) ? width : -1;
    if (t->stride[t->rank - 1] != 1) return -1;
    if (t->rank == 1) return width;
    for (int i = (int)t->rank - 2; i >= 1; --i)
        if (t->stride[i - 1] != t->shape[i] * t->stride[i]) return -1;
    return t->stride[t->rank - 2];
}

enum AttnMode : int { ATTN_PLAIN = 0, ATTN_TREE = 1, ATTN_GHQ = 2, ATTN_Q8 = 3 };

template <int HD, int KV_FMT, int MODE>
static int launch_attn_hd(const AttnArgs& A, hipStream_t stream) {
    constexpr bool TREE = (MODE == ATTN_TREE);
    constexpr bool GHQ  = (MODE == ATTN_GHQ);
    constexpr bool Q8   = (MODE == ATTN_Q8);
    const dim3 grid((uint32_t)A.total_q, (uint32_t)(A.kv_heads * A.g_groups), (uint32_t)A.splits);
    const dim3 block((uint32_t)(A.waves_per_blk * kWave));
    if (A.splits > 1) {
        hipLaunchKernelGGL((attn_paged_kernel<HD, KV_FMT, true, TREE, false>), grid, block, 0, stream, A);
        if (hipGetLastError() != hipSuccess) return V20_NO(RAD_E_DEVICE);
        if constexpr (Q8) {
            const uint32_t q_dim = (uint32_t)A.q_heads * (uint32_t)HD;
            const size_t lds = (size_t)q_dim * sizeof(uint16_t);
            const uint32_t thr = (A.total_q <= 16 && q_dim >= 2048) ? 512u : 256u;
            if (thr == 512u) {
                hipLaunchKernelGGL((attn_combine_quant_i8_kernel<HD, 512u>),
                                   dim3((uint32_t)A.total_q), dim3(512u), lds, stream,
                                   A.part_ml, A.part_o, A.out,
                                   (signed char*)A.q8, A.q8_scale, A.cu, A.num_seqs,
                                   A.q_heads, A.splits, A.o_rs, A.o_hs);
            } else {
                hipLaunchKernelGGL((attn_combine_quant_i8_kernel<HD, 256u>),
                                   dim3((uint32_t)A.total_q), dim3(256u), lds, stream,
                                   A.part_ml, A.part_o, A.out,
                                   (signed char*)A.q8, A.q8_scale, A.cu, A.num_seqs,
                                   A.q_heads, A.splits, A.o_rs, A.o_hs);
            }
        } else {
            hipLaunchKernelGGL((attn_combine_kernel<HD, GHQ>),
                               dim3((uint32_t)A.total_q, (uint32_t)A.q_heads), dim3(kWave), 0, stream,
                               A.part_ml, A.part_o, A.out, A.cu, A.num_seqs,
                               A.q_heads, A.splits, A.o_rs, A.o_hs,
                               A.gate, A.q8, A.q8_scale, A.g_ld, A.q8_ld, A.s_ld,
                               A.q8_align4, A.q8_align2);
        }
    } else {
        hipLaunchKernelGGL((attn_paged_kernel<HD, KV_FMT, false, TREE, GHQ>), grid, block, 0, stream, A);
        if constexpr (Q8) {
            if (hipGetLastError() != hipSuccess) return V20_NO(RAD_E_DEVICE);
            const uint32_t q_dim = (uint32_t)A.q_heads * (uint32_t)HD;
            const uint32_t thr = (A.total_q <= 16 && q_dim >= 2048) ? 512u : 256u;
            if (thr == 512u) {
                hipLaunchKernelGGL((attn_quant_i8_tail_kernel<512u>),
                                   dim3((uint32_t)A.total_q), dim3(512u), 0, stream,
                                   A.out, (signed char*)A.q8, A.q8_scale, A.cu, A.num_seqs,
                                   q_dim, A.o_rs);
            } else {
                hipLaunchKernelGGL((attn_quant_i8_tail_kernel<256u>),
                                   dim3((uint32_t)A.total_q), dim3(256u), 0, stream,
                                   A.out, (signed char*)A.q8, A.q8_scale, A.cu, A.num_seqs,
                                   q_dim, A.o_rs);
            }
        }
    }
    return hipGetLastError() == hipSuccess ? RAD_OK : V20_NO(RAD_E_DEVICE);
}

template <int MODE>
static int attn_paged_dispatch(const RadArgs* a, RadStream stream) {
    constexpr bool TREE = (MODE == ATTN_TREE);
    constexpr bool GHQ  = (MODE == ATTN_GHQ);
    constexpr bool Q8   = (MODE == ATTN_Q8);
    if (!a) return V20_NO(RAD_E_INVAL);
    const RadTensor* q   = v20_opt(a, AP_Q);
    const RadTensor* kv  = v20_opt(a, AP_KV);
    const RadTensor* bt  = v20_opt(a, AP_BT);
    const RadTensor* su  = v20_opt(a, AP_SEQ);
    const RadTensor* kds = v20_opt(a, AP_KDS);
    const RadTensor* vds = v20_opt(a, AP_VDS);
    const RadTensor* cu  = v20_opt(a, AP_CU);
    const RadTensor* o   = v20_opt(a, AP_OUT);
    const RadTensor* tp  = TREE ? v20_opt(a, AP_TPAR) : nullptr;
    const RadTensor* gt  = GHQ  ? v20_opt(a, AP_GQ_GATE) : nullptr;
    const RadTensor* q8  = GHQ  ? v20_opt(a, AP_GQ_Q8) : (Q8 ? v20_opt(a, AP_Q8_Q) : nullptr);
    const RadTensor* qs  = GHQ  ? v20_opt(a, AP_GQ_SC) : (Q8 ? v20_opt(a, AP_Q8_S) : nullptr);
    if (!q || !kv || !bt || !su || !o) return V20_NO(RAD_E_INVAL);
    if constexpr (TREE) {
        if (!tp || !tp->data) return V20_NO(RAD_E_INVAL);
        if (tp->dtype != RAD_I32) return V20_NO(RAD_E_DTYPE);
        if (!v20_contig(tp)) return V20_NO(RAD_E_STRIDE);
    }
    if constexpr (GHQ) {
        if (!gt || !q8 || !qs) return V20_NO(RAD_E_INVAL);
        if (!v20_is_bf16(gt) || !v20_is_i8(q8) || !v20_is_f32(qs)) return V20_NO(RAD_E_DTYPE);
        const char* act = v20_gets(a, "act");
        if (!act || std::strcmp(act, "sigmoid") != 0) return V20_NO(RAD_E_UNSUPPORTED);
        if (v20_geti_or(a, "group", 128) != 128) return V20_NO(RAD_E_SHAPE);
    }
    if constexpr (Q8) {
        if (!q8 || !qs) return V20_NO(RAD_E_INVAL);
        if (!v20_is_i8(q8) || !v20_is_f32(qs)) return V20_NO(RAD_E_DTYPE);
        if (!v20_contig(q8) || !v20_contig(qs)) return V20_NO(RAD_E_STRIDE);
    }

    if (!v20_is_bf16(q) || !v20_is_bf16(o)) return V20_NO(RAD_E_DTYPE);
    const bool is_i8   = v20_is_i8(kv);
    const bool is_fp8  = (kv->dtype == RAD_F8E4M3);
    const bool is_bf16 = v20_is_bf16(kv);
    if (!is_i8 && !is_fp8 && !is_bf16) return V20_NO(RAD_E_DTYPE);
    if (bt->dtype != RAD_I32 && bt->dtype != RAD_U32) return V20_NO(RAD_E_DTYPE);
    if (su->dtype != RAD_I32 && su->dtype != RAD_U32) return V20_NO(RAD_E_DTYPE);
    if (cu && cu->dtype != RAD_I32 && cu->dtype != RAD_U32) return V20_NO(RAD_E_DTYPE);
    if (!is_i8 && kds && !v20_is_f32(kds)) return V20_NO(RAD_E_DTYPE);
    if (!is_i8 && vds && !v20_is_f32(vds)) return V20_NO(RAD_E_DTYPE);

    if (kv->rank != 4 || kv->stride[3] != 1) return V20_NO(RAD_E_SHAPE);
    const long long head_dim   = v20_geti_or(a, "head_dim", q->rank >= 3 ? q->shape[q->rank - 1] : 0);
    const long long gqa        = v20_geti_or(a, "gqa", 1);
    const long long block_size = v20_geti_or(a, "block_size", kv->shape[2]);
    const long long causal     = v20_geti_or(a, "causal", 1);
    const long long window     = v20_geti_or(a, "window", 0);
    if constexpr (TREE) {
        if (causal != 1) return V20_NO(RAD_E_UNSUPPORTED);
    }
    if constexpr (GHQ) {
        if (head_dim != 128 && head_dim != 256) return V20_NO(RAD_E_UNSUPPORTED);
    } else {
        if (head_dim != 64 && head_dim != 128 && head_dim != 256 && head_dim != 512)
            return V20_NO(RAD_E_UNSUPPORTED);
    }
    if (gqa <= 0 || block_size <= 0 || window < 0) return V20_NO(RAD_E_SHAPE);

    const long long kv_heads = kv->shape[1];
    if (kv_heads <= 0 || kv->shape[2] != block_size) return V20_NO(RAD_E_SHAPE);
    if (is_i8) {
        if (kv->shape[3] != 2 * head_dim + 4) return V20_NO(RAD_E_SHAPE);
        /* Every i8 row has 2*HD+4 bytes (multiple of 4); scales at +2*HD are read as one u32. */
        if (!v20_aligned(kv->data, 4) || (kv->stride[0] & 3) || (kv->stride[1] & 3) ||
            (kv->stride[2] & 3))
            return V20_NO(RAD_E_ALIGN);
    } else if (is_fp8) {
        if (kv->shape[3] < 2 * head_dim) return V20_NO(RAD_E_SHAPE);
        if (head_dim >= 256 &&
            (!v20_aligned(kv->data, 4) || (kv->stride[0] & 3) || (kv->stride[1] & 3) ||
             (kv->stride[2] & 3)))
            return V20_NO(RAD_E_ALIGN);
        if (head_dim == 128 &&
            (!v20_aligned(kv->data, 2) || (kv->stride[0] & 1) || (kv->stride[1] & 1) ||
             (kv->stride[2] & 1)))
            return V20_NO(RAD_E_ALIGN);
    } else {
        if (kv->shape[3] < 2 * head_dim) return V20_NO(RAD_E_SHAPE);
        if (head_dim >= 256 &&
            (!v20_aligned(kv->data, 8) || (kv->stride[0] & 3) || (kv->stride[1] & 3) ||
             (kv->stride[2] & 3)))
            return V20_NO(RAD_E_ALIGN);
        if (head_dim == 128 &&
            (!v20_aligned(kv->data, 4) || (kv->stride[0] & 1) || (kv->stride[1] & 1) ||
             (kv->stride[2] & 1)))
            return V20_NO(RAD_E_ALIGN);
    }

    const long long q_heads = gqa * kv_heads;
    long long total_q = 0, q_rs = 0, q_hs = 0;
    long long o_rows  = 0, o_rs = 0, o_hs = 0;
    int rc = extract_qo_layout(q, q_heads, head_dim, &total_q, &q_rs, &q_hs);
    if (rc != RAD_OK) return V20_NO(rc);
    rc = extract_qo_layout(o, q_heads, head_dim, &o_rows, &o_rs, &o_hs);
    if (rc != RAD_OK) return V20_NO(rc);
    if (o_rows < total_q) return V20_NO(RAD_E_SHAPE);
    if constexpr (TREE) {
        if (v20_numel(tp) < total_q) return V20_NO(RAD_E_SHAPE);
    }

    long long g_ld = 0, q8_ld = 0, s_ld = 0;
    if constexpr (GHQ) {
        const long long nkb  = head_dim / 128;
        const long long rows = total_q * q_heads;
        if (v20_numel(gt) < rows * head_dim || v20_numel(q8) < rows * head_dim ||
            v20_numel(qs) < rows * nkb)
            return V20_NO(RAD_E_SHAPE);
        g_ld  = gq_row_pitch(gt, head_dim);
        q8_ld = gq_row_pitch(q8, head_dim);
        s_ld  = gq_row_pitch(qs, nkb);
        if (g_ld < 0 || q8_ld < 0 || s_ld < 0) return V20_NO(RAD_E_STRIDE);
    }
    if constexpr (Q8) {
        const long long q_dim = q_heads * head_dim;
        if ((q_dim % 16) != 0 || o_hs != head_dim) return V20_NO(RAD_E_SHAPE);
        if (!v20_aligned(o->data, 8) || (o_rs & 3) || !v20_aligned(q8->data, 4))
            return V20_NO(RAD_E_ALIGN);
        if (v20_numel(q8) < total_q * q_dim || v20_numel(qs) < total_q)
            return V20_NO(RAD_E_SHAPE);
    }

    if (!v20_contig(su)) return V20_NO(RAD_E_STRIDE);
    const long long num_seqs = v20_numel(su);
    if (num_seqs <= 0) return V20_NO(RAD_E_SHAPE);

    long long max_blocks = 0, bt_rs = 0, bt_cs = 1;
    if (bt->rank == 2) {
        if (bt->shape[0] < num_seqs || bt->shape[1] <= 0) return V20_NO(RAD_E_SHAPE);
        max_blocks = bt->shape[1];
        bt_rs = bt->stride[0];
        bt_cs = bt->stride[1];
    } else if (bt->rank == 1 && v20_contig(bt)) {
        if (v20_numel(bt) % num_seqs != 0) return V20_NO(RAD_E_SHAPE);
        max_blocks = v20_numel(bt) / num_seqs;
        bt_rs = max_blocks;
        bt_cs = 1;
    } else {
        return V20_NO(RAD_E_SHAPE);
    }

    const bool ragged = (cu != nullptr);
    if (ragged) {
        if (!v20_contig(cu) || v20_numel(cu) != num_seqs + 1) return V20_NO(RAD_E_SHAPE);
    } else if (total_q % num_seqs != 0) {
        return V20_NO(RAD_E_SHAPE);
    }

    if (!is_i8 && kds && (!v20_contig(kds) || v20_numel(kds) < num_seqs * kv_heads))
        return V20_NO(RAD_E_SHAPE);
    if (!is_i8 && vds && (!v20_contig(vds) || v20_numel(vds) < num_seqs * kv_heads))
        return V20_NO(RAD_E_SHAPE);

    const float scale = (float)v20_getf(a, "scale", 1.0 / std::sqrt((double)head_dim));
    long long ctx_bound = a->kv_used_max_h > 0 ? (long long)a->kv_used_max_h
                                               : v20_geti_or(a, "max_ctx", 0);
    if (ctx_bound <= 0 || ctx_bound > max_blocks * block_size)
        ctx_bound = max_blocks * block_size;

    const bool q8_lds_ok = Q8 && ((size_t)(q_heads * head_dim) * sizeof(uint16_t) <= 60u * 1024u);
    int splits = pick_splits((int)total_q, (int)q_heads, (int)head_dim, (int)ctx_bound,
                             (int)window, a->scratch, a->scratch_bytes, 256);
    if constexpr (Q8) {
        if (!q8_lds_ok) splits = 1;
    }
    const int nw = pick_waves_for_gqa((int)gqa);
    const int g_groups = ((int)gqa + nw - 1) / nw;

    AttnArgs A{};
    A.q             = (const uint16_t*)q->data;
    A.kv            = kv->data;
    A.bt            = (const int32_t*)bt->data;
    A.su            = (const int32_t*)su->data;
    A.kds           = (!is_i8 && kds) ? (const float*)kds->data : nullptr;
    A.vds           = (!is_i8 && vds) ? (const float*)vds->data : nullptr;
    A.cu            = ragged ? (const int32_t*)cu->data : nullptr;
    A.tpar          = TREE ? (const int32_t*)tp->data : nullptr;
    A.out           = (uint16_t*)o->data;
    A.part_ml       = splits > 1 ? (float2*)a->scratch : nullptr;
    A.part_o        = splits > 1 ? (float*)((uint8_t*)a->scratch +
                                            attn_ml_bytes((int)total_q, (int)q_heads, splits))
                                 : nullptr;
    A.total_q       = (int32_t)total_q;
    A.num_seqs      = (int32_t)num_seqs;
    A.uniform_qlen  = ragged ? 0 : (int32_t)(total_q / num_seqs);
    A.q_heads       = (int32_t)q_heads;
    A.kv_heads      = (int32_t)kv_heads;
    A.gqa           = (int32_t)gqa;
    A.g_groups      = (int32_t)g_groups;
    A.waves_per_blk = (int32_t)nw;
    A.block_size    = (int32_t)block_size;
    A.max_blocks    = (int32_t)max_blocks;
    A.window        = (int32_t)window;
    A.causal        = (int32_t)(causal != 0 ? 1 : 0);
    A.splits        = (int32_t)splits;
    A.scale         = scale;
    A.q_rs          = q_rs;
    A.q_hs          = q_hs;
    A.o_rs          = o_rs;
    A.o_hs          = o_hs;
    A.kv_sb         = kv->stride[0];
    A.kv_sh         = kv->stride[1];
    A.kv_so         = kv->stride[2];
    A.bt_rs         = bt_rs;
    A.bt_cs         = bt_cs;
    A.gate          = GHQ ? (const uint16_t*)gt->data : nullptr;
    A.q8            = (GHQ || Q8) ? (uint8_t*)q8->data : nullptr;
    A.q8_scale      = (GHQ || Q8) ? (float*)qs->data : nullptr;
    A.g_ld          = g_ld;
    A.q8_ld         = q8_ld;
    A.s_ld          = s_ld;
    A.q8_align4     = (GHQ && v20_aligned(q8->data, 4) && ((q8_ld & 3) == 0)) ? 1 : 0;
    A.q8_align2     = (GHQ && v20_aligned(q8->data, 2) && ((q8_ld & 1) == 0)) ? 1 : 0;

    const hipStream_t hs = (hipStream_t)stream;
    if constexpr (GHQ) {
        if (is_i8) {
            if (head_dim == 128) return launch_attn_hd<128, KV_I8,   ATTN_GHQ>(A, hs);
            return launch_attn_hd<256, KV_I8,   ATTN_GHQ>(A, hs);
        } else if (is_fp8) {
            if (head_dim == 128) return launch_attn_hd<128, KV_FP8,  ATTN_GHQ>(A, hs);
            return launch_attn_hd<256, KV_FP8,  ATTN_GHQ>(A, hs);
        } else {
            if (head_dim == 128) return launch_attn_hd<128, KV_BF16, ATTN_GHQ>(A, hs);
            return launch_attn_hd<256, KV_BF16, ATTN_GHQ>(A, hs);
        }
    } else {
        if (is_i8) {
            if (head_dim == 64)  return launch_attn_hd<64,  KV_I8,   MODE>(A, hs);
            if (head_dim == 128) return launch_attn_hd<128, KV_I8,   MODE>(A, hs);
            if (head_dim == 256) return launch_attn_hd<256, KV_I8,   MODE>(A, hs);
            return launch_attn_hd<512, KV_I8, MODE>(A, hs);
        } else if (is_fp8) {
            if (head_dim == 64)  return launch_attn_hd<64,  KV_FP8,  MODE>(A, hs);
            if (head_dim == 128) return launch_attn_hd<128, KV_FP8,  MODE>(A, hs);
            if (head_dim == 256) return launch_attn_hd<256, KV_FP8,  MODE>(A, hs);
            return launch_attn_hd<512, KV_FP8, MODE>(A, hs);
        } else {
            if (head_dim == 64)  return launch_attn_hd<64,  KV_BF16, MODE>(A, hs);
            if (head_dim == 128) return launch_attn_hd<128, KV_BF16, MODE>(A, hs);
            if (head_dim == 256) return launch_attn_hd<256, KV_BF16, MODE>(A, hs);
            return launch_attn_hd<512, KV_BF16, MODE>(A, hs);
        }
    }
}

}  /* namespace */

/* ================================================================== plugin ABI entry points */

extern "C" int64_t v20_attn_scratch(const RadArgs* a) {
    if (!a) return 0;

    long long head_dim = rad_param_getdim(a->p, a->n_p, "head_dim", 256);
    if (head_dim <= 0) head_dim = 256;

    long long q_len = rad_param_getdim(a->p, a->n_p, "q_len", 1);
    long long n_head = rad_param_getdim(a->p, a->n_p, "n_head", 0);
    if (n_head <= 0) {
        const RadTensor* q = v20_opt(a, AP_Q);
        if (q && q->rank >= 2 && q->shape[0] > 0) {
            const long long nel = v20_numel(q);
            if (nel % (q->shape[0] * head_dim) == 0)
                n_head = nel / (q->shape[0] * head_dim);
        }
        if (n_head <= 0) n_head = 32;
    }

    long long max_seqs = rad_param_getdim(a->p, a->n_p, "max_seqs", 0);
    if (max_seqs <= 0) {
        const RadTensor* bt = v20_opt(a, AP_BT);
        max_seqs = (bt && bt->rank >= 1 && bt->shape[0] > 0) ? bt->shape[0] : 16;
    }

    /* Split-KV only engages in low-row decode/MTP regimes; prefill uses splits == 1. */
    const long long q_eff = (q_len > 0 && q_len < 16) ? q_len : 16;
    const long long max_rows = q_eff * max_seqs;
    const size_t want = attn_scratch_bytes((int)(max_rows > 1024 ? 1024 : max_rows),
                                           (int)n_head, (int)head_dim, kMaxSplits);
    return (int64_t)(want < kScratchCap ? want : kScratchCap);
}

extern "C" int v20_rad_attn_paged(const RadArgs* a, RadStream stream) {
    return attn_paged_dispatch<ATTN_PLAIN>(a, stream);
}

extern "C" int v20_attn_paged_tree(const RadArgs* a, RadStream stream) {
    return attn_paged_dispatch<ATTN_TREE>(a, stream);
}

extern "C" int v20_attn_paged_gate_had_quant(const RadArgs* a, RadStream stream) {
    return attn_paged_dispatch<ATTN_GHQ>(a, stream);
}

extern "C" int v20_attn_paged_quant_i8(const RadArgs* a, RadStream stream) {
    return attn_paged_dispatch<ATTN_Q8>(a, stream);
}
