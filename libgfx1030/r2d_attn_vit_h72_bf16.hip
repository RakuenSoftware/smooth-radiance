/* Derived from libr4d/r4d_attn_vit_h72_bf16.hip by the libr2d rename transform (2026-10-26),
 * then ported to gfx1030; see libr2d/README.md. */
// R2d vision-encoder attention: dense, non-causal, head_dim 72, bf16 in and out.
//
// 2-threads-per-query-row split-D FlashAttention-2 using native RDNA2 v_dot2c_f32_f16:
// each (even, odd) thread pair shares one 72-dim query row (36 dims / 18 fp16x2 dwords each)
// and exchanges only one scalar __shfl_xor(sum, 1) per key. K and V are staged in LDS
// (TILE_K = 16: sK[16][36] + sV[8][72] = 4,608 B), keeping VGPRs <= ~104 with 0 spills and
// zero emulated-WMMA DPP overhead.
#include "r2d.h"
#include "r2d_args.h"
#include "r2d_common.h"
#include "r2d_dt16.h"

#include <cmath>

__device__ __forceinline__ uint32_t r2d_vit_qcvt(uint32_t w, float s) {
    return DT16<1>::pk(__builtin_bit_cast(float, w << 16) * s,
                       __builtin_bit_cast(float, w & 0xffff0000u) * s);
}

__device__ __forceinline__ float r2d_fdot2_f16(float acc, uint32_t a, uint32_t b) {
    typedef _Float16 v2f16 __attribute__((ext_vector_type(2)));
    return __builtin_amdgcn_fdot2(__builtin_bit_cast(v2f16, a),
                                  __builtin_bit_cast(v2f16, b), acc, false);
}

template<int NWARPS>
__global__ __launch_bounds__(NWARPS * 32)
void r2d_attn_vit_kernel(const uint16_t* __restrict__ gq, const uint16_t* __restrict__ gk,
                         const uint16_t* __restrict__ gv, uint16_t* __restrict__ go,
                         const int* __restrict__ cu, int heads, float scale,
                         int q_ld, int k_ld, int v_ld, int o_ld)
{
    constexpr int HD       = 72;
    constexpr int HD_HALF  = 36;
    constexpr int HD2_HALF = 18;
    constexpr int TILE_K   = 16;
    constexpr int TK2      = 8;
    constexpr int NTHREADS = NWARPS * 32;
    constexpr int ROWS     = NWARPS * 16;

    __shared__ uint32_t sK[2][TILE_K][36];
    __shared__ uint32_t sV[2][TK2][HD];

    const int tid    = (int)threadIdx.x;
    const int half   = tid & 1;
    const int head   = (int)blockIdx.y;
    const int seq    = (int)blockIdx.z;
    const int seg0   = cu[seq];
    const int seg1   = cu[seq + 1];
    const int seqlen = seg1 - seg0;
    const int q_row  = (int)blockIdx.x * ROWS + (tid >> 1);

    const float scale_log2e = scale * 1.4426950408889634f;
    uint32_t qf[HD2_HALF];
    if (q_row < seqlen) {
        const uint16_t* qp = gq + (long long)(seg0 + q_row) * q_ld + head * HD + half * HD_HALF;
        #pragma unroll
        for (int c = 0; c < 9; ++c) {
            const uint2 v = *reinterpret_cast<const uint2*>(qp + c * 4);
            qf[c * 2 + 0] = r2d_vit_qcvt(v.x, scale_log2e);
            qf[c * 2 + 1] = r2d_vit_qcvt(v.y, scale_log2e);
        }
    }

    float acc[HD_HALF];
    #pragma unroll
    for (int d = 0; d < HD_HALF; ++d) acc[d] = 0.0f;
    float m_i = -3.0e38f;
    float l_i = 0.0f;

    auto stage_tile = [&](int buf, int kb) {
        for (int idx = tid; idx < TILE_K * 9; idx += NTHREADS) {
            const int kr = idx / 9;
            const int kc = idx % 9;
            uint4 dst = {0u, 0u, 0u, 0u};
            if (kb + kr < seqlen) {
                const uint4 v = *reinterpret_cast<const uint4*>(
                    gk + (long long)(seg0 + kb + kr) * k_ld + head * HD + kc * 8);
                dst.x = DT16<1>::from_bf16w(v.x);
                dst.y = DT16<1>::from_bf16w(v.y);
                dst.z = DT16<1>::from_bf16w(v.z);
                dst.w = DT16<1>::from_bf16w(v.w);
            }
            *reinterpret_cast<uint4*>(&sK[buf][kr][kc * 4]) = dst;
        }

        for (int idx = tid; idx < TK2 * 9; idx += NTHREADS) {
            const int k2 = idx / 9;
            const int kc = idx % 9;
            const int k0 = kb + 2 * k2;
            const int k1 = k0 + 1;
            uint4 r0 = {0u, 0u, 0u, 0u};
            uint4 r1 = {0u, 0u, 0u, 0u};
            if (k0 < seqlen) {
                r0 = *reinterpret_cast<const uint4*>(
                    gv + (long long)(seg0 + k0) * v_ld + head * HD + kc * 8);
                r0.x = DT16<1>::from_bf16w(r0.x);
                r0.y = DT16<1>::from_bf16w(r0.y);
                r0.z = DT16<1>::from_bf16w(r0.z);
                r0.w = DT16<1>::from_bf16w(r0.w);
            }
            if (k1 < seqlen) {
                r1 = *reinterpret_cast<const uint4*>(
                    gv + (long long)(seg0 + k1) * v_ld + head * HD + kc * 8);
                r1.x = DT16<1>::from_bf16w(r1.x);
                r1.y = DT16<1>::from_bf16w(r1.y);
                r1.z = DT16<1>::from_bf16w(r1.z);
                r1.w = DT16<1>::from_bf16w(r1.w);
            }
            uint4 e0, e1;
            e0.x = __builtin_amdgcn_perm(r1.x, r0.x, 0x05040100u);
            e0.y = __builtin_amdgcn_perm(r1.x, r0.x, 0x07060302u);
            e0.z = __builtin_amdgcn_perm(r1.y, r0.y, 0x05040100u);
            e0.w = __builtin_amdgcn_perm(r1.y, r0.y, 0x07060302u);
            e1.x = __builtin_amdgcn_perm(r1.z, r0.z, 0x05040100u);
            e1.y = __builtin_amdgcn_perm(r1.z, r0.z, 0x07060302u);
            e1.z = __builtin_amdgcn_perm(r1.w, r0.w, 0x05040100u);
            e1.w = __builtin_amdgcn_perm(r1.w, r0.w, 0x07060302u);
            *reinterpret_cast<uint4*>(&sV[buf][k2][kc * 8 + 0]) = e0;
            *reinterpret_cast<uint4*>(&sV[buf][k2][kc * 8 + 4]) = e1;
        }
    };

    if (seqlen > 0) stage_tile(0, 0);

    for (int k_base = 0, buf = 0; k_base < seqlen; k_base += TILE_K, buf ^= 1) {
        lds_barrier();
        if (k_base + TILE_K < seqlen) stage_tile(buf ^ 1, k_base + TILE_K);

        if (q_row < seqlen) {
            const int rem     = seqlen - k_base;
            const int valid_k = rem < TILE_K ? rem : TILE_K;
            float s[TILE_K];
            float m_tile = -3.0e38f;
            #pragma unroll
            for (int k = 0; k < TILE_K; ++k) {
                float sum = 0.0f;
                const uint2* skp = reinterpret_cast<const uint2*>(&sK[buf][k][half * HD2_HALF]);
                #pragma unroll
                for (int c = 0; c < 9; ++c) {
                    const uint2 kv = skp[c];
                    sum = r2d_fdot2_f16(sum, qf[c * 2 + 0], kv.x);
                    sum = r2d_fdot2_f16(sum, qf[c * 2 + 1], kv.y);
                }
                sum += __shfl_xor(sum, 1);
                if (k >= valid_k) sum = -3.0e38f;
                s[k] = sum;
                m_tile = fmaxf(m_tile, sum);
            }

            const float m_new = fmaxf(m_i, m_tile);
            const float alpha = exp2f(m_i - m_new);
            l_i *= alpha;
            #pragma unroll
            for (int d = 0; d < HD_HALF; ++d) acc[d] *= alpha;
            m_i = m_new;

            uint32_t pp[TK2];
            #pragma unroll
            for (int k2 = 0; k2 < TK2; ++k2) {
                const float p0 = (2 * k2     < valid_k) ? exp2f(s[2 * k2    ] - m_i) : 0.0f;
                const float p1 = (2 * k2 + 1 < valid_k) ? exp2f(s[2 * k2 + 1] - m_i) : 0.0f;
                l_i += p0 + p1;
                pp[k2] = DT16<1>::pk(p0, p1);
            }

            #pragma unroll
            for (int k2 = 0; k2 < TK2; ++k2) {
                if (2 * k2 >= valid_k) break;
                const uint4* svp = reinterpret_cast<const uint4*>(&sV[buf][k2][half * HD_HALF]);
                #pragma unroll
                for (int c = 0; c < 9; ++c) {
                    const uint4 vv = svp[c];
                    acc[c * 4 + 0] = r2d_fdot2_f16(acc[c * 4 + 0], pp[k2], vv.x);
                    acc[c * 4 + 1] = r2d_fdot2_f16(acc[c * 4 + 1], pp[k2], vv.y);
                    acc[c * 4 + 2] = r2d_fdot2_f16(acc[c * 4 + 2], pp[k2], vv.z);
                    acc[c * 4 + 3] = r2d_fdot2_f16(acc[c * 4 + 3], pp[k2], vv.w);
                }
            }
        }
    }

    if (q_row < seqlen) {
        const float inv = (l_i > 0.0f) ? (1.0f / l_i) : 0.0f;
        uint16_t* op = go + (long long)(seg0 + q_row) * o_ld + head * HD + half * HD_HALF;
        #pragma unroll
        for (int c = 0; c < 9; ++c) {
            uint2 out;
            out.x = DT16<0>::pk(acc[c * 4 + 0] * inv, acc[c * 4 + 1] * inv);
            out.y = DT16<0>::pk(acc[c * 4 + 2] * inv, acc[c * 4 + 3] * inv);
            *reinterpret_cast<uint2*>(op + c * 4) = out;
        }
    }
}

// ---- entry point -----------------------------------------------------------------------------
#define V_NWARPS  4          // large instantiation: ROWS = 64
#define V_SNWARPS 2          // small instantiation: ROWS = 32
#define V_SPLIT   256

// q, k, v, o are [total_tokens, heads, 72] contiguous bf16; cu_seqlens is [num_seqs + 1] int32, one
// image (or attention window) per segment. max_seqlen is a host-side bound on the lengths; the
// kernel reads the device-side cu_seqlens.
extern "C" int r2d_attn_vit_h72_bf16(const void* q, const void* k, const void* v, void* o,
                                      const void* cu_seqlens, int num_seqs, int max_seqlen,
                                      int heads, int head_dim, float scale, void* stream)
{
    const int ld = heads * 72;
    return r2d_attn_vit_h72_strided_bf16(q, k, v, o, cu_seqlens, num_seqs, max_seqlen, heads,
                                          head_dim, scale, ld, ld, ld, ld, stream);
}

// As above, each operand at its own token pitch in elements (e.g. a column slice of a fused
// [q|k|v] projection). Pitches and head offsets must be multiples of 8 elements for the 16-byte
// K and V fetches.
extern "C" int r2d_attn_vit_h72_strided_bf16(const void* q, const void* k, const void* v, void* o,
                                              const void* cu_seqlens, int num_seqs, int max_seqlen,
                                              int heads, int head_dim, float scale, int q_ld,
                                              int k_ld, int v_ld, int o_ld, void* stream)
{
    if (head_dim != 72) return -1;
    if (heads <= 0) return -2;
    if ((q_ld | k_ld | v_ld | o_ld) & 7) return -3;
    if (num_seqs <= 0 || max_seqlen <= 0) return 0;

#define V_LAUNCH(NW)                                                                           \
    do {                                                                                       \
        constexpr int ROWS = (NW) * 16;                                                        \
        dim3 grid((max_seqlen + ROWS - 1) / ROWS, heads, num_seqs);                             \
        hipLaunchKernelGGL((r2d_attn_vit_kernel<(NW)>), grid, dim3((NW) * 32), 0,              \
                           (hipStream_t)stream, (const uint16_t*)q, (const uint16_t*)k,        \
                           (const uint16_t*)v, (uint16_t*)o, (const int*)cu_seqlens, heads,    \
                           scale, q_ld, k_ld, v_ld, o_ld);                                     \
    } while (0)

    if (max_seqlen < V_SPLIT) V_LAUNCH(V_SNWARPS);
    else                      V_LAUNCH(V_NWARPS);
#undef V_LAUNCH

    hipError_t e = hipGetLastError();
    if (e != hipSuccess) return -100 - (int)e;
    return 0;
}

// Compiled geometry: head_dim, the two query-block heights, and the switch length.
extern "C" void r2d_attn_vit_dims(int* head_dim, int* rows_large, int* rows_small, int* split) {
    if (head_dim)    *head_dim    = 72;
    if (rows_large)  *rows_large  = V_NWARPS * 16;
    if (rows_small)  *rows_small  = V_SNWARPS * 16;
    if (split)       *split       = V_SPLIT;
}

// ============================================================== the plugin ABI entry point

enum { AD_Q = 0, AD_K, AD_V, AD_CU, AD_OUT };

extern "C" int r2d_rad_attn_vit(const RadArgs* a, RadStream s) {
    const RadTensor* q  = r2d_opt(a, AD_Q);
    const RadTensor* k  = r2d_opt(a, AD_K);
    const RadTensor* v  = r2d_opt(a, AD_V);
    const RadTensor* cu = r2d_opt(a, AD_CU);
    const RadTensor* o  = r2d_opt(a, AD_OUT);
    if (!q || !k || !v || !cu || !o) return R2D_NO(RAD_E_INVAL);
    if (!r2d_contig(cu)) return R2D_NO(RAD_E_STRIDE);

    /* [tokens, heads, 72] dense, or [tokens, heads * 72] at its own row pitch (a column slice of
     * a fused projection). */
    const long long head_dim = r2d_geti_or(a, "head_dim", q->rank == 3 ? q->shape[2] : 72);
    if (head_dim != 72) return R2D_NO(RAD_E_SHAPE);
    /* The kernel attends every key of a segment, its bounds read as they stand, so a window,
     * blocks or a cu_seqlens in finer units are refused. */
    if (r2d_geti_or(a, "window", 0) != 0 || r2d_geti_or(a, "block", 0) != 0 ||
        r2d_geti_or(a, "cu_div", 1) != 1)
        return R2D_NO(RAD_E_INVAL);
    long long total = 0, heads = 0, q_ld = 0;
    long long tk = 0, hk = 0, k_ld = 0, tv = 0, hv = 0, v_ld = 0, to = 0, ho = 0, o_ld = 0;
    if (!r2d_head_rows(q, head_dim, &total, &heads, &q_ld) ||
        !r2d_head_rows(k, head_dim, &tk, &hk, &k_ld) ||
        !r2d_head_rows(v, head_dim, &tv, &hv, &v_ld) ||
        !r2d_head_rows(o, head_dim, &to, &ho, &o_ld))
        return R2D_NO(RAD_E_STRIDE);
    if (hk != heads || hv != heads || ho != heads) return R2D_NO(RAD_E_SHAPE);
    if (tk < total || tv < total || to < total) return R2D_NO(RAD_E_SHAPE);
    if (cu->rank != 1 || cu->shape[0] < 2) return R2D_NO(RAD_E_SHAPE);

    const int num_seqs = (int)(cu->shape[0] - 1);

    /* max_seqlen is a bound that selects the query-block height (speed only); the kernel reads
     * device-side cu_seqlens. Defaults to the total token count. */
    long long msl = r2d_geti_or(a, "max_seqlen", 0);
    if (msl <= 0) msl = total;

    const float scale = (float)r2d_getf(a, "scale", 1.0 / std::sqrt((double)head_dim));

    const int e = r2d_attn_vit_h72_strided_bf16(q->data, k->data, v->data, o->data, cu->data,
                                                 num_seqs, (int)msl, (int)heads, (int)head_dim,
                                                 scale, (int)q_ld, (int)k_ld, (int)v_ld,
                                                 (int)o_ld, s);
    if (e == 0) return RAD_OK;
    return R2D_NO(e == -3 ? RAD_E_STRIDE : e <= -100 ? RAD_E_DEVICE : RAD_E_SHAPE);
}
