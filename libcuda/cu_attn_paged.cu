// SPDX-License-Identifier: Apache-2.0
/* cu_attn_paged.cu -- Paged, dense, and SAM attention kernels for libcuda (sm_80+ / Blackwell).
 *
 * Implements:
 *   - attn_paged (bf16, i8, fp8_e4m3 KV; head_dim 64/128/256/512; GQA, causal, window, ragged)
 *   - attn_dense (bf16; head_dim 64/72/128/256; query-tiled for non-causal 64/72, warp-per-row
 *                 for causal/general; window, window_right, block, causal_div, ragged)
 *   - sam_attn   (bf16; head_dim 64; windowed & global with linear-resampled rel_pos_h/rel_pos_w)
 */
#include "cu_args.h"
#include "cu_common.h"
#include "cu_plugin.h"

#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

namespace {

using namespace cu;

constexpr float kLog2e = 1.4426950408889634f;

__device__ __forceinline__ float attn_exp(float x) {
    return exp2f(x * kLog2e);
}

enum KvForm {
    KV_BF16 = 0,
    KV_I8   = 1,
    KV_FP8  = 2,
};

template <int EPL>
__device__ __forceinline__ void ld_bf16_epl(const uint16_t* __restrict__ p, float* __restrict__ v) {
    const uint32_t* q = reinterpret_cast<const uint32_t*>(p);
#pragma unroll
    for (int i = 0; i < EPL / 2; ++i) {
        const uint32_t w = q[i];
        v[2 * i]     = bf16_to_f32((uint16_t)(w & 0xffffu));
        v[2 * i + 1] = bf16_to_f32((uint16_t)(w >> 16));
    }
}

template <int EPL, int FORM>
__device__ __forceinline__ void ld_kv_epl(const void* __restrict__ p, float sc, float* __restrict__ v) {
    if constexpr (FORM == KV_BF16) {
        ld_bf16_epl<EPL>(reinterpret_cast<const uint16_t*>(p), v);
        if (sc != 1.0f) {
#pragma unroll
            for (int i = 0; i < EPL; ++i) v[i] *= sc;
        }
    } else if constexpr (FORM == KV_I8) {
        const int8_t* c = reinterpret_cast<const int8_t*>(p);
#pragma unroll
        for (int i = 0; i < EPL; ++i) v[i] = (float)c[i] * sc;
    } else {
        const uint8_t* c = reinterpret_cast<const uint8_t*>(p);
#pragma unroll
        for (int i = 0; i < EPL; ++i) v[i] = e4m3_to_f32(c[i]) * sc;
    }
}

/* ================================================================== attn_paged
 * One warp (32 lanes) handles one (query row, query head); 8 warps = 256 threads per block.
 * Each lane owns EPL = head_dim / 32 elements. Single-pass online softmax in FP32. */
template <int EPL, int FORM>
__global__ __launch_bounds__(256) void attn_paged_kernel(
    const uint16_t* __restrict__ q, const void* __restrict__ kv,
    const int32_t* __restrict__ bt, const int32_t* __restrict__ su,
    const float* __restrict__ kdes, const float* __restrict__ vdes,
    const int32_t* __restrict__ cus, uint16_t* __restrict__ out,
    int rows, int q_heads, int kv_heads, int gqa, int hd, int block_size,
    int causal, int window, float scale, int n_seq, int q_len, int64_t jcap,
    int64_t q_rs, int64_t q_hs, int64_t o_rs, int64_t o_hs,
    int64_t bt_rs, int64_t bt_cs, int64_t sb, int64_t sh, int64_t so) {
    const int lane = (int)threadIdx.x & 31;
    const int wave = (int)threadIdx.x >> 5;
    const int unit = (int)blockIdx.x * 8 + wave;
    if (unit >= rows * q_heads) return;

    const int tok = unit / q_heads;
    const int h   = unit % q_heads;
    const int kh  = h / gqa;

    int s = 0, i = 0, qlen = 0;
    if (cus) {
        while (s + 1 < n_seq && cus[s + 1] <= tok) ++s;
        const int lo = cus[s], hi = cus[s + 1];
        i = tok - lo;
        qlen = hi - lo;
    } else {
        s = tok / (q_len > 0 ? q_len : 1);
        i = tok - s * q_len;
        qlen = q_len;
    }
    if (s >= n_seq || qlen <= 0 || i < 0 || i >= qlen) return;

    const int64_t ctx = (int64_t)su[s];
    const int64_t pos = ctx - qlen + i;

    int64_t jlo = 0, jhi = ctx < jcap ? ctx : jcap;
    if (causal && pos + 1 < jhi) jhi = pos + 1;
    if (window > 0) {
        const int64_t lo = pos - window + 1;
        if (lo > jlo) jlo = lo;
        if (!causal) {
            const int64_t hi = pos + window;
            if (hi < jhi) jhi = hi;
        }
    }

    uint16_t* op = out + (int64_t)tok * o_rs + (int64_t)h * o_hs + lane * EPL;
    if (jhi <= jlo) {
#pragma unroll
        for (int d = 0; d < EPL; ++d) op[d] = 0;
        return;
    }

    float qv[EPL];
    ld_bf16_epl<EPL>(q + (int64_t)tok * q_rs + (int64_t)h * q_hs + lane * EPL, qv);

    float acc[EPL];
#pragma unroll
    for (int d = 0; d < EPL; ++d) acc[d] = 0.0f;

    float m = -INFINITY, l = 0.0f;
    const float kds = (FORM != KV_I8 && kdes) ? kdes[(int64_t)s * kv_heads + kh] : 1.0f;
    const float vds = (FORM != KV_I8 && vdes) ? vdes[(int64_t)s * kv_heads + kh] : 1.0f;
    const int64_t bt_row = (int64_t)s * bt_rs;
    const int64_t kv_tok = (int64_t)kh * sh + lane * EPL;
    constexpr size_t kElemBytes = (FORM == KV_BF16) ? 2 : 1;
    const uint8_t* kv_bytes = reinterpret_cast<const uint8_t*>(kv);

    for (int64_t j = jlo; j < jhi; ++j) {
        const int blk = bt[bt_row + (j / block_size) * bt_cs];
        if (blk < 0) continue;
        const int64_t base = (int64_t)blk * sb + kv_tok + (j % block_size) * so;

        float ks = kds, vs = vds;
        if constexpr (FORM == KV_I8) {
            const int64_t row_base = base - lane * EPL;
            const uint16_t* sw = reinterpret_cast<const uint16_t*>(kv_bytes + row_base + 2 * hd);
            ks = f16_to_f32(sw[0]);
            vs = f16_to_f32(sw[1]);
        }

        float kvv[EPL];
        ld_kv_epl<EPL, FORM>(kv_bytes + base * kElemBytes, ks, kvv);
        float dot = 0.0f;
#pragma unroll
        for (int d = 0; d < EPL; ++d) dot += qv[d] * kvv[d];
        dot = wave_sum(dot) * scale;

        const float mn = dot > m ? dot : m;
        const float a = attn_exp(m - mn);
        const float p = attn_exp(dot - mn);
        l = l * a + p;
        m = mn;

        ld_kv_epl<EPL, FORM>(kv_bytes + (base + hd) * kElemBytes, vs, kvv);
#pragma unroll
        for (int d = 0; d < EPL; ++d) acc[d] = acc[d] * a + p * kvv[d];
    }

    const float inv = l > 0.0f ? (1.0f / l) : 0.0f;
#pragma unroll
    for (int d = 0; d < EPL; ++d) op[d] = f32_to_bf16(acc[d] * inv);
}

template <int FORM>
int launch_attn_paged(const RadArgs* a, RadStream stream) {
    if (!a || !a->t || a->n_t < 8) return RAD_E_INVAL;
    const RadTensor* Q    = cu_opt(a, 0);
    const RadTensor* KV   = cu_opt(a, 1);
    const RadTensor* BT   = cu_opt(a, 2);
    const RadTensor* SU   = cu_opt(a, 3);
    const RadTensor* KDES = cu_opt(a, 4);
    const RadTensor* VDES = cu_opt(a, 5);
    const RadTensor* CUS  = cu_opt(a, 6);
    const RadTensor* O    = cu_opt(a, 7);
    if (!Q || !KV || !BT || !SU || !O) return RAD_E_INVAL;
    if (Q->dtype != RAD_BF16 || O->dtype != RAD_BF16) return RAD_E_DTYPE;

    if constexpr (FORM == KV_BF16) {
        if (KV->dtype != RAD_BF16) return RAD_E_DTYPE;
    } else if constexpr (FORM == KV_I8) {
        if (KV->dtype != RAD_I8) return RAD_E_DTYPE;
    } else {
        if (KV->dtype != RAD_F8E4M3) return RAD_E_DTYPE;
    }
    if (BT->dtype != RAD_I32 || SU->dtype != RAD_I32) return RAD_E_DTYPE;
    if (KDES && KDES->dtype != RAD_F32) return RAD_E_DTYPE;
    if (VDES && VDES->dtype != RAD_F32) return RAD_E_DTYPE;
    if (CUS && CUS->dtype != RAD_I32 && CUS->dtype != RAD_U32) return RAD_E_DTYPE;

    const int64_t hd = cu_geti_or(a, "head_dim", Q->rank >= 3 ? Q->shape[Q->rank - 1] : 0);
    const int64_t gqa = cu_geti_or(a, "gqa", 1);
    const int64_t bs = cu_geti_or(a, "block_size", KV->rank == 4 ? KV->shape[2] : 0);
    const int causal = (int)cu_geti_or(a, "causal", 1);
    const int window = (int)cu_geti_or(a, "window", 0);
    if (gqa <= 0 || bs <= 0 || window < 0) return RAD_E_SHAPE;
    if (hd != 64 && hd != 128 && hd != 256 && !(FORM == KV_BF16 && hd == 512))
        return RAD_E_UNSUPPORTED;

    if (KV->rank != 4 || KV->stride[3] != 1) return RAD_E_STRIDE;
    const int64_t kvh = KV->shape[1];
    if (kvh <= 0 || KV->shape[2] != bs) return RAD_E_SHAPE;
    if constexpr (FORM == KV_I8) {
        if (KV->shape[3] != 2 * hd + 4) return RAD_E_SHAPE;
    } else {
        if (KV->shape[3] < 2 * hd) return RAD_E_SHAPE;
    }

    const int64_t qh = gqa * kvh;
    int64_t qrows = 0, qh_t = 0, q_hs = 0, q_rs = 0;
    int64_t orows = 0, oh_t = 0, o_hs = 0, o_rs = 0;
    if (!cu_plane3(Q, hd, &qrows, &qh_t, &q_hs, &q_rs) ||
        !cu_plane3(O, hd, &orows, &oh_t, &o_hs, &o_rs))
        return RAD_E_SHAPE;
    if (qh_t != qh || oh_t != qh || qrows <= 0 || orows != qrows) return RAD_E_SHAPE;
    if ((q_hs | q_rs | o_hs | o_rs) & 1) return RAD_E_STRIDE;

    const int64_t n_seq = cu_numel(SU);
    if (n_seq <= 0) return RAD_E_SHAPE;
    if (!CUS && (qrows % n_seq) != 0) return RAD_E_SHAPE;
    if (CUS && cu_numel(CUS) != n_seq + 1) return RAD_E_SHAPE;
    const int64_t q_len = CUS ? 0 : (qrows / n_seq);

    const int64_t max_blocks = BT->rank >= 2 ? BT->shape[BT->rank - 1] : (cu_numel(BT) / n_seq);
    const int64_t bt_rs = BT->rank >= 2 ? BT->stride[BT->rank - 2] : max_blocks;
    const int64_t bt_cs = BT->rank >= 2 ? BT->stride[BT->rank - 1] : 1;
    const int64_t jcap = max_blocks * bs;
    const float scale = (float)rad_args_getf_or(a, "scale", 1.0 / sqrt((double)hd));

    const int64_t units = qrows * qh;
    const unsigned grid = (unsigned)((units + 7) / 8);
    cudaStream_t cs = (cudaStream_t)stream;

#define CU_AP(EPL)                                                                                  \
    attn_paged_kernel<EPL, FORM><<<grid, 256, 0, cs>>>(                                             \
        (const uint16_t*)Q->data, KV->data, (const int32_t*)BT->data, (const int32_t*)SU->data,     \
        KDES ? (const float*)KDES->data : nullptr, VDES ? (const float*)VDES->data : nullptr,       \
        CUS ? (const int32_t*)CUS->data : nullptr, (uint16_t*)O->data, (int)qrows, (int)qh,         \
        (int)kvh, (int)gqa, (int)hd, (int)bs, causal, window, scale, (int)n_seq, (int)q_len, jcap,  \
        q_rs, q_hs, o_rs, o_hs, bt_rs, bt_cs, KV->stride[0], KV->stride[1], KV->stride[2])

    if (hd == 64)       CU_AP(2);
    else if (hd == 128) CU_AP(4);
    else if (hd == 256) CU_AP(8);
    else                CU_AP(16);
#undef CU_AP
    return cudaGetLastError() == cudaSuccess ? RAD_OK : RAD_E_DEVICE;
}

/* ================================================================== attn_dense
 * Query-tiled non-causal (HD=64 or 72: one thread per query row, whole head in registers)
 * and warp-per-row general/causal (HD=64, 128, 256). */
template <int HD>
__global__ __launch_bounds__(128) void attn_dense_qtile_kernel(
    const uint16_t* __restrict__ Q, const uint16_t* __restrict__ K, const uint16_t* __restrict__ V,
    const int32_t* __restrict__ cus, uint16_t* __restrict__ O,
    int rows, int qh, int gqa, int window, int wright, int block, float scale, int n_seq,
    int64_t q_hs, int64_t q_ts, int64_t k_hs, int64_t k_ts,
    int64_t v_hs, int64_t v_ts, int64_t o_hs, int64_t o_ts) {
    const int unit = (int)blockIdx.x * 128 + (int)threadIdx.x;
    if (unit >= rows * qh) return;

    const int tok = unit / qh;
    const int h   = unit % qh;
    const int kh  = h / gqa;

    int slo = 0, shi = rows;
    if (cus) {
        int s = 0;
        while (s + 1 < n_seq && cus[s + 1] <= tok) ++s;
        slo = cus[s];
        shi = cus[s + 1];
    }
    const int i = tok - slo;
    int jlo = slo, jhi = shi;
    if (block > 0) {
        const int b0 = slo + (i / block) * block;
        const int b1 = b0 + block;
        if (b0 > jlo) jlo = b0;
        if (b1 < jhi) jhi = b1;
    }
    if (window > 0) {
        const int w0 = tok - window + 1;
        if (w0 > jlo) jlo = w0;
        const int wr = wright > 0 ? wright : window;
        const int w1 = tok + wr;
        if (w1 < jhi) jhi = w1;
    }

    uint16_t* op = O + (int64_t)tok * o_ts + (int64_t)h * o_hs;
    if (jhi <= jlo) {
#pragma unroll
        for (int d = 0; d < HD; ++d) op[d] = 0;
        return;
    }

    float qv[HD], acc[HD];
    const uint16_t* qp = Q + (int64_t)tok * q_ts + (int64_t)h * q_hs;
#pragma unroll
    for (int d = 0; d < HD; ++d) {
        qv[d] = bf16_to_f32(qp[d]);
        acc[d] = 0.0f;
    }

    float m = -INFINITY, l = 0.0f;
    for (int j = jlo; j < jhi; ++j) {
        const uint16_t* kp = K + (int64_t)j * k_ts + (int64_t)kh * k_hs;
        float dot = 0.0f;
#pragma unroll
        for (int d = 0; d < HD; ++d) dot += qv[d] * bf16_to_f32(kp[d]);
        dot *= scale;
        const float mn = dot > m ? dot : m;
        const float a = attn_exp(m - mn);
        const float p = attn_exp(dot - mn);
        l = l * a + p;
        m = mn;
        const uint16_t* vp = V + (int64_t)j * v_ts + (int64_t)kh * v_hs;
#pragma unroll
        for (int d = 0; d < HD; ++d) acc[d] = acc[d] * a + p * bf16_to_f32(vp[d]);
    }

    const float inv = l > 0.0f ? (1.0f / l) : 0.0f;
#pragma unroll
    for (int d = 0; d < HD; ++d) op[d] = f32_to_bf16(acc[d] * inv);
}

template <int EPL>
__global__ __launch_bounds__(256) void attn_dense_wave_kernel(
    const uint16_t* __restrict__ Q, const uint16_t* __restrict__ K, const uint16_t* __restrict__ V,
    const int32_t* __restrict__ cus, uint16_t* __restrict__ O,
    int rows, int qh, int gqa, int causal, int window, int wright, int block, int cdiv,
    float scale, int n_seq,
    int64_t q_hs, int64_t q_ts, int64_t k_hs, int64_t k_ts,
    int64_t v_hs, int64_t v_ts, int64_t o_hs, int64_t o_ts) {
    const int lane = (int)threadIdx.x & 31;
    const int wave = (int)threadIdx.x >> 5;
    const int unit = (int)blockIdx.x * 8 + wave;
    if (unit >= rows * qh) return;

    const int tok = unit / qh;
    const int h   = unit % qh;
    const int kh  = h / gqa;

    int slo = 0, shi = rows;
    if (cus) {
        int s = 0;
        while (s + 1 < n_seq && cus[s + 1] <= tok) ++s;
        slo = cus[s];
        shi = cus[s + 1];
    }
    const int i = tok - slo;
    int jlo = slo, jhi = shi;
    if (causal) {
        const int ci = (cdiv > 1) ? ((i / cdiv + 1) * cdiv - 1) : i;
        const int chi = slo + ci + 1;
        if (chi < jhi) jhi = chi;
    }
    if (block > 0) {
        const int b0 = slo + (i / block) * block;
        const int b1 = b0 + block;
        if (b0 > jlo) jlo = b0;
        if (b1 < jhi) jhi = b1;
    }
    if (window > 0) {
        const int w0 = tok - window + 1;
        if (w0 > jlo) jlo = w0;
        if (!causal) {
            const int wr = wright > 0 ? wright : window;
            const int w1 = tok + wr;
            if (w1 < jhi) jhi = w1;
        }
    }

    uint16_t* op = O + (int64_t)tok * o_ts + (int64_t)h * o_hs + lane * EPL;
    if (jhi <= jlo) {
#pragma unroll
        for (int d = 0; d < EPL; ++d) op[d] = 0;
        return;
    }

    float qv[EPL], acc[EPL];
    ld_bf16_epl<EPL>(Q + (int64_t)tok * q_ts + (int64_t)h * q_hs + lane * EPL, qv);
#pragma unroll
    for (int d = 0; d < EPL; ++d) acc[d] = 0.0f;

    float m = -INFINITY, l = 0.0f;
    for (int j = jlo; j < jhi; ++j) {
        float kv[EPL];
        ld_bf16_epl<EPL>(K + (int64_t)j * k_ts + (int64_t)kh * k_hs + lane * EPL, kv);
        float dot = 0.0f;
#pragma unroll
        for (int d = 0; d < EPL; ++d) dot += qv[d] * kv[d];
        dot = wave_sum(dot) * scale;
        const float mn = dot > m ? dot : m;
        const float a = attn_exp(m - mn);
        const float p = attn_exp(dot - mn);
        l = l * a + p;
        m = mn;
        ld_bf16_epl<EPL>(V + (int64_t)j * v_ts + (int64_t)kh * v_hs + lane * EPL, kv);
#pragma unroll
        for (int d = 0; d < EPL; ++d) acc[d] = acc[d] * a + p * kv[d];
    }

    const float inv = l > 0.0f ? (1.0f / l) : 0.0f;
#pragma unroll
    for (int d = 0; d < EPL; ++d) op[d] = f32_to_bf16(acc[d] * inv);
}

/* ================================================================== sam_attn (HD=64) */
template <int HD>
__device__ __forceinline__ float sam_tab_dot(const uint16_t* __restrict__ tab, int rows, int want,
                                             int d, const float* __restrict__ qf) {
    if (rows == want) {
        const uint16_t* rp = tab + (int64_t)d * HD;
        float s = 0.0f;
#pragma unroll
        for (int i = 0; i < HD; ++i) s += qf[i] * bf16_to_f32(rp[i]);
        return s;
    }
    const double span = (double)rows / (double)want;
    double src = ((double)d + 0.5) * span - 0.5;
    if (src < 0.0) src = 0.0;
    if (src > (double)(rows - 1)) src = (double)(rows - 1);
    const int i0 = (int)src;
    const int i1 = i0 + 1 < rows ? i0 + 1 : i0;
    const float f = (float)(src - (double)i0);
    const uint16_t* a = tab + (int64_t)i0 * HD;
    const uint16_t* b = tab + (int64_t)i1 * HD;
    float s = 0.0f;
#pragma unroll
    for (int i = 0; i < HD; ++i) {
        const float av = bf16_to_f32(a[i]);
        const float bv = bf16_to_f32(b[i]);
        s += qf[i] * (av + (bv - av) * f);
    }
    return s;
}

__global__ __launch_bounds__(128) void sam_attn_kernel(
    const uint16_t* __restrict__ Q, const uint16_t* __restrict__ K, const uint16_t* __restrict__ V,
    const int32_t* __restrict__ cus, uint16_t* __restrict__ O,
    const uint16_t* __restrict__ RH, const uint16_t* __restrict__ RW,
    int rh_rows, int rw_rows, int q_ld, int k_ld, int v_ld, int o_ld,
    int orows, int nh, int gh, int gw, int th, int tw, int ntx, int ntiles, int chunks,
    float scale) {
    constexpr int HD = 64;
    const int b = (int)blockIdx.x;
    const int chunk = b % chunks;
    const int t1 = b / chunks;
    const int tile = t1 % ntiles;
    const int t2 = t1 / ntiles;
    const int h = t2 % nh;
    const int seg = t2 / nh;

    const int seg_lo = cus ? cus[seg] : 0;
    const int seg_hi = cus ? cus[seg + 1] : (gh * gw);
    const int q_in_tile = chunk * 128 + (int)threadIdx.x;
    const int ty = tile / ntx;
    const int tx = tile % ntx;
    const int r0 = ty * th, c0 = tx * tw;
    const int rh_tile = (r0 + th <= gh) ? th : (gh - r0);
    const int rw_tile = (c0 + tw <= gw) ? tw : (gw - c0);
    const int nq = rh_tile * rw_tile;
    if (q_in_tile >= nq) return;

    const int qr = q_in_tile / rw_tile;
    const int qc = q_in_tile % rw_tile;
    const int gr = r0 + qr;
    const int gc = c0 + qc;
    const int qrow = seg_lo + gr * gw + gc;

    if (seg_hi - seg_lo != gh * gw || qrow < 0 || qrow >= orows) {
        if (qrow >= 0 && qrow < orows) {
            uint16_t* op = O + (int64_t)qrow * o_ld + (int64_t)h * HD;
            for (int d = 0; d < HD; ++d) op[d] = (uint16_t)0x7fc0u;
        }
        return;
    }

    float qf[HD], acc[HD];
    const uint16_t* qp = Q + (int64_t)qrow * q_ld + (int64_t)h * HD;
#pragma unroll
    for (int d = 0; d < HD; ++d) {
        qf[d] = bf16_to_f32(qp[d]);
        acc[d] = 0.0f;
    }

    const int want_h = 2 * th - 1;
    const int want_w = 2 * tw - 1;
    float rw_dots[64];  /* tw <= 64 for SAM; fallback compute on the fly if wider */
    if (rw_tile <= 64) {
        for (int kc = 0; kc < rw_tile; ++kc) {
            rw_dots[kc] = sam_tab_dot<HD>(RW, rw_rows, want_w, qc - kc + (tw - 1), qf);
        }
    }

    float m = -INFINITY, l = 0.0f;
    for (int kr = 0; kr < rh_tile; ++kr) {
        const float rh_dot = sam_tab_dot<HD>(RH, rh_rows, want_h, qr - kr + (th - 1), qf);
        const int gkr = r0 + kr;
        for (int kc = 0; kc < rw_tile; ++kc) {
            const float rw_dot = (rw_tile <= 64)
                ? rw_dots[kc]
                : sam_tab_dot<HD>(RW, rw_rows, want_w, qc - kc + (tw - 1), qf);
            const int krow = seg_lo + gkr * gw + (c0 + kc);
            const uint16_t* kp = K + (int64_t)krow * k_ld + (int64_t)h * HD;
            float dot = 0.0f;
#pragma unroll
            for (int d = 0; d < HD; ++d) dot += qf[d] * bf16_to_f32(kp[d]);
            const float s = dot * scale + rh_dot + rw_dot;
            const float mn = s > m ? s : m;
            const float a = attn_exp(m - mn);
            const float p = attn_exp(s - mn);
            l = l * a + p;
            m = mn;
            const uint16_t* vp = V + (int64_t)krow * v_ld + (int64_t)h * HD;
#pragma unroll
            for (int d = 0; d < HD; ++d) acc[d] = acc[d] * a + p * bf16_to_f32(vp[d]);
        }
    }

    const float inv = l > 0.0f ? (1.0f / l) : 0.0f;
    uint16_t* op = O + (int64_t)qrow * o_ld + (int64_t)h * HD;
#pragma unroll
    for (int d = 0; d < HD; ++d) op[d] = f32_to_bf16(acc[d] * inv);
}

}  // namespace

extern "C" int cu_rad_attn_paged_bf16(const RadArgs* a, RadStream stream) {
    return launch_attn_paged<KV_BF16>(a, stream);
}

extern "C" int cu_rad_attn_paged_i8(const RadArgs* a, RadStream stream) {
    return launch_attn_paged<KV_I8>(a, stream);
}

extern "C" int cu_rad_attn_paged_fp8(const RadArgs* a, RadStream stream) {
    return launch_attn_paged<KV_FP8>(a, stream);
}

extern "C" int cu_rad_attn_dense_bf16(const RadArgs* a, RadStream stream) {
    if (!a || !a->t || a->n_t < 5) return RAD_E_INVAL;
    const RadTensor* Q  = cu_opt(a, 0);
    const RadTensor* K  = cu_opt(a, 1);
    const RadTensor* V  = cu_opt(a, 2);
    const RadTensor* CU = cu_opt(a, 3);
    const RadTensor* O  = cu_opt(a, 4);
    if (!Q || !K || !V || !O) return RAD_E_INVAL;
    if (Q->dtype != RAD_BF16 || K->dtype != RAD_BF16 || V->dtype != RAD_BF16 ||
        O->dtype != RAD_BF16)
        return RAD_E_DTYPE;

    const int64_t hd = cu_geti_or(a, "head_dim", Q->rank >= 3 ? Q->shape[Q->rank - 1] : 0);
    const int64_t gqa = cu_geti_or(a, "gqa", 1);
    const int causal = (int)cu_geti_or(a, "causal", 0);
    const int window = (int)cu_geti_or(a, "window", 0);
    const int wright = (int)cu_geti_or(a, "window_right", 0);
    const int block = (int)cu_geti_or(a, "block", 0);
    const int cdiv = (int)cu_geti_or(a, "causal_div", 1);
    if (gqa <= 0) return RAD_E_SHAPE;

    int64_t qrows = 0, qh = 0, q_hs = 0, q_ts = 0;
    int64_t krows = 0, kvh = 0, k_hs = 0, k_ts = 0;
    int64_t vrows = 0, vh = 0, v_hs = 0, v_ts = 0;
    int64_t orows = 0, oh = 0, o_hs = 0, o_ts = 0;
    if (!cu_plane3(Q, hd, &qrows, &qh, &q_hs, &q_ts) ||
        !cu_plane3(K, hd, &krows, &kvh, &k_hs, &k_ts) ||
        !cu_plane3(V, hd, &vrows, &vh, &v_hs, &v_ts) ||
        !cu_plane3(O, hd, &orows, &oh, &o_hs, &o_ts))
        return RAD_E_SHAPE;
    if (qrows <= 0 || krows != qrows || vrows != qrows || orows != qrows) return RAD_E_SHAPE;
    if (qh != gqa * kvh || vh != kvh || oh != qh) return RAD_E_SHAPE;

    int64_t n_seq = 1;
    if (CU) {
        if (CU->dtype != RAD_I32 && CU->dtype != RAD_U32) return RAD_E_DTYPE;
        if (CU->rank < 1 || CU->stride[CU->rank - 1] != 1) return RAD_E_STRIDE;
        const int64_t n = CU->shape[CU->rank - 1];
        if (n < 2) return RAD_E_SHAPE;
        n_seq = n - 1;
    }

    const float scale = (float)rad_args_getf_or(a, "scale", 1.0 / sqrt((double)hd));
    const int64_t units = qrows * qh;
    cudaStream_t cs = (cudaStream_t)stream;

    if (!causal && (hd == 64 || hd == 72)) {
        const unsigned grid = (unsigned)((units + 127) / 128);
        if (hd == 64)
            attn_dense_qtile_kernel<64><<<grid, 128, 0, cs>>>(
                (const uint16_t*)Q->data, (const uint16_t*)K->data, (const uint16_t*)V->data,
                CU ? (const int32_t*)CU->data : nullptr, (uint16_t*)O->data,
                (int)qrows, (int)qh, (int)gqa, window, wright, block, scale, (int)n_seq,
                q_hs, q_ts, k_hs, k_ts, v_hs, v_ts, o_hs, o_ts);
        else
            attn_dense_qtile_kernel<72><<<grid, 128, 0, cs>>>(
                (const uint16_t*)Q->data, (const uint16_t*)K->data, (const uint16_t*)V->data,
                CU ? (const int32_t*)CU->data : nullptr, (uint16_t*)O->data,
                (int)qrows, (int)qh, (int)gqa, window, wright, block, scale, (int)n_seq,
                q_hs, q_ts, k_hs, k_ts, v_hs, v_ts, o_hs, o_ts);
        return cudaGetLastError() == cudaSuccess ? RAD_OK : RAD_E_DEVICE;
    }

    if (hd != 64 && hd != 128 && hd != 256) return RAD_E_UNSUPPORTED;
    if ((q_hs | q_ts | k_hs | k_ts | v_hs | v_ts | o_hs | o_ts) & 1) return RAD_E_STRIDE;

    const unsigned grid = (unsigned)((units + 7) / 8);
#define CU_AD(EPL)                                                                                  \
    attn_dense_wave_kernel<EPL><<<grid, 256, 0, cs>>>(                                              \
        (const uint16_t*)Q->data, (const uint16_t*)K->data, (const uint16_t*)V->data,               \
        CU ? (const int32_t*)CU->data : nullptr, (uint16_t*)O->data,                                \
        (int)qrows, (int)qh, (int)gqa, causal, window, wright, block, cdiv, scale, (int)n_seq,      \
        q_hs, q_ts, k_hs, k_ts, v_hs, v_ts, o_hs, o_ts)
    if (hd == 64)       CU_AD(2);
    else if (hd == 128) CU_AD(4);
    else                CU_AD(8);
#undef CU_AD
    return cudaGetLastError() == cudaSuccess ? RAD_OK : RAD_E_DEVICE;
}

extern "C" int cu_rad_sam_attn_bf16(const RadArgs* a, RadStream stream) {
    if (!a || !a->t || a->n_t < 7) return RAD_E_INVAL;
    const RadTensor* Q  = cu_opt(a, 0);
    const RadTensor* K  = cu_opt(a, 1);
    const RadTensor* V  = cu_opt(a, 2);
    const RadTensor* CU = cu_opt(a, 3);
    const RadTensor* O  = cu_opt(a, 4);
    const RadTensor* RH = cu_opt(a, 5);
    const RadTensor* RW = cu_opt(a, 6);
    if (!Q || !K || !V || !O || !RH || !RW) return RAD_E_INVAL;
    if (Q->dtype != RAD_BF16 || K->dtype != RAD_BF16 || V->dtype != RAD_BF16 ||
        O->dtype != RAD_BF16 || RH->dtype != RAD_BF16 || RW->dtype != RAD_BF16)
        return RAD_E_DTYPE;

    const int64_t hd  = cu_geti_or(a, "head_dim", 64);
    const int64_t nh  = cu_geti_or(a, "n_head", 0);
    const int64_t gh  = cu_geti_or(a, "grid_h", 0);
    const int64_t gw  = cu_geti_or(a, "grid_w", 0);
    const int64_t win = cu_geti_or(a, "window", 0);
    if (hd != 64) return RAD_E_UNSUPPORTED;
    if (nh < 1 || gh < 1 || gw < 1 || win < 0) return RAD_E_SHAPE;

    int64_t qrows = 0, qh = 0, q_hs = 0, q_ts = 0;
    int64_t krows = 0, kh = 0, k_hs = 0, k_ts = 0;
    int64_t vrows = 0, vh = 0, v_hs = 0, v_ts = 0;
    int64_t orows = 0, oh = 0, o_hs = 0, o_ts = 0;
    if (!cu_plane3(Q, hd, &qrows, &qh, &q_hs, &q_ts) ||
        !cu_plane3(K, hd, &krows, &kh, &k_hs, &k_ts) ||
        !cu_plane3(V, hd, &vrows, &vh, &v_hs, &v_ts) ||
        !cu_plane3(O, hd, &orows, &oh, &o_hs, &o_ts))
        return RAD_E_SHAPE;
    if (qh != nh || kh != nh || vh != nh || oh != nh) return RAD_E_SHAPE;
    if (q_hs != hd || k_hs != hd || v_hs != hd || o_hs != hd) return RAD_E_STRIDE;
    if (qrows <= 0 || krows != qrows || vrows != qrows || orows != qrows) return RAD_E_SHAPE;

    const int64_t rh_rows = RH->rank >= 2 ? RH->shape[RH->rank - 2] : (cu_numel(RH) / hd);
    const int64_t rw_rows = RW->rank >= 2 ? RW->shape[RW->rank - 2] : (cu_numel(RW) / hd);
    int64_t rh_p = 0, rw_p = 0;
    if (!cu_row_pitch(RH, hd, rh_rows, &rh_p) || !cu_row_pitch(RW, hd, rw_rows, &rw_p))
        return RAD_E_STRIDE;
    if (rh_p != hd || rw_p != hd || rh_rows < 1 || rw_rows < 1) return RAD_E_STRIDE;

    const int64_t R = gh * gw;
    int64_t nseq = 1;
    if (CU) {
        if (CU->dtype != RAD_I32 && CU->dtype != RAD_U32) return RAD_E_DTYPE;
        const int64_t n = CU->shape[CU->rank - 1];
        if (n < 2) return RAD_E_SHAPE;
        nseq = n - 1;
        if (qrows != nseq * R) return RAD_E_SHAPE;
    } else if (qrows != R) {
        return RAD_E_SHAPE;
    }

    const float scale = (float)rad_args_getf_or(a, "scale", 1.0 / sqrt((double)hd));
    const int64_t th = win > 0 ? win : gh;
    const int64_t tw = win > 0 ? win : gw;
    const int64_t ntx = (gw + tw - 1) / tw;
    const int64_t nty = (gh + th - 1) / th;
    const int64_t ntiles = ntx * nty;
    const int64_t chunks = (th * tw + 127) / 128;
    const int64_t blocks = nseq * nh * ntiles * chunks;
    if (blocks <= 0 || blocks > 0x7fffffffLL) return RAD_E_SHAPE;

    sam_attn_kernel<<<(unsigned)blocks, 128, 0, (cudaStream_t)stream>>>(
        (const uint16_t*)Q->data, (const uint16_t*)K->data, (const uint16_t*)V->data,
        CU ? (const int32_t*)CU->data : nullptr, (uint16_t*)O->data,
        (const uint16_t*)RH->data, (const uint16_t*)RW->data,
        (int)rh_rows, (int)rw_rows, (int)q_ts, (int)k_ts, (int)v_ts, (int)o_ts,
        (int)qrows, (int)nh, (int)gh, (int)gw, (int)th, (int)tw, (int)ntx, (int)ntiles,
        (int)chunks, scale);
    return cudaGetLastError() == cudaSuccess ? RAD_OK : RAD_E_DEVICE;
}
