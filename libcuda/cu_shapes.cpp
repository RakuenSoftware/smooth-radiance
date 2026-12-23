// SPDX-License-Identifier: Apache-2.0
/* cu_shapes.cpp -- Operand shape/fill descriptors for libcuda (pure host C++).
 *
 * Uses kernelcommon/rad_gpu_shapes.h so rad-kbench covers every libcuda row against libref.
 */
#include "cu_args.h"
#include "cu_plugin.h"
#include "rad_gpu_shapes.h"

#include <algorithm>
#include <cstdint>
#include <cstring>

namespace {

using rad_gpu_shapes::opd;
using rad_gpu_shapes::opd_idx;
using rad_gpu_shapes::opd_none;
using rad_gpu_shapes::pick;

#define CU_PICK(list) return pick(out, operand, (list), (int)(sizeof(list) / sizeof((list)[0])))

int64_t gi(const RadParam* p, int n_p, const char* k, int64_t dflt) {
    return rad_param_getdim(p, n_p, k, dflt);
}

const char* gs(const RadParam* p, int n_p, const char* k) {
    return rad_param_gets(p, n_p, k, nullptr);
}

uint32_t act_dt(const RadParam* p, int n_p) {
    const char* s = gs(p, n_p, "dtype");
    const uint32_t dt = rad_dtype_parse(s);
    return dt == (uint32_t)RAD_DT_INVALID ? (uint32_t)RAD_BF16 : dt;
}

int64_t i8g_ngroups(const RadParam* p, int n_p, int64_t n) {
    const int64_t grp = gi(p, n_p, "group", 0);
    if (n <= 0 || grp <= 0 || (n % grp) != 0) return -1;
    return n / grp;
}

RadOpdDesc sh_idx(uint32_t dt, int64_t d0, int64_t d1, int64_t d2, int64_t d3, int64_t max,
                  uint32_t flags, int64_t konst = -1) {
    RadOpdDesc d = opd(dt, d0, d1, d2, d3);
    d.fill = (uint32_t)RAD_FILL_INDEX;
    d.idx_max = max;
    d.idx_const = konst;
    d.flags = flags;
    return d;
}

RadOpdDesc sh_cu(int64_t S) {
    RadOpdDesc d = opd((uint32_t)RAD_I32, S + 1);
    d.fill = (uint32_t)RAD_FILL_INDEX;
    d.idx_max = 0;
    d.idx_const = -1;
    d.flags = (uint32_t)RAD_OPD_F_IDX_CU;
    return d;
}

}  // namespace

extern "C" {

int cu_shape_add_rmsnorm(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const uint32_t D = act_dt(p, n_p);
    const int64_t M = gi(p, n_p, "M", 0), n = gi(p, n_p, "n", 0);
    if (M <= 0 || n <= 0) return RAD_E_UNSUPPORTED;
    const RadOpdDesc list[] = { opd(D, M, n), opd(D, M, n), opd((uint32_t)RAD_F32, n), opd(D, M, n) };
    CU_PICK(list);
}

int cu_shape_rmsnorm(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const uint32_t D = act_dt(p, n_p);
    const int64_t M = gi(p, n_p, "M", 0), n = gi(p, n_p, "n", 0);
    if (M <= 0 || n <= 0) return RAD_E_UNSUPPORTED;
    const RadOpdDesc list[] = { opd(D, M, n), opd((uint32_t)RAD_F32, n), opd(D, M, n) };
    CU_PICK(list);
}

int cu_shape_silu_mul(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const uint32_t D = act_dt(p, n_p);
    const int64_t M = gi(p, n_p, "M", 0), n = gi(p, n_p, "n", 0);
    if (M <= 0 || n <= 0) return RAD_E_UNSUPPORTED;
    const RadOpdDesc list[] = { opd(D, M, 2 * n), opd(D, M, n) };
    CU_PICK(list);
}

int cu_shape_binary(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const uint32_t D = act_dt(p, n_p);
    const int64_t M = gi(p, n_p, "M", 0), n = gi(p, n_p, "n", 0);
    if (M <= 0 || n <= 0) return RAD_E_UNSUPPORTED;
    const RadOpdDesc list[] = { opd(D, M, n), opd(D, M, n), opd(D, M, n) };
    CU_PICK(list);
}

int cu_shape_mul_weight(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const uint32_t D = act_dt(p, n_p);
    const int64_t M = gi(p, n_p, "M", 0), n = gi(p, n_p, "n", 0);
    if (M <= 0 || n <= 0) return RAD_E_UNSUPPORTED;
    const RadOpdDesc list[] = { opd(D, M, n), opd((uint32_t)RAD_F32, n), opd(D, M, n) };
    CU_PICK(list);
}

int cu_shape_embed_lookup(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const int64_t M = gi(p, n_p, "M", 0), ne = gi(p, n_p, "n_embd", 0),
                  nv = gi(p, n_p, "n_vocab", 0), vo = gi(p, n_p, "vocab_offset", 0);
    if (M <= 0 || ne <= 0 || nv <= 0 || vo < 0) return RAD_E_UNSUPPORTED;
    const uint32_t D = act_dt(p, n_p);
    const RadOpdDesc list[] = {
        opd_idx(M, 0, vo + nv),
        opd(D, nv, ne),
        opd(D, M, ne),
    };
    CU_PICK(list);
}

int cu_shape_rope(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const int64_t M = gi(p, n_p, "M", 0), hd = gi(p, n_p, "head_dim", 0);
    const int64_t nq = gi(p, n_p, "n_head", 0), nkv = gi(p, n_p, "n_head_kv", 0);
    if (M <= 0 || hd <= 0 || nq <= 0) return RAD_E_UNSUPPORTED;
    const int64_t row = (nq + 2 * nkv) * hd;
    const char* mode = gs(p, n_p, "mode");
    const char* sec  = gs(p, n_p, "sections");
    int64_t nc = 0;
    for (const char* q = sec; q && *q;) {
        char* e = nullptr;
        (void)std::strtoll(q, &e, 10);
        if (e == q) break;
        ++nc;
        q = e;
    }
    const bool im = mode && (!std::strcmp(mode, "imrope") || !std::strcmp(mode, "imrope_gptj"));
    const bool multi = nc > 0 && mode && (!std::strcmp(mode, "mrope") || im || !std::strcmp(mode, "axial"));
    const RadOpdDesc pos_d = multi ? opd_idx(im ? 3 : nc, M, 0, 32768) : opd_idx(M, 0, 32768);
    const RadOpdDesc list[] = { opd((uint32_t)RAD_BF16, M, row), pos_d };
    CU_PICK(list);
}

int cu_shape_kv_store(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const int64_t M = gi(p, n_p, "M", 0), hd = gi(p, n_p, "head_dim", 0);
    const int64_t kvh = gi(p, n_p, "n_head_kv", 0), bs = gi(p, n_p, "block_size", 0);
    if (M <= 0 || hd <= 0 || kvh <= 0 || bs <= 0) return RAD_E_UNSUPPORTED;
    const int64_t nb = (M + bs - 1) / bs + 2;
    const char* kv_s = gs(p, n_p, "kv_dtype");
    uint32_t kv_dt = (uint32_t)RAD_BF16;
    int64_t kv_w = 2 * hd;
    if (kv_s && std::strcmp(kv_s, "i8") == 0) {
        kv_dt = (uint32_t)RAD_I8;
        kv_w = 2 * hd + 4;
    } else if (kv_s && (std::strcmp(kv_s, "fp8_e4m3") == 0 || std::strcmp(kv_s, "fp8") == 0)) {
        kv_dt = (uint32_t)RAD_F8E4M3;
    }
    const RadOpdDesc list[] = {
        opd((uint32_t)RAD_BF16, M, kvh, hd),
        opd((uint32_t)RAD_BF16, M, kvh, hd),
        opd_idx(M, 0, nb * bs, -1, (uint32_t)RAD_OPD_F_IDX_UNIQUE),
        opd(kv_dt, nb, kvh, bs, kv_w),
    };
    CU_PICK(list);
}

int cu_shape_qkv_norm_rope(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const int64_t M = gi(p, n_p, "M", 0), hd = gi(p, n_p, "head_dim", 0);
    const int64_t nq = gi(p, n_p, "n_head", 0), nkv = gi(p, n_p, "n_head_kv", 0);
    if (M <= 0 || hd <= 0 || nkv <= 0) return RAD_E_UNSUPPORTED;
    const RadOpdDesc list[] = {
        opd((uint32_t)RAD_BF16, M, (nq ? nq : nkv) * hd),
        opd((uint32_t)RAD_BF16, M, nkv * hd),
        opd((uint32_t)RAD_BF16, M, nkv * hd),
        opd_idx(M, 0, 32768),
        opd((uint32_t)RAD_F32, hd),
        opd((uint32_t)RAD_F32, hd),
    };
    CU_PICK(list);
}

int cu_shape_qkv_norm_rope_kv_store(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    return operand < 6 ? cu_shape_qkv_norm_rope(p, n_p, operand, out)
                       : cu_shape_kv_store(p, n_p, operand - 4, out);
}

int cu_shape_gemm_bf16(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const uint32_t D = act_dt(p, n_p);
    const int64_t M = gi(p, n_p, "M", 0), N = gi(p, n_p, "N", 0), K = gi(p, n_p, "K", 0);
    if (M <= 0 || N <= 0 || K <= 0) return RAD_E_UNSUPPORTED;
    const RadOpdDesc list[] = { opd(D, M, K), opd(D, N, K), opd(D, M, N) };
    CU_PICK(list);
}

int cu_shape_gemm_nt_bias(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const uint32_t D = act_dt(p, n_p);
    const int64_t M = gi(p, n_p, "M", 0), N = gi(p, n_p, "N", 0), K = gi(p, n_p, "K", 0);
    if (M <= 0 || N <= 0 || K <= 0) return RAD_E_UNSUPPORTED;
    const RadOpdDesc list[] = { opd(D, M, K), opd(D, N, K), opd(D, N), opd(D, M, N), opd(D, M, N) };
    CU_PICK(list);
}

int cu_shape_gemm_i8a8h(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const int64_t M = gi(p, n_p, "M", 0), N = gi(p, n_p, "N", 0), K = gi(p, n_p, "K", 0);
    const int64_t group = gi(p, n_p, "group", 256);
    if (M <= 0 || N <= 0 || K <= 0 || group <= 0) return RAD_E_UNSUPPORTED;
    const int64_t ng = (K + group - 1) / group;
    const RadOpdDesc list[] = {
        opd((uint32_t)RAD_I8, M, K), opd((uint32_t)RAD_F32, M, ng),
        opd((uint32_t)RAD_I8, N, K), opd((uint32_t)RAD_BF16, N, ng),
        opd((uint32_t)RAD_BF16, M, N), opd_none(), opd_none(),
    };
    CU_PICK(list);
}

int cu_shape_rmsnorm_had_quant_i8g(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const uint32_t D = act_dt(p, n_p);
    const int64_t M = gi(p, n_p, "M", 0), n = gi(p, n_p, "n", 0);
    const int64_t ng = i8g_ngroups(p, n_p, n);
    if (M <= 0 || ng <= 0) return RAD_E_UNSUPPORTED;
    const RadOpdDesc list[] = {
        opd(D, M, n), opd(D, M, n), opd(D, n), opd((uint32_t)RAD_I8, M, n),
        opd((uint32_t)RAD_F32, M, ng), opd(D, M, n),
    };
    CU_PICK(list);
}

int cu_shape_had_quant_act_i8g(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const uint32_t D = act_dt(p, n_p);
    const int64_t M = gi(p, n_p, "M", 0), n = gi(p, n_p, "n", 0);
    const int64_t ng = i8g_ngroups(p, n_p, n);
    if (M <= 0 || ng <= 0) return RAD_E_UNSUPPORTED;
    const RadOpdDesc list[] = { opd(D, M, n), opd((uint32_t)RAD_I8, M, n),
                                opd((uint32_t)RAD_F32, M, ng) };
    CU_PICK(list);
}

int cu_shape_gated_had_quant_i8g(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const uint32_t D = act_dt(p, n_p);
    const int64_t M = gi(p, n_p, "M", 0), n = gi(p, n_p, "n", 0);
    const int64_t ng = i8g_ngroups(p, n_p, n);
    if (M <= 0 || ng <= 0) return RAD_E_UNSUPPORTED;
    const RadOpdDesc list[] = { opd(D, M, 2 * n), opd((uint32_t)RAD_I8, M, n),
                                opd((uint32_t)RAD_F32, M, ng), opd(D, M, n) };
    CU_PICK(list);
}

int cu_shape_gate_had_quant_i8g(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const uint32_t D = act_dt(p, n_p);
    const int64_t M = gi(p, n_p, "M", 0), n = gi(p, n_p, "n", 0);
    const int64_t ng = i8g_ngroups(p, n_p, n);
    if (M <= 0 || ng <= 0) return RAD_E_UNSUPPORTED;
    const RadOpdDesc list[] = { opd(D, M, n), opd(D, M, n), opd((uint32_t)RAD_I8, M, n),
                                opd((uint32_t)RAD_F32, M, ng), opd(D, M, n) };
    CU_PICK(list);
}

int cu_shape_attn_paged(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const int64_t M   = gi(p, n_p, "q_len", 0);
    const int64_t hd  = gi(p, n_p, "head_dim", 0);
    const int64_t bs  = gi(p, n_p, "block_size", 16);
    const int64_t gqa = gi(p, n_p, "gqa", 1);
    const int64_t nh  = gi(p, n_p, "n_head", gqa);
    if (M <= 0 || hd <= 0 || bs <= 0 || gqa <= 0 || nh <= 0 || (nh % gqa) != 0)
        return RAD_E_UNSUPPORTED;
    const int64_t kvh = nh / gqa;
    int64_t ctx = gi(p, n_p, "ctx", 0);
    if (ctx < M) ctx = M;
    const int64_t max_blocks = (ctx + bs - 1) / bs;

    const uint32_t Q  = rad_dtype_parse(gs(p, n_p, "q_dtype"));
    const uint32_t kv = rad_dtype_parse(gs(p, n_p, "kv_dtype"));
    const uint32_t QT = Q == (uint32_t)RAD_DT_INVALID ? (uint32_t)RAD_BF16 : Q;
    const uint32_t KV = kv == (uint32_t)RAD_DT_INVALID ? QT : kv;

    const RadOpdDesc list[] = {
        opd(QT, M, nh, hd),
        opd(KV, max_blocks, kvh, bs, 2 * hd),
        opd_idx(1, max_blocks, -1, 0, max_blocks),
        opd_idx(1, 0, ctx),
        opd_none(), opd_none(), opd_none(),
        opd(QT, M, nh, hd),
    };
    CU_PICK(list);
}

int cu_shape_attn_paged_i8(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const int64_t M   = gi(p, n_p, "q_len", 0);
    const int64_t hd  = gi(p, n_p, "head_dim", 0);
    const int64_t bs  = gi(p, n_p, "block_size", 16);
    const int64_t gqa = gi(p, n_p, "gqa", 1);
    const int64_t nh  = gi(p, n_p, "n_head", gqa);
    if (M <= 0 || hd <= 0 || bs <= 0 || gqa <= 0 || nh <= 0 || (nh % gqa) != 0)
        return RAD_E_UNSUPPORTED;
    const int64_t kvh = nh / gqa;
    int64_t ctx = gi(p, n_p, "ctx", 0);
    if (ctx < M) ctx = M;
    const int64_t max_blocks = (ctx + bs - 1) / bs;

    const RadOpdDesc list[] = {
        opd((uint32_t)RAD_BF16, M, nh, hd),
        opd((uint32_t)RAD_I8, max_blocks, kvh, bs, 2 * hd + 4),
        opd_idx(1, max_blocks, -1, 0, max_blocks),
        opd_idx(1, 0, ctx),
        opd_none(), opd_none(), opd_none(),
        opd((uint32_t)RAD_BF16, M, nh, hd),
    };
    CU_PICK(list);
}

int cu_shape_sam_attn(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const uint32_t D = act_dt(p, n_p);
    const int64_t M = gi(p, n_p, "M", 0), hd = gi(p, n_p, "head_dim", 0);
    const int64_t nh = gi(p, n_p, "n_head", 0);
    const int64_t gh = gi(p, n_p, "grid_h", 0), gw = gi(p, n_p, "grid_w", 0);
    const int64_t win = gi(p, n_p, "window", 0);
    if (M <= 0 || hd <= 0 || nh <= 0 || gh <= 0 || gw <= 0 || win < 0) return RAD_E_UNSUPPORTED;
    int64_t S = gi(p, n_p, "n_seq", 1);
    if (S < 1) S = 1;
    const int64_t W = nh * hd;
    const int64_t th = win > 0 ? win : gh, tw = win > 0 ? win : gw;
    const int64_t tab = 2 * (th > tw ? th : tw) - 1;
    const RadOpdDesc list[] = {
        opd(D, M, W), opd(D, M, W), opd(D, M, W),
        opd_idx(S + 1, M, -1, (uint32_t)RAD_OPD_F_IDX_CU),
        opd(D, M, W), opd(D, tab, hd), opd(D, tab, hd),
    };
    CU_PICK(list);
}

int cu_shape_logits_gemm(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const uint32_t D = act_dt(p, n_p);
    const int64_t M = gi(p, n_p, "M", 0), nv = gi(p, n_p, "n_vocab", 0);
    const int64_t ne = gi(p, n_p, "n_embd", 0);
    if (M <= 0 || nv <= 0 || ne <= 0) return RAD_E_UNSUPPORTED;
    const RadOpdDesc list[] = { opd(D, M, ne), opd(D, nv, ne), opd((uint32_t)RAD_F32, M, nv) };
    CU_PICK(list);
}

int cu_shape_router_gemm_topk_scatter(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const uint32_t D = act_dt(p, n_p);
    const int64_t M  = gi(p, n_p, "M", 0), K = gi(p, n_p, "K", 0);
    const int64_t ne = gi(p, n_p, "n_expert", 0), k = gi(p, n_p, "top_k", 0);
    const int64_t nl = gi(p, n_p, "n_local", ne);
    if (M <= 0 || K <= 0 || ne <= 0 || k <= 0 || nl <= 0) return RAD_E_UNSUPPORTED;
    const RadOpdDesc list[] = {
        opd(D, M, K), opd(D, ne, K), opd(D, 1, K), opd(D, M, ne),
        opd((uint32_t)RAD_I32, M, k), opd(D, M, k),
        opd((uint32_t)RAD_I32, M * k), opd((uint32_t)RAD_I32, nl + 1),
        opd((uint32_t)RAD_I32, nl), opd(D, M, 1),
    };
    CU_PICK(list);
}

int cu_shape_gdn_conv_recurrent_had(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const int64_t Hk = gi(p, n_p, "n_head_k", 0), Hv = gi(p, n_p, "n_head_v", 0);
    const int64_t hk = gi(p, n_p, "head_k", 0), hv = gi(p, n_p, "head_v", 0);
    const int64_t width = gi(p, n_p, "conv_width", 4);
    const int64_t M = gi(p, n_p, "q_len", 0);
    const int64_t S = gi(p, n_p, "n_seq", 1);
    const int64_t grp = gi(p, n_p, "group", hv);
    if (Hk <= 0 || Hv <= 0 || hk <= 0 || hv <= 0 || width < 2 || M <= 0 || S <= 0)
        return RAD_E_UNSUPPORTED;
    if (grp != hv && grp != 2 * hv) return RAD_E_UNSUPPORTED;

    const uint32_t D = (uint32_t)RAD_BF16, F = (uint32_t)RAD_F32;
    const int64_t T = S * M, conv_dim = 2 * Hk * hk + Hv * hv;
    const int64_t sl = width - 2 + M;
    const bool anchor = gs(p, n_p, "state_form") &&
                        std::strcmp(gs(p, n_p, "state_form"), "anchor") == 0;
    if (anchor) {
        const int64_t groups = (hv + 31) / 32, fstr = groups * hk + hv + 2 * groups;
        const int64_t tmax = std::min<int64_t>(16, (hv * hk - 1) / fstr);
        if (tmax < 1 || M > tmax) return RAD_E_UNSUPPORTED;
        const int64_t cols = 6, slots = S * cols;
        const RadOpdDesc lista[] = {
            opd(D, T, conv_dim),
            opd(D, conv_dim, width),
            opd_none(),
            sh_idx(D, S, conv_dim, sl, 0, S, (uint32_t)RAD_OPD_F_IDX_UNIQUE),
            sh_idx((uint32_t)RAD_I32, S, 0, 0, 0, S, (uint32_t)RAD_OPD_F_IDX_UNIQUE),
            opd(D, T, Hv), opd(D, T, Hv),
            opd(F, Hv), opd(F, Hv),
            sh_idx(F, slots, Hv, hv, hk, slots, (uint32_t)RAD_OPD_F_IDX_UNIQUE),
            sh_idx((uint32_t)RAD_I32, S, cols, 0, 0, slots, 0),
            sh_idx((uint32_t)RAD_I32, S, 0, 0, 0, 0, 0, 1),
            sh_cu(S),
            opd(D, T, Hv, hv),
            opd(F, hv),
            opd(D, T, Hv, hv),
            opd((uint32_t)RAD_I8, T, Hv * hv),
            opd(F, T, grp == 2 * hv ? Hv / 2 : Hv),
        };
        CU_PICK(lista);
    }
    const RadOpdDesc list[] = {
        opd(D, T, conv_dim),
        opd(D, conv_dim, width),
        opd_none(),
        sh_idx(D, S, conv_dim, sl, 0, S, (uint32_t)RAD_OPD_F_IDX_UNIQUE),
        sh_idx((uint32_t)RAD_I32, S, 0, 0, 0, S, (uint32_t)RAD_OPD_F_IDX_UNIQUE),
        opd(D, T, Hv), opd(D, T, Hv),
        opd(F, Hv), opd(F, Hv),
        sh_idx(F, T, Hv, hv, hk, T, (uint32_t)RAD_OPD_F_IDX_UNIQUE),
        sh_idx((uint32_t)RAD_I32, S, M, 0, 0, T, 0),
        sh_idx((uint32_t)RAD_I32, S, 0, 0, 0, 0, 0, 1),
        sh_cu(S),
        opd(D, T, Hv, hv),
        opd(F, hv),
        opd(D, T, Hv, hv),
        opd((uint32_t)RAD_I8, T, Hv * hv),
        opd(F, T, grp == 2 * hv ? Hv / 2 : Hv),
    };
    CU_PICK(list);
}

#ifdef CU_HAVE_GGML
static int64_t cu_ggml_blk(const RadParam* p, int n_p) {
    const char* ts = gs(p, n_p, "type");
    if (!ts) return 0;
    if (!std::strcmp(ts, "q4_0") || !std::strcmp(ts, "q4_1") || !std::strcmp(ts, "q5_0") ||
        !std::strcmp(ts, "q5_1") || !std::strcmp(ts, "q8_0") || !std::strcmp(ts, "iq4_nl"))
        return 32;
    return 256;
}

int cu_shape_gemm_nt_ggml(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const int64_t blk = cu_ggml_blk(p, n_p);
    const int64_t M = gi(p, n_p, "M", 0), N = gi(p, n_p, "N", 0), K = gi(p, n_p, "K", 0);
    if (blk <= 0 || M <= 0 || N <= 0 || K <= 0 || K % blk) return RAD_E_UNSUPPORTED;
    const uint32_t D = act_dt(p, n_p);
    const RadOpdDesc list[] = { opd(D, M, K), opd((uint32_t)RAD_F32, N, K), opd(D, M, N) };
    CU_PICK(list);
}

int cu_shape_logits_gemm_ggml(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const int64_t blk = cu_ggml_blk(p, n_p);
    const int64_t M = gi(p, n_p, "M", 0), nv = gi(p, n_p, "n_vocab", 0),
                  ne = gi(p, n_p, "n_embd", 0);
    if (blk <= 0 || M <= 0 || nv <= 0 || ne <= 0 || ne % blk) return RAD_E_UNSUPPORTED;
    const uint32_t D = act_dt(p, n_p);
    const RadOpdDesc list[] = {
        opd(D, M, ne), opd((uint32_t)RAD_F32, nv, ne), opd((uint32_t)RAD_F32, M, nv),
    };
    CU_PICK(list);
}

int cu_shape_moe_gemm_ggml(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const int64_t blk = cu_ggml_blk(p, n_p);
    const int64_t M = gi(p, n_p, "M", 0), N = gi(p, n_p, "N", 0), K = gi(p, n_p, "K", 0);
    const int64_t ne = gi(p, n_p, "n_expert", 0), k = gi(p, n_p, "top_k", 0);
    if (blk <= 0 || M <= 0 || N <= 0 || K <= 0 || K % blk || ne <= 0 || k <= 0)
        return RAD_E_UNSUPPORTED;
    const char* ord = gs(p, n_p, "a_order");
    const int64_t AR = (ord && !std::strcmp(ord, "sorted")) ? M * k : M;
    const uint32_t D = act_dt(p, n_p);
    const RadOpdDesc list[] = {
        opd(D, AR, K),
        opd((uint32_t)RAD_F32, ne, N, K),
        opd_idx(M * k, 0, M * k, -1, (uint32_t)RAD_OPD_F_IDX_UNIQUE),
        opd_idx(ne + 1, 0, M * k + 1, -1, (uint32_t)RAD_OPD_F_IDX_PREFIX),
        opd(D, M * k, N),
    };
    CU_PICK(list);
}

int cu_shape_embed_lookup_ggml(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const int64_t blk = cu_ggml_blk(p, n_p);
    const int64_t M = gi(p, n_p, "M", 0), ne = gi(p, n_p, "n_embd", 0),
                  nv = gi(p, n_p, "n_vocab", 0), vo = gi(p, n_p, "vocab_offset", 0);
    if (blk <= 0 || M <= 0 || ne <= 0 || nv <= 0 || vo < 0 || ne % blk) return RAD_E_UNSUPPORTED;
    const uint32_t D = act_dt(p, n_p);
    const RadOpdDesc list[] = {
        opd_idx(M, 0, vo + nv),
        opd((uint32_t)RAD_F32, nv, ne),
        opd(D, M, ne),
    };
    CU_PICK(list);
}
#endif

}  // extern "C"
