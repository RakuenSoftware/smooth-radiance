// SPDX-License-Identifier: Apache-2.0
/* libxpu/xpu_rows.cpp -- ABI-52 kernel row table and plugin exports for Intel XPU (SYCL/oneMKL). */
#include "rad_abi_layout.h"
#include "rad_op_schemas.h"
#include "rad_plugin.h"
#include "rad_row_macros.h"
#include "xpu_plugin.h"

#include <cstring>

namespace {

bool xpu_w4_plane_dims(const RadTensor& t, long long r, long long c) {
    return t.rank >= 2 && t.shape[t.rank - 2] == r && t.shape[t.rank - 1] == c;
}

bool xpu_w4_asym_geom(const RadParam* p, int n_p, long long* N, long long* K, long long* ng) {
    const long long n = rad_param_getdim(p, n_p, "N", 0);
    const long long k = rad_param_getdim(p, n_p, "K", 0);
    const long long g = rad_param_getdim(p, n_p, "group", 128);
    if (n <= 0 || k <= 0 || g != 128 || (k % g) != 0) return false;
    *N = n; *K = k; *ng = k / g;
    return true;
}

bool xpu_w4_asym_enc(const RadEncoding* e) {
    if (!e || !rad_enc_is(e, "affine") || e->n_planes < 3) return false;
    if (e->transform[0] && std::strncmp(e->transform, "fwht128", RAD_ENC_STR) != 0 &&
        std::strncmp(e->transform, "givens", RAD_ENC_STR) != 0)
        return false;
    const int ci = rad_enc_find(e, "codes");
    const int si = rad_enc_find(e, "scale");
    const int zi = rad_enc_find(e, "zero");
    if (ci < 0 || si < 0 || zi < 0) return false;
    const RadEncPlane &cp = e->plane[ci], &sp = e->plane[si], &zp = e->plane[zi];
    if (cp.dtype != RAD_U4 || cp.kind != RAD_PLANE_TILED || cp.block[0] != 1 || cp.block[1] != 1)
        return false;
    if (sp.dtype != RAD_F16 || sp.kind != RAD_PLANE_TILED || sp.block[0] != 1 || sp.block[1] != 128)
        return false;
    if ((zp.dtype != RAD_U4 && zp.dtype != RAD_U8) || zp.kind != RAD_PLANE_TILED ||
        zp.block[0] != 1 || zp.block[1] != 128)
        return false;
    return true;
}

}  // namespace

extern "C" int xpu_layout_w4_asym(const RadParam* p, int n_p, int operand,
                                  const RadEncoding* enc, const int* sel, const RadTensor* pl,
                                  int n_planes, RadLayout* out) {
    if (!out || !pl) return RAD_E_INVAL;
    if (operand != 2 && operand != 3) return RAD_E_UNSUPPORTED;
    long long N = 0, K = 0, ng = 0;
    if (!xpu_w4_asym_geom(p, n_p, &N, &K, &ng)) return RAD_E_SHAPE;
    if (!xpu_w4_asym_enc(enc)) return RAD_E_DTYPE;
    if (operand == 2) {
        if (n_planes != 1 || std::strcmp(enc->plane[sel[0]].role, "codes") != 0) return RAD_E_SHAPE;
        if (!xpu_w4_plane_dims(pl[0], N, K)) return RAD_E_SHAPE;
        return RAD_E_UNSUPPORTED;
    }
    if (n_planes != 2) return RAD_E_SHAPE;
    if (std::strcmp(enc->plane[sel[0]].role, "scale") != 0 ||
        std::strcmp(enc->plane[sel[1]].role, "zero") != 0) return RAD_E_SHAPE;
    const uint32_t zdt = enc->plane[sel[1]].dtype;
    if (enc->plane[sel[0]].dtype != RAD_F16 || (zdt != RAD_U4 && zdt != RAD_U8)) return RAD_E_DTYPE;
    if (!xpu_w4_plane_dims(pl[0], N, ng) || !xpu_w4_plane_dims(pl[1], N, ng)) return RAD_E_SHAPE;
    std::memset(out, 0, sizeof(*out));
    out->tag = "xpu.w4asym.sz.u32";
    out->dtype = RAD_U32;
    out->rank = 2;
    out->shape[0] = N;
    out->shape[1] = ng;
    out->align = 4;
    out->bytes = N * ng * 4;
    return RAD_OK;
}

extern "C" int xpu_relayout_w4_asym(const RadParam* p, int n_p, int operand,
                                    const RadEncoding* enc, const int* sel, const RadTensor* pl,
                                    int n_planes, void* dst, int64_t dst_bytes) {
    RadLayout L{};
    const int rc = xpu_layout_w4_asym(p, n_p, operand, enc, sel, pl, n_planes, &L);
    if (rc == RAD_E_UNSUPPORTED) return RAD_E_UNSUPPORTED;
    if (rc != RAD_OK) return rc;
    if (!dst || dst_bytes != L.bytes || !pl[0].data || !pl[1].data) return RAD_E_SHAPE;
    const long long N = L.shape[0], ng = L.shape[1];
    const long long s_rs = pl[0].rank >= 2 ? pl[0].stride[0] : ng;
    const uint32_t zdt = enc->plane[sel[1]].dtype;
    const int64_t z_cols = pl[1].rank >= 2 ? pl[1].shape[1] : ng;
    const int64_t z_rb = rad_enc_row_bytes(zdt, z_cols);
    const uint16_t* sp = (const uint16_t*)pl[0].data;
    const uint8_t* zp = (const uint8_t*)pl[1].data;
    uint32_t* d = (uint32_t*)dst;
    for (long long r = 0; r < N; ++r) {
        const uint16_t* srow = sp + r * s_rs;
        const uint8_t* zrow = zp + r * z_rb;
        for (long long g = 0; g < ng; ++g) {
            const uint16_t sc_bits = srow[g];
            const uint16_t zv = zdt == RAD_U8 ? (uint16_t)zrow[g] : (uint16_t)rad_load_bits(zrow, 4, g);
            d[r * ng + g] = (uint32_t)sc_bits | ((uint32_t)zv << 16);
        }
    }
    return RAD_OK;
}

extern "C" int xpu_unrelayout_w4_asym(const RadParam* p, int n_p, int operand,
                                      const RadEncoding* enc, const int* sel, const void* src,
                                      int64_t src_bytes, const RadTensor* pl, int n_planes) {
    RadLayout L{};
    const int rc = xpu_layout_w4_asym(p, n_p, operand, enc, sel, pl, n_planes, &L);
    if (rc == RAD_E_UNSUPPORTED) return RAD_E_UNSUPPORTED;
    if (rc != RAD_OK) return rc;
    if (!src || src_bytes != L.bytes || !pl[0].data || !pl[1].data) return RAD_E_SHAPE;
    const long long N = L.shape[0], ng = L.shape[1];
    const long long s_rs = pl[0].rank >= 2 ? pl[0].stride[0] : ng;
    const uint32_t zdt = enc->plane[sel[1]].dtype;
    const int64_t z_cols = pl[1].rank >= 2 ? pl[1].shape[1] : ng;
    const int64_t z_rb = rad_enc_row_bytes(zdt, z_cols);
    uint16_t* sp = (uint16_t*)pl[0].data;
    uint8_t* zp = (uint8_t*)pl[1].data;
    const uint32_t* s = (const uint32_t*)src;
    for (long long r = 0; r < N; ++r) {
        uint16_t* srow = sp + r * s_rs;
        uint8_t* zrow = zp + r * z_rb;
        if (zdt == RAD_U4) std::memset(zrow, 0, (size_t)z_rb);
        for (long long g = 0; g < ng; ++g) {
            const uint32_t pk = s[r * ng + g];
            srow[g] = (uint16_t)(pk & 0xFFFFu);
            const uint32_t zv = pk >> 16;
            if (zdt == RAD_U8) zrow[g] = (uint8_t)zv;
            else               rad_store_code(zrow, RAD_U4, g, (int)zv);
        }
    }
    return RAD_OK;
}

#ifndef XPU_BUILD_TARGETS
#  define XPU_BUILD_TARGETS "xpu_spir64"
#endif

static constexpr int XPU_PRIO = 100;

/* ================================================================== constraints */

static const RadConstraint cXpuGemmBf16[] = {
    C_IN("dtype", "bf16"), C_GE("M", 1), C_GE("N", 1), C_GE("K", 1),
};
static const RadConstraint cXpuGemmF16[] = {
    C_IN("dtype", "f16"), C_GE("M", 1), C_GE("N", 1), C_GE("K", 1),
};
static const RadConstraint cXpuGemmBiasBf16[] = {
    C_IN("dtype", "bf16"), C_GE("M", 1), C_GE("N", 1), C_GE("K", 1),
    C_IN("act", "none gelu gelu_tanh"),
};
static const RadConstraint cXpuLogitsBf16[] = {
    C_IN("dtype", "bf16"), C_GE("n_embd", 1), C_GE("n_vocab", 1),
};
static const RadConstraint cXpuGemmQI8[] = {
    C_IN("dtype", "i8a8h i8a8"), C_GE("group", 32), C_GE("M", 1), C_GE("N", 1), C_GE("K", 32),
};
static const RadConstraint cXpuGemmQFp8[] = {
    C_IN("dtype", "fp8a8 fp8a8f32 mxfp8a8"), C_GE("group", 32), C_GE("M", 1), C_GE("N", 1), C_GE("K", 32),
};
static const RadConstraint cXpuGemmQMxfp4[] = {
    C_IN("dtype", "mxfp4a8"), C_EQ("group", 32), C_DIV("K", 32), C_GE("M", 1), C_GE("N", 1),
};
static const RadConstraint cXpuGemmQW4a16[] = {
    C_IN("dtype", "w4a16_asym"), C_EQ("group", 128), C_DIV("K", 128), C_GE("M", 1), C_GE("N", 1),
};
static const RadConstraint cXpuGemmQW4a8i8[] = {
    C_IN("dtype", "w4a8i8_asym"), C_EQ("group", 128), C_DIV("K", 128), C_GE("M", 1), C_GE("N", 1),
};

static const RadConstraint cXpuAttnPagedBf16[] = {
    C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "bf16"), C_GE("head_dim", 1), C_LE("head_dim", 512),
    C_GE("gqa", 1), C_GE("block_size", 1), C_GE("q_len", 1), C_GE("window", 0),
};
static const RadConstraint cXpuAttnPagedI8[] = {
    C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "i8"), C_GE("head_dim", 1), C_LE("head_dim", 512),
    C_GE("gqa", 1), C_GE("block_size", 1), C_GE("q_len", 1), C_GE("window", 0),
};
static const RadConstraint cXpuAttnPagedFp8[] = {
    C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "fp8_e4m3"), C_GE("head_dim", 1), C_LE("head_dim", 512),
    C_GE("gqa", 1), C_GE("block_size", 1), C_GE("q_len", 1), C_GE("window", 0),
};
static const RadConstraint cXpuAttnDenseBf16[] = {
    C_IN("dtype", "bf16"), C_GE("head_dim", 1), C_LE("head_dim", 512), C_GE("gqa", 1),
};

static const RadConstraint cXpuElemBf16[] = { C_IN("dtype", "bf16") };
static const RadConstraint cXpuElemAny[]  = { C_IN("dtype", "bf16 f16 f32") };
static const RadConstraint cXpuNormAny[]  = { C_IN("dtype", "bf16 f32"), C_GE("n", 1) };
static const RadConstraint cXpuActMul[]   = {
    C_IN("dtype", "bf16"), C_IN("act", "silu gelu gelu_tanh sigmoid quick_gelu relu"),
};
static const RadConstraint cXpuCast[] = {
    C_IN("from", "bf16 f16 f32"), C_IN("to", "bf16 f16 f32"),
};
static const RadConstraint cXpuEmbed[] = {
    C_IN("dtype", "bf16 f16 f32"), C_GE("n_embd", 1), C_GE("n_vocab", 1),
};
static const RadConstraint cXpuRope[] = {
    C_GE("head_dim", 1), C_IN("mode", "neox gptj"),
};
static const RadConstraint cXpuRopeTable[] = {
    C_GE("rot", 2), C_DIV("rot", 2),
};
static const RadConstraint cXpuGatherScatter[] = {
    C_IN("dtype", "bf16 f16 f32 u8 i8"), C_GE("n", 1),
};
static const RadConstraint cXpuQkNormRope[] = {
    C_GE("head_dim", 1), C_LE("head_dim", 512), C_IN("mode", "neox gptj"),
};
static const RadConstraint cXpuQkvNormRope[] = {
    C_GE("head_dim", 1), C_LE("head_dim", 512), C_IN("dtype", "bf16"),
};
static const RadConstraint cXpuQkvNormRopeKvBf16[] = {
    C_GE("head_dim", 1), C_LE("head_dim", 512), C_GE("block_size", 1),
    C_IN("dtype", "bf16"), C_IN("kv_dtype", "bf16"),
};
static const RadConstraint cXpuQkvNormRopeKvI8[] = {
    C_GE("head_dim", 1), C_LE("head_dim", 512), C_GE("block_size", 1),
    C_IN("dtype", "bf16"), C_IN("kv_dtype", "i8"),
};
static const RadConstraint cXpuQkvNormRopeKvFp8[] = {
    C_GE("head_dim", 1), C_LE("head_dim", 512), C_GE("block_size", 1),
    C_IN("dtype", "bf16"), C_IN("kv_dtype", "fp8_e4m3"),
};
static const RadConstraint cXpuKvBf16[] = {
    C_GE("block_size", 1), C_IN("kv_dtype", "bf16"),
};
static const RadConstraint cXpuKvI8[] = {
    C_GE("block_size", 1), C_LE("head_dim", 512), C_IN("kv_dtype", "i8"),
};
static const RadConstraint cXpuKvFp8[] = {
    C_GE("block_size", 1), C_IN("kv_dtype", "fp8_e4m3"),
};

static const RadConstraint cXpuQuantFp8[] = {
    C_IN("dtype", "bf16"), C_GE("n", 1), C_GE("group", 1),
};
static const RadConstraint cXpuQuantI8[] = {
    C_IN("dtype", "bf16 f16 f32"), C_GE("n", 16), C_DIV("n", 16),
};
static const RadConstraint cXpuQuantI8g[] = {
    C_IN("dtype", "bf16"), C_GE("n", 32), C_GE("group", 32),
};
static const RadConstraint cXpuHadI8g[] = {
    C_IN("dtype", "bf16"), C_DIV("n", 128), C_GE("n", 128),
    C_DIV("group", 128), C_GE("group", 128), C_LE("group", 256),
};

static const RadConstraint cXpuMoeBf16[] = {
    C_IN("dtype", "bf16"), C_GE("M", 1), C_GE("N", 1), C_GE("K", 1),
    C_GE("n_expert", 1), C_GE("top_k", 1),
};
static const RadConstraint cXpuMoeQI8[] = {
    C_IN("dtype", "i8a8h i8a8"), C_GE("group", 32), C_GE("M", 1), C_GE("N", 1), C_GE("K", 32),
    C_GE("n_expert", 1), C_GE("top_k", 1),
};
static const RadConstraint cXpuMoeQFp8[] = {
    C_IN("dtype", "fp8a8 fp8a8f32 mxfp8a8"), C_GE("group", 32), C_GE("M", 1), C_GE("N", 1), C_GE("K", 32),
    C_GE("n_expert", 1), C_GE("top_k", 1),
};
static const RadConstraint cXpuMoeQMxfp4[] = {
    C_IN("dtype", "mxfp4a8"), C_EQ("group", 32), C_DIV("K", 32), C_GE("M", 1), C_GE("N", 1),
    C_GE("n_expert", 1), C_GE("top_k", 1),
};
static const RadConstraint cXpuMoeScatter[] = {
    C_GE("M", 1), C_GE("n_expert", 1), C_LE("n_expert", 512), C_GE("top_k", 1),
};
static const RadConstraint cXpuMoeGather[] = {
    C_IN("dtype", "bf16"), C_GE("M", 1), C_GE("n", 1), C_GE("top_k", 1), C_LE("top_k", 64),
};
static const RadConstraint cXpuRouterTopk[] = {
    C_IN("dtype", "bf16 f16 f32"), C_GE("M", 1), C_GE("n_expert", 1), C_LE("n_expert", 1024),
    C_GE("top_k", 1), C_LE("top_k", 32),
};
static const RadConstraint cXpuRouterTopkScatter[] = {
    C_IN("dtype", "bf16 f16 f32"), C_GE("M", 1), C_GE("n_expert", 1), C_LE("n_expert", 512),
    C_GE("top_k", 1), C_LE("top_k", 32),
};
static const RadConstraint cXpuRouterGemmTopkScatter[] = {
    C_IN("dtype", "bf16 f16"), C_GE("M", 1), C_GE("K", 1),
    C_GE("n_expert", 1), C_LE("n_expert", 512), C_GE("top_k", 1), C_LE("top_k", 32),
};
static const RadConstraint cXpuRowTopk[] = {
    C_IN("dtype", "bf16 f16 f32"), C_GE("N", 1), C_GE("R", 1), C_LE("R", 64),
};

static const RadConstraint cXpuGdnConvUpdate[] = {
    C_GE("q_len", 1), C_GE("head_k", 1), C_GE("head_v", 1), C_GE("conv_width", 1), C_LE("conv_width", 17),
};
static const RadConstraint cXpuGdnGatedRmsnorm[] = {
    C_GE("M", 1), C_GE("channels", 1), C_IN("act", "silu sigmoid"),
};
static const RadConstraint cXpuGdnKkt[] = { C_EQ("head_k", 128), C_EQ("chunk", 64) };
static const RadConstraint cXpuGdnScan[] = {
    C_EQ("head_k", 128), C_EQ("head_v", 128), C_EQ("chunk", 64),
};
static const RadConstraint cXpuGdnRec[] = {
    C_EQ("head_k", 128), C_EQ("head_v", 128), C_IN("state_form", "per_candidate"),
};
static const RadConstraint cXpuGdnRecAnchor[] = {
    C_EQ("head_k", 128), C_EQ("head_v", 128), C_IN("state_form", "anchor"),
};

#define XPU_GG_T256 "q2_K q3_K q4_K q5_K q6_K iq4_xs iq2_xxs iq2_xs iq2_s iq3_xxs iq3_s iq1_s iq1_m"
#define XPU_GG_T32  "q4_0 q4_1 q5_0 q5_1 q8_0 iq4_nl"

static const RadConstraint cXpuGgGemm256[] = {
    C_GE("M", 1), C_GE("N", 1), C_GE("K", 256), C_DIV("K", 256),
    C_IN("type", XPU_GG_T256), C_IN("dtype", "bf16"),
};
static const RadConstraint cXpuGgGemm32[] = {
    C_GE("M", 1), C_GE("N", 1), C_GE("K", 32), C_DIV("K", 32),
    C_IN("type", XPU_GG_T32), C_IN("dtype", "bf16"),
};
static const RadConstraint cXpuGgLogits256[] = {
    C_GE("M", 1), C_GE("n_vocab", 1), C_GE("n_embd", 256), C_DIV("n_embd", 256),
    C_IN("type", XPU_GG_T256), C_IN("dtype", "bf16"),
};
static const RadConstraint cXpuGgLogits32[] = {
    C_GE("M", 1), C_GE("n_vocab", 1), C_GE("n_embd", 32), C_DIV("n_embd", 32),
    C_IN("type", XPU_GG_T32), C_IN("dtype", "bf16"),
};
static const RadConstraint cXpuGgMoe256[] = {
    C_GE("M", 1), C_GE("N", 1), C_GE("K", 256), C_DIV("K", 256),
    C_GE("n_expert", 1), C_LE("n_expert", 4096), C_GE("top_k", 1), C_IN("a_order", "token sorted"),
    C_IN("type", XPU_GG_T256), C_IN("dtype", "bf16"),
};
static const RadConstraint cXpuGgMoe32[] = {
    C_GE("M", 1), C_GE("N", 1), C_GE("K", 32), C_DIV("K", 32),
    C_GE("n_expert", 1), C_LE("n_expert", 4096), C_GE("top_k", 1), C_IN("a_order", "token sorted"),
    C_IN("type", XPU_GG_T32), C_IN("dtype", "bf16"),
};
static const RadConstraint cXpuGgEmbed256[] = {
    C_GE("M", 1), C_GE("n_vocab", 1), C_GE("n_embd", 256), C_DIV("n_embd", 256),
    C_IN("type", XPU_GG_T256), C_IN("dtype", "bf16"),
};
static const RadConstraint cXpuGgEmbed32[] = {
    C_GE("M", 1), C_GE("n_vocab", 1), C_GE("n_embd", 32), C_DIV("n_embd", 32),
    C_IN("type", XPU_GG_T32), C_IN("dtype", "bf16"),
};

static const RadConstraint cXpuSampleVoc[]      = { C_GE("n_vocab", 1) };
static const RadConstraint cXpuSampleCand[]     = { C_GE("n_cand", 1), C_LE("n_cand", 4096) };
static const RadConstraint cXpuSampleLogprobs[] = { C_GE("n_vocab", 1), C_GE("k", 1), C_LE("k", 64) };

static const RadConstraint cXpuGemmF32[] = {
    C_IN("dtype", "bf16"), C_GE("M", 1), C_GE("N", 1), C_GE("K", 1),
};
static const RadConstraint cXpuLoraShrink[] = {
    C_IN("dtype", "bf16 f16 f32 i8 fp8_e4m3"), C_GE("M", 1), C_GE("K", 1), C_GE("R", 1), C_GE("S", 1),
};
static const RadConstraint cXpuLoraExpand[] = {
    C_IN("dtype", "bf16 f16 f32"), C_GE("M", 1), C_GE("N", 1), C_GE("R", 1), C_GE("S", 1),
};
static const RadConstraint cXpuPleGate[] = {
    C_IN("dtype", "bf16 f16 f32"), C_GE("n", 1), C_GE("hc", 1),
};
static const RadConstraint cXpuKvLenTrim[] = {
    C_GE("trim", 0), C_GE("max_seqs", 1),
};
static const RadConstraint cXpuExpertScale[] = {
    C_IN("dtype", "bf16"), C_GE("n_expert", 1), C_GE("top_k", 1),
};
static const RadConstraint cXpuJoinAddScale[] = {
    C_IN("dtype", "bf16"), C_GE("n", 1),
};
static const RadConstraint cXpuRouterSigmoid[] = {
    C_IN("dtype", "bf16 f16 f32"), C_GE("M", 1), C_GE("n_expert", 1), C_LE("n_expert", 512),
    C_GE("top_k", 1), C_LE("top_k", 32),
};
static const RadConstraint cXpuRouterSigmoidGrp[] = {
    C_IN("dtype", "bf16 f16 f32"), C_GE("M", 1), C_GE("n_expert", 1), C_LE("n_expert", 512),
    C_GE("top_k", 1), C_LE("top_k", 32), C_GE("n_group", 1), C_GE("topk_group", 1),
};
static const RadConstraint cXpuMoeBiasAdd[] = {
    C_IN("dtype", "bf16 f16 f32"), C_GE("N", 1), C_GE("n_expert", 1),
};
static const RadConstraint cXpuGdnConvPrep[] = {
    C_GE("head_k", 1), C_GE("head_v", 1), C_GE("chunk", 1), C_GE("conv_width", 1), C_LE("conv_width", 17),
};
static const RadConstraint cXpuGdnConvRec[] = {
    C_EQ("head_k", 128), C_EQ("head_v", 128), C_GE("conv_width", 1), C_LE("conv_width", 17),
    C_IN("state_form", "per_candidate anchor"),
};
static const RadConstraint cXpuAllReduce[] = {
    C_GE("world_size", 2), C_LE("world_size", 8), C_IN("dtype", "bf16 f16 f32"), C_GE("numel", 1),
};
static const RadConstraint cXpuAllGather[] = {
    C_GE("world_size", 2), C_LE("world_size", 8), C_IN("dtype", "bf16 f16 f32 i32 u32"), C_GE("numel", 1),
};
static const RadConstraint cXpuArNorm[] = {
    C_GE("world_size", 2), C_LE("world_size", 8), C_IN("dtype", "bf16"), C_GE("n", 1),
};
static const RadConstraint cXpuArNormFp8[] = {
    C_GE("world_size", 2), C_LE("world_size", 8), C_IN("dtype", "bf16"), C_GE("n", 1), C_GE("group", 1),
};
static const RadConstraint cXpuArNormHadI8[] = {
    C_GE("world_size", 2), C_LE("world_size", 8), C_IN("dtype", "bf16"),
    C_DIV("n", 128), C_GE("n", 128), C_DIV("group", 128), C_GE("group", 128), C_LE("group", 256),
};

/* ================================================================== kernel table */

static const RadKernelInfo kKernels[] = {
    /* --- Dense & Biased GEMM + Logits --- */
    ROW_DEV_NOTUNE("xpu_gemm_nt_bf16", "gemm_nt", "gemm",
                   "Intel XPU BF16 GEMM (oneMKL SYCL BLAS XMX prefill + SYCL GEMV decode)",
                   "any M, N, K >= 1", "bf16 a, w -> bf16 y",
                   XPU_PRIO, cXpuGemmBf16, xpu_rad_gemm_nt),
    ROW_DEV_NOTUNE("xpu_gemm_nt_f16", "gemm_nt", "gemm",
                   "Intel XPU FP16 GEMM (oneMKL SYCL BLAS XMX prefill + SYCL GEMV decode)",
                   "any M, N, K >= 1", "f16 a, w -> f16 y",
                   XPU_PRIO, cXpuGemmF16, xpu_rad_gemm_nt),
    ROW_DEV_NOTUNE("xpu_gemm_nt_bias_bf16", "gemm_nt_bias", "gemm",
                   "Intel XPU BF16 biased GEMM (+ optional GELU/GELU-tanh)",
                   "act in {none, gelu, gelu_tanh}", "bf16 a, w, b -> bf16 y",
                   XPU_PRIO, cXpuGemmBiasBf16, xpu_rad_gemm_nt_bias),
    ROW_DEV_NOTUNE("xpu_logits_gemm_bf16", "logits_gemm", "gemm",
                   "Intel XPU LM-head BF16->FP32 logits GEMM",
                   "any n_embd, n_vocab >= 1", "bf16 a, w -> f32 logits",
                   XPU_PRIO, cXpuLogitsBf16, xpu_rad_logits_gemm),
    ROW_DEV_NOTUNE("xpu_gemm_nt_f32", "gemm_nt_f32", "gemm",
                   "Intel XPU BF16 x F32/BF16 -> F32 GEMM",
                   "any M, N, K >= 1", "bf16 a, f32/bf16 b -> f32 y",
                   XPU_PRIO, cXpuGemmF32, xpu_rad_gemm_nt_f32),
    ROW_DEV_NOTUNE("xpu_lora_shrink", "lora_shrink", "lora",
                   "Intel XPU SYCL LoRA shrink projection",
                   "any M, K, R, S >= 1", "a, slot, lora_a -> f32 t",
                   XPU_PRIO, cXpuLoraShrink, xpu_rad_lora_shrink),
    ROW_DEV_NOTUNE("xpu_lora_expand", "lora_expand", "lora",
                   "Intel XPU SYCL LoRA expand residual add",
                   "any M, N, R, S >= 1; preserves base rows", "f32 t, slot, lora_b, scale -> y",
                   XPU_PRIO, cXpuLoraExpand, xpu_rad_lora_expand),
    ROW_DEV_NOTUNE("xpu_lora_expand_mm", "lora_expand_mm", "lora",
                   "Intel XPU SYCL LoRA expand multi-matrix residual add",
                   "any M, N, R, S >= 1; preserves base rows", "f32 t, slot, lora_b, scale -> y",
                   XPU_PRIO, cXpuLoraExpand, xpu_rad_lora_expand_mm),

    /* --- Quantized GEMM --- */
    ROW_DEV_NOTUNE("xpu_gemm_nt_q_i8", "gemm_nt_q", "gemm_q",
                   "Intel XPU SYCL INT8/IQR quantized GEMM",
                   "i8a8 / i8a8h; group >= 32", "i8 a, b, f32 scales -> bf16 y",
                   XPU_PRIO, cXpuGemmQI8, xpu_rad_gemm_nt_q_i8),
    ROW_DEV_NOTUNE("xpu_gemm_nt_q_fp8", "gemm_nt_q", "gemm_q",
                   "Intel XPU SYCL FP8 E4M3 blockwise quantized GEMM",
                   "fp8a8 / fp8a8f32; group >= 32", "fp8/bf16 a, fp8 b, scales -> bf16 y",
                   XPU_PRIO, cXpuGemmQFp8, xpu_rad_gemm_nt_q_fp8),
    ROW_DEV_NOTUNE("xpu_gemm_nt_q_mxfp4", "gemm_nt_q", "gemm_q",
                   "Intel XPU SYCL MXFP4 quantized GEMM",
                   "mxfp4a8; group=32", "fp8/bf16 a, fp4 b, u8 scales -> bf16 y",
                   XPU_PRIO, cXpuGemmQMxfp4, xpu_rad_gemm_nt_q_mxfp4),
    ROW_DEV_NOTUNE("xpu_gemm_nt_q_w4a16", "gemm_nt_q", "gemm_q",
                   "Intel XPU SYCL W4A16 asymmetric quantized GEMM",
                   "w4a16_asym; group=128", "bf16/f16 a, u4 b, packed u32 sz -> bf16 y",
                   XPU_PRIO, cXpuGemmQW4a16, xpu_rad_gemm_nt_q_w4a16, nullptr,
                   xpu_layout_w4_asym, xpu_relayout_w4_asym, nullptr, xpu_unrelayout_w4_asym),
    ROW_DEV_NOTUNE("xpu_gemm_nt_q_w4a8i8", "gemm_nt_q", "gemm_q",
                   "Intel XPU SYCL W4A8I8 asymmetric quantized GEMM",
                   "w4a8i8_asym; group=128", "i8 a, u4 b, packed u32 sz -> bf16 y",
                   XPU_PRIO, cXpuGemmQW4a8i8, xpu_rad_gemm_nt_q_w4a8i8, nullptr,
                   xpu_layout_w4_asym, xpu_relayout_w4_asym, nullptr, xpu_unrelayout_w4_asym),

    /* --- Attention --- */
    ROW_DEV_NOTUNE("xpu_attn_paged_bf16", "attn_paged", "attn",
                   "Intel XPU SYCL paged attention (BF16 KV)",
                   "head_dim <= 512, any GQA/window/block_size", "bf16 Q/KV -> bf16 O",
                   XPU_PRIO, cXpuAttnPagedBf16, xpu_rad_attn_paged_bf16),
    ROW_DEV_NOTUNE("xpu_attn_paged_i8", "attn_paged", "attn",
                   "Intel XPU SYCL paged attention (INT8 KV)",
                   "head_dim <= 512, any GQA/window/block_size", "bf16 Q, i8 KV -> bf16 O",
                   XPU_PRIO, cXpuAttnPagedI8, xpu_rad_attn_paged_i8),
    ROW_DEV_NOTUNE("xpu_attn_paged_fp8", "attn_paged", "attn",
                   "Intel XPU SYCL paged attention (FP8 E4M3 KV)",
                   "head_dim <= 512, any GQA/window/block_size", "bf16 Q, fp8_e4m3 KV -> bf16 O",
                   XPU_PRIO, cXpuAttnPagedFp8, xpu_rad_attn_paged_fp8),
    ROW_DEV_NOTUNE("xpu_attn_paged_qrow_bf16", "attn_paged_qrow", "attn",
                   "Intel XPU SYCL paged attention with pitched Q (BF16 KV)",
                   "head_dim <= 512, any GQA/window/block_size", "bf16 pitched Q, bf16 KV -> bf16 O",
                   XPU_PRIO, cXpuAttnPagedBf16, xpu_rad_attn_paged_bf16),
    ROW_DEV_NOTUNE("xpu_attn_paged_qrow_i8", "attn_paged_qrow", "attn",
                   "Intel XPU SYCL paged attention with pitched Q (INT8 KV)",
                   "head_dim <= 512, any GQA/window/block_size", "bf16 pitched Q, i8 KV -> bf16 O",
                   XPU_PRIO, cXpuAttnPagedI8, xpu_rad_attn_paged_i8),
    ROW_DEV_NOTUNE("xpu_attn_paged_qrow_fp8", "attn_paged_qrow", "attn",
                   "Intel XPU SYCL paged attention with pitched Q (FP8 E4M3 KV)",
                   "head_dim <= 512, any GQA/window/block_size", "bf16 pitched Q, fp8_e4m3 KV -> bf16 O",
                   XPU_PRIO, cXpuAttnPagedFp8, xpu_rad_attn_paged_fp8),
    ROW_DEV_NOTUNE("xpu_attn_paged_sink_bf16", "attn_paged_sink", "attn",
                   "Intel XPU SYCL paged attention with learned sinks (BF16 KV)",
                   "head_dim <= 512, any GQA/window/block_size", "bf16 Q/KV, sinks -> bf16 O",
                   XPU_PRIO, cXpuAttnPagedBf16, xpu_rad_attn_paged_sink_bf16),
    ROW_DEV_NOTUNE("xpu_attn_paged_sink_i8", "attn_paged_sink", "attn",
                   "Intel XPU SYCL paged attention with learned sinks (INT8 KV)",
                   "head_dim <= 512, any GQA/window/block_size", "bf16 Q, i8 KV, sinks -> bf16 O",
                   XPU_PRIO, cXpuAttnPagedI8, xpu_rad_attn_paged_sink_i8),
    ROW_DEV_NOTUNE("xpu_attn_paged_sink_fp8", "attn_paged_sink", "attn",
                   "Intel XPU SYCL paged attention with learned sinks (FP8 E4M3 KV)",
                   "head_dim <= 512, any GQA/window/block_size", "bf16 Q, fp8_e4m3 KV, sinks -> bf16 O",
                   XPU_PRIO, cXpuAttnPagedFp8, xpu_rad_attn_paged_sink_fp8),
    ROW_DEV_NOTUNE("xpu_attn_dense_bf16", "attn_dense", "attn",
                   "Intel XPU SYCL dense attention (BF16)",
                   "head_dim <= 512, causal/non-causal", "bf16 Q/K/V -> bf16 O",
                   XPU_PRIO, cXpuAttnDenseBf16, xpu_rad_attn_dense_bf16),

    /* --- Norms, Elementwise, Activations, Embed, Cast, RoPE, KV Store --- */
    ROW_DEV_NOTUNE("xpu_rmsnorm", "rmsnorm", "norm",
                   "Intel XPU SYCL RMSNorm", "any n >= 1", "bf16/f32 x -> bf16 y",
                   XPU_PRIO, cXpuNormAny, xpu_rad_rmsnorm),
    ROW_DEV_NOTUNE("xpu_add_rmsnorm", "add_rmsnorm", "norm",
                   "Intel XPU SYCL residual add + RMSNorm", "any n >= 1", "bf16 x/a/y, f32/bf16 w",
                   XPU_PRIO, cXpuElemBf16, xpu_rad_add_rmsnorm),
    ROW_DEV_NOTUNE("xpu_norm_add_norm", "norm_add_norm", "norm",
                   "Intel XPU SYCL sandwich post-norm + add + pre-norm", "any n >= 1", "bf16",
                   XPU_PRIO, cXpuElemBf16, xpu_rad_norm_add_norm),
    ROW_DEV_NOTUNE("xpu_layernorm", "layernorm", "norm",
                   "Intel XPU SYCL LayerNorm", "any n >= 1", "bf16/f32",
                   XPU_PRIO, cXpuNormAny, xpu_rad_layernorm),
    ROW_DEV_NOTUNE("xpu_add_bf16", "add", "elem",
                   "Intel XPU SYCL BF16 add (+ optional div)", "any n >= 1", "bf16",
                   XPU_PRIO, cXpuElemBf16, xpu_rad_add),
    ROW_DEV_NOTUNE("xpu_mul_bf16", "mul", "elem",
                   "Intel XPU SYCL BF16 elementwise mul", "any n >= 1", "bf16",
                   XPU_PRIO, cXpuElemBf16, xpu_rad_mul),
    ROW_DEV_NOTUNE("xpu_mul_weight_bf16", "mul_weight", "elem",
                   "Intel XPU SYCL BF16 per-channel/scalar weight mul", "any n >= 1", "bf16",
                   XPU_PRIO, cXpuElemBf16, xpu_rad_mul_weight),
    ROW_DEV_NOTUNE("xpu_scale", "scale", "elem",
                   "Intel XPU SYCL scalar scale", "any n >= 1", "bf16/f16/f32",
                   XPU_PRIO, cXpuElemAny, xpu_rad_scale),
    ROW_DEV_NOTUNE("xpu_silu_mul_bf16", "silu_mul", "elem",
                   "Intel XPU SYCL SiLU gated multiply", "fused [M, 2n] -> [M, n]", "bf16",
                   XPU_PRIO, cXpuElemBf16, xpu_rad_silu_mul),
    ROW_DEV_NOTUNE("xpu_gelu_mul_bf16", "gelu_mul", "elem",
                   "Intel XPU SYCL GELU-tanh gated multiply", "fused [M, 2n] -> [M, n]", "bf16",
                   XPU_PRIO, cXpuElemBf16, xpu_rad_gelu_mul),
    ROW_DEV_NOTUNE("xpu_act_mul_bf16", "act_mul", "elem",
                   "Intel XPU SYCL fused activation multiply", "silu/gelu/gelu_tanh/sigmoid/quick_gelu/relu", "bf16",
                   XPU_PRIO, cXpuActMul, xpu_rad_act_mul),
    ROW_DEV_NOTUNE("xpu_silu", "silu", "elem",
                   "Intel XPU SYCL SiLU", "any n >= 1", "bf16/f16/f32",
                   XPU_PRIO, cXpuElemAny, xpu_rad_silu),
    ROW_DEV_NOTUNE("xpu_gelu", "gelu", "elem",
                   "Intel XPU SYCL exact GELU", "any n >= 1", "bf16/f16/f32",
                   XPU_PRIO, cXpuElemAny, xpu_rad_gelu),
    ROW_DEV_NOTUNE("xpu_gelu_tanh", "gelu_tanh", "elem",
                   "Intel XPU SYCL tanh GELU", "any n >= 1", "bf16/f16/f32",
                   XPU_PRIO, cXpuElemAny, xpu_rad_gelu_tanh),
    ROW_DEV_NOTUNE("xpu_sigmoid", "sigmoid", "elem",
                   "Intel XPU SYCL sigmoid", "any n >= 1", "bf16/f16/f32",
                   XPU_PRIO, cXpuElemAny, xpu_rad_sigmoid),
    ROW_DEV_NOTUNE("xpu_softmax", "softmax", "elem",
                   "Intel XPU SYCL row-wise softmax", "any n >= 1", "bf16/f16/f32",
                   XPU_PRIO, cXpuElemAny, xpu_rad_softmax),
    ROW_DEV_NOTUNE("xpu_cast", "cast", "elem",
                   "Intel XPU SYCL dtype cast", "any n >= 1", "bf16/f16/f32",
                   XPU_PRIO, cXpuCast, xpu_rad_cast),
    ROW_DEV_NOTUNE("xpu_embed_lookup", "embed_lookup", "embed",
                   "Intel XPU SYCL token embedding gather", "any n_embd, n_vocab >= 1", "bf16/f16/f32",
                   XPU_PRIO, cXpuEmbed, xpu_rad_embed_lookup),
    ROW_DEV_NOTUNE("xpu_gather_rows", "gather_rows", "elem",
                   "Intel XPU SYCL vectorized row gather", "bf16/f16/f32/u8/i8", "pool, i32 idx -> packed",
                   XPU_PRIO, cXpuGatherScatter, xpu_rad_gather_rows),
    ROW_DEV_NOTUNE("xpu_scatter_rows", "scatter_rows", "elem",
                   "Intel XPU SYCL vectorized row scatter", "bf16/f16/f32/u8/i8", "packed, i32 idx -> pool",
                   XPU_PRIO, cXpuGatherScatter, xpu_rad_scatter_rows),
    ROW_DEV_NOTUNE("xpu_rope_bf16", "rope", "attn",
                   "Intel XPU SYCL RoPE (neox/gptj)", "any head_dim, even rotary_dim", "bf16",
                   XPU_PRIO, cXpuRope, xpu_rad_rope),
    ROW_DEV_NOTUNE("xpu_rope_table", "rope_table", "attn",
                   "Intel XPU SYCL cos/sin RoPE table builder (with YaRN)", "rot even >= 2", "i32 pos -> f32/bf16/f16 cs",
                   XPU_PRIO, cXpuRopeTable, xpu_rad_rope_table),
    ROW_DEV_NOTUNE("xpu_qk_norm_rope_bf16", "qk_norm_rope", "attn",
                   "Intel XPU SYCL fused QK-RMSNorm + RoPE", "head_dim <= 512, neox/gptj", "bf16",
                   XPU_PRIO, cXpuQkNormRope, xpu_rad_qk_norm_rope),
    ROW_DEV_NOTUNE("xpu_kv_store_bf16", "kv_store", "attn",
                   "Intel XPU SYCL paged KV scatter (BF16)", "any block_size >= 1", "bf16",
                   XPU_PRIO, cXpuKvBf16, xpu_rad_kv_store_bf16),
    ROW_DEV_NOTUNE("xpu_kv_store_i8", "kv_store", "attn",
                   "Intel XPU SYCL paged KV scatter (INT8)", "head_dim <= 512", "bf16 -> i8+f16",
                   XPU_PRIO, cXpuKvI8, xpu_rad_kv_store_i8),
    ROW_DEV_NOTUNE("xpu_kv_store_fp8", "kv_store", "attn",
                   "Intel XPU SYCL paged KV scatter (FP8 E4M3)", "any block_size >= 1", "bf16 -> fp8_e4m3",
                   XPU_PRIO, cXpuKvFp8, xpu_rad_kv_store_fp8),
    ROW_DEV_NOTUNE("xpu_qkv_norm_rope", "qkv_norm_rope", "attn",
                   "Intel XPU SYCL fused Q/K/V per-head RMSNorm + NeoX RoPE (rotary/head ladder)",
                   "head_dim <= 512, separate bf16 q/k/v", "bf16 q/k/v, f32/bf16 gains, i32/f32 pos",
                   XPU_PRIO, cXpuQkvNormRope, xpu_rad_qkv_norm_rope),
    ROW_DEV_NOTUNE("xpu_qkv_norm_rope_kv_store_bf16", "qkv_norm_rope_kv_store", "attn",
                   "Intel XPU SYCL fused Q/K/V RMSNorm + RoPE + BF16 paged KV scatter",
                   "head_dim <= 512, block_size >= 1", "bf16 q/k/v -> bf16 paged KV",
                   XPU_PRIO, cXpuQkvNormRopeKvBf16, xpu_rad_qkv_norm_rope_kv_store),
    ROW_DEV_NOTUNE("xpu_qkv_norm_rope_kv_store_i8", "qkv_norm_rope_kv_store", "attn",
                   "Intel XPU SYCL fused Q/K/V RMSNorm + RoPE + INT8 paged KV scatter",
                   "head_dim <= 512, block_size >= 1", "bf16 q/k/v -> i8 paged KV",
                   XPU_PRIO, cXpuQkvNormRopeKvI8, xpu_rad_qkv_norm_rope_kv_store),
    ROW_DEV_NOTUNE("xpu_qkv_norm_rope_kv_store_fp8", "qkv_norm_rope_kv_store", "attn",
                   "Intel XPU SYCL fused Q/K/V RMSNorm + RoPE + FP8 E4M3 paged KV scatter",
                   "head_dim <= 512, block_size >= 1", "bf16 q/k/v -> fp8_e4m3 paged KV",
                   XPU_PRIO, cXpuQkvNormRopeKvFp8, xpu_rad_qkv_norm_rope_kv_store),
    ROW_DEV_NOTUNE("xpu_logit_softcap", "logit_softcap", "elem",
                   "Intel XPU SYCL final-logit softcap", "cap > 0", "bf16/f16/f32",
                   XPU_PRIO, cXpuElemAny, xpu_rad_logit_softcap),
    ROW_DEV_NOTUNE("xpu_rmsnorm_p", "rmsnorm_p", "norm",
                   "Intel XPU SYCL weightless RMSNorm", "any n >= 1", "bf16/f16/f32",
                   XPU_PRIO, cXpuElemAny, xpu_rad_rmsnorm_p),
    ROW_DEV_NOTUNE("xpu_fill", "fill", "elem",
                   "Intel XPU SYCL constant fill", "any n >= 1", "bf16/f16/f32",
                   XPU_PRIO, cXpuElemAny, xpu_rad_fill),
    ROW_DEV_NOTUNE("xpu_clamp", "clamp", "elem",
                   "Intel XPU SYCL scalar-bound clamp", "any n >= 1", "bf16/f16/f32",
                   XPU_PRIO, cXpuElemAny, xpu_rad_clamp),
    ROW_DEV_NOTUNE("xpu_pool_rows", "pool_rows", "elem",
                   "Intel XPU SYCL k-row mean pooler + multiplier", "any n, k >= 1", "bf16/f16/f32",
                   XPU_PRIO, cXpuElemAny, xpu_rad_pool_rows),
    ROW_DEV_NOTUNE("xpu_table_add", "table_add", "elem",
                   "Intel XPU SYCL broadcast table add", "any n, L >= 1", "bf16/f16/f32",
                   XPU_PRIO, cXpuElemAny, xpu_rad_table_add),
    ROW_DEV_NOTUNE("xpu_kv_len_trim", "kv_len_trim", "misc",
                   "Intel XPU SYCL per-sequence KV length trim", "trim >= 0", "i32 -> i32",
                   XPU_PRIO, cXpuKvLenTrim, xpu_rad_kv_len_trim),
    ROW_DEV_NOTUNE("xpu_expert_scale", "expert_scale", "moe",
                   "Intel XPU SYCL per-expert routing weight scale", "any n_expert, top_k", "i32, bf16 -> bf16",
                   XPU_PRIO, cXpuExpertScale, xpu_rad_expert_scale),
    ROW_DEV_NOTUNE("xpu_ple_gate", "ple_gate", "norm",
                   "Intel XPU SYCL PLE grouped-norm gate", "any n, hc >= 1", "bf16/f16/f32",
                   XPU_PRIO, cXpuPleGate, xpu_rad_ple_gate),
    ROW_DEV_NOTUNE("xpu_join_add_scale", "join_add_scale", "norm",
                   "Intel XPU SYCL Gemma 4 feed-forward join + scale", "any n >= 1", "bf16",
                   XPU_PRIO, cXpuJoinAddScale, xpu_rad_join_add_scale),
    ROW_DEV_NOTUNE("xpu_swiglu_oss", "swiglu_oss", "elem",
                   "Intel XPU SYCL GPT-OSS clamped SwiGLU", "limit > 0, alpha > 0", "bf16/f16/f32",
                   XPU_PRIO, cXpuElemAny, xpu_rad_swiglu_oss),
    ROW_DEV_NOTUNE("xpu_swiglu_clamped", "swiglu_clamped", "elem",
                   "Intel XPU SYCL clamped SwiGLU", "limit > 0", "bf16/f16/f32",
                   XPU_PRIO, cXpuElemAny, xpu_rad_swiglu_clamped),
    ROW_DEV_NOTUNE("xpu_relu2_clamped", "relu2_clamped", "elem",
                   "Intel XPU SYCL clamped ReLU^2", "limit > 0", "bf16/f16/f32",
                   XPU_PRIO, cXpuElemAny, xpu_rad_relu2_clamped),

    /* --- Quantizers --- */
    ROW_DEV_NOTUNE("xpu_quant_act_fp8", "quant_act_fp8", "quant",
                   "Intel XPU SYCL BF16 -> FP8 E4M3 groupwise quantizer", "any n, group >= 1", "bf16 -> fp8, f32",
                   XPU_PRIO, cXpuQuantFp8, xpu_rad_quant_act_fp8),
    ROW_DEV_NOTUNE("xpu_rmsnorm_quant_fp8", "rmsnorm_quant_fp8", "quant",
                   "Intel XPU SYCL fused RMSNorm + FP8 E4M3 quantizer", "any n, group >= 1", "bf16 -> fp8, f32",
                   XPU_PRIO, cXpuQuantFp8, xpu_rad_rmsnorm_quant_fp8),
    ROW_DEV_NOTUNE("xpu_gated_quant_fp8", "gated_quant_fp8", "quant",
                   "Intel XPU SYCL fused gated activation + FP8 E4M3 quantizer", "any n, group >= 1", "bf16 -> fp8, f32",
                   XPU_PRIO, cXpuQuantFp8, xpu_rad_gated_quant_fp8),
    ROW_DEV_NOTUNE("xpu_quant_act_i8", "quant_act_i8", "quant",
                   "Intel XPU SYCL per-row symmetric INT8 activation quantization", "n % 16 == 0", "bf16/f16/f32 -> i8, f32",
                   XPU_PRIO, cXpuQuantI8, xpu_rad_quant_act_i8),
    ROW_DEV_NOTUNE("xpu_quant_act_i8g", "quant_act_i8g", "quant",
                   "Intel XPU SYCL BF16 -> INT8 groupwise quantizer", "group >= 32", "bf16 -> i8, f32",
                   XPU_PRIO, cXpuQuantI8g, xpu_rad_quant_act_i8g),
    ROW_DEV_NOTUNE("xpu_had_quant_act_i8g", "had_quant_act_i8g", "quant",
                   "Intel XPU SYCL FWHT-128 + INT8 groupwise quantizer", "n%128==0, group 128/256", "bf16 -> i8, f32",
                   XPU_PRIO, cXpuHadI8g, xpu_rad_had_quant_act_i8g),
    ROW_DEV_NOTUNE("xpu_rmsnorm_had_quant_i8g", "rmsnorm_had_quant_i8g", "quant",
                   "Intel XPU SYCL fused RMSNorm + FWHT-128 + INT8 quantizer", "n%128==0, group 128/256", "bf16 -> i8, f32",
                   XPU_PRIO, cXpuHadI8g, xpu_rad_rmsnorm_had_quant_i8g),
    ROW_DEV_NOTUNE("xpu_gated_had_quant_i8g", "gated_had_quant_i8g", "quant",
                   "Intel XPU SYCL fused gated activation + FWHT-128 + INT8 quantizer", "n%128==0, group 128/256", "bf16 -> i8, f32",
                   XPU_PRIO, cXpuHadI8g, xpu_rad_gated_had_quant_i8g),

    /* --- MoE --- */
    ROW_DEV_NOTUNE("xpu_moe_gemm_bf16", "moe_gemm", "moe",
                   "Intel XPU SYCL MoE BF16 grouped GEMM", "any M, N, K", "bf16",
                   XPU_PRIO, cXpuMoeBf16, xpu_rad_moe_gemm_bf16),
    ROW_DEV_NOTUNE("xpu_moe_gemm_q_i8", "moe_gemm_q", "moe",
                   "Intel XPU SYCL MoE INT8/IQR grouped GEMM", "i8a8 / i8a8h", "i8 -> bf16",
                   XPU_PRIO, cXpuMoeQI8, xpu_rad_moe_gemm_q_i8),
    ROW_DEV_NOTUNE("xpu_moe_gemm_q_fp8", "moe_gemm_q", "moe",
                   "Intel XPU SYCL MoE FP8 grouped GEMM", "fp8a8 / fp8a8f32", "fp8 -> bf16",
                   XPU_PRIO, cXpuMoeQFp8, xpu_rad_moe_gemm_q_fp8),
    ROW_DEV_NOTUNE("xpu_moe_gemm_q_mxfp4", "moe_gemm_q", "moe",
                   "Intel XPU SYCL MoE MXFP4 grouped GEMM", "mxfp4a8, group=32", "fp4 -> bf16",
                   XPU_PRIO, cXpuMoeQMxfp4, xpu_rad_moe_gemm_q_mxfp4),
    ROW_DEV_NOTUNE("xpu_moe_scatter", "moe_scatter", "moe",
                   "Intel XPU SYCL parallel MoE stable counting-sort scatter", "n_expert <= 512", "i32",
                   XPU_PRIO, cXpuMoeScatter, xpu_rad_moe_scatter),
    ROW_DEV_NOTUNE("xpu_moe_gather", "moe_gather", "moe",
                   "Intel XPU SYCL SIMD16 vectorized MoE weighted gather", "bf16, top_k <= 64", "bf16",
                   XPU_PRIO, cXpuMoeGather, xpu_rad_moe_gather),
    ROW_DEV_NOTUNE("xpu_router_topk", "router_topk", "moe",
                   "Intel XPU SYCL softmax + 2x32-bit sub-group top-k router", "n_expert <= 1024, top_k <= 32", "bf16/f16/f32 -> i32, w",
                   XPU_PRIO, cXpuRouterTopk, xpu_rad_router_topk),
    ROW_DEV_NOTUNE("xpu_router_topk_scatter", "router_topk_scatter", "moe",
                   "Intel XPU SYCL router top-k + parallel expert scatter", "n_expert <= 512, top_k <= 32", "logits -> ids, w, sorted, off, cnt",
                   XPU_PRIO, cXpuRouterTopkScatter, xpu_rad_router_topk_scatter),
    ROW_DEV_NOTUNE("xpu_router_gemm_topk_scatter", "router_gemm_topk_scatter", "moe",
                   "Intel XPU SYCL router GEMM + top-k + parallel expert scatter", "n_expert <= 512, top_k <= 32", "a, w -> logits, ids, w, sorted, off, cnt",
                   XPU_PRIO, cXpuRouterGemmTopkScatter, xpu_rad_router_gemm_topk_scatter),
    ROW_DEV_NOTUNE("xpu_router_sigmoid_topk", "router_sigmoid_topk", "moe",
                   "Intel XPU SYCL sigmoid correction-bias top-k router", "n_expert <= 512, top_k <= 32", "logits, bias -> ids, w",
                   XPU_PRIO, cXpuRouterSigmoid, xpu_rad_router_sigmoid_topk),
    ROW_DEV_NOTUNE("xpu_router_sigmoid_group_topk", "router_sigmoid_group_topk", "moe",
                   "Intel XPU SYCL group-limited sigmoid top-k router", "n_expert <= 512, top_k <= 32", "logits, bias -> ids, w",
                   XPU_PRIO, cXpuRouterSigmoidGrp, xpu_rad_router_sigmoid_group_topk),
    ROW_DEV_NOTUNE("xpu_moe_bias_add", "moe_bias_add", "moe",
                   "Intel XPU SYCL per-expert bias add on sorted MoE rows", "any N, n_expert >= 1", "bf16/f16/f32",
                   XPU_PRIO, cXpuMoeBiasAdd, xpu_rad_moe_bias_add),
    ROW_DEV_NOTUNE("xpu_row_topk", "row_topk", "select",
                   "Intel XPU SYCL exact per-row descending top-R (2x32-bit)", "R <= 64", "bf16/f16/f32 -> i32, f32/bf16",
                   XPU_PRIO, cXpuRowTopk, xpu_rad_row_topk),

    /* --- GDN --- */
    ROW_DEV_NOTUNE("xpu_gdn_conv_prep", "gdn_conv_prep", "gdn",
                   "Intel XPU SYCL GDN prefill conv1d + L2 norm + chunk gate cumsum", "conv_width <= 17", "bf16/f32",
                   XPU_PRIO, cXpuGdnConvPrep, xpu_rad_gdn_conv_prep),
    ROW_DEV_NOTUNE("xpu_gdn_conv_update", "gdn_conv_update", "gdn",
                   "Intel XPU SYCL GDN rolling-window causal depthwise conv1d + SiLU", "conv_width <= 17", "bf16/f32",
                   XPU_PRIO, cXpuGdnConvUpdate, xpu_rad_gdn_conv_update),
    ROW_DEV_NOTUNE("xpu_gdn_gated_rmsnorm", "gdn_gated_rmsnorm", "gdn",
                   "Intel XPU SYCL GDN gated RMSNorm", "act in {silu, sigmoid}", "bf16/f32",
                   XPU_PRIO, cXpuGdnGatedRmsnorm, xpu_rad_gdn_gated_rmsnorm),
    ROW_DEV_NOTUNE("xpu_gdn_kkt_solve", "gdn_kkt_solve", "gdn",
                   "Intel XPU SYCL GDN chunkwise KKT triangular inversion", "head_k=128, chunk=64", "bf16/f32 -> bf16",
                   XPU_PRIO, cXpuGdnKkt, xpu_rad_gdn_kkt_solve),
    ROW_DEV_NOTUNE("xpu_gdn_chunk_scan", "gdn_chunk_scan", "gdn",
                   "Intel XPU SYCL GDN chunkwise parallel state scan", "head_k=128, head_v=128, chunk=64", "bf16/f32/f16",
                   XPU_PRIO, cXpuGdnScan, xpu_rad_gdn_chunk_scan),
    ROW_DEV_NOTUNE("xpu_gdn_recurrent_update", "gdn_recurrent_update", "gdn",
                   "Intel XPU SYCL GDN recurrent update (per_candidate)", "head_k=128, head_v=128", "bf16/f32/f16",
                   XPU_PRIO, cXpuGdnRec, xpu_rad_gdn_recurrent_update),
    ROW_DEV_NOTUNE("xpu_gdn_recurrent_update_anchor", "gdn_recurrent_update", "gdn",
                   "Intel XPU SYCL GDN recurrent update (anchor replay)", "head_k=128, head_v=128", "bf16/f32/f16",
                   XPU_PRIO, cXpuGdnRecAnchor, xpu_rad_gdn_recurrent_update),
    ROW_DEV_NOTUNE("xpu_gdn_conv_recurrent_update", "gdn_conv_recurrent_update", "gdn",
                   "Intel XPU SYCL fused GDN conv1d + recurrent update", "head_k=128, head_v=128, conv_width <= 17", "bf16/f32/f16",
                   XPU_PRIO, cXpuGdnConvRec, xpu_rad_gdn_conv_recurrent_update),

    /* --- GGML Native-Block GGUF Kernels (all 19 formats) --- */
    ROW_DEV_NOTUNE("xpu_gemm_nt_ggml_qk256", "gemm_nt_ggml", "gemm",
                   "Intel XPU SYCL GGUF GEMM (K-quants / I-quants, qk=256)", "bf16, qk=256", "bf16 a, ggml w -> bf16 y",
                   XPU_PRIO, cXpuGgGemm256, xpu_rad_gemm_nt_ggml, nullptr, xpu_ggml_layout, xpu_ggml_relayout, nullptr, xpu_ggml_unrelayout),
    ROW_DEV_NOTUNE("xpu_gemm_nt_ggml_qk32", "gemm_nt_ggml", "gemm",
                   "Intel XPU SYCL GGUF GEMM (Q4_0..Q8_0 / IQ4_NL, qk=32)", "bf16, qk=32", "bf16 a, ggml w -> bf16 y",
                   XPU_PRIO, cXpuGgGemm32, xpu_rad_gemm_nt_ggml, nullptr, xpu_ggml_layout, xpu_ggml_relayout, nullptr, xpu_ggml_unrelayout),
    ROW_DEV_NOTUNE("xpu_logits_gemm_ggml_qk256", "logits_gemm_ggml", "gemm",
                   "Intel XPU SYCL GGUF logits GEMM (qk=256)", "bf16 -> f32, qk=256", "bf16 a, ggml w -> f32 logits",
                   XPU_PRIO, cXpuGgLogits256, xpu_rad_logits_gemm_ggml, nullptr, xpu_ggml_layout, xpu_ggml_relayout, nullptr, xpu_ggml_unrelayout),
    ROW_DEV_NOTUNE("xpu_logits_gemm_ggml_qk32", "logits_gemm_ggml", "gemm",
                   "Intel XPU SYCL GGUF logits GEMM (qk=32)", "bf16 -> f32, qk=32", "bf16 a, ggml w -> f32 logits",
                   XPU_PRIO, cXpuGgLogits32, xpu_rad_logits_gemm_ggml, nullptr, xpu_ggml_layout, xpu_ggml_relayout, nullptr, xpu_ggml_unrelayout),
    ROW_DEV_NOTUNE("xpu_moe_gemm_ggml_qk256", "moe_gemm_ggml", "moe",
                   "Intel XPU SYCL GGUF MoE GEMM (qk=256)", "bf16, qk=256", "bf16 a, ggml w -> bf16 y",
                   XPU_PRIO, cXpuGgMoe256, xpu_rad_moe_gemm_ggml, nullptr, xpu_ggml_layout, xpu_ggml_relayout, nullptr, xpu_ggml_unrelayout),
    ROW_DEV_NOTUNE("xpu_moe_gemm_ggml_qk32", "moe_gemm_ggml", "moe",
                   "Intel XPU SYCL GGUF MoE GEMM (qk=32)", "bf16, qk=32", "bf16 a, ggml w -> bf16 y",
                   XPU_PRIO, cXpuGgMoe32, xpu_rad_moe_gemm_ggml, nullptr, xpu_ggml_layout, xpu_ggml_relayout, nullptr, xpu_ggml_unrelayout),
    ROW_DEV_NOTUNE("xpu_embed_lookup_ggml_qk256", "embed_lookup_ggml", "embed",
                   "Intel XPU SYCL GGUF token embedding gather (qk=256)", "bf16, qk=256", "i32 tok, ggml w -> bf16 x",
                   XPU_PRIO, cXpuGgEmbed256, xpu_rad_embed_lookup_ggml, nullptr, xpu_ggml_layout, xpu_ggml_relayout, nullptr, xpu_ggml_unrelayout),
    ROW_DEV_NOTUNE("xpu_embed_lookup_ggml_qk32", "embed_lookup_ggml", "embed",
                   "Intel XPU SYCL GGUF token embedding gather (qk=32)", "bf16, qk=32", "i32 tok, ggml w -> bf16 x",
                   XPU_PRIO, cXpuGgEmbed32, xpu_rad_embed_lookup_ggml, nullptr, xpu_ggml_layout, xpu_ggml_relayout, nullptr, xpu_ggml_unrelayout),

    /* --- GPU Sampling --- */
    ROW_DEV_NOTUNE("xpu_sample_argmax", "sample_argmax", "sample",
                   "Intel XPU SYCL greedy argmax", "n_vocab >= 1", "f32 -> i32",
                   XPU_PRIO, cXpuSampleVoc, xpu_rad_sample_argmax),
    ROW_DEV_NOTUNE("xpu_sample_temp", "sample_temp", "sample",
                   "Intel XPU SYCL temperature scaling", "n_vocab >= 1", "f32",
                   XPU_PRIO, cXpuSampleVoc, xpu_rad_sample_temp),
    ROW_DEV_NOTUNE("xpu_sample_mask", "sample_mask", "sample",
                   "Intel XPU SYCL grammar bitmask filter", "n_vocab >= 1", "f32, params, u32 mask",
                   XPU_PRIO, cXpuSampleVoc, xpu_rad_sample_mask),
    ROW_DEV_NOTUNE("xpu_sample_penalties", "sample_penalties", "sample",
                   "Intel XPU SYCL repetition/frequency/presence penalties", "n_vocab >= 1", "f32, params, i32 hist",
                   XPU_PRIO, cXpuSampleVoc, xpu_rad_sample_penalties),
    ROW_DEV_NOTUNE("xpu_sample_dry", "sample_dry", "sample",
                   "Intel XPU SYCL DRY repetition penalty", "n_vocab >= 1", "f32, params, i32 hist",
                   XPU_PRIO, cXpuSampleVoc, xpu_rad_sample_dry),
    ROW_DEV_NOTUNE("xpu_sample_ngram_ban", "sample_ngram_ban", "sample",
                   "Intel XPU SYCL sliding-window no-repeat n-gram ban", "n_vocab >= 1", "f32, params, i32 hist, i32 ngram",
                   XPU_PRIO, cXpuSampleVoc, xpu_rad_sample_ngram_ban),
    ROW_DEV_NOTUNE("xpu_sample_logprobs", "sample_logprobs", "sample",
                   "Intel XPU SYCL row max, exp-sum, and top-k logprobs", "k in [1, 64]", "f32 -> f32 [M, 2+2k]",
                   XPU_PRIO, cXpuSampleLogprobs, xpu_rad_sample_logprobs),
    ROW_DEV_NOTUNE("xpu_sample_logit_bias", "sample_logit_bias", "sample",
                   "Intel XPU SYCL per-row single-token additive logit bias", "n_vocab >= 1", "f32/bf16/f16, i32, f32",
                   XPU_PRIO, cXpuSampleVoc, xpu_rad_sample_logit_bias),
    ROW_DEV_NOTUNE("xpu_sample_topk", "sample_topk", "sample",
                   "Intel XPU SYCL descending tie-broken top-k", "n_vocab >= 1", "f32 -> i32, f32",
                   XPU_PRIO, cXpuSampleVoc, xpu_rad_sample_topk),
    ROW_DEV_NOTUNE("xpu_sample_topp", "sample_topp", "sample",
                   "Intel XPU SYCL nucleus top-p filter", "n_cand <= 4096", "i32, f32",
                   XPU_PRIO, cXpuSampleCand, xpu_rad_sample_topp),
    ROW_DEV_NOTUNE("xpu_sample_minp", "sample_minp", "sample",
                   "Intel XPU SYCL min-p filter", "n_cand <= 4096", "i32, f32",
                   XPU_PRIO, cXpuSampleCand, xpu_rad_sample_minp),
    ROW_DEV_NOTUNE("xpu_sample_typical", "sample_typical", "sample",
                   "Intel XPU SYCL locally-typical filter", "n_cand <= 4096", "i32, f32",
                   XPU_PRIO, cXpuSampleCand, xpu_rad_sample_typical),
    ROW_DEV_NOTUNE("xpu_sample_xtc", "sample_xtc", "sample",
                   "Intel XPU SYCL exclude-top-choices (XTC) filter", "n_cand <= 4096", "i32, f32",
                   XPU_PRIO, cXpuSampleCand, xpu_rad_sample_xtc),
    ROW_DEV_NOTUNE("xpu_sample_pick", "sample_pick", "sample",
                   "Intel XPU SYCL splitmix64 inverse-CDF draw", "n_cand <= 4096", "i32, f32 -> i32",
                   XPU_PRIO, cXpuSampleCand, xpu_rad_sample_pick),

    /* --- Multi-GPU Collectives --- */
    ROW_DEV_NOTUNE("xpu_all_reduce", "all_reduce", "comm",
                   "Intel XPU SYCL multi-GPU exact all-reduce (USM P2P / coherent host)", "world_size 2..8", "bf16/f16/f32",
                   XPU_PRIO, cXpuAllReduce, xpu_rad_all_reduce),
    ROW_DEV_NOTUNE("xpu_all_gather", "all_gather", "comm",
                   "Intel XPU SYCL multi-GPU all-gather (flat & row-interleaved)", "world_size 2..8", "bf16/f16/f32/i32/u32",
                   XPU_PRIO, cXpuAllGather, xpu_rad_all_gather),
    ROW_DEV_NOTUNE("xpu_ar_rmsnorm", "ar_rmsnorm", "comm",
                   "Intel XPU SYCL fused all-reduce + optional residual + RMSNorm", "world_size 2..8", "bf16",
                   XPU_PRIO, cXpuArNorm, xpu_rad_ar_rmsnorm),
    ROW_DEV_NOTUNE("xpu_ar_rmsnorm_quant_fp8", "ar_rmsnorm_quant_fp8", "comm",
                   "Intel XPU SYCL fused all-reduce + RMSNorm + FP8 E4M3 quantizer", "world_size 2..8", "bf16 -> fp8, f32",
                   XPU_PRIO, cXpuArNormFp8, xpu_rad_ar_rmsnorm_quant_fp8),
    ROW_DEV_NOTUNE("xpu_ar_rmsnorm_had_quant_i8g", "ar_rmsnorm_had_quant_i8g", "comm",
                   "Intel XPU SYCL fused all-reduce + RMSNorm + FWHT-128 + INT8 quantizer", "world_size 2..8, n%128==0", "bf16 -> i8, f32",
                   XPU_PRIO, cXpuArNormHadI8, xpu_rad_ar_rmsnorm_had_quant_i8g),
};

/* ================================================================== ABI-52 exports */

static const RadKernelSchemaSubset& xpu_schemas() {
    static const RadKernelSchemaSubset s =
        rad_build_kernel_schema_subset(kKernels, NELEM(kKernels));
    return s;
}

static const RadPluginInfo kInfo = {
    RAD_PLUGIN_KERNEL,
    "libxpu",
    "0.1.0",
    "Intel XPU (SYCL / Level Zero / oneMKL) kernel library for Gen12+ iGPU, Arc, Battlemage, and Max GPUs",
    XPU_BUILD_TARGETS,
};

extern "C" uint32_t rad_plugin_abi_version(void) { return RAD_ABI_VERSION; }
RAD_PLUGIN_ABI_LAYOUT_EXPORT
extern "C" const RadPluginInfo* rad_plugin_info(void) { return &kInfo; }
extern "C" int rad_plugin_uses_generic(void) { return 0; }

extern "C" int rad_kernel_schema_count(void) { return xpu_schemas().count; }
extern "C" const RadOpSchema* rad_kernel_schema_at(int i) {
    const auto& s = xpu_schemas();
    return (i >= 0 && i < s.count) ? s.items[i] : nullptr;
}

extern "C" int rad_kernel_count(void) { return (int)NELEM(kKernels); }
extern "C" const RadKernelInfo* rad_kernel_at(int i) {
    return (i >= 0 && i < (int)NELEM(kKernels)) ? &kKernels[i] : nullptr;
}

extern "C" int rad_plugin_open(void) {
    return xpu_has_gpu_device() ? RAD_OK : RAD_E_UNSUPPORTED;
}

extern "C" void rad_plugin_close(void) {}
extern "C" int rad_kernel_collective(int i) {
    return (i >= 0 && i < (int)NELEM(kKernels) && kKernels[i].family &&
            std::strcmp(kKernels[i].family, "comm") == 0)
               ? 1
               : 0;
}
extern "C" int rad_kernel_concurrent(int) { return 1; }
