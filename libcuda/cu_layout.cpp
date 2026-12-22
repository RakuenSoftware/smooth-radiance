// SPDX-License-Identifier: Apache-2.0
/* cu_layout.cpp -- host weight layout / relayout / unrelayout hooks for libcuda.
 *
 * Uses the same canonical on-device representations as libr4d/libr2d so containers and tooling
 * (rad-kbench, oracle) work identically across AMD and NVIDIA plugins:
 *   - IQ8R (i8a8h, group=256): joins two-level u8 * bf16 scales into one bf16 scale per (row, 256).
 *   - int8 lm_head (r4d.i8lm.r128): packs each row's codes [K] + bf16 scales [K/128], 16B aligned.
 */
#include "cu_args.h"
#include "cu_plugin.h"

#include <cstring>

namespace {

enum { kIQ8RGroup = 256 };

bool iq8r_enc(const RadEncoding* e, long long group) {
    if (!e || group != kIQ8RGroup) return false;
    if (!rad_enc_is(e, "affine") || std::strncmp(e->transform, "fwht128", RAD_ENC_STR) != 0)
        return false;
    if (e->n_planes < 2 || e->n_planes > 3) return false;
    if (e->plane[0].dtype != RAD_I8 || e->plane[0].kind != RAD_PLANE_TILED ||
        e->plane[0].block[0] != 1 || e->plane[0].block[1] != 1)
        return false;
    const int s1 = rad_enc_find(e, "scale");
    const int s2 = rad_enc_find(e, "scale.1");
    if (s1 < 0) return false;
    const RadEncPlane& p1 = e->plane[s1];
    if (p1.kind != RAD_PLANE_TILED || p1.block[0] != 1 || p1.block[1] != kIQ8RGroup) return false;
    if (s2 < 0) return p1.dtype == RAD_BF16 && e->n_planes == 2;
    const RadEncPlane& p2 = e->plane[s2];
    return p1.dtype == RAD_U8 && p2.kind == RAD_PLANE_TILED && p2.dtype == RAD_BF16 &&
           p2.block[0] == 1 && p2.block[1] == 0;
}

bool iq8r_geom(const RadParam* p, int n_p, long long* N, long long* K, long long* ng) {
    const long long n = rad_param_getdim(p, n_p, "N", 0);
    const long long k = rad_param_getdim(p, n_p, "K", 0);
    if (n <= 0 || k <= 0 || k % kIQ8RGroup) return false;
    if (rad_param_getdim(p, n_p, "group", kIQ8RGroup) != kIQ8RGroup) return false;
    *N = n;
    *K = k;
    *ng = k / kIQ8RGroup;
    return true;
}

bool plane_dims(const RadTensor& t, long long rows, long long cols) {
    return t.rank >= 2 && t.shape[0] >= rows && t.shape[1] >= cols;
}

/* ---- int8 lm_head ---- */
struct HeadGeom {
    long long NV = 0, K = 0;
};

bool head_roles(const RadEncoding* enc, const int* sel, int n, int* codes, int* scale) {
    if (!enc || !sel || n != 2) return false;
    for (int i = 0; i < 2; ++i)
        if (sel[i] < 0 || sel[i] >= enc->n_planes) return false;
    *codes = rad_enc_find(enc, "codes");
    *scale = rad_enc_find(enc, "scale");
    return *codes >= 0 && *scale >= 0 && sel[0] == *codes && sel[1] == *scale;
}

int head_geom(const RadParam* p, int n_p, int operand, const RadEncoding* enc, const int* sel,
              const RadTensor* planes, int n, HeadGeom* g) {
    if (!p || !g) return RAD_E_INVAL;
    if (operand != 1) return RAD_E_UNSUPPORTED;
    g->NV = rad_param_geti(p, n_p, "n_vocab", 0);
    g->K  = rad_param_geti(p, n_p, "n_embd", 0);
    if (g->NV <= 0 || g->K <= 0 || g->K % cu_lm::kScaleGroup) return RAD_E_SHAPE;

    int c = -1, s = -1;
    if (!head_roles(enc, sel, n, &c, &s)) return RAD_E_DTYPE;
    if (!rad_enc_is(enc, "affine") || enc->transform[0] || enc->n_planes != 2)
        return RAD_E_DTYPE;
    const RadEncPlane& cp = enc->plane[c];
    const RadEncPlane& sp = enc->plane[s];
    if (cp.dtype != RAD_I8 || cp.kind != RAD_PLANE_TILED || cp.block[0] != 1 ||
        cp.block[1] != 1 || sp.dtype != RAD_BF16 || sp.kind != RAD_PLANE_TILED ||
        sp.block[0] != 1 || sp.block[1] != cu_lm::kScaleGroup)
        return RAD_E_DTYPE;

    if (!planes) return RAD_E_INVAL;
    for (int k = 0; k < 2; ++k) {
        const long long want_cols = k == 0 ? g->K : g->K / cu_lm::kScaleGroup;
        if (planes[k].rank != 2 || planes[k].shape[0] != g->NV ||
            planes[k].shape[1] != want_cols)
            return RAD_E_SHAPE;
    }
    return RAD_OK;
}

}  // namespace

extern "C" int cu_layout_iq8r(const RadParam* p, int n_p, int operand,
                              const RadEncoding* enc, const int* sel, const RadTensor* pl,
                              int n_planes, RadLayout* out) {
    if (!out || !pl) return RAD_E_INVAL;
    if (operand != 2 && operand != 3) return RAD_E_UNSUPPORTED;
    long long N = 0, K = 0, ng = 0;
    if (!iq8r_geom(p, n_p, &N, &K, &ng)) return RAD_E_SHAPE;
    if (!iq8r_enc(enc, kIQ8RGroup)) return RAD_E_DTYPE;

    if (operand == 2) {
        if (n_planes != 1 || std::strcmp(enc->plane[sel[0]].role, "codes") != 0)
            return RAD_E_SHAPE;
        if (!plane_dims(pl[0], N, K)) return RAD_E_SHAPE;
        return RAD_E_UNSUPPORTED;
    }

    std::memset(out, 0, sizeof(*out));
    if (n_planes == 1) {
        if (std::strcmp(enc->plane[sel[0]].role, "scale") != 0) return RAD_E_SHAPE;
        if (enc->plane[sel[0]].dtype != RAD_BF16) return RAD_E_DTYPE;
        if (!plane_dims(pl[0], N, ng)) return RAD_E_SHAPE;
        return RAD_E_UNSUPPORTED;
    }
    if (n_planes != 2) return RAD_E_SHAPE;
    if (std::strcmp(enc->plane[sel[0]].role, "scale") != 0 ||
        std::strcmp(enc->plane[sel[1]].role, "scale.1") != 0)
        return RAD_E_SHAPE;
    if (enc->plane[sel[0]].dtype != RAD_U8 || enc->plane[sel[1]].dtype != RAD_BF16)
        return RAD_E_DTYPE;
    if (!plane_dims(pl[0], N, ng) || !plane_dims(pl[1], N, 1)) return RAD_E_SHAPE;

    out->tag      = "cu.iq8r.s.bf16";
    out->dtype    = RAD_BF16;
    out->rank     = 2;
    out->shape[0] = N;
    out->shape[1] = ng;
    out->align    = 2;
    out->bytes    = N * ng * 2;
    return RAD_OK;
}

extern "C" int cu_relayout_iq8r(const RadParam* p, int n_p, int operand,
                                const RadEncoding* enc, const int* sel, const RadTensor* pl,
                                int n_planes, void* dst, int64_t dst_bytes) {
    RadLayout L{};
    const int rc = cu_layout_iq8r(p, n_p, operand, enc, sel, pl, n_planes, &L);
    if (rc == RAD_E_UNSUPPORTED) return RAD_E_UNSUPPORTED;
    if (rc != RAD_OK) return rc;
    if (!dst || dst_bytes != L.bytes || !pl[0].data || !pl[1].data) return RAD_E_SHAPE;
    const long long nr = L.shape[0], ng = L.shape[1];
    const long long s1_rs = pl[0].rank >= 2 ? pl[0].stride[0] : ng;
    uint16_t* d = (uint16_t*)dst;
    for (long long r = 0; r < nr; ++r) {
        const uint8_t* s1 = (const uint8_t*)pl[0].data + r * s1_rs;
        const float s2 = rad_load_f32(pl[1].data, RAD_BF16,
                                      (pl[1].rank >= 2 ? r * pl[1].stride[0] : r));
        for (long long kb = 0; kb < ng; ++kb)
            rad_store_f32(d, RAD_BF16, r * ng + kb, (float)s1[kb] * s2);
    }
    return RAD_OK;
}

extern "C" int cu_layout_i8_head(const RadParam* p, int n_p, int operand,
                                 const RadEncoding* enc, const int* sel, const RadTensor* planes,
                                 int n, RadLayout* out) {
    HeadGeom g;
    const int rc = head_geom(p, n_p, operand, enc, sel, planes, n, &g);
    if (rc != RAD_OK) return rc;
    const long long stride = cu_lm::row_bytes(g.K);
    std::memset(out, 0, sizeof *out);
    out->tag      = "r4d.i8lm.r128";
    out->dtype    = RAD_I8;
    out->rank     = 2;
    out->shape[0] = g.NV;
    out->shape[1] = stride;
    out->align    = 16;
    out->bytes    = g.NV * stride;
    return RAD_OK;
}

extern "C" int cu_relayout_i8_head(const RadParam* p, int n_p, int operand,
                                   const RadEncoding* enc, const int* sel,
                                   const RadTensor* planes, int n, void* dst, int64_t dst_bytes) {
    HeadGeom g;
    const int rc = head_geom(p, n_p, operand, enc, sel, planes, n, &g);
    if (rc != RAD_OK) return rc;
    if (!dst || !planes[0].data || !planes[1].data) return RAD_E_INVAL;
    const long long stride = cu_lm::row_bytes(g.K);
    const long long used   = cu_lm::row_used(g.K);
    if (dst_bytes < g.NV * stride) return RAD_E_SHAPE;
    const int64_t sk = g.K / cu_lm::kScaleGroup;
    const uint8_t* codes = (const uint8_t*)planes[0].data;
    const uint16_t* sc   = (const uint16_t*)planes[1].data;
    uint8_t* d = (uint8_t*)dst;
    for (long long r = 0; r < g.NV; ++r) {
        uint8_t* row = d + r * stride;
        std::memcpy(row, codes + r * g.K, (size_t)g.K);
        std::memcpy(row + g.K, sc + r * sk, (size_t)(2 * sk));
        if (stride > used) std::memset(row + used, 0, (size_t)(stride - used));
    }
    if (dst_bytes > g.NV * stride)
        std::memset(d + g.NV * stride, 0, (size_t)(dst_bytes - g.NV * stride));
    return RAD_OK;
}

extern "C" int cu_unrelayout_i8_head(const RadParam* p, int n_p, int operand,
                                     const RadEncoding* enc, const int* sel, const void* src,
                                     int64_t src_bytes, const RadTensor* planes, int n) {
    HeadGeom g;
    const int rc = head_geom(p, n_p, operand, enc, sel, planes, n, &g);
    if (rc != RAD_OK) return rc;
    if (!src || src_bytes < g.NV * cu_lm::row_bytes(g.K) || !planes[0].data || !planes[1].data)
        return RAD_E_SHAPE;
    const long long stride = cu_lm::row_bytes(g.K);
    const int64_t sk = g.K / cu_lm::kScaleGroup;
    const uint8_t* s = (const uint8_t*)src;
    uint8_t* codes = (uint8_t*)planes[0].data;
    uint16_t* sc   = (uint16_t*)planes[1].data;
    for (long long r = 0; r < g.NV; ++r) {
        std::memcpy(codes + r * g.K, s + r * stride, (size_t)g.K);
        std::memcpy(sc + r * sk, s + r * stride + g.K, (size_t)(2 * sk));
    }
    return RAD_OK;
}

/* ---- w4a16_asym / w4a8i8_asym (packed u4 codes + packed uint32 [scale_f16 | zero_u16<<16]) ---- */
namespace {

bool w4_asym_geom(const RadParam* p, int n_p, long long* N, long long* K, long long* ng) {
    const long long n = rad_param_getdim(p, n_p, "N", 0);
    const long long k = rad_param_getdim(p, n_p, "K", 0);
    const long long g = rad_param_getdim(p, n_p, "group", 128);
    if (n <= 0 || k <= 0 || g != 128 || (k % g) != 0) return false;
    *N = n;
    *K = k;
    *ng = k / g;
    return true;
}

bool w4_asym_enc(const RadEncoding* e) {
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

extern "C" int cu_layout_w4_asym(const RadParam* p, int n_p, int operand,
                                 const RadEncoding* enc, const int* sel, const RadTensor* pl,
                                 int n_planes, RadLayout* out) {
    if (!out || !pl) return RAD_E_INVAL;
    if (operand != 2 && operand != 3) return RAD_E_UNSUPPORTED;
    long long N = 0, K = 0, ng = 0;
    if (!w4_asym_geom(p, n_p, &N, &K, &ng)) return RAD_E_SHAPE;
    if (!w4_asym_enc(enc)) return RAD_E_DTYPE;

    if (operand == 2) {
        if (n_planes != 1 || std::strcmp(enc->plane[sel[0]].role, "codes") != 0)
            return RAD_E_SHAPE;
        if (!plane_dims(pl[0], N, K)) return RAD_E_SHAPE;
        return RAD_E_UNSUPPORTED; /* keep canonical packed u4 [N, K/2] */
    }

    if (n_planes != 2) return RAD_E_SHAPE;
    if (std::strcmp(enc->plane[sel[0]].role, "scale") != 0 ||
        std::strcmp(enc->plane[sel[1]].role, "zero") != 0)
        return RAD_E_SHAPE;
    const uint32_t zdt = enc->plane[sel[1]].dtype;
    if (enc->plane[sel[0]].dtype != RAD_F16 || (zdt != RAD_U4 && zdt != RAD_U8))
        return RAD_E_DTYPE;
    if (!plane_dims(pl[0], N, ng) || !plane_dims(pl[1], N, ng)) return RAD_E_SHAPE;

    std::memset(out, 0, sizeof(*out));
    out->tag      = "cu.w4asym.sz.u32";
    out->dtype    = RAD_U32;
    out->rank     = 2;
    out->shape[0] = N;
    out->shape[1] = ng;
    out->align    = 4;
    out->bytes    = N * ng * 4;
    return RAD_OK;
}

extern "C" int cu_relayout_w4_asym(const RadParam* p, int n_p, int operand,
                                   const RadEncoding* enc, const int* sel, const RadTensor* pl,
                                   int n_planes, void* dst, int64_t dst_bytes) {
    RadLayout L{};
    const int rc = cu_layout_w4_asym(p, n_p, operand, enc, sel, pl, n_planes, &L);
    if (rc == RAD_E_UNSUPPORTED) return RAD_E_UNSUPPORTED;
    if (rc != RAD_OK) return rc;
    if (!dst || dst_bytes != L.bytes || !pl[0].data || !pl[1].data) return RAD_E_SHAPE;

    const long long N = L.shape[0], ng = L.shape[1];
    const long long s_rs = pl[0].rank >= 2 ? pl[0].stride[0] : ng;
    const uint32_t zdt = enc->plane[sel[1]].dtype;
    const int64_t z_cols = pl[1].rank >= 2 ? pl[1].shape[1] : ng;
    const int64_t z_rb = rad_enc_row_bytes(zdt, z_cols);
    const uint16_t* sp = (const uint16_t*)pl[0].data;
    const uint8_t* zp  = (const uint8_t*)pl[1].data;
    uint32_t* d = (uint32_t*)dst;

    for (long long r = 0; r < N; ++r) {
        const uint16_t* srow = sp + r * s_rs;
        const uint8_t*  zrow = zp + r * z_rb;
        for (long long g = 0; g < ng; ++g) {
            const uint16_t sc_bits = srow[g];
            const uint16_t zv = zdt == RAD_U8 ? (uint16_t)zrow[g]
                                              : (uint16_t)rad_load_bits(zrow, 4, g);
            d[r * ng + g] = (uint32_t)sc_bits | ((uint32_t)zv << 16);
        }
    }
    return RAD_OK;
}

extern "C" int cu_unrelayout_w4_asym(const RadParam* p, int n_p, int operand,
                                     const RadEncoding* enc, const int* sel, const void* src,
                                     int64_t src_bytes, const RadTensor* pl, int n_planes) {
    RadLayout L{};
    const int rc = cu_layout_w4_asym(p, n_p, operand, enc, sel, pl, n_planes, &L);
    if (rc == RAD_E_UNSUPPORTED) return RAD_E_UNSUPPORTED;
    if (rc != RAD_OK) return rc;
    if (!src || src_bytes != L.bytes || !pl[0].data || !pl[1].data) return RAD_E_SHAPE;

    const long long N = L.shape[0], ng = L.shape[1];
    const long long s_rs = pl[0].rank >= 2 ? pl[0].stride[0] : ng;
    const uint32_t zdt = enc->plane[sel[1]].dtype;
    const int64_t z_cols = pl[1].rank >= 2 ? pl[1].shape[1] : ng;
    const int64_t z_rb = rad_enc_row_bytes(zdt, z_cols);
    uint16_t* sp = (uint16_t*)pl[0].data;
    uint8_t*  zp = (uint8_t*)pl[1].data;
    const uint32_t* s = (const uint32_t*)src;

    for (long long r = 0; r < N; ++r) {
        uint16_t* srow = sp + r * s_rs;
        uint8_t*  zrow = zp + r * z_rb;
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
