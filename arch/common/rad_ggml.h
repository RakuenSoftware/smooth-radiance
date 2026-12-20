/* rad_ggml.h -- which GGUF block type a stored weight is, for a plugin that serves llama.cpp's own
 * blocks (gemm_nt_ggml, moe_gemm_ggml; docs/OPS.md).
 *
 * A GGUF tensor is imported as the affine planes of its type (libquant/lq_ggml_planes.h), so the
 * only thing a plugin sees is that encoding (rad_weight_encoding). ggml_type_of names the type back
 * by comparing it with libquant's one definition of each type's encoding, compiled into the plugin
 * from its sources the way libref compiles them (nothing is linked, so abi/ stays the whole
 * contract). Each type's encoding is its own (checkpoint_test: ggml_encodings_are_distinct), so
 * the answer is unambiguous. A plugin built without those sources (RAD_ARCH_HAVE_GGML unset)
 * names no type, and serves such a weight however it served it before.
 */
#pragma once
#include "rad_builder.h"
#include "rad_encoding.h"

#include <cstdio>
#include <cstring>
#include <initializer_list>

#ifdef RAD_ARCH_HAVE_GGML
#include "lq_ggml_planes.h"
#endif

namespace rad::arch {

/* llama.cpp's spelling of the GGUF type whose encoding `e` is exactly ("iq1_s", "q6_K"), the
 * spelling the ggml ops' `type` parameter takes, and in `block` the values one of its blocks
 * covers along K; null for any other encoding. Only types whose native blocks the loader can
 * rebuild from the planes (pack_of) are named. */
inline const char* ggml_type_of(const RadEncoding& e, int64_t* block = nullptr) {
#ifdef RAD_ARCH_HAVE_GGML
    for (uint32_t t = 0; t < 64; ++t) {
        const lq::ggml::PlaneKind* k = lq::ggml::plane_kind(t);
        if (!k || !lq::ggml::pack_of(t)) continue;
        const RadEncoding want = lq::ggml::encoding_of(k->type);
        if (rad_enc_equal(&e, &want)) {
            if (block) *block = k->block;
            return k->name;
        }
    }
#endif
    (void)e;
    (void)block;
    return nullptr;
}

/* The dtype a weight stored as `e`'s planes is declared at: its codes plane's
 * (rad_builder.h: RadWeightDecl, several planes selected). */
inline uint32_t ggml_codes_dtype(const RadEncoding& e) {
    const RadEncPlane* p = rad_enc_plane(&e, "codes");
    return p ? p->dtype : (uint32_t)RAD_DT_INVALID;
}

/* Declare a weight that may be stored in llama.cpp's GGUF blocks: if its checkpoint encoding is a
 * supported GGML block type, declares it with all its planes (d.planes = nullptr) at the codes
 * dtype and returns the GGML type string in `*ggml_type_out`; otherwise falls back to
 * `fallback_dtype` and sets `*ggml_type_out = nullptr`. */
inline rad_weight decl_w_ggml_or(RadBuilder* b, const char* name, uint32_t fallback_dtype,
                                 std::initializer_list<int64_t> shape, int access, int shard,
                                 RadWeightGroup group, const char** ggml_type_out) {
    if (ggml_type_out) *ggml_type_out = nullptr;
    uint32_t dtype = fallback_dtype;
    RadEncoding enc{};
    if (rad_weight_encoding(b, name, &enc, nullptr, nullptr) == RAD_OK) {
        if (const char* ty = ggml_type_of(enc)) {
            if (ggml_type_out) *ggml_type_out = ty;
            dtype = ggml_codes_dtype(enc);
        }
    }
    RadWeightDecl d{};
    d.dtype = dtype;
    d.rank = (uint32_t)shape.size();
    int idx = 0;
    for (int64_t s : shape) d.shape[idx++] = s;
    d.access = access;
    d.shard = shard;
    d.group = group;
    return rad_decl_weight(b, name, &d);
}

/* Probe whether two or more source checkpoint tensors (e.g. gate and up, or q/k/v) are stored in
 * different GGUF block types (common in dynamic GGUF quants like Q4_K_XL). Registers temporary
 * probe names only when needed and never fails on missing sources. */
inline bool ggml_pieces_mixed(RadBuilder* b, const char* probe_prefix,
                              std::initializer_list<const char*> srcs) {
#ifdef RAD_ARCH_HAVE_GGML
    const char* first_ty = nullptr;
    bool saw_non_ggml = false;
    int idx = 0;
    for (const char* src : srcs) {
        if (!src || !src[0]) continue;
        char pname[192];
        std::snprintf(pname, sizeof pname, "%s.__ggprobe%d", probe_prefix, idx++);
        RadNameMap m{};
        m.declared = pname;
        m.mode = RAD_MAP_COPY;
        m.n_src = 1;
        m.src[0] = src;
        for (int k = 0; k < 8; ++k) m.src_index[k] = -1;
        if (rad_decl_name_map(b, &m) != RAD_OK) continue;
        RadEncoding enc{};
        if (rad_weight_encoding(b, pname, &enc, nullptr, nullptr) != RAD_OK) continue;
        const char* ty = ggml_type_of(enc);
        if (ty) {
            if (saw_non_ggml) return true;
            if (!first_ty) first_ty = ty;
            else if (std::strcmp(first_ty, ty) != 0) return true;
        } else {
            if (first_ty) return true;
            saw_non_ggml = true;
        }
    }
#else
    (void)b; (void)probe_prefix; (void)srcs;
#endif
    return false;
}

/* Declare an embedding lookup op, choosing `embed_lookup_ggml` when `ggml_type` is non-null
 * and plain `embed_lookup` otherwise. `mult` is passed only when != 1.0 (Gemma3/Gemma4). */
inline rad_op decl_embed_ggml_or(RadBuilder* b, int64_t max_tok, int64_t n_embd, int64_t n_vocab,
                                 int64_t vocab_off, const char* dtype, rad_weight w_tok,
                                 const char* ggml_type, rad_buf b_out, double mult = 1.0) {
    RadParam p[7];
    int np = 0;
    p[np++] = RAD_RANGE("M", 1, max_tok);
    p[np++] = RAD_INT("n_embd", n_embd);
    p[np++] = RAD_INT("n_vocab", n_vocab);
    if (ggml_type) p[np++] = RAD_STR("type", ggml_type);
    p[np++] = RAD_STR("dtype", dtype);
    p[np++] = RAD_INT("vocab_offset", vocab_off);
    if (mult != 1.0) p[np++] = RAD_F64("mult", mult);
    const rad_weight ws[1] = { w_tok };
    const rad_op op = rad_decl_op(b, ggml_type ? "embed_lookup_ggml" : "embed_lookup", p, np, ws, 1);
    if (op) rad_op_writes(b, op, &b_out, 1);
    return op;
}

/* Declare a logits head op, choosing `logits_gemm_ggml` when `ggml_type` is non-null and plain
 * `logits_gemm` otherwise. */
inline rad_op decl_logits_ggml_or(RadBuilder* b, int64_t max_rows, int64_t n_vocab, int64_t n_embd,
                                  const char* dtype, rad_weight w_head, const char* ggml_type,
                                  rad_buf b_in, rad_buf b_out) {
    RadParam p[5];
    int np = 0;
    p[np++] = RAD_RANGE("M", 1, max_rows);
    p[np++] = RAD_INT("n_vocab", n_vocab);
    p[np++] = RAD_INT("n_embd", n_embd);
    if (ggml_type) p[np++] = RAD_STR("type", ggml_type);
    p[np++] = RAD_STR("dtype", dtype);
    const rad_weight ws[1] = { w_head };
    const rad_op op = rad_decl_op(b, ggml_type ? "logits_gemm_ggml" : "logits_gemm", p, np, ws, 1);
    if (op) {
        rad_op_reads(b, op, &b_in, 1);
        rad_op_writes(b, op, &b_out, 1);
    }
    return op;
}

}  // namespace rad::arch
