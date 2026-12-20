/* gen_ggml_shapes.inc -- operand shape hooks for libgeneric's GGML ops (all 19 GGUF types).
 * Included at the end of libgeneric/gen_shapes.cpp. */
#if defined(GEN_HAVE_GGML)

namespace {
int64_t gen_ggml_block(const RadParam* p, int n_p) {
    const char* s = rad_param_gets(p, n_p, "type", nullptr);
    if (!s) return 0;
    if (!std::strcmp(s, "q4_0") || !std::strcmp(s, "q4_1") || !std::strcmp(s, "q5_0") ||
        !std::strcmp(s, "q5_1") || !std::strcmp(s, "q8_0") || !std::strcmp(s, "iq4_nl"))
        return 32;
    if (!std::strcmp(s, "q2_K") || !std::strcmp(s, "q3_K") || !std::strcmp(s, "q4_K") ||
        !std::strcmp(s, "q5_K") || !std::strcmp(s, "q6_K") || !std::strcmp(s, "iq4_xs") ||
        !std::strcmp(s, "iq2_xxs") || !std::strcmp(s, "iq2_xs") || !std::strcmp(s, "iq2_s") ||
        !std::strcmp(s, "iq3_xxs") || !std::strcmp(s, "iq3_s") || !std::strcmp(s, "iq1_s") ||
        !std::strcmp(s, "iq1_m"))
        return 256;
    return 0;
}
}  // namespace

extern "C" int gen_shape_gemm_nt_ggml(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const int64_t blk = gen_ggml_block(p, n_p);
    const int64_t M = PI("M"), N = PI("N"), K = PI("K");
    if (blk <= 0 || M <= 0 || N <= 0 || K <= 0 || K % blk) return RAD_E_UNSUPPORTED;
    const uint32_t D = DT("dtype");
    GEN_RET(opd(D, M, K), opd(kF32, N, K), opd(D, M, N));
}

extern "C" int gen_shape_moe_gemm_ggml(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const int64_t blk = gen_ggml_block(p, n_p);
    const int64_t M = PI("M"), N = PI("N"), K = PI("K");
    const int64_t ne = PI("n_expert"), k = PI("top_k");
    if (blk <= 0 || M <= 0 || N <= 0 || K <= 0 || K % blk || ne <= 0 || k <= 0)
        return RAD_E_UNSUPPORTED;
    const char* ord = rad_param_gets(p, n_p, "a_order", nullptr);
    const int64_t AR = (ord && !std::strcmp(ord, "sorted")) ? M * k : M;
    const uint32_t D = DT("dtype");
    GEN_RET(opd(D, AR, K), opd(kF32, ne, N, K),
            opd_idx(M * k, 0, M * k, -1, (uint32_t)RAD_OPD_F_IDX_UNIQUE),
            opd_idx(ne + 1, 0, M * k + 1, -1, (uint32_t)RAD_OPD_F_IDX_PREFIX),
            opd(D, M * k, N));
}

extern "C" int gen_shape_logits_gemm_ggml(const RadParam* p, int n_p, int operand,
                                          RadOpdDesc* out) {
    const int64_t blk = gen_ggml_block(p, n_p);
    const int64_t M = PI("M"), nv = PI("n_vocab"), ne = PI("n_embd");
    if (blk <= 0 || M <= 0 || nv <= 0 || ne <= 0 || ne % blk) return RAD_E_UNSUPPORTED;
    const uint32_t D = DT("dtype");
    GEN_RET(opd(D, M, ne), opd(kF32, nv, ne), opd(kF32, M, nv));
}

extern "C" int gen_shape_embed_lookup_ggml(const RadParam* p, int n_p, int operand,
                                           RadOpdDesc* out) {
    const int64_t blk = gen_ggml_block(p, n_p);
    const int64_t M = PI("M"), ne = PI("n_embd"), nv = PI("n_vocab");
    const int64_t vo = PID("vocab_offset", 0);
    if (blk <= 0 || M <= 0 || ne <= 0 || nv <= 0 || vo < 0 || ne % blk) return RAD_E_UNSUPPORTED;
    const uint32_t D = DT("dtype");
    GEN_RET(opd_idx(M, 0, vo + nv), opd(kF32, nv, ne), opd(D, M, ne));
}

#endif  /* GEN_HAVE_GGML */
