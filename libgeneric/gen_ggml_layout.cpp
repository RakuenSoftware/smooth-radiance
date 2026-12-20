// SPDX-License-Identifier: Apache-2.0
/* gen_ggml_layout.cpp -- native llama.cpp GGUF block layout/relayout/unrelayout hooks for
 * libgeneric, sharing the canonical "ggml_<type>" tag with libref, libavx, libr4d, and chip
 * plugins so weights are stored once in VRAM across all libraries. Pure host. */
#include "gen_plugin.h"
#include "lq_ggml_layout.h"

extern "C" int gen_ggml_layout(const RadParam* p, int n_p, int operand, const RadEncoding* enc,
                               const int* sel, const RadTensor* planes, int n_planes,
                               RadLayout* out) {
    return lq::ggml::lq_ggml_layout(p, n_p, operand, enc, sel, planes, n_planes, out);
}

extern "C" int gen_ggml_relayout(const RadParam* p, int n_p, int operand, const RadEncoding* enc,
                                 const int* sel, const RadTensor* planes, int n_planes, void* dst,
                                 int64_t dst_bytes) {
    return lq::ggml::lq_ggml_relayout(p, n_p, operand, enc, sel, planes, n_planes, dst, dst_bytes);
}

extern "C" int gen_ggml_unrelayout(const RadParam* p, int n_p, int operand, const RadEncoding* enc,
                                   const int* sel, const void* src, int64_t src_bytes,
                                   const RadTensor* planes, int n_planes) {
    return lq::ggml::lq_ggml_unrelayout(p, n_p, operand, enc, sel, src, src_bytes, planes,
                                        n_planes);
}
