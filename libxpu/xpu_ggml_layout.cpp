// SPDX-License-Identifier: Apache-2.0
/* libxpu/xpu_ggml_layout.cpp -- shared GGML native-block layout hooks for libxpu. */
#include "lq_ggml_layout.h"
#include "xpu_plugin.h"

extern "C" int xpu_ggml_layout(const RadParam* p, int n_p, int operand, const RadEncoding* enc,
                               const int* sel, const RadTensor* planes, int n_planes,
                               RadLayout* out) {
    return lq::ggml::lq_ggml_layout(p, n_p, operand, enc, sel, planes, n_planes, out);
}

extern "C" int xpu_ggml_relayout(const RadParam* p, int n_p, int operand, const RadEncoding* enc,
                                 const int* sel, const RadTensor* planes, int n_planes, void* dst,
                                 int64_t dst_bytes) {
    return lq::ggml::lq_ggml_relayout(p, n_p, operand, enc, sel, planes, n_planes, dst, dst_bytes);
}

extern "C" int xpu_ggml_unrelayout(const RadParam* p, int n_p, int operand, const RadEncoding* enc,
                                   const int* sel, const void* src, int64_t src_bytes,
                                   const RadTensor* planes, int n_planes) {
    return lq::ggml::lq_ggml_unrelayout(p, n_p, operand, enc, sel, src, src_bytes, planes,
                                        n_planes);
}
