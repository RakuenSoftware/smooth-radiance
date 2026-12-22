/* Derived from libr4d/r4d_moe_gather.h by the libr2d rename transform (2026-10-26);
 * see libr2d/README.md. Op schemas, row names and stored weight layouts are
 * shared with libr4d by design. Everything else in this file is libr2d's own
 * and diverges as it is measured on gfx1151. */
// r2d_moe_gather.h -- moe_gather's kernel for decode and short passes, beside its launcher in
// r2d_moe.hip; tests/r2d_emu runs it from here against the inverse the sort writes.
#pragma once
#include <hip/hip_runtime.h>
#include <cstdint>

#include "r2d_common.h"
#include "r2d_chain.h"

// Internal linkage, as the unit's own definition had.
namespace r2d_moegather {
namespace {

/* The slot table is hoisted: `inv[t * top_k + j]` and `ew[t * ew_ld + j]` do not depend on the
 * column, and read inside the column loop each `inv` load would serialise the `ye` load behind it
 * (110 dependent latencies per layer at decode). Read once into LDS, the `ye` loads pipeline.
 *
 * The column range is also split over blocks, since decode has one token. Neither change touches
 * the sum: each column's slots are still summed in ascending order within one block. */
constexpr uint32_t kGatherSlots = 64;
/* When small, the inverse permutation is built in this kernel and the two prepass kernels are not
 * launched. A block owns one token, so it scans `sorted` for entries in [t*top_k, (t+1)*top_k),
 * giving exactly the table `inv` would hold. Every block repeats the scan, so the launcher caps it
 * (r2d_rad_moe_gather); at decode T = 40 and the scan is one pass, against two dependent dispatches
 * (~2.1 us each) of single-block kernels.
 *
 * `sorted == nullptr` selects the prepass path, used at prefill. */
constexpr uint32_t kGatherSelfT = 512;

template <bool F32>
__device__ float gather_weight(const void* ew, size_t i) {
    if constexpr (F32) return ((const float*)ew)[i];
    else return bf16_to_f32(((const uint16_t*)ew)[i]);
}
template <uint32_t NTHR, bool F32 = false, bool VEC8 = false>
__device__ __forceinline__ void gather_kernel_body(
    const uint16_t* __restrict__ ye, const void* __restrict__ ew,
    const int32_t* __restrict__ inv, uint16_t* __restrict__ y,
    uint32_t M, uint32_t n, uint32_t top_k, uint32_t ye_ld, uint32_t ew_ld, uint32_t y_ld,
    const int32_t* __restrict__ sorted, uint32_t T,
    const uint16_t* __restrict__ sh, const uint16_t* __restrict__ sg,
    uint32_t sh_ld, uint32_t sg_ld, int sig) {
    __shared__ int32_t s_i[kGatherSlots];
    __shared__ float   s_w[kGatherSlots];
    const uint32_t t = blockIdx.x;
    if (t >= M) return;
    const bool cached = top_k <= kGatherSlots;
    /* The shared arm's scalar, read once per block as scale_rows reads it once per row. */
    float gate = 0.0f;
    if (sh) {
        const float v0 = bf16_to_f32(sg[(size_t)t * sg_ld]);
        gate = sig ? (1.0f / (1.0f + __expf(-v0))) : v0;
    }
    if (sorted) {
        /* An unclaimed slot must read -1, so fill and scan are separated by a barrier (as the
         * prepass is two kernels). */
        for (uint32_t j = threadIdx.x; j < top_k; j += NTHR) s_i[j] = -1;
        __syncthreads();
        const int32_t lo = (int32_t)(t * top_k), hi = lo + (int32_t)top_k;
        for (uint32_t i = threadIdx.x; i < T; i += NTHR) {
            const int32_t f = sorted[i];
            if (f >= lo && f < hi) s_i[f - lo] = (int32_t)i;
        }
        for (uint32_t j = threadIdx.x; j < top_k; j += NTHR)
            s_w[j] = gather_weight<F32>(ew, (size_t)t * ew_ld + j);
        __syncthreads();
    } else if (cached) {
        for (uint32_t j = threadIdx.x; j < top_k; j += NTHR) {
            s_i[j] = inv[t * top_k + j];
            s_w[j] = gather_weight<F32>(ew, (size_t)t * ew_ld + j);
        }
        __syncthreads();
    }
    if constexpr (VEC8) {
        for (uint32_t c = (blockIdx.y * NTHR + threadIdx.x) * 8u; c < n; c += NTHR * gridDim.y * 8u) {
            float acc[8] = { 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f };
            for (uint32_t j = 0; j < top_k; ++j) {
                const int32_t i = cached ? s_i[j] : inv[t * top_k + j];
                if (i < 0) continue;
                const float wj = cached ? s_w[j] : gather_weight<F32>(ew, (size_t)t * ew_ld + j);
                const uint4 ev = *(const uint4*)(ye + (size_t)i * ye_ld + c);
                const uint32_t ew32[4] = { ev.x, ev.y, ev.z, ev.w };
#pragma unroll
                for (int e = 0; e < 4; ++e) {
                    const float a0 = bf16_to_f32((uint16_t)ew32[e]);
                    const float a1 = bf16_to_f32((uint16_t)(ew32[e] >> 16));
                    if constexpr (F32) {
                        acc[2 * e + 0] = fmaf(wj, a0, acc[2 * e + 0]);
                        acc[2 * e + 1] = fmaf(wj, a1, acc[2 * e + 1]);
                    } else {
                        acc[2 * e + 0] += wj * a0;
                        acc[2 * e + 1] += wj * a1;
                    }
                }
            }
            if (!sh) {
                const uint32_t w0 = (uint32_t)f32_to_bf16(acc[0]) | ((uint32_t)f32_to_bf16(acc[1]) << 16);
                const uint32_t w1 = (uint32_t)f32_to_bf16(acc[2]) | ((uint32_t)f32_to_bf16(acc[3]) << 16);
                const uint32_t w2 = (uint32_t)f32_to_bf16(acc[4]) | ((uint32_t)f32_to_bf16(acc[5]) << 16);
                const uint32_t w3 = (uint32_t)f32_to_bf16(acc[6]) | ((uint32_t)f32_to_bf16(acc[7]) << 16);
                *(uint4*)(y + (size_t)t * y_ld + c) = make_uint4(w0, w1, w2, w3);
                continue;
            }
            const uint4 sv = *(const uint4*)(sh + (size_t)t * sh_ld + c);
            const uint32_t sw32[4] = { sv.x, sv.y, sv.z, sv.w };
            uint32_t ow[4];
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                const uint16_t g0 = f32_to_bf16(acc[2 * e + 0]);
                const uint16_t g1 = f32_to_bf16(acc[2 * e + 1]);
                const uint16_t p0 = f32_to_bf16(bf16_to_f32((uint16_t)sw32[e]) * gate);
                const uint16_t p1 = f32_to_bf16(bf16_to_f32((uint16_t)(sw32[e] >> 16)) * gate);
                const uint16_t o0 = f32_to_bf16(bf16_to_f32(p0) + bf16_to_f32(g0));
                const uint16_t o1 = f32_to_bf16(bf16_to_f32(p1) + bf16_to_f32(g1));
                ow[e] = (uint32_t)o0 | ((uint32_t)o1 << 16);
            }
            *(uint4*)(y + (size_t)t * y_ld + c) = make_uint4(ow[0], ow[1], ow[2], ow[3]);
        }
    } else {
        for (uint32_t c = blockIdx.y * NTHR + threadIdx.x; c < n; c += NTHR * gridDim.y) {
            float acc = 0.0f;
            for (uint32_t j = 0; j < top_k; ++j) {
                const int32_t i = cached ? s_i[j] : inv[t * top_k + j];
                if (i < 0) continue;
                const float wj = cached ? s_w[j] : gather_weight<F32>(ew, (size_t)t * ew_ld + j);
                if constexpr (F32) acc = fmaf(wj, bf16_to_f32(ye[(size_t)i * ye_ld + c]), acc);
                else acc += wj * bf16_to_f32(ye[(size_t)i * ye_ld + c]);
            }
            const uint16_t g = f32_to_bf16(acc);
            if (!sh) { y[(size_t)t * y_ld + c] = g; continue; }
            /* The shared arm, folded with the unfused pair's two narrows: `scale_rows` reads the gather
             * as bf16 and narrows its own product before adding. */
            const uint16_t p = f32_to_bf16(bf16_to_f32(sh[(size_t)t * sh_ld + c]) * gate);
            y[(size_t)t * y_ld + c] = f32_to_bf16(bf16_to_f32(p) + bf16_to_f32(g));
        }
    }
}

/* gather_kernel's chained form (r2d_chain.h): the body above, bracketed so every block waits once and adds once. */
template <uint32_t NTHR, bool F32 = false, class CH = R2dUnchained, bool VEC8 = false>
__global__ __launch_bounds__(NTHR)
void gather_kernel(
    const uint16_t* __restrict__ ye, const void* __restrict__ ew,
    const int32_t* __restrict__ inv, uint16_t* __restrict__ y,
    uint32_t M, uint32_t n, uint32_t top_k, uint32_t ye_ld, uint32_t ew_ld, uint32_t y_ld,
    const int32_t* __restrict__ sorted, uint32_t T,
    const uint16_t* __restrict__ sh, const uint16_t* __restrict__ sg,
    uint32_t sh_ld, uint32_t sg_ld, int sig) {
    if (CH::on) r2d_chain_wait();
    gather_kernel_body<NTHR, F32, VEC8>(ye, ew, inv, y, M, n, top_k, ye_ld, ew_ld, y_ld, sorted, T, sh, sg, sh_ld, sg_ld, sig);
    if (CH::on) r2d_chain_done();
}

}  // namespace
}  // namespace r2d_moegather
