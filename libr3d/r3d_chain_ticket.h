/* r3d_chain_ticket.h -- Device-side CTA-to-CTA handoff tickets (Basalt mid_chain.cu) and
 * scale-less E4M3 FP8 KV helpers (Basalt gemma4/kernels/attn_mma.cu) for gfx1100.
 */
#pragma once

#include <hip/hip_runtime.h>
#include <stdint.h>

namespace r3d {

/* Persistent mega-kernel CTA-to-CTA arrival counter (Basalt mid_chain.cu):
 * Producer CTAs atomically increment `cnt[slot]` after writing stage outputs with release
 * semantics; consumer CTAs spin-wait with acquire semantics until `cnt[slot] >= target`. */
__device__ __forceinline__ void chain_ticket_arrive(uint32_t* cnt, uint32_t inc = 1u) {
    __threadfence();
    __hip_atomic_fetch_add(cnt, inc, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
}

__device__ __forceinline__ void chain_ticket_wait(const uint32_t* cnt, uint32_t target) {
    while (__hip_atomic_load(cnt, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT) < target) {
        __builtin_amdgcn_s_sleep(1);
    }
}

/* Gemma 4 scale-less unit-scale E4M3 FP8 KV decode (2 bytes -> 2 FP16 packed in uint32_t):
 * Because Gemma 4 K/V heads are RMS-normed before KV store, unit-scale E4M3 needs no per-head
 * or per-token scale plane. Uses Caldera's bit-exact 1-perm E4M3 -> 2^-8 * FP16 + * 256.0. */
__device__ __forceinline__ uint32_t e4m3x2_unit_to_f16x2(uint32_t pair) {
    typedef _Float16 h2 __attribute__((ext_vector_type(2)));
    const uint32_t p = __builtin_amdgcn_perm(0u, pair, 0x010c000cu);
    const uint32_t n = (p & 0x80008000u) | ((p >> 1) & 0x3F803F80u);
    const h2 k256 = { (_Float16)256.0f, (_Float16)256.0f };
    return __builtin_bit_cast(uint32_t, __builtin_bit_cast(h2, n) * k256);
}

}  /* namespace r3d */
