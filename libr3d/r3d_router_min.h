#pragma once

#include <hip/hip_runtime.h>
#include <cstdint>

/* A wave owns a row. Integer minima can be reassociated without changing the tie break.
 * Keep the two ordered softmax reductions in LDS. On other targets keep a fresh LDS slot
 * per selection round too, since gfx1102 miscompiles a butterfly in the round loop. */
namespace r3d_router {
#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1103__) || \
    defined(__gfx1150__) || defined(__gfx1151__)
constexpr int kScratch = 2 * 32;
#else
constexpr int kScratch = (2 + 32) * 32;
#endif

template <class T>
__device__ __forceinline__ T round_min(T d, T* scratch, uint32_t lane, uint32_t round) {
#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1103__) || \
    defined(__gfx1150__) || defined(__gfx1151__)
#pragma unroll
    for (int step = 16; step; step >>= 1) {
        const T other = __shfl_xor(d, step, 32);
        d = d < other ? d : other;
    }
#else
    T* slot = scratch + (2 + round) * 32;
    slot[lane] = d;
    __syncthreads();
    asm volatile("" ::: "memory");
#pragma unroll
    for (int i = 0; i < 32; ++i) d = d < slot[i] ? d : slot[i];
#endif
    return d;
}
}  // namespace r3d_router
