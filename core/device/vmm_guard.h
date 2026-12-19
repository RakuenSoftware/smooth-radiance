/* vmm_guard.h -- ROCm 7.1+ CLR hipMemSetAccess VMM range-coalescing workaround (Caldera).
 *
 * ROCm 7.1+ CLR coalesces adjacent VMM mappings under the reserved range's base MemObj,
 * causing `hipMemSetAccess(va, bytes, ...)` at a non-zero offset inside a contiguous reserved
 * range to fail with `hipErrorInvalidValue`. Tracking each reserved range's base allows
 * retrying `hipMemSetAccess(base, (va - base) + bytes, ...)` cleanly. Also enforces a 2 MiB
 * minimum VMM allocation granularity to avoid ROCm's 4 KiB handle/TLB explosion.
 */
#pragma once

#include <cstdint>
#include <mutex>
#include <vector>

namespace rad {

class VmmRangeTable {
public:
    static constexpr size_t kMinGranularity = (size_t)2 << 20;   /* 2 MiB floor */

    static size_t effective_granularity(size_t hw_gran) {
        if (hw_gran == 0) return kMinGranularity;
        if (hw_gran >= kMinGranularity) return hw_gran;
        return ((kMinGranularity + hw_gran - 1) / hw_gran) * hw_gran;
    }

    void record_reserve(uintptr_t base, size_t size) {
        if (!base || size == 0) return;
        std::lock_guard lk(mu_);
        ranges_.push_back({ base, size });
    }

    void forget_reserve(uintptr_t base) {
        std::lock_guard lk(mu_);
        for (size_t i = 0; i < ranges_.size(); ++i) {
            if (ranges_[i].base == base) {
                ranges_[i] = ranges_.back();
                ranges_.pop_back();
                return;
            }
        }
    }

    /* Given a sub-range [va, va + bytes) whose hipMemSetAccess returned hipErrorInvalidValue,
     * resolves the enclosing reserved range base and returns the coalesced span
     * [out_base, out_base + out_bytes) that covers [base, va + bytes). Returns true on match. */
    bool resolve_coalesced_access(uintptr_t va, size_t bytes,
                                  uintptr_t* out_base, size_t* out_bytes) const {
        if (!out_base || !out_bytes) return false;
        std::lock_guard lk(mu_);
        for (const auto& r : ranges_) {
            if (va >= r.base && va + bytes <= r.base + r.size) {
                *out_base = r.base;
                *out_bytes = (size_t)(va - r.base) + bytes;
                return true;
            }
        }
        return false;
    }

private:
    struct Range {
        uintptr_t base = 0;
        size_t    size = 0;
    };
    mutable std::mutex mu_;
    std::vector<Range> ranges_;
};

}  /* namespace rad */
