/* graph_patch_site.h -- Flat-graph in-place kernel-slice patching (ContextBucketSite &
 * double-buffered SlotPatchSite) to grow context across buckets (2k..1m) without recapturing
 * the full decode graph (ported from Neroued/ninfer decode_graph.cpp & patch_site.cpp, Apache-2.0).
 *
 * Also enforces the documented Linux GPU driver safety rule: captured memset nodes must NEVER
 * be toggled via GraphNodeSetEnabled (causes Xid 31 / page faults on modern drivers); switchable
 * sections are restricted strictly to kernel/memcpy nodes.
 */
#pragma once

#include <algorithm>
#include <array>
#include <cstdint>
#include <unordered_map>
#include <vector>

namespace rad::graph_patch {

enum class PatchNodeKind : uint8_t {
    Kernel = 0,
    Memcpy,
    Memset,
};

/* Standard power-of-two context buckets from 2K to 1M tokens. */
static constexpr int kNumBuckets = 10;
static constexpr int32_t kContextBuckets[kNumBuckets] = {
    2048, 4096, 8192, 16384, 32768, 65536, 131072, 262144, 524288, 1048576
};

inline int select_context_bucket(int32_t max_seq_len) {
    for (int i = 0; i < kNumBuckets; ++i)
        if (max_seq_len <= kContextBuckets[i]) return i;
    return kNumBuckets - 1;
}

/* Profile key deduplicating identical kernel-slice parameter sets across adjacent buckets. */
struct OpGraphProfile {
    int32_t bucket_cap   = 0;
    int32_t num_splits   = 1;
    int32_t block_m      = 16;
    uint32_t flags       = 0;

    bool operator==(const OpGraphProfile& o) const {
        return bucket_cap == o.bucket_cap && num_splits == o.num_splits &&
               block_m == o.block_m && flags == o.flags;
    }
};

struct OpGraphProfileHash {
    size_t operator()(const OpGraphProfile& p) const {
        uint64_t h = (uint64_t)(uint32_t)p.bucket_cap * 0x9E3779B97F4A7C15ull;
        h ^= (uint64_t)(uint32_t)p.num_splits * 0xBF58476D1CE4E5B9ull;
        h ^= (uint64_t)(uint32_t)p.block_m * 0x94D049BB133111EBull;
        h ^= (uint64_t)p.flags;
        return (size_t)(h ^ (h >> 32));
    }
};

/* Guard against disabling captured memset nodes (NInfer decode_graph.cpp:131-133). */
inline bool node_safe_to_toggle_enabled(PatchNodeKind kind) {
    return kind != PatchNodeKind::Memset;
}

/* Tracks a single attention/indexer patch site inside one captured flat decode graph.
 * Deduplicates patches by OpGraphProfile so bucket transitions with identical launch geometry
 * perform zero redundant driver calls. */
struct ContextBucketSite {
    int active_bucket = -1;
    OpGraphProfile active_profile{};
    int total_patches_applied = 0;
    int skipped_dedup_patches = 0;
    std::unordered_map<OpGraphProfile, int, OpGraphProfileHash> cached_profiles;

    /* Transition site to `max_seq_len` using `profile_for_bucket(bucket_idx) -> OpGraphProfile`.
     * Invokes `apply_fn(profile)` ONLY when the profile actually changes. */
    template <class ProfileFn, class ApplyFn>
    bool ensure_bucket(int32_t max_seq_len, ProfileFn&& profile_for_bucket, ApplyFn&& apply_fn) {
        const int b = select_context_bucket(max_seq_len);
        const OpGraphProfile prof = profile_for_bucket(b);
        if (active_bucket >= 0 && prof == active_profile) {
            active_bucket = b;
            ++skipped_dedup_patches;
            return false;
        }
        apply_fn(prof);
        active_bucket = b;
        active_profile = prof;
        ++cached_profiles[prof];
        ++total_patches_applied;
        return true;
    }
};

/* Double-buffered host-producer child-graph slot (NInfer SlotPatchSite):
 * Alternates between slot 0 and slot 1 so the CPU can update the inactive child graph while
 * the GPU executes the active one without stalling or fragmenting the parent graph. */
struct SlotPatchSite {
    int active_slot = 0;
    uint64_t generation = 0;

    int next_write_slot() const { return active_slot ^ 1; }

    int commit_swap() {
        active_slot ^= 1;
        ++generation;
        return active_slot;
    }
};

}  // namespace rad::graph_patch
