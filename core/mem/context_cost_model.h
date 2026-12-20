/* context_cost_model.h -- Calibrated Q32.32 piecewise transfer + quadratic-attention + Vision
 * ContextMachineCostModel (ported from Neroued/ninfer context_cost.cpp, Apache-2.0).
 *
 * Upgrades linear re-prefill models (like SpillCostModel) with:
 *   1. Per-direction piecewise transfer cost: max(batch_ns + op_ns * copies, ns_per_byte * bytes)
 *      across D2H, H2D, D2D, H2H, PeerD2D, and DiskRead/DiskWrite.
 *   2. Quadratic attention + Vision prefill cost:
 *      chunk_ns * chunks + token_ns * tokens + attn_pair_ns * pairs +
 *      vision_item_ns * items + vision_patch_ns * patches.
 */
#pragma once

#include <algorithm>
#include <cstdint>

namespace rad::mem {

enum class TransferDir : uint8_t {
    D2H = 0,
    H2D,
    D2D,
    H2H,
    PeerD2D,
    DiskWrite,
    DiskRead,
    Count,
};

struct TransferLaw {
    uint64_t batch_ns        = 50000;   /* fixed submission overhead (ns) */
    uint64_t op_ns           = 2000;    /* per-copy descriptor overhead (ns) */
    uint64_t ns_per_byte_q32 = 171798692ull; /* Q32.32 ns/B (~25 GB/s = 0.04 ns/B * 2^32) */

    static uint64_t gbps_to_q32(double gbps) {
        if (!(gbps > 0.0)) return (1ull << 32);
        const double ns_per_b = 1.0 / gbps;
        return (uint64_t)(ns_per_b * 4294967296.0);
    }

    uint64_t estimate_ns(size_t bytes, uint32_t copies = 1) const {
        const uint64_t fixed = batch_ns + op_ns * (uint64_t)copies;
        const unsigned __int128 bw = ((unsigned __int128)bytes * (unsigned __int128)ns_per_byte_q32) >> 32;
        const uint64_t bw_ns = (uint64_t)bw;
        return std::max(fixed, bw_ns);
    }
};

struct PrefillCostParams {
    double chunk_ns        = 2500000.0; /* 2.5 ms fixed per prefill chunk */
    double token_ns        = 350000.0;  /* 0.35 ms linear per token (FFN/MoE/proj) */
    double attn_pair_ns    = 18.0;      /* 18 ns per causal attention token-pair (quadratic!) */
    double vision_item_ns  = 8000000.0; /* 8 ms fixed per image */
    double vision_patch_ns = 120000.0;  /* 0.12 ms per vision patch */
    int64_t chunk_size     = 2048;
};

struct ContextMachineCostModel {
    TransferLaw xfer[(int)TransferDir::Count];
    PrefillCostParams prefill{};

    ContextMachineCostModel() {
        xfer[(int)TransferDir::D2H].ns_per_byte_q32       = TransferLaw::gbps_to_q32(24.0);
        xfer[(int)TransferDir::H2D].ns_per_byte_q32       = TransferLaw::gbps_to_q32(24.0);
        xfer[(int)TransferDir::D2D].ns_per_byte_q32       = TransferLaw::gbps_to_q32(750.0);
        xfer[(int)TransferDir::H2H].ns_per_byte_q32       = TransferLaw::gbps_to_q32(50.0);
        xfer[(int)TransferDir::PeerD2D].ns_per_byte_q32   = TransferLaw::gbps_to_q32(24.0);
        xfer[(int)TransferDir::DiskWrite].ns_per_byte_q32 = TransferLaw::gbps_to_q32(3.0);
        xfer[(int)TransferDir::DiskRead].ns_per_byte_q32  = TransferLaw::gbps_to_q32(5.0);
    }

    uint64_t transfer_ns(TransferDir dir, size_t bytes, uint32_t copies = 1) const {
        return xfer[(int)dir].estimate_ns(bytes, copies);
    }

    /* Estimate total prefill latency (ns) to recompute `new_tokens` starting after `prefix_tokens`,
     * including quadratic causal attention pairs = new_tokens * (prefix_tokens + (new_tokens - 1)/2)
     * plus Vision encoder cost for `vision_items` / `vision_patches`. */
    uint64_t prefill_ns(int64_t prefix_tokens, int64_t new_tokens,
                        int vision_items = 0, int64_t vision_patches = 0) const {
        if (new_tokens <= 0 && vision_items <= 0) return 0;
        const int64_t chunks = (new_tokens > 0)
                                   ? ((new_tokens + prefill.chunk_size - 1) / prefill.chunk_size)
                                   : 0;
        const double pairs = (double)new_tokens *
                             ((double)prefix_tokens + 0.5 * (double)std::max<int64_t>(0, new_tokens - 1));
        const double ns = prefill.chunk_ns * (double)chunks +
                          prefill.token_ns * (double)new_tokens +
                          prefill.attn_pair_ns * pairs +
                          prefill.vision_item_ns * (double)vision_items +
                          prefill.vision_patch_ns * (double)vision_patches;
        return (uint64_t)std::max(0.0, ns);
    }

    /* Decide whether restoring cached prefix from `dir` beats re-prefilling (with 1.25x margin). */
    bool restore_beats_prefill(TransferDir dir, size_t state_bytes, uint32_t copies,
                               int64_t prefix_tokens, int64_t cached_tokens,
                               int vision_items = 0, int64_t vision_patches = 0) const {
        const uint64_t io = transfer_ns(dir, state_bytes, copies);
        const uint64_t pf = prefill_ns(prefix_tokens, cached_tokens, vision_items, vision_patches);
        return (double)pf > 1.25 * (double)io;
    }
};

}  // namespace rad::mem
