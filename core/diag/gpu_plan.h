/* gpu_plan.h -- Dry-run --gpu-plan JSON memory planner (with --plan-reclaim-mib & binary-searched
 * largest_context per KV format) and conversation-bootstrapped paired A/B quality statistics
 * (ported from Basalt memory_plan.hpp & quality_suite.cpp).
 */
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

namespace rad::diag {

/* ================================================================== Dry-Run --gpu-plan */
struct GpuPlanInput {
    std::vector<uint64_t> card_free_bytes;       /* per-GPU currently free VRAM */
    uint64_t reclaim_bytes          = 0;         /* --plan-reclaim-mib (live server being replaced) */
    uint64_t reserve_per_card_bytes = 1024ull * 1024 * 1024; /* 1 GiB driver/scratch headroom */
    uint64_t model_dense_bytes      = 0;         /* always-resident non-MoE weights */
    uint64_t model_moe_bytes        = 0;         /* total MoE expert weights */
    uint64_t kv_bytes_per_tok_bf16  = 0;         /* KV bytes per token in bf16 (all layers) */
    uint64_t recurrent_bytes_per_slot = 0;       /* fixed GDN/SSM state per concurrent slot */
    int      max_slots              = 1;
    int64_t  model_max_ctx          = 262144;
};

struct KvFormatCap {
    const char* name;
    double      ratio_vs_bf16;
    int64_t     largest_context;
};

struct GpuPlanResult {
    uint64_t usable_vram_bytes     = 0;
    uint64_t weights_on_gpu_bytes  = 0;
    uint64_t weights_offload_bytes = 0;
    uint64_t kv_budget_bytes       = 0;
    bool     fits_without_offload  = false;
    std::vector<KvFormatCap> kv_caps;

    std::string to_json() const {
        char buf[512];
        std::snprintf(buf, sizeof buf,
                      "{\"usable_vram_mib\":%.1f,\"weights_on_gpu_mib\":%.1f,"
                      "\"weights_offload_mib\":%.1f,\"kv_budget_mib\":%.1f,"
                      "\"fits_without_offload\":%s,\"largest_context\":{",
                      (double)usable_vram_bytes / (1024.0 * 1024.0),
                      (double)weights_on_gpu_bytes / (1024.0 * 1024.0),
                      (double)weights_offload_bytes / (1024.0 * 1024.0),
                      (double)kv_budget_bytes / (1024.0 * 1024.0),
                      fits_without_offload ? "true" : "false");
        std::string out(buf);
        for (size_t i = 0; i < kv_caps.size(); ++i) {
            if (i > 0) out.push_back(',');
            std::snprintf(buf, sizeof buf, "\"%s\":%lld",
                          kv_caps[i].name, (long long)kv_caps[i].largest_context);
            out.append(buf);
        }
        out.append("}}");
        return out;
    }
};

/* Compute exact dry-run VRAM budget & binary-search largest_context per KV format. */
inline GpuPlanResult compute_gpu_plan(const GpuPlanInput& in) {
    GpuPlanResult out{};
    const size_t ncards = in.card_free_bytes.size();
    const uint64_t reclaim_each = ncards > 0 ? (in.reclaim_bytes / ncards) : 0;
    for (uint64_t f : in.card_free_bytes) {
        const uint64_t avail = f + reclaim_each;
        if (avail > in.reserve_per_card_bytes) out.usable_vram_bytes += (avail - in.reserve_per_card_bytes);
    }

    const uint64_t total_weights = in.model_dense_bytes + in.model_moe_bytes;
    const uint64_t fixed_state = in.recurrent_bytes_per_slot * (uint64_t)std::max(1, in.max_slots);

    /* Ensure dense weights + fixed state fit first; remainder splits between MoE and KV. */
    if (out.usable_vram_bytes >= total_weights + fixed_state) {
        out.fits_without_offload = true;
        out.weights_on_gpu_bytes = total_weights;
        out.weights_offload_bytes = 0;
        out.kv_budget_bytes = out.usable_vram_bytes - total_weights - fixed_state;
    } else if (out.usable_vram_bytes > in.model_dense_bytes + fixed_state) {
        const uint64_t rem = out.usable_vram_bytes - in.model_dense_bytes - fixed_state;
        /* Keep at least 15% of remainder for KV when MoE spills to host RAM. */
        out.kv_budget_bytes = std::max<uint64_t>(rem / 7, 256ull * 1024 * 1024);
        if (out.kv_budget_bytes > rem) out.kv_budget_bytes = rem;
        const uint64_t moe_on_gpu = std::min(in.model_moe_bytes, rem - out.kv_budget_bytes);
        out.weights_on_gpu_bytes = in.model_dense_bytes + moe_on_gpu;
        out.weights_offload_bytes = in.model_moe_bytes - moe_on_gpu;
    } else {
        out.weights_on_gpu_bytes = std::min(out.usable_vram_bytes, in.model_dense_bytes);
        out.weights_offload_bytes = total_weights - out.weights_on_gpu_bytes;
        out.kv_budget_bytes = 0;
    }

    const std::pair<const char*, double> fmts[4] = {
        { "bf16", 1.0 },
        { "fp8",  0.5 },
        { "k8v4", 0.375 },
        { "i4r",  0.25 },
    };
    for (const auto& [name, ratio] : fmts) {
        int64_t lo = 0, hi = in.model_max_ctx;
        if (in.kv_bytes_per_tok_bf16 > 0 && out.kv_budget_bytes > 0) {
            while (lo < hi) {
                const int64_t mid = lo + (hi - lo + 1) / 2;
                const double need = (double)mid * (double)in.kv_bytes_per_tok_bf16 * ratio *
                                    (double)std::max(1, in.max_slots);
                if (need <= (double)out.kv_budget_bytes) lo = mid;
                else hi = mid - 1;
            }
        }
        out.kv_caps.push_back({ name, ratio, lo });
    }
    return out;
}

/* ================================================================== Conversation-Bootstrapped A/B */
/* Whole-conversation bootstrap CIs (Basalt quality_suite.cpp):
 * Chat tokens within a single conversation are strongly correlated, so naive per-token SE severely
 * underestimates uncertainty. Resampling whole conversations gives honest 95% CIs for both
 * standalone KLD/NLL and paired A/B differences on identical positions. */
struct ConvScore {
    double sum_metric = 0.0;
    int64_t n_tokens  = 0;   /* assistant-only tokens */
};

struct BootstrapCI {
    double mean   = 0.0;
    double ci_lo  = 0.0;
    double ci_hi  = 0.0;
    double se     = 0.0;
};

inline BootstrapCI bootstrap_paired_diff(const std::vector<ConvScore>& a,
                                         const std::vector<ConvScore>& b,
                                         int n_boot = 500, uint64_t seed = 0x517cc1b727220a95ull) {
    BootstrapCI out{};
    const size_t n = std::min(a.size(), b.size());
    if (n == 0) return out;

    double tot_diff = 0.0;
    int64_t tot_tok = 0;
    for (size_t i = 0; i < n; ++i) {
        tot_diff += (a[i].sum_metric - b[i].sum_metric);
        tot_tok += a[i].n_tokens;
    }
    if (tot_tok <= 0) return out;
    out.mean = tot_diff / (double)tot_tok;

    auto next_u64 = [&]() -> uint64_t {
        seed ^= seed >> 12; seed ^= seed << 25; seed ^= seed >> 27;
        return seed * 0x2545F4914F6CDD1Dull;
    };

    const int B = std::max(10, n_boot);
    std::vector<double> samples((size_t)B);
    double sum_s = 0.0, sum_sq = 0.0;
    for (int r = 0; r < B; ++r) {
        double sd = 0.0;
        int64_t st = 0;
        for (size_t i = 0; i < n; ++i) {
            const size_t idx = (size_t)(next_u64() % n);
            sd += (a[idx].sum_metric - b[idx].sum_metric);
            st += a[idx].n_tokens;
        }
        const double v = st > 0 ? (sd / (double)st) : out.mean;
        samples[(size_t)r] = v;
        sum_s += v;
        sum_sq += v * v;
    }
    std::sort(samples.begin(), samples.end());
    out.ci_lo = samples[(size_t)(0.025 * (double)(B - 1))];
    out.ci_hi = samples[(size_t)(0.975 * (double)(B - 1))];
    const double mu = sum_s / (double)B;
    const double var = std::max(0.0, sum_sq / (double)B - mu * mu);
    out.se = std::sqrt(var);
    return out;
}

}  // namespace rad::diag
