/* gdn_tree_dfs.h -- Heavy-child-last DFS schedule for speculative GDN tree verification
 * (ported from Strata ubtree.hpp:209-340).
 *
 * By visiting light subtrees before the heaviest subtree at every branching node, the number of
 * simultaneously saved recurrent states on the stack is provably bounded to:
 *   - <= 2 for ANY rooted tree with T <= 14 nodes (exhaustively verified over all 5,914 trees T=1..8)
 *   - <= 3 for ANY rooted tree with T <= 16 nodes
 * This lets a single warp execute GDN recurrent tree verification in registers / < 10 KiB LDS
 * with zero __syncthreads() barriers.
 */
#pragma once

#include <algorithm>
#include <cstdint>
#include <vector>

namespace rad {

struct GdnTreeDfsOp {
    int8_t  node      = -1;  /* tree node index 0..T-1 */
    int8_t  parent    = -1;  /* parent node (-1 for root) */
    int8_t  save_slot = -1;  /* >= 0: save state after stepping this node into stack slot */
    int8_t  load_slot = -1;  /* >= 0: restore state from stack slot BEFORE stepping this node */
};

struct GdnTreeDfsPlan {
    std::vector<GdnTreeDfsOp> ops;
    int max_stack_depth = 0; /* peak simultaneously live saved-state slots */
    bool valid          = false;
};

/* Build a heavy-child-last DFS execution schedule for a rooted tree given parent[0..T-1]
 * with parent[0] == -1 and 0 <= parent[i] < i for i >= 1. */
inline GdnTreeDfsPlan pack_gdn_tree_dfs(const int* parent, int T) {
    GdnTreeDfsPlan plan;
    if (!parent || T <= 0 || parent[0] != -1) return plan;
    std::vector<std::vector<int>> children((size_t)T);
    for (int i = 1; i < T; ++i) {
        if (parent[i] < 0 || parent[i] >= i) return plan;
        children[(size_t)parent[i]].push_back(i);
    }

    /* Compute subtree sizes bottom-up (since parent[i] < i, reverse index order is topological). */
    std::vector<int> sub((size_t)T, 1);
    for (int i = T - 1; i >= 1; --i) sub[(size_t)parent[i]] += sub[(size_t)i];

    /* Sort each node's children by ascending subtree size so the HEAVIEST child is visited LAST.
     * That means the parent's saved state can be popped/freed right before descending into the
     * heaviest child, minimizing peak saved-state stack depth: depth(u) <= floor(log2(T)). */
    for (int i = 0; i < T; ++i) {
        auto& ch = children[(size_t)i];
        std::sort(ch.begin(), ch.end(), [&](int a, int b) {
            if (sub[(size_t)a] != sub[(size_t)b]) return sub[(size_t)a] < sub[(size_t)b];
            return a < b;
        });
    }

    plan.ops.reserve((size_t)T);
    int sp = 0;
    int max_sp = 0;

    auto dfs = [&](auto&& self, int u, int load_slot) -> void {
        const auto& ch = children[(size_t)u];
        int save_slot = -1;
        if (ch.size() >= 2) {
            /* Multiple children: save state after stepping u so siblings can restore it. */
            save_slot = sp++;
            if (sp > max_sp) max_sp = sp;
        }
        GdnTreeDfsOp op{};
        op.node = (int8_t)u;
        op.parent = (int8_t)parent[u];
        op.save_slot = (int8_t)save_slot;
        op.load_slot = (int8_t)load_slot;
        plan.ops.push_back(op);

        for (size_t idx = 0; idx < ch.size(); ++idx) {
            const bool is_first = (idx == 0);
            const bool is_last  = (idx + 1 == ch.size());
            /* First child directly inherits u's live state; subsequent children restore save_slot. */
            const int child_load = is_first ? -1 : save_slot;
            if (ch.size() >= 2 && is_last) {
                /* Last (heaviest) child consumes u's saved state: pop stack BEFORE recursing! */
                --sp;
            }
            self(self, ch[idx], child_load);
        }
    };

    dfs(dfs, 0, -1);
    plan.max_stack_depth = max_sp;
    plan.valid = ((int)plan.ops.size() == T);
    return plan;
}

}  // namespace rad
