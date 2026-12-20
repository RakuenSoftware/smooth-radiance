/* responses_store.h -- Stateful OpenAI Responses Store (previous_response_id, persistent
 * shared-parent DAG context, refcounted byte accounting, LRU eviction, strict call-graph
 * normalization, and preserve_thinking inheritance)
 * (ported from Neroued/ninfer src/serve/openai_responses_{store,state}.cpp, Apache-2.0).
 */
#pragma once

#include <algorithm>
#include <cstdint>
#include <list>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace rad::server {

struct ResponseItem {
    std::string type;       /* "message", "reasoning", "function_call", "function_call_output" */
    std::string role;       /* "user", "assistant", "system", "developer" */
    std::string call_id;    /* for function_call / function_call_output */
    std::string name;       /* for function_call */
    std::string content;    /* text / arguments / output payload */

    size_t approx_bytes() const {
        return type.size() + role.size() + call_id.size() + name.size() + content.size() + 64;
    }
};

/* Persistent shared-parent DAG node: responses continuing a previous_response_id share all
 * ancestor nodes in O(1) memory, and refcounted byte tracking avoids double-counting shared prefixes. */
struct ResponseContextNode {
    std::shared_ptr<const ResponseContextNode> parent;
    std::vector<ResponseItem> delta_items;
    size_t delta_bytes = 0;
    uint64_t node_id   = 0;
};

struct StoredResponse {
    std::string response_id;
    std::string previous_response_id;
    std::string model;
    std::string response_json;
    bool        preserve_thinking = false;
    bool        preserve_thinking_semantic_change = false;
    std::shared_ptr<const ResponseContextNode> context;
    size_t      record_bytes = 0;
};

/* Strict call-graph normalization (NInfer openai_responses_state.cpp:41-134):
 * Validates and canonically orders function_call / function_call_output groups so multi-turn
 * agent loops produce deterministic byte-identical prefixes for KV cache reuse:
 *   - Rejects duplicate call_ids, orphan function_call_outputs (with no prior function_call),
 *     and duplicate outputs for the same call_id.
 *   - Canonically places each function_call_output in the exact order of its matching
 *     function_call batch when consecutive outputs arrive out of order. */
inline bool normalize_call_graph(const std::vector<ResponseItem>& items,
                                 std::vector<ResponseItem>& out,
                                 std::string* err_out = nullptr) {
    out.clear();
    out.reserve(items.size());

    std::unordered_set<std::string> known_calls;
    std::unordered_set<std::string> answered_calls;
    std::vector<std::string> pending_order;

    size_t i = 0;
    while (i < items.size()) {
        const auto& it = items[i];
        if (it.type == "function_call") {
            if (it.call_id.empty()) {
                if (err_out) *err_out = "function_call missing call_id";
                return false;
            }
            if (!known_calls.insert(it.call_id).second) {
                if (err_out) *err_out = "duplicate function_call call_id: " + it.call_id;
                return false;
            }
            pending_order.push_back(it.call_id);
            out.push_back(it);
            ++i;
            continue;
        }
        if (it.type == "function_call_output") {
            /* Collect contiguous run of function_call_output items and canonically reorder them
             * to match the emission order of their corresponding function_calls. */
            std::unordered_map<std::string, ResponseItem> batch;
            std::vector<std::string> arrival_order;
            while (i < items.size() && items[i].type == "function_call_output") {
                const auto& oit = items[i];
                if (oit.call_id.empty() || !known_calls.count(oit.call_id)) {
                    if (err_out) *err_out = "orphan function_call_output call_id: " + oit.call_id;
                    return false;
                }
                if (!answered_calls.insert(oit.call_id).second) {
                    if (err_out) *err_out = "duplicate function_call_output call_id: " + oit.call_id;
                    return false;
                }
                batch.emplace(oit.call_id, oit);
                arrival_order.push_back(oit.call_id);
                ++i;
            }
            /* Emit outputs matching pending_order first, then any older answered calls. */
            std::vector<std::string> remaining_pending;
            for (const auto& cid : pending_order) {
                auto bit = batch.find(cid);
                if (bit != batch.end()) {
                    out.push_back(std::move(bit->second));
                    batch.erase(bit);
                } else {
                    remaining_pending.push_back(cid);
                }
            }
            pending_order.swap(remaining_pending);
            for (const auto& cid : arrival_order) {
                auto bit = batch.find(cid);
                if (bit != batch.end()) {
                    out.push_back(std::move(bit->second));
                    batch.erase(bit);
                }
            }
            continue;
        }
        out.push_back(it);
        ++i;
    }
    return true;
}

/* Thread-safe persistent shared-DAG Responses store with bounded records & refcounted bytes. */
class OpenAIResponsesStore {
public:
    OpenAIResponsesStore(size_t max_records = 1024, size_t max_bytes = 256ull * 1024 * 1024)
        : max_records_(max_records), max_bytes_(max_bytes) {}

    static OpenAIResponsesStore& instance() {
        static OpenAIResponsesStore s;
        return s;
    }

    size_t size() const {
        std::lock_guard<std::mutex> lk(mu_);
        return map_.size();
    }

    size_t total_bytes() const {
        std::lock_guard<std::mutex> lk(mu_);
        return total_bytes_;
    }

    /* Resolve preserve_thinking inheritance along a previous_response_id chain.
     * `explicit_opt`: -1 = omitted (inherit parent), 0 = false, 1 = true. */
    bool resolve_thinking_flag(const std::string& prev_id, int explicit_opt,
                               bool* effective_out, bool* semantic_change_out) const {
        std::lock_guard<std::mutex> lk(mu_);
        bool parent_pt = false;
        bool has_parent = false;
        if (!prev_id.empty()) {
            auto it = map_.find(prev_id);
            if (it == map_.end()) return false;
            parent_pt = it->second.rec.preserve_thinking;
            has_parent = true;
        }
        const bool eff = (explicit_opt < 0) ? parent_pt : (explicit_opt != 0);
        if (effective_out) *effective_out = eff;
        if (semantic_change_out) *semantic_change_out = has_parent && (eff != parent_pt);
        return true;
    }

    /* Flatten the full conversation history of `response_id` from root to leaf. */
    bool get_full_items(const std::string& response_id, std::vector<ResponseItem>& out) const {
        std::lock_guard<std::mutex> lk(mu_);
        auto it = map_.find(response_id);
        if (it == map_.end()) return false;
        std::vector<const ResponseContextNode*> chain;
        for (const auto* n = it->second.rec.context.get(); n != nullptr; n = n->parent.get())
            chain.push_back(n);
        std::reverse(chain.begin(), chain.end());
        out.clear();
        for (const auto* n : chain)
            out.insert(out.end(), n->delta_items.begin(), n->delta_items.end());
        return true;
    }

    bool get(const std::string& response_id, StoredResponse* out) {
        std::lock_guard<std::mutex> lk(mu_);
        auto it = map_.find(response_id);
        if (it == map_.end()) return false;
        lru_.splice(lru_.begin(), lru_, it->second.lru_it);
        if (out) *out = it->second.rec;
        return true;
    }

    /* Store a new response (optionally chaining onto `prev_id`). Returns false if `prev_id`
     * is non-empty and not found, or if the single record exceeds `max_bytes_`. */
    bool put(const std::string& response_id, const std::string& prev_id,
             const std::string& model, const std::string& response_json,
             std::vector<ResponseItem> delta_items, int explicit_preserve_thinking = -1) {
        std::lock_guard<std::mutex> lk(mu_);
        if (response_id.empty()) return false;

        std::shared_ptr<const ResponseContextNode> parent_ctx;
        bool parent_pt = false;
        bool has_parent = false;
        if (!prev_id.empty()) {
            auto pit = map_.find(prev_id);
            if (pit == map_.end()) return false;
            parent_ctx = pit->second.rec.context;
            parent_pt = pit->second.rec.preserve_thinking;
            has_parent = true;
        }

        size_t dbytes = 0;
        for (const auto& it : delta_items) dbytes += it.approx_bytes();
        auto node = std::make_shared<ResponseContextNode>();
        node->parent = parent_ctx;
        node->delta_items = std::move(delta_items);
        node->delta_bytes = dbytes;
        node->node_id = ++next_node_id_;

        const size_t rec_bytes = response_id.size() + model.size() + response_json.size() + 128;
        if (max_bytes_ > 0 && (rec_bytes + dbytes) > max_bytes_) return false;

        if (map_.count(response_id)) erase_locked(response_id);

        StoredResponse rec{};
        rec.response_id = response_id;
        rec.previous_response_id = prev_id;
        rec.model = model;
        rec.response_json = response_json;
        rec.preserve_thinking = (explicit_preserve_thinking < 0)
                                    ? parent_pt
                                    : (explicit_preserve_thinking != 0);
        rec.preserve_thinking_semantic_change = has_parent && (rec.preserve_thinking != parent_pt);
        rec.context = node;
        rec.record_bytes = rec_bytes;

        /* Account refcounted unique node bytes along the new chain. */
        ref_chain_locked(node.get(), +1);
        total_bytes_ += rec_bytes;

        lru_.push_front(response_id);
        map_.emplace(response_id, Entry{ std::move(rec), lru_.begin() });

        /* Evict LRU entries while over record or byte cap (never evicting the just-inserted head). */
        while (map_.size() > 1 &&
               ((max_records_ > 0 && map_.size() > max_records_) ||
                (max_bytes_ > 0 && total_bytes_ > max_bytes_))) {
            const std::string victim = lru_.back();
            erase_locked(victim);
        }
        return true;
    }

    bool erase(const std::string& response_id) {
        std::lock_guard<std::mutex> lk(mu_);
        return erase_locked(response_id);
    }

    void clear() {
        std::lock_guard<std::mutex> lk(mu_);
        map_.clear();
        lru_.clear();
        node_refs_.clear();
        total_bytes_ = 0;
    }

private:
    struct Entry {
        StoredResponse rec;
        std::list<std::string>::iterator lru_it;
    };

    void ref_chain_locked(const ResponseContextNode* leaf, int delta) {
        for (const auto* n = leaf; n != nullptr; n = n->parent.get()) {
            auto& rc = node_refs_[n->node_id];
            if (delta > 0) {
                if (rc == 0) total_bytes_ += n->delta_bytes;
                rc += (uint32_t)delta;
            } else if (rc > 0) {
                --rc;
                if (rc == 0) {
                    total_bytes_ -= n->delta_bytes;
                    node_refs_.erase(n->node_id);
                }
            }
        }
    }

    bool erase_locked(const std::string& id) {
        auto it = map_.find(id);
        if (it == map_.end()) return false;
        total_bytes_ -= it->second.rec.record_bytes;
        ref_chain_locked(it->second.rec.context.get(), -1);
        lru_.erase(it->second.lru_it);
        map_.erase(it);
        return true;
    }

    mutable std::mutex mu_;
    size_t max_records_ = 1024;
    size_t max_bytes_   = 256ull * 1024 * 1024;
    size_t total_bytes_ = 0;
    uint64_t next_node_id_ = 0;
    std::list<std::string> lru_;
    std::unordered_map<std::string, Entry> map_;
    std::unordered_map<uint64_t, uint32_t> node_refs_;
};

}  // namespace rad::server
