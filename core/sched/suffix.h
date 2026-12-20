/* suffix.h -- SuffixDecoding's proposal for a hybrid step selector (--draft-suffix, docs/GUIDE.md).
 *
 * SuffixDecoding (Oliaro et al., arXiv 2411.04975) drafts from a suffix tree of earlier text: for
 * the longest suffix of the current context that occurred before, it expands the tokens that
 * followed, each node scored by the product of its followers' frequencies (D, the expected number of
 * accepted tokens along its path). Here the tree is the per-request one (prompt ++ output of this
 * request; no tree over other requests), reduced to what a chain needs:
 *
 *   - the earlier occurrence comes from the existing NgramIndex (the --spec-ngram matcher): the
 *     latest earlier occurrence of the longest recurring suffix of `min_match..min_match+3` tokens;
 *   - the frequency rule comes from two count tables over `min_match`-token contexts: how often a
 *     context was followed by anything, and by each token. A proposal token at depth j has
 *     C_j = count(context_j + token_j) / count(context_j) with context_j the last `min_match`
 *     tokens of the sequence extended by the proposal so far, and the chain is cut where its path
 *     score D_j = prod C_i falls under `min_score`.
 *
 * It is a heuristic and only that: every proposed token is verified (the sampler's own draw must
 * equal it), so a collision in the tables, a stale count or a wrong match changes how many tokens a
 * step lands, never which tokens come out. The tables key on 64-bit hashes and store 32 bits of the
 * key; a clash merges two contexts' counts.
 *
 * The index is incremental: each call indexes the tokens committed since the last one, prompt
 * included at the first, so a sequence is indexed once over its lifetime. Memory is about 8 bytes a
 * token per table and per NgramIndex pattern length (4 lengths).
 */
#pragma once
#include "ngram.h"

#include <algorithm>
#include <cstdint>
#include <string>
#include <vector>

namespace rad {

/* Polynomial numeric-progression drafter (Strata suffix_drafter.cpp).
 *
 * Scans the trailing window (up to 400 tokens) of `seq` for alternating decimal-digit runs
 * (single-digit tokens `digit0 .. digit0+9`) and repeating separator templates with column period
 * `p` in [1..8]. Fits each numeric column to a degree 0..3 polynomial via backward differences,
 * preserves fixed zero-padding widths, and drafts up to `max_k` upcoming tokens into `out`.
 * Pure heuristic: every drafted token is verified against the target distribution. */
inline int numeric_progression_draft(const TokenSeq& seq, int32_t digit0, int max_k, int32_t* out) {
    const int64_t n = seq.size();
    if (digit0 < 0 || n < 8 || max_k <= 0 || !out) return 0;
    auto is_digit = [digit0](int32_t t) { return t >= digit0 && t < digit0 + 10; };

    struct Seg { int64_t s, e; bool num; };
    struct ColFit {
        bool ok = false;
        int deg = 0;
        int at = -1;
        long long tab[4] = { 0, 0, 0, 0 };
        long long advance() {
            for (int k = deg - 1; k >= 0; --k) tab[k] += tab[k + 1];
            return tab[0];
        }
    };
    auto fit_column = [](const std::vector<long long>& v, ColFit& f) -> bool {
        const int t = (int)v.size();
        if (t < 3 || t > 8) return false;
        long long lvl[4][8];
        int len[4];
        for (int i = 0; i < t; ++i) lvl[0][i] = v[(size_t)i];
        len[0] = t;
        for (int k = 1; k < 4; ++k) {
            len[k] = std::max(0, len[k - 1] - 1);
            for (int i = 0; i < len[k]; ++i) lvl[k][i] = lvl[k - 1][i + 1] - lvl[k - 1][i];
        }
        for (int deg = 0; deg < 4; ++deg) {
            const int need = (deg == 0) ? 3 : (deg + 2);
            if (t < need || len[deg] < 2) continue;
            bool constant = true;
            for (int i = 1; i < len[deg]; ++i) constant = constant && (lvl[deg][i] == lvl[deg][0]);
            if (!constant) continue;
            f.ok = true;
            f.deg = deg;
            for (int k = 0; k <= deg; ++k) f.tab[k] = lvl[k][len[k] - 1];
            return true;
        }
        return false;
    };

    const int64_t W = std::min<int64_t>(n, 400);
    std::vector<Seg> segs;
    segs.reserve(96);
    for (int64_t i = n - W; i < n; ) {
        const bool d = is_digit(seq[i]);
        int64_t j = i + 1;
        while (j < n && is_digit(seq[j]) == d) ++j;
        segs.push_back({ i, j, d });
        i = j;
    }
    if (segs.size() > 1) segs.erase(segs.begin());   /* drop possibly clipped leading segment */

    std::vector<int> ns;
    for (size_t k = 0; k < segs.size(); ++k)
        if (segs[k].num) ns.push_back((int)k);
    const int m = (int)ns.size();
    if (m < 4) return 0;

    const bool ends_num = segs.back().num;
    const int kn = ends_num ? (m - 1) : m;
    std::vector<long long> val((size_t)kn, -1);
    for (int i = 0; i < kn; ++i) {
        const Seg& g = segs[(size_t)ns[(size_t)i]];
        if (g.e - g.s > 12) continue;
        long long x = 0;
        for (int64_t j = g.s; j < g.e; ++j) x = x * 10 + (seq[j] - digit0);
        val[(size_t)i] = x;
    }

    auto sep_len = [&](int i) { const Seg& g = segs[(size_t)(ns[(size_t)i] + 1)]; return (int)(g.e - g.s); };
    auto sep_tok = [&](int i, int j) { return seq[segs[(size_t)(ns[(size_t)i] + 1)].s + j]; };
    auto sep_eq = [&](int a, int b) {
        if (sep_len(a) != sep_len(b)) return false;
        for (int j = 0; j < sep_len(a); ++j)
            if (sep_tok(a, j) != sep_tok(b, j)) return false;
        return true;
    };

    for (int p = 1; p <= 8; ++p) {
        if (m < 3 * p + 1) break;
        bool same = true;
        for (int i = m - 1 - 2 * p; i <= m - 2 && same; ++i) same = sep_eq(i, i - p);
        if (!same) continue;

        auto tsep = [&](int c) {
            int j = m - 2;
            while (j >= 0 && j % p != c) --j;
            return j;
        };
        ColFit fits[8];
        bool fitted[8] = {};
        int pad_width[8] = {};
        for (int c = 0; c < p; ++c) {
            std::vector<long long> v;
            int last = -1, col_w = -1;
            bool same_w = true, has_lz = false;
            for (int i = kn - 1; i >= 0 && (int)v.size() < 6; --i) {
                if (i % p != c) continue;
                if (val[(size_t)i] < 0) { v.clear(); break; }
                if (last < 0) last = i;
                const Seg& g = segs[(size_t)ns[(size_t)i]];
                const int w = (int)(g.e - g.s);
                if (col_w < 0) col_w = w;
                else if (w != col_w) same_w = false;
                if (w > 1 && seq[g.s] == digit0) has_lz = true;
                v.push_back(val[(size_t)i]);
            }
            std::reverse(v.begin(), v.end());
            if (last >= 0 && fit_column(v, fits[c])) {
                fits[c].at = last;
                fitted[c] = true;
                if (same_w && has_lz && col_w >= 2) pad_width[c] = col_w;
            }
        }
        auto fmt_num = [&](int c, long long x) {
            std::string d = std::to_string(x);
            if (pad_width[c] > (int)d.size())
                d.insert(d.begin(), (size_t)(pad_width[c] - (int)d.size()), '0');
            return d;
        };
        auto number_at = [&](int idx, long long& x) {
            const int c = idx % p;
            if (!fitted[c]) return false;
            ColFit& f = fits[c];
            while (f.at < idx) { x = f.advance(); f.at += p; }
            return x >= 0;
        };

        std::vector<int32_t> toks;
        int idx = m - 1;
        if (ends_num) {
            long long x = 0;
            if (!number_at(idx, x)) continue;
            const std::string d = fmt_num(idx % p, x);
            const Seg& g = segs.back();
            const int lp = (int)(g.e - g.s);
            if ((int)d.size() < lp) continue;
            bool pre = true;
            for (int j = 0; j < lp && pre; ++j) pre = (d[(size_t)j] - '0') == (seq[g.s + j] - digit0);
            if (!pre) continue;
            for (size_t j = (size_t)lp; j < d.size(); ++j) toks.push_back(digit0 + (d[j] - '0'));
            const int t = tsep(idx % p);
            if (t < 0) continue;
            for (int j = 0; j < sep_len(t); ++j) toks.push_back(sep_tok(t, j));
        } else {
            const int t = tsep(idx % p);
            if (t < 0) continue;
            const Seg& g = segs.back();
            const int lp = (int)(g.e - g.s);
            if (lp > sep_len(t)) continue;
            bool pre = true;
            for (int j = 0; j < lp && pre; ++j) pre = (seq[g.s + j] == sep_tok(t, j));
            if (!pre) continue;
            for (int j = lp; j < sep_len(t); ++j) toks.push_back(sep_tok(t, j));
        }
        while ((int)toks.size() < max_k) {
            ++idx;
            long long x = 0;
            if (!number_at(idx, x)) break;
            const std::string d = fmt_num(idx % p, x);
            for (char ch : d) toks.push_back(digit0 + (ch - '0'));
            const int t = tsep(idx % p);
            if (t < 0) break;
            for (int j = 0; j < sep_len(t); ++j) toks.push_back(sep_tok(t, j));
        }
        const int k = std::min<int>(max_k, (int)toks.size());
        if (k <= 0) continue;
        for (int i = 0; i < k; ++i) out[i] = toks[(size_t)i];
        return k;
    }
    return 0;
}

class SuffixIndex {
public:
    /* NgramIndex tries pattern lengths min_match .. min_match + kExtra, longest first: the proposal
     * follows the latest occurrence of the longest recurring suffix in that range. */
    enum { kExtra = 3, kMaxK = 12 };

    /* Forget the sequence; `owner` is the request id the next lookups are for. */
    void reset(uint64_t owner = 0) {
        ix_.reset(owner);
        followed_.clear();
        follow_.clear();
        filled_ = 0;
        k_ = 0;
    }
    uint64_t owner() const { return ix_.owner(); }

    struct Out {
        int   n = 0;          /* tokens proposed */
        int   match = 0;      /* how far the match behind the proposal runs back (>= min_match) */
        float score = 0.0f;   /* D of the last proposed node: the chance the whole chain is taken */
        float expect = 0.0f;  /* sum of D along the chain: expected accepted tokens */
    };

    /* The proposal for `seq`: at most `max_rows` tokens into `out` (the index is brought up to the
     * sequence first). n == 0 when the last `min_match` tokens did not occur before, or the first
     * token's own score is under `min_score`. When `digit0 >= 0` and exact suffix matching yields
     * no proposal, falls back to `numeric_progression_draft`. 1 <= min_match <= kMaxK. */
    Out propose(const TokenSeq& seq, uint64_t owner, int min_match, int max_rows, float min_score,
                int32_t* out, int32_t digit0 = -1) {
        Out r;
        if (min_match < 1 || min_match > kMaxK || max_rows < 1 || seq.size() <= min_match) return r;
        if (ix_.owner() != owner || k_ != min_match) { reset(owner); k_ = min_match; }
        const int64_t L = seq.size();
        if (L < filled_) { reset(owner); k_ = min_match; }
        index_to(seq, L);
        int match = 0;
        const int n = ix_.propose(seq, min_match, min_match + kExtra, max_rows, out, &match, 64);
        int m = 0;
        float d = 1.0f, sum = 0.0f;
        if (n > 0) {
            /* Score the chain: the context moves forward over the proposal's own tokens. */
            int32_t win[kMaxK];
            for (int i = 0; i < k_; ++i) win[i] = seq[L - k_ + i];
            for (; m < n; ++m) {
                const uint64_t h = hash_ctx(win, k_);
                const uint32_t a = followed_.get(h);
                const uint32_t b = follow_.get(mix(h, (uint64_t)(uint32_t)out[m]));
                if (a == 0 || b == 0) break;                   /* a path the history never took */
                const float c = (float)b / (float)a;
                if (d * c < min_score) break;
                d *= c;
                sum += d;
                for (int i = 0; i + 1 < k_; ++i) win[i] = win[i + 1];
                win[k_ - 1] = out[m];
            }
        }
        if (m == 0 && digit0 >= 0) {
            const int nk = numeric_progression_draft(seq, digit0, max_rows, out);
            if (nk > 0) {
                r.n = nk;
                r.match = min_match + kExtra;
                r.score = 0.90f;
                r.expect = (float)nk * 0.90f;
                return r;
            }
        }
        r.n = m;
        r.match = match;
        r.score = m > 0 ? d : 0.0f;
        r.expect = sum;
        return r;
    }

    int64_t indexed() const { return filled_; }
    size_t  bytes() const { return ix_.bytes() + (followed_.t.capacity() + follow_.t.capacity()) * 8; }

private:
    /* Open addressing; an entry is key (the high 32 bits of a 64-bit hash, never 0) << 32 | count.
     * The probe starts from the stored key, so a rehash needs nothing else. */
    struct Table {
        std::vector<uint64_t> t;
        uint64_t mask = 0;
        int64_t  n = 0;
        void clear() { t.clear(); t.shrink_to_fit(); mask = 0; n = 0; }
        static uint32_t key_of(uint64_t h) { return (uint32_t)(h >> 32) | 1u; }
        static uint64_t start(uint32_t key) { return ((uint64_t)key * 0x9e3779b97f4a7c15ull) >> 29; }
        uint32_t get(uint64_t h) const {
            if (t.empty()) return 0;
            const uint32_t key = key_of(h);
            for (uint64_t i = start(key) & mask;; i = (i + 1) & mask) {
                const uint64_t e = t[i];
                if (e == 0) return 0;
                if ((uint32_t)(e >> 32) == key) return (uint32_t)e;
            }
        }
        void bump(uint64_t h) {
            if (t.empty() || (uint64_t)(n + 1) * 2 > mask + 1) grow();
            const uint32_t key = key_of(h);
            for (uint64_t i = start(key) & mask;; i = (i + 1) & mask) {
                uint64_t& e = t[i];
                if (e == 0) { e = (uint64_t)key << 32 | 1u; ++n; return; }
                if ((uint32_t)(e >> 32) == key) { if ((uint32_t)e != 0xffffffffu) ++e; return; }
            }
        }
        void grow() {
            std::vector<uint64_t> old;
            old.swap(t);
            const uint64_t cap = old.empty() ? 1024 : (mask + 1) * 2;
            t.assign(cap, 0);
            mask = cap - 1;
            for (uint64_t e : old) {
                if (!e) continue;
                for (uint64_t i = start((uint32_t)(e >> 32)) & mask;; i = (i + 1) & mask)
                    if (t[i] == 0) { t[i] = e; break; }
            }
        }
    };

    NgramIndex ix_;
    Table      followed_;    /* a k-token context -> how many times anything followed it */
    Table      follow_;      /* a k-token context and a token -> how many times that token did */
    int64_t    filled_ = 0;  /* positions < filled_ are counted */
    int        k_ = 0;

    static uint64_t mix(uint64_t h, uint64_t v) {
        h ^= v + 0x9e3779b97f4a7c15ull + (h << 6) + (h >> 2);
        h *= 0xff51afd7ed558ccdull;
        h ^= h >> 32;
        return h;
    }
    static uint64_t hash_ctx(const int32_t* t, int k) {
        uint64_t h = 0x84222325cbf29ce4ull;
        for (int i = 0; i < k; ++i) h = mix(h, (uint64_t)(uint32_t)t[i]);
        return h;
    }
    /* Count, for every position e in [filled_, upto) with k tokens before it, the context
     * seq[e-k..e-1] followed by seq[e]. */
    void index_to(const TokenSeq& seq, int64_t upto) {
        int32_t win[kMaxK];
        for (int64_t e = filled_ < k_ ? k_ : filled_; e < upto; ++e) {
            for (int i = 0; i < k_; ++i) win[i] = seq[e - k_ + i];
            const uint64_t h = hash_ctx(win, k_);
            followed_.bump(h);
            follow_.bump(mix(h, (uint64_t)(uint32_t)seq[e]));
        }
        filled_ = upto;
    }
};

}  /* namespace rad */
