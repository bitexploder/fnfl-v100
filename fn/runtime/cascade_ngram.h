#pragma once

// J10-T5b (STATUS <internal-notes> s6): the cascade lookup draft.
//
// A bounded HOST n-gram table over the slot's own sequence (prompt + committed generated tokens). After the MTP
// chain's d proposals (step_propose), a candidate found here extends the verified run by one row (s.d widened to
// at most min(max_spec_d, budget - 1)); the verify round accepts it on the target's own verdict, so a wrong
// candidate costs a row and never a token. The measurement behind it: the lookup extension after an already
// matched run carries q 2.311 tokens/step against a break-even 0.458 (out/20261126-t5a-cascade-d3/).
//
// Off (--fnfl-cascade-ngram 0, the default) is today's behaviour exactly: nothing here is built, consulted or
// passed. On, the table costs host memory only (a cap of entries per order; prod already proves host per-step
// work fits the step budget via the PLE gather, ple_host.cpp).
//
// The keys hash like the PLE gather keys (a token^i multiplier mix into 64 bits, ple_host.cpp ple_row_indices):
// a collision between two keys costs at most one wasted verify row (the target's verdict decides everything),
// never a wrong token.
//
// The candidate rule mirrors the measured replay (out/20261126-t5a-cascade-d3/t5a_cascade_d3.py): the LONGEST
// available suffix key (order .. 1) decides the candidate. Its argmax must have been seen at least min_count2
// times for keys of order 1 and 2 (one-occurrence noise is not a draft) and at least once for keys of order 3+
// (long keys are already specific). The replay saw P(next predictable) 0.428 and the after-a-matched-run q at
// this strictness.

#include <array>
#include <cstdint>
#include <unordered_map>
#include <vector>

namespace fn::runtime {

struct cascade_lookup {
    static constexpr int32_t k_orders = 4; // keys of 1 .. 4 tokens (max_spec_d): the widest the row could need

    // 0: off. Set by engine::step from engine_config::cascade_ngram before the first step of a shape.
    int32_t order       = 0;
    int32_t cap         = 150000; // entries kept per order
    int32_t min_count2  = 2;      // the threshold for keys of order 1 and 2
    // J10-C (substitute): the gate a candidate must clear to REPLACE a paid MTP draft slot: a key of at least
    // subst_min_order tokens whose argmax holds a lead of at least subst_lead (the entry's count already is the
    // argmax's successor margin). Set by the engine from engine_config::cascade_min_order / cascade_lead.
    int32_t subst_min_order = 2;
    int32_t subst_lead      = 2;

    struct entry {
        int32_t tok = -1;   // the argmax successor
        int32_t count = 0;  // its LEAD: +1 a time its successor was seen, -1 a time another one was (0: no lead)
    };
    std::array<std::unordered_map<uint64_t, entry>, k_orders> m;

    static uint64_t mix(const int32_t * key, int32_t k) {
        uint64_t h = 0x9e3779b97f4a7c15ull ^ uint64_t(k) * 0xff51afd7ed558ccdull;
        for (int32_t i = 0; i < k; ++i) {
            h ^= uint64_t(uint32_t(key[i])) * (0x9e3779b97f4a7c15ull + uint64_t(i + 1) * 0xc2b2ae3d27d4eb4full);
            h *= 0x100000001b3ull;
        }
        return h;
    }

    void reset() {
        for (auto & o : m) {
            o.clear();
        }
    }

    // Observe the transitions whose NEXT token is seq[i] for i in [from, to). Transitions whose next token is an
    // end-of-generation ID are not kept (STATUS s6 T5b: the table excludes the EOG ids; the engine's end rule
    // stays step_cut's alone). Keys reach back only over tokens that exist (i - k >= 0), like the replay's add().
    // Entries stop at cap per order (counts of known keys keep growing).
    void observe(const int32_t * seq, int64_t from, int64_t to, const std::vector<int32_t> & eog) {
        if (order <= 0 || to <= from) {
            return;
        }
        for (int64_t i = from; i < to; ++i) {
            const int32_t nxt = seq[i];
            bool eog_token = false;
            for (const int32_t e : eog) {
                if (e == nxt) {
                    eog_token = true;
                    break;
                }
            }
            if (eog_token) {
                continue;
            }
            const int32_t kk = std::min(order, k_orders);
            for (int32_t k = 1; k <= kk; ++k) {
                if (i - k < 0) {
                    break;
                }
                auto & o = m[size_t(k - 1)];
                const uint64_t h = mix(seq + (i - k), k); // the key: the k tokens just before seq[i], seq[i] excluded
                auto it = o.find(h);
                if (it != o.end()) {
                    if (it->second.tok == nxt) {
                        ++it->second.count;
                    } else if (it->second.count > 0 && --it->second.count == 0) {
                        it->second.tok = nxt; // the argmax lost its lead to another successor
                    }
                    continue;
                }
                if (int64_t(o.size()) < cap) {
                    o.emplace(h, entry{nxt, 1});
                }
            }
        }
    }

    // The candidate for the token after tail[0 .. n_tail - 1]: the longest available key decides (the replay's
    // strict rule); -1 when no key has an entry or the argmax is under its threshold.
    int32_t lookup(const int32_t * tail, int32_t n_tail) const {
        const int32_t kk = std::min(order, std::min(k_orders, n_tail));
        for (int32_t k = kk; k >= 1; --k) {
            auto it = m[size_t(k - 1)].find(mix(tail + (n_tail - k), k));
            if (it == m[size_t(k - 1)].end()) {
                continue; // the longest key without an entry: a shorter key may have one
            }
            const int32_t need = k <= 2 ? min_count2 : 1;
            return it->second.count >= need ? it->second.tok : -1;
        }
        return -1;
    }

    // J10-C (substitute): the candidate for the chain's last draft slot. The longest available key decides, like
    // lookup()'s strict rule, and the candidate must clear the substitution gate (key order >= subst_min_order,
    // argmax lead >= subst_lead). A candidate under the gate fires nothing (the MTP slot stands); order_out and
    // lead_out report the fired key for telemetry. -1 with no gated candidate.
    int32_t lookup_subst(const int32_t * tail, int32_t n_tail, int32_t * order_out, int32_t * lead_out) const {
        const int32_t kk = std::min(order, std::min(k_orders, n_tail));
        for (int32_t k = kk; k >= 1; --k) {
            auto it = m[size_t(k - 1)].find(mix(tail + (n_tail - k), k));
            if (it == m[size_t(k - 1)].end()) {
                continue; // the longest key without an entry: a shorter key may have one
            }
            if (k < subst_min_order || it->second.count < subst_lead) {
                return -1; // not confident enough to replace a paid MTP slot: the longest key decides alone
            }
            if (order_out != nullptr) {
                *order_out = k;
            }
            if (lead_out != nullptr) {
                *lead_out = it->second.count;
            }
            return it->second.tok;
        }
        return -1;
    }

    int64_t entries() const {
        int64_t n = 0;
        for (const auto & o : m) {
            n += int64_t(o.size());
        }
        return n;
    }

    // A live upper bound of the table's bytes (buckets + nodes), for the request line's host-memory account.
    size_t bytes() const {
        size_t b = 0;
        for (const auto & o : m) {
            b += (o.bucket_count() * sizeof(void *) + o.size() * sizeof(entry) * 2) + 64;
        }
        return b;
    }
};

} // namespace fn::runtime
