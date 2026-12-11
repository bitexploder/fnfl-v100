#pragma once

// J14 (docs/J14-mode3-chain.md): cascade CHAIN mode 3 (ngram-then-MTP drafting, --fnfl-cascade-mode chain).
// A chain step builds its WHOLE draft prefix from the host-side ngram lookup and pays ZERO GPU draft passes.
// This header is the pure host-side half: no target, no CUDA, no engine - a test can drive it with a callback.
// The engine half is engine::cascade_chain_step in runtime.cpp, which wires this to the real cascade_lookup
// and the committed ledger; the wiring helper fnfl_arm_cascade_chain mirrors fnfl_arm_adaptive (J12's take-1
// lesson: the switches existed but nothing armed the live state, so the window measured an inert feature).
//
// Semantics (design doc, verbatim rules):
//   * a chain is a PREFIX, never a skip-ahead: link j's key tail is the committed ledger tail (last
//     cascade_ngram tokens, chronological) + the already chosen links s.prop[0 .. j-1]; build link j+1 only
//     from a tail that includes link j; stop at the FIRST lookup miss or gate failure;
//   * the gate is the substitution gate, per link, with NO new thresholds: the longest available key has
//     order >= cascade_min_order AND the entry's observed continuation count >= cascade_lead (cascade_lookup::
//     lookup_subst's own rule - it returns -1 when the LONGEST key found fails either, no fallback to
//     shorter keys);
//   * a chain step proposes at most cascade_chain links AND is still clamped by the same ceilings a speculative
//     step has: never more than max_spec_d (4) rows, never more than budget - 1 verify rows (the verify round
//     is unchanged: 1 target token + the k links, k + 1 <= budget);
//   * k == 0 (first link misses or is ungated): the step's path is today's path unchanged (draft + MTP,
//     substitute hook as configured) - the zero-hit fallback.
//
// The enabling invariant that makes skipping the draft free (fn/runtime/target.h draft-delta contract):
// a draft round runs its d chained steps from position draft_n() WITHOUT advancing draft_n() (it writes
// speculative cells only); only draft_catchup advances the draft ledger, and step_close already calls
// draft_catchup(n_out) after every speculative verify. A step that never calls draft_step leaves draft_n()
// at the committed position, and the existing catch-up advances it by exactly the accepted rows. No
// rollback machinery is needed and none is added.
//
// Ledger purity: chain links are SPECULATION until verified. Only the engine's cascade_sync (fed by committed
// ledger windows, never by proposals) ever calls observe(), so a speculated link can never teach the table.
// This header only reads through the lookup callback.

#include <algorithm>
#include <cstdint>
#include <functional>
#include <vector>

namespace fn::runtime {

// Never more than max_spec_d rows (fn/runtime/runtime.h); kept as its own constant so this header stays
// free of engine includes and CPU-testable.
constexpr int32_t cascade_chain_max = 4;

// Gated successor lookup, callback-shaped exactly like cascade_lookup::lookup_subst(): given the key tail
// (committed ledger tail + already chosen links, chronological), return the successor token, or -1 for
// "no key of any order, or the longest key found is below the gate (order < min_order or count < lead)".
// order_out / lead_out report the LONGEST key found (0 when nothing matched) for the census line.
using cascade_link_lookup = std::function<int32_t(const int32_t * key_tail, int32_t n_tail, int32_t * order_out,
                                                  int32_t * lead_out)>;

struct cascade_chain_out {
    int32_t k = 0;                   // accepted chain length, 0..cap_eff (0: chain miss -> step path unchanged)
    std::vector<int32_t> links;      // the accepted links, chronological (size == k)
    int32_t cap_eff = 0;             // the applied ceiling min(chain_cap, d_max_eff, cascade_chain_max)
    int32_t first_order = 0;         // longest key order behind link 0 (gate self-report; 0 when k == 0)
    int32_t first_lead = 0;          // its observed continuation count
    int32_t miss_at = -1;            // link index where the chain stopped at a miss/gate fail (-1: cap reached)
};

// Build the accepted prefix: link j only after links 0..j-1, stop at the first miss / gate failure, never
// skip ahead, never exceed the ceilings. Dark unless 1 <= cap_eff (chain_cap <= 0 or d_max_eff <= 0 means
// no chain is possible whatever the tail says - the zero-histogram guard for an unarmed arm).
inline cascade_chain_out cascade_chain_build(const int32_t * ledger_tail, int32_t n_tail, int32_t chain_cap,
                                             int32_t d_max_eff, const cascade_link_lookup & lookup) {
    cascade_chain_out out;
    if (chain_cap > 0 && d_max_eff > 0) {
        out.cap_eff = std::min(std::min(chain_cap, d_max_eff), cascade_chain_max);
    }
    if (out.cap_eff < 1 || lookup == nullptr) {
        out.miss_at = 0;
        return out;
    }
    std::vector<int32_t> tail;
    if (n_tail > 0 && ledger_tail != nullptr) {
        tail.assign(ledger_tail, ledger_tail + n_tail);
    }
    for (int32_t j = 0; j < out.cap_eff; ++j) {
        // A link needs a key: no ledger context and no prior link means no lookup at all (cold step -> k 0).
        if (tail.empty()) {
            out.miss_at = j;
            break;
        }
        int32_t order = 0, lead = 0;
        const int32_t tok = lookup(tail.data(), static_cast<int32_t>(tail.size()), &order, &lead);
        if (tok < 0) { // miss or gate fail: the chain is a prefix - stop here, never skip ahead
            out.miss_at = j;
            break;
        }
        if (out.k == 0) {
            out.first_order = order;
            out.first_lead = lead;
        }
        out.links.push_back(tok);
        tail.push_back(tok); // link j+1's key includes link j
        ++out.k;
    }
    return out;
}

// J17 (docs/J17-band-conditional-chain.md): the band gate on --fnfl-cascade-chain-min-gen. Host-side chain
// drafting is permitted for a step only once the current completion has already produced at least min_gen
// tokens. The boundary is >= and the decision is made ONCE per step (the engine evaluates it at the head of
// its chain hook, before cascade_chain_build's link loop, so it can never drift mid-batch). min_gen 0 (the
// default) is open at every step including gen_so_far 0: today's chain behavior, byte for byte - the knob is
// inert by default. gen_so_far is NEVER negative (the engine's own per-completion counter, slot_rt::n_gen),
// so min_gen <= 0 is open unconditionally. Closed: the hook returns k 0 and the step takes its arm's incumbent
// path (draft + substitute hook as configured) - never a half-chain state.
inline bool cascade_chain_gate_open(int32_t gen_so_far, int32_t min_gen) {
    return gen_so_far >= min_gen;
}

// Wiring state (the engine arms this from engine_config at init and at every cascade hook call, mirroring
// fnfl_arm_adaptive): dark unless cascade n-grams are ON and cascade_mode == 3 (chain). Modes 0/1/2 arm with
// cap_eff 0, so no chain output is possible and no telemetry can appear - the take-1 zero-histogram guard.
struct cascade_chain_state {
    bool armed = false;     // cascade on AND mode 3
    int32_t cap = 0;        // effective chain ceiling (0: dark); clamped to 1..cascade_chain_max when armed
    int32_t min_order = 0;  // copy of the (possibly gate-adapted) substitution gate order, census only
    int32_t lead = 0;       // copy of the substitution gate lead, census only
    int32_t min_gen = 0;    // J17: copy of --fnfl-cascade-chain-min-gen (0: the gate is open everywhere)
    int32_t last_order = 0; // the last build's first accepted link: longest key order / lead (census only,
    int32_t last_lead = 0;  //   the engine copies them into step_info::cascade_order / cascade_lead)
    bool dark() const { return !armed || cap < 1; }
};

// The J17 chain_min_gen parameter (default 0: the pre-J17 calls compile unchanged and arm an always-open gate,
// i.e. today's behavior) is read at init/rebind only - the same discipline as cascade_chain / cascade_min_order
// / cascade_lead. Negative config values clamp to 0 (the CLI refuses them; the engine clamps anyway).
inline void fnfl_arm_cascade_chain(cascade_chain_state & st, int32_t cascade_ngram, int32_t cascade_mode,
                                   int32_t cascade_chain, int32_t cascade_min_order, int32_t cascade_lead,
                                   int32_t chain_min_gen = 0) {
    st.armed = cascade_ngram > 0 && cascade_mode == 3;
    st.cap = st.armed ? std::clamp(cascade_chain, 1, cascade_chain_max) : 0;
    st.min_order = cascade_min_order;
    st.lead = cascade_lead;
    st.min_gen = std::max(0, chain_min_gen);
}

// The committed-links account (engine step_leave and the server census use THIS rule, single source): a chain
// link j (0-based) is committed iff it was verified (j < accepted drafts a) AND its token survived an EOS cut
// (the verify round keeps out[0 .. n_out-1]; link j's token is out[j+1], so j + 1 <= n_out - 1). A chain
// accepted "mid-way" (a < k) commits exactly the accepted prefix - links accepted only if verified.
inline int32_t cascade_chain_committed(int32_t k, int32_t a, int32_t n_out) {
    if (k <= 0) {
        return 0;
    }
    return std::max(0, std::min(std::min(k, a), n_out - 1));
}

} // namespace fn::runtime
