// J14 (docs/J14-mode3-chain.md): CPU-only regression test for cascade CHAIN mode 3 (ngram-then-MTP drafting).
// No GPU, no model, no llama libs: the chain half (fn/runtime/cascade_chain.h) and the real gate table
// (fn/runtime/cascade_ngram.h) are header-only. Covers the design's invariants:
//   1. chain bounds: k <= min(cascade_chain, d_max_eff, max_spec_d); dark ceilings give k 0;
//   2. first-miss stop: the chain is a prefix - it stops at the first lookup miss / gate failure and never
//      skip-aheads (recorded key tails prove the prefix rule link j+1 = ledger tail + links 0..j);
//   3. zero-hit fallback: k 0 produces nothing (empty links, one lookup at most) - the step's non-chain path
//      is what step_propose runs unchanged;
//   4. the wiring guard (the J12/w226 take-1 lesson): the REAL helper fnfl_arm_cascade_chain drives the live
//      state from the config at init and at every rebind - the chain is DARK (cap 0, zero lookups, zero
//      output) unless cascade is on AND mode 3; out-of-range chain knobs clamp 1..4;
//   5. ledger purity: a speculated link never enters the n-gram table - a build leaves the table's entries
//      unchanged, only observe() (the committed path) can teach it;
//   6. "a chain link is accepted only if verified": the committed-links rule truncates at the accepted
//      prefix a and at an EOS cut (link j's token is out[j+1], so n_out - 1 bounds it);
//   7. off-invariance at the wiring level: modes 0/1/2 (the append/substitute/off arms) leave the chain dark
//      with a cap of 0, so no chain output or telemetry is possible in them;
//   8. J17 band gate (--fnfl-cascade-chain-min-gen, cascade_chain_gate_open): the >= boundary exact at the
//      candidate values {0, 256, 512}, inert default (N 0 == today's chain behavior at every step), gate
//      refusal costs zero lookups, one evaluation per step (never inside the link loop), the witness rule
//      (first chained step records the completion's generated count), and dark arms never evaluate or count
//      the gate (invisible off / append / substitute). CPU-only, no GPU, no server boot, no model.
#include "fn/runtime/cascade_chain.h"
#include "fn/runtime/cascade_ngram.h"

#include <cstdio>
#include <functional>
#include <vector>

using namespace fn::runtime;

static int n_pass = 0;
static int n_fail = 0;

static void expect(bool ok, const char * what) {
    if (ok) {
        ++n_pass;
    } else {
        ++n_fail;
        printf("FAIL: %s\n", what);
    }
}

// a lookup that succeeds forever (token = 100 + tail length): bounds probes
static int32_t always_hit(const int32_t * tail, int32_t n_tail, int32_t * order_out, int32_t * lead_out) {
    if (order_out != nullptr) {
        *order_out = std::min(4, n_tail);
    }
    if (lead_out != nullptr) {
        *lead_out = 9;
    }
    return 100 + n_tail;
}

// wraps a lookup and records every key tail + the call count (prefix-rule / no-skip-ahead evidence)
struct probe {
    cascade_link_lookup inner;
    std::vector<std::vector<int32_t>> tails;
    int calls = 0;
    cascade_link_lookup fn() {
        return [this](const int32_t * tail, int32_t n_tail, int32_t * o, int32_t * l) {
            ++calls;
            tails.emplace_back(tail, tail + n_tail);
            return inner(tail, n_tail, o, l);
        };
    }
};

int main() {
    const std::vector<int32_t> no_eog;

    // corpus A: [10,11,12,101,102,103] x 4 - each link key's argmax holds a lead of 4 (the gate: order 3, lead 1)
    const std::vector<int32_t> corpus_a = {10, 11, 12, 101, 102, 103,
                                           10, 11, 12, 101, 102, 103,
                                           10, 11, 12, 101, 102, 103,
                                           10, 11, 12, 101, 102, 103};
    auto table_a = [&no_eog, &corpus_a](int32_t min_order, int32_t lead) {
        cascade_lookup t;
        t.order = 4;
        t.subst_min_order = min_order;
        t.subst_lead = lead;
        t.observe(corpus_a.data(), 0, int64_t(corpus_a.size()), no_eog);
        return t;
    };

    // 1) chain bounds ------------------------------------------------------------------
    {
        const std::vector<int32_t> tail = {10, 11, 12};
        cascade_link_lookup hit = always_hit;
        const cascade_chain_out a = cascade_chain_build(tail.data(), 3, 4, 4, hit);
        expect(a.k == 4 && a.cap_eff == 4 && a.miss_at == -1 && int32_t(a.links.size()) == 4,
               "bounds: chain_cap 4, d_max_eff 4 -> k 4 (the row ceiling max_spec_d)");
        const cascade_chain_out b = cascade_chain_build(tail.data(), 3, 10, 10, hit);
        expect(b.k == 4 && b.cap_eff == 4, "bounds: knobs above max_spec_d clamp to 4 (never more rows than the plain step's)");
        const cascade_chain_out c = cascade_chain_build(tail.data(), 3, 2, 4, hit);
        expect(c.k == 2 && c.cap_eff == 2, "bounds: cascade_chain 2 caps k at 2 (--fnfl-cascade-chain 2)");
        const cascade_chain_out d = cascade_chain_build(tail.data(), 3, 4, 2, hit);
        expect(d.k == 2 && d.cap_eff == 2, "bounds: d_max_eff 2 (budget 3) caps k at 2 (k + 1 <= budget unchanged)");
        const cascade_chain_out e = cascade_chain_build(tail.data(), 3, 0, 4, hit);
        expect(e.k == 0 && e.cap_eff == 0 && e.miss_at == 0 && e.links.empty(),
               "bounds: chain_cap 0 is dark - k 0 whatever the table says (budget 1: generate-only step unchanged)");
        const cascade_chain_out f = cascade_chain_build(tail.data(), 3, 4, 0, hit);
        expect(f.k == 0 && f.cap_eff == 0 && f.miss_at == 0, "bounds: d_max_eff 0 (no speculative budget) -> k 0");
    }

    // 2) first-miss stop, prefix rule, never skip ahead ---------------------------------
    {
        cascade_lookup tbl = table_a(3, 1);
        probe p{ [tbl](const int32_t * t, int32_t n, int32_t * o, int32_t * l) { return tbl.lookup_subst(t, n, o, l); }, {}, 0 };
        const std::vector<int32_t> tail = {10, 11, 12};
        const cascade_chain_out a = cascade_chain_build(tail.data(), 3, 4, 4, p.fn());
        expect(a.k == 4 && a.links[0] == 101 && a.links[1] == 102 && a.links[2] == 103 && a.links[3] == 10,
               "real table: links 101,102,103 then 10 (cyclic corpus), capped at max_spec_d 4");
        expect(p.calls == 4 && p.tails.size() == 4, "prefix rule: exactly one lookup per link, no extra probing");
        expect(p.tails[0] == std::vector<int32_t>({10, 11, 12}) &&
               p.tails[1] == std::vector<int32_t>({10, 11, 12, 101}) &&
               p.tails[2] == std::vector<int32_t>({10, 11, 12, 101, 102}) &&
               p.tails[3] == std::vector<int32_t>({10, 11, 12, 101, 102, 103}),
               "prefix rule: link j+1's key tail = ledger tail + links 0..j (chronological)");
        expect(a.first_order == 3 && a.first_lead == 4, "census: the first link's key order/lead reported (order 3, lead 4)");

        // corpus B: 102 followed by 103 once and by 7 once -> the argmax's lead drops to 0 -> gate fails at link 2
        const std::vector<int32_t> corpus_b = {10, 11, 12, 101, 102, 103, 10, 11, 12, 101, 102, 7};
        cascade_lookup tb;
        tb.order = 4;
        tb.subst_min_order = 3;
        tb.subst_lead = 1;
        tb.observe(corpus_b.data(), 0, int64_t(corpus_b.size()), no_eog);
        probe q{ [tb](const int32_t * t, int32_t n, int32_t * o, int32_t * l) { return tb.lookup_subst(t, n, o, l); }, {}, 0 };
        const cascade_chain_out b = cascade_chain_build(tail.data(), 3, 4, 4, q.fn());
        expect(b.k == 2 && b.miss_at == 2 && b.links[0] == 101 && b.links[1] == 102,
               "first-miss stop: gate failure at link 2 (lead 0 < 1) ends the chain at k 2");
        expect(q.calls == 3 && q.tails[2] == std::vector<int32_t>({10, 11, 12, 101, 102}),
               "no skip-ahead: the miss is probed once and the build stops - no lookup ever keys past the miss");
        expect(tb.lookup_subst(tail.data(), 3, nullptr, nullptr) == 101,
               "the corpus still holds a successor reachable only by SKIP-AHEAD (103 after 102): the chain must not take it");
    }

    // 3) zero-hit fallback -------------------------------------------------------------
    {
        // gate order 4: the longest key found at link 0 is order 3 -> ungated -> k 0 (no fallback to shorter keys)
        cascade_lookup tbl = table_a(4, 1);
        probe p{ [tbl](const int32_t * t, int32_t n, int32_t * o, int32_t * l) { return tbl.lookup_subst(t, n, o, l); }, {}, 0 };
        const std::vector<int32_t> tail = {10, 11, 12};
        const cascade_chain_out a = cascade_chain_build(tail.data(), 3, 3, 4, p.fn());
        expect(a.k == 0 && a.links.empty() && a.miss_at == 0 && a.first_order == 0 && a.first_lead == 0,
               "zero-hit fallback: link 0 ungated (order 3 < gate 4) -> k 0, empty links, no census report");
        expect(p.calls == 1, "zero-hit fallback: the miss costs a single lookup - the step then runs today's path unchanged");

        // cold ledger (no committed context to key on)
        probe q{ [tbl](const int32_t * t, int32_t n, int32_t * o, int32_t * l) { return tbl.lookup_subst(t, n, o, l); }, {}, 0 };
        const cascade_chain_out b = cascade_chain_build(nullptr, 0, 3, 4, q.fn());
        expect(b.k == 0 && b.miss_at == 0 && q.calls == 0, "zero-hit fallback: a cold ledger builds nothing and probes nothing");
    }

    // 4) the wiring guard (the J12 take-1 lesson): the real helper arms the real state -
    //    dark unless cascade n-grams are ON and cascade_mode == 3; clamps; rebind
    {
        cascade_lookup tbl = table_a(3, 1);
        cascade_link_lookup lk = [&tbl](const int32_t * t, int32_t n, int32_t * o, int32_t * l) {
            return tbl.lookup_subst(t, n, o, l);
        };
        const std::vector<int32_t> tail = {10, 11, 12};

        for (const int32_t mode : {0, 1, 2}) {
            cascade_chain_state st;
            fnfl_arm_cascade_chain(st, 6, mode, 3, 3, 1);
            expect(st.dark() && st.cap == 0 && !st.armed, "wiring guard: mode off/append/substitute arms the chain DARK");
            probe p{ [lk](const int32_t * t, int32_t n, int32_t * o, int32_t * l) { return lk(t, n, o, l); }, {}, 0 };
            const cascade_chain_out out = cascade_chain_build(tail.data(), 3, st.cap, 4, p.fn());
            expect(out.k == 0 && p.calls == 0, "wiring guard: a dark mode builds zero links with ZERO lookups (zero-histogram)");
        }
        {
            cascade_chain_state st;
            fnfl_arm_cascade_chain(st, 0, 3, 3, 3, 1); // cascade n-grams off
            expect(st.dark() && st.cap == 0, "wiring guard: mode 3 with cascade_ngram 0 is dark too");
            probe p{ [lk](const int32_t * t, int32_t n, int32_t * o, int32_t * l) { return lk(t, n, o, l); }, {}, 0 };
            expect(cascade_chain_build(tail.data(), 3, st.cap, 4, p.fn()).k == 0 && p.calls == 0,
                   "wiring guard: cascade-off window emits zero chain lookups and zero links");
        }
        {
            cascade_chain_state st;
            fnfl_arm_cascade_chain(st, 6, 3, 3, 3, 1); // the R1 shape: mode chain, chain length 3, gate order >= 3, lead >= 1
            expect(!st.dark() && st.armed && st.cap == 3 && st.min_order == 3 && st.lead == 1,
                   "arming: cascade on + mode 3 arms cap 3 and copies the gate (census values)");
            cascade_link_lookup lk2 = [&tbl](const int32_t * t, int32_t n, int32_t * o, int32_t * l) {
                return tbl.lookup_subst(t, n, o, l);
            };
            const cascade_chain_out out = cascade_chain_build(tail.data(), 3, st.cap, 4, lk2);
            expect(out.k == 3 && out.links[0] == 101 && out.links[1] == 102 && out.links[2] == 103,
                   "armed chain: the real table yields 101,102,103 at cap 3");
        }
        {
            cascade_chain_state st;
            fnfl_arm_cascade_chain(st, 6, 3, 1, 3, 1); // the R2 shape: chain length 1
            expect(st.cap == 1, "arming: --fnfl-cascade-chain 1 arms cap 1");
            cascade_link_lookup lk2 = [&tbl](const int32_t * t, int32_t n, int32_t * o, int32_t * l) {
                return tbl.lookup_subst(t, n, o, l);
            };
            expect(cascade_chain_build(tail.data(), 3, st.cap, 4, lk2).k == 1, "armed chain 1: exactly one link");
        }
        {
            cascade_chain_state st;
            fnfl_arm_cascade_chain(st, 6, 3, 0, 3, 1);
            expect(st.cap == 1, "clamp: cascade_chain 0 arms at 1 (the CLI rejects it; the engine clamps anyway)");
            fnfl_arm_cascade_chain(st, 6, 3, 9, 3, 1);
            expect(st.cap == cascade_chain_max, "clamp: cascade_chain 9 arms at max_spec_d 4");
            fnfl_arm_cascade_chain(st, 6, 3, -4, 3, 1);
            expect(st.cap == 1, "clamp: negative cascade_chain arms at 1");
        }
        {
            // rebind (the per-request config rebind engine::step does): the LIVE cap follows the config,
            // and a flipped switch flips the live state back to dark - the w226 take-1 defect shape
            cascade_chain_state st;
            fnfl_arm_cascade_chain(st, 6, 3, 3, 3, 1);
            expect(st.cap == 3, "rebind: armed at 3");
            fnfl_arm_cascade_chain(st, 6, 3, 2, 4, 2); // a later window arms chain 2 with the prod 4/2-style gate copy
            expect(st.cap == 2 && st.min_order == 4 && st.lead == 2, "rebind: cap and gate follow engine_config verbatim");
            tbl.subst_min_order = st.min_order; // the engine writes the config gate into the live casc table at
            tbl.subst_lead = st.lead;           //   init and at the per-request cascade rebind (runtime.cpp)
            cascade_link_lookup tight = [&tbl](const int32_t * t, int32_t n, int32_t * o, int32_t * l) {
                return tbl.lookup_subst(t, n, o, l);
            };
            expect(cascade_chain_build(tail.data(), 3, st.cap, 4, tight).k == 0,
                   "rebind: a tighter gate on the live table yields zero links - the census stays empty, not stale");
            fnfl_arm_cascade_chain(st, 6, 2, 2, 4, 2); // switch flipped back to substitute
            expect(st.dark() && st.cap == 0, "rebind: flipping cascade_mode back to 2 re-arms the chain DARK");
        }
        // the substitute gate's own rule, respected per link (lead below gate -> nothing fires):
        {
            cascade_lookup once; // corpus seen ONCE: every argmax count is 1
            once.order = 4;
            once.subst_min_order = 3;
            once.subst_lead = 2;
            once.observe(corpus_a.data(), 0, 6, no_eog);
            cascade_link_lookup lk = [&once](const int32_t * t, int32_t n, int32_t * o, int32_t * l) {
                return once.lookup_subst(t, n, o, l);
            };
            const std::vector<int32_t> tail = {10, 11, 12};
            expect(cascade_chain_build(tail.data(), 3, 3, 4, lk).k == 0,
                   "gate: lead 1 < cascade_lead 2 fires nothing (no new thresholds anywhere in the chain)");
        }
    }

    // 5) ledger purity: a speculated link never enters the n-gram table before commit ----
    {
        cascade_lookup tbl = table_a(3, 1);
        const int64_t entries_before = tbl.entries();
        const std::vector<int32_t> tail = {10, 11, 12};
        cascade_link_lookup lk = [&tbl](const int32_t * t, int32_t n, int32_t * o, int32_t * l) {
            return tbl.lookup_subst(t, n, o, l);
        };
        const cascade_chain_out out = cascade_chain_build(tail.data(), 3, 4, 4, lk); // k 4: links 101,102,103,10 speculated
        expect(out.k == 4 && tbl.entries() == entries_before,
               "ledger purity: the chain build (four speculated links) left the table's entries untouched");
        expect(tbl.lookup_subst(tail.data(), 3, nullptr, nullptr) == 101 &&
               tbl.lookup(tail.data(), 3) == 101, "purity: the speculated tokens are not in the table as new successors");
        // the ONLY mutation path is observe() (fed by cascade_sync from committed ledger windows - the chain build
        // never calls it; see the entries() equality above)
        const std::vector<int32_t> committed = {10, 11, 12, 101, 102, 103, 10, 11}; // a committed ledger window
        const int64_t e1 = tbl.entries();
        tbl.observe(committed.data(), 6, 8, no_eog);
        expect(tbl.entries() >= e1, "purity: only observe() (the committed window, fed by cascade_sync) can teach the table");
    }

    // 6) a chain link is accepted only if verified: the committed-links truncation -------
    {
        expect(cascade_chain_committed(0, 0, 4) == 0, "committed: k 0 commits 0");
        expect(cascade_chain_committed(3, 3, 4) == 3, "committed: k 3 fully accepted -> 3 links");
        expect(cascade_chain_committed(4, 4, 5) == 4, "committed: k 4 fully accepted (budget 5) -> 4 links");
        expect(cascade_chain_committed(3, 1, 4) == 1, "accepted only if verified: a 1 truncates the account to the accepted prefix");
        expect(cascade_chain_committed(3, 2, 4) == 2, "accepted only if verified: a 2 truncates to 2");
        expect(cascade_chain_committed(3, 3, 2) == 1, "EOS cut: n_out 2 keeps only link 0's token (link j's token is out[j+1])");
        expect(cascade_chain_committed(3, 3, 1) == 0, "EOS cut right after the fed token: zero links committed");
        expect(cascade_chain_committed(3, 0, 4) == 0, "verify rejected every link: zero committed, the fed token still stands");
        expect(cascade_chain_committed(3, 5, 9) == 3, "a above k cannot inflate the account past the chain's own length");
    }

    // 7) off-invariance at the wiring level (modes 0/1/2 and off: cap 0 -> zero telemetry possible)
    {
        for (const int32_t mode : {0, 1, 2, 3}) {
            for (const int32_t ngram : {0, 6}) {
                cascade_chain_state st;
                fnfl_arm_cascade_chain(st, ngram, mode, 3, 2, 2);
                const bool dark = ngram <= 0 || mode != 3;
                expect(st.dark() == dark, "off-invariance: the chain is armed ONLY for cascade on + mode 3");
                expect(dark ? st.cap == 0 : st.cap >= 1, "off-invariance: dark states carry a cap of 0 (no links, no counters possible)");
            }
        }
    }

    // 8) J17 band gate: --fnfl-cascade-chain-min-gen (docs/J17-band-conditional-chain.md) -----------------
    {
        // 8a) the predicate, exactly: >= boundary at the candidate values, inert default, negatives open
        expect(cascade_chain_gate_open(0, 0) && cascade_chain_gate_open(1, 0) && cascade_chain_gate_open(1000000, 0),
               "gate off (min_gen 0, the default): open at every gen_so_far - every completion chains as today");
        expect(!cascade_chain_gate_open(255, 256) && cascade_chain_gate_open(256, 256) && cascade_chain_gate_open(257, 256),
               "gate boundary is >=: 255 closed, 256 open at N 256 (no off-by-one at the operating value)");
        expect(!cascade_chain_gate_open(511, 512) && cascade_chain_gate_open(512, 512) && cascade_chain_gate_open(513, 512),
               "gate boundary is >=: 511 closed, 512 open at N 512 (candidate set {0, 256, 512})");
        {
            bool exact = true;
            for (int32_t g = 0; g < 1024; ++g) {
                if (cascade_chain_gate_open(g, 256) != (g >= 256)) {
                    exact = false;
                    break;
                }
            }
            expect(exact, "gate: closed at every gen < 256 and open at every gen >= 256 - a plain >=, no hysteresis");
        }
        expect(cascade_chain_gate_open(0, -5) && cascade_chain_gate_open(0, -1),
               "gate: a negative min_gen is open everywhere (the engine clamps config negatives to 0 anyway)");

        // 8b) arming (the J12 take-1 wiring guard again): min_gen lands in the LIVE state at every rebind
        {
            cascade_chain_state st;
            fnfl_arm_cascade_chain(st, 6, 3, 3, 3, 1); // the pre-J17 call shape (no 7th argument)
            expect(st.min_gen == 0, "arming: the pre-J17 call shape arms min_gen 0 - the knob is inert by default");
            fnfl_arm_cascade_chain(st, 6, 3, 3, 3, 1, 256);
            expect(st.armed && st.min_gen == 256, "arming: --fnfl-cascade-chain-min-gen 256 lands in the live armed state");
            fnfl_arm_cascade_chain(st, 6, 2, 3, 3, 1, 256);
            expect(st.dark() && st.min_gen == 256, "arming: a substitute-mode arm stays dark - the gate copies but can never fire there");
            fnfl_arm_cascade_chain(st, 6, 3, 3, 3, 1, -9);
            expect(st.armed && st.min_gen == 0, "clamp: a negative min_gen arms at 0 (the CLI rejects it; the engine clamps anyway)");
            fnfl_arm_cascade_chain(st, 6, 3, 3, 3, 1, 512);
            expect(st.min_gen == 512, "rebind: min_gen follows engine_config verbatim at every rebind");
        }

        // The engine's per-step sequence, mirrored at header level EXACTLY as engine::cascade_chain_step orders
        // it (runtime.cpp: arm -> dark check -> gate decision ONCE -> build; a refusal touches no lookup and
        // no table sync; the first build records the witness on the pre-step generated count):
        cascade_lookup tbl = table_a(3, 1);
        cascade_link_lookup lk = [&tbl](const int32_t * t, int32_t n, int32_t * o, int32_t * l) {
            return tbl.lookup_subst(t, n, o, l);
        };
        const std::vector<int32_t> tail = {10, 11, 12};
        auto engine_step = [&](cascade_chain_state & st, int64_t gen, probe & p, int & gate_evals,
                               int64_t & gated_out, int64_t & first_gen, cascade_chain_out & out) {
            out = cascade_chain_out{};
            if (st.dark()) {
                return; // dark: the gate is NEVER evaluated and no census event is possible
            }
            ++gate_evals; // ONE decision per step, at the head of the hook, before any lookup
            if (!cascade_chain_gate_open(static_cast<int32_t>(gen), st.min_gen)) {
                ++gated_out; // refusal: no build, hence zero lookups; the step takes its incumbent path
                return;
            }
            out = cascade_chain_build(tail.data(), 3, st.cap, 4, p.fn()); // cap 3 + verify row: budget 5
            if (out.k >= 1 && first_gen < 0) {
                first_gen = gen; // witness: n_gen at the FIRST chained step (the value the gate compared)
            }
        };

        // 8c) the gate refuses a short completion entirely (the design fixture: N 256, ~96-token band)
        {
            cascade_chain_state st;
            fnfl_arm_cascade_chain(st, 6, 3, 3, 3, 1, 256);
            probe p{ [lk](const int32_t * t, int32_t n, int32_t * o, int32_t * l) { return lk(t, n, o, l); }, {}, 0 };
            int evals = 0;
            int64_t gated = 0, first = -1, steps = 0;
            cascade_chain_out out;
            for (int64_t gen = 0; gen < 96; gen += 4, ++steps) {
                engine_step(st, gen, p, evals, gated, first, out);
            }
            expect(steps == 24 && evals == 24 && gated == 24 && out.k == 0,
                   "gate 256 on a 96-token completion: every eligible step gated out - the census line says steps 0");
            expect(p.calls == 0, "a gate refusal costs ZERO lookups and no table sync: the short band pays no chain cost at all");
            expect(first == -1, "witness: a fully gated completion records no first chain step (gate N_gen -1 on the line)");
        }

        // 8d) the gate opens exactly at the boundary (the design fixture: one completion crossing 256)
        {
            cascade_chain_state st;
            fnfl_arm_cascade_chain(st, 6, 3, 3, 3, 1, 256);
            probe p{ [lk](const int32_t * t, int32_t n, int32_t * o, int32_t * l) { return lk(t, n, o, l); }, {}, 0 };
            int evals = 0;
            int64_t gated = 0, first = -1;
            cascade_chain_out out;
            for (int64_t gen = 0; gen < 256; gen += 4) {
                engine_step(st, gen, p, evals, gated, first, out);
            }
            expect(gated == 64 && evals == 64 && p.calls == 0 && first == -1,
                   "gate 256: gen 0..252 closed - 64 steps gated out with zero lookups before the crossing");
            engine_step(st, 256, p, evals, gated, first, out);
            expect(out.k == 3 && out.links[0] == 101 && out.links[1] == 102 && out.links[2] == 103,
                   "the gate opens at the boundary: at gen 256 the chain builds 101,102,103 at cap 3 - the right step, not one late");
            expect(first == 256, "witness: gate N_gen records 256 - the generated count at the first chained step");
            engine_step(st, 257, p, evals, gated, first, out);
            expect(out.k == 3 && first == 256 && gated == 64,
                   "open stays open: a >= on the monotone counter re-closes never; gated-out stops growing at the crossing");
        }

        // 8e) one evaluation per step (never inside a loop that could drift mid-batch)
        {
            cascade_chain_state st;
            fnfl_arm_cascade_chain(st, 6, 3, 3, 3, 1, 256);
            probe p{ [lk](const int32_t * t, int32_t n, int32_t * o, int32_t * l) { return lk(t, n, o, l); }, {}, 0 };
            int evals = 0;
            int64_t gated = 0, first = -1;
            cascade_chain_out out;
            engine_step(st, 1000, p, evals, gated, first, out);
            expect(evals == 1 && p.calls == 3 && gated == 0 && out.k == 3,
                   "once per step: an open step pays ONE gate decision and only the 3 link lookups - the gate is never inside the link loop");
        }

        // 8f) N = 0 equivalence: the gated sequence == today's chain-3 sequence at every completion length
        {
            cascade_chain_state st;
            fnfl_arm_cascade_chain(st, 6, 3, 3, 3, 1); // default 0: the pre-J17 arming, knob inert
            probe p{ [lk](const int32_t * t, int32_t n, int32_t * o, int32_t * l) { return lk(t, n, o, l); }, {}, 0 };
            int evals = 0;
            int64_t gated = 0, first = -1;
            bool all_same = true;
            for (const int64_t gen : { 0LL, 1LL, 96LL, 255LL, 256LL, 900LL, 1600LL, 4096LL }) {
                cascade_chain_out gated_run;
                engine_step(st, gen, p, evals, gated, first, gated_run);
                const cascade_chain_out plain = cascade_chain_build(tail.data(), 3, st.cap, 4, lk); // the pre-J17 sequence
                if (gated_run.k != plain.k || gated_run.links != plain.links || gated_run.cap_eff != plain.cap_eff ||
                    gated_run.miss_at != plain.miss_at || gated_run.first_order != plain.first_order ||
                    gated_run.first_lead != plain.first_lead) {
                    all_same = false;
                    break;
                }
            }
            expect(all_same, "min_gen 0 (default): gated links/k/cap/miss/census identical to today's chain 3 at gen 0, 1, 96, 255, 256, 900, 1600, 4096");
            expect(gated == 0, "min_gen 0: the gate refuses nothing anywhere - the gated-out census stays 0");
            expect(first == 0, "witness at min_gen 0: first chain step at gen 0, exactly today's behavior");
            expect(evals == 8, "once per step holds at min_gen 0 too: one decision per step, step count unchanged");
        }

        // 8g) off-invariance with the gate armed at 256: dark arms never evaluate the gate, never count a refusal
        {
            for (const int32_t mode : { 0, 1, 2 }) {
                for (const int32_t ngram : { 0, 6 }) {
                    cascade_chain_state st;
                    fnfl_arm_cascade_chain(st, ngram, mode, 3, 2, 2, 256);
                    probe p{ [lk](const int32_t * t, int32_t n, int32_t * o, int32_t * l) { return lk(t, n, o, l); }, {}, 0 };
                    int evals = 0;
                    int64_t gated = 0, first = -1;
                    cascade_chain_out out;
                    engine_step(st, 0, p, evals, gated, first, out);
                    engine_step(st, 5000, p, evals, gated, first, out);
                    expect(evals == 0 && gated == 0 && first == -1 && p.calls == 0,
                           "off-invariance: dark arms (off/append/substitute, cascade off) skip the gate entirely - invisible telemetry");
                }
            }
            cascade_chain_state st3;
            fnfl_arm_cascade_chain(st3, 6, 3, 3, 2, 2, 256); // armed chain, cold completion
            probe p3{ [lk](const int32_t * t, int32_t n, int32_t * o, int32_t * l) { return lk(t, n, o, l); }, {}, 0 };
            int evals = 0;
            int64_t gated = 0, first = -1;
            cascade_chain_out out;
            engine_step(st3, 0, p3, evals, gated, first, out);
            expect(gated == 1 && p3.calls == 0,
                   "armed chain at gen 0 under min_gen 256: exactly one counted refusal, zero lookups - the steps-0 census is a measurement, not an inference");
        }
    }

    // 9) cascade_ngram direct lookup invariants (order 1/2 min_count2, order 3+ count 1, EOG exclusion, lead flip, cap)
    {
        const std::vector<int32_t> eog = { 999 };
        cascade_lookup t;
        t.order = 4;
        t.cap   = 1000;
        const std::vector<int32_t> seq = { 1, 2, 3, 4, 50, 999, 7, 8, 60, 7, 8, 60 };
        t.observe(seq.data(), 0, int64_t(seq.size()), eog);
        // Order 3+ fires at count 1: [2, 3, 4] -> 50
        const int32_t k3[] = { 2, 3, 4 };
        expect(t.lookup(k3, 3) == 50, "cascade_ngram: order-3 key fires at count 1");
        // EOG continuation [3, 4, 50] -> 999 is excluded
        const int32_t keog[] = { 3, 4, 50 };
        expect(t.lookup(keog, 3) == -1, "cascade_ngram: EOG continuation excluded from table");
        // Order 2 fires at count >= min_count2 (2): [7, 8] -> 60 (seen twice)
        const int32_t k2_hit[] = { 7, 8 };
        expect(t.lookup(k2_hit, 2) == 60, "cascade_ngram: order-2 key fires at count >= 2");
        // Order 2 seen once does not fire: [1, 2] -> 3 (seen once)
        const int32_t k2_miss[] = { 1, 2 };
        expect(t.lookup(k2_miss, 2) == -1, "cascade_ngram: order-2 key with count 1 does not fire");
        // Competing successor decrements lead (2->1->0 flip) and then builds lead >= min_count2 (1->2)
        const std::vector<int32_t> flip = { 7, 8, 70, 7, 8, 70, 7, 8, 70, 7, 8, 70 };
        t.observe(flip.data(), 0, int64_t(flip.size()), eog);
        expect(t.lookup(k2_hit, 2) == 70, "cascade_ngram: competing successor flips argmax once lead clears");
        // Cap enforcement per order
        cascade_lookup capped;
        capped.order = 1;
        capped.cap   = 3;
        const std::vector<int32_t> many = { 10, 11, 12, 13, 14, 15, 16 };
        capped.observe(many.data(), 0, int64_t(many.size()), eog);
        expect(capped.entries() == 3, "cascade_ngram: per-order cap bounds table entries");
    }

    printf("fnfl-chain-test: %d pass, %d fail\n", n_pass, n_fail);
    return n_fail == 0 ? 0 : 1;
}
