#!/usr/bin/env python3
"""J12: generate fn/runtime/adaptive_depth_test.cpp (template below filled with the calibration table).

The stream profiles are calibrated from the REAL post-cutover soak (out/20261203-live-soak/soak.json)
quartiles of accepted drafts per spec step, mapped through the census §6 position profile (STATUS §6:
chain reach 1:0.92 2:0.75 3:0.50 4:0.32, i.e. conditional continuation probabilities
q2=0.815 q3=0.667 q4=0.640; E[a|d=3] = q1 * 2.354). The band streams therefore reproduce the soak's
measured accept levels; the pathological row is synthetic stress below any soaked band, and the max row
reproduces the soak's max accept (runway fully used) with a census-pessimistic 4th row.

Run: python3 tools/adaptive-sim/gen_test.py
"""
import json, pathlib

HERE = pathlib.Path(__file__).resolve()
ROOT = HERE.parents[2]  # worktree root (tools/adaptive-sim/gen_test.py)
SOAK = ROOT.parent / "out" / "20261203-live-soak" / "soak.json"
OUT = ROOT / "fn" / "runtime" / "adaptive_depth_test.cpp"

FACTOR = 1 + 0.815 + 0.815 * 0.667  # E[a|d=3] given the head continuation q1 (census §6 tail)

TEMPLATE = r"""// fnfl-adaptive-test: the J12 adaptive-depth controller's CPU-only unit tests (STATUS §14; no GPU, no
// model, no llama libs: the policy core is header-only pure integer logic, fn/runtime/adaptive_depth.h).
// Stream profiles calibrated from the live soak quartiles by tools/adaptive-sim/gen_test.py - re-run that
// generator to rebase the calibration; do not hand-tune the table. Coverage: (1) off == baseline exactly;
// (2) hold d3 on the real bands (census economics); (3) one probe to d4 then settle d3 on the max band;
// (4) drop d on the pathological stream; (5) cooldown respected, single-row changes only (no flapping);
// (6) cascade gate coupling hold/loosen/tighten, anchored on the config (no oscillation).

#include "fn/runtime/adaptive_depth.h"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <string_view>

using fn::runtime::adaptive_cascade;
using fn::runtime::adaptive_depth;

static int n_pass = 0, n_fail = 0;
static void expect(bool ok, const char * what) {
    if (ok) { ++n_pass; } else { ++n_fail; printf("fnfl-adaptive-test: %s: FAIL\n", what); }
}

// deterministic xorshift64 (no rand() variance between runs)
struct rng {
    uint64_t s;
    explicit rng(uint64_t seed) : s(seed ? seed : 1) {}
    uint32_t next() {
        s ^= s << 13; s ^= s >> 7; s ^= s << 17;
        return uint32_t(s >> 32);
    }
    bool under(int32_t permille) { return int32_t(next() % 1000) < permille; }
};

struct profile {
    const char * name;
    int32_t q[4];     // per-mille chain continuation at position j given the chain reached j (census §6 tail)
    double wall_ms;   // band wall from the soak rows
};
static const profile k_profiles[] = {
@PROFILES@
};

// a closed-loop MTP chain step at depth d: accepted = the run of continuing positions, capped at d
static int32_t chain_accept(const profile & p, int32_t d, rng & r) {
    int32_t a = 0;
    for (int32_t j = 1; j <= d; ++j) {
        if (!r.under(p.q[j - 1])) {
            break;
        }
        ++a;
    }
    return a;
}

int main() {
    const int32_t config_d = 3;         // the prod launch depth (w201/w203: d3)
    const int32_t config_min_order = 3; // the prod substitute gate (R2, cutover 2026-12-03)

    // ---- 1. off is the behaviour without the switch exactly ----
    for (int cfg = 1; cfg <= 4; ++cfg) {
        adaptive_depth off;  // default-constructed: on = false
        for (int i = 0; i < 64; ++i) {
            expect(off.observe(cfg, cfg, 2, 14.15) == 0, "depth off: observe changes nothing");
            expect(off.depth_or(cfg) == cfg, "depth off: the config depth passes through");
        }
        expect(off.depth == 0 && off.changes == 0 && off.ema_acc == -1, "depth off: state untouched");
    }
    for (int cfg = 2; cfg <= 4; ++cfg) {
        adaptive_cascade off;
        for (int i = 0; i < 64; ++i) {
            expect(off.observe(cfg, i % 2 == 0, i % 4 != 0) == 0, "gate off: observe changes nothing");
            expect(off.order_or(cfg) == cfg, "gate off: the config order passes through");
        }
        expect(off.order == 0 && off.changes == 0 && off.ema_hit == -1, "gate off: state untouched");
    }

    // ---- 2/3. the real bands: hold d3 (census §6 economics: row3 reach ~0.50 beats its ~0.25 wall cost) ----
    for (const profile & p : k_profiles) {
        const std::string_view name(p.name);
        if (name != "soak_low" && name != "soak_prod" && name != "soak_high") {
            continue;
        }
        adaptive_depth c;
        c.on = true; c.window = 64; c.cooldown = 64; c.margin = 50;
        rng r(12345);
        for (int i = 0; i < 400; ++i) {
            const int32_t d_eff = c.depth_or(config_d);
            c.observe(config_d, d_eff, chain_accept(p, d_eff, r), p.wall_ms);
        }
        expect(c.changes == 0, "real band: zero policy changes (no flapping)");
        expect(c.depth_or(config_d) == 3, "real band: holds the launch depth d3");
        expect(c.d_used[3] == 400 && c.d_used[1] + c.d_used[2] + c.d_used[4] == 0, "real band: only d3 ran");
    }

    // ---- 4. soak max band: probe d4 once, remember, settle d3 (AIMD, no flapping) ----
    {
        adaptive_depth c;
        c.on = true; c.window = 64; c.cooldown = 64; c.margin = 50;
        rng r(99);
        for (int i = 0; i < 400; ++i) {
            const int32_t d_eff = c.depth_or(config_d);
            c.observe(config_d, d_eff, chain_accept(k_profiles[3], d_eff, r), k_profiles[3].wall_ms);
        }
        expect(c.changes == 2, "max band: exactly one probe up and one drop back (changes == 2)");
        expect(c.depth_or(config_d) == 3, "max band: settled back on d3 (row4 memory: its reach is under its cost)");
        expect(c.d_used[4] > 0 && c.d_used[4] <= 128, "max band: the d4 probe is short (bounded by cooldown)");
    }

    // ---- 5. pathological stream: drop d (economics: the rows stopped earning) ----
    {
        adaptive_depth c;
        c.on = true; c.window = 64; c.cooldown = 64; c.margin = 50;
        rng r(555);
        for (int i = 0; i < 400; ++i) {
            const int32_t d_eff = c.depth_or(config_d);
            c.observe(config_d, d_eff, chain_accept(k_profiles[4], d_eff, r), k_profiles[4].wall_ms);
        }
        expect(c.depth_or(config_d) < config_d, "pathological stream: policy drops the depth");
        expect(c.changes >= 1 && c.changes <= 3, "pathological stream: bounded changes (settles, no flapping)");
        expect(c.d_used[4] == 0, "pathological stream: never widens");
    }

    // ---- 5b. cooldown + single-row rule on every band ----
    for (const profile & p : k_profiles) {
        adaptive_depth c;
        c.on = true; c.window = 64; c.cooldown = 64; c.margin = 50;
        rng r(4242);
        int32_t last_step = -1000, last_d = c.depth_or(config_d);
        bool gap_ok = true, one_row_ok = true;
        for (int i = 0; i < 400; ++i) {
            const int32_t d_eff = c.depth_or(config_d);
            const int32_t changed = c.observe(config_d, d_eff, chain_accept(p, d_eff, r), p.wall_ms);
            if (changed) {
                const int32_t now = c.depth_or(config_d);
                if (i - last_step < c.cooldown) gap_ok = false;  // observe() runs once a spec step
                if (std::abs(now - last_d) != 1) one_row_ok = false;
                last_step = i;
                last_d = now;
            }
        }
        expect(gap_ok, "cooldown: no two changes closer than the cooldown");
        expect(one_row_ok, "step-change only: never jumps more than one row");
    }

    // ---- 6. cascade gate coupling (prod R2 measures: fired 0.395..0.560, hit 0.921) ----
    {
        auto run_gate = [](double fired_p, double committed_p, uint64_t seed) {
            adaptive_cascade c;
            c.on = true; c.window = 64; c.cooldown = 64;
            rng r(seed);
            for (int i = 0; i < 400; ++i) {
                const bool fired = r.under(int32_t(fired_p * 1000));
                const bool committed = fired && r.under(int32_t(committed_p * 1000));
                c.observe(3 /* config_min_order */, fired, committed);
            }
            return c;
        };
        const adaptive_cascade strong = run_gate(0.55, 0.92, 11);   // the prod R2 shape
        expect(strong.order_or(config_min_order) == 2, "gate: strong hit+fire loosens the min-order 3->2");
        expect(strong.changes == 1, "gate: config-anchored, no oscillation (one change)");
        const adaptive_cascade weak = run_gate(0.55, 0.60, 12);     // soak xdeep-ish quality
        expect(weak.order_or(config_min_order) == 4, "gate: weak hit tightens the min-order 3->4");
        expect(weak.changes == 1, "gate: tightens once, then holds (one change)");
        const adaptive_cascade middling = run_gate(0.55, 0.75, 13);
        expect(middling.order_or(config_min_order) == 3, "gate: middling quality holds the config gate");
        expect(middling.changes == 0, "gate: middling quality: zero changes");
    }

    printf("fnfl-adaptive-test: %d pass, %d fail\n", n_pass, n_fail);
    return n_fail == 0 ? 0 : 1;
}
"""

def main():
    rows = [r for r in json.load(open(SOAK))["requests"] if r.get("steps", 0) >= 8]
    acc = sorted(r["acc_step"] for r in rows)
    n = len(acc)
    q1, qmed, q3 = acc[n // 4], acc[n // 2], acc[3 * n // 4]
    amean = sum(acc) / n
    wall_mean = sum(r["wall_ms"] for r in rows) / n
    def q1_of(level, cap=1.0):
        return min(cap, level / FACTOR)
    profiles = [
        ("soak_low",    q1_of(q1),    0.815, 0.667, 0.640, 14.15,    f"soak acc quartile 1 ({q1:.3f})"),
        ("soak_prod",   q1_of(amean), 0.815, 0.667, 0.640, wall_mean, f"soak acc mean ({amean:.3f})"),
        ("soak_high",   q1_of(q3),    0.815, 0.667, 0.640, 14.25,    f"soak acc quartile 3 ({q3:.3f})"),
        ("soak_max",    1.000,        1.000, 1.000, 0.450, 14.20,    f"soak acc max ({acc[-1]:.3f}): runway fully used, census-pessimistic row 4"),
        ("stress_flat", 0.080,        0.815, 0.667, 0.640, 14.15,    "synthetic stress below any soaked band (E[a|d=3] ~ 0.19)"),
    ]
    prof_rows = "\n".join(
        '    {"%s", {%d, %d, %d, %d}, %.2f},  // %s' % (
            name, round(q1 * 1000), round(q2 * 1000), round(q3 * 1000), round(q4 * 1000), wall, note)
        for name, q1, q2, q3, q4, wall, note in profiles)
    OUT.write_text(TEMPLATE.replace("@PROFILES@", prof_rows))
    print("wrote", OUT)
    for p in profiles:
        print("  profile", p[0], "q1", round(p[1], 4), "-", p[6])

if __name__ == "__main__":
    main()
