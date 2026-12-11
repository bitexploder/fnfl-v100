// fnfl-adaptive-test: the J12 adaptive-depth controller's CPU-only unit tests (STATUS s14; no GPU, no
// model, no llama libs: the policy core is header-only pure integer logic, fn/runtime/adaptive_depth.h).
// Stream profiles calibrated from the live soak quartiles by tools/adaptive-sim/gen_test.py - re-run that
// generator to rebase the calibration; do not hand-tune the table. Coverage: (1) off == baseline exactly;
// (2) hold d3 on the real bands (census economics); (3) one probe to d4 then settle d3 on the max band;
// (4) drop d on the pathological stream; (5) cooldown respected, single-row changes only (no flapping);
// (6) cascade gate coupling hold/loosen/tighten, anchored on the config (no oscillation); (7) arming from
// the engine config through fnfl_arm_adaptive - the runtime bind's own contract (the w226 take-1 defect:
// the switches existed but nothing ever armed the controllers, so the ON arms ran inert with all-zero
// request-line histograms).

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
    int32_t q[4];     // per-mille chain continuation at position j given the chain reached j (census s6 tail)
    double wall_ms;   // band wall from the soak rows
};
static const profile k_profiles[] = {
    {"soak_low", {758, 815, 667, 640}, 14.15},  // soak acc quartile 1 (1.788)
    {"soak_prod", {896, 815, 667, 640}, 14.64},  // soak acc mean (2.113)
    {"soak_high", {996, 815, 667, 640}, 14.25},  // soak acc quartile 3 (2.349)
    {"soak_max", {1000, 1000, 1000, 450}, 14.20},  // soak acc max (2.969): runway fully used, census-pessimistic row 4
    {"stress_flat", {80, 815, 667, 640}, 14.15},  // synthetic stress below any soaked band (E[a|d=3] ~ 0.19)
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

    // ---- 2/3. the real bands: hold d3 (census s6 economics: row3 reach ~0.50 beats its ~0.25 wall cost) ----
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

    // ---- 7. arming from the engine config (the take-1 wiring defect, w226_adaptive_pair) ----
    // the runtime arms every slot's two controllers with fnfl_arm_adaptive at its two bind points (the
    // engine's slot-init loop beside the cascade bind, and the per-step rebind beside the cascade rebind,
    // fn/runtime/runtime.cpp). These tests call that same function (the real code path: the bind sites
    // are runtime members and unit-inaccessible, so the arming itself lives in this header). bind_config
    // mirrors engine_config's adaptive fields and defaults (fn/runtime/runtime.h) verbatim; it is config
    // data, not wiring logic.
    struct bind_config { // engine_config's adaptive section (the arg.cpp defaults)
        bool     adaptive_d       = false;
        int32_t  adaptive_window   = 64; // 8..512
        int32_t  adaptive_cooldown = 64; // 4..512
        int32_t  adaptive_margin   = 50; // 0..400 per-mille
        bool     cascade_adaptive  = false;
    };

    // off config: arming is inert exactly like the pre-J12 switch and like the unarmed take-1 shape
    {
        const bind_config k; // all off: the prod launch shape (--fnfl-adaptive-d 0, --fnfl-cascade-adaptive 0)
        adaptive_depth d;
        adaptive_cascade c;
        fnfl_arm_adaptive(d, c, k.adaptive_d, k.adaptive_window, k.adaptive_cooldown, k.adaptive_margin,
                          k.cascade_adaptive);
        expect(!d.on && !c.on, "arm off: both controllers armed off from config");
        expect(d.window == 64 && d.cooldown == 64 && d.margin == 50, "arm off: the policy fields are still the config's");
        expect(c.window == 64 && c.cooldown == 64, "arm off: the gate coupling shares the config's window/cooldown");
        for (int32_t cfg = 1; cfg <= 4; ++cfg) {
            for (int32_t i = 0; i < 32; ++i) {
                expect(d.observe(cfg, cfg, 2, 14.15) == 0, "arm off: depth observe keeps its early return");
                expect(d.depth_or(cfg) == cfg, "arm off: the config depth passes through verbatim");
            }
            expect(d.depth_or(cfg) == cfg && d.seen == 0 && d.changes == 0 && d.d_used[cfg] == 0,
                   "arm off: the inert all-zero shape equals the unarmed take-1 one");
        }
        for (int32_t cfg = 2; cfg <= 4; ++cfg) {
            for (int32_t i = 0; i < 32; ++i) {
                expect(c.observe(cfg, i % 2 == 0, i % 4 != 0) == 0, "arm off: gate observe keeps its early return");
                expect(c.order_or(cfg) == cfg, "arm off: the config gate order passes through verbatim");
            }
        }
        expect(c.fires == 0 && c.changes == 0 && c.order == 0, "arm off: gate state untouched too");
    }

    // on config with non-default knobs: everything the switches carry must reach the controllers, and the
    // observations must flow (the take-1 guard: with the defect this whole block observed nothing)
    {
        bind_config k;
        k.adaptive_d = true; k.adaptive_window = 96; k.adaptive_cooldown = 32; k.adaptive_margin = 120;
        k.cascade_adaptive = true;
        adaptive_depth d;
        adaptive_cascade c;
        fnfl_arm_adaptive(d, c, k.adaptive_d, k.adaptive_window, k.adaptive_cooldown, k.adaptive_margin,
                          k.cascade_adaptive);
        expect(d.on && c.on, "arm on: both controllers armed on from config");
        expect(d.window == 96 && d.cooldown == 32 && d.margin == 120,
               "arm on: window/cooldown/margin are the config's, not the struct defaults");
        expect(c.window == 96 && c.cooldown == 32, "arm on: the gate coupling shares the config's knobs");
        rng r(777);
        const int32_t steps = 240; // > window 96: the warmup clears on a real band that holds d3 unchanged
        for (int32_t i = 0; i < steps; ++i) {
            const int32_t d_eff = d.depth_or(config_d);
            expect(d_eff >= 1 && d_eff <= 4, "arm on: the effective depth is always legal [1..4]");
            d.observe(config_d, d_eff, chain_accept(k_profiles[1], d_eff, r), k_profiles[1].wall_ms);
        }
        expect(d.seen == steps, "arm on: the observations actually reach observe() (take-1 defect guard)");
        expect(d.d_used[3] == steps && d.d_used[1] + d.d_used[2] + d.d_used[4] == 0,
               "arm on: the request-line histogram is non-zero - the soak prod band holds d3");
        expect(d.changes == 0 && d.depth_or(config_d) == 3,
               "arm on: the census economics still hold the launch depth at the wide margin");
        // the armed gate coupling rides the cascade too: the prod R2 stream loosens the config gate 3->2
        // (700 steps: ~385 fired clears the gate warmup's 3 * window 96 = 288 fired samples)
        rng g(11);
        for (int32_t i = 0; i < 700; ++i) {
            const bool fired = g.under(550);
            const bool committed = fired && g.under(920);
            c.observe(config_min_order, fired, committed);
        }
        expect(c.fires >= 3 * c.window, "arm on: the gate warmup was fed by real fired samples");
        expect(c.order_or(config_min_order) == 2, "arm on: the armed gate coupling loosens the min-order 3->2");
        expect(c.changes == 1, "arm on: loosens once, then holds (config-anchored, no oscillation)");
        // the per-step rebind's contract: changed config values follow, the lagging memory survives (only
        // the per-request counters are ever zeroed, at the telemetry line in runtime.cpp)
        k.adaptive_window = 64; k.adaptive_margin = 60;
        fnfl_arm_adaptive(d, c, k.adaptive_d, k.adaptive_window, k.adaptive_cooldown, k.adaptive_margin,
                          k.cascade_adaptive);
        expect(d.window == 64 && d.margin == 60, "rebind: the policy fields follow the changed config");
        expect(d.seen == steps && d.ema_acc > 0 && d.reach[3] > 0 && d.depth_or(config_d) == 3,
               "rebind: the lagging memory survives the rebind, the depth stays d3");
        expect(d.observe(config_d, 3, 3, 14.15) == 0 && d.seen == steps + 1,
               "rebind: the controller still observes after the rebind");
        // flipping the switches off mid-flight re-arms inertness: the depth goes back to the config verbatim
        k.adaptive_d = false; k.cascade_adaptive = false;
        fnfl_arm_adaptive(d, c, k.adaptive_d, k.adaptive_window, k.adaptive_cooldown, k.adaptive_margin,
                          k.cascade_adaptive);
        expect(!d.on && !c.on, "rebind off: flipped switches re-arm the controllers off");
        const int32_t seen_before = d.seen;
        expect(d.observe(config_d, 3, 3, 14.15) == 0 && d.seen == seen_before,
               "rebind off: observe early-returns again and touches no state");
        expect(d.depth_or(config_d) == config_d && c.order_or(config_min_order) == config_min_order,
               "rebind off: depth and gate pass the config values verbatim again");
    }

    printf("fnfl-adaptive-test: %d pass, %d fail\n", n_pass, n_fail);
    return n_fail == 0 ? 0 : 1;
}
