#pragma once

// J12 (adaptive depth, STATUS <internal-notes> s14): the lagging-indicator controller for the
// speculative depth (the --fnfl-spec-d knob) plus the phase-B lite coupling to the substitution gate
// order (--fnfl-cascade-min-order). Whole host-side, pure integer arithmetic (per-mille fixed point, no
// floats in the rule): no device allocation, trivially inspectable compares. The shape is the operator's
// TCP-window framing (s14): a depth row widens only when its expected marginal earning clearly beats its
// wall cost, narrows when it clearly does not, cooldown between changes (AIMD), bounds [1..4].
//
// Economics (no magic thresholds; STATUS s6 census + s10, rows priced by w201):
//   mean row price C = 1.794 ms;  marginal d2->d3 = +1.13 ms;  d3->d4 = +2.46 ms (STATUS s6)
//   A speculative step earns T = 1 + a tokens on a measured wall W (ms). Row j pays delta ms and earns
//   the chance the chain reaches its position, reach[j] = the slot's EMA of (accepted >= j) (the
//   per-position success histogram on the TIME axis; the census s6 marginals row2 ~0.75, row3 ~0.50,
//   row4 ~0.32 are its steady-state readings). (T + r)/(W + delta) > T/W  <=>  r > T*delta/W: the row
//   pays iff its reach beats the wall it spends at the slot's own current token rate:
//     cost(j) = k_delta_ms[j] * (1000 + ema_acc) / ema_wall_ms   [per-mille tokens a step]
//   Down d->d-1 when reach[d] + margin < cost(d) (the last paid row stopped earning its cost).
//   Up d->d+1 needs three integer compares: reach[d] >= 950 (the chain ran the whole runway - the only
//   observable signal that an extension could pay: positions beyond d are not measured unless paid for),
//   reach[d] > cost(d+1) + margin, and reach[d+1] > cost(d+1) + margin when that row was ever observed
//   (the persisted memory turns a failed wider probe into a settled decision: probe once, remember).
//   Sanity at the prod shape (acc 2.113, wall 14.15 ms): row3 break-even ~0.25 (census reach 0.50: hold
//   d3, matching w201's d3 optimum), row4 ~0.55-0.68 (census reach 0.32 and reach3 0.50 < 0.95: never
//   raise, matching w203's dead 4th row), row2 ~0.40 vs reach ~0.75.
//
// Off is the behaviour without the switch exactly (--fnfl-adaptive-d 0, --fnfl-cascade-adaptive 0):
// observe() returns 0 without touching state, depth_or / order_or return the config values.

#include <algorithm>
#include <cstdint>

namespace fn::runtime {

// one slot's speculative-depth policy: observes closed speculative steps only (lagging indicators)
struct adaptive_depth {
    // milli-ms row prices (depth j-1 -> j), w201 (STATUS s6/s10): k_delta_ms[j] is the wall cost of
    // paying for row j. Row 2's exact marginal was never measured; C = 1794 mean row price is the
    // documented stand-in. Row 1 is the baseline draft round every speculative step pays: 0.
    static constexpr int64_t k_delta_ms[5] = {0, 0, 1794, 1130, 2460};
    static constexpr int64_t k_full_runway = 950; // per-mille: the chain ran the whole paid runway

    // the config from engine_config (--fnfl-adaptive-*)
    bool     on       = false;
    int32_t  window   = 64;   // the EMA time constant, spec steps (--fnfl-adaptive-window, 8..512)
    int32_t  cooldown = 64;   // spec steps between allowed changes (--fnfl-adaptive-cooldown, 4..512)
    int32_t  margin   = 100;  // the EV hysteresis band, per-mille (--fnfl-adaptive-margin, 0..400)

    int32_t  depth      = 0;  // the depth for the next step (0: no observation yet: the config's)
    int64_t  ema_acc    = -1; // per-mille accepted drafts a spec step (-1: no sample: the first seeds it)
    int64_t  ema_wall_ms = -1; // the spec step's wall, per-mille ms (the same seed rule)
    int64_t  reach[5]   = {0, -1, -1, -1, -1}; // per-mille EMA of (accepted >= j), j 1..4 (-1: never measured)
    int32_t  cool_left  = 0;  // observed spec steps until the next allowed change
    int32_t  seen       = 0;  // observations so far (the warmup: no change before one time constant - the
                              // first sample seeds the EMA, so an early change would chase one step's luck)
    int64_t  changes    = 0;  // policy changes this controller made
    int64_t  d_used[5]  = {}; // spec steps seen per depth in use, 1..4 (the request line's histogram)

    // the depth the next spec step runs with; off or unstarted: the config's, exactly
    int32_t depth_or(int32_t config_d) const {
        return on && depth > 0 ? std::min(std::max(depth, 1), 4) : config_d;
    }

    // the wall cost of row j in per-mille tokens a step, priced from the slot's own measured economics
    int64_t row_cost(int32_t j) const {
        const int64_t wall = ema_wall_ms > 999 ? ema_wall_ms : 1000;
        return k_delta_ms[j] * (1000 + (ema_acc > 0 ? ema_acc : 0)) / wall;
    }

    // observe one closed speculative step: the d rows it proposed, the a it accepted, its wall ms.
    // Positions beyond d are not measured (a row not paid for is not sampled): their EMA keeps its
    // value, the memory the up-rule consults. Returns 1 when the policy changed (telemetry counts it);
    // one step-change per observation.
    int32_t observe(int32_t config_d, int32_t d, int32_t a, double wall_ms) {
        if (!on) {
            return 0;
        }
        (void)config_d; // kept in the signature: the value the engine ran the first step with (telemetry shape)
        const int32_t dj = std::min(std::max(d, 1), 4);
        ++d_used[dj];
        ++seen;
        const int64_t x_acc = int64_t(std::min(std::max(a, 0), 4)) * 1000;
        ema_acc     = ema_acc < 0 ? x_acc : ema_acc + (x_acc - ema_acc) / window;
        const int64_t x_wall = wall_ms < 1.0 ? 1000 : int64_t(wall_ms * 1000.0);
        ema_wall_ms = ema_wall_ms < 0 ? x_wall : ema_wall_ms + (x_wall - ema_wall_ms) / window;
        for (int32_t j = 1; j <= dj; ++j) {
            const int64_t r = a >= j ? 1000 : 0;
            reach[j] = reach[j] < 0 ? r : reach[j] + (r - reach[j]) / window;
        }
        if (depth <= 0) {
            depth = dj; // the first observation adopts the depth the engine just ran (the config's)
            return 0;
        }
        if (cool_left > 0) {
            --cool_left;
            return 0;
        }
        if (seen < window) {
            return 0; // warmup: one full time constant of observations before any change (slow start)
        }
        int32_t nd = depth;
        // down first (protect the wall): the last paid row no longer earns its cost
        if (nd > 1 && reach[nd] + margin < row_cost(nd)) {
            --nd;
        } else if (nd < 4 && reach[nd] >= k_full_runway &&  // the whole runway ran every recent step
                   reach[nd] > row_cost(nd + 1) + margin &&  // and the next row could earn its cost
                   (reach[nd + 1] < 0 || reach[nd + 1] > row_cost(nd + 1) + margin)) {  // probe once, remember
            ++nd;
        }
        if (nd == depth) {
            return 0;
        }
        depth   = nd;
        ++changes;
        cool_left = cooldown;
        return 1;
    }
};

// one slot's substitution gate coupling (phase-B lite, --fnfl-cascade-adaptive): the EMA of the hit
// quality (committed hits / substituted steps, the counters step_leave already keeps) and of the fired
// rate (substituted steps / spec steps). Coarse bands by the anti-overfit law: a strong hit AND a
// strong fired rate loosen the gate min-order one notch toward 2; a weak hit tightens it one notch
// toward 4; else hold the config. Integer compares, cooldown shared with the change rule.
struct adaptive_cascade {
    static constexpr int64_t k_strong_hit  = 850; // per-mille committed (prod R2 measure: 0.921)
    static constexpr int64_t k_strong_fire = 400; // fired fraction a step (prod measures: 0.395 .. 0.560)
    static constexpr int64_t k_weak_hit    = 650;

    bool     on       = false;
    int32_t  window   = 64;   // the same window/cooldown knobs as the depth controller
    int32_t  cooldown = 64;

    int64_t  ema_hit  = -1;   // committed / fired (sampled on fired steps only)
    int64_t  ema_fire = -1;   // fired / spec step
    int32_t  order    = 0;    // the effective min-order (0: the config's)
    int32_t  cool_left = 0;
    int32_t  fires     = 0;   // fired steps observed (the hit-quality EMA is sampled only on them, so the
                              // warmup counts fires, not steps: 3 time constants of hit samples before a change)
    int64_t  changes  = 0;    // gate changes this controller made (counted as policy changes)

    int32_t order_or(int32_t config_min_order) const {
        if (!on || order <= 0) {
            return config_min_order;
        }
        return std::min(std::max(order, 2), 4);
    }

    // observe one closed spec step: did a substitution fire, did the candidate commit (its definition is
    // step_leave's casc_sub_hit rule). Returns 1 when the effective gate order changed.
    int32_t observe(int32_t config_min_order, bool fired, bool committed) {
        if (!on) {
            return 0;
        }
        const int64_t xf = fired ? 1000 : 0;
        ema_fire = ema_fire < 0 ? xf : ema_fire + (xf - ema_fire) / window;
        if (fired) {
            ++fires;
            const int64_t xh = committed ? 1000 : 0;
            ema_hit = ema_hit < 0 ? xh : ema_hit + (xh - ema_hit) / window;
        }
        if (order <= 0) {
            order = config_min_order; // the first observation adopts the config's gate
            return 0;
        }
        if (cool_left > 0) {
            --cool_left;
            return 0;
        }
        if (fires < 3 * window) {
            return 0; // warmup: three time constants of hit samples before any gate change (the hit EMA
                      // is sampled on fired steps only; sparse firing needs more of them)
        }
        int32_t want = config_min_order;
        if (ema_hit >= 0 && ema_hit < k_weak_hit) {
            want = std::min(config_min_order + 1, 4);            // weak: tighten
        } else if (ema_hit >= k_strong_hit && ema_fire >= k_strong_fire) {
            want = std::max(config_min_order - 1, 2);            // strong: loosen
        }
        if (want == order) {
            return 0;
        }
        order     = want;
        ++changes;
        cool_left = cooldown;
        return 1;
    }
};

// J12 arming (take-1 defect fix, w226_adaptive_pair): the controllers read their policy from the engine
// config (engine_config::adaptive_*), but the structs' own defaults are not the config: without this bind
// --fnfl-adaptive-d 1 left every slot's controller unarmed - observe() early-returns, d_used stays zero and
// depth_or() answers with the config depth verbatim (the w226 ON arms' all-zero request-line histograms:
// what moved d there was llama's own warm-phase ramp, counted server-side, not the controller). Arming is
// the whole wiring: copy the config's five adaptive values into the slot's two controllers (the gate
// coupling rides the same window/cooldown knobs, as its header note says). Off-invariance is preserved by
// construction: config off arms on = false, which is exactly today's inert shape - observe() still returns
// 0 without touching state and depth_or / order_or still return the config values. The dynamic state (the
// EMAs, reach, cooldown) is deliberately left alone: a rebind on a config change keeps the controllers'
// lagging memory, matching the per-request rule at the telemetry line in runtime.cpp.
inline void fnfl_arm_adaptive(adaptive_depth & d, adaptive_cascade & c, bool adaptive_d, int32_t window,
                              int32_t cooldown, int32_t margin, bool cascade_adaptive) {
    d.on       = adaptive_d;
    d.window   = window;
    d.cooldown = cooldown;
    d.margin   = margin;
    c.on       = cascade_adaptive;
    c.window   = window;
    c.cooldown = cooldown;
}

} // namespace fn::runtime
