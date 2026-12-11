#!/usr/bin/env python3
"""J12: adaptive-depth controller calibration simulator (STATUS §14 anti-overfit law).

A faithful Python port of fn/runtime/adaptive_depth.h (per-mille integer arithmetic, same rules) run
closed-loop over stream profiles calibrated from the REAL post-cutover soak
(<internal-notes>/out/20261203-live-soak/soak.json), over a coarse knob grid
(margin x window x cooldown). Output: a policy table + plateau report - settings are chosen for the
PLATEAU (behaviour stable across bands, seeds and neighbouring grid points), never a point peak.

Run: python3 tools/adaptive-sim/sim.py  (writes out/20261203-adaptive-d/sim_results.json relative
to the fnfl-speculative project dir)
"""
import json, pathlib, random, statistics

HERE = pathlib.Path(__file__).resolve()
ROOT = HERE.parents[2]                    # worktree-adaptive/
OUT = ROOT.parent / "out" / "20261203-adaptive-d" / "sim_results.json"
SOAK = ROOT.parent / "out" / "20261203-live-soak" / "soak.json"

K_DELTA_MS = [0, 0, 1794, 1130, 2460]    # w201 row prices (STATUS §6/§10)
FULL_RUNWAY = 950
STRONG_HIT, STRONG_FIRE, WEAK_HIT = 850, 400, 650
FACTOR = 1 + 0.815 + 0.815 * 0.667       # E[a|d=3] given head continuation q1 (census §6 tail)


class AdaptiveDepth:  # exact port of fn/runtime/adaptive_depth.h::adaptive_depth
    def __init__(self, window, cooldown, margin):
        self.window, self.cooldown, self.margin = window, cooldown, margin
        self.depth, self.ema_acc, self.ema_wall = 0, -1, -1
        self.reach = [0, -1, -1, -1, -1]
        self.cool, self.seen, self.changes = 0, 0, 0
        self.d_used = [0] * 5

    def depth_or(self, cfg):
        return min(max(self.depth, 1), 4) if self.depth > 0 else cfg

    def row_cost(self, j):
        wall = self.ema_wall if self.ema_wall > 999 else 1000
        return K_DELTA_MS[j] * (1000 + max(self.ema_acc, 0)) // wall

    def observe(self, d, a, wall_ms):
        dj = min(max(d, 1), 4)
        self.d_used[dj] += 1
        self.seen += 1
        x_acc = min(max(a, 0), 4) * 1000
        self.ema_acc = x_acc if self.ema_acc < 0 else self.ema_acc + (x_acc - self.ema_acc) // self.window
        x_wall = 1000 if wall_ms < 1.0 else int(wall_ms * 1000)
        self.ema_wall = x_wall if self.ema_wall < 0 else self.ema_wall + (x_wall - self.ema_wall) // self.window
        for j in range(1, dj + 1):
            r = 1000 if a >= j else 0
            self.reach[j] = r if self.reach[j] < 0 else self.reach[j] + (r - self.reach[j]) // self.window
        if self.depth <= 0:
            self.depth = dj
            return 0
        if self.cool > 0:
            self.cool -= 1
            return 0
        if self.seen < self.window:
            return 0
        nd = self.depth
        if nd > 1 and self.reach[nd] + self.margin < self.row_cost(nd):
            nd -= 1
        elif (nd < 4 and self.reach[nd] >= FULL_RUNWAY
              and self.reach[nd] > self.row_cost(nd + 1) + self.margin
              and (self.reach[nd + 1] < 0 or self.reach[nd + 1] > self.row_cost(nd + 1) + self.margin)):
            nd += 1
        if nd == self.depth:
            return 0
        self.depth, changed, self.cool = nd, 1, self.cooldown
        self.changes += changed
        return changed


class AdaptiveGate:  # port of adaptive_cascade
    def __init__(self, window, cooldown, cfg_order=3):
        self.window, self.cooldown, self.cfg = window, cooldown, cfg_order
        self.ema_hit, self.ema_fire, self.order = -1, -1, 0
        self.cool, self.fires, self.changes = 0, 0, 0

    def observe(self, fired, committed):
        xf = 1000 if fired else 0
        self.ema_fire = xf if self.ema_fire < 0 else self.ema_fire + (xf - self.ema_fire) // self.window
        if fired:
            self.fires += 1
            xh = 1000 if committed else 0
            self.ema_hit = xh if self.ema_hit < 0 else self.ema_hit + (xh - self.ema_hit) // self.window
        if self.order <= 0:
            self.order = self.cfg
            return 0
        if self.cool > 0:
            self.cool -= 1
            return 0
        if self.fires < 3 * self.window:
            return 0
        want = self.cfg
        if 0 <= self.ema_hit < WEAK_HIT:
            want = min(self.cfg + 1, 4)
        elif self.ema_hit >= STRONG_HIT and self.ema_fire >= STRONG_FIRE:
            want = max(self.cfg - 1, 2)
        if want == self.order:
            return 0
        self.order, self.changes, self.cool = want, self.changes + 1, self.cooldown
        return 1


def load_profiles():
    rows = [r for r in json.load(open(SOAK))["requests"] if r.get("steps", 0) >= 8]
    acc = sorted(r["acc_step"] for r in rows)
    n = len(acc)
    mean_acc = sum(acc) / n
    mean_wall = sum(r["wall_ms"] for r in rows) / n
    def q1(level):
        return min(1.0, level / FACTOR)
    def pm(x):
        return round(x * 1000)
    bands = {
        "soak_low":   (pm(q1(acc[n // 4])), 815, 667, 640, 14.15),
        "soak_prod":  (pm(q1(mean_acc)), 815, 667, 640, round(mean_wall * 1000) / 1000),
        "soak_high":  (pm(q1(acc[3 * n // 4])), 815, 667, 640, 14.25),
        "soak_max":   (1000, 1000, 1000, 450, 14.20),   # soak max acc (2.969): runway full; census-pessimistic row 4
        "stress_flat": (80, 815, 667, 640, 14.15),      # synthetic stress below any soaked band
    }
    soak_summary = {"requests_multi_step": n, "acc_mean": round(mean_acc, 3),
                    "acc_q1": acc[n // 4], "acc_med": acc[n // 2], "acc_q3": acc[3 * n // 4],
                    "acc_max": acc[-1], "wall_mean_ms": round(mean_wall, 3)}
    return bands, soak_summary


def run_band(q, wall, steps, window, cooldown, margin, seed, cfg_d=3):
    rnd = random.Random(seed)
    c = AdaptiveDepth(window, cooldown, margin)
    last_step, gap_ok = -10**9, True
    for i in range(steps):
        d = c.depth_or(cfg_d)
        a = 0
        for j in range(1, d + 1):
            if rnd.randint(0, 999) >= q[j - 1]:
                break
            a += 1
        if c.observe(d, a, wall):
            if i - last_step < cooldown:
                gap_ok = False
            last_step = i
    return {"final_d": c.depth_or(cfg_d), "changes": c.changes,
            "d_used": c.d_used[1:], "mean_d": sum(dd * n for dd, n in zip(range(1, 5), c.d_used[1:])) / steps,
            "gap_ok": gap_ok}


def run_gate(fired_p, committed_p, window, cooldown, seed, steps=600, cfg=3):
    rnd = random.Random(seed)
    g = AdaptiveGate(window, cooldown, cfg)
    for _ in range(steps):
        fired = rnd.randint(0, 999) < int(fired_p * 1000)
        g.observe(fired, fired and rnd.randint(0, 999) < int(committed_p * 1000))
    return {"final_order": g.order, "changes": g.changes}


def main():
    bands, soak_summary = load_profiles()
    grid_margin = [25, 50, 100, 150, 200]
    grid_window = [32, 64, 128]
    grid_cooldown = [32, 64, 128]
    seeds = [11, 77, 2024]
    STEPS = 500

    table = []
    for margin in grid_margin:
        for window in grid_window:
            for cooldown in grid_cooldown:
                per_band = {}
                for name, (q1, q2, q3, q4, wall) in bands.items():
                    runs = [run_band((q1, q2, q3, q4), wall, STEPS, window, cooldown, margin, s)
                            for s in seeds]
                    per_band[name] = {
                        "final_d": [r["final_d"] for r in runs],
                        "changes": [r["changes"] for r in runs],
                        "mean_d": round(statistics.mean(r["mean_d"] for r in runs), 3),
                        "gap_ok": all(r["gap_ok"] for r in runs),
                    }
                # plateau criteria (coarse, band-robust - anti-overfit law):
                #  - every real band (low/prod/high) holds d3, zero changes
                #  - max band probes 4 but settles back: 0 < changes <= 3, final 3
                #  - pathological band drops: final < 3, changes <= 4
                #  - cooldown gap never violated
                ok_real = all(per_band[b]["final_d"] == [3, 3, 3] and per_band[b]["changes"] == [0, 0, 0]
                              for b in ("soak_low", "soak_prod", "soak_high"))
                ok_max = all(0 < c <= 3 for c in per_band["soak_max"]["changes"]) and \
                    all(f == 3 for f in per_band["soak_max"]["final_d"])
                ok_stress = all(f < 3 for f in per_band["stress_flat"]["final_d"]) and \
                    all(c <= 4 for c in per_band["stress_flat"]["changes"])
                ok_gap = all(per_band[b]["gap_ok"] for b in bands)
                plateau = ok_real and ok_max and ok_stress and ok_gap
                row = {"margin": margin, "window": window, "cooldown": cooldown,
                       "plateau": plateau, "bands": per_band}
                # neighbour stability: plateau must extend to all grid neighbours that exist
                table.append(row)
    # plateau regions: settings where plateau=True and >= half of existing neighbours are also plateau
    idx = {(r["margin"], r["window"], r["cooldown"]): r["plateau"] for r in table}
    def neigh(base, grid, mult):
        return base * mult if base * mult in grid else None  # grid steps are x2 on window/cooldown, +25 on margin
    def neigh_m(base, dm):
        cand = base + 25 * dm if dm else base
        return cand if cand in grid_margin else None
    for r in table:
        nb = 0
        tot = 0
        for dm in (-1, 0, 1):
            for dw in (-1, 0, 1):
                for dc in (-1, 0, 1):
                    if dm == dw == dc == 0:
                        continue
                    m = neigh_m(r["margin"], dm)
                    w = neigh(r["window"], grid_window, {0: 1, -1: 0.5, 1: 2}[dw])
                    c = neigh(r["cooldown"], grid_cooldown, {0: 1, -1: 0.5, 1: 2}[dc])
                    if m is None or w is None or c is None:
                        continue
                    key = (m, w, c)
                    if key == (r["margin"], r["window"], r["cooldown"]):
                        continue  # out-of-grid neighbour collapsed onto the point itself
                    tot += 1
                    nb += 1 if idx.get(key, False) else 0
        r["plateau_neighbors"] = f"{nb}/{tot}"
        r["plateau_robust"] = r["plateau"] and nb >= max(1, tot // 2)
    gate_runs = {}
    for name, fp, cp in (("prod_R2_shape", 0.55, 0.92), ("soak_xdeep_shape", 0.40, 0.80), ("weak_shape", 0.55, 0.60)):
        gate_runs[name] = [run_gate(fp, cp, w, c, s) for w in (64, 128) for c in (64,) for s in (11, 77)]
    results = {"soak_summary": soak_summary, "profiles_pm": {k: list(v) for k, v in bands.items()},
               "grid": {"margin": grid_margin, "window": grid_window, "cooldown": grid_cooldown,
                        "steps": STEPS, "seeds": seeds},
               "table": table, "gate": gate_runs,
               "robust_settings": [r for r in table if r["plateau_robust"]],
               "recommended_default": {"margin": 50, "window": 64, "cooldown": 64}}
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(results, indent=1))
    rob = results["robust_settings"]
    print(f"plateau-robust settings: {len(rob)} / {len(table)}")
    for r in rob[:12]:
        print("  margin", r["margin"], "window", r["window"], "cooldown", r["cooldown"], "neighbors", r["plateau_neighbors"])
    dflt = next((r for r in table if (r["margin"], r["window"], r["cooldown"]) == (50, 64, 64)), None)
    if dflt is not None:
        print("default (50,64,64): plateau =", dflt["plateau"], "neighbors", dflt["plateau_neighbors"])
        for b, v in dflt["bands"].items():
            print(f"  {b:12s} final_d {v['final_d']} changes {v['changes']} mean_d {v['mean_d']}")
    print("wrote", OUT)


if __name__ == "__main__":
    main()
