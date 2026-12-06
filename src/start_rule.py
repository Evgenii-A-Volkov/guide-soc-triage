"""Start rule of the per-group auto-closing certificates: four rules compared on development re-draws.

Usage (from the repository root, after src.group_close redraws and src.partition_robustness):
    python -m src.start_rule          # -> results/start_rule.json

Design: docs/stage5_start_rule_preregistration.md (committed before the run). Development data only (train-proper
out-of-fold scores of lgbm_tuned base+memory); no calibration-slice certificate, no test label.

Rules (all on the development part): R0 the stage-4 rule (gate 0.5, largest power x development closed count), R1 the
same with gate 0.2, R2 the largest predicted power, R3 R0 with a fallback to the R2 point, R4 the fallback procedure of
Wiens (2003) with weights delta / 2 on the R2 and R0 points.
Policies: global dev (delta), depth groups (D4, delta / 8 per group), depth x size cross partition (delta / 12 per
cell). Selection draws = incident re-draws seed 0, confirmation = incident re-draws seed 1, organization re-draws seed 0
descriptive. R0 must reproduce results/group_close_redraws.json and results/partition_robustness.json.
"""
import json

import numpy as np
from scipy.stats import binom

from src.auto_close import ALPHAS, DELTA, Q_MAX, Q_STEP, closed_counts
from src.config import RESULTS_DIR, to_json
from src.group_close import N_DRAWS, POWER_MIN, Pool, reject_count, split_draw
from src.partition_robustness import build_partitions

RULES = ["R0", "R1", "R2", "R3", "R4"]
GATE_R1 = 0.2
CAUSE_CELLS = ["5-49 x < 200", "5-49 x 200-1,999", "5-49 x >= 2,000"]
MC_NOISE = 0.035


def start_points(dev_s, dev_tp, n_cal, alpha, delta):
    """Grid and the start index of every rule (-1 = no start) from one development part."""
    grid = np.unique(np.quantile(dev_s, np.arange(Q_STEP, Q_MAX + 1e-12, Q_STEP)))
    n, k = closed_counts(dev_s, dev_tp, grid)
    r = np.where(n > 0, k / np.maximum(n, 1), 1.0)
    m = np.round(n * n_cal / max(len(dev_s), 1)).astype(int)
    c = reject_count(m, alpha, delta)
    power = np.where(c >= 0, binom.cdf(np.maximum(c, 0), np.maximum(m, 1), r), 0.0)

    def gated(gate):
        value = np.where(power >= gate, power * n, -1.0)
        return int(np.argmax(value)) if value.max() > 0 else -1
    j0 = gated(POWER_MIN)
    if power.max() > 0:
        best = np.flatnonzero(power == power.max())
        j2 = int(best[np.argmax(n[best])])
    else:
        j2 = -1
    j3 = j0 if j0 >= 0 else j2
    return grid, {"R0": j0, "R1": gated(GATE_R1), "R2": j2, "R3": j3}


def certify_from(cal_s, cal_tp, grid, j0, alpha, delta):
    """Fixed sequence from grid[j0] toward more closing on the calibration part; threshold or None."""
    if j0 < 0 or len(cal_s) == 0:
        return None
    g = grid[j0:]
    n, k = closed_counts(cal_s, cal_tp, g)
    p = np.where(n > 0, binom.cdf(k, np.maximum(n, 1), alpha), 1.0)
    fail = np.flatnonzero(p > delta)
    last = (fail[0] if len(fail) else len(g)) - 1
    return float(g[last]) if last >= 0 else None


def p_values(cal_s, cal_tp, grid, idx, alpha):
    n, k = closed_counts(cal_s, cal_tp, grid[idx])
    return np.where(n > 0, binom.cdf(k, np.maximum(n, 1), alpha), 1.0)


def wiens_fallback(cal_s, cal_tp, grid, j2, j0, alpha, delta):
    """R4, the fallback procedure for ordered hypotheses (Wiens 2003) with weight delta / 2 on the R2 point and delta / 2
    on the R0 point: walk from j2 at delta / 2; the R0 point is tested at delta if every test from j2 to j0 - 1
    rejected, else at delta / 2 (points after a failure and before j0 carry no weight); past j0 continue while tests
    reject. Without an R0 point the R2 sequence gets the full delta (= R3); with j2 == j0 it is R0. Returns the most
    lenient rejected threshold or None."""
    if j2 < 0:
        return None
    if j0 < 0:
        return certify_from(cal_s, cal_tp, grid, j2, alpha, delta)
    if j2 >= j0:
        return certify_from(cal_s, cal_tp, grid, j0, alpha, delta)
    last = -1
    p1 = p_values(cal_s, cal_tp, grid, np.arange(j2, j0), alpha)
    fail = np.flatnonzero(p1 > delta / 2)
    all_rejected = len(fail) == 0
    if not all_rejected and fail[0] > 0:
        last = j2 + fail[0] - 1
    elif all_rejected:
        last = j0 - 1
    level = delta if all_rejected else delta / 2
    p2 = p_values(cal_s, cal_tp, grid, np.arange(j0, len(grid)), alpha)
    fail2 = np.flatnonzero(p2 > level)
    stop = fail2[0] if len(fail2) else len(p2)
    if stop > 0:
        last = j0 + stop - 1
    return float(grid[last]) if last >= 0 else None


def run_policy(P, g, b, delta_group, cal, dev, ev, alpha, pool_cells=None):
    """Closed masks over ev for every rule, per-group closed / TP / n counts, and (pool_cells: {group code: (sorted
    pool scores, TPs in that order)}) the power at each rule's start with the pool's TP shares."""
    closed = {rl: np.zeros(ev.sum(), bool) for rl in RULES}
    start_power = {}
    for v in range(b):
        cm, dm = cal & (g == v), dev & (g == v)
        if dm.sum() == 0 or cm.sum() == 0:
            continue
        n_cal = int(cm.sum())
        grid, js = start_points(P.s[dm], P.tp[dm], n_cal, alpha, delta_group)
        for rl in RULES:
            if rl == "R4":
                t = wiens_fallback(P.s[cm], P.tp[cm], grid, js["R2"], js["R0"], alpha, delta_group)
            else:
                t = certify_from(P.s[cm], P.tp[cm], grid, js[rl], alpha, delta_group)
            if t is not None:
                closed[rl] |= (g[ev] == v) & (P.s[ev] <= t)
        if pool_cells and v in pool_cells:
            ps, ptp = pool_cells[v]
            for rl in ["R0", "R1", "R2", "R3"]:
                j = js[rl]
                if j < 0:
                    start_power[(v, rl)] = 0.0
                    continue
                n_t = int(np.searchsorted(ps, grid[j], side="right"))
                r_t = float(ptp[:n_t].mean()) if n_t else 1.0
                m = int(round(n_t / len(ps) * n_cal))
                c = int(reject_count(m, alpha, delta_group))
                start_power[(v, rl)] = float(binom.cdf(c, m, r_t)) if c >= 0 and m > 0 else 0.0
    tp_ev, g_ev = P.tp[ev], g[ev]
    out = {rl: {"closed_share": float(cl.mean()), "tp_loss_share": float((cl & tp_ev).sum() / max(tp_ev.sum(), 1)),
                "groups": [[int((cl & (g_ev == v)).sum()), int((cl & tp_ev & (g_ev == v)).sum()), int((g_ev == v).sum())]
                           for v in range(b)]}
           for rl, cl in closed.items()}
    for (v, rl), pw in start_power.items():
        out[rl].setdefault("start_power", {})[v] = pw
    return out


def summarize(recs, labels, alpha):
    cs = np.array([r["closed_share"] for r in recs])
    a = np.array([r["groups"] for r in recs], float)                      # draws x groups x (closed, tp closed, n)
    tot = a.sum(axis=1)
    risk = np.where(tot[:, 0] > 0, tot[:, 1] / np.maximum(tot[:, 0], 1), 0.0)
    rg = np.where(a[..., 0] > 0, a[..., 1] / np.maximum(a[..., 0], 1), 0.0)
    return {"mean_closed_share": round(float(cs.mean()), 4),
            "mean_tp_loss_share": round(float(np.mean([r["tp_loss_share"] for r in recs])), 5),
            "violation_rate": round(float((risk > alpha).mean()), 4),
            "any_group_violation_rate": round(float((rg > alpha).any(axis=1).mean()), 4),
            "groups": {lab: {"violation_rate": round(float((rg[:, v] > alpha).mean()), 4),
                             "share_of_draws_closing": round(float((a[:, v, 0] > 0).mean()), 4),
                             "mean_closed_share": round(float((a[:, v, 0] / np.maximum(a[:, v, 2], 1)).mean()), 4),
                             "mean_closed_count": round(float(a[:, v, 0].mean()), 1)}
                       for v, lab in enumerate(labels)},
            **({"mean_start_power_pool_shares": {
                labels[v]: round(float(np.mean([r["start_power"][v] for r in recs if v in r.get("start_power", {})])), 4)
                for v in sorted({v for r in recs for v in r.get("start_power", {})})}}
               if any("start_power" in r for r in recs) else {}),
            "per_draw_closed_share": [round(float(x), 6) for x in cs]}


def run_set(P, policies, seed, kind, pool_cells):
    rng = np.random.default_rng(seed)
    recs = {}
    for _ in range(N_DRAWS[kind]):
        cal, dev, ev = split_draw(rng, len(P.s), None if kind == "incident" else P.org)
        for name, (g, labels, dgrp) in policies.items():
            for a in ALPHAS:
                res = run_policy(P, g, len(labels), dgrp, cal, dev, ev, a, pool_cells if name == "D4 x size" else None)
                for rl in RULES:
                    recs.setdefault((name, a, rl), []).append(res[rl])
    return {name: {str(a): {rl: summarize(recs[(name, a, rl)], labels, a) for rl in RULES} for a in ALPHAS}
            for name, (g, labels, dgrp) in policies.items()}


def main():
    P = Pool()
    parts, _ = build_partitions(P.n_ref[P.proper], P.grp["size"])
    cross, cross_labels = parts["D4 x size"]
    policies = {"global dev": (np.zeros(len(P.s), int), ["all"], DELTA),
                "depth groups": (P.grp["depth"], ["0", "1-4", "5-49", "50+"], DELTA / 8),
                "D4 x size": (cross, cross_labels, DELTA / len(cross_labels))}
    pool_cells = {}
    for lab in CAUSE_CELLS:
        v = cross_labels.index(lab)
        order = np.argsort(P.s[cross == v])
        pool_cells[v] = (P.s[cross == v][order], P.tp[cross == v][order])
    out = {"design": {"rules": RULES, "gate_r1": GATE_R1, "alphas": ALPHAS, "delta": DELTA}}
    out["selection"] = run_set(P, policies, 0, "incident", pool_cells)
    out["organization"] = run_set(P, policies, 0, "org", pool_cells)
    # implementation check: R0 reproduces the stage-4 re-draws and the partition-robustness cross partition
    gc = json.loads((RESULTS_DIR / "group_close_redraws.json").read_text(encoding="utf-8"))
    pr = json.loads((RESULTS_DIR / "partition_robustness.json").read_text(encoding="utf-8"))
    chk = {}
    for kind, key in (("incident", "selection"), ("org", "organization")):
        for a in ALPHAS:
            for pol in ("global dev", "depth groups"):
                mine, ref = out[key][pol][str(a)]["R0"], gc[kind][pol][str(a)]
                ok = (mine["mean_closed_share"] == ref["mean_closed_share"] and mine["violation_rate"] == ref["violation_rate"]
                      and mine["mean_tp_loss_share"] == ref["mean_tp_loss_share"])
                if pol == "depth groups":
                    ok = ok and mine["any_group_violation_rate"] == ref["depth"]["any_group_violation_rate"]
                chk[f"{kind} {pol} {a}"] = bool(ok)
            mine, ref = out[key]["D4 x size"][str(a)]["R0"], pr[kind][str(a)]["D4 x size"]
            chk[f"{kind} D4 x size {a}"] = bool(mine["mean_closed_share"] == ref["mean_closed_share"]
                                                and mine["any_group_violation_rate"] == ref["groups"]["any_group_violation_rate"])
    out["reproduction_check"] = chk
    (RESULTS_DIR / "start_rule.json").write_text(to_json(out, indent=1), encoding="utf-8")
    if not all(chk.values()):
        raise AssertionError(f"reproduction check failed: {chk}")
    out["confirmation"] = run_set(P, policies, 1, "incident", pool_cells)
    # adoption (design section 4)
    sel, conf = out["selection"], out["confirmation"]
    if not all(sel[p][str(a)]["R0"]["any_group_violation_rate"] <= DELTA + MC_NOISE for p in policies for a in ALPHAS):
        (RESULTS_DIR / "start_rule.json").write_text(to_json(out, indent=1), encoding="utf-8")
        raise AssertionError("R0 fails the validity gate: implementation error")
    valid = [rl for rl in RULES if all(sel[p][str(a)][rl]["any_group_violation_rate"] <= DELTA + MC_NOISE
                                       for p in policies for a in ALPHAS)]

    def noninf(res, rl, pols):
        return all(res[p][str(a)][rl]["mean_closed_share"] >= res[p][str(a)]["R0"]["mean_closed_share"] - 0.005
                   for p in pols for a in ALPHAS)
    other = [p for p in policies if p != "D4 x size"]
    eligible = [rl for rl in valid if noninf(sel, rl, ["D4 x size"])]          # cross partition, all alphas
    everywhere = {rl: noninf(sel, rl, other) for rl in eligible}               # sets the scope
    gains = {rl: sel["D4 x size"]["0.01"][rl]["mean_closed_share"] - sel["D4 x size"]["0.01"]["R0"]["mean_closed_share"]
             for rl in eligible}
    material = {rl: g_ for rl, g_ in gains.items() if rl != "R0" and g_ >= 0.005}
    if not material:
        adopted = "R0"
    else:
        broad = {rl: g_ for rl, g_ in material.items() if everywhere[rl]}
        adopted = max(broad, key=broad.get) if broad else max(material, key=material.get)
    scope = "all policies" if adopted == "R0" or everywhere[adopted] else "cross partition only"
    paired, cells = {}, {}
    labels_cross = policies["D4 x size"][1]
    for rl in RULES:
        d = (np.array(conf["D4 x size"]["0.01"][rl]["per_draw_closed_share"])
             - np.array(conf["D4 x size"]["0.01"]["R0"]["per_draw_closed_share"]))
        paired[rl] = {"gain_mean": round(float(d.mean()), 4), "gain_se": round(float(d.std(ddof=1) / np.sqrt(len(d))), 4)}
        # per-cell source of the cross-partition gain at alpha 1% (selection draws): closed-count difference / eval size
        n_ev = len(P.s) - 70711 - 150000
        cells[rl] = {lab: round((sel["D4 x size"]["0.01"][rl]["groups"][lab]["mean_closed_count"]
                                 - sel["D4 x size"]["0.01"]["R0"]["groups"][lab]["mean_closed_count"]) / n_ev, 5)
                     for lab in labels_cross}
    out["adoption"] = {"valid_rules": valid, "eligible_noninferior_cross": eligible,
                       "noninferior_global_and_depth": everywhere,
                       "gain_vs_r0_cross_1pct_selection": {k: round(v, 4) for k, v in gains.items()},
                       "adopted": adopted, "scope": scope, "confirmation_paired_gain_cross_1pct": paired,
                       "selection_gain_by_cell_cross_1pct": cells}
    if adopted != "R0":
        ok_valid = all(conf[p][str(a)][adopted]["any_group_violation_rate"] <= DELTA + MC_NOISE
                       for p in policies for a in ALPHAS)
        pg = paired[adopted]
        ok_scope = noninf(conf, adopted, ["D4 x size"] + (other if scope == "all policies" else []))
        out["adoption"]["confirmation_validity_holds"] = bool(ok_valid)
        out["adoption"]["confirmation_noninferiority_holds"] = bool(ok_scope)
        out["adoption"]["confirmed"] = bool(ok_valid and ok_scope and pg["gain_mean"] > 2 * pg["gain_se"])
    # R0's mean start power at alpha 1% must equal the partition note's L2 (results/partition_robustness_cause3.json)
    c3 = json.loads((RESULTS_DIR / "partition_robustness_cause3.json").read_text(encoding="utf-8"))
    out["start_power_check"] = {lab: sel["D4 x size"]["0.01"]["R0"]["mean_start_power_pool_shares"][lab]
                                == c3["cells"][lab]["L2_power_at_development_start"] for lab in CAUSE_CELLS}
    (RESULTS_DIR / "start_rule.json").write_text(to_json(out, indent=1), encoding="utf-8")
    print(to_json({k: out[k] for k in ("reproduction_check", "adoption")}, indent=1))

if __name__ == "__main__":
    main()
