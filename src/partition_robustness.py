"""Memory-depth partition robustness of the per-group auto-closing certificates, and the depth x organization-size
cross partition.

Usage (from the repository root, after src.group_close redraws):
    python -m src.partition_robustness          # -> results/partition_robustness.json

Design: docs/stage5_partition_robustness_design.md (committed before the run). Development data only: train-proper
out-of-fold scores of lgbm_tuned base+memory and the re-draw scheme of src.group_close (same seed, same draws);
no calibration-slice certificate, no test label.

Partitions of the visible (organization, detector set) reference count n_ref (the zero group is its own group in
each): D4 (the stage-4 cut points 1, 5, 50), log-spaced D3-log / D4-log / D5-log, quantile D3-q / D4-q / D5-q (the
zero group plus equal-count groups of n_ref >= 1, cut points from train-proper n_ref, label-free), and the cross
partition D4 x organization size (12 cells). Each is certified alone with delta / b per group (src.group_close
certify_dev); references on the same draws: the stage-3 global threshold and D4 with the stage-4 split delta / (2 b),
which must reproduce results/group_close_redraws.json "depth groups".

Readouts per partition, alpha and draw kind: R1 the gradient under the global threshold (closed share, mean P(TP)
among closed, realized TP share among closed per group); R2 the per-group certificate (closed share, TP loss share,
violation rates per group and in any group, cost against the global threshold); R3 realized share and violation rate
per organization-size group; R3b realized share and violation rate per D4 bin under every certificate. A pruned
variant of every partition (delta shared among the groups with a development start) is reported next to it. The
stability criterion S1, S2, S3b (design section 3) is evaluated in code; S3a and S4 are reported.
"""
import json
import time

import numpy as np

from src.auto_close import ALPHAS, DELTA, Q_MAX, Q_STEP, certify
from src.group_close import POWER_MIN
from src.config import RESULTS_DIR, to_json
from src.group_close import DEPTH_EDGES, N_DRAWS, SEED, SIZE_LABELS, Pool, certify_dev, split_draw, start_index

LOG_EDGES = {"D3-log": [1, 10], "D4-log": [1, 10, 100], "D5-log": [1, 4, 16, 64]}
QUANT_GROUPS = {"D3-q": 2, "D4-q": 3, "D5-q": 4}
ALTERNATIVES = list(LOG_EDGES) + list(QUANT_GROUPS)
MC_NOISE = 0.035
S1_RATIO, S1_SHARE, S2_LO, S2_HI, S3B_RATE = 2.0, 0.9, 0.5, 1.5, 0.1
QUANT_EDGES_EXPECTED = {"D3-q": [1, 305], "D4-q": [1, 94, 986], "D5-q": [1, 48, 305, 1731]}


def labels_from_edges(edges):
    """Group labels for np.digitize(n_ref, edges) with edges starting at 1: '0', 'a-b', ..., 'last+'."""
    out = ["0"]
    for lo, hi in zip(edges[:-1], edges[1:]):
        out.append(f"{lo}-{hi - 1}" if hi - 1 > lo else f"{lo}")
    return out + [f"{edges[-1]}+"]


def quantile_edges(n_ref, q):
    """Cut points: 1, then the q-quantiles of n_ref among incidents with n_ref >= 1 (integers, strictly increasing)."""
    pos = n_ref[n_ref >= 1]
    inner = np.unique(np.ceil(np.quantile(pos, np.arange(1, q) / q)).astype(int))
    return [1] + [int(e) for e in inner if e > 1]


def build_partitions(n_ref, size_code):
    """{name: (codes, labels)} for every partition of the design."""
    parts = {"D4": (np.digitize(n_ref, DEPTH_EDGES), labels_from_edges(DEPTH_EDGES))}
    edges_used = {"D4": DEPTH_EDGES}
    for name, edges in LOG_EDGES.items():
        parts[name] = (np.digitize(n_ref, edges), labels_from_edges(edges))
        edges_used[name] = edges
    for name, q in QUANT_GROUPS.items():
        edges = quantile_edges(n_ref, q)
        parts[name] = (np.digitize(n_ref, edges), labels_from_edges(edges))
        edges_used[name] = edges
    d4 = parts["D4"][0]
    labs = [f"{d} x {s}" for d in parts["D4"][1] for s in SIZE_LABELS]
    parts["D4 x size"] = (d4 * len(SIZE_LABELS) + size_code, labs)
    return parts, edges_used


def certify_groups(s, tp, g, b, cal, dev, ev, alpha, delta_group):
    """Closed mask over ev for per-group certificates with delta_group each."""
    closed = np.zeros(ev.sum(), bool)
    for v in range(b):
        t, _ = certify_dev(s[cal & (g == v)], tp[cal & (g == v)], s[dev & (g == v)], tp[dev & (g == v)],
                           alpha, delta_group)
        if t is not None:
            closed |= (g[ev] == v) & (s[ev] <= t)
    return closed


def certify_groups_pruned(s, tp, g, b, cal, dev, ev, alpha, delta_total):
    """As certify_groups, with delta_total shared only among the groups whose development data gives a start at
    delta_total / b (decided on development data alone; src.group_close.depth_pruned for any partition)."""
    live = []
    for v in range(b):
        ds, dt = s[dev & (g == v)], tp[dev & (g == v)]
        if len(ds) == 0:
            continue
        grid = np.unique(np.quantile(ds, np.arange(Q_STEP, Q_MAX + 1e-12, Q_STEP)))
        if start_index(ds, dt, grid, int((cal & (g == v)).sum()), alpha, delta_total / b) >= 0:
            live.append(v)
    closed = np.zeros(ev.sum(), bool)
    for v in live:
        t, _ = certify_dev(s[cal & (g == v)], tp[cal & (g == v)], s[dev & (g == v)], tp[dev & (g == v)],
                           alpha, delta_total / len(live))
        if t is not None:
            closed |= (g[ev] == v) & (s[ev] <= t)
    return closed


def group_counts(closed, tp, g, b):
    """Per group: [closed, TP closed, n] on the evaluation rows."""
    return [[int((closed & (g == v)).sum()), int((closed & tp & (g == v)).sum()), int((g == v).sum())]
            for v in range(b)]


def summarize_groups(draws, labels, alpha):
    a = np.array(draws, float)                               # draws x groups x (closed, tp closed, n)
    r = np.where(a[..., 0] > 0, a[..., 1] / np.maximum(a[..., 0], 1), 0.0)
    over = r > alpha
    out = {lab: {"violation_rate": round(float(over[:, v].mean()), 4),
                 "mean_closed_share": round(float((a[:, v, 0] / np.maximum(a[:, v, 2], 1)).mean()), 4),
                 "pooled_realized": (round(float(a[:, v, 1].sum() / a[:, v, 0].sum()), 5)
                                     if a[:, v, 0].sum() > 0 else None),
                 "share_of_draws_closing": round(float((a[:, v, 0] > 0).mean()), 4),
                 "mean_closed_count": round(float(a[:, v, 0].mean()), 1)}
           for v, lab in enumerate(labels)}
    out["any_group_violation_rate"] = round(float(over.any(axis=1).mean()), 4)
    return out


def main():
    start = time.time()
    P = Pool()
    parts, edges_used = build_partitions(P.n_ref[P.proper], P.grp["size"])
    for name, e in QUANT_EDGES_EXPECTED.items():
        assert edges_used[name] == e, (name, edges_used[name])
    size_g = P.grp["size"]
    d4 = parts["D4"][0]
    out = {"design": {"pool": int(len(P.s)), "delta": DELTA, "alphas": ALPHAS, "draws": N_DRAWS,
                      "edges": edges_used, "group_sizes": {n: {lab: int((g == v).sum()) for v, lab in enumerate(labs)}
                                                           for n, (g, labs) in parts.items()}}}
    ref = json.loads((RESULTS_DIR / "group_close_redraws.json").read_text(encoding="utf-8"))
    for kind in ["incident", "org"]:
        rng = np.random.default_rng(SEED)
        acc = {}                                              # key -> list of per-draw records
        for i in range(N_DRAWS[kind]):
            cal, dev, ev = split_draw(rng, len(P.s), None if kind == "incident" else P.org)
            tp_ev, s_ev = P.tp[ev], P.s[ev]
            for a in ALPHAS:
                # global stage-3 threshold: R1 gradient per partition group and R3 size groups
                t = certify(P.s[cal], P.tp[cal], P.s[dev], a)["threshold"]
                closed = (s_ev <= t) if t is not None else np.zeros(ev.sum(), bool)
                acc.setdefault(("global s3", a, "total"), []).append([int(closed.sum()), int((closed & tp_ev).sum()),
                                                                      int(ev.sum()), int(tp_ev.sum())])
                acc.setdefault(("global s3", a, "size"), []).append(group_counts(closed, tp_ev, size_g[ev], 3))
                for name, (g, labs) in parts.items():
                    ge = g[ev]
                    acc.setdefault(("global s3", a, name), []).append(group_counts(closed, tp_ev, ge, len(labs)))
                    acc.setdefault(("global s3 mean p", a, name), []).append(
                        [[float(s_ev[closed & (ge == v)].sum()), int((closed & (ge == v)).sum())]
                         for v in range(len(labs))])
                # per-group certificates per partition (alone: delta / b), plus the stage-4 reproduction of D4
                runs = [(name, name, DELTA / len(labs), False) for name, (_, labs) in parts.items()]
                runs += [(f"{name} pruned", name, DELTA, True) for name in parts]
                runs.append(("D4 (stage-4 delta split)", "D4", DELTA / (2 * len(parts["D4"][1])), False))
                for key, name, dg, pruned in runs:
                    g, labs = parts[name]
                    if pruned:
                        closed = certify_groups_pruned(P.s, P.tp, g, len(labs), cal, dev, ev, a, dg)
                    else:
                        closed = certify_groups(P.s, P.tp, g, len(labs), cal, dev, ev, a, dg)
                    acc.setdefault((key, a, "total"), []).append([int(closed.sum()), int((closed & tp_ev).sum()),
                                                                 int(ev.sum()), int(tp_ev.sum())])
                    acc.setdefault((key, a, "groups"), []).append(group_counts(closed, tp_ev, g[ev], len(labs)))
                    acc.setdefault((key, a, "size"), []).append(group_counts(closed, tp_ev, size_g[ev], 3))
                    acc.setdefault((key, a, "d4"), []).append(group_counts(closed, tp_ev, d4[ev], 4))
            if (i + 1) % 25 == 0:
                print(kind, i + 1, round(time.time() - start), "s", flush=True)

        # ---- summaries
        res = {}
        for a in ALPHAS:
            ra = {}
            tot = np.array(acc[("global s3", a, "total")], float)
            g_closed = (tot[:, 0] / tot[:, 2]).mean()
            ra["global s3"] = {"mean_closed_share": round(float(g_closed), 4),
                               "mean_tp_loss_share": round(float((tot[:, 1] / tot[:, 3]).mean()), 5),
                               "size": summarize_groups(acc[("global s3", a, "size")], SIZE_LABELS, a),
                               "gradient": {}}
            for name, (_, labs) in parts.items():
                cnt = np.array(acc[("global s3", a, name)], float)
                mp = np.array(acc[("global s3 mean p", a, name)], float)
                per_draw = np.where(cnt[..., 0] > 0, cnt[..., 1] / np.maximum(cnt[..., 0], 1), np.nan)
                with np.errstate(divide="ignore", invalid="ignore"):
                    ratio0 = per_draw[:, 0] / per_draw[:, -1]
                    ratio1 = per_draw[:, 1] / per_draw[:, -1]
                ra["global s3"]["gradient"][name] = {
                    lab: {"closed_share": round(float(cnt[:, v, 0].sum() / cnt[:, v, 2].sum()), 4),
                          "mean_p_tp_closed": round(float(mp[:, v, 0].sum() / max(mp[:, v, 1].sum(), 1)), 5),
                          "pooled_realized": round(float(cnt[:, v, 1].sum() / max(cnt[:, v, 0].sum(), 1)), 5)}
                    for v, lab in enumerate(labs)}
                grad = ra["global s3"]["gradient"][name]
                grad["share_draws_zero_ge_3x_deepest"] = round(float(np.mean(np.nan_to_num(ratio0, nan=0.0) >= 3)), 4)
                grad["share_draws_shallowest_nonzero_ge_2x_deepest"] = round(
                    float(np.mean(np.nan_to_num(ratio1, nan=0.0) >= S1_RATIO)), 4)
                grad["adjacent_inversions"] = {
                    f"{labs[v]} < {labs[v + 1]}": {"share_of_draws": round(float(np.mean(per_draw[:, v + 1] > per_draw[:, v])), 4),
                                                  "pooled": [grad[labs[v]]["pooled_realized"],
                                                             grad[labs[v + 1]]["pooled_realized"]]}
                    for v in range(len(labs) - 1)}
            for key in [*parts, *[f"{n} pruned" for n in parts], "D4 (stage-4 delta split)"]:
                name = "D4" if key.startswith("D4 (") else key.removesuffix(" pruned")
                tot = np.array(acc[(key, a, "total")], float)
                risk = np.where(tot[:, 0] > 0, tot[:, 1] / np.maximum(tot[:, 0], 1), 0.0)
                closed_share = (tot[:, 0] / tot[:, 2]).mean()
                ra[key] = {"mean_closed_share": round(float(closed_share), 4),
                           "cost_vs_global_s3": round(float(g_closed - closed_share), 4),
                           "mean_tp_loss_share": round(float((tot[:, 1] / tot[:, 3]).mean()), 5),
                           "violation_rate": round(float((risk > a).mean()), 4),
                           "groups": summarize_groups(acc[(key, a, "groups")], parts[name][1], a),
                           "size": summarize_groups(acc[(key, a, "size")], SIZE_LABELS, a),
                           "d4_bins": summarize_groups(acc[(key, a, "d4")], parts["D4"][1], a)}
            res[str(a)] = ra
        # implementation check: D4 with the stage-4 delta split and global s3 reproduce group_close_redraws.json;
        # written to the results file before the run stops on a mismatch
        checks = {}
        for a in ALPHAS:
            mine, theirs = res[str(a)]["D4 (stage-4 delta split)"], ref[kind]["depth groups"][str(a)]
            checks[str(a)] = {
                "closed_share": mine["mean_closed_share"] == theirs["mean_closed_share"],
                "violation_rate": mine["violation_rate"] == theirs["violation_rate"],
                "any_group": mine["groups"]["any_group_violation_rate"] == theirs["depth"]["any_group_violation_rate"],
                "global_s3_closed_share": (res[str(a)]["global s3"]["mean_closed_share"]
                                           == ref[kind]["global s3"][str(a)]["mean_closed_share"])}
        out[kind] = {**res, "reproduction_check": checks}
        (RESULTS_DIR / "partition_robustness.json").write_text(to_json(out, indent=1), encoding="utf-8")
        if not all(all(c.values()) for c in checks.values()):
            raise AssertionError(f"reproduction check failed ({kind}): {checks}")

    # ---- stability criterion S1, S2, S3b (incident draws, alpha 1%); S3a reported; S4
    inc = out["incident"]
    crit = {}
    d4_cost = inc["0.01"]["D4"]["cost_vs_global_s3"]
    for name in ALTERNATIVES:
        grad = inc["0.01"]["global s3"]["gradient"][name]
        s1 = bool(grad["share_draws_shallowest_nonzero_ge_2x_deepest"] >= S1_SHARE
                  and all(v["share_of_draws"] < S1_SHARE for v in grad["adjacent_inversions"].values()))
        cost = inc["0.01"][name]["cost_vs_global_s3"]
        s2 = bool(S2_LO * d4_cost <= cost <= S2_HI * d4_cost)
        s3b = bool(inc["0.01"][name]["d4_bins"]["1-4"]["violation_rate"] <= S3B_RATE)
        s3a = bool(all(inc[str(a)][name]["groups"]["0"]["share_of_draws_closing"] <= 0.1 for a in (0.001, 0.005)))
        crit[name] = {"S1_gradient": s1, "S2_price": s2, "S3b_thin_memory_1_4": s3b, "cost_vs_global_s3": cost,
                      "S3a_zero_group_closes_nothing_reported": s3a}
    s4 = {f"{name} @ alpha {a}": bool(inc[str(a)][name]["groups"]["any_group_violation_rate"] <= DELTA + MC_NOISE)
          for name in parts for a in ALPHAS}
    out["criterion"] = {"per_partition": crit, "d4_cost_vs_global_s3": d4_cost,
                        "stable": bool(all(v["S1_gradient"] and v["S2_price"] and v["S3b_thin_memory_1_4"]
                                           for v in crit.values())),
                        "S4_implementation": s4}
    (RESULTS_DIR / "partition_robustness.json").write_text(to_json(out, indent=1), encoding="utf-8")
    print(to_json(out["criterion"], indent=1))


ZERO_TP_MIN = 477                                   # ceil(ln(120) / -ln(0.99)): zero-TP closed count at alpha 1%, delta / 12
CAUSE_CELLS = ["5-49 x < 200", "5-49 x 200-1,999", "5-49 x >= 2,000"]


def cause():
    """Post hoc (design section 7): why cells of the cross partition are seldom certified - risk or sample size."""
    from scipy.stats import binom as _binom
    from src.auto_close import closed_counts
    from src.group_close import reject_count
    P = Pool()
    parts, _ = build_partitions(P.n_ref[P.proper], P.grp["size"])
    g, labs = parts["D4 x size"]
    a, dg = 0.01, DELTA / len(labs)
    cells = {lab: labs.index(lab) for lab in CAUSE_CELLS}
    out = {"note": "post hoc, docs/stage5_partition_robustness_design.md section 7", "alpha": a, "delta_cell": dg,
           "zero_tp_min": ZERO_TP_MIN, "pool": {}, "draws": {}}
    for lab, v in cells.items():
        m = g == v
        s_c, tp_c = P.s[m], P.tp[m]
        order = np.argsort(s_c)
        out["pool"][lab] = {"n": int(m.sum()), "tp_share": round(float(tp_c.mean()), 4),
                            **{f"tp_share_lowest_{int(q * 100)}pct": round(float(tp_c[order[:int(q * len(s_c))]].mean()), 4)
                               for q in (0.1, 0.25, 0.5)}}
    rng = np.random.default_rng(SEED)
    rec = {lab: [] for lab in cells}
    for _ in range(N_DRAWS["incident"]):
        cal, dev, ev = split_draw(rng, len(P.s), None)
        for lab, v in cells.items():
            cm, dm = cal & (g == v), dev & (g == v)
            t, info = certify_dev(P.s[cm], P.tp[cm], P.s[dm], P.tp[dm], a, dg)
            ds, dt = P.s[dm], P.tp[dm]
            grid = np.unique(np.quantile(ds, np.arange(Q_STEP, Q_MAX + 1e-12, Q_STEP)))
            n, k = closed_counts(ds, dt, grid)
            r = np.where(n > 0, k / np.maximum(n, 1), 1.0)
            big = n >= 0.05 * len(ds)
            mp = np.round(n * cm.sum() / max(len(ds), 1)).astype(int)
            c = reject_count(mp, a, dg)
            power = np.where(c >= 0, _binom.cdf(np.maximum(c, 0), np.maximum(mp, 1), r), 0.0)
            low = big & (r <= a / 2)
            if t is not None:
                cat = "certified"
            elif not low.any():
                cat = "risk"
            else:
                j = np.flatnonzero(low)[np.argmax(n[low])]           # the most-closing low-risk point
                cat = "sample size" if (mp[j] < ZERO_TP_MIN or power[j] < POWER_MIN) else "other"
            rec[lab].append({"outcome": info.get("reason", "certified") if t is None else "certified", "category": cat,
                             "n_cal_cell": int(cm.sum()), "n_dev_cell": int(dm.sum()),
                             "min_dev_risk_5pct": round(float(r[big].min()), 5) if big.any() else None,
                             "pred_cal_closed_at_low": int(mp[low].max()) if low.any() else 0})
    for lab, rs in rec.items():
        unc = [x for x in rs if x["category"] != "certified"]
        cats = {cc: sum(x["category"] == cc for x in unc) for cc in ("risk", "sample size", "other")}
        major = max(cats, key=cats.get) if unc else None
        out["draws"][lab] = {
            "share_certified": round(1 - len(unc) / len(rs), 4), "uncertified": len(unc), "categories": cats,
            "cause": major if unc and cats[major] > len(unc) / 2 else "unread",
            "outcomes": {o: sum(x["outcome"] == o for x in rs) for o in {x["outcome"] for x in rs}},
            "mean_n_cal_cell": round(float(np.mean([x["n_cal_cell"] for x in rs])), 1),
            "median_min_dev_risk_5pct": float(np.median([x["min_dev_risk_5pct"] for x in rs if x["min_dev_risk_5pct"] is not None])),
            "median_pred_cal_closed_at_low_risk": float(np.median([x["pred_cal_closed_at_low"] for x in rs]))}
    (RESULTS_DIR / "partition_robustness_cause.json").write_text(to_json(out, indent=1), encoding="utf-8")
    print(to_json(out, indent=1))


def cause2():
    """Second post hoc readout (design section 8): category x outcome table and pool-level oracle power per cell."""
    from scipy.stats import binom as _binom
    from src.auto_close import closed_counts
    from src.group_close import reject_count
    first = json.loads((RESULTS_DIR / "partition_robustness_cause.json").read_text(encoding="utf-8"))
    P = Pool()
    parts, _ = build_partitions(P.n_ref[P.proper], P.grp["size"])
    g, labs = parts["D4 x size"]
    a, dg = 0.01, DELTA / len(labs)
    out = {"note": "second post hoc readout, docs/stage5_partition_robustness_design.md section 8", "cells": {}}
    # A: rerun the section-7 classification on the same draws to cross it with the outcome
    rng = np.random.default_rng(SEED)
    table = {lab: {} for lab in CAUSE_CELLS}
    for _ in range(N_DRAWS["incident"]):
        cal, dev, ev = split_draw(rng, len(P.s), None)
        for lab in CAUSE_CELLS:
            v = labs.index(lab)
            cm, dm = cal & (g == v), dev & (g == v)
            t, info = certify_dev(P.s[cm], P.tp[cm], P.s[dm], P.tp[dm], a, dg)
            ds, dt = P.s[dm], P.tp[dm]
            grid = np.unique(np.quantile(ds, np.arange(Q_STEP, Q_MAX + 1e-12, Q_STEP)))
            n, k = closed_counts(ds, dt, grid)
            r = np.where(n > 0, k / np.maximum(n, 1), 1.0)
            mp = np.round(n * cm.sum() / max(len(ds), 1)).astype(int)
            c = reject_count(mp, a, dg)
            power = np.where(c >= 0, _binom.cdf(np.maximum(c, 0), np.maximum(mp, 1), r), 0.0)
            low = (n >= 0.05 * len(ds)) & (r <= a / 2)
            if t is not None:
                cat = "certified"
            elif not low.any():
                cat = "risk"
            else:
                j = np.flatnonzero(low)[np.argmax(n[low])]
                cat = "sample size" if (mp[j] < ZERO_TP_MIN or power[j] < POWER_MIN) else "other"
            outcome = "certified" if t is not None else info.get("reason")
            key = f"{cat} | {outcome}"
            table[lab][key] = table[lab].get(key, 0) + 1
    for lab in CAUSE_CELLS:
        v = labs.index(lab)
        m = g == v
        s_c, tp_c = P.s[m], P.tp[m]
        assert first["draws"][lab]["categories"] == {cc: sum(n_ for k_, n_ in table[lab].items()
                                                              if k_.startswith(cc + " |")) for cc in ("risk", "sample size", "other")}
        n_cal = first["draws"][lab]["mean_n_cal_cell"]
        grid = np.unique(np.quantile(s_c, np.arange(Q_STEP, Q_MAX + 1e-12, Q_STEP)))
        n, k = closed_counts(s_c, tp_c, grid)
        share = n / len(s_c)
        r = np.where(n > 0, k / np.maximum(n, 1), 1.0)

        def power_at(scale):
            mm = np.round(share * n_cal * scale).astype(int)
            cc = reject_count(mm, a, dg)
            return np.where(cc >= 0, _binom.cdf(np.maximum(cc, 0), np.maximum(mm, 1), r), 0.0)
        pw = power_at(1.0)
        j = int(np.argmax(pw))
        need = None
        for scale in np.arange(1.0, 40.01, 0.25):
            if power_at(scale)[j] >= 0.8:
                need = float(scale)
                break
        out["cells"][lab] = {"category_x_outcome": table[lab], "observed_share_certified": first["draws"][lab]["share_certified"],
                             "mean_n_cal_cell": n_cal, "oracle_max_power": round(float(pw[j]), 3),
                             "closed_share_at_max": round(float(share[j]), 4), "pool_risk_at_max": round(float(r[j]), 5),
                             "expected_cal_closed_at_max": int(round(share[j] * n_cal)),
                             "cal_size_multiple_for_power_0_8": need}
    lt = out["cells"]["5-49 x < 200"]
    out["reading"] = {"< 200 cause": ("low-score risk too close to alpha for its calibration size"
                                      if lt["oracle_max_power"] < 0.5 else "unread")}
    (RESULTS_DIR / "partition_robustness_cause2.json").write_text(to_json(out, indent=1), encoding="utf-8")
    print(to_json(out, indent=1))


def cause3():
    """Third post hoc readout (design section 9): oracle power L0 -> per-draw calibration size L1 -> development start
    L2 -> observed L3, per cell."""
    from scipy.stats import binom as _binom
    from src.auto_close import closed_counts
    from src.group_close import reject_count
    second = json.loads((RESULTS_DIR / "partition_robustness_cause2.json").read_text(encoding="utf-8"))
    P = Pool()
    parts, _ = build_partitions(P.n_ref[P.proper], P.grp["size"])
    g, labs = parts["D4 x size"]
    a, dg = 0.01, DELTA / len(labs)
    pool = {}
    for lab in CAUSE_CELLS:
        m = g == labs.index(lab)
        s_c, tp_c = P.s[m], P.tp[m]
        grid = np.unique(np.quantile(s_c, np.arange(Q_STEP, Q_MAX + 1e-12, Q_STEP)))
        n, k = closed_counts(s_c, tp_c, grid)
        pool[lab] = {"s": np.sort(s_c), "tp_sorted": tp_c[np.argsort(s_c)], "share": n / len(s_c),
                     "r": np.where(n > 0, k / np.maximum(n, 1), 1.0), "N": len(s_c)}

    def power(mm, r):
        mm = np.maximum(np.asarray(mm, int), 0)
        cc = reject_count(mm, a, dg)
        return np.where((cc >= 0) & (mm > 0), _binom.cdf(np.maximum(cc, 0), np.maximum(mm, 1), r), 0.0)

    rng = np.random.default_rng(SEED)
    rec = {lab: {"L1": [], "L2": [], "L3": []} for lab in CAUSE_CELLS}
    for _ in range(N_DRAWS["incident"]):
        cal, dev, ev = split_draw(rng, len(P.s), None)
        for lab in CAUSE_CELLS:
            v = labs.index(lab)
            cm, dm = cal & (g == v), dev & (g == v)
            n_cal = int(cm.sum())
            pc = pool[lab]
            rec[lab]["L1"].append(float(power(np.round(pc["share"] * n_cal), pc["r"]).max()))
            t, _ = certify_dev(P.s[cm], P.tp[cm], P.s[dm], P.tp[dm], a, dg)
            rec[lab]["L3"].append(1.0 if t is not None else 0.0)
            ds, dt = P.s[dm], P.tp[dm]
            grid = np.unique(np.quantile(ds, np.arange(Q_STEP, Q_MAX + 1e-12, Q_STEP)))
            j0 = start_index(ds, dt, grid, n_cal, a, dg)
            if j0 < 0:
                rec[lab]["L2"].append(0.0)
                continue
            n_t = int(np.searchsorted(pc["s"], grid[j0], side="right"))          # pool incidents with score <= start
            r_t = float(pc["tp_sorted"][:n_t].mean()) if n_t else 1.0
            rec[lab]["L2"].append(float(power(round(n_t / pc["N"] * n_cal), r_t)))
    out = {"note": "third post hoc readout, docs/stage5_partition_robustness_design.md section 9", "cells": {}}
    for lab in CAUSE_CELLS:
        L0 = second["cells"][lab]["oracle_max_power"]
        L1, L2, L3 = (float(np.mean(rec[lab][x])) for x in ("L1", "L2", "L3"))
        assert round(L3, 4) == second["cells"][lab]["observed_share_certified"], lab
        d = np.array(rec[lab]["L2"]) - np.array(rec[lab]["L3"])
        se = float(d.std(ddof=1) / np.sqrt(len(d)))
        comp = {"calibration-size variation": L0 - L1, "start chosen on development data": L1 - L2}
        complete = abs(L2 - L3) <= 2 * se
        out["cells"][lab] = {"L0_oracle_mean_size": L0, "L1_oracle_draw_size": round(L1, 4),
                             "L2_power_at_development_start": round(L2, 4), "L3_observed": round(L3, 4),
                             "share_draws_no_start": round(float(np.mean(np.array(rec[lab]["L2"]) == 0)), 4),
                             "components": {k_: round(v_, 4) for k_, v_ in comp.items()},
                             "residual": round(L2 - L3, 4), "residual_se": round(se, 4),
                             "decomposition_complete": bool(complete),
                             "main_source": max(comp, key=comp.get) if complete else "residual unread"}
    (RESULTS_DIR / "partition_robustness_cause3.json").write_text(to_json(out, indent=1), encoding="utf-8")
    print(to_json(out, indent=1))


def cause4():
    """Fourth post hoc readout (design section 10): L2 with the realized calibration closed count (L2b)."""
    from scipy.stats import binom as _binom
    from src.group_close import reject_count
    third = json.loads((RESULTS_DIR / "partition_robustness_cause3.json").read_text(encoding="utf-8"))
    P = Pool()
    parts, _ = build_partitions(P.n_ref[P.proper], P.grp["size"])
    g, labs = parts["D4 x size"]
    a, dg = 0.01, DELTA / len(labs)
    pool = {}
    for lab in CAUSE_CELLS:
        m = g == labs.index(lab)
        order = np.argsort(P.s[m])
        pool[lab] = {"s": P.s[m][order], "tp": P.tp[m][order]}
    rng = np.random.default_rng(SEED)
    rec = {lab: {"L2b": [], "L3": []} for lab in CAUSE_CELLS}
    for _ in range(N_DRAWS["incident"]):
        cal, dev, ev = split_draw(rng, len(P.s), None)
        for lab in CAUSE_CELLS:
            v = labs.index(lab)
            cm, dm = cal & (g == v), dev & (g == v)
            t, _ = certify_dev(P.s[cm], P.tp[cm], P.s[dm], P.tp[dm], a, dg)
            rec[lab]["L3"].append(1.0 if t is not None else 0.0)
            ds, dt = P.s[dm], P.tp[dm]
            grid = np.unique(np.quantile(ds, np.arange(Q_STEP, Q_MAX + 1e-12, Q_STEP)))
            j0 = start_index(ds, dt, grid, int(cm.sum()), a, dg)
            if j0 < 0:
                rec[lab]["L2b"].append(0.0)
                continue
            m_real = int((P.s[cm] <= grid[j0]).sum())                       # realized calibration closed count
            pc = pool[lab]
            n_t = int(np.searchsorted(pc["s"], grid[j0], side="right"))
            r_t = float(pc["tp"][:n_t].mean()) if n_t else 1.0
            c = int(reject_count(m_real, a, dg))
            rec[lab]["L2b"].append(float(_binom.cdf(c, m_real, r_t)) if c >= 0 and m_real > 0 else 0.0)
    out = {"note": "fourth post hoc readout, docs/stage5_partition_robustness_design.md section 10", "cells": {}}
    for lab in CAUSE_CELLS:
        L2 = third["cells"][lab]["L2_power_at_development_start"]
        L2b, L3 = float(np.mean(rec[lab]["L2b"])), float(np.mean(rec[lab]["L3"]))
        assert round(L3, 4) == third["cells"][lab]["L3_observed"], lab
        d = np.array(rec[lab]["L2b"]) - np.array(rec[lab]["L3"])
        se = float(d.std(ddof=1) / np.sqrt(len(d)))
        out["cells"][lab] = {"L2": L2, "L2b_realized_closed_count": round(L2b, 4), "L3_observed": L3,
                             "closed_count_realization": round(L2 - L2b, 4), "tp_count_realization": round(L2b - L3, 4),
                             "tp_count_realization_se": round(se, 4), "within_2se": bool(abs(L2b - L3) <= 2 * se)}
    out["reading"] = {"decomposition_complete_all_cells": all(c["within_2se"] for c in out["cells"].values())}
    (RESULTS_DIR / "partition_robustness_cause4.json").write_text(to_json(out, indent=1), encoding="utf-8")
    print(to_json(out, indent=1))


def cause5():
    """Fifth post hoc readout (design section 11): L2b with the TP share among the draw's non-development incidents."""
    from scipy.stats import binom as _binom
    from src.group_close import reject_count
    fourth = json.loads((RESULTS_DIR / "partition_robustness_cause4.json").read_text(encoding="utf-8"))
    P = Pool()
    parts, _ = build_partitions(P.n_ref[P.proper], P.grp["size"])
    g, labs = parts["D4 x size"]
    a, dg = 0.01, DELTA / len(labs)
    rng = np.random.default_rng(SEED)
    rec = {lab: {"L2b": [], "L2c": [], "L3": []} for lab in CAUSE_CELLS}
    for _ in range(N_DRAWS["incident"]):
        cal, dev, ev = split_draw(rng, len(P.s), None)
        for lab in CAUSE_CELLS:
            v = labs.index(lab)
            cell = g == v
            cm, dm = cal & cell, dev & cell
            t, _ = certify_dev(P.s[cm], P.tp[cm], P.s[dm], P.tp[dm], a, dg)
            rec[lab]["L3"].append(1.0 if t is not None else 0.0)
            ds, dt = P.s[dm], P.tp[dm]
            grid = np.unique(np.quantile(ds, np.arange(Q_STEP, Q_MAX + 1e-12, Q_STEP)))
            j0 = start_index(ds, dt, grid, int(cm.sum()), a, dg)
            if j0 < 0:
                rec[lab]["L2b"].append(0.0)
                rec[lab]["L2c"].append(0.0)
                continue
            th = grid[j0]
            m_real = int((P.s[cm] <= th).sum())
            c = int(reject_count(m_real, a, dg))
            below_pool = cell & (P.s <= th)
            below_rest = below_pool & ~dev
            r_pool = float(P.tp[below_pool].mean())
            r_rest = float(P.tp[below_rest].mean()) if below_rest.any() else r_pool
            for key, r in (("L2b", r_pool), ("L2c", r_rest)):
                rec[lab][key].append(float(_binom.cdf(c, m_real, r)) if c >= 0 and m_real > 0 else 0.0)
    out = {"note": "fifth post hoc readout, docs/stage5_partition_robustness_design.md section 11", "cells": {}}
    for lab in CAUSE_CELLS:
        L2b, L2c, L3 = (float(np.mean(rec[lab][x])) for x in ("L2b", "L2c", "L3"))
        assert round(L2b, 4) == fourth["cells"][lab]["L2b_realized_closed_count"], lab
        d = np.array(rec[lab]["L2c"]) - np.array(rec[lab]["L3"])
        se = float(d.std(ddof=1) / np.sqrt(len(d)))
        out["cells"][lab] = {"L2b": round(L2b, 4), "L2c_non_development_share": round(L2c, 4), "L3_observed": round(L3, 4),
                             "finite_pool_selection": round(L2b - L2c, 4), "remaining": round(L2c - L3, 4),
                             "remaining_se": round(se, 4), "within_2se": bool(abs(L2c - L3) <= 2 * se)}
    out["reading"] = {"decomposition_complete_all_cells": all(c["within_2se"] for c in out["cells"].values())}
    (RESULTS_DIR / "partition_robustness_cause5.json").write_text(to_json(out, indent=1), encoding="utf-8")
    print(to_json(out, indent=1))


def cause6():
    """Sixth post hoc readout (design section 12): oracle start rule (L1r) between L1 and L2; SEs of every step."""
    from scipy.stats import binom as _binom
    from src.auto_close import closed_counts
    from src.group_close import reject_count
    prev = {k_: json.loads((RESULTS_DIR / f"partition_robustness_{k_}.json").read_text(encoding="utf-8"))
            for k_ in ("cause2", "cause3", "cause4", "cause5")}
    P = Pool()
    parts, _ = build_partitions(P.n_ref[P.proper], P.grp["size"])
    g, labs = parts["D4 x size"]
    a, dg = 0.01, DELTA / len(labs)
    pool = {}
    for lab in CAUSE_CELLS:
        m = g == labs.index(lab)
        s_c, tp_c = P.s[m], P.tp[m]
        grid = np.unique(np.quantile(s_c, np.arange(Q_STEP, Q_MAX + 1e-12, Q_STEP)))
        n, k = closed_counts(s_c, tp_c, grid)
        order = np.argsort(s_c)
        pool[lab] = {"s_raw": s_c, "tp_raw": tp_c, "grid": grid, "share": n / len(s_c),
                     "r": np.where(n > 0, k / np.maximum(n, 1), 1.0), "s": s_c[order], "tp": tp_c[order], "N": len(s_c)}

    def power(mm, r):
        mm = np.maximum(np.asarray(mm, int), 0)
        cc = reject_count(mm, a, dg)
        return np.where((cc >= 0) & (mm > 0), _binom.cdf(np.maximum(cc, 0), np.maximum(mm, 1), r), 0.0)

    keys = ("L1", "L1r", "L2", "L2b", "L2c", "L3")
    rec = {lab: {k_: [] for k_ in keys} for lab in CAUSE_CELLS}
    rng = np.random.default_rng(SEED)
    for _ in range(N_DRAWS["incident"]):
        cal, dev, ev = split_draw(rng, len(P.s), None)
        for lab in CAUSE_CELLS:
            v = labs.index(lab)
            cell = g == v
            cm, dm = cal & cell, dev & cell
            n_cal = int(cm.sum())
            pc = pool[lab]
            R = rec[lab]
            R["L1"].append(float(power(np.round(pc["share"] * n_cal), pc["r"]).max()))
            jr = start_index(pc["s_raw"], pc["tp_raw"], pc["grid"], n_cal, a, dg)
            R["L1r"].append(float(power(round(pc["share"][jr] * n_cal), pc["r"][jr])) if jr >= 0 else 0.0)
            t, _ = certify_dev(P.s[cm], P.tp[cm], P.s[dm], P.tp[dm], a, dg)
            R["L3"].append(1.0 if t is not None else 0.0)
            ds, dt = P.s[dm], P.tp[dm]
            grid = np.unique(np.quantile(ds, np.arange(Q_STEP, Q_MAX + 1e-12, Q_STEP)))
            j0 = start_index(ds, dt, grid, n_cal, a, dg)
            if j0 < 0:
                for k_ in ("L2", "L2b", "L2c"):
                    R[k_].append(0.0)
                continue
            th = grid[j0]
            n_t = int(np.searchsorted(pc["s"], th, side="right"))
            r_t = float(pc["tp"][:n_t].mean()) if n_t else 1.0
            R["L2"].append(float(power(round(n_t / pc["N"] * n_cal), r_t)))
            m_real = int((P.s[cm] <= th).sum())
            c = int(reject_count(m_real, a, dg))
            below_rest = cell & (P.s <= th) & ~dev
            r_rest = float(P.tp[below_rest].mean()) if below_rest.any() else r_t
            for k_, r in (("L2b", r_t), ("L2c", r_rest)):
                R[k_].append(float(_binom.cdf(c, m_real, r)) if c >= 0 and m_real > 0 else 0.0)
    out = {"note": "sixth post hoc readout, docs/stage5_partition_robustness_design.md section 12", "cells": {}}
    steps = [("calibration size", None, "L1"), ("start rule", "L1", "L1r"), ("development noise", "L1r", "L2"),
             ("realized closed count", "L2", "L2b"), ("finite-pool selection", "L2b", "L2c"), ("remaining", "L2c", "L3")]
    for lab in CAUSE_CELLS:
        R = {k_: np.array(v_) for k_, v_ in rec[lab].items()}
        mean = {k_: float(v_.mean()) for k_, v_ in R.items()}
        assert round(mean["L1"], 4) == prev["cause3"]["cells"][lab]["L1_oracle_draw_size"], lab
        assert round(mean["L2"], 4) == prev["cause3"]["cells"][lab]["L2_power_at_development_start"], lab
        assert round(mean["L2b"], 4) == prev["cause4"]["cells"][lab]["L2b_realized_closed_count"], lab
        assert round(mean["L2c"], 4) == prev["cause5"]["cells"][lab]["L2c_non_development_share"], lab
        L0 = prev["cause2"]["cells"][lab]["oracle_max_power"]
        se = lambda x: float(x.std(ddof=1) / np.sqrt(len(x)))
        st = {}
        for name, a_, b_ in steps:
            if a_ is None:
                st[name] = {"loss": round(L0 - mean[b_], 4), "se": round(se(R[b_]), 4)}
            else:
                d = R[a_] - R[b_]
                st[name] = {"loss": round(float(d.mean()), 4), "se": round(se(d), 4)}
        rule, noise = st["start rule"]["loss"], st["development noise"]["loss"]
        # SE of |rule| - |noise|: with opposite signs this is the SE of the sum of the two steps (L1 - L2)
        sign = 1.0 if rule * noise >= 0 else -1.0
        diff = (R["L1"] - R["L1r"]) - sign * (R["L1r"] - R["L2"])
        if abs(abs(rule) - abs(noise)) > 2 * se(diff):
            main = "start rule" if abs(rule) > abs(noise) else "development noise"
        else:
            main = "both"
        out["cells"][lab] = {"levels": {"L0": L0, **{k_: round(v_, 4) for k_, v_ in mean.items()}}, "steps": st,
                             "share_draws_oracle_rule_no_start": round(float(np.mean(R["L1r"] == 0)), 4),
                             "main_part_of_start_step": main}
    (RESULTS_DIR / "partition_robustness_cause6.json").write_text(to_json(out, indent=1), encoding="utf-8")
    print(to_json(out, indent=1))


if __name__ == "__main__":
    import sys
    if len(sys.argv) > 1 and sys.argv[1] == "cause":
        cause()
    elif len(sys.argv) > 1 and sys.argv[1] == "cause2":
        cause2()
    elif len(sys.argv) > 1 and sys.argv[1] == "cause3":
        cause3()
    elif len(sys.argv) > 1 and sys.argv[1] == "cause4":
        cause4()
    elif len(sys.argv) > 1 and sys.argv[1] == "cause5":
        cause5()
    elif len(sys.argv) > 1 and sys.argv[1] == "cause6":
        cause6()
    else:
        main()
