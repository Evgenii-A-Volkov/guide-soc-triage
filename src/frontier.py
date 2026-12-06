"""TP-loss frontier of the auto-closing policies, a TP-loss (FNR) certificate as a baseline, and a cost model
(docs/stage5_tp_loss_frontier_design.md, version 3). Development data only.

Usage (from the repository root, after python -m src.group_close redraws, python -m src.tenant_certificate and
python -m src.auto_close test):
    python -m src.frontier            # re-draws -> results/frontier.json
    python -m src.frontier figure     # results/figures/stage5_frontier.png from results/frontier.json

Pool, split and draws are those of src.group_close; at the stage-3 alphas every group_close policy reproduces
results/group_close_redraws.json (asserted). Operating points are summarised over the draws that close something
(median, p10 / p90, share of draws closing); means over all draws are kept for reference only.

FNR baseline: one threshold lambda with P(score <= lambda | TP) <= beta with probability >= 1 - delta - the
Neyman-Pearson umbrella algorithm (Tong, Feng and Li 2018, arXiv:1608.03109) on a grid of development-score
quantiles, a special case of Learn-then-Test (Angelopoulos et al. 2021, arXiv:2110.01052): p = P(Bin(n_TP, beta) <=
k) with k = calibration TPs at or below lambda grows along the grid, so the fixed sequence is "the largest grid point
with p <= delta". Miss-rate control on GUIDE is not new (ATTEST, Kaggle, awasim).
"""
import json
import sys
import time

import numpy as np
from scipy.stats import binom

from src.auto_close import DELTA, Q_MAX, Q_STEP
from src.config import RESULTS_DIR, to_json
from src.group_close import N_DRAWS, POLICIES, SEED, Pool, policy_closed, readout, split_draw, summarize

ALPHA_LEVELS = [0.001, 0.0025, 0.005, 0.01, 0.02, 0.05]
BETA_LEVELS = [0.0025, 0.005, 0.01, 0.02, 0.05, 0.1]
CURVE_Q = np.round(np.arange(0.05, 0.951, 0.01), 2)
M_GRID = [5, 10, 20]
REPRO_ALPHAS = [0.001, 0.005, 0.01]
DENSE_BETAS = [float(round(b, 6)) for b in np.geomspace(0.001, 0.2, 25)]     # matched pairs only
MATCH_MIN_CLOSING = 30
MIN_ORG_TP = 20
FIG_POLICIES = ["global s3", "depth groups", "hard rule", "FNR baseline"]
FIG = RESULTS_DIR / "figures" / "stage5_frontier.png"


def fnr_grid(dev_s):
    return np.unique(np.quantile(dev_s, np.arange(Q_STEP, Q_MAX + 1e-12, Q_STEP)))


def certify_fnr(cal_s, cal_tp, dev_s, beta, delta=DELTA):
    """Loosest grid threshold with H0 'TP loss > beta' rejected at it and every earlier point."""
    grid = fnr_grid(dev_s)
    s_tp = np.sort(cal_s[cal_tp])
    k = np.searchsorted(s_tp, grid, side="right")
    p = binom.cdf(k, len(s_tp), beta)
    fail = np.flatnonzero(p > delta)
    last = (fail[0] if len(fail) else len(grid)) - 1
    return float(grid[last]) if last >= 0 else None


class EvalPart:
    """One draw's evaluation part: scores sorted, cumulative TP counts (for the curve, excess and slack)."""

    def __init__(self, s, tp, org):
        o = np.argsort(s, kind="stable")
        self.n, self.tps = len(s), int(tp.sum())
        self.cum_tp = np.concatenate([[0], np.cumsum(tp[o])])
        self.s, self.tp, self.org = s, tp, org

    def curve_loss_at(self, n_closed):
        return self.cum_tp[n_closed] / max(self.tps, 1)

    def best_precision_share(self, alpha):
        """Largest closed share whose TP share among closed is <= alpha (closing the lowest scores)."""
        m = np.arange(1, self.n + 1)
        ok = np.flatnonzero(self.cum_tp[1:] <= alpha * m)
        return (ok[-1] + 1) / self.n if len(ok) else 0.0

    def best_fnr_share(self, beta):
        ok = np.flatnonzero(self.cum_tp <= beta * self.tps)
        return ok[-1] / self.n

    def curve(self):
        q = np.quantile(self.s, CURVE_Q)
        x = np.array([(self.s <= t).mean() for t in q])
        y = np.array([(self.tp & (self.s <= t)).sum() / max(self.tps, 1) for t in q])
        return x, y

    def org_counts(self, closed):
        """(TPs, TPs closed) of the organizations with >= MIN_ORG_TP evaluation TPs."""
        n_tp = np.bincount(self.org, weights=self.tp.astype(float))
        lost = np.bincount(self.org, weights=(closed & self.tp).astype(float), minlength=len(n_tp))
        elig = n_tp >= MIN_ORG_TP
        return n_tp[elig].astype(int), lost[elig].astype(int)


def tolerance(n_tp, lost, beta, pooled_loss):
    """Observed share of organizations whose TP loss exceeds beta, and its noise floor: the expected share if every
    organization lost TPs at the pooled rate (P(Bin(n_o, L) > floor(beta n_o)))."""
    obs = float((lost / n_tp > beta).mean())
    floor = float(binom.sf(np.floor(beta * n_tp), n_tp, pooled_loss).mean())
    return obs, floor


def pct(v, q):
    v = np.asarray([x for x in v if x is not None], float)
    return [round(float(x), 5) for x in np.percentile(v, q)] if len(v) else None


def point_summary(rec, target, kind):
    """rec: per-draw dicts with closed, tp_closed, n, tps (+ excess, slack). kind: 'precision' or 'fnr'."""
    a = np.array([[r["closed"], r["tp_closed"], r["n"], r["tps"]] for r in rec], float)
    cs, tl = a[:, 0] / a[:, 2], a[:, 1] / np.maximum(a[:, 3], 1)
    risk = np.where(a[:, 0] > 0, a[:, 1] / np.maximum(a[:, 0], 1), 0.0)
    viol = (risk > target) if kind == "precision" else (tl > target)
    c = a[:, 0] > 0
    out = {"draws": len(a), "share_of_draws_closing": round(float(c.mean()), 4),
           "violation_rate": round(float(viol.mean()), 4),
           "violation_rate_among_closing": round(float(viol[c].mean()), 4) if c.any() else None,
           "mean_closed_share_all_draws": round(float(cs.mean()), 4),
           "mean_tp_loss_all_draws": round(float(tl.mean()), 5)}
    if c.any():
        out.update({"closed_share_median_p10_p90": pct(cs[c], [50, 10, 90]),
                    "tp_loss_median_p10_p90": pct(tl[c], [50, 10, 90]),
                    "tp_share_closed_mean": round(float(risk[c].mean()), 5),
                    "closed_per_1000_median": round(float(np.median(1000 * cs[c])), 1),
                    "missed_tps_per_1000_median": round(float(np.median(1000 * a[c, 1] / a[c, 2])), 4),
                    "closed_per_missed_tp": (round(float(a[c, 0].sum() / a[c, 1].sum()), 1)
                                             if a[c, 1].sum() > 0 else None)})
        for key in ["excess", "slack"]:
            if key in rec[0]:
                v = [r[key] for r, ci in zip(rec, c) if ci]
                out[f"{key}_closing_median_p10_p90"] = pct(v, [50, 10, 90])
        if "slack" in rec[0]:
            out["slack_all_draws_median_p10_p90"] = pct([r["slack"] for r in rec], [50, 10, 90])
    return out


def fnr_draw(P, cal, dev, E, b):
    """One FNR certificate on one draw: readout, curve excess, slack, calibration TP loss, organization counts."""
    t = certify_fnr(P.s[cal], P.tp[cal], P.s[dev], b)
    closed = (E.s <= t) if t is not None else np.zeros(E.n, bool)
    r = {"closed": int(closed.sum()), "tp_closed": int((closed & E.tp).sum()), "n": E.n, "tps": E.tps}
    r["excess"] = (r["tp_closed"] / max(E.tps, 1) - E.curve_loss_at(r["closed"])) if r["closed"] else None
    r["slack"] = E.best_fnr_share(b) - r["closed"] / E.n
    r["cal_loss"] = float((P.s[cal][P.tp[cal]] <= t).mean()) if t is not None else None
    r["org"] = E.org_counts(closed) if r["closed"] else None
    return r


def matched_block(K, recs_s3, recs_dense, pairs):
    """Slack and per-organization tolerance (observed, noise floor) at the matched (alpha, beta) pairs."""
    out = {}
    for a, (b, dist) in pairs.items():
        row = {"beta": b, "abs_log_ratio": dist}
        for name, recs, lev in [("global s3", recs_s3[float(a)], b), ("FNR baseline", recs_dense[b], b)]:
            tol = [tolerance(*r["org"], lev, r["tp_closed"] / max(r["tps"], 1)) for r in recs
                   if r["closed"] and r["org"] is not None and len(r["org"][0])]
            diff = [o - f for o, f in tol]
            row[name] = {
                "slack_all_draws_median_p10_p90": pct([r["slack"] for r in recs], [50, 10, 90]),
                "slack_closing_median_p10_p90": pct([r["slack"] for r in recs if r["closed"]], [50, 10, 90]),
                "tp_loss_closing_median": pct([r["tp_closed"] / max(r["tps"], 1) for r in recs if r["closed"]], [50]),
                "org_over_beta_observed_mean": round(float(np.mean([o for o, _ in tol])), 4) if tol else None,
                "org_over_beta_floor_mean": round(float(np.mean([f for _, f in tol])), 4) if tol else None,
                "share_of_closing_draws_observed_above_floor": round(float(np.mean([d > 0 for d in diff])), 4)
                if diff else None,
                "closing_draws": len(tol)}
        out[a] = row
    return out


def main():
    t0 = time.time()
    P = Pool()
    saved = json.loads((RESULTS_DIR / "group_close_redraws.json").read_text(encoding="utf-8"))
    n = len(P.s)
    out = {"design": "docs/stage5_tp_loss_frontier_design.md", "pool": n, "pool_tp_share": round(float(P.tp.mean()), 5),
           "alpha_levels": ALPHA_LEVELS, "beta_levels": BETA_LEVELS, "dense_betas": DENSE_BETAS, "delta": DELTA,
           "m_grid_minutes": M_GRID, "min_org_tp": MIN_ORG_TP, "policies": POLICIES + ["FNR baseline"]}
    ac = json.loads((RESULTS_DIR / "auto_close.json").read_text(encoding="utf-8"))["official_test"]["ltt model blind"]
    out["registered_test_points"] = {
        "note": "registered stage-3 run (ledger row 9): full-train blind score, official calibration slice and test, "
                "grid start START_FACTOR; the development curve does not apply",
        **{a: {"closed_share": v["closed_share"], "tp_loss_share": v["tp_loss_share"],
               "realized_risk": v["realized_risk"]} for a, v in ac.items()}}
    tc = json.loads((RESULTS_DIR / "tenant_certificate.json").read_text(encoding="utf-8"))["seen"]["70711"]
    out["tenant_certificates_org_draws"] = {
        "note": "results/tenant_certificate.json, seen tenants, N_CAL 70,711, the same organization draws; means over "
                "closing draws of the accounting arm, no bars",
        **{p: {a: {"share_of_draws_closing": tc[p][a]["share_of_draws_closing"],
                   "closed_share_among_closing_mean": tc[p][a]["among_closing"]["accounting_closed_share"],
                   "tp_loss_among_closing_mean": tc[p][a]["among_closing"]["accounting_tp_loss_share"]}
               for a in ["0.005", "0.01"]} for p in ["T-tol", "conformal selection"]}}
    pairs = None
    for kind in ["incident", "org"]:
        rng = np.random.default_rng(SEED)
        per = {(p, a): [] for p in POLICIES for a in ALPHA_LEVELS}
        betas = sorted(set(BETA_LEVELS) | set(DENSE_BETAS))
        fnr = {b: [] for b in betas}
        curves = []
        for i in range(N_DRAWS[kind]):
            cal, dev, ev = split_draw(rng, n, None if kind == "incident" else P.org)
            grp_ev = {k: v[ev] for k, v in P.grp.items()}
            E = EvalPart(P.s[ev], P.tp[ev], P.org[ev])
            for a in ALPHA_LEVELS:
                for p in POLICIES:
                    closed, _ = policy_closed(p, a, P.s, P.tp, P.grp, P.counts, cal, dev, ev)
                    r = readout(closed, E.tp, grp_ev)
                    r["excess"] = (r["tp_closed"] / max(E.tps, 1) - E.curve_loss_at(r["closed"])) if r["closed"] else None
                    if p == "global s3":
                        r["slack"] = E.best_precision_share(a) - r["closed"] / E.n
                        r["org"] = E.org_counts(closed) if r["closed"] else None
                    per[(p, a)].append(r)
            for b in betas:
                fnr[b].append(fnr_draw(P, cal, dev, E, b))
            curves.append(E.curve())
            if (i + 1) % 25 == 0:
                print(kind, i + 1, round(time.time() - t0), "s", flush=True)
        K = out[kind] = {"policies": {}, "fnr_baseline": {}, "fnr_dense": {}}
        for p in POLICIES:
            K["policies"][p] = {}
            for a in ALPHA_LEVELS:
                K["policies"][p][str(a)] = point_summary(per[(p, a)], a, "precision")
                if a in REPRO_ALPHAS:
                    s = summarize(per[(p, a)], a)
                    ref = saved[kind][p][str(a)]
                    assert s["violation_rate"] == ref["violation_rate"], (kind, p, a, s["violation_rate"], ref)
                    assert s["mean_closed_share"] == ref["mean_closed_share"], (kind, p, a)
        for b in betas:
            summ = point_summary(fnr[b], b, "fnr")
            d = [r["tp_closed"] / max(r["tps"], 1) - r["cal_loss"] for r in fnr[b] if r["cal_loss"] is not None]
            summ["eval_minus_cal_tp_loss_median_p10_p90"] = pct(d, [50, 10, 90])
            if b in BETA_LEVELS:
                K["fnr_baseline"][str(b)] = summ
            if b in DENSE_BETAS:
                K["fnr_dense"][str(b)] = {k: summ.get(k) for k in ["share_of_draws_closing", "tp_loss_median_p10_p90",
                                                                     "closed_share_median_p10_p90", "violation_rate"]}
        cx, cy = np.array([c[0] for c in curves]), np.array([c[1] for c in curves])
        K["operating_curve"] = {"closed_share_median": [round(float(x), 4) for x in np.median(cx, 0)],
                                "tp_loss_median": [round(float(x), 6) for x in np.median(cy, 0)],
                                "tp_loss_p10": [round(float(x), 6) for x in np.percentile(cy, 10, 0)],
                                "tp_loss_p90": [round(float(x), 6) for x in np.percentile(cy, 90, 0)]}
        if kind == "incident":                       # matched pairs: dense beta nearest on the log scale
            pairs = {}
            for a in ALPHA_LEVELS:
                g = K["policies"]["global s3"][str(a)]
                if g.get("tp_loss_median_p10_p90") is None or g["share_of_draws_closing"] * N_DRAWS[kind] < MATCH_MIN_CLOSING:
                    continue
                cand = [(abs(np.log(K["fnr_dense"][str(b)]["tp_loss_median_p10_p90"][0] / g["tp_loss_median_p10_p90"][0])), b)
                        for b in DENSE_BETAS if (K["fnr_dense"][str(b)]["tp_loss_median_p10_p90"] or [0])[0] > 0
                        and g["tp_loss_median_p10_p90"][0] > 0]
                if cand:
                    dist, b = min(cand)
                    pairs[str(a)] = (b, round(float(dist), 4))
            out["matched_pairs_alpha_to_beta"] = {a: {"beta": b, "abs_log_ratio": d} for a, (b, d) in pairs.items()}
        K["matched"] = matched_block(K, {a: per[("global s3", a)] for a in ALPHA_LEVELS}, fnr, pairs)
        K["cost"] = cost_table(K)
        (RESULTS_DIR / "frontier.json").write_text(to_json(out, indent=1), encoding="utf-8")
    out["reproduction"] = f"group_close_redraws.json reproduced at alphas {REPRO_ALPHAS} (violation rate, closed share)"
    (RESULTS_DIR / "frontier.json").write_text(to_json(out, indent=1), encoding="utf-8")
    print("done", round(time.time() - t0), "s")


def cost_table(K):
    rows = []
    for p in FIG_POLICIES:
        levels = K["fnr_baseline"] if p == "FNR baseline" else K["policies"][p]
        for lev, s in levels.items():
            if "closed_per_missed_tp" not in s:
                rows.append({"policy": p, "level": float(lev),
                             "level_kind": "beta" if p == "FNR baseline" else "alpha", "closes": False})
                continue
            r = {"policy": p, "level": float(lev), "level_kind": "beta" if p == "FNR baseline" else "alpha",
                 "share_of_draws_closing": s["share_of_draws_closing"],
                 "closed_per_1000_median": s["closed_per_1000_median"],
                 "missed_tps_per_1000_median": s["missed_tps_per_1000_median"],
                 "closed_per_missed_tp": s["closed_per_missed_tp"]}
            for m in M_GRID:
                r[f"hours_saved_per_missed_tp_m{m}"] = (round(s["closed_per_missed_tp"] * m / 60, 1)
                                                        if s["closed_per_missed_tp"] else None)
            rows.append(r)
    return rows


def figure():
    """Fig 5: closed share vs TP loss (log), development incident draws | organization draws | registered test."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from src.stage4_figures import INK, INK2, PALETTE, style
    d = json.loads((RESULTS_DIR / "frontier.json").read_text(encoding="utf-8"))
    fig, axes = plt.subplots(1, 3, figsize=(13, 5.0), gridspec_kw={"width_ratios": [1, 1, 0.55]})
    cols = dict(zip(FIG_POLICIES + ["T-tol", "conformal selection"], PALETTE))
    marks = dict(zip(FIG_POLICIES + ["T-tol", "conformal selection"], ["o", "s", "D", "^", "v", "P"]))
    for ax, kind, title in [(axes[0], "incident", "Development, incident re-draws"),
                            (axes[1], "org", "Development, organization re-draws")]:
        K = d[kind]
        c = K["operating_curve"]
        ax.plot(100 * np.array(c["closed_share_median"]), 100 * np.maximum(c["tp_loss_median"], 1e-4), color=INK2,
                linewidth=1, linestyle=(0, (4, 3)), zorder=1)
        ax.text(100 * c["closed_share_median"][-1], 100 * c["tp_loss_median"][-1], " score's operating curve",
                color=INK2, fontsize=7, va="center", ha="right")
        for p in FIG_POLICIES:
            levels = K["fnr_baseline"] if p == "FNR baseline" else K["policies"][p]
            xs, ys = [], []
            for lev, s in levels.items():
                if "closed_share_median_p10_p90" not in s:
                    continue
                x, y = 100 * np.array(s["closed_share_median_p10_p90"]), 100 * np.maximum(s["tp_loss_median_p10_p90"], 1e-4)
                ax.plot([x[1], x[2]], [y[0], y[0]], color=cols[p], linewidth=0.8, alpha=0.35, zorder=2)
                ax.plot([x[0], x[0]], [y[1], y[2]], color=cols[p], linewidth=0.8, alpha=0.35, zorder=2)
                xs.append(x[0]); ys.append(y[0])
                if s["tp_loss_median_p10_p90"][0] == 0:            # a zero TP loss sits at the axis floor, hollow
                    ax.plot(x[0], y[0], marks[p], markerfacecolor="white", markeredgecolor=cols[p], markersize=9,
                            zorder=5)
                if s["share_of_draws_closing"] < 0.9 and p == "global s3":
                    ax.text(x[0], y[0], f" {100 * s['share_of_draws_closing']:.0f}%", color=INK2, fontsize=6,
                            va="top", ha="left")
            ax.plot(xs, ys, color=cols[p], linewidth=2, marker=marks[p], markersize=6, markeredgecolor="white",
                    markeredgewidth=1.2, label=p + (" (no guarantee)" if p == "hard rule" else ""), zorder=3)
        if kind == "org":
            for p, v in d["tenant_certificates_org_draws"].items():
                if p == "note":
                    continue
                for a, s in v.items():
                    if s["closed_share_among_closing_mean"] is None:
                        continue
                    ax.plot(100 * s["closed_share_among_closing_mean"], 100 * max(s["tp_loss_among_closing_mean"], 1e-4),
                            marks[p], color=cols[p], markersize=7, markeredgecolor="white", markeredgewidth=1.2,
                            label=f"{p}, alpha 0.5 / 1% (mean over closing draws; closes in "
                                  f"{100 * v['0.005']['share_of_draws_closing']:.0f} / "
                                  f"{100 * v['0.01']['share_of_draws_closing']:.0f}% of draws)" if a == "0.005" else None,
                            zorder=4)
        ax.set_yscale("log")
        ax.set_ylim(bottom=0.008)
        style(ax)
        ax.set_xlabel("incidents auto-closed, % (median over closing draws; bars p10-p90)", color=INK2, fontsize=8)
        ax.set_title(title, fontsize=9, color=INK, loc="left")
    axes[0].set_ylabel("true positives auto-closed (TP loss), %, log scale", color=INK2, fontsize=8)
    handles, labels = axes[1].get_legend_handles_labels()
    fig.legend(handles, labels, fontsize=7, frameon=False, loc="lower center", ncol=3, bbox_to_anchor=(0.4, 0.0))
    ax = axes[2]
    t = d["registered_test_points"]
    xs = [100 * t[a]["closed_share"] for a in ["0.001", "0.005", "0.01"]]
    ys = [100 * t[a]["tp_loss_share"] for a in ["0.001", "0.005", "0.01"]]
    ax.plot(xs, ys, color=cols["global s3"], linewidth=2, marker="o", markersize=6, markeredgecolor="white")
    for a, x, y in zip(["0.1%", "0.5%", "1%"], xs, ys):
        ax.text(x, y, f"  alpha {a}: {x:.1f}% closed, TP loss {y:.2f}%", color=INK2, fontsize=7, va="center")
    ax.set_yscale("log")
    from matplotlib.ticker import FuncFormatter, NullFormatter
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    ax.yaxis.set_minor_formatter(NullFormatter())
    ax.set_ylabel("TP loss, %, log scale", color=INK2, fontsize=8)
    style(ax)
    ax.set_xlabel("incidents auto-closed, %", color=INK2, fontsize=8)
    ax.set_title("Registered stage-3 test run (global s3)", fontsize=9, color=INK, loc="left")
    ax.text(0.0, -0.3, "different score, data and grid start;\nthe development curve does not apply",
            transform=ax.transAxes, color=INK2, fontsize=7, va="top")
    fig.suptitle("Fig 5. Incidents auto-closed vs true positives auto-closed (labels %: share of re-draws in which "
                 "global s3 closes anything, when below 90%; zero TP losses drawn at 0.01%)", fontsize=10, color=INK,
                 x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    FIG.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG, dpi=160)
    print("saved", FIG)


# ---------------------------------------------------------------- post hoc cause readouts (design section 8)


def cause():
    from scipy.stats import binomtest, spearmanr
    from src.group_close import DEPTH_LABELS
    t0 = time.time()
    P = Pool()
    n = len(P.s)
    fr = json.loads((RESULTS_DIR / "frontier.json").read_text(encoding="utf-8"))
    pairs = {a: v["beta"] for a, v in fr["matched_pairs_alpha_to_beta"].items()}
    out = {"note": "docs/stage5_tp_loss_frontier_design.md section 8; post hoc; development data only"}
    # (1) E1 at alpha 0.1%: depth groups vs the global threshold closing the same count, per depth group
    rng = np.random.default_rng(SEED)
    g = P.grp["depth"]
    rows = {v: {"closed_depth": 0, "tp_depth": 0, "closed_global": 0, "tp_global": 0} for v in range(len(DEPTH_LABELS))}
    for i in range(50):
        cal, dev, ev = split_draw(rng, n, None)
        closed, _ = policy_closed("depth groups", 0.001, P.s, P.tp, P.grp, P.counts, cal, dev, ev)
        k = int(closed.sum())
        if k == 0:
            continue
        s_ev, tp_ev, g_ev = P.s[ev], P.tp[ev], g[ev]
        glob = np.zeros(len(s_ev), bool)
        glob[np.argsort(s_ev, kind="stable")[:k]] = True
        for v in rows:
            m = g_ev == v
            rows[v]["closed_depth"] += int((closed & m).sum())
            rows[v]["tp_depth"] += int((closed & m & tp_ev).sum())
            rows[v]["closed_global"] += int((glob & m).sum())
            rows[v]["tp_global"] += int((glob & m & tp_ev).sum())
    saving = {v: r["tp_global"] - r["tp_depth"] for v, r in rows.items()}
    tot = sum(saving.values())
    from_fewer = sum(sv for v, sv in saving.items() if rows[v]["closed_depth"] < rows[v]["closed_global"])
    out["1 E1 alpha 0.1%"] = {"per_depth_group_50_draws": {DEPTH_LABELS[v]: r for v, r in rows.items()},
                              "tp_saving_total": tot, "tp_saving_from_groups_closing_fewer": from_fewer,
                              "reading_met": bool(tot > 0 and from_fewer / tot >= 0.7)}
    out["1 E1 alpha 0.1%"]["reading"] = ("per-depth thresholds move closures away from groups whose lowest scores hold TPs"
                                         if out["1 E1 alpha 0.1%"]["reading_met"] else "unread")
    # (2) E4 direction: whole pool at the threshold with pooled TP loss = the 1% pair's beta
    beta = pairs["0.01"]
    s_tp = np.sort(P.s[P.tp])
    t = s_tp[int(np.floor(beta * len(s_tp)))]
    closed = P.s <= t
    L = float((closed & P.tp).sum() / P.tp.sum())
    n_tp = np.bincount(P.org, weights=P.tp.astype(float))
    lost = np.bincount(P.org, weights=(closed & P.tp).astype(float), minlength=len(n_tp))
    e = n_tp >= MIN_ORG_TP
    exp_ = n_tp[e] * L
    chi = float((((lost[e] - exp_) ** 2) / (exp_ * (1 - L))).sum() / max(e.sum() - 1, 1))
    zero_obs, zero_exp = float((lost[e] == 0).mean()), float(((1 - L) ** n_tp[e]).mean())
    rho = float(spearmanr(lost[e] / n_tp[e], n_tp[e]).correlation)
    r2 = {"beta": beta, "pooled_loss": round(L, 5), "orgs": int(e.sum()), "chi2_per_df": round(chi, 2),
          "zero_loss_share_observed": round(zero_obs, 4), "zero_loss_share_expected": round(zero_exp, 4),
          "spearman_loss_rate_vs_tps": round(rho, 3)}
    reads = []
    if chi >= 2 and zero_obs > zero_exp:
        reads.append("over-dispersion")
    if abs(rho) >= 0.3:
        reads.append("size-correlated loss")
    r2["reading"] = " and ".join(reads) if reads else "unread"
    out["2 E4 direction"] = r2
    # (3) FNR incident violation: simulation with uniform TP scores
    rs = np.random.default_rng(1)
    b, n_cal, n_ev, draws = 0.0025, 14559, 85590, 2000
    grid = np.arange(0.0001, 0.05, 0.0001)
    real, pop = [], []
    for _ in range(draws):
        sc, se = rs.random(n_cal), rs.random(n_ev)
        k = np.searchsorted(np.sort(sc), grid, side="right")
        p = binom.cdf(k, n_cal, b)
        fail = np.flatnonzero(p > DELTA)
        last = (fail[0] if len(fail) else len(grid)) - 1
        lam = grid[last] if last >= 0 else 0.0
        pop.append(lam > b)
        real.append((se <= lam).mean() > b)
    pv, rv = float(np.mean(pop)), float(np.mean(real))
    se_ = np.sqrt(0.1 * 0.9 / draws)
    out["3 FNR incident violation"] = {"beta": b, "draws": draws, "population_violation": round(pv, 4),
                                       "realized_violation": round(rv, 4), "observed_in_frontier": 0.12,
                                       "reading_met": bool(pv <= 0.10 + 2 * se_ and abs(rv - 0.12) <= 0.02)}
    out["3 FNR incident violation"]["reading"] = ("explained by evaluation sampling" if
                                                  out["3 FNR incident violation"]["reading_met"] else "check the code")
    # (4) E3: paired per-draw slack difference on incident draws at the matched pairs
    rng = np.random.default_rng(SEED)
    diffs = {a: [] for a in pairs}
    for i in range(N_DRAWS["incident"]):
        cal, dev, ev = split_draw(rng, n, None)
        E = EvalPart(P.s[ev], P.tp[ev], P.org[ev])
        for a, b2 in pairs.items():
            cl, _ = policy_closed("global s3", float(a), P.s, P.tp, P.grp, P.counts, cal, dev, ev)
            s3 = E.best_precision_share(float(a)) - cl.sum() / E.n
            t2 = certify_fnr(P.s[cal], P.tp[cal], P.s[dev], b2)
            cf = (E.s <= t2).sum() if t2 is not None else 0
            fn = E.best_fnr_share(b2) - cf / E.n
            diffs[a].append(fn - s3)
    r4 = {}
    for a, d in diffs.items():
        d = np.array(d)
        smaller, nz = int((d < 0).sum()), int((d != 0).sum())
        p = float(binomtest(smaller, nz, 0.5).pvalue) if nz else 1.0
        r4[a] = {"beta": pairs[a], "median_diff": round(float(np.median(d)), 5), "share_fnr_smaller": round(smaller / len(d), 3),
                 "sign_test_p": round(p, 4),
                 "reading": "smaller beyond draw noise" if smaller / len(d) >= 0.6 and p < 0.05 else "not distinguishable"}
    out["4 E3 paired"] = r4
    (RESULTS_DIR / "frontier_cause.json").write_text(to_json(out, indent=1), encoding="utf-8")
    print(to_json(out, indent=1))
    print("done", round(time.time() - t0), "s")


def fnr_exact(n_cal=14559, n_ev=85590, beta=0.0025, delta=DELTA, step=None):
    """Exact expectation of the FNR certificate for uniform TP scores (TP loss at lambda = lambda): k* = the largest k
    with P(Bin(n_cal, beta) <= k) <= delta; the certified lambda is just below the (k* + 1)-th calibration order
    statistic U ~ Beta(k* + 1, n_cal - k*) (continuous grid), or the largest grid point below it (grid step `step`).
    Returns the population violation P(lambda > beta) and the realized one P(evaluation TP loss > beta)."""
    from scipy.stats import beta as beta_dist
    ks = np.arange(0, 200)
    k_star = int(ks[binom.cdf(ks, n_cal, beta) <= delta].max())
    if step is None:
        lam = np.linspace(1e-6, 0.02, 40001)
        w = beta_dist.pdf(lam, k_star + 1, n_cal - k_star)
        w = w / w.sum()
    else:
        lam = np.arange(step, 0.02, step)
        cdf = beta_dist.cdf(np.append(lam, 1.0), k_star + 1, n_cal - k_star)
        w = np.diff(cdf)                         # U in [lam_j, lam_j+1) -> certified lam_j
    pop = float(w[lam > beta + 1e-12].sum())
    real = float((w * binom.sf(np.floor(beta * n_ev), n_ev, lam)).sum())
    return {"k_star": k_star, "population": round(pop, 4), "realized": round(real, 4)}


def fnr_sim(seed, b=0.0025, n_cal=14559, n_ev=85590, draws=2000, step=0.0001):
    """The section-8 simulation (certify_fnr's steps inlined) with another seed."""
    rs = np.random.default_rng(seed)
    grid = np.arange(step, 0.05, step)
    real, pop = [], []
    for _ in range(draws):
        sc, se = rs.random(n_cal), rs.random(n_ev)
        k = np.searchsorted(np.sort(sc), grid, side="right")
        fail = np.flatnonzero(binom.cdf(k, n_cal, b) > DELTA)
        last = (fail[0] if len(fail) else len(grid)) - 1
        lam = grid[last] if last >= 0 else 0.0
        pop.append(lam > b)
        real.append((se <= lam).mean() > b)
    return round(float(np.mean(pop)), 4), round(float(np.mean(real)), 4)


def cause_fnr_exact():
    """Added after readout (3)'s rule was not met (claim check): exact expectations and further seeds."""
    res = json.loads((RESULTS_DIR / "frontier_cause.json").read_text(encoding="utf-8"))
    res["3 FNR incident violation"]["added_after_rule_not_met"] = {
        "note": "exact expectations of the simulation's own design (grid 0.0001 with a point at beta) and of a continuous "
                "grid (closer to the real one, about 0.00003 TP loss per 0.25% step at this beta); seeds 2-4 of the "
                "simulation; the simulation inlines certify_fnr's steps",
        "exact_simulation_grid": fnr_exact(step=0.0001), "exact_continuous_grid": fnr_exact(step=None),
        "simulation_seeds_2_4": {str(sd): fnr_sim(sd) for sd in [2, 3, 4]}}
    (RESULTS_DIR / "frontier_cause.json").write_text(to_json(res, indent=1), encoding="utf-8")
    print(to_json(res["3 FNR incident violation"], indent=1))


if __name__ == "__main__":
    {"figure": figure, "cause": cause, "cause_fnr_exact": cause_fnr_exact}.get(sys.argv[1] if len(sys.argv) > 1 else "", main)()
