"""Stage 4 figures, drawn from the saved result files only.

Usage (from the repository root, after src.group_close, src.cluster_close and src.few_labels):
    python -m src.stage4_figures

Output: results/figures/stage4_group_depth.png, stage4_group_tradeoff.png, stage4_few_labels_epita.png,
stage4_few_labels_closing.png (+ stage4_few_labels_org.png when results/few_labels_org.json exists;
the lifecycle figures stage4_lifecycle.png, stage4_lifecycle_law.png, stage4_lifecycle_monitor.png and
stage4_lifecycle_test.png, each when its result files exist; `python -m src.stage4_figures lifecycle` draws only those).
"""
import json

import matplotlib
import numpy as np

from src.config import RESULTS_DIR

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

PALETTE = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17"]     # fixed categorical order
INK, INK2, GRID = "#191919", "#666666", "#e5e5e5"
FIG = RESULTS_DIR / "figures"
DEPTH = ["0", "1-4", "5-49", "50+"]


def style(ax):
    for side in ["top", "right"]:
        ax.spines[side].set_visible(False)
    for side in ["left", "bottom"]:
        ax.spines[side].set_color(INK2)
    ax.tick_params(colors=INK2, labelsize=8)
    ax.grid(axis="y", color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)


def load(name):
    p = RESULTS_DIR / name
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def depth_panel(ax, title, series, alpha):
    """series: {label: [TP share among closed per depth group or None (not closed)]}."""
    x = np.arange(len(DEPTH))
    ax.axhline(100 * alpha, color=INK2, linewidth=0.8, linestyle=(0, (4, 3)))
    ax.text(len(DEPTH) - 0.5, 100 * alpha, f"alpha {100 * alpha:g}%", color=INK2, fontsize=7, va="bottom", ha="right")
    off = np.linspace(-0.18, 0.18, len(series))
    for (label, vals), dx, col in zip(series.items(), off, PALETTE):
        for xi, v in zip(x, vals):
            if v is None or v == 0:
                ax.plot(xi + dx, 0.06, "x", color=col, markersize=7, markeredgewidth=2)
            else:
                ax.plot(xi + dx, 100 * v, "o", color=col, markersize=7, markeredgecolor="white", markeredgewidth=1.5)
        ax.plot([], [], "o", color=col, label=label)
    ax.text(3.45, 0.075, "x = group not closed", color=INK2, fontsize=7, ha="right", va="bottom")
    ax.set_yscale("log")
    ax.set_ylim(0.04, 30)
    ax.set_xticks(x, DEPTH)
    ax.set_title(title, fontsize=9, color=INK, loc="left")
    style(ax)


def fig_depth():
    r = load("group_close_redraws.json")
    c = load("cluster_close_redraws.json")
    ph = load("group_close_posthoc.json")
    a = "0.01"
    # Plain labels for the course report: stage 3 = the registered run's single threshold, F1 = per-group
    # thresholds, F2 = per-group thresholds with the organization design effect (src.cluster_close)
    one, grp, adj = ("one threshold for all (as in the registered run)", "per-group thresholds",
                     "per-group, adjusted for organization clustering")
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
    dev = {one: [r["incident"]["global s3"][a]["depth"][g]["mean_realized"] for g in DEPTH],
           grp: [r["incident"]["depth groups"][a]["depth"][g]["mean_realized"] for g in DEPTH],
           adj: [c["incident"]["depth groups deff"][a]["depth"][g]["mean_realized"] for g in DEPTH]}
    depth_panel(axes[0], "Development data: 300 re-draws by incident (mean)", dev, 0.01)
    t = ph["alphas"][a]
    test = {one: [t["global s3 (frozen)"]["groups"]["depth"][g].get("realized_risk") for g in DEPTH],
            grp: [t["depth groups"]["groups"]["depth"][g].get("realized_risk") for g in DEPTH],
            adj: [t["depth groups deff"]["groups"]["depth"][g].get("realized_risk") for g in DEPTH]}
    depth_panel(axes[1], "Official test, post hoc (thresholds from the calibration set)", test, 0.01)
    axes[0].set_ylabel("TP share among auto-closed incidents, % (log)", color=INK2, fontsize=8)
    fig.supxlabel("memory depth: graded reference incidents of the (organization, detector set) pair",
                  color=INK2, fontsize=8)
    axes[1].legend(frameon=False, fontsize=7, loc="upper right")
    fig.suptitle("Auto-closing at alpha 1%: TP share among closed incidents by memory depth", fontsize=10, color=INK,
                 x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(FIG / "stage4_group_depth.png", dpi=150)
    plt.close(fig)


def fig_tradeoff():
    r = load("group_close_redraws.json")
    c = load("cluster_close_redraws.json")
    pols = [("global s3", r, "global (stage 3)"), ("depth groups", r, "per-group (F1)"),
            ("deep only 50", r, "deep memory only (>= 50)"), ("global deff", c, "global, cluster-adj."),
            ("depth groups deff", c, "per-group, cluster-adj. (F2)")]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
    for ax, kind, title in [(axes[0], "incident", "Re-draws by incident"), (axes[1], "org", "Re-draws by organization")]:
        ax.axhline(10, color=INK2, linewidth=0.8, linestyle=(0, (4, 3)))
        ax.text(0.99, 10, "delta 10% (per-group policies: 5% per partition)", color=INK2, fontsize=7, va="bottom", ha="right", transform=ax.get_yaxis_transform())
        for (p, src, label), col in zip(pols, PALETTE):
            s = src[kind][p]
            xs = [100 * s[a]["mean_closed_share"] for a in ["0.001", "0.005", "0.01"]]
            ys = [100 * s[a]["depth"]["any_group_violation_rate"] for a in ["0.001", "0.005", "0.01"]]
            ax.plot(xs, ys, "-", color=col, linewidth=2, alpha=0.6)
            ax.plot(xs, ys, "o", color=col, markersize=7, markeredgecolor="white", markeredgewidth=1.5, label=label)
            ax.annotate("1%", (xs[-1], ys[-1]), textcoords="offset points", xytext=(5, -3), fontsize=6, color=INK2)
        ax.set_xlabel("closed share of incidents, % (alpha 0.1 -> 0.5 -> 1%)", color=INK2, fontsize=8)
        ax.set_title(title, fontsize=9, color=INK, loc="left")
        ax.set_xlim(0, 80)
        ax.set_ylim(-3, 103)
        style(ax)
    axes[0].set_ylabel("draws with some depth group over alpha, %", color=INK2, fontsize=8)
    axes[1].legend(frameon=False, fontsize=7, loc="upper left")
    fig.suptitle("Work removed vs how often the per-group promise is broken (train OOF, 300 draws each)",
                 fontsize=10, color=INK, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(FIG / "stage4_group_tradeoff.png", dpi=150)
    plt.close(fig)


METHOD_LABELS = {"support majority": "support majority", "own lookup": "own-label lookup",
                 "org-free chain + k": "org-free chain + k labels", "lgbm + k": "LightGBM + k labels",
                 "lgbm episodic + k": "LightGBM episodic + k", "lgbm episodic + org": "LightGBM episodic + org block"}


def fig_epita():
    d = load("few_labels_epita.json")
    if d is None:
        return
    ks = [0, 5, 10, 20, 50]
    fig, ax = plt.subplots(figsize=(7, 4.2))
    for (m, label), col in zip(METHOD_LABELS.items(), PALETTE):
        if m not in d["methods"]:
            continue
        ys = [100 * d["methods"][m][str(k)]["macro_f1"] for k in ks]
        ax.plot(ks, ys, "-", color=col, linewidth=2)
        ax.plot(ks, ys, "o", color=col, markersize=6, markeredgecolor="white", markeredgewidth=1.5, label=label)
    ax.plot(ks, d["external"]["EpiTA k=0/5/10/20/50"], "D", color=INK, markersize=6, label="EpiTA (reported)")
    ax.axhline(100 * d["first_half_majority"]["macro_f1"], color=INK2, linewidth=0.8, linestyle=(0, (4, 3)))
    ax.text(35, 89.5, "dashed: org majority of the whole first half (~75 labels)",
            color=INK2, fontsize=7, ha="center", va="bottom")
    ax.set_xticks(ks)
    ax.set_xlabel("own labels per new organization (k)", color=INK2, fontsize=8)
    ax.set_ylabel("pooled macro-F1, % (79,480 query incidents)", color=INK2, fontsize=8)
    ax.set_ylim(15, 95)
    ax.legend(frameon=False, fontsize=7, loc="lower right")
    ax.set_title("EpiTA's locked protocol (313 new organizations), reproduced", fontsize=10, color=INK, loc="left")
    style(ax)
    fig.tight_layout()
    fig.savefig(FIG / "stage4_few_labels_epita.png", dpi=150)
    plt.close(fig)


def fig_closing():
    d = load("few_labels_epita.json")
    if d is None:
        return
    ks = [0, 5, 10, 20, 50]
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.axhline(1, color=INK2, linewidth=0.8, linestyle=(0, (4, 3)))
    ax.text(50, 1, "alpha 1%", color=INK2, fontsize=7, ha="right", va="bottom")
    for (m, label), col in zip([("lgbm + k", "LightGBM + k labels"), ("lgbm episodic + k", "LightGBM episodic + k"),
                                ("lgbm episodic + org", "LightGBM episodic + org block")],
                               [PALETTE[3], PALETTE[4], PALETTE[5]]):
        r = [d["closing"][str(k)][m]["0.01"] for k in ks]
        ys = np.array([100 * x.get("realized_risk", 0) for x in r])
        lo = np.array([100 * (x.get("org_ci") or [0, 0])[0] for x in r])
        hi = np.array([100 * (x.get("org_ci") or [0, 0])[1] for x in r])
        ax.errorbar(ks, ys, yerr=[ys - lo, hi - ys], color=col, linewidth=2, marker="o", markersize=6, capsize=3, label=label)
        for k, x, y in zip(ks, r, ys):
            ax.annotate(f"{100 * x['closed_share']:.0f}% closed", (k, y), textcoords="offset points", xytext=(6, 4),
                        fontsize=6, color=INK2)
    ax.set_xticks(ks)
    ax.set_yscale("log")
    ax.set_xlabel("own labels per new organization (k)", color=INK2, fontsize=8)
    ax.set_ylabel("TP share among auto-closed, % (org-cluster 95% CI)", color=INK2, fontsize=8)
    ax.legend(frameon=False, fontsize=7)
    ax.set_title("The stage-3 threshold (alpha 1%) applied unchanged to new organizations", fontsize=10, color=INK, loc="left")
    style(ax)
    fig.tight_layout()
    fig.savefig(FIG / "stage4_few_labels_closing.png", dpi=150)
    plt.close(fig)


def fig_org():
    d = load("few_labels_org.json")
    if d is None:
        return
    ks = d["k"]
    fig, ax = plt.subplots(figsize=(7, 4.2))
    for (m, label), col in zip(METHOD_LABELS.items(), PALETTE):
        if m not in d["methods"]:
            continue
        ys = [100 * d["methods"][m][str(k)]["macro_f1"] for k in ks]
        ax.plot(ks, ys, "-", color=col, linewidth=2)
        ax.plot(ks, ys, "o", color=col, markersize=6, markeredgecolor="white", markeredgewidth=1.5, label=label)
    ax.set_xticks(ks)
    ax.set_xlabel("own labels per new organization (k, earliest by day)", color=INK2, fontsize=8)
    ax.set_ylabel(f"pooled macro-F1, % ({d['n_query']:,} query incidents)", color=INK2, fontsize=8)
    ax.set_ylim(15, 95)
    ax.legend(frameon=False, fontsize=7, loc="lower right")
    ax.set_title(f"Organization folds: {d['orgs']:,} new organizations, query after the support day (development)",
                 fontsize=10, color=INK, loc="left")
    style(ax)
    fig.tight_layout()
    fig.savefig(FIG / "stage4_few_labels_org.png", dpi=150)
    plt.close(fig)


LC_CDF = [("betting", "a{a}_betting_eps0.0_open_s0_c{c}", "betting (anytime-valid)"),
          ("bonferroni", "a{a}_bonferroni_eps0.0_open_s0_c{c}", "Bonferroni-daily (delta/18)"),
          ("fixed", "a{a}_fixed_eps0.0_open_s0_c{c}", "fixed-n (one test)"),
          ("peeking", "a{a}_peeking_eps0.0_open_s0_c{c}", "daily peeking (not valid)")]
LC_MATCHED = [("a{a}_betting_eps0.0_open_s0_c{c}", "betting, open loop"),
              ("a{a}_betting_eps0.0_closed_s0_c{c}", "betting, closed loop, eps 0"),
              ("a{a}_betting_eps0.01_closed_s0_c{c}", "betting, closed loop, eps 1%"),
              ("a{a}_betting_eps0.05_closed_s0_c{c}", "betting, closed loop, eps 5%"),
              ("a{a}_peeking_eps0.0_open_s0_c{c}", "daily peeking, open loop"),
              ("a{a}_global_eps0.0_open_s0_c{c}", "global from day one, open loop"),
              ("a{a}_global_eps0.0_closed_s0_c{c}", "global from day one, closed loop")]


def fig_lifecycle():
    """Headline figure of the lifecycle piece (named in docs/stage4_lifecycle_design.md before the run): per alpha,
    (left) CDF over organizations with >= 300 incidents of graded labels until switch-on (never = mass at infinity),
    (right) TP share among closed incidents after switch-on on the betting policy's organizations and days."""
    import pandas as pd
    from src.config import PROCESSED_DIR
    d = load("lifecycle.json")
    tp = PROCESSED_DIR / "lifecycle" / "org_tables.parquet"
    if d is None or not tp.exists():
        return
    t = pd.read_parquet(tp)
    fig, axes = plt.subplots(2, 2, figsize=(12, 9), gridspec_kw={"width_ratios": [1.15, 1]})
    for row, a in enumerate(d["alphas"]):
        c = d["c_bet"][str(a)]
        ax = axes[row, 0]
        n_orgs = None
        for (_, key, label), col in zip(LC_CDF, PALETTE):
            k = key.format(a=a, c=c)
            b = t[(t["run"] == k) & (t["n"] >= 300)]
            if not len(b):
                continue
            n_orgs = len(b)
            x = np.sort(b.loc[b["on"], "labels_at_on"].to_numpy())
            yv = np.arange(1, len(x) + 1) / len(b)
            ax.step(np.r_[1, x], np.r_[0, yv], where="post", color=col, linewidth=2,
                    label=f"{label}: {100 * len(x) / len(b):.0f}% on")
        ax.set_xscale("log")
        ax.set_xlim(30, 3e4)
        ax.set_ylim(0, 1)
        ax.set_xlabel("graded incidents of the organization before switch-on (log)", color=INK2, fontsize=8)
        ax.set_ylabel("share of organizations switched on", color=INK2, fontsize=8)
        ax.legend(frameon=False, fontsize=7, loc="upper left")
        ax.set_title(f"alpha {100 * a:g}%: when auto-closing switches on\n({n_orgs} orgs with >= 300 incidents; never on = "
                     "curve ends below 1)", fontsize=8.5, color=INK, loc="left")
        style(ax)
        ax = axes[row, 1]
        m = d["matched"].get(str(a), {})
        run_base = LC_MATCHED[0][0].format(a=a, c=c)
        ent = []
        for key, label in LC_MATCHED:
            k = key.format(a=a, c=c)
            if k == run_base:
                ref = next(iter(m.values()), None)
                if ref:
                    ent.append((f"{label}; {ref['orgs_over_alpha_base']} of {ref['orgs']} orgs over alpha",
                                ref["base_risk"], ref["base_risk_ci"], ref["base_closed_share"]))
            elif k in m:
                ent.append((f"{label}; {m[k]['orgs_over_alpha_other']} of {m[k]['orgs']} over",
                            m[k]["other_risk"], m[k]["other_risk_ci"], m[k]["other_closed_share"]))
        n_matched = len(ent)
        for key, label in [(LC_MATCHED[0][0], "betting, all organizations, open loop"),
                           (LC_MATCHED[5][0], "global from day one, all organizations, open loop"),
                           (LC_MATCHED[6][0], "global from day one, all organizations, closed loop")]:
            b = d["runs"].get(key.format(a=a, c=c), {}).get("n 0+")
            if b and b["risk_pooled"] is not None:
                ent.append((f"{label}; {b['orgs_sig_over_alpha']} of {b['orgs_closing']} closing orgs significantly over",
                            b["risk_pooled"], b["risk_org_ci"], b["closed_share_all"]))
        yy = np.arange(len(ent))[::-1].astype(float)
        yy[n_matched:] -= 0.6
        for i, ((label, r, ci, cs), yi) in enumerate(zip(ent, yy)):
            col = PALETTE[0] if label.startswith("betting") else PALETTE[1]
            ax.plot([100 * ci[0], 100 * ci[1]], [yi, yi], color=col, linewidth=2, solid_capstyle="round")
            ax.plot(100 * r, yi, "o", color=col, markersize=8, markeredgecolor="white", markeredgewidth=1.5)
            share = "of all incidents" if i >= n_matched else "after switch-on"
            ax.text(0, yi + 0.28, f"{label} (closes {100 * cs:.0f}% {share})", fontsize=7,
                    color=INK, ha="left", va="bottom")
        if len(ent) > n_matched:
            ax.axhline(yy[n_matched - 1] - 0.8, color=GRID, linewidth=1)
        ax.axvline(100 * a, color=INK2, linewidth=0.8, linestyle=(0, (4, 3)))
        ax.text(100 * a, (yy.min() if len(ent) else 0) - 0.55, f" alpha {100 * a:g}%", color=INK2, fontsize=7,
                va="bottom")
        ax.set_yticks([])
        ax.set_xlim(0, max([100 * e[2][1] for e in ent] + [100 * a]) * 1.15 if ent else 1)
        ax.set_ylim(yy.min() - 0.6 if len(ent) else -0.6, len(ent) + 0.1)
        ax.set_xlabel("TP share among closed incidents, % (org-cluster 95% interval)",
                      color=INK2, fontsize=8)
        ref = next(iter(m.values()), None)
        n_on = d["runs"].get(run_base, {}).get("n 0+", {}).get("switched_on", 0)
        ax.set_title(f"TP share among closed (oracle). Top: the {n_on} organizations betting switched on, post-switch "
                     f"days\n({ref['orgs'] if ref else 0} with post-switch incidents); bottom: all 5,232 organizations, "
                     "whole window", fontsize=8.5, color=INK, loc="left")
        style(ax)
        ax.grid(axis="y", visible=False)
        ax.grid(axis="x", color=GRID, linewidth=0.6)
    fig.suptitle("New organizations: switching auto-closing on with an anytime-valid test (development, train only)",
                 fontsize=10, color=INK, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(FIG / "stage4_lifecycle.png", dpi=150)
    plt.close(fig)


GRAY = "#9c9c9c"                                     # de-emphasis (development points next to the test run)
BLUE_ORD = ["#84b9f3", "#257de0", "#0f4a96"]         # ordinal blue ramp (audit rate 1 -> 5 -> 20%)
WINDOW_DAYS = 17


def fig_lifecycle_law():
    """Iteration-2 switch-on law (results/lifecycle_law.json, data-free) and where the development organizations sit
    on it (data/processed/lifecycle/forecast_a*.parquet): (left) graded would-be-closed labels the betting test needs
    vs the true TP share r / alpha (median + quartiles of i.i.d. Bernoulli streams, cap 20,000); (right) days to
    switch-on vs would-be-closed labels per day, law curves days = labels / rate under a stationary rate."""
    import pandas as pd
    from src.config import PROCESSED_DIR
    law = load("lifecycle_law.json")
    if law is None:
        return
    fig, axes = plt.subplots(2, 2, figsize=(12, 11), gridspec_kw={"width_ratios": [1, 1.25]})
    for row, a in enumerate(["0.01", "0.05"]):
        L = law["switch_on"][a]
        ks = sorted(k for k in L if k[0].isdigit())
        ax = axes[row, 0]
        x = np.array([float(k) for k in ks])
        q = np.array([[np.inf if v is None else v for v in L[k]["labels_q25_q50_q75"]] for k in ks])
        fin = np.isfinite(q[:, 1])
        lo, hi = q[:, 0].copy(), np.where(np.isfinite(q[:, 2]), q[:, 2], 4e4)
        okb = np.isfinite(lo)
        ax.fill_between(x[okb], lo[okb], hi[okb], color=PALETTE[0], alpha=0.12, linewidth=0)
        ax.plot(x[fin], q[fin, 1], "-", color=PALETTE[0], linewidth=2)
        ax.plot(x[fin], q[fin, 1], "o", color=PALETTE[0], markersize=7, markeredgecolor="white", markeredgewidth=1.5)
        for xi, k, f in zip(x, ks, fin):
            cs = L[k]["crossed_share"]
            if cs < 0.995:
                yv = q[list(ks).index(k), 1] if f else 2.8e4
                ax.annotate(f"{100 * cs:.0f}%", (xi, yv), textcoords="offset points",
                            xytext=(0, 8 if f else 0), ha="center", fontsize=7, color=INK2)
        ax.axhline(20000, color=GRID, linewidth=1)
        ax.text(0, 20000, "cap 20,000 labels; % = streams on within the cap",
                fontsize=7, color=INK2, va="top")
        ax.set_yscale("log")
        ax.set_ylim(50, 4e4)
        ax.set_xlim(-0.05, 0.95)
        ax.set_xticks(x, [f"{v:g}" for v in x])
        ax.set_xlabel("true TP share among would-be-closed incidents, as a multiple of alpha (r / alpha)",
                      color=INK2, fontsize=8)
        ax.set_ylabel("would-be-closed graded labels to switch-on (log; median, quartile band)", color=INK2, fontsize=8)
        c = {"0.01": 0.9, "0.05": 0.5}[a]
        ax.set_title(f"alpha {100 * float(a):g}% (bet c = {c}): the switch-on law, data-free (i.i.d. Bernoulli)\n"
                     f"floor = {L['zero_tp_closed_form']:.0f} labels with no TP; one TP costs a share c of the wealth",
                     fontsize=8.5, color=INK, loc="left")
        style(ax)

        ax = axes[row, 1]
        p = PROCESSED_DIR / "lifecycle" / f"forecast_a{float(a)}.parquet"
        if not p.exists():
            continue
        t = pd.read_parquet(p)
        ax.axhspan(0.8, WINDOW_DAYS, color=PALETTE[0], alpha=0.06, linewidth=0)
        ax.text(1.1e3, WINDOW_DAYS, "GUIDE window (17 days)", fontsize=7, color=INK2, ha="right", va="bottom")
        rates = np.logspace(-1, 3.2, 200)
        for k, shade in [("0.0", INK), ("0.3", INK2), ("0.5", GRAY)]:
            n = L[k]["labels_q25_q50_q75"][1]
            ax.plot(rates, n / rates, "-", color=shade, linewidth=1.2,
                    label=f"law: r = {float(k):g} alpha, median {n:,.0f} labels")
        on = t[t["on_rel"].notna() & (t["rate_wb"] > 0)]
        ax.plot(on["rate_wb"], on["on_rel"].clip(lower=1), "o", color=PALETTE[0], markersize=5, alpha=0.8,
                markeredgecolor="white", markeredgewidth=0.8, label=f"switched on in the window ({len(on)}; day observed)")
        ns = t[t["on_rel"].isna() & (t["k_wb"] == 0) & (t["rate_wb"] > 0)]
        n0 = L["0.0"]["labels_q25_q50_q75"][1]
        ax.plot(ns["rate_wb"], (n0 / ns["rate_wb"]).clip(upper=900), "o", markerfacecolor="none",
                markeredgecolor=PALETTE[1], markersize=5, markeredgewidth=1.2,
                label=f"not switched on, no TP seen ({len(ns)}; projected,\non the r = 0 line by construction)")
        n_zero = int((t["on_rel"].isna() & (t["k_wb"] == 0) & (t["rate_wb"] == 0)).sum())
        n_tp = int((t["on_rel"].isna() & (t["k_wb"] > 0)).sum())
        n_d0 = int((on["on_rel"] == 0).sum())
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlim(0.1, 1.5e3)
        ax.set_ylim(0.8, 1000)
        ax.set_yticks([1, 3, 10, 30, 100, 365, 1000], ["1", "3", "10", "30", "100", "365", "1,000"])
        ax.set_xlabel("would-be-closed graded incidents per day at the strictest threshold (whole window; log)",
                      color=INK2, fontsize=8)
        ax.set_ylabel("days from the organization's first day to switch-on (log)", color=INK2, fontsize=8)
        ax.legend(frameon=False, fontsize=7, loc="upper left", bbox_to_anchor=(0, -0.13), ncol=2)
        ax.set_title(f"alpha {100 * float(a):g}%: {len(t)} organizations with >= 300 incidents (development). "
                     "Lines: days = labels / rate;\nprojections under a stationary rate (not observed). Day-0 switch-ons "
                     f"drawn at day 1: {n_d0}.\nNot drawn: {n_zero} with no would-be-closed incident, {n_tp} not "
                     "switched on with a TP among would-be-closed", fontsize=8.5, color=INK, loc="left")
        style(ax)
    fig.suptitle("Why organizations are not switched on (most, at alpha 1%): too few labels, not an observed TP; "
                 "their TP share is unknown (iteration 2, development)",
                 fontsize=10, color=INK, x=0.01, ha="left")
    fig.text(0.01, 0.005, "Right panels: law lines have no label-delay day (observed switch-on days include one). "
             "Projections over 900 days are drawn at 900. Organizations active before the window are measured from "
             "the window's day 0 (left-truncated).", fontsize=7, color=INK2, ha="left", va="bottom")
    fig.tight_layout(rect=(0, 0.02, 1, 1))
    fig.savefig(FIG / "stage4_lifecycle_law.png", dpi=150)
    plt.close(fig)


MON_CELLS = [f"r {r} | {s} | {d}" for r in ["0.5", "0.2", "5alpha", "2alpha"] for s in ["all sets", "top set"]
             for d in ["3 d", "1 d"]]
MON_CELL_LABELS = {"0.5": "50%", "0.2": "20%", "5alpha": "5 alpha", "2alpha": "2 alpha"}


def fig_lifecycle_monitor():
    """Iteration-2 monitoring (results/lifecycle_b.json, anchors from results/lifecycle.json; development, closed
    loop): (left) missed TPs per 1,000 incidents vs analyst workload per 1,000 incidents for every configuration
    (audit rate eps x scope rule m) and the anchors; (right) share of injected bursts detected, by burst cell."""
    b, d = load("lifecycle_b.json"), load("lifecycle.json")
    if b is None or d is None:
        return
    fig, axes = plt.subplots(2, 2, figsize=(12, 9.5), gridspec_kw={"width_ratios": [1.2, 1]})
    for row, a in enumerate(["0.01", "0.05"]):
        B = b["alpha"][a]
        cfg = B["configs"]
        c = d["c_bet"][a] if a in d["c_bet"] else d["c_bet"][str(float(a))]
        ax = axes[row, 0]
        for m, col, lab in [("m0", PALETTE[1], "all detector sets (m = 0)"),
                            ("m1", PALETTE[0], "only sets graded before switch-on (m = 1)")]:
            ks = [f"eps{e} {m} law" for e in ["0.0", "0.01", "0.05", "0.2"]]
            xs = [cfg[k]["real"]["workload_per_1000"] for k in ks]
            ys = [cfg[k]["real"]["missed_per_1000"] for k in ks]
            ax.plot(xs, ys, "-", color=col, linewidth=2, alpha=0.7)
            ax.plot(xs, ys, "o", color=col, markersize=8, markeredgecolor="white", markeredgewidth=1.5, label=lab)
            for k, xi, yi in zip(ks, xs, ys):
                e = float(k.split()[0][3:])
                ax.annotate(f"{100 * e:g}%", (xi, yi), textcoords="offset points", xytext=(6, 3 if m == "m1" else -9),
                            fontsize=6.5, color=INK2)
        it1 = cfg["eps0.0 m0 law"]["real"]
        ax.annotate(f"iteration 1 (closed loop, eps 0, m = 0;\n{it1['missed_tps']:,} missed TPs)",
                    (it1["workload_per_1000"], it1["missed_per_1000"]), textcoords="offset points", xytext=(12, 10),
                    fontsize=6.5, color=INK)
        sel = B["selected"]
        sx, sy = cfg[sel]["real"]["workload_per_1000"], cfg[sel]["real"]["missed_per_1000"]
        ax.plot(sx, sy, "o", markersize=15, markerfacecolor="none", markeredgecolor=INK, markeredgewidth=1.2)
        ax.annotate("selected (rule fixed before the run:\naudits <= 50 per 1,000 closed;\n"
                    f"{cfg[sel]['real']['missed_tps']:,} missed TPs)", (sx, sy),
                    textcoords="offset points", xytext=(-12, -12), ha="right", va="top", fontsize=6.5, color=INK)
        anchors = []
        for key, lab in [(f"a{a}_global_eps0.0_open_s0_c{c}", "global threshold from day one, open loop"),
                         (f"a{a}_global_eps0.0_closed_s0_c{c}", "global threshold from day one, closed loop")]:
            r = d["runs"][key]["n 0+"]
            anchors.append(f"{lab}: workload {1000 * (1 - r['closed_share_all']):.0f}, "
                           f"missed {1000 * r['tp_closed_never_audited'] / r['incidents']:.2f} per 1,000")
        anchors.append("grade everything: workload 1,000, missed 0")
        ax.text(0.02, 0.98, "Anchors off this scale:\n" + "\n".join(anchors), transform=ax.transAxes, fontsize=6.5,
                color=INK2, ha="left", va="top")
        allx = [cfg[k]["real"]["workload_per_1000"] for k in cfg]
        ally = [cfg[k]["real"]["missed_per_1000"] for k in cfg]
        ax.set_xlim(min(allx) - 0.25 * (max(allx) - min(allx)), max(allx) + 0.12 * (max(allx) - min(allx)))
        ax.set_ylim(0, max(ally) * 1.45)
        ax.set_xlabel("analyst workload: incidents graded or audited per 1,000 incidents", color=INK2, fontsize=8)
        ax.set_ylabel("TPs closed and never audited per 1,000 incidents", color=INK2, fontsize=8)
        ax.legend(frameon=False, fontsize=7, loc="lower left")
        ax.set_title(f"alpha {100 * float(a):g}%: work vs missed TPs, real development streams (all 5,232 "
                     "organizations)\npoints along a line: audit rate eps 0 -> 1 -> 5 -> 20%", fontsize=8.5,
                     color=INK, loc="left")
        style(ax)
        ax.grid(axis="x", color=GRID, linewidth=0.6)

        ax = axes[row, 1]
        y = np.arange(len(MON_CELLS))[::-1]
        for (e, col), dy in zip([("0.01", BLUE_ORD[0]), ("0.05", BLUE_ORD[1]), ("0.2", BLUE_ORD[2])], [-0.22, 0, 0.22]):
            cells = cfg[f"eps{e} m1 law"]["injected"]["cells"]
            vals = [100 * cells[k]["detected"] if k in cells else np.nan for k in MON_CELLS]
            ax.plot(vals, y + dy, "o", color=col, markersize=6, markeredgecolor="white", markeredgewidth=1,
                    label=f"eps {100 * float(e):g}%" + (" (selected)" if f"eps{e} m1 law" == sel else ""))
        cs = cfg[sel]["injected"]["cells"]
        labels = []
        for k in MON_CELLS:
            r, s, du = [p.strip() for p in k[2:].split("|")]
            labels.append(f"{MON_CELL_LABELS[r]} TP, {s}, {du}  (n {cs[k]['events']})" if k in cs else k)
        ax.set_yticks(y, labels, fontsize=7)
        for yi in [3.5, 7.5, 11.5]:
            ax.axhline(yi, color=GRID, linewidth=0.8)
        ax.set_xlim(-3, 103)
        ax.set_xlabel("injected bursts detected (switched off before the window ends), %", color=INK2, fontsize=8)
        ax.legend(frameon=False, fontsize=7, loc="lower right", title="m = 1, audit rate", title_fontsize=7)
        ax.set_title(f"alpha {100 * float(a):g}%: injected bursts (5 repetitions; n = events)\nburst TP share, "
                     "detector sets hit, duration", fontsize=8.5, color=INK, loc="left")
        style(ax)
        ax.grid(axis="y", visible=False)
        ax.grid(axis="x", color=GRID, linewidth=0.6)
    fig.suptitle("Fewer missed TPs after switch-on: the scope rule does most of it, 5% audits + switch-off test add "
                 "the rest\n(iteration 2, designed on development data after org 85's failure; oracle readout)", fontsize=10, color=INK, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(FIG / "stage4_lifecycle_monitor.png", dpi=150)
    plt.close(fig)


LC_ARMS = {"open": "betting open eps0", "it1": "betting closed eps0 m0 (iteration 1)",
           "sel": "betting closed eps5 m1 law (selected)"}


def fig_lifecycle_test():
    """Registered test run next to its development basis: full development streams (results/lifecycle_c_devcheck.json),
    development thinned to the test volume (lifecycle_c_devcheck_thin.json; the pre-registered expectations were set
    from it) and the official test streams (lifecycle_test.json, run once). Per alpha: share of organizations with
    >= 300 incidents switched on, TP share among closed after switch-on (betting, open loop), and the PRIMARY paired
    difference selected monitor minus the iteration-1 closed loop in missed TPs per 1,000 incidents."""
    src = [("lifecycle_c_devcheck.json", "development, full\n(636,397 incidents)"),
           ("lifecycle_c_devcheck_thin.json", "development thinned x0.48\n(basis of the prereg)"),
           ("lifecycle_test.json", "official test, registered\nrun once (302,701)")]
    runs = [(load(f), lab) for f, lab in src]
    if any(r is None for r, _ in runs):
        return
    fig, axes = plt.subplots(2, 3, figsize=(13.5, 7.6), sharey=True)
    y = np.arange(len(runs))[::-1].astype(float)
    for row, a in enumerate(["0.01", "0.05"]):
        lo_pr = 0.0
        for i, ((d, lab), yi) in enumerate(zip(runs, y)):
            p = d["alpha"][a]["primary pool"]
            col = PALETTE[0] if i == 2 else GRAY
            b = p[LC_ARMS["open"]]["bands"]["n 300+"]
            ax = axes[row, 0]
            ax.plot(100 * b["share_on"], yi, "o", color=col, markersize=9, markeredgecolor="white", markeredgewidth=1.5)
            ax.annotate(f"{b['switched_on']} / {b['orgs']}", (100 * b["share_on"], yi), textcoords="offset points",
                        xytext=(0, 8), ha="center", fontsize=7, color=INK2)
            ax = axes[row, 1]
            r, ci = 100 * b["tp_share_closed"], [100 * v for v in b["tp_share_closed_org_ci"]]
            ax.plot(ci, [yi, yi], color=col, linewidth=2, solid_capstyle="round")
            ax.plot(r, yi, "o", color=col, markersize=9, markeredgecolor="white", markeredgewidth=1.5)
            ax.annotate(f"{r:.2f}%", (r, yi), textcoords="offset points", xytext=(0, 8), ha="center", fontsize=7,
                        color=INK2)
            ax = axes[row, 2]
            pk = next(k for k in p if "paired" in k)
            pr = p[pk]["all"] if isinstance(p[pk], dict) else p[pk]          # [estimate, low, high]
            lo_pr = min(lo_pr, pr[1])
            ax.plot(pr[1:], [yi, yi], color=col, linewidth=2, solid_capstyle="round")
            ax.plot(pr[0], yi, "o", color=col, markersize=9, markeredgecolor="white", markeredgewidth=1.5)
            w_sel = p[LC_ARMS["sel"]]["bands"]["n 0+"].get("workload_per_1000")
            w_it1 = p[LC_ARMS["it1"]]["bands"]["n 0+"].get("workload_per_1000")
            extra = f"; workload +{w_sel - w_it1:.1f}" if w_sel and w_it1 else ""
            m_sel = p[LC_ARMS["sel"]]["bands"]["n 0+"]["missed_tps"]
            m_it1 = p[LC_ARMS["it1"]]["bands"]["n 0+"]["missed_tps"]
            ax.annotate(f"{pr[0]:.2f} ({m_it1:,} -> {m_sel:,} missed{extra})", (pr[0], yi), textcoords="offset points",
                        xytext=(0, 8), ha="center", fontsize=7, color=INK2)
        al = 100 * float(a)
        axes[row, 0].set_xlim(0, 100)
        axes[row, 1].axvline(al, color=INK2, linewidth=0.8, linestyle=(0, (4, 3)))
        axes[row, 1].text(al, -0.45, f" alpha {al:g}%", color=INK2, fontsize=7, va="bottom")
        axes[row, 1].set_xlim(0, al * 1.15)
        axes[row, 2].axvline(0, color=INK2, linewidth=0.8)
        axes[row, 2].set_xlim(lo_pr * 1.2, -lo_pr * 0.45)
        for j, (t_, xl) in enumerate([("switched on (>= 300 incidents)", "organizations switched on, %"),
                                      ("TP share among closed (oracle)",
                                       "after switch-on, % (org-cluster 95% CI; open loop)"),
                                      ("PRIMARY: selected minus iteration 1",
                                       "missed TPs per 1,000 incidents (paired org-cluster 95% CI)")]):
            ax = axes[row, j]
            ax.set_title(f"alpha {al:g}%: {t_}", fontsize=8.5, color=INK, loc="left")
            ax.set_xlabel(xl, color=INK2, fontsize=8)
            style(ax)
            ax.grid(axis="y", visible=False)
            ax.grid(axis="x", color=GRID, linewidth=0.6)
            ax.set_ylim(-0.6, len(runs) - 0.3)
        axes[row, 0].set_yticks(y, [lab for _, lab in runs], fontsize=7.5)
    notes = []
    po = RESULTS_DIR / "lifecycle_test_orgs.csv.gz"
    if po.exists():
        import pandas as pd
        t = pd.read_csv(po)
        t = t[t["arm"] == "primary pool"]
        parts = []
        for a in [0.01, 0.05]:
            x = t[t["alpha"] == a].pivot_table(index="org", columns="run", values="tp_hidden", aggfunc="sum").fillna(0)
            dd = x[LC_ARMS["sel"]] - x[LC_ARMS["it1"]]
            top = dd.idxmin()
            top85 = 85 if 85 in x.index else top
            parts.append(f"alpha {100 * a:g}%: the cut comes from {int((dd != 0).sum())} organizations, "
                         f"{int((dd > 0).sum())} got worse; largest cut org {top}: {int(x.loc[top, LC_ARMS['it1']])} -> "
                         f"{int(x.loc[top, LC_ARMS['sel']])} missed; org {top85} carries "
                         f"{int(x.loc[top85, LC_ARMS['sel']])} of the selected monitor's {int(x[LC_ARMS['sel']].sum())} "
                         "missed")
        notes.append("PRIMARY (test): sign nearly built in (the selected monitor closes almost a subset of iteration 1's "
                     "closes), so read it as a size and a price.")
        notes += [p_ + "." for p_ in parts]
    notes.append("Development, full = the seed-0 dry run (c_devcheck); the monitoring study B (seeds 10+, other "
                 "within-day order) gives iteration 1 295 / 2,307 and the selected monitor 178 / 1,212 missed.")
    fig.text(0.01, 0.005, "\n".join(notes), fontsize=7, color=INK2, ha="left", va="bottom")
    fig.suptitle("The registered run on the official test streams vs its development basis (incidents re-sampled "
                 "from the same organizations, days and events:\nrobustness to incident re-sampling, not to new events; "
                 "oracle readout)", fontsize=10, color=INK, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0.09, 1, 1))
    fig.savefig(FIG / "stage4_lifecycle_test.png", dpi=150)
    plt.close(fig)


def lifecycle_figures():
    fig_lifecycle()
    fig_lifecycle_law()
    fig_lifecycle_monitor()
    fig_lifecycle_test()


def main():
    FIG.mkdir(exist_ok=True)
    fig_depth()
    fig_tradeoff()
    fig_epita()
    fig_closing()
    fig_org()
    lifecycle_figures()
    print("figures written to", FIG)


if __name__ == "__main__":
    import sys
    if sys.argv[1:] == ["lifecycle"]:
        FIG.mkdir(exist_ok=True)
        lifecycle_figures()
    else:
        main()
