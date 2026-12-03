"""Stage 4 figures, drawn from the saved result files only.

Usage (from the repository root, after src.group_close, src.cluster_close and src.few_labels):
    python -m src.stage4_figures

Output: results/figures/stage4_group_depth.png, stage4_group_tradeoff.png, stage4_few_labels_epita.png,
stage4_few_labels_closing.png (+ stage4_few_labels_org.png when results/few_labels_org.json exists;
stage4_lifecycle.png when results/lifecycle.json exists; `python -m src.stage4_figures lifecycle` draws only it).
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
    ax.set_xticks(x, [f"{d}\nrefs" for d in DEPTH])
    ax.set_xlabel("(org, detector set) graded references", color=INK2, fontsize=8)
    ax.set_title(title, fontsize=9, color=INK, loc="left")
    style(ax)


def fig_depth():
    r = load("group_close_redraws.json")
    c = load("cluster_close_redraws.json")
    ph = load("group_close_posthoc.json")
    a = "0.01"
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
    dev = {"global threshold (stage 3)": [r["incident"]["global s3"][a]["depth"][g]["mean_realized"] for g in DEPTH],
           "per-group thresholds (F1)": [r["incident"]["depth groups"][a]["depth"][g]["mean_realized"] for g in DEPTH],
           "per-group, cluster-adjusted (F2)": [c["incident"]["depth groups deff"][a]["depth"][g]["mean_realized"] for g in DEPTH]}
    depth_panel(axes[0], "Development: train OOF re-draws by incident (mean of 300)", dev, 0.01)
    t = ph["alphas"][a]
    test = {"global threshold (stage 3)": [t["global s3 (frozen)"]["groups"]["depth"][g].get("realized_risk") for g in DEPTH],
            "per-group thresholds (F1)": [t["depth groups"]["groups"]["depth"][g].get("realized_risk") for g in DEPTH],
            "per-group, cluster-adjusted (F2)": [t["depth groups deff"]["groups"]["depth"][g].get("realized_risk") for g in DEPTH]}
    depth_panel(axes[1], "Official test, post hoc (thresholds from the calibration slice)", test, 0.01)
    axes[0].set_ylabel("TP share among auto-closed incidents, % (log)", color=INK2, fontsize=8)
    axes[1].legend(frameon=False, fontsize=7, loc="upper right")
    fig.suptitle("Auto-closing at alpha 1%: where the TPs among closed incidents come from", fontsize=10, color=INK, x=0.01, ha="left")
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


def main():
    FIG.mkdir(exist_ok=True)
    fig_depth()
    fig_tradeoff()
    fig_epita()
    fig_closing()
    fig_org()
    fig_lifecycle()
    print("figures written to", FIG)


if __name__ == "__main__":
    import sys
    if sys.argv[1:] == ["lifecycle"]:
        FIG.mkdir(exist_ok=True)
        fig_lifecycle()
    else:
        main()
