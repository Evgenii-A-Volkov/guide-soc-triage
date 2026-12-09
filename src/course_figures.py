"""Course-report figures and tables (HW10), drawn from saved predictions and result files only; nothing is refit.

Usage (from the repository root, after src.final calib / test, src.models, src.baselines, src.stage2_summary):
    python -m src.course_figures

Descriptive outputs, not claims. The official-test panels read the saved test probabilities of the selected model
(tuned LightGBM, blind memory; `docs/test_set_use.md` row 24, written before this step was first run); no threshold
or setting is chosen on them. The calibration-slice panels are development data.

Output:
    results/figures/course_confusion.png      confusion matrices (rows = true grade, shares of the row), calibration | test
    results/figures/course_pr.png             precision-recall curves per grade (one vs rest), calibration | test
    results/figures/course_reliability.png    reliability of P(TP) by memory depth of the (org, detector set) pair
    results/figures/course_ladder.png         CV macro-F1 of baselines, feature-set ladder and learners (organization CI)
    results/figures/course_protocols.png      lookup, best rule and model under the official, temporal and organization protocols
    results/figures/course_pipeline.png       pipeline diagram
    results/course_figures.json               the numbers behind the figures
    results/course_tables/table_*.csv         report tables 5.1, 6.1, 7.1, 7.2, 9.1
"""
import json

import matplotlib
import numpy as np
import pandas as pd

from src.config import PROCESSED_DIR, RESULTS_DIR, to_json
from src.metrics import CLASSES

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyBboxPatch  # noqa: E402

PALETTE = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17"]     # same fixed order as stage4_figures
INK, INK2, GRID = "#191919", "#666666", "#e5e5e5"
FIG = RESULTS_DIR / "figures"
TABLES = RESULTS_DIR / "course_tables"
MODEL, ARM = "lgbm_tuned", "blind"
DEPTH = ["0", "1-4", "5-49", "50+"]
N_REL_BINS = 10                       # equal-count bins of P(TP) per depth group
STAGES = {"calib": "calibration set (no test labels)", "test": "official test (descriptive, post hoc)"}


def style(ax):
    for side in ["top", "right"]:
        ax.spines[side].set_visible(False)
    for side in ["left", "bottom"]:
        ax.spines[side].set_color(INK2)
    ax.tick_params(colors=INK2, labelsize=8)


def load_predictions():
    """Per stage: true grade index, predicted probabilities and memory depth of the scored rows (final.py order)."""
    sp = pd.read_parquet(PROCESSED_DIR / "splits.parquet", columns=["split", "calib", "y"])
    y_all = sp["y"].map({c: i for i, c in enumerate(CLASSES)}).fillna(-1).astype(int).to_numpy()
    n_log = pd.read_parquet(PROCESSED_DIR / "memory_official.parquet", columns=["m_orgsig_n_log"])["m_orgsig_n_log"]
    n_ref = np.rint(np.expm1(n_log.fillna(0).to_numpy()))
    depth_all = np.select([n_ref < 1, n_ref < 5, n_ref < 50], DEPTH[:3], DEPTH[3])
    out = {}
    for stage in STAGES:
        target = (sp["calib"] if stage == "calib" else sp["split"] == "test").to_numpy()
        ev = np.flatnonzero(target)
        proba = np.load(PROCESSED_DIR / "final" / f"{stage}__{MODEL}__{ARM}.npy")
        assert proba.shape == (len(ev), len(CLASSES)), (stage, proba.shape, len(ev))
        y = y_all[ev]
        assert (y >= 0).all()
        out[stage] = {"y": y, "proba": proba, "depth": depth_all[ev]}
    return out


def confusion(y, pred):
    k = len(CLASSES)
    return np.bincount(y * k + pred, minlength=k * k).reshape(k, k)


def pr_curve(score, positive):
    """Precision and recall at every distinct score threshold (descending), and average precision."""
    order = np.argsort(-score, kind="mergesort")
    s, pos = score[order], positive[order].astype(np.int64)
    last = np.r_[np.flatnonzero(np.diff(s)), len(s) - 1]          # last index of each tied score block
    tp = np.cumsum(pos)[last]
    fp = (last + 1) - tp
    precision, recall = tp / (tp + fp), tp / pos.sum()
    ap = float(np.sum(np.diff(np.r_[0.0, recall]) * precision))
    return precision, recall, ap


def reliability(p_tp, is_tp, depth):
    rows = {}
    for d in DEPTH:
        m = depth == d
        if m.sum() < N_REL_BINS:
            continue
        order = np.argsort(p_tp[m], kind="mergesort")
        bins = np.array_split(order, N_REL_BINS)
        rows[d] = {"n": int(m.sum()),
                   "mean_p": [float(p_tp[m][b].mean()) for b in bins],
                   "tp_share": [float(is_tp[m][b].mean()) for b in bins],
                   "bin_n": [int(len(b)) for b in bins]}
    return rows


def draw_confusion(summary):
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.9))
    for ax, stage in zip(axes, STAGES):
        cm = np.array(summary[stage]["confusion"])
        share = cm / cm.sum(1, keepdims=True)
        ax.imshow(share, cmap="Blues", vmin=0, vmax=1)
        for i in range(len(CLASSES)):
            for j in range(len(CLASSES)):
                ax.text(j, i, f"{100 * share[i, j]:.1f}%\n{cm[i, j]:,}", ha="center", va="center", fontsize=8,
                        color="white" if share[i, j] > 0.6 else INK)
        ax.set_xticks(range(3), CLASSES, fontsize=8, color=INK2)
        ax.set_yticks(range(3), CLASSES, fontsize=8, color=INK2)
        ax.set_xlabel("predicted grade", fontsize=8, color=INK2)
        ax.set_ylabel("true grade", fontsize=8, color=INK2)
        ax.set_title(f"{STAGES[stage]}\nmacro-F1 {summary[stage]['macro_f1']:.4f}, n = {cm.sum():,}", fontsize=9, color=INK)
    fig.suptitle("Tuned LightGBM, blind memory: confusion matrix (share of each true grade)", fontsize=10, color=INK)
    fig.tight_layout()
    fig.savefig(FIG / "course_confusion.png", dpi=150)
    plt.close(fig)


def draw_pr(curves, summary):
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.8), sharey=True)
    for ax, stage in zip(axes, STAGES):
        style(ax)
        for c, cname in enumerate(CLASSES):
            precision, recall = curves[stage][cname]
            ap = summary[stage]["average_precision"][cname]
            ax.plot(recall, precision, color=PALETTE[c], linewidth=2, label=f"{cname} (AP {ap:.3f})")
        ax.set_xlim(0, 1.0)
        ax.set_ylim(0.5, 1.005)
        ax.grid(color=GRID, linewidth=0.6)
        ax.set_xlabel("recall", fontsize=8, color=INK2)
        ax.set_title(STAGES[stage], fontsize=9, color=INK)
        ax.legend(fontsize=7, frameon=False, loc="lower left")
    axes[0].set_ylabel("precision", fontsize=8, color=INK2)
    fig.suptitle("Precision-recall per grade (one vs rest), tuned LightGBM, blind memory", fontsize=10, color=INK)
    fig.tight_layout()
    fig.savefig(FIG / "course_pr.png", dpi=150)
    plt.close(fig)


def draw_reliability(summary):
    fig, axes = plt.subplots(1, 2, figsize=(9, 4), sharey=True)
    for ax, stage in zip(axes, STAGES):
        style(ax)
        ax.plot([1e-4, 1], [1e-4, 1], color=INK2, linewidth=0.8, linestyle=(0, (4, 3)))
        for k, d in enumerate(DEPTH):
            r = summary[stage]["reliability"].get(d)
            if r is None:
                continue
            x = np.clip(r["mean_p"], 1e-4, 1)
            yv = np.clip(r["tp_share"], 1e-4, 1)
            ax.plot(x, yv, "-o", color=PALETTE[k], linewidth=2, markersize=5, markeredgecolor="white",
                    markeredgewidth=1, label=f"{d} references (n = {r['n']:,})")
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.grid(color=GRID, linewidth=0.6)
        ax.set_xlabel("mean predicted P(TP) in the bin", fontsize=8, color=INK2)
        ax.set_title(STAGES[stage], fontsize=9, color=INK)
        ax.legend(fontsize=7, frameon=False, loc="upper left", title="memory depth of the (organization, detector set) pair",
                  title_fontsize=7)
    axes[0].set_ylabel("observed TP share in the bin", fontsize=8, color=INK2)
    fig.suptitle(f"Reliability of P(TP) by memory depth ({N_REL_BINS} equal-count bins per depth; "
                 "zeros drawn at 1e-4; dashed = perfect)", fontsize=9, color=INK)
    fig.tight_layout()
    fig.savefig(FIG / "course_reliability.png", dpi=150)
    plt.close(fig)


def ladder_rows():
    ms = pd.read_csv(RESULTS_DIR / "models_summary.csv")
    bl = pd.read_csv(RESULTS_DIR / "baselines.csv")
    bl = bl[(bl["eval"] == "train OOF") & (bl["slice"] == "all")].set_index("model")
    chain = pd.read_csv(RESULTS_DIR / "stage2_table.csv")
    chain = chain[(chain["protocol"] == "official") & (chain["evaluation"] == "CV out-of-fold")].iloc[0]

    def m(model, feats):
        r = ms[(ms["model"] == model) & (ms["features"] == feats)].iloc[0]
        return float(r["oof_macro_f1"]), float(r["ci_low"]), float(r["ci_high"])

    def b(name):
        r = bl.loc[name]
        return float(r["macro_f1"]), float(r["macro_f1_ci_low"]), float(r["macro_f1_ci_high"])

    return [
        ("baselines", "majority class", *b("global")),
        ("baselines", "organization only", *b("org")),
        ("baselines", "detector set only", *b("signature")),
        ("baselines", "lookup (organization, detector set)", *b("lookup")),
        ("baselines", "counting chain", float(chain["rule_f1"]), np.nan, np.nan),
        ("LightGBM feature sets", "content only", *m("lgbm", "base")),
        ("LightGBM feature sets", "keys only", *m("lgbm", "keys")),
        ("LightGBM feature sets", "content + keys", *m("lgbm", "base+keys")),
        ("LightGBM feature sets", "content + memory", *m("lgbm", "base+memory")),
        ("learners (content + memory)", "logistic regression", *m("lr", "base+memory")),
        ("learners (content + memory)", "L1 logistic regression", *m("lr_l1", "base+memory")),
        ("learners (content + memory)", "decision tree", *m("dt", "base+memory")),
        ("learners (content + memory)", "extra trees", *m("et", "base+memory")),
        ("learners (content + memory)", "random forest", *m("rf", "base+memory")),
        ("learners (content + memory)", "XGBoost", *m("xgb", "base+memory")),
        ("learners (content + memory)", "LightGBM tuned", *m("lgbm_tuned", "base+memory")),
    ]


def draw_ladder(rows):
    fig, ax = plt.subplots(figsize=(7.5, 5.2))
    style(ax)
    groups = list(dict.fromkeys(r[0] for r in rows))
    ys = np.arange(len(rows))[::-1]
    for yv, (grp, label, f1, lo, hi) in zip(ys, rows):
        col = PALETTE[groups.index(grp)]
        if not np.isnan(lo):
            ax.plot([lo, hi], [yv, yv], color=col, linewidth=2)
        ax.plot(f1, yv, "o", color=col, markersize=7, markeredgecolor="white", markeredgewidth=1)
        ax.text(f1 + 0.012, yv, f"{f1:.4f}", fontsize=7, color=INK, va="center")
    ax.set_yticks(ys, [r[1] for r in rows], fontsize=8, color=INK2)
    for k, g in enumerate(groups):
        ax.plot([], [], "o", color=PALETTE[k], label=g)
    ax.legend(fontsize=7, frameon=False, loc="lower left")
    ax.set_xlim(0.15, 1.0)
    ax.grid(axis="x", color=GRID, linewidth=0.6)
    ax.set_xlabel("macro-F1, out-of-fold over 5 alert-component folds (bars: organization-cluster 95% CI)",
                  fontsize=8, color=INK2)
    ax.set_title("Official protocol, cross-validation on the training set (636,397 incidents)", fontsize=10, color=INK)
    fig.tight_layout()
    fig.savefig(FIG / "course_ladder.png", dpi=150)
    plt.close(fig)


def protocol_rows():
    st = pd.read_csv(RESULTS_DIR / "stage2_table.csv")
    picks = [("official CV", "official", "CV out-of-fold", "same memory"),
             ("temporal, delay 0 d", "temporal d0", "train post", "same memory"),
             ("temporal, delay 1 d", "temporal d1", "train post", "same memory"),
             ("temporal, delay 3 d", "temporal d3", "train post", "same memory"),
             ("temporal, delay 7 d", "temporal d7", "train post", "same memory"),
             ("new organizations (3 draws)", "organization (3 fold draws)", "CV out-of-fold", "memory from other orgs")]
    rows = []
    for label, prot, ev, pairing in picks:
        r = st[(st["protocol"] == prot) & (st["evaluation"] == ev) & (st["pairing"] == pairing)]
        assert len(r) == 1, (prot, ev, pairing, len(r))
        r = r.iloc[0]
        rows.append({"protocol": label, "lookup": float(r["lookup_f1"]), "best rule": float(r["rule_f1"]),
                     "LightGBM": float(r["model_f1"])})
    return rows


def draw_protocols(rows):
    fig, ax = plt.subplots(figsize=(8, 3.8))
    style(ax)
    series = ["lookup", "best rule", "LightGBM"]
    x = np.arange(len(rows))
    for k, s in enumerate(series):
        vals = [r[s] for r in rows]
        ax.plot(x + (k - 1) * 0.18, vals, "o", color=PALETTE[k], markersize=7, markeredgecolor="white",
                markeredgewidth=1, label=s, linestyle="none")
    ax.set_xticks(x, [r["protocol"].replace(", ", ",\n").replace(" (", "\n(") for r in rows], fontsize=7, color=INK2)
    ax.grid(axis="y", color=GRID, linewidth=0.6)
    ax.set_ylabel("macro-F1", fontsize=8, color=INK2)
    ax.legend(fontsize=7, frameon=False, loc="lower left")
    ax.set_title("Lookup, best counting rule and untuned LightGBM (content + memory) by protocol, no test labels\n"
                 "(official: CV; temporal: train incidents after the cut; new organizations: organization-fold CV;\n"
                 "best rule: the counting chain, for new organizations the LR chain)",
                 fontsize=9, color=INK)
    fig.tight_layout()
    fig.savefig(FIG / "course_protocols.png", dpi=150)
    plt.close(fig)


PIPELINE = [
    ("raw CSVs", "GUIDE train / test\n(Kaggle)"),
    ("DuckDB + Parquet", "src.build_data,\nsrc.verify_data"),
    ("cleaning", "src.clean"),
    ("content features", "src.features\n(220 features)"),
    ("splits", "src.splits: calibration,\nfolds, periods"),
    ("memory features", "src.memory_sets\n(cross-fitted)"),
    ("models + rules", "src.models, src.baselines,\nsrc.entity_lookup"),
    ("selection (CV)", "src.tune,\nsrc.stage2_summary"),
    ("final models", "src.final: calibration,\ntest once"),
    ("auto-closing", "src.auto_close: certify on\ncalibration, registered run"),
]


def draw_pipeline():
    fig, ax = plt.subplots(figsize=(10, 3.2))
    ax.set_axis_off()
    n_row = 5
    for i, (title, body) in enumerate(PIPELINE):
        row, col = divmod(i, n_row)
        col = col if row == 0 else n_row - 1 - col            # snake layout: second row runs right to left
        x0, y0 = col * 2.0, 1.6 - row * 1.6
        ax.add_patch(FancyBboxPatch((x0, y0), 1.6, 1.1, boxstyle="round,pad=0.02,rounding_size=0.08",
                                    facecolor="#cce3fd", edgecolor=PALETTE[0], linewidth=1.2))
        ax.text(x0 + 0.8, y0 + 0.8, title, ha="center", va="center", fontsize=8, color=INK, weight="bold")
        ax.text(x0 + 0.8, y0 + 0.38, body, ha="center", va="center", fontsize=6.5, color=INK2)
        if i + 1 < len(PIPELINE):
            nrow, ncol = divmod(i + 1, n_row)
            ncol = ncol if nrow == 0 else n_row - 1 - ncol
            if nrow == row:
                xa, xb = (x0 + 1.6, ncol * 2.0) if ncol > col else (x0, ncol * 2.0 + 1.6)
                ax.annotate("", xy=(xb, y0 + 0.55), xytext=(xa, y0 + 0.55),
                            arrowprops=dict(arrowstyle="->", color=INK2, linewidth=1))
            else:
                ax.annotate("", xy=(x0 + 0.8, y0 - 0.5), xytext=(x0 + 0.8, y0),
                            arrowprops=dict(arrowstyle="->", color=INK2, linewidth=1))
    ax.set_xlim(-0.1, n_row * 2.0)
    ax.set_ylim(-0.1, 2.8)
    ax.set_title("Pipeline (python -m src.run_all runs every step; robustness, organization and certificate studies "
                 "follow the final models)", fontsize=9, color=INK)
    fig.tight_layout()
    fig.savefig(FIG / "course_pipeline.png", dpi=150)
    plt.close(fig)


def write_tables():
    TABLES.mkdir(exist_ok=True)
    c = json.loads((RESULTS_DIR / "cleaning.json").read_text(encoding="utf-8"))
    raw, s1, s2 = c["raw"], c["step1_drop_unlabeled"], c["step2_drop_duplicate_rows"]
    pd.DataFrame([
        {"step": "raw train", "rows": raw["train"]["rows"], "incidents": raw["train"]["incidents"]},
        {"step": "1. drop unlabeled train incidents", "rows": s1["train_after"]["rows"],
         "incidents": s1["train_after"]["incidents"]},
        {"step": "2. drop duplicate rows inside incidents (train)", "rows": s2["train"]["after"]["rows"],
         "incidents": s2["train"]["after"]["incidents"]},
        {"step": "raw test", "rows": raw["test"]["rows"], "incidents": raw["test"]["incidents"]},
        {"step": "2. drop duplicate rows inside incidents (test)", "rows": s2["test"]["after"]["rows"],
         "incidents": s2["test"]["after"]["incidents"]},
    ]).to_csv(TABLES / "table_5_1_cleaning.csv", index=False)

    schema = json.loads((RESULTS_DIR / "features_schema.json").read_text(encoding="utf-8"))
    used = set(schema["model_features"])
    rows = []
    for group, cols in schema["groups"].items():
        feats = [f for f in cols if f in used]
        if feats:
            rows.append({"group": group, "n_model_features": len(feats), "examples": "; ".join(feats[:4])})
    pd.DataFrame(rows).to_csv(TABLES / "table_6_1_feature_groups.csv", index=False)

    sp = json.loads((RESULTS_DIR / "splits.json").read_text(encoding="utf-8"))
    rows = [{"split": "calibration slice", "incidents": sp["calibration"]["n"]},
            {"split": "train-proper", "incidents": sp["calibration"]["train_proper_n"]},
            {"split": "official test", "incidents": raw["test"]["incidents"]}]
    rows += [{"split": f"official CV fold {k} (alert components)", "incidents": n}
             for k, n in enumerate(sp["fold_official"]["sizes"])]
    rows += [{"split": f"organization fold {k} (draw 0)", "incidents": n, "organizations": o}
             for k, (n, o) in enumerate(zip(sp["fold_org"]["sizes"], sp["fold_org"]["orgs"]))]
    pd.DataFrame(rows).astype({"organizations": "Int64"}).to_csv(TABLES / "table_7_1_splits.csv", index=False)

    tune = json.loads((RESULTS_DIR / "tune_lgbm.json").read_text(encoding="utf-8"))
    space = {"n_estimators": "200-1200, step 100", "learning_rate": "0.02-0.15, log", "num_leaves": "31-511, log",
             "min_child_samples": "10-400, log", "subsample": "0.5-1.0", "colsample_bytree": "0.2-0.9",
             "reg_lambda": "0.001-30, log"}
    chosen = {k: (int(v) if float(v).is_integer() else round(float(v), 4)) for k, v in tune["best_params"].items()}
    pd.DataFrame([{"parameter": k, "search range": v, "chosen": str(chosen[k])} for k, v in space.items()]) \
        .to_csv(TABLES / "table_7_2_optuna.csv", index=False)

    ms = pd.read_csv(RESULTS_DIR / "models_summary.csv")
    fin = pd.concat([pd.read_csv(RESULTS_DIR / f) for f in ["final_calib.csv", "final_test.csv", "final_extra.csv"]])
    fin = fin[fin["slice"] == "all"]
    calib_mb = json.loads((RESULTS_DIR / "final_calib.json").read_text(encoding="utf-8"))["model_file_mb"]
    extra = json.loads((RESULTS_DIR / "final_extra.json").read_text(encoding="utf-8"))
    rows = []
    for name in ["lr", "lr_l1", "dt", "et", "rf", "xgb", "lgbm", "lgbm_tuned"]:
        r = ms[(ms["model"] == name) & (ms["features"] == "base+memory")].iloc[0]

        def f1(stage, arm, name=name):
            v = fin[(fin["stage"] == stage) & (fin["model"] == name) & (fin["memory"] == arm)]["macro_f1"]
            return float(v.iloc[0]) if len(v) else np.nan

        rows.append({"model": name, "cv_macro_f1": r["oof_macro_f1"], "cv_fold_std": r["fold_std"],
                     "calib_blind": f1("calib", "blind"), "test_blind": f1("test", "blind"),
                     "test_plain": f1("test", "plain"),
                     "test_column": "stage 2, pre-specified (ledger row 3)" if name in calib_mb else "post hoc (ledger row 23)"})
    out = pd.DataFrame(rows)
    out.to_csv(TABLES / "table_9_1_models.csv", index=False)
    return {"model_file_mb_final_calib": calib_mb,
            "extra_model_file_mb_note": "final_extra.json model_file_mb per row; KB sizes in docs/stage5_test_column_design.md s5",
            "isolation_forest": extra.get("isolation_forest")}


def main():
    FIG.mkdir(exist_ok=True)
    data = load_predictions()
    summary, curves = {}, {}
    for stage, d in data.items():
        y, proba, depth = d["y"], d["proba"], d["depth"]
        pred = proba.argmax(1)
        cm = confusion(y, pred)
        f1s = [2 * cm[c, c] / (cm[c].sum() + cm[:, c].sum()) for c in range(len(CLASSES))]
        curves[stage], ap = {}, {}
        for c, cname in enumerate(CLASSES):
            precision, recall, ap[cname] = pr_curve(proba[:, c], y == c)
            curves[stage][cname] = (precision, recall)
        tp = CLASSES.index("TruePositive")
        summary[stage] = {"n": int(len(y)), "confusion": cm.tolist(), "classes": CLASSES,
                          "f1": dict(zip(CLASSES, [round(float(v), 4) for v in f1s])),
                          "macro_f1": round(float(np.mean(f1s)), 4), "average_precision": ap,
                          "reliability": reliability(proba[:, tp], y == tp, depth),
                          "depth_counts": {k: int((depth == k).sum()) for k in DEPTH}}
    ref = {"calib": ("final_calib.csv", "calib"), "test": ("final_test.csv", "test")}
    for stage, (fname, st) in ref.items():                     # the saved probabilities reproduce the stored scores
        t = pd.read_csv(RESULTS_DIR / fname)
        stored = t[(t["stage"] == st) & (t["slice"] == "all") & (t["model"] == MODEL) & (t["memory"] == ARM)]
        assert abs(float(stored["macro_f1"].iloc[0]) - summary[stage]["macro_f1"]) < 1e-4, stage
    draw_confusion(summary)
    draw_pr(curves, summary)
    draw_reliability(summary)
    ladder = ladder_rows()
    draw_ladder(ladder)
    protocols = protocol_rows()
    draw_protocols(protocols)
    draw_pipeline()
    sizes = write_tables()
    out = {"note": "descriptive; test panels = docs/test_set_use.md row 24; saved predictions only, nothing refit",
           "model": MODEL, "memory": ARM, "stages": summary,
           "ladder": [dict(zip(["group", "label", "macro_f1", "ci_low", "ci_high"], r)) for r in ladder],
           "protocols": protocols, "sizes": sizes}
    (RESULTS_DIR / "course_figures.json").write_text(to_json(out, indent=1, default=float), encoding="utf-8")
    print({s: (v["macro_f1"], {k: round(a, 3) for k, a in v["average_precision"].items()}) for s, v in summary.items()})


if __name__ == "__main__":
    main()
