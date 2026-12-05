"""Temporal protocol for learned models: a model trained at the cut, memory that only knows past labels.

Usage (from the repository root, after python -m src.memory_sets delay 0 and delay 7 and python -m src.final test):
    python -m src.temporal              # fits and saves predictions, then the analysis
    python -m src.temporal analyze      # the analysis only, from saved predictions
    python -m src.temporal calibration  # stage-3 calibration slice: the same model fit two days earlier (fit_calibration)

Output: results/temporal_models.csv / .json (fits), results/temporal_analysis.json, temporal_days.csv,
figures/temporal_days.png (analysis); data/processed/temporal/*.npy (probabilities of the scored rows),
data/processed/memory_cut<d>.parquet, memory_delay<d>.parquet for d = 1, 3 if missing.

Setting (what a SOC could deploy). The model is fit once at the cut (end of June 12) on train-proper incidents whose
grade is known by then (last_day + d < first post day). It is then applied, unchanged, to incidents that start
June 13-17; their memory keeps rolling (it sees every train-proper label that is d days old by the incident's first
day, including post-cut ones; src.memory delay mode). Calibration and test labels are never references.
Baseline: the rolling lookup with the same visibility (src.label_delay.past_levels, ref = train-proper).
Training-row memory, two variants (scored rows always get rolling past-only memory):
    past      each training row's memory as it was at its own first day (labels d days older). For d = 7 the training
              rows are June 1-4 and their memory is nearly empty ((org, sig) coverage 6.9% vs 90.6% for scored rows),
              so the model hardly learns to use memory.
    cut_oof   each training row's memory from all references whose grade is known at the cut, cross-fitted over the
              official component folds (the row's own fold excluded) - what a SOC refitting at the cut can compute;
              m_hist_log is not defined here and is dropped in this variant. The main variant. It was chosen after
              the first run showed the past variant's collapse at d = 7; both are reported.
Validation vs results: design choices are made on train post (never trained on: post-cut incidents); test post is the
results set. Feature sets (src.models.feature_columns): base, keys, memory-fam:account,ip (memory only, without
account and IP), base+memory-fam:account,ip, base+memory. LightGBM, untuned settings. d = 1 and 3: cut_oof,
base+memory only (the model's label-delay curve).
Limitations: label-free base-feature vocabularies (src.features) were chosen on all train incidents, including
post-cut ones; size features of post incidents are more right-censored (data end June 17) than those of training rows.

Analysis (main variant cut_oof, base+memory; no new fits):
    test post without June 13 (the detector-0 storm day)
    per-day macro-F1 of model and lookup
    per-class F1; TP recall of the model at the lookup's TP precision (threshold on P(TP) over the scored set)
    prior correction for the class shift (FP 28% -> 38%): probabilities times past prior on the target's day divided
        by the training class shares (no post-cut labels beyond those visible to the rolling lookup)
    same rows under the official protocol: untuned LightGBM (src.final, blind memory) vs the plain lookup on test post
"""
import json
import sys
import time

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from src.baselines import K, codes, majority_backoff  # noqa: E402
from src.config import PROCESSED_DIR, RESULTS_DIR, to_json  # noqa: E402
from src.final import lookups  # noqa: E402
from src.label_delay import CUT, STORM_DAY, past_levels  # noqa: E402
from src.memory import incident_index  # noqa: E402
from src.memory_sets import all_links, build, load_inc, official_folds  # noqa: E402
from src.metrics import CLASSES, bootstrap_ci, macro_f1, paired_bootstrap  # noqa: E402
from src.models import feature_columns, file_tag, load_common, make_model  # noqa: E402

DELAYS = [0, 1, 3, 7]
FULL_DELAYS = [0, 7]
FSETS = ["base", "keys", "memory-fam:account,ip", "base+memory-fam:account,ip", "base+memory"]
MAIN = ("cut_oof", "base+memory")
N_BOOT = 1000
PRED_DIR = PROCESSED_DIR / "temporal"
TP = CLASSES.index("TruePositive")


def setup():
    sp, y, base_cols = load_common()
    _, sig = load_inc()
    fd = sp["first_day"].to_numpy()
    proper = (sp["fold_official"] >= 0).to_numpy()
    test = (sp["split"] == "test").to_numpy()
    post = fd >= CUT
    sets = {"train post": proper & post, "train post w/o Jun 13": proper & post & (fd != STORM_DAY),
            "test post": test & post, "test post w/o Jun 13": test & post & (fd != STORM_DAY)}
    return sp, y, base_cols, sig, sets, sets["train post"] | sets["test post"]


def per_class_f1(yt, p):
    out = {}
    for c, cname in enumerate(CLASSES):
        tp = ((p == c) & (yt == c)).sum()
        out[f"f1_{cname}"] = round(2 * tp / max((p == c).sum() + (yt == c).sum(), 1), 4)
    return out


def fresh(path, sources):
    """A cached table is reused only if it is newer than every source file."""
    return path.exists() and all(path.stat().st_mtime > s.stat().st_mtime for s in sources)


def fit_all():
    start = time.time()
    sp, y, base_cols, sig, sets, targets = setup()
    y0 = np.maximum(y, 0)
    fd, ld = sp["first_day"].to_numpy(), sp["last_day"].to_numpy()
    proper = (sp["fold_official"] >= 0).to_numpy()
    comp = sp["component_all"].to_numpy()
    org = codes(sp["OrgId"].to_numpy())
    keys = {"org": codes(sp["OrgId"].to_numpy()), "sig": codes(sig), "org_sig": codes(sp["OrgId"].to_numpy(), sig)}
    base = pd.read_parquet(PROCESSED_DIR / "features.parquet", columns=base_cols).astype("float32")
    links = None
    PRED_DIR.mkdir(exist_ok=True)
    np.save(PRED_DIR / "targets.npy", np.flatnonzero(targets))
    splits_file = PROCESSED_DIR / "splits.parquet"
    rows, info = [], {}
    for d in DELAYS:
        lv, prior = past_levels(keys, y0, proper, ld, fd, d, targets)
        look = majority_backoff(lv, prior)
        np.save(PRED_DIR / f"d{d}__lookup.npy", look[targets])
        np.save(PRED_DIR / f"d{d}__past_prior.npy", prior[targets].astype(np.float32))
        delay_path = PROCESSED_DIR / f"memory_delay{d}.parquet"
        if not fresh(delay_path, [splits_file]):
            links = links if links is not None else all_links(incident_index(), sig)
            build(sp, links, official_folds(sp), delay=d).reset_index(drop=True).to_parquet(delay_path, index=False)
        mem = pd.read_parquet(delay_path)
        tr = np.flatnonzero(proper & (ld + d < CUT))          # grades known at the cut
        shares = np.bincount(y[tr], minlength=K) / len(tr)
        info[f"d{d}"] = {"n_train": len(tr), "train_class_shares": np.round(shares, 4).tolist()}
        for es, m in sets.items():
            ci = bootstrap_ci(y[m], look[m], clusters=comp[m], n_boot=N_BOOT)
            rows.append({"delay": d, "eval": es, "model": "rolling lookup", "train_memory": "", "features": "",
                         "n": int(m.sum()), "macro_f1": round(macro_f1(y[m], look[m]), 4),
                         "ci": [round(ci["ci_low"], 4), round(ci["ci_high"], 4)], **per_class_f1(y[m], look[m])})
        cut_path = PROCESSED_DIR / f"memory_cut{d}.parquet"
        if not fresh(cut_path, [splits_file]):
            links = links if links is not None else all_links(incident_index(), sig)
            f = np.where(proper & (ld + d < CUT), sp["fold_official"].to_numpy(), -1)
            build(sp, links, f).reset_index(drop=True).to_parquet(cut_path, index=False)
        mem_cut = pd.read_parquet(cut_path)
        runs = ([(v, f) for v in ["past", "cut_oof"] for f in FSETS if not (v == "cut_oof" and f == "base")]
                if d in FULL_DELAYS else [MAIN])
        for train_mem, fset in runs:
            tmem = mem if train_mem == "past" else mem_cut
            cols = [c for c in feature_columns(fset, base_cols, list(mem.columns))
                    if c in base_cols or (c in tmem.columns and tmem.loc[tr, c].notna().any())]
            X = pd.concat([base, mem], axis=1)[cols].to_numpy(dtype=np.float32)
            Xt = X if train_mem == "past" else pd.concat([base, tmem], axis=1)[cols].to_numpy(dtype=np.float32)
            t = time.time()
            model = make_model("lgbm").fit(Xt[tr], y[tr])
            fit_s = round(time.time() - t, 1)
            proba = model.predict_proba(X[targets]).astype(np.float32)
            np.save(PRED_DIR / f"d{d}__{train_mem}__{file_tag(fset)}.npy", proba)
            pred = np.full(len(sp), -1)
            pred[targets] = proba.argmax(1)
            for es, m in sets.items():
                ci = bootstrap_ci(y[m], pred[m], clusters=comp[m], n_boot=N_BOOT)
                dc = paired_bootstrap(y[m], pred[m], look[m], clusters=comp[m], n_boot=N_BOOT)
                do = paired_bootstrap(y[m], pred[m], look[m], clusters=org[m], n_boot=N_BOOT)
                r = {"delay": d, "eval": es, "model": "lgbm", "train_memory": train_mem, "features": fset,
                     "n": int(m.sum()), "macro_f1": round(macro_f1(y[m], pred[m]), 4),
                     "ci": [round(ci["ci_low"], 4), round(ci["ci_high"], 4)],
                     "minus_lookup": round(dc["estimate"], 4),
                     "minus_lookup_ci_comp": [round(dc["ci_low"], 4), round(dc["ci_high"], 4)],
                     "minus_lookup_ci_org": [round(do["ci_low"], 4), round(do["ci_high"], 4)],
                     "n_features": len(cols), **per_class_f1(y[m], pred[m])}
                rows.append(r)
                print({k: v for k, v in r.items() if not k.startswith("f1_")}, flush=True)
            del X, Xt
    res = pd.DataFrame(rows)
    res.to_csv(RESULTS_DIR / "temporal_models.csv", index=False)
    out = {"delays": DELAYS, "first_post_day": CUT, "train_rows": "train-proper with last_day + d < first post day",
           "info": info, "table": rows, "seconds": round(time.time() - start, 1)}
    (RESULTS_DIR / "temporal_models.json").write_text(to_json(out, indent=1, default=float), encoding="utf-8")
    print(res[["delay", "eval", "model", "train_memory", "features", "macro_f1", "minus_lookup"]].to_string())


def recall_at_precision(yt, p_tp, precision):
    """TP recall when the incidents with the highest P(TP) are called TP, as many as keep precision >= target."""
    order = np.argsort(-p_tp, kind="stable")
    hit = (yt[order] == TP).cumsum()
    prec = hit / np.arange(1, len(order) + 1)
    ok = np.flatnonzero(prec >= precision)
    return round(float(hit[ok[-1]] / max((yt == TP).sum(), 1)), 4) if len(ok) else 0.0


def analyze():
    sp, y, _, sig, sets, targets = setup()
    t_idx = np.load(PRED_DIR / "targets.npy")
    assert (t_idx == np.flatnonzero(targets)).all()
    comp = sp["component_all"].to_numpy()
    org = codes(sp["OrgId"].to_numpy())
    fd = sp["first_day"].to_numpy()
    shares_all = json.loads((RESULTS_DIR / "temporal_models.json").read_text(encoding="utf-8"))["info"]
    out, day_rows = {"main_variant": list(MAIN), "delays": {}}, []
    for d in DELAYS:
        proba = np.full((len(sp), K), np.nan, np.float32)
        proba[t_idx] = np.load(PRED_DIR / f"d{d}__{MAIN[0]}__{file_tag(MAIN[1])}.npy")
        look = np.full(len(sp), -1)
        look[t_idx] = np.load(PRED_DIR / f"d{d}__lookup.npy")
        prior = np.full((len(sp), K), np.nan, np.float32)
        prior[t_idx] = np.load(PRED_DIR / f"d{d}__past_prior.npy")
        pred = np.where(np.isnan(proba[:, 0]), -1, np.nan_to_num(proba).argmax(1))
        shares = np.array(shares_all[f"d{d}"]["train_class_shares"])
        adj = np.nan_to_num(proba) * np.nan_to_num(prior) / shares
        pred_adj = np.where(np.isnan(proba[:, 0]), -1, adj.argmax(1))
        res = {}
        for es, m in sets.items():
            r = {"n": int(m.sum()), "lookup": round(macro_f1(y[m], look[m]), 4),
                 "model": round(macro_f1(y[m], pred[m]), 4),
                 "model_prior_corrected": round(macro_f1(y[m], pred_adj[m]), 4)}
            for name, p in [("model", pred), ("model_prior_corrected", pred_adj)]:
                dc = paired_bootstrap(y[m], p[m], look[m], clusters=comp[m], n_boot=N_BOOT)
                do = paired_bootstrap(y[m], p[m], look[m], clusters=org[m], n_boot=N_BOOT)
                r[f"{name}_minus_lookup"] = round(dc["estimate"], 4)
                r[f"{name}_minus_lookup_ci_comp"] = [round(dc["ci_low"], 4), round(dc["ci_high"], 4)]
                r[f"{name}_minus_lookup_ci_org"] = [round(do["ci_low"], 4), round(do["ci_high"], 4)]
            yl, ll = y[m], look[m]
            lp = ((ll == TP) & (yl == TP)).sum() / max((ll == TP).sum(), 1)
            lr = ((ll == TP) & (yl == TP)).sum() / max((yl == TP).sum(), 1)
            r["lookup_tp_precision"], r["lookup_tp_recall"] = round(float(lp), 4), round(float(lr), 4)
            r["model_tp_recall_at_lookup_precision"] = recall_at_precision(yl, proba[m, TP], lp)
            r["per_class_lookup"] = per_class_f1(yl, ll)
            r["per_class_model"] = per_class_f1(yl, pred[m])
            res[es] = r
        out["delays"][f"d{d}"] = res
        print(d, to_json(res["test post"]), flush=True)
        for es in ["train post", "test post"]:
            for day in sorted(np.unique(fd[sets[es]])):
                m = sets[es] & (fd == day)
                day_rows.append({"delay": d, "eval": es, "day": int(day),
                                 "date": str((pd.Timestamp("2024-06-01") + pd.Timedelta(days=int(day))).date()),
                                 "n": int(m.sum()), "lookup": round(macro_f1(y[m], look[m]), 4),
                                 "model": round(macro_f1(y[m], pred[m]), 4)})
    # the same test-post rows under the official protocol (src.final predictions, untuned LightGBM, blind memory)
    test = (sp["split"] == "test").to_numpy()
    off = np.full(len(sp), -1)
    off[test] = np.load(PROCESSED_DIR / "final" / "test__lgbm__blind.npy").argmax(1)
    look_plain, _ = lookups(sp, y, sig, test)
    m = sets["test post"]
    dc = paired_bootstrap(y[m], off[m], look_plain[m], clusters=comp[m], n_boot=N_BOOT)
    out["official_same_rows_test_post"] = {
        "model": round(macro_f1(y[m], off[m]), 4), "lookup_plain": round(macro_f1(y[m], look_plain[m]), 4),
        "minus_lookup": round(dc["estimate"], 4), "ci_comp": [round(dc["ci_low"], 4), round(dc["ci_high"], 4)]}
    print("official, same rows:", out["official_same_rows_test_post"])
    days = pd.DataFrame(day_rows)
    days.to_csv(RESULTS_DIR / "temporal_days.csv", index=False)
    (RESULTS_DIR / "temporal_analysis.json").write_text(to_json(out, indent=1, default=float), encoding="utf-8")
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), sharey=True)
    for ax, d in zip(axes, [0, 7]):
        t = days[(days["delay"] == d) & (days["eval"] == "test post")]
        ax.plot(t["date"].str[5:], t["lookup"], "o-", color="#888888", label="rolling lookup")
        ax.plot(t["date"].str[5:], t["model"], "o-", color="#2b6cb0", label="LightGBM + memory (fit at cut)")
        ax.set_title(f"test post, label delay {d} day(s)")
        ax.set_xlabel("first day of the incident (2024)")
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("macro-F1")
    axes[0].legend(loc="lower right", fontsize=8)
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "figures" / "temporal_days.png", dpi=130)


CAL_DAYS = 2           # calibration window: the last two pre-cut days (June 11-12)


def fit_calibration():
    """Temporal calibration slice for stage 3 (out-of-sample scores on the days before the cut).
    The main temporal model is fit at the cut on every pre-cut row, so it has no unseen pre-cut rows to calibrate on.
    Here the same recipe (MAIN: cut_oof training memory, LightGBM base+memory, d = 0 and 7) is fit CAL_DAYS days
    earlier, at day CUT - CAL_DAYS: training rows are train-proper incidents whose grade is known by then. The model
    scores (a) the calibration slice: train-proper incidents starting in the CAL_DAYS days before the cut, and (b)
    unchanged, the post-cut incidents of train and test - a SOC that calibrates on its last two days and then deploys.
    Scored rows get rolling past-only memory (memory_delay<d>), as in the main protocol. Test labels are never references
    or training rows; train post and test post are scored (docs/test_set_use.md row 8b).
    Label availability: a SOC deploying on the first post day knows a calibration incident's grade only if
    last_day + d < CUT. The deployable calibration slice is filtered by that rule (cal_rows_d<d>.npy). At d = 0 it
    keeps almost all of June 11-12; at d >= 3 it is EMPTY (no June 11-12 grade is known by June 13), so for d = 7 the
    unfiltered slice is scored only as a RETROSPECTIVE reference (labels a SOC would not yet have), never as a
    calibration set for a guarantee. The guarantee is stated for this calibration model with its own thresholds; the
    main cut model with these thresholds would be descriptive only.
    Output: data/processed/temporal/cal_targets.npy (scored rows), cal_d<d>__cut_oof__base+memory.npy,
    results/temporal_calibration.json (sizes, class shares, macro-F1 of the slices)."""
    start = time.time()
    sp, y, base_cols, sig, sets, _ = setup()
    fd, ld = sp["first_day"].to_numpy(), sp["last_day"].to_numpy()
    proper = (sp["fold_official"] >= 0).to_numpy()
    test = (sp["split"] == "test").to_numpy()
    cal_cut = CUT - CAL_DAYS
    cal = proper & (fd >= cal_cut) & (fd < CUT)
    targets = cal | sets["train post"] | sets["test post"]
    np.save(PRED_DIR / "cal_targets.npy", np.flatnonzero(targets))
    base = pd.read_parquet(PROCESSED_DIR / "features.parquet", columns=base_cols).astype("float32")
    links, out = None, {"cal_cut_day": cal_cut, "first_post_day": CUT, "delays": {}}
    for d in FULL_DELAYS:
        mem = pd.read_parquet(PROCESSED_DIR / f"memory_delay{d}.parquet")
        cut_path = PROCESSED_DIR / f"memory_cut{d}_at{cal_cut}.parquet"
        if not fresh(cut_path, [PROCESSED_DIR / "splits.parquet"]):
            links = links if links is not None else all_links(incident_index(), sig)
            f = np.where(proper & (ld + d < cal_cut), sp["fold_official"].to_numpy(), -1)
            build(sp, links, f).reset_index(drop=True).to_parquet(cut_path, index=False)
        mem_cut = pd.read_parquet(cut_path)
        tr = np.flatnonzero(proper & (ld + d < cal_cut))
        assert not np.isin(np.flatnonzero(cal), tr).any(), "calibration rows must not be training rows"
        cols = [c for c in feature_columns(MAIN[1], base_cols, list(mem.columns))
                if c in base_cols or (c in mem_cut.columns and mem_cut.loc[tr, c].notna().any())]
        Xt = pd.concat([base, mem_cut], axis=1)[cols].to_numpy(dtype=np.float32)
        X = pd.concat([base, mem], axis=1)[cols].to_numpy(dtype=np.float32)
        t = time.time()
        model = make_model("lgbm").fit(Xt[tr], y[tr])
        proba = model.predict_proba(X[targets]).astype(np.float32)
        np.save(PRED_DIR / f"cal_d{d}__{MAIN[0]}__{file_tag(MAIN[1])}.npy", proba)
        pred = np.full(len(sp), -1)
        pred[targets] = proba.argmax(1)
        known = cal & (ld + d < CUT)                      # grades a SOC has when it deploys on the first post day
        np.save(PRED_DIR / f"cal_rows_d{d}.npy", np.flatnonzero(known))
        res = {"n_train": len(tr), "fit_seconds": round(time.time() - t, 1),
               "calibration_deployable": bool(known.any()),
               "note": "deployable calibration slice" if known.any() else
                       "no calibration grade is known by the first post day: retrospective reference only"}
        slices = [("calibration, all June 11-12 (retrospective)", cal)]
        if known.any():
            slices.insert(0, ("calibration, grades known at deployment", known))
        for name, m in slices + [("train post", sets["train post"]), ("test post", sets["test post"])]:
            res[name] = {"n": int(m.sum()), "class_shares": np.round(np.bincount(y[m], minlength=K) / m.sum(), 4).tolist(),
                         "macro_f1": round(macro_f1(y[m], pred[m]), 4)}
        out["delays"][f"d{d}"] = res
        print(d, res, flush=True)
        del X, Xt
    out["seconds"] = round(time.time() - start, 1)
    (RESULTS_DIR / "temporal_calibration.json").write_text(to_json(out, indent=1), encoding="utf-8")


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "analyze":
        analyze()
    elif len(sys.argv) > 1 and sys.argv[1] == "calibration":
        fit_calibration()
    else:
        fit_all()
        analyze()
