"""Learned models fit on all of train-proper, scored on the calibration slice and (once) on the official test set.

Usage (from the repository root, after python -m src.memory_sets official and python -m src.tune):
    python -m src.final calib      # the check before test: calibration slice only
    python -m src.final test       # the official test set (pre-registered in the project log before the first run)
    python -m src.final extra      # post hoc (docs/stage5_test_column_design.md, ledger row 23): calibration and
                                   # test columns for lr, lr_l1, xgb, et, dt and the Isolation Forest row; not used
                                   # for any selection; results/final_extra.csv / .json

Output: results/final_<stage>.csv / .json, data/processed/final/<stage>__<model>__<arm>.npy (probabilities),
models/final_<model>.joblib (written by the calib stage; sizes in final_calib.json).

Models (feature set base + all memory, src.models settings): lgbm (untuned), lgbm_tuned (src.tune), rf.
Training rows: train-proper with the official out-of-fold memory table (each row sees the other four folds).
Memory arms for the scored rows (all train-proper labels are references in both):
    blind   references in the incident's own alert component removed (results/memory_official.parquet) - the
            primary arm; the model still meets component neighbours through identical incident features
    plain   all references (the information the official split allows); same arm as the lookup's plain score
Comparison rule (src.baselines docstring): model vs the lookup's PLAIN score on the same rows (paired bootstrap,
clusters = alert component, and organization); the blind lookup is shown for reference only.
Slices on test: all, shares_alert, duplicate, memory_free, unseen (OrgId, signature).
"""
import sys
import time

import joblib

import numpy as np
import pandas as pd

from src.baselines import codes, level_counts, majority_backoff
from src.config import MODELS_DIR, PROCESSED_DIR, RESULTS_DIR, SEED, to_json
from src.memory import incident_index
from src.memory_sets import all_links, build, load_inc, official_folds
from src.metrics import CLASSES, bootstrap_ci, macro_f1, paired_bootstrap
from src.models import feature_columns, load_common, make_model

MODELS = ["lgbm", "lgbm_tuned", "rf"]
FSET = "base+memory"
N_BOOT = 1000
OUT_DIR = PROCESSED_DIR / "final"


def lookups(sp, y, sig, apply_rows):
    """Lookup predictions for apply rows: plain and component-blind (src.baselines definitions)."""
    fold = sp["fold_official"].to_numpy()
    proper = fold >= 0
    keys = {"org": codes(sp["OrgId"].to_numpy()), "sig": codes(sig), "org_sig": codes(sp["OrgId"].to_numpy(), sig)}
    prior = np.bincount(y[proper], minlength=len(CLASSES)) / proper.sum()
    y0 = np.maximum(y, 0)
    plain = {k: level_counts(v, y0, proper, fold, apply_rows) for k, v in keys.items()}
    blind = {k: level_counts(v, y0, proper, fold, apply_rows, sp["component_all"].to_numpy()) for k, v in keys.items()}
    return majority_backoff(plain, prior), majority_backoff(blind, prior)


EXTRA_MODELS = ["lr", "lr_l1", "xgb", "et", "dt"]
L1_SAMPLE = 150000                                # as the CV row of lr_l1 (src.models --sample)


def main():
    stage = sys.argv[1]
    assert stage in ("calib", "test", "extra")
    if stage == "extra":
        rows = []
        for st in ["calib", "test"]:
            rows += run(st, EXTRA_MODELS, tag="extra")
        iforest = iforest_columns()
        out = {"note": "post hoc (docs/stage5_test_column_design.md, docs/test_set_use.md row 23); not used for "
                       "selection; registered stage-2 results are results/final_test.json", "feature_set": FSET,
               "l1_sample": L1_SAMPLE, "table": rows, "isolation_forest": iforest}
        pd.DataFrame(rows).to_csv(RESULTS_DIR / "final_extra.csv", index=False)
        (RESULTS_DIR / "final_extra.json").write_text(to_json(out, indent=1, default=float), encoding="utf-8")
        return
    rows = run(stage, MODELS)


def run(stage, models, tag=None):
    start = time.time()
    sp, y, base_cols = load_common()
    _, sig = load_inc()
    fold = sp["fold_official"].to_numpy()
    tr = np.flatnonzero(fold >= 0)
    target = (sp["calib"] if stage == "calib" else sp["split"] == "test").to_numpy()
    ev = np.flatnonzero(target)
    base = pd.read_parquet(PROCESSED_DIR / "features.parquet", columns=base_cols).astype("float32")
    mem_blind = pd.read_parquet(PROCESSED_DIR / "memory_official.parquet")
    plain_path = PROCESSED_DIR / "memory_official_plain.parquet"
    if not plain_path.exists():                 # apply rows with all references (no component blinding)
        build(sp, all_links(incident_index(), sig), official_folds(sp), blind=False).reset_index(drop=True) \
            .to_parquet(plain_path, index=False)
    mem_plain = pd.read_parquet(plain_path)
    assert np.allclose(mem_blind.loc[tr].fillna(-9).to_numpy(), mem_plain.loc[tr].fillna(-9).to_numpy())
    cols = [c for c in feature_columns(FSET, base_cols, list(mem_blind.columns))
            if c in base_cols or mem_blind.loc[tr, c].notna().any()]
    X = {"blind": pd.concat([base, mem_blind], axis=1)[cols].to_numpy(dtype=np.float32),
         "plain": pd.concat([base, mem_plain], axis=1)[cols].to_numpy(dtype=np.float32)}
    look_plain, look_blind = lookups(sp, y, sig, target)
    print(f"data ready {time.time() - start:.0f} s", flush=True)

    comp = sp["component_all"].to_numpy()
    org = codes(sp["OrgId"].to_numpy())
    slices = {"all": np.ones(len(sp), bool)}
    if stage == "test":
        slices.update({s: sp[s].to_numpy() for s in ["shares_alert", "duplicate", "memory_free"]})
        slices["unseen_org_sig"] = ~sp["seen_org_sig"].to_numpy()
    preds = {("lookup", "plain"): look_plain, ("lookup", "blind"): look_blind}
    fit_info, model_mb = {}, {}
    OUT_DIR.mkdir(exist_ok=True)
    for name in models:
        t = time.time()
        rows_fit = tr
        if name == "lr_l1":                     # its CV row is fitted on a sample per fold
            rows_fit = np.sort(np.random.default_rng(SEED).choice(tr, size=L1_SAMPLE, replace=False))
        model = make_model(name).fit(X["blind"][rows_fit], y[rows_fit])     # training rows identical in both tables
        fit_info[name] = round(time.time() - t, 1)
        if stage == "calib":                    # the same fit as in the test stage (same rows, settings, seed)
            mdir = MODELS_DIR if tag is None else PROCESSED_DIR / "final_models"     # extra: untracked, sizes only
            mdir.mkdir(exist_ok=True)
            path = mdir / f"final_{name}.joblib"
            joblib.dump(model, path, compress=3)
            model_mb[name] = round(path.stat().st_size / 2**20, 1)
        for arm in ["blind", "plain"]:
            proba = np.full((len(sp), len(CLASSES)), np.nan, dtype=np.float32)
            proba[ev] = model.predict_proba(X[arm][ev])
            np.save(OUT_DIR / f"{stage}__{name}__{arm}.npy", proba[ev])
            preds[(name, arm)] = np.where(np.isnan(proba[:, 0]), -1, np.nan_to_num(proba).argmax(1))
        print(name, f"fit {fit_info[name]} s", flush=True)

    rows = []
    for sl, sm in slices.items():
        m = target & sm
        for (name, arm), p in preds.items():
            r = {"stage": stage, "slice": sl, "model": name, "memory": arm, "n": int(m.sum()),
                 "macro_f1": round(macro_f1(y[m], p[m]), 4)}
            ci = bootstrap_ci(y[m], p[m], clusters=comp[m], n_boot=N_BOOT)
            r["ci"] = [round(ci["ci_low"], 4), round(ci["ci_high"], 4)]
            for c, cname in enumerate(CLASSES):
                tp = ((p[m] == c) & (y[m] == c)).sum()
                r[f"f1_{cname}"] = round(2 * tp / max((p[m] == c).sum() + (y[m] == c).sum(), 1), 4)
            if name != "lookup":
                for ref_name, ref in [("plain", look_plain), ("blind", look_blind)]:
                    for cl_name, cl in [("comp", comp), ("org", org)]:
                        if ref_name == "blind" and cl_name == "org":
                            continue
                        d = paired_bootstrap(y[m], p[m], ref[m], clusters=cl[m], n_boot=N_BOOT)
                        r[f"minus_lookup_{ref_name}"] = round(d["estimate"], 4)
                        r[f"minus_lookup_{ref_name}_ci_{cl_name}"] = [round(d["ci_low"], 4), round(d["ci_high"], 4)]
            rows.append(r)
            print({k: v for k, v in r.items() if not k.startswith("f1_")}, flush=True)
    if tag == "extra":
        for r in rows:
            r["kind"] = "post hoc (ledger row 23), not used for selection"
            if r["model"] in model_mb:
                r["model_file_mb"] = model_mb[r["model"]]
        return rows
    res = pd.DataFrame(rows)
    res.to_csv(RESULTS_DIR / f"final_{stage}.csv", index=False)
    out = {"stage": stage, "feature_set": FSET, "n_features": len(cols), "n_train": len(tr), "fit_seconds": fit_info,
           "model_file_mb": model_mb,
           "comparison_rule": "model vs lookup PLAIN on the same rows; blind lookup for reference",
           "table": rows, "seconds": round(time.time() - start, 1)}
    (RESULTS_DIR / f"final_{stage}.json").write_text(to_json(out, indent=1, default=float), encoding="utf-8")
    print(res[["slice", "model", "memory", "n", "macro_f1"] +
              [c for c in res.columns if c.startswith("minus")]].to_string())
    return rows


def iforest_columns():
    """The Isolation Forest row of src.models.run_iforest refitted on all non-TP train-proper incidents (official
    out-of-fold memory), scored on the calibration slice and the test (blind memory): TP-vs-rest ROC-AUC, next to the
    tuned LightGBM's saved P(TP) on the same rows."""
    from sklearn.ensemble import IsolationForest
    from sklearn.impute import SimpleImputer
    from sklearn.metrics import roc_auc_score
    from src.models import model_size_mb
    sp, y, base_cols = load_common()
    fold = sp["fold_official"].to_numpy()
    tr_all = np.flatnonzero(fold >= 0)
    tp = CLASSES.index("TruePositive")
    base = pd.read_parquet(PROCESSED_DIR / "features.parquet", columns=base_cols).astype("float32")
    mem = pd.read_parquet(PROCESSED_DIR / "memory_official.parquet")
    cols = [c for c in feature_columns(FSET, base_cols, list(mem.columns))
            if c in base_cols or mem.loc[tr_all, c].notna().any()]
    X = pd.concat([base, mem], axis=1)[cols].to_numpy(dtype=np.float32)
    tr = tr_all[y[tr_all] != tp]
    imp = SimpleImputer(strategy="median").fit(X[tr])
    model = IsolationForest(n_estimators=300, random_state=SEED, n_jobs=16).fit(imp.transform(X[tr]))
    out = {"n_train_non_tp": int(len(tr)), "size_mb": round(model_size_mb(model), 1),
           "kind": "post hoc (ledger row 23), not used for selection"}
    for st, mask in [("calib", sp["calib"].to_numpy()), ("test", (sp["split"] == "test").to_numpy())]:
        ev = np.flatnonzero(mask)
        score = -model.score_samples(imp.transform(X[ev]))
        ref = np.load(OUT_DIR / f"{st}__lgbm_tuned__blind.npy")[:, tp]
        out[st] = {"n": int(len(ev)), "tp_auc_iforest": round(float(roc_auc_score(y[ev] == tp, score)), 4),
                   "tp_auc_lgbm_tuned_blind": round(float(roc_auc_score(y[ev] == tp, ref)), 4)}
        print("iforest", st, out[st], flush=True)
    return out


if __name__ == "__main__":
    main()
