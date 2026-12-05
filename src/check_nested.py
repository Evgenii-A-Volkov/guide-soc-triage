"""Nested cross-fitting check: does out-of-fold memory leak the evaluation fold's labels into CV scores?

Usage (from the repository root, after python -m src.memory_sets official):
    python -m src.check_nested [k]          # outer fold k (default 0)

Output: results/check_nested.json.

What it can and cannot say. The scored fold-k rows get the same features in both
arms (they see folds != k either way), so the whole difference comes from the training rows, and it mixes two
effects: (a) the leak - fold k's labels inside the training rows' features - and (b) a reference-count mismatch that
exists only in the nested arm (training rows see 3/5 of the references, scored rows 4/5; in the standard arm both
4/5). The difference is therefore an upper bound on (a) + (b), from one fold and one model seed. Nested memory is
used in CV because it reproduces the final pipeline's own mismatch (train rows see 4/5 of the references, test rows
5/5), not because the leak was shown to matter.

Why. The official memory table is out of fold: a train-proper row in fold j sees the labels of the other four
folds. In 5-fold CV of a model, the rows trained on (folds != k) therefore carry features computed from fold k's
labels, and the model is then scored on fold k. Whether that inflates the CV score is an empirical question.
Nested variant: memory recomputed with fold k apply-only (src.memory_sets.nested_official), so neither the
training rows nor the scored rows use fold k's labels - what a model scored on fresh data would face.

One LightGBM, fixed settings (no tuning here), trained on folds != k and scored on fold k with:
    base            label-free features only (features_schema.json model_features)
    base + memory   standard OOF memory table
    base + nested   nested memory table
plus the lookup's OOF score on fold k. Paired bootstrap of (standard - nested), clustered by alert component.
"""
import json
import sys
import time

import lightgbm as lgb
import numpy as np
import pandas as pd

from src.baselines import codes, level_counts, majority_backoff
from src.config import PROCESSED_DIR, RESULTS_DIR, SEED, to_json
from src.memory import incident_index
from src.memory_sets import all_links, load_inc, nested_official
from src.metrics import CLASSES, bootstrap_ci, macro_f1, paired_bootstrap

PARAMS = dict(objective="multiclass", n_estimators=400, learning_rate=0.05, num_leaves=127, min_child_samples=50,
              subsample=0.8, subsample_freq=1, colsample_bytree=0.5, reg_lambda=1.0, random_state=SEED,
              n_jobs=16, verbose=-1)


def fit_score(X, y, tr, ev):
    t = time.time()
    model = lgb.LGBMClassifier(**PARAMS).fit(X[tr], y[tr])
    proba = model.predict_proba(X[ev])
    return proba.argmax(1), proba, round(time.time() - t, 1)


def main():
    k = int(sys.argv[1]) if len(sys.argv) > 1 else 0
    start = time.time()
    sp, sig = load_inc()
    feats = json.loads((RESULTS_DIR / "features_schema.json").read_text(encoding="utf-8"))["model_features"]
    base = pd.read_parquet(PROCESSED_DIR / "features.parquet", columns=feats).astype("float32")
    mem = pd.read_parquet(PROCESSED_DIR / "memory_official.parquet")
    y = sp["y"].map({c: i for i, c in enumerate(CLASSES)}).fillna(-1).astype(int).to_numpy()
    fold = sp["fold_official"].to_numpy()
    tr, ev = (fold >= 0) & (fold != k), fold == k
    print("building nested memory ...", flush=True)
    nested = nested_official(sp, all_links(incident_index(), sig), k).reset_index(drop=True)
    print(f"nested memory {time.time() - start:.0f} s", flush=True)

    out = {"outer_fold": k, "n_train": int(tr.sum()), "n_eval": int(ev.sum()), "params": PARAMS, "results": {}}
    preds = {}
    for name, X in [("base", base), ("base + memory", pd.concat([base, mem], axis=1)),
                    ("base + nested", pd.concat([base, nested], axis=1))]:
        pred, proba, secs = fit_score(X.to_numpy(), y, tr, ev)
        preds[name] = pred
        ci = bootstrap_ci(y[ev], pred, clusters=sp["component_all"].to_numpy()[ev], n_boot=1000)
        out["results"][name] = {"macro_f1": round(macro_f1(y[ev], pred), 4), "ci": [round(ci["ci_low"], 4),
                                round(ci["ci_high"], 4)], "fit_seconds": secs}
        print(name, out["results"][name], flush=True)
    keys = {"org": codes(sp["OrgId"].to_numpy()), "sig": codes(sig), "org_sig": codes(sp["OrgId"].to_numpy(), sig)}
    lv = {n: level_counts(v, np.maximum(y, 0), fold >= 0, fold, np.zeros(len(y), bool)) for n, v in keys.items()}
    look = majority_backoff(lv, np.bincount(y[fold >= 0], minlength=len(CLASSES)) / (fold >= 0).sum())
    out["results"]["lookup OOF"] = {"macro_f1": round(macro_f1(y[ev], look[ev]), 4)}
    d = paired_bootstrap(y[ev], preds["base + memory"], preds["base + nested"],
                         clusters=sp["component_all"].to_numpy()[ev], n_boot=1000)
    out["standard_minus_nested"] = {kk: round(float(v), 4) if isinstance(v, (float, np.floating)) else v
                                    for kk, v in d.items()}
    # memory feature shift: how much more reference mass the standard table gives the training rows
    out["mean_m_orgsig_n_train_rows"] = {"standard": round(float(np.expm1(mem.loc[tr, "m_orgsig_n_log"]).mean()), 2),
                                         "nested": round(float(np.expm1(nested.loc[tr, "m_orgsig_n_log"]).mean()), 2)}
    out["seconds"] = round(time.time() - start, 1)
    (RESULTS_DIR / "check_nested.json").write_text(to_json(out, indent=1, default=float), encoding="utf-8")
    print(to_json(out, indent=1, default=float))


if __name__ == "__main__":
    main()
