"""Temporal protocol for learned models: a model trained at the cut, memory that only knows past labels.

Usage (from the repository root, after python -m src.memory_sets delay <d> for each d in DELAYS):
    python -m src.temporal

Output: results/temporal_models.csv / .json.

Setting (what a SOC could deploy). The model is fit once at the cut (end of June 12) on train-proper incidents whose
grade is known by then (last_day + d < first post day), with past-only memory features (label delay d, src.memory
delay mode: a reference is visible iff its last_day + d < the target's first_day). It is then applied, unchanged, to
incidents that start June 13-17; their memory keeps rolling (it sees every train-proper label that is d days old by
the incident's first day, including post-cut ones). Calibration and test labels are never references.
Baseline: the rolling lookup with the same visibility (src.label_delay.past_levels, ref = train-proper).
Evaluation sets as in src.label_delay: train post, train post without June 13 (storm day), test post. Paired
bootstrap, clusters = alert component (and organization). The official-protocol numbers are the upper reference.
Feature sets (src.models.feature_columns): base, keys, memory-fam:account,ip, base+memory. LightGBM, untuned settings.
Training-row memory, two variants (scored rows always get rolling past-only memory):
    past      each training row's memory as it was at its own first day (labels d days older) - for d = 7 the
              training rows are June 1-4 and their memory is nearly empty, so the model hardly learns to use it
    cut_oof   each training row's memory from all references whose grade is known at the cut, cross-fitted over the
              official component folds (the row's own fold excluded) - what a SOC retraining at the cut can compute;
              m_hist_log is not defined here and is dropped in this variant
Output files: data/processed/memory_cut<d>.parquet (the cut_oof tables).
"""
import json
import time

import numpy as np
import pandas as pd

from src.baselines import K, codes, majority_backoff
from src.config import PROCESSED_DIR, RESULTS_DIR
from src.label_delay import CUT, STORM_DAY, past_levels
from src.memory import incident_index
from src.memory_sets import all_links, build, load_inc
from src.metrics import CLASSES, bootstrap_ci, macro_f1, paired_bootstrap
from src.models import feature_columns, load_common, make_model

DELAYS = [0, 7]
FSETS = ["base", "keys", "memory-fam:account,ip", "base+memory"]
N_BOOT = 1000


def main():
    start = time.time()
    sp, y, base_cols = load_common()
    _, sig = load_inc()
    y0 = np.maximum(y, 0)
    fd, ld = sp["first_day"].to_numpy(), sp["last_day"].to_numpy()
    proper = (sp["fold_official"] >= 0).to_numpy()
    test = (sp["split"] == "test").to_numpy()
    post = fd >= CUT
    comp = sp["component_all"].to_numpy()
    org = codes(sp["OrgId"].to_numpy())
    keys = {"org": codes(sp["OrgId"].to_numpy()), "sig": codes(sig), "org_sig": codes(sp["OrgId"].to_numpy(), sig)}
    sets = {"train post": proper & post, "train post w/o Jun 13": proper & post & (fd != STORM_DAY),
            "test post": test & post}
    targets = sets["train post"] | sets["test post"]
    base = pd.read_parquet(PROCESSED_DIR / "features.parquet", columns=base_cols).astype("float32")
    rows, info = [], {}
    for d in DELAYS:
        lv, prior = past_levels(keys, y0, proper, ld, fd, d, targets)
        look = majority_backoff(lv, prior)
        mem = pd.read_parquet(PROCESSED_DIR / f"memory_delay{d}.parquet")
        tr = np.flatnonzero(proper & (ld + d < CUT))          # grades known at the cut
        info[f"d{d}"] = {"n_train": len(tr), "train_class_shares": np.round(np.bincount(y[tr], minlength=K) /
                                                                              len(tr), 4).tolist()}
        for es, m in sets.items():
            ci = bootstrap_ci(y[m], look[m], clusters=comp[m], n_boot=N_BOOT)
            rows.append({"delay": d, "eval": es, "model": "rolling lookup", "features": "", "n": int(m.sum()),
                         "macro_f1": round(macro_f1(y[m], look[m]), 4), "ci": [round(ci["ci_low"], 4),
                                                                               round(ci["ci_high"], 4)]})
        cut_path = PROCESSED_DIR / f"memory_cut{d}.parquet"
        if not cut_path.exists():
            f = np.where(proper & (ld + d < CUT), sp["fold_official"].to_numpy(), -1)
            build(sp, all_links(incident_index(), sig), f).reset_index(drop=True).to_parquet(cut_path, index=False)
        mem_cut = pd.read_parquet(cut_path)
        for train_mem, fset in [(v, f) for v in ["past", "cut_oof"] for f in FSETS]:
            if train_mem == "cut_oof" and fset == "base":
                continue                                   # no memory: identical to the past variant
            tmem = mem if train_mem == "past" else mem_cut
            cols = [c for c in feature_columns(fset, base_cols, list(mem.columns))
                    if (c in base_cols or mem.loc[tr, c].notna().any()) and (c in base_cols or c in tmem.columns)]
            X = pd.concat([base, mem], axis=1)[cols].to_numpy(dtype=np.float32)
            Xt = X if train_mem == "past" else pd.concat([base, tmem], axis=1)[cols].to_numpy(dtype=np.float32)
            t = time.time()
            model = make_model("lgbm").fit(Xt[tr], y[tr])
            fit_s = round(time.time() - t, 1)
            pred = np.full(len(sp), -1)
            pred[targets] = model.predict_proba(X[targets]).argmax(1)
            for es, m in sets.items():
                ci = bootstrap_ci(y[m], pred[m], clusters=comp[m], n_boot=N_BOOT)
                dc = paired_bootstrap(y[m], pred[m], look[m], clusters=comp[m], n_boot=N_BOOT)
                do = paired_bootstrap(y[m], pred[m], look[m], clusters=org[m], n_boot=N_BOOT)
                r = {"delay": d, "eval": es, "model": "lgbm", "train_memory": train_mem, "features": fset,
                     "n": int(m.sum()),
                     "macro_f1": round(macro_f1(y[m], pred[m]), 4), "ci": [round(ci["ci_low"], 4),
                                                                          round(ci["ci_high"], 4)],
                     "minus_lookup": round(dc["estimate"], 4),
                     "minus_lookup_ci_comp": [round(dc["ci_low"], 4), round(dc["ci_high"], 4)],
                     "minus_lookup_ci_org": [round(do["ci_low"], 4), round(do["ci_high"], 4)],
                     "n_features": len(cols), "fit_seconds": fit_s}
                for c, cname in enumerate(CLASSES):
                    tp = ((pred[m] == c) & (y[m] == c)).sum()
                    r[f"f1_{cname}"] = round(2 * tp / max((pred[m] == c).sum() + (y[m] == c).sum(), 1), 4)
                rows.append(r)
                print({k: v for k, v in r.items() if not k.startswith("f1_")}, flush=True)
            del X, Xt
    res = pd.DataFrame(rows)
    res.to_csv(RESULTS_DIR / "temporal_models.csv", index=False)
    out = {"delays": DELAYS, "first_post_day": CUT, "train_rows": "train-proper with last_day + d < first post day",
           "info": info, "table": rows, "seconds": round(time.time() - start, 1)}
    (RESULTS_DIR / "temporal_models.json").write_text(json.dumps(out, indent=1, default=float), encoding="utf-8")
    print(res[["delay", "eval", "model", "train_memory", "features", "macro_f1", "minus_lookup"]].to_string())


if __name__ == "__main__":
    main()
