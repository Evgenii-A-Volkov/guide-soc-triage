"""Reference-count mismatch check: does a model score differently when the scored rows' memory sees as many
references as its training rows' memory did?

Usage (from the repository root, after python -m src.memory_sets nested):
    python -m src.check_mismatch [feature_set ...]      # default: keys base+memory

Output: results/check_mismatch.json, data/processed/memory_matched<k>.parquet (fold-k rows only).

Why. In nested CV a training row (fold j != k) gets memory from three folds (not k, not j); a scored row (fold k)
gets memory from four (not k). Counts (n_log) are then ~4/3 larger at scoring time than in training. The final
pipeline has the same kind of shift (train rows 4/5 of the references, test rows 5/5). Two arms, same trained model:
    mismatched  scored rows with the standard nested features (four folds) - what src.models reports
    matched     each fold-k row gets memory from three folds: folds != k minus one fold j drawn at random per row
                (j != k), the same visibility its training rows had
The difference (matched - mismatched) on the same rows, paired bootstrap clustered by alert component, says whether
the count shift costs or helps. It is also a test of one explanation of "learned key-only model < hard lookup"
(open question in the model ladder). Model: LightGBM, the fixed settings of src.models.
"""
import json
import sys
import time

import numpy as np
import pandas as pd

from src.config import PROCESSED_DIR, RESULTS_DIR, SEED
from src.memory import incident_index
from src.memory_sets import all_links, build, load_inc, official_folds
from src.metrics import macro_f1, paired_bootstrap
from src.models import feature_columns, load_common, make_model


def matched_table(sp, links, k, rng):
    """Memory for fold-k rows, each seeing three folds (not k, not a random j)."""
    fold = official_folds(sp)
    rows = np.flatnonzero(fold == k)
    others = [j for j in sorted(set(fold) - {-1}) if j != k]
    pick = rng.choice(others, size=len(rows))
    out = None
    for j in others:
        f = fold.copy()
        f[(f == k) | (f == j)] = -1
        t = time.time()
        tab = build(sp, links, f).reset_index(drop=True)
        if out is None:
            out = pd.DataFrame(np.nan, index=rows, columns=tab.columns, dtype="float32")
        sel = rows[pick == j]
        out.loc[sel] = tab.loc[sel].to_numpy()
        print(f"fold {k}, drop {j}: {time.time() - t:.0f} s", flush=True)
    return out


def main():
    fsets = sys.argv[1:] or ["keys", "base+memory"]
    start = time.time()
    sp, sig = load_inc()
    links = all_links(incident_index(), sig)
    _, y, base_cols = load_common()
    fold = sp["fold_official"].to_numpy()
    proper = np.flatnonzero(fold >= 0)
    comp = sp["component_all"].to_numpy()
    base = pd.read_parquet(PROCESSED_DIR / "features.parquet", columns=base_cols).astype("float32")
    rng = np.random.default_rng(SEED)
    pred = {f: {"mismatched": np.full(len(sp), -1), "matched": np.full(len(sp), -1)} for f in fsets}
    n_log = {"train": [], "mismatched": [], "matched": []}
    for k in range(5):
        path = PROCESSED_DIR / f"memory_matched{k}.parquet"
        if path.exists():
            matched = pd.read_parquet(path)
            matched.index = matched.pop("row").to_numpy()
        else:
            matched = matched_table(sp, links, k, rng)
            matched.assign(row=matched.index).to_parquet(path, index=False)
        mem = pd.read_parquet(PROCESSED_DIR / f"memory_nested{k}.parquet")
        tr, ev = proper[fold[proper] != k], proper[fold[proper] == k]
        n_log["train"].append(float(mem.loc[tr, "m_orgsig_n_log"].mean()))
        n_log["mismatched"].append(float(mem.loc[ev, "m_orgsig_n_log"].mean()))
        n_log["matched"].append(float(matched.loc[ev, "m_orgsig_n_log"].mean()))
        mem_m = mem.copy()
        mem_m.loc[ev] = matched.loc[ev, mem.columns].to_numpy()
        for f in fsets:
            cols = [c for c in feature_columns(f, base_cols, list(mem.columns))
                    if c in base_cols or mem[c].notna().any()]
            X = pd.concat([base, mem], axis=1)[cols].to_numpy(dtype=np.float32)
            Xm = pd.concat([base, mem_m], axis=1)[cols].to_numpy(dtype=np.float32)
            model = make_model("lgbm").fit(X[tr], y[tr])
            pred[f]["mismatched"][ev] = model.predict_proba(X[ev]).argmax(1)
            pred[f]["matched"][ev] = model.predict_proba(Xm[ev]).argmax(1)
            print(k, f, {a: round(macro_f1(y[ev], p[ev]), 4) for a, p in pred[f].items()},
                  f"{time.time() - start:.0f} s", flush=True)
    out = {"mean_m_orgsig_n_log": {a: round(float(np.mean(v)), 3) for a, v in n_log.items()}, "results": {}}
    yp, cp = y[proper], comp[proper]
    for f in fsets:
        mm, ma = pred[f]["mismatched"][proper], pred[f]["matched"][proper]
        d = paired_bootstrap(yp, ma, mm, clusters=cp, n_boot=1000)
        out["results"][f] = {"mismatched": round(macro_f1(yp, mm), 4), "matched": round(macro_f1(yp, ma), 4),
                             "matched_minus_mismatched": round(d["estimate"], 4),
                             "ci": [round(d["ci_low"], 4), round(d["ci_high"], 4)]}
    out["seconds"] = round(time.time() - start, 1)
    (RESULTS_DIR / "check_mismatch.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
