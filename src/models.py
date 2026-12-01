"""Learned models on the official protocol: nested cross-validated out-of-fold predictions and their comparison
with the lookup.

Usage (from the repository root, after python -m src.memory_sets nested):
    python -m src.models cv <model> <feature_set> [--sample N] [--protocol org[_s<seed>]]
                                                                  # 5-fold nested CV -> OOF probabilities
    python -m src.models summary                                  # table of every CV run vs the lookup

Models (fixed settings here; tuning is a separate step that reports its own search)
    lgbm   LightGBM multiclass, 400 trees, learning rate 0.05, 127 leaves (src.check_nested settings)
    rf     random forest, 300 trees, min 5 rows per leaf, sqrt features, half-size bootstrap samples
    xgb    XGBoost multiclass (hist), 400 trees, learning rate 0.05, depth 8, row / column subsampling 0.8 / 0.5,
           L2 1; untuned, one row on the official protocol (comparable with lgbm at similar capacity)
    lr     multinomial logistic regression (L2, C = 1) on log1p counts, median imputation + missing flags, scaling
Class weighting: none; decision: argmax of the probabilities (the lookup is a hard rule).
Feature sets (the ladder that explains a margin over the lookup)
    keys          memory of the lookup's own keys only: m_orgsig + m_detset (a smoothed, learned lookup)
    memory        every memory block (keys + entity families within and across orgs)
    base          label-free incident features only (no ids, no memory): what published models see
    base+keys     base + keys
    base+memory   everything
    keys+fam:<f>  keys + entity family f (memory.FAMILIES; comma-separated for several): which family adds what
    memory-fam:<f> every memory block except family f (drop-one): what is lost without it
    memory-agg:<a> memory without the per-key aggregates a (max, min, mean) of the TP / FP rates
    memory-xorg:<f> memory without cross-org memory of families f (what a counting rule over the same families has)
    base+memory-fam:<f>  the same with the incident content (base) kept
Nested CV: fold k is scored by a model trained on folds != k whose memory features come from
data/processed/memory_nested<k>.parquet (fold k labels never used, not even inside training features).
Folds = fold_official (alert components over train + test).
Organization protocol (--protocol org, org_s1, org_s2): folds = fold_org[_s<seed>] (shuffled GroupKFold over OrgId),
memory from memory_orgnested<k>[_s<seed>].parquet (src.memory_sets org_nested): every memory input comes from other
organizations, for training and held-out rows alike. Output goes to models_cv_<protocol>.csv and oof_<protocol>/;
src.org_protocol compares these runs with the org-free rules.

Output: results/models_cv.csv (model x feature set x fold: macro-F1, log-loss, fit time), data/processed/oof/
<model>__<feature_set>.npy (OOF probabilities for train-proper rows in iid order; the CV table also records the
size of each fitted model, pickled, in MB), results/models_summary.csv/.json:
pooled OOF macro-F1 with CI and fold mean +- std, and the paired difference vs the lookup's OOF on the same
incidents, clustered by alert component and by organization (comparison rule, PLAN v3: CV OOF vs lookup OOF).
"""
import json
import sys
import time

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

from src.baselines import codes, level_counts, majority_backoff
from src.config import PROCESSED_DIR, RESULTS_DIR, SEED
from src.metrics import CLASSES, bootstrap_ci, log_loss, macro_f1, model_size_mb, paired_bootstrap

K = len(CLASSES)
OOF_DIR = PROCESSED_DIR / "oof"
N_BOOT = 1000


def signed_log1p(x):
    return np.sign(x) * np.log1p(np.abs(x))


def make_model(name):
    if name == "lgbm":
        return lgb.LGBMClassifier(objective="multiclass", n_estimators=400, learning_rate=0.05, num_leaves=127,
                                  min_child_samples=50, subsample=0.8, subsample_freq=1, colsample_bytree=0.5,
                                  reg_lambda=1.0, random_state=SEED, n_jobs=16, verbose=-1)
    if name == "lgbm_tuned":                 # settings chosen by src.tune (results/tune_lgbm.json)
        tuned = json.loads((RESULTS_DIR / "tune_lgbm.json").read_text(encoding="utf-8"))
        return lgb.LGBMClassifier(**tuned["fixed"], **tuned["best_params"])
    if name == "xgb":
        import xgboost as xgb
        return xgb.XGBClassifier(objective="multi:softprob", n_estimators=400, learning_rate=0.05, max_depth=8,
                                 min_child_weight=5, subsample=0.8, colsample_bytree=0.5, reg_lambda=1.0,
                                 tree_method="hist", random_state=SEED, n_jobs=16)
    if name == "rf":
        return RandomForestClassifier(n_estimators=300, min_samples_leaf=5, max_features="sqrt", max_samples=0.5,
                                      n_jobs=16, random_state=SEED)
    if name == "lr":
        return make_pipeline(FunctionTransformer(signed_log1p), SimpleImputer(strategy="median", add_indicator=True),
                             StandardScaler(), LogisticRegression(C=1.0, max_iter=300, random_state=SEED))
    raise ValueError(name)


def feature_columns(fset, base_cols, mem_cols):
    keys = [c for c in mem_cols if c.startswith(("m_orgsig_", "m_detset_"))]
    if fset.startswith("memory-agg:"):            # drop per-key aggregates, e.g. memory-agg:max,min
        aggs = tuple(f"_{r}_{a}" for a in fset.split(":", 1)[1].split(",") for r in ("tp", "fp"))
        return [c for c in mem_cols if not c.endswith(aggs)]
    if fset.startswith("memory-xorg:"):           # drop cross-org memory of the listed families
        fams = tuple(f"m_xorg_{f}_" for f in fset.split(":", 1)[1].split(","))
        return [c for c in mem_cols if not c.startswith(fams)]
    if fset.startswith(("keys+fam:", "memory-fam:", "base+memory-fam:")):   # add / drop entity families
        fams = fset.split(":", 1)[1].split(",")
        fam_cols = [c for c in mem_cols if any(c.startswith((f"m_ent_{f}_", f"m_xorg_{f}_")) for f in fams)]
        if fset.startswith("keys+"):
            return keys + fam_cols
        rest = [c for c in mem_cols if c not in fam_cols]
        return base_cols + rest if fset.startswith("base+") else rest
    return {"keys": keys, "memory": mem_cols, "base": base_cols, "base+keys": base_cols + keys,
            "base+memory": base_cols + mem_cols}[fset]


def file_tag(fset):
    """Feature-set name as a file name: ':' would make an NTFS alternate data stream on Windows, ',' is avoided too."""
    return fset.replace(":", "-").replace(",", "~")


def fset_from_tag(tag):
    return tag.replace("fam-", "fam:").replace("agg-", "agg:").replace("xorg-", "xorg:").replace("~", ",")


def load_common():
    sp = pd.read_parquet(PROCESSED_DIR / "splits.parquet")
    y = sp["y"].map({c: i for i, c in enumerate(CLASSES)}).fillna(-1).astype(int).to_numpy()
    base_cols = json.loads((RESULTS_DIR / "features_schema.json").read_text(encoding="utf-8"))["model_features"]
    return sp, y, base_cols


def protocol_paths(protocol):
    """(fold column, memory table of outer fold k, OOF directory, CV table) of a protocol."""
    if protocol == "official":
        return ("fold_official", lambda k: PROCESSED_DIR / f"memory_nested{k}.parquet", OOF_DIR,
                RESULTS_DIR / "models_cv.csv")
    seed = 0 if protocol == "org" else int(protocol.removeprefix("org_s"))
    suffix = "" if seed == 0 else f"_s{seed}"
    return (f"fold_org{suffix}", lambda k: PROCESSED_DIR / f"memory_orgnested{k}{suffix}.parquet",
            PROCESSED_DIR / f"oof_{protocol}", RESULTS_DIR / f"models_cv_{protocol}.csv")


def run_cv(model_name, fset, sample=None, protocol="official"):
    start = time.time()
    sp, y, base_cols = load_common()
    fold_col, mem_path, oof_dir, cv_path = protocol_paths(protocol)
    fold = sp[fold_col].to_numpy()
    proper = np.flatnonzero(fold >= 0)
    base = pd.read_parquet(PROCESSED_DIR / "features.parquet", columns=base_cols).astype("float32")
    oof = np.full((len(sp), K), np.nan)
    rows = []
    rng = np.random.default_rng(SEED)
    for k in range(5):
        mem = pd.read_parquet(mem_path(k))
        # cross-org mail memory never hits (addresses do not recur across orgs): its tp/fp columns are all
        # missing; drop such columns so every model sees the same inputs
        cols = [c for c in feature_columns(fset, base_cols, list(mem.columns))
                if c in base_cols or mem[c].notna().any()]
        X = pd.concat([base, mem], axis=1)[cols].to_numpy(dtype=np.float32)
        tr = proper[fold[proper] != k]
        if sample:
            tr = np.sort(rng.choice(tr, size=min(sample, len(tr)), replace=False))
        ev = proper[fold[proper] == k]
        t = time.time()
        model = make_model(model_name).fit(X[tr], y[tr])
        fit_s = time.time() - t
        oof[ev] = model.predict_proba(X[ev])
        rows.append({"protocol": protocol, "model": model_name, "features": fset, "fold": k, "n_train": len(tr), "n_features": len(cols),
                     "macro_f1": round(macro_f1(y[ev], oof[ev].argmax(1)), 4),
                     "log_loss": round(log_loss(y[ev], oof[ev]), 4), "fit_seconds": round(fit_s, 1),
                     "size_mb": round(model_size_mb(model), 1),
                     "sample": sample})
        print(rows[-1], flush=True)
        del X, mem
    oof_dir.mkdir(exist_ok=True)
    tag = f"{model_name}__{file_tag(fset)}" + (f"__s{sample}" if sample else "")
    np.save(oof_dir / f"{tag}.npy", oof[proper].astype(np.float32))
    path = cv_path
    old = pd.read_csv(path) if path.exists() else pd.DataFrame()
    if len(old):
        old = old[~((old["model"] == model_name) & (old["features"] == fset) &
                    (old["sample"].fillna(0) == (sample or 0)))]
    pd.concat([old, pd.DataFrame(rows)]).to_csv(path, index=False)
    print(f"{tag}: {time.time() - start:.0f} s")


def lookup_oof(sp, y):
    sig = pd.read_parquet(PROCESSED_DIR / "features.parquet", columns=["signature"])["signature"].to_numpy()
    fold = sp["fold_official"].to_numpy()
    keys = {"org": codes(sp["OrgId"].to_numpy()), "sig": codes(sig), "org_sig": codes(sp["OrgId"].to_numpy(), sig)}
    lv = {n: level_counts(v, np.maximum(y, 0), fold >= 0, fold, np.zeros(len(y), bool)) for n, v in keys.items()}
    return majority_backoff(lv, np.bincount(y[fold >= 0], minlength=K) / (fold >= 0).sum())


def summary():
    sp, y, _ = load_common()
    fold = sp["fold_official"].to_numpy()
    proper = np.flatnonzero(fold >= 0)
    yp, fp = y[proper], fold[proper]
    comp = sp["component_all"].to_numpy()[proper]
    org = codes(sp["OrgId"].to_numpy())[proper]
    look = lookup_oof(sp, y)[proper]
    cv = pd.read_csv(RESULTS_DIR / "models_cv.csv")
    rows = [{"model": "lookup", "features": "(org, signature) backoff", "oof_macro_f1": round(macro_f1(yp, look), 4),
             **{f"fold{k}": round(macro_f1(yp[fp == k], look[fp == k]), 4) for k in range(5)}}]
    for f in sorted(OOF_DIR.glob("*.npy")):
        proba = np.load(f)
        pred = proba.argmax(1)
        parts = f.stem.split("__")
        parts[1] = fset_from_tag(parts[1])
        ci = bootstrap_ci(yp, pred, clusters=comp, n_boot=N_BOOT)
        r = {"model": parts[0], "features": parts[1], "sample": parts[2] if len(parts) > 2 else "",
             "oof_macro_f1": round(macro_f1(yp, pred), 4), "ci_low": round(ci["ci_low"], 4),
             "ci_high": round(ci["ci_high"], 4), "oof_log_loss": round(log_loss(yp, proba), 4)}
        per = [macro_f1(yp[fp == k], pred[fp == k]) for k in range(5)]
        r.update({f"fold{k}": round(v, 4) for k, v in enumerate(per)})
        r["fold_mean"], r["fold_std"] = round(float(np.mean(per)), 4), round(float(np.std(per, ddof=1)), 4)
        for cl_name, cl in [("comp", comp), ("org", org)]:
            d = paired_bootstrap(yp, pred, look, clusters=cl, n_boot=N_BOOT)
            r[f"minus_lookup"] = round(d["estimate"], 4)
            r[f"minus_lookup_ci_{cl_name}"] = [round(d["ci_low"], 4), round(d["ci_high"], 4)]
        fit = cv[(cv["model"] == parts[0]) & (cv["features"] == parts[1])]["fit_seconds"].sum()
        r["fit_seconds_total"] = round(float(fit), 1)
        rows.append(r)
        print(r, flush=True)
    res = pd.DataFrame(rows)
    res.to_csv(RESULTS_DIR / "models_summary.csv", index=False)
    (RESULTS_DIR / "models_summary.json").write_text(res.to_json(orient="records", indent=1), encoding="utf-8")
    print(res.drop(columns=[c for c in res.columns if c.startswith("fold") and c[-1].isdigit()]).to_string())


if __name__ == "__main__":
    if sys.argv[1] == "cv":
        s = int(sys.argv[sys.argv.index("--sample") + 1]) if "--sample" in sys.argv else None
        prot = sys.argv[sys.argv.index("--protocol") + 1] if "--protocol" in sys.argv else "official"
        run_cv(sys.argv[2], sys.argv[3], s, prot)
    elif sys.argv[1] == "summary":
        summary()
    else:
        raise ValueError(sys.argv[1])
