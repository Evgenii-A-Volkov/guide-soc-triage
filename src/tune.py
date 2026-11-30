"""Hyperparameter search for LightGBM on the official protocol (Optuna, TPE sampler).

Usage (from the repository root, after python -m src.memory_sets nested):
    python -m src.tune [n_trials]          # default 25
    python -m src.models cv lgbm_tuned base+memory     # then the 5-fold CV of the chosen settings

Output: results/tune_lgbm.json (search space, sampler seed, every trial, chosen settings).

Selection without touching the reported folds: each trial is trained on folds != k and scored on fold k for
k in SEARCH_FOLDS (0 and 1) with nested memory, objective = mean macro-F1 of those two folds. Folds 2-4 are never
seen by the search, so the tuned-minus-untuned difference on folds 2-4 is an honest estimate of what tuning buys; the
5-fold OOF of the tuned model is optimistic by the selection on folds 0-1 and is reported as such. The tuned model is
then checked on the calibration slice before the official test (src.final).
Feature set: base + all memory (the best untuned rung). Decision: argmax.
"""
import json
import sys
import time

import lightgbm as lgb
import numpy as np
import optuna
import pandas as pd

from src.config import PROCESSED_DIR, RESULTS_DIR, SEED
from src.metrics import macro_f1
from src.models import feature_columns, load_common

SEARCH_FOLDS = [0, 1]
FSET = "base+memory"


def space(trial):
    return {"n_estimators": trial.suggest_int("n_estimators", 200, 1200, step=100),
            "learning_rate": trial.suggest_float("learning_rate", 0.02, 0.15, log=True),
            "num_leaves": trial.suggest_int("num_leaves", 31, 511, log=True),
            "min_child_samples": trial.suggest_int("min_child_samples", 10, 400, log=True),
            "subsample": trial.suggest_float("subsample", 0.5, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.2, 0.9),
            "reg_lambda": trial.suggest_float("reg_lambda", 1e-3, 30, log=True)}


def fixed():
    return dict(objective="multiclass", subsample_freq=1, random_state=SEED, n_jobs=16, verbose=-1)


def main():
    n_trials = int(sys.argv[1]) if len(sys.argv) > 1 else 25
    start = time.time()
    sp, y, base_cols = load_common()
    fold = sp["fold_official"].to_numpy()
    proper = np.flatnonzero(fold >= 0)
    base = pd.read_parquet(PROCESSED_DIR / "features.parquet", columns=base_cols).astype("float32")
    data = {}
    for k in SEARCH_FOLDS:
        mem = pd.read_parquet(PROCESSED_DIR / f"memory_nested{k}.parquet")
        cols = [c for c in feature_columns(FSET, base_cols, list(mem.columns))
                if c in base_cols or mem[c].notna().any()]
        X = pd.concat([base, mem], axis=1)[cols].to_numpy(dtype=np.float32)
        tr, ev = proper[fold[proper] != k], proper[fold[proper] == k]
        data[k] = (X[tr], y[tr], X[ev], y[ev])
        del X, mem

    def objective(trial):
        params = {**fixed(), **space(trial)}
        scores = []
        for k, (Xtr, ytr, Xev, yev) in data.items():
            model = lgb.LGBMClassifier(**params).fit(Xtr, ytr)
            scores.append(macro_f1(yev, model.predict_proba(Xev).argmax(1)))
            trial.set_user_attr(f"fold{k}", round(scores[-1], 4))
        print(trial.number, round(float(np.mean(scores)), 4), trial.params, f"{time.time() - start:.0f} s", flush=True)
        return float(np.mean(scores))

    study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=SEED))
    # the untuned settings of src.models as the first trial, so the search can only match or beat them
    study.enqueue_trial({"n_estimators": 400, "learning_rate": 0.05, "num_leaves": 127, "min_child_samples": 50,
                         "subsample": 0.8, "colsample_bytree": 0.5, "reg_lambda": 1.0})
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    study.optimize(objective, n_trials=n_trials)
    out = {"feature_set": FSET, "search_folds": SEARCH_FOLDS, "n_trials": n_trials, "sampler": "TPE",
           "sampler_seed": SEED, "objective": "mean macro-F1 over search folds (nested memory)",
           "fixed": fixed(), "best_params": study.best_params, "best_value": round(study.best_value, 4),
           "untuned_value": round(study.trials[0].value, 4),
           "trials": [{"number": t.number, "value": round(t.value, 4), "params": t.params, **t.user_attrs}
                      for t in study.trials],
           "seconds": round(time.time() - start, 1)}
    (RESULTS_DIR / "tune_lgbm.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(json.dumps({k: v for k, v in out.items() if k != "trials"}, indent=1))


if __name__ == "__main__":
    main()
