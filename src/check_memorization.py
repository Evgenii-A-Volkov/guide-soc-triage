"""Does a model fit on train-proper score higher on the calibration slice because it has trained on the calibration
incidents' alert-component neighbours (implicit memorization)? Calibration slice only - the test set is not used.

Usage (from the repository root, after python -m src.memory_sets official):
    python -m src.check_memorization

Output: results/check_memorization.json.

Background. In CV, a fold's alert-component neighbours are never in training (folds are components). On calibration
and test, train-proper holds the neighbours of many scored incidents, and the model meets them through identical
or near-identical incident features. The model's score rises from CV to calibration by about as much as the lookup's
rises from blind to plain. Two explanations: (a) memorization of neighbours, (b) one more fold of memory references
for the scored rows (5/5 instead of 4/5; src.check_mismatch shows more references help).
Arms (LightGBM, untuned settings of src.models, base + memory, scored rows with component-blind memory):
    full        train on all train-proper (= src.final lgbm) and with two more seeds (seed spread)
    no_mates    train-proper minus every incident whose component_all also holds a calibration incident
    control     train-proper minus random components that hold no calibration incident, as many incidents as no_mates
    drop_half_a / drop_half_b   calib's neighbour components split into two random halves; each arm drops one half
no_mates vs control: removing the neighbours at an equal loss of training rows - an upper bound on memorization,
because the control draws mostly single-incident components while the neighbours are shared-alert incidents (it also
removes most training examples of that population). The half split separates the two on calib rows with neighbours:
own half dropped minus other half dropped = memorization of the row's own neighbours; other half dropped minus full =
the loss of shared-alert training examples in general. Memory features are the same in every arm (references
unchanged), so (b) is held fixed.
"""
import json
import time

import numpy as np
import pandas as pd

from src.baselines import codes
from src.config import PROCESSED_DIR, RESULTS_DIR, SEED, to_json
from src.final import lookups
from src.memory_sets import load_inc
from src.metrics import bootstrap_ci, macro_f1, paired_bootstrap
from src.models import feature_columns, load_common, make_model

EXTRA_SEEDS = [7, 123]


def main():
    start = time.time()
    sp, y, base_cols = load_common()
    _, sig = load_inc()
    fold = sp["fold_official"].to_numpy()
    proper = fold >= 0
    calib = sp["calib"].to_numpy()
    comp = sp["component_all"].to_numpy()
    base = pd.read_parquet(PROCESSED_DIR / "features.parquet", columns=base_cols).astype("float32")
    mem = pd.read_parquet(PROCESSED_DIR / "memory_official.parquet")
    tr_all = np.flatnonzero(proper)
    cols = [c for c in feature_columns("base+memory", base_cols, list(mem.columns))
            if c in base_cols or mem.loc[tr_all, c].notna().any()]
    X = pd.concat([base, mem], axis=1)[cols].to_numpy(dtype=np.float32)
    ev = np.flatnonzero(calib)

    mate_comps = np.unique(comp[calib])
    is_mate = proper & np.isin(comp, mate_comps)
    n_drop = int(is_mate.sum())
    rng = np.random.default_rng(SEED)
    free = pd.Series(comp[proper & ~is_mate]).value_counts()          # component -> train-proper incidents
    order = rng.permutation(free.index.to_numpy())
    sizes = free.reindex(order).to_numpy()
    chosen = order[:int(np.searchsorted(np.cumsum(sizes), n_drop)) + 1]
    is_ctrl = proper & np.isin(comp, chosen)
    half_a = rng.permutation(mate_comps)[:len(mate_comps) // 2]     # calib's components split into random halves
    in_a = np.isin(comp, half_a)
    arms = {"full": tr_all, "no_mates": np.flatnonzero(proper & ~is_mate),
            "control": np.flatnonzero(proper & ~is_ctrl),
            "drop_half_a": np.flatnonzero(proper & ~(is_mate & in_a)),
            "drop_half_b": np.flatnonzero(proper & ~(is_mate & ~in_a))}
    print(f"train-proper {len(tr_all)}, mates dropped {n_drop}, control dropped {int(is_ctrl.sum())}", flush=True)

    preds, out = {}, {"n_calib": len(ev), "n_train_full": len(tr_all), "n_mates_dropped": n_drop,
                      "n_control_dropped": int(is_ctrl.sum()),
                      "calib_with_mates_share": round(float(np.isin(comp[ev], np.unique(comp[proper])).mean()), 4),
                      "results": {}}
    runs = [(a, SEED) for a in arms] + [("full", s) for s in EXTRA_SEEDS]
    for arm, seed in runs:
        t = time.time()
        model = make_model("lgbm").set_params(random_state=seed).fit(X[arms[arm]], y[arms[arm]])
        p = np.full(len(sp), -1)
        p[ev] = model.predict_proba(X[ev]).argmax(1)
        key = arm if seed == SEED else f"{arm}_seed{seed}"
        preds[key] = p
        ci = bootstrap_ci(y[ev], p[ev], clusters=comp[ev], n_boot=1000)
        out["results"][key] = {"macro_f1": round(macro_f1(y[ev], p[ev]), 4),
                               "ci": [round(ci["ci_low"], 4), round(ci["ci_high"], 4)],
                               "n_train": len(arms[arm]), "fit_seconds": round(time.time() - t, 1)}
        print(key, out["results"][key], flush=True)
    look_plain, look_blind = lookups(sp, y, sig, calib)
    out["lookup"] = {"plain": round(macro_f1(y[ev], look_plain[ev]), 4),
                     "blind": round(macro_f1(y[ev], look_blind[ev]), 4)}
    has_mate = np.isin(comp[ev], np.unique(comp[tr_all]))
    out["by_calib_rows"] = {}
    for name, m in [("with_mates", has_mate), ("without_mates", ~has_mate)]:
        r = ev[m]
        out["by_calib_rows"][name] = {"n": int(m.sum()), **{k: round(macro_f1(y[r], p[r]), 4)
                                                             for k, p in preds.items()}}
    org = codes(sp["OrgId"].to_numpy())
    for a, b in [("no_mates", "full"), ("control", "full"), ("no_mates", "control")]:
        d = paired_bootstrap(y[ev], preds[a][ev], preds[b][ev], clusters=comp[ev], n_boot=1000)
        do = paired_bootstrap(y[ev], preds[a][ev], preds[b][ev], clusters=org[ev], n_boot=1000)
        out[f"{a}_minus_{b}"] = {"estimate": round(d["estimate"], 4), "ci_comp": [round(d["ci_low"], 4),
                                 round(d["ci_high"], 4)], "ci_org": [round(do["ci_low"], 4), round(do["ci_high"], 4)]}
    # half split, scored on calib rows with neighbours in training: "own" = the model that lost this row's own
    # neighbours, "other" = the model that lost the other half's neighbours (same number of shared-alert examples)
    wm = ev[has_mate]
    own = np.where(in_a[wm], preds["drop_half_a"][wm], preds["drop_half_b"][wm])
    other = np.where(in_a[wm], preds["drop_half_b"][wm], preds["drop_half_a"][wm])
    full_wm = preds["full"][wm]
    out["half_split_with_mates"] = {"n": len(wm), "full": round(macro_f1(y[wm], full_wm), 4),
                                    "own_half_dropped": round(macro_f1(y[wm], own), 4),
                                    "other_half_dropped": round(macro_f1(y[wm], other), 4)}
    for name, a, b in [("memorization_own_minus_other", own, other), ("population_other_minus_full", other, full_wm)]:
        d = paired_bootstrap(y[wm], a, b, clusters=comp[wm], n_boot=1000)
        out["half_split_with_mates"][name] = {"estimate": round(d["estimate"], 4),
                                              "ci_comp": [round(d["ci_low"], 4), round(d["ci_high"], 4)]}
    seeds = [out["results"][k]["macro_f1"] for k in out["results"] if k.startswith("full")]
    out["full_seed_spread"] = {"values": seeds, "std": round(float(np.std(seeds, ddof=1)), 4)}
    out["seconds"] = round(time.time() - start, 1)
    (RESULTS_DIR / "check_memorization.json").write_text(to_json(out, indent=1), encoding="utf-8")
    print(to_json(out, indent=1))


if __name__ == "__main__":
    main()
