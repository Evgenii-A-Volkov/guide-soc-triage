"""What the final model uses: permutation importance by feature block and SHAP values, on the calibration slice.

Usage (from the repository root, after python -m src.final calib, which saves the fitted models):
    python -m src.explain perm      # block permutation importance, both LightGBM models
    python -m src.explain shap      # SHAP values of the primary model on a calibration sample
    python -m src.explain perm_figure   # redraw explain_perm.png from results/explain_perm.json (no recompute)

Output: results/explain_perm.csv / .json, results/explain_shap.json, results/figures/explain_perm.png,
explain_shap_blocks.png, explain_shap_tp.png.

Data: the calibration slice (never fitted on or used for selection) with BLIND memory, the arm of the primary model
(src.final); models/final_<model>.joblib, fit on all of train-proper. The rebuilt input matrix is checked against the
saved calibration probabilities before anything is computed.
Feature blocks
    content       label-free incident features (src.features: counts, categories, MITRE techniques, flags, time)
    lookup_keys   memory of the lookup's own keys: (OrgId, detector set) and detector set (m_orgsig, m_detset)
    account       account memory, within the org and across orgs (m_ent_account, m_xorg_account)
    ip            IP memory, within and across orgs (m_ent_ip, m_xorg_ip)
    other_entity  the other entity families (device, file, URL, mail, cloud app, registry), within and across orgs
Permutation importance (Breiman 2001): the rows of a whole block are shuffled together (the block's
internal structure is kept, its link to the incident is broken) and the drop in macro-F1 and per-class F1 is
measured. Two variants: free (over all incidents) and within_presence (only among incidents with the same pattern
of families that have any reference, keys_hit > 0): a free shuffle hands an incident with no file entity another
incident's file history, a combination that never occurs, and the drop then partly measures extrapolation (Hooker
et al. 2021); the content block has no presence pattern and is shuffled freely. N_REPEATS shuffles per block: the
summary gives their mean and sd (permutation noise) and, separately, the first shuffle's drop with its CI (paired
bootstrap of full vs shuffled predictions, clustered by alert component: sampling noise).
Permutation measures how much the FITTED model relies on a block, not how much information only that block has (that
is the retraining ladder of src.models). The lookup-key drop (~0.41) is reliance under off-manifold inputs: shuffled
keys contradict the incident's entity memory; no retraining rung removes the keys from memory.
Correlated blocks share credit: shuffling one block leaves what the others say about the same incident, so a block
whose information is duplicated elsewhere shows a small drop (accounts and IPs substitute for each other: src.models
drop-one runs).
SHAP (Lundberg & Lee 2017): TreeSHAP values of the raw multiclass scores (log-odds before softmax) on SHAP_ROWS
calibration rows; a block's value is the sum of its features' values (SHAP values add up). Per class: mean |block
value| and the mean signed value on incidents of that class vs the others; a beeswarm plot for the TP score.
Reading limits: multiclass raw scores are defined only up to a shift common to the three classes, so "pushes the TP
score up" means relative to the other classes' scores; a block's |sum| hides cancelling inside the block; SHAP splits
credit among correlated features (memory aggregates are themselves functions of org and detector set), so a small
content share is the model's attribution, not a measure of the information content carries.
"""
import json
import sys
import time

import joblib
import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from src.config import MODELS_DIR, PROCESSED_DIR, RESULTS_DIR, SEED, to_json  # noqa: E402
from src.metrics import CLASSES, SHORT, macro_f1, paired_bootstrap, per_class_cm, confusion  # noqa: E402
from src.models import feature_columns, load_common  # noqa: E402

MODELS = ["lgbm_tuned", "lgbm"]
FSET = "base+memory"
N_REPEATS = 5
N_BOOT = 1000
SHAP_ROWS = 20_000
BLOCKS = ["content", "lookup_keys", "account", "ip", "other_entity"]
VARIANTS = ["free", "within_presence"]
# plain names for the figure (course report)
BLOCK_LABELS = {"content": "content", "lookup_keys": "lookup keys", "account": "account", "ip": "IP",
                "other_entity": "other entities"}
VARIANT_LABELS = {"free": "shuffled over all incidents", "within_presence": "shuffled within the same memory pattern"}


def block_of(col, base_cols):
    if col in base_cols:
        return "content"
    if col.startswith(("m_orgsig_", "m_detset_")):
        return "lookup_keys"
    if col.startswith(("m_ent_account_", "m_xorg_account_")):
        return "account"
    if col.startswith(("m_ent_ip_", "m_xorg_ip_")):
        return "ip"
    if col.startswith(("m_ent_", "m_xorg_")):
        return "other_entity"
    raise ValueError(col)


def calib_matrix():
    """Calibration rows with blind memory, columns exactly as in src.final."""
    sp, y, base_cols = load_common()
    tr = (sp["fold_official"] >= 0).to_numpy()
    ev = np.flatnonzero(sp["calib"].to_numpy())
    base = pd.read_parquet(PROCESSED_DIR / "features.parquet", columns=base_cols).astype("float32")
    mem = pd.read_parquet(PROCESSED_DIR / "memory_official.parquet")
    cols = [c for c in feature_columns(FSET, base_cols, list(mem.columns))
            if c in base_cols or mem.loc[tr, c].notna().any()]
    X = pd.concat([base.iloc[ev], mem.iloc[ev]], axis=1)[cols].to_numpy(dtype=np.float32)
    blocks = np.array([block_of(c, base_cols) for c in cols])
    return sp, y[ev], ev, X, cols, blocks


def load_model(name, X):
    model = joblib.load(MODELS_DIR / f"final_{name}.joblib")
    saved = np.load(PROCESSED_DIR / "final" / f"calib__{name}__blind.npy")
    assert model.n_features_in_ == X.shape[1]
    assert np.allclose(model.predict_proba(X[:2000]), saved[:2000], atol=1e-5), "input matrix differs from src.final"
    return model


def f1s(y, pred):
    f1 = per_class_cm(confusion(y, pred))[2]
    return {"macro_f1": float(f1.mean()), **{f"f1_{SHORT[c]}": float(f1[k]) for k, c in enumerate(CLASSES)}}


def presence_strata(X, cols, idx):
    """Stratum per row: which families of the block have any reference (keys_hit > 0)."""
    hits = [j for j in idx if cols[j].endswith("_keys_hit")]
    if not hits:
        return None
    pattern = np.nan_to_num(X[:, hits]) > 0
    return pd.factorize(pd.Series([r.tobytes() for r in pattern]))[0]


def permuted_rows(rng, strata, n):
    """A permutation of 0..n-1, within strata if given."""
    if strata is None:
        return rng.permutation(n)
    out = np.arange(n)
    for s in np.unique(strata):
        members = np.flatnonzero(strata == s)
        out[members] = rng.permutation(members)
    return out


def perm():
    start = time.time()
    sp, y, ev, X, cols, blocks = calib_matrix()
    comp = sp["component_all"].to_numpy()[ev]
    sizes = {b: int((blocks == b).sum()) for b in BLOCKS}
    print("block sizes", sizes, flush=True)
    rows = []
    for name in MODELS:
        model = load_model(name, X)
        full = model.predict_proba(X).argmax(1)
        ref = f1s(y, full)
        rows.append({"model": name, "variant": "", "block": "(none)", "repeat": -1, **ref})
        for variant in VARIANTS:
            rng = np.random.default_rng(SEED)
            for b in BLOCKS:
                idx = np.flatnonzero(blocks == b)
                strata = presence_strata(X, cols, idx) if variant == "within_presence" else None
                if variant == "within_presence" and strata is None:
                    continue                                   # content has no presence pattern
                for r in range(N_REPEATS):
                    Xp = X.copy()
                    Xp[:, idx] = X[permuted_rows(rng, strata, len(X))][:, idx]   # whole block, one permutation
                    pred = model.predict_proba(Xp).argmax(1)
                    row = {"model": name, "variant": variant, "block": b, "repeat": r, **f1s(y, pred)}
                    for k, v in ref.items():
                        row[f"drop_{k}"] = v - row[k]
                    if r == 0:
                        d = paired_bootstrap(y, full, pred, clusters=comp, n_boot=N_BOOT)
                        row["drop_macro_f1_ci_comp"] = [round(d["ci_low"], 4), round(d["ci_high"], 4)]
                        row["n_strata"] = 1 if strata is None else int(strata.max() + 1)
                    rows.append(row)
                    print(name, variant, b, r, round(row["drop_macro_f1"], 4), f"{time.time() - start:.0f} s",
                          flush=True)
                    del Xp
    res = pd.DataFrame(rows)
    res.to_csv(RESULTS_DIR / "explain_perm.csv", index=False)
    summ = []
    for (name, variant, b), g in res[res["repeat"] >= 0].groupby(["model", "variant", "block"], sort=False):
        s = {"model": name, "variant": variant, "block": b, "n_features": sizes[b],
             "n_strata": int(g.iloc[0]["n_strata"])}
        for k in ["macro_f1", "f1_BP", "f1_FP", "f1_TP"]:
            s[f"drop_{k}"] = round(float(g[f"drop_{k}"].mean()), 4)
            s[f"drop_{k}_sd"] = round(float(g[f"drop_{k}"].std(ddof=1)), 4)
        s["drop_macro_f1_first_repeat"] = round(float(g.iloc[0]["drop_macro_f1"]), 4)
        s["drop_macro_f1_first_repeat_ci_comp"] = g.iloc[0]["drop_macro_f1_ci_comp"]
        summ.append(s)
    out = {"data": "calibration slice, blind memory", "n": int(len(y)), "repeats": N_REPEATS, "n_boot": N_BOOT,
           "variants": {"free": "rows of the block permuted over all incidents",
                        "within_presence": "permuted only among incidents with the same pattern of families that "
                                           "have any reference (keys_hit > 0): no impossible combinations"},
           "reference": {m: res[(res["model"] == m) & (res["repeat"] == -1)].iloc[0][["macro_f1", "f1_BP", "f1_FP",
                                                                                         "f1_TP"]].round(4).to_dict()
                         for m in MODELS},
           "block_sizes": sizes, "summary": summ, "seconds": round(time.time() - start, 1)}
    (RESULTS_DIR / "explain_perm.json").write_text(to_json(out, indent=1, default=float), encoding="utf-8")
    print(pd.DataFrame(summ).to_string())
    draw_perm(summ, sizes, len(y))


def draw_perm(summary, sizes, n):
    """Bar chart of the block drops of the primary model (also redrawn alone from results/explain_perm.json)."""
    s = pd.DataFrame(summary)
    s = s[s["model"] == MODELS[0]]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), sharey=False)
    for ax, k, title in [(axes[0], "macro_f1", "macro-F1"), (axes[1], "f1_TP", "TP F1")]:
        for j, (variant, color) in enumerate([("free", "#888888"), ("within_presence", "#2b6cb0")]):
            v = s[s["variant"] == variant].set_index("block").reindex(BLOCKS)
            ax.bar(np.arange(len(BLOCKS)) + (j - 0.5) * 0.38, v[f"drop_{k}"], 0.38, yerr=v[f"drop_{k}_sd"],
                   color=color, label=VARIANT_LABELS[variant])
        ax.set_xticks(np.arange(len(BLOCKS)), [f"{BLOCK_LABELS[b]}\n({sizes[b]})" for b in BLOCKS], fontsize=8)
        ax.set_yscale("log")
        ax.set_title(f"{title} drop when the block is shuffled", fontsize=9)
        ax.grid(axis="y", alpha=0.3)
    axes[0].legend(fontsize=7)
    fig.suptitle(f"Block permutation importance, tuned LightGBM, calibration set (n = {n:,})", fontsize=9)
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "figures" / "explain_perm.png", dpi=130)
    plt.close(fig)


def perm_figure():
    """Redraw explain_perm.png from the saved summary, without recomputing anything."""
    d = json.loads((RESULTS_DIR / "explain_perm.json").read_text(encoding="utf-8"))
    draw_perm(d["summary"], d["block_sizes"], d["n"])


def shap_values():
    import shap
    start = time.time()
    sp, y, ev, X, cols, blocks = calib_matrix()
    name = MODELS[0]
    model = load_model(name, X)
    rng = np.random.default_rng(SEED)
    pick = np.sort(rng.choice(len(X), size=min(SHAP_ROWS, len(X)), replace=False))
    Xs, ys = X[pick], y[pick]
    explainer = shap.TreeExplainer(model)
    sv = np.asarray(explainer.shap_values(Xs))                  # (rows, features, classes)
    if sv.shape[0] == len(CLASSES) and sv.shape[1] == len(Xs):
        sv = sv.transpose(1, 2, 0)
    assert sv.shape == (len(Xs), X.shape[1], len(CLASSES))
    raw = model.predict_proba(Xs, raw_score=True)
    base_value = np.asarray(explainer.expected_value)
    assert np.allclose(sv.sum(1) + base_value, raw, atol=1e-3), "SHAP values do not add up to the raw scores"
    print(f"shap {sv.shape} {time.time() - start:.0f} s", flush=True)
    out = {"model": name, "data": "calibration slice, blind memory", "rows": len(Xs), "seed": SEED,
           "units": "raw multiclass score (log-odds before softmax)", "blocks": {}, "top_features": {}}
    block_vals = {}
    for b in BLOCKS:
        bv = sv[:, blocks == b, :].sum(1)                        # (rows, classes): the block's total contribution
        block_vals[b] = bv
        out["blocks"][b] = {}
        for k, c in enumerate(CLASSES):
            own = ys == k
            out["blocks"][b][SHORT[c]] = {"mean_abs": round(float(np.abs(bv[:, k]).mean()), 4),
                                          "mean_on_class": round(float(bv[own, k].mean()), 4),
                                          "mean_on_others": round(float(bv[~own, k].mean()), 4)}
    for k, c in enumerate(CLASSES):
        imp = np.abs(sv[:, :, k]).mean(0)
        top = np.argsort(-imp)[:20]
        out["top_features"][SHORT[c]] = [{"feature": cols[j], "block": str(blocks[j]),
                                          "mean_abs": round(float(imp[j]), 4)} for j in top]
    (RESULTS_DIR / "explain_shap.json").write_text(to_json(out, indent=1), encoding="utf-8")
    print(to_json(out["blocks"], indent=1))
    # block bars per class
    fig, ax = plt.subplots(figsize=(7.5, 3.4))
    w = 0.25
    for k, (c, color) in enumerate(zip(CLASSES, ["#2b6cb0", "#d69e2e", "#c53030"])):
        ax.bar(np.arange(len(BLOCKS)) + (k - 1) * w, [out["blocks"][b][SHORT[c]]["mean_abs"] for b in BLOCKS], w,
               color=color, label=f"{SHORT[c]} score")
    ax.set_xticks(np.arange(len(BLOCKS)), BLOCKS, fontsize=8)
    ax.set_ylabel("mean |block SHAP| (log-odds)")
    ax.set_title(f"SHAP by feature block, {name}, {len(Xs):,} calibration incidents", fontsize=9)
    ax.legend(fontsize=7)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "figures" / "explain_shap_blocks.png", dpi=130)
    # beeswarm for the TP score
    tp = CLASSES.index("TruePositive")
    expl = shap.Explanation(values=sv[:, :, tp], base_values=np.full(len(Xs), base_value[tp]), data=Xs,
                            feature_names=cols)
    plt.figure()
    shap.plots.beeswarm(expl, max_display=20, show=False)
    plt.title(f"SHAP values for the TP score, {name}", fontsize=9)
    plt.tight_layout()
    plt.savefig(RESULTS_DIR / "figures" / "explain_shap_tp.png", dpi=130, bbox_inches="tight")
    print(f"{time.time() - start:.0f} s")


if __name__ == "__main__":
    {"perm": perm, "perm_figure": perm_figure, "shap": shap_values}[sys.argv[1]]()
