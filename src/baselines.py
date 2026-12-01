"""Lookup baselines on the official protocol: one definition, one reference set (train-proper).

Usage (from the repository root, after python -m src.splits):
    python -m src.baselines

Output: results/baselines.json and results/baselines.csv (one row per model x evaluation set x slice), with
bootstrap CIs clustered by alert component.

Models (all predict from counts of grades in train-proper incidents that share a key)
    global          the most frequent grade
    org / signature majority grade of the organization / of the detector set (signature) across all orgs
    lookup          majority grade of (OrgId, signature), backing off to signature, then org, then global
                    (the first level with any reference incident decides; ties -> class order BP, FP, TP)
    smoothed        the same hierarchy as calibrated probabilities (partial pooling): p_global = class shares;
                    p_org and p_sig are add-alpha estimates shrunk toward p_global; the (org, sig) estimate is
                    shrunk toward their combination p_org * p_sig / p_global (renormalized). alpha is chosen by
                    train out-of-fold log-loss. Predicted class = argmax.
    + alert vote    test only, an optimistic bound of the random-incident split: where the incident shares an alert
                    with train-proper incidents, their majority grade; elsewhere the smoothed lookup.
Evaluation sets
    train OOF       train-proper, each fold scored with references from the other folds (alert-component folds)
    calibration / test   references = all of train-proper, two variants:
                    plain           what the official split allows
                    component-blind references in the incident's own alert component are removed - the same
                                    information a train OOF row has; memory features use this variant
Test slices: all, shares_alert, duplicate, memory_free, unseen (OrgId, signature). Information view: train OOF
cross-entropy (bits) of the smoothed estimates at each level of the hierarchy.
Log-loss: "lookup" is a hard rule and has none; "org" / "signature" log-loss is that of their smoothed estimates.

Comparing a learned model with the lookup (rule for stage 2): a model fit on train-proper has seen the test incident's
alert-component neighbours and exact duplicates through identical feature vectors, so its official test score is
compared with the lookup's PLAIN test score (0.927), its CV out-of-fold score with the lookup's OOF score, and both
on the memory-free slice; never a model's official test score with the component-blind lookup.
Amendment for rules that read entity or content keys (src.entity_lookup): their plain apply-row counts reach the
labels of the incident's alert-component neighbours far more than the (OrgId, signature) key does (plain minus blind
+0.027 for the smoothed content + entity chain vs +0.018 here, close to the alert vote), so for them the pairing above
is an upper bound for the rule. They are reported with the same-visibility pairings next to it: plain model vs plain
rule (like-for-like on the official split), blind vs blind (a lower bound for the rule); CV OOF is the clean comparison.
"""
import json
import time

import numpy as np
import pandas as pd

from src.config import PROCESSED_DIR, RESULTS_DIR
from src.memory import build_links, incident_index
from src.metrics import CLASSES, bootstrap_ci, report

K = len(CLASSES)
ALPHAS = [1, 3, 10, 30, 100]
N_BOOT = 1000


def codes(*cols):
    return pd.factorize(pd.MultiIndex.from_arrays(cols) if len(cols) > 1 else cols[0])[0]


def counts_table(key, y, mask, n_keys):
    """(n_keys, K) grade counts of the rows in mask."""
    return np.bincount(key[mask] * K + y[mask], minlength=n_keys * K).reshape(n_keys, K).astype(float)


def level_counts(key, y, ref, fold, apply_rows, comp=None):
    """Reference counts for every incident at one key level.
    OOF rows (fold >= 0): references in other folds. Apply rows: all references, minus (if comp is given)
    references in the incident's own component."""
    n_keys = key.max() + 1
    out = np.zeros((len(key), K))
    total = counts_table(key, y, ref, n_keys)
    for f in np.unique(fold[fold >= 0]):
        tgt = fold == f
        out[tgt] = (total - counts_table(key, y, ref & tgt, n_keys))[key[tgt]]
    out[apply_rows] = total[key[apply_rows]]
    if comp is not None:
        # subtract references that share both the component and the key with an apply row
        r = pd.DataFrame({"c": comp[ref], "k": key[ref], "y": y[ref]})
        own = r.groupby(["c", "k", "y"]).size().unstack(fill_value=0).reindex(columns=range(K), fill_value=0)
        a = np.flatnonzero(apply_rows)
        idx = pd.MultiIndex.from_arrays([comp[a], key[a]])
        sub = own.reindex(idx).fillna(0).to_numpy()
        out[a] -= sub
    return out


def smooth(n, parent, alpha):
    return (n + alpha * parent) / (n.sum(axis=1, keepdims=True) + alpha)


def hierarchy(levels, prior, alpha):
    """Smoothed probabilities from level counts (org, sig, org_sig)."""
    p_org = smooth(levels["org"], prior, alpha)
    p_sig = smooth(levels["sig"], prior, alpha)
    comb = p_org * p_sig / prior
    comb /= comb.sum(axis=1, keepdims=True)
    return {"org": p_org, "sig": p_sig, "org_sig": smooth(levels["org_sig"], comb, alpha)}


def majority_backoff(levels, prior):
    """prior: (K,) or per-row (n, K) class shares; its argmax is the fallback when no level has a reference."""
    pred = np.broadcast_to(prior, levels["org_sig"].shape).argmax(axis=1)
    decided = np.zeros(len(pred), dtype=bool)
    for name in ["org_sig", "sig", "org"]:
        n = levels[name]
        has = (n.sum(axis=1) > 0) & ~decided
        pred[has] = n[has].argmax(axis=1)
        decided |= has
    return pred


def evaluate(rows, name, evalset, slice_name, y, pred, proba, clusters):
    lab = np.array(CLASSES)
    r = report(lab[y], lab[pred], proba)
    ci = bootstrap_ci(lab[y], lab[pred], clusters=clusters, n_boot=N_BOOT)
    rows.append({"model": name, "eval": evalset, "slice": slice_name, **r,
                 "macro_f1_ci_low": ci["ci_low"], "macro_f1_ci_high": ci["ci_high"],
                 "n_clusters_eff": ci["n_clusters_eff"]})


def main():
    start = time.time()
    sp = pd.read_parquet(PROCESSED_DIR / "splits.parquet")
    sig = pd.read_parquet(PROCESSED_DIR / "features.parquet", columns=["signature"])["signature"].to_numpy()
    y = sp["y"].map({c: i for i, c in enumerate(CLASSES)}).fillna(-1).astype(int).to_numpy()
    fold = sp["fold_official"].to_numpy()
    proper = fold >= 0
    calib = sp["calib"].to_numpy()
    test = (sp["split"] == "test").to_numpy()
    apply_rows = calib | test
    comp_all = sp["component_all"].to_numpy()
    keys = {"org": codes(sp["OrgId"].to_numpy()), "sig": codes(sig),
            "org_sig": codes(sp["OrgId"].to_numpy(), sig)}
    prior = np.bincount(y[proper], minlength=K) / proper.sum()

    # reference counts per level, plain and component-blind
    plain = {k: level_counts(v, np.maximum(y, 0), proper, fold, apply_rows) for k, v in keys.items()}
    blind = {k: level_counts(v, np.maximum(y, 0), proper, fold, apply_rows, comp_all) for k, v in keys.items()}

    # alpha by train OOF log-loss of the (org, sig) level
    lab_oof = proper
    choice = {}
    for a in ALPHAS:
        p = hierarchy(plain, prior, a)["org_sig"]
        choice[a] = float(-np.mean(np.log(np.clip(p[lab_oof, y[lab_oof]], 1e-15, 1))))
    alpha = min(choice, key=choice.get)
    print("alpha by OOF log-loss:", {a: round(v, 4) for a, v in choice.items()}, "->", alpha, flush=True)

    # alert vote (test only)
    idx = incident_index()
    al = build_links("alert", idx)
    al = al.merge(pd.DataFrame({"iid": np.arange(len(sp)), "y": y, "ref": proper, "test": test}), on="iid")
    refs = al[al["ref"]].groupby(["key", "y"]).size().unstack(fill_value=0).reindex(columns=range(K), fill_value=0)
    tl = al[al["test"]]
    votes = refs.reindex(tl["key"]).fillna(0).to_numpy()
    vote_counts = pd.DataFrame(votes, index=tl["iid"].to_numpy()).groupby(level=0).sum()
    vote = np.full(len(sp), -1)
    has_vote = vote_counts.sum(axis=1) > 0
    vote[vote_counts.index[has_vote]] = vote_counts[has_vote].to_numpy().argmax(axis=1)

    rows = []
    sets = [("train OOF", proper, comp_all, plain),
            ("calibration plain", calib, comp_all, plain), ("calibration component-blind", calib, comp_all, blind),
            ("test plain", test, comp_all, plain), ("test component-blind", test, comp_all, blind)]
    slices = {"all": np.ones(len(sp), bool), "shares_alert": sp["shares_alert"].to_numpy(),
              "duplicate": sp["duplicate"].to_numpy(), "memory_free": sp["memory_free"].to_numpy(),
              "unseen_org_sig": test & ~sp["seen_org_sig"].to_numpy()}
    info = {}
    for evalset, mask, clusters, lv in sets:
        probs = hierarchy(lv, prior, alpha)
        models = {
            "global": (np.full(len(sp), int(np.argmax(prior))), np.tile(prior, (len(sp), 1))),
            "org": (np.where(lv["org"].sum(1) > 0, lv["org"].argmax(1), int(np.argmax(prior))), probs["org"]),
            "signature": (np.where(lv["sig"].sum(1) > 0, lv["sig"].argmax(1), int(np.argmax(prior))), probs["sig"]),
            "lookup": (majority_backoff(lv, prior), None),        # a hard rule: no probabilities, no log-loss
            "smoothed": (probs["org_sig"].argmax(1), probs["org_sig"]),
        }
        if evalset == "test plain":                               # the vote uses plain alert sharing by definition
            p = models["smoothed"][0].copy()
            p[vote >= 0] = vote[vote >= 0]
            models["smoothed + alert vote (optimistic)"] = (p, None)
        for sl, sm in slices.items():
            if sl != "all" and not evalset.startswith("test"):
                continue
            m = mask & sm
            for name, (pred, proba) in models.items():
                evaluate(rows, name, evalset, sl, y[m], pred[m], None if proba is None else proba[m], clusters[m])
        if evalset == "train OOF":
            yy = y[mask]
            for lvl, p in [("prior", np.tile(prior, (mask.sum(), 1))), ("org", probs["org"][mask]),
                           ("signature", probs["sig"][mask]), ("org_signature", probs["org_sig"][mask])]:
                info[lvl] = round(float(-np.mean(np.log2(np.clip(p[np.arange(len(yy)), yy], 1e-15, 1)))), 4)
        print(evalset, f"{time.time() - start:.0f} s", flush=True)

    res = pd.DataFrame(rows)
    res.to_csv(RESULTS_DIR / "baselines.csv", index=False)
    out = {"alpha": alpha, "alpha_oof_logloss": choice, "reference": "train-proper (fold_official >= 0)",
           "information_bits_train_oof": info,
           "table": res[["model", "eval", "slice", "n", "macro_f1", "macro_f1_ci_low", "macro_f1_ci_high",
                         "accuracy", "log_loss"]].round(4).to_dict(orient="records")}
    (RESULTS_DIR / "baselines.json").write_text(json.dumps(out, indent=1, default=float), encoding="utf-8")
    show = res[res["slice"] == "all"].pivot(index="model", columns="eval", values="macro_f1").round(4)
    print(show.to_string())
    print("information (bits, train OOF):", info)
    print(f"done in {time.time() - start:.0f} s")


if __name__ == "__main__":
    main()
