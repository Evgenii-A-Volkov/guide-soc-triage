"""Learned combiner: a model given ONLY the counting rule's own inputs (grade counts per level).

Usage (from the repository root, after python -m src.entity_lookup and python -m src.org_protocol):
    python -m src.combiner official [--drop content]
    python -m src.combiner org[_s1|_s2] [--shares]   # organization fold draw 0 / 1 / 2

Output: results/combiner_<protocol>[-<dropped levels>].json, data/processed/combiner/<protocol>[-<dropped>].npy (OOF probabilities, train-proper rows
in iid order).

Question. On CV, LightGBM given the memory features beats the best Dirichlet chain (src.entity_lookup) by a few
thousandths (official), and on the organization protocol by more (src.org_protocol). Is that only a better weighting
of the levels the chain already counts (a learned rule), or does the model use detail the counts lack (per-key rates,
max / min over keys, entity families the chain does not count)? Here LightGBM (the src.models settings) sees only the
per-level grade counts of the chain, three numbers per level:
    official   the "smoothed all" chain's levels: org, detector set, (org, detector set), exact content, account and
               IP inside the org, with the detector set and across orgs, and the six other entity families inside the
               org (16 levels, 48 inputs). LightGBM memory has no exact-content input, so the like-for-like
               comparison with it is the run with --drop content (same memory sources); the full run is the
               like-for-like comparison with the "smoothed all" chain, which counts content
    org        the org-free chain's levels: detector set and the eight entity families across organizations (9 levels)
Entity levels are averaged over the incident's keys with a reference, as in the chains.
--shares: the same information in a scale-free encoding - per level the class shares n_c / n (missing when n = 0)
and log1p(n). Raw counts change scale between training rows (references from 3 other folds) and scored rows (4), while
the memory features are smoothed rates; this run separates encoding from detail the counts lack.
Reading: combiner ~ LightGBM memory -> the model's margin over the chain is a better weighting of the same counts;
combiner ~ chain -> the model uses detail the counts lack.

Nested inputs: for outer fold k (fold_official, or fold_org) the counts are recomputed with fold k apply-only, so the
training rows' counts come from the other folds without fold k's labels (cross-fitted among themselves) and fold k
rows see all other folds - the same rule as src.memory_sets nested. (The saved rung counts of src.entity_lookup were
computed once over all folds and would leak fold k's labels into the training inputs.)
Comparisons (paired, same rows): combiner vs chain, vs LightGBM memory and vs LightGBM base+memory, org-cluster CIs (official also by alert
component); argmax, plus class weights chosen leave-one-fold-out (src.org_protocol) on the org protocol.
"""
import json
import sys
import time

import numpy as np
import pandas as pd

from src.baselines import codes, level_counts
from src.config import PROCESSED_DIR, RESULTS_DIR
from src.entity_lookup import counted_levels, entity_links
from src.memory import FAMILIES, build_links, incident_index
from src.memory_sets import load_inc
from src.metrics import CLASSES, log_loss, macro_f1, paired_bootstrap
from src.models import load_common, make_model
from src.org_protocol import lofo_weights, without_each_org

K = len(CLASSES)
N_BOOT = 1000
OUT_DIR = PROCESSED_DIR / "combiner"


def nested_levels(sp, keys, links, fold, k, y0):
    """Per-level reference counts with outer fold k apply-only (other folds cross-fitted among themselves)."""
    f = fold.copy()
    f[f == k] = -1
    ref = f >= 0
    lv = {name: level_counts(v, y0, ref, f, fold == k) for name, v in keys.items()}
    lv.update(counted_levels(sp, links, f))
    return lv


def main():
    protocol = sys.argv[1]
    drop = sys.argv[sys.argv.index("--drop") + 1].split(",") if "--drop" in sys.argv else []
    shares = "--shares" in sys.argv
    tag = protocol + "".join(f"-{d}" for d in drop) + ("-shares" if shares else "")
    start = time.time()
    OUT_DIR.mkdir(exist_ok=True)
    sp, y, _ = load_common()
    _, sig = load_inc()
    idx = incident_index()
    assert (idx["iid"].to_numpy() == sp["iid"].to_numpy()).all()
    y0 = np.maximum(y, 0)
    org_all = codes(sp["OrgId"].to_numpy())
    if protocol == "official":
        fold = sp["fold_official"].to_numpy()
        keys = {"org": org_all, "sig": codes(sig), "org_sig": codes(sp["OrgId"].to_numpy(), sig)}
        links = entity_links(sp, idx, sig)
        links.pop("org_sig_check")
        chain_npz, chain_names = PROCESSED_DIR / "lookups" / "train_OOF.npz", ["smoothed c+e", "smoothed all"]
        memory_oof = PROCESSED_DIR / "oof" / "lgbm__memory.npy"
    elif protocol in ("org", "org_s1", "org_s2"):
        suffix = protocol[3:]                    # "", "_s1", "_s2": the organization fold draws of src.org_protocol
        fold = sp[f"fold_org{suffix}"].to_numpy()
        keys = {"sig": codes(sig)}
        links = {f"xorg_{f}": build_links("entity", idx, cols) for f, cols in FAMILIES.items()}
        chain_npz, chain_names = PROCESSED_DIR / "lookups" / f"org{suffix}_oof.npz", ["org-free_chain"]
        memory_oof = PROCESSED_DIR / f"oof_org{suffix}" / "lgbm__memory.npy"
    else:
        raise ValueError(protocol)
    for d in drop:
        (keys if d in keys else links).pop(d)
    proper = fold >= 0
    rows_p = np.flatnonzero(proper)
    print(f"{len(keys) + len(links)} levels; links ready {time.time() - start:.0f} s", flush=True)

    oof = np.full((len(sp), K), np.nan)
    folds = []
    for k in range(5):
        t = time.time()
        lv = nested_levels(sp, keys, links, fold, k, y0)
        names = sorted(lv)
        if shares:
            parts = []
            for n in names:
                tot = lv[n].sum(axis=1, keepdims=True)
                with np.errstate(invalid="ignore", divide="ignore"):
                    parts += [np.where(tot > 0, lv[n] / tot, np.nan), np.log1p(tot)]
            X = np.hstack(parts).astype(np.float32)
        else:
            X = np.hstack([lv[n] for n in names]).astype(np.float32)
        tr, ev = proper & (fold != k), fold == k
        t_fit = time.time()
        model = make_model("lgbm").fit(X[tr], y[tr])
        oof[ev] = model.predict_proba(X[ev])
        folds.append({"fold": k, "n_inputs": X.shape[1], "macro_f1": round(macro_f1(y[ev], oof[ev].argmax(1)), 4),
                      "log_loss": round(log_loss(y[ev], oof[ev]), 4), "count_seconds": round(t_fit - t, 1),
                      "fit_seconds": round(time.time() - t_fit, 1)})
        print(folds[-1], flush=True)
    p = oof[proper]
    np.save(OUT_DIR / f"{tag}.npy", p.astype(np.float32))

    yp, fp = y[proper], fold[proper]
    a = p.argmax(1)
    z = np.load(chain_npz)
    assert (z["rows"] == rows_p).all()
    others = {name: z[f"pred__{name}"].astype(int) for name in chain_names}
    if protocol == "official":                        # full-length arrays there
        others = {n: v[proper] for n, v in others.items()}
    others["lgbm memory"] = np.load(memory_oof).argmax(1)
    others["lgbm base+memory"] = np.load(memory_oof.parent / "lgbm__base+memory.npy").argmax(1)
    clusters = {"org": org_all[proper]}
    if protocol == "official":
        clusters["comp"] = sp["component_all"].to_numpy()[proper]
    res = {"protocol": protocol, "dropped_levels": drop, "encoding": "shares + log1p(n)" if shares else "counts", "levels": names, "n_inputs": len(names) * K, "folds": folds,
           "combiner_macro_f1": round(macro_f1(yp, a), 4), "combiner_log_loss": round(log_loss(yp, p), 4),
           "others_macro_f1": {n: round(macro_f1(yp, v), 4) for n, v in others.items()}, "pairs": []}
    for name, b in others.items():
        r = {"a": "combiner", "b": name, "diff": round(macro_f1(yp, a) - macro_f1(yp, b), 4)}
        for cn, cl in clusters.items():
            d = paired_bootstrap(yp, a, b, clusters=cl, n_boot=N_BOOT)
            r[f"ci_{cn}"] = [round(d["ci_low"], 4), round(d["ci_high"], 4)]
        res["pairs"].append(r)
        print(r, flush=True)
    if protocol.startswith("org"):
        # is the gap to LightGBM memory carried by a few orgs? leave-one-org-out contributions, two-sided trim
        # (top-5 gainers and losers removed; chosen on the same data: a robustness reading, not a test)
        org_p, oid = clusters["org"], sp["OrgId"].to_numpy()[proper]
        b = others["lgbm memory"]
        gap = macro_f1(yp, a) - macro_f1(yp, b)
        contrib = gap - (without_each_org(yp, a, org_p) - without_each_org(yp, b, org_p))
        order = np.argsort(-contrib)
        m = ~np.isin(org_p, np.r_[order[:5], order[::-1][:5]])
        d = paired_bootstrap(yp[m], a[m], b[m], clusters=org_p[m], n_boot=N_BOOT)
        res["vs_lgbm_memory_trim5"] = {
            "diff": round(d["estimate"], 4), "ci_org": [round(d["ci_low"], 4), round(d["ci_high"], 4)],
            "most_negative_orgs": [{"OrgId": int(oid[org_p == o][0]), "n": int((org_p == o).sum()),
                                    "contribution": round(float(contrib[o]), 4)} for o in order[::-1][:5]]}
        print(res["vs_lgbm_memory_trim5"], flush=True)
    if protocol.startswith("org"):                            # class weights chosen on the other folds (new-org class mix)
        wa, _ = lofo_weights(yp, p, fp)
        ref = {"lgbm memory": np.load(memory_oof), "org-free chain": z["proba__org-free_chain"].astype(float)}
        res["lofo_macro_f1"] = {"combiner": round(macro_f1(yp, wa), 4)}
        for name, pr in ref.items():
            wb, _ = lofo_weights(yp, pr, fp)
            res["lofo_macro_f1"][name] = round(macro_f1(yp, wb), 4)
            d = paired_bootstrap(yp, wa, wb, clusters=clusters["org"], n_boot=N_BOOT)
            res["pairs"].append({"a": "combiner (LOFO class weights)", "b": f"{name} (LOFO class weights)",
                                 "diff": round(d["estimate"], 4), "ci_org": [round(d["ci_low"], 4),
                                                                             round(d["ci_high"], 4)]})
            print(res["pairs"][-1], flush=True)
    counts_path = OUT_DIR / f"{tag.removesuffix('-shares')}.npy"
    if shares and counts_path.exists():              # the encoding effect itself: shares minus counts, same rows
        pc = np.load(counts_path).astype(float)
        enc = {"argmax": (a, pc.argmax(1))}
        if protocol.startswith("org"):
            enc["LOFO class weights"] = (wa, lofo_weights(yp, pc, fp)[0])
        for rule_name, (sa, ca) in enc.items():
            d = paired_bootstrap(yp, sa, ca, clusters=clusters["org"], n_boot=N_BOOT)
            res["pairs"].append({"a": f"combiner shares ({rule_name})", "b": f"combiner counts ({rule_name})",
                                 "diff": round(d["estimate"], 4), "ci_org": [round(d["ci_low"], 4),
                                                                             round(d["ci_high"], 4)]})
            print(res["pairs"][-1], flush=True)
        res["counts_log_loss"] = round(log_loss(yp, pc), 4)
    res["seconds"] = round(time.time() - start, 1)
    (RESULTS_DIR / f"combiner_{tag}.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(json.dumps({k: v for k, v in res.items() if k != "folds"}, indent=1))


if __name__ == "__main__":
    main()
