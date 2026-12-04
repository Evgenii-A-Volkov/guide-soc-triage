"""Organization protocol (new organizations): how well grading transfers to an organization with no labels of its own.

Usage (from the repository root, after python -m src.memory_sets org_nested [seed] and
python -m src.models cv <model> <feature_set> --protocol org[_s<seed>]):
    python -m src.org_protocol [seed]
    python -m src.org_protocol summary            # mean +- std over the seeds that have results

Output: results/org_protocol[_s<seed>].json / .csv, data/processed/lookups/org_oof[_s<seed>].npz (rule predictions
and probabilities on train-proper rows).

Folds: fold_org (seed 0) or fold_org_s1 / _s2 - shuffled GroupKFold over OrgId on train-proper (src.splits). Every
train-proper incident is scored once, with references from the other four folds, i.e. from other organizations only.
Within-org memory ((OrgId, detector set), in-org entities, exact content) is therefore empty by construction; what is
left is what a SOC knows about a new customer before grading any of its incidents.

Org-free rules (no learning; grade counts of references in other folds, as in src.entity_lookup)
    global          the most frequent grade of the reference folds
    detset lookup   majority grade of the detector set (signature) in other organizations, else global: the
                    org-free level of the src.baselines lookup
    xorg entity     the first of cross-org account, cross-org IP, detector set with any reference decides (hard
                    back-off, majority grade)
    smoothed detset add-alpha estimate of the detector set shrunk toward the global shares
    org-free chain  the "smoothed all" chain of src.entity_lookup with its within-org levels removed and the other
                    six entity families counted across organizations instead: smoothed detector set -> cross-org IP
                    -> cross-org account -> cross-org device, file, url, mail, cloud_app, registry (each level an
                    add-alpha estimate shrunk toward the previous one; entity counts averaged over the incident's
                    keys with a reference). The order follows that chain and was fixed before any org result.
    LR chain        the likelihood-ratio chain of docs/stage4_comparator_design.md: the same counts combined as
                    evidence relative to the reference grade mix, log p = log p_detset + sum over the levels of
                    [log p_L - log pi], every level shrunk toward pi; the headline org-free comparator since
                    src.comparator (results/comparator.json); its alpha and macro-F1 are asserted against that file
    alpha (the three smoothed rules) by pooled out-of-fold macro-F1 over the grid of src.baselines; the log-loss
    choice is recorded alongside.
Decision rule: argmax, plus one row per probability method with class weights w = (1, w_FP, w_TP) (prediction =
argmax of p * w) chosen on the other four folds for each held-out fold (leave-one-fold-out, honest): a new org brings
its own class mix (fold TP share 0.155-0.257), and argmax macro-F1 is sensitive to it.
Concentration (model - org-free chain and model - LR chain; LR chain - org-free chain is a post-hoc readout of the
comparator switch, with each rule's predicted class shares): model - rule per fold; leave-one-org-out contribution of every org (pooled gap minus the gap without
the org, from confusion matrices; macro-F1 is not additive, so contributions do not sum to the gap); the gap without
the k = 3 / 5 / 10 largest gainers AND losers (two-sided trim, the reading; one-sided trims for contrast) and without
the top gainer's fold. Trims are chosen on the same data: robustness readings, not tests.
Ranking: TP-AUC pooled and within organizations (mean AUC over orgs with >= 50 incidents and >= 5 TP and non-TP), and
the chain at its log-loss alpha (alpha by macro-F1 serves the argmax decision, not ranking).
Learned models: the src.models runs of this protocol (oof_<protocol>/), trained on four folds with memory from other
organizations (nested), scored on the held-out organizations.

Reported per rule / model: pooled OOF macro-F1 (CI: org-cluster bootstrap), per-class F1, macro-F1 per fold with
mean +- std, log-loss and TP-vs-rest ROC-AUC (probability rules and models), organization-averaged scores (mean
accuracy over all orgs; mean macro-F1 over orgs with >= 50 incidents), paired differences model - rule with
org-cluster CIs, and the same rows under the official protocol (alert-component folds, the org's own history
visible) for the cost of being new. Fold table: size, organizations, effective number of organizations, TP share,
largest-org share, to read the fold variance.
External context (not comparable one to one): Baklizi et al. (github.com/moh1984/soc-triage-audit) report binary
TP-vs-rest incident ROC-AUC 0.719 +- 0.031 for an org hold-out (30% of OrgIds, row-level LightGBM, incident = max of
rows) and 0.603 for their content-only model.
"""
import json
import sys
import time

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from src.baselines import ALPHAS, K, codes, level_counts, smooth
from src.config import PROCESSED_DIR, RESULTS_DIR
from src.entity_lookup import backoff, counted_levels
from src.memory import FAMILIES, build_links, incident_index
from src.memory_sets import load_inc, org_fold_column
from src.metrics import (CLASSES, bootstrap_ci, effective_clusters, log_loss, macro_f1, macro_f1_cm,
                         paired_bootstrap, report)
from src.models import OOF_DIR, fset_from_tag, load_common, protocol_paths

N_BOOT = 1000
TP = CLASSES.index("TruePositive")
MIN_ORG = 50                      # organizations with at least this many incidents enter the org-averaged macro-F1
XORG_CHAIN = ["xorg_ip", "xorg_account"] + [f"xorg_{f}" for f in
                                            ["device", "file", "url", "mail", "cloud_app", "registry"]]
HARD = {"detset lookup": ["sig"], "xorg entity": ["xorg_account", "xorg_ip", "sig"]}
OFFICIAL_REF = {"lookup (official OOF)": ("lookups", "pred__lookup"),
                "smoothed c+e (official OOF)": ("lookups", "pred__smoothed c+e"),
                "lgbm base+memory (official OOF)": ("oof", "lgbm__base+memory")}


WEIGHT_GRID = [0.5, 0.7, 1, 1.4, 2, 2.8, 4]
WEIGHTS = [np.array([1.0, a, b]) for a in WEIGHT_GRID for b in WEIGHT_GRID]
N_BOOT_AUC = 200


def without_each_org(y, pred, org):
    """Macro-F1 of all rows except one organization, for every organization (from confusion matrices)."""
    n_org = org.max() + 1
    cms = np.bincount(org * K * K + y * K + pred, minlength=n_org * K * K).reshape(n_org, K, K)
    tot = cms.sum(axis=0)
    return np.array([macro_f1_cm(tot - c) for c in cms])


def lofo_weights(y, proba, fold):
    """Predictions with class weights chosen on the other four folds for each fold, and the weights."""
    pred, chosen = np.empty(len(y), int), []
    for k in range(5):
        tr = fold != k
        w = max(WEIGHTS, key=lambda w: macro_f1(y[tr], (proba[tr] * w).argmax(1)))
        pred[fold == k] = (proba[fold == k] * w).argmax(1)
        chosen.append(w[1:].tolist())
    return pred, chosen


def auc_diff(y, pa, pb, org, seed=0):
    """TP-vs-rest ROC-AUC difference a - b with an org-cluster bootstrap CI (multinomial org resampling)."""
    t = y == TP
    point = roc_auc_score(t, pa) - roc_auc_score(t, pb)
    rng = np.random.default_rng(seed)
    n_org = org.max() + 1
    diffs = []
    for _ in range(N_BOOT_AUC):
        w = np.bincount(rng.integers(0, n_org, n_org), minlength=n_org)[org]
        m = w > 0
        diffs.append(roc_auc_score(t[m], pa[m], sample_weight=w[m]) - roc_auc_score(t[m], pb[m], sample_weight=w[m]))
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    return round(float(point), 4), [round(float(lo), 4), round(float(hi), 4)]


def chain(lv, prior, alpha, order=XORG_CHAIN):
    p = smooth(lv["sig"], prior, alpha)
    for name in order:
        p = smooth(lv[name], p, alpha)
    return p


def lr_chain(lv, prior, alpha, order=XORG_CHAIN):
    """Likelihood-ratio chain (docs/stage4_comparator_design.md): p proportional to p_detset * prod over levels of
    (p_L / pi), each p_L shrunk toward the reference prior pi; a key with the population mix contributes nothing."""
    logp = np.log(smooth(lv["sig"], prior, alpha))
    lpi = np.log(prior)
    for name in order:
        logp += np.log(smooth(lv[name], prior, alpha)) - lpi
    logp -= logp.max(axis=1, keepdims=True)
    p = np.exp(logp)
    return p / p.sum(axis=1, keepdims=True)


def org_scores(y, pred, org):
    """Organization-averaged accuracy (all orgs) and macro-F1 (orgs with >= MIN_ORG incidents)."""
    df = pd.DataFrame({"o": org, "ok": y == pred})
    acc = df.groupby("o")["ok"].mean()
    sizes = df.groupby("o").size()
    big = sizes.index[sizes >= MIN_ORG]
    f1 = [macro_f1(y[org == o], pred[org == o]) for o in big]
    return {"org_mean_accuracy": round(float(acc.mean()), 4), "org_mean_macro_f1": round(float(np.mean(f1)), 4),
            "n_orgs": int(len(acc)), "n_orgs_f1": int(len(big))}


def within_org_auc(y, p_tp, org, min_class=5):
    """Mean TP-vs-rest ROC-AUC inside organizations with >= MIN_ORG incidents and >= min_class TP and non-TP
    incidents: ranking that does not come from differences in base rates between organizations."""
    t = y == TP
    st = pd.DataFrame({"o": org, "t": t}).groupby("o")["t"].agg(["size", "sum"])
    ok = st.index[(st["size"] >= MIN_ORG) & (st["sum"] >= min_class) & (st["size"] - st["sum"] >= min_class)]
    order = np.argsort(org, kind="stable")
    bounds = np.searchsorted(org[order], np.arange(org.max() + 2))
    aucs = [roc_auc_score(t[order[bounds[o]:bounds[o + 1]]], p_tp[order[bounds[o]:bounds[o + 1]]]) for o in ok]
    return {"mean": round(float(np.mean(aucs)), 4), "n_orgs": int(len(ok))}


def score(name, kind, y, pred, proba, fold, org):
    lab = np.array(CLASSES)
    r = report(lab[y], lab[pred], proba)
    ci = bootstrap_ci(y, pred, clusters=org, n_boot=N_BOOT)
    per = [macro_f1(y[fold == k], pred[fold == k]) for k in range(5)]
    out = {"name": name, "kind": kind, "macro_f1": round(r["macro_f1"], 4),
           "ci_org": [round(ci["ci_low"], 4), round(ci["ci_high"], 4)],
           **{f"F1_{c}": round(r[f"F1_{c}"], 4) for c in ["BP", "FP", "TP"]},
           "tp_precision": round(r["P_TP"], 4), "tp_recall": round(r["R_TP"], 4),
           **{f"fold{k}": round(v, 4) for k, v in enumerate(per)},
           "fold_mean": round(float(np.mean(per)), 4), "fold_std": round(float(np.std(per, ddof=1)), 4),
           "log_loss": None if proba is None else round(log_loss(y, proba), 4),
           "tp_auc": None if proba is None else round(float(roc_auc_score(y == TP, proba[:, TP])), 4),
           "tp_auc_within_org": None if proba is None else within_org_auc(y, proba[:, TP], org),
           "pred_share": {c: round(float((pred == k).mean()), 4) for k, c in enumerate(["BP", "FP", "TP"])},
           **org_scores(y, pred, org)}
    print(out, flush=True)
    return out


def main():
    seed = int(sys.argv[1]) if len(sys.argv) > 1 else 0
    protocol = "org" if seed == 0 else f"org_s{seed}"
    start = time.time()
    sp, y, _ = load_common()
    _, sig = load_inc()
    idx = incident_index()
    assert (idx["iid"].to_numpy() == sp["iid"].to_numpy()).all()
    fold = sp[org_fold_column(seed)].to_numpy()
    proper = fold >= 0
    assert (proper == (sp["fold_official"].to_numpy() >= 0)).all(), "org folds must cover train-proper exactly"
    y0 = np.maximum(y, 0)
    org_all = codes(sp["OrgId"].to_numpy())
    none = np.zeros(len(sp), bool)

    # ---- reference counts from the other folds = other organizations
    lv = {"sig": level_counts(codes(sig), y0, proper, fold, none),
          "org": level_counts(org_all, y0, proper, fold, none),
          "org_sig": level_counts(codes(sp["OrgId"].to_numpy(), sig), y0, proper, fold, none)}
    links = {f"xorg_{f}": build_links("entity", idx, cols) for f, cols in FAMILIES.items()}
    lv.update(counted_levels(sp, links, fold))
    # an org lies in one fold, so its own history is never visible
    assert lv.pop("org")[proper].sum() == 0 and lv.pop("org_sig")[proper].sum() == 0
    prior = np.zeros((len(sp), K))
    for k in range(5):
        ref = proper & (fold != k)
        prior[fold == k] = np.bincount(y[ref], minlength=K) / ref.sum()
    print(f"levels ready {time.time() - start:.0f} s", flush=True)

    yp, fp, org = y[proper], fold[proper], org_all[proper]
    coverage = {name: round(float((v[proper].sum(1) > 0).mean()), 4) for name, v in lv.items()}

    # ---- rules; alpha by pooled OOF macro-F1 (log-loss recorded)
    pred = {"global": prior.argmax(1)}
    pred.update({name: backoff({**lv, "org": lv["sig"]}, order, prior) for name, order in HARD.items()})
    proba, choices, alphas = {}, {}, {}
    for name, fn in [("smoothed detset", lambda a: smooth(lv["sig"], prior, a)),
                     ("org-free chain", lambda a: chain(lv, prior, a)),
                     ("LR chain", lambda a: lr_chain(lv, prior, a))]:
        ch = {}
        for a in ALPHAS:
            p = fn(a)[proper]
            ch[a] = {"macro_f1": round(macro_f1(yp, p.argmax(1)), 4), "log_loss": round(log_loss(yp, p), 4)}
        choices[name] = ch
        alphas[name] = max(ch, key=lambda a: ch[a]["macro_f1"])
        alphas[f"{name} by log-loss"] = min(ch, key=lambda a: ch[a]["log_loss"])
        proba[name] = fn(alphas[name])
        pred[name] = proba[name].argmax(1)
    # alpha was chosen for the argmax decision; for ranking (TP-AUC) the log-loss choice is the fairer chain
    ll_name = "org-free chain (alpha by log-loss)"
    proba[ll_name] = chain(lv, prior, alphas["org-free chain by log-loss"])
    pred[ll_name] = proba[ll_name].argmax(1)
    lr_ll = "LR chain (alpha by log-loss)"
    proba[lr_ll] = lr_chain(lv, prior, alphas["LR chain by log-loss"])
    pred[lr_ll] = proba[lr_ll].argmax(1)
    print("alpha:", choices, alphas, flush=True)
    # the likelihood-ratio chain must be the one src.comparator selected (same alpha, same macro-F1)
    comp_path = RESULTS_DIR / "comparator.json"
    if comp_path.exists():
        comp = json.loads(comp_path.read_text(encoding="utf-8"))["draws"][str(seed)]
        assert alphas["LR chain"] == comp["lr_alpha"] and alphas["LR chain by log-loss"] == comp["lr_alpha_log_loss"]
        assert round(macro_f1(yp, pred["LR chain"][proper]), 4) == comp["rows"]["LR chain"]["macro_f1"]
    np.savez_compressed(PROCESSED_DIR / "lookups" / f"{protocol}_oof.npz", rows=np.flatnonzero(proper),
                        **{f"pred__{k.replace(' ', '_')}": v[proper].astype(np.int8) for k, v in pred.items()},
                        **{f"proba__{k.replace(' ', '_')}": v[proper].astype(np.float32) for k, v in proba.items()})

    rows = [score(name, "rule", yp, p[proper], proba[name][proper] if name in proba else None, fp, org)
            for name, p in pred.items()]

    # ---- learned models of this protocol
    _, _, oof_dir, cv_path = protocol_paths(protocol)
    models = {}
    for f in sorted(oof_dir.glob("*.npy")):
        model, tag = f.stem.split("__")[:2]
        name = f"{model} {fset_from_tag(tag)}"
        models[name] = np.load(f)
        rows.append(score(name, "model", yp, models[name].argmax(1), models[name], fp, org))
    fit = pd.read_csv(cv_path).groupby(["model", "features"])["fit_seconds"].sum() if cv_path.exists() else None

    # ---- the same rows under the official protocol (own org history visible)
    official = {}
    for name, (where, key) in OFFICIAL_REF.items():
        if where == "lookups":
            z = np.load(PROCESSED_DIR / "lookups" / "train_OOF.npz")
            assert (z["rows"] == np.flatnonzero(proper)).all()
            official[name] = z[key][proper].astype(int)
        else:
            pr = np.load(OOF_DIR / f"{key}.npy")
            official[name] = pr.argmax(1)
        rows.append(score(name, "official reference", yp, official[name],
                          None if where == "lookups" else np.load(OOF_DIR / f"{key}.npy"), fp, org))

    # ---- paired differences (org-cluster bootstrap)
    pairs = []

    def pair(a_name, a, b_name, b):
        d = paired_bootstrap(yp, a, b, clusters=org, n_boot=N_BOOT)
        pairs.append({"a": a_name, "b": b_name, "diff": round(d["estimate"], 4),
                      "ci_org": [round(d["ci_low"], 4), round(d["ci_high"], 4)]})
        print(pairs[-1], flush=True)

    best_rule = max(["smoothed detset", "org-free chain", "xorg entity", "detset lookup", "LR chain"],
                    key=lambda r: macro_f1(yp, pred[r][proper]))
    for rule in ["detset lookup", "org-free chain", "xorg entity", "LR chain"]:   # fixed set: comparable over seeds
        for name, pr in models.items():
            pair(name, pr.argmax(1), rule, pred[rule][proper])
    for a, b in [("lgbm base+memory", "lgbm base"), ("lgbm base+memory", "lgbm memory"),
                 ("lgbm memory", "lgbm keys")]:
        if a in models and b in models:
            pair(a, models[a].argmax(1), b, models[b].argmax(1))
    pair("LR chain", pred["LR chain"][proper], "org-free chain", pred["org-free chain"][proper])
    # cost of being new: official OOF minus org OOF on the same incidents
    for off, new in [("lookup (official OOF)", "detset lookup"), ("smoothed c+e (official OOF)", "org-free chain"),
                     ("lgbm base+memory (official OOF)", "lgbm base+memory")]:
        if new in models or new in pred:
            pair(off, official[off], new, models[new].argmax(1) if new in models else pred[new][proper])

    # ---- concentration of the model - rule gap
    org_id = sp["OrgId"].to_numpy()[proper]
    concentration = []
    def org_info(o, contrib):
        return {"OrgId": int(org_id[org == o][0]), "n": int((org == o).sum()), "fold": int(fp[org == o][0]),
                "share_TP": round(float((yp[org == o] == TP).mean()), 3),
                "share_FP": round(float((yp[org == o] == 1).mean()), 3), "contribution": round(float(contrib[o]), 4)}

    # model - each org-free chain, and (post hoc, the cause of the comparator switch) LR chain - current chain
    gaps = [(name, models[name].argmax(1), rule) for rule in ["org-free chain", "LR chain"]
            for name in ["lgbm memory", "lgbm base+memory", "lgbm base"] if name in models]
    gaps.append(("LR chain", pred["LR chain"][proper], "org-free chain"))
    for name, a, rule in gaps:
        rule_p = pred[rule][proper]
        gap = macro_f1(yp, a) - macro_f1(yp, rule_p)
        # leave-one-org-out contributions; macro-F1 is not additive, so they do not sum to the gap
        contrib = gap - (without_each_org(yp, a, org) - without_each_org(yp, rule_p, org))
        order = np.argsort(-contrib)
        c = {"a": name, "b": rule, "gap": round(gap, 4),
             "contrib_sum_pos": round(float(contrib[contrib > 0].sum()), 4),
             "contrib_sum_neg": round(float(contrib[contrib < 0].sum()), 4),
             "per_fold": [round(macro_f1(yp[fp == k], a[fp == k]) - macro_f1(yp[fp == k], rule_p[fp == k]), 4)
                          for k in range(5)],
             "top_gainers": [org_info(o, contrib) for o in order[:5]],
             "top_losers": [org_info(o, contrib) for o in order[::-1][:5]]}
        # trims chosen on the same data: robustness readings, not tests. One-sided trims are shown for contrast
        # only (removing the top gainers always shrinks a gap); the two-sided trim is the reading.
        drops = []
        for kk in [3, 5, 10]:
            g, l_ = ~np.isin(org, order[:kk]), ~np.isin(org, order[::-1][:kk])
            drops += [(f"without top-{kk} gainers (one-sided)", g), (f"without top-{kk} losers (one-sided)", l_),
                      (f"without top-{kk} gainers and losers", g & l_)]
        drops.append(("without the top gainer's fold", fp != c["top_gainers"][0]["fold"]))
        for label, m in drops:
            d = paired_bootstrap(yp[m], a[m], rule_p[m], clusters=org[m], n_boot=N_BOOT)
            c[label] = [round(d["estimate"], 4), round(d["ci_low"], 4), round(d["ci_high"], 4)]
        concentration.append(c)
        print(c, flush=True)

    # ---- class weights chosen leave-one-fold-out (probability methods)
    weighted = {}
    probas = {**{k: v[proper] for k, v in proba.items()}, **models}
    for name, pr in probas.items():
        weighted[name], chosen = lofo_weights(yp, pr, fp)
        r = score(f"{name} (LOFO class weights)", "rule" if name in proba else "model", yp, weighted[name], None,
                  fp, org)
        r["weights_fp_tp_per_fold"] = chosen
        rows.append(r)
    for rule in ["org-free chain", "LR chain"]:
        for name in models:
            pair(f"{name} (LOFO class weights)", weighted[name], f"{rule} (LOFO class weights)", weighted[rule])
    pair("LR chain (LOFO class weights)", weighted["LR chain"], "org-free chain (LOFO class weights)",
         weighted["org-free chain"])

    # ---- TP-vs-rest AUC differences (org CI); the LR chain ranks at its log-loss alpha (as the current chain's row)
    auc_pairs = []
    for a, b in [("lgbm base+memory", "lgbm base"), ("lgbm base+memory", "lgbm memory"),
                 ("lgbm memory", "org-free chain"), ("lgbm base+memory", "org-free chain"),
                 ("lgbm base", "org-free chain"),
                 ("lgbm memory", "LR chain (alpha by log-loss)"), ("lgbm base+memory", "LR chain (alpha by log-loss)"),
                 ("lgbm base", "LR chain (alpha by log-loss)"),
                 ("LR chain (alpha by log-loss)", "org-free chain (alpha by log-loss)"),
                 ("LR chain", "org-free chain")]:
        if a in probas and b in probas:
            dd, ci = auc_diff(yp, probas[a][:, TP], probas[b][:, TP], org)
            auc_pairs.append({"a": a, "b": b, "tp_auc_diff": dd, "ci_org": ci})
            print(auc_pairs[-1], flush=True)

    # ---- fold table (fold variance)
    folds = []
    sizes = pd.Series(org).value_counts()
    for k in range(5):
        m = fp == k
        oc = pd.Series(org[m]).value_counts()
        folds.append({"fold": k, "n": int(m.sum()), "orgs": int(len(oc)),
                      "orgs_effective": round(effective_clusters(codes(org[m])), 1),
                      "tp_share": round(float((yp[m] == TP).mean()), 4),
                      "largest_org_share": round(float(oc.iloc[0] / m.sum()), 4),
                      **{r["name"]: r[f"fold{k}"] for r in rows if r["kind"] != "official reference"}})
    fold_tab = pd.DataFrame(folds)
    print(fold_tab.to_string(), flush=True)

    out = {"protocol": protocol, "fold_column": org_fold_column(seed), "n": int(proper.sum()),
           "orgs": int(len(sizes)), "orgs_effective": round(effective_clusters(org), 1),
           "coverage_other_orgs": coverage, "alpha": alphas, "alpha_oof": choices, "best_rule": best_rule,
           "scores": rows, "pairs": pairs, "concentration": concentration, "tp_auc_pairs": auc_pairs,
           "folds": folds,
           "fit_seconds": None if fit is None else {f"{m} {f}": round(float(s), 1) for (m, f), s in fit.items()},
           "n_boot": N_BOOT, "seconds": round(time.time() - start, 1)}
    name = "org_protocol" if seed == 0 else f"org_protocol_s{seed}"
    (RESULTS_DIR / f"{name}.json").write_text(json.dumps(out, indent=1, default=float), encoding="utf-8")
    pd.DataFrame(rows).to_csv(RESULTS_DIR / f"{name}.csv", index=False)
    print(pd.DataFrame(rows).drop(columns=[f"fold{k}" for k in range(5)] + ["weights_fp_tp_per_fold"],
                                  errors="ignore").to_string())
    print(f"done in {time.time() - start:.0f} s")


def summary():
    """Mean +- std over the seeds with results (org folds re-drawn; each org is still scored once per seed, so
    seeds are not independent evidence about the organizations)."""
    runs = {}
    for seed in [0, 1, 2]:
        path = RESULTS_DIR / ("org_protocol.json" if seed == 0 else f"org_protocol_s{seed}.json")
        if path.exists():
            runs[seed] = json.loads(path.read_text(encoding="utf-8"))
    first = runs[min(runs)]

    def agg(values):
        v = np.array(values, float)
        return {"per_seed": [round(float(x), 4) for x in v], "mean": round(float(v.mean()), 4),
                "std": round(float(v.std(ddof=1)), 4) if len(v) > 1 else None}

    def find(items, **kw):
        return next(i for i in items if all(i[k] == v for k, v in kw.items()))

    out = {"seeds": list(runs), "scores": {}, "pairs": {}, "tp_auc_pairs": {}, "concentration": {}}
    for r0 in first["scores"]:
        if r0["kind"] == "official reference":
            continue
        rs = [find(res["scores"], name=r0["name"]) for res in runs.values()]
        out["scores"][r0["name"]] = {m: agg([r[m] for r in rs]) for m in
                                     ["macro_f1", "fold_std", "tp_auc", "log_loss", "org_mean_macro_f1"]
                                     if all(r.get(m) is not None for r in rs)}
        if all(r.get("tp_auc_within_org") for r in rs):
            out["scores"][r0["name"]]["tp_auc_within_org"] = agg([r["tp_auc_within_org"]["mean"] for r in rs])
    for p0 in first["pairs"]:
        ps = [find(res["pairs"], a=p0["a"], b=p0["b"]) for res in runs.values()]
        out["pairs"][f"{p0['a']} - {p0['b']}"] = {**agg([p["diff"] for p in ps]),
                                                  "ci_org_per_seed": [p["ci_org"] for p in ps]}
    for p0 in first["tp_auc_pairs"]:
        ps = [find(res["tp_auc_pairs"], a=p0["a"], b=p0["b"]) for res in runs.values()]
        out["tp_auc_pairs"][f"{p0['a']} - {p0['b']}"] = {**agg([p["tp_auc_diff"] for p in ps]),
                                                         "ci_org_per_seed": [p["ci_org"] for p in ps]}
    for c0 in first["concentration"]:
        cs = [find(res["concentration"], a=c0["a"], b=c0["b"]) for res in runs.values()]
        key = c0["a"] if c0["b"] == "org-free chain" else f"{c0['a']} - {c0['b']}"
        out["concentration"][key] = {**{k: [c[k] for c in cs] for k in c0 if k == "gap" or
                                            k.startswith(("without", "contrib_sum"))},
                                         "top3_gainers": [[o["OrgId"] for o in c["top_gainers"][:3]] for c in cs],
                                         "top3_losers": [[o["OrgId"] for o in c["top_losers"][:3]] for c in cs],
                                         "per_fold": [c["per_fold"] for c in cs]}
    (RESULTS_DIR / "org_protocol_seeds.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    for n, v in out["scores"].items():
        extra = "".join(f"  {m} {v[m]['per_seed']}" for m in ["tp_auc", "tp_auc_within_org"] if m in v)
        print(f"{n:45s} F1 {v['macro_f1']['mean']:.4f} +- {v['macro_f1']['std']}  {v['macro_f1']['per_seed']}{extra}")
    for part in ["pairs", "tp_auc_pairs"]:
        for k, v in out[part].items():
            print(f"{part}: {k:75s} {v['mean']:+.4f} +- {v['std']}  {v['ci_org_per_seed']}")
    print(json.dumps(out["concentration"], indent=1))


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "summary":
        summary()
    else:
        main()
