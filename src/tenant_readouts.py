"""Organization protocol per tenant: paired per-organization readouts and the likelihood-ratio chain without widely
shared keys.

Usage (from the repository root, after src.org_protocol for the 3 fold draws, src.combiner org[_s1|_s2] --shares and
src.comparator):
    python -m src.tenant_readouts          # -> results/tenant_readouts.json
    python -m src.tenant_readouts attribution   # -> results/tenant_attribution.json (docs/stage5_attribution_design.md)

Design: docs/stage5_tenant_readouts_design.md (committed before the run). Organization protocol only (train-proper
incidents, organization folds, 3 fold draws); no test label is read.

A. Saved predictions only. Per draw and row: pooled macro-F1, organization-averaged macro-F1 and accuracy
   (organizations with at least 50 incidents), organization-averaged accuracy over all organizations, and mean
   within-organization TP-vs-rest ROC-AUC (organizations with at least 50 incidents and at least 5 TP and 5 non-TP, as
   src.org_protocol.within_org_auc); argmax and leave-one-fold-out class weights. Paired model minus comparator:
   mean per-organization difference with a percentile interval from re-sampling organizations and the shares of
   organizations where the model is higher / lower / tied; primary = the difference averaged over the three draws
   (same organizations in every draw), per-draw intervals secondary; splits by purity and size band.
B. The likelihood-ratio chain rebuilt with cross-organization keys carried by more than X organizations of the
   reference folds dropped (X in {10, 100}; src.comparator.drop_shared_keys), one alpha by pooled out-of-fold
   macro-F1, with the readouts of A, the paired pooled macro-F1 (organization-cluster bootstrap), what the drop
   removes, and the comparator's switch rule as a flag (the variants are never the headline comparator).
"""
import json
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from src.baselines import K, codes, level_counts
from src.comparator import TIE_MARGIN, X_SENS, choose_alpha, drop_shared_keys, fold_prior, pair
from src.config import PROCESSED_DIR, RESULTS_DIR, to_json
from src.entity_lookup import counted_levels
from src.memory import FAMILIES, build_links, incident_index
from src.memory_sets import load_inc, org_fold_column
from src.metrics import macro_f1
from src.models import load_common
from src.org_protocol import MIN_ORG, lofo_weights, lr_chain

TP = 2
SEEDS = [0, 1, 2]
N_BOOT_ORG = 2000
MIN_CLASS = 5
TP_AUC_TOL = 0.001
PURE = 0.9                      # largest grade share at or above this = a nearly single-grade organization
SIZE_BANDS = [(50, 200), (200, 1000), (1000, None)]
NAMED_ORGS = [62, 121, 243]
MODEL = "lgbm base+memory"
# comparators of the paired readouts: name for the decision readouts, names for TP-AUC (both alphas of a chain)
PAIRED = {"detset lookup": [],
          "org-free chain": ["org-free chain", "org-free chain (alpha by log-loss)"],
          "LR chain": ["LR chain", "LR chain (alpha by log-loss)"],
          "combiner (learned, shares)": ["combiner (learned, shares)"]}
for _x in X_SENS:
    PAIRED[f"LR chain without keys of > {_x} orgs"] = [f"LR chain without keys of > {_x} orgs",
                                                       f"LR chain without keys of > {_x} orgs (alpha by log-loss)"]


def org_groups(org):
    """Row indices of each organization code (org codes are 0..n-1)."""
    order = np.argsort(org, kind="stable")
    bounds = np.searchsorted(org[order], np.arange(org.max() + 2))
    return [order[bounds[o]:bounds[o + 1]] for o in range(org.max() + 1)]


def eligible(y, groups):
    """Organizations entering the organization-averaged macro-F1 and the within-organization TP-AUC."""
    f1_set = [o for o, g in enumerate(groups) if len(g) >= MIN_ORG]
    auc_set = [o for o in f1_set if MIN_CLASS <= (y[groups[o]] == TP).sum() <= len(groups[o]) - MIN_CLASS]
    return f1_set, auc_set


def per_org_f1(y, pred, groups, orgs):
    return np.array([macro_f1(y[groups[o]], pred[groups[o]]) for o in orgs])


def per_org_acc(y, pred, groups, orgs):
    return np.array([(y[groups[o]] == pred[groups[o]]).mean() for o in orgs])


def per_org_auc(y, p_tp, groups, orgs):
    return np.array([roc_auc_score(y[groups[o]] == TP, p_tp[groups[o]]) for o in orgs])


def paired_orgs(diff, seed=0):
    """Mean per-organization difference with a percentile interval over re-sampled organizations."""
    rng = np.random.default_rng(seed)
    means = diff[rng.integers(0, len(diff), (N_BOOT_ORG, len(diff)))].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return {"mean": round(float(diff.mean()), 4), "ci": [round(float(lo), 4), round(float(hi), 4)],
            "n_orgs": int(len(diff)), "share_higher": round(float((diff > 0).mean()), 3),
            "share_lower": round(float((diff < 0).mean()), 3), "share_tied": round(float((diff == 0).mean()), 3)}


def readouts(y, pred, proba, groups, f1_set, auc_set):
    out = {"macro_f1": round(macro_f1(y, pred), 4),
           "org_mean_macro_f1": round(float(per_org_f1(y, pred, groups, f1_set).mean()), 4),
           "org_mean_accuracy": round(float(per_org_acc(y, pred, groups, f1_set).mean()), 4),
           "org_mean_accuracy_all": round(float(per_org_acc(y, pred, groups, range(len(groups))).mean()), 4)}
    if proba is not None:
        out["tp_auc"] = round(float(roc_auc_score(y == TP, proba[:, TP])), 4)
        out["tp_auc_within_org"] = round(float(per_org_auc(y, proba[:, TP], groups, auc_set).mean()), 4)
    return out


def load_rows(seed, proper):
    """Saved organization-protocol predictions of one draw: {name: (pred, proba or None)} on train-proper rows."""
    suffix = "" if seed == 0 else f"_s{seed}"
    z = np.load(PROCESSED_DIR / "lookups" / f"org{suffix}_oof.npz")
    assert (z["rows"] == np.flatnonzero(proper)).all()
    rows = {"detset lookup": (z["pred__detset_lookup"].astype(int), None)}
    for name in ["smoothed detset", "org-free chain", "LR chain", "org-free chain (alpha by log-loss)",
                 "LR chain (alpha by log-loss)"]:
        p = z[f"proba__{name.replace(' ', '_')}"].astype(float)
        rows[name] = (p.argmax(1), p)
    for tag, name in [("base+memory", MODEL), ("memory", "lgbm memory"), ("base", "lgbm base")]:
        p = np.load(PROCESSED_DIR / f"oof_org{suffix}" / f"lgbm__{tag}.npy")
        rows[name] = (p.argmax(1), p)
    p = np.load(PROCESSED_DIR / "combiner" / f"org{suffix}-shares.npy")
    rows["combiner (learned, shares)"] = (p.argmax(1), p)
    return rows


def what_drop_removes(sp, links, lv_full, lv_k, proper, fold, org_ids, x):
    """Keys dropped per family (summed over the 5 scored folds) and the share of scored incidents that lose a level
    (references before, none after) or whose counts change."""
    keys = {name: 0 for name in links}
    lost = np.zeros(len(sp), bool)
    changed = np.zeros(len(sp), bool)
    for k in range(5):
        m = fold == k
        kept = drop_shared_keys(links, org_ids, proper & (fold != k), x)
        for name, lk in links.items():
            keys[name] += int(lk["key"].nunique() - kept[name]["key"].nunique())
            before, after = lv_full[name][m].sum(1) > 0, lv_k[k][name][m].sum(1) > 0
            lost[np.flatnonzero(m)[before & ~after]] = True
            changed[np.flatnonzero(m)[np.abs(lv_full[name][m] - lv_k[k][name][m]).sum(1) > 0]] = True
    return {"keys_dropped_over_folds": keys, "share_lose_a_level": round(float(lost[proper].mean()), 4),
            "share_counts_change": round(float(changed[proper].mean()), 4)}


def main():
    sp, y, _ = load_common()
    _, sig = load_inc()
    idx = incident_index()
    assert (idx["iid"].to_numpy() == sp["iid"].to_numpy()).all()
    y0 = np.maximum(y, 0)
    proper = sp["fold_official"].to_numpy() >= 0
    org_ids = sp["OrgId"].to_numpy()
    links = {f"xorg_{f}": build_links("entity", idx, cols) for f, cols in FAMILIES.items()}
    comp = json.loads((RESULTS_DIR / "comparator.json").read_text(encoding="utf-8"))["draws"]
    res = {"note": "docs/stage5_tenant_readouts_design.md; organization protocol, 3 fold draws, train-proper; no test.",
           "min_org_incidents": MIN_ORG, "min_class_auc": MIN_CLASS, "n_boot_org": N_BOOT_ORG, "pure_share": PURE,
           "draws": {}}
    diffs = {}                          # (comparison, metric) -> list of per-organization difference arrays per draw
    yp = y[proper]
    org = codes(org_ids[proper])
    oid = org_ids[proper]
    groups = org_groups(org)
    f1_set, auc_set = eligible(yp, groups)
    all_set = list(range(len(groups)))
    for seed in SEEDS:
        suffix = "" if seed == 0 else f"_s{seed}"
        fold = sp[org_fold_column(seed)].to_numpy()
        assert (proper == (fold >= 0)).all()
        fp = fold[proper]
        rows = load_rows(seed, proper)
        saved_alpha = json.loads((RESULTS_DIR / f"org_protocol{suffix}.json").read_text(encoding="utf-8"))["alpha"]
        assert round(macro_f1(yp, rows["LR chain"][0]), 4) == comp[str(seed)]["rows"]["LR chain"]["macro_f1"]

        # ---- B: LR chain without widely shared keys; the rebuild without a drop must reproduce the saved chain
        lv_sig = level_counts(codes(sig), y0, proper, fold, np.zeros(len(sp), bool))
        prior = fold_prior(y, proper, fold)
        lv_full = counted_levels(sp, links, fold)
        rebuilt = lr_chain({"sig": lv_sig, **lv_full}, prior, saved_alpha["LR chain"])[proper]
        assert np.allclose(rebuilt, rows["LR chain"][1], atol=1e-5), "LR chain not reproduced"
        sens = {}
        for x in X_SENS:
            lv_k = {k: counted_levels(sp, drop_shared_keys(links, org_ids, proper & (fold != k), x), fold)
                    for k in range(5)}

            def fn(a, lv_k=lv_k):
                out = np.zeros((len(sp), K))
                for k in range(5):
                    m = fold == k
                    out[m] = lr_chain({"sig": lv_sig, **lv_k[k]}, prior, a)[m]
                return out
            a_f1, a_ll, grid = choose_alpha(fn, yp, proper)
            name = f"LR chain without keys of > {x} orgs"
            p, p_ll = fn(a_f1)[proper], fn(a_ll)[proper]
            rows[name] = (p.argmax(1), p)
            rows[f"{name} (alpha by log-loss)"] = (p_ll.argmax(1), p_ll)
            sens[name] = {"alpha": a_f1, "alpha_log_loss": a_ll, "alpha_grid": grid,
                          **what_drop_removes(sp, links, lv_full, lv_k, proper, fold, org_ids, x)}
            print(seed, name, sens[name], flush=True)

        # ---- readouts per row: argmax and leave-one-fold-out class weights
        saved = {r["name"]: r for r in json.loads((RESULTS_DIR / f"org_protocol{suffix}.json")
                                                  .read_text(encoding="utf-8"))["scores"]}
        out_rows, weighted, repro = {}, {}, {}
        for name, (pred, proba) in rows.items():
            out_rows[name] = readouts(yp, pred, proba, groups, f1_set, auc_set)
            # rows that src.org_protocol scored must reproduce its organization-averaged numbers; the rule
            # probabilities are stored as float32 (ties can move a within-organization AUC in the 4th decimal),
            # so TP-AUC is checked to TP_AUC_TOL and the difference is recorded
            if name in saved:
                assert out_rows[name]["org_mean_macro_f1"] == saved[name]["org_mean_macro_f1"], name
                assert out_rows[name]["org_mean_accuracy_all"] == saved[name]["org_mean_accuracy"], name
                if proba is not None:
                    diff = out_rows[name]["tp_auc_within_org"] - saved[name]["tp_auc_within_org"]["mean"]
                    repro[name] = round(float(diff), 4)
                    assert abs(diff) <= TP_AUC_TOL, (name, diff)
            if proba is not None and "log-loss" not in name:
                weighted[name], _ = lofo_weights(yp, proba, fp)
                out_rows[name]["lofo_weights"] = readouts(yp, weighted[name], None, groups, f1_set, auc_set)
        d = {"n_orgs_f1": len(f1_set), "n_orgs_auc": len(auc_set), "n_orgs_all": len(all_set),
             "within_org_tp_auc_minus_saved": repro,
             "lr_without_shared": sens, "rows": out_rows}

        # ---- paired model minus comparator, per organization (argmax and LOFO class weights)
        m_pred, m_proba = rows[MODEL]
        paired = {}
        for comp_name, auc_names in PAIRED.items():
            c_pred = rows[comp_name][0]
            per = {"org_macro_f1": per_org_f1(yp, m_pred, groups, f1_set) - per_org_f1(yp, c_pred, groups, f1_set),
                   "org_accuracy": per_org_acc(yp, m_pred, groups, f1_set) - per_org_acc(yp, c_pred, groups, f1_set),
                   "org_accuracy_all": (per_org_acc(yp, m_pred, groups, all_set)
                                        - per_org_acc(yp, c_pred, groups, all_set))}
            if comp_name in weighted:
                per["org_macro_f1_lofo"] = (per_org_f1(yp, weighted[MODEL], groups, f1_set)
                                            - per_org_f1(yp, weighted[comp_name], groups, f1_set))
                per["org_accuracy_lofo"] = (per_org_acc(yp, weighted[MODEL], groups, f1_set)
                                            - per_org_acc(yp, weighted[comp_name], groups, f1_set))
            m_auc = per_org_auc(yp, m_proba[:, TP], groups, auc_set)
            for a_name in auc_names:
                tag = "tp_auc_within_org" + (" (log-loss alpha)" if "log-loss" in a_name else "")
                per[tag] = m_auc - per_org_auc(yp, rows[a_name][1][:, TP], groups, auc_set)
            key = f"{MODEL} - {comp_name}"
            paired[key] = {metric: paired_orgs(v) for metric, v in per.items()}
            for metric, v in per.items():
                diffs.setdefault((key, metric), []).append(v)
            if comp_name.startswith("LR chain without"):
                paired[key]["pooled_macro_f1"] = {"argmax": pair(yp, m_pred, c_pred, org),
                                                  "lofo": pair(yp, weighted[MODEL], weighted[comp_name], org)}
        d["paired"] = paired
        d["named_orgs"] = {int(o): {name: {c: round(float((rows[name][0][oid == o] == k).mean()), 3)
                                           for k, c in enumerate(["BP", "FP", "TP"])}
                                    for name in ["LR chain", *[f"LR chain without keys of > {x} orgs" for x in X_SENS],
                                                 MODEL]}
                           for o in NAMED_ORGS if (oid == o).any()}
        res["draws"][str(seed)] = d
        print(seed, pd.DataFrame(out_rows).T[["macro_f1", "org_mean_macro_f1", "org_mean_accuracy", "tp_auc",
                                              "tp_auc_within_org"]], flush=True)

    # ---- PRIMARY: per-organization differences averaged over the three draws, one organization bootstrap
    sets = {"org_macro_f1": f1_set, "org_accuracy": f1_set, "org_accuracy_all": all_set,
            "org_macro_f1_lofo": f1_set, "org_accuracy_lofo": f1_set}
    size = np.array([len(g) for g in groups])
    purity = np.array([np.bincount(yp[g], minlength=K).max() / len(g) for g in groups])
    primary = {}
    for (key, metric), v in diffs.items():
        mean_diff = np.mean(v, axis=0)
        r = paired_orgs(mean_diff)
        orgs = np.array(sets.get(metric, auc_set))
        if metric in ("org_macro_f1", "org_accuracy"):
            pure = purity[orgs] >= PURE
            r["by_purity"] = {f">= {PURE}": paired_orgs(mean_diff[pure]), f"< {PURE}": paired_orgs(mean_diff[~pure])}
            r["by_size"] = {}
            for lo, hi in SIZE_BANDS:
                m = (size[orgs] >= lo) & ((size[orgs] < hi) if hi else True)
                r["by_size"][f"{lo}-{hi - 1}" if hi else f">= {lo}"] = paired_orgs(mean_diff[m])
        primary.setdefault(key, {})[metric] = r
    res["primary_three_draw_per_org"] = primary

    # ---- three-draw summary of the rows, the pooled key-drop gaps and the comparator's switch rule as a flag
    res["three_draw"] = {}
    for name in res["draws"]["0"]["rows"]:
        s = {}
        for metric in ["macro_f1", "org_mean_macro_f1", "org_mean_accuracy", "org_mean_accuracy_all", "tp_auc",
                       "tp_auc_within_org"]:
            v = [res["draws"][str(sd)]["rows"][name].get(metric) for sd in SEEDS]
            if all(x is not None for x in v):
                s[metric] = {"draws": v, "mean": round(float(np.mean(v)), 4), "sd": round(float(np.std(v, ddof=1)), 4)}
        res["three_draw"][name] = s
    lr = np.array(res["three_draw"]["LR chain"]["macro_f1"]["draws"])
    flags = {}
    for x in X_SENS:
        name = f"LR chain without keys of > {x} orgs"
        v = np.array(res["three_draw"][name]["macro_f1"]["draws"])
        gaps = [res["draws"][str(sd)]["paired"][f"{MODEL} - {name}"]["pooled_macro_f1"]["argmax"]["diff"]
                for sd in SEEDS]
        flags[name] = {"minus_lr_chain_mean": round(float(v.mean() - lr.mean()), 4),
                       "higher_than_lr_chain_in_draws": int((v > lr).sum()),
                       "meets_switch_rule": bool(v.mean() - lr.mean() >= TIE_MARGIN and (v > lr).sum() >= 2),
                       "model_gap_pooled_argmax": {"draws": gaps, "mean": round(float(np.mean(gaps)), 4),
                                                   "sd": round(float(np.std(gaps, ddof=1)), 4)}}
    res["key_drop_switch_rule"] = flags
    (RESULTS_DIR / "tenant_readouts.json").write_text(to_json(res, indent=1, default=int), encoding="utf-8")
    print(to_json({k: {m: {kk: r[kk] for kk in ("mean", "ci", "share_higher", "share_lower")} for m, r in v.items()}
                   for k, v in primary.items()}, indent=1))
    print(to_json(flags, indent=1))


def tie_bounds(t, s):
    """Within one organization: share of (TP, non-TP) pairs with equal scores, and the AUC with ties counted as
    losses (strict) and as wins (optimistic)."""
    vals, inv = np.unique(s, return_inverse=True)
    pos = np.bincount(inv, weights=t.astype(float), minlength=len(vals))
    neg = np.bincount(inv, weights=(~t).astype(float), minlength=len(vals))
    below = np.cumsum(neg) - neg                              # non-TP strictly below each value
    pairs = pos.sum() * neg.sum()
    strict, ties = float((pos * below).sum()), float((pos * neg).sum())
    return ties / pairs, strict / pairs, (strict + ties) / pairs


def cause():
    """Post hoc cause readouts (design section 5): minority predictions in nearly single-grade organizations and ties
    in the within-organization TP-AUC; saved predictions only."""
    sp, y, _ = load_common()
    proper = sp["fold_official"].to_numpy() >= 0
    yp = y[proper]
    groups = org_groups(codes(sp["OrgId"].to_numpy()[proper]))
    f1_set, auc_set = eligible(yp, groups)
    dom = {o: int(np.bincount(yp[groups[o]], minlength=K).argmax()) for o in f1_set}
    pure = [o for o in f1_set if (yp[groups[o]] == dom[o]).mean() >= PURE]
    methods = [MODEL, "detset lookup", "LR chain", "org-free chain", "combiner (learned, shares)"]
    auc_methods = [MODEL, "LR chain", "LR chain (alpha by log-loss)", "org-free chain", "combiner (learned, shares)"]
    acc = {m: [] for m in methods}
    ties = {m: [] for m in auc_methods}
    for seed in SEEDS:
        rows = load_rows(seed, proper)
        for m in methods:
            pred = rows[m][0]
            per = []
            for o in pure:
                g = groups[o]
                yd, pd_ = yp[g] == dom[o], pred[g]
                present = np.bincount(yp[g], minlength=K) > 0
                absent_pred = int(((np.bincount(pd_, minlength=K) > 0) & ~present).sum())
                cm = np.bincount(yp[g] * K + pd_, minlength=K * K).reshape(K, K).astype(float)
                tp_k, prec_d, rec_d = np.diag(cm), cm.sum(0), cm.sum(1)
                f1_k = np.where(prec_d + rec_d > 0, 2 * tp_k / np.maximum(prec_d + rec_d, 1), 0.0)
                per.append([(pd_ != dom[o]).mean(), (pd_[yd] == dom[o]).mean(),
                            (pd_[~yd] == yp[g][~yd]).mean() if (~yd).any() else np.nan, (~yd).sum(),
                            (pd_ != dom[o]).sum(), len(g), absent_pred, f1_k[present].mean(),
                            macro_f1(yp[g], pd_)])
            acc[m].append(np.array(per, float))
        for m in auc_methods:
            p = rows[m][1][:, TP]
            ties[m].append(np.array([tie_bounds(yp[groups[o]] == TP, p[groups[o]]) for o in auc_set]))
    out = {"note": "post hoc, docs/stage5_tenant_readouts_design.md section 5; saved predictions, no test.",
           "pure_orgs": len(pure), "auc_orgs": len(auc_set), "minority": {}, "ties": {}}
    for m in methods:
        a = np.mean(acc[m], axis=0)                           # orgs x fields, averaged over draws
        out["minority"][m] = {
            "org_mean_share_predicted_non_dominant": round(float(a[:, 0].mean()), 4),
            "org_mean_recall_dominant": round(float(a[:, 1].mean()), 4),
            "org_mean_accuracy_on_minority_incidents": round(float(np.nanmean(a[:, 2])), 4),
            "pooled_share_predicted_non_dominant": round(float(a[:, 4].sum() / a[:, 5].sum()), 4),
            "minority_incidents_share": round(float(a[:, 3].sum() / a[:, 5].sum()), 4),
            "org_mean_absent_grades_predicted": round(float(a[:, 6].mean()), 3),
            "org_mean_macro_f1_true_grades_only": round(float(a[:, 7].mean()), 4),
            "org_mean_macro_f1": round(float(a[:, 8].mean()), 4)}
        acc[m] = a
    for m in auc_methods:
        a = np.mean(ties[m], axis=0)
        out["ties"][m] = {"org_mean_tied_pair_share": round(float(a[:, 0].mean()), 4),
                          "org_mean_auc_strict": round(float(a[:, 1].mean()), 4),
                          "org_mean_auc_ties_half": round(float((a[:, 1] + a[:, 0] / 2).mean()), 4),
                          "org_mean_auc_optimistic": round(float(a[:, 2].mean()), 4)}
    # model minus lookup on these organizations: per-organization macro-F1 over true grades only, with an interval
    for metric, col in [("macro_f1", 8), ("macro_f1_true_grades_only", 7), ("absent_grades_predicted", 6)]:
        out["minority"][f"{MODEL} - detset lookup, {metric}"] = paired_orgs(acc[MODEL][:, col] - acc["detset lookup"][:, col])
    # (a3): the same absent-grade readout on organizations with at least 1,000 incidents
    big = [o for o in f1_set if len(groups[o]) >= 1000]
    per_big = {m: [] for m in (MODEL, "detset lookup")}
    for seed in SEEDS:
        rows = load_rows(seed, proper)
        for m in per_big:
            pred = rows[m][0]
            vals = []
            for o in big:
                g = groups[o]
                present = np.bincount(yp[g], minlength=K) > 0
                cm = np.bincount(yp[g] * K + pred[g], minlength=K * K).reshape(K, K).astype(float)
                denom = cm.sum(0) + cm.sum(1)
                f1_k = np.where(denom > 0, 2 * np.diag(cm) / np.maximum(denom, 1), 0.0)
                vals.append([int(((np.bincount(pred[g], minlength=K) > 0) & ~present).sum()), f1_k[present].mean(),
                             macro_f1(yp[g], pred[g])])
            per_big[m].append(np.array(vals, float))
    b_m, b_l = np.mean(per_big[MODEL], axis=0), np.mean(per_big["detset lookup"], axis=0)
    out["size >= 1000"] = {"n_orgs": len(big),
                           "org_mean_absent_grades_predicted": {MODEL: round(float(b_m[:, 0].mean()), 3),
                                                                "detset lookup": round(float(b_l[:, 0].mean()), 3)},
                           **{f"{MODEL} - detset lookup, {metric}": paired_orgs(b_m[:, c] - b_l[:, c])
                              for metric, c in [("macro_f1", 2), ("macro_f1_true_grades_only", 1),
                                                ("absent_grades_predicted", 0)]}}
    (RESULTS_DIR / "tenant_readouts_cause.json").write_text(to_json(out, indent=1), encoding="utf-8")
    print(to_json(out, indent=1))


def attribution():
    """Within-organization TP-AUC edge on new organizations, split between content and memory
    (docs/stage5_attribution_design.md; saved organization-protocol predictions only, no test, nothing fitted)."""
    sp, y, _ = load_common()
    proper = sp["fold_official"].to_numpy() >= 0
    yp = y[proper]
    groups = org_groups(codes(sp["OrgId"].to_numpy()[proper]))
    _, auc_set = eligible(yp, groups)
    assert len(auc_set) == 676, len(auc_set)
    stored = json.loads((RESULTS_DIR / "tenant_readouts.json").read_text(encoding="utf-8"))
    names = {"bm": MODEL, "base": "lgbm base", "mem": "lgbm memory", "lr": "LR chain",
             "lr_ll": "LR chain (alpha by log-loss)"}
    pairs = {"(a) content + memory minus content-only": ("bm", "base"),
             "(c) content + memory minus memory-only": ("bm", "mem"),
             "(b) content-only minus LR chain": ("base", "lr"),
             "(b) content-only minus LR chain (log-loss alpha)": ("base", "lr_ll"),
             "(d) memory-only minus LR chain": ("mem", "lr"),
             "(d) memory-only minus LR chain (log-loss alpha)": ("mem", "lr_ll"),
             "check: content + memory minus LR chain": ("bm", "lr")}
    per_draw = {}
    out = {"note": "docs/stage5_attribution_design.md; organization protocol, 3 fold draws, train-proper; no test; "
                   "intervals re-sample organizations (spread over tenants, not fold-model variance)",
           "n_orgs_auc": len(auc_set), "draws": {}}
    for seed in SEEDS:
        rows = load_rows(seed, proper)
        a = {k: per_org_auc(yp, rows[n][1][:, TP], groups, auc_set) for k, n in names.items()}
        for k, n in names.items():          # reproduce the stored organization-averaged within-organization TP-AUC
            ref = stored["three_draw"][n]["tp_auc_within_org"]["draws"][SEEDS.index(seed)]
            tol = 5e-5 if n.startswith("lgbm") else TP_AUC_TOL
            assert len(a[k]) == 676 and abs(round(float(a[k].mean()), 4) - ref) <= tol, (seed, n, a[k].mean(), ref)
        ties = {}
        for k, n in names.items():
            tb = np.array([tie_bounds(yp[groups[o]] == TP, rows[n][1][groups[o], TP]) for o in auc_set])
            ties[n] = {"tied_pair_share": round(float(tb[:, 0].mean()), 4), "auc_strict": round(float(tb[:, 1].mean()), 4),
                       "auc_ties_half": round(float(a[k].mean()), 4), "auc_optimistic": round(float(tb[:, 2].mean()), 4)}
        m = {k: float(a[k].mean()) for k in names}
        edge = m["bm"] - m["lr"]
        assert edge > 0, (seed, edge)
        c_alone, m_alone = m["base"] - m["lr"], m["mem"] - m["lr"]
        joint_c, joint_m = m["bm"] - m["mem"], m["bm"] - m["base"]          # increments over the other family
        d = {"tp_auc_within_org": {n: round(m[k], 4) for k, n in names.items()}, "ties": ties,
             "shares_of_edge_ties_half": {"content_alone": round(c_alone / edge, 3), "memory_alone": round(m_alone / edge, 3),
                                          "shapley_content": round((c_alone + joint_c) / 2 / edge, 3),
                                          "shapley_memory": round((m_alone + joint_m) / 2 / edge, 3)},
             "paired": {}}
        for label, (u, v) in pairs.items():
            diff = a[u] - a[v]
            per_draw.setdefault(label, []).append(diff)
            d["paired"][label] = paired_orgs(diff)
        out["draws"][str(seed)] = d
    out["primary_three_draw_per_org"] = {label: paired_orgs(np.mean(v, axis=0)) for label, v in per_draw.items()}
    check = out["primary_three_draw_per_org"]["check: content + memory minus LR chain"]["mean"]
    ref = stored["primary_three_draw_per_org"][f"{MODEL} - LR chain"]["tp_auc_within_org"]["mean"]
    assert abs(check - ref) <= 1e-4, (check, ref)
    suffixes = ["", "_s1", "_s2"]
    pooled = []
    for sfx in suffixes:                    # stored pooled pairs (organization intervals), cited, not recomputed
        tp = json.loads((RESULTS_DIR / f"org_protocol{sfx}.json").read_text(encoding="utf-8"))["tp_auc_pairs"]
        hit = [r for r in tp if r["a"] == MODEL and r["b"] == "lgbm base"]
        assert len(hit) == 1
        pooled.append(hit[0])
    out["pooled_a_stored"] = pooled
    prim = out["primary_three_draw_per_org"]
    sep = {lab: bool(prim[lab]["ci"][0] > 0 or prim[lab]["ci"][1] < 0) for lab in prim}
    three = {n: float(np.mean([out["draws"][str(sd)]["ties"][n]["auc_ties_half"] for sd in SEEDS])) for n in names.values()}
    chain_opt = float(np.mean([out["draws"][str(sd)]["ties"]["LR chain"]["auc_optimistic"] for sd in SEEDS]))
    out["wording_rule"] = {
        "a_separated": sep["(a) content + memory minus content-only"],
        "c_separated": sep["(c) content + memory minus memory-only"],
        "content_share_range": [min(out["draws"][str(sd)]["shares_of_edge_ties_half"]["content_alone"] for sd in SEEDS),
                                max(out["draws"][str(sd)]["shares_of_edge_ties_half"]["content_alone"] for sd in SEEDS)],
        "memory_share_range": [min(out["draws"][str(sd)]["shares_of_edge_ties_half"]["memory_alone"] for sd in SEEDS),
                               max(out["draws"][str(sd)]["shares_of_edge_ties_half"]["memory_alone"] for sd in SEEDS)],
        "pooled_a_separated_in_any_draw": any(r["ci_org"][0] > 0 for r in pooled),
        "tie_clause_content": bool(three["lgbm base"] <= chain_opt),
        "tie_clause_memory": bool(three["lgbm memory"] <= chain_opt),
        "lr_chain_optimistic_three_draw": round(chain_opt, 4)}
    (RESULTS_DIR / "tenant_attribution.json").write_text(to_json(out, indent=1), encoding="utf-8")
    print(to_json({"primary": {k: {kk: v[kk] for kk in ("mean", "ci")} for k, v in prim.items()},
                   "rule": out["wording_rule"]}, indent=1))


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "cause":
        cause()
    elif len(sys.argv) > 1 and sys.argv[1] == "attribution":
        attribution()
    else:
        main()
