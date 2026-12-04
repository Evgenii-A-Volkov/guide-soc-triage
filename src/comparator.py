"""Stage 4: a better organization-free comparator for the organization protocol.

Usage (from the repository root, after src.org_protocol for the 3 fold draws and src.combiner org[_s1|_s2] --shares):
    python -m src.comparator          # -> results/comparator.json

Design: docs/stage4_comparator_design.md (committed before any number). Organization protocol only (train-proper
incidents, organization folds, 3 fold draws); no test.

Rules compared, each rebuilt from the org-protocol levels of each fold draw:
    current chain     smoothed detector set -> cross-org IP -> account -> device, file, url, mail, cloud_app, registry,
                      each level shrunk toward the previous one (src.org_protocol.chain); checked against the saved
                      proba__org-free_chain before any new readout
    LR chain          log p = log p_detset + sum over the 8 levels of [log p_L - log pi], every level shrunk toward the
                      reference prior pi, one alpha; a key with the population mix contributes nothing
    current chain without widely shared keys (sensitivity, X in {10, 100}): cross-org keys carried by more than X
                      organizations among the reference folds of the scored fold are dropped
References: the learned combiner (results/combiner_org*-shares.json, its OOF in data/processed/combiner/) and LightGBM
base+memory on the same rows.
"""
import json
import time

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from src.baselines import ALPHAS, K, codes, level_counts, smooth
from src.config import PROCESSED_DIR, RESULTS_DIR
from src.entity_lookup import counted_levels
from src.memory import FAMILIES, build_links, incident_index
from src.memory_sets import load_inc, org_fold_column
from src.metrics import log_loss, macro_f1, paired_bootstrap
from src.models import load_common
from src.org_protocol import XORG_CHAIN, chain, lofo_weights

TP = 2
SEEDS = [0, 1, 2]
X_SENS = [10, 100]
NAMED_ORGS = [62, 121, 243]
N_BOOT = 1000
TIE_MARGIN = 0.005


def lr_chain(lv, prior, alpha, order=XORG_CHAIN):
    """Likelihood-ratio chain: p proportional to p_detset * prod over levels of (p_L / pi), each p_L shrunk toward pi."""
    logp = np.log(smooth(lv["sig"], prior, alpha))
    lpi = np.log(prior)
    for name in order:
        logp += np.log(smooth(lv[name], prior, alpha)) - lpi
    logp -= logp.max(axis=1, keepdims=True)
    p = np.exp(logp)
    return p / p.sum(axis=1, keepdims=True)


def fold_prior(y, proper, fold):
    prior = np.zeros((len(fold), K))
    for k in range(5):
        ref = proper & (fold != k)
        prior[fold == k] = np.bincount(y[ref], minlength=K) / ref.sum()
    return prior


def drop_shared_keys(links, org_of_iid, ref_mask_iid, x):
    """Links without the keys carried by more than x organizations among the reference incidents."""
    out = {}
    for name, lk in links.items():
        r = lk[ref_mask_iid[lk["iid"].to_numpy()]]
        n_org = pd.Series(org_of_iid[r["iid"].to_numpy()]).groupby(r["key"].to_numpy()).nunique()
        bad = n_org.index[n_org > x]
        out[name] = lk[~lk["key"].isin(bad)]
    return out


def choose_alpha(fn, yp, proper):
    ch = {}
    for a in ALPHAS:
        p = fn(a)[proper]
        ch[a] = {"macro_f1": round(macro_f1(yp, p.argmax(1)), 4), "log_loss": round(log_loss(yp, p), 4)}
    a_f1 = max(ch, key=lambda a: ch[a]["macro_f1"])
    a_ll = min(ch, key=lambda a: ch[a]["log_loss"])
    return a_f1, a_ll, ch


def readout(name, yp, p, fp, org):
    a = p.argmax(1)
    w, chosen = lofo_weights(yp, p, fp)
    return {"rule": name, "macro_f1": round(macro_f1(yp, a), 4), "macro_f1_lofo_weights": round(macro_f1(yp, w), 4),
            "log_loss": round(log_loss(yp, p), 4), "tp_auc": round(float(roc_auc_score(yp == TP, p[:, TP])), 4)}, a, w


def pair(yp, a, b, org):
    d = paired_bootstrap(yp, a, b, clusters=org, n_boot=N_BOOT)
    return {"diff": round(d["estimate"], 4), "ci_org": [round(d["ci_low"], 4), round(d["ci_high"], 4)]}


def main():
    t0 = time.time()
    sp, y, _ = load_common()
    _, sig = load_inc()
    idx = incident_index()
    assert (idx["iid"].to_numpy() == sp["iid"].to_numpy()).all()
    y0 = np.maximum(y, 0)
    links = {f"xorg_{f}": build_links("entity", idx, cols) for f, cols in FAMILIES.items()}
    org_ids = sp["OrgId"].to_numpy()
    proper = sp["fold_official"].to_numpy() >= 0
    res = {"note": "docs/stage4_comparator_design.md; organization protocol, 3 fold draws, train-proper; no test.",
           "draws": {}}
    for seed in SEEDS:
        suffix = "" if seed == 0 else f"_s{seed}"
        fold = sp[org_fold_column(seed)].to_numpy()
        assert (proper == (fold >= 0)).all()
        none = np.zeros(len(sp), bool)
        lv = {"sig": level_counts(codes(sig), y0, proper, fold, none)}
        lv.update(counted_levels(sp, links, fold))
        prior = fold_prior(y, proper, fold)
        yp, fp, org = y[proper], fold[proper], codes(org_ids)[proper]
        oid = org_ids[proper]
        rec = json.loads((RESULTS_DIR / f"org_protocol{suffix}.json").read_text(encoding="utf-8"))["alpha"]
        z = np.load(PROCESSED_DIR / "lookups" / f"org{suffix}_oof.npz")
        cur = chain(lv, prior, rec["org-free chain"])
        assert np.allclose(cur[proper], z["proba__org-free_chain"], atol=1e-6), "current chain not reproduced"
        r = {"alpha_current": rec["org-free chain"], "reproduction_max_abs_diff":
             float(np.abs(cur[proper] - z["proba__org-free_chain"]).max())}
        # LR chain: one alpha by pooled OOF macro-F1; log-loss alpha recorded and used for a ranking row
        a_f1, a_ll, ch = choose_alpha(lambda a: lr_chain(lv, prior, a), yp, proper)
        r["lr_alpha_grid"], r["lr_alpha"], r["lr_alpha_log_loss"] = ch, a_f1, a_ll
        r["lr_log_loss_alpha_at_grid_edge"] = bool(a_ll in (ALPHAS[0], ALPHAS[-1]))
        p_lr = lr_chain(lv, prior, a_f1)[proper]
        p_lr_ll = lr_chain(lv, prior, a_ll)[proper]
        # sensitivity: current chain without keys carried by > X organizations of the reference folds
        sens = {}
        for x in X_SENS:
            p_x = np.full((len(sp), K), np.nan)
            lv_k = {}
            for k in range(5):
                ref_iid = proper & (fold != k)
                lk = drop_shared_keys(links, org_ids, ref_iid, x)
                lv_k[k] = counted_levels(sp, lk, fold)
            def fn(a, x=x):
                out = np.zeros((len(sp), K))
                for k in range(5):
                    m = fold == k
                    lvx = {"sig": lv["sig"], **{n: v for n, v in lv_k[k].items()}}
                    out[m] = chain(lvx, prior, a)[m]
                return out
            ax, _, chx = choose_alpha(fn, yp, proper)
            sens[x] = (fn(ax)[proper], ax, chx)
            print(seed, "sensitivity", x, f"{time.time() - t0:.0f} s", flush=True)
        model = np.load(PROCESSED_DIR / f"oof_org{suffix}" / "lgbm__base+memory.npy")
        comb = np.load(PROCESSED_DIR / "combiner" / f"org{suffix}-shares.npy")
        rows, pred, predw = {}, {}, {}
        for name, p in [("current chain", cur[proper]), ("LR chain", p_lr),
                        *[(f"current chain without keys of > {x} orgs", sens[x][0]) for x in X_SENS],
                        ("combiner (learned, shares)", comb), ("lgbm base+memory", model)]:
            rows[name], pred[name], predw[name] = readout(name, yp, p, fp, org)
        rows["LR chain (alpha by log-loss, ranking)"] = {"tp_auc": round(float(roc_auc_score(yp == TP, p_lr_ll[:, TP])), 4),
                                                         "log_loss": round(log_loss(yp, p_lr_ll), 4)}
        r["rows"] = rows
        r["sensitivity_alpha"] = {x: sens[x][1] for x in X_SENS}
        r["pairs"] = {}
        for b in ["current chain", "LR chain", *[f"current chain without keys of > {x} orgs" for x in X_SENS],
                  "combiner (learned, shares)"]:
            r["pairs"][f"lgbm base+memory - {b}"] = {"argmax": pair(yp, pred["lgbm base+memory"], pred[b], org),
                                                    "lofo": pair(yp, predw["lgbm base+memory"], predw[b], org)}
        for a_name, b_name in [("LR chain", "current chain"), ("combiner (learned, shares)", "current chain"),
                               ("combiner (learned, shares)", "LR chain")]:
            r["pairs"][f"{a_name} - {b_name}"] = {"argmax": pair(yp, pred[a_name], pred[b_name], org),
                                                  "lofo": pair(yp, predw[a_name], predw[b_name], org)}
        r["named_orgs"] = {int(o): {name: {c: round(float((pred[name][oid == o] == k).mean()), 3)
                                           for k, c in enumerate(["BP", "FP", "TP"])}
                                    for name in ["current chain", "LR chain", "lgbm base+memory"]}
                           for o in NAMED_ORGS if (oid == o).any()}
        res["draws"][str(seed)] = r
        print(seed, {k: v["macro_f1"] for k, v in rows.items() if "macro_f1" in v}, f"{time.time() - t0:.0f} s",
              flush=True)
    # selection rule (design section 4) and spread
    f1 = {name: [res["draws"][str(s)]["rows"][name]["macro_f1"] for s in SEEDS]
          for name in ["current chain", "LR chain", "combiner (learned, shares)", "lgbm base+memory",
                       *[f"current chain without keys of > {x} orgs" for x in X_SENS]]}
    res["three_draw"] = {n: {"mean": round(float(np.mean(v)), 4), "sd": round(float(np.std(v, ddof=1)), 4), "draws": v}
                         for n, v in f1.items()}
    lr, cu = np.array(f1["LR chain"]), np.array(f1["current chain"])
    switch = bool(lr.mean() - cu.mean() >= TIE_MARGIN and (lr > cu).sum() >= 2)
    res["selection"] = {"lr_minus_current_mean": round(float(lr.mean() - cu.mean()), 4),
                        "lr_higher_in_draws": int((lr > cu).sum()), "headline_switches_to_lr_chain": switch,
                        "headline_rule": "LR chain" if switch else "current chain"}
    res["seconds"] = round(time.time() - t0, 1)
    (RESULTS_DIR / "comparator.json").write_text(json.dumps(res, indent=1, default=int), encoding="utf-8")
    print(json.dumps(res["three_draw"], indent=1), json.dumps(res["selection"]), "done", res["seconds"], "s")


if __name__ == "__main__":
    main()
