"""Stage-2 summary: memory vs learning by protocol, from saved predictions only (no fitting; post hoc
on test labels already read, plus the new test readouts listed in docs/test_set_use.md row 8).

Usage (from the repository root, after src.entity_lookup, src.org_protocol summary and src.combiner):
    python -m src.stage2_summary

Output: results/stage2_table.csv (the one table), results/stage2_summary.json (the table and the sections below).

1. Table: for every protocol and evaluation set, the (OrgId, detector set) lookup, the best counting rule (smoothed
   content + entity chain, src.entity_lookup; org protocol: the likelihood-ratio org-free chain, docs/stage4_comparator_design.md) and the learned model, with macro-F1,
   the model's paired margins over both (org-cluster bootstrap CIs; official CV also by alert component) and the
   fold mean +- std where there are folds. Validation columns: official calibration slice, temporal train post (June
   13-17 incidents of train). Test columns: official test (run once, pre-registered; three pairings, see
   src.entity_lookup), temporal test post. Org protocol: three fold draws (mean +- std; no test column yet).
   Models: official = the Optuna-tuned LightGBM of src.final (calibration / test) and nested-CV LightGBM base+memory
   (CV); temporal = LightGBM fit at the cut with past-only memory (src.temporal MAIN); org = LightGBM base+memory.
2. Disagreements, temporal test post, model vs smoothed c+e: per-class F1 difference and the rows where they disagree
   by true class and by direction (rule -> model), with org-cluster CIs.
3. Memory ablations on CV: LightGBM without per-key max / min, without cross-org memory of the six non-account / IP
   families, keys + account / IP only, logistic regression on memory (150,000-row sample per fold), each minus
   LightGBM on all memory; and the same-sources pairs against the "smoothed all" chain.
4. TP recall at equal precision, symmetric: both the model and the rule (smoothed c+e probabilities) get a TP
   threshold set on the validation set at the rule's own argmax TP precision; recall and precision differences with
   org-cluster CIs (official plain/plain, temporal d = 0, 1, 3, 7). Operating-point check (descriptive, thresholds
   set on the evaluated rows): the rule's best recall at the model's realized precision, and average precision of
   both scores - is the recall gain more than a slightly different precision?
5. Learned combiner (src.combiner) next to the chain and the memory models: log-loss, TP-vs-rest AUC, macro-F1 at
   argmax and with class weights chosen leave-one-fold-out, paired differences, disagreement rates.
6. Content vs all features for TP ranking (context for Baklizi et al., github.com/moh1984/soc-triage-audit: incident
   TP-vs-rest ROC-AUC official 0.9695, temporal 0.957, org hold-out 0.719 "all" vs 0.603 content-only; binary row
   model, other splits): our LightGBM base (content) vs base+memory, TP-AUC with org-cluster CIs.
7. Duplicate-disagreement bound: incidents of one organization with exactly the same evidence rows (src.by_slice
   anchors) but different grades. Any predictor that gives identical evidence the same grade errs on the minority
   grades of such groups; the bound is the macro-F1 of the best such predictor on train-proper (each group gets its
   majority grade, in sample; every other incident counted as right). A loose bound, not a noise ceiling: singletons
   are treated as error-free, and minority grades may be driven by time rather than noise.
"""
import json
import time

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score

from src.baselines import codes
from src.by_slice import TP, load_anchors, threshold_at_precision, tp_precision
from src.config import PROCESSED_DIR, RESULTS_DIR, to_json
from src.label_delay import CUT
from src.metrics import CLASSES, log_loss, macro_f1, paired_bootstrap
from src.models import load_common
from src.org_protocol import auc_diff, lofo_weights
from src.temporal import MAIN

N_BOOT = 1000
DELAYS = [0, 1, 3, 7]
L = PROCESSED_DIR / "lookups"


def ci(d):
    return [round(d["ci_low"], 4), round(d["ci_high"], 4)]


class Ctx:
    def __init__(self):
        self.sp, self.y, _ = load_common()
        self.n = len(self.sp)
        self.org = codes(self.sp["OrgId"].to_numpy())
        self.comp = self.sp["component_all"].to_numpy()
        self.fold = self.sp["fold_official"].to_numpy()
        self.proper = self.fold >= 0
        self.calib = self.sp["calib"].to_numpy()
        self.test = (self.sp["split"] == "test").to_numpy()
        self.post = self.sp["first_day"].to_numpy() >= CUT
        self.t_idx = np.load(PROCESSED_DIR / "temporal" / "targets.npy")

    def full(self, rows, arr):
        out = np.full((self.n,) + arr.shape[1:], np.nan)
        out[rows] = arr
        return out

    def rule(self, evalset, rung):
        """Full-length hard predictions (-1 = not scored) and probabilities (NaN) of a saved rung."""
        z = np.load(L / f"{evalset}.npz")
        pred = z[f"pred__{rung}"].astype(int)
        key = f"proba__{rung}"
        return pred, (self.full(z["rows"], z[key].astype(float)) if key in z.files else None)


def table(c):
    y, rows = c.y, []

    def add(protocol, evalset, column, pairing, mask, model_p, look_p, rule_p, folds=None, clusters=("org",)):
        yy, mp, lp, rp = y[mask], model_p[mask], look_p[mask], rule_p[mask]
        assert (mp >= 0).all() and (lp >= 0).all() and (rp >= 0).all()
        r = {"protocol": protocol, "evaluation": evalset, "column": column, "pairing": pairing, "n": int(mask.sum()),
             "lookup_f1": round(macro_f1(yy, lp), 4), "rule_f1": round(macro_f1(yy, rp), 4),
             "model_f1": round(macro_f1(yy, mp), 4)}
        for cl in clusters:
            cc = (c.org if cl == "org" else c.comp)[mask]
            for name, b in [("lookup", lp), ("rule", rp)]:
                d = paired_bootstrap(yy, mp, b, clusters=cc, n_boot=N_BOOT)
                r[f"model_minus_{name}"] = round(d["estimate"], 4)
                r[f"model_minus_{name}_ci_{cl}"] = ci(d)
        if folds is not None:
            f = folds[mask]
            per = [macro_f1(yy[f == k], mp[f == k]) for k in range(5)]
            r["model_fold_mean"], r["model_fold_std"] = round(float(np.mean(per)), 4), round(float(np.std(per, ddof=1)), 4)
        rows.append(r)
        print({k: r[k] for k in ["protocol", "evaluation", "pairing", "lookup_f1", "rule_f1", "model_f1",
                                 "model_minus_rule"]}, flush=True)

    # official CV
    look, _ = c.rule("train_OOF", "lookup")
    rl, _ = c.rule("train_OOF", "smoothed c+e")
    m = np.full(c.n, -1)
    m[c.proper] = np.load(PROCESSED_DIR / "oof" / "lgbm__base+memory.npy").argmax(1)
    add("official", "CV out-of-fold", "validation", "same memory", c.proper, m, look, rl, c.fold, ("org", "comp"))
    # official calibration (validation) and test, three pairings
    for split, mask in [("calibration", c.calib), ("test", c.test)]:
        for pairing, mem, rmem in [("registered", "blind", "plain"), ("plain/plain", "plain", "plain"),
                                   ("blind/blind", "blind", "blind")]:
            m = np.full(c.n, -1)
            m[mask] = np.load(PROCESSED_DIR / "final" / f"{'calib' if split == 'calibration' else 'test'}__"
                                                         f"lgbm_tuned__{mem}.npy").argmax(1)
            look, _ = c.rule(f"{split}_{rmem}", "lookup")
            rl, _ = c.rule(f"{split}_{rmem}", "smoothed c+e")
            add("official", split, "validation" if split == "calibration" else "test", pairing, mask, m, look, rl,
                clusters=("org", "comp"))
    # temporal: train post (validation), test post (test)
    for d in DELAYS:
        mp = c.full(c.t_idx, np.load(PROCESSED_DIR / "temporal" / f"d{d}__{MAIN[0]}__base+memory.npy"))
        m = np.where(np.isnan(mp[:, 0]), -1, np.nan_to_num(mp).argmax(1))
        for part, mask, col in [("train post", c.proper & c.post, "validation"), ("test post", c.test & c.post, "test")]:
            look, _ = c.rule(f"temporal_d{d}_{part.replace(' ', '_')}", "lookup")
            rl, _ = c.rule(f"temporal_d{d}_{part.replace(' ', '_')}", "smoothed c+e")
            add(f"temporal d{d}", part, col, "same memory", mask, m, look, rl)
    # organization protocol (three fold draws; numbers from src.org_protocol)
    seeds = json.loads((RESULTS_DIR / "org_protocol_seeds.json").read_text(encoding="utf-8"))
    sc, pr = seeds["scores"], seeds["pairs"]
    rows.append({"protocol": "organization (3 fold draws)", "evaluation": "CV out-of-fold", "column": "validation",
                 "pairing": "memory from other orgs", "n": None,
                 "lookup_f1": sc["detset lookup"]["macro_f1"]["mean"], "rule_f1": sc["LR chain"]["macro_f1"]["mean"],
                 "model_f1": sc["lgbm base+memory"]["macro_f1"]["mean"],
                 "model_f1_std_over_draws": sc["lgbm base+memory"]["macro_f1"]["std"],
                 "model_minus_lookup": pr["lgbm base+memory - detset lookup"]["mean"],
                 "model_minus_lookup_ci_org_per_draw": pr["lgbm base+memory - detset lookup"]["ci_org_per_seed"],
                 "model_minus_rule": pr["lgbm base+memory - LR chain"]["mean"],
                 "model_minus_rule_ci_org_per_draw": pr["lgbm base+memory - LR chain"]["ci_org_per_seed"],
                 # the counting chain was this row's rule until docs/stage4_comparator_design.md (section 8) switched
                 "counting_chain_f1": sc["org-free chain"]["macro_f1"]["mean"],
                 "model_minus_counting_chain": pr["lgbm base+memory - org-free chain"]["mean"],
                 "model_minus_counting_chain_ci_org_per_draw": pr["lgbm base+memory - org-free chain"]["ci_org_per_seed"],
                 "note": "lookup = detector set in other orgs; rule = likelihood-ratio org-free chain (headline since "
                         "docs/stage4_comparator_design.md section 8; the counting chain in counting_chain_*); "
                         "no test column"})
    return rows


def step2b(c):
    """Per-class F1 difference and disagreements, temporal test post, model vs smoothed c+e."""
    y, rng = c.y, np.random.default_rng(0)
    B = 2000

    def cm_by_org(yy, pp, oo, k):
        out = np.zeros((k, 3, 3))
        np.add.at(out, (oo, yy, pp), 1)
        return out

    def f1c(cm):
        tp = np.diagonal(cm, axis1=-2, axis2=-1)
        p, r = tp / np.maximum(cm.sum(-2), 1), tp / np.maximum(cm.sum(-1), 1)
        return 2 * p * r / np.maximum(p + r, 1e-12)

    out = []
    for d in DELAYS:
        rl, _ = c.rule(f"temporal_d{d}_test_post", "smoothed c+e")
        mp = c.full(c.t_idx, np.load(PROCESSED_DIR / "temporal" / f"d{d}__{MAIN[0]}__base+memory.npy"))
        rows = np.flatnonzero(c.test & c.post)
        rule, model, yy = rl[rows], np.nan_to_num(mp[rows]).argmax(1), y[rows]
        u, oi = np.unique(c.org[rows], return_inverse=True)
        cm, cr = cm_by_org(yy, model, oi, len(u)), cm_by_org(yy, rule, oi, len(u))
        W = rng.multinomial(len(u), np.full(len(u), 1 / len(u)), size=B).astype(float)
        est = f1c(cm.sum(0)) - f1c(cr.sum(0))
        bs = f1c(np.einsum("bo,oij->bij", W, cm)) - f1c(np.einsum("bo,oij->bij", W, cr))
        dis = model != rule
        res = {"delay": d, "n": int(len(yy)), "disagree_share": round(float(dis.mean()), 4),
               "macro_diff": round(float(est.mean()), 4),
               "macro_diff_ci_org": [round(float(np.percentile(bs.mean(1), q)), 4) for q in (2.5, 97.5)],
               "by_class": [], "directions": []}
        for k, cl in enumerate(CLASSES):
            res["by_class"].append({"class": cl, "f1_model": round(float(f1c(cm.sum(0))[k]), 4),
                                    "f1_rule": round(float(f1c(cr.sum(0))[k]), 4), "f1_diff": round(float(est[k]), 4),
                                    "f1_diff_ci_org": [round(float(np.percentile(bs[:, k], q)), 4) for q in (2.5, 97.5)],
                                    "disagree_true_class": int(dis[yy == k].sum()),
                                    "model_right": int((dis & (model == yy) & (yy == k)).sum()),
                                    "rule_right": int((dis & (rule == yy) & (yy == k)).sum())})
        for a in range(3):
            for b in range(3):
                mm = dis & (rule == a) & (model == b)
                if mm.sum():
                    res["directions"].append({"rule": CLASSES[a], "model": CLASSES[b], "n": int(mm.sum()),
                                              "share_model_right": round(float((model[mm] == yy[mm]).mean()), 3),
                                              "share_rule_right": round(float((rule[mm] == yy[mm]).mean()), 3)})
        out.append(res)
        print({k: res[k] for k in ["delay", "disagree_share", "macro_diff", "macro_diff_ci_org"]}, flush=True)
    return out


def ablations(c):
    y, p = c.y, c.proper
    yp, comp, org = y[p], c.comp[p], c.org[p]
    O = PROCESSED_DIR / "oof"
    load = lambda tag: np.load(O / f"{tag}.npy").argmax(1)
    rl, _ = c.rule("train_OOF", "smoothed all")
    preds = {"lgbm memory": load("lgbm__memory"),
             "lgbm memory without per-key max / min": load("lgbm__memory-agg-max~min"),
             "lgbm memory without cross-org memory of 6 families":
                 load("lgbm__memory-xorg-device~file~url~mail~cloud_app~registry"),
             "lgbm keys + account, ip": load("lgbm__keys+fam-account~ip"),
             "lr memory (150,000-row sample)": load("lr__memory__s150000"),
             "smoothed all chain": rl[p]}
    pairs = [(a, "lgbm memory") for a in list(preds)[1:5]]
    pairs += [("lgbm memory without cross-org memory of 6 families", "lgbm keys + account, ip"),
              ("lgbm memory without cross-org memory of 6 families", "smoothed all chain"),
              ("lgbm memory", "smoothed all chain")]
    out = {"macro_f1": {k: round(macro_f1(yp, v), 4) for k, v in preds.items()}, "pairs": []}
    for a, b in pairs:
        r = {"a": a, "b": b}
        for name, cl in [("comp", comp), ("org", org)]:
            d = paired_bootstrap(yp, preds[a], preds[b], clusters=cl, n_boot=N_BOOT)
            r["diff"], r[f"ci_{name}"] = round(d["estimate"], 4), ci(d)
        out["pairs"].append(r)
        print(r, flush=True)
    return out


def recall_at_precision(yt, score, precision):
    """Largest TP recall over thresholds on score whose precision is >= precision (0 if none)."""
    o = np.argsort(-score, kind="stable")
    t = yt[o] == TP
    cum = np.cumsum(t)
    ok = cum / np.arange(1, len(t) + 1) >= precision
    return float(cum[ok].max() / t.sum()) if ok.any() else 0.0


def tp_symmetric(c):
    y, out = c.y, []

    def run(label, vrows, trows, m_v, m_t, r_v, r_t, rpred_v, rpred_t):
        target = tp_precision(y[vrows], rpred_v[vrows])
        thr_m = threshold_at_precision(y[vrows], m_v[vrows, TP], target)
        thr_r = threshold_at_precision(y[vrows], r_v[vrows, TP], target)
        yt = y[trows]
        flags = {"rule argmax": rpred_t[trows] == TP, "model": m_t[trows, TP] >= thr_m,
                 "rule thresholded": r_t[trows, TP] >= thr_r}
        res = {"evaluation": label, "target_precision": round(float(target), 4)}
        for k, f in flags.items():
            res[f"{k} precision"] = round(float(((f) & (yt == TP)).sum() / max(f.sum(), 1)), 4)
            res[f"{k} recall"] = round(float(((f) & (yt == TP)).sum() / (yt == TP).sum()), 4)
        uo, inv = np.unique(c.org[trows], return_inverse=True)
        rng = np.random.default_rng(0)
        T = np.bincount(inv, yt == TP)
        hit = {k: np.bincount(inv, f & (yt == TP)) for k, f in flags.items()}
        cnt = {k: np.bincount(inv, f) for k, f in flags.items()}
        dr, dp = [], []
        for _ in range(N_BOOT):
            w = np.bincount(rng.integers(0, len(uo), len(uo)), minlength=len(uo))
            dr.append((w @ hit["model"] - w @ hit["rule thresholded"]) / (w @ T))
            dp.append(w @ hit["model"] / (w @ cnt["model"]) - w @ hit["rule thresholded"] / (w @ cnt["rule thresholded"]))
        res["recall_diff"] = round(res["model recall"] - res["rule thresholded recall"], 4)
        res["recall_diff_ci_org"] = [round(float(v), 4) for v in np.percentile(dr, [2.5, 97.5])]
        res["precision_diff"] = round(res["model precision"] - res["rule thresholded precision"], 4)
        res["precision_diff_ci_org"] = [round(float(v), 4) for v in np.percentile(dp, [2.5, 97.5])]
        # operating-point check on the evaluated rows (descriptive): rule recall at the model's realized precision
        sr = r_t[trows, TP]
        res["rule recall at model's realized precision (best threshold)"] = round(
            recall_at_precision(yt, sr, res["model precision"]), 4)
        res["model average precision"] = round(float(average_precision_score(yt == TP, m_t[trows, TP])), 4)
        res["rule average precision"] = round(float(average_precision_score(yt == TP, sr)), 4)
        out.append(res)
        print(res, flush=True)

    for model in ["lgbm_tuned", "lgbm"]:
        mc = c.full(np.flatnonzero(c.calib), np.load(PROCESSED_DIR / "final" / f"calib__{model}__plain.npy"))
        mt = c.full(np.flatnonzero(c.test), np.load(PROCESSED_DIR / "final" / f"test__{model}__plain.npy"))
        rpc, rc = c.rule("calibration_plain", "smoothed c+e")
        rpt, rt = c.rule("test_plain", "smoothed c+e")
        run(f"official plain/plain {model}", c.calib, c.test, mc, mt, rc, rt, rpc, rpt)
    for d in DELAYS:
        pt = c.full(c.t_idx, np.load(PROCESSED_DIR / "temporal" / f"d{d}__{MAIN[0]}__base+memory.npy"))
        rpv, rv = c.rule(f"temporal_d{d}_train_post", "smoothed c+e")
        rpt, rt = c.rule(f"temporal_d{d}_test_post", "smoothed c+e")
        run(f"temporal d{d}", c.proper & c.post, c.test & c.post, pt, pt, rv, rt, rpv, rpt)
    return out


def combiner_posthoc(c):
    y, out = c.y, {}
    for proto, fcol, npz, cname, oofdir in [("official", "fold_official", "train_OOF", "smoothed all", "oof"),
                                            ("org", "fold_org", "org_oof", "org-free_chain", "oof_org")]:
        fold = c.sp[fcol].to_numpy()
        p = fold >= 0
        yp, fp, org = y[p], fold[p], c.org[p]
        z = np.load(L / f"{npz}.npz")
        ch = z[f"proba__{cname}"].astype(float)
        if len(ch) != p.sum():
            ch = ch[p]
        P = {"combiner": np.load(PROCESSED_DIR / "combiner" / f"{proto}.npy").astype(float), "chain": ch,
             "lgbm memory": np.load(PROCESSED_DIR / oofdir / "lgbm__memory.npy").astype(float),
             "lgbm base+memory": np.load(PROCESSED_DIR / oofdir / "lgbm__base+memory.npy").astype(float)}
        if proto == "org":
            P["combiner shares"] = np.load(PROCESSED_DIR / "combiner" / "org-shares.npy").astype(float)
        res, W = {"models": {}, "pairs_lofo": [], "disagreement": {}}, {}
        for n, pr in P.items():
            a = pr.argmax(1)
            W[n], _ = lofo_weights(yp, pr, fp)
            res["models"][n] = {"macro_f1": round(macro_f1(yp, a), 4),
                                "f1_per_class": [round(float(v), 4) for v in f1_score(yp, a, average=None)],
                                "log_loss": round(log_loss(yp, pr), 4),
                                "tp_auc": round(float(roc_auc_score(yp == TP, pr[:, TP])), 4),
                                "macro_f1_lofo_weights": round(macro_f1(yp, W[n]), 4)}
        for b in ["chain", "lgbm memory", "lgbm base+memory"]:
            d = paired_bootstrap(yp, W["combiner"], W[b], clusters=org, n_boot=N_BOOT)
            res["pairs_lofo"].append({"a": "combiner", "b": b, "diff": round(d["estimate"], 4), "ci_org": ci(d)})
        a = P["combiner"].argmax(1)
        for b in ["chain", "lgbm base+memory"]:
            res["disagreement"][f"combiner vs {b}"] = round(float((a != P[b].argmax(1)).mean()), 4)
        out[proto] = res
        print(proto, res, flush=True)
    return out


def content_vs_all(c):
    y, out = c.y, []
    p = c.proper
    for label, rows, a, b in [
            ("official CV out-of-fold", np.flatnonzero(p), np.load(PROCESSED_DIR / "oof" / "lgbm__base+memory.npy"),
             np.load(PROCESSED_DIR / "oof" / "lgbm__base.npy"))]:
        d, cc = auc_diff(y[rows], a[:, TP], b[:, TP], c.org[rows])
        out.append({"evaluation": label, "all_tp_auc": round(float(roc_auc_score(y[rows] == TP, a[:, TP])), 4),
                    "content_tp_auc": round(float(roc_auc_score(y[rows] == TP, b[:, TP])), 4),
                    "all_minus_content": d, "ci_org": cc})
        print(out[-1], flush=True)
    for d_ in [0, 7]:
        rows = np.flatnonzero(c.test & c.post)
        a = c.full(c.t_idx, np.load(PROCESSED_DIR / "temporal" / f"d{d_}__{MAIN[0]}__base+memory.npy"))[rows]
        b = c.full(c.t_idx, np.load(PROCESSED_DIR / "temporal" / f"d{d_}__past__base.npy"))[rows]
        d, cc = auc_diff(y[rows], a[:, TP], b[:, TP], c.org[rows])
        out.append({"evaluation": f"temporal d{d_} test post", "all_tp_auc": round(float(roc_auc_score(y[rows] == TP, a[:, TP])), 4),
                    "content_tp_auc": round(float(roc_auc_score(y[rows] == TP, b[:, TP])), 4),
                    "all_minus_content": d, "ci_org": cc})
        print(out[-1], flush=True)
    seeds = json.loads((RESULTS_DIR / "org_protocol_seeds.json").read_text(encoding="utf-8"))
    pr = seeds["tp_auc_pairs"]["lgbm base+memory - lgbm base"]
    out.append({"evaluation": "organization protocol (3 fold draws)",
                "all_tp_auc": seeds["scores"]["lgbm base+memory"]["tp_auc"]["mean"],
                "content_tp_auc": seeds["scores"]["lgbm base"]["tp_auc"]["mean"],
                "all_minus_content": pr["mean"], "ci_org_per_draw": pr["ci_org_per_seed"]})
    return out


def noise_ceiling(c):
    y, p = c.y, c.proper
    a = load_anchors(c.sp)[["iid", "content"]].drop_duplicates()
    content = pd.Series(a["content"].to_numpy(), index=a["iid"].to_numpy()).reindex(c.sp["iid"].to_numpy()).to_numpy()
    df = pd.DataFrame({"g": content[p], "y": y[p]})
    counts = df.groupby(["g", "y"]).size().unstack(fill_value=0)
    size = counts.sum(axis=1)
    majority = counts.idxmax(axis=1)        # ties -> first class in BP, FP, TP order
    grouped = df["g"].map(size).to_numpy() >= 2
    oracle = np.where(grouped, df["g"].map(majority).to_numpy(), df["y"].to_numpy()).astype(int)
    yp = df["y"].to_numpy()
    out = {"share_in_groups_ge2": round(float(grouped.mean()), 4),
           "disagree_with_group_majority_in_groups_ge2": round(float((oracle[grouped] != yp[grouped]).mean()), 4),
           "ceiling_macro_f1_all": round(macro_f1(yp, oracle), 4),
           "ceiling_macro_f1_groups_ge2": round(macro_f1(yp[grouped], oracle[grouped]), 4),
           "ceiling_accuracy_all": round(float((oracle == yp).mean()), 4)}
    print(out, flush=True)
    return out


def main():
    start = time.time()
    c = Ctx()
    out = {"table": table(c)}
    pd.DataFrame(out["table"]).to_csv(RESULTS_DIR / "stage2_table.csv", index=False)
    for name, fn in [("disagreements_temporal", step2b), ("memory_ablations", ablations), ("tp_recall_symmetric",
                     tp_symmetric), ("combiner", combiner_posthoc), ("content_vs_all_tp_auc", content_vs_all),
                     ("duplicate_disagreement_bound", noise_ceiling)]:
        out[name] = fn(c)
        print(f"{name} done {time.time() - start:.0f} s", flush=True)
    out["seconds"] = round(time.time() - start, 1)
    (RESULTS_DIR / "stage2_summary.json").write_text(to_json(out, indent=1, default=float), encoding="utf-8")
    cols = ["protocol", "evaluation", "pairing", "n", "lookup_f1", "rule_f1", "model_f1", "model_minus_lookup",
            "model_minus_rule", "model_minus_rule_ci_org"]
    print(pd.DataFrame(out["table"])[cols].to_string())
    print(f"done in {time.time() - start:.0f} s")


if __name__ == "__main__":
    main()
