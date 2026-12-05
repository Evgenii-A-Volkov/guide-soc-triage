"""Lookup ladder with exact-content and entity levels: how much of the learned model's margin a counting rule takes.

Usage (from the repository root, after python -m src.by_slice):
    python -m src.entity_lookup

Output: results/entity_lookup.csv / .json (rung scores per evaluation set; model minus rung by protocol and slice),
data/processed/lookups/<evaluation set>.npz (hard predictions of every rung over all incidents, -1 = not scored, and
the smoothed probabilities on the scored rows), for the organization analysis.

The (OrgId, detector set) lookup of src.baselines ignores two kinds of memory the learned model uses: an earlier
incident with exactly the same evidence (an exact duplicate), and earlier incidents that touched the same account or
IP address. Here both become extra levels of the same counting rule, so the question "is the model's margin just
these memories?" is answered by a rule with no learning.

Levels (grade counts of the visible reference incidents that share the key; reference set and visibility as in
src.memory - official: train-proper, other alert-component folds for train rows, all of train-proper for apply rows,
plain or component-blind; temporal: past-only with label delay d, rolling)
    content          (OrgId, set of evidence rows): an exact duplicate (src.by_slice anchors)
    orgsig_account   (OrgId, detector set, account id column, value): same detectors AND same account
    orgsig_ip        (OrgId, detector set, IpAddress)
    org_sig          (OrgId, detector set): the lookup's key
    org_account      (OrgId, account id column, value), any detector set
    org_ip           (OrgId, IpAddress), any detector set
    sig, org         detector set in any org; organization
An incident has several accounts / IPs and one account appears under up to four id columns (memory.FAMILIES), so
entity levels use the counts averaged over the incident's keys with any reference (summed counts / keys hit).
Rungs (hard rules: the first level with a visible reference gives its majority grade; ties -> BP, FP, TP)
    lookup              org_sig, sig, org (src.baselines; reproduced, checked)
    content             content, then lookup
    sig-entity          orgsig_account, orgsig_ip, then lookup
    entity              orgsig_account, orgsig_ip, org_sig, org_account, org_ip, sig, org
    content+entity      content, then entity
    smoothed            src.baselines smoothed lookup (reproduced, checked)
    smoothed c+e        a chain of add-alpha (Dirichlet) estimates from coarse to fine, each shrunk toward the
                        previous one: org x sig combination -> org_ip -> org_account -> org_sig -> orgsig_ip ->
                        orgsig_account -> content; alpha by train out-of-fold macro-F1 (the rule decides by
                        argmax; the log-loss choice is recorded, it prefers larger alpha). Predicted class = argmax.
                        The order is a choice (org entities and org_sig are crossed, not nested); it was fixed before
                        any result and only this order was run.
    smoothed all        the c+e chain started from the memory families it does not count (the learned model's
                        other memory inputs): cross-org IP, cross-org account, then the other in-org entity families
                        (device, file, url, mail, cloud_app, registry), then the c+e levels; own alpha (same rule as
                        c+e). A check of how much of the model's residual is memory the c+e rule lacks.
One reference incident can count at several levels of a chain (each step caps the parent's weight at alpha, so later
levels are not made overconfident by the length of the chain); the probabilities are not checked for calibration here.
Model comparison: the learned model of each protocol (src.by_slice rows) against every rung, by the slices of
src.by_slice (against the model's training rows), with margins and CIs clustered by alert component and by org.
"taken" = (rung - lookup) / (model - lookup), a ratio of two noisy differences: descriptive only.
Pairings ("pairing" column):
    same memory       CV OOF (both from other alert-component folds); temporal (rolling past-only memory, same d)
    registered        official calibration / test: blind-memory model vs PLAIN rule (the comparison rule of
                      src.baselines, fixed for stage 2). Plain entity / content keys reach the labels of the incident's
                      alert-component neighbours, so for these rungs it is an upper bound for the rule.
    plain/plain       model with plain memory inputs vs plain rule: like-for-like on the official split
    blind/blind       model with blind memory vs blind rule: a lower bound for the rule (the model was still trained on
                      the neighbours)
The plain-memory model predictions were scored in the single registered test run (src.final) and are only read here;
the choice of pairings for entity rungs was made after that run and is stated as such.
TP: the rung's TP precision and recall, and the model's TP recall when its P(TP) threshold is set on a validation set
(official: calibration slice, same pairing; temporal: train post) at the rung's TP precision there.
Also: paired OOF comparisons of the rules with LightGBM given only (some of) the same memory (src.models ladder).
"""
import json
import time

import numpy as np
import pandas as pd

from src.baselines import ALPHAS, K, codes, hierarchy, level_counts, majority_backoff, smooth
from src.by_slice import SLICES, TP, Slicer, cell, load_anchors, threshold_at_precision, tp_precision
from src.config import PROCESSED_DIR, RESULTS_DIR, to_json
from src.label_delay import CUT, STORM_DAY, past_levels
from src.memory import FAMILIES, build_links, incident_index, memory_features
from src.memory_sets import load_inc
from src.metrics import CLASSES, bootstrap_ci, macro_f1, paired_bootstrap, report
from src.models import file_tag, load_common, lookup_oof
from src.temporal import MAIN

DELAYS = [0, 1, 3, 7]
N_BOOT = 1000
OUT_DIR = PROCESSED_DIR / "lookups"
ENTITY_LEVELS = ["content", "orgsig_account", "orgsig_ip", "org_account", "org_ip"]
RUNGS = {
    "lookup": ["org_sig", "sig", "org"],
    "content": ["content", "org_sig", "sig", "org"],
    "sig-entity": ["orgsig_account", "orgsig_ip", "org_sig", "sig", "org"],
    "entity": ["orgsig_account", "orgsig_ip", "org_sig", "org_account", "org_ip", "sig", "org"],
    "content+entity": ["content", "orgsig_account", "orgsig_ip", "org_sig", "org_account", "org_ip", "sig", "org"],
}
CHAIN = ["org_ip", "org_account", "org_sig", "orgsig_ip", "orgsig_account", "content"]
OTHER_FAMILIES = ["device", "file", "url", "mail", "cloud_app", "registry"]
CHAIN_ALL = ["xorg_ip", "xorg_account"] + [f"org_{f}" for f in OTHER_FAMILIES] + CHAIN
OOF_PAIRS = ["keys+fam-account~ip", "memory", "base+memory"]       # saved src.models OOF predictions


def entity_links(sp, idx, sig):
    """{level: links (iid, key)} for the levels counted with src.memory (label-free, shared by all protocols)."""
    sig_link = pd.DataFrame({"iid": sp["iid"].to_numpy(), "sk": codes(sp["OrgId"].to_numpy(), sig)})
    a = load_anchors(sp)[["iid", "content"]].drop_duplicates()
    assert a["iid"].is_unique
    out = {"content": a.rename(columns={"content": "key"}).astype({"key": np.int64})}
    for fam in ["account", "ip"]:
        lk = build_links("entity_org", idx, FAMILIES[fam])
        out[f"org_{fam}"] = lk
        m = lk.merge(sig_link, on="iid")
        out[f"orgsig_{fam}"] = pd.DataFrame({"iid": m["iid"].to_numpy(),
                                             "key": codes(m["key"].to_numpy(), m["sk"].to_numpy()).astype(np.int64)})
        out[f"xorg_{fam}"] = build_links("entity", idx, FAMILIES[fam])          # any org; own org excluded later
    for fam in OTHER_FAMILIES:
        out[f"org_{fam}"] = build_links("entity_org", idx, FAMILIES[fam])
    out["org_sig_check"] = build_links("signature", idx)
    return out


def counted_levels(sp, links, fold, delay=None, blind=False):
    """(N, K) averaged reference counts per level via src.memory (fold or past-only visibility). Levels named
    xorg_* count other organizations only (no component blinding, as in src.memory_sets)."""
    inc = pd.DataFrame({"iid": sp["iid"].to_numpy(), "OrgId": sp["OrgId"].to_numpy(),
                        "y": sp["y"].where(np.asarray(fold) >= 0, None).to_numpy(), "fold": np.asarray(fold),
                        "first_day": sp["first_day"].to_numpy(), "last_day": sp["last_day"].to_numpy()})
    blind_links = pd.DataFrame({"iid": sp["iid"].to_numpy(), "key": sp["component_all"].to_numpy()}) if blind else None
    out = {}
    for name, lk in links.items():
        cross = name.startswith("xorg_")
        r = memory_features(inc, lk, name, blind_links=None if cross else blind_links, exclude_same_org=cross,
                            delay=delay, raw=True)
        n = r[[f"{name}_n0", f"{name}_n1", f"{name}_n2"]].to_numpy(dtype=float)
        out[name] = n / np.maximum(r[f"{name}_keys_hit"].to_numpy(dtype=float), 1)[:, None]
    return out


def backoff(lv, order, prior):
    pred = np.broadcast_to(prior, lv["org"].shape).argmax(axis=1).copy()
    decided = np.zeros(len(pred), dtype=bool)
    for name in order:
        has = (lv[name].sum(axis=1) > 0) & ~decided
        pred[has] = lv[name][has].argmax(axis=1)
        decided |= has
    return pred


def chain(lv, prior, alpha, order=CHAIN):
    h = hierarchy(lv, prior, alpha)
    p = h["org"] * h["sig"] / prior
    p /= p.sum(axis=1, keepdims=True)
    for name in order:
        p = smooth(lv[name], p, alpha)
    return p


def all_rungs(lv, prior, alpha, alpha_chain, alpha_all):
    pred = {name: backoff(lv, order, prior) for name, order in RUNGS.items()}
    proba = {"smoothed": hierarchy(lv, prior, alpha)["org_sig"], "smoothed c+e": chain(lv, prior, alpha_chain),
             "smoothed all": chain(lv, prior, alpha_all, CHAIN_ALL)}
    pred.update({k: v.argmax(1) for k, v in proba.items()})
    return pred, proba


def main():
    start = time.time()
    OUT_DIR.mkdir(exist_ok=True)
    sp, y, _ = load_common()
    _, sig = load_inc()
    idx = incident_index()
    assert (idx["iid"].to_numpy() == sp["iid"].to_numpy()).all()
    n = len(sp)
    y0 = np.maximum(y, 0)
    fold = sp["fold_official"].to_numpy()
    proper = fold >= 0
    calib = sp["calib"].to_numpy()
    test = (sp["split"] == "test").to_numpy()
    apply_rows = calib | test
    comp = sp["component_all"].to_numpy()
    org = codes(sp["OrgId"].to_numpy())
    org_id = sp["OrgId"].to_numpy()
    fd, ld = sp["first_day"].to_numpy(), sp["last_day"].to_numpy()
    post = fd >= CUT
    alpha = json.loads((RESULTS_DIR / "baselines.json").read_text(encoding="utf-8"))["alpha"]
    keys = {"org": codes(org_id), "sig": codes(sig), "org_sig": codes(org_id, sig)}
    links = entity_links(sp, idx, sig)
    check = links.pop("org_sig_check")
    print(f"links ready {time.time() - start:.0f} s", flush=True)

    # ---- official levels: OOF for train-proper, plain / component-blind for calibration and test
    prior_off = np.bincount(y[proper], minlength=K) / proper.sum()
    contexts = {}
    for variant, blind in [("plain", False), ("blind", True)]:
        lv = {k: level_counts(v, y0, proper, fold, apply_rows, comp if blind else None) for k, v in keys.items()}
        lv.update(counted_levels(sp, {**links, "org_sig_check": check}, fold, blind=blind))
        # the src.memory counts of the lookup's own key must equal src.baselines' counts
        assert np.allclose(lv.pop("org_sig_check"), lv["org_sig"]), "org_sig counts differ between modules"
        contexts[variant] = (lv, np.tile(prior_off, (n, 1)))
        print(f"official {variant} {time.time() - start:.0f} s", flush=True)

    # alpha of each chain by train OOF macro-F1 (the rules decide by argmax); log-loss recorded alongside
    lv_oof = contexts["plain"][0]
    choices, alphas = {}, {}
    for cname, order in [("c+e", CHAIN), ("all", CHAIN_ALL)]:
        ch = {}
        for a in ALPHAS:
            p = chain(lv_oof, prior_off, a, order)[proper]
            ch[a] = {"macro_f1": round(macro_f1(y[proper], p.argmax(1)), 4),
                     "log_loss": round(float(-np.mean(np.log(np.clip(p[np.arange(proper.sum()), y[proper]],
                                                                     1e-15, 1)))), 4)}
        choices[cname] = ch
        alphas[cname] = max(ch, key=lambda a: ch[a]["macro_f1"])
        alphas[f"{cname} by log-loss"] = min(ch, key=lambda a: ch[a]["log_loss"])
    alpha_chain, alpha_all = alphas["c+e"], alphas["all"]
    print("chain alpha by OOF macro-F1 (log-loss alongside):", choices, "->", alphas, flush=True)

    evalsets = {}                     # name -> (rows, predictions, probabilities)
    for variant in ["plain", "blind"]:
        lv, prior = contexts[variant]
        pred, proba = all_rungs(lv, prior_off, alpha, alpha_chain, alpha_all)
        if variant == "plain":
            evalsets["train OOF"] = (proper, pred, proba)
        evalsets[f"calibration {variant}"] = (calib, pred, proba)
        evalsets[f"test {variant}"] = (test, pred, proba)
    # reproduction checks against the committed lookups
    assert (evalsets["train OOF"][1]["lookup"][proper] == lookup_oof(sp, y)[proper]).all()
    bl = json.loads((RESULTS_DIR / "baselines.json").read_text(encoding="utf-8"))["table"]
    ref_f1 = {(r["model"], r["eval"]): r["macro_f1"] for r in bl if r["slice"] == "all"}
    for es in ["train OOF", "calibration plain", "test plain", "test component-blind"]:
        mine = evalsets[es.replace("component-", "")]
        for rung in ["lookup", "smoothed"]:
            got = round(macro_f1(y[mine[0]], mine[1][rung][mine[0]]), 4)
            assert abs(got - ref_f1[(rung, es)]) < 1e-4, (rung, es, got, ref_f1[(rung, es)])
    del contexts

    # ---- temporal: rolling past-only levels at delay d
    t_rows = proper & post | test & post
    for d in DELAYS:
        lv, prior = past_levels(keys, y0, proper, ld, fd, d, t_rows)
        lv.update(counted_levels(sp, links, fold, delay=d))
        pred, proba = all_rungs(lv, prior, alpha, alpha_chain, alpha_all)
        # the rolling lookup must equal the one the temporal models were compared with
        t_idx = np.load(PROCESSED_DIR / "temporal" / "targets.npy")
        assert (pred["lookup"][t_idx] == np.load(PROCESSED_DIR / "temporal" / f"d{d}__lookup.npy")).all()
        evalsets[f"temporal d{d} train post"] = (proper & post, pred, proba)
        evalsets[f"temporal d{d} test post"] = (test & post, pred, proba)
        evalsets[f"temporal d{d} test post w/o Jun 13"] = (test & post & (fd != STORM_DAY), pred, proba)
        print(f"delay {d} {time.time() - start:.0f} s", flush=True)

    # ---- rung table and saved predictions
    rows = []
    lab = np.array(CLASSES)
    for es, (m, pred, proba) in evalsets.items():
        yt = y[m]
        for rung, p in pred.items():
            pr = proba.get(rung)
            r = report(lab[yt], lab[p[m]], None if pr is None else pr[m])
            ci = bootstrap_ci(lab[yt], lab[p[m]], clusters=comp[m], n_boot=N_BOOT)
            d = paired_bootstrap(yt, p[m], pred["lookup"][m], clusters=comp[m], n_boot=N_BOOT)
            rows.append({"eval": es, "rung": rung, "n": int(m.sum()), "macro_f1": round(r["macro_f1"], 4),
                         "ci": [round(ci["ci_low"], 4), round(ci["ci_high"], 4)], "accuracy": round(r["accuracy"], 4),
                         "log_loss": None if pr is None else round(r["log_loss"], 4),
                         "minus_lookup": round(d["estimate"], 4), "minus_lookup_ci": [round(d["ci_low"], 4),
                                                                                       round(d["ci_high"], 4)]})
        if "w/o" not in es:
            np.savez_compressed(OUT_DIR / f"{es.replace(' ', '_')}.npz", rows=np.flatnonzero(m),
                                **{f"pred__{file_tag(k)}": np.where(m, v, -1).astype(np.int8) for k, v in pred.items()},
                                **{f"proba__{file_tag(k)}": v[m].astype(np.float32) for k, v in proba.items()})
    rung_tab = pd.DataFrame(rows)
    print(rung_tab.pivot_table(index="eval", columns="rung", values="macro_f1", sort=False).round(4).to_string())
    print(f"rung table {time.time() - start:.0f} s", flush=True)

    # ---- learned model vs every rung, by slice (src.by_slice rows and slices)
    sl = Slicer(sp, sig)
    full = np.full((n, K), np.nan, np.float32)

    def model_proba(mask, path):
        p = full.copy()
        p[np.flatnonzero(mask)] = np.load(path)
        return p

    name_cv = np.full(n, "", dtype=object)
    for k in range(5):
        nk, *_ = sl.flags(proper & (fold != k), proper & (fold == k))
        name_cv[fold == k] = nk[fold == k]
    name_off, *_ = sl.flags(proper, calib | test)
    t_idx = np.load(PROCESSED_DIR / "temporal" / "targets.npy")
    t_mask = np.isin(np.arange(n), t_idx)
    # (label, model, pairing, scored, slice names, rung evalset, model proba, validation (rows, proba, rung evalset))
    protocols = [("official CV (OOF)", "lgbm", "same memory", proper, name_cv, "train OOF",
                  model_proba(proper, PROCESSED_DIR / "oof" / "lgbm__base+memory.npy"), None)]
    for model in ["lgbm_tuned", "lgbm"]:
        for pairing, mem, rmem in [("registered", "blind", "plain"), ("plain/plain", "plain", "plain"),
                                   ("blind/blind", "blind", "blind")]:
            pc = model_proba(calib, PROCESSED_DIR / "final" / f"calib__{model}__{mem}.npy")
            if model == "lgbm":
                protocols.append(("official calibration", model, pairing, calib, name_off, f"calibration {rmem}",
                                  pc, None))
            protocols.append(("official test", model, pairing, test, name_off, f"test {rmem}",
                              model_proba(test, PROCESSED_DIR / "final" / f"test__{model}__{mem}.npy"),
                              (calib, pc, f"calibration {rmem}")))
    for d in DELAYS:
        name_d, *_ = sl.flags(proper & (ld + d < CUT), test & post)
        pt = model_proba(t_mask, PROCESSED_DIR / "temporal" / f"d{d}__{MAIN[0]}__{file_tag(MAIN[1])}.npy")
        protocols.append((f"temporal d{d} (test post)", "lgbm", "same memory", test & post, name_d,
                          f"temporal d{d} test post", pt, (proper & post, pt, f"temporal d{d} train post")))
    cmp_rows = []
    for label, model, pairing, scored, names, es, proba, val in protocols:
        mpred = np.where(np.isnan(proba[:, 0]), -1, np.nan_to_num(proba).argmax(1))
        _, rung_pred, _ = evalsets[es]
        assert (mpred[scored] >= 0).all()
        for s in ["all"] + SLICES:
            m = scored & (np.ones(n, bool) if s == "all" else names == s)
            if m.sum() < 50:
                continue
            base_f1 = macro_f1(y[m], rung_pred["lookup"][m])
            model_f1 = macro_f1(y[m], mpred[m])
            for rung, rp in rung_pred.items():
                thr = None
                if val is not None:
                    vrows, vproba, ves = val
                    vr = evalsets[ves][1][rung]
                    thr = threshold_at_precision(y[vrows], vproba[vrows, TP], tp_precision(y[vrows], vr[vrows]))
                c = cell(y, mpred, rp, proba, comp, org, org_id, m, thr)
                taken = (macro_f1(y[m], rp[m]) - base_f1) / (model_f1 - base_f1) if model_f1 != base_f1 else None
                cmp_rows.append({"protocol": label, "model": model, "pairing": pairing, "slice": s,
                                 "share": round(m.sum() / scored.sum(), 4), "rung": rung, "n": c["n"],
                                 "rung_f1": c["lookup_f1"], "model_f1": c["model_f1"], "margin": c["margin"],
                                 "ci_comp": c["ci_comp"], "ci_org": c["ci_org"],
                                 "taken": None if taken is None else round(taken, 3),
                                 "acc_rung": c["acc_lookup"], "acc_model": c["acc_model"],
                                 "rung_tp_precision": c["lookup_tp_precision"], "rung_tp_recall": c["lookup_tp_recall"],
                                 "model_tp_recall_deployable": c.get("model_tp_recall_deployable"),
                                 "model_tp_precision_deployable": c.get("model_tp_precision_deployable"),
                                 "net_fixed": c["net_fixed"], "top5_org_share": c["top5_org_share"],
                                 "top_org": c["top_org"], "margin_without_top5_orgs": c["margin_without_top5_orgs"],
                                 "orgs_gaining_share": c["orgs_gaining_share"]})
        print(label, model, pairing, f"{time.time() - start:.0f} s", flush=True)

    # rules vs LightGBM given only (some of) the same memory, CV OOF (no test)
    oof_pairs = []
    _, rung_oof, _ = evalsets["train OOF"]
    yp = y[proper]
    for fset in OOF_PAIRS:
        mp = np.load(PROCESSED_DIR / "oof" / f"lgbm__{fset}.npy").argmax(1)
        for rung in ["entity", "content+entity", "smoothed c+e", "smoothed all"]:
            rp = rung_oof[rung][proper]
            r = {"lgbm_features": fset, "rung": rung, "lgbm_f1": round(macro_f1(yp, mp), 4),
                 "rung_f1": round(macro_f1(yp, rp), 4)}
            for cl_name, cl in [("comp", comp[proper]), ("org", org[proper])]:
                d = paired_bootstrap(yp, mp, rp, clusters=cl, n_boot=N_BOOT)
                r["lgbm_minus_rung"] = round(d["estimate"], 4)
                r[f"ci_{cl_name}"] = [round(d["ci_low"], 4), round(d["ci_high"], 4)]
            oof_pairs.append(r)
            print(r, flush=True)
    cmp = pd.DataFrame(cmp_rows)
    pd.concat([rung_tab.assign(table="rungs"), cmp.assign(table="model_vs_rung")]).to_csv(
        RESULTS_DIR / "entity_lookup.csv", index=False)
    out = {"alpha_lookup": alpha, "alpha_chains": alphas, "alpha_chain_oof": choices,
           "rungs": {**RUNGS, "smoothed": "src.baselines", "smoothed c+e": CHAIN, "smoothed all": CHAIN_ALL},
           "n_boot": N_BOOT, "rung_table": rows, "model_vs_rung": cmp_rows, "oof_pairs": oof_pairs,
           "seconds": round(time.time() - start, 1)}
    (RESULTS_DIR / "entity_lookup.json").write_text(to_json(out, indent=1, default=float), encoding="utf-8")
    wide = cmp.assign(v=cmp.apply(lambda r: f"{r['rung_f1']:.3f} {r['margin']:+.4f}", axis=1))
    print(wide.pivot_table(index=["protocol", "model", "pairing", "rung"], columns="slice", values="v", aggfunc="first",
                           sort=False).to_string())
    print(f"done in {time.time() - start:.0f} s")


if __name__ == "__main__":
    main()
