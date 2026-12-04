"""Stage 4, F4: a novelty gate next to the auto-closing threshold ("something new -> analyst").

Usage (from the repository root, after python -m src.models cv lgbm_tuned base+memory and src.group_close):
    python -m src.novelty bar        # F4-0, development only (train-proper OOF): the bar a gate must beat and a
                                     # table of simple label-free candidate flags; reads no calibration / test label
    python -m src.novelty deciles    # descriptive: TP share by score decile, OOF vs the calibration slice (why the
                                     # dev threshold is lower than the registered one); reads calibration labels,
                                     # already used for certification in stage 3

Output: results/novelty_bar.json, results/novelty_deciles.json; data/processed/novelty/link_counts.parquet (entity values per incident and
family, label-free, cached).

Why. Auto-closing at alpha closes the incidents with the lowest P(TP). The TPs it misses are mostly isolated ones whose
rare entities seldom recur among their organization's other TPs (stage 4 (g), post hoc). A novelty gate sends a
closed incident to an analyst when it looks new, whatever its P(TP). Any gate removes incidents from the closed set,
so it must be compared with the simplest alternative that removes the same number: a stricter threshold, i.e. the
top of the closed set by score (the "stripe" just below lambda). A gate is worth having only if it removes more
closed TPs than the stripe at the same cost in closed share.

Development data. Train-proper incidents scored out of fold by lgbm_tuned base+memory (official CV, alert-component
folds). Each row's memory is the nested table of its fold (memory_nested<k>: references in the other four folds),
so every flag below uses exactly the memory the score saw. Closed set at alpha: the Learn-then-Test threshold of
src.auto_close.certify with the whole OOF pool as calibration (grid from the same label-free scores); it is a
development operating point, not a certificate for new data.

Candidate flags (label-free: they use which incidents are graded references, never their grades):
    orgsig_unseen       the (org, detector set) has no reference
    orgsig_lt5          fewer than 5 references (the familiarity rule of the observer's bar)
    detset_unseen       the detector set has no reference in any organization
    new_<family>        the incident carries values of an entity family and none of them has a reference in the org
    new_any             new_<family> for some family
    some_new_any        some entity value (any family) has no reference in the org
    new_global_any      a family whose values have no reference in the org nor in other orgs
    deep_new_any        within-key novelty: (org, detector set) with >= 5 references AND new_any
    deep_some_new_any   the same with some_new_any
    unseen_and_newfam   orgsig_unseen AND new_any
    <flag>_past0        orgsig / detset unseen recomputed from past-only memory (memory_delay0: references graded
                        before the incident's first day). Component folds and component blinding make a whole alert
                        component look unseen out of fold; a SOC with day-old labels sees the component's earlier
                        incidents. These rows show how much of a familiarity flag is that protocol effect.
    novel_frac top-x    continuous: share of the incident's entity values without a reference in the org; the top x
                        of the closed set by this share (ties broken at random), at the stripe's rates
Comparison per flag: flagged closed incidents n, their TPs, and the TPs of the stripe of the same size n; paired
difference with an organization-cluster bootstrap 95% interval (Poisson weights on organizations, sets held fixed).
lambda is not re-fitted after a gate (fixed-lambda removal); F4b uses a continuous lambda multiplier instead.
Concentration (per flag): the difference without the single most influential organization and without the single
most influential alert component (the largest positive per-cluster contribution).
Tail readouts (secondary, added after F4-0 showed concentration; the decision rule stays the pooled paired
difference): T1 the largest single-org closed TP count and that org's closed TP share; T2 organizations with >= 20
closed incidents whose closed TP share is above alpha (one-sided exact binomial, Benjamini-Hochberg at 0.05 across
organizations); each for no gate, the closed set minus the flag, and the closed set minus the stripe of equal size.
"""
import json
import sys
import time

import numpy as np
import pandas as pd

from scipy.stats import binom

from src.auto_close import TP, certify, official_scores
from src.baselines import codes
from src.config import PROCESSED_DIR, RESULTS_DIR
from src.group_close import DEPTH_LABELS, groups
from src.memory import FAMILIES, build_links, incident_index
from src.models import load_common

OUT_DIR = PROCESSED_DIR / "novelty"
SCORE = PROCESSED_DIR / "oof" / "lgbm_tuned__base+memory.npy"
BAR_ALPHAS = [0.01, 0.05]          # 1% primary (stage 3); 5% = the lifecycle closed-loop level (F4b)
STRIPE_POINTS = [0.25, 0.5, 1, 2, 3, 5, 7.5, 10]   # points of the pool (share of all OOF incidents, in %)
N_BOOT = 1000
T2_MIN_CLOSED = 20
T2_FDR = 0.05
SEED = 0


def link_counts():
    """Entity values per incident and family (within-org keys), label-free; cached."""
    path = OUT_DIR / "link_counts.parquet"
    if path.exists():
        return pd.read_parquet(path)
    idx = incident_index()
    out = pd.DataFrame(index=pd.Index(idx["iid"].to_numpy(), name="iid"))
    for fam, cols in FAMILIES.items():
        t = time.time()
        lk = build_links("entity_org", idx, cols)
        out[f"nkeys_{fam}"] = lk.groupby("iid").size().reindex(out.index, fill_value=0).astype("int32")
        print(f"  links {fam}: {time.time() - t:.0f} s", flush=True)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out.to_parquet(path)
    return out


def oof_memory(sp, cols):
    """Memory columns of every train-proper row from its own fold's nested table (what its OOF score saw)."""
    fold = sp["fold_official"].to_numpy()
    out = None
    for k in range(5):
        m = pd.read_parquet(PROCESSED_DIR / f"memory_nested{k}.parquet", columns=cols)
        if out is None:
            out = pd.DataFrame(np.nan, index=m.index, columns=cols, dtype="float32")
        rows = fold == k
        out.loc[rows] = m.loc[rows].to_numpy()
    return out[fold >= 0].reset_index(drop=True)


def flags(sp, y, proper):
    """Label-free flags (dict name -> bool array over train-proper rows) and the continuous novelty share."""
    fams = list(FAMILIES)
    cols = ["m_orgsig_n_log", "m_detset_n_log"] + [f"m_{b}_{f}_keys_hit" for f in fams for b in ("ent", "xorg")]
    mem = oof_memory(sp, cols)
    nk = link_counts().iloc[proper]
    n_ref = np.expm1(mem["m_orgsig_n_log"].to_numpy())
    g, n_ref_groups, _ = groups(sp, y)
    assert np.allclose(n_ref, n_ref_groups[proper], atol=1e-3), "nested memory != depth groups"
    out = {"orgsig_unseen": n_ref < 0.5, "orgsig_lt5": n_ref < 4.5,
           "detset_unseen": np.expm1(mem["m_detset_n_log"].to_numpy()) < 0.5}
    new_any = np.zeros(len(mem), bool)
    some_new = np.zeros(len(mem), bool)
    new_glob = np.zeros(len(mem), bool)
    n_all = np.zeros(len(mem))
    n_hit = np.zeros(len(mem))
    for f in fams:
        n = nk[f"nkeys_{f}"].to_numpy()
        hit = mem[f"m_ent_{f}_keys_hit"].to_numpy()
        xhit = mem[f"m_xorg_{f}_keys_hit"].to_numpy()
        new_f = (n > 0) & (hit == 0)
        out[f"new_{f}"] = new_f
        new_any |= new_f
        some_new |= (n > 0) & (hit < n)
        new_glob |= new_f & (xhit == 0)
        n_all += n
        n_hit += np.minimum(hit, n)
    deep = n_ref >= 4.5
    out.update({"new_any": new_any, "some_new_any": some_new, "new_global_any": new_glob,
                "deep_new_any": deep & new_any, "deep_some_new_any": deep & some_new,
                "unseen_and_newfam": out["orgsig_unseen"] & new_any})
    past = pd.read_parquet(PROCESSED_DIR / "memory_delay0.parquet", columns=["m_orgsig_n_log", "m_detset_n_log"])
    past = past.iloc[proper]
    out["orgsig_unseen_past0"] = np.expm1(past["m_orgsig_n_log"].to_numpy()) < 0.5
    out["detset_unseen_past0"] = np.expm1(past["m_detset_n_log"].to_numpy()) < 0.5
    frac = np.where(n_all > 0, 1 - n_hit / np.maximum(n_all, 1), 0.0)
    return out, frac, g["depth"][proper], n_ref, n_all


def org_boot(org_codes, cols, n_boot=N_BOOT, seed=SEED):
    """Per-org sums of the given 0/1 or count columns and their Poisson-weighted bootstrap totals."""
    per = np.stack([np.bincount(org_codes, weights=np.asarray(c, float)) for c in cols], 1)
    w = np.random.default_rng(seed).poisson(1.0, size=(n_boot, len(per))).astype(float)
    return per.sum(0), w @ per


def stripe(order_closed, n):
    """The n closed incidents with the highest scores (just below lambda)."""
    return order_closed[len(order_closed) - n:] if n else order_closed[:0]


def without_top(a, b, cl):
    """(cluster, its contribution, total a - b without the cluster with the largest positive contribution)."""
    d = np.bincount(cl, weights=a.astype(float)) - np.bincount(cl, weights=b.astype(float))
    top = int(np.argmax(d))
    return top, int(d[top]), int(d.sum() - d[top])


def tail(closed, tp, oc, org, alpha):
    """T1 / T2 tail readouts of one closed set."""
    nc = np.bincount(oc, weights=closed.astype(float))
    kc = np.bincount(oc, weights=(closed & tp).astype(float))
    top = int(np.argmax(kc))
    elig = np.flatnonzero(nc >= T2_MIN_CLOSED)
    p = binom.sf(kc[elig] - 1, nc[elig], alpha)          # P(Bin(n, alpha) >= k)
    m = len(p)
    passed = np.sort(p) <= T2_FDR * np.arange(1, m + 1) / m
    n_sig = int(np.flatnonzero(passed).max() + 1) if passed.any() else 0
    first = np.flatnonzero(oc == top)[0]
    return {"t1_org": int(org[first]), "t1_closed_tps": int(kc[top]), "t1_closed": int(nc[top]),
            "t1_tp_share": round(float(kc[top] / max(nc[top], 1)), 4),
            "t2_orgs_tested": int(m), "t2_orgs_over_alpha_bh": n_sig}


def compare(name, flagged, closed_idx, order_closed, tp, oc, N, comp, org, alpha):
    """A flag (boolean over the pool) restricted to the closed set vs the stripe of the same size."""
    fl = closed_idx[flagged[closed_idx]]
    n = len(fl)
    st = stripe(order_closed, n)
    a = np.zeros(N, bool)
    a[fl] = True
    b = np.zeros(N, bool)
    b[st] = True
    obs, bt = org_boot(oc, [a & tp, b & tp])
    d = bt[:, 0] - bt[:, 1]
    o_top, o_c, o_rest = without_top(a & tp, b & tp, oc)
    _, c_c, c_rest = without_top(a & tp, b & tp, comp)
    closed = np.zeros(N, bool)
    closed[closed_idx] = True
    return {"flag": name, "flagged_closed": int(n), "points_of_pool": round(100 * n / N, 3),
            "share_of_closed": round(n / len(closed_idx), 4),
            "tp_flagged": int(obs[0]), "tp_share_flagged": round(obs[0] / max(n, 1), 5),
            "tp_stripe": int(obs[1]), "tp_share_stripe": round(obs[1] / max(n, 1), 5),
            "tp_diff_flag_minus_stripe": int(obs[0] - obs[1]),
            "tp_diff_org_ci": [round(float(v), 1) for v in np.percentile(d, [2.5, 97.5])],
            "beats_stripe": bool(np.percentile(d, 2.5) > 0),
            "top_org": int(org[np.flatnonzero(oc == o_top)[0]]), "top_org_contribution": o_c,
            "diff_without_top_org": o_rest, "top_component_contribution": c_c, "diff_without_top_component": c_rest,
            "tail_gate": tail(closed & ~a, tp, oc, org, alpha), "tail_stripe": tail(closed & ~b, tp, oc, org, alpha)}


def bar():
    t0 = time.time()
    sp, y, _ = load_common()
    proper = np.flatnonzero(sp["fold_official"].to_numpy() >= 0)
    s = np.load(SCORE)[:, TP]
    tp = (y == TP)[proper]
    org = sp["OrgId"].to_numpy()[proper]
    oc = codes(org)
    comp = codes(sp["component_all"].to_numpy()[proper])
    N = len(s)
    assert N == len(proper)
    fl, frac, depth, n_ref, n_all = flags(sp, y, proper)
    rng = np.random.default_rng(SEED)
    tie = rng.random(N)
    res = {"note": "F4-0, development only: train-proper OOF of lgbm_tuned base+memory (official CV, nested memory). "
                   "Closed set = LTT threshold with the OOF pool as calibration (development operating point). "
                   "Flags are label-free; stripe = the same number of closed incidents with the highest scores. "
                   "CIs: organization-cluster bootstrap (Poisson weights), sets held fixed.",
           "n_pool": int(N), "tp_pool": int(tp.sum()),
           "flag_rates_pool": {k: round(float(v.mean()), 4) for k, v in fl.items()},
           "incidents_with_entities": round(float((n_all > 0).mean()), 4), "alphas": {}}
    for a in BAR_ALPHAS:
        cert = certify(s, tp, s, a)
        lam = cert["threshold"]
        closed = s <= lam
        closed_idx = np.flatnonzero(closed)
        order_closed = closed_idx[np.lexsort((tie[closed_idx], s[closed_idx]))]
        r = {"lambda": lam, "closed": int(closed.sum()), "closed_share": round(float(closed.mean()), 4),
             "tp_closed": int(tp[closed].sum()), "tp_share_closed": round(float(tp[closed].mean()), 5)}
        # the stripe curve: TPs in the top x points of the pool below lambda
        curve = []
        for x in STRIPE_POINTS:
            n = int(round(x / 100 * N))
            if n > len(closed_idx):
                break
            st = stripe(order_closed, n)
            curve.append({"points": x, "n": n, "tp": int(tp[st].sum()), "tp_share": round(float(tp[st].mean()), 5),
                          "share_of_closed_tps": round(float(tp[st].sum() / max(tp[closed].sum(), 1)), 4),
                          "lambda_after": float(s[order_closed[len(order_closed) - n - 1]])})
        r["stripe"] = curve
        r["tail_no_gate"] = tail(closed, tp, oc, org, a)
        r["flags"] = [compare(k, v, closed_idx, order_closed, tp, oc, N, comp, org, a) for k, v in fl.items()]
        # continuous novelty share: top-n of the closed set at the stripe's sizes
        order_nov = closed_idx[np.lexsort((tie[closed_idx], frac[closed_idx]))]
        for c in curve:
            top = np.zeros(N, bool)
            top[order_nov[len(order_nov) - c["n"]:]] = True
            r["flags"].append(compare(f"novel_frac top {c['points']}", top, closed_idx, order_closed, tp, oc, N,
                                      comp, org, a))
        # the novelty share is a ranking only above its tie blocks
        fc = frac[closed_idx]
        r["novel_frac_ties_in_closed"] = {"frac_1": int((fc >= 1 - 1e-9).sum()), "frac_0": int((fc <= 1e-9).sum()),
                                          "distinct_values": int(len(np.unique(np.round(fc, 9))))}
        # memory state of the closed TPs (and closed non-TPs): depth x entity novelty
        state = np.select([~fl["some_new_any"], fl["new_any"]], ["all values seen", "a family all new"],
                          "some values new")
        state = np.where(n_all == 0, "no entity values", state)
        tab = (pd.DataFrame({"depth": np.array(DEPTH_LABELS)[depth[closed]], "entities": state[closed],
                             "tp": tp[closed]})
               .groupby(["depth", "entities"])["tp"].agg(closed="size", tp="sum").reset_index())
        tab["tp_share"] = (tab["tp"] / tab["closed"]).round(5)
        r["closed_tp_memory_state"] = tab.to_dict(orient="records")
        top_orgs = pd.Series(org[closed & tp]).value_counts()
        r["closed_tp_top5_org_share"] = round(float(top_orgs.head(5).sum() / max(top_orgs.sum(), 1)), 4)
        r["closed_tp_orgs"] = int(len(top_orgs))
        res["alphas"][str(a)] = r
        print(f"alpha {a}: lambda {lam:.4g}, closed {r['closed_share']}, TPs {r['tp_closed']}", flush=True)
    res["seconds"] = round(time.time() - t0, 1)
    (RESULTS_DIR / "novelty_bar.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    print("done", res["seconds"], "s")


def deciles():
    """TP share by decile of P(TP): OOF (development) vs the calibration slice (registered blind score)."""
    sp, y, _ = load_common()
    fold = sp["fold_official"].to_numpy()
    s_oof, tp_oof = np.load(SCORE)[:, TP], (y == TP)[fold >= 0]
    s_cal, tp_cal = official_scores(sp)[("model", "blind")][0], (y == TP)[sp["calib"].to_numpy()]
    out = {"note": "Descriptive. Deciles of each set's own scores; TP share and TP count per decile; plus the closed "
                   "share and TP share among incidents with P(TP) <= each threshold in common.", "sets": {}}
    for name, s, tp in [("oof", s_oof, tp_oof), ("calibration", s_cal, tp_cal)]:
        q = np.quantile(s, np.linspace(0, 1, 11))
        d = np.clip(np.searchsorted(q[1:-1], s, side="right"), 0, 9)
        rows = [{"decile": i, "max_score": round(float(q[i + 1]), 5), "n": int((d == i).sum()),
                 "tp": int(tp[d == i].sum()), "tp_share": round(float(tp[d == i].mean()), 5)} for i in range(10)]
        cum = {str(t): {"closed_share": round(float((s <= t).mean()), 4),
                        "tp_share": round(float(tp[s <= t].mean()), 5)}
               for t in [0.01, 0.03, 0.0819, 0.2017, 0.5, 0.801]}
        out["sets"][name] = {"n": int(len(s)), "deciles": rows, "below_threshold": cum}
    (RESULTS_DIR / "novelty_deciles.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(json.dumps({k: v["below_threshold"] for k, v in out["sets"].items()}, indent=1))


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    if cmd == "bar":
        bar()
    elif cmd == "deciles":
        deciles()
    else:
        print(__doc__)
