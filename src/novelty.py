"""Stage 4, F4: a novelty gate next to the auto-closing threshold ("something new -> analyst").

Usage (from the repository root, after python -m src.models cv lgbm_tuned base+memory and src.group_close):
    python -m src.novelty bar        # F4-0, development only (train-proper OOF): the bar a gate must beat and a
                                     # table of simple label-free candidate flags; reads no calibration / test label
    python -m src.novelty gates      # F4a (development): out-of-fold Isolation Forest gate arms vs the stripe
    python -m src.novelty loto_feasibility  # descriptive: how many incidents of a technique / category keep a seen
                                     # detector set once the group is removed (section 6)
    python -m src.novelty loto_null  # the LOTO refit pipeline with nothing removed reproduces the official OOF (fold 0)
    python -m src.novelty loto       # LOTO (development, descriptive): three held-out groups, out-of-fold refits
    python -m src.novelty loto_cause # post hoc: why held-out T1566 scores sit mid-band (SHAP, fold 0; section 10)
    python -m src.novelty f4b        # F4b (development lifecycle streams): dynamic scope vs frozen (section 7)
    python -m src.novelty deciles    # descriptive: TP share by score decile, OOF vs the calibration slice (why the
                                     # dev threshold is lower than the registered one); reads calibration labels,
                                     # already used for certification in stage 3

Output: results/novelty_{bar,gates,deciles,loto_feasibility,loto_null,loto,loto_cause,f4b}.json; data/processed/novelty/:
link_counts.parquet (entity values per incident and family, label-free, cached), gate_scores.npz / .json (out-of-fold
IF scores, cached), loto_<group>.npy / .json (LOTO scores, cached), f4b_*.parquet (F4b runs).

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

from scipy.stats import binom, spearmanr

from src.auto_close import TP, certify, official_scores, ratio_ci
from src.baselines import codes
from pathlib import Path

from src.config import DB_PATH, PROCESSED_DIR, RESULTS_DIR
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


def input_stamp(paths):
    """Size and modification time of the input files of a cache (a cache built from other inputs is refused)."""
    return {Path(q).name: [Path(q).stat().st_size, int(Path(q).stat().st_mtime)] for q in paths}


def check_stamp(saved, paths, cache):
    now = input_stamp(paths)
    if saved != now:
        raise RuntimeError(f"{cache} was built from other input files; delete it and rerun ({saved} vs {now})")


def link_counts():
    """Entity values per incident and family (within-org keys), label-free; cached (inputs: the DuckDB database and
    features.parquet; the cache is refused if either changed)."""
    path = OUT_DIR / "link_counts.parquet"
    stamp_path = OUT_DIR / "link_counts.json"
    inputs = [DB_PATH, PROCESSED_DIR / "features.parquet"]
    if path.exists():
        check_stamp(json.loads(stamp_path.read_text(encoding="utf-8")), inputs, path.name)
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
    stamp_path.write_text(json.dumps(input_stamp(inputs), indent=1), encoding="utf-8")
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


IF_ARMS = {"i-c": ("non_tp", "content"), "i-cf": ("non_tp", "content+fam"),
           "ii-c": ("all", "content"), "ii-cf": ("all", "content+fam")}
DECISION_POINTS = [0.5, 1, 2, 3, 5]


def familiarity_columns(cols):
    return [c for c in cols if c.endswith("_n_log") or c.endswith("_keys_hit")]


def beats(row):
    """Decision rule of the design note: interval above 0 and positive without the top organization / component."""
    return bool(row["tp_diff_org_ci"][0] > 0 and row["diff_without_top_org"] > 0
                and row["diff_without_top_component"] > 0)


def gate_scores():
    """Out-of-fold Isolation Forest anomaly scores of the four IF arms (docs/stage4_f4_design.md section 2); cached."""
    from sklearn.ensemble import IsolationForest
    from sklearn.impute import SimpleImputer
    from src.config import SEED as IF_SEED
    path = OUT_DIR / "gate_scores.npz"
    inputs = [PROCESSED_DIR / "features.parquet", PROCESSED_DIR / "splits.parquet",
              *[PROCESSED_DIR / f"memory_nested{k}.parquet" for k in range(5)]]
    if path.exists():
        meta = json.loads((OUT_DIR / "gate_scores.json").read_text(encoding="utf-8"))
        check_stamp(meta["inputs"], inputs, path.name)
        return dict(np.load(path)), meta
    sp, y, base_cols = load_common()
    fold = sp["fold_official"].to_numpy()
    proper = np.flatnonzero(fold >= 0)
    base = pd.read_parquet(PROCESSED_DIR / "features.parquet", columns=base_cols).astype("float32").to_numpy()
    out = {a: np.full(len(sp), np.nan) for a in IF_ARMS}
    info = []
    for k in range(5):
        mem = pd.read_parquet(PROCESSED_DIR / f"memory_nested{k}.parquet")
        fam = familiarity_columns(mem.columns)
        Xf = np.hstack([base, mem[fam].to_numpy(dtype=np.float32)])
        del mem
        ev = proper[fold[proper] == k]
        for arm, (rows, inputs) in IF_ARMS.items():
            tr = proper[fold[proper] != k]
            if rows == "non_tp":
                tr = tr[y[tr] != TP]
            X = Xf[:, :len(base_cols)] if inputs == "content" else Xf
            t = time.time()
            imp = SimpleImputer(strategy="median").fit(X[tr])
            model = IsolationForest(n_estimators=300, random_state=IF_SEED, n_jobs=16).fit(imp.transform(X[tr]))
            out[arm][ev] = -model.score_samples(imp.transform(X[ev]))           # higher = more anomalous
            info.append({"fold": k, "arm": arm, "n_train": int(len(tr)), "n_inputs": int(X.shape[1]),
                         "seconds": round(time.time() - t, 1)})
            print(info[-1], flush=True)
        del Xf
    scores = {a: v[proper].astype(np.float32) for a, v in out.items()}
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    np.savez(path, **scores)
    meta = {"fits": info, "familiarity_columns": fam, "n_content": len(base_cols), "inputs": input_stamp(inputs)}
    (OUT_DIR / "gate_scores.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    return scores, meta


def gates():
    """F4a: each gate flags the top n of the closed set by its score; compared with the stripe of the same n."""
    from sklearn.metrics import roc_auc_score
    t0 = time.time()
    scores, meta = gate_scores()
    scores = dict(scores)
    scores["iv"] = np.load(PROCESSED_DIR / "oof" / "lgbm__base.npy")[:, TP].astype(np.float32)
    sp, y, _ = load_common()
    proper = np.flatnonzero(sp["fold_official"].to_numpy() >= 0)
    s = np.load(SCORE)[:, TP]
    tp = (y == TP)[proper]
    org = sp["OrgId"].to_numpy()[proper]
    oc = codes(org)
    comp = codes(sp["component_all"].to_numpy()[proper])
    N = len(s)
    tie = np.random.default_rng(SEED).random(N)
    res = {"note": "F4a, development only (docs/stage4_f4_design.md section 2). Gate = top n of the closed set by the "
                   "gate score (lambda fixed); stripe = the n closed incidents with the highest P(TP). Arm iv is "
                   "supervised (content-only LightGBM OOF), a reference, not a stop-rule candidate.",
           "fits": meta["fits"], "auc_pool": {}, "alphas": {}}
    for arm, g in scores.items():
        res["auc_pool"][arm] = round(float(roc_auc_score(tp, g)), 4)
    # does fitting on non-TP incidents change the ranking? (Spearman over the pool)
    res["spearman_non_tp_vs_all"] = {inp: round(float(spearmanr(scores[f"i-{inp}"], scores[f"ii-{inp}"])[0]), 4)
                                     for inp in ["c", "cf"]}
    for a in BAR_ALPHAS:
        lam = certify(s, tp, s, a)["threshold"]
        closed = s <= lam
        closed_idx = np.flatnonzero(closed)
        order_closed = closed_idx[np.lexsort((tie[closed_idx], s[closed_idx]))]
        r = {"lambda": lam, "closed_share": round(float(closed.mean()), 4), "tp_closed": int(tp[closed].sum()),
             "auc_within_closed": {"supervised score": round(float(roc_auc_score(tp[closed], s[closed])), 4)},
             "tail_no_gate": tail(closed, tp, oc, org, a), "rows": [], "decision": {}}
        # the same without the organization with the most closed TPs (the fold-artifact burst at 1%)
        top_org = r["tail_no_gate"]["t1_org"]
        keep = closed & (org != top_org)
        r["auc_within_closed_without_top_org"] = {"org": top_org, "supervised score":
                                                  round(float(roc_auc_score(tp[keep], s[keep])), 4)}
        for arm, g in scores.items():
            r["auc_within_closed"][arm] = round(float(roc_auc_score(tp[closed], g[closed])), 4)
            r["auc_within_closed_without_top_org"][arm] = round(float(roc_auc_score(tp[keep], g[keep])), 4)
            order_g = closed_idx[np.lexsort((tie[closed_idx], g[closed_idx]))]
            wins = []
            for x in STRIPE_POINTS:
                n = int(round(x / 100 * N))
                if n > len(closed_idx):
                    break
                top = np.zeros(N, bool)
                top[order_g[len(order_g) - n:]] = True
                row = {"arm": arm, "points": x, **compare(f"{arm} top {x}", top, closed_idx, order_closed, tp, oc, N,
                                                          comp, org, a)}
                r["rows"].append(row)
                if x in DECISION_POINTS and beats(row):
                    wins.append(x)
            r["decision"][arm] = {"beats_stripe_at_points": wins}
        res["alphas"][str(a)] = r
        print(f"alpha {a}: " + ", ".join(f"{k} {v['beats_stripe_at_points']}" for k, v in r["decision"].items()),
              flush=True)
    if_arms = list(IF_ARMS)
    res["stop_rule_fires"] = not any(res["alphas"][str(a)]["decision"][arm]["beats_stripe_at_points"]
                                     for a in BAR_ALPHAS for arm in if_arms)
    res["seconds"] = round(time.time() - t0, 1)
    (RESULTS_DIR / "novelty_gates.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    print("stop rule fires:", res["stop_rule_fires"], "| done", res["seconds"], "s")


def loto_feasibility():
    """Before any LOTO run (descriptive, label-free except the TP share column): for each MITRE technique column and
    each alert category, the train-proper incidents carrying it (any alert) and how many of them would still look
    familiar once every incident carrying it is removed from training and memory: the detector set seen in another
    incident (any org), the (org, detector set) seen, every single detector seen. If almost none stay familiar, the
    trivial rule "unseen detector set -> analyst" catches the held-out group whole and LOTO is degenerate for it."""
    sp, y, base_cols = load_common()
    proper = np.flatnonzero(sp["fold_official"].to_numpy() >= 0)
    groups_ = [c for c in base_cols if c.startswith("tech_") or c.startswith("cat_")]
    f = pd.read_parquet(PROCESSED_DIR / "features.parquet", columns=groups_ + ["signature"]).iloc[proper]
    sig = f["signature"].astype(str).to_numpy()
    org = sp["OrgId"].to_numpy()[proper]
    tp = (y == TP)[proper]
    sig_code = codes(sig)
    orgsig_code = codes(org, sig)
    det = pd.DataFrame({"row": np.arange(len(sig)), "d": pd.Series(sig).str.split(";")}).explode("d")
    det_code = codes(det["d"].to_numpy())
    det_row = det["row"].to_numpy()
    rows = []
    for g in groups_:
        m = f[g].to_numpy() > 0
        if not m.any():
            continue
        rest = ~m
        sig_rest = np.bincount(sig_code[rest], minlength=sig_code.max() + 1) > 0
        os_rest = np.bincount(orgsig_code[rest], minlength=orgsig_code.max() + 1) > 0
        det_rest = np.bincount(det_code[rest[det_row]], minlength=det_code.max() + 1) > 0
        unseen_det = np.bincount(det_row, weights=(~det_rest[det_code]).astype(float), minlength=len(sig)) > 0
        rows.append({"group": g, "incidents": int(m.sum()), "tp_share": round(float(tp[m].mean()), 4),
                     "tps": int(tp[m].sum()), "orgs": int(len(np.unique(org[m]))),
                     "detector_sets": int(len(np.unique(sig_code[m]))),
                     "set_seen": round(float(sig_rest[sig_code[m]].mean()), 4),
                     "org_set_seen": round(float(os_rest[orgsig_code[m]].mean()), 4),
                     "every_detector_seen": round(float((~unseen_det[m]).mean()), 4),
                     "tps_with_set_seen": int((tp[m] & sig_rest[sig_code[m]]).sum())})
    out = {"note": "Descriptive feasibility table for leave-one-technique / category-out (train-proper incidents; "
                   "a group = incidents with the technique / category on any alert; *_seen = share of the group's "
                   "incidents that still look familiar after the whole group is removed).",
           "n_pool": int(len(sig)), "groups": rows}
    (RESULTS_DIR / "novelty_loto_feasibility.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(pd.DataFrame(rows).to_string())


LOTO_GROUPS = ["tech_T1566", "cat_SuspiciousActivity", "tech_T1204"]      # docs/stage4_f4_design.md section 6


def tag_columns(base_cols):
    return [c for c in base_cols if c.startswith("tech_") or c.startswith("cat_")]


def loto_scores(group, folds=range(5), cache=True):
    """Out-of-fold P(TP) of every train-proper incident in a world without the group: for fold k, lgbm_tuned is fit on
    the train-proper incidents of the other folds that do not carry the group, with memory whose references exclude the
    group's incidents and fold k (the group's incidents and fold k are apply-only). group None = nothing removed (the
    null check: must reproduce the official OOF). Returns (N_proper, 2): P(TP), detector set unseen in that memory."""
    from src.memory import incident_index as _idx
    from src.memory_sets import all_links, build, load_inc
    from src.models import feature_columns, make_model
    path = OUT_DIR / f"loto_{group}.npy"
    sp, y, base_cols = load_common()
    fold = sp["fold_official"].to_numpy()
    proper = np.flatnonzero(fold >= 0)
    inputs = [PROCESSED_DIR / "features.parquet", PROCESSED_DIR / "splits.parquet", RESULTS_DIR / "tune_lgbm.json"]
    if cache and path.exists():
        meta = json.loads((OUT_DIR / f"loto_{group}.json").read_text(encoding="utf-8"))
        check_stamp(meta["inputs"], inputs, path.name)
        return np.load(path), meta
    base = pd.read_parquet(PROCESSED_DIR / "features.parquet", columns=base_cols).astype("float32")
    in_g = base[group].to_numpy() > 0 if group else np.zeros(len(sp), bool)
    _, sig = load_inc()
    links = all_links(_idx(), sig)
    p = np.full(len(sp), np.nan)
    detset_unseen = np.zeros(len(sp), bool)
    info = []
    for k in folds:
        t = time.time()
        f = fold.copy()
        f[f == k] = -1
        f[in_g] = -1                                      # the group never serves as a reference
        mem = build(sp, links, f)
        cols = [c for c in feature_columns("base+memory", base_cols, list(mem.columns))
                if c in base_cols or mem[c].notna().any()]
        X = pd.concat([base, mem.reset_index(drop=True)], axis=1)[cols].to_numpy(dtype=np.float32)
        tr = proper[(fold[proper] != k) & ~in_g[proper]]
        ev = proper[fold[proper] == k]
        model = make_model("lgbm_tuned").fit(X[tr], y[tr])
        p[ev] = model.predict_proba(X[ev])[:, TP]
        detset_unseen[ev] = mem["m_detset_n_log"].to_numpy()[ev] < 1e-6
        info.append({"fold": int(k), "n_train": int(len(tr)), "n_inputs": len(cols),
                     "seconds": round(time.time() - t, 1)})
        print(group, info[-1], flush=True)
        del X, mem
    out = np.stack([p[proper], detset_unseen[proper]], 1).astype(np.float32)
    meta = {"fits": info, "inputs": input_stamp(inputs)}
    if cache:
        OUT_DIR.mkdir(parents=True, exist_ok=True)
        np.save(path, out)
        (OUT_DIR / f"loto_{group}.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    return out, meta


def loto_null():
    """Null check of the refit pipeline: fold 0 with nothing removed must reproduce the official OOF P(TP)."""
    sp, _, _ = load_common()
    fold = sp["fold_official"].to_numpy()
    f0 = fold[fold >= 0] == 0
    arr, meta = loto_scores(None, folds=[0], cache=False)
    off = np.load(SCORE)[:, TP]
    d = np.abs(arr[f0, 0].astype(float) - off[f0])
    out = {"fold": 0, "n": int(f0.sum()), "max_abs_diff": float(d.max()), "mean_abs_diff": float(d.mean()),
           "fits": meta["fits"]}
    (RESULTS_DIR / "novelty_loto_null.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(out)


def tag_unseen(feats, tags, fold, in_g):
    """Per incident: some tech_ / cat_ tag of it has no reference among the other folds' incidents outside the group."""
    v = feats[tags].to_numpy() > 0
    out = np.zeros(len(fold), bool)
    for k in range(5):
        ref = (fold != k) & ~in_g
        present = v[ref].any(axis=0)
        ev = fold == k
        out[ev] = (v[ev] & ~present).any(axis=1)
    return out


def rule_cost(flag, closed, tp, outside):
    """What a routing rule sends to analysts among the incidents outside the held-out group."""
    c = closed & outside
    return {"flags_share_of_outside": round(float(flag[outside].mean()), 4),
            "flags_share_of_outside_closed": round(float(flag[c].mean()), 4) if c.any() else None,
            "outside_closed_flagged": int((flag & c).sum()), "outside_closed_tps_flagged": int((flag & c & tp).sum())}


def loto():
    """LOTO descriptive readout (section 6 of the design note): per held-out group, at the development operating point
    certified on the incidents outside the group under the same score, how much of the group the model closes, with
    the paired seen control (official OOF); the routing rules (detector set unseen, tag unseen, either) - what they
    catch in the group and what they cost outside it."""
    t0 = time.time()
    sp, y, base_cols = load_common()
    fold_all = sp["fold_official"].to_numpy()
    proper = np.flatnonzero(fold_all >= 0)
    fold = fold_all[proper]
    tp = (y == TP)[proper]
    org = sp["OrgId"].to_numpy()[proper]
    oc = codes(org)
    s_off = np.load(SCORE)[:, TP]
    tags = tag_columns(base_cols)
    feats = pd.read_parquet(PROCESSED_DIR / "features.parquet", columns=tags).iloc[proper].reset_index(drop=True)
    res = {"note": "Descriptive (docs/stage4_f4_design.md section 6). Closed = P(TP) <= lambda, lambda certified "
                   "(LTT, pool as calibration) on the incidents outside the group under the same score; 'seen' = the "
                   "official OOF score (the group's other incidents were in training and memory); 'held out' = the "
                   "LOTO score (the group out of training rows AND memory; the two are not separated). Rules use the "
                   "LOTO references (other folds, group removed): detset = detector set unseen; tag = some tech_/cat_ "
                   "column unseen (41 technique + 20 category columns of the feature vocabulary); either = detset or "
                   "tag. The tag rule catches every group incident by construction, so the residual after 'either' is "
                   "empty and cannot motivate a learned gate; the detset-only residual is descriptive. Org-cluster CIs.",
           "groups": {}}
    for g in LOTO_GROUPS:
        arr, meta = loto_scores(g)
        s_loto, det_unseen = arr[:, 0].astype(float), arr[:, 1] > 0.5
        m = feats[g].to_numpy() > 0
        t_unseen = tag_unseen(feats, tags, fold, m)
        rules = {"detset": det_unseen, "tag": t_unseen, "either": det_unseen | t_unseen}
        r = {"incidents": int(m.sum()), "tps": int(tp[m].sum()), "orgs": int(len(np.unique(org[m]))),
             "rule_catches_in_group": {k: round(float(v[m].mean()), 4) for k, v in rules.items()},
             "fits": meta["fits"],
             "score_agreement_outside_group": round(float(np.corrcoef(s_loto[~m], s_off[~m])[0, 1]), 4)}
        for a in BAR_ALPHAS:
            ra, closed_by = {}, {}
            for name, s in [("seen", s_off), ("held_out", s_loto)]:
                lam = certify(s[~m], tp[~m], s[~m], a)["threshold"]
                all_closed = s <= lam if lam is not None else np.zeros(len(s), bool)
                closed = all_closed & m
                closed_by[name] = closed
                kept = closed & ~det_unseen
                ra[name] = {"lambda": lam, "closed_share_of_group": round(float(closed.sum() / m.sum()), 4),
                            "tp_closed": int((closed & tp).sum()),
                            "tp_loss_share": round(float((closed & tp).sum() / max(tp[m].sum(), 1)), 4),
                            "tp_share_closed": round(float((closed & tp).sum() / max(closed.sum(), 1)), 5),
                            "tp_share_closed_org_ci": ratio_ci(closed, tp, org) if closed.sum() > 0 else None,
                            "after_detset_rule_closed": int(kept.sum()),
                            "after_detset_rule_tp_closed": int((kept & tp).sum()),
                            "after_either_rule_closed": int((closed & ~rules["either"]).sum()),
                            "outside_closed_share": round(float(all_closed[~m].mean()), 4)}
                if name == "held_out":
                    ra["rule_cost_outside"] = {k: rule_cost(v, all_closed, tp, ~m) for k, v in rules.items()}
            obs, bt = org_boot(oc, [closed_by["held_out"] & tp, closed_by["seen"] & tp])
            ra["closed_tp_diff_held_out_minus_seen"] = int(obs[0] - obs[1])
            ra["closed_tp_diff_org_ci"] = [round(float(v), 1) for v in np.percentile(bt[:, 0] - bt[:, 1], [2.5, 97.5])]
            r[str(a)] = ra
        res["groups"][g] = r
        print(g, {a: (r[str(a)]["seen"]["tp_closed"], r[str(a)]["held_out"]["tp_closed"],
                      r[str(a)]["held_out"]["after_detset_rule_tp_closed"]) for a in BAR_ALPHAS}, flush=True)
    res["seconds"] = round(time.time() - t0, 1)
    (RESULTS_DIR / "novelty_loto.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    print("done", res["seconds"], "s")


F4B_ARMS = {"frozen m1": (1, False), "frozen m0": (0, False), "dynamic m1": (1, True), "dynamic m3": (3, True),
            "dynamic m5": (5, True)}
F4B_PRIMARY_ALPHA = 0.05
F4B_EPS = 0.05
NEW_SET_SEED = 5000


def new_set_plan(F, recs, base_t, alpha, rng):
    """'New sets' injected events (design note section 7), from their own seeded stream: one per eligible organization
    (as src.lifecycle.injection_plan); the burst falls on the organization's incidents whose detector set had no label
    visible by its switch-on day. Returns (y, events, skipped)."""
    from src.lifecycle import INJ_DUR, INJ_LAST_ONSET, INJ_R
    y = F.y.copy()
    rec = recs.set_index("org")
    safe = base_t.set_index("org")
    events, skipped = [], 0
    for o in np.unique(F.org):
        if o not in rec.index or np.isnan(rec.loc[o, "on_day"]):
            continue
        if not (safe.loc[o, "closed"] > 0 and safe.loc[o, "risk"] <= alpha):
            continue
        m = F.org == o
        od = rec.loc[o, "on_day"]
        seen_sets = set(F.sig[m & (F.vday <= od)])
        new = m & np.array([s not in seen_sets for s in F.sig]) & (F.dday >= od)
        days = np.unique(F.dday[new & (F.dday >= od + 1) & (F.dday <= INJ_LAST_ONSET)])
        if not len(days):
            skipped += 1
            continue
        onset = int(rng.choice(days))
        rname = rng.choice(list(INJ_R))
        r = {"2alpha": 2 * alpha, "5alpha": 5 * alpha}.get(rname, INJ_R[rname])
        dur = int(rng.choice(INJ_DUR))
        inwin = new & (F.dday >= onset) & (F.dday < onset + dur)
        flip = inwin & (rng.random(len(y)) < r) & (y != TP)
        y[flip] = TP
        # set status at onset: any label of the set visible by the onset day (graded before the burst)
        known = set(F.sig[m & (F.vday <= onset)])
        brand_new = bool(all(s not in known for s in np.unique(F.sig[inwin]))) if inwin.any() else True
        events.append({"org": o, "onset": onset, "dur": dur, "r": str(rname), "scope": "new sets",
                       "status": "brand new at onset" if brand_new else "graded before onset",
                       "incidents_in_scope": int(inwin.sum()), "injected_tps": int(flip.sum()),
                       "idx": np.flatnonzero(flip)})
    return y, events, skipped


def f4b_runs():
    """Every F4b simulation (design note section 7): arms x alphas x (real streams, 5 repetitions of the iteration-2
    injection plan, 5 of the new-sets plan); per-organization and per-event tables in data/processed/novelty/."""
    import copy
    from src.lifecycle import (B_REPS, C_BET, OUT_DIR as LC_DIR, Rows, fold_grids, injection_plan, law_grid, load_folds,
                               load_run, org_table, run_key, simulate)
    t0 = time.time()
    D, folds = load_folds()
    R = Rows(folds)
    opn = {F.f: np.load(LC_DIR / f"open_fold{F.f}.npz") for F in folds}
    rows_org, rows_ev, rows_adm, skipped = [], [], [], {}
    for a in [F4B_PRIMARY_ALPHA, 0.01]:
        c = C_BET[a]
        grids, glob = fold_grids(folds, opn, a)
        base_run, base_recs = load_run(run_key(a, "betting", 0.0, "open", 0, c, "open"))
        base_t = org_table(R, base_run, base_recs, 0.0)
        for arm, (m, dyn) in F4B_ARMS.items():
            for plan in ["real", "old", "new"]:
                for rep in ([-1] if plan == "real" else range(B_REPS)):
                    rng = np.random.default_rng((1000 if plan != "new" else NEW_SET_SEED) + rep)
                    for F in folds:
                        recs_f = base_recs[base_recs["fold"] == F.f]
                        if plan == "real":
                            y, events = None, []
                        elif plan == "old":
                            y, events = injection_plan(F, recs_f, base_t, a, rng)
                        else:
                            y, events, sk = new_set_plan(F, recs_f, base_t, a, rng)
                            skipped[(a, arm, rep, F.f)] = sk
                        G = copy.copy(F)
                        if y is not None:
                            G.y = y
                        res = simulate(G, opn[F.f]["p"].astype(float), grids[F.f], a, "betting", F4B_EPS, "closed",
                                       10 + max(rep, 0), c, glob[F.f], off_bets=law_grid(a), scope_m=m,
                                       scope_dynamic=dyn)
                        rec = res["orgs"].set_index("org")
                        yy = F.y if y is None else y
                        tp = yy == TP
                        on = pd.Series(F.org).map(rec["on_day"]).to_numpy()
                        # set status at switch-on: a label of (org, set) visible by the switch-on day
                        key = pd.Series(list(zip(F.org, F.sig)))
                        vis = pd.Series(F.vday <= on)
                        pre_seen = key.map(vis.groupby(key).any()).to_numpy()
                        if dyn:
                            assert (res["closed_pre_seen"] == (res["closed"] & pre_seen)).all(), "pre-seen mismatch"
                        df = pd.DataFrame({"org": F.org, "tp": tp, "closed": res["closed"],
                                           "audited": res["audited"], "pre_seen": pre_seen})
                        df["missed"] = df["closed"] & ~df["audited"] & df["tp"]
                        df["work"] = ~df["closed"] | df["audited"]
                        df["closed_unseen"] = df["closed"] & ~df["pre_seen"]
                        df["missed_unseen"] = df["missed"] & ~df["pre_seen"]
                        df["tpc"] = df["closed"] & df["tp"]
                        g = df.groupby("org")[["closed", "tpc", "missed", "work", "audited", "closed_unseen",
                                               "missed_unseen"]].sum()
                        g["n"] = df.groupby("org").size()
                        g = g.join(rec[["on_day", "off_day"]])
                        for o, v in g.iterrows():
                            rows_org.append({"alpha": a, "arm": arm, "plan": plan, "rep": rep, "fold": F.f,
                                             "org": int(o), **v.to_dict()})
                        for ev in events:
                            idx = ev["idx"]
                            offd = rec.loc[ev["org"], "off_day"]
                            rows_ev.append({"alpha": a, "arm": arm, "plan": plan, "rep": rep, "fold": F.f,
                                            **{k: v for k, v in ev.items() if k != "idx"},
                                            "missed_injected": int((res["closed"][idx] & ~res["audited"][idx]).sum()),
                                            "off_day": float(offd),
                                            "detected": bool(not np.isnan(offd) and offd >= ev["onset"])})
                        if dyn and plan == "real":
                            forg = pd.factorize(F.org)[1]
                            for (o, s), (d0, had_tp) in res["admitted"].items():
                                sel = (F.org == forg[o]) & (F.sig == s) & (F.dday >= d0)
                                rows_adm.append({"alpha": a, "arm": arm, "fold": F.f, "org": int(o),
                                                 "admitting_grades_had_tp": bool(had_tp),
                                                 "later_incidents": int(sel.sum()),
                                                 "later_closed": int(res["closed"][sel].sum()),
                                                 "later_missed": int((res["closed"][sel] & ~res["audited"][sel]
                                                                      & (F.y[sel] == TP)).sum())})
                    print(a, arm, plan, rep, f"{time.time() - t0:.0f} s", flush=True)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows_org).to_parquet(OUT_DIR / "f4b_orgs.parquet")
    ev = pd.DataFrame(rows_ev)
    ev.to_parquet(OUT_DIR / "f4b_events.parquet")
    pd.DataFrame(rows_adm).to_parquet(OUT_DIR / "f4b_admitted.parquet")
    (OUT_DIR / "f4b_skipped.json").write_text(json.dumps({str(k): v for k, v in skipped.items()}), encoding="utf-8")
    print("runs done", round(time.time() - t0), "s")


def f4b_reproduction(og, ev):
    """With the keyword off, frozen m1 / m0 must reproduce the iteration-2 runs exactly (real streams and the old plan)."""
    from src.lifecycle import OUT_DIR as LC_DIR
    out = {}
    for a in [F4B_PRIMARY_ALPHA, 0.01]:
        bo = pd.read_parquet(LC_DIR / f"b_orgs_a{a}.parquet")
        be = pd.read_parquet(LC_DIR / f"b_events_a{a}.parquet")
        for arm, cfg in [("frozen m1", "eps0.05 m1 law"), ("frozen m0", "eps0.05 m0 law")]:
            cols = ["closed", "missed", "audits", "off_day", "on_day"]
            x = og[(og["alpha"] == a) & (og["arm"] == arm) & (og["plan"] != "new")].rename(columns={"audited": "audits"})
            x = x.sort_values(["rep", "fold", "org"]).reset_index(drop=True)
            b = bo[bo["config"] == cfg].sort_values(["rep", "fold", "org"]).reset_index(drop=True)
            same = len(x) == len(b) and all(np.allclose(x[k].to_numpy(float), b[k].to_numpy(float), equal_nan=True)
                                            for k in cols)
            xe = ev[(ev["alpha"] == a) & (ev["arm"] == arm) & (ev["plan"] == "old")]
            xe = xe.sort_values(["rep", "fold", "org"]).reset_index(drop=True)
            bb = be[be["config"] == cfg].sort_values(["rep", "fold", "org"]).reset_index(drop=True)
            same_ev = len(xe) == len(bb) and (xe["missed_injected"].to_numpy() == bb["missed_injected"].to_numpy()).all()
            out[f"{a} {arm}"] = {"orgs_identical": bool(same), "events_identical": bool(same_ev)}
    return out


def f4b_readout():
    """results/novelty_f4b.json from the saved F4b runs (design note sections 7 and 9). The block "posthoc" was added
    after the claim check (selection-score bootstrap, per-fold and per-repetition ranking, injected misses by scope)."""
    import ast
    from src.lifecycle import B_REPS, holm_over
    og = pd.read_parquet(OUT_DIR / "f4b_orgs.parquet")
    ev = pd.read_parquet(OUT_DIR / "f4b_events.parquet")
    ev["status"] = ev["status"].replace({"admitted before onset": "graded before onset"})
    adm = pd.read_parquet(OUT_DIR / "f4b_admitted.parquet")
    skipped = json.loads((OUT_DIR / "f4b_skipped.json").read_text(encoding="utf-8"))
    res = {"note": "F4b, development lifecycle streams, closed loop, eps 5%, law bet grid (design note section 7). "
                   "'graded before onset' (design: 'admitted before onset') = a label of the set is visible by the "
                   "burst onset, a property of the stream; for m = 3 / 5 it includes sets not yet closable.",
           "reproduction": f4b_reproduction(og, ev), "alpha": {}}
    for a in [F4B_PRIMARY_ALPHA, 0.01]:
        A = res["alpha"][str(a)] = {"arms": {}}
        sk = [v for k, v in skipped.items() if ast.literal_eval(k)[0] == a and ast.literal_eval(k)[1] == "frozen m1"]
        A["new_sets_orgs_skipped_no_new_set_incidents"] = {"total_over_reps": int(sum(sk)), "reps": B_REPS}
        real = og[(og["alpha"] == a) & (og["plan"] == "real")]
        per = {arm: real[real["arm"] == arm].set_index(["fold", "org"]).sort_index() for arm in F4B_ARMS}
        idx = per["frozen m1"].index
        for arm in F4B_ARMS:
            assert per[arm].index.equals(idx)
            assert np.allclose(per[arm]["on_day"].to_numpy(float), per["frozen m1"]["on_day"].to_numpy(float),
                               equal_nan=True), f"on_day differs: {arm}"
        nall = per["frozen m1"]["n"].sum()
        w = np.random.default_rng(SEED).poisson(1.0, size=(N_BOOT, len(idx))).astype(float)
        for arm, t in per.items():
            e_old = ev[(ev["alpha"] == a) & (ev["arm"] == arm) & (ev["plan"] == "old")]
            e_new = ev[(ev["alpha"] == a) & (ev["arm"] == arm) & (ev["plan"] == "new")]
            tab = t.assign(tpc=t["tpc"], closed=t["closed"])
            num, den = t["tpc"].to_numpy(float), t["closed"].to_numpy(float)
            cells = {}
            for (st, rr, du), x in e_new.groupby(["status", "r", "dur"]):
                cells[f"{st} | r {rr} | {du} d"] = {
                    "events": int(len(x)), "share_with_injected_tp": round(float((x["injected_tps"] > 0).mean()), 3),
                    "injected_per_event": round(float(x["injected_tps"].mean()), 2),
                    "missed_per_event": round(float(x["missed_injected"].mean()), 2),
                    "detected": round(float(x["detected"].mean()), 3)}
            A["arms"][arm] = {
                "closed_share": round(float(t["closed"].sum() / nall), 4),
                "tp_share_closed": round(float(num.sum() / max(den.sum(), 1)), 5),
                "tp_share_closed_org_ci": [round(float(v), 5) for v in
                                           np.percentile((w @ num) / np.maximum(w @ den, 1), [2.5, 97.5])],
                "missed_tps": int(t["missed"].sum()), "missed_per_1000": round(float(1000 * t["missed"].sum() / nall), 3),
                "workload_per_1000": round(float(1000 * t["work"].sum() / nall), 1),
                "orgs_over_alpha_holm": holm_over(tab.reset_index(), a),
                "missed_without_top_org": int(t["missed"].sum() - t["missed"].max()),
                "closed_unseen_at_switch_on": int(t["closed_unseen"].sum()),
                "missed_unseen_at_switch_on": int(t["missed_unseen"].sum()),
                "closed_seen_at_switch_on": int(t["closed"].sum() - t["closed_unseen"].sum()),
                "missed_seen_at_switch_on": int(t["missed"].sum() - t["missed_unseen"].sum()),
                "selection_score_missed_per_1000": round(float(1000 * (t["missed"].sum()
                                                                      + e_old["missed_injected"].sum() / B_REPS) / nall), 3),
                "old_plan_missed_injected": int(e_old["missed_injected"].sum()),
                "new_sets": {"events": int(len(e_new)), "injected_tps": int(e_new["injected_tps"].sum()),
                             "missed_injected": int(e_new["missed_injected"].sum()),
                             "by_status": {st: {"events": int(len(x)), "injected_tps": int(x["injected_tps"].sum()),
                                                "missed_injected": int(x["missed_injected"].sum()),
                                                "missed_share": round(float(x["missed_injected"].sum()
                                                                            / max(x["injected_tps"].sum(), 1)), 4),
                                                "detected": round(float(x["detected"].mean()), 4)}
                                           for st, x in e_new.groupby("status")},
                             "cells": cells}}
            if arm.startswith("dynamic"):
                d = adm[(adm["alpha"] == a) & (adm["arm"] == arm)]
                A["arms"][arm]["admitted_sets"] = {
                    str(k): {"sets": int(len(x)), "later_closed": int(x["later_closed"].sum()),
                             "later_missed": int(x["later_missed"].sum())}
                    for k, x in d.groupby("admitting_grades_had_tp")}
        # main test: excess over the chord between frozen m1 and m0, org-cluster bootstrap, all arms paired
        C = {arm: w @ per[arm]["closed"].to_numpy(float) for arm in F4B_ARMS}
        M = {arm: w @ per[arm]["missed"].to_numpy(float) for arm in F4B_ARMS}
        c_obs = {arm: per[arm]["closed"].sum() for arm in F4B_ARMS}
        m_obs = {arm: per[arm]["missed"].sum() for arm in F4B_ARMS}
        r0_obs = (m_obs["frozen m0"] - m_obs["frozen m1"]) / max(c_obs["frozen m0"] - c_obs["frozen m1"], 1)
        r0_b = (M["frozen m0"] - M["frozen m1"]) / np.maximum(C["frozen m0"] - C["frozen m1"], 1)
        tests, pvals = {}, {}
        for arm in [k for k in F4B_ARMS if k.startswith("dynamic")]:
            e_obs = (m_obs[arm] - m_obs["frozen m1"]) - r0_obs * (c_obs[arm] - c_obs["frozen m1"])
            e_b = (M[arm] - M["frozen m1"]) - r0_b * (C[arm] - C["frozen m1"])
            gap = c_obs["frozen m0"] - c_obs["frozen m1"]
            pvals[arm] = float((e_b >= 0).mean())
            tests[arm] = {"E": round(float(e_obs), 1), "E_ci": [round(float(v), 1) for v in np.percentile(e_b, [2.5, 97.5])],
                          "p_one_sided": round(pvals[arm], 4),
                          "recovered_share": round(float((c_obs[arm] - c_obs["frozen m1"]) / max(gap, 1)), 4),
                          "r": round(float((m_obs[arm] - m_obs["frozen m1"]) / max(c_obs[arm] - c_obs["frozen m1"], 1)), 5),
                          "orgs_over_alpha_not_more": bool(A["arms"][arm]["orgs_over_alpha_holm"]
                                                          <= A["arms"]["frozen m1"]["orgs_over_alpha_holm"])}
        # Holm over the three m (primary alpha); at 1% descriptive
        order = sorted(pvals, key=pvals.get)
        holm_ok, k = {}, len(order)
        for i, arm in enumerate(order):
            ok = pvals[arm] <= 0.05 / (k - i) and all(holm_ok.get(o, False) for o in order[:i])
            holm_ok[arm] = bool(ok)
        for arm in tests:
            tests[arm]["holm_E_below_0"] = holm_ok[arm]
            tests[arm]["better_way_to_recover_closing"] = bool(
                a == F4B_PRIMARY_ALPHA and holm_ok[arm] and tests[arm]["recovered_share"] >= 0.25
                and tests[arm]["orgs_over_alpha_not_more"])
        A["r0"] = round(float(r0_obs), 5)
        A["r0_ci"] = [round(float(v), 5) for v in np.percentile(r0_b, [2.5, 97.5])]
        A["main_test"] = tests
        # POST HOC (claim check): iteration 2's selection score, paired org bootstrap (injection repetitions fixed),
        # per fold, per repetition, and old-plan injected misses by scope
        old = ev[(ev["alpha"] == a) & (ev["plan"] == "old")]
        sel = {}
        for arm in F4B_ARMS:
            inj = old[old["arm"] == arm].groupby(["fold", "org"])["missed_injected"].sum().reindex(idx, fill_value=0)
            sel[arm] = per[arm]["missed"].to_numpy(float) + inj.to_numpy(float) / B_REPS
        ph = {"selection_score_diff_vs_frozen_m1_per_1000": {}, "per_fold": {}, "per_rep": {},
              "old_plan_missed_by_scope": {}}
        for arm in F4B_ARMS:
            if arm == "frozen m1":
                continue
            d = sel[arm] - sel["frozen m1"]
            ph["selection_score_diff_vs_frozen_m1_per_1000"][arm] = {
                "diff": round(float(1000 * d.sum() / nall), 3),
                "org_ci": [round(float(v), 3) for v in np.percentile(1000 * (w @ d) / (w @ per["frozen m1"]["n"].to_numpy(float)), [2.5, 97.5])]}
        folds_ = idx.get_level_values(0).to_numpy()
        for f in np.unique(folds_):
            nf = per["frozen m1"]["n"].to_numpy(float)[folds_ == f].sum()
            ph["per_fold"][str(int(f))] = {arm: round(float(1000 * sel[arm][folds_ == f].sum() / nf), 3) for arm in F4B_ARMS}
        for r_ in range(B_REPS):
            ph["per_rep"][str(r_)] = {arm: round(float(1000 * (per[arm]["missed"].sum()
                                                             + old[(old["arm"] == arm) & (old["rep"] == r_)]["missed_injected"].sum()) / nall), 3)
                                      for arm in F4B_ARMS}
        for arm in F4B_ARMS:
            ph["old_plan_missed_by_scope"][arm] = {str(sc): int(x["missed_injected"].sum())
                                                   for sc, x in old[old["arm"] == arm].groupby("scope")}
        A["posthoc"] = ph
        print(a, json.dumps({k: (v["E"], v["E_ci"], v["recovered_share"], v["better_way_to_recover_closing"])
                             for k, v in tests.items()}), flush=True)
    (RESULTS_DIR / "novelty_f4b.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(json.dumps(res["reproduction"]))


def f4b():
    if not all((OUT_DIR / f).exists() for f in ["f4b_orgs.parquet", "f4b_events.parquet", "f4b_admitted.parquet",
                                                "f4b_skipped.json"]):
        f4b_runs()
    f4b_readout()


CAUSE_GROUP = "tech_T1566"
CAUSE_FOLD = 0


def shap_blocks(model, X, rows, cols):
    """TreeSHAP contribution to the TP raw score minus the mean of the other two classes, per feature, and the bias
    (LightGBM pred_contrib, class-major blocks of n_features + 1)."""
    c = model.predict(X[rows], pred_contrib=True).reshape(len(rows), 3, len(cols) + 1)
    d = c[:, TP, :] - c[:, [k for k in range(3) if k != TP], :].mean(axis=1)
    return pd.DataFrame(d[:, :-1], columns=cols), d[:, -1]


def feature_block(c):
    if not c.startswith("m_"):
        return "content"
    if c.startswith(("m_orgsig", "m_detset")):
        return "key memory: (org, detector set) and detector set"
    if c.startswith("m_ent_"):
        return "entity memory, same organization"
    return "entity memory, other organizations"


def loto_cause():
    """POST HOC (design note section 10, user request after section 8): why held-out T1566 scores sit in the middle band.
    Fold 0 refits of the T1566-held-out world and of the official world (both must reproduce the cached scores);
    TreeSHAP blocks for the held-out group and for fold-0 incidents outside it with an unseen detector set; the
    held-out world's training TP shares for memory-less rows, with and without the organization with the most such TPs;
    calibration by score band and composition of the closed pool the 5% threshold is certified on; within-group AUCs
    seen vs held out for every LOTO group; SuspiciousActivity's held-out calibration split by the detector-set rule."""
    from sklearn.metrics import roc_auc_score
    from src.memory import incident_index as _idx
    from src.memory_sets import all_links, build, load_inc
    from src.models import feature_columns, make_model
    t0 = time.time()
    sp, y, base_cols = load_common()
    fold = sp["fold_official"].to_numpy()
    proper = np.flatnonzero(fold >= 0)
    pos = np.full(len(sp), -1)
    pos[proper] = np.arange(len(proper))
    tp_all = y == TP
    org_all = sp["OrgId"].to_numpy()
    base = pd.read_parquet(PROCESSED_DIR / "features.parquet", columns=base_cols).astype("float32")
    in_g = base[CAUSE_GROUP].to_numpy() > 0
    _, sig = load_inc()
    links = all_links(_idx(), sig)
    s_off = np.load(SCORE)[:, TP]
    res = {"note": "POST HOC, descriptive (design note section 10). SHAP: TP raw-score contribution minus the mean of "
                   "the other two classes, against the average training row; fold 0 only.",
           "group": CAUSE_GROUP, "fold": CAUSE_FOLD}
    ev = proper[fold[proper] == CAUSE_FOLD]
    g_rows = ev[in_g[ev]]
    for world, remove in [("held_out", True), ("seen", False)]:
        f = fold.copy()
        f[f == CAUSE_FOLD] = -1
        if remove:
            f[in_g] = -1
        mem = build(sp, links, f)
        cols = [c for c in feature_columns("base+memory", base_cols, list(mem.columns))
                if c in base_cols or mem[c].notna().any()]
        Xdf = pd.concat([base, mem.reset_index(drop=True)], axis=1)[cols]
        X = Xdf.to_numpy(dtype=np.float32)
        drop = in_g[proper] if remove else np.zeros(len(proper), bool)
        tr = proper[(fold[proper] != CAUSE_FOLD) & ~drop]
        model = make_model("lgbm_tuned").fit(X[tr], y[tr])
        p_ev = model.predict_proba(X[ev])[:, TP]
        ref = (np.load(OUT_DIR / f"loto_{CAUSE_GROUP}.npy")[pos[ev], 0].astype(float) if remove else s_off[pos[ev]])
        res[f"reproduction_max_abs_diff_{world}"] = float(np.abs(p_ev - ref).max())
        if not remove:
            continue
        # what training rows of this world say about "no memory"
        tps = tp_all[tr]
        res["training_rows_held_out_world"] = {}
        for colm in ["m_orgsig_n_log", "m_detset_n_log"]:
            z = Xdf[colm].to_numpy()[tr] < 1e-6
            top = pd.Series(org_all[tr][z & tps]).value_counts()
            o = int(top.index[0])
            keep = org_all[tr] != o
            res["training_rows_held_out_world"][colm + " = 0"] = {
                "rows": int(z.sum()), "tp_share": round(float(tps[z].mean()), 4),
                "tp_share_rest": round(float(tps[~z].mean()), 4), "org_with_most_tps": o,
                "its_share_of_tps": round(float(top.iloc[0] / top.sum()), 4),
                "tp_share_without_it": round(float(tps[z & keep].mean()), 4),
                "tp_share_rest_without_it": round(float(tps[~z & keep].mean()), 4)}
        oth = ev[~in_g[ev] & (Xdf["m_detset_n_log"].to_numpy()[ev] < 1e-6)]
        for name, rows in [("held-out group", g_rows), ("outside the group, detector set unseen", oth)]:
            d, bias = shap_blocks(model, X, rows, cols)
            blocks = d.T.groupby([feature_block(c) for c in d.columns]).sum().T.mean()
            pr = model.predict_proba(X[rows])[:, TP]
            m = d.mean().sort_values()
            res[name] = {"n": int(len(rows)), "p_tp_median": round(float(np.median(pr)), 4),
                         "p_tp_q05_q95": [round(float(v), 4) for v in np.quantile(pr, [0.05, 0.95])],
                         "bias": round(float(bias.mean()), 3), "block_mean": {k: round(float(v), 3) for k, v in blocks.items()},
                         "top_up": {k: round(float(v), 3) for k, v in m.tail(6)[::-1].items()},
                         "top_down": {k: round(float(v), 3) for k, v in m.head(6).items()}}
        print(world, f"{time.time() - t0:.0f} s", flush=True)
    # all folds, from the LOTO caches: calibration, within-group AUC, the certified pool at 5%
    loto_res = json.loads((RESULTS_DIR / "novelty_loto.json").read_text(encoding="utf-8"))
    tp = tp_all[proper]
    gfeat = pd.read_parquet(PROCESSED_DIR / "features.parquet", columns=LOTO_GROUPS).iloc[proper]
    res["groups"] = {}
    for g in LOTO_GROUPS:
        arr = np.load(OUT_DIR / f"loto_{g}.npy")
        s, unseen = arr[:, 0].astype(float), arr[:, 1] > 0.5
        m = gfeat[g].to_numpy() > 0
        r = {"auc_within_seen": round(float(roc_auc_score(tp[m], s_off[m])), 4),
             "auc_within_held_out": round(float(roc_auc_score(tp[m], s[m])), 4),
             "mean_p_seen": round(float(s_off[m].mean()), 4), "mean_p_held_out": round(float(s[m].mean()), 4),
             "tp_share": round(float(tp[m].mean()), 4)}
        for lab, mm in [("detector set unseen", m & unseen), ("detector set seen", m & ~unseen)]:
            if mm.any():
                r[lab] = {"n": int(mm.sum()), "mean_p_held_out": round(float(s[mm].mean()), 4),
                          "tp_share": round(float(tp[mm].mean()), 4)}
        lam = loto_res["groups"][g]["0.05"]["held_out"]["lambda"]
        pool = ~m & (s <= lam)
        bands = [0, 0.05, 0.1, 0.3, 0.5, 0.7, lam]
        r["pool_at_5pct"] = {"lambda": lam, "closed": int(pool.sum()), "mean_p": round(float(s[pool].mean()), 4),
                             "tp_share": round(float(tp[pool].mean()), 4),
                             "share_below_0.05": round(float((s[pool] < 0.05).mean()), 4),
                             "tp_share_below_0.05": round(float(tp[pool & (s < 0.05)].mean()), 4),
                             "closed_at_0.05_or_more": int((pool & (s >= 0.05)).sum()),
                             "bands": [{"band": f"{lo:.2f}-{hi:.3f}", "n": int((pool & (s >= lo) & (s < hi)).sum()),
                                        "mean_p": round(float(s[pool & (s >= lo) & (s < hi)].mean()), 4),
                                        "tp_share": round(float(tp[pool & (s >= lo) & (s < hi)].mean()), 4)}
                                       for lo, hi in zip(bands[:-1], bands[1:]) if (pool & (s >= lo) & (s < hi)).any()]}
        res["groups"][g] = r
    res["seconds"] = round(time.time() - t0, 1)
    (RESULTS_DIR / "novelty_loto_cause.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(json.dumps({k: v for k, v in res.items() if k != "groups"}, indent=1))


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    if cmd == "f4b":
        f4b()
    elif cmd == "loto_cause":
        loto_cause()
    elif cmd == "loto":
        loto()
    elif cmd == "loto_null":
        loto_null()
    elif cmd == "loto_feasibility":
        loto_feasibility()
    elif cmd == "gates":
        gates()
    elif cmd == "bar":
        bar()
    elif cmd == "deciles":
        deciles()
    else:
        print(__doc__)
