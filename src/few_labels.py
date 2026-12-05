"""Stage 4, F3: how many of its own labels a new organization needs (k-label curves), for grading and for auto-closing.

Usage (from the repository root, after python -m src.auto_close test and python -m src.org_protocol):
    python -m src.few_labels epita             # EpiTA's locked protocol, reproduced on our data (train only)
    python -m src.few_labels org               # our protocol on the organization folds (fold_org, train-proper only)
    python -m src.few_labels certify_org       # organization-level certification re-draws (train only)
    python -m src.few_labels certify_lofo_dev  # the test column's certificate design on development queries
    python -m src.few_labels test_column       # the registered official-test column (scored once; a rerun recomputes
                                               # it from the same code, it does not assert the committed numbers)
    python -m src.few_labels test_column_lr    # post hoc: + LR chain + k on the same test queries (cached predictions)
    (figures: python -m src.stage4_figures)

Output: results/few_labels_{epita,org,org_certify,org_certify_lofo,org_test,org_test_lr}.json, data/processed/few_labels/.
The development commands and test_column_lr add "LR chain + k" (docs/stage4_comparator_design.md section 9).

Settings
    epita   Yang, Luo, Tan, EpiTA (Zenodo 24560767, github.com/yangguizheng/EpiTA): the 313 "locked" organizations of
            their org_groups.csv (data/external/epita_org_groups.csv; graded-incident counts checked against ours for
            all 1,237 listed orgs). Per organization, incidents sorted by first evidence time (seconds, stable); the
            first half is onboarding, the second half (79,480 incidents) is the query for every k; support = the first
            k incidents of the first half, k = 0, 5, 10, 20, 50 (the whole first half if it is shorter). Metric: pooled
            3-class macro-F1 over the query incidents (their headline: EpiTA 84.14 +- 1.26 at k = 10, support
            matching 80.59, support majority 78.88, org majority of the whole first half 84.31). Training / reference
            pool here = train-proper incidents of all other organizations (EpiTA uses all of them, incl. the 10%
            that is our calibration slice). Sanity rows reproduce their support majority and first-half majority.
    org     organization folds (fold_org, seed 0; src.org_protocol): each fold's organizations are new in turn, the
            other four folds are the pool. Day granularity (incident times carry ~3 h of noise): incidents ordered by
            first day, ties in a seeded random order; support = the earliest k; a FIXED organization set and query for
            every k: organizations with >= 25 support incidents and >= MIN_QUERY incidents starting after the day of
            their 25th incident; query = those incidents (labels of the support are known before the query day).
            Arms: all query incidents; without query incidents sharing an alert component with the k-support.
            A k-specific curve (organizations with >= k + MIN_QUERY incidents, query after the day of the k-th
            incident; organization counts per k) is reported too.

Methods (each sees the pool's labels and the k support labels of the target organization, nothing else)
    support majority    majority grade of the k support labels (ties: BP, FP, TP order), else the pool's majority
                        (EpiTA's control C3)
    own lookup          majority grade of the support incidents with the same detector set, else the support
                        majority, else the detector set's majority in the pool, else the pool majority (hard back-off)
    org-free chain + k  the org-free chain of src.org_protocol (pool counts: detector set in any org, then cross-org
                        IP, account and other entity families; alpha 3) times the organization's support grade mix
                        (org x detector-set combination as in src.entity_lookup), then the within-org levels of the
                        smoothed c+e chain counted on the support only (org IP, org account, org detector set, and the
                        finer levels; alpha 1, src.entity_lookup); k = 0 is the org-free chain itself
    lgbm + k            LightGBM (lgbm_tuned settings, base+memory) trained on the pool with memory cross-fitted over
                        official folds inside the pool (so it learns to use within-org memory of any depth); query
                        memory = the whole pool + the target organization's k support incidents
    lgbm episodic + org the episodic model plus an organization-level memory block (the grade mix of the
                        organization's visible references): added after the EpiTA-protocol run, because the memory
                        blocks had no organization level while the support majority alone reaches 78.9 at k = 10
    lgbm episodic + k   the same LightGBM, but trained on memory of the depth it meets at deployment (EpiTA's episodic
                        idea applied to the memory features): within-org memory blocks ((org, detector set), in-org
                        entities) of every row come only from its organization's earliest k incidents (pool
                        organizations: the same ordering rule as the targets), cross-org blocks from the whole pool;
                        trained on pool incidents outside their organization's k earliest; one model per k
Readouts per method and k: pooled macro-F1 with an org-cluster bootstrap interval, per-class F1, mean per-org
accuracy, org-averaged macro-F1 (orgs with >= MIN_ORG_F1 query incidents), paired differences with org-cluster
intervals; auto-closing at the frozen stage-3 thresholds (results/auto_close_registered.json, official model blind)
applied to the lgbm + k score unchanged: closed share, TP share among closed with exact and org-cluster intervals, TP
loss share (realized only: no guarantee is claimed for new organizations, src.auto_close).
"""
import json
import sys
import time

import numpy as np
import pandas as pd

from src.auto_close import ALPHAS, DELTA as DELTA_ORG, evaluate
from src.baselines import codes, smooth
from src.config import PROCESSED_DIR, RESULTS_DIR, ROOT, to_json
from src.memory import incident_index
from src.memory_sets import all_links, build, load_inc
from src.metrics import CLASSES, bootstrap_ci, macro_f1, paired_bootstrap
from src.models import feature_columns, load_common, make_model

TP = CLASSES.index("TruePositive")
K_EPITA = [0, 5, 10, 20, 50]
K_ORG = [0, 5, 10, 25]
MIN_QUERY = 10
MIN_ORG_F1 = 50
N_BOOT = 1000
SEED = 0
OUT_DIR = PROCESSED_DIR / "few_labels"
EPITA_GROUPS = ROOT / "data" / "external" / "epita_org_groups.csv"
ALPHA_ORGFREE = 3          # src.org_protocol: org-free chain alpha by out-of-fold macro-F1 (results/org_protocol.json)
ALPHA_WITHIN = 1           # src.entity_lookup: smoothed c+e alpha by out-of-fold macro-F1 (results/entity_lookup.json)
WITHIN_CHAIN = ["org_ip", "org_account", "org_sig", "orgsig_ip", "orgsig_account", "content"]
METHODS = ["support majority", "own lookup", "org-free chain + k", "lgbm + k", "lgbm episodic + k",
           "lgbm episodic + org"]
# development only (docs/stage4_comparator_design.md section 9.2): the likelihood-ratio chain as the org-free part,
# alpha = its draw-0 alpha by out-of-fold macro-F1 (results/comparator.json); never in the registered test column
LR_METHOD = "LR chain + k"
ALPHA_LR = 1
LR_PAIRS = [(LR_METHOD, "org-free chain + k"), ("lgbm episodic + org", LR_METHOD), ("lgbm episodic + k", LR_METHOD),
            (LR_METHOD, "own lookup"), ("lgbm + k", LR_METHOD)]


# ---------------------------------------------------------------- data


class Data:
    def __init__(self):
        sp, y, base_cols = load_common()
        _, sig = load_inc()
        self.sp, self.y, self.base_cols, self.sig = sp, y, base_cols, sig
        self.org = sp["OrgId"].to_numpy()
        self.fold = sp["fold_official"].to_numpy()
        self.proper = self.fold >= 0
        self.labeled = y >= 0
        self.idx = incident_index()
        assert (self.idx["iid"].to_numpy() == sp["iid"].to_numpy()).all()
        self.links = all_links(self.idx, sig)
        self.comp = sp["component_all"].to_numpy()
        inc = pd.read_parquet(PROCESSED_DIR / "incidents.parquet", columns=["split", "OrgId", "IncidentId", "first_seen"])
        inc["file_pos"] = np.arange(len(inc))
        m = sp[["split", "OrgId", "IncidentId"]].merge(inc, on=["split", "OrgId", "IncidentId"], how="left")
        assert m["file_pos"].notna().all()
        self.first_seen = m["first_seen"].to_numpy()
        self.file_pos = m["file_pos"].to_numpy()
        self.first_day = sp["first_day"].to_numpy()


def epita_setting(D):
    """Targets = EpiTA's locked organizations: {k: support rows}, query rows, pool rows."""
    g = pd.read_csv(EPITA_GROUPS)
    graded = pd.Series(D.org[D.labeled & (D.sp["split"] == "train").to_numpy()]).value_counts()
    assert (graded.reindex(g["OrgId"]).to_numpy() == g["graded_incidents"].to_numpy()).all(), "org sizes differ"
    locked = g.loc[g["group"] == "locked", "OrgId"].to_numpy()
    rows = np.flatnonzero(np.isin(D.org, locked) & D.labeled & (D.sp["split"] == "train").to_numpy())
    o = np.lexsort((D.file_pos[rows], D.first_seen[rows], D.org[rows]))
    rows = rows[o]
    r = pd.Series(D.org[rows]).groupby(D.org[rows]).cumcount().to_numpy()
    n = pd.Series(D.org[rows]).map(pd.Series(D.org[rows]).value_counts()).to_numpy()
    first = r < n // 2
    query = rows[~first]
    support = {k: rows[first & (r < k)] for k in K_EPITA}
    pool = np.flatnonzero(D.proper & ~np.isin(D.org, locked))
    half = rows[first]
    return {"name": "epita", "order": "epita", "support": support, "query": query, "pool": pool, "first_half": half,
            "targets": rows, "n_query": int(len(query)), "orgs": int(len(locked))}


def org_fold_settings(D, seed=0):
    """Our protocol: one setting per organization fold."""
    fold_org = D.sp["fold_org"].to_numpy()
    rng = np.random.default_rng(seed)
    tie = rng.permutation(len(D.sp))
    out = []
    for f in range(5):
        rows = np.flatnonzero(fold_org == f)
        rows = rows[np.lexsort((tie[rows], D.first_day[rows], D.org[rows]))]
        org = D.org[rows]
        r = pd.Series(org).groupby(org).cumcount().to_numpy()
        kmax = max(K_ORG)
        # day of the kmax-th incident per org; fixed set = orgs with >= MIN_QUERY incidents after that day
        day_k = pd.Series(D.first_day[rows][r == kmax - 1], index=org[r == kmax - 1])
        after = D.first_day[rows] > pd.Series(org).map(day_k).fillna(np.inf).to_numpy()
        n_after = pd.Series(after).groupby(org).sum()
        keep = n_after.index[n_after >= MIN_QUERY]
        in_set = np.isin(org, keep)
        query = rows[in_set & after]
        support = {k: rows[r < k] for k in K_ORG}       # every org of the fold gets its earliest k labels
        # k-specific: every org with >= k + MIN_QUERY... incidents after the day of its k-th incident
        kspec = {}
        for k in K_ORG:
            if k == 0:
                kspec[k] = {"query": rows}
                continue
            dk = pd.Series(D.first_day[rows][r == k - 1], index=org[r == k - 1])
            aft = D.first_day[rows] > pd.Series(org).map(dk).fillna(np.inf).to_numpy()
            na = pd.Series(aft).groupby(org).sum()
            ok = np.isin(org, na.index[na >= MIN_QUERY])
            kspec[k] = {"query": rows[ok & aft]}
        pool = np.flatnonzero(D.proper & (fold_org != f) & (fold_org >= 0))
        out.append({"name": f"org fold {f}", "order": "org", "support": support, "query": query, "pool": pool, "targets": rows,
                    "kspec": kspec, "n_query": int(len(query)), "orgs": int(len(keep)), "orgs_in_fold": int(len(np.unique(org)))})
    return out


# ---------------------------------------------------------------- counting rules


def class_counts(key, y, ref, n_keys):
    return np.bincount(key[ref] * 3 + y[ref], minlength=n_keys * 3).reshape(n_keys, 3).astype(float)


def majority(counts, fallback):
    """Argmax with ties to the first class (BP, FP, TP); rows with no count get the fallback."""
    has = counts.sum(axis=1) > 0
    return np.where(has, counts.argmax(axis=1), fallback)


def support_rules(D, S, support, rows):
    """Support majority and own lookup for the given rows (all rows of the target organizations)."""
    y = D.y
    pool_major = int(np.bincount(y[S["pool"]], minlength=3).argmax())
    ref = np.zeros(len(D.sp), bool)
    ref[support] = True
    org_k = codes(D.org)
    org_c = class_counts(org_k, y, ref, org_k.max() + 1)[org_k[rows]]
    sm = majority(org_c, pool_major)
    os_k = codes(D.org, D.sig)
    os_c = class_counts(os_k, y, ref, os_k.max() + 1)[os_k[rows]]
    pool_ref = np.zeros(len(D.sp), bool)
    pool_ref[S["pool"]] = True
    s_k = codes(D.sig)
    s_c = class_counts(s_k, y, pool_ref, s_k.max() + 1)[s_k[rows]]
    own = majority(os_c, majority(org_c, majority(s_c, pool_major)))
    return {"support majority": sm, "own lookup": own}


def orgfree_levels(D, S):
    """Org-free chain inputs for every incident: detector-set counts and cross-org entity counts from the pool
    (other organizations only), and the pool prior."""
    from src.entity_lookup import counted_levels, entity_links
    from src.org_protocol import XORG_CHAIN
    fold = np.full(len(D.sp), -1)
    fold[S["pool"]] = 0
    from src.memory import FAMILIES, build_links
    lk = entity_links(D.sp, D.idx, D.sig)
    lk.pop("org_sig_check")
    xorg = {f"xorg_{f}": build_links("entity", D.idx, cols) for f, cols in FAMILIES.items()}   # as src.org_protocol
    assert set(XORG_CHAIN) <= set(xorg)
    lv = counted_levels(D.sp, xorg, fold)
    ref = fold >= 0
    s_k = codes(D.sig)
    lv["sig"] = class_counts(s_k, D.y, ref, s_k.max() + 1)[s_k]
    prior = np.bincount(D.y[ref], minlength=3) / ref.sum()
    within = {k: v for k, v in lk.items() if k in WITHIN_CHAIN and k != "org_sig"}
    return lv, prior, within


def orgfree_chain_k(D, S, lv, prior, within, support, rows, lr=False):
    """org-free chain x support org mix, then within-org c+e levels counted on the support only. lr: the org-free
    part is the likelihood-ratio chain (alpha ALPHA_LR) instead of the counting chain."""
    from src.entity_lookup import counted_levels
    from src.org_protocol import chain, lr_chain
    lvr = {k: v[rows] for k, v in lv.items()}
    p = lr_chain(lvr, prior, ALPHA_LR) if lr else chain(lvr, prior, ALPHA_ORGFREE)
    if len(support) == 0:
        return p
    ref = np.zeros(len(D.sp), bool)
    ref[support] = True
    org_k = codes(D.org)
    org_c = class_counts(org_k, D.y, ref, org_k.max() + 1)[org_k[rows]]
    h_org = smooth(org_c, prior, ALPHA_WITHIN)
    p = p * h_org / prior
    p /= p.sum(axis=1, keepdims=True)
    fold = np.full(len(D.sp), -1)
    fold[support] = 0
    wl = counted_levels(D.sp, within, fold)
    os_k = codes(D.org, D.sig)
    wl["org_sig"] = class_counts(os_k, D.y, ref, os_k.max() + 1)[os_k]
    for name in WITHIN_CHAIN:
        p = smooth(wl[name][rows], p, ALPHA_WITHIN)
    return p


# ---------------------------------------------------------------- learned model


def lgbm_k(D, S, ks, rows, tag):
    """{k: P (len(rows), 3)} for LightGBM trained on the pool; cached per setting and k."""
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    paths = {k: OUT_DIR / f"{tag}__lgbm__k{k}.npy" for k in ks}
    if all(p.exists() for p in paths.values()):
        return {k: np.load(p) for k, p in paths.items()}
    t0 = time.time()
    base = pd.read_parquet(PROCESSED_DIR / "features.parquet", columns=D.base_cols).astype("float32")
    pool = S["pool"]
    fold_tr = np.full(len(D.sp), -1)
    fold_tr[pool] = D.fold[pool]                       # official folds inside the pool: within-org memory of any depth
    mem = build(D.sp, D.links, fold_tr)
    cols = [c for c in feature_columns("base+memory", D.base_cols, list(mem.columns))
            if c in D.base_cols or mem.loc[pool, c].notna().any()]
    X = pd.concat([base, mem.reset_index(drop=True)], axis=1)[cols].to_numpy(dtype=np.float32)
    model = make_model("lgbm_tuned").fit(X[pool], D.y[pool])
    print(f"  {tag}: trained in {time.time() - t0:.0f} s", flush=True)
    out = {}
    for k in ks:
        t = time.time()
        f = np.full(len(D.sp), -1)
        f[pool] = 0
        f[S["support"][k] if not isinstance(k, tuple) else k[1]] = 0
        mq = build(D.sp, D.links, f)
        Xq = pd.concat([base.iloc[rows].reset_index(drop=True), mq.iloc[rows].reset_index(drop=True)], axis=1)[cols]
        out[k] = model.predict_proba(Xq.to_numpy(dtype=np.float32)).astype(np.float32)
        np.save(paths[k], out[k])
        print(f"  {tag}: k = {k} scored in {time.time() - t:.0f} s", flush=True)
    return out


def pool_rank(D, pool, mode, seed=SEED):
    """Rank of every pool incident within its organization (earliest = 0) by the setting's ordering rule; -1
    elsewhere. mode "epita": first evidence time in seconds, stable; "org": first day, ties in a seeded order."""
    rank = np.full(len(D.sp), -1)
    if mode == "epita":
        o = np.lexsort((D.file_pos[pool], D.first_seen[pool], D.org[pool]))
    else:
        tie = np.random.default_rng(seed).permutation(len(D.sp))
        o = np.lexsort((tie[pool], D.first_day[pool], D.org[pool]))
    rows = pool[o]
    rank[rows] = pd.Series(D.org[rows]).groupby(D.org[rows]).cumcount().to_numpy()
    return rank


def lgbm_episodic(D, S, ks, rows, tag, org_block=False):
    """{k: P (len(rows), 3)}: LightGBM trained on memory of deployment depth k (see the module docstring).
    org_block: add an organization-level memory block m_org (the grade mix of the organization's visible
    references, same smoothing and columns as the other blocks)."""
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    name = "lgbm_episodic_org" if org_block else "lgbm_episodic"
    paths = {k: OUT_DIR / f"{tag}__{name}__k{k}.npy" for k in ks}
    if all(p.exists() for p in paths.values()):
        return {k: np.load(p) for k, p in paths.items()}
    t0 = time.time()
    base = pd.read_parquet(PROCESSED_DIR / "features.parquet", columns=D.base_cols).astype("float32")
    pool = S["pool"]
    rank = pool_rank(D, pool, S["order"])
    within = {n: lk for n, lk in D.links.items() if n.startswith(("m_orgsig", "m_ent_"))}
    cross = {n: lk for n, lk in D.links.items() if n not in within}
    if org_block:
        within = {"m_org": (pd.DataFrame({"iid": D.sp["iid"].to_numpy(), "key": codes(D.org).astype(np.int64)}), False),
                  **within}
    fold_tr = np.full(len(D.sp), -1)
    fold_tr[pool] = D.fold[pool]
    mem_cross = build(D.sp, cross, fold_tr).reset_index(drop=True)
    out = {}
    for k in ks:
        t = time.time()
        f = np.full(len(D.sp), -1)
        f[pool[rank[pool] < k]] = 0
        f[S["support"][k]] = 0
        mem_within = build(D.sp, within, f).reset_index(drop=True)
        mem = pd.concat([mem_within, mem_cross], axis=1)
        train = pool[rank[pool] >= k]
        cols = [c for c in feature_columns("base+memory", D.base_cols, list(mem.columns))
                if c in D.base_cols or mem.loc[train, c].notna().any()]
        X = pd.concat([base, mem], axis=1)[cols].to_numpy(dtype=np.float32)
        model = make_model("lgbm_tuned").fit(X[train], D.y[train])
        out[k] = model.predict_proba(X[rows]).astype(np.float32)
        np.save(paths[k], out[k])
        print(f"  {tag}: episodic k = {k} trained and scored in {time.time() - t:.0f} s ({len(cols)} columns)", flush=True)
    print(f"  {tag}: episodic done in {time.time() - t0:.0f} s", flush=True)
    return out


# ---------------------------------------------------------------- readouts


def scores(y, pred, org):
    ci = bootstrap_ci(y, pred, clusters=org, n_boot=N_BOOT)
    f1 = {}
    for c, name in enumerate(CLASSES):
        tp = ((pred == c) & (y == c)).sum()
        f1[name] = round(2 * tp / max((pred == c).sum() + (y == c).sum(), 1), 4)
    df = pd.DataFrame({"o": org, "ok": y == pred})
    acc = df.groupby("o")["ok"].mean()
    sizes = df.groupby("o").size()
    big = sizes.index[sizes >= MIN_ORG_F1]
    return {"macro_f1": round(macro_f1(y, pred), 4), "org_ci": [round(ci["ci_low"], 4), round(ci["ci_high"], 4)],
            "f1": f1, "org_mean_accuracy": round(float(acc.mean()), 4),
            "org_mean_macro_f1": round(float(np.mean([macro_f1(y[org == o], pred[org == o]) for o in big])), 4) if len(big) else None,
            "orgs": int(len(acc)), "orgs_f1": int(len(big)), "n": int(len(y))}


def closing(p_tp, y, org, thresholds):
    tp = y == TP
    return {str(a): evaluate(p_tp, tp, thresholds[str(a)]["threshold"], org, a) for a in ALPHAS}


def frozen_thresholds():
    return json.loads((RESULTS_DIR / "auto_close_registered.json").read_text(encoding="utf-8"))["official"]["ltt model blind"]


def run_setting(D, S, ks, lv, prior, within, extra_rows=None, lr=False):
    """Predictions of every method for every k on the setting's target rows (query and, for k-specific curves,
    extra rows). Returns {method: {k: proba or labels over S["targets"]}}. lr: also LR_METHOD (development only)."""
    rows = S["targets"]
    preds = {m: {} for m in METHODS + ([LR_METHOD] if lr else [])}
    probs = {"org-free chain + k": {}, "lgbm + k": {}, "lgbm episodic + k": {}, "lgbm episodic + org": {}}
    if lr:
        probs[LR_METHOD] = {}
    lg = lgbm_k(D, S, ks, rows, S["name"].replace(" ", "_"))
    le = lgbm_episodic(D, S, ks, rows, S["name"].replace(" ", "_"))
    lo = lgbm_episodic(D, S, ks, rows, S["name"].replace(" ", "_"), org_block=True)
    for k in ks:
        sup = S["support"][k]
        r = support_rules(D, S, sup, rows)
        preds["support majority"][k] = r["support majority"]
        preds["own lookup"][k] = r["own lookup"]
        p = orgfree_chain_k(D, S, lv, prior, within, sup, rows)
        probs["org-free chain + k"][k] = p
        preds["org-free chain + k"][k] = p.argmax(1)
        if lr:
            p = orgfree_chain_k(D, S, lv, prior, within, sup, rows, lr=True)
            probs[LR_METHOD][k] = p
            preds[LR_METHOD][k] = p.argmax(1)
        probs["lgbm + k"][k] = lg[k]
        preds["lgbm + k"][k] = lg[k].argmax(1)
        probs["lgbm episodic + k"][k] = le[k]
        preds["lgbm episodic + k"][k] = le[k].argmax(1)
        probs["lgbm episodic + org"][k] = lo[k]
        preds["lgbm episodic + org"][k] = lo[k].argmax(1)
    return preds, probs


def epita_main():
    start = time.time()
    D = Data()
    S = epita_setting(D)
    print("epita setting", S["n_query"], "query incidents,", S["orgs"], "orgs", flush=True)
    lv, prior, within = orgfree_levels(D, S)
    preds, probs = run_setting(D, S, K_EPITA, lv, prior, within, lr=True)
    pos = pd.Series(np.arange(len(S["targets"])), index=S["targets"])
    q = pos[S["query"]].to_numpy()
    y, org = D.y[S["query"]], D.org[S["query"]]
    out = {"setting": "epita locked", "n_query": S["n_query"], "orgs": S["orgs"], "pool": int(len(S["pool"])),
           "external": {"EpiTA k=0/5/10/20/50": [43.70, 82.24, 84.14, 84.87, 88.65],
                        "support matching": [None, 79.08, 80.59, 82.19, 87.04],
                        "support majority C3": [None, 76.95, 78.88, 79.44, 80.80],
                        "first-half org majority": 84.31,
                        "source": "github.com/yangguizheng/EpiTA results/revision_numbers.json (lock), pooled macro-F1 %"},
           "methods": {}, "pairs": {}, "closing": {}}
    # first-half org majority (all labels of the onboarding half): the reference EpiTA reaches at k = 10
    r = support_rules(D, S, S["first_half"], S["targets"])["support majority"][q]
    out["first_half_majority"] = scores(y, r, org)
    th = frozen_thresholds()
    for m in METHODS + [LR_METHOD]:
        out["methods"][m] = {str(k): scores(y, preds[m][k][q], org) for k in K_EPITA}
    for k in K_EPITA:
        out["pairs"][str(k)] = {}
        for a, b in [("lgbm + k", "support majority"), ("lgbm + k", "org-free chain + k"),
                     ("org-free chain + k", "support majority"), ("own lookup", "support majority"),
                     ("lgbm episodic + k", "lgbm + k"), ("lgbm episodic + k", "org-free chain + k"),
                     ("lgbm episodic + k", "own lookup"), ("lgbm episodic + org", "lgbm episodic + k"),
                     ("lgbm episodic + org", "org-free chain + k")] + LR_PAIRS:
            d = paired_bootstrap(y, preds[a][k][q], preds[b][k][q], clusters=org, n_boot=N_BOOT)
            out["pairs"][str(k)][f"{a} - {b}"] = [round(d["estimate"], 4), round(d["ci_low"], 4), round(d["ci_high"], 4)]
        out["closing"][str(k)] = {m: closing(probs[m][k][q, TP], y, org, th)
                                  for m in ["lgbm + k", "lgbm episodic + k", "lgbm episodic + org"]}
    out["seconds"] = round(time.time() - start, 1)
    same_as_committed(RESULTS_DIR / "few_labels_epita.json", out)
    (RESULTS_DIR / "few_labels_epita.json").write_text(to_json(out, indent=1, default=float), encoding="utf-8")
    for m in METHODS + [LR_METHOD]:
        print(m, [out["methods"][m][str(k)]["macro_f1"] for k in K_EPITA])
    print("first-half majority", out["first_half_majority"]["macro_f1"], "done", out["seconds"], "s")


def same_as_committed(path, out):
    """Every number of the saved result that the new run also writes must be unchanged (section 9.2 of
    docs/stage4_comparator_design.md: adding the LR row may not move an existing row)."""
    if not path.exists():
        return
    old = json.loads(path.read_text(encoding="utf-8"))

    def check(a, b, where):
        if isinstance(a, dict):
            for key, v in a.items():
                if key != "seconds":
                    assert key in b, f"{where}/{key} missing in the new run"
                    check(v, b[key], f"{where}/{key}")
        else:
            assert json.loads(to_json(b, default=float)) == a, f"{where}: {a} -> {b}"
    check(old, out, path.name)


def shares_alert_with(D, rows, support):
    """Rows whose alert component also holds a support incident."""
    return np.isin(D.comp[rows], D.comp[support]) if len(support) else np.zeros(len(rows), bool)


def org_main(seed=0):
    """Our protocol over the organization folds: per fold, predictions on all target rows; readouts pooled over
    folds on the fixed organization set (with / without alert sharing) and the k-specific curve."""
    start = time.time()
    D = Data()
    settings = org_fold_settings(D, seed)
    th = frozen_thresholds()
    ks = K_ORG
    methods = METHODS + [LR_METHOD]
    pooled = {m: {k: [] for k in ks} for m in methods}
    LG = ["lgbm + k", "lgbm episodic + k", "lgbm episodic + org"]
    p_tp = {m: {k: [] for k in ks} for m in LG}
    ys, orgs, noshare = [], [], {k: [] for k in ks}
    kspec = {m: {k: {"y": [], "p": [], "o": []} for k in ks} for m in methods}
    folds = []
    for S in settings:
        print(S["name"], S["orgs"], "orgs in the fixed set,", S["n_query"], "query incidents", flush=True)
        lv, prior, within = orgfree_levels(D, S)
        preds, probs = run_setting(D, S, ks, lv, prior, within, lr=True)
        pos = pd.Series(np.arange(len(S["targets"])), index=S["targets"])
        if seed == 0:   # k = 0 reproduces the org-free chain of src.org_protocol (same references: the other folds)
            z = np.load(PROCESSED_DIR / "lookups" / "org_oof.npz")
            ref = pd.Series(np.arange(len(z["rows"])), index=z["rows"])[S["targets"]].to_numpy()
            assert np.allclose(probs["org-free chain + k"][0], z["proba__org-free_chain"][ref], atol=1e-5)
            assert np.allclose(probs[LR_METHOD][0], z["proba__LR_chain"][ref], atol=1e-5)
        q = pos[S["query"]].to_numpy()
        ys.append(D.y[S["query"]])
        orgs.append(D.org[S["query"]])
        for k in ks:
            noshare[k].append(~shares_alert_with(D, S["query"], S["support"][k]))
            for m in LG:
                p_tp[m][k].append(probs[m][k][q, TP])
            for m in methods:
                pooled[m][k].append(preds[m][k][q])
            # k-specific curve: same predictions (the support is the earliest k of every org of the fold)
            qq = pos[S["kspec"][k]["query"]].to_numpy()
            for m in methods:
                kspec[m][k]["y"].append(D.y[S["kspec"][k]["query"]])
                kspec[m][k]["p"].append(preds[m][k][qq])
                kspec[m][k]["o"].append(D.org[S["kspec"][k]["query"]])
        folds.append({"fold": S["name"], "orgs_fixed_set": S["orgs"], "orgs_in_fold": S["orgs_in_fold"],
                      "query": S["n_query"], "pool": int(len(S["pool"])),
                      "lgbm_k_macro_f1": {str(k): round(macro_f1(D.y[S["query"]], preds["lgbm + k"][k][q]), 4) for k in ks}})
        print(" ", folds[-1], round(time.time() - start), "s", flush=True)
    y, org = np.concatenate(ys), np.concatenate(orgs)
    out = {"setting": f"org folds seed {seed}", "k": ks, "min_query": MIN_QUERY, "folds": folds,
           "n_query": int(len(y)), "orgs": int(len(np.unique(org))), "methods": {}, "methods_no_alert_sharing": {},
           "pairs": {}, "closing": {}, "closing_no_alert_sharing": {}, "k_specific": {}}
    for m in methods:
        out["methods"][m] = {str(k): scores(y, np.concatenate(pooled[m][k]), org) for k in ks}
        out["methods_no_alert_sharing"][m] = {}
        for k in ks:
            ns = np.concatenate(noshare[k])
            out["methods_no_alert_sharing"][m][str(k)] = scores(y[ns], np.concatenate(pooled[m][k])[ns], org[ns])
        out["k_specific"][m] = {}
        for k in ks:
            yy, pp, oo = (np.concatenate(kspec[m][k][x]) for x in ["y", "p", "o"])
            out["k_specific"][m][str(k)] = {"macro_f1": round(macro_f1(yy, pp), 4), "n": int(len(yy)),
                                            "orgs": int(len(np.unique(oo)))}
    for k in ks:
        out["pairs"][str(k)] = {}
        for a, b in [("lgbm + k", "org-free chain + k"), ("lgbm + k", "own lookup"), ("lgbm + k", "support majority"),
                     ("org-free chain + k", "own lookup"), ("lgbm episodic + k", "lgbm + k"),
                     ("lgbm episodic + k", "org-free chain + k"), ("lgbm episodic + k", "own lookup"),
                     ("lgbm episodic + org", "lgbm episodic + k"), ("lgbm episodic + org", "org-free chain + k")] + LR_PAIRS:
            d = paired_bootstrap(y, np.concatenate(pooled[a][k]), np.concatenate(pooled[b][k]), clusters=org, n_boot=N_BOOT)
            out["pairs"][str(k)][f"{a} - {b}"] = [round(d["estimate"], 4), round(d["ci_low"], 4), round(d["ci_high"], 4)]
        ns = np.concatenate(noshare[k])
        out["closing"][str(k)], out["closing_no_alert_sharing"][str(k)] = {}, {}
        for m in LG:
            pt = np.concatenate(p_tp[m][k])
            out["closing"][str(k)][m] = closing(pt, y, org, th)
            out["closing_no_alert_sharing"][str(k)][m] = closing(pt[ns], y[ns], org[ns], th)
        out["no_alert_sharing_share"] = out.get("no_alert_sharing_share", {})
        out["no_alert_sharing_share"][str(k)] = round(float(ns.mean()), 4)
    out["seconds"] = round(time.time() - start, 1)
    np.savez_compressed(OUT_DIR / f"org_s{seed}_pooled.npz", y=y, org=org,
                        **{f"ptp_{ {'lgbm + k': 'plain', 'lgbm episodic + k': 'episodic', 'lgbm episodic + org': 'episodic_org'}[m]}_k{k}": np.concatenate(p_tp[m][k])
                           for m in LG for k in ks},
                        **{f"noshare_k{k}": np.concatenate(noshare[k]) for k in ks})
    path = RESULTS_DIR / f"few_labels_org{'' if seed == 0 else f'_s{seed}'}.json"
    same_as_committed(path, out)
    path.write_text(to_json(out, indent=1, default=float), encoding="utf-8")
    for m in methods:
        print(m, [out["methods"][m][str(k)]["macro_f1"] for k in ks])
    print("done", out["seconds"], "s")


def certify_org(seed=0, n_draws=300):
    """Can auto-closing be certified for NEW organizations with k own labels? Pool = the fixed-set query incidents of
    all organization folds (scores from each fold's lgbm + k model, saved by org_main); organization-level re-draws:
    whole organizations go to calibration (70,711 incidents), development (150,000; grid, start, rho) and evaluation.
    Plain exact-binomial LTT (src.group_close.certify_dev) vs the design-effect version (src.cluster_close); one
    global threshold per k (within-org memory depth is at most k here)."""
    from src import cluster_close as C
    from src import group_close as G
    z = np.load(OUT_DIR / f"org_s{seed}_pooled.npz")
    y, org = z["y"], codes(z["org"])
    tp = y == TP
    out = {"pool": int(len(y)), "orgs": int(org.max() + 1), "n_draws": n_draws, "k": {}}
    for k in K_ORG:
        s = z[f"ptp_plain_k{k}"].astype(float)
        rng, rb = np.random.default_rng(SEED), np.random.default_rng(SEED + 1)
        res = {(p, a): {"over": 0, "closed": [], "risk": []} for p in ["plain", "deff"] for a in ALPHAS}
        for _ in range(n_draws):
            cal, dev, ev = G.split_draw(rng, len(y), org)
            for a in ALPHAS:
                for p in ["plain", "deff"]:
                    if p == "plain":
                        t, _ = G.certify_dev(s[cal], tp[cal], s[dev], tp[dev], a, DELTA_ORG)
                    else:
                        t, _ = C.certify_deff(s[cal], tp[cal], org[cal], s[dev], tp[dev], org[dev], a, DELTA_ORG, rb)
                    c = s[ev] <= t if t is not None else np.zeros(ev.sum(), bool)
                    r = tp[ev][c].mean() if c.any() else 0.0
                    res[(p, a)]["over"] += int(r > a)
                    res[(p, a)]["closed"].append(float(c.mean()))
                    if c.any():
                        res[(p, a)]["risk"].append(float(r))
        out["k"][str(k)] = {f"{p} {a}": {"violation_rate": round(v["over"] / n_draws, 4),
                                         "mean_closed_share": round(float(np.mean(v["closed"])), 4),
                                         "share_of_draws_closing": round(len(v["risk"]) / n_draws, 4),
                                         "mean_realized_when_closing": round(float(np.mean(v["risk"])), 5) if v["risk"] else None}
                            for (p, a), v in res.items()}
        print(k, {kk: (v["violation_rate"], v["mean_closed_share"]) for kk, v in out["k"][str(k)].items()}, flush=True)
    (RESULTS_DIR / f"few_labels_org_certify{'' if seed == 0 else f'_s{seed}'}.json").write_text(
        to_json(out, indent=1), encoding="utf-8")


PTP_KEY = {"lgbm + k": "plain", "lgbm episodic + k": "episodic", "lgbm episodic + org": "episodic_org"}


def lofo_certificates(z, dev_fold, dev_org, f):
    """Certificates for organization fold f calibrated on OTHER folds' development queries (lgbm + k scores): the
    next fold is the development part (grid, start, intra-organization correlation), the other three calibrate.
    {(k, alpha): {"plain": threshold, "deff": threshold, "deff_info": ...}}."""
    from src import cluster_close as C
    from src import group_close as G
    dv = (f + 1) % 5
    cal_m, dev_m = (dev_fold != f) & (dev_fold != dv), dev_fold == dv
    tpd = z["y"] == TP
    rb = np.random.default_rng(SEED + 1)
    c = {}
    for k in K_ORG:
        s_dev = z[f"ptp_plain_k{k}"].astype(float)
        for a in ALPHAS:
            t_p, _ = G.certify_dev(s_dev[cal_m], tpd[cal_m], s_dev[dev_m], tpd[dev_m], a, DELTA_ORG)
            t_d, info = C.certify_deff(s_dev[cal_m], tpd[cal_m], dev_org[cal_m], s_dev[dev_m], tpd[dev_m],
                                       dev_org[dev_m], a, DELTA_ORG, rb)
            c[(k, a)] = {"plain": t_p, "deff": t_d, "deff_info": info}
    return c


def dev_fold_of(D, z):
    fold_of_org = pd.Series(D.sp["fold_org"].to_numpy()[D.proper], index=D.org[D.proper]).groupby(level=0).first()
    return fold_of_org.reindex(z["org"]).to_numpy()


def apply_certificates(certs, fold_id, p_tp, y, org):
    """Readouts of the per-fold certificates applied to each fold's own rows."""
    out = {}
    for k in K_ORG:
        for a in ALPHAS:
            for kind in ["plain", "deff"]:
                closed = np.zeros(len(y), bool)
                for f, c in certs.items():
                    t = c[(k, a)][kind]
                    if t is not None:
                        closed |= (fold_id == f) & (p_tp[k] <= t)
                out[f"k{k} {kind} {a}"] = {**evaluate(None, y == TP, None, org, a, closed),
                                           "folds_certified": int(sum(c[(k, a)][kind] is not None
                                                                      for c in certs.values()))}
    return out


def certify_lofo_dev(seed=0):
    """Development readout with EXACTLY the test column's certificate design: for each fold f, certificates from the
    other folds' development queries (lofo_certificates), applied to fold f's development queries (train only)."""
    D = Data()
    z = np.load(OUT_DIR / f"org_s{seed}_pooled.npz")
    dev_fold = dev_fold_of(D, z)
    dev_org = codes(z["org"])
    certs = {f: lofo_certificates(z, dev_fold, dev_org, f) for f in range(5)}
    out = {"design": "per fold f: calibrate on folds other than f and f+1, develop on f+1, evaluate on f's queries",
           "readouts": apply_certificates(certs, dev_fold, {k: z[f"ptp_plain_k{k}"] for k in K_ORG}, z["y"], z["org"]),
           "thresholds": {str(f): {f"k{k} {a}": c[(k, a)] for k in K_ORG for a in ALPHAS} for f, c in certs.items()}}
    name = "few_labels_org_certify_lofo" + ("" if seed == 0 else f"_s{seed}") + ".json"
    (RESULTS_DIR / name).write_text(to_json(out, indent=1, default=float), encoding="utf-8")
    for key, r in out["readouts"].items():
        print(key, r["closed_share"], r.get("realized_risk"), r.get("org_ci"), r["folds_certified"])


def test_column(seed=0, lr=False):
    """lr=True: the post-hoc secondary of docs/stage4_comparator_design.md section 9.2 (LR chain + k on the same test
    queries from the cached test predictions; every registered number must be reproduced; written to
    few_labels_org_test_lr.json, the registered file is not rewritten).

    The organization-protocol TEST column (the registered run, made after docs/stage4_f3_preregistration.md was
    committed; a rerun recomputes it from the same code and inputs, so it is not a new look at the test; it does not
    assert the committed numbers, the clean-clone reruns reproduced them):
    official-test incidents of the organizations held out in each fold_org fold, with the same support (the org's
    earliest k TRAIN incidents) and the same pool and models as the development run; query = test incidents of the
    development fixed-set organizations starting after the day of their 25th support incident. Plus the test
    incidents of organizations never seen in train (descriptive, k = 0, scored in fold 0's setting). Auto-closing:
    frozen stage-3 thresholds (realized), and per-fold certificates calibrated on OTHER folds' development queries
    (organization-level calibration: plain exact binomial and design-effect versions; development part = the next
    fold's queries)."""
    start = time.time()
    D = Data()
    th = frozen_thresholds()
    ks = K_ORG
    is_test = (D.sp["split"] == "test").to_numpy()
    pool_orgs = np.unique(D.org[D.proper])            # never seen = no incident in the models' pool (train-proper)
    never = np.flatnonzero(is_test & ~np.isin(D.org, pool_orgs))
    z = np.load(OUT_DIR / f"org_s{seed}_pooled.npz")
    dev_fold = dev_fold_of(D, z)
    dev_org = codes(z["org"])
    LG = ["lgbm + k", "lgbm episodic + k", "lgbm episodic + org"]
    methods = METHODS + ([LR_METHOD] if lr else [])
    pooled = {m: {k: [] for k in ks} for m in methods}
    ptp = {m: {k: [] for k in ks} for m in LG}
    ys, orgs, noshare, certs = [], [], {k: [] for k in ks}, []
    never_pred = None
    for S in org_fold_settings(D, seed):
        f = int(S["name"].split()[-1])
        fixed = np.unique(D.org[S["query"]])
        sup25 = S["support"][25]
        day25 = pd.Series(D.first_day[sup25]).groupby(D.org[sup25]).max()
        rows_t = np.flatnonzero(is_test & np.isin(D.org, np.unique(D.org[S["targets"]])))
        q_t = rows_t[np.isin(D.org[rows_t], fixed) &
                     (D.first_day[rows_t] > pd.Series(D.org[rows_t]).map(day25).fillna(np.inf).to_numpy())]
        targets = np.concatenate([S["query"], rows_t] + ([never] if f == 0 else []))
        T = {**S, "name": f"testcol fold {f}", "targets": targets}
        lv, prior, within = orgfree_levels(D, S)
        preds, probs = run_setting(D, T, ks, lv, prior, within, lr=lr)
        pos = pd.Series(np.arange(len(targets)), index=targets)
        # the refit models must reproduce the development predictions on the fold's development queries
        qd = pos[S["query"]].to_numpy()
        for m in LG:
            for k in ks:
                assert np.allclose(probs[m][k][qd, TP], z[f"ptp_{PTP_KEY[m]}_k{k}"][dev_fold == f], atol=1e-5), (f, m, k)
        q = pos[q_t].to_numpy()
        if f == 0:
            qn = pos[never].to_numpy()
            never_pred = {m: preds[m][0][qn] for m in methods}
            never_ptp = probs["lgbm + k"][0][qn, TP]
        ys.append(D.y[q_t])
        orgs.append(D.org[q_t])
        for k in ks:
            noshare[k].append(~shares_alert_with(D, q_t, S["support"][k]))
            for m in methods:
                pooled[m][k].append(preds[m][k][q])
            for m in LG:
                ptp[m][k].append(probs[m][k][q, TP])
        # certificates for fold f from OTHER folds' development queries (organization-level calibration)
        certs.append(lofo_certificates(z, dev_fold, dev_org, f))
        print(S["name"], "test query", len(q_t), round(time.time() - start), "s", flush=True)
    y, org = np.concatenate(ys), np.concatenate(orgs)
    fold_id = np.concatenate([np.full(len(a), i) for i, a in enumerate(ys)])
    out = {"setting": f"org folds seed {seed}, official TEST column", "n_query": int(len(y)),
           "orgs": int(len(np.unique(org))), "methods": {}, "methods_no_alert_sharing": {}, "pairs": {},
           "closing_frozen": {}, "closing_certified": {}}
    if lr:
        out["note"] = ("POST HOC secondary (docs/stage4_comparator_design.md section 9.2): LR chain + k added on the "
                       "registered test queries; rule and alpha from development, nothing selected on this file")
    for m in methods:
        out["methods"][m] = {str(k): scores(y, np.concatenate(pooled[m][k]), org) for k in ks}
        out["methods_no_alert_sharing"][m] = {
            str(k): scores(y[np.concatenate(noshare[k])], np.concatenate(pooled[m][k])[np.concatenate(noshare[k])],
                           org[np.concatenate(noshare[k])]) for k in ks}
    for k in ks:
        out["pairs"][str(k)] = {}
        for a, b in REGISTERED_PAIRS + (LR_PAIRS if lr else []):
            d = paired_bootstrap(y, np.concatenate(pooled[a][k]), np.concatenate(pooled[b][k]), clusters=org, n_boot=N_BOOT)
            out["pairs"][str(k)][f"{a} - {b}"] = [round(d["estimate"], 4), round(d["ci_low"], 4), round(d["ci_high"], 4)]
        out["closing_frozen"][str(k)] = {m: closing(np.concatenate(ptp[m][k]), y, org, th) for m in LG}
    out["closing_certified"] = apply_certificates(dict(enumerate(certs)), fold_id,
                                                  {k: np.concatenate(ptp["lgbm + k"][k]) for k in ks}, y, org)
    out["certificate_thresholds"] = {str(f): {f"k{k} {a}": c[(k, a)] for k in ks for a in ALPHAS}
                                     for f, c in enumerate(certs)}
    yn = D.y[never]
    out["never_seen_orgs"] = {"n": int(len(never)), "orgs": int(len(np.unique(D.org[never]))),
                              "grades": {CLASSES[c]: int((yn == c).sum()) for c in range(3)},
                              "k0": {m: {"macro_f1": round(macro_f1(yn, never_pred[m]), 4),
                                         "accuracy": round(float((yn == never_pred[m]).mean()), 4)} for m in methods},
                              "closing_frozen_k0": closing(never_ptp, yn, D.org[never], th)}
    out["seconds"] = round(time.time() - start, 1)
    path = RESULTS_DIR / "few_labels_org_test.json"
    if lr:
        same_as_committed(path, out)
        path = RESULTS_DIR / "few_labels_org_test_lr.json"
    path.write_text(to_json(out, indent=1, default=float), encoding="utf-8")
    for m in methods:
        print(m, [out["methods"][m][str(k)]["macro_f1"] for k in ks])
    print("done", out["seconds"], "s")


REGISTERED_PAIRS = [("lgbm episodic + org", "org-free chain + k"),      # primary at k = 10
                    ("lgbm episodic + org", "lgbm episodic + k"), ("lgbm episodic + k", "org-free chain + k"),
                    ("org-free chain + k", "own lookup"), ("lgbm + k", "org-free chain + k"),
                    ("lgbm episodic + k", "lgbm + k")]


if __name__ == "__main__":
    cmd = sys.argv[1:]
    if cmd == ["epita"]:
        epita_main()
    elif cmd == ["certify_lofo_dev"]:
        certify_lofo_dev()
    elif cmd == ["test_column"]:
        test_column()
    elif cmd == ["test_column_lr"]:
        test_column(lr=True)
    elif cmd[:1] == ["certify_org"]:
        certify_org(int(cmd[1]) if len(cmd) > 1 else 0)
    elif cmd[:1] == ["org"]:
        org_main(int(cmd[1]) if len(cmd) > 1 else 0)
    else:
        raise SystemExit(__doc__)
