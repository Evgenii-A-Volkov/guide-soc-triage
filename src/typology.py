"""Stage 4, TYPOLOGY: where the model's gains and losses concentrate - shared detector sets or types of organizations.

Usage (from the repository root, after the stage-2 steps and src.org_protocol):
    python -m src.typology          # every readout -> results/typology.json

Design: docs/stage4_typology_design.md (committed before any number). Saved predictions only; no refit; post hoc on test
labels already read (docs/test_set_use.md row 18).

Readouts (design section 3):
    R0  net incidents corrected by the model over the smoothed content + entity chain (c+e) and changed incidents,
        split by detector set, per protocol; conventions of the organizations on the top sets
    R1  organization protocol, per seed: the 5 organizations contributing most on each side of the model-minus-chain gap
        (results/org_protocol*.json), the reference grade mix on their main detector sets
    R2  types: GRADING / LABEL-FREE / FULL feature sets, PCA, k-means and a diagonal Gaussian mixture, stability by
        subsampling against a Gaussian null, purity and size baseline splits
    R3  do types explain the direction of change (gains / changed incidents per organization)? permutation within
        error-rate quintiles and within purity-split x quintile cells; official test, temporal d = 0 and d = 7
    R4  continuous version: weighted regression of the direction outcome on organization properties
    R5  LABEL-FREE types: share of the between-organization variance of shared detector sets' TP rates between types
"""
import json
import sys
import time

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import adjusted_rand_score, silhouette_score
from sklearn.mixture import GaussianMixture

from src.auto_close import TP
from src.baselines import codes
from src.config import PROCESSED_DIR, RESULTS_DIR, to_json
from src.label_delay import CUT
from src.metrics import CLASSES
from src.models import load_common

SEED = 0
MIN_INC = 50                    # typology unit: organizations with >= 50 labeled train-proper incidents
MIN_OTHER_ORGS = 20             # conformity: detector sets used by >= 20 other organizations
MIN_CONF_INC = 20               # conformity: organizations with < 20 eligible incidents -> missing
K_RANGE = range(2, 11)
N_SUB = 50                      # stability subsamples (80%)
N_NULL = 20                     # Gaussian null draws
N_PERM = 10000
MIN_CHANGED = 10                # R3: organizations with >= 10 changed incidents
R5_MIN_ORGS, R5_MIN_CELL, R5_PERM = 20, 5, 1000
N_BOOT = 1000


# ---------------------------------------------------------------- predictions per protocol


def load_protocols(sp, y):
    """{name: DataFrame(row, org, sig_code, y, model, rule_ce, rule_lookup)} for the official test pairings, temporal
    d = 0 / 7 test post and the organization protocol seeds. Rows are iid (row of splits.parquet)."""
    fin, lk, tm = PROCESSED_DIR / "final", PROCESSED_DIR / "lookups", PROCESSED_DIR / "temporal"
    test = np.flatnonzero((sp["split"] == "test").to_numpy())
    proper = np.flatnonzero(sp["fold_official"].to_numpy() >= 0)
    out = {}
    lp, lb = np.load(lk / "test_plain.npz"), np.load(lk / "test_blind.npz")
    assert (lp["rows"] == test).all() and (lb["rows"] == test).all()
    m_plain = np.load(fin / "test__lgbm_tuned__plain.npy").argmax(1)
    m_blind = np.load(fin / "test__lgbm_tuned__blind.npy").argmax(1)
    for name, m, rz in [("official plain/plain", m_plain, lp), ("official blind/blind", m_blind, lb),
                        ("official registered (blind model, plain rule)", m_blind, lp)]:
        out[name] = (test, m, rz["pred__smoothed c+e"][test], rz["pred__lookup"][test])
    targets = np.load(tm / "targets.npy")
    for d in [0, 7]:
        z = np.load(lk / f"temporal_d{d}_test_post.npz")
        rows = z["rows"]
        pos = pd.Series(np.arange(len(targets)), index=targets)
        m = np.load(tm / f"d{d}__cut_oof__base+memory.npy").argmax(1)[pos.loc[rows].to_numpy()]
        out[f"temporal d{d}"] = (rows, m, z["pred__smoothed c+e"][rows], z["pred__lookup"][rows])
    for s in ["", "_s1", "_s2"]:
        z = np.load(lk / f"org{s}_oof.npz")
        assert len(z["rows"]) == len(proper) and (z["rows"] == proper).all()
        m = np.load(PROCESSED_DIR / f"oof_org{s}" / "lgbm__base+memory.npy").argmax(1)
        out[f"org protocol seed {s or '_s0'}"] = (proper, m, z["pred__org-free_chain"], z["pred__detset_lookup"])
    # the likelihood-ratio chain, the headline org-free comparator since docs/stage4_comparator_design.md (section 8);
    # added after the readouts above (section 6 of that note), which keep the counting chain
    for s in ["", "_s1", "_s2"]:
        z = np.load(lk / f"org{s}_oof.npz")
        m = np.load(PROCESSED_DIR / f"oof_org{s}" / "lgbm__base+memory.npy").argmax(1)
        out[f"org protocol seed {s or '_s0'} (LR chain)"] = (proper, m, z["pred__LR_chain"], z["pred__detset_lookup"])
    return {k: pd.DataFrame({"row": r, "org": sp["OrgId"].to_numpy()[r], "y": y[r], "model": m.astype(int),
                             "rule_ce": rc.astype(int), "rule_lookup": rl.astype(int)}) for k, (r, m, rc, rl) in out.items()}


def check_by_slice(P):
    """The registered pairing vs the lookup reproduces src/by_slice.py (net 4,160; top 5 organizations)."""
    d = P["official registered (blind model, plain rule)"]
    net = ((d["model"] == d["y"]).astype(int) - (d["rule_lookup"] == d["y"]).astype(int)).groupby(d["org"]).sum()
    top = list(net.sort_values(ascending=False).head(5).index)
    assert int(net.sum()) == 4160 and top == [24, 61, 36, 195, 115], (int(net.sum()), top)
    return {"net_fixed": int(net.sum()), "top5": [int(o) for o in top]}


# ---------------------------------------------------------------- R0: detector sets


def org_set_conventions(train):
    """Per (org, detector set) with >= 5 train-proper incidents: majority grade; per set: the cross-org majority of those
    conventions."""
    g = train.groupby(["org", "sig"])["y"].agg(["size", lambda v: np.bincount(v, minlength=3).argmax()])
    g.columns = ["n", "major"]
    return g[g["n"] >= 5].reset_index()


def r0(P, sig, train, conv):
    res = {}
    cross = conv.groupby("sig")["major"].agg(lambda v: np.bincount(v, minlength=3).argmax())
    nconv = conv.groupby("sig").size()
    n_users = train.groupby("sig")["org"].nunique()
    for name, d in P.items():
        r = {}
        for ref in ["rule_ce", "rule_lookup"]:
            mc, rc = d["model"] == d["y"], d[ref] == d["y"]
            x = d.assign(sig=sig[d["row"]], net=mc.astype(int) - rc.astype(int), changed=(mc != rc).astype(int))
            by = x.groupby("sig")[["net", "changed"]].sum().sort_values("changed", ascending=False)
            tot_net, tot_ch = int(x["net"].sum()), int(x["changed"].sum())
            top = []
            for s, v in by.head(10).iterrows():
                c = conv[conv["sig"] == s]
                xs = x[x["sig"] == s]
                own = xs["org"].map(c.set_index("org")["major"])
                agree = own == cross.get(s, -1)
                single = int(n_users.get(s, 0)) <= 1
                top.append({"set": str(s), "net": int(v["net"]), "changed": int(v["changed"]),
                            "orgs_scored": int(xs["org"].nunique()), "orgs_with_convention": int(nconv.get(s, 0)),
                            "convention_shares": {CLASSES[k]: round(float((c["major"] == k).mean()), 3) for k in range(3)}
                            if len(c) else None,
                            "orgs_using_in_train": int(n_users.get(s, 0)), "single_organization_set": single,
                            "net_orgs_agreeing_with_majority": None if single else int(xs.loc[agree.fillna(False).to_numpy(), "net"].sum()),
                            "net_orgs_disagreeing": None if single else int(xs.loc[(~agree.fillna(True)).to_numpy(), "net"].sum()),
                            "net_orgs_without_convention": int(xs.loc[own.isna().to_numpy(), "net"].sum())})
            r[ref] = {"net": tot_net, "changed": tot_ch, "gains": int(((mc) & (~rc)).sum()), "losses": int(((~mc) & rc).sum()),
                      "top10_share_of_changed": round(float(by["changed"].head(10).sum() / max(tot_ch, 1)), 4),
                      "top10_share_of_abs_net": round(float(by["net"].head(10).abs().sum() / max(by["net"].abs().sum(), 1)), 4),
                      "sets_5_and_9": {s: {"net": int(by.loc[s, "net"]) if s in by.index else 0,
                                           "changed": int(by.loc[s, "changed"]) if s in by.index else 0} for s in ["5", "9"]},
                      "top10": top}
        res[name] = r
    return res


# ---------------------------------------------------------------- R1: organization protocol reference mix


def r1(sp, y, sig, labels_lf, rule="org-free chain"):
    fold_cols = {"": "fold_org", "_s1": "fold_org_s1", "_s2": "fold_org_s2"}
    proper = np.flatnonzero(sp["fold_official"].to_numpy() >= 0)
    org = sp["OrgId"].to_numpy()
    res = {}
    for s, fc in fold_cols.items():
        d = json.loads((RESULTS_DIR / f"org_protocol{s}.json").read_text(encoding="utf-8"))
        pair = [c for c in d["concentration"] if c["a"] == "lgbm base+memory" and c["b"] == rule][0]
        z = np.load(PROCESSED_DIR / "lookups" / f"org{s}_oof.npz")
        model = np.load(PROCESSED_DIR / f"oof_org{s}" / "lgbm__base+memory.npy").argmax(1)
        chain = z[f"pred__{rule.replace(' ', '_')}"]
        allbp, detset = z["pred__global"], z["pred__smoothed_detset"]
        fold = sp[fc].to_numpy()[proper]
        orgp, yp, sigp = org[proper], y[proper], sig[proper]
        rows = []
        for side, lst in [("gainer", pair["top_gainers"]), ("loser", pair["top_losers"])]:
            for e in lst:
                o = e["OrgId"]
                mo = orgp == o
                main = pd.Series(sigp[mo]).value_counts()
                sets = []
                for st, n_st in main.head(2).items():
                    ref = (fold != fold[mo][0]) & (sigp == st)
                    big = pd.Series(orgp[ref]).value_counts().head(3)
                    dom = pd.Series(labels_lf.reindex(orgp[ref]).to_numpy()).value_counts(normalize=True)
                    sets.append({"set": str(st), "own_incidents": int(n_st), "reference_incidents": int(ref.sum()),
                                 "reference_orgs": int(len(np.unique(orgp[ref]))),
                                 "reference_grade_mix": {CLASSES[k]: round(float((yp[ref] == k).mean()), 3) for k in range(3)}
                                 if ref.any() else None,
                                 "largest_reference_orgs": {int(k): int(v) for k, v in big.items()},
                                 "label_free_type_dominating_reference": (int(dom.index[0]) if len(dom) else None)})
                rows.append({"side": side, "OrgId": int(o), "contribution": e["contribution"], "n": int(mo.sum()),
                             "true_mix": {CLASSES[k]: round(float((yp[mo] == k).mean()), 3) for k in range(3)},
                             "model_mix": {CLASSES[k]: round(float((model[mo] == k).mean()), 3) for k in range(3)},
                             "chain_mix": {CLASSES[k]: round(float((chain[mo] == k).mean()), 3) for k in range(3)},
                             "posthoc_chain_equals_global_rule": round(float((chain[mo] == allbp[mo]).mean()), 3),
                             "posthoc_chain_equals_smoothed_detset": round(float((chain[mo] == detset[mo]).mean()), 3),
                             "label_free_type": (int(labels_lf[o]) if o in labels_lf.index else None),
                             "main_sets": sets})
        res[f"seed {s or '_s0'}"] = {"gap": pair["gap"], "orgs": rows}
    return res


# ---------------------------------------------------------------- R2: types


def conformity(org, sig, y, min_other=MIN_OTHER_ORGS, min_inc=MIN_CONF_INC):
    """Per organization: share of its incidents whose grade equals the majority grade of their detector set in OTHER
    organizations (sets used by >= min_other other organizations); NaN with < min_inc eligible incidents."""
    df = pd.DataFrame({"org": org, "sig": sig, "y": y})
    cnt = df.groupby(["sig", "y"]).size().unstack(fill_value=0).reindex(columns=range(3), fill_value=0)
    own = df.groupby(["org", "sig", "y"]).size().unstack(fill_value=0).reindex(columns=range(3), fill_value=0)
    n_orgs = df.groupby("sig")["org"].nunique()
    own = own.reset_index()
    other = cnt.loc[own["sig"]].to_numpy() - own[[0, 1, 2]].to_numpy()
    own["major_other"] = other.argmax(1)
    own["eligible"] = (n_orgs.loc[own["sig"]].to_numpy() - 1) >= min_other
    own["agree"] = own[[0, 1, 2]].to_numpy()[np.arange(len(own)), own["major_other"].to_numpy()]
    own["n"] = own[[0, 1, 2]].sum(axis=1)
    e = own[own["eligible"]].groupby("org")[["agree", "n"]].sum()
    out = (e["agree"] / e["n"]).where(e["n"] >= min_inc)
    return out.reindex(np.unique(org))


def org_features(sp, y, sig, rows):
    """GRADING and LABEL-FREE features of organizations with >= MIN_INC labeled incidents among rows."""
    cats = [c for c in json.loads((RESULTS_DIR / "features_schema.json").read_text(encoding="utf-8"))["model_features"]
            if c.startswith("cat_")]
    f = pd.read_parquet(PROCESSED_DIR / "features.parquet", columns=cats + ["n_alerts", "n_rows_with_mitre"]).iloc[rows]
    org, yy, sg = sp["OrgId"].to_numpy()[rows], y[rows], sig[rows]
    n = pd.Series(org).value_counts()
    keep = n.index
    df = pd.DataFrame({"org": org, "y": yy, "sig": sg})
    shares = pd.crosstab(df["org"], df["y"], normalize="index").reindex(columns=range(3), fill_value=0).loc[keep]
    conf = conformity(org, sg, yy).reindex(keep)
    grading = pd.DataFrame({f"share_{CLASSES[k]}": np.arcsin(np.sqrt(shares[k])) for k in range(3)})
    grading["purity"] = shares.max(axis=1)
    grading["conformity"] = conf
    f = f.assign(org=org).groupby("org")
    lf = (f[cats].agg(lambda v: (v > 0).mean())).loc[keep].apply(lambda v: np.arcsin(np.sqrt(v)))
    lf["log_alerts_per_incident"] = np.log(f["n_alerts"].mean().loc[keep])
    lf["mitre_share"] = np.arcsin(np.sqrt(f["n_rows_with_mitre"].agg(lambda v: (v > 0).mean()).loc[keep]))
    lf["log_sets_per_100"] = np.log(100 * df.groupby("org")["sig"].nunique().loc[keep] / n.loc[keep])
    size = np.log(n.loc[keep])
    return grading, lf, size, shares.max(axis=1), n.loc[keep] >= MIN_INC


def standardize(X, unit):
    """Standardize with the unit organizations' mean and sd; missing (conformity) -> 0 = the unit mean."""
    Z = (X - X[unit].mean()) / X[unit].std(ddof=0).replace(0, 1)
    return Z.fillna(0.0)


def feature_sets(grading, lf, unit):
    flag = grading["conformity"].isna()
    Zg, Zl = standardize(grading, unit), standardize(lf, unit)
    return {"GRADING": Zg, "LABEL-FREE": Zl,
            "FULL": pd.concat([Zg / np.sqrt(Zg.shape[1]), Zl / np.sqrt(Zl.shape[1])], axis=1)}, flag


def pca90(Z_unit):
    return PCA(n_components=0.9, svd_solver="full", random_state=SEED).fit(Z_unit)


def kmeans(X, k, seed, n_init=20):
    return KMeans(n_clusters=k, n_init=n_init, random_state=seed).fit(X)


def stability(X, k, n_sub=N_SUB, n_init=10):
    full = kmeans(X, k, SEED).labels_
    rng = np.random.default_rng(SEED)
    ari = []
    for b in range(n_sub):
        idx = np.sort(rng.choice(len(X), size=int(0.8 * len(X)), replace=False))
        lab = kmeans(X[idx], k, b, n_init).labels_
        ari.append(adjusted_rand_score(full[idx], lab))
    return float(np.mean(ari)), full


def r2_one(X):
    out = {"k": {}}
    for k in K_RANGE:
        st, lab = stability(X, k)
        gm = GaussianMixture(n_components=k, covariance_type="diag", reg_covar=1e-4, random_state=SEED, n_init=3).fit(X)
        out["k"][k] = {"stability": round(st, 4), "silhouette": round(float(silhouette_score(X, lab)), 4),
                       "bic_gmm": round(float(gm.bic(X)), 1),
                       "ari_kmeans_vs_gmm": round(float(adjusted_rand_score(lab, gm.predict(X))), 4)}
    # Gaussian null with the observed mean and covariance
    from joblib import Parallel, delayed
    mu, cov = X.mean(0), np.cov(X, rowvar=False)
    draws = [np.random.default_rng(SEED + 1 + b).multivariate_normal(mu, cov, size=len(X)) for b in range(N_NULL)]

    def one(Xn):
        r = {}
        for k in K_RANGE:
            st, lab = stability(Xn, k)
            r[k] = (st, float(silhouette_score(Xn, lab)))
        return r
    rs = Parallel(n_jobs=10)(delayed(one)(Xn) for Xn in draws)
    null = {k: {"stability": [r[k][0] for r in rs], "silhouette": [r[k][1] for r in rs]} for k in K_RANGE}
    for k in K_RANGE:
        o = out["k"][k]
        o["null_stability_mean"] = round(float(np.mean(null[k]["stability"])), 4)
        o["null_stability_p95"] = round(float(np.percentile(null[k]["stability"], 95)), 4)
        o["null_silhouette_p95"] = round(float(np.percentile(null[k]["silhouette"], 95)), 4)
        o["stability_minus_null"] = round(o["stability"] - o["null_stability_mean"], 4)
    kbest = max(K_RANGE, key=lambda k: out["k"][k]["stability_minus_null"])
    o = out["k"][kbest]
    out["chosen_k"] = int(kbest)
    out["stable_with_weak_separation_above_null"] = bool(o["stability"] > o["null_stability_p95"]
                                                        and o["silhouette"] > o["null_silhouette_p95"]
                                                        and o["ari_kmeans_vs_gmm"] >= 0.6)
    return out, kmeans(X, kbest, SEED)


def quantile_split(v, k):
    return pd.Series(pd.qcut(v.rank(method="first"), k, labels=False), index=v.index)


# ---------------------------------------------------------------- R3 / R4: direction of change


def direction_table(d, ref="rule_ce"):
    mc, rc = d["model"] == d["y"], d[ref] == d["y"]
    x = pd.DataFrame({"org": d["org"], "gain": (mc & ~rc).astype(int), "loss": (~mc & rc).astype(int),
                      "rule_err": (~rc).astype(int)})
    t = x.groupby("org").agg(gains=("gain", "sum"), losses=("loss", "sum"), rule_err=("rule_err", "mean"),
                             n=("gain", "size"))
    t["changed"] = t["gains"] + t["losses"]
    t["direction"] = t["gains"] / t["changed"].replace(0, np.nan)
    t["net_per_rule_error"] = (t["gains"] - t["losses"]) / (t["rule_err"] * t["n"]).replace(0, np.nan)
    return t


def between_var(v, g, w):
    m = np.average(v, weights=w)
    s = 0.0
    for k in np.unique(g):
        sel = g == k
        s += w[sel].sum() * (np.average(v[sel], weights=w[sel]) - m) ** 2
    return s / w.sum()


def perm_test(v, g, w, strata, n_perm=N_PERM, seed=SEED):
    obs = between_var(v, g, w)
    rng = np.random.default_rng(seed)
    cnt = 0
    gs = g.copy()
    groups = [np.flatnonzero(strata == s) for s in np.unique(strata)]
    for _ in range(n_perm):
        for idx in groups:
            gs[idx] = g[idx][rng.permutation(len(idx))]
        cnt += between_var(v, gs, w) >= obs
    return float(obs), float((cnt + 1) / (n_perm + 1))


def r3_protocol(t, types, purity_groups):
    e = t[(t["changed"] >= MIN_CHANGED)].copy()
    e["type"] = types.reindex(e.index)
    e = e[e["type"].notna()]
    e["q"] = pd.qcut(e["rule_err"].rank(method="first"), 5, labels=False)
    e["pur"] = purity_groups.reindex(e.index)
    v, g = e["direction"].to_numpy(float), e["type"].to_numpy(int)
    out = {"orgs": int(len(e)), "changed_held": int(e["changed"].sum())}
    for wname, w in [("org_weighted", np.ones(len(e))), ("incident_weighted", e["changed"].to_numpy(float))]:
        stat, p = perm_test(v, g, w, e["q"].to_numpy())
        r = {"stat": round(stat, 6), "p_within_error_quintiles": round(p, 5)}
        if e["pur"].notna().all():
            cells = e["q"].astype(int).to_numpy() * 100 + e["pur"].astype(int).to_numpy()
            _, p2 = perm_test(v, g, w, cells)
            r["p_incremental_within_purity_x_quintile"] = round(p2, 5)
        out[wname] = r
    out["per_type"] = {int(k): {"orgs": int(len(x)), "direction_mean": round(float(x["direction"].mean()), 4),
                                "gains": int(x["gains"].sum()), "losses": int(x["losses"].sum())}
                       for k, x in e.groupby("type")}
    return out


def r4_protocol(t, props):
    from scipy.stats import spearmanr
    e = t[t["changed"] >= MIN_CHANGED].join(props, how="inner").dropna(subset=["direction"])
    cols = ["purity", "conformity", "log_size", "rule_err"]
    out = {"orgs": int(len(e)), "spearman": {}}
    for c in cols:
        ok = e[c].notna()
        out["spearman"][c] = round(float(spearmanr(e.loc[ok, c], e.loc[ok, "direction"])[0]), 4)
    x = e.dropna(subset=cols)
    X = (x[cols] - x[cols].mean()) / x[cols].std()
    X = np.column_stack([np.ones(len(x)), X.to_numpy()])
    w = x["changed"].to_numpy(float)
    yv = x["direction"].to_numpy(float)

    def wls(Xm, yy, ww):
        W = np.sqrt(ww)
        return np.linalg.lstsq(Xm * W[:, None], yy * W, rcond=None)[0]
    beta = wls(X, yv, w)
    rng = np.random.default_rng(SEED)
    bs = []
    for _ in range(N_BOOT):
        i = rng.integers(0, len(x), len(x))
        bs.append(wls(X[i], yv[i], w[i]))
    bs = np.array(bs)
    out["wls_standardized"] = {c: {"coef": round(float(beta[j + 1]), 4),
                                   "org_ci": [round(float(v), 4) for v in np.percentile(bs[:, j + 1], [2.5, 97.5])]}
                               for j, c in enumerate(cols)}
    R = np.corrcoef(X[:, 1:], rowvar=False)
    out["vif"] = {c: round(float(v), 2) for c, v in zip(cols, np.diag(np.linalg.inv(R)))}
    for c in ["purity", "rule_err"]:
        Xa = np.column_stack([np.ones(len(x)), X[:, 1 + cols.index(c)]])
        out[f"wls_alone_{c}"] = round(float(wls(Xa, yv, w)[1]), 4)
    return out


# ---------------------------------------------------------------- R5


def r5(train, labels_lf, grade=TP, n_perm=R5_PERM):
    c = train.groupby(["sig", "org"])["y"].agg(n="size", tp=lambda v: (v == grade).mean()).reset_index()
    c = c[c["n"] >= R5_MIN_CELL]
    c = c[c.groupby("sig")["org"].transform("nunique") >= R5_MIN_ORGS]
    c["type"] = labels_lf.reindex(c["org"]).to_numpy()
    c = c[c["type"].notna()]

    def share(tp, typ, sigs):
        df = pd.DataFrame({"tp": tp, "type": typ, "sig": sigs})
        m_sig = df.groupby("sig")["tp"].transform("mean")
        tot = ((df["tp"] - m_sig) ** 2).sum()
        m_st = df.groupby(["sig", "type"])["tp"].transform("mean")
        return float(((m_st - m_sig) ** 2).sum() / tot) if tot > 0 else 0.0
    obs = share(c["tp"].to_numpy(), c["type"].to_numpy(), c["sig"].to_numpy())
    rng = np.random.default_rng(SEED)
    orgs = np.unique(c["org"])
    lab = labels_lf.reindex(orgs).to_numpy()
    cnt = 0
    for _ in range(n_perm):
        perm = pd.Series(rng.permutation(lab), index=orgs)
        cnt += share(c["tp"].to_numpy(), perm.reindex(c["org"]).to_numpy(), c["sig"].to_numpy()) >= obs
    return {"sets": int(c["sig"].nunique()), "cells": int(len(c)), "between_type_share": round(obs, 4),
            "p_permutation": round((cnt + 1) / (n_perm + 1), 4)}


# ---------------------------------------------------------------- main


def main():
    t0 = time.time()
    sp, y, _ = load_common()
    from src.memory_sets import load_inc
    _, sig = load_inc()
    sig = np.asarray(sig).astype(str)
    fold = sp["fold_official"].to_numpy()
    proper = np.flatnonzero(fold >= 0)
    org = sp["OrgId"].to_numpy()
    res = {"note": "docs/stage4_typology_design.md; saved predictions only; c+e = smoothed content + entity chain."}
    P = load_protocols(sp, y)
    res["check_by_slice"] = check_by_slice(P)
    train = pd.DataFrame({"org": org[proper], "sig": sig[proper], "y": y[proper]})
    conv = org_set_conventions(train)
    res["R0"] = r0(P, sig, train, conv)
    print("R0", f"{time.time() - t0:.0f} s", flush=True)

    # types on full train-proper and on pre-cut rows; chosen on the unit (>= MIN_INC incidents), every other
    # organization with incidents gets the nearest center
    pre = proper[sp["first_day"].to_numpy()[proper] < CUT]
    res["R2"], labels, unit_labels, info = {}, {}, {}, {}
    for unit_name, rows in [("full", proper), ("pre-cut", pre)]:
        grading, lf, size, purity, unit = org_features(sp, y, sig, rows)
        Zs, flag = feature_sets(grading, lf, unit)
        info[unit_name] = {"size": size, "purity": purity, "grading": grading, "unit": unit}
        res["R2"][unit_name] = {"organizations_in_unit": int(unit.sum()), "organizations_assigned": int((~unit).sum()),
                                "conformity_missing_share_unit": round(float(flag[unit].mean()), 4)}
        labels[unit_name], unit_labels[unit_name] = {}, {}
        for name, Z in Zs.items():
            pca = pca90(Z[unit].to_numpy())
            X = pca.transform(Z[unit].to_numpy())
            if unit_name == "full":
                o, km = r2_one(X)
                o["pca_components"] = int(pca.n_components_)
                k = o["chosen_k"]
                res["R2"]["full"].setdefault("chosen_k", {})[name] = k
            else:
                k = res["R2"]["full"]["chosen_k"][name]
                km = kmeans(X, k, SEED)
            lab_u = pd.Series(km.labels_, index=Z.index[unit])
            lab_all = pd.Series(km.predict(pca.transform(Z.to_numpy())), index=Z.index)
            lab_all[unit] = lab_u
            labels[unit_name][name], unit_labels[unit_name][name] = lab_all, lab_u
            if unit_name == "full":
                pu, sz = purity[unit], size[unit]
                o["baselines_same_k"] = {"ari_vs_purity_split": round(float(adjusted_rand_score(lab_u, quantile_split(pu, k))), 4),
                                         "ari_vs_size_split": round(float(adjusted_rand_score(lab_u, quantile_split(sz, k))), 4)}
                prof = pd.concat([grading[unit], lf[unit].iloc[:, -3:], sz.rename("log_size")], axis=1)
                o["profiles"] = {int(c): {"orgs": int((lab_u == c).sum()),
                                          **{f: round(float(v), 4) for f, v in prof[lab_u == c].median(numeric_only=True).items()},
                                          "conformity_missing_share": round(float(flag[unit][lab_u == c].mean()), 3)}
                                 for c in sorted(lab_u.unique())}
                o["named_orgs"] = {int(x): (int(lab_all[x]) if x in lab_all.index else None) for x in [18, 62, 24, 61, 88]}
                res["R2"]["full"][name] = o
        print("R2", unit_name, f"{time.time() - t0:.0f} s", flush=True)
    both = unit_labels["full"]["LABEL-FREE"].index.intersection(unit_labels["pre-cut"]["LABEL-FREE"].index)
    res["R2"]["ari_pre_cut_vs_full_common_unit"] = {
        n: round(float(adjusted_rand_score(unit_labels["full"][n].loc[both], unit_labels["pre-cut"][n].loc[both])), 4)
        for n in unit_labels["full"]}

    # R1 with the LABEL-FREE full types
    res["R1"] = r1(sp, y, sig, labels["full"]["LABEL-FREE"])
    res["R1_LR_chain"] = r1(sp, y, sig, labels["full"]["LABEL-FREE"], rule="LR chain")
    print("R1", f"{time.time() - t0:.0f} s", flush=True)

    # R3: official (plain/plain primary, secondaries), temporal with pre-cut types
    res["R3"] = {}
    for pname in ["official plain/plain", "official blind/blind", "official registered (blind model, plain rule)",
                  "temporal d0", "temporal d7"]:
        unit = "pre-cut" if pname.startswith("temporal") else "full"
        t = direction_table(P[pname])
        k_pur = {n: res["R2"]["full"]["chosen_k"][n] for n in labels[unit]}
        pur = info[unit]["purity"]
        res["R3"][pname] = {n: r3_protocol(t, labels[unit][n], quantile_split(pur, k_pur[n])) for n in labels[unit]}
        res["R3"][pname]["lookup_reference_LABEL-FREE"] = r3_protocol(direction_table(P[pname], "rule_lookup"),
                                                                     labels[unit]["LABEL-FREE"],
                                                                     quantile_split(pur, k_pur["LABEL-FREE"]))
        print("R3", pname, f"{time.time() - t0:.0f} s", flush=True)
    alpha = 0.05 / 2
    ok = {}
    for pname in ["official plain/plain", "temporal d0", "temporal d7"]:
        r = res["R3"][pname]["LABEL-FREE"]["org_weighted"]
        ok[pname] = bool(r["p_within_error_quintiles"] < alpha and r.get("p_incremental_within_purity_x_quintile", 1) < alpha)
    res["R3_decision"] = {"per_protocol": ok, "explanation_T_supported": bool(ok["official plain/plain"]
                                                                              and (ok["temporal d0"] or ok["temporal d7"]))}

    # R4
    res["R4"] = {}
    for pname in ["official plain/plain", "temporal d0", "temporal d7"]:
        unit = "pre-cut" if pname.startswith("temporal") else "full"
        props = pd.DataFrame({"purity": info[unit]["purity"], "conformity": info[unit]["grading"]["conformity"],
                              "log_size": info[unit]["size"]})
        res["R4"][pname] = r4_protocol(direction_table(P[pname]), props)

    # R5
    res["R5"] = r5(train, unit_labels["full"]["LABEL-FREE"])

    # POST HOC (claim check): R5 for the BP / FP rates; R3 official plain / plain LABEL-FREE without the type holding
    # OrgId 18 / 24 / 61 / 62 and without organizations with >= 50% of their test incidents on set "5"; the
    # pre-registered criterion at every k
    ph = {"R5_by_grade": {CLASSES[gr]: r5(train, unit_labels["full"]["LABEL-FREE"], gr) for gr in [0, 1]}}
    lf_all = labels["full"]["LABEL-FREE"]
    d = P["official plain/plain"]
    t5 = direction_table(d)
    pur = quantile_split(info["full"]["purity"], res["R2"]["full"]["chosen_k"]["LABEL-FREE"])
    typ5 = int(lf_all.loc[62])
    on5 = pd.Series(sig[d["row"]] == "5").groupby(d["org"].to_numpy()).mean()
    for name, drop in [(f"without LABEL-FREE type {typ5} (holds 18, 24, 61, 62)", lf_all[lf_all == typ5].index),
                       ("without orgs with >= 50% of test incidents on set 5", on5[on5 >= 0.5].index)]:
        ph[f"R3 official plain/plain {name}"] = r3_protocol(t5.drop(index=t5.index.intersection(drop)), lf_all, pur)
    ph["criterion_at_every_k"] = {}
    for n in ["GRADING", "LABEL-FREE", "FULL"]:
        ks = res["R2"]["full"][n]["k"]
        ph["criterion_at_every_k"][n] = {int(k): bool(v["stability"] > v["null_stability_p95"]
                                                      and v["silhouette"] > v["null_silhouette_p95"]
                                                      and v["ari_kmeans_vs_gmm"] >= 0.6) for k, v in ks.items()}
    res["posthoc"] = ph
    res["seconds"] = round(time.time() - t0, 1)
    (RESULTS_DIR / "typology.json").write_text(to_json(res, indent=1, default=int), encoding="utf-8")
    print("done", res["seconds"], "s")


if __name__ == "__main__":
    main()
