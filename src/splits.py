"""Evaluation protocols: folds, calibration slice, temporal periods and test slices.

Usage (from the repository root, after python -m src.features):
    python -m src.splits

Output: data/processed/splits.parquet (one row per incident, same row order as features.parquet; iid = row
number) and results/splits.json (sizes, class shares, checks).

Protocols (PLAN.md section 2: develop inside official train, score once on the matching test slice)
    official   train-proper -> test. A calibration slice (10% of labeled train incidents, stratified by
               OrgId x grade, like Microsoft's random split) is never used for fitting or selection.
               CV folds fold_comp: 5 folds over ALERT COMPONENTS (incidents linked by a shared (OrgId, AlertId)
               end up in one fold), stratified by grade. fold_incident: plain incident folds, kept only to
               show how much component grouping matters.
    temporal   period = pre (first evidence on or before June 12, 2024) / post (June 13-17). Incidents that
               start before the cut but have evidence after it are flagged spans_cut and are not used for
               training under this protocol (their later evidence is future information).
    org        fold_org: 5 folds over OrgId (StratifiedGroupKFold), all labeled train incidents.
    label delay is defined at use time from first_day (stage 2): a label is available to an incident only if
               the labeled incident started at least d days earlier; simultaneous incidents never see each other.
Test slices (label-free definitions, against labeled train incidents)
    shares_alert   the test incident shares an (OrgId, AlertId) with a train incident
    duplicate      the same OrgId and the same set of evidence rows as a train incident
    seen_org_sig   its (OrgId, detector set) occurs in train;  seen_org  its OrgId occurs in train
    memory_free    neither shares_alert nor duplicate
"""
import json
import time

import duckdb
import numpy as np
import pandas as pd
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold, train_test_split

from src.build_data import sql_path
from src.config import DB_PATH, PROCESSED_DIR, RESULTS_DIR, SEED

N_FOLDS = 5
CALIB_SHARE = 0.10
TEMPORAL_CUT_DAY = "2024-06-12"   # last day of the "pre" period


def q(con, sql):
    return con.execute(sql).fetchall()


def alert_components(con, inc):
    """Connected components of labeled train incidents linked by a shared (OrgId, AlertId)."""
    pairs = con.execute("""SELECT DISTINCT OrgId, IncidentId, AlertId FROM train_clean""").df()
    pairs = pairs.merge(inc[["OrgId", "IncidentId", "iid"]], on=["OrgId", "IncidentId"])
    alert_code = pd.factorize(pd.MultiIndex.from_frame(pairs[["OrgId", "AlertId"]]))[0]
    n_inc = int(inc["iid"].max()) + 1
    n_alert = int(alert_code.max()) + 1
    # bipartite graph incidents (0..n_inc-1) - alerts (n_inc..)
    rows = pairs["iid"].to_numpy()
    cols = n_inc + alert_code
    g = coo_matrix((np.ones(len(rows)), (rows, cols)), shape=(n_inc + n_alert, n_inc + n_alert))
    _, labels = connected_components(g, directed=False)
    return labels[:n_inc]


def main():
    start = time.time()
    con = duckdb.connect(str(DB_PATH), read_only=True)
    con.execute("SET threads = 16")
    feat = PROCESSED_DIR / "features.parquet"
    inc = con.execute(f"""SELECT split, OrgId, IncidentId, IncidentGrade AS y, signature, first_day
                          FROM read_parquet({sql_path(feat)})""").df()
    inc["iid"] = np.arange(len(inc), dtype=np.int64)
    span = con.execute(f"""SELECT 'train' AS split, OrgId, IncidentId, min(Timestamp)::DATE AS d0, max(Timestamp)::DATE AS d1
                           FROM train_clean GROUP BY ALL
                           UNION ALL SELECT 'test', OrgId, IncidentId, min(Timestamp)::DATE, max(Timestamp)::DATE
                           FROM test_clean GROUP BY ALL""").df()
    inc = inc.merge(span, on=["split", "OrgId", "IncidentId"], how="left", validate="1:1").sort_values("iid")
    inc = inc.reset_index(drop=True)
    tr = inc["split"].eq("train")
    log = {}

    # ---- official: calibration slice + component folds
    comp = np.full(len(inc), -1, dtype=np.int64)
    comp_train = alert_components(con, inc[tr])
    comp[tr.to_numpy()] = comp_train[inc.loc[tr, "iid"].to_numpy()]
    inc["component"] = comp
    sizes = inc.loc[tr, "component"].value_counts()
    log["components"] = {"n": int(len(sizes)), "largest": int(sizes.max()),
                         "share_incidents_in_components_ge2": round(float(sizes[sizes >= 2].sum() / tr.sum()), 4)}

    strat = inc.loc[tr, "OrgId"].astype(str) + "|" + inc.loc[tr, "y"]
    counts = strat.map(strat.value_counts())
    strat = strat.where(counts >= 2, "rare|" + inc.loc[tr, "y"])   # singletons cannot be stratified
    _, calib_idx = train_test_split(inc.index[tr], test_size=CALIB_SHARE, stratify=strat, random_state=SEED)
    inc["calib"] = False
    inc.loc[calib_idx, "calib"] = True

    inc["fold_comp"] = -1
    sgk = StratifiedGroupKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
    t_idx = inc.index[tr]
    for f, (_, va) in enumerate(sgk.split(t_idx, inc.loc[t_idx, "y"], groups=inc.loc[t_idx, "component"])):
        inc.loc[t_idx[va], "fold_comp"] = f
    inc["fold_incident"] = -1
    skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
    for f, (_, va) in enumerate(skf.split(t_idx, inc.loc[t_idx, "y"])):
        inc.loc[t_idx[va], "fold_incident"] = f

    # ---- org folds
    inc["fold_org"] = -1
    for f, (_, va) in enumerate(sgk.split(t_idx, inc.loc[t_idx, "y"], groups=inc.loc[t_idx, "OrgId"])):
        inc.loc[t_idx[va], "fold_org"] = f

    # ---- temporal
    cut = pd.Timestamp(TEMPORAL_CUT_DAY)
    inc["period"] = np.where(pd.to_datetime(inc["d0"]) <= cut, "pre", "post")
    inc["spans_cut"] = (pd.to_datetime(inc["d0"]) <= cut) & (pd.to_datetime(inc["d1"]) > cut)

    # ---- test slices
    shares = con.execute("""SELECT DISTINCT t.OrgId, t.IncidentId FROM (SELECT DISTINCT OrgId, IncidentId, AlertId FROM test_clean) t
                            JOIN (SELECT DISTINCT OrgId, AlertId FROM train_clean) r USING (OrgId, AlertId)""").df()
    cols = [r[0] for r in q(con, "DESCRIBE train_clean")]
    content = ", ".join(c for c in cols if c not in ("Id", "OrgId", "IncidentId", "AlertId", "Timestamp", "IncidentGrade",
                                                     "ActionGrouped", "ActionGranular", "Usage"))
    dup = con.execute(f"""WITH h AS (
            SELECT 'train' s, OrgId, IncidentId, hash(list_sort(list_distinct(list(hash({content}))))) ch FROM train_clean GROUP BY ALL
            UNION ALL
            SELECT 'test', OrgId, IncidentId, hash(list_sort(list_distinct(list(hash({content}))))) FROM test_clean GROUP BY ALL)
        SELECT DISTINCT t.OrgId, t.IncidentId FROM h t JOIN h r ON r.s = 'train' AND t.s = 'test' AND r.OrgId = t.OrgId AND r.ch = t.ch""").df()
    con.close()
    te = inc["split"].eq("test")
    key = pd.MultiIndex.from_frame(inc[["OrgId", "IncidentId"]])
    inc["shares_alert"] = te & key.isin(pd.MultiIndex.from_frame(shares))
    inc["duplicate"] = te & key.isin(pd.MultiIndex.from_frame(dup))
    trs = pd.MultiIndex.from_frame(inc.loc[tr, ["OrgId", "signature"]])
    inc["seen_org_sig"] = te & pd.MultiIndex.from_frame(inc[["OrgId", "signature"]]).isin(trs)
    inc["seen_org"] = te & inc["OrgId"].isin(inc.loc[tr, "OrgId"])
    inc["memory_free"] = te & ~inc["shares_alert"] & ~inc["duplicate"]

    # ---- summaries
    def shares_of(m):
        return inc.loc[m, "y"].value_counts(normalize=True).round(4).to_dict()

    log["calibration"] = {"n": int(inc["calib"].sum()), "class_shares": shares_of(inc["calib"]),
                          "train_proper_class_shares": shares_of(tr & ~inc["calib"])}
    for col in ["fold_comp", "fold_incident", "fold_org"]:
        g = inc[tr].groupby(col)
        log[col] = {"sizes": g.size().tolist(), "TP_share": g["y"].apply(lambda s: round((s == "TruePositive").mean(), 4)).tolist()}
    log["fold_org"]["orgs"] = inc[tr].groupby("fold_org")["OrgId"].nunique().tolist()
    log["fold_org"]["largest_org_share"] = inc[tr].groupby("fold_org")["OrgId"].apply(
        lambda s: round(s.value_counts(normalize=True).iloc[0], 3)).tolist()
    log["temporal"] = {f"{s}_{p}": int(((inc["split"] == s) & (inc["period"] == p)).sum())
                       for s in ["train", "test"] for p in ["pre", "post"]}
    log["temporal"]["train_pre_spans_cut"] = int((tr & inc["spans_cut"]).sum())
    log["temporal"]["class_shares_train_pre"] = shares_of(tr & inc["period"].eq("pre"))
    log["temporal"]["class_shares_train_post"] = shares_of(tr & inc["period"].eq("post"))
    n_te = int(te.sum())
    log["test_slices"] = {c: round(float(inc.loc[te, c].mean()), 4)
                          for c in ["shares_alert", "duplicate", "memory_free", "seen_org_sig", "seen_org"]}
    log["test_slices"]["n"] = n_te
    log["test_slices"]["alert_x_duplicate"] = pd.crosstab(inc.loc[te, "shares_alert"], inc.loc[te, "duplicate"]).to_dict()
    # sanity: component folds never split an alert
    log["check_components_within_one_fold"] = bool(inc[tr].groupby("component")["fold_comp"].nunique().max() == 1)

    out = inc[["iid", "split", "OrgId", "IncidentId", "y", "first_day", "component", "calib", "fold_comp", "fold_incident",
               "fold_org", "period", "spans_cut", "shares_alert", "duplicate", "seen_org_sig", "seen_org", "memory_free"]]
    out.to_parquet(PROCESSED_DIR / "splits.parquet", index=False)
    RESULTS_DIR.mkdir(exist_ok=True)
    (RESULTS_DIR / "splits.json").write_text(json.dumps(log, indent=1, default=str), encoding="utf-8")
    print(json.dumps(log, indent=1, default=str))
    print(f"done in {time.time() - start:.0f} s")


if __name__ == "__main__":
    main()
