"""Evaluation protocols: folds, calibration slice, temporal periods and test slices.

Usage (from the repository root, after python -m src.features):
    python -m src.splits

Output: data/processed/splits.parquet (one row per incident, same row order as features.parquet; iid = row
number) and results/splits.json (sizes, class shares, checks).

Roles. train-proper = labeled train minus the calibration slice: the only rows that are fitted on and the only
memory references. Calibration and test rows are apply-only: every fold column is -1 for them.

Protocols (PLAN.md section 2: develop inside official train, score once on the matching test slice)
    official   train-proper -> test. The calibration slice (10% of labeled train incidents, stratified by
               OrgId x grade, like Microsoft's random split) is never used for fitting or selection.
               fold_official: 5 folds over ALERT COMPONENTS (incidents linked by a shared (OrgId, AlertId) end
               up in one fold), stratified by grade. The components are those of train AND test alerts
               (component_all, label-free): with train-only components, 7.0% of train-proper incidents had
               two-hop alert twins (linked through a test incident) in other folds, which inflated the lookup's
               OOF macro-F1 by 0.006 while test rows are blinded on component_all. fold_incident: plain incident folds,
               kept only to show how much component grouping matters.
               component_all: label-free components over train AND test alerts, used for the clustered test
               bootstrap and for the component-blind memory of apply-only rows.
    temporal   period = pre (first evidence on or before June 12, 2024) / post (June 13-17). Incidents that
               start before the cut but have evidence after it are flagged spans_cut and are not used for
               training under this protocol (their later evidence is future information).
    org        fold_org, fold_org_s1, fold_org_s2: shuffled GroupKFold over OrgId with three seeds on
               train-proper; not stratified, so folds keep the class-mix variation a new organization brings.
    label delay is defined at use time (stage 2): a label is available to an incident only if the labeled
               incident ENDED (last_day) at least d days before the incident's first_day; simultaneous
               incidents never see each other. The same past-only rule applies to training rows.
Test slices (label-free definitions, against TRAIN-PROPER, the reference set of the official protocol)
    shares_alert   the test incident shares an (OrgId, AlertId) with a train-proper incident
    duplicate      the same OrgId and the same set of evidence rows as a train-proper incident
    seen_org_sig   its (OrgId, detector set) occurs in train-proper;  seen_org  its OrgId does
    memory_free    neither shares_alert nor duplicate
"""
import json
import time

import duckdb
import numpy as np
import pandas as pd
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from sklearn.model_selection import GroupKFold, StratifiedGroupKFold, StratifiedKFold, train_test_split

from src.build_data import sql_path
from src.config import DB_PATH, PROCESSED_DIR, RESULTS_DIR, SEED

N_FOLDS = 5
CALIB_SHARE = 0.10
TEMPORAL_CUT_DAY = "2024-06-12"   # last day of the "pre" period
DAY0 = pd.Timestamp("2024-06-01")


def q(con, sql):
    return con.execute(sql).fetchall()


def alert_components(con, inc, tables=("train_clean",)):
    """Connected components of the incidents in inc (split, OrgId, IncidentId, iid) linked by a shared
    (OrgId, AlertId). Returns an array over all iids, -1 for incidents not in inc."""
    sql = " UNION ALL ".join(f"SELECT DISTINCT '{t.split('_')[0]}' AS split, OrgId, IncidentId, AlertId FROM {t}"
                             for t in tables)
    pairs = con.execute(sql).df()
    pairs = pairs.merge(inc[["split", "OrgId", "IncidentId", "iid"]], on=["split", "OrgId", "IncidentId"])
    alert_code = pd.factorize(pd.MultiIndex.from_frame(pairs[["OrgId", "AlertId"]]))[0]
    n_inc = int(inc["iid"].max()) + 1
    n_alert = int(alert_code.max()) + 1
    rows = pairs["iid"].to_numpy()
    g = coo_matrix((np.ones(len(rows)), (rows, n_inc + alert_code)), shape=(n_inc + n_alert, n_inc + n_alert))
    _, labels = connected_components(g, directed=False)
    out = np.full(n_inc, -1, dtype=np.int64)
    out[rows] = labels[rows]
    return out


def main():
    start = time.time()
    con = duckdb.connect(str(DB_PATH), read_only=True)
    con.execute("SET threads = 16")
    feat = PROCESSED_DIR / "features.parquet"
    inc = con.execute(f"""SELECT split, OrgId, IncidentId, IncidentGrade AS y, signature, first_day
                          FROM read_parquet({sql_path(feat)})""").df()
    inc["iid"] = np.arange(len(inc), dtype=np.int64)
    span = con.execute("""SELECT 'train' AS split, OrgId, IncidentId, min(Timestamp)::DATE AS d0, max(Timestamp)::DATE AS d1
                          FROM train_clean GROUP BY ALL
                          UNION ALL SELECT 'test', OrgId, IncidentId, min(Timestamp)::DATE, max(Timestamp)::DATE
                          FROM test_clean GROUP BY ALL""").df()
    inc = inc.merge(span, on=["split", "OrgId", "IncidentId"], how="left", validate="1:1").sort_values("iid")
    inc = inc.reset_index(drop=True)
    inc["last_day"] = (pd.to_datetime(inc["d1"]) - DAY0).dt.days
    tr = inc["split"].eq("train")
    te = inc["split"].eq("test")
    log = {}

    # ---- components: train only (CV groups) and train + test (bootstrap clusters, component-blind memory)
    n = len(inc)
    comp = alert_components(con, inc[tr])
    inc["component"] = comp if len(comp) == n else np.pad(comp, (0, n - len(comp)), constant_values=-1)
    inc["component_all"] = alert_components(con, inc, ("train_clean", "test_clean"))
    sizes = inc.loc[tr, "component"].value_counts()
    log["components"] = {"n": int(len(sizes)), "largest": int(sizes.max()),
                         "share_incidents_in_components_ge2": round(float(sizes[sizes >= 2].sum() / tr.sum()), 4)}
    test_per_comp = inc[te].groupby("component_all").size()
    log["components_all"] = {"n": int(inc["component_all"].nunique()),
                             "largest": int(inc["component_all"].value_counts().max()),
                             "test_incidents_sharing_alert_with_another_test_incident":
                                 int(test_per_comp[test_per_comp >= 2].sum())}

    # ---- calibration slice (by incident, stratified OrgId x grade)
    strat = inc.loc[tr, "OrgId"].astype(str) + "|" + inc.loc[tr, "y"]
    counts = strat.map(strat.value_counts())
    strat = strat.where(counts >= 2, "rare|" + inc.loc[tr, "y"])   # singletons cannot be stratified
    _, calib_idx = train_test_split(inc.index[tr], test_size=CALIB_SHARE, stratify=strat, random_state=SEED)
    inc["calib"] = False
    inc.loc[calib_idx, "calib"] = True
    proper = tr & ~inc["calib"]
    t_idx = inc.index[proper]

    # ---- official folds (train-proper only)
    inc["fold_official"] = -1
    sgk = StratifiedGroupKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
    for f, (_, va) in enumerate(sgk.split(t_idx, inc.loc[t_idx, "y"], groups=inc.loc[t_idx, "component_all"])):
        inc.loc[t_idx[va], "fold_official"] = f
    inc["fold_incident"] = -1
    skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
    for f, (_, va) in enumerate(skf.split(t_idx, inc.loc[t_idx, "y"])):
        inc.loc[t_idx[va], "fold_incident"] = f

    # ---- org folds: shuffled GroupKFold, three seeds (repeated CV for an honest std)
    for col, seed in [("fold_org", SEED), ("fold_org_s1", SEED + 1), ("fold_org_s2", SEED + 2)]:
        inc[col] = -1
        gkf = GroupKFold(n_splits=N_FOLDS, shuffle=True, random_state=seed)
        for f, (_, va) in enumerate(gkf.split(t_idx, groups=inc.loc[t_idx, "OrgId"])):
            inc.loc[t_idx[va], col] = f

    # ---- temporal
    cut = pd.Timestamp(TEMPORAL_CUT_DAY)
    inc["period"] = np.where(pd.to_datetime(inc["d0"]) <= cut, "pre", "post")
    inc["spans_cut"] = (pd.to_datetime(inc["d0"]) <= cut) & (pd.to_datetime(inc["d1"]) > cut)

    # ---- test slices against train-proper
    con.register("proper_df", inc.loc[proper, ["OrgId", "IncidentId"]])
    con.execute("CREATE TEMP TABLE proper AS SELECT * FROM proper_df")
    shares = con.execute("""
        SELECT DISTINCT t.OrgId, t.IncidentId
        FROM (SELECT DISTINCT OrgId, IncidentId, AlertId FROM test_clean) t
        JOIN (SELECT DISTINCT OrgId, AlertId FROM train_clean JOIN proper USING (OrgId, IncidentId)) r
        USING (OrgId, AlertId)""").df()
    cols = [r[0] for r in q(con, "DESCRIBE train_clean")]
    content = ", ".join(c for c in cols if c not in ("Id", "OrgId", "IncidentId", "AlertId", "Timestamp", "IncidentGrade",
                                                     "ActionGrouped", "ActionGranular", "Usage"))
    dup = con.execute(f"""
        WITH h AS (
            SELECT 'train' s, OrgId, IncidentId, hash(list_sort(list_distinct(list(hash({content}))))) ch
            FROM train_clean JOIN proper USING (OrgId, IncidentId) GROUP BY ALL
            UNION ALL
            SELECT 'test', OrgId, IncidentId, hash(list_sort(list_distinct(list(hash({content}))))) FROM test_clean GROUP BY ALL)
        SELECT DISTINCT t.OrgId, t.IncidentId FROM h t JOIN h r
        ON r.s = 'train' AND t.s = 'test' AND r.OrgId = t.OrgId AND r.ch = t.ch""").df()
    con.close()
    key = pd.MultiIndex.from_frame(inc[["OrgId", "IncidentId"]])
    inc["shares_alert"] = te & key.isin(pd.MultiIndex.from_frame(shares))
    inc["duplicate"] = te & key.isin(pd.MultiIndex.from_frame(dup))
    trs = pd.MultiIndex.from_frame(inc.loc[proper, ["OrgId", "signature"]])
    inc["seen_org_sig"] = te & pd.MultiIndex.from_frame(inc[["OrgId", "signature"]]).isin(trs)
    inc["seen_org"] = te & inc["OrgId"].isin(inc.loc[proper, "OrgId"])
    inc["memory_free"] = te & ~inc["shares_alert"] & ~inc["duplicate"]

    # ---- summaries and checks
    def shares_of(m):
        return inc.loc[m, "y"].value_counts(normalize=True).round(4).to_dict()

    log["calibration"] = {"n": int(inc["calib"].sum()), "class_shares": shares_of(inc["calib"]),
                          "train_proper_n": int(proper.sum()), "train_proper_class_shares": shares_of(proper)}
    for col in ["fold_official", "fold_incident", "fold_org", "fold_org_s1", "fold_org_s2"]:
        g = inc[proper].groupby(col)
        log[col] = {"sizes": g.size().tolist(),
                    "TP_share": g["y"].apply(lambda s: round((s == "TruePositive").mean(), 4)).tolist()}
    for col in ["fold_org", "fold_org_s1", "fold_org_s2"]:
        log[col]["orgs"] = inc[proper].groupby(col)["OrgId"].nunique().tolist()
        log[col]["largest_org_share"] = inc[proper].groupby(col)["OrgId"].apply(
            lambda s: round(s.value_counts(normalize=True).iloc[0], 3)).tolist()
    log["temporal"] = {f"{s}_{p}": int(((inc["split"] == s) & (inc["period"] == p)).sum())
                       for s in ["train", "test"] for p in ["pre", "post"]}
    log["temporal"]["train_pre_spans_cut"] = int((tr & inc["spans_cut"]).sum())
    log["temporal"]["class_shares_train_pre"] = shares_of(tr & inc["period"].eq("pre"))
    log["temporal"]["class_shares_train_post"] = shares_of(tr & inc["period"].eq("post"))
    log["test_slices"] = {c: round(float(inc.loc[te, c].mean()), 4)
                          for c in ["shares_alert", "duplicate", "memory_free", "seen_org_sig", "seen_org"]}
    log["test_slices"]["n"] = int(te.sum())
    log["test_slices"]["alert_x_duplicate"] = pd.crosstab(inc.loc[te, "shares_alert"], inc.loc[te, "duplicate"]).to_dict()
    log["check_components_within_one_fold"] = bool(inc[proper].groupby("component_all")["fold_official"].nunique().max() == 1)
    fold_cols = ["fold_official", "fold_incident", "fold_org", "fold_org_s1", "fold_org_s2"]
    log["check_apply_rows_have_no_fold"] = bool((inc.loc[~proper, fold_cols] == -1).all().all())
    log["check_every_incident_has_component_all"] = bool((inc["component_all"] >= 0).all())

    out = inc[["iid", "split", "OrgId", "IncidentId", "y", "first_day", "last_day", "component", "component_all",
               "calib", *fold_cols, "period", "spans_cut", "shares_alert", "duplicate", "seen_org_sig", "seen_org",
               "memory_free"]]
    out.to_parquet(PROCESSED_DIR / "splits.parquet", index=False)
    RESULTS_DIR.mkdir(exist_ok=True)
    (RESULTS_DIR / "splits.json").write_text(json.dumps(log, indent=1, default=str), encoding="utf-8")
    print(json.dumps(log, indent=1, default=str))
    print(f"done in {time.time() - start:.0f} s")


if __name__ == "__main__":
    main()
