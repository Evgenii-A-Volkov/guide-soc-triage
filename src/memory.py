"""Memory features: what earlier grading says about an incident, built by the reference-set rule.

A memory feature summarizes the grades of REFERENCE incidents that share a key with the target incident:
the same (OrgId, signature), the same entity in the same org, the same entity in other orgs, the same alert.
Which labels an incident may see is set by its fold:

    fold >= 0   a reference incident (train-proper), scored out of fold: it sees reference incidents of the OTHER
                folds only (cross-fitting). With folds = alert components (official protocol) its own label and its
                whole alert component are never seen.
    fold = -1   an apply-only incident (calibration, test): it sees all reference incidents, except (when
                blind_links is given) the reference incidents that share a blind key with it.

Component-blind (official protocol): blind_links = (iid, component_all), the label-free alert components over
train AND test. A test incident then never sees a train incident of its own component, which mirrors what
train rows get from component folds. Blinding only direct alert twins is not enough: two-hop component-mates
agree with the incident's grade 99% of the time (observer review 2026-11-29). Under temporal / label-delay
protocols earlier alerts are legitimate memory and the past-only rule (stage 2) replaces folds.

The links table maps incidents to keys (many-to-many). Counts are aggregated per key, so popular keys do not
create pairwise joins; only the blind correction joins incident pairs (bounded by component size).

Output per incident (prefix = name):
    n_log     log(1 + number of reference incidents summed over keys)
    keys_hit  keys with at least one reference incident
    rate_BP / rate_FP / rate_TP   pooled class rates over all keys, add-alpha toward the reference prior
    tp_mean / tp_max / tp_min, fp_mean / fp_max / fp_min   per-key rates (each smoothed with alpha), then
              averaged / max / min over hit keys, so one popular key does not dominate
"""
import duckdb
import numpy as np
import pandas as pd

from src.config import DB_PATH, PROCESSED_DIR
from src.metrics import CLASSES

Y_CODE = {c: i for i, c in enumerate(CLASSES)}
ALPHA = 10.0

# entity memory is built per family, so one account seen as Sid / Upn / ObjectId / Name stays one family
FAMILIES = {
    "account": ["AccountSid", "AccountUpn", "AccountObjectId", "AccountName"],
    "device": ["DeviceId", "DeviceName"],
    "file": ["Sha256", "FileName", "FolderPath"],
    "ip": ["IpAddress"],
    "url": ["Url"],
    "mail": ["NetworkMessageId"],
    "cloud_app": ["ApplicationId", "ApplicationName", "OAuthApplicationId", "ResourceIdName"],
    "registry": ["RegistryKey", "RegistryValueName", "RegistryValueData"],
}


def _con():
    con = duckdb.connect()
    con.execute("SET threads = 16")
    return con


def memory_features(inc, links, name, blind_links=None, exclude_same_org=False, alpha=ALPHA):
    """inc: DataFrame with iid (unique int), OrgId, y (class label or None), fold (int, -1 = apply-only).
    links: DataFrame (iid, key) with int64 keys. blind_links: DataFrame (iid, key) whose shared keys mark
    references an apply-only row must not see (component-blind). exclude_same_org: only other organizations'
    labels count (cross-org memory). Returns a DataFrame indexed by iid in the order of inc."""
    if blind_links is not None and exclude_same_org:
        raise ValueError("cross-org memory already excludes every same-org reference; blind_links is not supported")
    if inc.loc[inc["fold"] < 0, "iid"].isin(inc.loc[inc["fold"] >= 0, "iid"]).any():
        raise ValueError("an incident cannot be both a reference and apply-only")
    con = _con()
    i = inc[["iid", "OrgId", "fold"]].copy()
    i["y"] = inc["y"].map(Y_CODE).astype("Int64")
    con.register("inc_df", i)
    con.register("links_df", links[["iid", "key"]])
    con.execute("CREATE TEMP TABLE i AS SELECT * FROM inc_df")
    con.execute("CREATE TEMP TABLE l AS SELECT DISTINCT iid, key FROM links_df")
    # reference link counts: per key x grade, per key x fold x grade, and per key x org (x fold) for cross-org
    con.execute("""CREATE TEMP TABLE r AS SELECT l.key, i.fold, i.OrgId, i.y FROM l JOIN i USING (iid)
                   WHERE i.y IS NOT NULL AND i.fold >= 0""")
    con.execute("CREATE TEMP TABLE tot AS SELECT key, y, count(*) n FROM r GROUP BY ALL")
    con.execute("CREATE TEMP TABLE byfold AS SELECT key, fold, y, count(*) n FROM r GROUP BY ALL")
    # reference count for a target link = all - own fold [- own org + own org in own fold] [- blinded refs]
    n_expr = "coalesce(tt.n, 0) - coalesce(f.n, 0)"
    joins = ["LEFT JOIN byfold f ON f.key = t.key AND f.fold = t.fold AND f.y = t.y"]
    if exclude_same_org:
        con.execute("CREATE TEMP TABLE byorg AS SELECT key, OrgId, y, count(*) n FROM r GROUP BY ALL")
        con.execute("CREATE TEMP TABLE byorgfold AS SELECT key, OrgId, fold, y, count(*) n FROM r GROUP BY ALL")
        n_expr += " - coalesce(o.n, 0) + coalesce(ofo.n, 0)"
        joins += ["LEFT JOIN byorg o ON o.key = t.key AND o.OrgId = t.OrgId AND o.y = t.y",
                  "LEFT JOIN byorgfold ofo ON ofo.key = t.key AND ofo.OrgId = t.OrgId AND ofo.fold = t.fold AND ofo.y = t.y"]
    if blind_links is not None:
        con.register("blind_df", blind_links[["iid", "key"]])
        con.execute("CREATE TEMP TABLE b AS SELECT DISTINCT iid, key FROM blind_df")
        # apply-only target -> labeled reference incidents sharing a blind key with it
        con.execute("""CREATE TEMP TABLE bp AS
            SELECT DISTINCT tb.iid tid, rb.iid bid FROM b tb
            JOIN i ti ON ti.iid = tb.iid AND ti.fold = -1
            JOIN b rb ON rb.key = tb.key AND rb.iid <> tb.iid
            JOIN i ri ON ri.iid = rb.iid AND ri.fold >= 0 AND ri.y IS NOT NULL""")
        con.execute("""CREATE TEMP TABLE excl AS
            SELECT bp.tid iid, lt.key, ri.y, count(*) n FROM bp
            JOIN l lb ON lb.iid = bp.bid
            JOIN l lt ON lt.iid = bp.tid AND lt.key = lb.key
            JOIN i ri ON ri.iid = bp.bid
            GROUP BY ALL""")
        n_expr += " - coalesce(e.n, 0)"
        joins.append("LEFT JOIN excl e ON e.iid = t.iid AND e.key = t.key AND e.y = t.y")
    con.execute(f"""CREATE TEMP TABLE kc AS
        WITH t AS (SELECT l.iid, l.key, i.fold, i.OrgId, g.y FROM l JOIN i USING (iid),
                   (SELECT unnest([0, 1, 2]) y) g)
        SELECT t.iid, t.key, t.y, {n_expr} AS n
        FROM t LEFT JOIN tot tt ON tt.key = t.key AND tt.y = t.y
        {' '.join(joins)}""")
    per_key = con.execute("""
        SELECT iid, key,
               coalesce(sum(n) FILTER (WHERE y = 0), 0) n0, coalesce(sum(n) FILTER (WHERE y = 1), 0) n1,
               coalesce(sum(n) FILTER (WHERE y = 2), 0) n2
        FROM kc GROUP BY iid, key""").df()
    con.close()
    prior = i.loc[(i["fold"] >= 0) & i["y"].notna(), "y"].astype(int).value_counts(normalize=True)
    prior = prior.reindex(range(len(CLASSES)), fill_value=0).to_numpy()

    per_key["n"] = per_key[["n0", "n1", "n2"]].sum(axis=1)
    hit = per_key[per_key["n"] > 0].copy()
    hit["tp"] = (hit["n2"] + alpha * prior[2]) / (hit["n"] + alpha)
    hit["fp"] = (hit["n1"] + alpha * prior[1]) / (hit["n"] + alpha)
    agg = per_key.groupby("iid")[["n0", "n1", "n2", "n"]].sum()
    hg = hit.groupby("iid")
    agg["keys_hit"] = hg.size()
    for c in ["tp", "fp"]:
        agg[f"{c}_mean"], agg[f"{c}_max"], agg[f"{c}_min"] = hg[c].mean(), hg[c].max(), hg[c].min()
    out = pd.DataFrame(index=pd.Index(inc["iid"].to_numpy(), name="iid")).join(agg)
    out[["n0", "n1", "n2", "n", "keys_hit"]] = out[["n0", "n1", "n2", "n", "keys_hit"]].fillna(0)
    for k, short in enumerate(["BP", "FP", "TP"]):
        out[f"rate_{short}"] = (out[f"n{k}"] + alpha * prior[k]) / (out["n"] + alpha)
    out["n_log"] = np.log1p(out["n"])
    out = out[["n", "n_log", "keys_hit", "rate_BP", "rate_FP", "rate_TP",
               "tp_mean", "tp_max", "tp_min", "fp_mean", "fp_max", "fp_min"]]
    out.columns = [f"{name}_{c}" for c in out.columns]
    return out


# ---------------------------------------------------------------- link builders (from the clean tables)

def incident_index():
    """(split, OrgId, IncidentId) -> iid, the row order of data/processed/features.parquet."""
    df = pd.read_parquet(PROCESSED_DIR / "features.parquet", columns=["split", "OrgId", "IncidentId"])
    df["iid"] = np.arange(len(df), dtype=np.int64)
    return df


def build_links(kind, idx, columns=None):
    """Links (iid, key) for one memory kind:
    signature  - (OrgId, detector set)            alert   - (OrgId, AlertId)
    entity_org - (OrgId, id column, value)        entity  - (id column, value), any org (use exclude_same_org)
    columns: id columns for entity kinds (default: all of FAMILIES)."""
    con = duckdb.connect(str(DB_PATH), read_only=True)
    con.execute("SET threads = 16")
    con.register("idx", idx)
    ev = "(SELECT 'train' AS split, * FROM train_clean UNION ALL BY NAME SELECT 'test' AS split, * FROM test_clean)"
    if kind == "signature":
        sql = f"""SELECT x.iid, hash(e.OrgId, string_agg(DISTINCT e.DetectorId::VARCHAR, ';' ORDER BY e.DetectorId::VARCHAR)) AS key
                  FROM {ev} e JOIN idx x USING (split, OrgId, IncidentId) GROUP BY x.iid, e.OrgId"""
    elif kind == "alert":
        sql = f"""SELECT DISTINCT x.iid, hash(e.OrgId, e.AlertId) AS key
                  FROM {ev} e JOIN idx x USING (split, OrgId, IncidentId)"""
    elif kind in ("entity_org", "entity"):
        org = "e.OrgId, " if kind == "entity_org" else ""
        cols = columns or [c for f in FAMILIES.values() for c in f]
        sql = " UNION ALL ".join(
            f"SELECT DISTINCT x.iid, hash({org}'{c}', e.{c}) AS key FROM {ev} e "
            f"JOIN idx x USING (split, OrgId, IncidentId) WHERE e.{c} IS NOT NULL" for c in cols)
    else:
        raise ValueError(kind)
    df = con.execute(sql).df()
    con.close()
    df["key"] = df["key"].to_numpy(dtype=np.uint64).view(np.int64)
    return df
