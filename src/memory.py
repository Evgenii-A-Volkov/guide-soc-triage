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
agree with the incident's grade 99% of the time.

Past-only mode (delay = d, temporal and label-delay protocols): folds are ignored; a labeled reference incident
(fold >= 0) is visible to a target incident iff reference.last_day + d < target.first_day. d = 0 means the label
is known the day after the reference incident's last evidence; incidents of the same day never see each other
(timestamps are noised by hours, so order within a day is unknown). The rule holds for every row, training rows
included, and an incident never sees its own label. Earlier alerts of the same component are legitimate memory
here (a SOC has them), so blind_links is not used. The smoothing prior is past-only too: the class shares of the
references visible on the target's first day, add-one smoothed.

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


def past_counts(ref_key, ref_y, ref_avail, tgt_key, tgt_day, k=len(CLASSES)):
    """(len(tgt_key), k) counts of references with the same key and ref_avail <= tgt_day, per class.
    Keys: any hashable ints; days: ints. Exact counts by binary search on sorted (key, day) codes."""
    codes_all, _ = pd.factorize(np.concatenate([np.asarray(ref_key), np.asarray(tgt_key)]))
    rk, tk = codes_all[:len(ref_key)].astype(np.int64), codes_all[len(ref_key):].astype(np.int64)
    ref_avail, tgt_day, ref_y = np.asarray(ref_avail), np.asarray(tgt_day), np.asarray(ref_y)
    out = np.zeros((len(tk), k))
    if len(rk) == 0 or len(tk) == 0:
        return out
    lo = min(ref_avail.min(), tgt_day.min())
    span = int(max(ref_avail.max(), tgt_day.max()) - lo + 2)
    hi = tk * span + (tgt_day - lo)
    base = tk * span
    for c in range(k):
        m = ref_y == c
        codes = np.sort(rk[m] * span + (ref_avail[m] - lo))
        out[:, c] = np.searchsorted(codes, hi, side="right") - np.searchsorted(codes, base, side="left")
    return out


def past_prior(ref_y, ref_avail, tgt_day, k=len(CLASSES)):
    """Per-target class shares of the references visible on the target's day, add-one smoothed."""
    n = past_counts(np.zeros(len(ref_y), np.int64), ref_y, ref_avail, np.zeros(len(tgt_day), np.int64), tgt_day, k)
    return (n + 1) / (n.sum(axis=1, keepdims=True) + k)


def _past_per_key(inc, links, delay, exclude_same_org):
    """Past-only reference counts per (iid, key) link and the per-incident past prior."""
    i = inc[["iid", "OrgId", "fold", "first_day", "last_day"]].copy()
    i["y"] = inc["y"].map(Y_CODE)
    ref = i["y"].notna() & (i["fold"] >= 0)
    lk = links[["iid", "key"]].drop_duplicates().merge(i, on="iid", how="inner")
    r = lk[lk["iid"].isin(i.loc[ref, "iid"])]
    r_avail = r["last_day"].to_numpy() + delay + 1
    r_y = r["y"].astype(int).to_numpy()
    n = past_counts(r["key"].to_numpy(), r_y, r_avail, lk["key"].to_numpy(), lk["first_day"].to_numpy())
    if exclude_same_org:
        rko = pd.MultiIndex.from_arrays([r["key"].to_numpy(), r["OrgId"].to_numpy()])
        tko = pd.MultiIndex.from_arrays([lk["key"].to_numpy(), lk["OrgId"].to_numpy()])
        codes, _ = pd.factorize(rko.append(tko))
        n -= past_counts(codes[:len(r)], r_y, r_avail, codes[len(r):], lk["first_day"].to_numpy())
    per_key = pd.DataFrame({"iid": lk["iid"].to_numpy(), "key": lk["key"].to_numpy(),
                            "n0": n[:, 0], "n1": n[:, 1], "n2": n[:, 2]})
    rr = i[ref]
    prior = past_prior(rr["y"].astype(int).to_numpy(), rr["last_day"].to_numpy() + delay + 1, i["first_day"].to_numpy())
    return per_key, pd.DataFrame(prior, index=i["iid"].to_numpy())


def memory_features(inc, links, name, blind_links=None, exclude_same_org=False, alpha=ALPHA, delay=None, raw=False):
    """inc: DataFrame with iid (unique int), OrgId, y (class label or None), fold (int, -1 = apply-only);
    with delay also first_day and last_day (int days). links: DataFrame (iid, key) with int64 keys.
    blind_links: DataFrame (iid, key) whose shared keys mark references an apply-only row must not see
    (component-blind, fold mode only). exclude_same_org: only other organizations' labels count (cross-org
    memory). delay: None = fold mode; d >= 0 = past-only mode (module docstring). raw: return the reference
    counts per class summed over keys (n0, n1, n2) and keys_hit instead of the features. Returns a DataFrame
    indexed by iid in the order of inc."""
    if delay is not None:
        if blind_links is not None:
            raise ValueError("past-only mode has no component blinding: earlier alerts are legitimate memory")
        per_key, prior = _past_per_key(inc, links, delay, exclude_same_org)
        return _aggregate(inc, per_key, prior, name, alpha, raw)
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
    prior = pd.DataFrame(np.tile(prior, (len(i), 1)), index=i["iid"].to_numpy())
    return _aggregate(inc, per_key, prior, name, alpha, raw)


def _aggregate(inc, per_key, prior, name, alpha, raw=False):
    """per_key: (iid, key, n0, n1, n2) reference counts; prior: DataFrame (iid -> K class shares)."""
    per_key["n"] = per_key[["n0", "n1", "n2"]].sum(axis=1)
    hit = per_key[per_key["n"] > 0].copy()
    pk = prior.reindex(hit["iid"].to_numpy()).to_numpy()
    hit["tp"] = (hit["n2"].to_numpy() + alpha * pk[:, 2]) / (hit["n"].to_numpy() + alpha)
    hit["fp"] = (hit["n1"].to_numpy() + alpha * pk[:, 1]) / (hit["n"].to_numpy() + alpha)
    agg = per_key.groupby("iid")[["n0", "n1", "n2", "n"]].sum()
    hg = hit.groupby("iid")
    agg["keys_hit"] = hg.size()
    for c in ["tp", "fp"]:
        agg[f"{c}_mean"], agg[f"{c}_max"], agg[f"{c}_min"] = hg[c].mean(), hg[c].max(), hg[c].min()
    out = pd.DataFrame(index=pd.Index(inc["iid"].to_numpy(), name="iid")).join(agg)
    out[["n0", "n1", "n2", "n", "keys_hit"]] = out[["n0", "n1", "n2", "n", "keys_hit"]].fillna(0)
    if raw:
        return out[["n0", "n1", "n2", "keys_hit"]].add_prefix(f"{name}_")
    pr = prior.reindex(out.index).to_numpy()
    for k, short in enumerate(["BP", "FP", "TP"]):
        out[f"rate_{short}"] = (out[f"n{k}"].to_numpy() + alpha * pr[:, k]) / (out["n"].to_numpy() + alpha)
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
