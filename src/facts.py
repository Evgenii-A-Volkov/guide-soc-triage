"""Re-compute the dataset facts the project plan builds on, from the processed data store.

Usage (from the repository root):
    python -m src.facts

Output: results/facts.json (all numbers) and results/facts.txt (readable summary).

These are descriptive facts and simple memorization baselines on the incident level. Every number used in
the report comes from here or from later src/ modules, never from exploratory notes. Definitions:
    incident          (OrgId, IncidentId); label = IncidentGrade; unlabeled train incidents are excluded
    signature         sorted set of DetectorIds of the incident (the "detector set")
    exact duplicate   same OrgId and the same set of evidence rows, where a row is everything except
                      row / incident / alert ids, timestamp and labels (detector, title, category, MITRE,
                      entity type and role, all entity fields)
    majority          most frequent grade, ties broken by class order (BP, FP, TP)
"""
import json
import time

import duckdb
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from src.config import DB_PATH, RESULTS_DIR
from src.metrics import CLASSES, accuracy, macro_f1

LABEL_COLS = ("IncidentGrade", "ActionGrouped", "ActionGranular", "Usage")
ID_TIME_COLS = ("Id", "IncidentId", "AlertId", "Timestamp")
TEMPORAL_CUT = "2024-06-13"

facts = {}


def put(key, value, note=""):
    facts[key] = {"value": value, "note": note} if note else value
    print(f"  {key}: {value}" + (f"   ({note})" if note else ""), flush=True)


def evidence_columns(con):
    cols = [r[0] for r in con.execute("DESCRIBE train").fetchall()]
    return [c for c in cols if c not in LABEL_COLS + ID_TIME_COLS + ("OrgId",)]


def build_incident_table(con):
    """Incident-level table with signature, start time, number of categories and an exact-evidence hash."""
    content = ", ".join(evidence_columns(con))
    con.execute(f"""
        CREATE TEMP TABLE inc AS
        WITH ev AS (
            SELECT 'train' AS split, OrgId, IncidentId, DetectorId, Category, Timestamp, IncidentGrade,
                   hash({content}) AS row_hash
            FROM train
            UNION ALL
            SELECT 'test', OrgId, IncidentId, DetectorId, Category, Timestamp, IncidentGrade, hash({content})
            FROM test
        )
        SELECT split, OrgId, IncidentId, any_value(IncidentGrade) AS y,
               string_agg(DISTINCT DetectorId::VARCHAR, ';' ORDER BY DetectorId::VARCHAR) AS sig,
               count(DISTINCT DetectorId) AS n_det,
               count(DISTINCT Category) AS n_cat,
               min(Timestamp) AS t0,
               hash(list_sort(list_distinct(list(row_hash)))) AS content_hash
        FROM ev GROUP BY split, OrgId, IncidentId
    """)
    df = con.execute("SELECT * FROM inc").df()
    con.execute("DELETE FROM inc WHERE y IS NULL AND split = 'train'")
    return df


def majority(df, keys):
    """Majority grade per key (ties -> class order) as a Series indexed by keys."""
    counts = df.groupby(keys + ["y"], observed=True).size().rename("n").reset_index()
    counts["order"] = counts["y"].map({c: i for i, c in enumerate(CLASSES)})
    counts = counts.sort_values(keys + ["n", "order"], ascending=[True] * len(keys) + [False, True])
    return counts.drop_duplicates(keys).set_index(keys)["y"]


def lookup_predict(ref, target, chain):
    """Hierarchical majority lookup: first key in chain with a match wins, then the global majority."""
    pred = pd.Series(np.nan, index=target.index, dtype=object)
    for keys in chain:
        m = majority(ref, keys)
        hit = target.join(m.rename("p"), on=keys)["p"]
        pred = pred.fillna(hit)
    return pred.fillna(majority(ref.assign(_all=0), ["_all"]).iloc[0])


def score(y, pred):
    return {"macro_f1": round(macro_f1(y, pred), 4), "accuracy": round(accuracy(y, pred), 4)}


def cross_entropy_bits(ref, target, keys, alpha=1.0):
    """Test cross-entropy of add-alpha smoothed per-key grade distributions (prior backoff), in bits."""
    prior = ref["y"].value_counts(normalize=True).reindex(CLASSES).to_numpy()
    yi = target["y"].map({c: i for i, c in enumerate(CLASSES)}).to_numpy()
    if not keys:
        return float(-np.mean(np.log2(prior[yi]))), 0.0
    ct = pd.crosstab([ref[k] for k in keys], ref["y"]).reindex(columns=list(CLASSES), fill_value=0)
    probs = (ct.to_numpy() + alpha * prior * len(CLASSES)) / (ct.to_numpy().sum(1, keepdims=True) + alpha * len(CLASSES))
    table = pd.DataFrame(probs, index=ct.index, columns=CLASSES)
    idx = pd.MultiIndex.from_frame(target[keys]) if len(keys) > 1 else pd.Index(target[keys[0]])
    p = table.reindex(idx).to_numpy().copy()
    unseen = np.isnan(p[:, 0])
    p[unseen] = prior
    return float(-np.mean(np.log2(p[np.arange(len(p)), yi]))), float(unseen.mean())


def closing_rule(ref, target, keys, k=10):
    """Close a target incident if its key has >= k reference incidents and none of them is TP."""
    st = ref.assign(tp=ref["y"].eq("TruePositive")).groupby(keys)["tp"].agg(n="size", ntp="sum")
    s = target.join(st, on=keys)
    closed = (s["n"] >= k) & (s["ntp"] == 0)
    tp = target["y"].eq("TruePositive")
    return {"closed_share": round(float(closed.mean()), 4),
            "tp_share_among_closed": round(float(tp[closed].mean()), 5),
            "tp_lost": int(tp[closed].sum()), "tp_total": int(tp.sum())}


def group_disagreement(df, keys):
    """Share of incidents in groups of size >= 2 that disagree with their group majority."""
    g = df.groupby(keys + ["y"], observed=True).size().rename("n").reset_index()
    gg = g.groupby(keys)["n"].agg(tot="sum", mx="max", k="size")
    multi = gg[gg["tot"] >= 2]
    return {"share_in_groups_ge2": round(float(multi["tot"].sum() / gg["tot"].sum()), 4),
            "disagree_in_groups_ge2": round(float((multi["tot"] - multi["mx"]).sum() / multi["tot"].sum()), 4),
            "disagree_all": round(float((gg["tot"] - gg["mx"]).sum() / gg["tot"].sum()), 4),
            "groups": int(len(gg))}


def main():
    start = time.time()
    con = duckdb.connect(str(DB_PATH), read_only=True)
    print("building incident table ...", flush=True)
    allinc = build_incident_table(con)
    inc = allinc[~((allinc["split"] == "train") & allinc["y"].isna())].copy()
    tr = inc[inc["split"] == "train"].reset_index(drop=True)
    te = inc[inc["split"] == "test"].reset_index(drop=True)
    print(f"  done in {time.time() - start:.0f} s", flush=True)

    print("\n[1] sizes and class shares")
    put("train_incidents_all", int((allinc["split"] == "train").sum()))
    put("train_incidents_unlabeled", int(((allinc["split"] == "train") & allinc["y"].isna()).sum()))
    put("train_incidents_labeled", len(tr))
    put("test_incidents", len(te))
    put("train_class_shares", tr["y"].value_counts(normalize=True).reindex(CLASSES).round(4).to_dict())
    put("test_class_shares", te["y"].value_counts(normalize=True).reindex(CLASSES).round(4).to_dict())

    print("\n[2] lookup ladder, official split (train -> test)")
    put("lookup_global", score(te["y"], lookup_predict(tr, te, [])))
    put("lookup_org", score(te["y"], lookup_predict(tr, te, [["OrgId"]])))
    put("lookup_signature", score(te["y"], lookup_predict(tr, te, [["sig"]])))
    pred_lookup = lookup_predict(tr, te, [["OrgId", "sig"], ["sig"]])
    put("lookup_org_signature", score(te["y"], pred_lookup), "(OrgId, sig) -> sig -> global")
    seen = te.join(majority(tr, ["OrgId", "sig"]).rename("p"), on=["OrgId", "sig"])["p"].notna()
    put("test_org_signature_seen_share", round(float(seen.mean()), 4))
    put("closing_rule_official_k10", closing_rule(tr, te, ["OrgId", "sig"]),
        "threshold k=10 was chosen on test in exploration; re-pick on validation")

    print("\n[3] information view: test cross-entropy in bits (add-1 smoothing, prior backoff)")
    for name, keys in [("prior", []), ("org", ["OrgId"]), ("signature", ["sig"]), ("org_signature", ["OrgId", "sig"])]:
        h, unseen = cross_entropy_bits(tr, te, keys)
        put(f"xent_bits_{name}", {"bits": round(h, 3), "unseen_key_share": round(unseen, 4)})

    print("\n[4] alert re-use (memory of the random-incident split)")
    con.execute("""CREATE TEMP TABLE tr_alert AS SELECT DISTINCT OrgId, AlertId, IncidentId, IncidentGrade g
                   FROM train WHERE IncidentGrade IS NOT NULL""")
    con.execute("CREATE TEMP TABLE te_alert AS SELECT DISTINCT OrgId, AlertId, IncidentId FROM test")
    vote = con.execute("""
        WITH v AS (SELECT t.OrgId, t.IncidentId, r.g, count(*) n
                   FROM te_alert t JOIN tr_alert r USING (OrgId, AlertId) GROUP BY ALL)
        SELECT OrgId, IncidentId, arg_max(g, n * 10 - (CASE g WHEN 'BenignPositive' THEN 0
                                                        WHEN 'FalsePositive' THEN 1 ELSE 2 END)) AS av
        FROM v GROUP BY ALL""").df()
    te_v = te.merge(vote, on=["OrgId", "IncidentId"], how="left")
    shared = te_v["av"].notna()
    put("test_share_sharing_alert_with_train", round(float(shared.mean()), 4))
    put("alert_vote_accuracy_on_shared", round(accuracy(te_v.loc[shared, "y"], te_v.loc[shared, "av"]), 4))
    put("lookup_on_alert_disjoint", score(te_v.loc[~shared, "y"], pred_lookup[~shared.to_numpy()]))
    put("alert_vote_else_lookup", score(te_v["y"], te_v["av"].fillna(pd.Series(pred_lookup.to_numpy()))),
        "optimistic bound of the random-incident split")
    # Memory a SOC could have: late train incidents sharing an alert with an incident graded EARLIER.
    # Timestamps carry ~3 h noise, so "earlier" is shown at several margins.
    con.execute("""CREATE TEMP TABLE alert_t0 AS SELECT DISTINCT r.OrgId, r.AlertId, r.IncidentId, i.t0
                   FROM tr_alert r JOIN inc i ON i.split = 'train' AND i.OrgId = r.OrgId AND i.IncidentId = r.IncidentId""")
    n_late = con.execute(f"SELECT count(*) FROM inc WHERE split = 'train' AND t0 >= '{TEMPORAL_CUT}'").fetchall()[0][0]
    out = {"late_incidents": n_late}
    for name, cond in [("any_other", "TRUE"), ("same_t0", "e.t0 = l.t0"),
                       ("before_cut", f"e.t0 < '{TEMPORAL_CUT}'"), ("any_earlier", "e.t0 < l.t0"),
                       ("earlier_by_3h", "e.t0 <= l.t0 - INTERVAL 3 HOUR"),
                       ("earlier_by_1d", "e.t0 <= l.t0 - INTERVAL 1 DAY")]:
        n = con.execute(f"""SELECT count(DISTINCT (l.OrgId, l.IncidentId))
            FROM (SELECT * FROM alert_t0 WHERE t0 >= '{TEMPORAL_CUT}') l JOIN alert_t0 e
            ON e.OrgId = l.OrgId AND e.AlertId = l.AlertId AND e.IncidentId <> l.IncidentId AND {cond}""").fetchall()[0][0]
        out[name] = {"n": n, "share": round(n / n_late, 4)}
    put("train_late_sharing_alert_with_earlier", out,
        f"labeled train incidents with t0 >= {TEMPORAL_CUT}; compare with the test share above")

    print("\n[5] duplicates and label consistency (labeled train)")
    put("disagreement_org_signature", group_disagreement(tr, ["OrgId", "sig"]))
    put("disagreement_exact_duplicates", group_disagreement(tr, ["OrgId", "content_hash"]),
        "set of distinct evidence rows; an exploratory note had 14.4% with a definition not kept")
    ref_dup = majority(tr, ["OrgId", "content_hash"]).rename("dv")
    te_d = te.join(ref_dup, on=["OrgId", "content_hash"])
    dup = te_d["dv"].notna()
    put("test_share_exact_duplicate_of_train", round(float(dup.mean()), 4))
    put("duplicate_vote_accuracy_on_dups", round(accuracy(te_d.loc[dup, "y"], te_d.loc[dup, "dv"]), 4))

    print("\n[6] detectors across organizations (single-detector incidents, (org, detector) cells >= 5)")
    for scope, data in [("train", tr), ("train_and_test", inc)]:
        single = data[data["n_det"] == 1].assign(det=lambda d: d["sig"].astype(int))
        cell = single.groupby(["det", "OrgId"]).agg(n=("y", "size"),
                                                    tp=("y", lambda s: (s == "TruePositive").mean()))
        cell = cell[cell["n"] >= 5].reset_index()
        cell = cell.join(majority(single, ["det", "OrgId"]).rename("maj"), on=["det", "OrgId"])
        wide = cell.groupby("det").size()
        cw = cell[cell["det"].isin(wide[wide >= 20].index)]
        flip = cw.groupby("det")["maj"].agg(lambda s: {"TruePositive", "FalsePositive"} <= set(s))
        put(f"detector_majority_flip_TP_FP_{scope}", {"flip": int(flip.sum()), "of": int(len(flip))},
            "majority TP in one org and majority FP in another; detectors in >= 20 orgs")
        if scope == "train":
            a = cw[["OrgId", "det", "tp"]]
            pairs = a.merge(a, on="OrgId", suffixes=("_a", "_b"))
            pairs = pairs[(pairs["det_a"] < pairs["det_b"]) & (pairs["tp_a"] != pairs["tp_b"])]
            pairs["a_higher"] = pairs["tp_a"] > pairs["tp_b"]
            pg = pairs.groupby(["det_a", "det_b"])["a_higher"].agg(["size", "mean"])
            pg = pg[pg["size"] >= 10]
            agree = np.maximum(pg["mean"], 1 - pg["mean"])
            put("detector_within_org_order_agreement",
                {"pairs": int(len(pg)), "mean_agreement": round(float(agree.mean()), 4),
                 "share_pairs_ge_0.8": round(float((agree >= 0.8).mean()), 4)},
                "pairs seen in >= 10 common orgs; 0.5 = no global order")

    print("\n[7] protocols: pooled labeled incidents (exploratory definitions, replaced by src/splits.py)")
    lab = inc.copy()
    ref, tgt = lab[lab["t0"] < TEMPORAL_CUT].reset_index(drop=True), lab[lab["t0"] >= TEMPORAL_CUT].reset_index(drop=True)
    p = lookup_predict(ref, tgt, [["OrgId", "sig"], ["sig"]])
    put("temporal_jun13_pooled_lookup", {**score(tgt["y"], p), "n_target": len(tgt),
                                         "closing_rule": closing_rule(ref, tgt, ["OrgId", "sig"])})
    folds = {}
    for f in range(5):
        m = lab["OrgId"] % 5 == f
        ref, tgt = lab[~m].reset_index(drop=True), lab[m].reset_index(drop=True)
        p = lookup_predict(ref, tgt, [["OrgId", "sig"], ["sig"]])
        folds[f] = {**score(tgt["y"], p), "n_target": len(tgt), "orgs": int(tgt["OrgId"].nunique()),
                    "largest_org_share": round(float(tgt["OrgId"].value_counts(normalize=True).iloc[0]), 3)}
    put("org_holdout_mod5_signature_lookup", folds,
        "held-out orgs scored by the org-free signature lookup; folds = OrgId mod 5 (the observer's hash fold gave 0.617)")

    print("\n[8] expert queue: within-queue Spearman correlation with QueueRank")
    q = con.execute("SELECT OrgId, IncidentId, QueueRank FROM queue").df()
    tq = te.merge(q, on=["OrgId", "IncidentId"])
    tq["is_tp"] = tq["y"].eq("TruePositive").astype(int)
    out = {}
    for col in ["n_cat", "is_tp", "n_det"]:
        rs = [spearmanr(g["QueueRank"], g[col])[0] for _, g in tq.groupby("OrgId") if g[col].nunique() > 1]
        out[col] = {"mean_rho": round(float(np.nanmean(rs)), 3), "queues": len(rs)}
    put("queue_rank_spearman", out, "negative = higher rank (earlier in queue) for larger values")

    con.close()
    RESULTS_DIR.mkdir(exist_ok=True)
    (RESULTS_DIR / "facts.json").write_text(json.dumps(facts, indent=2, default=str), encoding="utf-8")
    lines = [f"{k}: {json.dumps(v, default=str)}" for k, v in facts.items()]
    (RESULTS_DIR / "facts.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"\nwritten results/facts.json and facts.txt in {time.time() - start:.0f} s")


if __name__ == "__main__":
    main()
