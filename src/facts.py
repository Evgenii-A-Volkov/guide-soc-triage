"""Descriptive dataset facts: labeled TRAIN incidents plus label-free quantities of test.

Usage (from the repository root, after python -m src.clean):
    python -m src.facts

Output: results/facts.json and results/facts.txt.

No test label is used here; every score on test (lookup baselines and their slices) comes from src/baselines.py.
Definitions:
    incident          (OrgId, IncidentId); label = IncidentGrade; clean tables (src/clean.py)
    signature         sorted set of DetectorIds of the incident (the "detector set")
    exact duplicate   same OrgId and the same set of evidence rows, where a row is everything except
                      row / incident / alert ids, timestamp and labels
    majority          most frequent grade, ties broken by class order (BP, FP, TP)
Chance levels: "habit" statistics (detector flips between orgs, within-org detector order) are compared with the
same statistic after permuting labels, so a number is read against what sampling alone would give.
"""
import json
import time

import duckdb
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from src.config import DB_PATH, RESULTS_DIR, SEED
from src.metrics import CLASSES

LABEL_COLS = ("IncidentGrade", "ActionGrouped", "ActionGranular", "Usage")
ID_TIME_COLS = ("Id", "IncidentId", "AlertId", "Timestamp")
TEMPORAL_CUT = "2024-06-13"
N_PERM = 200

facts = {}


def put(key, value, note=""):
    facts[key] = {"value": value, "note": note} if note else value
    print(f"  {key}: {value}" + (f"   ({note})" if note else ""), flush=True)


def evidence_columns(con):
    cols = [r[0] for r in con.execute("DESCRIBE train_clean").fetchall()]
    return [c for c in cols if c not in LABEL_COLS + ID_TIME_COLS + ("OrgId",)]


def build_incident_table(con):
    content = ", ".join(evidence_columns(con))
    con.execute(f"""
        CREATE TEMP TABLE inc AS
        WITH ev AS (
            SELECT 'train' AS split, OrgId, IncidentId, DetectorId, Category, Timestamp, IncidentGrade,
                   hash({content}) AS row_hash FROM train_clean
            UNION ALL
            SELECT 'test', OrgId, IncidentId, DetectorId, Category, Timestamp, NULL, hash({content}) FROM test_clean)
        SELECT split, OrgId, IncidentId, any_value(IncidentGrade) AS y,
               string_agg(DISTINCT DetectorId::VARCHAR, ';' ORDER BY DetectorId::VARCHAR) AS sig,
               count(DISTINCT DetectorId) AS n_det, count(DISTINCT Category) AS n_cat, min(Timestamp) AS t0,
               hash(list_sort(list_distinct(list(row_hash)))) AS content_hash
        FROM ev GROUP BY split, OrgId, IncidentId""")
    return con.execute("SELECT * FROM inc ORDER BY split DESC, OrgId, IncidentId").df()   # fixed order: permutations reproducible


def majority(df, keys):
    counts = df.groupby(keys + ["y"], observed=True).size().rename("n").reset_index()
    counts["order"] = counts["y"].map({c: i for i, c in enumerate(CLASSES)})
    counts = counts.sort_values(keys + ["n", "order"], ascending=[True] * len(keys) + [False, True])
    return counts.drop_duplicates(keys).set_index(keys)["y"]


def group_disagreement(df, keys):
    """Share of incidents in groups of size >= 2 that disagree with their group majority."""
    g = df.groupby(keys + ["y"], observed=True).size().rename("n").reset_index()
    gg = g.groupby(keys)["n"].agg(tot="sum", mx="max")
    multi = gg[gg["tot"] >= 2]
    return {"share_in_groups_ge2": round(float(multi["tot"].sum() / gg["tot"].sum()), 4),
            "disagree_in_groups_ge2": round(float((multi["tot"] - multi["mx"]).sum() / multi["tot"].sum()), 4),
            "groups": int(len(gg))}


def shuffle_within(y, groups, rng):
    """y permuted inside each group (class counts per group are kept): rows sorted by (group, random key) give their
    grades to the rows sorted by group."""
    by_group = np.argsort(groups, kind="stable")
    shuffled = np.lexsort((rng.random(len(groups)), groups))
    out = np.empty_like(y)
    out[by_group] = y[shuffled]
    return out


def detector_habits(det, org, y, cell_code, cell_det, cell_org):
    """Habit statistics of single-detector labeled incidents (arrays det, org, y in 0=BP 1=FP 2=TP; cell_code = the
    incident's (det, org) cell, cell_det / cell_org = each cell's detector and org). Returns (flip count,
    n detectors, mean order agreement, share of pairs >= 0.8, n pairs) for cells with >= 5 incidents, detectors in
    >= 20 orgs, pairs seen in >= 10 common orgs. Vectorized: counts by np.bincount, no per-group Python calls."""
    n_cells = len(cell_det)
    cnt = np.bincount(cell_code * 3 + y, minlength=n_cells * 3).reshape(n_cells, 3).astype(float)
    n = cnt.sum(axis=1)
    cell = pd.DataFrame({"det": cell_det, "OrgId": cell_org, "n": n,
                         "bp": cnt[:, 0] / n, "fp": cnt[:, 1] / n, "tp": cnt[:, 2] / n})
    cell = cell[cell["n"] >= 5]
    wide = cell["det"].value_counts()
    cw = cell[cell["det"].isin(wide[wide >= 20].index)].copy()
    cw["maj_tp"] = (cw["tp"] > cw["fp"]) & (cw["tp"] > cw["bp"])
    cw["maj_fp"] = (cw["fp"] > cw["tp"]) & (cw["fp"] > cw["bp"])
    g = cw.groupby("det")[["maj_tp", "maj_fp"]].any()
    flip = g["maj_tp"] & g["maj_fp"]
    a = cw[["OrgId", "det", "tp"]]
    pairs = a.merge(a, on="OrgId", suffixes=("_a", "_b"))
    pairs = pairs[(pairs["det_a"] < pairs["det_b"]) & (pairs["tp_a"] != pairs["tp_b"])]
    pg = pairs.assign(h=pairs["tp_a"] > pairs["tp_b"]).groupby(["det_a", "det_b"])["h"].agg(["size", "mean"])
    pg = pg[pg["size"] >= 10]
    agree = np.maximum(pg["mean"], 1 - pg["mean"])
    return int(flip.sum()), int(len(flip)), float(agree.mean()), float((agree >= 0.8).mean()), int(len(pg))


def main():
    start = time.time()
    con = duckdb.connect(str(DB_PATH), read_only=True)
    con.execute("SET threads = 16")
    print("building incident table ...", flush=True)
    inc = build_incident_table(con)
    tr = inc[inc["split"] == "train"].reset_index(drop=True)
    te = inc[inc["split"] == "test"].reset_index(drop=True)

    print("\n[1] sizes and class shares (train)")
    put("train_incidents_labeled", len(tr))
    put("test_incidents", len(te))
    put("train_class_shares", tr["y"].value_counts(normalize=True).reindex(CLASSES).round(4).to_dict())
    put("orgs", {"train": int(tr["OrgId"].nunique()), "test": int(te["OrgId"].nunique()),
                 "test_orgs_not_in_train": int((~te["OrgId"].drop_duplicates().isin(tr["OrgId"])).sum())})

    print("\n[2] alert memory a SOC could have (train incidents starting on/after the cut, label-free test shares)")
    con.execute("""CREATE TEMP TABLE tr_alert AS SELECT DISTINCT OrgId, AlertId, IncidentId FROM train_clean""")
    con.execute("""CREATE TEMP TABLE alert_t0 AS SELECT r.OrgId, r.AlertId, r.IncidentId, i.t0
                   FROM tr_alert r JOIN inc i ON i.split = 'train' AND i.OrgId = r.OrgId AND i.IncidentId = r.IncidentId""")
    n_late = con.execute(f"SELECT count(*) FROM inc WHERE split = 'train' AND t0 >= '{TEMPORAL_CUT}'").fetchall()[0][0]
    out = {"late_incidents": n_late}
    for name, cond in [("any_other", "TRUE"), ("same_t0", "e.t0 = l.t0"), ("any_earlier", "e.t0 < l.t0"),
                       ("earlier_by_3h", "e.t0 <= l.t0 - INTERVAL 3 HOUR"),
                       ("earlier_by_1d", "e.t0 <= l.t0 - INTERVAL 1 DAY"), ("before_cut", f"e.t0 < '{TEMPORAL_CUT}'")]:
        n = con.execute(f"""SELECT count(DISTINCT (l.OrgId, l.IncidentId))
            FROM (SELECT * FROM alert_t0 WHERE t0 >= '{TEMPORAL_CUT}') l JOIN alert_t0 e
            ON e.OrgId = l.OrgId AND e.AlertId = l.AlertId AND e.IncidentId <> l.IncidentId AND {cond}""").fetchall()[0][0]
        out[name] = {"n": n, "share": round(n / n_late, 4)}
    put("train_late_sharing_alert", out, "compare: test incidents sharing an alert with train-proper, splits.json")
    noise = con.execute("""WITH a AS (SELECT OrgId, AlertId, min(Timestamp) t FROM train_clean GROUP BY 1, 2),
                                b AS (SELECT OrgId, AlertId, min(Timestamp) t FROM test_clean GROUP BY 1, 2)
                           SELECT count(*), stddev_samp(epoch(a.t) - epoch(b.t)), median(abs(epoch(a.t) - epoch(b.t)))
                           FROM a JOIN b USING (OrgId, AlertId)""").fetchall()[0]
    put("timestamp_noise", {"alerts_in_both_splits": noise[0], "sd_seconds": round(noise[1]), "median_abs_seconds": round(noise[2])})

    print("\n[3] label consistency (train)")
    put("disagreement_org_signature", group_disagreement(tr, ["OrgId", "sig"]))
    put("disagreement_exact_duplicates", group_disagreement(tr, ["OrgId", "content_hash"]),
        "floor of label consistency for identical evidence, not a label-noise estimate")

    print("\n[4] detectors across organizations (single-detector train incidents) vs permutation null")
    single = tr[tr["n_det"] == 1]
    det = single["sig"].astype(int).to_numpy()
    org = single["OrgId"].to_numpy()
    y = single["y"].map({c: i for i, c in enumerate(CLASSES)}).to_numpy()
    cell_code, cells = pd.factorize(pd.MultiIndex.from_arrays([det, org]))
    cell_det, cell_org = cells.get_level_values(0).to_numpy(), cells.get_level_values(1).to_numpy()
    obs = detector_habits(det, org, y, cell_code, cell_det, cell_org)
    rng = np.random.default_rng(SEED)
    null_flip, null_agree = [], []
    for _ in range(N_PERM):
        # null for flips: grades shuffled across orgs WITHIN each detector (keeps each detector's overall rate)
        null_flip.append(detector_habits(det, org, shuffle_within(y, det, rng), cell_code, cell_det, cell_org)[0])
        # null for order agreement: grades shuffled across detectors WITHIN each org (keeps each org's habit)
        null_agree.append(detector_habits(det, org, shuffle_within(y, org, rng), cell_code, cell_det, cell_org)[2])
    # permutation p-value: (1 + #null >= observed) / (1 + permutations)
    p_flip = (1 + sum(v >= obs[0] for v in null_flip)) / (1 + N_PERM)
    p_agree = (1 + sum(v >= obs[2] for v in null_agree)) / (1 + N_PERM)
    put("detector_majority_flip_TP_FP", {"flip": obs[0], "of": obs[1], "null_mean": round(float(np.mean(null_flip)), 1),
                                          "null_sd": round(float(np.std(null_flip)), 2), "null_max": int(np.max(null_flip)),
                                          "p_value": round(p_flip, 4), "permutations": N_PERM},
        "majority TP in one org and majority FP in another; null = grades shuffled across orgs within detector")
    put("detector_within_org_order_agreement",
        {"pairs": obs[4], "mean_agreement": round(obs[2], 4), "share_pairs_ge_0.8": round(obs[3], 4),
         "null_mean": round(float(np.mean(null_agree)), 4), "null_sd": round(float(np.std(null_agree)), 4),
         "null_max": round(float(np.max(null_agree)), 4), "p_value": round(p_agree, 4), "permutations": N_PERM},
        "mean over detector pairs of the share of orgs (running both, TP rates differing) that order the pair like the "
        "majority of those orgs; >= 0.5 by construction; null = grades shuffled across detectors within org")

    print("\n[5] organization purity (train, orgs with >= 20 incidents)")
    org_n = tr.groupby("OrgId").size()
    mix = tr.groupby("OrgId")["y"].value_counts(normalize=True).unstack(fill_value=0)
    big = org_n[org_n >= 20].index
    pur = mix.loc[big].max(axis=1)
    put("org_purity", {"orgs_ge20": int(len(big)), "share_orgs_ge95": round(float((pur >= .95).mean()), 4),
                       "incident_weighted": round(float(org_n[big][pur >= .95].sum() / org_n[big].sum()), 4),
                       "top10_share_of_incidents": round(float(org_n.nlargest(10).sum() / org_n.sum()), 4)})

    print("\n[6] expert queue (label-free): within-queue Spearman correlation with QueueRank")
    q = con.execute("SELECT OrgId, IncidentId, QueueRank FROM queue").df()
    tq = te.merge(q, on=["OrgId", "IncidentId"])
    res = {}
    for col in ["n_cat", "n_det"]:
        rs = [spearmanr(g["QueueRank"], g[col])[0] for _, g in tq.groupby("OrgId") if g[col].nunique() > 1]
        res[col] = {"mean_rho": round(float(np.nanmean(rs)), 3), "queues": len(rs)}
    put("queue_rank_spearman", res, "negative = earlier in the queue for larger values")

    con.close()
    RESULTS_DIR.mkdir(exist_ok=True)
    (RESULTS_DIR / "facts.json").write_text(json.dumps(facts, indent=2, default=str), encoding="utf-8")
    (RESULTS_DIR / "facts.txt").write_text("\n".join(f"{k}: {json.dumps(v, default=str)}" for k, v in facts.items()) + "\n",
                                           encoding="utf-8")
    print(f"\nwritten results/facts.json and facts.txt in {time.time() - start:.0f} s")


if __name__ == "__main__":
    main()
