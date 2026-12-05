"""Cleaning: raw evidence tables -> clean evidence tables, every step counted.

Usage (from the repository root, after python -m src.build_data):
    python -m src.clean

Steps (report section 5):
    1. drop unlabeled train incidents. They are the remediation slice: every row carries ActionGrouped,
       while labeled incidents almost never do, so they belong to another task and are not unlabeled
       examples of this one;
    2. drop exact duplicate rows inside an incident (identical in every column except the row Id),
       with the same rule in both splits; the row with the smallest Id is kept;
    3. placeholder ids -> NULL. Each anonymized entity column has one value that stands for "no such
       entity in this row" (e.g. DeviceId 98799 on 96% of rows). The placeholder is found on TRAIN as the
       most frequent value when it covers more than half of the rows; the same value is replaced in test.
       Features later turn the columns into "entity present" flags and counts of distinct real entities.
Incident-level duplicates (two incidents with the same evidence content) are kept: the official test has
them at the same rate as train, so they are part of the task as published; their cause is not known, and
duplicate-free and alert-disjoint test slices are reported separately.
Placeholder -> NULL is a storage step. A NULL on a row of another entity type means "not this entity"; a NULL
on a row of the entity's own type (a Machine row without DeviceId or OS, an Ip row without geo) means
"not resolved", which carries label signal; src/features.py counts those separately.

Outputs: tables train_clean, test_clean in data/processed/guide.duckdb (+ parquet), results/cleaning.json.
"""
import json
import time

import duckdb

from src.build_data import sql_path
from src.config import DB_PATH, PROCESSED_DIR, RESULTS_DIR, to_json

ENTITY_ID_COLS = (
    "DeviceId", "Sha256", "IpAddress", "Url", "AccountSid", "AccountUpn", "AccountObjectId", "AccountName",
    "DeviceName", "NetworkMessageId", "RegistryKey", "RegistryValueName", "RegistryValueData", "ApplicationId",
    "ApplicationName", "OAuthApplicationId", "FileName", "FolderPath", "ResourceIdName", "OSFamily", "OSVersion",
    "CountryCode", "State", "City",
)
PLACEHOLDER_MIN_SHARE = 0.5


def q(con, sql):
    return con.execute(sql).fetchall()


def counts(con, table):
    rows, inc = q(con, f"SELECT count(*), count(DISTINCT (OrgId, IncidentId)) FROM {table}")[0]
    return {"rows": rows, "incidents": inc}


def find_placeholders(con):
    out = {}
    for col in ENTITY_ID_COLS:
        value, share = q(con, f"""SELECT {col}, count(*) / (SELECT count(*) FROM tr1) FROM tr1
                                  GROUP BY 1 ORDER BY 2 DESC LIMIT 1""")[0]
        if share > PLACEHOLDER_MIN_SHARE:
            test_share = q(con, f"SELECT avg(({col} = {value})::INT) FROM test")[0][0]
            out[col] = {"value": int(value), "train_share": round(share, 4), "test_share": round(test_share, 4)}
    return out


def main():
    start = time.time()
    con = duckdb.connect(str(DB_PATH))
    con.execute("SET threads = 16")
    log = {"raw": {"train": counts(con, "train"), "test": counts(con, "test")}}

    # 1. unlabeled train incidents (label is constant inside an incident, checked in verify_data)
    con.execute("CREATE OR REPLACE TEMP TABLE tr1 AS SELECT * FROM train WHERE IncidentGrade IS NOT NULL")
    action = q(con, """SELECT IncidentGrade IS NULL, avg((ActionGrouped IS NOT NULL)::INT) FROM train GROUP BY 1 ORDER BY 1""")
    log["step1_drop_unlabeled"] = {"train_after": counts(con, "tr1"),
                                   "share_rows_with_ActionGrouped": {"labeled": round(action[0][1], 5),
                                                                     "unlabeled": round(action[1][1], 5)}}

    # 2. exact duplicate rows inside incidents
    nsteps = {}
    for split, src in [("train", "tr1"), ("test", "test")]:
        cols = [r[0] for r in q(con, f"DESCRIBE {src}") if r[0] != "Id"]
        part = ", ".join(cols)
        con.execute(f"""CREATE OR REPLACE TEMP TABLE {split}2 AS SELECT * FROM {src}
                        QUALIFY row_number() OVER (PARTITION BY {part} ORDER BY Id) = 1""")
        before = counts(con, src)
        after = counts(con, f"{split}2")
        affected = q(con, f"""WITH a AS (SELECT OrgId, IncidentId, count(*) n FROM {src} GROUP BY 1, 2),
                                   b AS (SELECT OrgId, IncidentId, count(*) n FROM {split}2 GROUP BY 1, 2)
                              SELECT count(*), max(a.n - b.n), sum(a.n - b.n),
                                     sum(a.n - b.n) FILTER (WHERE a.n - b.n >= 100)
                              FROM a JOIN b USING (OrgId, IncidentId) WHERE a.n > b.n""")[0]
        # does deduplication move the incident-size distribution? (mean / quantiles of rows per incident)
        dist = {}
        for name, t in [("before", src), ("after", f"{split}2")]:
            m, p50, p99, mx = q(con, f"""SELECT avg(n), quantile_cont(n, 0.5), quantile_cont(n, 0.99), max(n)
                                         FROM (SELECT count(*) n FROM {t} GROUP BY OrgId, IncidentId)""")[0]
            dist[name] = {"mean": round(m, 3), "median": p50, "p99": p99, "max": mx}
        nsteps[split] = {"rows_removed": before["rows"] - after["rows"], "incidents_affected": affected[0],
                         "max_removed_in_one_incident": affected[1],
                         "rows_removed_in_incidents_losing_100plus": affected[3],
                         "rows_per_incident": dist, "after": after}
    log["step2_drop_duplicate_rows"] = nsteps

    # 3. placeholders -> NULL
    ph = find_placeholders(con)
    log["step3_placeholders"] = ph
    for split in ("train", "test"):
        cols = [r[0] for r in q(con, f"DESCRIBE {split}2")]
        select = ", ".join(f"NULLIF({c}, {ph[c]['value']}) AS {c}" if c in ph else c for c in cols)
        con.execute(f"CREATE OR REPLACE TABLE {split}_clean AS SELECT {select} FROM {split}2 ORDER BY OrgId, IncidentId, Id")
        target = PROCESSED_DIR / f"{split}_clean.parquet"
        con.execute(f"COPY {split}_clean TO {sql_path(target)} (FORMAT parquet, COMPRESSION zstd)")
    log["clean"] = {"train": counts(con, "train_clean"), "test": counts(con, "test_clean")}
    con.close()

    RESULTS_DIR.mkdir(exist_ok=True)
    (RESULTS_DIR / "cleaning.json").write_text(to_json(log, indent=2, default=str), encoding="utf-8")
    print(to_json(log, indent=2, default=str))
    print(f"done in {time.time() - start:.0f} s")


if __name__ == "__main__":
    main()
