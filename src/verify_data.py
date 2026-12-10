"""Check the data facts (docs/pipeline_steps.md, "Data facts") against the processed DuckDB store.

Usage (from the repository root, after `python -m src.build_data`):
    python -m src.verify_data

Every fact is a SQL query plus the expected value. The report goes to results/data_checks.txt;
the script exits with an error if any check fails.
"""
import sys

import duckdb

from src.config import DB_PATH, RESULTS_DIR

TRAIN_INC = "SELECT * FROM incidents WHERE split = 'train'"
TEST_INC = "SELECT * FROM incidents WHERE split = 'test'"

# (description, SQL returning one value, expected value, tolerance for floats)
CHECKS = [
    # Size and incident key
    ("train evidence rows", "SELECT count(*) FROM train", 9_516_837, 0),
    ("test evidence rows", "SELECT count(*) FROM test", 4_147_992, 0),
    ("train incidents (OrgId, IncidentId)", f"SELECT count(*) FROM ({TRAIN_INC})", 730_778, 0),
    ("test incidents (OrgId, IncidentId)", f"SELECT count(*) FROM ({TEST_INC})", 303_220, 0),
    ("IncidentId alone is not unique across orgs",
     "SELECT count(DISTINCT IncidentId) < count(*) FROM incidents WHERE split = 'train'", True, 0),
    # Train/test overlap
    ("incidents shared by train and test",
     f"SELECT count(*) FROM ({TRAIN_INC}) a JOIN ({TEST_INC}) b USING (OrgId, IncidentId)", 0, 0),
    ("test orgs", "SELECT count(DISTINCT OrgId) FROM test", 4_400, 0),
    ("test orgs also in train",
     "SELECT count(*) FROM (SELECT DISTINCT OrgId FROM test) JOIN (SELECT DISTINCT OrgId FROM train) USING (OrgId)",
     4_054, 0),
    ("share of test (OrgId, AlertId) pairs seen in train, %",
     """SELECT 100 * avg(CASE WHEN r.OrgId IS NULL THEN 0 ELSE 1 END)
        FROM (SELECT DISTINCT OrgId, AlertId FROM test) t
        LEFT JOIN (SELECT DISTINCT OrgId, AlertId FROM train) r USING (OrgId, AlertId)""", 40.0, 1.0),
    ("train alerts belonging to more than one incident",
     "SELECT count(*) FROM (SELECT OrgId, AlertId FROM train GROUP BY 1, 2 HAVING count(DISTINCT IncidentId) > 1)",
     295_643, 0),
    # Labels
    ("incidents with more than one IncidentGrade",
     """SELECT count(*) FROM (SELECT OrgId, IncidentId FROM train GROUP BY 1, 2 HAVING count(DISTINCT IncidentGrade) > 1
        UNION ALL SELECT OrgId, IncidentId FROM test GROUP BY 1, 2 HAVING count(DISTINCT IncidentGrade) > 1)""", 0, 0),
    ("unlabeled train incidents", f"SELECT count(*) FROM ({TRAIN_INC}) WHERE IncidentGrade IS NULL", 23_670, 0),
    ("unlabeled test incidents", f"SELECT count(*) FROM ({TEST_INC}) WHERE IncidentGrade IS NULL", 0, 0),
    # Class shares are among labeled rows / incidents (avg() skips the NULL labels)
    ("labeled train incidents BenignPositive, %",
     f"SELECT 100 * avg((IncidentGrade = 'BenignPositive')::INT) FROM ({TRAIN_INC})", 49.0, 0.05),
    ("labeled train incidents FalsePositive, %",
     f"SELECT 100 * avg((IncidentGrade = 'FalsePositive')::INT) FROM ({TRAIN_INC})", 30.4, 0.05),
    ("labeled train incidents TruePositive, %",
     f"SELECT 100 * avg((IncidentGrade = 'TruePositive')::INT) FROM ({TRAIN_INC})", 20.6, 0.05),
    ("labeled train evidence rows BenignPositive, %",
     "SELECT 100 * avg((IncidentGrade = 'BenignPositive')::INT) FROM train", 43.4, 0.05),
    ("labeled train evidence rows TruePositive, %",
     "SELECT 100 * avg((IncidentGrade = 'TruePositive')::INT) FROM train", 35.1, 0.05),
    # Duplicates and Kaggle leaderboard split
    ("duplicate train rows (all columns except Id)",
     "SELECT (SELECT count(*) FROM train) - (SELECT count(*) FROM (SELECT DISTINCT * EXCLUDE (Id) FROM train))",
     22_559, 0),
    ("duplicate test rows (all columns except Id)",
     "SELECT (SELECT count(*) FROM test) - (SELECT count(*) FROM (SELECT DISTINCT * EXCLUDE (Id) FROM test))",
     104, 0),
    ("test rows with Usage = Public, millions",
     "SELECT count(*) / 1e6 FROM test WHERE Usage = 'Public'", 2.92, 0.005),
    ("test incidents with more than one Usage value",
     "SELECT count(*) FROM (SELECT OrgId, IncidentId FROM test GROUP BY 1, 2 HAVING count(DISTINCT Usage) > 1)",
     0, 0),
    # Time
    ("first train timestamp (date)", "SELECT min(Timestamp)::DATE::VARCHAR FROM train", "2023-11-20", 0),
    ("last train timestamp (date)", "SELECT max(Timestamp)::DATE::VARCHAR FROM train", "2024-06-17", 0),
    ("train rows in June 2024, %",
     "SELECT 100 * avg((Timestamp >= '2024-06-01')::INT) FROM train", 91.0, 0.5),
    # Expert queue rankings
    ("queue rows", "SELECT count(*) FROM queue", 9_980, 0),
    ("queue orgs", "SELECT count(DISTINCT OrgId) FROM queue", 499, 0),
    ("orgs whose queue is not exactly 20 incidents",
     "SELECT count(*) FROM (SELECT OrgId FROM queue GROUP BY 1 HAVING count(*) <> 20)", 0, 0),
    ("QueueRank range", "SELECT min(QueueRank) || '-' || max(QueueRank) FROM queue", "1-20", 0),
    ("queue incidents found in test", f"SELECT count(*) FROM ({TEST_INC}) WHERE QueueRank IS NOT NULL", 9_980, 0),
    ("queue incidents found in train", f"SELECT count(*) FROM ({TRAIN_INC}) WHERE QueueRank IS NOT NULL", 0, 0),
    ("queue incidents BenignPositive",
     f"SELECT count(*) FROM ({TEST_INC}) WHERE QueueRank IS NOT NULL AND IncidentGrade = 'BenignPositive'", 5_486, 0),
    ("queue incidents FalsePositive",
     f"SELECT count(*) FROM ({TEST_INC}) WHERE QueueRank IS NOT NULL AND IncidentGrade = 'FalsePositive'", 2_279, 0),
    ("queue incidents TruePositive",
     f"SELECT count(*) FROM ({TEST_INC}) WHERE QueueRank IS NOT NULL AND IncidentGrade = 'TruePositive'", 2_215, 0),
]


def matches(value, expected, tolerance):
    if isinstance(expected, float):
        return value is not None and abs(float(value) - expected) <= tolerance
    return value == expected


def main():
    if not DB_PATH.exists():
        raise SystemExit(f"{DB_PATH} not found: run `python -m src.build_data` first.")
    con = duckdb.connect(str(DB_PATH), read_only=True)

    lines, failed = [], 0
    for description, sql, expected, tolerance in CHECKS:
        value = con.execute(sql).fetchone()[0]
        ok = matches(value, expected, tolerance)
        failed += not ok
        shown = f"{value:.2f}" if isinstance(value, float) else f"{value}"
        line = f"{'OK  ' if ok else 'FAIL'}  {description}: {shown} (expected {expected})"
        lines.append(line)
        print(line, flush=True)
    con.close()

    summary = f"{len(CHECKS) - failed}/{len(CHECKS)} checks passed"
    print(summary)
    RESULTS_DIR.mkdir(exist_ok=True)
    (RESULTS_DIR / "data_checks.txt").write_text("\n".join(lines + [summary]) + "\n", encoding="utf-8")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
