"""Build the processed data store from the raw GUIDE CSVs.

Usage (from the repository root):
    python -m src.build_data

Outputs in data/processed/:
    guide.duckdb       tables train, test (evidence level), queue, incidents
    train.parquet, test.parquet, queue.parquet, incidents.parquet

The CSVs are read with an explicit schema, so the result does not depend on type sniffing.
No rows are dropped or changed here; cleaning decisions happen in later steps.
"""
import time

import duckdb

from src.config import DB_PATH, KAGGLE_DATASET, PROCESSED_DIR, RAW_DIR, RAW_FILES

# Column order as in the CSV header. All entity fields are anonymized integer ids.
# Timestamp is read as text ("2024-06-04T06:05:15.000Z", always UTC) and converted below.
EVIDENCE_SCHEMA = {
    "Id": "BIGINT", "OrgId": "BIGINT", "IncidentId": "BIGINT", "AlertId": "BIGINT",
    "Timestamp": "VARCHAR", "DetectorId": "BIGINT", "AlertTitle": "BIGINT",
    "Category": "VARCHAR", "MitreTechniques": "VARCHAR", "IncidentGrade": "VARCHAR",
    "ActionGrouped": "VARCHAR", "ActionGranular": "VARCHAR",
    "EntityType": "VARCHAR", "EvidenceRole": "VARCHAR",
    "DeviceId": "BIGINT", "Sha256": "BIGINT", "IpAddress": "BIGINT", "Url": "BIGINT",
    "AccountSid": "BIGINT", "AccountUpn": "BIGINT", "AccountObjectId": "BIGINT",
    "AccountName": "BIGINT", "DeviceName": "BIGINT", "NetworkMessageId": "BIGINT",
    "EmailClusterId": "DOUBLE", "RegistryKey": "BIGINT", "RegistryValueName": "BIGINT",
    "RegistryValueData": "BIGINT", "ApplicationId": "BIGINT", "ApplicationName": "BIGINT",
    "OAuthApplicationId": "BIGINT", "ThreatFamily": "VARCHAR", "FileName": "BIGINT",
    "FolderPath": "BIGINT", "ResourceIdName": "BIGINT", "ResourceType": "VARCHAR",
    "Roles": "VARCHAR", "OSFamily": "BIGINT", "OSVersion": "BIGINT",
    "AntispamDirection": "VARCHAR", "SuspicionLevel": "VARCHAR", "LastVerdict": "VARCHAR",
    "CountryCode": "BIGINT", "State": "BIGINT", "City": "BIGINT",
}
# The test file has one extra column: the Kaggle leaderboard part (Public / Private).
TEST_SCHEMA = {**EVIDENCE_SCHEMA, "Usage": "VARCHAR"}
QUEUE_SCHEMA = {"OrgId": "BIGINT", "IncidentId": "BIGINT", "QueueRank": "BIGINT"}

TABLES = ("train", "test", "queue", "incidents")


def sql_path(path):
    """Path as a quoted SQL string literal."""
    return "'" + path.as_posix().replace("'", "''") + "'"


def sql_struct(schema):
    """Python dict -> DuckDB struct literal for read_csv(columns=...)."""
    return "{" + ", ".join(f"'{name}': '{dtype}'" for name, dtype in schema.items()) + "}"


def check_raw_files():
    missing = [name for name in RAW_FILES.values() if not (RAW_DIR / name).exists()]
    if missing:
        raise SystemExit(
            f"Missing raw files in {RAW_DIR}: {', '.join(missing)}\n"
            f"Download the dataset from https://www.kaggle.com/datasets/{KAGGLE_DATASET}\n"
            f"and unzip the three CSVs into data/raw/ (see README)."
        )


def load_csv(con, table, schema):
    source = sql_path(RAW_DIR / RAW_FILES[table])
    select = "SELECT *"
    if "Timestamp" in schema:
        select = "SELECT * REPLACE (CAST(rtrim(Timestamp, 'Z') AS TIMESTAMP) AS Timestamp)"
    con.execute(f"""
        CREATE TABLE {table} AS
        {select}
        FROM read_csv({source}, header = true, auto_detect = false, columns = {sql_struct(schema)})
    """)


def build_incidents(con):
    """One row per incident, keyed by (OrgId, IncidentId): IncidentId alone repeats across orgs.

    Only the label and simple size/time descriptors; model features are built separately.
    """
    con.execute("""
        CREATE TABLE incidents AS
        WITH evidence AS (
            SELECT 'train' AS split, OrgId, IncidentId, AlertId, DetectorId, Timestamp,
                   IncidentGrade, NULL::VARCHAR AS Usage
            FROM train
            UNION ALL
            SELECT 'test', OrgId, IncidentId, AlertId, DetectorId, Timestamp, IncidentGrade, Usage
            FROM test
        )
        SELECT e.split, e.OrgId, e.IncidentId,
               any_value(e.IncidentGrade)   AS IncidentGrade,  -- constant inside an incident (verify_data)
               any_value(e.Usage)           AS Usage,          -- test only: Public / Private
               count(*)                     AS n_evidence,
               count(DISTINCT e.AlertId)    AS n_alerts,
               count(DISTINCT e.DetectorId) AS n_detectors,
               min(e.Timestamp)             AS first_seen,
               max(e.Timestamp)             AS last_seen,
               any_value(q.QueueRank)       AS QueueRank       -- expert queue rank, test subset only
        FROM evidence e
        LEFT JOIN queue q USING (OrgId, IncidentId)
        GROUP BY e.split, e.OrgId, e.IncidentId
        ORDER BY e.split DESC, e.OrgId, e.IncidentId
    """)


def main():
    check_raw_files()
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    DB_PATH.unlink(missing_ok=True)

    start = time.time()

    def log(message):
        print(f"[{time.time() - start:6.0f} s] {message}", flush=True)

    con = duckdb.connect(str(DB_PATH))
    load_csv(con, "train", EVIDENCE_SCHEMA)
    log("train loaded")
    load_csv(con, "test", TEST_SCHEMA)
    log("test loaded")
    load_csv(con, "queue", QUEUE_SCHEMA)
    build_incidents(con)
    log("queue and incidents built")

    for table in TABLES:
        target = PROCESSED_DIR / f"{table}.parquet"
        con.execute(f"COPY {table} TO {sql_path(target)} (FORMAT parquet, COMPRESSION zstd)")
        rows = con.execute(f"SELECT count(*) FROM {table}").fetchone()[0]
        log(f"{table}: {rows:,} rows -> {target.name} ({target.stat().st_size / 2**20:,.0f} MB)")
    con.close()
    log(f"done: {DB_PATH.name} ({DB_PATH.stat().st_size / 2**20:,.0f} MB)")


if __name__ == "__main__":
    main()
