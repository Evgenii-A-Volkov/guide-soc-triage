"""Label-free incident features from the clean evidence tables.

Usage (from the repository root, after python -m src.clean):
    python -m src.features

Output: data/processed/features.parquet, one row per incident of both splits, plus
results/features_schema.json (feature groups and vocabularies).

Nothing here looks at labels, so the same code serves every protocol. Vocabularies (which detectors,
techniques and entity types get their own column) are fixed on train incidents by frequency only.
Label-based "memory" features live in src/memory.py, because they depend on the protocol's reference set.

Feature groups
    keys       split, OrgId, IncidentId, IncidentGrade (target, not a feature), Usage
    signature  sorted set of DetectorIds (string) - a categorical / lookup key
    size       evidence rows, alerts, detectors, alert titles, entity types, categories, techniques
    category   distinct alerts per MITRE category (20)
    technique  distinct alerts per base MITRE technique (T1078.004 -> T1078), frequent ones
    detector   indicator per frequent DetectorId
    entity     evidence rows per frequent EntityType; Impacted / Related rows
    distinct   distinct real entities per id column (placeholders are NULL after cleaning)
    unresolved rows of an entity type whose own id column is NULL (Machine without DeviceId / OS, Ip without
               geo, File without Sha256 ...): "the entity was seen but not resolved", unlike a NULL on a row
               of another type, which only means "not this entity"
    verdict    rows per LastVerdict / SuspicionLevel / AntispamDirection value; ThreatFamily, Roles, ResourceType rows
    unresolved_share  the same as a share of the type's rows (NaN if the incident has no rows of that type)
    size_24h   sizes counted only over the first 24 h after the first evidence: a control for the right-censoring at
               the end of data collection (June 17); still censored for incidents that start within 24 h of the end.
               The task itself is grading the incident at close, so whole-incident sizes stay the main block.
    time       weekend flag and span in calendar days. Timestamps carry ~3 h noise, so nothing finer than a day
               is used. The day itself (first_day, first_weekday) is kept as METADATA for splits, not as a feature.
Near-duplicate columns (|corr| >= 0.999 on a train sample) and constant columns are dropped by rule; the list of
model inputs is results/features_schema.json["model_features"].
"""
import json
import time

import duckdb
import numpy as np

from src.build_data import sql_path
from src.clean import ENTITY_ID_COLS
from src.config import DB_PATH, PROCESSED_DIR, RESULTS_DIR

KEY_COLS = ["split", "OrgId", "IncidentId", "IncidentGrade", "Usage"]
# Day identity is metadata, not a model input: some days are storms (June 13: 46.5% FP), so a model would learn
# "this day means FP", which a SOC cannot use on a new day, and post-cut days never occur before the temporal cut.
META_COLS = ["first_day", "first_weekday"]
MIN_INCIDENT_SHARE = 0.001     # a vocabulary item needs >= 0.1% of train incidents
MIN_DETECTOR_SHARE = 0.002     # detectors: >= 0.2% of train incidents
DAY0 = "2024-06-01"


def q(con, sql):
    return con.execute(sql).fetchall()


def safe(name):
    return "".join(ch if ch.isalnum() else "_" for ch in str(name))


def lit(v):
    """SQL literal for a vocabulary value."""
    return str(v) if isinstance(v, int) else "'" + str(v).replace("'", "''") + "'"


def vocabulary(con, expr, min_share, from_sql="train_clean"):
    """Values of expr present in >= min_share of train incidents, most frequent first."""
    n = q(con, "SELECT count(DISTINCT (OrgId, IncidentId)) FROM train_clean")[0][0]
    rows = q(con, f"""SELECT v, count(*) k FROM (SELECT DISTINCT OrgId, IncidentId, {expr} AS v FROM {from_sql})
                      WHERE v IS NOT NULL GROUP BY v HAVING count(*) >= {min_share * n} ORDER BY k DESC, v""")
    return [r[0] for r in rows]


def main():
    start = time.time()
    con = duckdb.connect(str(DB_PATH))
    con.execute("SET threads = 16")
    con.execute("""CREATE OR REPLACE TEMP VIEW ev AS
        SELECT 'train' AS split, * , NULL::VARCHAR AS Usage FROM train_clean
        UNION ALL BY NAME SELECT 'test' AS split, * FROM test_clean""")
    # technique tokens, one row per (incident, alert, base technique)
    con.execute("""CREATE OR REPLACE TEMP TABLE tech AS
        SELECT DISTINCT split, OrgId, IncidentId, AlertId,
               split_part(trim(unnest(string_split(MitreTechniques, ';'))), '.', 1) AS t
        FROM ev WHERE MitreTechniques IS NOT NULL""")

    vocab = {
        "category": vocabulary(con, "Category", 0.0),
        "technique": vocabulary(con, "t", MIN_INCIDENT_SHARE, "(SELECT * FROM tech WHERE split = 'train')"),
        "detector": vocabulary(con, "DetectorId", MIN_DETECTOR_SHARE),
        "entity_type": vocabulary(con, "EntityType", MIN_INCIDENT_SHARE),
        "last_verdict": ["Malicious", "Suspicious", "NoThreatsFound"],
        "suspicion_level": ["Suspicious", "Incriminated"],
        "antispam": ["Inbound", "Intraorg", "Outbound"],
    }
    vocab["detector"] = [int(d) for d in vocab["detector"]]
    # "own-type" pairs: an id column is filled on >= 10% (but not all) rows of a frequent entity type in train.
    # A NULL there means the entity was not resolved (Machine without DeviceId / OS, Ip without geo, ...).
    types = ", ".join(lit(v) for v in vocab["entity_type"])
    fill = ", ".join(f"avg(({c} IS NOT NULL)::DOUBLE) AS {c}" for c in ENTITY_ID_COLS)
    shares = con.execute(f"SELECT EntityType, {fill} FROM train_clean WHERE EntityType IN ({types}) "
                         "GROUP BY 1 ORDER BY 1").df()
    vocab["unresolved"] = [[r.EntityType, c] for r in shares.itertuples() for c in ENTITY_ID_COLS
                           if 0.10 <= getattr(r, c) <= 0.99]
    print({k: len(v) for k, v in vocab.items()}, flush=True)

    parts = []
    parts += [f"count(*) FILTER (WHERE EntityType = {lit(t)} AND {c} IS NULL) AS unres_{safe(t)}_{c}"
              for t, c in vocab["unresolved"]]
    parts += [f"count(DISTINCT AlertId) FILTER (WHERE Category = {lit(v)}) AS cat_{safe(v)}" for v in vocab["category"]]
    parts += [f"max((DetectorId = {v})::INT) AS det_{v}" for v in vocab["detector"]]
    parts += [f"count(*) FILTER (WHERE EntityType = {lit(v)}) AS ent_{safe(v)}" for v in vocab["entity_type"]]
    parts += [f"count(DISTINCT {c}) AS nuniq_{c}" for c in ENTITY_ID_COLS]
    parts += [f"count(*) FILTER (WHERE LastVerdict = {lit(v)}) AS verdict_{v}" for v in vocab["last_verdict"]]
    parts += [f"count(*) FILTER (WHERE SuspicionLevel = {lit(v)}) AS susp_{v}" for v in vocab["suspicion_level"]]
    parts += [f"count(*) FILTER (WHERE AntispamDirection = {lit(v)}) AS antispam_{v}" for v in vocab["antispam"]]
    base = ",\n               ".join(parts)
    tech_parts = ",\n               ".join(
        f"count(DISTINCT AlertId) FILTER (WHERE t = {lit(v)}) AS tech_{safe(v)}" for v in vocab["technique"])

    con.execute(f"""CREATE OR REPLACE TEMP TABLE feat AS
        WITH inc AS (
            SELECT split, OrgId, IncidentId,
               any_value(IncidentGrade) AS IncidentGrade, any_value(Usage) AS Usage,
               string_agg(DISTINCT DetectorId::VARCHAR, ';' ORDER BY DetectorId::VARCHAR) AS signature,
               count(*) AS n_evidence, count(DISTINCT AlertId) AS n_alerts, count(DISTINCT DetectorId) AS n_detectors,
               count(DISTINCT AlertTitle) AS n_titles, count(DISTINCT EntityType) AS n_entity_types,
               count(DISTINCT Category) AS n_categories,
               count(*) FILTER (WHERE EvidenceRole = 'Impacted') AS n_impacted,
               count(*) FILTER (WHERE EvidenceRole = 'Related') AS n_related,
               count(*) FILTER (WHERE MitreTechniques IS NOT NULL) AS n_rows_with_mitre,
               count(*) FILTER (WHERE ThreatFamily IS NOT NULL) AS n_threat_family,
               count(DISTINCT ThreatFamily) AS nuniq_threat_family,
               count(*) FILTER (WHERE Roles IS NOT NULL) AS n_roles,
               count(*) FILTER (WHERE ResourceType IS NOT NULL) AS n_resource_type,
               date_diff('day', DATE '{DAY0}', min(Timestamp)::DATE) AS first_day,
               dayofweek(min(Timestamp)) AS first_weekday,
               (dayofweek(min(Timestamp)) IN (0, 6))::INT AS is_weekend,
               date_diff('day', min(Timestamp)::DATE, max(Timestamp)::DATE) AS span_days,
               {base}
            FROM ev GROUP BY split, OrgId, IncidentId),
        tk AS (
            SELECT split, OrgId, IncidentId, count(DISTINCT t) AS n_techniques,
               {tech_parts}
            FROM tech GROUP BY split, OrgId, IncidentId),
        t0 AS (SELECT split, OrgId, IncidentId, min(Timestamp) AS t0 FROM ev GROUP BY ALL),
        d1 AS (  -- what an analyst sees in the first 24 hours (data collection ends June 17: later evidence is censored)
            SELECT ev.split, ev.OrgId, ev.IncidentId,
               count(*) AS n_evidence_24h, count(DISTINCT ev.AlertId) AS n_alerts_24h,
               count(DISTINCT ev.DetectorId) AS n_detectors_24h, count(DISTINCT ev.EntityType) AS n_entity_types_24h
            FROM ev JOIN t0 USING (split, OrgId, IncidentId)
            WHERE ev.Timestamp <= t0.t0 + INTERVAL 24 HOUR GROUP BY ALL)
        SELECT inc.*, tk.* EXCLUDE (split, OrgId, IncidentId), d1.* EXCLUDE (split, OrgId, IncidentId)
        FROM inc LEFT JOIN tk USING (split, OrgId, IncidentId) LEFT JOIN d1 USING (split, OrgId, IncidentId)
        ORDER BY split DESC, OrgId, IncidentId""")
    # incidents without techniques: counts are 0, not missing
    cols = [r[0] for r in q(con, "DESCRIBE feat")]
    for c in cols:
        if c.startswith("tech_") or c == "n_techniques":
            con.execute(f"UPDATE feat SET {c} = 0 WHERE {c} IS NULL")
    df = con.execute("SELECT * FROM feat").df()
    con.close()

    # share of a type's rows left unresolved (a ratio, which trees approximate badly from two counts);
    # NaN when the incident has no rows of that type
    for t, c in vocab["unresolved"]:
        ent = df[f"ent_{safe(t)}"]
        df[f"unres_share_{safe(t)}_{c}"] = (df[f"unres_{safe(t)}_{c}"] / ent).where(ent > 0)
    # near-duplicate columns split importance between twins: drop the later one of any pair with |corr| >= 0.999
    # on a train sample (label-free; the rule, not a hand list, decides)
    num = [c for c in df.columns if c not in KEY_COLS + META_COLS + ["signature"]]
    sample = df.loc[df["split"] == "train", num].sample(200_000, random_state=0).astype("float32").fillna(-1)
    std = sample.std()
    corr = np.corrcoef(sample.loc[:, std > 0].to_numpy(), rowvar=False)
    names = list(std[std > 0].index)
    dropped = {}
    for i in range(len(names)):
        if names[i] in dropped:
            continue
        for j in range(i + 1, len(names)):
            if names[j] not in dropped and abs(corr[i, j]) >= 0.999:
                dropped[names[j]] = names[i]
    constant = [c for c in num if std[c] == 0]
    df = df.drop(columns=list(dropped) + constant)
    target = PROCESSED_DIR / "features.parquet"
    df.to_parquet(target, index=False)
    cols = list(df.columns)
    n = df["split"].value_counts().sort_index().to_dict()

    groups = {
        "keys": KEY_COLS, "metadata": META_COLS, "signature": ["signature"],
        "size": ["n_evidence", "n_alerts", "n_detectors", "n_titles", "n_entity_types", "n_categories",
                 "n_impacted", "n_related", "n_rows_with_mitre", "n_techniques"],
        "verdict": [c for c in ["n_threat_family", "nuniq_threat_family", "n_roles", "n_resource_type"] if c in cols]
                   + [c for c in cols if c.startswith(("verdict_", "susp_", "antispam_"))],
        "time": ["is_weekend", "span_days"],
        # alternative size block at triage time (first 24 h); compared with the full-incident sizes by ablation
        "size_24h": [c for c in ["n_evidence_24h", "n_alerts_24h", "n_detectors_24h", "n_entity_types_24h"] if c in cols],
    }
    for prefix, name in [("cat_", "category"), ("tech_", "technique"), ("det_", "detector"),
                         ("ent_", "entity"), ("nuniq_", "distinct"), ("unres_share_", "unresolved_share")]:
        groups[name] = [c for c in cols if c.startswith(prefix) and c not in groups["verdict"]]
    groups["unresolved"] = [c for c in cols if c.startswith("unres_") and not c.startswith("unres_share_")]
    schema = {"incidents": n, "n_columns": len(cols),
              "model_features": [c for g, v in groups.items() if g not in ("keys", "metadata", "signature") for c in v],
              "groups": groups, "dropped_near_duplicates": dropped, "dropped_constant": constant, "vocabularies": vocab}
    RESULTS_DIR.mkdir(exist_ok=True)
    (RESULTS_DIR / "features_schema.json").write_text(json.dumps(schema, indent=1, default=str), encoding="utf-8")
    print(f"features: {dict(n)}, {len(cols)} columns -> {target.name} in {time.time() - start:.0f} s")
    print({k: len(v) for k, v in groups.items()})


if __name__ == "__main__":
    main()
