import sys, time, duckdb

raw, db_path = sys.argv[1], sys.argv[2]
con = duckdb.connect(db_path)
t0 = time.time()
for name in ["Train", "Test"]:
    con.execute(f"""CREATE OR REPLACE TABLE {name.lower()} AS
        SELECT * FROM read_csv('{raw}/GUIDE_{name}.csv', header=true, sample_size=-1)""")
    print(name, "loaded", round(time.time() - t0), "s")
con.execute(f"CREATE OR REPLACE TABLE queue AS SELECT * FROM read_csv('{raw}/GUIDE_Test_Queue_Rankings.csv', header=true)")

def q(sql):
    print(">>", " ".join(sql.split())[:110])
    print(con.sql(sql))

print(con.sql("DESCRIBE train").fetchall())
print("test-only cols:", set(c[0] for c in con.sql("DESCRIBE test").fetchall()) - set(c[0] for c in con.sql("DESCRIBE train").fetchall()))
for t in ["train", "test"]:
    q(f"""SELECT count(*) rows, count(DISTINCT IncidentId) inc, count(DISTINCT (OrgId, IncidentId)) org_inc,
          count(DISTINCT AlertId) alerts, count(DISTINCT OrgId) orgs, count(DISTINCT DetectorId) det,
          min(Timestamp) tmin, max(Timestamp) tmax FROM {t}""")
    q(f"SELECT IncidentGrade, count(*) n, round(100*count(*)/sum(count(*)) over (),2) pct FROM {t} GROUP BY 1 ORDER BY 2 DESC")
    q(f"""WITH g AS (SELECT OrgId, IncidentId, count(DISTINCT IncidentGrade) k, any_value(IncidentGrade) gr FROM {t} GROUP BY 1,2)
          SELECT k, count(*) n FROM g GROUP BY 1 ORDER BY 1""")
    q(f"""WITH g AS (SELECT OrgId, IncidentId, mode(IncidentGrade) gr FROM {t} GROUP BY 1,2)
          SELECT gr, count(*) n, round(100*count(*)/sum(count(*)) over (),2) pct FROM g GROUP BY 1 ORDER BY 2 DESC""")
    q(f"SELECT (SELECT count(*) FROM {t}) - (SELECT count(*) FROM (SELECT DISTINCT * EXCLUDE (Id) FROM {t})) AS dup_rows_excl_id")
q("SELECT Usage, count(*) FROM test GROUP BY 1")
q("""SELECT count(*) test_org_inc, sum(CASE WHEN t.k IS NOT NULL THEN 1 ELSE 0 END) also_in_train
     FROM (SELECT DISTINCT OrgId, IncidentId FROM test) s
     LEFT JOIN (SELECT DISTINCT OrgId, IncidentId, 1 k FROM train) t USING (OrgId, IncidentId)""")
q("""SELECT count(*) test_inc_ids, count(t.IncidentId) id_also_in_train FROM (SELECT DISTINCT IncidentId FROM test) s
     LEFT JOIN (SELECT DISTINCT IncidentId FROM train) t USING (IncidentId)""")
q("""SELECT count(*) test_orgs, count(t.OrgId) in_train FROM (SELECT DISTINCT OrgId FROM test) s
     LEFT JOIN (SELECT DISTINCT OrgId FROM train) t USING (OrgId)""")
q("""SELECT count(*) test_alerts, count(t.AlertId) in_train FROM (SELECT DISTINCT AlertId FROM test) s
     LEFT JOIN (SELECT DISTINCT AlertId FROM train) t USING (AlertId)""")
# missingness
cols = [c[0] for c in con.sql("DESCRIBE train").fetchall()]
miss = con.sql("SELECT " + ", ".join(f"round(100*avg(CASE WHEN \"{c}\" IS NULL THEN 1 ELSE 0 END),2) AS \"{c}\"" for c in cols) + " FROM train").fetchone()
print("NULL % train:", {c: m for c, m in zip(cols, miss) if m > 0})
top = {}
for c in cols:
    r = con.sql(f"SELECT \"{c}\", count(*) n FROM train GROUP BY 1 ORDER BY 2 DESC LIMIT 1").fetchone()
    nd = con.sql(f"SELECT count(DISTINCT \"{c}\") FROM train").fetchone()[0]
    top[c] = (nd, r[0] if not isinstance(r[0], str) else r[0][:40], round(100 * r[1] / 9.5e6, 1))
print("distinct / top value / top% (approx):")
for c, v in top.items():
    print(f"  {c:20s} {v}")
q("SELECT * FROM queue LIMIT 8")
q("DESCRIBE queue")
q("SELECT count(*) n, count(DISTINCT OrgId) orgs, count(DISTINCT (OrgId, IncidentId)) inc FROM queue")
q("SELECT * FROM (SELECT Split, count(*) FROM queue GROUP BY 1)")
q("""SELECT count(*) q, count(t.k) matched FROM (SELECT DISTINCT OrgId, IncidentId FROM queue) s
     LEFT JOIN (SELECT DISTINCT OrgId, IncidentId, 1 k FROM test) t USING (OrgId, IncidentId)""")
print("total", round(time.time() - t0), "s")
