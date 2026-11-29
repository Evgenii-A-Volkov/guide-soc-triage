import sys, duckdb

con = duckdb.connect(sys.argv[1], read_only=True)
def q(sql):
    print(">>", " ".join(sql.split())[:110])
    print(con.sql(sql))

q("""SELECT count(*) test_org_alerts, count(t.k) in_train FROM (SELECT DISTINCT OrgId, AlertId FROM test) s
     LEFT JOIN (SELECT DISTINCT OrgId, AlertId, 1 k FROM train) t USING (OrgId, AlertId)""")
q("""SELECT count(*) alerts_multi_inc FROM (SELECT OrgId, AlertId FROM train GROUP BY 1,2 HAVING count(DISTINCT IncidentId) > 1)""")
q("""SELECT strftime(Timestamp, '%Y-%m') m, count(*) n FROM train GROUP BY 1 ORDER BY 1""")
q("""WITH g AS (SELECT OrgId, IncidentId, count(*) ev, count(DISTINCT AlertId) al,
       epoch(max(Timestamp)) - epoch(min(Timestamp)) dur, any_value(IncidentGrade) gr FROM train GROUP BY 1,2)
     SELECT gr, count(*) n, median(ev) med_ev, avg(ev) mean_ev, max(ev) max_ev, median(al) med_al, quantile_cont(dur/3600, 0.9) p90_dur_h
     FROM g GROUP BY 1 ORDER BY 2 DESC""")
q("""WITH o AS (SELECT OrgId, count(DISTINCT IncidentId) n FROM train GROUP BY 1)
     SELECT quantile_cont(n, [0.5, 0.9, 0.99]) q, max(n) mx, (SELECT sum(n) FROM (SELECT n FROM o ORDER BY n DESC LIMIT 10)) / sum(n) top10_share FROM o""")
q("""SELECT Category, count(DISTINCT (OrgId, IncidentId)) inc FROM train GROUP BY 1 ORDER BY 2 DESC LIMIT 25""")
q("""SELECT EntityType, count(*) n FROM train GROUP BY 1 ORDER BY 2 DESC LIMIT 12""")
q("""SELECT count(DISTINCT MitreTechniques) combos, avg(CASE WHEN MitreTechniques IS NULL THEN 1 ELSE 0 END) null_share,
     any_value(MitreTechniques) ex FROM train""")
cols = [c[0] for c in con.execute("DESCRIBE train").fetchall()]
miss = con.execute("SELECT " + ", ".join(f"round(100*avg(CASE WHEN \"{c}\" IS NULL THEN 1 ELSE 0 END),2)" for c in cols) + " FROM train").fetchone()
print("NULL % train:", {c: m for c, m in zip(cols, miss) if m > 0})
print("distinct / top value / top%:")
for c in cols:
    if c in ("Id", "Timestamp"):
        continue
    nd = con.execute(f"SELECT count(DISTINCT \"{c}\") FROM train").fetchone()[0]
    v, n = con.execute(f"SELECT \"{c}\", count(*) n FROM train GROUP BY 1 ORDER BY 2 DESC LIMIT 1").fetchone()
    print(f"  {c:20s} distinct={nd:>9,}  top={str(v)[:30]:30s} {100*n/9516837:5.1f}%")
q("DESCRIBE queue")
q("SELECT * FROM queue LIMIT 6")
q("SELECT Split, count(*) n, count(DISTINCT OrgId) orgs FROM queue GROUP BY 1")
q("""WITH k AS (SELECT DISTINCT OrgId, IncidentId FROM queue)
     SELECT count(*) q, count(t.OrgId) in_test, count(r.OrgId) in_train FROM k
     LEFT JOIN (SELECT DISTINCT OrgId, IncidentId FROM test) t USING (OrgId, IncidentId)
     LEFT JOIN (SELECT DISTINCT OrgId, IncidentId FROM train) r USING (OrgId, IncidentId)""")
q("""SELECT min(Rank), max(Rank), count(DISTINCT Rank) FROM queue""")
q("""WITH g AS (SELECT OrgId, IncidentId, any_value(IncidentGrade) gr FROM test GROUP BY 1,2)
     SELECT gr, count(*) n, avg(Rank) mean_rank FROM queue JOIN g USING (OrgId, IncidentId) GROUP BY 1""")
q("""SELECT OrgId, count(*) n FROM queue GROUP BY 1 ORDER BY 2 DESC LIMIT 3""")
