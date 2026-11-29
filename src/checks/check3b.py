import sys, duckdb

con = duckdb.connect(sys.argv[1], read_only=True)
def q(sql):
    print(">>", " ".join(sql.split())[:110])
    print(con.sql(sql))

q("""WITH k AS (SELECT DISTINCT OrgId, IncidentId FROM queue)
     SELECT count(*) q, count(t.OrgId) in_test, count(r.OrgId) in_train FROM k
     LEFT JOIN (SELECT DISTINCT OrgId, IncidentId FROM test) t USING (OrgId, IncidentId)
     LEFT JOIN (SELECT DISTINCT OrgId, IncidentId FROM train) r USING (OrgId, IncidentId)""")
q("SELECT min(QueueRank), max(QueueRank), count(DISTINCT QueueRank) FROM queue")
q("""WITH g AS (SELECT OrgId, IncidentId, any_value(IncidentGrade) gr FROM test GROUP BY 1,2)
     SELECT gr, count(*) n, avg(QueueRank) mean_rank FROM queue JOIN g USING (OrgId, IncidentId) GROUP BY 1""")
q("SELECT OrgId, count(*) n FROM queue GROUP BY 1 ORDER BY 2 DESC LIMIT 3")
q("""SELECT strftime(Timestamp, '%m-%d') d, count(*) n FROM train WHERE Timestamp >= '2024-05-25' GROUP BY 1 ORDER BY 1""")

q("SELECT count(*) n, count(DISTINCT OrgId) orgs, max(QueueRank) maxrank FROM queue")
q("SELECT n, count(*) orgs FROM (SELECT OrgId, count(*) n FROM queue GROUP BY 1) GROUP BY 1 ORDER BY 2 DESC LIMIT 5")

