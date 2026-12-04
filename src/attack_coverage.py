"""Stage 4, (g): attack-level coverage of missed TPs (definition frozen in docs/stage4_attack_coverage_design.md).

Usage (from the repository root, after src.auto_close and the lifecycle steps; refuses modified src / tests / docs files):
    python -m src.attack_coverage

The quantity: a missed TP (auto-closed, never audited) is "linked to a handled TP (rare entity, +-w h)" if an analyst
handled another TP incident of the same organization, outside its alert component, sharing a rare entity value with it
within w hours. Shown next to a chance level (the same link for incidents the policy closed correctly). Descriptive
oracle readout; never a risk reduction and never subtracted from missed TPs. The lifecycle test readout re-derives the
registered run's per-incident closes (labels already read by that run; post-hoc, descriptive).

Output: results/attack_coverage.json.
"""
import json
import time

import duckdb
import numpy as np
import pandas as pd

from src.config import DB_PATH, PROCESSED_DIR, RESULTS_DIR
from src.memory import FAMILIES
from src.metrics import CLASSES

TP = CLASSES.index("TruePositive")
COLS = [c for cols in FAMILIES.values() for c in cols]
WINDOWS = [6, 24, 72]
PRIMARY_W = 24
RARE_MIN, RARE_SHARE = 20, 0.01
N_BOOT = 1000
PLACEBO_N = 10000
R0_N = 20000
ORG_85 = 85


# ---------------------------------------------------------------- core (pure, tested on synthetic tables)

def min_gaps(ents, inc, query):
    """Per query incident, the smallest time gap (hours) to a linked incident of each kind.
    ents: DataFrame(iid, org, col, val[, seen]) of RARE entity values of the evaluated set only (seen = the value occurs
    in train for that organization and column; missing = True); inc: DataFrame(iid, comp, first_h, last_h, tp, handled[,
    closed]) of the evaluated set; query: iids. gap(i, j) = max(0, first_j - last_i, first_i - last_j), so gap <= w <=>
    [first_i - w, last_i + w] overlaps [first_j, last_j].
    Returns DataFrame(iid, g_primary, g_primary_unclosed, g_primary_audited, g_primary_before, g_primary_after,
    g_primary_seen, g_sibling, g_handled_any, g_ceiling); NaN = no such neighbor. "primary" = non-sibling, TP, handled;
    unclosed / audited = how j was handled; before / after = j's first_seen before / not before i's; seen = the pair
    shares at least one value seen in train."""
    e = ents.copy()
    if "seen" not in e:
        e["seen"] = True
    i_ = inc.copy()
    if "closed" not in i_:
        i_["closed"] = ~i_["handled"]
    con = duckdb.connect()
    con.register("ents", e[["iid", "org", "col", "val", "seen"]].drop_duplicates())
    con.register("inc", i_[["iid", "comp", "first_h", "last_h", "tp", "handled", "closed"]])
    con.register("q", pd.DataFrame({"iid": np.asarray(query, dtype=np.int64)}))
    res = con.execute("""
        WITH qe AS (SELECT e.* FROM ents e JOIN q USING (iid)),
        pairs AS (
            SELECT qe.iid AS i, c.iid AS j, BOOL_OR(qe.seen) AS seen_any
            FROM qe JOIN ents c ON qe.org = c.org AND qe.col = c.col AND qe.val = c.val AND qe.iid <> c.iid
            GROUP BY qe.iid, c.iid),
        g AS (
            SELECT p.i, p.seen_any, ij.tp AS jtp, ij.handled AS jh, ij.closed AS jc, (ii.comp = ij.comp) AS sib,
                   (ij.first_h < ii.first_h) AS before,
                   GREATEST(0.0, ij.first_h - ii.last_h, ii.first_h - ij.last_h) AS gap
            FROM pairs p JOIN inc ii ON ii.iid = p.i JOIN inc ij ON ij.iid = p.j)
        SELECT i AS iid,
               MIN(gap) FILTER (WHERE NOT sib AND jtp AND jh) AS g_primary,
               MIN(gap) FILTER (WHERE NOT sib AND jtp AND jh AND NOT jc) AS g_primary_unclosed,
               MIN(gap) FILTER (WHERE NOT sib AND jtp AND jh AND jc) AS g_primary_audited,
               MIN(gap) FILTER (WHERE NOT sib AND jtp AND jh AND before) AS g_primary_before,
               MIN(gap) FILTER (WHERE NOT sib AND jtp AND jh AND NOT before) AS g_primary_after,
               MIN(gap) FILTER (WHERE NOT sib AND jtp AND jh AND seen_any) AS g_primary_seen,
               MIN(gap) FILTER (WHERE sib AND jtp AND jh) AS g_sibling,
               MIN(gap) FILTER (WHERE NOT sib AND jh) AS g_handled_any,
               MIN(gap) FILTER (WHERE NOT sib AND jtp) AS g_ceiling
        FROM g GROUP BY i""").df()
    return pd.DataFrame({"iid": np.asarray(query, dtype=np.int64)}).merge(res, on="iid", how="left")


def org_boot_share(hit, org, n_boot=N_BOOT, seed=0):
    """Organization-cluster bootstrap 95% interval of the share of hits."""
    df = pd.DataFrame({"o": org, "h": np.asarray(hit, float)}).groupby("o")["h"].agg(["sum", "size"])
    if len(df) == 0:
        return None
    rng = np.random.default_rng(seed)
    s, n = df["sum"].to_numpy(), df["size"].to_numpy()
    idx = rng.integers(0, len(df), size=(n_boot, len(df)))
    sh = s[idx].sum(1) / np.maximum(n[idx].sum(1), 1)
    return [round(float(x), 4) for x in np.percentile(sh, [2.5, 97.5])]


def _share(k, n):
    return round(float(k / n), 4) if n else None


def summarize(g, org, has_ent, has_rare, placebo=None, strata=None):
    """Readout of min_gaps over the query incidents (aligned arrays). placebo: min_gaps of the chance-level sample;
    strata: {name: organizations to drop} for the paired shares."""
    org = np.asarray(org)
    n = len(g)
    strata = {"without org 85": [ORG_85], **(strata or {})}
    out = {"missed_tps": int(n), "no_entity_value": int((~has_ent).sum()), "no_rare_value": int((~has_rare).sum()),
           "orgs": int(pd.Series(org).nunique()), "windows": {}}
    if n:
        top = pd.Series(org).value_counts()
        out["top_org"] = {"org": int(top.index[0]), "missed_tps": int(top.iloc[0])}
        out["org_ci_note"] = "org-cluster intervals are uninformative when one organization carries most missed TPs"
    for w in WINDOWS:
        link = (g["g_primary"] <= w).to_numpy()
        sib_only = ~link & (g["g_sibling"] <= w).to_numpy()
        seen_ok = (g["g_primary_seen"] <= w).to_numpy()
        r = {"linked_to_handled_tp": int(link.sum()), "linked_share": _share(link.sum(), n),
             "linked_share_org_ci": org_boot_share(link, org) if n else None,
             "orgs_with_linked_missed_tps": int(pd.Series(org[link]).nunique()),
             "linked_j_never_closed": int((g["g_primary_unclosed"] <= w).sum()),
             "linked_only_via_audited_j": int((link & ~(g["g_primary_unclosed"] <= w).to_numpy()).sum()),
             "linked_j_before_i": int((g["g_primary_before"] <= w).sum()),
             "linked_only_j_after_i": int((link & ~(g["g_primary_before"] <= w).to_numpy()).sum()),
             "linked_only_via_values_unseen_in_train": int((link & ~seen_ok).sum()),
             "sibling_only": int(sib_only.sum()), "sibling_only_share": _share(sib_only.sum(), n),
             "any_tp_handled_sibling": int((g["g_sibling"] <= w).sum()),
             "weak_handled_any_grade": int((g["g_handled_any"] <= w).sum()),
             "ceiling_tp_any_handling": int((g["g_ceiling"] <= w).sum())}
        for name, drop in strata.items():
            keep = ~np.isin(org, drop)
            r[name] = {"missed_tps": int(keep.sum()), "linked_to_handled_tp": int(link[keep].sum()),
                       "linked_share": _share(link[keep].sum(), keep.sum())}
        if placebo is not None:
            pl = (placebo["g_primary"] <= w).to_numpy()
            r["placebo_closed_non_tp"] = {"n": int(len(pl)), "linked_to_handled_tp": int(pl.sum()),
                                          "linked_share": _share(pl.sum(), len(pl))}
        out["windows"][str(w)] = r
    return out


# ---------------------------------------------------------------- data

def load_tables():
    """Incident frame (sp order: iid, split, org, y, comp, first_h, last_h) and entity values with train rarity and a
    seen-in-train flag."""
    sp = pd.read_parquet(PROCESSED_DIR / "splits.parquet")
    y = sp["y"].map({c: i for i, c in enumerate(CLASSES)}).fillna(-1).astype(int).to_numpy()
    con = duckdb.connect(str(DB_PATH), read_only=True)
    con.execute("SET threads = 8")
    t = con.execute("SELECT split, OrgId, IncidentId, first_seen, last_seen FROM incidents").df()
    inc = sp[["iid", "split", "OrgId", "IncidentId", "component_all"]].merge(t, on=["split", "OrgId", "IncidentId"],
                                                                            how="left")
    assert inc["first_seen"].notna().all() and (inc["iid"].to_numpy() == sp["iid"].to_numpy()).all()
    t0 = inc["first_seen"].min()
    inc = pd.DataFrame({"iid": inc["iid"].to_numpy(np.int64), "split": inc["split"].to_numpy(),
                        "org": inc["OrgId"].to_numpy(np.int64), "y": y, "comp": inc["component_all"].to_numpy(np.int64),
                        "first_h": (inc["first_seen"] - t0).dt.total_seconds().to_numpy() / 3600,
                        "last_h": (inc["last_seen"] - t0).dt.total_seconds().to_numpy() / 3600})
    con.register("keys", sp[["iid", "split", "OrgId", "IncidentId"]])
    parts = []
    for table, split in [("train_clean", "train"), ("test_clean", "test")]:
        sel = " UNION ALL ".join(
            f"SELECT OrgId, IncidentId, '{c}' AS col, CAST({c} AS VARCHAR) AS val FROM {table} WHERE {c} IS NOT NULL"
            for c in COLS)
        parts.append(con.execute(f"""
            SELECT DISTINCT k.iid, e.OrgId AS org, e.col, e.val
            FROM ({sel}) e JOIN keys k ON k.split = '{split}' AND k.OrgId = e.OrgId AND k.IncidentId = e.IncidentId
            """).df())
    ents = pd.concat(parts, ignore_index=True)
    ents["iid"] = ents["iid"].astype(np.int64)
    is_train = ents["iid"].isin(inc.loc[inc["split"] == "train", "iid"])
    seen = ents.loc[is_train, ["org", "col", "val"]].drop_duplicates().assign(seen=True)
    # rarity on train only: distinct NON-TP train incidents per (org, col, val) vs max(20, 1% of the org's non-TP)
    tr = inc[(inc["split"] == "train") & (inc["y"] >= 0) & (inc["y"] != TP)]
    n_org = tr.groupby("org").size()
    e_tr = ents[ents["iid"].isin(tr["iid"])]
    df_ = e_tr.groupby(["org", "col", "val"])["iid"].nunique().rename("n_benign").reset_index()
    df_["cap"] = np.maximum(RARE_MIN, RARE_SHARE * df_["org"].map(n_org).fillna(0).to_numpy())
    common = df_[df_["n_benign"] > df_["cap"]][["org", "col", "val"]].assign(common=True)
    ents = ents.merge(common, on=["org", "col", "val"], how="left").merge(seen, on=["org", "col", "val"], how="left")
    ents["rare"] = ents["common"].isna()
    ents["seen"] = ents["seen"].fillna(False).astype(bool)
    return inc, ents.drop(columns="common")


def sample(ids, n, seed=0):
    ids = np.asarray(ids)
    return ids if len(ids) <= n else np.sort(np.random.default_rng(seed).choice(ids, n, replace=False))


def readout(inc, ents, E, closed, audited, label, strata=None):
    """Coverage of the missed TPs of one policy on evaluated set E (bool arrays over inc rows), with the placebo."""
    sub = inc[E].assign(tp=lambda d: d["y"] == TP, closed=closed[E], handled=(~closed | audited)[E])
    missed = sub[sub["tp"] & ~sub["handled"]]
    e = ents[ents["iid"].isin(sub["iid"])]
    er = e[e["rare"]]
    g = min_gaps(er, sub, missed["iid"].to_numpy())
    pl_ids = sample(sub.loc[(sub["y"] >= 0) & ~sub["tp"] & sub["closed"] & ~sub["handled"], "iid"], PLACEBO_N)
    pl = min_gaps(er, sub, pl_ids)
    has_ent = missed["iid"].isin(e["iid"]).to_numpy()
    has_rare = missed["iid"].isin(er["iid"]).to_numpy()
    out = summarize(g, missed["org"].to_numpy(), has_ent, has_rare, pl, strata)
    out["label"] = label
    out["evaluated_incidents"] = int(E.sum())
    return out, g.assign(org=missed["org"].to_numpy())


# ---------------------------------------------------------------- policies

def stage3_policy(inc):
    """Registered stage-3 policy 'ltt model blind' on the official test: closed = P(TP) <= certified threshold."""
    from src.auto_close import official_scores
    sp = pd.read_parquet(PROCESSED_DIR / "splits.parquet")
    test = np.flatnonzero((sp["split"] == "test").to_numpy())
    score = official_scores(sp)[("model", "blind")][1]
    reg = json.loads((RESULTS_DIR / "auto_close.json").read_text(encoding="utf-8"))
    out = {}
    for a in ["0.001", "0.005", "0.01"]:
        lam = reg["thresholds"]["official"]["ltt model blind"][a]["threshold"]
        closed = np.zeros(len(inc), bool)
        closed[test[score <= lam]] = True
        ref = reg["official_test"]["ltt model blind"][a]
        E = np.zeros(len(inc), bool)
        E[test] = True
        E &= inc["y"].to_numpy() >= 0
        tpc = int((closed & E & (inc["y"].to_numpy() == TP)).sum())
        assert int(closed[E].sum()) == ref["closed"] and tpc == ref["tp_closed"], (a, int(closed[E].sum()), tpc)
        out[a] = (E, closed)
    return out


ARM_NAMES = {"iteration 1": "betting closed eps0 m0 (iteration 1)", "selected": "betting closed eps5 m1 law (selected)"}


def lifecycle_policies(mode):
    """Per-incident closes / audits of iteration 1 (closed loop) and the selected monitor on the development ("train")
    or official test ("test") streams, by the registered run's code path (seed 0); only these four runs.
    Returns {alpha: {arm: (E, closed, audited, org table)}}."""
    import types
    from src import lifecycle as L
    from src.few_labels import Data
    D = Data()
    folds_dev = [types.SimpleNamespace(f=k) for k in range(5)]
    opn_dev = {F.f: np.load(L.OUT_DIR / f"open_fold{F.f}.npz") for F in folds_dev}
    folds = L.test_folds(D, False, mode)
    opn = {}
    for F in folds:
        allpos = np.arange(len(F.rows))
        opn[F.f] = L.chain_scores(F, L.within_counts(F, np.ones(len(F.rows), bool), allpos), allpos).astype(float)
    R = L.Rows(folds)
    iid = D.sp["iid"].to_numpy()[np.concatenate([F.rows for F in folds])]
    out = {}
    for a in L.ALPHAS:
        c = L.C_BET[a]
        grids, glob = L.fold_grids(folds_dev, opn_dev, a)
        arms = {"iteration 1": dict(eps=0.0, off_bets=None, scope_m=0),
                "selected": dict(eps=0.05, off_bets=L.law_grid(a), scope_m=1)}
        out[a] = {}
        for name, kw in arms.items():
            res = [L.simulate(F, opn[F.f], grids[F.f], a, "betting", kw["eps"], "closed", 0, c, glob[F.f],
                              off_bets=kw["off_bets"], scope_m=kw["scope_m"]) for F in folds]
            run = {k: np.concatenate([v[k] for v in res]) for k in ["closed", "audited", "p"]}
            recs = pd.concat([v["orgs"].assign(fold=F.f) for F, v in zip(folds, res)])
            t = L.org_table(R, run, recs, kw["eps"])
            E = np.zeros(len(D.sp), bool)
            closed = np.zeros(len(D.sp), bool)
            audited = np.zeros(len(D.sp), bool)
            E[iid] = True
            closed[iid] = run["closed"]
            audited[iid] = run["audited"]
            out[a][name] = (E, closed, audited, t)
    return out


def _eq(x, y):
    return (pd.isna(x) and pd.isna(y)) or (not pd.isna(x) and not pd.isna(y) and float(x) == float(y))


def guard_dev(t, ref_arm):
    """Band totals and known-dev-event records equal results/lifecycle_c_devcheck.json (abort otherwise)."""
    from src import lifecycle as L
    for lo, hi in L.C_BANDS:
        key = f"n {lo}+" if hi == 10 ** 9 else f"n {lo}-{hi - 1}"
        b = t[(t["n"] >= lo) & (t["n"] < hi)]
        ref = ref_arm["bands"][key]
        mine = {"missed_tps": int(b["tp_hidden"].sum()), "switched_on": int(b["on"].sum()),
                "closed_share": round(float(b["closed"].sum() / max(b["n"].sum(), 1)), 4),
                "switched_off": int(b["off_day"].notna().sum())}
        for k, v in mine.items():
            assert v == ref[k], ("dev guard", key, k, v, ref[k])
    rec = t.set_index("org")
    for r in ref_arm["known_dev_events"]:
        for k in ["on_day", "off_day", "closed", "tpc", "tp_hidden"]:
            assert _eq(rec.loc[r["org"], k], r[k]), ("dev guard known events", r["org"], k)


def guard_test(t, ref):
    """Per organization closed, tpc, tp_hidden, audited, on_day, off_day equal results/lifecycle_test_orgs.csv.gz."""
    r = ref.set_index("org").sort_index()
    m = t.set_index("org").reindex(r.index)
    for k in ["closed", "tpc", "tp_hidden", "audited", "on_day", "off_day"]:
        a, b = m[k].to_numpy(float), r[k].to_numpy(float)
        ok = (np.isnan(a) & np.isnan(b)) | (a == b)
        assert ok.all(), ("test guard", k, int((~ok).sum()))


def code_state():
    """(git head, modified tracked CODE / design files). Result files are ignored: in a run_all rerun the earlier steps
    rewrite tracked results/ before this step, which must not stop it; the guard is about the code and the design."""
    from src import lifecycle as L
    head, dirty = L.git_state()
    return head, [l for l in dirty if l.split()[-1].startswith(("src/", "tests/", "docs/"))]


def main():
    from src import lifecycle as L
    t0 = time.time()
    head, dirty = code_state()
    assert head and not dirty, f"commit first; tracked files modified: {dirty}"
    inc, ents = load_tables()
    print("tables", f"{time.time() - t0:.0f} s", flush=True)
    out = {"design": "docs/stage4_attack_coverage_design.md", "git_head": head, "windows_h": WINDOWS,
           "primary_w": PRIMARY_W, "quantity": "linked to a handled TP (rare entity, +-w h); oracle, descriptive",
           "rarity": f"<= max({RARE_MIN}, {RARE_SHARE:.0%} of the org's non-TP train incidents) non-TP train incidents",
           "entity_values": {"rows": int(len(ents)), "rare_share": round(float(ents["rare"].mean()), 4)},
           "test_disclosure": "lifecycle test closes re-derived post hoc (labels already read by the registered run); "
                              "descriptive, not a new test"}
    known = {"without the nine known dev-event orgs": list(L.KNOWN_DEV_EVENTS)}
    # R1: stage 3 registered policy on the official test
    out["R1"] = {}
    for a, (E, closed) in stage3_policy(inc).items():
        out["R1"][a], _ = readout(inc, ents, E, closed, np.zeros(len(inc), bool), f"R1 ltt model blind alpha {a}",
                                  known)
    print("R1", f"{time.time() - t0:.0f} s", flush=True)
    # R2 (+ R0 on the development streams): guards first, then readouts
    ref_dev = json.loads((RESULTS_DIR / "lifecycle_c_devcheck.json").read_text(encoding="utf-8"))["alpha"]
    ref_test = pd.read_csv(RESULTS_DIR / "lifecycle_test_orgs.csv.gz")
    out["R2"] = {}
    for mode in ["train", "test"]:
        pol = lifecycle_policies(mode)
        for a, arms in pol.items():
            for arm, (E, closed, audited, t) in arms.items():
                if mode == "train":
                    guard_dev(t, ref_dev[str(a)]["primary pool"][ARM_NAMES[arm]])
                else:
                    guard_test(t, ref_test[(ref_test["arm"] == "primary pool") & (ref_test["alpha"] == a)
                                           & (ref_test["run"] == ARM_NAMES[arm])])
        print("R2 guards passed", mode, f"{time.time() - t0:.0f} s", flush=True)
        for a, arms in pol.items():
            for arm, (E, closed, audited, t) in arms.items():
                key = f"{'development' if mode == 'train' else 'test'} alpha {a} {arm}"
                res, g = readout(inc, ents, E, closed, audited, key, known)
                o85 = g[g["org"] == ORG_85]
                link85 = (o85["g_primary"] <= PRIMARY_W).to_numpy()
                res["org_85"] = {"missed_tps": int(len(o85)), "linked_24h": int(link85.sum()),
                                 "sibling_only_24h": int((~link85 & (o85["g_sibling"] <= PRIMARY_W).to_numpy()).sum())}
                out["R2"][key] = res
        if mode == "train":
            # R0: policy-free redundancy on the development streams (handled = True for all: primary = ceiling)
            E0 = next(iter(pol[L.ALPHAS[0]].values()))[0] & (inc["y"].to_numpy() >= 0)
            sub = inc[E0].assign(tp=lambda d: d["y"] == TP, handled=True)
            e0 = ents[ents["iid"].isin(sub["iid"]) & ents["rare"]]
            out["R0"] = {"label": "R0 development streams, policy-free (seeded samples)",
                         "evaluated_incidents": int(E0.sum()), "windows": {}}
            gs = {}
            for name, m in [("tp", sub["tp"]), ("non_tp", ~sub["tp"])]:
                ids = sample(sub.loc[m, "iid"], R0_N)
                gs[name] = (min_gaps(e0, sub, ids), inc.set_index("iid").loc[ids, "org"].to_numpy())
                out["R0"][f"{name}_sample"] = int(len(ids))
            for w in WINDOWS:
                r = {}
                for name, (g, org) in gs.items():
                    c = (g["g_ceiling"] <= w).to_numpy()
                    keep = org != ORG_85
                    r[name] = {"tp_neighbor_non_sibling": int(c.sum()), "share": _share(c.sum(), len(c)),
                               "share_org_ci": org_boot_share(c, org),
                               "share_without_org_85": _share(c[keep].sum(), keep.sum()),
                               "tp_sibling": int((g["g_sibling"] <= w).sum())}
                r["ratio_tp_over_non_tp"] = (round(r["tp"]["share"] / r["non_tp"]["share"], 3)
                                             if r["non_tp"]["share"] else None)
                out["R0"]["windows"][str(w)] = r
        print("R2", mode, f"{time.time() - t0:.0f} s", flush=True)
    out["seconds"] = round(time.time() - t0, 1)
    (RESULTS_DIR / "attack_coverage.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    print("written results/attack_coverage.json", flush=True)


def posthoc():
    """POST HOC (after the claim check of (g), not in the design note): (a) R0 ratio with the non-TP sample reweighted to
    the TP sample's organization mix; (b) the ceiling (any non-sibling TP neighbor) for TPs the stage-3 policy did NOT
    close vs the TPs it closed, same official-test E (is isolation a property of what the policy closes?); (c) org 85's
    alert chains and links on the development streams; (d) X1 without the entity / window condition: missed TPs of R1
    with any handled TP in the same alert component. Output: results/attack_coverage_posthoc.json."""
    from src import lifecycle as L
    head, dirty = code_state()
    assert head and not dirty, f"commit first; tracked files modified: {dirty}"
    inc, ents = load_tables()
    sp = pd.read_parquet(PROCESSED_DIR / "splits.parquet")
    y = inc["y"].to_numpy()
    E0 = (sp["split"] == "train").to_numpy() & ~sp["calib"].to_numpy() & (y >= 0)
    assert int(E0.sum()) == 636397                                   # = the development streams of R0 / R2
    out = {"note": "post hoc, after the (g) claim check; descriptive", "git_head": head}
    # (a) organization-reweighted R0
    sub = inc[E0].assign(tp=lambda d: d["y"] == TP, handled=True)
    e0 = ents[ents["iid"].isin(sub["iid"]) & ents["rare"]]
    gs = {}
    for name, m in [("tp", sub["tp"]), ("non_tp", ~sub["tp"])]:
        ids = sample(sub.loc[m, "iid"], R0_N)                        # same seeds as main(): same samples
        g = min_gaps(e0, sub, ids)
        gs[name] = g.assign(org=inc.set_index("iid").loc[ids, "org"].to_numpy())
    out["a_reweighted_R0"] = {}
    for w in WINDOWS:
        t = gs["tp"].assign(h=lambda d: d["g_ceiling"] <= w).groupby("org")["h"].agg(["mean", "size"])
        nt = gs["non_tp"].assign(h=lambda d: d["g_ceiling"] <= w).groupby("org")["h"].mean()
        both = t.index.intersection(nt.index)
        wts = t.loc[both, "size"]
        tp_sh = float((t.loc[both, "mean"] * wts).sum() / wts.sum())
        nt_sh = float((nt.loc[both] * wts).sum() / wts.sum())
        out["a_reweighted_R0"][str(w)] = {"orgs_in_both_samples": int(len(both)),
                                          "tp_samples_in_those_orgs": int(wts.sum()),
                                          "tp_share": round(tp_sh, 4), "non_tp_share_reweighted": round(nt_sh, 4),
                                          "ratio": round(tp_sh / nt_sh, 2) if nt_sh else None}
    # (b) stage 3, official test: ceiling for TPs not closed vs closed (same E, same policy)
    out["b_stage3_not_closed_vs_closed"] = {}
    for a, (E, closed) in stage3_policy(inc).items():
        s = inc[E].assign(tp=lambda d: d["y"] == TP, handled=True)
        er = ents[ents["iid"].isin(s["iid"]) & ents["rare"]]
        tpE = E & (y == TP)
        res = {}
        for name, m in [("tp_closed", tpE & closed), ("tp_not_closed", tpE & ~closed)]:
            ids = sample(inc.loc[m, "iid"], PLACEBO_N)
            g = min_gaps(er, s, ids)
            res[name] = {"n": int(len(ids)), "of": int(m.sum()),
                         **{f"ceiling_{w}h": round(float((g["g_ceiling"] <= w).mean()), 4) for w in WINDOWS},
                         **{f"tp_sibling_{w}h": round(float((g["g_sibling"] <= w).mean()), 4) for w in WINDOWS}}
        out["b_stage3_not_closed_vs_closed"][a] = res
    # (c) organization 85 on the development streams
    m85 = E0 & (inc["org"].to_numpy() == ORG_85)
    tp85 = m85 & (y == TP)
    comp = inc.loc[tp85, "comp"].value_counts()
    s85 = inc[m85].assign(tp=lambda d: d["y"] == TP, handled=True)
    e85 = ents[ents["iid"].isin(s85["iid"])]
    g85 = min_gaps(e85[e85["rare"]], s85, inc.loc[tp85, "iid"].to_numpy())
    tp_vals = e85[e85["iid"].isin(inc.loc[tp85, "iid"])]
    out["c_org_85_development"] = {
        "incidents": int(m85.sum()), "tps": int(tp85.sum()), "tp_alert_components": int(len(comp)),
        "largest_component_tps": int(comp.iloc[0]), "tps_with_rare_value": int(inc.loc[tp85, "iid"].isin(
            e85.loc[e85["rare"], "iid"]).sum()),
        "account_values_of_tps_rare_share": round(float(tp_vals[tp_vals["col"].str.startswith("Account")]["rare"]
                                                        .mean()), 4),
        **{f"non_sibling_tp_neighbor_{w}h": int((g85["g_ceiling"] <= w).sum()) for w in WINDOWS},
        **{f"tp_sibling_{w}h": int((g85["g_sibling"] <= w).sum()) for w in WINDOWS}}
    # (d) X1 without entity / window: R1 missed TPs with any handled TP in the same alert component
    out["d_R1_missed_with_handled_tp_in_component"] = {}
    for a, (E, closed) in stage3_policy(inc).items():
        tpE = E & (y == TP)
        handled_tp_comps = set(inc.loc[tpE & ~closed, "comp"])
        miss = inc[tpE & closed]
        k = int(miss["comp"].isin(handled_tp_comps).sum())
        out["d_R1_missed_with_handled_tp_in_component"][a] = {"missed": int(len(miss)), "with": k,
                                                              "share": _share(k, len(miss))}
    (RESULTS_DIR / "attack_coverage_posthoc.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(json.dumps(out, indent=1))


def cause():
    """POST HOC (user request after the (g) claim checks): closed vs not-closed TPs of the stage-3 policy (alpha 1%) and
    their cross-alert TP neighbors on the official test (descriptive; not a cause). All labeled test TPs, handled = True (ceiling = a non-sibling TP
    neighbor in test E sharing a rare value within w). (A) organization mix: closed vs not-closed inside the same
    organizations (not-closed reweighted to the closed TPs' organization counts), and by the organization's number of
    test TPs; (B) "train TP history" (a proxy for entity recurrence, NOT the model's memory features: train and test
    cover the same weeks and it includes the TP's own alert chain) = the TP shares a rare value with a labeled TRAIN TP incident of the same
    organization (any time; train is the model's reference set), share by group and the ceiling inside each history
    stratum, organization-matched; (C) the ceiling by decile of the model's P(TP) among TPs.
    Output: results/attack_coverage_cause.json."""
    from src.auto_close import official_scores
    head, dirty = code_state()
    assert head and not dirty, f"commit first; modified code files: {dirty}"
    inc, ents = load_tables()
    sp = pd.read_parquet(PROCESSED_DIR / "splits.parquet")
    y = inc["y"].to_numpy()
    E, closed = stage3_policy(inc)["0.01"]
    tpE = E & (y == TP)
    s = inc[E].assign(tp=lambda d: d["y"] == TP, handled=True)
    er = ents[ents["iid"].isin(s["iid"]) & ents["rare"]]
    q = inc.loc[tpE, "iid"].to_numpy()
    g = min_gaps(er, s, q).set_index("iid").loc[q]
    df = pd.DataFrame({"iid": q, "org": inc.loc[tpE, "org"].to_numpy(), "closed": closed[tpE]})
    for w in WINDOWS:
        df[f"c{w}"] = (g["g_ceiling"] <= w).to_numpy()
    # train TP history: a rare value shared with a labeled train TP incident of the same organization
    tr_tp = inc.loc[(inc["split"] == "train").to_numpy() & (y == TP), "iid"]
    vt = ents[ents["iid"].isin(tr_tp) & ents["rare"]][["org", "col", "val"]].drop_duplicates()
    qv = er[er["iid"].isin(q)].merge(vt, on=["org", "col", "val"])
    df["hist"] = df["iid"].isin(qv["iid"])
    test = np.flatnonzero((sp["split"] == "test").to_numpy())
    score = pd.Series(official_scores(sp)[("model", "blind")][1], index=test)
    df["score"] = score.loc[df["iid"].map(dict(zip(inc["iid"], np.arange(len(inc))))).to_numpy()].to_numpy()

    def matched(d, w):
        """Closed share vs not-closed share reweighted to the closed TPs' organization counts (orgs with both)."""
        c, n = d[d["closed"]], d[~d["closed"]]
        orgs = np.intersect1d(c["org"].unique(), n["org"].unique())
        if len(orgs) == 0:
            return None
        cw = c[c["org"].isin(orgs)].groupby("org").size()
        cs = c[c["org"].isin(orgs)].groupby("org")[f"c{w}"].mean()
        ns = n[n["org"].isin(orgs)].groupby("org")[f"c{w}"].mean()
        return {"orgs": int(len(orgs)), "closed_tps_in_them": int(cw.sum()), "of_closed": int(len(c)),
                "closed_share": round(float((cs * cw).sum() / cw.sum()), 4),
                "not_closed_share_reweighted": round(float((ns.loc[cw.index] * cw).sum() / cw.sum()), 4)}

    out = {"note": "post hoc, user request after the (g) claim checks; descriptive", "git_head": head,
           "tps": int(len(df)), "closed_tps": int(df["closed"].sum()),
           "raw": {str(w): {"closed": round(float(df.loc[df["closed"], f"c{w}"].mean()), 4),
                            "not_closed": round(float(df.loc[~df["closed"], f"c{w}"].mean()), 4)} for w in WINDOWS},
           "A_org_matched": {str(w): matched(df, w) for w in WINDOWS}}
    ntp = df.groupby("org").size()
    df["org_tps"] = df["org"].map(ntp)
    bins = [0, 10, 50, 200, 1000, 10 ** 9]
    labels = ["1-9", "10-49", "50-199", "200-999", "1000+"]
    df["dens"] = pd.cut(df["org_tps"], bins, right=False, labels=labels)
    out["A_by_org_test_tps"] = {
        b: {"closed_tps": int(x["closed"].sum()), "not_closed_tps": int((~x["closed"]).sum()),
            "closed_c24": round(float(x.loc[x["closed"], "c24"].mean()), 4) if x["closed"].any() else None,
            "not_closed_c24": round(float(x.loc[~x["closed"], "c24"].mean()), 4) if (~x["closed"]).any() else None}
        for b, x in df.groupby("dens", observed=True)}
    out["B_train_tp_history"] = {
        "share_closed": round(float(df.loc[df["closed"], "hist"].mean()), 4),
        "share_not_closed": round(float(df.loc[~df["closed"], "hist"].mean()), 4),
        "strata": {}}
    for h, x in df.groupby("hist"):
        out["B_train_tp_history"]["strata"]["with history" if h else "no history"] = {
            "closed_tps": int(x["closed"].sum()), "not_closed_tps": int((~x["closed"]).sum()),
            "closed_c24": round(float(x.loc[x["closed"], "c24"].mean()), 4) if x["closed"].any() else None,
            "not_closed_c24": round(float(x.loc[~x["closed"], "c24"].mean()), 4) if (~x["closed"]).any() else None,
            "org_matched_24h": matched(x, 24)}
    df["dec"] = pd.qcut(df["score"].rank(method="first"), 10, labels=False)
    out["C_by_score_decile"] = {
        int(k): {"score_min": round(float(x["score"].min()), 4), "score_max": round(float(x["score"].max()), 4),
                 "closed": int(x["closed"].sum()), "c24": round(float(x["c24"].mean()), 4),
                 "train_tp_history": round(float(x["hist"].mean()), 4)} for k, x in df.groupby("dec")}
    (RESULTS_DIR / "attack_coverage_cause.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    import sys
    if sys.argv[1:] == ["posthoc"]:
        posthoc()
    elif sys.argv[1:] == ["cause"]:
        cause()
    else:
        main()
