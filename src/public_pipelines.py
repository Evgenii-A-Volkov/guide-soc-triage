"""Two public GUIDE pipelines re-implemented and run on our folds (docs/stage5_public_pipelines_design.md, v2).

Usage (from the repository root, after src.memory_sets and src.models):
    python -m src.public_pipelines features   # label-free tables: Shrey incident aggregates, Baklizi row features
    python -m src.public_pipelines fidelity   # Shrey on its own temporal 70 / 15 / 15 split of the train file
    python -m src.public_pipelines official   # official CV, every arm
    python -m src.public_pipelines calib      # fit on train-proper, score the calibration slice (Baklizi reproduction)
    python -m src.public_pipelines org        # organization protocol, draws 0-2, key arms
    python -m src.public_pipelines cause      # organization draw 0: B2 without each identifier, B0 row-weighted
    python -m src.public_pipelines cause2     # post hoc (design section 9): four cause readouts
    -> results/public_pipelines.json, data/processed/public/

Shrey1418/soc-alert-triage (commit 1b924c2): incident aggregates + out-of-fold target encodings of the dominant
detector / title, LightGBM multiclass with early stopping. moh1984/soc-triage-audit (Baklizi et al., commit 2bf7925):
evidence-row LightGBM, binary TP vs rest, every feature but hour / rows-per-alert as top-255 categorical codes built
on a 1,000,000-row training sample, incident score = max over rows. Nothing of theirs is executed; the design note
lists every declared deviation.
"""
import json
import sys
import time

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

from src.config import PROCESSED_DIR, RESULTS_DIR, to_json
from src.metrics import CLASSES, K, log_loss, macro_f1, paired_bootstrap
from src.models import feature_columns, load_common

TP = CLASSES.index("TruePositive")
OUT = RESULTS_DIR / "public_pipelines.json"
PUB = PROCESSED_DIR / "public"
N_BOOT = 1000

# ---- Shrey (configs/base.yaml, aggregate.py)
S_ENTITY = ["DeviceId", "Sha256", "IpAddress", "Url", "AccountSid", "AccountUpn", "AccountObjectId", "AccountName",
            "DeviceName", "NetworkMessageId", "RegistryKey", "ApplicationId", "FileName", "FolderPath"]
S_CATS = ["Category", "EntityType", "EvidenceRole", "SuspicionLevel", "LastVerdict", "ResourceType", "OSFamily"]
S_TOP, S_MAX_DISTINCT, S_TE_M, S_SEED = 12, 50, 20, 42
S_PARAMS = dict(objective="multiclass", n_estimators=2000, learning_rate=0.05, num_leaves=63, min_child_samples=20,
                subsample=0.8, subsample_freq=1, colsample_bytree=0.8, random_state=S_SEED, n_jobs=16, verbose=-1)
S_ES_SHARE = 0.15

# ---- Baklizi (12_guide_audit.py, 13_guide_robust.py, 15_guide_v2.py)
B_CONTEXT = ["DetectorId", "AlertTitle", "Category", "MitreTechniques", "EntityType", "EvidenceRole", "ThreatFamily",
             "ResourceType", "Roles", "OSFamily", "OSVersion", "AntispamDirection", "SuspicionLevel", "LastVerdict",
             "CountryCode", "State", "City"]
B_ENTITY = ["DeviceId", "Sha256", "IpAddress", "Url", "AccountSid", "AccountUpn", "AccountObjectId", "AccountName",
            "DeviceName", "NetworkMessageId", "EmailClusterId", "RegistryKey", "RegistryValueName", "RegistryValueData",
            "ApplicationId", "ApplicationName", "OAuthApplicationId", "FileName", "FolderPath", "ResourceIdName"]
B_IDS = ["OrgId", "Id", "IncidentId", "AlertId"]
B_NUMERIC = ["hour", "n_rows_alert"]
B_SETS = {"content": B_CONTEXT + B_NUMERIC, "clean": B_CONTEXT + B_ENTITY + B_NUMERIC,
          "all": B_CONTEXT + B_ENTITY + B_IDS + B_NUMERIC}
B_SAMPLE, B_VOCAB, B_SEED = 1_000_000, 255, 0
B_PARAMS = dict(n_estimators=400, learning_rate=0.05, num_leaves=63, subsample=0.8, subsample_freq=1,
                colsample_bytree=0.8, max_cat_to_onehot=8, random_state=B_SEED, n_jobs=16, verbose=-1)
B_PRIOR_M = 10


# ---------------------------------------------------------------- tables (label-free)


def labeled_rows():
    """Raw train rows of labeled train-proper and calibration incidents, with the incident's sp row index."""
    sp, y, _ = load_common()
    lab = (sp["split"] == "train").to_numpy() & ((sp["fold_official"] >= 0) | sp["calib"]).to_numpy()
    key = pd.DataFrame({"OrgId": sp["OrgId"].to_numpy()[lab], "IncidentId": sp["IncidentId"].to_numpy()[lab],
                        "inc": np.flatnonzero(lab)})
    cols = sorted(set(["Id", "OrgId", "IncidentId", "AlertId", "Timestamp", "MitreTechniques"] + S_ENTITY + S_CATS
                      + B_CONTEXT + B_ENTITY + ["DetectorId", "AlertTitle"]))
    rows = pd.read_parquet(PROCESSED_DIR / "train.parquet", columns=cols)
    rows = rows.merge(key, on=["OrgId", "IncidentId"], how="inner")
    return sp, y, rows


def shrey_aggregate(rows):
    """Shrey's incident aggregates (aggregate.py, time_features.py) of evidence rows carrying an 'inc' key;
    category shares over the global top-12 values of these rows. Returns (incident table, top values)."""
    g = rows.groupby("inc", sort=True)
    inc = pd.DataFrame(index=g.size().index)
    inc["n_evidence_rows"] = g.size()
    for c, name in [("AlertId", "n_alerts"), ("DetectorId", "n_detectors"), ("AlertTitle", "n_alert_titles")]:
        inc[name] = g[c].nunique()
    for c in S_ENTITY:
        inc[f"n_distinct_{c}"] = g[c].nunique()
    m = rows[["inc", "MitreTechniques"]].dropna()
    m = m.assign(t=m["MitreTechniques"].str.split(";")).explode("t")
    inc["n_mitre_techniques"] = m.groupby("inc")["t"].nunique().reindex(inc.index).fillna(0)
    t = g["Timestamp"]
    start, end = t.min(), t.max()
    inc["duration_min"] = (end - start).dt.total_seconds() / 60
    inc["start_hour"] = start.dt.hour
    inc["start_dow"] = start.dt.dayofweek
    inc["start_is_weekend"] = (inc["start_dow"] >= 5).astype(int)
    inc["start_time"] = start
    cat_top = {}
    for c in S_CATS:
        vc = rows[c].value_counts()
        if len(vc) > S_MAX_DISTINCT:
            continue
        top = vc.index[:S_TOP].tolist()
        cat_top[c] = [str(v) for v in top]
        nn = g[c].count()
        for v in top:
            inc[f"share_{c}_{v}"] = ((rows[c] == v).groupby(rows["inc"]).sum() / nn).fillna(0)
    for c, name in [("AlertTitle", "dominant_alert_title"), ("DetectorId", "dominant_detector")]:
        cnt = rows.groupby(["inc", c]).size().rename("n").reset_index()
        cnt = cnt.sort_values(["inc", "n", c], ascending=[True, False, True]).drop_duplicates("inc")
        inc[name] = cnt.set_index("inc")[c]
    return inc, cat_top


def build_features():
    t0 = time.time()
    PUB.mkdir(exist_ok=True)
    sp, y, rows = labeled_rows()
    proper_or_cal = ((sp["fold_official"] >= 0) | sp["calib"]).to_numpy()
    f = sp["fold_official"].to_numpy()[np.unique(rows["inc"].to_numpy())]
    sizes = json.loads((RESULTS_DIR / "splits.json").read_text(encoding="utf-8"))["fold_official"]["sizes"]
    assert np.bincount(f[f >= 0]).tolist() == sizes, "row join does not reproduce the official fold sizes"
    assert len(np.unique(rows["inc"])) == int(proper_or_cal.sum()), "row join misses incidents"
    inc, cat_top = shrey_aggregate(rows)
    inc.reset_index().to_parquet(PUB / "shrey_incidents.parquet", index=False)
    # Baklizi row features (label-free): hour, rows per (OrgId, AlertId) over the labeled rows
    rows["hour"] = rows["Timestamp"].dt.hour
    rows["n_rows_alert"] = rows.groupby(["OrgId", "AlertId"])["Id"].transform("size")
    keep = ["inc"] + sorted(set(B_CONTEXT + B_ENTITY + B_IDS + B_NUMERIC))
    rows[keep].to_parquet(PUB / "baklizi_rows.parquet", index=False)
    (PUB / "meta.json").write_text(json.dumps({"shrey_category_top": cat_top, "rows": int(len(rows)),
                                               "incidents": int(len(inc))}, indent=1), encoding="utf-8")
    print("features", len(rows), "rows", len(inc), "incidents", round(time.time() - t0), "s")


# ---------------------------------------------------------------- Shrey


def target_encode(values_fit, y_fit, values_apply, m=S_TE_M, oof_seed=S_SEED):
    """Per-class smoothed target encoding: out of fold (StratifiedKFold 5) on the fit rows, the map of all fit rows
    applied to the other rows; unseen -> prior (encoders.py)."""
    def table(v, yy):
        prior = np.bincount(yy, minlength=K) / len(yy)
        df = pd.DataFrame({"v": v, "y": yy})
        cnt = pd.crosstab(df["v"], df["y"]).reindex(columns=range(K), fill_value=0)
        n = cnt.sum(1).to_numpy()[:, None]
        enc = (cnt.to_numpy() + m * prior) / (n + m)
        return pd.DataFrame(enc, index=cnt.index), prior

    def apply(tab, prior, v):
        out = tab.reindex(v).to_numpy(dtype=float, copy=True)
        out[np.isnan(out[:, 0])] = prior
        return out
    fit_enc = np.zeros((len(values_fit), K))
    for tr, te in StratifiedKFold(5, shuffle=True, random_state=oof_seed).split(values_fit, y_fit):
        tab, prior = table(values_fit[tr], y_fit[tr])
        fit_enc[te] = apply(tab, prior, values_fit[te])
    tab, prior = table(values_fit, y_fit)
    return fit_enc, apply(tab, prior, values_apply)


def shrey_matrix(inc, rows_idx, te_parts, extra=None):
    # Shrey's DROP_COLS (train.py:19): no identifiers; OrgId is in the table only for the S2 target encoding
    base = inc.loc[rows_idx].drop(columns=["inc", "start_time", "dominant_alert_title", "dominant_detector", "OrgId"],
                                  errors="ignore")
    X = base.to_numpy(dtype=np.float32)
    parts = [X] + [p.astype(np.float32) for p in te_parts]
    if extra is not None:
        parts.append(extra.astype(np.float32))
    return np.hstack(parts)


def shrey_fit_predict(inc, y_inc, train_idx, score_idx, arm, mem=None):
    """One Shrey fit: early-stopping part = latest 15% of the training incidents by start; target encodings fitted on
    the remaining 85%, applied unchanged to the early-stopping part and the scored incidents."""
    order = train_idx[np.argsort(inc.loc[train_idx, "start_time"].to_numpy(), kind="stable")]
    n_es = int(round(S_ES_SHARE * len(order)))
    fit, es = order[:len(order) - n_es], order[len(order) - n_es:]
    te_cols = {"S0": ["dominant_alert_title", "dominant_detector"], "S1": [], "S1m": [],
               "S2": ["dominant_alert_title", "dominant_detector", "OrgId"], "S3": ["dominant_alert_title", "dominant_detector"]}[arm]
    te_fit, te_es, te_sc = [], [], []
    for c in te_cols:
        vf = inc.loc[fit, c].to_numpy()
        f_enc, rest = target_encode(vf, y_inc[fit], np.concatenate([inc.loc[es, c].to_numpy(), inc.loc[score_idx, c].to_numpy()]))
        te_fit.append(f_enc)
        te_es.append(rest[:len(es)])
        te_sc.append(rest[len(es):])
    use_mem = arm in ("S3", "S1m")
    Xf = shrey_matrix(inc, fit, te_fit, mem.loc[fit].to_numpy() if use_mem else None)
    Xe = shrey_matrix(inc, es, te_es, mem.loc[es].to_numpy() if use_mem else None)
    Xs = shrey_matrix(inc, score_idx, te_sc, mem.loc[score_idx].to_numpy() if use_mem else None)
    model = lgb.LGBMClassifier(**S_PARAMS)
    model.fit(Xf, y_inc[fit], eval_set=[(Xe, y_inc[es])], callbacks=[lgb.early_stopping(50, verbose=False)])
    return model.predict_proba(Xs), int(model.best_iteration_ or S_PARAMS["n_estimators"])


def load_shrey():
    inc = pd.read_parquet(PUB / "shrey_incidents.parquet").set_index("inc", drop=False)
    sp, y, _ = load_common()
    inc["OrgId"] = sp["OrgId"].to_numpy()[inc.index]
    return sp, y, inc


# ---------------------------------------------------------------- Baklizi


def encode_rows(sample, apply_frames, cols):
    """Top-255 vocabulary of every column (NaN a value of its own) built on the sample; codes 0..254, rest 255."""
    out_s = pd.DataFrame(index=sample.index)
    outs = [pd.DataFrame(index=f.index) for f in apply_frames]
    for c in cols:
        if c in B_NUMERIC:
            out_s[c] = sample[c].to_numpy(np.float32)
            for o, f in zip(outs, apply_frames):
                o[c] = f[c].to_numpy(np.float32)
            continue
        s = sample[c].astype(object).where(sample[c].notna(), "NA")
        vocab = {v: i for i, v in enumerate(s.value_counts().index[:B_VOCAB])}
        out_s[c] = s.map(vocab).fillna(B_VOCAB).astype(np.int16)
        for o, f in zip(outs, apply_frames):
            o[c] = f[c].astype(object).where(f[c].notna(), "NA").map(vocab).fillna(B_VOCAB).astype(np.int16)
    return out_s, outs


def baklizi_fit_predict(R, y_row, train_mask, score_mask, cols, objective="binary", weights=None, mem_rows=None,
                        seed=B_SEED):
    rng = np.random.default_rng(seed)
    tr = np.flatnonzero(train_mask)
    samp = np.sort(rng.choice(tr, size=min(B_SAMPLE, len(tr)), replace=False))
    sc = np.flatnonzero(score_mask)
    Xs, (Xp,) = encode_rows(R.iloc[samp], [R.iloc[sc]], cols)
    cat = [c for c in cols if c not in B_NUMERIC]
    if mem_rows is not None:                        # (incident memory matrix, incident index of every row)
        mem_inc, r_inc = mem_rows
        ms, mp = mem_inc[r_inc[samp]], mem_inc[r_inc[sc]]
        Xs = pd.concat([Xs, pd.DataFrame(ms, index=Xs.index, columns=[f"m{j}" for j in range(ms.shape[1])])], axis=1)
        Xp = pd.concat([Xp, pd.DataFrame(mp, index=Xp.index, columns=[f"m{j}" for j in range(mp.shape[1])])], axis=1)
    params = dict(B_PARAMS, random_state=seed)
    if objective == "binary":
        model = lgb.LGBMClassifier(objective="binary", **params)
        model.fit(Xs, (y_row[samp] == TP).astype(int), categorical_feature=cat,
                  sample_weight=None if weights is None else weights[samp])
        return model.predict_proba(Xp)[:, 1]
    model = lgb.LGBMClassifier(objective="multiclass", **params)
    model.fit(Xs, y_row[samp], categorical_feature=cat)
    return model.predict_proba(Xp)


def load_baklizi():
    R = pd.read_parquet(PUB / "baklizi_rows.parquet")
    sp, y, _ = load_common()
    return sp, y, R, y[R["inc"].to_numpy()]


def incident_max(R_inc, score, n):
    out = np.full(n, np.nan)
    s = pd.Series(score).groupby(R_inc).max()
    out[s.index.to_numpy()] = s.to_numpy()
    return out


def incident_mean(R_inc, proba, n):
    out = np.full((n, K), np.nan)
    df = pd.DataFrame(proba).groupby(R_inc).mean()
    out[df.index.to_numpy()] = df.to_numpy()
    return out


def org_prior(R, y_row, train_mask, score_mask, n):
    """Row-weighted training TP rate per OrgId, (TP rows + 10 prior) / (rows + 10); unseen -> prior; max = constant."""
    tp = (y_row == TP).astype(float)
    prior = tp[train_mask].mean()
    g = pd.DataFrame({"o": R["OrgId"].to_numpy()[train_mask], "t": tp[train_mask]}).groupby("o")["t"].agg(["sum", "size"])
    rate = (g["sum"] + B_PRIOR_M * prior) / (g["size"] + B_PRIOR_M)
    sc = pd.Series(R["OrgId"].to_numpy()[score_mask]).map(rate).fillna(prior).to_numpy()
    return incident_max(R["inc"].to_numpy()[score_mask], sc, n)


# ---------------------------------------------------------------- protocol runner


def memory_table(protocol, k):
    if protocol == "official":
        return pd.read_parquet(PROCESSED_DIR / f"memory_nested{k}.parquet")
    seed = int(protocol.split("_s")[1]) if "_s" in protocol else 0
    suffix = "" if seed == 0 else f"_s{seed}"
    return pd.read_parquet(PROCESSED_DIR / f"memory_orgnested{k}{suffix}.parquet")


def mem_cols(mem, base_cols, proper):
    cols = [c for c in feature_columns("memory", base_cols, list(mem.columns)) if mem.loc[proper, c].notna().any()]
    return mem[cols]


def run_folds(protocol, fold_col, shrey_arms, baklizi_arms, rows_filter=None):
    """Out-of-fold incident predictions per arm on train-proper (fold codes 0..4)."""
    sp, y, inc = load_shrey()
    _, _, R, y_row = load_baklizi()
    base_cols = load_common()[2]
    fold = sp[fold_col].to_numpy()
    n = len(sp)
    proper = fold >= 0
    preds = {a: np.full((n, K), np.nan) for a in shrey_arms + [a for a in baklizi_arms if a.endswith("m")]}
    preds.update({a: np.full(n, np.nan) for a in baklizi_arms if not a.endswith("m")})
    meta = {}
    R_inc = R["inc"].to_numpy()
    r_fold = fold[R_inc]
    for k in range(5):
        t0 = time.time()
        tr_inc = np.flatnonzero(proper & (fold != k))
        te_inc = np.flatnonzero(fold == k)
        tr_inc, te_inc = tr_inc[np.isin(tr_inc, inc.index)], te_inc[np.isin(te_inc, inc.index)]
        mem = None
        if any(a in ("S3", "S1m", "B4", "B4m") for a in shrey_arms + baklizi_arms):
            mem = mem_cols(memory_table(protocol, k), base_cols, proper)
        for a in shrey_arms:
            p, it = shrey_fit_predict(inc, y, tr_inc, te_inc, a, mem)
            preds[a][te_inc] = p
            meta.setdefault(a, []).append({"fold": k, "trees": it})
        trm, tem = (r_fold >= 0) & (r_fold != k), r_fold == k
        for a in baklizi_arms:
            if a == "B3":
                preds[a][te_inc] = org_prior(R, y_row, trm, tem, n)[te_inc]
                continue
            cols = {"B0": B_SETS["content"], "B1": B_SETS["clean"], "B2": B_SETS["all"], "B4": B_SETS["content"],
                    "B0m": B_SETS["content"], "B4m": B_SETS["content"], "B0w": B_SETS["content"]}.get(a)
            if a.startswith("B2-"):
                cols = [c for c in B_SETS["all"] if c != a.split("-", 1)[1]]
            mrows = (mem.to_numpy(np.float32), R_inc) if a in ("B4", "B4m") else None
            w = None
            if a == "B0w":
                w = 1.0 / pd.Series(R_inc).map(pd.Series(R_inc).value_counts()).to_numpy()
            obj = "multiclass" if a.endswith("m") else "binary"
            sc = baklizi_fit_predict(R, y_row, trm, tem, cols, obj, w, mrows)
            if obj == "binary":
                preds[a][te_inc] = incident_max(R_inc[tem], sc, n)[te_inc]
            else:
                preds[a][te_inc] = incident_mean(R_inc[tem], sc, n)[te_inc]
        print(protocol, "fold", k, round(time.time() - t0), "s", flush=True)
    return sp, y, preds, meta


def tp_score(p):
    return p[:, TP] if p.ndim == 2 else p


def evaluate(sp, y, preds, fold_col, ours=None):
    """Per-arm readouts on the scored incidents and the pre-listed paired differences."""
    fold = sp[fold_col].to_numpy() if fold_col else None
    org = sp["OrgId"].to_numpy()
    out = {"arms": {}, "pairs": {}}
    allp = dict(preds)
    if ours:
        allp.update(ours)
    for a, p in allp.items():
        m = ~np.isnan(p[:, 0] if p.ndim == 2 else p)
        r = {"incidents": int(m.sum()), "tp_auc": round(float(roc_auc_score(y[m] == TP, tp_score(p[m]))), 4)}
        if p.ndim == 2:
            r["macro_f1"] = round(macro_f1(y[m], p[m].argmax(1)), 4)
            r["log_loss"] = round(log_loss(y[m], p[m]), 4)
        if fold is not None:
            per = [roc_auc_score(y[m & (fold == k)] == TP, tp_score(p[m & (fold == k)])) for k in range(5)]
            r["tp_auc_fold_mean_std"] = [round(float(np.mean(per)), 4), round(float(np.std(per, ddof=1)), 4)]
            if p.ndim == 2:
                per = [macro_f1(y[m & (fold == k)], p[m & (fold == k)].argmax(1)) for k in range(5)]
                r["macro_f1_fold_mean_std"] = [round(float(np.mean(per)), 4), round(float(np.std(per, ddof=1)), 4)]
        out["arms"][a] = r
    pairs = [("S1", "our base"), ("B0", "our base"), ("S0", "S1"), ("S2", "S0"), ("S3", "S0"), ("S1m", "S1"),
             ("B2", "B0"), ("B4", "B0"), ("S3", "our base+memory"), ("S1m", "our base+memory"),
             ("B4", "our base+memory"), ("B0m", "B0")]
    for a, b in pairs:
        if a not in allp or b not in allp:
            continue
        pa, pb = allp[a], allp[b]
        m = ~np.isnan(tp_score(pa)) & ~np.isnan(tp_score(pb))
        r = {"tp_auc_diff": auc_pair(y[m], tp_score(pa[m]), tp_score(pb[m]), org[m])}
        if pa.ndim == 2 and pb.ndim == 2:
            d = paired_bootstrap(y[m], pa[m].argmax(1), pb[m].argmax(1), clusters=org[m], n_boot=N_BOOT)
            r["macro_f1_diff"] = [round(d["estimate"], 4), round(d["ci_low"], 4), round(d["ci_high"], 4)]
        out["pairs"][f"{a} - {b}"] = r
    return out


def auc_pair(y, a, b, org, seed=0):
    """TP-AUC difference with an organization bootstrap (multinomial organization re-sampling, as
    src.org_protocol.auc_diff)."""
    from src.baselines import codes
    from src.org_protocol import auc_diff
    point, ci = auc_diff(y, a, b, codes(org), seed)
    return [point, *ci]


def ours(sp, oof_dir, fold_col):
    out = {}
    proper = sp[fold_col].to_numpy() >= 0
    for tag, name in [("lgbm__base", "our base"), ("lgbm__base+memory", "our base+memory")]:
        path = oof_dir / f"{tag}.npy"
        if path.exists():
            p = np.full((len(sp), K), np.nan)
            p[proper] = np.load(path)
            out[name] = p
    return out


def save(key, value):
    res = json.loads(OUT.read_text(encoding="utf-8")) if OUT.exists() else {}
    res["design"] = "docs/stage5_public_pipelines_design.md"
    res[key] = value
    OUT.write_text(to_json(res, indent=1, default=float), encoding="utf-8")


# ---------------------------------------------------------------- stages


SHREY_ALL = ["S1", "S0", "S2", "S3", "S1m"]
BAKLIZI_ALL = ["B0", "B1", "B2", "B3", "B4", "B0m", "B4m"]


def official():
    sp, y, preds, meta = run_folds("official", "fold_official", SHREY_ALL, BAKLIZI_ALL)
    PUB.mkdir(exist_ok=True)
    for a, p in preds.items():
        np.save(PUB / f"official__{a}.npy", p[sp["fold_official"].to_numpy() >= 0].astype(np.float32))
    r = evaluate(sp, y, preds, "fold_official", ours(sp, PROCESSED_DIR / "oof", "fold_official"))
    r["shrey_trees"] = meta
    save("official", r)
    print(json.dumps(r["arms"], indent=1))


def org():
    out = {}
    for seed in [0, 1, 2]:
        suffix = "" if seed == 0 else f"_s{seed}"
        proto = "org" if seed == 0 else f"org_s{seed}"
        col = f"fold_org{suffix}"
        sp, y, preds, meta = run_folds(proto, col, ["S1", "S0", "S2", "S3"], ["B0", "B2", "B4"])
        for a, p in preds.items():
            np.save(PUB / f"{proto}__{a}.npy", p[sp[col].to_numpy() >= 0].astype(np.float32))
        out[str(seed)] = evaluate(sp, y, preds, col, ours(sp, PROCESSED_DIR / f"oof_{proto}", col))
        save("org", out)
    # three-draw summary: per-draw TP-AUC differences of the pairs (flags are scored in the design note, section 8)
    summ = {}
    for pair in out["0"]["pairs"]:
        d = [out[s]["pairs"].get(pair, {}).get("tp_auc_diff") for s in ["0", "1", "2"]]
        summ[pair] = {"tp_auc_diff_per_draw": d}
    out["three_draw"] = summ
    save("org", out)


def calib():
    sp, y, inc = load_shrey()
    _, _, R, y_row = load_baklizi()
    n = len(sp)
    proper = sp["fold_official"].to_numpy() >= 0
    cal = sp["calib"].to_numpy()
    tr_inc, te_inc = np.flatnonzero(proper), np.flatnonzero(cal)
    tr_inc, te_inc = tr_inc[np.isin(tr_inc, inc.index)], te_inc[np.isin(te_inc, inc.index)]
    preds = {}
    for a in ["S1", "S0"]:
        p = np.full((n, K), np.nan)
        p[te_inc], _ = shrey_fit_predict(inc, y, tr_inc, te_inc, a)
        preds[a] = p
    R_inc = R["inc"].to_numpy()
    trm, tem = proper[R_inc], cal[R_inc]
    for a, cols in [("B0", B_SETS["content"]), ("B1", B_SETS["clean"]), ("B2", B_SETS["all"])]:
        preds[a] = incident_max(R_inc[tem], baklizi_fit_predict(R, y_row, trm, tem, cols), n)
    preds["B3"] = org_prior(R, y_row, trm, tem, n)
    r = evaluate(sp, y, preds, None)
    published = {"B0": 0.820, "B1": 0.846, "B2": 0.9695, "B3": 0.951}
    r["baklizi_reproduction"] = {a: {"ours": r["arms"][a]["tp_auc"], "published_official_test": v,
                                     "within_0.02": abs(r["arms"][a]["tp_auc"] - v) <= 0.02}
                                 for a, v in published.items()}
    save("calibration_slice", r)
    print(json.dumps(r, indent=1))


def fidelity():
    """Shrey on its own protocol: labeled train-file incidents sorted by start, 70 / 15 / 15; early stopping on the
    middle 15% (their valid split), score the last 15%."""
    sp, y, inc = load_shrey()
    idx = inc.index.to_numpy()
    order = idx[np.argsort(inc.loc[idx, "start_time"].to_numpy(), kind="stable")]
    n_va = int(len(order) * 0.15)                       # valid = test = floor(15%), train = the rest
    n_tr = len(order) - 2 * n_va
    tr, va, te = order[:n_tr], order[n_tr:n_tr + n_va], order[n_tr + n_va:]
    out = {"split_sizes": [len(tr), len(va), len(te)], "published_sizes": [494976, 106066, 106066],
           "train_class_shares": [round(float((y[tr] == c).mean()), 4) for c in range(K)],
           "published_train_shares_BP_FP_TP": [0.507, 0.276, 0.217], "classes": CLASSES}
    for a, pub in [("S0", 0.788), ("S1", 0.700)]:
        te_cols = ["dominant_alert_title", "dominant_detector"] if a == "S0" else []
        te_fit, te_va, te_te = [], [], []
        for c in te_cols:
            f_enc, rest = target_encode(inc.loc[tr, c].to_numpy(), y[tr],
                                        np.concatenate([inc.loc[va, c].to_numpy(), inc.loc[te, c].to_numpy()]))
            te_fit.append(f_enc)
            te_va.append(rest[:len(va)])
            te_te.append(rest[len(va):])
        model = lgb.LGBMClassifier(**S_PARAMS)
        model.fit(shrey_matrix(inc, tr, te_fit), y[tr], eval_set=[(shrey_matrix(inc, va, te_va), y[va])],
                  callbacks=[lgb.early_stopping(50, verbose=False)])
        f1 = macro_f1(y[te], model.predict_proba(shrey_matrix(inc, te, te_te)).argmax(1))
        out[a] = {"macro_f1": round(f1, 4), "published": pub, "within_0.01": bool(abs(f1 - pub) <= 0.01),
                  "trees": int(model.best_iteration_ or 0)}
        print(a, out[a], flush=True)
    save("shrey_fidelity", out)


def cause():
    arms = ["B2", "B0", "B2-Id", "B2-IncidentId", "B2-AlertId", "B2-OrgId", "B0w"]
    sp, y, preds, _ = run_folds("org", "fold_org", [], arms)
    org = sp["OrgId"].to_numpy()
    out = {"arms": {}}
    for a, p in preds.items():
        m = ~np.isnan(p)
        out["arms"][a] = {"tp_auc": round(float(roc_auc_score(y[m] == TP, p[m])), 4)}
    m = ~np.isnan(preds["B2"]) & ~np.isnan(preds["B0"])
    gap = out["arms"]["B2"]["tp_auc"] - out["arms"]["B0"]["tp_auc"]
    out["gap_B2_minus_B0"] = round(gap, 4)
    for a in arms[2:6]:
        out["arms"][a]["gap_vs_B0"] = round(out["arms"][a]["tp_auc"] - out["arms"]["B0"]["tp_auc"], 4)
        out["arms"][a]["gap_share_of_B2_gap"] = round((out["arms"][a]["tp_auc"] - out["arms"]["B0"]["tp_auc"]) / gap, 3) if gap else None
    out["note"] = ("organization draw 0; reading rule (design section 4): an identifier whose removal halves the gap "
                   "carries it; B0w (rows weighted 1 / rows per incident) tests giant-incident absorption")
    save("cause_org_draw0", out)
    print(json.dumps(out, indent=1))


# ---------------------------------------------------------------- post hoc cause readouts (design section 9)


def cause2():
    out = {"note": "docs/stage5_public_pipelines_design.md section 9; post hoc; train-file labels only"}
    sp, y, R, y_row = load_baklizi()
    R_inc = R["inc"].to_numpy()
    w = 1.0 / pd.Series(R_inc).map(pd.Series(R_inc).value_counts()).to_numpy()
    n = len(sp)
    # (1) organization draw 0, all folds: B2w, B2 without the three incident / alert identifiers jointly, B1
    fold = sp["fold_org"].to_numpy()
    rf = fold[R_inc]
    arms = {"B2w": (B_SETS["all"], w), "B2 without Id, IncidentId, AlertId": (
        [c for c in B_SETS["all"] if c not in ("Id", "IncidentId", "AlertId")], None), "B1": (B_SETS["clean"], None)}
    preds = {a: np.full(n, np.nan) for a in arms}
    for k in range(5):
        trm, tem = (rf >= 0) & (rf != k), rf == k
        te_inc = np.flatnonzero(fold == k)
        for a, (cols, wt) in arms.items():
            sc = baklizi_fit_predict(R, y_row, trm, tem, cols, "binary", wt)
            preds[a][te_inc] = incident_max(R_inc[tem], sc, n)[te_inc]
        print("cause2 org fold", k, flush=True)
    prev = json.loads(OUT.read_text(encoding="utf-8"))["cause_org_draw0"]["arms"]
    r1 = {a: round(float(roc_auc_score(y[~np.isnan(p)] == TP, p[~np.isnan(p)])), 4) for a, p in preds.items()}
    r1.update({"B0w (cause step)": prev["B0w"]["tp_auc"], "B2 (cause step)": prev["B2"]["tp_auc"],
               "B0 (cause step)": prev["B0"]["tp_auc"]})
    d = r1["B2w"] - r1["B0w (cause step)"]
    r1["B2w_minus_B0w"] = round(d, 4)
    r1["reading"] = ("the identifiers add nothing beyond giant-incident absorption" if abs(d) <= 0.01 else
                     "they carry more" if d > 0.01 else "unread")
    out["1 B2 gain on unseen organizations (draw 0)"] = r1
    print(r1, flush=True)
    # (2) + (3) official fold 0: B4 by max vs mean; B0w
    from src.models import load_common
    base_cols = load_common()[2]
    fo = sp["fold_official"].to_numpy()
    rfo = fo[R_inc]
    trm, tem = (rfo >= 0) & (rfo != 0), rfo == 0
    te_inc = np.flatnonzero(fo == 0)
    yt = y[te_inc] == TP
    mem = mem_cols(memory_table("official", 0), base_cols, fo >= 0)
    sc4 = baklizi_fit_predict(R, y_row, trm, tem, B_SETS["content"], "binary", None, (mem.to_numpy(np.float32), R_inc))
    b4max = incident_max(R_inc[tem], sc4, n)[te_inc]
    b4mean = pd.Series(sc4).groupby(R_inc[tem]).mean().reindex(te_inc).to_numpy()
    ours_p = ours(sp, PROCESSED_DIR / "oof", "fold_official")
    bm = ours_p["our base+memory"][te_inc, TP]
    bb = ours_p["our base"][te_inc, TP]
    r2 = {"B4 max": round(float(roc_auc_score(yt, b4max)), 4), "B4 mean": round(float(roc_auc_score(yt, b4mean)), 4),
          "our base+memory": round(float(roc_auc_score(yt, bm)), 4)}
    r2["reading"] = ("max aggregation" if abs(r2["B4 mean"] - r2["our base+memory"]) <= 0.005
                     and r2["our base+memory"] - r2["B4 max"] >= 0.02 else "unread")
    out["2 B4 below our base+memory (official fold 0)"] = r2
    print(r2, flush=True)
    sc0 = baklizi_fit_predict(R, y_row, trm, tem, B_SETS["content"], "binary", None)
    sc0w = baklizi_fit_predict(R, y_row, trm, tem, B_SETS["content"], "binary", w)
    r3 = {"B0": round(float(roc_auc_score(yt, incident_max(R_inc[tem], sc0, n)[te_inc])), 4),
          "B0w": round(float(roc_auc_score(yt, incident_max(R_inc[tem], sc0w, n)[te_inc])), 4),
          "our base": round(float(roc_auc_score(yt, bb)), 4)}
    deficit = r3["our base"] - r3["B0"]
    r3["share_of_deficit_closed"] = round((r3["B0w"] - r3["B0"]) / deficit, 3) if deficit > 0 else None
    r3["reading"] = "row weighting" if deficit > 0 and (r3["B0w"] - r3["B0"]) / deficit >= 0.5 else "unread"
    out["3 B0 official deficit (fold 0)"] = r3
    print(r3, flush=True)
    # (4) S2 vs S0 predicted-class shares on the organization protocol (saved predictions)
    r4, hits = {}, 0
    for seed, proto, col in [(0, "org", "fold_org"), (1, "org_s1", "fold_org_s1"), (2, "org_s2", "fold_org_s2")]:
        proper = sp[col].to_numpy() >= 0
        yy = y[proper]
        sh = {}
        for a in ["S2", "S0"]:
            p = np.load(PUB / f"{proto}__{a}.npy")
            ok = ~np.isnan(p[:, 0])
            sh[a] = np.bincount(p[ok].argmax(1), minlength=K) / ok.sum()
        true = np.bincount(yy, minlength=K) / len(yy)
        hit = bool(sh["S2"].max() - sh["S0"].max() >= 0.15)
        hits += hit
        r4[str(seed)] = {"S2_shares": [round(float(v), 4) for v in sh["S2"]], "S0_shares": [round(float(v), 4) for v in sh["S0"]],
                         "true_shares": [round(float(v), 4) for v in true], "S2_max_minus_S0_max_ge_0.15": hit}
    r4["classes"] = CLASSES
    r4["reading"] = "S2 predicts one grade for new organizations" if hits == 3 else "unread"
    out["4 S2 collapse on unseen organizations"] = r4
    print(r4, flush=True)
    save("cause2", out)


if __name__ == "__main__":
    {"features": build_features, "fidelity": fidelity, "official": official, "calib": calib, "org": org,
     "cause": cause, "cause2": cause2}[sys.argv[1]]()
