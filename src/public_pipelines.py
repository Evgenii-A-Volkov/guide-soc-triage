"""Two public GUIDE pipelines re-implemented and run on our folds (docs/stage5_public_pipelines_design.md, v2).

Usage (from the repository root, after src.memory_sets and src.models):
    python -m src.public_pipelines features   # label-free tables: Shrey incident aggregates, Baklizi row features
    python -m src.public_pipelines fidelity   # Shrey on its own temporal 70 / 15 / 15 split of the train file
    python -m src.public_pipelines official   # official CV, every arm
    python -m src.public_pipelines calib      # fit on train-proper, score the calibration slice (Baklizi reproduction)
    python -m src.public_pipelines org        # organization protocol, draws 0-2, key arms
    python -m src.public_pipelines cause      # organization draw 0: B2 without each identifier, B0 row-weighted
    python -m src.public_pipelines cause2     # post hoc (design section 9): four cause readouts
    python -m src.public_pipelines followup <part>   # design section 11: b4 | official | draw0 | draw1 | draw2 |
                                                     # summary -> results/public_pipelines_followup.json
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
                        seed=B_SEED, n_estimators=None, return_model=False, model_seed=None, extra_params=None,
                        transform=None):
    rng = np.random.default_rng(seed)
    tr = np.flatnonzero(train_mask)
    samp = np.sort(rng.choice(tr, size=min(B_SAMPLE, len(tr)), replace=False))
    sc = np.flatnonzero(score_mask)
    Xs, (Xp,) = encode_rows(R.iloc[samp], [R.iloc[sc]], cols)
    if transform is not None:                       # post hoc arms (design section 22): derived columns
        Xs, Xp = transform(Xs, Xp, samp, sc)
    cat = [c for c in cols if c not in B_NUMERIC and c in Xs.columns]
    if mem_rows is not None:                        # (incident memory matrix, incident index of every row)
        mem_inc, r_inc = mem_rows
        ms, mp = mem_inc[r_inc[samp]], mem_inc[r_inc[sc]]
        Xs = pd.concat([Xs, pd.DataFrame(ms, index=Xs.index, columns=[f"m{j}" for j in range(ms.shape[1])])], axis=1)
        Xp = pd.concat([Xp, pd.DataFrame(mp, index=Xp.index, columns=[f"m{j}" for j in range(mp.shape[1])])], axis=1)
    params = dict(B_PARAMS, random_state=seed if model_seed is None else model_seed, **(extra_params or {}))
    if n_estimators is not None:
        params["n_estimators"] = n_estimators
    if objective == "binary":
        model = lgb.LGBMClassifier(objective="binary", **params)
        model.fit(Xs, (y_row[samp] == TP).astype(int), categorical_feature=cat,
                  sample_weight=None if weights is None else weights[samp])
        if return_model:
            return model, Xs, Xp, samp
        return model.predict_proba(Xp)[:, 1]
    model = lgb.LGBMClassifier(objective="multiclass", **params)
    model.fit(Xs, y_row[samp], categorical_feature=cat, sample_weight=None if weights is None else weights[samp])
    if return_model:
        return model, Xs, Xp, samp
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


# ---------------------------------------------------------------- follow-up runs (design section 11)


FOLLOW = RESULTS_DIR / "public_pipelines_followup.json"
DRAWS = [(0, "org", "fold_org"), (1, "org_s1", "fold_org_s1"), (2, "org_s2", "fold_org_s2")]


def row_weights(R_inc):
    """1 / rows-per-incident for every evidence row."""
    return 1.0 / pd.Series(R_inc).map(pd.Series(R_inc).value_counts()).to_numpy()


def interval_side(ci):
    """[point, low, high] -> 'above' / 'below' / 'includes 0'."""
    return "above" if ci[1] > 0 else "below" if ci[2] < 0 else "includes 0"


def auc(y, s):
    m = ~np.isnan(s)
    return round(float(roc_auc_score(y[m] == TP, s[m])), 4)


def within_fold(y, a, b, fold):
    """Per-fold TP-AUC differences a - b: values, mean, and folds with the sign of the pooled difference."""
    d = [roc_auc_score(y[fold == k] == TP, a[fold == k]) - roc_auc_score(y[fold == k] == TP, b[fold == k])
         for k in range(5)]
    return [round(float(x), 4) for x in d]


def pair_entry(y, a, b, org, fold):
    ci = auc_pair(y, a, b, org)
    d = within_fold(y, a, b, fold)
    same = int(sum(np.sign(x) == np.sign(ci[0]) for x in d))
    return {"pooled": ci, "per_fold": d, "per_fold_mean": round(float(np.mean(d)), 4),
            "folds_with_pooled_sign": same, "pooled_and_within_fold_agree": bool(same >= 4)}


def reading_b0w(p):
    """Section 11 item 1 readings from the pair entries."""
    ci = p["B0w - our base, TP-AUC"]["pooled"]
    side = interval_side(ci)
    a = ("kept: not the best content-only TP ranking" if side == "above" else
         "ranks TP below our content-only base" if side == "below" else
         "ties our content-only base in TP ranking" if ci[1] >= -0.02 and ci[2] <= 0.02 else
         f"not distinguishable from our base ({ci[0]:+.3f} [{ci[1]:.3f}, {ci[2]:.3f}])")
    b = []
    if interval_side(p["B0w - B0mw-max, TP-AUC"]["pooled"]) == "above":
        b.append("needs the binary objective")
    if "above" in (interval_side(p["B0mw-max - our base, TP-AUC"]["pooled"]),
                   interval_side(p["B0mw - our base, TP-AUC"]["pooled"])):
        b.append("the advantage does not depend on the binary objective")
    beat = [k.split(" - ")[0] for k in ["B0mw - our base, macro-F1", "B0m - our base, macro-F1", "S1 - our base, macro-F1"]
            if interval_side(p[k]) == "above"]
    c = "kept: no weaker in macro-F1" if not beat else "restated: " + ", ".join(beat) + " above our base in macro-F1"
    e_ok = interval_side(p["B0w - B0, TP-AUC"]["pooled"]) == "above" and sum(x >= 0.5 for x in p["B0w share of B0 deficit closed per fold"]) >= 4
    return {"a": a, "b": b or ["the role of the objective is not separated (five folds)"], "c": c,
            "e": "kept: its deficit is a training choice" if e_ok else "restated"}


def reading_draw(t, p):
    """Section 11 item 2 readings for one draw; t = pooled TP-AUC per arm, p = pair entries."""
    G = t["B2"] - t["B0"]
    lo, hi = p["B2w - B0w"]["pooled"][1:]
    a = "add nothing beyond row weighting" if hi < 0.5 * G else "carry more" if lo > 0 else "not separable"
    sb = (t["B2-ids"] - t["B1"]) / G
    b = "OrgId carries the gain" if sb >= 0.8 else "carries at least half" if sb >= 0.5 else "does not carry most of it"
    sd = (t["B0w"] - t["B0"]) / G
    d = ("weighted content reaches the identifier level" if sd >= 0.8 and interval_side(p["B0w - B2"]["pooled"]) != "below"
         else "falls short")
    return {"G": round(G, 4), "a": a, "b": b, "b_share": round(sb, 3), "d": d, "d_share": round(sd, 3)}


def reading_b4(r):
    out = []
    if r["seed1_orgid41_tp_median"] > 0.5 and abs(r["seed1_tp_auc"] - r["B4m 400"]) <= 0.005:
        out.append("the sample")
    if abs(r["B4 1200"] - r["B4m 400"]) <= 0.005 and r["orgid41_tp_median"]["B4 1200"] > 0.5:
        out.append("the tree count")
    if r["contrib_min_over_gap"] is not None and r["contrib_min_over_gap"] <= -0.5:
        out.append("a single feature drives OrgId 41's scores")
    return out or ["unread"]


def part_file(part):
    return PUB / f"followup_{part}.json"


def write_part(part, out):
    part_file(part).write_text(to_json(out, indent=1, default=float), encoding="utf-8")
    print(json.dumps(out, indent=1, default=float), flush=True)


def full(n, proper, arr):
    out = np.full((n,) + arr.shape[1:], np.nan)
    out[proper] = arr
    return out


def fu_official():
    sp, y, R, y_row = load_baklizi()
    R_inc = R["inc"].to_numpy()
    w = row_weights(R_inc)
    n = len(sp)
    fo = sp["fold_official"].to_numpy()
    rf = fo[R_inc]
    proper = fo >= 0
    preds = {"B0w": np.full(n, np.nan), "B0mw": np.full((n, K), np.nan), "B0mw-max": np.full(n, np.nan)}
    seeds = {}
    for k in range(5):
        trm, tem = (rf >= 0) & (rf != k), rf == k
        te_inc = np.flatnonzero(fo == k)
        yt = y[te_inc] == TP
        for seed in ([0, 1, 2] if k == 0 else [0]):
            sc = baklizi_fit_predict(R, y_row, trm, tem, B_SETS["content"], "binary", w, seed=seed)
            b0w = incident_max(R_inc[tem], sc, n)[te_inc]
            sm = baklizi_fit_predict(R, y_row, trm, tem, B_SETS["content"], "multiclass", w, seed=seed)
            b0mw = incident_mean(R_inc[tem], sm, n)[te_inc]
            b0mwx = incident_max(R_inc[tem], sm[:, TP], n)[te_inc]
            if seed == 0:
                preds["B0w"][te_inc], preds["B0mw"][te_inc], preds["B0mw-max"][te_inc] = b0w, b0mw, b0mwx
            if k == 0:
                seeds[str(seed)] = {"B0w": round(float(roc_auc_score(yt, b0w)), 4),
                                    "B0mw": round(float(roc_auc_score(yt, b0mw[:, TP])), 4)}
        print("followup official fold", k, flush=True)
    for a, p in preds.items():
        np.save(PUB / f"official__{a}.npy", p[proper].astype(np.float32))
    org = sp["OrgId"].to_numpy()
    base = ours(sp, PROCESSED_DIR / "oof", "fold_official")["our base"]
    B0 = full(n, proper, np.load(PUB / "official__B0.npy"))
    B0m = full(n, proper, np.load(PUB / "official__B0m.npy"))
    S1 = full(n, proper, np.load(PUB / "official__S1.npy"))
    m = proper
    ym, om, fm = y[m], org[m], fo[m]
    arms = {"B0w": preds["B0w"], "B0mw": preds["B0mw"], "B0mw-max": preds["B0mw-max"], "B0": B0, "B0m": B0m,
            "S1": S1, "our base": base}
    out = {"arms": {}, "pairs": {}, "seed_spread_fold0": seeds}
    for a, p in arms.items():
        s = tp_score(p)[m]
        r = {"tp_auc": auc(ym, s), "tp_auc_per_fold": [auc(ym[fm == k], s[fm == k]) for k in range(5)]}
        if p.ndim == 2:
            r["macro_f1"] = round(macro_f1(ym, p[m].argmax(1)), 4)
        out["arms"][a] = r
    sb = base[m, TP]
    for a, b, sa, sbb in [("B0w", "our base", preds["B0w"][m], sb), ("B0mw", "our base", preds["B0mw"][m, TP], sb),
                          ("B0mw-max", "our base", preds["B0mw-max"][m], sb),
                          ("B0w", "B0mw-max", preds["B0w"][m], preds["B0mw-max"][m]),
                          ("B0w", "B0", preds["B0w"][m], B0[m])]:
        out["pairs"][f"{a} - {b}, TP-AUC"] = pair_entry(ym, sa, sbb, om, fm)
    pf = out["arms"]
    out["pairs"]["B0w share of B0 deficit closed per fold"] = [
        round((pf["B0w"]["tp_auc_per_fold"][k] - pf["B0"]["tp_auc_per_fold"][k]) /
              (pf["our base"]["tp_auc_per_fold"][k] - pf["B0"]["tp_auc_per_fold"][k]), 3) for k in range(5)]
    for a, p in [("B0mw", preds["B0mw"]), ("B0m", B0m), ("S1", S1)]:
        d = paired_bootstrap(ym, p[m].argmax(1), base[m].argmax(1), clusters=om, n_boot=N_BOOT)
        out["pairs"][f"{a} - our base, macro-F1"] = [round(d["estimate"], 4), round(d["ci_low"], 4), round(d["ci_high"], 4)]
    out["reproduction_fold0_B0w_within_0.002_of_0.8726"] = bool(abs(pf["B0w"]["tp_auc_per_fold"][0] - 0.8726) <= 0.002)
    out["readings"] = reading_b0w(out["pairs"])
    out["stated"] = "B0mw fits 3 x 400 trees vs B0w's 400; our base is untuned, B0w uses the published parameters"
    write_part("official", out)


def id_code_shares(R, train_mask, score_mask, seed=B_SEED):
    """Label-free: share of scored rows whose identifier value is in the top-255 vocabulary of the training sample."""
    rng = np.random.default_rng(seed)
    tr = np.flatnonzero(train_mask)
    samp = np.sort(rng.choice(tr, size=min(B_SAMPLE, len(tr)), replace=False))
    sc = np.flatnonzero(score_mask)
    out = {}
    for c in B_IDS:
        s = R[c].iloc[samp]
        vocab = s.astype(object).where(s.notna(), "NA").value_counts().index[:B_VOCAB]
        v = R[c].iloc[sc]
        out[c] = round(float(v.astype(object).where(v.notna(), "NA").isin(vocab).mean()), 5)
    return out


def fu_draw(seed):
    seed, proto, col = DRAWS[seed]
    sp, y, R, y_row = load_baklizi()
    R_inc = R["inc"].to_numpy()
    w = row_weights(R_inc)
    n = len(sp)
    fold = sp[col].to_numpy()
    rf = fold[R_inc]
    proper = fold >= 0
    arms = {"B0w": (B_SETS["content"], w, 0), "B2w": (B_SETS["all"], w, 0), "B1": (B_SETS["clean"], None, 0),
            "B2-ids": ([c for c in B_SETS["all"] if c not in ("Id", "IncidentId", "AlertId")], None, 0)}
    if seed == 1:
        arms["B0w seed 1"] = (B_SETS["content"], w, 1)
        arms["B2w seed 1"] = (B_SETS["all"], w, 1)
    preds = {a: np.full(n, np.nan) for a in arms}
    codes_share = []
    for k in range(5):
        trm, tem = (rf >= 0) & (rf != k), rf == k
        te_inc = np.flatnonzero(fold == k)
        codes_share.append(id_code_shares(R, trm, tem))
        for a, (cols, wt, sd) in arms.items():
            sc = baklizi_fit_predict(R, y_row, trm, tem, cols, "binary", wt, seed=sd)
            preds[a][te_inc] = incident_max(R_inc[tem], sc, n)[te_inc]
        print("followup", proto, "fold", k, codes_share[-1], flush=True)
    for a, p in preds.items():
        np.save(PUB / f"{proto}__{a.replace(' ', '_')}.npy", p[proper].astype(np.float32))
    for a in ["B0", "B2"]:
        preds[a] = full(n, proper, np.load(PUB / f"{proto}__{a}.npy"))
    base = ours(sp, PROCESSED_DIR / f"oof_{proto}", col)["our base"][:, TP]
    org = sp["OrgId"].to_numpy()
    m = proper
    ym, om, fm = y[m], org[m], fold[m]
    t = {a: auc(ym, p[m]) for a, p in preds.items()}
    t["our base"] = auc(ym, base[m])
    P = {f"{a} - {b}": pair_entry(ym, preds[a][m], preds[b][m] if b in preds else base[m], om, fm)
         for a, b in [("B2w", "B0w"), ("B0w", "B2"), ("B1", "B0"), ("B2-ids", "B1"), ("B0w", "our base")]}
    if seed == 1:
        P["B2w seed 1 - B0w seed 1"] = pair_entry(ym, preds["B2w seed 1"][m], preds["B0w seed 1"][m], om, fm)
    out = {"tp_auc": t, "tp_auc_per_fold": {a: [auc(ym[fm == k], (p[m] if a != "our base" else base[m])[fm == k])
                                                  for k in range(5)] for a, p in {**preds, "our base": base}.items()},
           "pairs": P, "identifier_code_share_per_fold": codes_share,
           "identifiers_reach_scored_rows_at_most_0.001": bool(max(v for d in codes_share for v in d.values()) <= 0.001),
           "readings": reading_draw(t, P),
           "within_fold_agreement": {k: v["pooled_and_within_fold_agree"] for k, v in P.items()}}
    if seed == 0:
        out["reproduction_within_0.002"] = {a: bool(abs(t[a] - v) <= 0.002) for a, v in
                                            [("B0w", 0.717), ("B2w", 0.7117), ("B1", 0.618), ("B2-ids", 0.7097)]}
    write_part(f"draw{seed}", out)


def org_tp_median(y, inc_org, score, org_value):
    m = (inc_org == org_value) & (y == TP)
    return round(float(np.median(score[m])), 4)


def auc_loss_by_org(y, a, b, org):
    """Per organization of the positive incident: (pairs b ranks right minus pairs a ranks right) / (nP nN)."""
    pos, neg = y == TP, y != TP
    na, nb = np.sort(a[neg]), np.sort(b[neg])
    above_a = len(na) - np.searchsorted(na, a[pos], side="right")
    above_b = len(nb) - np.searchsorted(nb, b[pos], side="right")
    loss = pd.Series((above_a - above_b) / (pos.sum() * neg.sum())).groupby(org[pos]).sum().sort_values(ascending=False)
    return {"total": round(float(loss.sum()), 4), "top5_share": round(float(loss.iloc[:5].sum() / loss.sum()), 3),
            "top5": {str(k): round(float(v), 4) for k, v in loss.iloc[:5].items()}}


def fu_b4():
    sp, y, R, y_row = load_baklizi()
    base_cols = load_common()[2]
    R_inc = R["inc"].to_numpy()
    n = len(sp)
    fo = sp["fold_official"].to_numpy()
    rfo = fo[R_inc]
    org = sp["OrgId"].to_numpy()
    proper = fo >= 0
    B4, B4m = full(n, proper, np.load(PUB / "official__B4.npy")), full(n, proper, np.load(PUB / "official__B4m.npy"))
    out = {"saved_loss_by_org_vs_B4m": {str(k): auc_loss_by_org(y[fo == k], B4[fo == k], B4m[fo == k, TP], org[fo == k])
                                        for k in [0, 1, 4]}}
    O = 41
    for k in [0, 2]:
        trm, tem = (rfo >= 0) & (rfo != k), rfo == k
        te_inc = np.flatnonzero(fo == k)
        yt, ot = y[te_inc], org[te_inc]
        mem = mem_cols(memory_table("official", k), base_cols, proper)
        mrows = (mem.to_numpy(np.float32), R_inc)
        model, Xs, Xp, samp = baklizi_fit_predict(R, y_row, trm, tem, B_SETS["content"], "binary", None, mrows,
                                                  n_estimators=1200, return_model=True)
        r = {"orgid41_tp_median": {}}
        for trees in [400, 800, 1200]:
            s = incident_max(R_inc[tem], model.predict_proba(Xp, num_iteration=trees)[:, 1], n)[te_inc]
            r[f"B4 {trees}"] = round(float(roc_auc_score(yt == TP, s)), 4)
            if k == 0:
                r["orgid41_tp_median"][f"B4 {trees}"] = org_tp_median(yt, ot, s, O)
        if k == 0:
            mm, _, Xpm, _ = baklizi_fit_predict(R, y_row, trm, tem, B_SETS["content"], "multiclass", None, mrows,
                                                return_model=True)
            for it in [134, 400]:
                pm = mm.predict_proba(Xpm, num_iteration=it)
                s = incident_mean(R_inc[tem], pm, n)[te_inc, TP]
                r[f"B4m {it}"] = round(float(roc_auc_score(yt == TP, s)), 4)
                r["orgid41_tp_median"][f"B4m {it}"] = org_tp_median(yt, ot, s, O)
            row_org = org[R_inc[tem]]
            rows41 = np.flatnonzero(row_org == O)
            contrib = model.predict(Xp.iloc[rows41], num_iteration=400, pred_contrib=True)
            raw = contrib.sum(1)
            pm400 = np.clip(mm.predict_proba(Xpm.iloc[rows41], num_iteration=400)[:, TP], 1e-9, 1 - 1e-9)
            gap = float(np.mean(np.log(pm400 / (1 - pm400)) - raw))
            mc = pd.Series(contrib[:, :-1].mean(0), index=list(Xp.columns)).sort_values()
            r["orgid41_rows_scored"] = int(len(rows41))
            r["log_odds_gap_B4m_minus_B4"] = round(gap, 3)
            r["mean_contribution_lowest5"] = {c: round(float(v), 3) for c, v in mc.iloc[:5].items()}
            r["contrib_min_over_gap"] = round(float(mc.iloc[0] / gap), 3) if gap > 0 else None
            so = org[R_inc[samp]]
            det = R["DetectorId"].to_numpy()
            s41, s32 = so == O, det[samp] == 32
            r["sample"] = {"orgid41_rows": int(s41.sum()), "orgid41_tp_share": round(float((y_row[samp][s41] == TP).mean()), 4),
                           "detector32_rows": int(s32.sum()), "detector32_tp_share": round(float((y_row[samp][s32] == TP).mean()), 4),
                           "detector32_code_in_sample": int(Xs["DetectorId"][s32].mode().iloc[0]) if s32.any() else None,
                           "detector32_code_scored_orgid41": int(Xp["DetectorId"].iloc[rows41].mode().iloc[0])}
            mcols = [c for c in Xp.columns if c.startswith("m")]
            r["memory_means_orgid41"] = {"scored": [round(float(v), 4) for v in Xp[mcols].iloc[rows41].mean()],
                                         "sample": [round(float(v), 4) for v in Xs[mcols][s41].mean()] if s41.any() else None}
            s1 = baklizi_fit_predict(R, y_row, trm, tem, B_SETS["content"], "binary", None, mrows, seed=1)
            s1i = incident_max(R_inc[tem], s1, n)[te_inc]
            r["seed1_tp_auc"] = round(float(roc_auc_score(yt == TP, s1i)), 4)
            r["seed1_orgid41_tp_median"] = org_tp_median(yt, ot, s1i, O)
            r["reproduction"] = {"B4 400 within 0.002 of 0.9537": bool(abs(r["B4 400"] - 0.9537) <= 0.002),
                                 "B4m 400 within 0.002 of 0.9899": bool(abs(r["B4m 400"] - 0.9899) <= 0.002)}
            r["readings"] = reading_b4(r)
            r["wording"] = "on fold 0 (folds 0, 1, 4 lose; 95-97% of the loss in 5 organizations)"
        else:
            r["reproduction"] = {"B4 400 within 0.002 of 0.9904": bool(abs(r["B4 400"] - 0.9904) <= 0.002)}
        out[f"fold{k}"] = r
        print(k, r, flush=True)
    write_part("b4", out)



def reading_b4why(in_sample_median, r_rows, leaf, seed_collapses):
    """Section 13 readings. r_rows: per losing fold (B4m TP-AUC, R TP-AUC, R collapse count, B4m collapse count);
    leaf: (weight, stored value); seed_collapses: per model seed 1-4, True if OrgId 41's TP median < 0.5."""
    a = "a fit failure, not a generalization failure" if in_sample_median < 0.5 else "a generalization failure"
    b = "a near-zero-hessian leaf" if leaf[0] < 1 and leaf[1] <= -1 else "not a near-zero-hessian leaf"
    c_met = all(bm - r <= 0.005 and rc <= bc for bm, r, rc, bc in r_rows)
    c = ("reg_lambda = 1 removes the collapse on folds 0, 1, 4 (one seed each)" if c_met
         else "reg_lambda = 1 does not remove the collapse on all of folds 0, 1, 4")
    d = ("changing the model seed alone (sample fixed) does not remove the collapse on fold 0" if seed_collapses[0]
         else "changing the model seed alone (sample fixed) removes the collapse on fold 0")
    k = int(sum(seed_collapses))
    cause = c_met and b == "a near-zero-hessian leaf" and k >= 2
    return {"a": a, "b": b, "c": c, "d": d, "model_seeds_collapsing_of_4": k,
            "cause": "unregularized near-zero-hessian leaves cause the collapse" if cause else "descriptive (c) only"}


def fu_b4why():
    sp, y, R, y_row = load_baklizi()
    base_cols = load_common()[2]
    R_inc = R["inc"].to_numpy()
    n = len(sp)
    fo = sp["fold_official"].to_numpy()
    rfo = fo[R_inc]
    org = sp["OrgId"].to_numpy()
    proper = fo >= 0
    B4, B4m = full(n, proper, np.load(PUB / "official__B4.npy")), full(n, proper, np.load(PUB / "official__B4m.npy"))
    O, ORGS = 41, [8, 41, 49]
    out = {"note": "docs/stage5_public_pipelines_design.md section 13; post hoc; train-file labels only"}

    def collapsed(yt, ot, s):
        return int(sum(((ot == o) & (yt == TP) & (s < 0.01)).sum() for o in ORGS))

    def fit(k, **kw):
        trm, tem = (rfo >= 0) & (rfo != k), rfo == k
        te_inc = np.flatnonzero(fo == k)
        mem = mem_cols(memory_table("official", k), base_cols, proper)
        model, Xs, Xp, samp = baklizi_fit_predict(R, y_row, trm, tem, B_SETS["content"], "binary", None,
                                                  (mem.to_numpy(np.float32), R_inc), return_model=True, **kw)
        s = incident_max(R_inc[tem], model.predict_proba(Xp)[:, 1], n)[te_inc]
        return model, Xs, Xp, samp, tem, te_inc, s

    # F0: (a), (b)
    model, Xs, Xp, samp, tem, te_inc, s = fit(0)
    yt, ot = y[te_inc], org[te_inc]
    F0 = {"tp_auc": round(float(roc_auc_score(yt == TP, s)), 4), "collapse_count": collapsed(yt, ot, s),
          "collapse_count_B4_saved": collapsed(yt, ot, B4[te_inc]),
          "collapse_count_B4m_saved": collapsed(yt, ot, B4m[te_inc, TP])}
    F0["reproduction_within_0.002_of_0.9537"] = bool(abs(F0["tp_auc"] - 0.9537) <= 0.002)
    in41 = org[R_inc[samp]] == O
    F0["orgid41_in_sample_row_median"] = round(float(np.median(model.predict_proba(Xs[in41])[:, 1])), 4)
    rows41 = np.flatnonzero(org[R_inc[tem]] == O)
    F0["orgid41_scored_row_median"] = round(float(np.median(model.predict_proba(Xp.iloc[rows41])[:, 1])), 4)
    F0["orgid41_tp_incident_median"] = org_tp_median(yt, ot, s, O)
    td = model.booster_.trees_to_dataframe()
    leaves = td[td["left_child"].isna()].set_index("node_index")
    F0["leaf_values"] = {"min": round(float(leaves["value"].min()), 4), "max": round(float(leaves["value"].max()), 4)}
    F0["orgid41_mean_raw_score_by_iteration"] = {
        str(it): round(float(model.predict(Xp.iloc[rows41], raw_score=True, num_iteration=it).mean()), 3)
        for it in (1, 10, 50, 100, 200, 400)}
    lp = model.predict(Xp.iloc[rows41], pred_leaf=True)                  # (rows, trees) leaf indices
    n_trees = lp.shape[1]
    contrib = np.array([leaves.loc[[f"{t}-L{j}" for j in lp[:, t]], "value"].to_numpy().mean() for t in range(n_trees)])
    t_star = int(np.argmin(contrib))
    j_star = int(np.bincount(lp[:, t_star]).argmax())
    leaf = leaves.loc[f"{t_star}-L{j_star}"]
    ls = model.predict(Xs, pred_leaf=True, start_iteration=t_star, num_iteration=1).reshape(-1)
    in_leaf = ls == j_star
    F0["leaf_readout"] = {"tree": t_star, "tree_mean_contribution_orgid41": round(float(contrib[t_star]), 4),
                          "leaf": j_star, "value_stored": round(float(leaf["value"]), 4),
                          "weight_sum_hessian": round(float(leaf["weight"]), 6), "count": int(leaf["count"]),
                          "orgid41_scored_rows_in_leaf": int((lp[:, t_star] == j_star).sum()),
                          "sample_rows_in_leaf": int(in_leaf.sum()),
                          "non_tp_sample_rows_in_leaf": int((y_row[samp][in_leaf] != TP).sum())}
    out["F0"] = F0
    print("F0", F0, flush=True)
    # R0, R1, R4: reg_lambda = 1
    Rr, r_rows = {}, []
    for k in [0, 1, 4]:
        _, _, _, _, _, te_k, sk = fit(k, extra_params={"reg_lambda": 1.0})
        yk, ok = y[te_k], org[te_k]
        r = {"tp_auc": round(float(roc_auc_score(yk == TP, sk)), 4),
             "B4_saved": round(float(roc_auc_score(yk == TP, B4[te_k])), 4),
             "B4m_saved": round(float(roc_auc_score(yk == TP, B4m[te_k, TP])), 4),
             "collapse_count": collapsed(yk, ok, sk), "collapse_count_B4_saved": collapsed(yk, ok, B4[te_k]),
             "collapse_count_B4m_saved": collapsed(yk, ok, B4m[te_k, TP])}
        r_rows.append((r["B4m_saved"], r["tp_auc"], r["collapse_count"], r["collapse_count_B4m_saved"]))
        Rr[f"fold{k}"] = r
        print("R", k, r, flush=True)
    out["R reg_lambda 1"] = Rr
    # M1-M4: sample seed 0, model seeds 1-4, unregularized
    M, coll = {}, []
    for ms in [1, 2, 3, 4]:
        _, _, _, _, _, _, sm = fit(0, model_seed=ms)
        med = org_tp_median(yt, ot, sm, O)
        M[str(ms)] = {"tp_auc": round(float(roc_auc_score(yt == TP, sm)), 4), "orgid41_tp_incident_median": med,
                      "collapse_count": collapsed(yt, ot, sm)}
        coll.append(med < 0.5)
        print("M", ms, M[str(ms)], flush=True)
    out["M model seeds"] = M
    lr = F0["leaf_readout"]
    out["readings"] = reading_b4why(F0["orgid41_in_sample_row_median"], r_rows,
                                    (lr["weight_sum_hessian"], lr["value_stored"]), coll)
    write_part("b4why", out)


def leaf_path(tree, leaf_index):
    """Ancestor splits of a leaf in a LightGBM dump tree: list of (node, went_left)."""
    def walk(node, path):
        if "leaf_index" in node:
            return path if node["leaf_index"] == leaf_index else None
        for child, left in [("left_child", True), ("right_child", False)]:
            r = walk(node[child], path + [(node, left)])
            if r is not None:
                return r
        return None
    return walk(tree["tree_structure"], [])


def goes_left(node, x):
    """LightGBM split direction for values x (float array) at a dump node."""
    x = np.asarray(x, dtype=float)
    nan = np.isnan(x)
    if node["decision_type"] == "==":
        cats = np.array([float(c) for c in str(node["threshold"]).split("||")])
        return ~nan & np.isin(x, cats)
    mt = node.get("missing_type", "None")
    xv = np.where(nan & (mt != "NaN"), 0.0, x)
    left = xv <= float(node["threshold"])
    if mt == "NaN":
        left = np.where(nan, node["default_left"], left)
    elif mt == "Zero":
        left = np.where(xv == 0, node["default_left"], left)
    return left.astype(bool)


def follows_path(path, X, names):
    """Boolean per row and per split: does the row follow the path down to (and including) that split."""
    ok = np.ones(len(X), bool)
    steps = []
    for node, left in path:
        col = X[names[node["split_feature"]]].to_numpy(dtype=float)
        ok = ok & (goes_left(node, col) == left)
        steps.append(ok.copy())
    return steps


def subtree_leaves(node):
    if "leaf_index" in node:
        return {node["leaf_index"]}
    return subtree_leaves(node["left_child"]) | subtree_leaves(node["right_child"])


def reading_path(splits):
    """Section 15 (ii): splits = [{'train_cond', 'scored_cond', 'log_ratio_share', 'feature'}]."""
    div = [s_ for s_ in splits if s_["train_cond"] <= 0.5 and s_["scored_cond"] >= 0.9]
    if not div:
        return "no diverging split", []
    top = max(div, key=lambda s_: s_["log_ratio_share"])
    if top["log_ratio_share"] > 0.5:
        return f"one split: {top['feature']}", [top]
    return "several splits", div


def feature_kind(f):
    return "a memory feature" if f.startswith("m") and f[1:].isdigit() else (
        "a row-count feature" if f == "n_rows_alert" else "a content feature")


def reading_counterfactual(b_share, b_median, a_share, a_median):
    if b_share is not None and b_share <= 0.1 and b_median >= 0.5:
        return "the nested count offset routes OrgId 41 into the leaf"
    if a_share <= 0.1 and a_median >= 0.5:
        return "3-fold memory as a whole"
    return "unread"


def fu_b4path():
    sp, y, R, y_row = load_baklizi()
    base_cols = load_common()[2]
    R_inc = R["inc"].to_numpy()
    n = len(sp)
    out = {"note": "docs/stage5_public_pipelines_design.md section 15; post hoc; train-file labels only"}
    # join check
    jo = (R["OrgId"].to_numpy() == sp["OrgId"].to_numpy()[R_inc]) & (R["IncidentId"].to_numpy() == sp["IncidentId"].to_numpy()[R_inc])
    out["join_check"] = {"rows": int(len(jo)), "mismatches": int((~jo).sum()),
                         "reading": "join correct" if jo.all() else "a row-to-incident join bug"}
    fo = sp["fold_official"].to_numpy()
    rfo = fo[R_inc]
    org = sp["OrgId"].to_numpy()
    proper = fo >= 0
    O, ORGS, T_, L_ = 41, [8, 41, 49], 207, 9
    trm, tem = (rfo >= 0) & (rfo != 0), rfo == 0
    te_inc = np.flatnonzero(fo == 0)
    mem = mem_cols(memory_table("official", 0), base_cols, proper)
    mem_np = mem.to_numpy(np.float32)
    model, Xs, Xp, samp = baklizi_fit_predict(R, y_row, trm, tem, B_SETS["content"], "binary", None, (mem_np, R_inc),
                                              return_model=True)
    yt, ot = y[te_inc], org[te_inc]

    def score(X):
        s_ = incident_max(R_inc[tem], model.predict_proba(X)[:, 1], n)[te_inc]
        return s_, int(sum(((ot == o) & (yt == TP) & (s_ < 0.01)).sum() for o in ORGS))
    s, collapsed = score(Xp)
    sc41 = np.flatnonzero(org[R_inc[tem]] == O)
    tr41 = np.flatnonzero(org[R_inc[samp]] == O)
    leaf_of = lambda X: model.predict(X, pred_leaf=True, start_iteration=T_, num_iteration=1).reshape(-1)
    lf_sc, lf_tr = leaf_of(Xp.iloc[sc41]), leaf_of(Xs.iloc[tr41])
    td = model.booster_.trees_to_dataframe()
    leaf = td[(td["tree_index"] == T_) & (td["node_index"] == f"{T_}-L{L_}")].iloc[0]
    ident = {"collapsed_938": collapsed == 938, "value_-150": abs(float(leaf["value"]) + 149.9861) <= 0.01,
             "count_38": int(leaf["count"]) == 38, "weight_0.001": abs(float(leaf["weight"]) - 0.001) <= 1e-6,
             "scored_rows_9212": int((lf_sc == L_).sum()) == 9212}
    out["identity"] = {k: bool(v) for k, v in ident.items()}
    out["identity_ok"] = bool(all(ident.values()))
    if not out["identity_ok"]:
        out["note_void"] = "refit identity failed: readouts void"
        write_part("b4path", out)
        return
    # (i)
    ls = leaf_of(Xs)
    in_leaf = np.flatnonzero(ls == L_)
    p_b = model.predict_proba(Xs.iloc[in_leaf], num_iteration=T_)[:, 1]
    nontp = y_row[samp][in_leaf] != TP
    hi = p_b >= 0.999
    r1 = {"rows": int(len(in_leaf)), "tp": int((~nontp).sum()), "p_ge_0.999": int(hi.sum()),
          "G50": round(float(p_b[nontp].sum()), 4), "H50": round(float((p_b * (1 - p_b))[nontp].sum()), 6),
          "H_of_p_ge_0.999_rows": round(float((p_b * (1 - p_b))[hi].sum()), 6),
          "orgids": {str(k): int(v) for k, v in pd.Series(org[R_inc[samp][in_leaf]]).value_counts().items()},
          "orgids_of_p_ge_0.999": {str(k): int(v) for k, v in pd.Series(org[R_inc[samp][in_leaf[hi]]]).value_counts().items()}}
    r1["reading"] = ("confirmed" if r1["p_ge_0.999"] >= 3 and r1["G50"] >= 2.9 and r1["H_of_p_ge_0.999_rows"] <= 0.001
                     else "not confirmed")
    out["i leaf rows"] = r1
    print("i", r1, flush=True)
    # (ii)
    tree = model.booster_.dump_model()["tree_info"][T_]
    path = leaf_path(tree, L_)
    names = model.booster_.feature_name()
    hand_sc = follows_path(path, Xp.iloc[sc41], names)[-1]
    hand_tr = follows_path(path, Xs.iloc[tr41], names)[-1]
    out["ii hand_evaluator_agreement"] = {"scored": float((hand_sc == (lf_sc == L_)).mean()),
                                          "training": float((hand_tr == (lf_tr == L_)).mean())}
    nodes = [nd for nd, _ in path]
    reach = [subtree_leaves(nd) for nd in nodes] + [{L_}]
    splits = []
    eps = 0.5
    for d, (nd, left) in enumerate(path):
        a_tr, b_tr = np.isin(lf_tr, list(reach[d])).sum(), np.isin(lf_tr, list(reach[d + 1])).sum()
        a_sc, b_sc = np.isin(lf_sc, list(reach[d])).sum(), np.isin(lf_sc, list(reach[d + 1])).sum()
        ct, cs = (b_tr + eps) / (a_tr + eps), (b_sc + eps) / (a_sc + eps)
        splits.append({"depth": d, "feature": names[nd["split_feature"]], "decision": nd["decision_type"],
                       "threshold": str(nd["threshold"])[:200], "went_left": bool(left),
                       "training_reaching": int(a_tr), "scored_reaching": int(a_sc),
                       "train_cond": round(float(ct), 4), "scored_cond": round(float(cs), 4),
                       "log_ratio": float(np.log(cs / ct))})
    tot = sum(s_["log_ratio"] for s_ in splits)
    for s_ in splits:
        s_["log_ratio_share"] = round(s_["log_ratio"] / tot, 3) if tot else None
        s_["log_ratio"] = round(s_["log_ratio"], 4)
    reading, div = reading_path(splits)
    out["ii path"] = splits
    out["ii reading"] = reading
    feats = {}
    for d_ in div:
        f = d_["feature"]
        xt, xs = Xs.iloc[tr41][f].to_numpy(dtype=float), Xp.iloc[sc41][f].to_numpy(dtype=float)
        r = {"kind": feature_kind(f)}
        if r["kind"] == "a content feature" and f not in B_NUMERIC:
            r["training_top_codes"] = {str(k): int(v) for k, v in pd.Series(xt).value_counts().head(6).items()}
            r["scored_top_codes"] = {str(k): int(v) for k, v in pd.Series(xs).value_counts().head(6).items()}
            r["code_255_share_training_scored"] = [round(float((xt == B_VOCAB).mean()), 4), round(float((xs == B_VOCAB).mean()), 4)]
        else:
            q = [0, .05, .25, .5, .75, .95, 1]
            r["training_quantiles"] = [round(float(v), 4) for v in np.nanquantile(xt, q)]
            r["scored_quantiles"] = [round(float(v), 4) for v in np.nanquantile(xs, q)]
            r["scored_above_training_max"] = round(float((xs > np.nanmax(xt)).mean()), 4)
        if r["kind"] == "a memory feature":
            r["memory_column"] = str(mem.columns[int(f[1:])])
        feats[f] = r
    out["ii diverging features"] = feats
    print("ii", reading, feats, flush=True)
    # (iii) counterfactual with 3-fold (matched) memory
    mt = pd.read_parquet(PROCESSED_DIR / "memory_matched0.parquet")
    matched = mem_np.copy()
    matched[mt["row"].to_numpy()] = mt[list(mem.columns)].to_numpy(np.float32)
    mcols = [c for c in Xp.columns if c.startswith("m") and c[1:].isdigit()]
    div_mem = [f for f in feats if feats[f]["kind"] == "a memory feature"]
    cf = {}
    for name, cols in [("(a) all memory columns", mcols), ("(b) diverging memory columns", div_mem)]:
        if not cols:
            cf[name] = None
            continue
        X2 = Xp.copy()
        idx = [int(c[1:]) for c in cols]
        X2[cols] = matched[R_inc[tem]][:, idx]
        s2, c2 = score(X2)
        lf2 = leaf_of(X2.iloc[sc41])
        cf[name] = {"orgid41_leaf_share": round(float((lf2 == L_).mean()), 4),
                    "orgid41_tp_median": org_tp_median(yt, ot, s2, O), "collapse_count": c2,
                    "tp_auc": round(float(roc_auc_score(yt == TP, s2)), 4)}
    out["iii counterfactual"] = cf
    b, a = cf["(b) diverging memory columns"], cf["(a) all memory columns"]
    out["iii reading"] = reading_counterfactual(b["orgid41_leaf_share"] if b else None, b["orgid41_tp_median"] if b else 0,
                                                a["orgid41_leaf_share"], a["orgid41_tp_median"])
    print("iii", cf, out["iii reading"], flush=True)
    write_part("b4path", out)


def fu_b4extra():
    """Section 16 (descriptive, no fits): the two checks the claim check of section 15 ran in scratch."""
    sp, y, _ = load_common()
    fo = sp["fold_official"].to_numpy()
    proper = fo >= 0
    org = sp["OrgId"].to_numpy()
    col = "m_ent_file_fp_min"
    nested = pd.read_parquet(PROCESSED_DIR / "memory_nested0.parquet", columns=[col])[col].to_numpy()
    mt = pd.read_parquet(PROCESSED_DIR / "memory_matched0.parquet", columns=["row", col])
    matched = np.full(len(sp), np.nan)
    matched[mt["row"].to_numpy()] = mt[col].to_numpy()
    q = [0, .05, .25, .5, .75, .95, 1]
    f0_41 = (fo == 0) & (org == 41)
    out = {"note": "docs/stage5_public_pipelines_design.md section 16; descriptive; train-file labels only",
           "orgid41_fold0_m_ent_file_fp_min": {
               "nested_quantiles": [round(float(v), 5) for v in np.nanquantile(nested[f0_41], q)],
               "matched_quantiles": [round(float(v), 5) for v in np.nanquantile(matched[f0_41], q)]}}
    sel = (fo == 0) & (matched < 0.01) & (matched > 0)
    ratio = nested[sel] / matched[sel]
    out["fold0_nested_over_matched_where_matched_below_0.01"] = {
        "incidents": int(sel.sum()), "median": round(float(np.median(ratio)), 3),
        "p05_p95": [round(float(v), 3) for v in np.quantile(ratio, [.05, .95])]}
    # our own out-of-fold predictions: TP incidents scored below 0.01 in near-pure-TP organizations
    yp, op, fp = y[proper], org[proper], fo[proper]
    g = pd.DataFrame({"o": op, "tp": yp == TP}).groupby("o")["tp"].agg(["mean", "size"])
    pure = g.index[(g["mean"] >= 0.95) & (g["size"] >= 100)]
    inpure = np.isin(op, pure)
    ours_out = {"near_pure_tp_organizations": int(len(pure))}
    for tag in ["lgbm__base+memory", "lgbm_tuned__base+memory"]:
        path = PROCESSED_DIR / "oof" / f"{tag}.npy"
        if not path.exists():
            continue
        p = np.load(path)[:, TP]
        ours_out[tag] = {"collapsed_per_fold": [int(((fp == k) & inpure & (yp == TP) & (p < 0.01)).sum()) for k in range(5)],
                         "tp_incidents_per_fold": [int(((fp == k) & (yp == TP)).sum()) for k in range(5)],
                         "orgid41_fold0_tp_median": round(float(np.median(p[(fp == 0) & (op == 41) & (yp == TP)])), 4)}
    out["our_oof"] = ours_out
    write_part("b4extra", out)


def reading_params(f1_best, base, target, best_vs_target_ci):
    gap = target - base
    closed = (f1_best - base) / gap
    if closed >= 0.7 and best_vs_target_ci[1] <= 0 <= best_vs_target_ci[2]:
        return "our content-only model was held back by its parameters"
    if closed < 0.3 and best_vs_target_ci[2] < 0:
        return "neither of two fixed settings closes 30% of the gap; parameters not excluded"
    return "partly, the rest unread"


def reading_geo(retained, target_minus_g_ci):
    if retained <= 0.3 and target_minus_g_ci[1] > 0:
        return "the lift rests on the geography codes"
    if retained >= 0.7:
        return "not the geography codes"
    return "partly"


GEO = ["CountryCode", "State", "City"]


def fu_baseparams():
    from src.models import run_cv
    for m in ["lgbm_tuned", "lgbm_bparams"]:
        if not (PROCESSED_DIR / "oof" / f"{m}__base.npy").exists():
            run_cv(m, "base")
    sp, y, R, y_row = load_baklizi()
    R_inc = R["inc"].to_numpy()
    n = len(sp)
    fo = sp["fold_official"].to_numpy()
    rf = fo[R_inc]
    proper = fo >= 0
    gpath = PUB / "official__B0mw-geo.npy"
    if not gpath.exists():
        w = row_weights(R_inc)
        cols = [c for c in B_SETS["content"] if c not in GEO]
        g = np.full((n, K), np.nan)
        for k in range(5):
            trm, tem = (rf >= 0) & (rf != k), rf == k
            te_inc = np.flatnonzero(fo == k)
            g[te_inc] = incident_mean(R_inc[tem], baklizi_fit_predict(R, y_row, trm, tem, cols, "multiclass", w), n)[te_inc]
            print("geo fold", k, flush=True)
        np.save(gpath, g[proper].astype(np.float32))
    yp, fp, op = y[proper], fo[proper], sp["OrgId"].to_numpy()[proper]
    P = {"our base": np.load(PROCESSED_DIR / "oof" / "lgbm__base.npy"),
         "T (lgbm_tuned)": np.load(PROCESSED_DIR / "oof" / "lgbm_tuned__base.npy"),
         "P (Baklizi parameters)": np.load(PROCESSED_DIR / "oof" / "lgbm_bparams__base.npy"),
         "B0mw": np.load(PUB / "official__B0mw.npy").astype(float),
         "G (B0mw without geography)": np.load(gpath).astype(float)}
    out = {"note": "docs/stage5_public_pipelines_design.md section 18; post hoc; train-file labels only", "arms": {}, "pairs": {}}
    for a, p in P.items():
        out["arms"][a] = {"macro_f1": round(macro_f1(yp, p.argmax(1)), 4),
                          "macro_f1_per_fold": [round(macro_f1(yp[fp == k], p[fp == k].argmax(1)), 4) for k in range(5)],
                          "tp_auc": round(float(roc_auc_score(yp == TP, p[:, TP])), 4)}

    def pair(a, b):
        d = paired_bootstrap(yp, P[a].argmax(1), P[b].argmax(1), clusters=op, n_boot=N_BOOT)
        out["pairs"][f"{a} - {b}, macro-F1"] = [round(d["estimate"], 4), round(d["ci_low"], 4), round(d["ci_high"], 4)]
        out["pairs"][f"{a} - {b}, TP-AUC"] = auc_pair(yp, P[a][:, TP], P[b][:, TP], op)
        return out["pairs"][f"{a} - {b}, macro-F1"]
    for a in ["T (lgbm_tuned)", "P (Baklizi parameters)", "G (B0mw without geography)"]:
        pair(a, "our base")
    A_ = out["arms"]
    best = max(["T (lgbm_tuned)", "P (Baklizi parameters)"], key=lambda a: A_[a]["macro_f1"])
    ci_best = pair(best, "B0mw")
    ci_geo = pair("B0mw", "G (B0mw without geography)")
    base_f1, target = A_["our base"]["macro_f1"], A_["B0mw"]["macro_f1"]
    retained = (A_["G (B0mw without geography)"]["macro_f1"] - base_f1) / (target - base_f1)
    out["best_parameter_arm"] = best
    out["closed_share_best"] = round((A_[best]["macro_f1"] - base_f1) / (target - base_f1), 3)
    out["geography_retained_share"] = round(retained, 3)
    out["readings"] = {"parameters": reading_params(A_[best]["macro_f1"], base_f1, target, ci_best),
                       "geography": reading_geo(retained, ci_geo)}
    write_part("baseparams", out)


def reading_column(retained, g_minus_x_ci):
    if retained <= 0.3 and g_minus_x_ci[1] > 0:
        return "the column carries the lift"
    if retained >= 0.7:
        return "not the column"
    return "partly"


def fu_alertcount():
    sp, y, R, y_row = load_baklizi()
    R_inc = R["inc"].to_numpy()
    n = len(sp)
    fo = sp["fold_official"].to_numpy()
    rf = fo[R_inc]
    proper = fo >= 0
    w = row_weights(R_inc)
    base_cols = [c for c in B_SETS["content"] if c not in GEO]
    arms = {"G-a (without n_rows_alert)": ("B0mw-geo-alert", [c for c in base_cols if c != "n_rows_alert"], False),
            "G-h (without hour)": ("B0mw-geo-hour", [c for c in base_cols if c != "hour"], False),
            "G-ah (without both)": ("B0mw-geo-alert-hour", [c for c in base_cols if c not in ("n_rows_alert", "hour")], False),
            "G-w (within-incident alert count)": ("B0mw-geo-within", base_cols, True)}
    within = R.groupby(["inc", "AlertId"])["inc"].transform("size").to_numpy(np.float32)

    def fit_arm(cols, within_count, model_seed=None):
        Rx = R
        if within_count:
            Rx = R.copy()
            Rx["n_rows_alert"] = within
        g = np.full((n, K), np.nan)
        for k in range(5):
            trm, tem = (rf >= 0) & (rf != k), rf == k
            te_inc = np.flatnonzero(fo == k)
            g[te_inc] = incident_mean(R_inc[tem], baklizi_fit_predict(Rx, y_row, trm, tem, cols, "multiclass", w,
                                                                    model_seed=model_seed), n)[te_inc]
        return g[proper].astype(np.float32)

    P = {}
    for a, (tag, cols, wc) in arms.items():
        path = PUB / f"official__{tag}.npy"
        if not path.exists():
            np.save(path, fit_arm(cols, wc))
            print(a, "done", flush=True)
        P[a] = np.load(path).astype(float)
    gname = "G (B0mw without geography)"
    P[gname] = np.load(PUB / "official__B0mw-geo.npy").astype(float)
    P["our base"] = np.load(PROCESSED_DIR / "oof" / "lgbm__base.npy")
    yp, fp, op = y[proper], fo[proper], sp["OrgId"].to_numpy()[proper]
    out = {"note": "docs/stage5_public_pipelines_design.md section 21; post hoc; train-file labels only", "arms": {}, "pairs": {}}

    def summ(p):
        return {"macro_f1": round(macro_f1(yp, p.argmax(1)), 4),
                "macro_f1_per_fold": [round(macro_f1(yp[fp == k], p[fp == k].argmax(1)), 4) for k in range(5)],
                "tp_auc": round(float(roc_auc_score(yp == TP, p[:, TP])), 4)}
    for a, p in P.items():
        out["arms"][a] = summ(p)

    def pair(a, b, pa=None, label=None):
        pa = P[a] if pa is None else pa
        d = paired_bootstrap(yp, pa.argmax(1), P[b].argmax(1), clusters=op, n_boot=N_BOOT)
        key = label or f"{a} - {b}"
        out["pairs"][f"{key}, macro-F1"] = [round(d["estimate"], 4), round(d["ci_low"], 4), round(d["ci_high"], 4)]
        out["pairs"][f"{key}, TP-AUC"] = auc_pair(yp, pa[:, TP], P[b][:, TP], op)
        return out["pairs"][f"{key}, macro-F1"]
    base_f1, g_f1 = out["arms"]["our base"]["macro_f1"], out["arms"][gname]["macro_f1"]
    out["readings"] = {}
    for a, (tag, cols, wc) in arms.items():
        pair(a, "our base")
        d = paired_bootstrap(yp, P[gname].argmax(1), P[a].argmax(1), clusters=op, n_boot=N_BOOT)
        ci = [round(d["estimate"], 4), round(d["ci_low"], 4), round(d["ci_high"], 4)]
        out["pairs"][f"{gname} - {a}, macro-F1"] = ci
        retained = (out["arms"][a]["macro_f1"] - base_f1) / (g_f1 - base_f1)
        out["arms"][a]["retained_share"] = round(retained, 3)
        reading = reading_column(retained, ci)
        if min(abs(retained - 0.3), abs(retained - 0.7)) < 0.2:
            path1 = PUB / f"official__{tag}__mseed1.npy"
            if not path1.exists():
                np.save(path1, fit_arm(cols, wc, model_seed=1))
            p1 = np.load(path1).astype(float)
            f1_1 = round(macro_f1(yp, p1.argmax(1)), 4)
            d1 = paired_bootstrap(yp, P[gname].argmax(1), p1.argmax(1), clusters=op, n_boot=N_BOOT)
            ci1 = [round(d1["estimate"], 4), round(d1["ci_low"], 4), round(d1["ci_high"], 4)]
            r1 = (f1_1 - base_f1) / (g_f1 - base_f1)
            reading1 = reading_column(r1, ci1)
            out["arms"][a]["model_seed_1"] = {"macro_f1": f1_1, "retained_share": round(r1, 3), "G_minus_X": ci1,
                                              "reading": reading1}
            if reading1 != reading:
                reading = "seed-sensitive"
        out["readings"][a] = reading
    ra, rw = out["readings"]["G-a (without n_rows_alert)"], out["readings"]["G-w (within-incident alert count)"]
    lo_a = out["pairs"]["G-a (without n_rows_alert) - our base, macro-F1"][1]
    if ra == "the column carries the lift" and rw in ("the column carries the lift", "partly"):
        h1 = "cross-incident part carries it: cite 0.683 next to G-a as the row-level figure without alert recurrence"
    elif ra == "the column carries the lift" and rw == "not the column":
        h1 = "within-incident count suffices: cite G-w as the row-level content-only figure"
    elif ra == "partly":
        h1 = "cite both G (with the cross-incident count) and G-a (without it)"
    elif ra == "not the column" and lo_a > 0:
        h1 = "cite G-a as the row-level content-only figure"
    else:
        h1 = "no H1 rule applies (seed-sensitive or other)"
    out["h1_rule"] = h1
    write_part("alertcount", out)


def reading_split(share_r, ci_r_b0, ci_o_r, g2):
    if share_r >= 0.7 and ci_r_b0[1] > 0 and ci_o_r[1] <= 0 <= ci_o_r[2]:
        return "a rare / frequent organization split reproduces the OrgId gain"
    if ci_r_b0[2] < 0.5 * g2:
        return "not reproduced"
    return "partly"


def reading_rw(ci_r_s, share_s, share_rs):
    if ci_r_s[1] <= 0 <= ci_r_s[2] and share_s >= 0.7:
        return "incident size suffices (W)"
    if ci_r_s[1] > 0 and share_rs >= 0.3:
        return "organization rarity adds beyond incident size (R)"
    return "the rare / frequent split and incident size are not separable"


def rare_flag_transform(Xs, Xp, samp, sc):
    Xs, Xp = Xs.copy(), Xp.copy()
    Xs["org_frequent"] = (Xs["OrgId"] != B_VOCAB).astype(np.int8)
    Xp["org_frequent"] = (Xp["OrgId"] != B_VOCAB).astype(np.int8)
    return Xs.drop(columns=["OrgId"]), Xp.drop(columns=["OrgId"])


def size_flag_transform_factory(inc_rows):
    """Flag 'incident has at least T rows', T set on the sample so its 0 side matches the rare-organization share."""
    info = {}

    def tf(Xs, Xp, samp, sc):
        Xs, Xp = Xs.copy(), Xp.copy()
        share0 = float((Xs["OrgId"] == B_VOCAB).mean())
        size = inc_rows[samp]
        T = float(np.quantile(size, share0))
        Xs["incident_large"] = (size >= T).astype(np.int8)
        Xp["incident_large"] = np.zeros(len(Xp), np.int8)
        info.setdefault("T", []).append(T)
        info.setdefault("share0_target", []).append(round(share0, 4))
        info.setdefault("share0_actual", []).append(round(float((size < T).mean()), 4))
        return Xs.drop(columns=["OrgId"]), Xp.drop(columns=["OrgId"])
    return tf, info


def fu_rareorg():
    sp, y, R, y_row = load_baklizi()
    R_inc = R["inc"].to_numpy()
    n = len(sp)
    inc_rows = pd.Series(R_inc).map(pd.Series(R_inc).value_counts()).to_numpy()
    org_all = sp["OrgId"].to_numpy()
    out = {"note": "docs/stage5_public_pipelines_design.md section 22; post hoc; train-file labels only", "draws": {}}
    split_r, rw_r = [], []
    for seed, proto, col in DRAWS:
        fold = sp[col].to_numpy()
        rf = fold[R_inc]
        proper = fold >= 0
        size_tf, size_info = size_flag_transform_factory(inc_rows)
        arms = {"B0o": (B_SETS["content"] + ["OrgId"], None), "B0r": (B_SETS["content"] + ["OrgId"], rare_flag_transform),
                "B0s": (B_SETS["content"] + ["OrgId"], size_tf)}

        def fit_arm(a, model_seed=None):
            cols, tf = arms[a]
            pr = np.full(n, np.nan)
            for k in range(5):
                trm, tem = (rf >= 0) & (rf != k), rf == k
                te_inc = np.flatnonzero(fold == k)
                sc = baklizi_fit_predict(R, y_row, trm, tem, cols, "binary", None, model_seed=model_seed, transform=tf)
                pr[te_inc] = incident_max(R_inc[tem], sc, n)[te_inc]
            return pr[proper].astype(np.float32)
        P = {}
        for a in arms:
            path = PUB / f"{proto}__{a}.npy"
            if not path.exists():
                np.save(path, fit_arm(a))
                print(proto, a, "done", flush=True)
            P[a] = np.load(path).astype(float)
        for a in ["B0", "B2-ids"]:
            P[a] = np.load(PUB / f"{proto}__{a}.npy").astype(float)
        yp, fp, op = y[proper], fold[proper], org_all[proper]
        t = {a: auc(yp, p) for a, p in P.items()}
        pairs = {}
        for a, b in [("B0o", "B0"), ("B0r", "B0"), ("B0s", "B0"), ("B0o", "B0r"), ("B0r", "B0s"), ("B2-ids", "B0o")]:
            pairs[f"{a} - {b}"] = pair_entry(yp, P[a], P[b], op, fp)
        g2 = t["B0o"] - t["B0"]
        sh = {a: round((t[a] - t["B0"]) / g2, 3) if g2 else None for a in ["B0r", "B0s"]}
        sh_rs = round((t["B0r"] - t["B0s"]) / g2, 3) if g2 else None
        r_split = reading_split(sh["B0r"], pairs["B0r - B0"]["pooled"], pairs["B0o - B0r"]["pooled"], g2)
        r_rw = reading_rw(pairs["B0r - B0s"]["pooled"], sh["B0s"], sh_rs)
        seed_check = {}
        for a, share in [("B0r", sh["B0r"]), ("B0s", sh["B0s"])]:
            if share is not None and min(abs(share - 0.3), abs(share - 0.7)) < 0.2:
                path1 = PUB / f"{proto}__{a}__mseed1.npy"
                if not path1.exists():
                    np.save(path1, fit_arm(a, model_seed=1))
                p1 = np.load(path1).astype(float)
                seed_check[a] = {"tp_auc_model_seed_1": auc(yp, p1),
                                 "share_model_seed_1": round((auc(yp, p1) - t["B0"]) / g2, 3)}
        if "B0r" in seed_check:
            s1 = seed_check["B0r"]["share_model_seed_1"]
            ci1 = auc_pair(yp, np.load(PUB / f"{proto}__B0r__mseed1.npy").astype(float), P["B0"], op)
            ci_o1 = auc_pair(yp, P["B0o"], np.load(PUB / f"{proto}__B0r__mseed1.npy").astype(float), op)
            if reading_split(s1, ci1, ci_o1, g2) != r_split:
                r_split = "seed-sensitive"
        if seed_check:
            p_r = np.load(PUB / f"{proto}__B0r__mseed1.npy").astype(float) if "B0r" in seed_check else P["B0r"]
            p_s = np.load(PUB / f"{proto}__B0s__mseed1.npy").astype(float) if "B0s" in seed_check else P["B0s"]
            ci_rs1 = auc_pair(yp, p_r, p_s, op)
            sh_s1 = (auc(yp, p_s) - t["B0"]) / g2
            sh_rs1 = (auc(yp, p_r) - auc(yp, p_s)) / g2
            if reading_rw(ci_rs1, sh_s1, sh_rs1) != r_rw:
                r_rw = "seed-sensitive"
        # descriptive: by the scored organization's size (incidents in train-proper), below vs above the median
        org_n = pd.Series(op).map(pd.Series(op).value_counts()).to_numpy()
        med = float(np.median(pd.Series(op).value_counts()))
        by_size = {}
        for name, m in [("small organizations", org_n <= med), ("large organizations", org_n > med)]:
            if (yp[m] == TP).any() and (yp[m] != TP).any():
                by_size[name] = {"incidents": int(m.sum()),
                                 "B0r - B0": round(auc(yp[m], P["B0r"][m]) - auc(yp[m], P["B0"][m]), 4),
                                 "B0o - B0": round(auc(yp[m], P["B0o"][m]) - auc(yp[m], P["B0"][m]), 4)}
        out["draws"][str(seed)] = {"tp_auc": t, "pairs": pairs, "G2": round(g2, 4), "shares": sh, "share_r_minus_s": sh_rs,
                                   "size_flag": size_info, "seed_check": seed_check, "by_scored_org_size": by_size,
                                   "reading_split": r_split, "reading_r_vs_w": r_rw}
        split_r.append(r_split)
        rw_r.append(r_rw)
        print(proto, out["draws"][str(seed)]["tp_auc"], r_split, r_rw, flush=True)

    def two_of_three(rs, labels):
        for lab in labels:
            if sum(r == lab for r in rs) >= 2:
                return lab
        return "mixed across draws"
    out["readings"] = {"split": two_of_three(split_r, ["a rare / frequent organization split reproduces the OrgId gain",
                                                       "not reproduced", "partly", "seed-sensitive"]),
                       "r_vs_w": two_of_three(rw_r, ["incident size suffices (W)",
                                                     "organization rarity adds beyond incident size (R)",
                                                     "the rare / frequent split and incident size are not separable",
                                                     "seed-sensitive"])}
    write_part("rareorg", out)

def fu_summary():
    res = {"design": "docs/stage5_public_pipelines_design.md section 11", "note": "train-file labels only"}
    for part in ["official", "draw0", "draw1", "draw2", "b4", "b4why", "b4path", "b4extra", "baseparams", "alertcount", "rareorg"]:
        f = part_file(part)
        res[part] = json.loads(f.read_text(encoding="utf-8")) if f.exists() else None
    if all(res[f"draw{s}"] for s in (1, 2)):
        rep = {}
        for key, ok in [("d (first sentence)", "weighted content reaches the identifier level"),
                        ("a (second sentence)", "add nothing beyond row weighting"), ("b (third sentence)", "OrgId carries the gain")]:
            hits = [s for s in (1, 2) if res[f"draw{s}"]["readings"][key[0]] == ok]
            rep[key] = {"new_draws_holding": hits, "wording": ("in three organization draws" if len(hits) == 2 else
                                                               f"on draws 0 and {hits[0]}; not on draw {3 - hits[0]}"
                                                               if len(hits) == 1 else
                                                               "on draw 0 only; not replicated on draws 1-2")}
        res["replication_on_new_draws"] = rep
    # per-fold macro-F1 of the official 3-class content arms against our base (claim check of section 12 item 1)
    sp, y, _ = load_common()
    fo = sp["fold_official"].to_numpy()
    proper = fo >= 0
    yp, fp = y[proper], fo[proper]
    base = np.load(PROCESSED_DIR / "oof" / "lgbm__base.npy")
    f1 = lambda p, k: macro_f1(yp[fp == k], p[fp == k].argmax(1))
    per = {"our base": [round(f1(base, k), 4) for k in range(5)]}
    diffs = {}
    for a in ["B0mw", "B0m", "S1"]:
        f = PUB / f"official__{a}.npy"
        if f.exists():
            p = np.load(f)
            per[a] = [round(f1(p, k), 4) for k in range(5)]
            diffs[f"{a} - our base"] = [round(per[a][k] - per["our base"][k], 4) for k in range(5)]
    res["official_macro_f1_per_fold"] = {"arms": per, "differences": diffs}
    FOLLOW.write_text(to_json(res, indent=1, default=float), encoding="utf-8")
    print(json.dumps(res.get("replication_on_new_draws"), indent=1))


def followup():
    part = sys.argv[2]
    if part.startswith("draw"):
        fu_draw(int(part[4:]))
    else:
        {"b4": fu_b4, "b4why": fu_b4why, "b4path": fu_b4path, "b4extra": fu_b4extra, "baseparams": fu_baseparams, "alertcount": fu_alertcount, "rareorg": fu_rareorg, "official": fu_official, "summary": fu_summary}[part]()

if __name__ == "__main__":
    {"features": build_features, "fidelity": fidelity, "official": official, "calib": calib, "org": org,
     "cause": cause, "cause2": cause2, "followup": followup}[sys.argv[1]]()
