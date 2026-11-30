"""Memory vs learning by protocol and slice: the lookup and the learned model on the same incidents, split by what
the model could have memorized from its own training rows.

Usage (from the repository root, after python -m src.final test and python -m src.temporal):
    python -m src.by_slice

Output: results/by_slice.csv / .json (one row per protocol x slice: n, share, macro-F1 and accuracy of lookup and
model, paired margin with CIs clustered by alert component and by organization; TP recall at the lookup's TP
precision), figures/by_slice_margins.png; data/processed/anchors.parquet (label-free incident anchors, cached).
No model is fit here: every prediction is read from data/processed/{oof,final,temporal}.

Slices (mutually exclusive, label-free, defined against the TRAINING ROWS of each protocol's model)
    duplicate      the same OrgId and the same set of evidence rows (content, not ids) as a training incident
    shared_alert   shares an (OrgId, AlertId) with a training incident, not a duplicate
    new_seen_key   neither, and its (OrgId, detector set) occurs among training incidents
    new_unseen_key neither, and its (OrgId, detector set) does not
new_seen_key + new_unseen_key = the earlier memory_free slice. On the official test the training rows are train-proper,
so these flags reproduce src.splits (checked). In CV a row's training rows are the other four folds (folds over alert
components: shared_alert is empty by construction, exact duplicates without a shared alert remain); in the temporal
protocol they are train-proper incidents graded by the cut at delay d.
Temporal rows get two more slicings of the same predictions (d = 0 and 7):
    rolling    against the scored row's ROLLING MEMORY references (train-proper incidents graded d days before the row's
               first day): a twin outside the training rows can still feed the memory features and the rolling lookup
    official   the official test slices (against all of train-proper): the same rows as "official test post", so the
               two protocols can be compared on identical rows
Near-duplicates (one evidence row different) count as new incidents.

Rows (model, reference; comparison rule of src.baselines)
    official CV            LightGBM base+memory, nested 5-fold OOF   vs lookup OOF
    official calibration   LightGBM, blind memory                     vs lookup plain
    official test          LightGBM Optuna-selected (pre-registered primary) and untuned, blind memory vs lookup plain
    official test post     untuned LightGBM, the test rows of June 13-17 (the temporal rows under the official protocol)
    temporal d0/d1/d3/d7   LightGBM fit at the cut (cut_oof training memory), test post   vs rolling lookup
TP recall at equal precision: the lookup is a hard rule, so its TP precision is the target.
    deployable  the P(TP) threshold is set on a validation set at the lookup's TP precision there (official: the
                calibration slice; temporal: train post, never trained on) and applied unchanged; recall and precision
                are then read on the scored cell. The number to cite.
    oracle      the threshold is read off the scored cell's own labels (src.temporal.recall_at_precision): a point of
                the cell's precision-recall curve, optimistic; shown for reference.
Concentration over organizations: net error reduction per org = incidents the model gets right and the lookup wrong
minus the reverse; share of the total from the top 5 orgs, the share of orgs (with any net change) that gain, and the
margin without the top 5 orgs (selected on the outcome: a concentration measure, not an estimate).
"""
import json
import time

import duckdb
import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from src.baselines import codes  # noqa: E402
from src.config import DB_PATH, PROCESSED_DIR, RESULTS_DIR  # noqa: E402
from src.final import lookups  # noqa: E402
from src.label_delay import CUT  # noqa: E402
from src.memory_sets import load_inc  # noqa: E402
from src.metrics import CLASSES, accuracy, macro_f1, paired_bootstrap  # noqa: E402
from src.models import file_tag, load_common, lookup_oof  # noqa: E402
from src.temporal import MAIN, recall_at_precision  # noqa: E402

SLICES = ["duplicate", "shared_alert", "new_seen_key", "new_unseen_key"]
N_BOOT = 1000
MIN_PLOT_N = 500                 # cells with fewer incidents stay in the table, not in the figure
TP = CLASSES.index("TruePositive")
ANCHORS = PROCESSED_DIR / "anchors.parquet"
EXCLUDED = ("Id", "OrgId", "IncidentId", "AlertId", "Timestamp", "IncidentGrade", "ActionGrouped", "ActionGranular",
            "Usage")


def build_anchors(sp):
    """Per (incident, alert) rows: iid, alert key code, content-hash code (OrgId x set of evidence rows)."""
    con = duckdb.connect(str(DB_PATH), read_only=True)
    cols = [r[0] for r in con.execute("DESCRIBE train_clean").fetchall()]
    content = ", ".join(c for c in cols if c not in EXCLUDED)          # the same rule as src.splits
    parts = []
    for split, table in [("train", "train_clean"), ("test", "test_clean")]:
        h = con.execute(f"""SELECT OrgId, IncidentId, hash(list_sort(list_distinct(list(hash({content}))))) ch
                            FROM {table} GROUP BY ALL""").df()
        a = con.execute(f"SELECT DISTINCT OrgId, IncidentId, AlertId FROM {table}").df()
        a = a.merge(h, on=["OrgId", "IncidentId"]).assign(split=split)
        parts.append(a)
    con.close()
    a = pd.concat(parts, ignore_index=True)
    a = a.merge(sp[["iid", "split", "OrgId", "IncidentId"]], on=["split", "OrgId", "IncidentId"], how="inner")
    out = pd.DataFrame({"iid": a["iid"].to_numpy(), "alert": codes(a["OrgId"].to_numpy(), a["AlertId"].to_numpy()),
                        "content": codes(a["OrgId"].to_numpy(), a["ch"].to_numpy())})
    out.to_parquet(ANCHORS, index=False)
    return out


def load_anchors(sp):
    if ANCHORS.exists() and ANCHORS.stat().st_mtime > (PROCESSED_DIR / "splits.parquet").stat().st_mtime:
        return pd.read_parquet(ANCHORS)
    return build_anchors(sp)


class Slicer:
    def __init__(self, sp, sig):
        a = load_anchors(sp)
        self.n = len(sp)
        self.a_iid, self.a_alert = a["iid"].to_numpy(), a["alert"].to_numpy()
        content = np.full(self.n, -1)
        content[self.a_iid] = a["content"].to_numpy()                 # one content hash per incident
        assert (content >= 0).all()
        self.content = content
        self.key = codes(sp["OrgId"].to_numpy(), sig)

    def flags(self, train, scored):
        """Slice name per row of `scored` (bool masks over all incidents)."""
        in_train = np.zeros(self.a_alert.max() + 1, bool)
        in_train[self.a_alert[train[self.a_iid]]] = True
        shares = np.bincount(self.a_iid, weights=in_train[self.a_alert], minlength=self.n) > 0
        dup = np.isin(self.content, np.unique(self.content[train]))
        seen = np.isin(self.key, np.unique(self.key[train]))
        name = np.where(dup, "duplicate", np.where(shares, "shared_alert",
                                                   np.where(seen, "new_seen_key", "new_unseen_key")))
        out = np.full(self.n, "", dtype=object)
        out[scored] = name[scored]
        return out, shares, dup, seen

    def flags_rolling(self, ref, delay, scored, first_day, last_day):
        """Slices against each scored row's rolling-memory references: ref incidents with last_day + delay < the row's
        first_day (the visibility rule of src.memory delay mode)."""
        big = np.iinfo(np.int64).max // 2

        def min_day(keys, days):
            m = np.full(keys.max() + 1, big)
            np.minimum.at(m, keys, days)
            return m

        a_ref = ref[self.a_iid]
        alert_day = np.full(self.a_alert.max() + 1, big)
        np.minimum.at(alert_day, self.a_alert[a_ref], last_day[self.a_iid[a_ref]])
        hit = alert_day[self.a_alert] + delay < first_day[self.a_iid]
        shares = np.bincount(self.a_iid, weights=hit, minlength=self.n) > 0
        content_day = np.full(self.content.max() + 1, big)
        np.minimum.at(content_day, self.content[ref], last_day[ref])
        key_day = np.full(self.key.max() + 1, big)
        np.minimum.at(key_day, self.key[ref], last_day[ref])
        dup = content_day[self.content] + delay < first_day
        seen = key_day[self.key] + delay < first_day
        name = np.where(dup, "duplicate", np.where(shares, "shared_alert",
                                                   np.where(seen, "new_seen_key", "new_unseen_key")))
        out = np.full(self.n, "", dtype=object)
        out[scored] = name[scored]
        return out


def threshold_at_precision(yt, p_tp, precision):
    """Lowest P(TP) cut that keeps TP precision >= target when the highest-P(TP) incidents are called TP."""
    order = np.argsort(-p_tp, kind="stable")
    prec = (yt[order] == TP).cumsum() / np.arange(1, len(order) + 1)
    ok = np.flatnonzero(prec >= precision)
    return float(p_tp[order][ok[-1]]) if len(ok) else 1.0


def tp_precision(yt, pred):
    return float(((pred == TP) & (yt == TP)).sum() / max((pred == TP).sum(), 1))


def org_concentration(yt, model, look, orgs):
    net = pd.Series((model == yt).astype(int) - (look == yt).astype(int)).groupby(orgs).sum()
    total = int(net.sum())
    top = net.sort_values(ascending=False).head(5)
    moved = net[net != 0]
    return {"net_fixed": total, "top5_org_share": round(float(top.sum() / total), 3) if total > 0 else None,
            "top_org": int(top.index[0]), "top_org_net": int(top.iloc[0]),
            "orgs_gaining_share": round(float((moved > 0).mean()), 3) if len(moved) else None,
            "orgs_moved": int(len(moved))}, set(top.index)


def cell(y, model, look, proba, comp, org, org_id, m, thr):
    yt = y[m]
    r = {"n": int(m.sum()), "lookup_f1": round(macro_f1(yt, look[m]), 4), "model_f1": round(macro_f1(yt, model[m]), 4),
         "acc_lookup": round(accuracy(yt, look[m]), 4), "acc_model": round(accuracy(yt, model[m]), 4)}
    for cl_name, cl in [("comp", comp), ("org", org)]:
        d = paired_bootstrap(yt, model[m], look[m], clusters=cl[m], n_boot=N_BOOT)
        r["margin"] = round(d["estimate"], 4)
        r[f"ci_{cl_name}"] = [round(d["ci_low"], 4), round(d["ci_high"], 4)]
    lp = tp_precision(yt, look[m])
    n_tp = max((yt == TP).sum(), 1)
    r["lookup_tp_precision"] = round(lp, 4)
    r["lookup_tp_recall"] = round(float(((look[m] == TP) & (yt == TP)).sum() / n_tp), 4)
    if thr is not None:
        called = np.where(proba[m, TP] >= thr, TP, -1)
        r["model_tp_precision_deployable"] = round(tp_precision(yt, called), 4)
        r["model_tp_recall_deployable"] = round(float(((called == TP) & (yt == TP)).sum() / n_tp), 4)
    r["model_tp_recall_oracle"] = recall_at_precision(yt, proba[m, TP], lp)
    conc, top5 = org_concentration(yt, model[m], look[m], org_id[m])
    r.update(conc)
    keep = ~np.isin(org_id[m], list(top5))
    r["margin_without_top5_orgs"] = (round(macro_f1(yt[keep], model[m][keep]) - macro_f1(yt[keep], look[m][keep]), 4)
                                     if keep.sum() else None)
    return r


def main():
    start = time.time()
    sp, y, _ = load_common()
    _, sig = load_inc()
    n = len(sp)
    comp = sp["component_all"].to_numpy()
    org = codes(sp["OrgId"].to_numpy())
    fold = sp["fold_official"].to_numpy()
    proper = fold >= 0
    test = (sp["split"] == "test").to_numpy()
    calib = sp["calib"].to_numpy()
    post = sp["first_day"].to_numpy() >= CUT
    ld = sp["last_day"].to_numpy()
    sl = Slicer(sp, sig)
    print(f"anchors ready {time.time() - start:.0f} s", flush=True)

    # check: the official test flags reproduce src.splits
    name_test, shares, dup, seen = sl.flags(proper, test)
    assert (shares[test] == sp.loc[test, "shares_alert"].to_numpy()).all()
    assert (dup[test] == sp.loc[test, "duplicate"].to_numpy()).all()
    assert (seen[test] == sp.loc[test, "seen_org_sig"].to_numpy()).all()

    def full(rows_mask, arr):
        out = np.full((n, len(CLASSES)), np.nan, np.float32)
        out[np.flatnonzero(rows_mask)] = arr
        return out

    def hard(proba):
        return np.where(np.isnan(proba[:, 0]), -1, np.nan_to_num(proba).argmax(1))

    fd = sp["first_day"].to_numpy()
    org_id = sp["OrgId"].to_numpy()

    def thr_from(src_mask, proba, look):
        """P(TP) threshold set on a validation set at the lookup's TP precision there."""
        ys = y[src_mask]
        return threshold_at_precision(ys, proba[src_mask, TP], tp_precision(ys, look[src_mask]))

    protocols = []                    # (label, model, slicing, scored mask, slice names, proba, lookup, threshold)
    # official CV: each fold's training rows = the other folds
    name_cv = np.full(n, "", dtype=object)
    for k in range(5):
        nk, *_ = sl.flags(proper & (fold != k), proper & (fold == k))
        name_cv[fold == k] = nk[fold == k]
    look_oof = lookup_oof(sp, y)
    p = full(proper, np.load(PROCESSED_DIR / "oof" / "lgbm__base+memory.npy"))
    protocols.append(("official CV (OOF)", "lgbm", "training", proper, name_cv, p, look_oof, None))
    # official calibration and test
    name_cal, *_ = sl.flags(proper, calib)
    look_cal, _ = lookups(sp, y, sig, calib)
    p = full(calib, np.load(PROCESSED_DIR / "final" / "calib__lgbm__blind.npy"))
    protocols.append(("official calibration", "lgbm", "training", calib, name_cal, p, look_cal, None))
    look_test, _ = lookups(sp, y, sig, test)
    thr_info = {}
    for model in ["lgbm_tuned", "lgbm"]:
        pc = full(calib, np.load(PROCESSED_DIR / "final" / f"calib__{model}__blind.npy"))
        thr = thr_from(calib, pc, look_cal)
        thr_info[f"official {model}"] = {"set_on": "calibration", "threshold": round(thr, 4),
                                         "lookup_tp_precision_there": round(tp_precision(y[calib], look_cal[calib]), 4)}
        p = full(test, np.load(PROCESSED_DIR / "final" / f"test__{model}__blind.npy"))
        protocols.append(("official test", model, "training", test, name_test, p, look_test, thr))
    protocols.append(("official test post", "lgbm", "training", test & post, name_test, p, look_test, thr))
    # temporal: model fit at the cut on rows graded by then; slices against those rows
    t_idx = np.load(PROCESSED_DIR / "temporal" / "targets.npy")
    train_post = proper & post
    for d in [0, 1, 3, 7]:
        train_d = proper & (ld + d < CUT)
        name_d, *_ = sl.flags(train_d, test & post)
        p = full(np.isin(np.arange(n), t_idx),
                 np.load(PROCESSED_DIR / "temporal" / f"d{d}__{MAIN[0]}__{file_tag(MAIN[1])}.npy"))
        look = np.full(n, -1)
        look[t_idx] = np.load(PROCESSED_DIR / "temporal" / f"d{d}__lookup.npy")
        thr = thr_from(train_post, p, look)              # train post = the temporal validation set
        thr_info[f"temporal d{d}"] = {"set_on": "train post", "threshold": round(thr, 4),
                                      "lookup_tp_precision_there": round(tp_precision(y[train_post],
                                                                                      look[train_post]), 4)}
        label = f"temporal d{d} (test post)"
        protocols.append((label, "lgbm", "training", test & post, name_d, p, look, thr))
        if d in (0, 7):
            protocols.append((label, "lgbm", "rolling", test & post,
                              sl.flags_rolling(proper, d, test & post, fd, ld), p, look, thr))
            protocols.append((label, "lgbm", "official", test & post, name_test, p, look, thr))

    rows = []
    for label, model, slicing, scored, names, proba, look, thr in protocols:
        pred = hard(proba)
        assert (pred[scored] >= 0).all() and (look[scored] >= 0).all()
        for s in ["all"] + SLICES + ["new_any"]:
            m = scored & (np.ones(n, bool) if s == "all" else
                          np.isin(names, ["new_seen_key", "new_unseen_key"]) if s == "new_any" else names == s)
            if m.sum() == 0:
                rows.append({"protocol": label, "model": model, "slicing": slicing, "slice": s, "n": 0, "share": 0.0})
                continue
            r = {"protocol": label, "model": model, "slicing": slicing, "slice": s,
                 "share": round(m.sum() / scored.sum(), 4), **cell(y, pred, look, proba, comp, org, org_id, m, thr)}
            rows.append(r)
            print({k: v for k, v in r.items() if "tp" not in k and "org" not in k}, flush=True)
    res = pd.DataFrame(rows)
    res.to_csv(RESULTS_DIR / "by_slice.csv", index=False)
    out = {"slices": SLICES + ["new_any = new_seen_key + new_unseen_key"],
           "slice_reference": "training rows of each protocol's model (CV: other folds; official: train-proper; "
                              "temporal: train-proper graded by the cut at delay d); temporal d0/d7 also against "
                              "rolling-memory references and with the official slices",
           "tp_thresholds": thr_info, "n_boot": N_BOOT, "table": rows, "seconds": round(time.time() - start, 1)}
    (RESULTS_DIR / "by_slice.json").write_text(json.dumps(out, indent=1, default=float), encoding="utf-8")
    plot(res[res["slicing"] == "training"])
    wide = res.assign(cellv=res.apply(lambda r: "" if r["n"] == 0 else
                                      f"{r['lookup_f1']:.3f}/{r['model_f1']:.3f} {r['margin']:+.3f}", axis=1))
    print(wide.pivot_table(index=["protocol", "model", "slicing"], columns="slice", values="cellv", aggfunc="first",
                           sort=False).to_string())
    print(f"{time.time() - start:.0f} s")


def plot(res):
    order = ["all"] + SLICES
    colors = {"all": "#222222", "duplicate": "#c05621", "shared_alert": "#d69e2e", "new_seen_key": "#2b6cb0",
              "new_unseen_key": "#6b46c1"}
    groups = res[["protocol", "model"]].drop_duplicates().to_numpy().tolist()
    fig, ax = plt.subplots(figsize=(9, 0.55 * len(groups) * 1.6 + 1))
    yy, ticks, labeled = 0.0, [], set()
    for prot, model in groups:
        sub = res[(res["protocol"] == prot) & (res["model"] == model)].set_index("slice")
        for j, s in enumerate(order):
            if s not in sub.index or sub.loc[s, "n"] < MIN_PLOT_N:
                continue
            r = sub.loc[s]
            yv = yy + j * 0.17
            ax.errorbar(r["margin"], yv, xerr=[[r["margin"] - r["ci_comp"][0]], [r["ci_comp"][1] - r["margin"]]],
                        fmt="o", ms=4, color=colors[s], label=None if s in labeled else s)
            labeled.add(s)
        ticks.append((yy + 0.34, f"{prot}" + (" (tuned)" if model == "lgbm_tuned" else "")))
        yy += 1.2
    ax.axvline(0, color="#888888", lw=1)
    ax.set_yticks([t[0] for t in ticks], [t[1] for t in ticks], fontsize=8)
    ax.invert_yaxis()
    ax.set_xlabel(f"macro-F1, model minus lookup (95% CI, alert-component clusters; cells with n >= {MIN_PLOT_N})")
    ax.legend(fontsize=7, loc="lower right")
    ax.grid(axis="x", alpha=0.3)
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "figures" / "by_slice_margins.png", dpi=130)


if __name__ == "__main__":
    main()
