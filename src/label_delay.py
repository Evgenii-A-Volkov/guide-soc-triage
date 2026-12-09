"""What memory does a SOC actually have? The lookup ladder when labels can come only from the past.

Usage (from the repository root, after python -m src.baselines):
    python -m src.label_delay
    python -m src.label_delay figure    # redraw label_delay_curve.png from results/label_delay_days.csv

Output: results/label_delay.json, results/label_delay.csv (one row per memory x delay x model x evaluation set),
results/label_delay_days.csv (per-day curve) and results/figures/label_delay_curve.png.

The random official split lets a test incident use labels of train incidents from the same days, even from
later days. A SOC grading an incident on day t knows only grades given before t. Here every count of the lookup
comes from src.memory.past_counts: a reference incident (labeled, train-proper) is visible to a target iff
reference.last_day + d < target.first_day, for d = 0, 1, 3, 7 days of label delay. GUIDE has no grading time, so
d = 0 ("graded by the day after the last evidence") is an assumption; the d scale shows how much rests on it.
The smoothing prior and the "global" fallback are past-only too. Models and alpha are those of src.baselines.
References are train-proper only, about 63% of the labels a real SOC would hold, so coverage is conservative.
The target's detector set is its whole-incident set (known at its last day) while visibility starts at its
first day; 2% of post incidents span more than one day.

Memories
    official OOF       the random-split reference (fold mode, alert-component folds): what stage 1 reported
    official plain     test rows only: references = all of train-proper, as in baselines "test plain"
    rolling d          every train-proper label that is d days old (the SOC keeps learning after the cut)
    rolling d=0, component-blind   rolling d = 0 without earlier references of the target's own alert component:
                       separates "lost same-day / future labels" from "gained past component memory"
    window d           rolling d = 0 but only references whose last day is >= first busy day + d: the same NUMBER of
                       history days as delay d gives, but fresh labels - separates staleness from history length
    frozen d           only labels of train-proper incidents that started AND ended before the cut (June 12),
                       also d days old: a system frozen at the cut, the temporal protocol of the project
Evaluation sets
    train post         train-proper incidents that start June 13-17 (development numbers)
    train post w/o Jun 13   the same without the June 13 detector-0 storm day (sensitivity)
    test post          official test incidents that start June 13-17 (results table)
Paired bootstrap of (official - past-only) lookup macro-F1 on the same incidents, clustered by alert component and
by organization. Coverage: share of targets with a visible reference of the same (org, signature), org, alert.
Per-day curve: lookup macro-F1 of train-proper incidents by first day.
"""
import json
import sys
import time

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from src.baselines import K, codes, evaluate, hierarchy, level_counts, majority_backoff  # noqa: E402
from src.config import PROCESSED_DIR, RESULTS_DIR, to_json  # noqa: E402
from src.memory import build_links, incident_index, past_counts, past_prior  # noqa: E402
from src.metrics import CLASSES, macro_f1, paired_bootstrap  # noqa: E402
from src.splits import DAY0, TEMPORAL_CUT_DAY  # noqa: E402

DELAYS = [0, 1, 3, 7]
CUT = (pd.Timestamp(TEMPORAL_CUT_DAY) - DAY0).days + 1     # first post day (June 13 = 12)
STORM_DAY = (pd.Timestamp("2024-06-13") - DAY0).days       # the detector-0 storm (EDA section 5)
BUSY_MIN = 10_000                                          # a "busy" day: >= 10k train-proper incidents start
N_BOOT = 1000


def past_levels(keys, y, ref, last_day, first_day, delay, targets, comp=None):
    """Past-only reference counts at every level for the target rows, and the past prior.
    comp: also remove references of the target's own alert component (component-blind variant)."""
    avail = last_day[ref] + delay + 1
    t = np.flatnonzero(targets)
    lv = {name: np.zeros((len(y), K)) for name in keys}
    for name, k in keys.items():
        lv[name][t] = past_counts(k[ref], y[ref], avail, k[t], first_day[t])
        if comp is not None:
            ck = codes(comp, k)
            lv[name][t] -= past_counts(ck[ref], y[ref], avail, ck[t], first_day[t])
    prior = np.tile(np.full(K, 1 / K), (len(y), 1))
    prior[t] = past_prior(y[ref], avail, first_day[t])
    return lv, prior


def predictions(lv, prior, alpha):
    probs = hierarchy(lv, prior, alpha)
    fallback = prior.argmax(axis=1)
    return {
        "global": (fallback, prior),
        "org": (np.where(lv["org"].sum(1) > 0, lv["org"].argmax(1), fallback), probs["org"]),
        "signature": (np.where(lv["sig"].sum(1) > 0, lv["sig"].argmax(1), fallback), probs["sig"]),
        "lookup": (majority_backoff(lv, prior), None),
        "smoothed": (probs["org_sig"].argmax(1), probs["org_sig"]),
    }


def alert_coverage(sp, ref, delay, targets):
    """Per incident: does any visible reference share an (OrgId, AlertId) with it?"""
    al = build_links("alert", incident_index())
    ld, fd = sp["last_day"].to_numpy(), sp["first_day"].to_numpy()
    r = al[ref[al["iid"].to_numpy()]]
    t = al[targets[al["iid"].to_numpy()]]
    n = past_counts(r["key"].to_numpy(), np.zeros(len(r), int), ld[r["iid"].to_numpy()] + delay + 1,
                    t["key"].to_numpy(), fd[t["iid"].to_numpy()], k=1)[:, 0]
    # a reference that is the target itself cannot be visible (last_day >= first_day), so no self-match
    has = np.zeros(len(sp), bool)
    has[t["iid"].to_numpy()[n > 0]] = True
    return has


def main():
    start = time.time()
    sp = pd.read_parquet(PROCESSED_DIR / "splits.parquet")
    sig = pd.read_parquet(PROCESSED_DIR / "features.parquet", columns=["signature"])["signature"].to_numpy()
    alpha = json.loads((RESULTS_DIR / "baselines.json").read_text(encoding="utf-8"))["alpha"]
    y = sp["y"].map({c: i for i, c in enumerate(CLASSES)}).fillna(-1).astype(int).to_numpy()
    y0 = np.maximum(y, 0)
    first_day, last_day = sp["first_day"].to_numpy(), sp["last_day"].to_numpy()
    fold = sp["fold_official"].to_numpy()
    proper = fold >= 0
    test = (sp["split"] == "test").to_numpy()
    post = first_day >= CUT
    frozen_ref = proper & (sp["period"] == "pre").to_numpy() & ~sp["spans_cut"].to_numpy()
    day_n = pd.Series(first_day[proper]).value_counts().sort_index()
    busy = day_n[day_n >= BUSY_MIN].index
    first_busy = int(busy.min())
    keys = {"org": codes(sp["OrgId"].to_numpy()), "sig": codes(sig),
            "org_sig": codes(sp["OrgId"].to_numpy(), sig)}
    comp_all = sp["component_all"].to_numpy()
    clusters = comp_all
    org_code = codes(sp["OrgId"].to_numpy())
    sets = {"train post": proper & post, "train post w/o Jun 13": proper & post & (first_day != STORM_DAY),
            "test post": test & post}
    targets = proper | test

    rows, cover, pairs, day_rows = [], [], [], []
    lookups = {}

    def score(memory, delay, lv, prior, evalsets=tuple(sets)):
        preds = predictions(lv, prior, alpha)
        for evalset in evalsets:
            m = sets[evalset]
            for name, (pred, proba) in preds.items():
                evaluate(rows, name, evalset, "all", y[m], pred[m], None if proba is None else proba[m], clusters[m])
                rows[-1].update({"memory": memory, "delay": delay})
        lookups[(memory, delay)] = preds["lookup"][0]
        return lv

    def coverage(memory, delay, lv, alert_has=None):
        for evalset, m in sets.items():
            cover.append({"memory": memory, "delay": delay, "eval": evalset, "n": int(m.sum()),
                          "with_org_sig_memory": round(float((lv["org_sig"][m].sum(1) > 0).mean()), 4),
                          "with_org_memory": round(float((lv["org"][m].sum(1) > 0).mean()), 4),
                          "with_alert_memory": None if alert_has is None else round(float(alert_has[m].mean()), 4)})

    # official references on the same incidents: OOF for train rows, plain (all of train-proper) for test rows
    lv_off = {k: level_counts(v, y0, proper, fold, test) for k, v in keys.items()}
    prior_off = np.tile(np.bincount(y[proper], minlength=K) / proper.sum(), (len(y), 1))
    score("official OOF", None, lv_off, prior_off, ["train post", "train post w/o Jun 13"])
    score("official plain", None, lv_off, prior_off, ["test post"])
    print("official", f"{time.time() - start:.0f} s", flush=True)

    for d in DELAYS:
        lv, prior = past_levels(keys, y0, proper, last_day, first_day, d, targets)
        coverage("rolling", d, score("rolling", d, lv, prior), alert_coverage(sp, proper, d, targets))
        lv, prior = past_levels(keys, y0, frozen_ref, last_day, first_day, d, targets)
        coverage("frozen", d, score("frozen", d, lv, prior))
        if d > 0:
            win = proper & (last_day >= first_busy + d)
            lv, prior = past_levels(keys, y0, win, last_day, first_day, 0, targets)
            coverage("window", d, score("window", d, lv, prior))
        print("delay", d, f"{time.time() - start:.0f} s", flush=True)
    lv, prior = past_levels(keys, y0, proper, last_day, first_day, 0, targets, comp=comp_all)
    coverage("rolling component-blind", 0, score("rolling component-blind", 0, lv, prior))

    # paired differences (official - past-only), same incidents
    for (mem, d), pred in lookups.items():
        if mem.startswith("official"):
            continue
        for evalset, m in sets.items():
            ref_pred = lookups[("official plain" if evalset == "test post" else "official OOF", None)]
            for cl_name, cl in [("alert component", clusters), ("organization", org_code)]:
                p = paired_bootstrap(y[m], ref_pred[m], pred[m], clusters=cl[m], n_boot=N_BOOT)
                pairs.append({"memory": mem, "delay": d, "eval": evalset, "clusters": cl_name,
                              "official_minus_past": round(p["estimate"], 4), "ci_low": round(p["ci_low"], 4),
                              "ci_high": round(p["ci_high"], 4), "p_value": p["p_value"]})
    print("paired", f"{time.time() - start:.0f} s", flush=True)

    # per-day curve on train-proper (official OOF and rolling memories)
    curve = {"official OOF": lookups[("official OOF", None)],
             **{f"rolling d={d}": lookups[("rolling", d)] for d in DELAYS}}
    for day in sorted(set(busy) | set(range(first_busy, int(first_day[proper].max()) + 1))):
        m = proper & (first_day == day)
        for mem, pred in curve.items():
            day_rows.append({"day": int(day), "date": str((DAY0 + pd.Timedelta(days=int(day))).date()), "memory": mem,
                             "n": int(m.sum()), "macro_f1": round(macro_f1(y[m], pred[m]), 4)})

    res = pd.DataFrame(rows)
    res.to_csv(RESULTS_DIR / "label_delay.csv", index=False)
    days = pd.DataFrame(day_rows)
    days.to_csv(RESULTS_DIR / "label_delay_days.csv", index=False)
    cov, pr = pd.DataFrame(cover), pd.DataFrame(pairs)
    look = res[res["model"].isin(["lookup", "smoothed"])]
    out = {"alpha": alpha, "delays": DELAYS, "first_post_day": CUT, "first_busy_day": first_busy,
           "frozen_references": int(frozen_ref.sum()), "train_proper_references": int(proper.sum()),
           "table": look[["memory", "delay", "model", "eval", "n", "macro_f1", "macro_f1_ci_low", "macro_f1_ci_high",
                          "accuracy", "log_loss"]].round(4).to_dict(orient="records"),
           "paired_official_minus_past": pr.to_dict(orient="records"),
           "coverage": cov.to_dict(orient="records")}
    (RESULTS_DIR / "label_delay.json").write_text(to_json(out, indent=1, default=float), encoding="utf-8")

    draw_curve(days)

    show = look[look["model"] == "lookup"].pivot_table(index=["memory", "delay"], columns="eval", values="macro_f1",
                                                       dropna=False).round(4)
    print(show.dropna(how="all").to_string())
    print(cov.to_string())
    print(pr.to_string())
    print(f"done in {time.time() - start:.0f} s")


def curve_label(mem):
    """Plain legend name for the course report: 'rolling d=3' -> 'past labels only, delay 3 days'."""
    if mem == "official OOF":
        return "official CV (out-of-fold, no time order)"
    d = int(mem.split("=")[1])
    return f"past labels only, delay {d} day" + ("" if d == 1 else "s")


def draw_curve(days):
    """Per-day lookup curve by label delay (also redrawn alone from results/label_delay_days.csv)."""
    fig, ax = plt.subplots(figsize=(8, 4.2))
    colors = ["#000000", "#0072B2", "#009E73", "#E69F00", "#D55E00"]
    for (mem, g), c in zip(days.groupby("memory", sort=False), colors):
        ax.plot(g["day"] + 1, g["macro_f1"], marker="o", ms=3, color=c, label=curve_label(mem))
    ax.axvline(CUT + 0.5, color="grey", ls=":", lw=1)
    ax.set_xlabel("first day of the incident (June 2024)")
    ax.set_ylabel("lookup macro-F1 (training set)")
    ax.set_title("Lookup using only labels from the past, by label delay")
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    (RESULTS_DIR / "figures").mkdir(exist_ok=True)
    fig.savefig(RESULTS_DIR / "figures" / "label_delay_curve.png", dpi=150)
    plt.close(fig)


def curve_figure():
    """Redraw label_delay_curve.png from the saved per-day table, without recomputing anything."""
    draw_curve(pd.read_csv(RESULTS_DIR / "label_delay_days.csv"))


if __name__ == "__main__":
    if sys.argv[1:] == ["figure"]:
        curve_figure()
    else:
        main()
