"""Stage 3: auto-closing incidents with a finite-sample guarantee on the TP share among the closed incidents.

Usage (from the repository root, after python -m src.stage2_summary):
    python -m src.auto_close prereg     # validation numbers for the pre-registration; reads no test label
    python -m src.auto_close test       # the registered run (official test, temporal test post), run once;
                                        # also draws the figures (python -m src.auto_close figures redraws them)
    python -m src.auto_close posthoc    # readouts decided after the registered run (labelled post hoc)

Output: results/auto_close_prereg.json and auto_close_registered.json (prereg), results/auto_close.json / .csv and
figures/auto_close_{tradeoff,days,stratum}.png (test), results/auto_close_posthoc.json (posthoc),
data/processed/auto_close/ (rule scores on the temporal calibration slice).

Design (fixed in docs/stage3_preregistration.md before the first test run):
    policy      auto-close an incident if its score s = P(TP) <= lambda (BP and FP may be closed)
    risk        PRIMARY: TP share among auto-closed incidents P(TP | closed) <= alpha, alpha in {0.1%, 0.5%, 1%};
                secondary readout: TP loss share P(closed | TP); benefit: closed share
    guarantee   Learn-then-Test (Angelopoulos et al. 2021, arXiv 2110.01052): with probability >= 1 - delta (0.1)
                over the calibration draw, the population risk at the certified threshold is <= alpha, if
                calibration and future incidents are i.i.d.; marginal (no promise per org / day / kind of TP)
    p-value     exact binomial tail P(Bin(n, alpha) <= k) over the n closed calibration incidents with k TPs
                (LTT section 3.2; equivalent to a Clopper-Pearson upper bound <= alpha)
    testing     fixed sequence over a grid from few to many closed incidents, stop at the first non-rejection;
                grid and start point from DEVELOPMENT data disjoint from calibration (LTT appendix 9): quantiles
                of the development scores from closed share q_start = 2 n_min(alpha) / n_cal, where n_min is the
                smallest zero-TP set that can reject (a start at the smallest threshold always fails)
    data        official: calibration slice (70,711) -> official test, development = train-proper OOF;
                temporal d = 0: the calibration model of src.temporal (fit June 10) on 80% of the June 11-12
                incidents with grades known by June 13 -> test post (train post = validation), development = the
                other 20%; organization protocol: infeasibility only (other folds' OOF as lenient calibration)
    policies    LTT on the model, LTT on the counting rules' smoothed group rates (content + entity chain,
                (org, sig) lookup), naive threshold (calibration point estimate), hard lookup rule (>= k
                references, none TP), per-org (Mondrian) LTT for organizations with >= 1,000 calibration incidents
    validity    official: re-draws of a calibration-sized set from calibration + test, incident-level and by
                organization; temporal: bootstrap of the calibration set applied to test post, per day (June 13 =
                detector storm day); per-organization realized risk against the binomial chance level
    stratum     "TPs with benign memory": the (org, sig) memory seen by the score has >= 5 references and a
                smoothed TP rate <= 0.05; ranking within that population vs a content-only model, and its share
                of the closed TPs
"""
import json
import sys
import time

import numpy as np
import pandas as pd
from scipy.stats import beta, binom

from src.baselines import codes, hierarchy, level_counts
from src.config import PROCESSED_DIR, RESULTS_DIR
from src.label_delay import CUT, STORM_DAY, past_levels
from src.splits import DAY0
from src.metrics import CLASSES
from src.models import load_common

TP = CLASSES.index("TruePositive")
LOOKUPS = PROCESSED_DIR / "lookups"
TEMPORAL = PROCESSED_DIR / "temporal"
OUT_DIR = PROCESSED_DIR / "auto_close"


# ---------------------------------------------------------------- scores


def official_scores(sp):
    """{(policy, arm): (calibration P(TP), test P(TP))} in sp row order of the calibration slice / the test set."""
    out = {}
    for arm in ["blind", "plain"]:
        out[("model", arm)] = tuple(np.load(PROCESSED_DIR / "final" / f"{st}__lgbm_tuned__{arm}.npy")[:, TP]
                                    for st in ["calib", "test"])
        cal = np.load(LOOKUPS / f"calibration_{arm}.npz")
        tst = np.load(LOOKUPS / f"test_{arm}.npz")
        for policy, key in [("chain", "proba__smoothed c+e"), ("lookup", "proba__smoothed")]:
            out[(policy, arm)] = (cal[key][:, TP], tst[key][:, TP])
    return out


def temporal_rule_calibration(sp, y):
    """Rolling d = 0 rule scores (smoothed c+e chain and smoothed (org, sig) lookup) on the temporal calibration
    rows (June 11-12, grades known at deployment), built exactly as src.entity_lookup builds them for June 13-17;
    checked by reproducing the saved train-post probabilities. Cached in OUT_DIR."""
    path = OUT_DIR / "temporal_rule_cal_d0.npz"
    cal_rows = np.load(TEMPORAL / "cal_rows_d0.npy")
    if path.exists():
        z = np.load(path)
        assert (z["rows"] == cal_rows).all()
        return {k: z[k] for k in ["chain", "lookup"]}
    from src.entity_lookup import chain, counted_levels, entity_links
    from src.memory import incident_index
    from src.memory_sets import load_inc
    OUT_DIR.mkdir(exist_ok=True)
    _, sig = load_inc()
    idx = incident_index()
    fold = sp["fold_official"].to_numpy()
    proper = fold >= 0
    fd, ld = sp["first_day"].to_numpy(), sp["last_day"].to_numpy()
    org_id = sp["OrgId"].to_numpy()
    el = json.loads((RESULTS_DIR / "entity_lookup.json").read_text(encoding="utf-8"))
    alpha, alpha_chain = el["alpha_lookup"], el["alpha_chains"]["c+e"]
    keys = {"org": codes(org_id), "sig": codes(sig), "org_sig": codes(org_id, sig)}
    links = entity_links(sp, idx, sig)
    links.pop("org_sig_check")
    links = {k: v for k, v in links.items() if k in ["content", "org_account", "org_ip", "orgsig_account", "orgsig_ip"]}
    check = np.load(LOOKUPS / "temporal_d0_train_post.npz")
    t_rows = np.zeros(len(sp), dtype=bool)
    t_rows[cal_rows] = True
    t_rows[check["rows"]] = True
    lv, prior = past_levels(keys, np.maximum(y, 0), proper, ld, fd, 0, t_rows)
    lv.update(counted_levels(sp, links, fold, delay=0))
    p_chain = chain(lv, prior, alpha_chain)[:, TP]
    p_look = hierarchy(lv, prior, alpha)["org_sig"][:, TP]
    assert np.allclose(p_chain[check["rows"]], check["proba__smoothed c+e"][:, TP], atol=1e-6)
    assert np.allclose(p_look[check["rows"]], check["proba__smoothed"][:, TP], atol=1e-6)
    out = {"chain": p_chain[cal_rows], "lookup": p_look[cal_rows]}
    np.savez_compressed(path, rows=cal_rows, **out)
    return out


def temporal_scores(sp, y):
    """{(policy, "d0"): (calibration P(TP), {"train post": ..., "test post": ...})} with row index arrays.
    model = the calibration model of src.temporal (fit at CUT - 2, never refit); rules = rolling d = 0 memory."""
    tg = np.load(TEMPORAL / "cal_targets.npy")
    pos = np.full(len(sp), -1)
    pos[tg] = np.arange(len(tg))
    p_model = np.load(TEMPORAL / "cal_d0__cut_oof__base+memory.npy")[:, TP]
    cal_rows = np.load(TEMPORAL / "cal_rows_d0.npy")
    rows = {"train post": np.load(LOOKUPS / "temporal_d0_train_post.npz")["rows"],
            "test post": np.load(LOOKUPS / "temporal_d0_test_post.npz")["rows"]}
    rule_cal = temporal_rule_calibration(sp, y)
    out = {("model", "d0"): (p_model[pos[cal_rows]], {k: p_model[pos[r]] for k, r in rows.items()})}
    for policy, key in [("chain", "proba__smoothed c+e"), ("lookup", "proba__smoothed")]:
        ev = {}
        for k in rows:
            z = np.load(LOOKUPS / f"temporal_d0_{k.replace(' ', '_')}.npz")
            ev[k] = z[key][:, TP]
        out[(policy, "d0")] = (rule_cal[policy], ev)
    return out, cal_rows, rows


# ---------------------------------------------------------------- stratum: TPs with benign memory

BENIGN_N_LOG = float(np.log(6))      # m_orgsig_n_log = log(1 + n): at least 5 visible (org, sig) references
BENIGN_RATE_TP = 0.05                # smoothed (org, sig) TP rate of the visible references (src.memory, alpha 10)
MEM_COLS = ["m_orgsig_n_log", "m_orgsig_rate_TP"]


def benign_memory(sp, which):
    """Boolean mask over all incidents: the (org, sig) memory the registered score saw says "benign".
    which: "temporal" (rolling d = 0 memory, memory_delay0) or "official_cv" (fold k rows read from
    memory_nested<k>, the table their out-of-fold score was computed with) or "official_test" (blind memory,
    calibration and test rows; descriptive)."""
    if which == "temporal":
        m = pd.read_parquet(PROCESSED_DIR / "memory_delay0.parquet", columns=MEM_COLS)
    elif which == "official_test":
        m = pd.read_parquet(PROCESSED_DIR / "memory_official.parquet", columns=MEM_COLS)
    else:
        fold = sp["fold_official"].to_numpy()
        m = pd.DataFrame(np.nan, index=range(len(sp)), columns=MEM_COLS)
        for k in range(5):
            t = pd.read_parquet(PROCESSED_DIR / f"memory_nested{k}.parquet", columns=MEM_COLS)
            m.loc[fold == k, MEM_COLS] = t.loc[fold == k, MEM_COLS].to_numpy()
    return ((m["m_orgsig_n_log"] >= BENIGN_N_LOG) & (m["m_orgsig_rate_TP"] <= BENIGN_RATE_TP)).to_numpy()


def duplicate_disagreement(content, y, mask):
    """Share of incidents in exact-duplicate groups (same content hash = same org and evidence, >= 2 incidents
    within mask) whose grade differs from their group's majority."""
    df = pd.DataFrame({"g": content[mask], "y": y[mask]})
    counts = df.groupby(["g", "y"]).size().unstack(fill_value=0)
    size, majority = counts.sum(axis=1), counts.idxmax(axis=1)
    grouped = df["g"].map(size).to_numpy() >= 2
    dis = df["g"].map(majority).to_numpy() != df["y"].to_numpy()
    return {"in_groups": int(grouped.sum()), "disagree": round(float(dis[grouped].mean()), 4) if grouped.any() else None}


def stratum_readout(y, s_reg, s_content, benign, closed, org, fd, content, seed=0):
    """Readouts of the stratum "TPs with benign memory" on one evaluated set (all arrays over its rows)."""
    from sklearn.metrics import average_precision_score
    from src.org_protocol import auc_diff
    tp = y == TP
    strat = benign & tp
    out = {"n_tp": int(tp.sum()), "stratum_tp": int(strat.sum()), "stratum_share_of_tp": round(float(strat.mean() / tp.mean()), 4),
           "population": int(benign.sum()), "population_tp_rate": round(float(tp[benign].mean()), 5)}
    if strat.sum() >= 2 and (benign & ~tp).any():
        b = benign
        d, ci = auc_diff(y[b], s_reg[b], s_content[b], codes(org[b]), seed)
        from sklearn.metrics import roc_auc_score
        out.update(auc_registered=round(float(roc_auc_score(tp[b], s_reg[b])), 4),
                   auc_content=round(float(roc_auc_score(tp[b], s_content[b])), 4), auc_diff=d, auc_diff_org_ci=ci,
                   ap_registered=round(float(average_precision_score(tp[b], s_reg[b])), 4),
                   ap_content=round(float(average_precision_score(tp[b], s_content[b])), 4))
    if closed is not None:
        out.update(closed_share_in_population=round(float(benign[closed].mean()), 4) if closed.any() else None,
                   closed_tp=int((closed & tp).sum()), closed_tp_in_stratum=int((closed & strat).sum()))
    by_org = pd.Series(org[strat]).value_counts()
    out.update(stratum_orgs=int(len(by_org)), top5_org_share=round(float(by_org.head(5).sum() / max(strat.sum(), 1)), 4),
               stratum_tp_storm_day=int((strat & (fd == STORM_DAY)).sum()),
               duplicate_disagreement_population=duplicate_disagreement(content, y, benign),
               duplicate_disagreement_all=duplicate_disagreement(content, y, np.ones(len(y), dtype=bool)))
    return out


# ---------------------------------------------------------------- thresholds


def closed_counts(score, tp, grid):
    """(n closed, TPs among closed) for every threshold of the grid; closed = score <= threshold."""
    o = np.argsort(score, kind="stable")
    cs = np.concatenate([[0], np.cumsum(tp[o])])
    n = np.searchsorted(score[o], grid, side="right")
    return n, cs[n]


def binom_pvalue(k, n, alpha):
    """p-value of H0: TP share among closed > alpha, given k TPs among n closed (exact binomial tail, valid
    conditionally on n; the Clopper-Pearson upper bound is <= alpha exactly when this p-value is <= delta)."""
    return np.where(n > 0, binom.cdf(k, np.maximum(n, 1), alpha), 1.0)


def fixed_sequence(score, tp, grid, alpha, delta):
    """Learn-then-Test with fixed-sequence testing: walk the grid in its given order (from few to many closed
    incidents), reject while p <= delta, stop at the first non-rejection. Returns the index of the last rejected
    threshold (-1 = nothing certified, close nothing) and the per-threshold table."""
    n, k = closed_counts(score, tp, grid)
    p = binom_pvalue(k, n, alpha)
    fail = np.flatnonzero(p > delta)
    last = (fail[0] if len(fail) else len(grid)) - 1
    return last, n, k, p


def per_group_risk(closed, tp, group, alpha, min_closed):
    """Realized TP share among closed incidents per group (org or day). Groups with >= min_closed closed incidents:
    how many exceed alpha, against the binomial chance level (expected number over alpha if every group's true
    risk were exactly alpha: a reference, not a test), and how many have a one-sided binomial p < 0.05, against
    the expected number of such groups if every group's true risk were exactly alpha."""
    df = pd.DataFrame({"g": group[closed], "tp": tp[closed]}).groupby("g")["tp"].agg(["size", "sum"])
    big = df[df["size"] >= min_closed]
    n, k = big["size"].to_numpy(), big["sum"].to_numpy()
    over = k > alpha * n
    chance = binom.sf(np.floor(alpha * n), n, alpha)          # P(Bin(n, alpha) > alpha n)
    p_excess = binom.sf(k - 1, n, alpha)                       # P(Bin(n, alpha) >= k)
    # P(p < 0.05) under risk alpha: P(Bin >= c) with c the smallest count whose tail is < 0.05
    c = binom.isf(0.05, n, alpha) + 1
    expected_sig = np.where(binom.sf(c - 2, n, alpha) < 0.05, binom.sf(c - 2, n, alpha), binom.sf(c - 1, n, alpha))
    return {"groups": int(len(big)), "closed_in_groups": int(n.sum()), "groups_over_alpha": int(over.sum()),
            "chance_level_over_alpha": round(float(chance.sum()), 2),
            "groups_binomial_p_below_0.05": int((p_excess < 0.05).sum()),
            "expected_p_below_0.05_at_alpha": round(float(expected_sig.sum()), 2),
            "max_realized": round(float((k / n).max()), 5) if len(n) else None,
            "groups_detail": {str(g): [int(a), int(b)] for g, a, b in zip(big.index, n, k)}}


def naive_threshold(score, tp, grid, alpha):
    """No guarantee: the largest grid threshold whose calibration TP share among closed is <= alpha."""
    n, k = closed_counts(score, tp, grid)
    ok = np.flatnonzero((n > 0) & (k <= alpha * n))
    return ok.max() if len(ok) else -1


def most_lenient_closure(score, tp, alpha, delta):
    """Upper bound on what ANY valid procedure can certify: the largest closed set {score <= s_(j)} over all j
    whose Clopper-Pearson upper bound is <= alpha, with no multiplicity correction (itself not a valid procedure;
    if even this closes nothing, every valid one closes nothing). Returns the closed share."""
    o = np.argsort(score, kind="stable")
    k = np.cumsum(tp[o])
    n = np.arange(1, len(score) + 1)
    ok = np.flatnonzero(binom.cdf(k, n, alpha) <= delta)
    return (ok.max() + 1) / len(score) if len(ok) else 0.0


def org_infeasibility(sp, y, alphas, delta):
    """Organization protocol (new organizations): can auto-closing be certified at all? Scores: out-of-fold
    LightGBM base+memory and the org-free chain of src.org_protocol (seed 0 folds), each org scored with memory
    from other organizations only. Calibration for held-out org fold k = the other four folds' OOF rows (lenient:
    other folds' models; valid only for an infeasibility statement). Readouts per fold and pooled: the most lenient
    certifiable closed share (most_lenient_closure) and the TP share among the lowest-score 1 / 5 / 10%."""
    fold = sp["fold_org"].to_numpy()
    proper = fold >= 0
    f, t = fold[proper], y[proper] == TP
    z = np.load(LOOKUPS / "org_oof.npz")
    scores = {"lgbm base+memory": np.load(PROCESSED_DIR / "oof_org" / "lgbm__base+memory.npy")[:, TP],
              "org-free chain": z["proba__org-free_chain"][:, TP].astype(float),
              # the headline org-free comparator since docs/stage4_comparator_design.md (section 8), added after
              "LR chain": z["proba__LR_chain"][:, TP].astype(float)}
    out = {"n": int(proper.sum()), "tp_share": round(float(t.mean()), 4), "scores": {}}
    for name, s in scores.items():
        r = {"pooled_most_lenient_closed_share": {str(a): round(most_lenient_closure(s, t, a, delta), 4) for a in alphas},
             "tp_share_lowest": {}}
        for q in [0.01, 0.05, 0.10]:
            r["tp_share_lowest"][str(q)] = round(float(t[s <= np.quantile(s, q)].mean()), 4)
        per_fold = {}
        for k in np.unique(f):
            cal = f != k
            per_fold[int(k)] = {str(a): round(most_lenient_closure(s[cal], t[cal], a, delta), 4) for a in alphas}
        r["lofo_calibration_most_lenient_closed_share"] = per_fold
        out["scores"][name] = r
    return out


def _summary(n_draws, over, none, closed_sh, risks, n_cals=None):
    certified = n_draws - none
    out = {"draws": n_draws, "violation_rate": round(over / n_draws, 4), "none_certified": none,
           "violation_rate_among_certified": round(over / certified, 4) if certified else None,
           "mean_closed_share": round(float(np.mean(closed_sh)), 4),
           "mean_realized_risk_certified": round(float(np.mean(risks)), 5) if risks else None,
           "p90_realized_risk_certified": round(float(np.quantile(risks, 0.9)), 5) if risks else None}
    if n_cals is not None:
        out["n_cal_min_median_max"] = [int(np.min(n_cals)), int(np.median(n_cals)), int(np.max(n_cals))]
    return out


def redraw_validity(score, tp, n_cal, choose, alphas, n_draws, seed=0, clusters=None):
    """Validity by repeated re-draws of the calibration set from one pool (score, tp).
    choose(score_cal, tp_cal, alpha, score_rest) -> threshold (or None = close nothing); score_rest = the
    unlabeled scores of the evaluated part (independent of the calibration draw; may serve as the grid's
    development data).
    clusters None: random incident-level split, n_cal incidents calibrate, the rest evaluate. The pool is
    exchangeable by construction, so this checks the implementation and whether n is large enough, not whether
    calibration and test are exchangeable. clusters given (e.g. OrgId codes): whole clusters go to calibration in
    random order until it holds >= n_cal incidents (calibration customers differ from deployment customers; the
    last cluster overshoots n_cal, the spread is reported).
    Returns per alpha: share of all draws whose realized TP share among the evaluated closed incidents exceeds alpha
    (closing nothing counts as no violation; nominal <= delta when exchangeable), the same share among draws that
    certify something, mean closed share, mean and 90th percentile realized risk of certified draws."""
    rng = np.random.default_rng(seed)
    n = len(score)
    res = {str(a): {"over": 0, "closed": [], "risk": [], "none": 0} for a in alphas}
    n_cals = []
    for _ in range(n_draws):
        if clusters is None:
            cal = np.zeros(n, dtype=bool)
            cal[rng.choice(n, n_cal, replace=False)] = True
        else:
            u = rng.permutation(clusters.max() + 1)
            size = np.bincount(clusters, minlength=len(u))[u]
            take = u[: np.searchsorted(np.cumsum(size), n_cal) + 1]
            cal = np.isin(clusters, take)
        n_cals.append(cal.sum())
        ev = ~cal
        for a in alphas:
            r = res[str(a)]
            lam = choose(score[cal], tp[cal], a, score[ev])
            if lam is None:
                r["none"] += 1
                r["closed"].append(0.0)
                continue
            closed = score[ev] <= lam
            risk = tp[ev][closed].mean() if closed.any() else 0.0
            r["over"] += int(risk > a)
            r["closed"].append(closed.mean())
            r["risk"].append(risk)
    return {a: _summary(n_draws, r["over"], r["none"], r["closed"], r["risk"], n_cals) for a, r in res.items()}


def bootstrap_shift_validity(score_cal, tp_cal, score_ev, tp_ev, choose, alphas, n_draws, seed=0, clusters=None):
    """Temporal protocol: sensitivity of the threshold to the calibration sample under this one time shift.
    Calibration and evaluation are different days, so re-draws across them would test the wrong thing; instead the
    calibration set is resampled with replacement (clusters given: whole organizations resampled, Poisson weights
    as integer counts) and each threshold is applied to the fixed evaluation set. One shift realization cannot
    give a violation probability under shift; this only shows how often the calibration sample alone would have
    moved the threshold over alpha on these days. Duplicates in a bootstrap sample make the binomial p-value
    optimistic (toward more violations): slightly for incidents, noticeably for organizations (a resample repeats
    whole organizations two or three times, which inflates the binomial n)."""
    rng = np.random.default_rng(seed)
    cc = codes(clusters) if clusters is not None else None
    out = {}
    for a in alphas:
        over, closed_sh, risks, none = 0, [], [], 0
        for _ in range(n_draws):
            if cc is None:
                i = rng.integers(0, len(score_cal), len(score_cal))
            else:
                w = rng.poisson(1.0, cc.max() + 1)[cc]
                i = np.repeat(np.arange(len(score_cal)), w)
            lam = choose(score_cal[i], tp_cal[i], a, None)
            if lam is None:
                none += 1
                closed_sh.append(0.0)
                continue
            c = score_ev <= lam
            risk = tp_ev[c].mean() if c.any() else 0.0
            over += int(risk > a)
            closed_sh.append(c.mean())
            risks.append(risk)
        out[str(a)] = _summary(n_draws, over, none, closed_sh, risks)
    return out

# ---------------------------------------------------------------- hard lookup rule (a SOC heuristic, no guarantee)

K_GRID = [1, 2, 3, 5, 10, 20, 50, 100]


def orgsig_counts(sp, y, mode):
    """(N, 3) visible (OrgId, detector set) reference grade counts for every incident.
    mode "official_plain" / "official_blind": calibration and test rows see all train-proper references (blind:
    minus the own alert component); train-proper rows see the other folds (OOF). "temporal": rolling d = 0
    past-only counts (calibration rows June 11-12 and post rows)."""
    from src.memory_sets import load_inc
    _, sig = load_inc()
    key = codes(sp["OrgId"].to_numpy(), sig)
    fold = sp["fold_official"].to_numpy()
    proper = fold >= 0
    y0 = np.maximum(y, 0)
    if mode.startswith("official"):
        apply_rows = (sp["calib"] | (sp["split"] == "test")).to_numpy()
        comp = sp["component_all"].to_numpy() if mode == "official_blind" else None
        return level_counts(key, y0, proper, fold, apply_rows, comp)
    fd, ld = sp["first_day"].to_numpy(), sp["last_day"].to_numpy()
    t = np.zeros(len(sp), dtype=bool)
    t[np.load(TEMPORAL / "cal_rows_d0.npy")] = True
    t[fd >= CUT] = True
    lv, _ = past_levels({"org_sig": key}, y0, proper, ld, fd, 0, t)
    return lv["org_sig"]


def hard_rule_closed(counts, k):
    """Close an incident if its (org, sig) group has >= k visible references and none of them was TP."""
    return (counts.sum(axis=1) >= k) & (counts[:, TP] == 0)


def choose_k(counts_cal, tp_cal, alpha):
    """Naive: the smallest k (most closing) whose calibration TP share among closed is <= alpha (None if none)."""
    for k in K_GRID:
        c = hard_rule_closed(counts_cal, k)
        if c.any() and tp_cal[c].mean() <= alpha:
            return k
    return None


# ---------------------------------------------------------------- the registered design

ALPHAS = [0.001, 0.005, 0.01]   # TP share among auto-closed incidents; 0.01 = "99% precision" of the proposal
PRIMARY_ALPHA = 0.01
DELTA = 0.1                     # P(population risk > alpha) <= delta over the calibration draw
Q_STEP, Q_MAX = 0.0025, 0.95    # grid = development-score quantiles at closed shares q_start, q_start + Q_STEP, ...
START_FACTOR = 2                # q_start: expected closed calibration incidents = START_FACTOR * n_min(alpha)
DEV_SHARE = 0.2                 # temporal: share of the calibration days held out as development data
DEV_SEED = 0
N_DRAWS = 1000
MONDRIAN_MIN_CAL = 1000         # per-org calibration only for orgs with >= this many calibration incidents
SEED = 0


def n_min(alpha, delta=DELTA):
    """Smallest closed set with zero TPs that rejects H0: risk > alpha at level delta: (1 - alpha)^n <= delta."""
    return int(np.ceil(np.log(delta) / np.log(1 - alpha)))


def make_grid(dev, alpha, n_cal):
    """Thresholds for the fixed sequence, set from development scores only (never the calibration set):
    quantiles of dev at closed shares from q_start = START_FACTOR * n_min(alpha) / n_cal up to Q_MAX."""
    q0 = min(START_FACTOR * n_min(alpha) / n_cal, Q_MAX)
    return np.unique(np.quantile(dev, np.arange(q0, Q_MAX + 1e-12, Q_STEP))), q0


def certify(score, tp, dev, alpha):
    """LTT fixed-sequence certificate for one calibration set; threshold None = nothing certified."""
    grid, q0 = make_grid(dev, alpha, len(score))
    last, n, k, p = fixed_sequence(score, tp, grid, alpha, DELTA)
    out = {"grid_size": int(len(grid)), "q_start": round(float(q0), 4), "start_threshold": float(grid[0]),
           "first_p": round(float(p[0]), 4), "n_cal": int(len(score)), "tp_cal": int(tp.sum())}
    if last < 0:
        return {**out, "threshold": None, "cal_closed_share": 0.0}
    nk, kk = int(n[last]), int(k[last])
    return {**out, "threshold": float(grid[last]), "cal_closed": nk, "cal_closed_share": round(nk / len(score), 4),
            "cal_tp_closed": kk, "cal_upper_bound": round(float(beta.ppf(1 - DELTA, kk + 1, nk - kk)), 6),
            "steps_rejected": int(last + 1)}


def chooser(dev_fixed=None):
    """choose(score_cal, tp_cal, alpha, score_rest) for the re-draws: grid from dev_fixed if given, else from the
    re-draw's own evaluated part (unlabeled)."""
    def choose(sc, tc, a, rest):
        return certify(sc, tc, dev_fixed if dev_fixed is not None else rest, a)["threshold"]
    return choose


def naive_choice(score, tp, dev, alpha):
    """No guarantee: the largest development-quantile threshold whose calibration TP share among closed <= alpha."""
    grid = np.unique(np.quantile(dev, np.arange(Q_STEP, Q_MAX + 1e-12, Q_STEP)))
    i = naive_threshold(score, tp, grid, alpha)
    return None if i < 0 else float(grid[i])


def ratio_ci(closed, tp, org, n_boot=N_DRAWS, seed=SEED):
    """Org-cluster bootstrap (Poisson weights) 95% interval of the TP share among closed incidents."""
    if not closed.any():
        return None
    oc = codes(org)
    per = np.stack([np.bincount(oc, weights=closed.astype(float)), np.bincount(oc, weights=(closed & tp).astype(float))], 1)
    rng = np.random.default_rng(seed)
    w = rng.poisson(1.0, size=(n_boot, len(per))).astype(float)
    s = w @ per
    r = s[:, 1] / np.maximum(s[:, 0], 1)
    return [round(float(x), 5) for x in np.percentile(r, [2.5, 97.5])]


def evaluate(score, tp, thr, org, alpha, closed=None):
    """Readouts of one threshold (or a given closed mask) on an evaluated set."""
    if closed is None:
        closed = np.zeros(len(score), dtype=bool) if thr is None else score <= thr
    n, k = int(closed.sum()), int((closed & tp).sum())
    out = {"n": int(len(tp)), "closed": n, "closed_share": round(n / len(tp), 4), "tp_closed": k,
           "tp_loss_share": round(k / max(int(tp.sum()), 1), 5)}
    if n:
        out.update(realized_risk=round(k / n, 5), over_alpha=bool(k / n > alpha),
                   exact_95=[round(float(beta.ppf(0.025, k, n - k + 1)) if k else 0.0, 5),
                             round(float(beta.ppf(0.975, k + 1, n - k)), 5)],
                   org_ci=ratio_ci(closed, tp, org) if len(np.unique(org[closed])) > 1 else None)
        # decision rule fixed in the pre-registration: flagged only when BOTH the exact (independent incidents) and
        # the org-cluster lower bounds exceed alpha; with a single organization there is no cluster interval and the
        # exact interval decides alone
        if out["org_ci"] is None:
            out["significantly_over_alpha"] = bool(out["exact_95"][0] > alpha)
            out["flag_rule"] = "exact interval only (one organization)"
        else:
            out["significantly_over_alpha"] = bool(out["exact_95"][0] > alpha and out["org_ci"][0] > alpha)
    return out


def paired_share_diff(closed_a, closed_b, tp, org, n_boot=N_DRAWS, seed=SEED):
    """Policy a minus policy b on the same incidents: closed share and TP loss share differences, with paired
    org-cluster bootstrap 95% intervals (Poisson weights on organizations)."""
    oc = codes(org)
    cols = [closed_a, closed_b, closed_a & tp, closed_b & tp, tp, np.ones(len(tp), bool)]
    per = np.stack([np.bincount(oc, weights=c.astype(float)) for c in cols], 1)
    rng = np.random.default_rng(seed)
    s = rng.poisson(1.0, size=(n_boot, len(per))).astype(float) @ per
    obs = per.sum(0)

    def diffs(x):
        return (x[..., 0] - x[..., 1]) / x[..., 5], (x[..., 2] - x[..., 3]) / np.maximum(x[..., 4], 1)
    (dc, dl), (bc, bl) = diffs(obs), diffs(s)
    return {"closed_share_diff": round(float(dc), 4), "closed_share_diff_org_ci": [round(float(v), 4) for v in np.percentile(bc, [2.5, 97.5])],
            "tp_loss_share_diff": round(float(dl), 5), "tp_loss_share_diff_org_ci": [round(float(v), 5) for v in np.percentile(bl, [2.5, 97.5])]}


def per_day(score, tp, thr, fd, alpha):
    if thr is None:
        return {}
    c = score <= thr
    return {str((DAY0 + pd.Timedelta(days=int(d))).date()): {"closed": int(c[fd == d].sum()), "tp_closed": int((c & tp)[fd == d].sum()),
                                          "realized_risk": round(float(tp[c & (fd == d)].mean()), 5) if (c & (fd == d)).any() else None}
            for d in np.unique(fd)}


def min_closed(alpha):
    """Per-org realized-risk table: orgs with at least this many closed incidents (expected 2 TPs at risk alpha)."""
    return int(np.ceil(2 / alpha))


# ---------------------------------------------------------------- drivers


class Context:
    """Everything both stages read: labels, groups, scores, development data, calibration rows."""

    def __init__(self):
        from src.by_slice import load_anchors
        sp, y, _ = load_common()
        self.sp, self.y = sp, y
        self.tp = y == TP
        self.org = sp["OrgId"].to_numpy()
        self.fd = sp["first_day"].to_numpy()
        a = load_anchors(sp)[["iid", "content"]].drop_duplicates()
        self.content = pd.Series(a["content"].to_numpy(),
                                 index=a["iid"].to_numpy()).reindex(sp["iid"].to_numpy()).to_numpy()
        self.proper = np.flatnonzero(sp["fold_official"].to_numpy() >= 0)
        self.calib = np.flatnonzero(sp["calib"].to_numpy())
        self.test = np.flatnonzero((sp["split"] == "test").to_numpy())
        self.off = official_scores(sp)
        z = np.load(LOOKUPS / "train_OOF.npz")
        assert (z["rows"] == self.proper).all()
        self.dev_off = {"model": np.load(PROCESSED_DIR / "oof" / "lgbm_tuned__base+memory.npy")[:, TP],
                        "chain": z["proba__smoothed c+e"][:, TP].astype(float),
                        "lookup": z["proba__smoothed"][:, TP].astype(float)}
        self.tmp, self.cal_rows, self.post = temporal_scores(sp, y)
        rng = np.random.default_rng(DEV_SEED)
        dev = np.zeros(len(self.cal_rows), dtype=bool)
        dev[rng.choice(len(self.cal_rows), int(round(DEV_SHARE * len(self.cal_rows))), replace=False)] = True
        self.t_dev, self.t_cal = dev, ~dev            # positions within cal_rows
        self.counts = {m: orgsig_counts(sp, y, m) for m in ["official_plain", "official_blind", "temporal"]}

    def temporal_split(self, policy):
        """(calibration scores, calibration TP flags, development scores, {eval set: scores}) of a policy."""
        cal, ev = self.tmp[(policy, "d0")]
        return cal[self.t_cal], self.tp[self.cal_rows][self.t_cal], cal[self.t_dev], ev


OFF_POLICIES = [("model", "blind"), ("model", "plain"), ("chain", "plain"), ("chain", "blind"),
                ("lookup", "plain"), ("lookup", "blind")]
T_POLICIES = ["model", "chain", "lookup"]


def thresholds(c):
    """All certified / chosen thresholds, from calibration data only (written into the pre-registration)."""
    out = {"official": {}, "temporal": {}}
    tp_cal = c.tp[c.calib]
    for policy, arm in OFF_POLICIES:
        sc = c.off[(policy, arm)][0]
        out["official"][f"ltt {policy} {arm}"] = {str(a): certify(sc, tp_cal, c.dev_off[policy], a) for a in ALPHAS}
    out["official"]["naive model blind"] = {
        str(a): naive_choice(c.off[("model", "blind")][0], tp_cal, c.dev_off["model"], a) for a in ALPHAS}
    for arm in ["plain", "blind"]:
        out["official"][f"hard rule {arm}"] = {
            str(a): choose_k(c.counts[f"official_{arm}"][c.calib], tp_cal, a) for a in ALPHAS}
    for policy in T_POLICIES:
        sc, tc, dev, _ = c.temporal_split(policy)
        out["temporal"][f"ltt {policy}"] = {str(a): certify(sc, tc, dev, a) for a in ALPHAS}
    sc, tc, dev, _ = c.temporal_split("model")
    out["temporal"]["naive model"] = {str(a): naive_choice(sc, tc, dev, a) for a in ALPHAS}
    cal_t = c.cal_rows[c.t_cal]
    out["temporal"]["hard rule"] = {str(a): choose_k(c.counts["temporal"][cal_t], c.tp[cal_t], a) for a in ALPHAS}
    # per-org (Mondrian) calibration at the primary alpha, model: orgs with enough calibration incidents
    for proto, sc, rows, dev in [("official", c.off[("model", "blind")][0], c.calib, c.dev_off["model"]),
                                 ("temporal", c.tmp[("model", "d0")][0][c.t_cal], cal_t,
                                  c.tmp[("model", "d0")][0][c.t_dev])]:
        orgs = pd.Series(c.org[rows]).value_counts()
        mond = {}
        for o in orgs[orgs >= MONDRIAN_MIN_CAL].index:
            m = c.org[rows] == o
            mond[str(int(o))] = certify(sc[m], c.tp[rows][m], dev, PRIMARY_ALPHA)
        out[proto]["mondrian model"] = mond
    return out


def apply_policies(c, th, proto, rows, scores_ev, counts_ev):
    """Readouts of every policy of one protocol on one evaluated set (rows). scores_ev: {policy name: scores}.
    Returns (readouts, closed masks {policy: {alpha: mask}})."""
    tp, org, fd = c.tp[rows], c.org[rows], c.fd[rows]
    res, masks = {}, {}
    for name, per_a in th[proto].items():
        if name.startswith("mondrian"):
            continue
        res[name], masks[name] = {}, {}
        for a in ALPHAS:
            t = per_a[str(a)]
            if name.startswith("hard rule"):
                closed = np.zeros(len(rows), bool) if t is None else hard_rule_closed(counts_ev[name], t)
                res[name][str(a)] = {"k": t, **evaluate(None, tp, None, org, a, closed)}
                masks[name][str(a)] = closed
                continue
            thr = t["threshold"] if isinstance(t, dict) else t
            s = scores_ev[name]
            closed = np.zeros(len(rows), bool) if thr is None else s <= thr
            masks[name][str(a)] = closed
            r = {"threshold": thr, **evaluate(s, tp, thr, org, a)}
            if name.startswith("ltt model"):
                nostorm = fd != STORM_DAY
                r.update(per_day=per_day(s, tp, thr, fd, a),
                         per_org=per_group_risk(closed, tp, org, a, min_closed(a)),
                         without_June_13=evaluate(s[nostorm], tp[nostorm], thr, org[nostorm], a))
            res[name][str(a)] = r
    # Mondrian: each org's own threshold on that org's evaluated incidents, next to the global threshold there
    mond = {}
    key = "ltt model blind" if proto == "official" else "ltt model"
    s, g_thr = scores_ev[key], th[proto][key][str(PRIMARY_ALPHA)]["threshold"]
    for o, t in th[proto]["mondrian model"].items():
        m = org == int(o)
        mond[o] = {"threshold": t["threshold"], "own": evaluate(s[m], tp[m], t["threshold"], org[m], PRIMARY_ALPHA),
                   "global_threshold": evaluate(s[m], tp[m], g_thr, org[m], PRIMARY_ALPHA)}
    res["mondrian model"] = mond
    return res, masks


def policy_pairs(masks, tp, org, pairs):
    """Paired closed-share and TP-loss-share differences (org-cluster CIs) for (a, b) policy pairs, every alpha."""
    return {f"{a} - {b}": {str(al): paired_share_diff(masks[a][str(al)], masks[b][str(al)], tp, org) for al in ALPHAS}
            for a, b in pairs}


def loss_ratio(closed, strat, tp, org, n_boot=N_DRAWS, seed=SEED):
    """TP loss share inside the stratum vs among the other TPs, and their ratio, org-cluster bootstrap CI."""
    oc = codes(org)
    cols = [closed & strat, strat, closed & tp & ~strat, tp & ~strat]
    per = np.stack([np.bincount(oc, weights=x.astype(float), minlength=oc.max() + 1) for x in cols], 1)
    obs = per.sum(0)
    rng = np.random.default_rng(seed)
    b = rng.poisson(1.0, size=(n_boot, len(per))).astype(float) @ per
    ins, outs = obs[0] / max(obs[1], 1), obs[2] / max(obs[3], 1)
    with np.errstate(divide="ignore", invalid="ignore"):
        rb = (b[:, 0] / np.maximum(b[:, 1], 1)) / (b[:, 2] / np.maximum(b[:, 3], 1))
    rb = rb[np.isfinite(rb)]
    return {"loss_share_in_stratum": round(float(ins), 4), "loss_share_other_tp": round(float(outs), 5),
            "ratio": round(float(ins / outs), 1) if outs > 0 else None,
            "ratio_org_ci": [round(float(v), 1) for v in np.percentile(rb, [2.5, 97.5])] if len(rb) else None}


def stratum_block(c, rows, s_reg, s_content, which, masks):
    """Stratum readouts on one evaluated set, all incidents and without June 13 (s_content None: no AUC pair).
    masks: {policy: {alpha: closed mask}} - the model and the rules, so the readout shows whether the rules close
    the same stratum TPs (then the cause is the memory itself, not the learned model)."""
    ben = benign_memory(c.sp, which)[rows]
    y, org, fd, content = c.y[rows], c.org[rows], c.fd[rows], c.content[rows]
    out = {}
    for name, m in [("all", np.ones(len(rows), bool)), ("without June 13", fd != STORM_DAY)]:
        r = stratum_readout(y[m], s_reg[m], s_reg[m] if s_content is None else s_content[m], ben[m], None,
                            org[m], fd[m], content[m])
        if s_content is None:
            for k in ["auc_content", "auc_diff", "auc_diff_org_ci", "ap_content"]:
                r.pop(k, None)
        tpm = y[m] == TP
        strat = ben[m] & tpm
        for pol, per_a in masks.items():
            for a, closed in per_a.items():
                cl = closed[m]
                r[f"{pol} | alpha {a}"] = {
                    "closed_tp": int((cl & tpm).sum()), "closed_tp_in_stratum": int((cl & strat).sum()),
                    "stratum_share_of_closed_tp": round(float((cl & strat).sum() / max((cl & tpm).sum(), 1)), 4),
                    "closed_share_in_population": round(float(ben[m][cl].mean()), 4) if cl.any() else None,
                    "tp_share_closed_inside_population": round(float(tpm[cl & ben[m]].mean()), 5) if (cl & ben[m]).any() else None,
                    "tp_share_closed_outside_population": round(float(tpm[cl & ~ben[m]].mean()), 5) if (cl & ~ben[m]).any() else None,
                    **loss_ratio(cl, strat, tpm, org[m])}
        out[name] = r
    return out


def temporal_content_score(c, rows):
    """Content-only LightGBM of the temporal protocol (src.temporal, base features, fit at the cut)."""
    t2 = np.load(TEMPORAL / "targets.npy")
    pos = np.full(len(c.sp), -1)
    pos[t2] = np.arange(len(t2))
    assert (pos[rows] >= 0).all()
    return np.load(TEMPORAL / "d0__past__base.npy")[pos[rows], TP]


def temporal_eval_scores(c, key):
    return {**{f"ltt {p}": c.tmp[(p, "d0")][1][key] for p in T_POLICIES},
            "naive model": c.tmp[("model", "d0")][1][key]}


def design():
    return {"alphas": ALPHAS, "primary_alpha": PRIMARY_ALPHA, "delta": DELTA, "q_step": Q_STEP, "q_max": Q_MAX,
            "start_factor": START_FACTOR, "n_min": {str(a): n_min(a) for a in ALPHAS},
            "temporal_dev_share": DEV_SHARE, "dev_seed": DEV_SEED, "n_draws": N_DRAWS,
            "mondrian_min_cal": MONDRIAN_MIN_CAL, "min_closed_per_org": {str(a): min_closed(a) for a in ALPHAS},
            "benign_memory": {"m_orgsig_n_log_ge": BENIGN_N_LOG, "m_orgsig_rate_TP_le": BENIGN_RATE_TP},
            "hard_rule_k_grid": K_GRID}


REGISTERED = RESULTS_DIR / "auto_close_registered.json"   # the frozen thresholds (committed before the test run)
OFF_PAIRS = [("ltt model blind", "ltt chain plain"), ("ltt model blind", "ltt lookup plain"),   # registered
             ("ltt model plain", "ltt chain plain"), ("ltt model blind", "ltt chain blind"),    # plain/plain, blind/blind
             ("ltt model blind", "hard rule plain"), ("ltt model blind", "naive model blind"),
             ("ltt model plain", "ltt lookup plain"), ("ltt model blind", "ltt lookup blind"),
             ("ltt model plain", "hard rule plain"), ("ltt model blind", "hard rule blind")]
T_PAIRS = [("ltt model", "ltt chain"), ("ltt model", "ltt lookup"), ("ltt model", "hard rule"),
           ("ltt model", "naive model")]


def same_thresholds(a, b, path="thresholds"):
    """Frozen-threshold check: integers, None and strings exactly; floats with rtol 1e-6 (a clean-clone rerun may
    change the last bits of upstream model scores)."""
    if isinstance(a, dict):
        assert isinstance(b, dict) and a.keys() == b.keys(), path
        for k in a:
            same_thresholds(a[k], b[k], f"{path}/{k}")
    elif isinstance(a, float) or isinstance(b, float):
        assert a is not None and b is not None and np.isclose(a, b, rtol=1e-6, atol=0), (path, a, b)
    else:
        assert a == b, (path, a, b)


def freeze(th):
    """Write the thresholds once; on any later run check that they are reproduced instead of overwriting them."""
    th = json.loads(json.dumps(th))
    if REGISTERED.exists():
        same_thresholds(json.loads(REGISTERED.read_text(encoding="utf-8")), th)
        print("thresholds reproduce", REGISTERED.name, flush=True)
    else:
        REGISTERED.write_text(json.dumps(th, indent=1), encoding="utf-8")
        print("thresholds written to", REGISTERED.name, flush=True)


def temporal_bootstrap(c, key):
    """Incident-level and organization-level bootstrap of the temporal calibration set, thresholds applied to key."""
    rows = c.post[key]
    org_cal = c.org[c.cal_rows][c.t_cal]
    out = {}
    for policy, draws in [("model", N_DRAWS), ("chain", 300), ("lookup", 300)]:
        sc, tc, dev, ev = c.temporal_split(policy)
        out[policy] = {
            "incident": bootstrap_shift_validity(sc, tc, ev[key], c.tp[rows], chooser(dev), ALPHAS, draws, SEED),
            "org_clustered": bootstrap_shift_validity(sc, tc, ev[key], c.tp[rows], chooser(dev), ALPHAS,
                                                      min(draws, 300), SEED, org_cal)}
    return out


def prereg():
    """Validation numbers for the pre-registration. Reads labels of: train-proper OOF (official development), the
    official calibration slice, the temporal calibration days (June 11-12) and train post (temporal validation).
    No official-test or test-post label is read. Thresholds go to REGISTERED once (never overwritten)."""
    start = time.time()
    c = Context()
    out = {"design": {**design(), "temporal_cal_rows": int(len(c.cal_rows)), "temporal_cal_testing": int(c.t_cal.sum()),
                      "temporal_cal_dev": int(c.t_dev.sum())}}
    th = thresholds(c)
    freeze(th)
    out["thresholds"] = th
    print("thresholds", round(time.time() - start), "s", flush=True)
    # official development: re-draws of a calibration-sized set from train-proper OOF. The grid comes from the
    # evaluated part's unlabeled scores (the pool itself is the development data here); the registered run's pool
    # re-draws use the fixed OOF grid and report this variant too.
    tp_oof, org_oof = c.tp[c.proper], codes(c.org[c.proper])
    out["official_dev_redraws"] = {}
    for policy, draws in [("model", 500), ("chain", 200), ("lookup", 200)]:
        sc = c.dev_off[policy]
        out["official_dev_redraws"][policy] = {
            "incident": redraw_validity(sc, tp_oof, len(c.calib), chooser(None), ALPHAS, draws, SEED),
            "org_clustered": redraw_validity(sc, tp_oof, len(c.calib), chooser(None), ALPHAS, draws, SEED, org_oof)}
        print("dev redraws", policy, round(time.time() - start), "s", flush=True)
    # temporal validation: thresholds from June 11-12 applied to train post
    rows = c.post["train post"]
    sc_ev = temporal_eval_scores(c, "train post")
    res, masks = apply_policies(c, th, "temporal", rows, sc_ev, {"hard rule": c.counts["temporal"][rows]})
    out["temporal_train_post"] = res
    out["temporal_train_post_pairs"] = policy_pairs(masks, c.tp[rows], c.org[rows], T_PAIRS)
    out["temporal_train_post_bootstrap"] = temporal_bootstrap(c, "train post")
    print("temporal", round(time.time() - start), "s", flush=True)
    # stratum: temporal train post (registered score = calibration model), official CV OOF (secondary)
    out["stratum"] = {
        "temporal train post": stratum_block(c, rows, sc_ev["ltt model"], temporal_content_score(c, rows), "temporal",
                                             {k: masks[k] for k in ["ltt model", "ltt chain", "ltt lookup", "hard rule"]}),
        "official CV OOF": stratum_block(c, c.proper, c.dev_off["model"],
                                         np.load(PROCESSED_DIR / "oof" / "lgbm__base.npy")[:, TP], "official_cv", {})}
    out["org_protocol"] = org_infeasibility(c.sp, c.y, ALPHAS + [0.05], DELTA)
    out["seconds"] = round(time.time() - start, 1)
    (RESULTS_DIR / "auto_close_prereg.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    print("done", out["seconds"], "s")


def queue_link(c, s, per_alpha):
    """Do auto-closed incidents fall into the expert queue (499 orgs x top-20 test incidents, QueueRank 1-20)?"""
    q = pd.read_parquet(PROCESSED_DIR / "queue.parquet")
    t = c.sp.iloc[c.test][["OrgId", "IncidentId"]].reset_index(drop=True)
    t["pos"] = np.arange(len(t))
    m = q.merge(t, on=["OrgId", "IncidentId"], how="inner")
    out = {"queue_rows": int(len(q)), "matched": int(len(m))}
    tp = c.tp[c.test][m["pos"].to_numpy()]
    out["queue_tp_share"] = round(float(tp.mean()), 4)
    rank = m["QueueRank"].to_numpy()
    for a in ALPHAS:
        thr = per_alpha[str(a)]["threshold"]
        closed = np.zeros(len(m), bool) if thr is None else s[m["pos"].to_numpy()] <= thr
        out[f"alpha {a}"] = {"closed_share": round(float(closed.mean()), 4), "closed_tp": int((closed & tp).sum()),
                             **{f"closed_share_rank_{lo}-{hi}": round(float(closed[(rank >= lo) & (rank <= hi)].mean()), 4)
                                for lo, hi in [(1, 5), (6, 10), (11, 20)]}}
    return out


def flat_rows(proto, eval_set, res):
    rows = []
    for name, per_a in res.items():
        if name.startswith("mondrian"):
            continue
        for a, r in per_a.items():
            rows.append({"protocol": proto, "evaluation": eval_set, "policy": name, "alpha": float(a),
                         "threshold_or_k": r.get("threshold", r.get("k")), "closed_share": r["closed_share"],
                         "closed": r["closed"], "tp_closed": r["tp_closed"], "realized_risk": r.get("realized_risk"),
                         "exact_95": r.get("exact_95"), "org_ci": r.get("org_ci"), "over_alpha": r.get("over_alpha"),
                         "tp_loss_share": r["tp_loss_share"]})
    return rows


def test():
    """The registered run: thresholds recomputed and checked against REGISTERED (frozen before this run), applied
    once to the official test set and to temporal test post."""
    start = time.time()
    pre = json.loads((RESULTS_DIR / "auto_close_prereg.json").read_text(encoding="utf-8"))
    c = Context()
    th = thresholds(c)
    assert REGISTERED.exists(), "run prereg first: the thresholds must be frozen before the test run"
    same_thresholds(json.loads(REGISTERED.read_text(encoding="utf-8")), json.loads(json.dumps(th)))
    out = {"design": pre["design"], "thresholds": th}
    flat = []
    # ---- official test
    ev = {f"ltt {p} {a}": c.off[(p, a)][1] for p, a in OFF_POLICIES}
    ev["naive model blind"] = c.off[("model", "blind")][1]
    cnt = {f"hard rule {arm}": c.counts[f"official_{arm}"][c.test] for arm in ["plain", "blind"]}
    res, masks = apply_policies(c, th, "official", c.test, ev, cnt)
    out["official_test"] = res
    out["official_test_pairs"] = policy_pairs(masks, c.tp[c.test], c.org[c.test], OFF_PAIRS)
    flat += flat_rows("official", "test", res)
    # validity: re-draws of a calibration-sized set from the pool calibration + test. Grid from the fixed
    # development data (as in the registered run); the org-clustered draw also with the grid from the evaluated
    # part, as in the development re-draws.
    out["official_pool_redraws"] = {}
    for policy, arm, draws in [("model", "blind", N_DRAWS), ("chain", "plain", 300)]:
        sc = np.concatenate(c.off[(policy, arm)])
        t = np.concatenate([c.tp[c.calib], c.tp[c.test]])
        o = codes(np.concatenate([c.org[c.calib], c.org[c.test]]))
        ch = chooser(c.dev_off[policy])
        out["official_pool_redraws"][f"{policy} {arm}"] = {
            "incident": redraw_validity(sc, t, len(c.calib), ch, ALPHAS, draws, SEED),
            "org_clustered": redraw_validity(sc, t, len(c.calib), ch, ALPHAS, draws, SEED, o),
            "org_clustered_grid_from_rest": redraw_validity(sc, t, len(c.calib), chooser(None), ALPHAS,
                                                            min(draws, 300), SEED, o)}
        print("pool redraws", policy, round(time.time() - start), "s", flush=True)
    out["queue"] = queue_link(c, c.off[("model", "blind")][1], th["official"]["ltt model blind"])
    out["stratum_official_test_descriptive"] = stratum_block(
        c, c.test, c.off[("model", "blind")][1], None, "official_test",
        {k: masks[k] for k in ["ltt model blind", "ltt chain plain", "ltt lookup plain", "hard rule plain"]})
    # ---- temporal test post
    rows = c.post["test post"]
    sc_ev = temporal_eval_scores(c, "test post")
    res, masks = apply_policies(c, th, "temporal", rows, sc_ev, {"hard rule": c.counts["temporal"][rows]})
    out["temporal_test_post"] = res
    out["temporal_test_post_pairs"] = policy_pairs(masks, c.tp[rows], c.org[rows], T_PAIRS)
    flat += flat_rows("temporal d0", "test post", res)
    out["temporal_test_post_bootstrap"] = temporal_bootstrap(c, "test post")
    out["stratum_temporal_test_post"] = stratum_block(
        c, rows, sc_ev["ltt model"], temporal_content_score(c, rows), "temporal",
        {k: masks[k] for k in ["ltt model", "ltt chain", "ltt lookup", "hard rule"]})
    # validation rows next to the test rows in the flat table
    flat += flat_rows("temporal d0", "train post (validation)", pre["temporal_train_post"])
    out["seconds"] = round(time.time() - start, 1)
    (RESULTS_DIR / "auto_close.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    pd.DataFrame(flat).to_csv(RESULTS_DIR / "auto_close.csv", index=False)
    figures()
    print("done", out["seconds"], "s")

SERIES = {"model": "#257de0", "chain": "#f47230", "lookup": "#00b894", "hard rule": "#f2a600"}
INK, INK2, GRID = "#191919", "#666666", "#e5e5e5"


def _axes_style(ax):
    for side in ["top", "right"]:
        ax.spines[side].set_visible(False)
    for side in ["left", "bottom"]:
        ax.spines[side].set_color(INK2)
    ax.tick_params(colors=INK2, labelsize=8)
    ax.grid(axis="y", color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)


def figures():
    """Figures of the registered run (results/figures/auto_close_*.png), from results/auto_close.json only."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    d = json.loads((RESULTS_DIR / "auto_close.json").read_text(encoding="utf-8"))
    fig_dir = RESULTS_DIR / "figures"
    fig_dir.mkdir(exist_ok=True)
    # 1. work removed vs realized TP share among closed, per policy, at the three alphas (org-cluster 95% bars)
    panels = [("Official test (registered pairing)", "official_test",
               {"model": "ltt model blind", "chain": "ltt chain plain", "lookup": "ltt lookup plain",
                "hard rule": "hard rule plain"}),
              ("Temporal d = 0, test post (June 13-17)", "temporal_test_post",
               {"model": "ltt model", "chain": "ltt chain", "lookup": "ltt lookup", "hard rule": "hard rule"})]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.4), sharey=True)
    for ax, (title, key, pols) in zip(axes, panels):
        for a in ALPHAS:
            ax.axhline(100 * a, color=INK2, linewidth=0.8, linestyle=(0, (4, 3)))
            ax.text(1, 100 * a, f" alpha {100 * a:g}%", color=INK2, fontsize=7, va="bottom", ha="left",
                    transform=ax.get_yaxis_transform())
        for label, name in pols.items():
            r = [d[key][name][str(a)] for a in ALPHAS]
            r = [x for x in r if x["closed"] > 0]
            xs = np.array([100 * x["closed_share"] for x in r])
            ys = np.array([100 * x["realized_risk"] for x in r])
            lo = np.array([100 * (x["org_ci"] or [x["realized_risk"]] * 2)[0] for x in r])
            hi = np.array([100 * (x["org_ci"] or [x["realized_risk"]] * 2)[1] for x in r])
            ax.errorbar(xs, ys, yerr=[ys - lo, hi - ys], color=SERIES[label], linewidth=2, marker="o", markersize=6,
                        markeredgecolor="white", markeredgewidth=1.5, elinewidth=1, capsize=0, label=label, zorder=3)
        ax.set_title(title, fontsize=10, color=INK, loc="left")
        ax.set_xlabel("closed share = analyst work removed (%)", fontsize=8, color=INK2)
        ax.set_xlim(0, 85)
        _axes_style(ax)
    axes[0].set_ylabel("TP share among closed incidents (%)", fontsize=8, color=INK2)
    axes[0].set_ylim(0, 1.3)
    axes[0].legend(frameon=False, fontsize=8, loc="upper left")
    fig.suptitle("Each point: a threshold certified on calibration data at alpha 0.1 / 0.5 / 1%, applied once; "
                 "lines join separately certified thresholds; bars: org-cluster 95%", fontsize=9, color=INK,
                 x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(fig_dir / "auto_close_tradeoff.png", dpi=150)
    plt.close(fig)
    # 2. temporal per day, model, alpha 0.5% and 1%, exact 95% intervals
    fig, ax = plt.subplots(figsize=(6.6, 3.8))
    colors = {"0.005": "#257de0", "0.01": "#6a4ce2"}
    for j, a in enumerate(["0.005", "0.01"]):
        days = d["temporal_test_post"]["ltt model"][a]["per_day"]
        names = list(days)
        n = np.array([days[k]["closed"] for k in names])
        k = np.array([days[k]["tp_closed"] for k in names])
        ys = 100 * k / np.maximum(n, 1)
        lo = 100 * np.where(k > 0, beta.ppf(0.025, np.maximum(k, 1), n - k + 1), 0)
        hi = 100 * beta.ppf(0.975, k + 1, n - k)
        xs = np.arange(len(names)) + (j - 0.5) * 0.12
        ax.errorbar(xs, ys, yerr=[ys - lo, hi - ys], color=colors[a], linewidth=2, marker="o", markersize=6,
                    markeredgecolor="white", markeredgewidth=1.5, elinewidth=1, capsize=0,
                    label=f"alpha {100 * float(a):g}%")
        ax.axhline(100 * float(a), color=colors[a], linewidth=0.8, linestyle=(0, (4, 3)))
    n1 = [d["temporal_test_post"]["ltt model"]["0.01"]["per_day"][k]["closed"] for k in names]
    ax.set_xticks(range(len(names)), [f"June {int(k[-2:])}\nn={c:,}" for k, c in zip(names, n1)], fontsize=8)
    ax.set_ylabel("TP share among closed (%)", fontsize=8, color=INK2)
    ax.set_xlabel("first day of the incident (June 13 = detector storm day; n = closed at alpha 1%)", fontsize=8,
                  color=INK2)
    ax.set_title("Temporal test post, LTT rule on the model, per day (dashed: alpha; bars: exact 95%)",
                 fontsize=9.5, color=INK, loc="left")
    ax.set_ylim(0, 1.3)
    ax.legend(frameon=False, fontsize=8, loc="upper right", ncol=2)
    _axes_style(ax)
    fig.tight_layout()
    fig.savefig(fig_dir / "auto_close_days.png", dpi=150)
    plt.close(fig)
    # 3. stratum: share of each TP group auto-closed, alpha 1%, temporal test post
    st = d["stratum_temporal_test_post"]["all"]
    pols = ["ltt model", "ltt chain", "ltt lookup", "hard rule"]
    n_s, n_o = st["stratum_tp"], st["n_tp"] - st["stratum_tp"]
    fig, ax = plt.subplots(figsize=(6.6, 3.8))
    x = np.arange(len(pols))
    rs = [st[f"{p} | alpha 0.01"] for p in pols]
    inside = [100 * r["loss_share_in_stratum"] for r in rs]
    other = [100 * r["loss_share_other_tp"] for r in rs]
    ax.bar(x - 0.19, inside, width=0.36, color="#257de0", label=f"TPs with benign (org, detector set) memory ({n_s})",
           zorder=3)
    ax.bar(x + 0.19, other, width=0.36, color="#f47230", label=f"all other TPs ({n_o:,})", zorder=3)
    for i, r in enumerate(rs):
        ins, oth = r["closed_tp_in_stratum"], r["closed_tp"] - r["closed_tp_in_stratum"]
        ax.text(i - 0.19, inside[i] + 1.5, f"{ins} of {n_s}", ha="center", fontsize=7.5, color=INK)
        ax.text(i + 0.19, other[i] + 1.5, f"{oth} of {n_o:,}", ha="center", fontsize=7.5, color=INK)
    ax.set_xticks(x, ["LTT model", "LTT chain", "LTT lookup*", "hard rule"], fontsize=8)
    ax.set_ylabel("share of the group's TPs auto-closed (%)", fontsize=8, color=INK2)
    ax.set_ylim(0, 135)
    ax.set_title("Share of each TP group auto-closed, alpha 1%, temporal test post", fontsize=10, color=INK, loc="left")
    ax.text(0, -0.16, "* the stratum is defined by the lookup's own smoothed TP rate, so its 100% holds by construction",
            transform=ax.transAxes, fontsize=7, color=INK2, va="top")
    ax.set_yticks([0, 20, 40, 60, 80, 100])
    ax.legend(frameon=False, fontsize=8, loc="upper left", ncol=2)
    _axes_style(ax)
    fig.tight_layout()
    fig.savefig(fig_dir / "auto_close_stratum.png", dpi=150)
    plt.close(fig)


def posthoc():
    """Readouts decided AFTER the registered run (stage-end review); post hoc, not part of the registered result.
    From the registered predictions and thresholds only (no new threshold, no new model):
    1. organizations above / below the per-org size cut (>= ceil(2 / alpha) closed incidents) as two groups
    2. official test without OrgId 24 (the largest single excess)
    3. expert queue (20 incidents from each of 499 organizations, so organizations weigh equally): TP share among
       closed with an org-cluster interval
    4. overdispersion: for organizations flagged by the binomial test (official, alpha 1%), how many distinct detector
       sets and days their closed TPs come from
    5. closed TPs by organization size (labeled train-proper incidents of the org) and by (org, detector set) memory
       depth (visible references), official test and temporal test post, alpha 1%
    6. exchangeability check: calibration vs test composition by organization size bucket"""
    from src.memory_sets import load_inc
    d = json.loads((RESULTS_DIR / "auto_close.json").read_text(encoding="utf-8"))
    c = Context()
    th = d["thresholds"]
    out = {"note": "post hoc: decided after the registered run; descriptive"}
    sets = {"official test": (c.test, c.off[("model", "blind")][1], th["official"]["ltt model blind"],
                              pd.read_parquet(PROCESSED_DIR / "memory_official.parquet", columns=["m_orgsig_n_log"])),
            "temporal test post": (c.post["test post"], c.tmp[("model", "d0")][1]["test post"], th["temporal"]["ltt model"],
                                   pd.read_parquet(PROCESSED_DIR / "memory_delay0.parquet", columns=["m_orgsig_n_log"]))}
    labeled = pd.Series(c.org[c.proper]).value_counts()
    size_of = pd.Series(c.org).map(labeled).fillna(0).to_numpy()
    size_bucket = np.select([size_of < 200, size_of < 2000], ["< 200", "200-1,999"], ">= 2,000")
    out["split_by_org_closed_count"], out["by_org_size_and_memory_depth"] = {}, {}
    for name, (rows, s, per_a, mem) in sets.items():
        tp, org = c.tp[rows], c.org[rows]
        r1 = {}
        for a in ALPHAS:
            closed = s <= per_a[str(a)]["threshold"] if per_a[str(a)]["threshold"] is not None else np.zeros(len(rows), bool)
            cnt = pd.Series(org[closed]).value_counts()
            big = np.isin(org, cnt[cnt >= min_closed(a)].index.to_numpy())
            r1[str(a)] = {g: {"closed": int((closed & m).sum()), "tp_closed": int((closed & m & tp).sum()),
                              "tp_share": round(float(tp[closed & m].mean()), 5) if (closed & m).any() else None}
                          for g, m in [(f"orgs >= {min_closed(a)} closed", big), ("other orgs", ~big)]}
        out["split_by_org_closed_count"][name] = r1
        closed = s <= per_a[str(PRIMARY_ALPHA)]["threshold"]
        n_ref = np.expm1(mem["m_orgsig_n_log"].to_numpy()[rows])
        depth = np.select([n_ref < 1, n_ref < 5, n_ref < 50], ["0", "1-4", "5-49"], "50+")
        tab = {}
        for col, lab in [("org size (labeled train incidents)", size_bucket[rows]), ("(org, sig) references", depth)]:
            g = pd.DataFrame({"k": lab, "closed": closed, "tpc": closed & tp, "tp": tp}).groupby("k").sum()
            tab[col] = {str(k): {"closed": int(v["closed"]), "tp_closed": int(v["tpc"]), "tps": int(v["tp"]),
                                 "tp_share_closed": round(v["tpc"] / v["closed"], 5) if v["closed"] else None,
                                 "tp_loss_share": round(v["tpc"] / v["tp"], 4) if v["tp"] else None}
                        for k, v in g.iterrows()}
        out["by_org_size_and_memory_depth"][name] = tab
    # 2. official test without OrgId 24
    rows, s, per_a, _ = sets["official test"]
    keep = c.org[rows] != 24
    out["official_without_org_24"] = {str(a): evaluate(s[keep], c.tp[rows][keep], per_a[str(a)]["threshold"],
                                                       c.org[rows][keep], a) for a in ALPHAS}
    # 3. queue
    q = pd.read_parquet(PROCESSED_DIR / "queue.parquet")
    t = c.sp.iloc[c.test][["OrgId", "IncidentId"]].reset_index(drop=True)
    t["pos"] = np.arange(len(t))
    m = q.merge(t, on=["OrgId", "IncidentId"])["pos"].to_numpy()
    out["queue"] = {str(a): evaluate(s[m], c.tp[rows][m], per_a[str(a)]["threshold"], c.org[rows][m], a) for a in ALPHAS}
    # 4. overdispersion among flagged organizations (official, alpha 1%)
    _, sig = load_inc()
    closed = s <= per_a[str(PRIMARY_ALPHA)]["threshold"]
    det = d["official_test"]["ltt model blind"][str(PRIMARY_ALPHA)]["per_org"]["groups_detail"]
    flagged = [int(g) for g, (n, k) in det.items() if binom.sf(k - 1, n, PRIMARY_ALPHA) < 0.05]
    od = {}
    for o in flagged:
        mm = closed & (c.org[rows] == o) & c.tp[rows]
        od[str(o)] = {"closed": det[str(o)][0], "tp_closed": int(mm.sum()),
                      "distinct_detector_sets": int(len(np.unique(sig[rows][mm]))),
                      "distinct_days": int(len(np.unique(c.fd[rows][mm])))}
    out["overdispersion_flagged_orgs_official_1pct"] = od
    # 6. composition by org size bucket: calibration vs test
    out["org_size_composition"] = {nm: {b: round(float((size_bucket[r] == b).mean()), 4) for b in ["< 200", "200-1,999", ">= 2,000"]}
                                   for nm, r in [("calibration", c.calib), ("official test", c.test),
                                                 ("temporal calibration", c.cal_rows[c.t_cal]),
                                                 ("temporal test post", c.post["test post"])]}
    (RESULTS_DIR / "auto_close_posthoc.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(json.dumps(out, indent=1)[:4000])

if __name__ == "__main__":
    if sys.argv[1:] == ["prereg"]:
        prereg()
    elif sys.argv[1:] == ["test"]:
        test()
    elif sys.argv[1:] == ["figures"]:
        figures()
    elif sys.argv[1:] == ["posthoc"]:
        posthoc()
    else:
        raise SystemExit(__doc__)
