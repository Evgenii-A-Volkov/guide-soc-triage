"""Stage 4, F1: auto-closing with a guarantee per group of incidents (group-conditional Learn-then-Test).

Usage (from the repository root, after python -m src.auto_close test):
    python -m src.group_close design     # development readouts on train-proper OOF: per-group calibration of the
                                         # score under the global threshold (reliability), bucket sizes
    python -m src.group_close redraws    # validity and cost by repeated re-draws of calibration / development /
                                         # evaluation sets from train-proper OOF (the primary evaluation)
    python -m src.group_close certify    # thresholds per group on the official calibration slice (development =
                                         # train-proper OOF); written once to results/group_close_registered.json
    python -m src.group_close posthoc    # the certified thresholds on the official test (post hoc: the test was
                                         # read for auto-closing in stage 3)

Output: results/group_close_{design,redraws,registered,posthoc}.json (figures: src.stage4_figures).

Why. The stage-3 guarantee is marginal: on the official test the TP share among closed incidents at alpha 1% was 5.6%
for incidents whose (org, detector set) has no graded history and 0.53% for 50+ references (post hoc). A
group-conditional certificate makes the promise per group: within every group the TP share among closed is <= alpha
(each statement with probability >= 1 - delta_g over the calibration draw), at the cost of closing less where memory
is thin. Prior work: ATTEST (Kaggle, awasim) controls miss rates of prediction sets per ATT&CK tactic / stage / size
group with a simultaneous (PAC) variant; here the risk is closure precision and the groups are memory depth.

Groups (two partitions, both named before any result of this module; a row's group uses only what its score saw):
    depth   visible (OrgId, detector set) references: 0 / 1-4 / 5-49 / 50+. Train-proper OOF rows: references in
            the other four folds (the memory_nested<k> table of their score); calibration and test rows: all
            train-proper references minus the own alert component (the blind memory of the registered score).
            OOF rows see 80% of the references calibration rows see, so equal edges mean slightly different depth.
    size    labeled reference incidents of the organization: < 200 / 200-1,999 / >= 2,000 (OOF rows: other folds).
Multiplicity: delta = 0.1 overall; each partition gets delta / 2, each of its B groups delta / (2 B), so all groups of
both partitions hold at once with probability >= 0.9 (union bound).

Procedure per group g and alpha (LTT, Angelopoulos et al. 2021, arXiv 2110.01052, with fixed-sequence testing):
    grid    label-free: quantiles of the group's development scores at closed shares Q_STEP .. Q_MAX
    start   from LABELED development data disjoint from calibration (LTT appendix: the order of the hypotheses may
            come from independent data): for each grid point, the development risk r and the expected number of
            calibration incidents closed m give the probability that the calibration test rejects there,
            P(Bin(m, r) <= c(m)), c(m) = the largest TP count whose binomial p-value at alpha is <= delta_g. The start
            is the grid point with the largest expected closed count at the first test (rejection probability x
            closed count) among points with rejection probability >= POWER_MIN; the sequence then walks toward more
            closing and stops at the first non-rejection. No such point -> the group closes nothing ("uncertifiable"
            is an allowed outcome). (A first version started at the most lenient point with rejection probability
            >= 0.8; by construction it closed nothing in about one draw in five; replaced after the first development
            re-draw run, docs/stage4_f1_preregistration.md section 10.) The stage-3 start (from the lowest scores) stops
            at its first step when the lowest scores of a group hold confident TPs, which happens in thin groups.
    test    exact binomial p-value of the TP count among the closed calibration incidents of the group (as stage 3)

Policies compared on the same draws:
    global s3      stage-3 rule: one threshold, grid start from the lowest scores (src.auto_close.certify), delta 0.1
    global dev     one threshold, development-chosen start (isolates the start rule), delta 0.1
    depth groups   per-group thresholds over the depth partition, delta / 8 each
    size groups    per-group thresholds over the size partition, delta / 6 each
    depth groups pruned  as depth groups, but delta / 2 is shared only among the groups whose development data
                   gives a start (no budget spent on groups that cannot be certified)
    deep only 5    one threshold certified on calibration incidents with >= 5 references; thinner memory is never
                   closed (sent to analysts), delta 0.1
    deep only 50   the same with >= 50 references
    hard rule      close if the (org, detector set) has >= k references and none was TP, k chosen on calibration
                   (no guarantee; src.auto_close.choose_k)

Re-draws (primary evaluation; train-proper OOF of lgbm_tuned base+memory, 636,397 incidents): each draw splits the
pool into calibration (70,711 = the calibration slice size), labeled development (DEV_SIZE) and evaluation (the rest),
either by incident or by organization (whole organizations go to one part). Per draw and policy: closed share, TP
loss share, realized TP share among closed overall and per group of both partitions. Reported: share of draws whose
realized share exceeds alpha overall / per group / in any group, mean closed shares.
"""
import json
import sys
import time

import numpy as np
import pandas as pd
from scipy.stats import binom

from src.auto_close import (ALPHAS, DELTA, PRIMARY_ALPHA, Q_MAX, Q_STEP, TP, certify, choose_k, closed_counts,
                            hard_rule_closed, orgsig_counts)
from src.baselines import codes
from src.config import PROCESSED_DIR, RESULTS_DIR
from src.models import load_common

DEPTH_EDGES = [1, 5, 50]                  # references: 0 | 1-4 | 5-49 | 50+
DEPTH_LABELS = ["0", "1-4", "5-49", "50+"]
SIZE_EDGES = [200, 2000]                  # labeled reference incidents of the org: < 200 | 200-1,999 | >= 2,000
SIZE_LABELS = ["< 200", "200-1,999", ">= 2,000"]
PARTITIONS = {"depth": DEPTH_LABELS, "size": SIZE_LABELS}
POWER_MIN = 0.5
N_CAL = 70711
DEV_SIZE = 150000
N_DRAWS = {"incident": 300, "org": 300}
SEED = 0
REGISTERED = RESULTS_DIR / "group_close_registered.json"


# ---------------------------------------------------------------- groups


def groups(sp, y):
    """Group codes for every incident: {"depth": int array 0..3, "size": int array 0..2}, plus the reference counts.
    Train-proper rows: other folds; calibration / test rows: all train-proper references (depth minus the own alert
    component, as the blind registered score saw it)."""
    fold = sp["fold_official"].to_numpy()
    proper = fold >= 0
    plain = orgsig_counts(sp, y, "official_plain").sum(axis=1)
    blind = orgsig_counts(sp, y, "official_blind").sum(axis=1)
    n_ref = np.where(proper, plain, blind)
    org = sp["OrgId"].to_numpy()
    total = pd.Series(org[proper]).value_counts()
    size = pd.Series(org).map(total).fillna(0).to_numpy().copy()
    for k in range(5):
        per = pd.Series(org[fold == k]).value_counts()
        m = fold == k
        size[m] -= pd.Series(org[m]).map(per).to_numpy()
    return {"depth": np.digitize(n_ref, DEPTH_EDGES), "size": np.digitize(size, SIZE_EDGES)}, n_ref, size


def check_depth_against_memory(sp, n_ref):
    """The OOF reference counts equal the (org, sig) memory the OOF score was computed with (memory_nested<k>);
    the blind counts equal memory_official.parquet."""
    fold = sp["fold_official"].to_numpy()
    for k in range(5):
        m = pd.read_parquet(PROCESSED_DIR / f"memory_nested{k}.parquet", columns=["m_orgsig_n_log"])["m_orgsig_n_log"]
        assert np.allclose(np.expm1(m.to_numpy()[fold == k]), n_ref[fold == k], atol=1e-3), k
    m = pd.read_parquet(PROCESSED_DIR / "memory_official.parquet", columns=["m_orgsig_n_log"])["m_orgsig_n_log"]
    apply_rows = (sp["calib"] | (sp["split"] == "test")).to_numpy()
    assert np.allclose(np.expm1(m.to_numpy()[apply_rows]), n_ref[apply_rows], atol=1e-3)


# ---------------------------------------------------------------- certification with a development start


def reject_count(m, alpha, delta):
    """c(m): the largest TP count among m closed incidents whose binomial p-value P(Bin(m, alpha) <= c) is <= delta
    (-1 if none)."""
    m = np.maximum(np.asarray(m, dtype=int), 0)
    c = binom.ppf(delta, m, alpha)                       # smallest c with cdf >= delta
    c = np.where(binom.cdf(c, m, alpha) <= delta, c, c - 1)
    return np.where(m > 0, c, -1)


def start_index(dev_s, dev_tp, grid, n_cal, alpha, delta):
    """Start of the fixed sequence from labeled development data: the grid point with the largest expected number
    of closed incidents at the first test, (predicted rejection probability) x (development closed count), among
    points whose predicted rejection probability is >= POWER_MIN (-1 = none: the group closes nothing)."""
    n, k = closed_counts(dev_s, dev_tp, grid)
    r = np.where(n > 0, k / np.maximum(n, 1), 1.0)
    m = np.round(n * n_cal / max(len(dev_s), 1)).astype(int)
    c = reject_count(m, alpha, delta)
    power = np.where(c >= 0, binom.cdf(np.maximum(c, 0), np.maximum(m, 1), r), 0.0)
    value = np.where(power >= POWER_MIN, power * n, -1.0)
    return int(np.argmax(value)) if value.max() > 0 else -1


def certify_dev(cal_s, cal_tp, dev_s, dev_tp, alpha, delta):
    """Threshold certified on (cal_s, cal_tp): grid from development scores, start from development labels, fixed
    sequence toward more closing. Returns (threshold or None, info)."""
    if len(cal_s) == 0 or len(dev_s) == 0:
        return None, {"reason": "empty"}
    grid = np.unique(np.quantile(dev_s, np.arange(Q_STEP, Q_MAX + 1e-12, Q_STEP)))
    j0 = start_index(dev_s, dev_tp, grid, len(cal_s), alpha, delta)
    if j0 < 0:
        return None, {"reason": "no start", "n_cal": int(len(cal_s))}
    g = grid[j0:]
    n, k = closed_counts(cal_s, cal_tp, g)
    p = np.where(n > 0, binom.cdf(k, np.maximum(n, 1), alpha), 1.0)
    fail = np.flatnonzero(p > delta)
    last = (fail[0] if len(fail) else len(g)) - 1
    info = {"n_cal": int(len(cal_s)), "start_q": round(float(np.mean(dev_s <= g[0])), 4), "first_p": round(float(p[0]), 4)}
    if last < 0:
        return None, {**info, "reason": "start not rejected"}
    return float(g[last]), {**info, "steps": int(last + 1), "cal_closed": int(n[last]), "cal_tp_closed": int(k[last])}


# ---------------------------------------------------------------- policies


def policy_closed(name, alpha, s, tp, grp, counts, cal, dev, ev):
    """Closed mask over the evaluation rows ev for one policy (cal, dev, ev: boolean masks over the pool) and the
    per-group thresholds. grp: {"depth": codes, "size": codes}; counts: (N, 3) (org, sig) reference counts."""
    th = {}
    if name == "global s3":
        t = certify(s[cal], tp[cal], s[dev], alpha)["threshold"]
        th["all"] = t
        return (s[ev] <= t) if t is not None else np.zeros(ev.sum(), bool), th
    if name == "global dev":
        t, _ = certify_dev(s[cal], tp[cal], s[dev], tp[dev], alpha, DELTA)
        th["all"] = t
        return (s[ev] <= t) if t is not None else np.zeros(ev.sum(), bool), th
    if name in ("depth groups", "size groups"):
        part = name.split()[0]
        b = len(PARTITIONS[part])
        g = grp[part]
        closed = np.zeros(ev.sum(), bool)
        for v in range(b):
            t, _ = certify_dev(s[cal & (g == v)], tp[cal & (g == v)], s[dev & (g == v)], tp[dev & (g == v)],
                               alpha, DELTA / (2 * b))
            th[PARTITIONS[part][v]] = t
            if t is not None:
                closed |= (g[ev] == v) & (s[ev] <= t)
        return closed, th
    if name == "depth groups pruned":
        t_by = depth_pruned(s, tp, grp["depth"], cal, dev, alpha)
        th.update({DEPTH_LABELS[v]: t for v, t in t_by.items()})
        closed = np.zeros(ev.sum(), bool)
        for v, t in t_by.items():
            if t is not None:
                closed |= (grp["depth"][ev] == v) & (s[ev] <= t)
        return closed, th
    if name.startswith("deep only"):
        lo = int(name.split()[-1])
        deep = grp["depth"] >= DEPTH_EDGES.index(lo) + 1
        t, _ = certify_dev(s[cal & deep], tp[cal & deep], s[dev & deep], tp[dev & deep], alpha, DELTA)
        th["deep"] = t
        return (deep[ev] & (s[ev] <= t)) if t is not None else np.zeros(ev.sum(), bool), th
    if name == "hard rule":
        k = choose_k(counts[cal], tp[cal], alpha)
        th["k"] = k
        return hard_rule_closed(counts[ev], k) if k is not None else np.zeros(ev.sum(), bool), th
    raise ValueError(name)


def depth_pruned(s, tp, g, cal, dev, alpha):
    """Per-depth-group certificates with the depth partition's delta / 2 shared only among the groups whose
    development data gives a start (decided on development data alone, so the union bound still holds):
    {group code: threshold or None}."""
    b = len(DEPTH_LABELS)
    grid_of = {}
    live = []
    for v in range(b):
        ds, dt = s[dev & (g == v)], tp[dev & (g == v)]
        if len(ds) == 0:
            continue
        grid = np.unique(np.quantile(ds, np.arange(Q_STEP, Q_MAX + 1e-12, Q_STEP)))
        if start_index(ds, dt, grid, int((cal & (g == v)).sum()), alpha, DELTA / (2 * b)) >= 0:
            live.append(v)
    out = {v: None for v in range(b)}
    for v in live:
        out[v], _ = certify_dev(s[cal & (g == v)], tp[cal & (g == v)], s[dev & (g == v)], tp[dev & (g == v)],
                                alpha, DELTA / (2 * len(live)))
    return out


POLICIES = ["global s3", "global dev", "depth groups", "depth groups pruned", "size groups", "deep only 5",
            "deep only 50", "hard rule"]


def readout(closed, tp, grp):
    """Closed share, TP loss share, realized share overall and per group of both partitions (n closed, TPs)."""
    out = {"closed": int(closed.sum()), "tp_closed": int((closed & tp).sum()), "n": int(len(tp)), "tps": int(tp.sum())}
    for part, labels in PARTITIONS.items():
        g = grp[part]
        out[part] = [[int((closed & (g == v)).sum()), int((closed & tp & (g == v)).sum()), int((g == v).sum())]
                     for v in range(len(labels))]
    return out


def split_draw(rng, n, clusters=None):
    """(cal, dev, ev) boolean masks: by incident, or by whole clusters (organizations) in random order."""
    if clusters is None:
        o = rng.permutation(n)
        cal, dev = np.zeros(n, bool), np.zeros(n, bool)
        cal[o[:N_CAL]] = True
        dev[o[N_CAL:N_CAL + DEV_SIZE]] = True
        return cal, dev, ~(cal | dev)
    u = rng.permutation(clusters.max() + 1)
    cum = np.cumsum(np.bincount(clusters, minlength=len(u))[u])
    i1 = np.searchsorted(cum, N_CAL) + 1
    i2 = np.searchsorted(cum, cum[i1 - 1] + DEV_SIZE) + 1
    cal, dev = np.isin(clusters, u[:i1]), np.isin(clusters, u[i1:i2])
    return cal, dev, ~(cal | dev)


def summarize(draws, alpha):
    """Aggregate per-draw readouts of one policy at one alpha."""
    out = {"draws": len(draws)}
    tot = np.array([[d["closed"], d["tp_closed"], d["n"], d["tps"]] for d in draws], float)
    risk = np.where(tot[:, 0] > 0, tot[:, 1] / np.maximum(tot[:, 0], 1), 0.0)
    out.update(mean_closed_share=round(float((tot[:, 0] / tot[:, 2]).mean()), 4),
               mean_tp_loss_share=round(float((tot[:, 1] / tot[:, 3]).mean()), 5),
               violation_rate=round(float((risk > alpha).mean()), 4),
               share_of_draws_closing=round(float((tot[:, 0] > 0).mean()), 4),
               violation_rate_among_closing=(round(float((risk[tot[:, 0] > 0] > alpha).mean()), 4)
                                             if (tot[:, 0] > 0).any() else None),
               mean_realized=round(float(risk[tot[:, 0] > 0].mean()), 5) if (tot[:, 0] > 0).any() else None)
    for part, labels in PARTITIONS.items():
        a = np.array([d[part] for d in draws], float)          # draws x groups x (closed, tp closed, n)
        r = np.where(a[..., 0] > 0, a[..., 1] / np.maximum(a[..., 0], 1), 0.0)
        over = r > alpha
        out[part] = {lab: {"violation_rate": round(float(over[:, v].mean()), 4),
                           "mean_closed_share": round(float((a[:, v, 0] / np.maximum(a[:, v, 2], 1)).mean()), 4),
                           "mean_realized": (round(float(r[a[:, v, 0] > 0, v].mean()), 5)
                                             if (a[:, v, 0] > 0).any() else None),
                           "share_of_draws_closing": round(float((a[:, v, 0] > 0).mean()), 4)}
                     for v, lab in enumerate(labels)}
        out[part]["any_group_violation_rate"] = round(float(over.any(axis=1).mean()), 4)
        closing = a[..., 0].sum(axis=1) > 0
        out[part]["any_group_violation_rate_among_closing"] = (round(float(over[closing].any(axis=1).mean()), 4)
                                                               if closing.any() else None)
    return out


# ---------------------------------------------------------------- drivers


class Pool:
    """Train-proper OOF scores of lgbm_tuned base+memory with groups, labels, org codes and reference counts."""

    def __init__(self):
        sp, y, _ = load_common()
        self.sp, self.y = sp, y
        grp, n_ref, size = groups(sp, y)
        check_depth_against_memory(sp, n_ref)
        self.proper = np.flatnonzero(sp["fold_official"].to_numpy() >= 0)
        self.calib = np.flatnonzero(sp["calib"].to_numpy())
        self.test = np.flatnonzero((sp["split"] == "test").to_numpy())
        self.grp_all, self.n_ref, self.size = grp, n_ref, size
        p = self.proper
        self.s = np.load(PROCESSED_DIR / "oof" / "lgbm_tuned__base+memory.npy")[:, TP]   # train-proper order
        self.tp = (y == TP)[p]
        self.grp = {k: v[p] for k, v in grp.items()}
        self.org = codes(sp["OrgId"].to_numpy()[p])
        self.counts_all = orgsig_counts(sp, y, "official_plain")
        self.counts = self.counts_all[p]


def design():
    """Development readouts (train-proper OOF only): group sizes and TP shares; per group, the score's calibration
    under the global threshold that the stage-3 rule certifies on one random calibration-sized draw (mean P(TP) among
    closed vs realized TP share among closed) and a reliability table over score bins."""
    start = time.time()
    P = Pool()
    rng = np.random.default_rng(SEED)
    cal, dev, ev = split_draw(rng, len(P.s))
    out = {"pool": int(len(P.s)), "groups": {}, "global_threshold_calibration": {}, "reliability": {}}
    for part, labels in PARTITIONS.items():
        g = P.grp[part]
        out["groups"][part] = {lab: {"n": int((g == v).sum()), "tp_share": round(float(P.tp[g == v].mean()), 4),
                                     "calibration_slice_n": int((P.grp_all[part][P.calib] == v).sum()),
                                     "test_n": int((P.grp_all[part][P.test] == v).sum())}
                               for v, lab in enumerate(labels)}
    for a in ALPHAS:
        t = certify(P.s[cal], P.tp[cal], P.s[dev], a)["threshold"]
        closed = P.s <= t
        out["global_threshold_calibration"][str(a)] = {"threshold": t}
        for part, labels in PARTITIONS.items():
            g = P.grp[part]
            out["global_threshold_calibration"][str(a)][part] = {
                lab: {"closed": int((closed & (g == v)).sum()), "closed_share": round(float(closed[g == v].mean()), 4),
                      "mean_p_tp_closed": round(float(P.s[closed & (g == v)].mean()), 5),
                      "realized_tp_share_closed": round(float(P.tp[closed & (g == v)].mean()), 5)}
                for v, lab in enumerate(labels)}
    bins = [0, 1e-4, 1e-3, 3e-3, 1e-2, 3e-2, 0.1, 0.3, 1.0001]
    for part, labels in PARTITIONS.items():
        g = P.grp[part]
        tab = {}
        for v, lab in enumerate(labels):
            m = g == v
            b = np.digitize(P.s[m], bins) - 1
            tab[lab] = {f"[{bins[i]}, {bins[i + 1]})": [int((b == i).sum()), round(float(P.s[m][b == i].mean()), 5),
                                                         round(float(P.tp[m][b == i].mean()), 5)]
                        for i in range(len(bins) - 1) if (b == i).any()}
        out["reliability"][part] = {"columns": ["n", "mean P(TP)", "TP share"], **tab}
    out["seconds"] = round(time.time() - start, 1)
    (RESULTS_DIR / "group_close_design.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(json.dumps(out, indent=1)[:6000])


def redraws(n_draws=None):
    start = time.time()
    P = Pool()
    out = {"design": {"pool": int(len(P.s)), "n_cal": N_CAL, "dev_size": DEV_SIZE, "delta": DELTA,
                      "start_rule": "max expected closed at the first test", "power_min": POWER_MIN, "alphas": ALPHAS, "policies": POLICIES,
                      "partitions": PARTITIONS}}
    for kind in ["incident", "org"]:
        rng = np.random.default_rng(SEED)
        nd = n_draws or N_DRAWS[kind]
        per = {(p, a): [] for p in POLICIES for a in ALPHAS}
        n_parts = []
        for i in range(nd):
            cal, dev, ev = split_draw(rng, len(P.s), None if kind == "incident" else P.org)
            n_parts.append([int(cal.sum()), int(dev.sum()), int(ev.sum())])
            grp_ev = {k: v[ev] for k, v in P.grp.items()}
            for a in ALPHAS:
                for p in POLICIES:
                    closed, _ = policy_closed(p, a, P.s, P.tp, P.grp, P.counts, cal, dev, ev)
                    per[(p, a)].append(readout(closed, P.tp[ev], grp_ev))
            if (i + 1) % 25 == 0:
                print(kind, i + 1, round(time.time() - start), "s", flush=True)
        out[kind] = {"parts_cal_dev_eval_min_median_max": np.percentile(np.array(n_parts), [0, 50, 100], axis=0).astype(int).tolist(),
                     **{p: {str(a): summarize(per[(p, a)], a) for a in ALPHAS} for p in POLICIES}}
        (RESULTS_DIR / "group_close_redraws.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    out["seconds"] = round(time.time() - start, 1)
    (RESULTS_DIR / "group_close_redraws.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    print("done", out["seconds"], "s")


CERT_POLICIES = ["global dev", "depth groups", "depth groups pruned", "size groups", "deep only 5", "deep only 50"]


def official_thresholds(P):
    """Per-group thresholds certified on the official calibration slice (blind registered score, groups as the
    score saw them), development = all train-proper OOF (grid + start)."""
    from src.auto_close import official_scores
    s_cal = official_scores(P.sp)[("model", "blind")][0]
    tp_cal = (P.y == TP)[P.calib]
    g_cal = {k: v[P.calib] for k, v in P.grp_all.items()}
    out = {}
    for a in ALPHAS:
        out[str(a)] = {}
        for p in CERT_POLICIES:
            if p == "global dev":
                t, info = certify_dev(s_cal, tp_cal, P.s, P.tp, a, DELTA)
                out[str(a)][p] = {"all": t, "info": info}
            elif p == "depth groups pruned":
                s_all = np.concatenate([s_cal, P.s])
                t_all = np.concatenate([tp_cal, P.tp])
                g_all = np.concatenate([g_cal["depth"], P.grp["depth"]])
                is_cal = np.r_[np.ones(len(s_cal), bool), np.zeros(len(P.s), bool)]
                t_by = depth_pruned(s_all, t_all, g_all, is_cal, ~is_cal, a)
                out[str(a)][p] = {DEPTH_LABELS[v]: t for v, t in t_by.items()}
            elif p.startswith("deep only"):
                lo = int(p.split()[-1])
                dc, dd = g_cal["depth"] >= DEPTH_EDGES.index(lo) + 1, P.grp["depth"] >= DEPTH_EDGES.index(lo) + 1
                t, info = certify_dev(s_cal[dc], tp_cal[dc], P.s[dd], P.tp[dd], a, DELTA)
                out[str(a)][p] = {"deep": t, "info": info}
            else:
                part = p.split()[0]
                b = len(PARTITIONS[part])
                r = {}
                for v, lab in enumerate(PARTITIONS[part]):
                    mc, md = g_cal[part] == v, P.grp[part] == v
                    t, info = certify_dev(s_cal[mc], tp_cal[mc], P.s[md], P.tp[md], a, DELTA / (2 * b))
                    r[lab] = t
                    r[f"info {lab}"] = info
                out[str(a)][p] = r
    return out


def certify_main():
    """Thresholds on the calibration slice; written once, later runs must reproduce them."""
    from src.auto_close import same_thresholds
    P = Pool()
    th = json.loads(json.dumps(official_thresholds(P)))
    if REGISTERED.exists():
        same_thresholds(json.loads(REGISTERED.read_text(encoding="utf-8")), th)
        print("thresholds reproduce", REGISTERED.name)
    else:
        REGISTERED.write_text(json.dumps(th, indent=1), encoding="utf-8")
        print("thresholds written to", REGISTERED.name)
    print(json.dumps({a: {p: {k: v for k, v in r.items() if not k.startswith("info")} for p, r in d.items()}
                      for a, d in th.items()}, indent=1))


def closed_by(policy, th, s, grp):
    """Closed mask of a certified policy on scored rows with group codes grp."""
    if policy in ("global dev", "global s3", "global deff"):
        t = th["all"]
        return s <= t if t is not None else np.zeros(len(s), bool)
    if policy.startswith("deep only"):
        lo = int(policy.split()[-1])
        t = th["deep"]
        deep = grp["depth"] >= DEPTH_EDGES.index(lo) + 1
        return deep & (s <= t) if t is not None else np.zeros(len(s), bool)
    part = policy.split()[0]
    closed = np.zeros(len(s), bool)
    for v, lab in enumerate(PARTITIONS[part]):
        if th[lab] is not None:
            closed |= (grp[part] == v) & (s <= th[lab])
    return closed


def posthoc():
    """POST HOC (the official test was read for auto-closing in stage 3): certified per-group thresholds on the
    official test, next to the frozen stage-3 global threshold; per group of both partitions."""
    from src.auto_close import evaluate, official_scores, paired_share_diff
    assert REGISTERED.exists(), "run certify first"
    th = json.loads(REGISTERED.read_text(encoding="utf-8"))
    s3 = json.loads((RESULTS_DIR / "auto_close_registered.json").read_text(encoding="utf-8"))["official"]["ltt model blind"]
    P = Pool()
    s = official_scores(P.sp)[("model", "blind")][1]
    tp = (P.y == TP)[P.test]
    org = P.sp["OrgId"].to_numpy()[P.test]
    grp = {k: v[P.test] for k, v in P.grp_all.items()}
    out = {"note": "post hoc: the official test was read for auto-closing in stage 3", "alphas": {}}
    for a in ALPHAS:
        pol = {"global s3 (frozen)": closed_by("global s3", {"all": s3[str(a)]["threshold"]}, s, grp)}
        for p in CERT_POLICIES:
            pol[p] = closed_by(p, th[str(a)][p], s, grp)
        cc = RESULTS_DIR / "cluster_close_registered.json"
        if cc.exists():                         # F2 thresholds (src.cluster_close certify)
            thc = json.loads(cc.read_text(encoding="utf-8"))[str(a)]
            for p in ["global deff", "depth groups deff"]:
                pol[p] = closed_by(p, thc[p], s, grp)
        r = {}
        for name, closed in pol.items():
            e = evaluate(None, tp, None, org, a, closed)
            per = {}
            for part, labels in PARTITIONS.items():
                per[part] = {}
                for v, lab in enumerate(labels):
                    m = grp[part] == v
                    per[part][lab] = evaluate(None, tp[m], None, org[m], a, closed[m])
            r[name] = {**e, "groups": per}
        r["pairs"] = {f"{p} - global s3 (frozen)": paired_share_diff(pol[p], pol["global s3 (frozen)"], tp, org)
                      for p in pol if p != "global s3 (frozen)"}
        out["alphas"][str(a)] = r
    (RESULTS_DIR / "group_close_posthoc.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    for a, r in out["alphas"].items():
        for name, v in r.items():
            if name == "pairs":
                continue
            print(a, name, v["closed_share"], v.get("realized_risk"),
                  {lab: (g["closed_share"], g.get("realized_risk")) for lab, g in v["groups"]["depth"].items()})


if __name__ == "__main__":
    cmd = sys.argv[1:]
    if cmd == ["design"]:
        design()
    elif cmd[:1] == ["redraws"]:
        redraws(int(cmd[1]) if len(cmd) > 1 else None)
    elif cmd == ["certify"]:
        certify_main()
    elif cmd == ["posthoc"]:
        posthoc()
    else:
        raise SystemExit(__doc__)
