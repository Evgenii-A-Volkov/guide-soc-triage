"""Stage 4, F2: auto-closing certified with organization clustering taken into account (design-effect binomial).

Usage (from the repository root, after python -m src.group_close redraws):
    python -m src.cluster_close redraws    # validity and cost on train-proper OOF re-draws (by incident and by org)
    python -m src.cluster_close certify    # thresholds on the official calibration slice (written once)

Output: results/cluster_close_redraws.json, results/cluster_close_registered.json.

Why. The stage-3 and F1 certificates use an exact binomial p-value that treats closed incidents as independent. TPs
come in clusters (one organization grading one detector pattern TP for days: OrgId 24 in stage 3), so when the
calibration organizations differ from the deployment organizations the realized TP share among closed exceeds alpha
in 21-69% of organization-level re-draws (nominal 10%). Here the binomial is deflated by a design effect (Kish 1965:
the variance of a clustered estimate divided by the variance under independent sampling): n and k are divided by
DEFF before the p-value, i.e. the closed set counts as n / DEFF independent incidents. This is an approximation, not a
finite-sample guarantee: its validity is what the organization-level re-draws measure.

DEFF per certificate and per grid point j. The design effect of a cluster sample is about 1 + (m - 1) rho (Kish
1965), m = the size-weighted mean cluster size (sum n_o^2 / sum n_o over organizations o of the closed set), rho = the
intra-cluster correlation of "TP" among closed incidents. rho_j comes from labeled development data with organization
labels (disjoint from calibration): the one-way ANOVA estimator of the intra-class correlation at every grid point
whose development closed set holds >= DEFF_MIN_TP TPs, fitted by a weighted isotonic regression (non-decreasing in
the threshold, >= 0; rho_curve). m_cal,j comes from the CALIBRATION set's own closed set at grid point j (organizations and scores only, no
label), because cluster sizes differ between sets (the official calibration slice holds about 10% of each
organization). DEFF_j = max(1, 1 + (m_cal,j - 1) rho_j) serves the start rule (expected calibration count / DEFF_j)
and every test of the sequence (p = I_{1-alpha}(n' - k', k' + 1), the binomial CDF continued to non-integer
n' = n / DEFF_j, k' = k / DEFF_j). A heuristic correction, not a finite-sample guarantee.
History (all on development data, disclosed): v1 used DEFF_dev at one grid point directly (on the calibration slice it
reached 92-248: development clusters are ~10x larger; 7 of its 8 calibration outcomes were "no start", decided by
development data alone; global deff at 0.5% certified on calibration labels); v2 used rho and m_cal at one grid point
(the sequence then walked to looser thresholds where rho is larger: anti-conservative); v3 (this) per grid point,
with an ANOVA rho (a bootstrap variance ratio + running maximum, tried before v3 on synthetic data only, inflated DEFF
to 5.7 on independent data; tests/test_group_close.py checks DEFF ~ 1 there).
Files of v1 / v2 are kept with suffixes _v1 / _v2.

Policies: global deff (one threshold), depth groups deff (per depth group, delta / 8 each, as src.group_close).
Compared on the same draws with the plain-binomial versions of src.group_close.
"""
import json
import sys
import time

import numpy as np
import pandas as pd
from scipy.special import betainc
from scipy.stats import binom

from src.auto_close import ALPHAS, DELTA, Q_MAX, Q_STEP, TP, closed_counts
from src.config import RESULTS_DIR
from src import group_close as G

DEFF_MIN_TP = 30
SEED = 0
POLICIES = ["global dev", "global deff", "depth groups", "depth groups deff"]
REGISTERED = RESULTS_DIR / "cluster_close_registered.json"


def binom_cdf_real(k, n, alpha):
    """P(Bin(n, alpha) <= k) continued to real n >= k >= 0 (regularized incomplete beta); 1 where n = 0."""
    k, n = np.asarray(k, float), np.asarray(n, float)
    out = np.ones(np.broadcast(k, n).shape)
    ok = n > 0
    kk, nn = np.broadcast_to(k, out.shape)[ok], np.broadcast_to(n, out.shape)[ok]
    out[ok] = np.where(kk >= nn, 1.0, betainc(np.maximum(nn - kk, 1e-12), kk + 1, 1 - alpha))
    return out


def per_org_cumulative(s, org, grid, w=None):
    """(n_orgs, len(grid)) counts of incidents with s <= grid[j] per organization (weights w: e.g. TP flags)."""
    oc = np.unique(org, return_inverse=True)[1]
    gi = np.searchsorted(grid, s, side="left")                     # closed at grid j iff gi <= j
    G1 = len(grid) + 1
    c = np.bincount(oc * G1 + gi, weights=w, minlength=(oc.max() + 1) * G1).reshape(-1, G1)
    return np.cumsum(c, axis=1)[:, :-1]


def rho_curve(dev_s, dev_tp, dev_org, grid, rng=None):
    """Intra-organization correlation of "TP" among the closed incidents at every grid point, from development data:
    the one-way ANOVA estimator for clusters of unequal size (MSB - MSW) / (MSB + (n0 - 1) MSW), measured where the
    development closed set holds >= DEFF_MIN_TP TPs, then fitted by a weighted (TP count) isotonic regression, non-
    decreasing in the threshold and >= 0. (A bootstrap variance ratio with a running maximum was tried first: on
    synthetic independent data its noise, multiplied by calibration cluster sizes of ~500, gave DEFF up to 5.7.)"""
    from sklearn.isotonic import IsotonicRegression
    n = per_org_cumulative(dev_s, dev_org, grid)
    k = per_org_cumulative(dev_s, dev_org, grid, dev_tp.astype(float))
    rho, wts = np.full(len(grid), np.nan), np.zeros(len(grid))
    for j in range(len(grid)):
        m = n[:, j] > 0
        nj, kj = n[m, j], k[m, j]
        N, O = nj.sum(), len(nj)
        if O < 3 or kj.sum() < DEFF_MIN_TP or kj.sum() >= N:
            continue
        p, po = kj.sum() / N, kj / nj
        msb = (nj * (po - p) ** 2).sum() / (O - 1)
        msw = (nj * po * (1 - po)).sum() / max(N - O, 1)
        n0 = (N - (nj ** 2).sum() / N) / (O - 1)
        den = msb + (n0 - 1) * msw
        if den > 0:
            rho[j], wts[j] = (msb - msw) / den, kj.sum()
    ok = np.isfinite(rho)
    if not ok.any():
        return np.zeros(len(grid))
    iso = IsotonicRegression(y_min=0.0, out_of_bounds="clip").fit(np.flatnonzero(ok), rho[ok], sample_weight=wts[ok])
    return iso.predict(np.arange(len(grid)))


def certify_deff(cal_s, cal_tp, cal_org, dev_s, dev_tp, dev_org, alpha, delta, rng):
    """As src.group_close.certify_dev with the design-effect binomial, DEFF_j at every grid point:
    DEFF_j = max(1, 1 + (m_cal,j - 1) rho_j), m_cal,j from the calibration closed set (organizations and scores
    only), rho_j from development (rho_curve)."""
    if len(cal_s) == 0 or len(dev_s) == 0:
        return None, {"reason": "empty"}
    grid = np.unique(np.quantile(dev_s, np.arange(Q_STEP, Q_MAX + 1e-12, Q_STEP)))
    n_d, k_d = closed_counts(dev_s, dev_tp, grid)
    rho = rho_curve(dev_s, dev_tp, dev_org, grid, rng)
    nc = per_org_cumulative(cal_s, cal_org, grid)
    m_cal = (nc ** 2).sum(0) / np.maximum(nc.sum(0), 1)
    deff = np.maximum(1.0, 1 + (m_cal - 1) * rho)
    # start with the effective calibration size
    r = np.where(n_d > 0, k_d / np.maximum(n_d, 1), 1.0)
    m = np.round(n_d * len(cal_s) / len(dev_s) / deff).astype(int)
    c = G.reject_count(m, alpha, delta)
    power = np.where(c >= 0, binom.cdf(np.maximum(c, 0), np.maximum(m, 1), r), 0.0)
    value = np.where(power >= G.POWER_MIN, power * n_d, -1.0)
    info = {"n_cal": int(len(cal_s))}
    if value.max() <= 0:
        return None, {**info, "deff": round(float(np.median(deff)), 3), "reason": "no start"}
    j0 = int(np.argmax(value))
    g = grid[j0:]
    n, k = closed_counts(cal_s, cal_tp, g)
    p = binom_cdf_real(k / deff[j0:], n / deff[j0:], alpha)
    fail = np.flatnonzero(p > delta)
    last = (fail[0] if len(fail) else len(g)) - 1
    info.update(deff=round(float(deff[j0 + max(last, 0)]), 3), rho=round(float(rho[j0 + max(last, 0)]), 5),
                m_cal=round(float(m_cal[j0 + max(last, 0)]), 1))
    if last < 0:
        return None, {**info, "reason": "start not rejected"}
    return float(g[last]), {**info, "steps": int(last + 1), "cal_closed": int(n[last]), "cal_tp_closed": int(k[last])}


def policy_closed(name, alpha, P, cal, dev, ev, rng):
    if not name.endswith("deff"):
        return G.policy_closed(name, alpha, P.s, P.tp, P.grp, P.counts, cal, dev, ev)
    th = {}
    if name == "global deff":
        t, info = certify_deff(P.s[cal], P.tp[cal], P.org[cal], P.s[dev], P.tp[dev], P.org[dev], alpha, DELTA, rng)
        th["all"], th["info"] = t, info
        return (P.s[ev] <= t) if t is not None else np.zeros(ev.sum(), bool), th
    g = P.grp["depth"]
    b = len(G.DEPTH_LABELS)
    closed = np.zeros(ev.sum(), bool)
    for v in range(b):
        mc, md = cal & (g == v), dev & (g == v)
        t, info = certify_deff(P.s[mc], P.tp[mc], P.org[mc], P.s[md], P.tp[md], P.org[md], alpha, DELTA / (2 * b), rng)
        th[G.DEPTH_LABELS[v]], th[f"info {G.DEPTH_LABELS[v]}"] = t, info
        if t is not None:
            closed |= (g[ev] == v) & (P.s[ev] <= t)
    return closed, th


def noise_floor(P, n_draws, target=0.008, alpha=0.01):
    """How often a FIXED threshold whose TP share among closed over the whole pool is `target` shows a share above
    alpha on the evaluation part of an organization-level draw: the part of every "violation" that is evaluation-side
    sampling noise, not a certificate failing. One global threshold and one for the 50+ depth group."""
    out = {}
    for name, m in [("global", np.ones(len(P.s), bool)), ("50+", P.grp["depth"] == 3)]:
        s, tp = P.s[m], P.tp[m]
        o = np.argsort(s, kind="stable")
        share = np.cumsum(tp[o]) / np.arange(1, len(s) + 1)
        i = np.flatnonzero(share <= target).max()
        thr = s[o][i]
        rng = np.random.default_rng(SEED)
        over = []
        for _ in range(n_draws):
            cal, dev, ev = G.split_draw(rng, len(P.s), P.org)
            c = ev & m & (P.s <= thr)
            over.append(P.tp[c].mean() > alpha if c.any() else False)
        out[name] = {"threshold": float(thr), "pool_share": target, "closed_share_in_pool": round((i + 1) / len(s), 4),
                     "eval_share_over_alpha_rate": round(float(np.mean(over)), 4)}
    return out


def redraws(n_draws=300):
    start = time.time()
    P = G.Pool()
    out = {"design": {"deff_min_tp": DEFF_MIN_TP, "rho": "ANOVA + isotonic", "policies": POLICIES, "n_draws": n_draws}}
    for kind in ["org", "incident"]:
        rng = np.random.default_rng(SEED)
        rng_b = np.random.default_rng(SEED + 1)
        per = {(p, a): [] for p in POLICIES for a in ALPHAS}
        deffs = {(p, a): [] for p in POLICIES if p.endswith("deff") for a in ALPHAS}
        for i in range(n_draws):
            cal, dev, ev = G.split_draw(rng, len(P.s), None if kind == "incident" else P.org)
            grp_ev = {k: v[ev] for k, v in P.grp.items()}
            for a in ALPHAS:
                for p in POLICIES:
                    closed, th = policy_closed(p, a, P, cal, dev, ev, rng_b)
                    per[(p, a)].append(G.readout(closed, P.tp[ev], grp_ev))
                    if p.endswith("deff"):
                        deffs[(p, a)].append([v["deff"] for kk, v in th.items() if kk.startswith("info") and "deff" in v])
            if (i + 1) % 25 == 0:
                print(kind, i + 1, round(time.time() - start), "s", flush=True)
        out[kind] = {p: {str(a): G.summarize(per[(p, a)], a) for a in ALPHAS} for p in POLICIES}
        out[kind]["deff_median_by_policy"] = {f"{p} {a}": np.median(np.array([x for d in v for x in d] or [np.nan])).round(2).item()
                                              for (p, a), v in deffs.items()}
        (RESULTS_DIR / "cluster_close_redraws.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    out["noise_floor_org_draws"] = noise_floor(P, n_draws)
    out["seconds"] = round(time.time() - start, 1)
    (RESULTS_DIR / "cluster_close_redraws.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    print("done", out["seconds"], "s")


def certify_main():
    """Design-effect thresholds on the official calibration slice (blind registered score); development = all
    train-proper OOF with organization labels. Written once; later runs must reproduce them."""
    from src.auto_close import official_scores, same_thresholds
    P = G.Pool()
    rng = np.random.default_rng(SEED)
    s_cal = official_scores(P.sp)[("model", "blind")][0]
    org_cal = G.codes(P.sp["OrgId"].to_numpy())[P.calib]
    tp_cal = (P.y == TP)[P.calib]
    g_cal = P.grp_all["depth"][P.calib]
    th = {}
    for a in ALPHAS:
        t, info = certify_deff(s_cal, tp_cal, org_cal, P.s, P.tp, P.org, a, DELTA, rng)
        th[str(a)] = {"global deff": {"all": t, "info": info}, "depth groups deff": {}}
        for v, lab in enumerate(G.DEPTH_LABELS):
            mc, md = g_cal == v, P.grp["depth"] == v
            t, info = certify_deff(s_cal[mc], tp_cal[mc], org_cal[mc], P.s[md], P.tp[md], P.org[md], a,
                                   DELTA / (2 * len(G.DEPTH_LABELS)), rng)
            th[str(a)]["depth groups deff"][lab] = t
            th[str(a)]["depth groups deff"][f"info {lab}"] = info
    th = json.loads(json.dumps(th))
    if REGISTERED.exists():
        same_thresholds(json.loads(REGISTERED.read_text(encoding="utf-8")), th)
        print("thresholds reproduce", REGISTERED.name)
    else:
        REGISTERED.write_text(json.dumps(th, indent=1), encoding="utf-8")
        print("thresholds written to", REGISTERED.name)
    print(json.dumps(th, indent=1))


if __name__ == "__main__":
    cmd = sys.argv[1:]
    if cmd[:1] == ["redraws"]:
        redraws(int(cmd[1]) if len(cmd) > 1 else 300)
    elif cmd == ["certify"]:
        certify_main()
    else:
        raise SystemExit(__doc__)
