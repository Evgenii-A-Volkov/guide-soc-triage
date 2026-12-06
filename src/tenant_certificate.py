"""Auto-closing with a tenant-level guarantee (tolerance over tenants), development re-draws by organization.

Usage (from the repository root, after src.group_close redraws and the organization-protocol model runs):
    python -m src.tenant_certificate          # -> results/tenant_certificate.json

Design: docs/stage5_tenant_certificate_preregistration.md (committed before the run). Development data only:
train-proper out-of-fold scores, whole organizations re-drawn into calibration / development / evaluation; no
calibration-slice certificate, no test label.

T-tol: for a threshold lambda, a tenant's realized risk is its TP share among its incidents with score <= lambda.
Target: q(lambda) = P(realized risk > alpha | the tenant closes >= M_MIN incidents) <= epsilon with probability
>= 1 - delta over the calibration draw. Per grid point, K = eligible calibration tenants, V = violating ones, p-value
P(Bin(K, epsilon) <= V); start from development tenants (predicted rejection probability x development closed count,
as src.group_close.start_index), fixed sequence toward more closing, stop at the first p > delta.
Baselines on the same draws: the stage-3 incident-level LTT (src.auto_close.certify) and conformal selection
(Jin and Candes, arXiv:2210.01408) with Benjamini-Hochberg at level alpha.
Scopes: seen tenants (OOF of lgbm_tuned base+memory) and new tenants (organization-protocol OOF of LightGBM
base+memory, fold draws 0-2). Calibration size arms N_CAL 70,711 and 250,000.
"""
import json

import numpy as np
from scipy.stats import binom

from src.auto_close import Q_MAX, Q_STEP, certify
from src.baselines import codes
from src.config import PROCESSED_DIR, RESULTS_DIR, to_json

EPSILON, DELTA, M_MIN = 0.1, 0.1, 50
M_MIN_SECONDARY = [100, 300]
ALPHAS = [0.005, 0.01]
N_CALS = [70711, 250000]
DEV_SIZE = 150000
POWER_MIN = 0.5
DRAWS = {"seen": 300, "new": 100}            # new: per organization-protocol fold draw (3 of them)
SEED = 0
TP = 2


# ---------------------------------------------------------------- per-tenant counts along a threshold grid


def tenant_curves(s, tp, org, grid):
    """(n, k): (n_tenants, len(grid)) closed and TP-closed counts per tenant for every grid threshold
    (closed = score <= threshold). org: codes 0..T-1 of the rows given."""
    j = np.searchsorted(grid, s, side="left")                # incident closed for grid indices >= j
    T, G = org.max() + 1, len(grid)
    n = np.zeros((T, G + 1))
    k = np.zeros((T, G + 1))
    np.add.at(n, (org, j), 1)
    np.add.at(k, (org, j), tp.astype(float))
    return np.cumsum(n, axis=1)[:, :G], np.cumsum(k, axis=1)[:, :G]


def eligible_violations(n, k, alpha, m_min=M_MIN):
    """K (eligible tenants) and V (eligible tenants with realized risk > alpha) per grid point."""
    elig = n >= m_min
    viol = elig & (k > alpha * n)
    return elig.sum(axis=0), viol.sum(axis=0)


def reject_count(K, epsilon=None, delta=None):
    """c(K): the largest V with P(Bin(K, epsilon) <= V) <= delta (-1 if none); K may be an array. Defaults are read
    at call time (module EPSILON / DELTA)."""
    epsilon = EPSILON if epsilon is None else epsilon
    delta = DELTA if delta is None else delta
    K = np.maximum(np.asarray(K, dtype=int), 0)
    c = binom.ppf(delta, K, epsilon)
    c = np.where(binom.cdf(c, K, epsilon) <= delta, c, c - 1)
    return np.where(K > 0, c, -1).astype(int)


def t_tol(cal, dev, alpha, n_cal_target=None):
    """T-tol threshold. cal, dev: dicts with 's', 'tp', 'org' (codes 0..T-1 within the part). Returns
    (threshold or None, info)."""
    grid = np.unique(np.quantile(dev["s"], np.arange(Q_STEP, Q_MAX + 1e-12, Q_STEP)))
    nd, kd = tenant_curves(dev["s"], dev["tp"], dev["org"], grid)
    Kd, Vd = eligible_violations(nd, kd, alpha)
    qd = np.where(Kd > 0, Vd / np.maximum(Kd, 1), 1.0)
    scale = (n_cal_target or len(cal["s"])) / len(dev["s"])
    Kp = np.round(Kd * scale).astype(int)
    c = reject_count(Kp)
    power = np.where(c >= 0, binom.cdf(np.maximum(c, 0), np.maximum(Kp, 1), qd), 0.0)
    dev_closed = nd.sum(axis=0)
    value = np.where(power >= POWER_MIN, power * dev_closed, -1.0)
    if value.max() <= 0:
        return None, {"reason": "no start", "grid": int(len(grid))}
    j0 = int(np.argmax(value))
    nc, kc = tenant_curves(cal["s"], cal["tp"], cal["org"], grid)
    Kc, Vc = eligible_violations(nc, kc, alpha)
    p = np.where(Kc > 0, binom.cdf(Vc, np.maximum(Kc, 1), EPSILON), 1.0)
    fail = np.flatnonzero(p[j0:] > DELTA)
    last = (j0 + fail[0] if len(fail) else len(grid)) - 1
    info = {"grid": int(len(grid)), "start_q": round(float(np.mean(dev["s"] <= grid[j0])), 4),
            "start_power": round(float(power[j0]), 3), "first_p": round(float(p[j0]), 4)}
    if last < j0:
        return None, {**info, "reason": "start not rejected", "K_cal_start": int(Kc[j0])}
    return float(grid[last]), {**info, "K_cal": int(Kc[last]), "V_cal": int(Vc[last]), "steps": int(last - j0 + 1)}


def conformal_select(cal_s, cal_tp, ev_s, alpha):
    """Closed mask over the evaluation incidents: conformal p-values p_j = (1 + #{cal TPs with s_i <= s_j}) /
    (n_cal + 1), then Benjamini-Hochberg at level alpha."""
    tp_scores = np.sort(cal_s[cal_tp])
    p = (1 + np.searchsorted(tp_scores, ev_s, side="right")) / (len(cal_s) + 1)
    m = len(p)
    order = np.sort(p)
    ok = np.flatnonzero(order <= alpha * np.arange(1, m + 1) / m)
    if len(ok) == 0:
        return np.zeros(m, bool)
    return p <= order[ok[-1]]


# ---------------------------------------------------------------- evaluation readouts


def evaluate(closed, tp, org, alpha):
    """Readouts of one closed mask on the evaluation rows (org codes 0..T-1)."""
    T = org.max() + 1
    n = np.bincount(org, weights=closed.astype(float), minlength=T)
    k = np.bincount(org, weights=(closed & tp).astype(float), minlength=T)
    out = {"closed_share": float(closed.mean()), "tp_loss_share": float((closed & tp).sum() / max(tp.sum(), 1)),
           "closing": bool(closed.any()),
           "incident_risk": float((closed & tp).sum() / closed.sum()) if closed.any() else None}
    for m_min in [M_MIN, *M_MIN_SECONDARY]:
        elig = n >= m_min
        viol = elig & (k > alpha * n)
        out[f"K_eval_{m_min}"] = int(elig.sum())
        out[f"violation_share_{m_min}"] = float(viol.sum() / elig.sum()) if elig.any() else None
    elig = n >= M_MIN
    if elig.any():
        r_bar = k[elig].sum() / n[elig].sum()
        out["noise_floor"] = float(binom.sf(np.floor(alpha * n[elig]), n[elig], r_bar).mean())
        out["tenant_mean_risk"] = float((k[elig] / n[elig]).mean())
    small = ~elig[org]
    out["outside_closed_share"] = float((closed & small).mean())
    out["outside_risk"] = float((closed & small & tp).sum() / (closed & small).sum()) if (closed & small).any() else None
    acc = closed & ~small                                     # accounting arm: tenants below M_MIN closed by nobody
    out["accounting_closed_share"] = float(acc.mean())
    out["accounting_tp_loss_share"] = float((acc & tp).sum() / max(tp.sum(), 1))
    return out


def split_orgs(rng, org, n_cal, dev_size=DEV_SIZE):
    """(cal, dev, ev) masks: whole organizations in random order (src.group_close.split_draw with a size argument)."""
    u = rng.permutation(org.max() + 1)
    cum = np.cumsum(np.bincount(org, minlength=len(u))[u])
    i1 = np.searchsorted(cum, n_cal) + 1
    i2 = np.searchsorted(cum, cum[i1 - 1] + dev_size) + 1
    cal, dev = np.isin(org, u[:i1]), np.isin(org, u[i1:i2])
    return cal, dev, ~(cal | dev)


def part(s, tp, org, mask):
    return {"s": s[mask], "tp": tp[mask], "org": codes(org[mask])}


def boundary_lambda(s, tp, org, alpha):
    """lambda*: the largest all-pool score quantile whose violation share among eligible tenants is <= epsilon."""
    grid = np.unique(np.quantile(s, np.arange(Q_STEP, Q_MAX + 1e-12, Q_STEP)))
    n, k = tenant_curves(s, tp, org, grid)
    K, V = eligible_violations(n, k, alpha)
    share = np.where(K > 0, V / np.maximum(K, 1), 0.0)
    ok = np.flatnonzero((share <= EPSILON) & (K > 0))
    return (float(grid[ok[-1]]) if len(ok) else None), (float(share[ok[-1]]) if len(ok) else None)


def noncal_share(s, tp, org, cal, t, alpha):
    """Violation share among eligible tenants of the non-calibration organizations (development + evaluation) at
    threshold t: the finite-population q the guarantee is about (calibration organizations passed the test)."""
    if t is None:
        return None
    m = ~cal
    o = codes(org[m])
    closed = s[m] <= t
    n = np.bincount(o, weights=closed.astype(float))
    k = np.bincount(o, weights=(closed & tp[m]).astype(float))
    elig = n >= M_MIN
    return float((elig & (k > alpha * n)).sum() / elig.sum()) if elig.any() else None


def summarize(recs):
    """Aggregate per-draw readouts of one (scope, arm, policy, alpha); conditional readouts among closing draws and
    unconditional ones over all draws (a draw that closes nothing counts as no violation)."""
    def mean(key, rows):
        v = [r[key] for r in rows if r.get(key) is not None]
        return round(float(np.mean(v)), 5) if v else None
    closing = [r for r in recs if r["closing"]]
    nonc = [r.get("noncal_violation_share") for r in recs]
    out = {"draws": len(recs), "share_of_draws_closing": round(len(closing) / len(recs), 4),
           "mean_closed_share": mean("closed_share", recs), "mean_tp_loss_share": mean("tp_loss_share", recs),
           "all_draws_share_eval_violation_above_epsilon": round(float(np.mean(
               [r["closing"] and (r["violation_share_50"] or 0) > EPSILON for r in recs])), 4),
           "all_draws_share_noncal_violation_above_epsilon": (round(float(np.mean(
               [r["closing"] and (x or 0) > EPSILON for r, x in zip(recs, nonc)])), 4)
               if any(x is not None for x in nonc) else None)}
    if closing:
        vs = np.array([r["violation_share_50"] for r in closing if r["violation_share_50"] is not None])
        out["among_closing"] = {
            "draws_with_eligible_eval_tenants": int(len(vs)),
            "mean_closed_share": mean("closed_share", closing),
            "violation_share_mean": round(float(vs.mean()), 4) if len(vs) else None,
            "violation_share_p90": round(float(np.percentile(vs, 90)), 4) if len(vs) else None,
            "share_draws_violation_above_epsilon": round(float((vs > EPSILON).mean()), 4) if len(vs) else None,
            "noncal_violation_share_mean": mean("noncal_violation_share", closing),
            "noise_floor_mean": mean("noise_floor", closing), "tenant_mean_risk": mean("tenant_mean_risk", closing),
            "incident_risk_mean": mean("incident_risk", closing),
            **{f"violation_share_{m}_mean": mean(f"violation_share_{m}", closing) for m in M_MIN_SECONDARY},
            "K_eval_50_mean": mean("K_eval_50", closing), "K_cal_mean": mean("K_cal", closing),
            "outside_closed_share": mean("outside_closed_share", closing), "outside_risk": mean("outside_risk", closing),
            "accounting_closed_share": mean("accounting_closed_share", closing),
            "accounting_tp_loss_share": mean("accounting_tp_loss_share", closing)}
    return out


def price(recs_tol, recs_glob):
    """X = mean over all draws of (global s3 closed share - T-tol closed share), 0 for a policy that closes nothing,
    with the 5th-95th percentile of the per-draw difference; among draws where both close, secondary."""
    d = np.array([g["closed_share"] - t["closed_share"] for t, g in zip(recs_tol, recs_glob)])
    both = np.array([t["closing"] and g["closing"] for t, g in zip(recs_tol, recs_glob)])
    return {"X_mean": round(float(d.mean()), 4), "X_p05_p95": [round(float(x), 4) for x in np.percentile(d, [5, 95])],
            "X_mean_both_closing": round(float(d[both].mean()), 4) if both.any() else None,
            "draws_both_closing": int(both.sum())}


POLICIES = ["T-tol", "global s3", "conformal selection", "boundary lambda*"]
PER_DRAW_KEYS = ["closing", "closed_share", "violation_share_50", "noncal_violation_share", "K_cal", "K_eval_50",
                 "first_p", "K_cal_start", "start_q"]


def run_scope(name, pools, n_draws):
    """pools: list of (label, s, tp, org) - one per fold draw of the scope."""
    res = {"boundary": {}}
    for n_cal in N_CALS:
        rng = np.random.default_rng(SEED)
        recs = {}
        for label, s, tp, org in pools:
            lam_star = {a: boundary_lambda(s, tp, org, a) for a in ALPHAS}
            res["boundary"][label] = {str(a): {"lambda": v[0], "pool_violation_share": v[1]} for a, v in lam_star.items()}
            for i in range(n_draws):
                cal, dev, ev = split_orgs(rng, org, n_cal)
                c, d = part(s, tp, org, cal), part(s, tp, org, dev)
                ev_s, ev_tp, ev_org = s[ev], tp[ev], codes(org[ev])
                for a in ALPHAS:
                    t, info = t_tol(c, d, a)
                    closed = ev_s <= t if t is not None else np.zeros(ev.sum(), bool)
                    recs.setdefault((label, "T-tol", a), []).append(
                        {**evaluate(closed, ev_tp, ev_org, a), "noncal_violation_share": noncal_share(s, tp, org, cal, t, a),
                         **{k_: info.get(k_) for k_ in ("K_cal", "first_p", "K_cal_start", "start_q")}})
                    g = certify(c["s"], c["tp"], d["s"], a)["threshold"]
                    closed = ev_s <= g if g is not None else np.zeros(ev.sum(), bool)
                    recs.setdefault((label, "global s3", a), []).append(
                        {**evaluate(closed, ev_tp, ev_org, a), "noncal_violation_share": noncal_share(s, tp, org, cal, g, a)})
                    closed = conformal_select(c["s"], c["tp"], ev_s, a)
                    recs.setdefault((label, "conformal selection", a), []).append(evaluate(closed, ev_tp, ev_org, a))
                    ls = lam_star[a][0]
                    closed = ev_s <= ls if ls is not None else np.zeros(ev.sum(), bool)
                    recs.setdefault((label, "boundary lambda*", a), []).append(
                        {**evaluate(closed, ev_tp, ev_org, a), "noncal_violation_share": noncal_share(s, tp, org, cal, ls, a)})
                if (i + 1) % 25 == 0:
                    print(name, n_cal, label, i + 1, flush=True)
        labels = [p[0] for p in pools]
        arm = {}
        for a in ALPHAS:
            for pol in POLICIES:
                allr = [r for lab in labels for r in recs[(lab, pol, a)]]
                arm.setdefault(pol, {})[str(a)] = summarize(allr)
                if len(labels) > 1:
                    arm[pol][str(a)]["per_fold_draw"] = {lab: summarize(recs[(lab, pol, a)]) for lab in labels}
                arm[pol][str(a)]["per_draw"] = {k_: [r.get(k_) for r in allr] for k_ in PER_DRAW_KEYS}
            arm.setdefault("price_vs_global_s3", {})[str(a)] = price(
                [r for lab in labels for r in recs[(lab, "T-tol", a)]],
                [r for lab in labels for r in recs[(lab, "global s3", a)]])
        res[str(n_cal)] = arm
    return res


def main():
    from src.group_close import Pool
    from src.memory_sets import org_fold_column
    P = Pool()
    out = {"design": {"epsilon": EPSILON, "delta": DELTA, "m_min": M_MIN, "m_min_secondary": M_MIN_SECONDARY,
                      "alphas": ALPHAS, "n_cal": N_CALS, "dev_size": DEV_SIZE, "draws": DRAWS, "seed": SEED}}
    out["seen"] = run_scope("seen", [("seen", P.s, P.tp, P.org)], DRAWS["seen"])
    # reproduction check: at seen scope, N_CAL 70,711, seed 0 the splits and the stage-3 certificate are those of the
    # stage-4 organization re-draws (src.group_close); written before the run stops on a mismatch
    ref = json.loads((RESULTS_DIR / "group_close_redraws.json").read_text(encoding="utf-8"))["org"]["global s3"]
    mine = out["seen"]["70711"]["global s3"]
    out["reproduction_check"] = {str(a): {
        "share_of_draws_closing": round(mine[str(a)]["share_of_draws_closing"], 4) == ref[str(a)]["share_of_draws_closing"],
        "mean_closed_share": round(mine[str(a)]["mean_closed_share"], 4) == ref[str(a)]["mean_closed_share"]}
        for a in ALPHAS}
    (RESULTS_DIR / "tenant_certificate.json").write_text(to_json(out, indent=1), encoding="utf-8")
    if not all(all(v.values()) for v in out["reproduction_check"].values()):
        raise AssertionError(f"reproduction check failed: {out['reproduction_check']}")
    pools = []
    proper = P.sp["fold_official"].to_numpy() >= 0
    for seed in [0, 1, 2]:
        suffix = "" if seed == 0 else f"_s{seed}"
        assert ((P.sp[org_fold_column(seed)].to_numpy() >= 0) == proper).all(), "org-protocol rows != train-proper"
        s = np.load(PROCESSED_DIR / f"oof_org{suffix}" / "lgbm__base+memory.npy")[:, TP]
        assert len(s) == len(P.s)
        pools.append((f"fold draw {seed}", s, P.tp, P.org))
    out["new"] = run_scope("new", pools, DRAWS["new"])
    (RESULTS_DIR / "tenant_certificate.json").write_text(to_json(out, indent=1), encoding="utf-8")
    print(to_json(out["reproduction_check"]))
    for sc in ["seen", "new"]:
        for n_cal in N_CALS:
            print(sc, n_cal, to_json(out[sc][str(n_cal)]["price_vs_global_s3"]))


def conformal_check(n_draws=100):
    """Post hoc (design section 9): conformal selection's realized TP share under incident-level splits vs
    organization re-draws, seen scope, N_CAL 70,711."""
    from src.group_close import Pool
    P = Pool()
    n_cal = N_CALS[0]
    out = {"note": "post hoc, docs/stage5_tenant_certificate_preregistration.md section 9", "draws": n_draws,
           "n_cal": n_cal}
    for kind in ["incident", "org"]:
        rng = np.random.default_rng(SEED)
        risks = {a: [] for a in ALPHAS}
        closed_share = {a: [] for a in ALPHAS}
        for _ in range(n_draws):
            if kind == "org":
                cal, dev, ev = split_orgs(rng, P.org, n_cal)
            else:
                o = rng.permutation(len(P.s))
                cal = np.zeros(len(P.s), bool)
                cal[o[:n_cal]] = True
                ev = np.ones(len(P.s), bool)
                ev[o[:n_cal + DEV_SIZE]] = False
            for a in ALPHAS:
                closed = conformal_select(P.s[cal], P.tp[cal], P.s[ev], a)
                tp_ev = P.tp[ev]
                risks[a].append(float((closed & tp_ev).sum() / closed.sum()) if closed.any() else 0.0)
                closed_share[a].append(float(closed.mean()))
        out[kind] = {str(a): {"mean_realized": round(float(np.mean(risks[a])), 5),
                              "se": round(float(np.std(risks[a], ddof=1) / np.sqrt(n_draws)), 5),
                              "mean_closed_share": round(float(np.mean(closed_share[a])), 4),
                              "per_draw_realized": [round(x, 5) for x in risks[a]]} for a in ALPHAS}
    out["reading"] = {str(a): {
        "incident_within_alpha_2se": out["incident"][str(a)]["mean_realized"] <= a + 2 * out["incident"][str(a)]["se"],
        "org_above_alpha_2se": out["org"][str(a)]["mean_realized"] > a + 2 * out["org"][str(a)]["se"]} for a in ALPHAS}
    (RESULTS_DIR / "tenant_certificate_conformal_check.json").write_text(to_json(out, indent=1), encoding="utf-8")
    print(to_json({k: v for k, v in out.items() if k in ("reading",)}, indent=1))
    for kind in ["incident", "org"]:
        print(kind, {a: (out[kind][a]["mean_realized"], out[kind][a]["se"], out[kind][a]["mean_closed_share"])
                     for a in out[kind]})


if __name__ == "__main__":
    import sys
    if len(sys.argv) > 1 and sys.argv[1] == "conformal_check":
        conformal_check()
    else:
        main()
