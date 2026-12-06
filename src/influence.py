"""Leave-organizations-out robustness of the headline statistics (docs/stage5_influence_design.md, version 2).

Usage (from the repository root, after the steps whose saved outputs are read: src.stage2_summary, src.combiner,
src.tenant_readouts, src.novelty loto, src.group_close redraws, src.lifecycle readout / c_devcheck / test_run,
src.auto_close test):
    python -m src.influence dev     # A, B1, C1, C2 (development, CV, re-draw data) -> results/influence.json
    python -m src.influence test    # B2, C3, C4 (post hoc, official-test labels; ledger rows 20-22), after dev

Families (design section 3):
    A   saved predictions, organizations removed from the scored set only (no refit)
    B   organization re-draws of the stage-3 rule with organizations removed from the pool (re-certified, paired)
    C   saved per-organization tables and saved test closures, organizations removed from the sums

Drop rule (design section 2): exact leave-one-organization-out values, influence = how much a removal moves the
statistic toward breaking the claim; greedy path (ties: lowest OrgId) up to K_MAX = min(25, floor(0.05 n)); two
breakdown counts: (a) the point crosses c, (b) the claim's interval criterion fails. Linear-fractional statistics
also get the exact most influential set of every size on the path (Dinkelbach; Konrad and Kuschnig 2026,
arXiv:2606.05919). Every statistic is a function f of the sum of per-organization sufficient statistics X (n, d), so
S(-o) = f(total - X[o]) is exact.
"""
import json
import sys
import time

import numpy as np
import pandas as pd
from scipy.stats import beta as beta_dist

from src.config import PROCESSED_DIR, RESULTS_DIR, SEED, to_json
from src.metrics import K, _poisson_weighted, macro_f1_cm, paired_bootstrap

TP = 2
K_CAP = 25
K_SHARE = 0.05
N_BOOT = 1000
TIE = 0.005                         # src.comparator.TIE_MARGIN
B_TOP = [1, 3, 5, 10, 25]
B_RANDOM_SEEDS = [0, 1, 2]
B_BAND = 20                         # size-matched control: one of the 20 organizations nearest in incident rank
DELAYS = [1, 3, 7]
OUT = RESULTS_DIR / "influence.json"


def org_codes(org):
    """(codes 0..n-1 in order of first appearance, OrgId of each code) - the src.baselines.codes order."""
    c, u = pd.factorize(np.asarray(org))
    return c, np.asarray(u)


def k_max(n_orgs):
    return int(max(1, min(K_CAP, np.floor(K_SHARE * n_orgs))))


def purity_of(oc, y):
    """Largest-grade share of every organization code."""
    t = np.zeros((oc.max() + 1, K))
    np.add.at(t, (oc, y), 1)
    return t.max(1) / np.maximum(t.sum(1), 1)


# ---------------------------------------------------------------- statistic builders (sufficient statistics)


def joint_cells(oc, *labels):
    """Per-organization counts of the joint cells of several label vectors (codes 0..K-1): (n_orgs, K^len)."""
    cell = np.zeros(len(oc), np.int64)
    for v in labels:
        cell = cell * K + np.asarray(v, np.int64)
    X = np.zeros((oc.max() + 1, K ** len(labels)))
    np.add.at(X, (oc, cell), 1)
    return X


def f1_of_margin(cells, axis):
    """macro-F1 of the label vector at position `axis` (0 = truth) of a joint-cell array (..., K^m)."""
    m = int(round(np.log(cells.shape[-1]) / np.log(K)))
    lead = len(cells.shape) - 1
    c = cells.reshape(cells.shape[:-1] + (K,) * m)
    sum_axes = tuple(lead + i for i in range(m) if i not in (0, axis))
    return macro_f1_cm(c.sum(axis=sum_axes))


def f_diff(cells):
    """(truth, a, b) cells -> macro-F1(a) - macro-F1(b)."""
    return f1_of_margin(cells, 1) - f1_of_margin(cells, 2)


def f_diff_of_diffs(cells):
    """(truth, a_d, b_d, a_0, b_0) cells -> [F1(a_d) - F1(b_d)] - [F1(a_0) - F1(b_0)]."""
    return (f1_of_margin(cells, 1) - f1_of_margin(cells, 2)) - (f1_of_margin(cells, 3) - f1_of_margin(cells, 4))


def f_ratio(x):
    """(numerator, denominator) -> ratio (0 when the denominator is 0)."""
    return np.where(x[..., 1] > 0, x[..., 0] / np.maximum(x[..., 1], 1e-300), 0.0)


def f_count_diff(x):
    return x[..., 0] - x[..., 1]


# ---------------------------------------------------------------- intervals


def poisson_ci(X, f, keep, seed=SEED, n_boot=N_BOOT):
    """Organization Poisson re-sampling of f(sum X) over the kept organizations, exactly as
    src.metrics.paired_bootstrap with organization clusters (same weights, batches, float32 cells, quantiles);
    X rows must be in the clusters' order of first appearance."""
    per = X[keep].astype(np.float32)
    s = _poisson_weighted(per, n_boot, np.random.default_rng(seed))
    lo, hi = np.quantile(f(s), [0.025, 0.975])
    return [round(float(lo), 4), round(float(hi), 4)]


def exact_interval(k, n):
    """Exact (Clopper-Pearson) 95% interval of a binomial share, as src.auto_close.evaluate."""
    return [round(float(beta_dist.ppf(0.025, k, n - k + 1)) if k else 0.0, 5),
            round(float(beta_dist.ppf(0.975, k + 1, n - k)) if k < n else 1.0, 5)]


# ---------------------------------------------------------------- the drop rule


def jackknife(X, f, sign, c):
    """Exact leave-one-out values; influence = sign * (S - S(-o)) (positive = removal moves S toward c from the
    claim's side when sign = +1 for 'S > c' and -1 for 'S < c'). S, SE, largest influence, top 1 / 5 shares of
    |S - c|."""
    tot = X.sum(0)
    s = float(f(tot))
    s_minus = f(tot[None, :] - X)
    infl = sign * (s - s_minus)
    n = len(X)
    se = float(np.sqrt((n - 1) / n * ((s_minus - s_minus.mean()) ** 2).sum()))
    top = np.sort(infl)[::-1]
    gap = abs(s - c)
    return {"S": round(s, 6), "jackknife_se": round(se, 6), "max_influence": round(float(top[0]), 6),
            "top1_share_of_gap": round(float(top[0] / gap), 4) if gap else None,
            "top5_share_of_gap": round(float(top[:5].sum() / gap), 4) if gap else None}


def greedy_path(X, ids, sizes, f, sign, kmax, point_ok, criterion=None, interval=None, purity=None):
    """Greedy removal: at each step drop the organization whose removal moves S most toward breaking the claim
    (ties: lowest OrgId). point_ok(S) -> bool (count a); criterion(S, ci) -> bool (count b); interval(keep) -> ci."""
    keep = np.ones(len(X), bool)
    tot = X.sum(0)
    n_org, n_inc = len(X), float(sizes.sum())
    s = float(f(tot))
    ci = interval(keep) if interval else None
    steps = [{"k": 0, "S": round(s, 6), "ci": ci, "point_ok": bool(point_ok(s)),
              "criterion_ok": bool(criterion(s, ci)) if criterion else None}]
    removed_inc = 0.0
    for k in range(1, kmax + 1):
        idx = np.flatnonzero(keep)
        score = sign * (s - f(tot[None, :] - X[idx]))
        cand = idx[np.isclose(score, score.max(), rtol=0, atol=1e-15)]
        o = cand[np.argmin(ids[cand])]
        keep[o] = False
        tot = tot - X[o]
        s = float(f(tot))
        removed_inc += float(sizes[o])
        ci = interval(keep) if interval else None
        steps.append({"k": k, "S": round(s, 6), "ci": ci, "point_ok": bool(point_ok(s)),
                      "criterion_ok": bool(criterion(s, ci)) if criterion else None,
                      "removed": int(ids[o]), "removed_size": int(sizes[o]),
                      "removed_purity": round(float(purity[o]), 3) if purity is not None else None,
                      "orgs_removed_share": round(k / n_org, 5),
                      "incidents_removed_share": round(removed_inc / n_inc, 5)})

    def count(key):
        fails = [st["k"] for st in steps if st[key] is False]
        if not fails:
            return {"k": f"> {kmax}", "orgs_share": None, "incidents_share": None}
        st = steps[fails[0]]
        return {"k": fails[0], "orgs_share": st.get("orgs_removed_share", 0.0),
                "incidents_share": st.get("incidents_removed_share", 0.0)}
    return {"steps": steps, "k_max": kmax, "breakdown_point": count("point_ok"),
            "breakdown_criterion": count("criterion_ok") if criterion else None,
            "max_abs_S": round(max(abs(st["S"]) for st in steps), 6)}


def dinkelbach(a, b, k, minimize, iters=100):
    """Exact most influential set of size k for S(T) = (A - a_T) / (B - b_T): Dinkelbach iterations, each a top-k
    problem (Konrad and Kuschnig 2026). minimize = True finds the set whose removal makes S smallest."""
    A, B = a.sum(), b.sum()
    lam = A / B
    T = None
    for _ in range(iters):
        g = a - lam * b                     # removing o changes N - lam D by -g_o
        T_new = np.argsort(-g, kind="stable")[:k] if minimize else np.argsort(g, kind="stable")[:k]
        lam_new = (A - a[T_new].sum()) / (B - b[T_new].sum())
        if T is not None and set(T_new) == set(T):
            break
        T, lam = T_new, lam_new
    return np.sort(T), float(lam_new)


def exact_checks(path, a, b, ids, minimize):
    """For each step k of a linear-fractional path: S at the exact most influential set and whether it is the
    greedy set."""
    out = []
    greedy = []
    for st in path["steps"][1:]:
        greedy.append(st["removed"])
        T, s = dinkelbach(a, b, st["k"], minimize)
        out.append({"k": st["k"], "S_exact": round(s, 6), "S_greedy": st["S"],
                    "same_set": bool(set(ids[T].tolist()) == set(greedy))})
    return out


def run_stat(name, X, ids, sizes, f, sides, interval=None, purity=None, frac=None):
    """sides: list of (label, sign, c, point_ok, criterion). frac = (a, b) per organization for the exact check of
    a linear-fractional statistic S = sum a / sum b."""
    out = {"organizations_in_scope": int(len(X)), "incidents_in_scope": int(sizes.sum()), "k_max": k_max(len(X)),
           "sides": {}}
    for label, sign, c, pok, crit in sides:
        jk = jackknife(X, f, sign, c)
        path = greedy_path(X, ids, sizes, f, sign, k_max(len(X)), pok, crit, interval, purity)
        if frac is not None:
            path["exact_most_influential"] = exact_checks(path, frac[0], frac[1], ids, minimize=sign > 0)
        out["sides"][label] = {"jackknife": jk, **path}
        print(name, label, "S", jk["S"], "point", path["breakdown_point"]["k"], "criterion",
              (path["breakdown_criterion"] or {}).get("k"), "first removed",
              [st["removed"] for st in path["steps"][1:6]], flush=True)
    return out


gt = lambda c: (lambda s: s > c)
lt = lambda c: (lambda s: s < c)
le = lambda c: (lambda s: s <= c)
ci_above = lambda c: (lambda s, ci: ci is not None and ci[0] > c)
ci_below = lambda c: (lambda s, ci: ci is not None and ci[1] < c)
ci_not_above = lambda c: (lambda s, ci: ci is not None and ci[0] <= c)
ci_inside = lambda m: (lambda s, ci: ci is not None and -m <= ci[0] and ci[1] <= m)


# ---------------------------------------------------------------- family A


def family_a():
    from src.org_protocol import lofo_weights
    from src.stage2_summary import Ctx
    from src.temporal import MAIN
    c = Ctx()
    y, p = c.y, c.proper
    out = {}
    yp = y[p]
    oc, ids = org_codes(c.sp["OrgId"].to_numpy()[p])
    sizes = np.bincount(oc).astype(float)
    pur = purity_of(oc, yp)
    load = lambda tag: np.load(PROCESSED_DIR / "oof" / f"{tag}.npy")
    m_full = load("lgbm__base+memory")
    m = m_full.argmax(1)

    def pair(name, a, b, sides, check=None):
        X = joint_cells(oc, yp, a, b)
        r = run_stat(name, X, ids, sizes, f_diff, sides, lambda keep: poisson_ci(X, f_diff, keep), pur)
        d = paired_bootstrap(yp, a, b, clusters=oc, n_boot=N_BOOT)          # the source function at step 0
        r["paired_bootstrap_step0"] = [round(d["estimate"], 4), round(d["ci_low"], 4), round(d["ci_high"], 4)]
        for side in r["sides"].values():
            assert side["steps"][0]["ci"] == r["paired_bootstrap_step0"][1:], (name, side["steps"][0]["ci"])
        if check is not None:
            assert r["paired_bootstrap_step0"] == check, (name, r["paired_bootstrap_step0"], check)
        return r

    out["A1 memory gain, base+memory minus base+keys (official CV)"] = pair(
        "A1", m, load("lgbm__base+keys").argmax(1), [("lower", 1, 0.0, gt(0.0), ci_above(0.0))])

    fp = c.fold[p]
    wa, _ = lofo_weights(yp, np.load(PROCESSED_DIR / "combiner" / "official.npy").astype(float), fp)
    wb, _ = lofo_weights(yp, m_full.astype(float), fp)
    saved = json.loads((RESULTS_DIR / "stage2_summary.json").read_text(encoding="utf-8"))
    ref = [x for x in saved["combiner"]["official"]["pairs_lofo"] if x["b"] == "lgbm base+memory"][0]
    out["A2 counts-only learner minus LightGBM base+memory, LOFO weights (official CV)"] = pair(
        "A2", wa, wb, [("toward lower", 1, -TIE, gt(-TIE), ci_inside(TIE)),
                       ("toward higher", -1, TIE, lt(TIE), ci_inside(TIE))], [ref["diff"], *ref["ci_org"]])

    rl, _ = c.rule("train_OOF", "smoothed c+e")
    r = rl[p]
    assert (r >= 0).all()
    row = pd.read_csv(RESULTS_DIR / "stage2_table.csv").iloc[0]
    out["A3 model minus smoothed c+e chain (official CV)"] = pair(
        "A3", m, r, [("lower (lead > 0)", 1, 0.0, gt(0.0), ci_above(0.0)),
                     ("upper (< 0.01)", -1, 0.01, lt(0.01), None)])
    assert out["A3 model minus smoothed c+e chain (official CV)"]["paired_bootstrap_step0"][0] == round(
        row["model_minus_rule"], 4)

    # A4: temporal train post, margin at d minus margin at d = 0
    mask = c.proper & c.post
    preds = {}
    for d in [0] + DELAYS:
        mp = c.full(c.t_idx, np.load(PROCESSED_DIR / "temporal" / f"d{d}__{MAIN[0]}__base+memory.npy"))
        preds[f"m{d}"] = np.where(np.isnan(mp[:, 0]), -1, np.nan_to_num(mp).argmax(1))[mask]
        preds[f"r{d}"] = c.rule(f"temporal_d{d}_train_post", "smoothed c+e")[0][mask]
    assert all((v >= 0).all() for v in preds.values())
    yt = y[mask]
    ot, ids_t = org_codes(c.sp["OrgId"].to_numpy()[mask])
    for d in DELAYS:
        X = joint_cells(ot, yt, preds[f"m{d}"], preds[f"r{d}"], preds["m0"], preds["r0"])
        r4 = run_stat(f"A4 d{d}", X, ids_t, np.bincount(ot).astype(float), f_diff_of_diffs,
                      [("toward growth", -1, 0.0, le(0.0), ci_not_above(0.0))],
                      lambda keep, X=X: poisson_ci(X, f_diff_of_diffs, keep), purity_of(ot, yt))
        r4["margins_step0"] = {f"d{d}": round(float(f_diff(joint_cells(ot, yt, preds[f"m{d}"], preds[f"r{d}"]).sum(0))), 4),
                               "d0": round(float(f_diff(joint_cells(ot, yt, preds["m0"], preds["r0"]).sum(0))), 4)}
        out[f"A4 margin growth d{d} minus d0 (temporal train post)"] = r4

    out.update(family_a5_a6())
    out.update(family_a7())
    return out


def family_a5_a6():
    from src.baselines import codes
    from src.memory_sets import org_fold_column
    from src.models import load_common
    from src.tenant_readouts import (MODEL, eligible, load_rows, org_groups, paired_orgs, per_org_acc, per_org_auc,
                                     per_org_f1)
    sp, y, _ = load_common()
    proper = sp["fold_official"].to_numpy() >= 0
    yp = y[proper]
    org, uid = org_codes(sp["OrgId"].to_numpy()[proper])
    assert (org == codes(sp["OrgId"].to_numpy()[proper])).all()
    groups = org_groups(org)
    f1_set, auc_set = eligible(yp, groups)
    per = {"accuracy": [], "macro_f1": [], "tp_auc_within_org": []}
    cells = []
    for seed in [0, 1, 2]:
        fold = sp[org_fold_column(seed)].to_numpy()
        assert (proper == (fold >= 0)).all()
        rows = load_rows(seed, proper)
        mp, mpr = rows[MODEL]
        cp, cpr = rows["LR chain"]
        per["accuracy"].append(per_org_acc(yp, mp, groups, f1_set) - per_org_acc(yp, cp, groups, f1_set))
        per["macro_f1"].append(per_org_f1(yp, mp, groups, f1_set) - per_org_f1(yp, cp, groups, f1_set))
        per["tp_auc_within_org"].append(per_org_auc(yp, mpr[:, TP], groups, auc_set)
                                        - per_org_auc(yp, cpr[:, TP], groups, auc_set))
        cells.append(joint_cells(org, yp, mp, cp))
    saved = json.loads((RESULTS_DIR / "tenant_readouts.json").read_text(encoding="utf-8"))[
        "primary_three_draw_per_org"][f"{MODEL} - LR chain"]
    out = {}
    size = np.array([len(g) for g in groups], float)
    pur = purity_of(org, yp)
    for metric, key in [("accuracy", "org_accuracy"), ("macro_f1", "org_macro_f1"),
                        ("tp_auc_within_org", "tp_auc_within_org")]:
        orgs = np.array(auc_set if metric == "tp_auc_within_org" else f1_set)
        d = np.mean(per[metric], axis=0)
        r0 = paired_orgs(d)
        assert r0["mean"] == saved[key]["mean"] and r0["ci"] == saved[key]["ci"], (metric, r0, saved[key])
        X = np.stack([d, np.ones(len(d))], 1)
        out[f"A5 per-organization {metric}, model minus LR chain (org protocol, 3-draw mean)"] = run_stat(
            f"A5 {metric}", X, uid[orgs], size[orgs], f_ratio, [("lower", 1, 0.0, gt(0.0), ci_above(0.0))],
            lambda keep, d=d: paired_orgs(d[keep])["ci"], pur[orgs], frac=(d, np.ones(len(d))))
    X = np.concatenate(cells, axis=1)
    f6 = lambda x: np.mean([f_diff(x[..., i * K ** 3:(i + 1) * K ** 3]) for i in range(3)], axis=0)
    seeds = json.loads((RESULTS_DIR / "org_protocol_seeds.json").read_text(encoding="utf-8"))["pairs"][
        "lgbm base+memory - LR chain"]
    assert round(float(f6(X.sum(0))), 4) == seeds["mean"], (f6(X.sum(0)), seeds["mean"])
    out["A6 pooled macro-F1, model minus LR chain (org protocol, 3-draw mean; descriptive)"] = run_stat(
        "A6", X, uid, size, f6, [("lower", 1, 0.0, gt(0.0), None)], purity=pur)
    return out


def family_a7():
    from src.baselines import codes
    from src.models import load_common
    from src.novelty import LOTO_GROUPS, N_BOOT as NB, SCORE, SEED as NSEED
    sp, y, _ = load_common()
    proper = np.flatnonzero(sp["fold_official"].to_numpy() >= 0)
    tp = (y == TP)[proper]
    oid = sp["OrgId"].to_numpy()[proper]
    oc = codes(oid)
    oc2, ids = org_codes(oid)
    assert (oc == oc2).all()
    s_off = np.load(SCORE)[:, TP]
    saved = json.loads((RESULTS_DIR / "novelty_loto.json").read_text(encoding="utf-8"))["groups"]
    out = {}
    for g in LOTO_GROUPS[:2]:
        s_loto = np.load(PROCESSED_DIR / "novelty" / f"loto_{g}.npy")[:, 0].astype(float)
        m = pd.read_parquet(PROCESSED_DIR / "features.parquet", columns=[g]).iloc[proper][g].to_numpy() > 0
        ra = saved[g]["0.05"]
        ch = (s_loto <= ra["held_out"]["lambda"]) & m
        cs = (s_off <= ra["seen"]["lambda"]) & m
        assert int((ch & tp).sum()) == ra["held_out"]["tp_closed"] and int((cs & tp).sum()) == ra["seen"]["tp_closed"]
        X = np.stack([np.bincount(oc, weights=(ch & tp).astype(float), minlength=oc.max() + 1),
                      np.bincount(oc, weights=(cs & tp).astype(float), minlength=oc.max() + 1),
                      np.bincount(oc, weights=ch.astype(float), minlength=oc.max() + 1),
                      np.bincount(oc, weights=m.astype(float), minlength=oc.max() + 1),
                      np.bincount(oc, weights=(m & tp).astype(float), minlength=oc.max() + 1)], 1)

        def interval(keep, X=X):
            # src.novelty.org_boot: Poisson weights (n_boot, all organizations), seed SEED; removed = weight 0
            w = np.random.default_rng(NSEED).poisson(1.0, size=(NB, len(X))).astype(float)
            bt = w @ (X[:, :2] * keep[:, None])
            return [round(float(v), 1) for v in np.percentile(bt[:, 0] - bt[:, 1], [2.5, 97.5])]
        assert interval(np.ones(len(X), bool)) == ra["closed_tp_diff_org_ci"], (interval(np.ones(len(X), bool)), ra)
        r = run_stat(f"A7 {g}", X, ids, X[:, 3], lambda x: f_count_diff(x[..., :2]),
                     [("lower", 1, 0.0, gt(0.0), ci_above(0.0))], interval)
        for side in r["sides"].values():          # the group's closed share and TP loss along the path
            keep = np.ones(len(X), bool)
            for st in side["steps"]:
                if st["k"] > 0:
                    keep[np.flatnonzero(ids == st["removed"])[0]] = False
                t = X[keep].sum(0)
                st["held_out_closed_share_of_group"] = round(t[2] / t[3], 4)
                st["held_out_tp_loss_share"] = round(t[0] / max(t[4], 1), 4)
        r["note"] = ("scope = all train-proper organizations (the source's bootstrap runs over all of them); "
                     "organizations without group incidents have zero influence")
        out[f"A7 LOTO {g}, alpha 5%: closed TPs held out minus seen"] = r
    return out


# ---------------------------------------------------------------- family B


def split_paired(rng, clusters, removed, n_cal, dev_size):
    """src.group_close.split_draw (organization draws) with the removed codes deleted from the permutation: the
    remaining organizations are assigned in the same order as without the removal."""
    u = rng.permutation(clusters.max() + 1)
    u = u[~removed[u]]
    cum = np.cumsum(np.bincount(clusters, minlength=len(removed))[u])
    i1 = np.searchsorted(cum, n_cal) + 1
    i2 = np.searchsorted(cum, cum[i1 - 1] + dev_size) + 1
    cal, dev = np.isin(clusters, u[:i1]), np.isin(clusters, u[i1:i2])
    return cal, dev, ~(cal | dev) & ~removed[clusters]


def cal_paired(rng, clusters, removed, n_cal):
    """src.auto_close.redraw_validity's organization draw with the removed codes deleted from the permutation."""
    u = rng.permutation(clusters.max() + 1)
    u = u[~removed[u]]
    size = np.bincount(clusters, minlength=len(removed))[u]
    take = u[: np.searchsorted(np.cumsum(size), n_cal) + 1]
    cal = np.isin(clusters, take)
    return cal, ~cal & ~removed[clusters]


def rate_summary(rec, alpha, n_draws, none=None):
    a = np.array(rec, float)                                     # closed, tp closed, n evaluated
    risk = np.where(a[:, 0] > 0, a[:, 1] / np.maximum(a[:, 0], 1), 0.0)
    v = int((risk > alpha).sum())
    closing = a[:, 0] > 0
    ci = exact_interval(v, n_draws)
    return {"violation_rate": round(v / n_draws, 4), "violation_ci_exact": [round(ci[0], 4), round(ci[1], 4)],
            "violation_rate_among_closing": round(float((risk[closing] > alpha).mean()), 4) if closing.any() else None,
            "share_of_draws_closing": round(float(closing.mean()), 4),
            "mean_closed_share": round(float((a[:, 0] / a[:, 2]).mean()), 4),
            "mean_realized_among_closing": round(float(risk[closing].mean()), 5) if closing.any() else None,
            "point_ok": bool(v / n_draws > 0.1), "criterion_ok": bool(ci[0] > 0.1)}


def size_matched(rank_of, by_rank, top, seed):
    """Replace every organization of `top` by a random one among the B_BAND nearest in incident rank, outside top."""
    rng = np.random.default_rng(1000 + seed)
    chosen = set()
    excl = set(top.tolist())
    for o in top:
        r = rank_of[o]
        cand = [x for x in by_rank[max(0, r - 3 * B_BAND):r + 3 * B_BAND] if x not in excl and x not in chosen]
        cand.sort(key=lambda x: (abs(rank_of[x] - r), x))
        pick = rng.choice(cand[:B_BAND])
        chosen.add(int(pick))
    return np.array(sorted(chosen))


def removal_configs(e, closed_any, n_org_inc):
    """Top-k sets by excess (largest first, ties by code) and their size-matched random controls."""
    ranked = np.lexsort((np.arange(len(e)), -e))
    by_rank = np.lexsort((np.arange(len(n_org_inc)), -n_org_inc))
    rank_of = np.empty(len(by_rank), int)
    rank_of[by_rank] = np.arange(len(by_rank))
    cfg = {"k=0": np.array([], int)}
    for k in B_TOP:
        cfg[f"top {k}"] = ranked[:k]
        for sd in B_RANDOM_SEEDS:
            cfg[f"size-matched random for top {k}, seed {sd}"] = size_matched(rank_of, by_rank, ranked[:k], sd)
    return ranked, cfg


def b1():
    from src.group_close import DEV_SIZE, N_CAL, N_DRAWS, Pool, policy_closed, split_draw
    from src.group_close import SEED as GSEED
    P = Pool()
    saved = json.loads((RESULTS_DIR / "group_close_redraws.json").read_text(encoding="utf-8"))["org"]["global s3"]
    nd = N_DRAWS["org"]
    n_org = P.org.max() + 1
    n_org_inc = np.bincount(P.org).astype(float)
    ids = org_codes(P.sp["OrgId"].to_numpy()[P.proper])[1]
    assert (org_codes(P.sp["OrgId"].to_numpy()[P.proper])[0] == P.org).all()
    out = {"pool": int(len(P.s)), "draws": nd, "alphas": {}}
    # pairing check: with nothing removed the paired split is the stored split
    r1, r2 = np.random.default_rng(GSEED), np.random.default_rng(GSEED)
    for _ in range(3):
        a1, b1_, c1 = split_draw(r1, len(P.s), P.org)
        a2, b2, c2 = split_paired(r2, P.org, np.zeros(n_org, bool), N_CAL, DEV_SIZE)
        assert (a1 == a2).all() and (b1_ == b2).all() and (c1 == c2).all()
    for alpha in [0.005, 0.01]:
        t0 = time.time()
        rng = np.random.default_rng(GSEED)
        cal, dev, ev = split_draw(rng, len(P.s))                       # incident draw 0 of the stored run
        closed, th = policy_closed("global s3", alpha, P.s, P.tp, P.grp, P.counts, cal, dev, np.ones(len(P.s), bool))
        e = np.bincount(P.org, weights=closed.astype(float) * (P.tp - alpha), minlength=n_org)
        ranked, cfg = removal_configs(e, None, n_org_inc)
        A = {"t_incident_draw0": th["all"], "ranking": [
            {"org": int(ids[o]), "excess": round(float(e[o]), 2), "incidents": int(n_org_inc[o]),
             "closed_at_t": int(closed[P.org == o].sum())} for o in ranked[:max(B_TOP)]], "configs": {}}
        for name, rem in cfg.items():
            removed = np.zeros(n_org, bool)
            removed[rem] = True
            rng = np.random.default_rng(GSEED)
            rec = []
            for _ in range(nd):
                c_, d_, e_ = split_paired(rng, P.org, removed, N_CAL, DEV_SIZE)
                cl, _ = policy_closed("global s3", alpha, P.s, P.tp, P.grp, P.counts, c_, d_, e_)
                rec.append([cl.sum(), (cl & P.tp[e_]).sum(), e_.sum()])
            A["configs"][name] = {**rate_summary(rec, alpha, nd), "orgs_removed": [int(ids[o]) for o in rem],
                                  "incidents_removed_share": round(float(n_org_inc[rem].sum() / len(P.s)), 4)}
            if name == "k=0":
                ref = saved[str(alpha)]
                assert A["configs"][name]["violation_rate"] == ref["violation_rate"], (A["configs"][name], ref)
                assert A["configs"][name]["mean_closed_share"] == ref["mean_closed_share"], (A["configs"][name], ref)
            print("B1", alpha, name, A["configs"][name]["violation_rate"],
                  A["configs"][name]["violation_rate_among_closing"], round(time.time() - t0), "s", flush=True)
        A.update(b_counts(A["configs"]))
        out["alphas"][str(alpha)] = A
    return out


def b_counts(cfg):
    tops = [(k, cfg[f"top {k}"]) for k in B_TOP]
    first = lambda key: next((k for k, r in tops if not r[key]), f"> {max(B_TOP)}")
    return {"breakdown_point": first("point_ok"), "breakdown_criterion": first("criterion_ok")}


def b2():
    from src.auto_close import ALPHAS, N_DRAWS, SEED as ASEED, certify
    from src.baselines import codes
    from src.models import load_common
    sp, y, _ = load_common()
    calib = np.flatnonzero(sp["calib"].to_numpy())
    test = np.flatnonzero((sp["split"] == "test").to_numpy())
    sc = np.concatenate([np.load(PROCESSED_DIR / "final" / f"{st}__lgbm_tuned__blind.npy")[:, TP]
                         for st in ["calib", "test"]])
    t = np.concatenate([(y == TP)[calib], (y == TP)[test]])
    oid = np.concatenate([sp["OrgId"].to_numpy()[calib], sp["OrgId"].to_numpy()[test]])
    o = codes(oid)
    o2, ids = org_codes(oid)
    assert (o == o2).all()
    dev = np.load(PROCESSED_DIR / "oof" / "lgbm_tuned__base+memory.npy")[:, TP]
    reg = json.loads((RESULTS_DIR / "auto_close_registered.json").read_text(encoding="utf-8"))
    th_reg = reg["official"]["ltt model blind"]
    saved = json.loads((RESULTS_DIR / "auto_close.json").read_text(encoding="utf-8"))[
        "official_pool_redraws"]["model blind"]["org_clustered"]
    n_cal = len(calib)
    n_org = o.max() + 1
    n_org_inc = np.bincount(o).astype(float)
    out = {"pool": int(len(sc)), "draws": N_DRAWS, "alphas": {}}
    for alpha in ALPHAS:
        t0 = time.time()
        thr = th_reg[str(alpha)]["threshold"]
        closed = sc <= thr
        e = np.bincount(o, weights=closed.astype(float) * (t - alpha), minlength=n_org)
        ranked, cfg = removal_configs(e, None, n_org_inc)
        A = {"registered_threshold": thr, "ranking": [
            {"org": int(ids[x]), "excess": round(float(e[x]), 2), "incidents": int(n_org_inc[x])}
            for x in ranked[:max(B_TOP)]], "configs": {}}
        for name, rem in cfg.items():
            removed = np.zeros(n_org, bool)
            removed[rem] = True
            rng = np.random.default_rng(ASEED)
            rec, none = [], 0
            for _ in range(N_DRAWS):
                cal, ev = cal_paired(rng, o, removed, n_cal)
                lam = certify(sc[cal], t[cal], dev, alpha)["threshold"]
                if lam is None:
                    none += 1
                    rec.append([0, 0, ev.sum()])
                    continue
                cl = sc[ev] <= lam
                rec.append([cl.sum(), (cl & t[ev]).sum(), ev.sum()])
            r = rate_summary(rec, alpha, N_DRAWS)
            r["none_certified"] = none
            A["configs"][name] = {**r, "orgs_removed": [int(ids[x]) for x in rem],
                                  "incidents_removed_share": round(float(n_org_inc[rem].sum() / len(sc)), 4)}
            if name == "k=0":
                ref = saved[str(alpha)]
                assert r["violation_rate"] == ref["violation_rate"] and none == ref["none_certified"], (r, ref)
            print("B2", alpha, name, r["violation_rate"], r["violation_rate_among_closing"], round(time.time() - t0),
                  "s", flush=True)
        A.update(b_counts(A["configs"]))
        out["alphas"][str(alpha)] = A
    return out


# ---------------------------------------------------------------- family C


def c1_closed_loop():
    from src.lifecycle import ALPHAS, C_BET, Rows, load_folds, load_run, run_key
    D, folds = load_folds()
    R = Rows(folds)
    df = R.df
    saved = json.loads((RESULTS_DIR / "lifecycle.json").read_text(encoding="utf-8"))["matched"]
    out = {}
    for a in ALPHAS:
        c = C_BET[a]
        base_key, other_key = (run_key(a, "betting", 0.0, "open", 0, c, "open"),
                               run_key(a, "betting", 0.0, "closed", 0, c, "open"))
        rb, recb = load_run(base_key)
        ro, _ = load_run(other_key)
        on_day = df["org"].map(recb.set_index("org")["on_day"]).to_numpy()
        msk = df["dday"].to_numpy() >= on_day
        sub = pd.DataFrame({"org": df["org"].to_numpy()[msk], "tp": df["tp"].to_numpy()[msk],
                            "cb": rb["closed"][msk], "co": ro["closed"][msk], "y": df["y"].to_numpy()[msk]})
        sub["tb"], sub["to"] = sub["cb"] & sub["tp"], sub["co"] & sub["tp"]
        g = sub.groupby("org")
        per = g[["cb", "co", "tb", "to"]].sum().assign(n=g.size())
        pur = g["y"].agg(lambda v: np.bincount(v, minlength=K).max() / len(v)).to_numpy()
        X = per[["cb", "co", "tb", "to", "n"]].to_numpy(float)
        f = lambda x: (x[..., 3] / np.maximum(x[..., 1], 1)) - (x[..., 2] / np.maximum(x[..., 0], 1))
        ref = saved[str(a)][other_key]["risk_diff_other_minus_base"]
        assert round(float(f(X.sum(0))), 5) == ref[0], (f(X.sum(0)), ref)

        def interval(keep, X=X):
            # src.lifecycle.matched: org_boot([cb, co, tb, to, n]) - Poisson weights, seed 0, 1,000 re-samples
            Xk = X[keep]
            w = np.random.default_rng(0).poisson(1.0, size=(1000, len(Xk))).astype(float)
            bcb, bco, btb, bto = (w @ Xk[:, i] for i in range(4))
            v = bto / np.maximum(bco, 1) - btb / np.maximum(bcb, 1)
            return [round(float(x), 5) for x in np.percentile(v, [2.5, 97.5])]
        assert interval(np.ones(len(X), bool)) == ref[1:], (interval(np.ones(len(X), bool)), ref)
        crit = None if a == 0.01 else ci_above(0.0)
        r = run_stat(f"C1 {a}", X, per.index.to_numpy(), X[:, 4], f, [("lower", 1, 0.0, gt(0.0), crit)], interval,
                     pur)
        r["criterion"] = "point > 0 (count a)" if a == 0.01 else "org interval above 0 (count b)"
        out[f"C1 closed minus open loop TP share among closed, alpha {a} (development)"] = r
    return out


def c_monitor(tag, path, ref_file):
    from src.lifecycle import paired_missed
    out = {}
    d = pd.read_csv(RESULTS_DIR / path)
    ref = json.loads((RESULTS_DIR / ref_file).read_text(encoding="utf-8"))["alpha"]
    for a in [0.01, 0.05]:
        q = d[(d["alpha"] == a) & (d["arm"] == "primary pool")]
        t1 = q[q["run"] == "betting closed eps0 m0 (iteration 1)"].drop(columns=["arm", "alpha", "run"])
        t2 = q[q["run"] == "betting closed eps5 m1 law (selected)"].drop(columns=["arm", "alpha", "run"])
        saved = ref[str(a)]["primary pool"]["PRIMARY paired selected minus iteration-1 missed per 1000"]["all"]
        assert paired_missed(t1, t2) == saved, (paired_missed(t1, t2), saved)
        t1i = t1.set_index("org")                                   # stored order (the bootstrap depends on it)
        t2i = t2.set_index("org").loc[t1i.index]
        X = np.stack([t2i["tp_hidden"].to_numpy(float), t1i["tp_hidden"].to_numpy(float), t1i["n"].to_numpy(float)], 1)
        f = lambda x: 1000 * (x[..., 0] - x[..., 1]) / np.maximum(x[..., 2], 1)
        ids = t1i.index.to_numpy()

        def interval(keep, ids=ids, t1=t1, t2=t2):
            return paired_missed(t1, t2, exclude=list(ids[~keep]))[1:]
        r = run_stat(f"{tag} {a}", X, ids, X[:, 2], f, [("upper (cut < 0)", -1, 0.0, lt(0.0), ci_below(0.0))],
                     interval, frac=(1000 * (X[:, 0] - X[:, 1]), X[:, 2]))
        r["missed_step0"] = {"selected": int(X[:, 0].sum()), "iteration_1": int(X[:, 1].sum())}
        out[f"{tag}: selected minus iteration 1, missed TPs per 1,000, alpha {a}"] = r
    return out


def c4_stage3_test():
    from src.auto_close import ratio_ci
    from src.models import load_common
    sp, y, _ = load_common()
    test = np.flatnonzero((sp["split"] == "test").to_numpy())
    tp = (y == TP)[test]
    org = sp["OrgId"].to_numpy()[test]
    s = np.load(PROCESSED_DIR / "final" / "test__lgbm_tuned__blind.npy")[:, TP]
    reg = json.loads((RESULTS_DIR / "auto_close_registered.json").read_text(encoding="utf-8"))
    saved = json.loads((RESULTS_DIR / "auto_close.json").read_text(encoding="utf-8"))["official_test"]["ltt model blind"]
    out = {}
    oc, ids = org_codes(org)
    pur = purity_of(oc, y[test])
    for a in [0.01, 0.005]:
        r0 = saved[str(a)]
        assert reg["official"]["ltt model blind"][str(a)]["threshold"] == r0["threshold"]
        closed = s <= r0["threshold"]
        assert int(closed.sum()) == r0["closed"] and int((closed & tp).sum()) == r0["tp_closed"]
        X = np.stack([np.bincount(oc, weights=(closed & tp).astype(float)),
                      np.bincount(oc, weights=closed.astype(float))], 1)
        scope = X[:, 1] > 0

        def interval(keep, scope=scope, closed=closed, X=X):
            # count (b) at 0.5% uses the exact incident-level interval; the org interval is recorded alongside
            t = X[scope][keep].sum(0)
            return exact_interval(int(t[0]), int(t[1]))
        if a == 0.01:
            sides = [("toward above alpha", -1, a, le(a), None)]
        else:
            sides = [("toward within alpha", 1, a, gt(a), ci_above(a))]
        r = run_stat(f"C4 {a}", X[scope], ids[scope], X[scope, 1], f_ratio, sides, interval, pur[scope],
                     frac=(X[scope, 0], X[scope, 1]))
        for side in r["sides"].values():                           # org interval alongside, at the first steps
            keep_ids = set(ids[scope].tolist())
            for st in side["steps"][:6]:
                if st["k"] > 0:
                    keep_ids.discard(st["removed"])
                m = np.isin(org, list(keep_ids))
                st["org_ci"] = ratio_ci(closed[m], tp[m], org[m])
        r["note"] = "scope = organizations with at least one closed test incident; sizes = closed incidents"
        out[f"C4 stage-3 official test, TP share among closed, alpha {a} (post hoc recomputation)"] = r
    return out


# ---------------------------------------------------------------- post hoc cause readouts (design section 9)


def cause():
    res = json.loads(OUT.read_text(encoding="utf-8"))
    out = {"note": "docs/stage5_influence_design.md section 9; post hoc; (1) reads official-test labels (ledger row 20)"}
    out["1 C4 1% organization 3"] = cause_org3()
    out["2 A4 3 days"] = cause_a4(res)
    out["3 B1 0.5% top 1-5"] = cause_b1(res)
    (RESULTS_DIR / "influence_cause.json").write_text(to_json(out, indent=1, default=float), encoding="utf-8")
    print(to_json(out, indent=1, default=float)[:6000])


def cause_org3(alpha=0.01, org_id=3):
    from src.memory_sets import load_inc
    from src.models import load_common
    sp, y, _ = load_common()
    _, sig = load_inc()
    test = np.flatnonzero((sp["split"] == "test").to_numpy())
    tp = (y == TP)[test]
    org = sp["OrgId"].to_numpy()[test]
    s = np.load(PROCESSED_DIR / "final" / "test__lgbm_tuned__blind.npy")[:, TP]
    thr = json.loads((RESULTS_DIR / "auto_close_registered.json").read_text(encoding="utf-8"))[
        "official"]["ltt model blind"][str(alpha)]["threshold"]
    closed = s <= thr
    m = org == org_id
    sg = np.asarray(sig)[test]
    top = pd.Series(sg[m & closed]).value_counts().head(5)
    r = {"closed": int((m & closed).sum()), "tp_closed": int((m & closed & tp).sum()),
         "tp_share_closed": round(float(tp[m & closed].mean()), 6) if (m & closed).any() else None,
         "share_of_all_closed": round(float((m & closed).sum() / closed.sum()), 4),
         "org_incidents": int(m.sum()), "org_closed_share": round(float(closed[m].mean()), 4),
         "org_grade_mix_BP_FP_TP": [round(float((y[test][m] == c).mean()), 4) for c in range(K)],
         "top5_detector_sets_of_closed": {str(k): int(v) for k, v in top.items()}}
    r["reading_met"] = bool(r["tp_share_closed"] is not None and r["tp_share_closed"] <= alpha / 10
                            and r["share_of_all_closed"] >= 0.03)
    r["reading"] = ("dilution by a large clean organization" if r["reading_met"] else "unread")
    return r


def cause_a4(res, orgs=(11, 61, 28)):
    from src.stage2_summary import Ctx
    from src.temporal import MAIN
    c = Ctx()
    mask = c.proper & c.post
    pr = {}
    for d in [0, 3]:
        mp = c.full(c.t_idx, np.load(PROCESSED_DIR / "temporal" / f"d{d}__{MAIN[0]}__base+memory.npy"))
        pr[f"m{d}"] = np.where(np.isnan(mp[:, 0]), -1, np.nan_to_num(mp).argmax(1))[mask]
        pr[f"r{d}"] = c.rule(f"temporal_d{d}_train_post", "smoothed c+e")[0][mask]
    yt = c.y[mask]
    oid = c.sp["OrgId"].to_numpy()[mask]

    def parts(sel):
        from src.metrics import macro_f1
        f = {k: macro_f1(yt[sel], v[sel]) for k, v in pr.items()}
        return {"model_change": round(f["m3"] - f["m0"], 4), "rule_change": round(f["r3"] - f["r0"], 4),
                "growth": round((f["m3"] - f["r3"]) - (f["m0"] - f["r0"]), 4), "incidents": int(sel.sum()),
                "largest_grade_share": round(float(np.bincount(yt[sel], minlength=K).max() / max(sel.sum(), 1)), 3)}
    out = {"pooled": parts(np.ones(len(yt), bool))}
    for o in orgs:
        out[f"org {o}"] = parts(oid == o)
    ok_org = sum(1 for o in orgs if out[f"org {o}"]["rule_change"] < 0
                 and abs(out[f"org {o}"]["rule_change"]) > abs(out[f"org {o}"]["model_change"]))
    p0 = out["pooled"]
    out["reading_met"] = bool(p0["rule_change"] < 0 and abs(p0["rule_change"]) > abs(p0["model_change"]) and ok_org >= 2)
    out["reading"] = ("the rule loses more at a 3-day delay than the model" if out["reading_met"]
                      else "consistent with noise (cause unread)")
    return out


def cause_b1(res, alpha=0.005, k=5):
    from src.group_close import DEV_SIZE, N_CAL, N_DRAWS, Pool, policy_closed
    from src.group_close import SEED as GSEED
    P = Pool()
    ids = org_codes(P.sp["OrgId"].to_numpy()[P.proper])[1]
    top = [o for o in res["B1"]["alphas"][str(alpha)]["configs"][f"top {k}"]["orgs_removed"]]
    rem_codes = np.array([np.flatnonzero(ids == o)[0] for o in top])
    n_org = P.org.max() + 1
    rows = []
    for removed_set in [np.array([], int), rem_codes]:
        removed = np.zeros(n_org, bool)
        removed[removed_set] = True
        rng = np.random.default_rng(GSEED)
        rec = []
        for _ in range(N_DRAWS["org"]):
            c_, d_, e_ = split_paired(rng, P.org, removed, N_CAL, DEV_SIZE)
            cl, th = policy_closed("global s3", alpha, P.s, P.tp, P.grp, P.counts, c_, d_, e_)
            risk = (cl & P.tp[e_]).sum() / max(cl.sum(), 1) if cl.any() else 0.0
            in_cal = bool(np.isin(rem_codes, np.unique(P.org[c_])).any())
            in_dev = bool(np.isin(rem_codes, np.unique(P.org[d_])).any())
            rec.append({"viol": bool(risk > alpha), "thr": th["all"], "rem_in_cal": in_cal, "rem_in_dev": in_dev})
        rows.append(rec)
    base, after = rows
    flips = [i for i in range(len(base)) if not base[i]["viol"] and after[i]["viol"]]
    back = [i for i in range(len(base)) if base[i]["viol"] and not after[i]["viol"]]
    looser = [i for i in flips if base[i]["rem_in_cal"] and after[i]["thr"] is not None
              and (base[i]["thr"] is None or after[i]["thr"] > base[i]["thr"])]
    out = {"removed": top, "draws_to_violation": len(flips), "draws_to_no_violation": len(back),
           "to_violation_with_removed_in_calibration_and_looser_threshold": len(looser),
           "to_violation_with_removed_in_calibration": sum(base[i]["rem_in_cal"] for i in flips)}
    out["reading_met"] = bool(flips and len(looser) / len(flips) >= 0.7)
    out["reading"] = ("removing them from calibration certifies looser thresholds" if out["reading_met"] else "unread")
    # descriptive counts beyond the rule (added after the claim check, before citing them)
    from scipy.stats import binomtest
    incal = [i for i in range(len(base)) if base[i]["rem_in_cal"]]
    notcal = [i for i in range(len(base)) if not base[i]["rem_in_cal"]]

    def tighter(i):
        return base[i]["thr"] is not None and (after[i]["thr"] is None or after[i]["thr"] < base[i]["thr"])
    out["descriptive"] = {
        "draws_with_removed_in_calibration": len(incal),
        "in_calibration": {"violations_k0": sum(base[i]["viol"] for i in incal),
                           "violations_top": sum(after[i]["viol"] for i in incal),
                           "threshold_tighter": sum(tighter(i) for i in incal)},
        "not_in_calibration": {"violations_k0": sum(base[i]["viol"] for i in notcal),
                               "violations_top": sum(after[i]["viol"] for i in notcal)},
        "reverse_flips_removed_in_development": sum(base[i]["rem_in_dev"] for i in back),
        "reverse_flips_removed_in_calibration": sum(base[i]["rem_in_cal"] for i in back),
        "mcnemar_exact_two_sided_p": round(float(binomtest(len(flips), len(flips) + len(back), 0.5).pvalue), 4)
        if flips or back else None,
        "note": "post hoc, read after the rise was seen, one of 75 configurations"}
    return out


def main(mode):
    t0 = time.time()
    res = json.loads(OUT.read_text(encoding="utf-8")) if OUT.exists() else {}
    res["note"] = ("docs/stage5_influence_design.md. A and C: organizations removed from the scored set or the sums "
                   "only (models, memory, grids, thresholds as built with them); B: re-certified without them, paired "
                   "draws. Breakdown counts: (a) point, (b) the claim's interval criterion; greedy counts are upper "
                   "bounds on the smallest breaking set; intervals along a path are descriptive. B2, C3 and C4 are "
                   "post hoc test recomputations (docs/test_set_use.md rows 20-22).")
    res["k_max_rule"] = f"min({K_CAP}, floor({K_SHARE} x organizations in scope))"
    if mode == "dev":
        steps = [("A", family_a), ("C1", c1_closed_loop),
                 ("C2", lambda: c_monitor("C2 development (in-sample)", "lifecycle_c_devcheck_orgs.csv.gz",
                                          "lifecycle_c_devcheck.json")),
                 ("B1", b1)]
    elif mode == "cause":
        return cause()
    elif mode == "test":
        assert all(k in res for k in ["A", "C1", "C2", "B1"]), "run the development part first"
        steps = [("C4", c4_stage3_test),
                 ("C3", lambda: c_monitor("C3 test (post hoc recomputation)", "lifecycle_test_orgs.csv.gz",
                                          "lifecycle_test.json")),
                 ("B2", b2)]
    else:
        raise SystemExit("usage: python -m src.influence dev | test | cause")
    for key, fn in steps:
        res[key] = fn()
        OUT.write_text(to_json(res, indent=1, default=float), encoding="utf-8")
    print("done", round(time.time() - t0), "s")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "")
