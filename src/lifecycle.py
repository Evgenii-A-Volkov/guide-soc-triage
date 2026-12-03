"""Stage 4, LIFECYCLE: when to switch auto-closing on for a new organization, and how to keep it safe after.

Design: docs/stage4_lifecycle_design.md (written and amended before the first run). Development only (train-proper).

Usage (from the repository root, after python -m src.org_protocol):
    python -m src.lifecycle check          # past-only counts here = src.entity_lookup.counted_levels (one fold)
    python -m src.lifecycle synthetic      # betting test vs daily peeking on Bernoulli streams (no data)
    python -m src.lifecycle scores         # open-loop daily past-only scores of every organization fold
    python -m src.lifecycle scores_pastpool  # the same with a past-only pool of other organizations (sensitivity)
    python -m src.lifecycle semisynthetic  # real per-organization look schedules, simulated grades
    python -m src.lifecycle simulate       # every policy run (data/processed/lifecycle/runs/)
    python -m src.lifecycle readout        # results/lifecycle.json from the saved runs
    python -m src.lifecycle posthoc        # post-hoc readouts after the claim check (results/lifecycle_posthoc.json)
    python -m src.lifecycle law            # iteration 2: switch-on and monitoring laws, data-free (results/lifecycle_law.json)
    python -m src.lifecycle forecast       # iteration 2: switch-on forecast from 3 days, projections (results/lifecycle_forecast.json)

Setting (see the design note): organization folds (fold_org seed 0) as in src.few_labels; the organizations of a fold
are new customers, memory of other customers = the other folds' train-proper incidents (the org-free chain levels of
src.few_labels.orgfree_levels; the sensitivity arm counts only pool labels visible before the day). Day granularity:
an incident is scored and decided on its first day (days before 0 form one day -1); its label is visible from the
day after its last day (the past-only rule of src.memory, delay 0). Score = p_TP of the org-free chain times the
organization's grade mix, then the within-organization levels of the smoothed c+e chain, all counted on the
organization's labels visible before the day (open loop: every label; closed loop: graded and audited incidents
only; closed, unaudited incidents never reach the organization's memory; the pool keeps every label).

Switch-on (betting): per organization and grid threshold lambda_j (up to three per alpha, from the other folds'
open-loop scores: pooled TP share among p_TP <= lambda_j at most 0.1 / 0.25 / 0.5 x alpha), the would-be-closed graded
incidents in label order (ties within a day in a seeded order) feed K_j = prod (1 + b (alpha - Z)), b predictable
aGRAPA (Waudby-Smith & Ramdas 2023, appendix B.3) clipped to [0, c / (1 - alpha)]; threshold j certified once K_1..K_j
have all reached 1 / delta (fixed sequence, crossings kept); switch-on the next day at the loosest certified threshold,
which is then frozen.
After switch-on: closed incidents audited with probability eps; switch-off test on the closed incidents only:
M = mean over constant bets g of prod (1 + g (W - alpha)), W = A Z / eps (inverse-probability weighting); switch-off
the next day when M >= 1 / delta.
Comparators: daily peeking (the exact binomial fixed-sample test re-run every day; not valid), Bonferroni-daily (the
same test at delta / 18), fixed-n (one exact test when the strictest threshold has 2 x n_min would-be-closed labels),
global threshold (certified on the other folds' pooled incidents, from day one).
"""
import json
import sys
import time

import numpy as np
import pandas as pd
from scipy.stats import beta as beta_dist
from scipy.stats import binom

from src.auto_close import n_min
from src.baselines import codes, smooth
from src.config import PROCESSED_DIR, RESULTS_DIR
from src.metrics import CLASSES

TP = CLASSES.index("TruePositive")
ALPHAS = [0.01, 0.05]
DELTA = 0.1
F_GRID = [0.1, 0.25, 0.5]
C_BET = {0.01: 0.9, 0.05: 0.5}           # chosen on data-free streams (design note section 3)
C_SENS = {0.01: 0.5, 0.05: 0.9}
OFF_BETS = [0.5, 1.0, 2.0, 5.0]
OFF_BETS_SMALL = [0.02, 0.05, 0.1]    # post-hoc arm: the designed bets cannot fire at 14-29% TP (claim check)
EPS = [0.0, 0.01, 0.05]
FIRST_DAY = -1
LAST_DAY = 16
LOOKS = LAST_DAY - FIRST_DAY + 1         # 18 day-end looks
FIX_FACTOR = 2
BANDS = [(0, 100), (100, 300), (300, 1000), (1000, 10 ** 9), (300, 10 ** 9), (0, 10 ** 9)]
BIG = 300
N_BOOT = 1000
SEMI_REPS = 200
SEMI_CAP = 5000
OUT_DIR = PROCESSED_DIR / "lifecycle"
RUN_DIR = OUT_DIR / "runs"
WITHIN = ["org", "org_ip", "org_account", "org_sig", "orgsig_ip", "orgsig_account", "content"]


# ---------------------------------------------------------------- data and scores


class Fold:
    """One organization fold: its rows (positions into the incident table), pool levels, within-organization links."""

    def __init__(self, D, S, links, past_pool=False):
        from src.few_labels import orgfree_levels
        self.f = int(S["name"].split()[-1])
        rows = np.sort(S["targets"])
        self.rows = rows
        self.org = D.org[rows]
        self.y = D.y[rows]
        self.sig = codes(D.sig)[rows]
        self.first = D.sp["first_day"].to_numpy()[rows]
        self.last = D.sp["last_day"].to_numpy()[rows]
        self.multi = self.last > self.first
        self.dday = np.maximum(self.first, FIRST_DAY)
        self.vday = self.last + 1
        if past_pool:
            lv, prior = pool_levels_past(D, S, rows)
            self.lv = lv
        else:
            lv, prior, _ = orgfree_levels(D, S)
            self.lv = {k: v[rows] for k, v in lv.items()}
        self.prior = prior
        pos = np.full(len(D.sp), -1)
        pos[rows] = np.arange(len(rows))
        self.links = {}
        for name in WITHIN:
            lk = links[name]
            p = pos[lk["iid"].to_numpy()]
            m = p >= 0
            self.links[name] = (p[m], lk["key"].to_numpy()[m])


def pool_levels_past(D, S, rows):
    """Org-free chain levels for the target rows counted on pool labels visible before the target's first day (the
    same levels as src.few_labels.orgfree_levels; the pool prior is kept: whole pool)."""
    from src.entity_lookup import counted_levels
    from src.memory import FAMILIES, build_links, past_counts
    pool = S["pool"]
    fold = np.full(len(D.sp), -1)
    fold[pool] = 0
    xorg = {f"xorg_{f}": build_links("entity", D.idx, cols) for f, cols in FAMILIES.items()}
    lv = {k: v[rows] for k, v in counted_levels(D.sp, xorg, fold, delay=0).items()}
    s = codes(D.sig)
    fd, ld = D.sp["first_day"].to_numpy(), D.sp["last_day"].to_numpy()
    lv["sig"] = past_counts(s[pool], D.y[pool], ld[pool] + 1, s[rows], fd[rows])
    prior = np.bincount(D.y[pool], minlength=3) / len(pool)
    return lv, prior


def within_links(D):
    """{level: (iid, key)} for the within-organization levels (all keys contain the organization)."""
    from src.entity_lookup import entity_links
    lk = entity_links(D.sp, D.idx, D.sig)
    out = {n: lk[n] for n in WITHIN if n in lk}
    out["org"] = pd.DataFrame({"iid": D.sp["iid"].to_numpy(), "key": codes(D.org).astype(np.int64)})
    out["org_sig"] = pd.DataFrame({"iid": D.sp["iid"].to_numpy(), "key": codes(D.org, D.sig).astype(np.int64)})
    assert set(out) == set(WITHIN)
    return out


def within_counts(F, visible, targets):
    """{level: (len(targets), 3)} past-only reference counts per level for the target positions, references = fold
    rows with visible True (label visible from last day + 1), averaged over the target's keys with a reference
    (as src.entity_lookup.counted_levels)."""
    from src.memory import past_counts
    tmask = np.zeros(len(F.rows), bool)
    tmask[targets] = True
    inv = np.full(len(F.rows), -1)
    inv[targets] = np.arange(len(targets))
    out = {}
    for name, (p, key) in F.links.items():
        r = visible[p]
        t = tmask[p]
        n = past_counts(key[r], F.y[p[r]], F.vday[p[r]], key[t], F.first[p[t]])
        hit = (n.sum(axis=1) > 0).astype(float)
        tp = inv[p[t]]
        tot = np.zeros((len(targets), 3))
        np.add.at(tot, tp, n)
        hits = np.bincount(tp, weights=hit, minlength=len(targets))
        out[name] = tot / np.maximum(hits, 1)[:, None]
    return out


def chain_scores(F, wl, targets):
    """(len(targets), 3) probabilities: org-free chain x organization grade mix, then the within-org levels."""
    from src.few_labels import ALPHA_ORGFREE, ALPHA_WITHIN, WITHIN_CHAIN
    from src.org_protocol import chain
    p = chain({k: v[targets] for k, v in F.lv.items()}, F.prior, ALPHA_ORGFREE)
    h = smooth(wl["org"], F.prior, ALPHA_WITHIN)
    p = p * h / F.prior
    p /= p.sum(axis=1, keepdims=True)
    for name in WITHIN_CHAIN:
        p = smooth(wl[name], p, ALPHA_WITHIN)
    return p


def load_folds(past_pool=False):
    from src.few_labels import Data, org_fold_settings
    D = Data()
    links = within_links(D)
    return D, [Fold(D, S, links, past_pool) for S in org_fold_settings(D, 0)]


def scores_main(past_pool=False):
    """Open-loop past-only scores of every fold's rows (every label visible from its last day + 1)."""
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    D, folds = load_folds(past_pool)
    tag = "open_pastpool" if past_pool else "open"
    for F in folds:
        t = time.time()
        allpos = np.arange(len(F.rows))
        wl = within_counts(F, np.ones(len(F.rows), bool), allpos)
        p = chain_scores(F, wl, allpos)
        np.savez_compressed(OUT_DIR / f"{tag}_fold{F.f}.npz", rows=F.rows, p=p.astype(np.float32), y=F.y, org=F.org)
        print(f"fold {F.f}: {len(F.rows)} rows, {len(np.unique(F.org))} orgs, scored in {time.time() - t:.0f} s",
              flush=True)
    print("done", round(time.time() - t0), "s")


def check_main():
    """Past-only counts of within_counts equal src.entity_lookup.counted_levels (delay 0) on fold 2."""
    from src.entity_lookup import counted_levels
    from src.few_labels import Data, org_fold_settings
    D = Data()
    links = within_links(D)
    S = org_fold_settings(D, 0)[2]
    F = Fold(D, S, links)
    fold = np.full(len(D.sp), -1)
    fold[F.rows] = 0
    ref = counted_levels(D.sp, links, fold, delay=0)
    mine = within_counts(F, np.ones(len(F.rows), bool), np.arange(len(F.rows)))
    for name in WITHIN:
        ok = np.allclose(ref[name][F.rows], mine[name])
        print(name, "equal" if ok else "DIFFERENT", float(np.abs(ref[name][F.rows] - mine[name]).max()))
        assert ok


# ---------------------------------------------------------------- thresholds


def grid_from(p_tp, y, alpha):
    """Largest distinct score values whose pooled TP share among p_tp <= value is <= f x alpha, f in F_GRID."""
    o = np.argsort(p_tp, kind="stable")
    s, tp = p_tp[o], (y[o] == TP)
    last = np.r_[s[1:] != s[:-1], True]                 # last position of each distinct value
    n = np.arange(1, len(s) + 1)[last]
    share = np.cumsum(tp)[last] / n
    vals = s[last]
    out = []
    for f in F_GRID:
        ok = np.flatnonzero(share <= f * alpha)
        if len(ok):
            out.append(float(vals[ok[-1]]))
    return sorted(set(out))


def global_threshold(p_tp, y, grid, alpha):
    """Largest grid threshold certified by the exact binomial fixed sequence on the pooled incidents."""
    t = None
    for lam in grid:
        c = p_tp <= lam
        if binom.cdf(int((y[c] == TP).sum()), int(c.sum()), alpha) <= DELTA:
            t = lam
        else:
            break
    return t


def fold_grids(folds, opn, alpha):
    grids, glob = {}, {}
    for F in folds:
        pp = np.concatenate([opn[g.f]["p"][:, TP] for g in folds if g.f != F.f]).astype(float)
        yy = np.concatenate([opn[g.f]["y"] for g in folds if g.f != F.f])
        grids[F.f] = grid_from(pp, yy, alpha)
        glob[F.f] = global_threshold(pp, yy, grids[F.f], alpha)
    return grids, glob


# ---------------------------------------------------------------- betting


class Bet:
    """Running aGRAPA bet for the one-sided test 'mean >= alpha' with factors 1 + b (alpha - x), x in [0, 1]."""

    def __init__(self, alpha, c):
        self.a, self.c = alpha, c
        self.n, self.mu, self.ss = 1, alpha / 2, (alpha / 2) * (1 - alpha / 2)
        self.logk = 0.0

    def step(self, x):
        a = self.a
        var = self.ss / self.n
        b = (a - self.mu) / (var + (a - self.mu) ** 2)
        b = min(max(b, 0.0), self.c / (1 - a))
        self.logk += np.log1p(b * (a - x))
        self.ss += (x - self.mu) ** 2
        self.n += 1
        self.mu += (x - self.mu) / self.n


def bet_vec(x, alpha, c, n, mu, ss, logk):
    """The Bet update vectorized over streams (in place); x: (S,) observations."""
    var = ss / n
    b = np.clip((alpha - mu) / (var + (alpha - mu) ** 2), 0, c / (1 - alpha))
    logk += np.log1p(b * (alpha - x))
    ss += (x - mu) ** 2
    n += 1
    mu += (x - mu) / n


class OffTest:
    """Switch-off test of 'TP share among closed <= alpha': mean over constant bets g of prod (1 + g (w - alpha))."""

    def __init__(self, alpha, bets=None):
        self.a = alpha
        self.g = np.array([g for g in (OFF_BETS if bets is None else bets) if g * alpha < 1])
        self.logw = np.zeros(len(self.g))

    def step(self, w):
        self.logw += np.log1p(self.g * (w - self.a))

    def crossed(self):
        m = self.logw.max()
        return m + np.log(np.mean(np.exp(self.logw - m))) >= np.log(1 / DELTA)


def exact_ok(k, n, alpha, level):
    return (binom.cdf(k, np.maximum(n, 1), alpha) <= level) & (n > 0)


# ---------------------------------------------------------------- simulation


def simulate(F, p_open, grid, alpha, rule, eps, loop, seed, c=0.9, lam_global=None, off_bets=None, seq="fixed"):
    """One policy on one fold. rule: betting / peeking / bonferroni / fixed / global. Returns per-row closed and audit
    flags, the TP scores used, and per-organization records."""
    rng = np.random.default_rng(seed)
    n = len(F.rows)
    org = codes(F.org)
    n_org = org.max() + 1
    J = len(grid)
    lam = np.array(grid)
    status = np.zeros(n_org, int)                       # 0 pre, 1 on, 2 off, 3 never (fixed-n failed)
    lam_on = np.full(n_org, np.nan)
    cert_j = np.zeros(n_org, int)
    on_day = np.full(n_org, np.nan)
    off_day = np.full(n_org, np.nan)
    labels_at_on = np.full(n_org, np.nan)
    elig_at_on = np.full(n_org, np.nan)
    graded_seen = np.zeros(n_org, int)
    elig_n = np.zeros((n_org, J), int)
    elig_k = np.zeros((n_org, J), int)
    bets = {}
    crossed = np.zeros((n_org, J), bool)
    off = {}
    if rule == "global" and lam_global is not None:
        status[:] = 1
        lam_on[:] = lam_global
        cert_j[:] = int(np.searchsorted(lam, lam_global)) + 1
        on_day[:] = FIRST_DAY
        labels_at_on[:] = 0
        elig_at_on[:] = 0
    closed = np.zeros(n, bool)
    audited = np.zeros(n, bool)
    p_used = p_open.copy()
    hidden = np.zeros(n, bool)
    tie = rng.permutation(n)
    order_all = np.lexsort((tie, F.vday))
    vd_sorted = F.vday[order_all]
    ptr = 0
    zt = F.y == TP
    log_thr = np.log(1 / DELTA) if seq == "fixed" else np.log(J / DELTA)     # "bonferroni": each test at delta / J
    for day in range(FIRST_DAY, LAST_DAY + 1):
        today = np.flatnonzero(F.dday == day)
        if loop == "closed" and hidden.any() and len(today):
            aff = np.unique(org[hidden])
            t = today[np.isin(org[today], aff)]
            if len(t):
                p_used[t] = chain_scores(F, within_counts(F, ~hidden, t), t)
        on = status[org[today]] == 1
        c_today = on & (p_used[today, TP] <= lam_on[org[today]])
        closed[today] = c_today
        if eps > 0:
            audited[today] = c_today & (rng.random(len(today)) < eps)
        hidden[today] = c_today & ~audited[today]
        # labels visible by the start of the next day (every such incident is decided: vday > first day), seeded order
        hi = np.searchsorted(vd_sorted, day + 1, side="right")
        ev = order_all[ptr:hi]
        ptr = hi
        for i in ev:
            o = org[i]
            if closed[i]:
                if eps > 0 and rule == "betting":
                    if o not in off:
                        off[o] = OffTest(alpha, off_bets)
                    off[o].step((zt[i] / eps) if audited[i] else 0.0)
                continue
            graded_seen[o] += 1
            if status[o] != 0:
                continue
            pi = p_used[i, TP]
            for j in range(J):
                if pi <= lam[j]:
                    elig_n[o, j] += 1
                    elig_k[o, j] += zt[i]
                    if rule == "betting":
                        b = bets.get((o, j))
                        if b is None:
                            b = bets[(o, j)] = Bet(alpha, c)
                        b.step(float(zt[i]))
                        if b.logk >= log_thr:
                            crossed[o, j] = True
        # end of day: decisions for the next day
        pre = np.flatnonzero(status == 0)
        if rule == "betting" and seq == "bonferroni":
            cr = crossed[pre]
            cert = np.where(cr.any(axis=1), J - np.argmax(cr[:, ::-1], axis=1), 0)     # loosest crossed threshold
        elif rule == "betting":
            cert = np.cumprod(crossed[pre], axis=1).sum(axis=1)
        elif rule in ("peeking", "bonferroni"):
            level = DELTA if rule == "peeking" else DELTA / LOOKS
            cert = np.cumprod(exact_ok(elig_k[pre], elig_n[pre], alpha, level), axis=1).sum(axis=1)
        elif rule == "fixed":
            ready = elig_n[pre, 0] >= FIX_FACTOR * n_min(alpha, DELTA)
            cert = np.where(ready, np.cumprod(exact_ok(elig_k[pre], elig_n[pre], alpha, DELTA), axis=1).sum(axis=1), 0)
            status[pre[ready & (cert == 0)]] = 3
        else:
            cert = np.zeros(len(pre), int)
        sw = pre[cert > 0]
        status[sw] = 1
        cert_j[sw] = cert[cert > 0]
        lam_on[sw] = lam[cert[cert > 0] - 1]
        on_day[sw] = day + 1
        labels_at_on[sw] = graded_seen[sw]
        elig_at_on[sw] = elig_n[sw, 0]
        for o, t in off.items():
            if status[o] == 1 and t.crossed():
                status[o] = 2
                off_day[o] = day + 1
    recs = pd.DataFrame({"org": np.unique(F.org), "on_day": on_day, "off_day": off_day, "lam_on": lam_on,
                         "cert_j": cert_j, "labels_at_on": labels_at_on, "elig_at_on": elig_at_on,
                         "fixed_failed": status == 3})
    return {"closed": closed, "audited": audited, "p": p_used[:, TP].astype(np.float32), "orgs": recs}


def run_list():
    """(alpha, rule, eps, loop, seed, c, scores) of every run (design note section 5)."""
    runs = []
    for a in ALPHAS:
        c = C_BET[a]
        for loop in ["open", "closed"]:
            for e in EPS:
                runs.append((a, "betting", e, loop, 0, c, "open"))
            runs.append((a, "global", 0.0, loop, 0, c, "open"))
        for s in [1, 2]:
            runs.append((a, "betting", 0.0, "open", s, c, "open"))
        runs.append((a, "betting", 0.0, "open", 0, C_SENS[a], "open"))
        for r in ["peeking", "bonferroni", "fixed"]:
            runs.append((a, r, 0.0, "open", 0, c, "open"))
        runs.append((a, "betting", 0.0, "open", 0, c, "open_pastpool"))
    return runs


def run_key(a, r, e, loop, s, c, sc):
    return f"a{a}_{r}_eps{e}_{loop}_s{s}_c{c}" + ("" if sc == "open" else "_pastpool")


def simulate_main(only=None):
    """Every run of run_list(); row arrays and organization records saved per run."""
    t0 = time.time()
    RUN_DIR.mkdir(parents=True, exist_ok=True)
    D, folds = load_folds()
    opn = {"open": {F.f: np.load(OUT_DIR / f"open_fold{F.f}.npz") for F in folds}}
    if (OUT_DIR / "open_pastpool_fold0.npz").exists():
        opn["open_pastpool"] = {F.f: np.load(OUT_DIR / f"open_pastpool_fold{F.f}.npz") for F in folds}
    for F in folds:
        assert (opn["open"][F.f]["rows"] == F.rows).all()
    grids = {a: fold_grids(folds, opn["open"], a) for a in ALPHAS}
    for a, (g, gl) in grids.items():
        print("alpha", a, "grids", g, "global", gl, flush=True)
    for run in run_list():
        a, r, e, loop, s, c, sc = run
        key = run_key(*run)
        if (only and only not in key) or (RUN_DIR / f"{key}.npz").exists() or sc not in opn:
            continue
        t = time.time()
        g, gl = grids[a]
        res = [simulate(F, opn[sc][F.f]["p"].astype(float), g[F.f], a, r, e, loop, s, c, gl[F.f]) for F in folds]
        np.savez_compressed(RUN_DIR / f"{key}.npz", closed=np.concatenate([x["closed"] for x in res]),
                            audited=np.concatenate([x["audited"] for x in res]),
                            p=np.concatenate([x["p"] for x in res]))
        pd.concat([x["orgs"].assign(fold=F.f) for F, x in zip(folds, res)]).to_parquet(RUN_DIR / f"{key}.parquet")
        on = sum(x["orgs"]["on_day"].notna().sum() for x in res)
        print(key, f"{time.time() - t:.0f} s, switched on {on}", flush=True)
    (OUT_DIR / "grids.json").write_text(json.dumps({str(a): {"grids": {str(k): v for k, v in g.items()},
                                                             "global": {str(k): v for k, v in gl.items()}}
                                                    for a, (g, gl) in grids.items()}, indent=1), encoding="utf-8")
    print("done", round(time.time() - t0), "s")


# ---------------------------------------------------------------- readouts


def org_boot(cols, n_boot=N_BOOT, seed=0):
    """Poisson org-cluster bootstrap weights (n_boot, n_orgs) applied to per-org columns: returns weighted sums."""
    rng = np.random.default_rng(seed)
    w = rng.poisson(1.0, size=(n_boot, len(cols[0]))).astype(float)
    return [w @ np.asarray(c, float) for c in cols]


def ratio_ci(num, den):
    if np.sum(den) == 0:
        return None
    a, b = org_boot([num, den])
    return [round(float(x), 5) for x in np.percentile(a / np.maximum(b, 1), [2.5, 97.5])]


def exact_lo(k, n):
    return np.where((n > 0) & (k > 0), beta_dist.ppf(0.025, np.maximum(k, 1), np.maximum(n - k + 1, 1)), 0.0)


class Rows:
    """Row table of all folds (in the saved run order) with fold, organization, label, day and detector set."""

    def __init__(self, folds):
        self.df = pd.DataFrame({"fold": np.concatenate([np.full(len(F.rows), F.f) for F in folds]),
                                "org": np.concatenate([F.org for F in folds]),
                                "y": np.concatenate([F.y for F in folds]),
                                "dday": np.concatenate([F.dday for F in folds]),
                                "vday": np.concatenate([F.vday for F in folds]),
                                "sig": np.concatenate([F.sig for F in folds]),
                                "multi": np.concatenate([F.multi for F in folds])})
        self.df["tp"] = self.df["y"] == TP
        self.size = self.df.groupby("org").size()


def org_table(R, run, recs, eps):
    """Per-organization readouts of one run."""
    df = R.df.assign(closed=run["closed"], audited=run["audited"], p=run["p"])
    rec = recs.set_index("org")
    df["on_day"] = df["org"].map(rec["on_day"])
    df["lam_on"] = df["org"].map(rec["lam_on"])
    df["after"] = df["dday"] >= df["on_day"]
    df["tpc"] = df["closed"] & df["tp"]
    df["hidden"] = df["closed"] & ~df["audited"]
    df["tp_hidden"] = df["hidden"] & df["tp"]
    df["multi_closed"] = df["closed"] & df["multi"]
    # pre-switch certified sequence: graded would-be-closed incidents at the switch-on threshold, label visible by the
    # switch-on day (cause readouts)
    df["pre_seq"] = (df["vday"] <= df["on_day"]) & (df["p"] <= df["lam_on"]) & ~df["closed"]
    g = df.groupby("org")
    t = g[["closed", "tpc", "audited", "hidden", "tp_hidden", "multi_closed", "after", "pre_seq"]].sum()
    t["n"] = R.size
    t = t.join(rec)
    t["on"] = t["on_day"].notna()
    t["risk"] = np.where(t["closed"] > 0, t["tpc"] / t["closed"].clip(lower=1), np.nan)
    t["audit_ceiling"] = eps * t["closed"] * t["risk"].fillna(0)
    pre = df[df["pre_seq"]]
    top = pre.groupby(["org", "sig"]).size().groupby("org").max()
    t["pre_top_sig_share"] = (top / t["pre_seq"].replace(0, np.nan)).reindex(t.index)
    seen = set(zip(pre["org"], pre["sig"]))
    post = df[df["closed"]].copy()
    post["sig_seen"] = [(o, s) in seen for o, s in zip(post["org"], post["sig"])]
    for flag, name in [(True, "seen"), (False, "unseen")]:
        q = post[post["sig_seen"] == flag].groupby("org")
        t[f"closed_{name}"] = q.size().reindex(t.index).fillna(0)
        t[f"tpc_{name}"] = q["tp"].sum().reindex(t.index).fillna(0)
    return t.reset_index()


def band_summary(t, alpha):
    out = {}
    for lo, hi in BANDS:
        b = t[(t["n"] >= lo) & (t["n"] < hi)]
        key = f"n {lo}+" if hi == 10 ** 9 else f"n {lo}-{hi - 1}"
        on = b[b["on"]]
        lo_b = exact_lo(on["tpc"].to_numpy(), on["closed"].to_numpy())
        out[key] = {
            "orgs": int(len(b)), "incidents": int(b["n"].sum()), "switched_on": int(len(on)),
            "share_on": round(len(on) / max(len(b), 1), 4),
            "labels_to_on_median": float(on["labels_at_on"].median()) if len(on) else None,
            "labels_to_on_q25_q75": [float(on["labels_at_on"].quantile(q)) for q in (0.25, 0.75)] if len(on) else None,
            "day_on_median": float(on["on_day"].median()) if len(on) else None,
            "cert_j_counts": {str(int(k)): int(v) for k, v in on["cert_j"].value_counts().sort_index().items()},
            "closed": int(b["closed"].sum()), "closed_share_all": round(b["closed"].sum() / max(b["n"].sum(), 1), 4),
            "closed_share_after_on": round(on["closed"].sum() / max(on["after"].sum(), 1), 4) if len(on) else None,
            "tp_closed": int(b["tpc"].sum()),
            "risk_pooled": round(b["tpc"].sum() / b["closed"].sum(), 5) if b["closed"].sum() else None,
            "risk_org_ci": ratio_ci(b["tpc"].to_numpy(), b["closed"].to_numpy()),
            "orgs_closing": int((b["closed"] > 0).sum()),
            "orgs_over_alpha": int((on["risk"] > alpha).sum()),
            "orgs_sig_over_alpha": int((lo_b > alpha).sum()),
            "switched_off": int(b["off_day"].notna().sum()), "audits": int(b["audited"].sum()),
            "never_graded_share": round(b["hidden"].sum() / max(b["n"].sum(), 1), 4),
            "tp_closed_never_audited": int(b["tp_hidden"].sum()),
            "audit_ceiling_median": float(on["audit_ceiling"].median()) if len(on) else None,
            "audit_ceiling_share_ge1": round(float((on["audit_ceiling"] >= 1).mean()), 4) if len(on) else None,
            "multi_share_closed": round(b["multi_closed"].sum() / max(b["closed"].sum(), 1), 4),
            "pre_top_sig_share_median": float(on["pre_top_sig_share"].median()) if len(on) else None,
            "risk_closed_seen_sig": round(on["tpc_seen"].sum() / max(on["closed_seen"].sum(), 1), 5) if len(on) else None,
            "risk_closed_unseen_sig": round(on["tpc_unseen"].sum() / max(on["closed_unseen"].sum(), 1), 5)
            if len(on) and on["closed_unseen"].sum() else None,
            "closed_unseen_share": round(on["closed_unseen"].sum() / max(on["closed"].sum(), 1), 4) if len(on) else None,
        }
    return out


def matched(R, base_run, base_recs, other_run, alpha):
    """Other policy read on the base (betting) policy's switched-on organizations and post-switch days."""
    df = R.df
    on_day = df["org"].map(base_recs.set_index("org")["on_day"]).to_numpy()
    m = df["dday"].to_numpy() >= on_day                       # NaN -> False
    sub = pd.DataFrame({"org": df["org"].to_numpy()[m], "tp": df["tp"].to_numpy()[m],
                        "cb": base_run["closed"][m], "co": other_run["closed"][m]})
    sub["tb"], sub["to"] = sub["cb"] & sub["tp"], sub["co"] & sub["tp"]
    per = sub.groupby("org")[["cb", "co", "tb", "to"]].sum().assign(n=sub.groupby("org").size())
    cb, co, tb, to, n = (per[c].to_numpy(float) for c in ["cb", "co", "tb", "to", "n"])
    bcb, bco, btb, bto, bn = org_boot([cb, co, tb, to, n])
    rb, ro = btb / np.maximum(bcb, 1), bto / np.maximum(bco, 1)
    return {"orgs": int(len(per)), "incidents": int(n.sum()),
            "base_closed_share": round(cb.sum() / n.sum(), 4), "other_closed_share": round(co.sum() / n.sum(), 4),
            "base_risk": round(tb.sum() / max(cb.sum(), 1), 5), "other_risk": round(to.sum() / max(co.sum(), 1), 5),
            "base_risk_ci": [round(float(x), 5) for x in np.percentile(rb, [2.5, 97.5])],
            "other_risk_ci": [round(float(x), 5) for x in np.percentile(ro, [2.5, 97.5])],
            "risk_diff_other_minus_base": [round(float(to.sum() / max(co.sum(), 1) - tb.sum() / max(cb.sum(), 1)), 5)]
            + [round(float(x), 5) for x in np.percentile(ro - rb, [2.5, 97.5])],
            "closed_share_diff": [round(float((co.sum() - cb.sum()) / n.sum()), 4)]
            + [round(float(x), 4) for x in np.percentile((bco - bcb) / np.maximum(bn, 1), [2.5, 97.5])],
            "orgs_over_alpha_other": int(((per["to"] / per["co"].clip(lower=1)) > alpha).sum()),
            "orgs_over_alpha_base": int(((per["tb"] / per["cb"].clip(lower=1)) > alpha).sum())}


def proxy_power(R, p_open, grids, t_base, alpha):
    """Power readout: whole-window TP share among would-be-closed incidents per lambda_j (open loop); share of the
    organizations under alpha by this proxy (at lambda_1) that switch on, >= 300 band."""
    df = R.df.assign(p=p_open)
    lam = df["fold"].map({f: g for f, g in grids.items()})
    out = {}
    for j in range(len(F_GRID)):
        lj = np.array([g[j] if len(g) > j else np.nan for g in lam])
        wb = df["p"].to_numpy() <= lj
        per = pd.DataFrame({"org": df["org"], "wb": wb, "wbt": wb & df["tp"].to_numpy()}).groupby("org").sum()
        per["n"] = R.size
        per = per[per["n"] >= BIG]
        per["rate"] = per["wbt"] / per["wb"].replace(0, np.nan)
        safe = per.index[per["rate"] <= alpha]
        on = t_base.set_index("org")["on"]
        out[f"lambda_{j + 1}"] = {"orgs_300": int(len(per)), "proxy_safe": int(len(safe)),
                                  "proxy_safe_switched_on": int(on.reindex(safe).fillna(False).sum()),
                                  "median_wb_share": round(float((per["wb"] / per["n"]).median()), 4)}
    return out


def load_run(key):
    z = np.load(RUN_DIR / f"{key}.npz")
    return {k: z[k] for k in ["closed", "audited", "p"]}, pd.read_parquet(RUN_DIR / f"{key}.parquet")


def readout_main():
    t0 = time.time()
    D, folds = load_folds()
    R = Rows(folds)
    p_open = np.concatenate([np.load(OUT_DIR / f"open_fold{F.f}.npz")["p"][:, TP] for F in folds])
    g = json.loads((OUT_DIR / "grids.json").read_text(encoding="utf-8"))
    out = {"design": "docs/stage4_lifecycle_design.md", "alphas": ALPHAS, "delta": DELTA, "f_grid": F_GRID,
           "c_bet": {str(k): v for k, v in C_BET.items()}, "off_bets": OFF_BETS, "grids": g, "runs": {},
           "matched": {}, "loop_diff": {}, "cost_of_validity": {}, "power": {}, "seeds": {}, "pastpool": {}}
    tables = {}
    for run in run_list():
        key = run_key(*run)
        if not (RUN_DIR / f"{key}.npz").exists():
            continue
        r, recs = load_run(key)
        t = org_table(R, r, recs, run[2])
        tables[key] = (run, r, recs, t)
        out["runs"][key] = band_summary(t, run[0])
    for a in ALPHAS:
        c = C_BET[a]
        base = run_key(a, "betting", 0.0, "open", 0, c, "open")
        if base not in tables:
            continue
        _, rb, recb, tb = tables[base]
        grids = {int(k): v for k, v in g[str(a)]["grids"].items()}
        out["power"][str(a)] = proxy_power(R, p_open, grids, tb, a)
        out["matched"][str(a)] = {}
        for k2, (run2, r2, rec2, t2) in tables.items():
            if run2[0] == a and k2 != base and run2[6] == "open":
                out["matched"][str(a)][k2] = matched(R, rb, recb, r2, a)
        out["loop_diff"][str(a)] = {}
        for e in EPS + ["global"]:
            ko = run_key(a, "betting" if e != "global" else "global", 0.0 if e == "global" else e, "open", 0, c, "open")
            kc = ko.replace("_open_", "_closed_")
            if ko in tables and kc in tables:
                to_, tc_ = tables[ko][3], tables[kc][3]
                bo = to_[to_["n"] >= BIG]
                bc = tc_[tc_["n"] >= BIG]
                out["loop_diff"][str(a)][str(e)] = {
                    "closed_share_open": round(bo["closed"].sum() / bo["n"].sum(), 4),
                    "closed_share_closed": round(bc["closed"].sum() / bc["n"].sum(), 4),
                    "risk_open": round(bo["tpc"].sum() / max(bo["closed"].sum(), 1), 5),
                    "risk_closed": round(bc["tpc"].sum() / max(bc["closed"].sum(), 1), 5),
                    "labels_in_memory_open": int((bo["n"] - bo["hidden"]).sum()),
                    "labels_in_memory_closed": int((bc["n"] - bc["hidden"]).sum()),
                    "same_switch_on": bool((tables[ko][2]["on_day"].fillna(-99).to_numpy()
                                            == tables[kc][2]["on_day"].fillna(-99).to_numpy()).all())}
        out["cost_of_validity"][str(a)] = {}
        for rname in ["bonferroni", "fixed", "peeking"]:
            k2 = run_key(a, rname, 0.0, "open", 0, c, "open")
            if k2 in tables:
                t2 = tables[k2][3].set_index("org")
                both = tb.set_index("org")
                both = both[(both["n"] >= BIG) & both["on"] & t2["on"].reindex(both.index).fillna(False).astype(bool)]
                lb, lo = both["labels_at_on"], t2["labels_at_on"].reindex(both.index)
                out["cost_of_validity"][str(a)][rname] = {
                    "orgs_both": int(len(both)), "betting_median": float(lb.median()) if len(both) else None,
                    "other_median": float(lo.median()) if len(both) else None,
                    "median_diff_other_minus_betting": float((lo - lb).median()) if len(both) else None,
                    "betting_fewer_share": round(float((lb < lo).mean()), 4) if len(both) else None}
        out["seeds"][str(a)] = {}
        for s in [0, 1, 2]:
            ks = run_key(a, "betting", 0.0, "open", s, c, "open")
            if ks in tables:
                out["seeds"][str(a)][str(s)] = {k: out["runs"][ks][f"n {BIG}+"][k]
                                                for k in ["share_on", "labels_to_on_median", "risk_pooled"]}
        kp = run_key(a, "betting", 0.0, "open", 0, c, "open_pastpool")
        if kp in tables:
            out["pastpool"][str(a)] = {k: [out["runs"][base][f"n {BIG}+"][k], out["runs"][kp][f"n {BIG}+"][k]]
                                       for k in ["share_on", "labels_to_on_median", "risk_pooled", "risk_org_ci"]}
    semi = RESULTS_DIR / "lifecycle_semisynthetic.json"
    if semi.exists():
        out["semisynthetic"] = json.loads(semi.read_text(encoding="utf-8"))
    out["seconds"] = round(time.time() - t0, 1)
    (RESULTS_DIR / "lifecycle.json").write_text(json.dumps(out, indent=1, default=float), encoding="utf-8")
    pd.concat([t.assign(run=k) for k, (_, _, _, t) in tables.items()]).to_parquet(OUT_DIR / "org_tables.parquet")
    for k, v in out["runs"].items():
        b = v[f"n {BIG}+"]
        print(k, b["share_on"], b["labels_to_on_median"], b["risk_pooled"], b["risk_org_ci"], b["switched_off"])
    print("done", out["seconds"], "s")


# ---------------------------------------------------------------- synthetic and semi-synthetic checks


def synthetic_main(n_streams=10000, looks=20, seed=0):
    """Share of Bernoulli(r) streams that ever switch on: betting (aGRAPA, c = 0.9) vs daily peeking (exact binomial
    re-run at every look), looks of 25-200 observations; single threshold, delta = 0.1. Data-free."""
    rng = np.random.default_rng(seed)
    out = {"n_streams": n_streams, "looks": looks, "delta": DELTA, "c": 0.9, "alpha": {}}
    for a in ALPHAS:
        out["alpha"][str(a)] = {}
        for f in [0, 0.25, 0.5, 1.0, 1.5]:
            r = f * a
            sizes = rng.integers(25, 201, size=looks)
            T = int(sizes.sum())
            x = (rng.random((n_streams, T)) < r).astype(float)
            n, mu, ss = np.ones(n_streams), np.full(n_streams, a / 2), np.full(n_streams, (a / 2) * (1 - a / 2))
            logk = np.zeros(n_streams)
            first_b = np.full(n_streams, np.nan)
            for t in range(T):
                bet_vec(x[:, t], a, 0.9, n, mu, ss, logk)
                new = (logk >= np.log(1 / DELTA)) & np.isnan(first_b)
                first_b[new] = t + 1
            look_end = np.cumsum(sizes)
            cs = np.cumsum(x, axis=1)[:, look_end - 1]
            pv = binom.cdf(cs, look_end[None, :], a)
            out["alpha"][str(a)][str(f)] = {"r": r, "betting_ever": round(float((~np.isnan(first_b)).mean()), 4),
                                            "peeking_ever": round(float((pv <= DELTA).any(axis=1).mean()), 4),
                                            "single_test_at_end": round(float((pv[:, -1] <= DELTA).mean()), 4),
                                            "betting_median_n": float(np.nanmedian(first_b)) if (~np.isnan(first_b)).any() else None,
                                            "T": T}
            print(a, f, out["alpha"][str(a)][str(f)], flush=True)
    (RESULTS_DIR / "lifecycle_synthetic.json").write_text(json.dumps(out, indent=1), encoding="utf-8")


def semisynthetic_main(seed=0):
    """Real look schedules: per organization with >= 300 incidents, the daily cumulative number of would-be-closed
    labels at lambda_1 (open-loop scores, label visible by the day-end look), at most SEMI_CAP; grades simulated as
    Bern(r), r = alpha and 1.5 alpha (null true), SEMI_REPS repetitions. Ever switch-on of betting (c of the design),
    daily peeking and Bonferroni-daily."""
    D, folds = load_folds()
    R = Rows(folds)
    p_open = np.concatenate([np.load(OUT_DIR / f"open_fold{F.f}.npz")["p"][:, TP] for F in folds])
    opn = {F.f: np.load(OUT_DIR / f"open_fold{F.f}.npz") for F in folds}
    rng = np.random.default_rng(seed)
    out = {"reps": SEMI_REPS, "cap": SEMI_CAP, "alpha": {}}
    for a in ALPHAS:
        grids, _ = fold_grids(folds, opn, a)
        lam1 = R.df["fold"].map({f: g[0] for f, g in grids.items()}).to_numpy()
        df = R.df.assign(wb=p_open <= lam1)
        df = df[df["wb"] & (df["org"].map(R.size) >= BIG)]
        look = np.clip(df["vday"].to_numpy() - 1, FIRST_DAY, LAST_DAY + 1)   # day-end look at which the label counts
        cnt = pd.crosstab(df["org"], look).reindex(columns=range(FIRST_DAY, LAST_DAY + 2), fill_value=0)
        cum = np.minimum(cnt.to_numpy().cumsum(axis=1)[:, :LOOKS], SEMI_CAP)   # labels visible by each day-end look
        L = cum[:, -1]
        keep = L > 0
        cum, L = cum[keep], L[keep]
        out["alpha"][str(a)] = {"orgs": int(len(L)), "labels_median": float(np.median(L))}
        for f in [1.0, 1.5]:
            r = f * a
            hits = {"betting": 0, "peeking": 0, "bonferroni": 0}
            for _ in range(SEMI_REPS):
                S, T = len(L), int(L.max())
                n, mu = np.ones(S), np.full(S, a / 2)
                ss, logk = np.full(S, (a / 2) * (1 - a / 2)), np.zeros(S)
                crossed = np.zeros(S, bool)
                k = np.zeros(S)
                kc = np.zeros((S, LOOKS))
                for t in range(T):
                    live = t < L
                    x = (rng.random(S) < r).astype(float)
                    x[~live] = a                                             # neutral after the stream ends
                    bet_vec(x, a, C_BET[a], n, mu, ss, logk)
                    crossed |= live & (logk >= np.log(1 / DELTA))
                    k += np.where(live, x, 0)
                    kc[cum == t + 1] = np.broadcast_to(k[:, None], kc.shape)[cum == t + 1]
                kc[cum == 0] = 0
                pv = np.where(cum > 0, binom.cdf(kc, np.maximum(cum, 1), a), 1.0)
                hits["betting"] += int(crossed.sum())
                hits["peeking"] += int((pv <= DELTA).any(axis=1).sum())
                hits["bonferroni"] += int((pv <= DELTA / LOOKS).any(axis=1).sum())
            tot = SEMI_REPS * len(L)
            out["alpha"][str(a)][str(f)] = {m: round(h / tot, 4) for m, h in hits.items()}
            out["alpha"][str(a)][str(f)]["mc_se_at_0.1"] = round(float(np.sqrt(0.09 / tot)), 4)
            print(a, f, out["alpha"][str(a)][str(f)], flush=True)
    (RESULTS_DIR / "lifecycle_semisynthetic.json").write_text(json.dumps(out, indent=1), encoding="utf-8")


# ---------------------------------------------------------------- post hoc (after the claim check; not in the design)


def posthoc_main():
    """Post-hoc readouts asked for by the claim check (results/lifecycle_posthoc.json; they do not change
    results/lifecycle.json): (a) who switches on, (b) the profile of the organization carrying most closed TPs,
    (c) TP loss after switch-on, (d) a switch-off arm with small constant bets, (e) the closed-loop mechanism."""
    t0 = time.time()
    D, folds = load_folds()
    R = Rows(folds)
    df = R.df
    opn = {F.f: np.load(OUT_DIR / f"open_fold{F.f}.npz") for F in folds}
    out = {"note": "post hoc, after the observer claim check of the lifecycle results; not part of the design note"}
    tp_org = df.groupby("org")["tp"].mean()
    for a in ALPHAS:
        c = C_BET[a]
        A = out[str(a)] = {}
        r, recs = load_run(run_key(a, "betting", 0.0, "open", 0, c, "open"))
        on_day = recs.set_index("org")["on_day"]
        big = R.size.index[R.size >= BIG]
        is_on = on_day.reindex(big).notna().to_numpy()
        # (a) who switches on: whole-window TP share (all incidents), >= 300 band
        A["who_switches_on"] = {}
        for g, ix in [("switched_on", big[is_on]), ("not_switched_on", big[~is_on])]:
            A["who_switches_on"][g] = {"orgs": int(len(ix)), "tp_share_median": round(float(tp_org[ix].median()), 5),
                                       "tp_share_q25_q75": [round(float(tp_org[ix].quantile(q)), 5) for q in (0.25, 0.75)],
                                       "tp_share_pooled": round(float(df.loc[df["org"].isin(ix), "tp"].mean()), 5)}
        # (c) TP loss after switch-on
        x = df.assign(closed=r["closed"], on_day=df["org"].map(on_day))
        post = x[x["dday"] >= x["on_day"]]
        ctp = int((post["closed"] & post["tp"]).sum())
        A["tp_loss_after_switch_on"] = {"post_switch_incidents": int(len(post)), "post_switch_tps": int(post["tp"].sum()),
                                        "closed_tps": ctp, "tp_loss_share": round(ctp / max(int(post["tp"].sum()), 1), 4)}
        # (b) the organization with the most closed TPs
        ct = x[x["closed"] & x["tp"]].groupby("org").size().sort_values(ascending=False)
        if len(ct):
            o = ct.index[0]
            xo = x[x["org"] == o]
            od = float(on_day.loc[o])
            pre = xo[xo["dday"] < od]
            sig_tp = xo[xo["closed"] & xo["tp"]].groupby("sig").size().sort_values(ascending=False).head(5)
            A["worst_org"] = {
                "org": int(o), "incidents": int(len(xo)), "closed": int(xo["closed"].sum()), "closed_tps": int(ct.iloc[0]),
                "share_of_all_closed_tps": round(float(ct.iloc[0] / ct.sum()), 4), "on_day": od,
                "daily": [{"day": int(d), "n": int(len(g)), "tp": int(g["tp"].sum()), "closed": int(g["closed"].sum()),
                           "closed_tp": int((g["closed"] & g["tp"]).sum())} for d, g in xo.groupby("dday")],
                "top_closed_tp_detector_sets": [
                    {"sig": int(sg), "closed_tps": int(k), "pre_switch_incidents": int((pre["sig"] == sg).sum()),
                     "pre_switch_tps": int(pre.loc[pre["sig"] == sg, "tp"].sum()),
                     "first_tp_day": int(xo.loc[(xo["sig"] == sg) & xo["tp"], "dday"].min())}
                    for sg, k in sig_tp.items()]}
        # (e) closed-loop mechanism (eps 0): does an incident closed only in the closed loop follow a TP of the same
        # (org, detector set) whose label was visible in the open loop but hidden (closed, unaudited) in the closed loop?
        rc, _ = load_run(run_key(a, "betting", 0.0, "closed", 0, c, "open"))
        y = df.assign(co=r["closed"], cc=rc["closed"], hid=rc["closed"] & ~rc["audited"])
        y["key"] = codes(y["org"].to_numpy(), y["sig"].to_numpy())
        first_hidden = y["key"].map(y[y["hid"] & y["tp"]].groupby("key")["vday"].min())
        y["after_hidden_tp"] = first_hidden.notna() & (first_hidden <= y["dday"])
        groups = {"closed_only_in_closed_loop": y["cc"] & ~y["co"], "closed_in_both": y["cc"] & y["co"],
                  "closed_only_in_open_loop": y["co"] & ~y["cc"]}
        A["closed_loop_mechanism"] = {
            k: {"incidents": int(m.sum()), "tps": int((m & y["tp"]).sum()),
                "after_a_hidden_tp_same_key": round(float(y.loc[m, "after_hidden_tp"].mean()), 4) if m.any() else None,
                "tps_after_a_hidden_tp_same_key": int((m & y["tp"] & y["after_hidden_tp"]).sum())}
            for k, m in groups.items()}
        # (d) small-bet switch-off arm, closed loop, eps 1% / 5%
        grids, glob = fold_grids(folds, opn, a)
        A["small_bet_switch_off"] = {}
        for e in [0.01, 0.05]:
            t = time.time()
            res = [simulate(F, opn[F.f]["p"].astype(float), grids[F.f], a, "betting", e, "closed", 0, c, glob[F.f],
                            off_bets=OFF_BETS_SMALL) for F in folds]
            run = {k: np.concatenate([v[k] for v in res]) for k in ["closed", "audited", "p"]}
            tab = org_table(R, run, pd.concat([v["orgs"] for v in res]), e).set_index("org")
            rd, recd = load_run(run_key(a, "betting", e, "closed", 0, c, "open"))
            tab_d = org_table(R, rd, recd, e).set_index("org")
            offs = tab[tab["off_day"].notna()]
            A["small_bet_switch_off"][str(e)] = {
                "bets": OFF_BETS_SMALL, "switched_off": int(len(offs)),
                "orgs": [{"org": int(o), "on_day": float(v["on_day"]), "off_day": float(v["off_day"]),
                          "closed_designed": int(tab_d.loc[o, "closed"]), "closed_small": int(v["closed"]),
                          "risk_designed": round(float(tab_d.loc[o, "risk"]), 4) if tab_d.loc[o, "closed"] else None,
                          "risk_small": round(float(v["risk"]), 4) if v["closed"] else None,
                          "closed_tps_designed": int(tab_d.loc[o, "tpc"]), "closed_tps_small": int(v["tpc"])}
                         for o, v in offs.iterrows()],
                "switched_off_orgs_with_designed_risk_le_alpha": int(sum(
                    (tab_d.loc[o, "risk"] <= a) for o in offs.index if tab_d.loc[o, "closed"])),
                "risk_pooled_designed": round(float(tab_d["tpc"].sum() / max(tab_d["closed"].sum(), 1)), 5),
                "risk_pooled_small": round(float(tab["tpc"].sum() / max(tab["closed"].sum(), 1)), 5),
                "risk_org_ci_small": ratio_ci(tab["tpc"].to_numpy(), tab["closed"].to_numpy()),
                "closed_tps_designed": int(tab_d["tpc"].sum()), "closed_tps_small": int(tab["tpc"].sum()),
                "closed_designed": int(tab_d["closed"].sum()), "closed_small": int(tab["closed"].sum())}
            print(a, e, "small bets: switched off", len(offs), f"{time.time() - t:.0f} s", flush=True)
    out["seconds"] = round(time.time() - t0, 1)
    (RESULTS_DIR / "lifecycle_posthoc.json").write_text(json.dumps(out, indent=1, default=float), encoding="utf-8")
    print(json.dumps(out, indent=1, default=float))


# ---------------------------------------------------------------- iteration 2: laws (data-free)

LAW_R = [round(0.1 * i, 1) for i in range(10)]      # r / alpha
MON_R = {"2alpha": None, "5alpha": None, "0.2": 0.2, "0.5": 0.5}
MON_EPS = [0.01, 0.05, 0.2]
GRID_RATIO = 3.0


def switch_on_law(alpha, c, n_streams=4000, cap=20000, seed=0):
    """Labels until the betting test switches on, for Bernoulli(r) would-be-closed labels: quartiles of the first
    crossing and the share of streams crossing within `cap` labels, r / alpha in LAW_R."""
    rng = np.random.default_rng(seed)
    out = {}
    for f in LAW_R:
        r = f * alpha
        n, mu = np.ones(n_streams), np.full(n_streams, alpha / 2)
        ss, logk = np.full(n_streams, (alpha / 2) * (1 - alpha / 2)), np.zeros(n_streams)
        first = np.full(n_streams, np.nan)
        for t in range(cap):
            live = np.isnan(first)
            if not live.any():
                break
            x = (rng.random(n_streams) < r).astype(float)
            bet_vec(x, alpha, c, n, mu, ss, logk)
            new = live & (logk >= np.log(1 / DELTA))
            first[new] = t + 1
        ok = ~np.isnan(first)
        q = np.percentile(np.where(ok, first, np.inf), [25, 50, 75], method="higher")   # not crossed = infinity
        out[str(f)] = {"r": r, "crossed_share": round(float(ok.mean()), 4),
                       "labels_q25_q50_q75": [None if np.isinf(v) else float(v) for v in q],
                       "cap": cap}
    out["zero_tp_closed_form"] = float(np.ceil(np.log(1 / DELTA) / np.log1p(c * alpha / (1 - alpha))))
    return out


def off_growth(g, r, eps, alpha):
    """Expected log-growth per closed incident of the switch-off wealth with a constant bet g (IPW, W = A Z / eps)."""
    return eps * r * np.log1p(g * (1 / eps - alpha)) + (1 - eps * r) * np.log1p(-g * alpha)


def monitoring_law(alpha):
    """Per (burst TP share r', eps): the best constant bet g*, its growth, closed incidents to reach log(1/delta)
    alone; then the geometric bet grid covering every g* within a factor GRID_RATIO ** 0.5, and the closed incidents
    the grid's mixture needs (the best component must reach K / delta)."""
    gs = np.exp(np.linspace(np.log(1e-4), np.log(0.999 / alpha), 4000))
    cells = {}
    for name, r in MON_R.items():
        r = {"2alpha": 2 * alpha, "5alpha": 5 * alpha}.get(name, r)
        for eps in MON_EPS:
            gr = off_growth(gs, r, eps, alpha)
            k = int(np.argmax(gr))
            cells[(name, eps)] = {"r": r, "eps": eps, "g_opt": float(gs[k]), "growth_opt": float(gr[k]),
                                  "n_opt": float(np.log(1 / DELTA) / gr[k]) if gr[k] > 0 else None}
    lo = min(v["g_opt"] for v in cells.values())
    hi = max(v["g_opt"] for v in cells.values())
    m = int(np.ceil(np.log(hi / lo) / np.log(GRID_RATIO))) + 1
    grid = [float(lo * GRID_RATIO ** i) for i in range(m)]
    grid = [g for g in grid if g * alpha < 1]
    K = len(grid)
    for v in cells.values():
        gr = np.array([off_growth(g, v["r"], v["eps"], alpha) for g in grid])
        best = float(gr.max())
        v["n_grid"] = float(np.log(K / DELTA) / best) if best > 0 else None
        v["n_designed_grid"] = (lambda b: float(np.log(len(OFF_BETS) / DELTA) / b) if b > 0 else None)(
            max(off_growth(g, v["r"], v["eps"], alpha) for g in OFF_BETS if g * alpha < 1))
    null = max(off_growth(g, alpha, e, alpha) for g in grid for e in MON_EPS)
    return {"grid": grid, "grid_ratio": GRID_RATIO, "max_growth_at_null_r_equals_alpha": float(null),
            "cells": {f"r {n} eps {e}": v for (n, e), v in cells.items()}}


def law_main():
    t0 = time.time()
    out = {"note": "iteration 2, data-free; the switch-off bet grid of iteration 2 is fixed here before any data run",
           "switch_on": {}, "monitoring": {}}
    for a in ALPHAS:
        out["switch_on"][str(a)] = switch_on_law(a, C_BET[a])
        out["monitoring"][str(a)] = monitoring_law(a)
        print(a, json.dumps(out["switch_on"][str(a)]), flush=True)
        print(a, "grid", [round(g, 4) for g in out["monitoring"][str(a)]["grid"]], flush=True)
        for k, v in out["monitoring"][str(a)]["cells"].items():
            print("  ", k, {x: (round(y, 4) if isinstance(y, float) else y) for x, y in v.items()}, flush=True)
    out["seconds"] = round(time.time() - t0, 1)
    (RESULTS_DIR / "lifecycle_law.json").write_text(json.dumps(out, indent=1), encoding="utf-8")


# ---------------------------------------------------------------- iteration 2: switch-on forecast and projection

FORECAST_DAYS = 3
HORIZON = 365
FORECAST_SIMS = 400


def sim_switch_on_days(rate, r_draws, alpha, c, horizon, rng, cap=20000):
    """Day (1-based, after the start) at which the betting test on Bernoulli(r) would-be-closed labels arriving as
    Poisson(rate) per day first crosses 1 / delta; inf if not within `horizon` days. r_draws: (S,) TP shares.
    Simulated in labels (first crossing label L), then mapped to days through cumulative Poisson arrivals."""
    S = len(r_draws)
    counts = np.cumsum(rng.poisson(rate, size=(horizon, S)), axis=0)
    total = int(min(counts[-1].max(), cap))
    n, mu = np.ones(S), np.full(S, alpha / 2)
    ss, logk = np.full(S, (alpha / 2) * (1 - alpha / 2)), np.zeros(S)
    first = np.full(S, np.inf)
    for t in range(total):
        live = np.isinf(first)
        if not live.any():
            break
        x = (rng.random(S) < r_draws).astype(float)
        bet_vec(x, alpha, c, n, mu, ss, logk)
        first[live & (logk >= np.log(1 / DELTA))] = t + 1
    day = np.full(S, np.inf)
    ok = np.isfinite(first)
    for s_ in np.flatnonzero(ok):
        k = int(np.searchsorted(counts[:, s_], first[s_]))
        if k < horizon:
            day[s_] = k + 1
    return day


def org_streams(R, p_tp, grids):
    """Per organization (>= BIG incidents): first active day, window days, would-be-closed labels at lambda_1 with
    their label day and grade."""
    df = R.df.assign(p=p_tp)
    lam1 = df["fold"].map({f: g[0] for f, g in grids.items()}).to_numpy()
    df["wb"] = df["p"].to_numpy() <= lam1
    big = R.size.index[R.size >= BIG]
    df = df[df["org"].isin(big)]
    start = df.groupby("org")["dday"].min().clip(lower=0)
    return df, start


def forecast_main(seed=0):
    """Forecast of the switch-on day from an organization's first FORECAST_DAYS active days, its coverage on the
    organizations that switch on later than that, projections under stationarity, and a stationarity check."""
    from scipy.stats import beta as B, fisher_exact, poisson
    t0 = time.time()
    rng = np.random.default_rng(seed)
    D, folds = load_folds()
    R = Rows(folds)
    p_open = np.concatenate([np.load(OUT_DIR / f"open_fold{F.f}.npz")["p"][:, TP] for F in folds])
    g = json.loads((OUT_DIR / "grids.json").read_text(encoding="utf-8"))
    out = {"forecast_days": FORECAST_DAYS, "horizon": HORIZON, "sims": FORECAST_SIMS, "alpha": {}}
    for a in ALPHAS:
        c = C_BET[a]
        grids = {int(k): v for k, v in g[str(a)]["grids"].items()}
        _, recs = load_run(run_key(a, "betting", 0.0, "open", 0, c, "open"))
        on_day = recs.set_index("org")["on_day"]
        df, start = org_streams(R, p_open, grids)
        rows = []
        for o, x in df.groupby("org"):
            s0 = int(start[o])
            span = LAST_DAY + 1 - s0                                   # days of the organization in the window
            wb = x[x["wb"]]
            # early data: labels visible by the start of day s0 + FORECAST_DAYS
            early = wb[wb["vday"] <= s0 + FORECAST_DAYS]
            n_e, k_e = len(early), int(early["tp"].sum())
            rate_e = len(wb[wb["dday"] < s0 + FORECAST_DAYS]) / FORECAST_DAYS
            # second forecast (added after the first failed: the would-be-closed rate ramps up after onboarding, own
            # memory lowers p_TP): the rate of the last early day
            rate_last = len(wb[wb["dday"] == s0 + FORECAST_DAYS - 1])
            n_w, k_w = len(wb), int(wb["tp"].sum())
            rate_w = n_w / max(span, 1)
            obs = on_day.get(o, np.nan)
            obs_rel = obs - s0 if not np.isnan(obs) else np.nan
            rec = {"org": int(o), "n": int(R.size[o]), "start": s0, "span": span, "n_wb": n_w, "k_wb": k_w,
                   "rate_wb": rate_w, "n_early": n_e, "k_early": k_e, "rate_early": rate_e, "on_rel": obs_rel}
            # forecast from the early data (Jeffreys posterior for r, Poisson arrivals at the early rate)
            if rate_e > 0:
                r_draws = B.rvs(k_e + 0.5, n_e - k_e + 0.5, size=FORECAST_SIMS, random_state=rng) if n_e else \
                    B.rvs(0.5, 0.5, size=FORECAST_SIMS, random_state=rng)
                d = sim_switch_on_days(rate_e, r_draws, a, c, HORIZON, rng)
                rec.update(fc_q10=float(np.quantile(d, 0.1, method="higher")), fc_q50=float(np.quantile(d, 0.5, method="higher")),
                           fc_q90=float(np.quantile(d, 0.9, method="higher")), fc_reach=float(np.isfinite(d).mean()))
                if rate_last > 0:
                    d2 = sim_switch_on_days(rate_last, r_draws, a, c, HORIZON, rng)
                    rec.update(fc2_q10=float(np.quantile(d2, 0.1, method="higher")),
                               fc2_q50=float(np.quantile(d2, 0.5, method="higher")),
                               fc2_q90=float(np.quantile(d2, 0.9, method="higher")))
            # projection from the whole window: r at its upper 95% bound, stationarity assumed
            r_up = float(B.ppf(0.95, k_w + 1, max(n_w - k_w, 1))) if n_w else 1.0
            rec["r_up"] = r_up
            rec["r_up90"] = float(B.ppf(1 - DELTA, k_w + 1, max(n_w - k_w, 1))) if n_w else 1.0
            rec["r_hat"] = k_w / n_w if n_w else np.nan
            # projection (changed from "r at its upper 95% bound", which with zero TPs is >= 1% below 299 labels and
            # labels every thin stream unreachable): r drawn from its Jeffreys posterior given the whole window, labels
            # arriving at the organization's whole-window rate (the last days of the data are partial, so a late-days
            # rate is biased low; the rate ramps up after onboarding, so this is conservative), horizon HORIZON
            rate_late = rate_w
            if rate_late == 0:
                rec["proj_days"], rec["proj_reach"] = np.inf, 0.0
            else:
                r_post = B.rvs(k_w + 0.5, n_w - k_w + 0.5, size=FORECAST_SIMS // 4, random_state=rng)
                d = sim_switch_on_days(rate_late, r_post, a, c, HORIZON, rng)
                rec["proj_days"] = float(np.quantile(d, 0.5, method="higher"))
                rec["proj_reach"] = float(np.isfinite(d).mean())
            rec["rate_late"] = rate_late
            # stationarity: first vs second half of the organization's days
            mid = s0 + span / 2
            h1, h2 = wb[wb["dday"] < mid], wb[wb["dday"] >= mid]
            if len(h1) and len(h2):
                rec["p_r"] = float(fisher_exact([[h1["tp"].sum(), len(h1) - h1["tp"].sum()],
                                                 [h2["tp"].sum(), len(h2) - h2["tp"].sum()]])[1])
                nt = len(h1) + len(h2)
                rec["p_rate"] = float(min(1, 2 * min(poisson.cdf(len(h1), nt / 2), poisson.sf(len(h1) - 1, nt / 2))))
            rows.append(rec)
        t = pd.DataFrame(rows)
        sw = t[t["on_rel"].notna() & (t["on_rel"] > FORECAST_DAYS) & t["fc_q50"].notna()]
        cover = ((sw["on_rel"] >= sw["fc_q10"]) & (sw["on_rel"] <= sw["fc_q90"])).mean() if len(sw) else None
        sw2 = sw[sw["fc2_q50"].notna()] if "fc2_q50" in sw else sw.iloc[:0]
        ns = t[t["on_rel"].isna()]
        extra = {"forecast_early_share_below_q10": round(float((sw["on_rel"] < sw["fc_q10"]).mean()), 4) if len(sw) else None,
                 "forecast_late_share_above_q90": round(float((sw["on_rel"] > sw["fc_q90"]).mean()), 4) if len(sw) else None,
                 "rate_ratio_window_over_early_median": float((sw["rate_wb"] / sw["rate_early"]).median()) if len(sw) else None,
                 "forecast2_last_day_rate": {"orgs_scored": int(len(sw2)),
                                             "coverage_q10_q90": round(float(((sw2["on_rel"] >= sw2["fc2_q10"])
                                                                              & (sw2["on_rel"] <= sw2["fc2_q90"])).mean()), 4) if len(sw2) else None,
                                             "below_q10": round(float((sw2["on_rel"] < sw2["fc2_q10"]).mean()), 4) if len(sw2) else None,
                                             "median_abs_error_days": float((sw2["on_rel"] - sw2["fc2_q50"]).abs().median()) if len(sw2) else None},
                 "not_switched": {"orgs": int(len(ns)), "r_hat_ge_alpha": int((ns["r_hat"] >= a).sum()),
                                  "upper90_ge_alpha": int((ns["r_up90"] >= a).sum()),
                                  "upper95_ge_alpha": int((ns["r_up"] >= a).sum())}}
        nsw = t[t["on_rel"].isna() & t["fc_q50"].notna()]
        fin = t["proj_days"].replace(np.inf, np.nan)
        out["alpha"][str(a)] = {
            "orgs": int(len(t)), "switched_on": int(t["on_rel"].notna().sum()),
            "forecast": {"orgs_scored": int(len(sw)), "coverage_q10_q90": round(float(cover), 4) if cover is not None else None,
                         "median_abs_error_days": float((sw["on_rel"] - sw["fc_q50"]).abs().median()) if len(sw) else None,
                         "already_on_by_forecast_day": int((t["on_rel"] <= FORECAST_DAYS).sum()),
                         "not_switched_forecast_beyond_window": round(float((nsw["fc_q50"] > nsw["span"]).mean()), 4)
                         if len(nsw) else None},
            "projection": {"note": "under stationarity: r from its posterior, the whole-window would-be-closed rate, from day 0 of the stream",
                           "not_switched_orgs": int(t["on_rel"].isna().sum()),
                           "not_switched_projected_within_30_90_365_days": [
                               int(((t["proj_days"] <= h) & t["on_rel"].isna()).sum()) for h in (30, 90, 365)],
                           "not_switched_not_within_365": int((~np.isfinite(t["proj_days"]) & t["on_rel"].isna()).sum()),
                           "median_days_not_switched_reachable": float(fin[t["on_rel"].isna()].median())
                           if fin[t["on_rel"].isna()].notna().any() else None},
            "details": extra,
            "stationarity": {"orgs_tested": int(t["p_r"].notna().sum()),
                             "share_r_differs_p05": round(float((t["p_r"] < 0.05).mean()), 4),
                             "share_rate_differs_p05": round(float((t["p_rate"] < 0.05).mean()), 4)}}
        t.to_parquet(OUT_DIR / f"forecast_a{a}.parquet")
        print(a, json.dumps(out["alpha"][str(a)]), f"{time.time() - t0:.0f} s", flush=True)
    (RESULTS_DIR / "lifecycle_forecast.json").write_text(json.dumps(out, indent=1, default=float), encoding="utf-8")


if __name__ == "__main__":
    cmd = sys.argv[1:]
    if cmd == ["check"]:
        check_main()
    elif cmd == ["synthetic"]:
        synthetic_main()
    elif cmd == ["scores"]:
        scores_main()
    elif cmd == ["scores_pastpool"]:
        scores_main(past_pool=True)
    elif cmd == ["semisynthetic"]:
        semisynthetic_main()
    elif cmd[:1] == ["simulate"]:
        simulate_main(cmd[1] if len(cmd) > 1 else None)
    elif cmd == ["readout"]:
        readout_main()
    elif cmd == ["posthoc"]:
        posthoc_main()
    elif cmd == ["law"]:
        law_main()
    elif cmd == ["forecast"]:
        forecast_main()
    else:
        raise SystemExit(__doc__)
