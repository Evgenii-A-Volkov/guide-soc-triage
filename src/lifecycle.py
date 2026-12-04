"""Stage 4, LIFECYCLE: when to switch auto-closing on for a new organization, and how to keep it safe after.

Design: docs/stage4_lifecycle_design.md (iteration 1: sections 1-8; iteration 2: section 9). Development on
train-proper streams; one registered run on the official test streams (docs/stage4_lifecycle_test_preregistration.md).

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
    python -m src.lifecycle a2             # iteration 2: switch-on variants (results/lifecycle_a2.json)
    python -m src.lifecycle b [alpha]      # iteration 2: monitoring configurations, real and injected bursts
    python -m src.lifecycle b_readout      # iteration 2: readouts and the selected configuration (results/lifecycle_b.json)
    python -m src.lifecycle forecast_split # post hoc: causes of the forecast's pessimism, law projection
    python -m src.lifecycle detector       # iteration 2: label-free change detector readout, version 2 (results/lifecycle_detector.json)
    python -m src.lifecycle trigger_posthoc  # post hoc what-if: suspend closing after a detector alarm
    python -m src.lifecycle c_devcheck     # the registered test run's code on the development streams (dry run)
    python -m src.lifecycle c_devcheck_thin  # the same on development streams thinned to the test volume (expectations)
    python -m src.lifecycle c_smoke        # the test path with synthetic labels (no test label read)
    python -m src.lifecycle test_run       # the registered run on the official TEST streams, run once
    python -m src.lifecycle lr             # sensitivity: LR chain + k as the score, iteration-1 headline (results/lifecycle_lr.json)
    python -m src.lifecycle c_devcheck_lr  # sensitivity: the registered configuration on development streams with that score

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
import copy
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
from src.config import ROOT as ROOT_DIR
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


def chain_scores(F, wl, targets, lr=False):
    """(len(targets), 3) probabilities: org-free chain x organization grade mix, then the within-org levels.
    lr: the org-free part is the likelihood-ratio chain (sensitivity arm, docs/stage4_comparator_design.md 9.3)."""
    from src.few_labels import ALPHA_LR, ALPHA_ORGFREE, ALPHA_WITHIN, WITHIN_CHAIN
    from src.org_protocol import chain, lr_chain
    lvt = {k: v[targets] for k, v in F.lv.items()}
    p = lr_chain(lvt, F.prior, ALPHA_LR) if lr else chain(lvt, F.prior, ALPHA_ORGFREE)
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


def simulate(F, p_open, grid, alpha, rule, eps, loop, seed, c=0.9, lam_global=None, off_bets=None, seq="fixed", scope_m=0, suspend=None,
             scope_dynamic=False, lr=False):
    """One policy on one fold. rule: betting / peeking / bonferroni / fixed / global. Returns per-row closed and audit
    flags, the TP scores used, and per-organization records.
    scope_dynamic (stage 4 F4b, docs/stage4_f4_design.md section 7; off by default, so every earlier run is unchanged):
    an (org, detector set) is closable if it had >= 1 graded label before switch-on (the frozen m = 1 rule) OR >= scope_m
    graded labels over the whole stream (incidents left to analysts; closed incidents never count). The result then
    also carries per-row flags: closed on a set seen before switch-on, and the admissions after switch-on.
    lr: closed-loop re-scoring with the likelihood-ratio chain (p_open must then be the open_lr scores)."""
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
    seen = {}                                           # (org, detector set) -> graded labels before switch-on
    seen_all = {}                                       # dynamic scope: graded labels over the whole stream
    seen_tp = {}                                        # dynamic scope: a TP among those labels
    admitted = {}                                       # dynamic scope: key -> (first closable day, TP among its grades)
    closed_pre_seen = np.zeros(len(F.rows), bool)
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
                p_used[t] = chain_scores(F, within_counts(F, ~hidden, t), t, lr=lr)
        on = status[org[today]] == 1
        c_today = on & (p_used[today, TP] <= lam_on[org[today]])
        if suspend and c_today.any():
            cand = today[c_today]
            ok = np.array([(F.org[i], day) not in suspend for i in cand], bool)
            c_today[np.flatnonzero(c_today)[~ok]] = False
        if scope_m > 0 and c_today.any():
            cand = today[c_today]
            if scope_dynamic:
                pre_ok = np.array([seen.get((org[i], F.sig[i]), 0) >= 1 for i in cand], bool)
                ok = pre_ok | np.array([seen_all.get((org[i], F.sig[i]), 0) >= scope_m for i in cand], bool)
                closed_pre_seen[cand[ok & pre_ok]] = True
            else:
                ok = np.array([seen.get((org[i], F.sig[i]), 0) >= scope_m for i in cand], bool)
            c_today[np.flatnonzero(c_today)[~ok]] = False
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
            if scope_dynamic:
                key = (o, F.sig[i])
                seen_all[key] = seen_all.get(key, 0) + 1
                seen_tp[key] = seen_tp.get(key, False) or bool(zt[i])
                if seen_all[key] == scope_m and seen.get(key, 0) < 1 and status[o] != 0:
                    admitted[key] = (day + 1, seen_tp[key])
            if status[o] != 0:
                continue
            if scope_m > 0:
                seen[(o, F.sig[i])] = seen.get((o, F.sig[i]), 0) + 1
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
    out = {"closed": closed, "audited": audited, "p": p_used[:, TP].astype(np.float32), "orgs": recs}
    if scope_dynamic:
        out.update(closed_pre_seen=closed_pre_seen, admitted=admitted)
    return out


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


def forecast_split_main(seed=1):
    """POST HOC (claim check of iteration 2): separates the two causes of the pessimistic forecast on the organizations
    scored by forecast_main: (i) rate effect alone = r fixed at 0, early-day rate; (ii) prior effect alone = r from the
    early Jeffreys posterior, the realized whole-window rate. Plus the law-conditional projection (no prior): days =
    N(r) / rate with N = 255 (1%) or 89 (5%) at r = 0, for the volume-limited organizations."""
    from scipy.stats import beta as B
    rng = np.random.default_rng(seed)
    law = json.loads((RESULTS_DIR / "lifecycle_law.json").read_text(encoding="utf-8"))["switch_on"]
    out = {"note": "post hoc, after the claim check", "alpha": {}}
    for a in ALPHAS:
        c = C_BET[a]
        t = pd.read_parquet(OUT_DIR / f"forecast_a{a}.parquet")
        sw = t[t["on_rel"].notna() & (t["on_rel"] > FORECAST_DAYS) & (t["rate_early"] > 0)]
        res = {}
        for name in ["rate effect (r = 0, early rate)", "prior effect (posterior r, window rate)"]:
            below, inside = [], []
            for _, r_ in sw.iterrows():
                if name.startswith("rate"):
                    d = sim_switch_on_days(r_["rate_early"], np.zeros(FORECAST_SIMS // 4), a, c, HORIZON, rng)
                else:
                    rd = B.rvs(r_["k_early"] + 0.5, r_["n_early"] - r_["k_early"] + 0.5, size=FORECAST_SIMS // 4, random_state=rng)
                    d = sim_switch_on_days(r_["rate_wb"], rd, a, c, HORIZON, rng)
                q10 = np.quantile(d, 0.1, method="higher")
                below.append(r_["on_rel"] < q10)
            res[name] = {"orgs": int(len(sw)), "share_switched_before_q10": round(float(np.mean(below)), 4)}
        n0 = law[str(a)]["0.0"]["labels_q25_q50_q75"][1]
        ns = t[t["on_rel"].isna() & (t["k_wb"] == 0)]
        days = n0 / ns["rate_wb"].replace(0, np.nan)
        res["law_projection_zero_tp_not_switched"] = {"orgs": int(len(ns)), "rate_zero": int((ns["rate_wb"] == 0).sum()),
                                                      "labels_needed": n0,
                                                      "within_30_90_365_days": [int((days <= h).sum()) for h in (30, 90, 365)],
                                                      "note": "projection under a stationary rate, r = 0"}
        out["alpha"][str(a)] = res
        print(a, json.dumps(res), flush=True)
    (RESULTS_DIR / "lifecycle_forecast_split.json").write_text(json.dumps(out, indent=1), encoding="utf-8")


# ---------------------------------------------------------------- iteration 2: switch-on variants (A2)


def missed_share(R, run, recs):
    """TPs closed and never audited / TPs among post-switch incidents of switched-on organizations."""
    df = R.df
    on = df["org"].map(recs.set_index("org")["on_day"]).to_numpy()
    post = df["dday"].to_numpy() >= on
    tp = df["tp"].to_numpy()
    missed = run["closed"] & ~run["audited"] & tp
    return {"post_switch_tps": int((post & tp).sum()), "missed_tps": int(missed.sum()),
            "missed_share": round(float(missed.sum() / max((post & tp).sum(), 1)), 4)}


def a2_main():
    t0 = time.time()
    D, folds = load_folds()
    R = Rows(folds)
    opn = {F.f: np.load(OUT_DIR / f"open_fold{F.f}.npz") for F in folds}
    out = {"note": "iteration 2, A2: switch-on variants (design note section 9 A2)", "alpha": {}}
    for a in ALPHAS:
        c = C_BET[a]
        grids, glob = fold_grids(folds, opn, a)
        out["alpha"][str(a)] = {}
        for name, kw in [("fixed sequence", {}), ("single lambda_3", {"single": True}),
                         ("bonferroni over thresholds", {"seq": "bonferroni"})]:
            res = []
            for F in folds:
                g = [grids[F.f][-1]] if kw.get("single") else grids[F.f]
                res.append(simulate(F, opn[F.f]["p"].astype(float), g, a, "betting", 0.0, "open", 0, c, glob[F.f],
                                    seq=kw.get("seq", "fixed")))
            run = {k: np.concatenate([v[k] for v in res]) for k in ["closed", "audited", "p"]}
            recs = pd.concat([v["orgs"] for v in res])
            t = org_table(R, run, recs, 0.0)
            bs = band_summary(t, a)
            keep = ["orgs", "switched_on", "share_on", "labels_to_on_median", "day_on_median", "closed_share_all",
                    "closed_share_after_on", "risk_pooled", "risk_org_ci", "orgs_closing", "orgs_over_alpha",
                    "orgs_sig_over_alpha"]
            out["alpha"][str(a)][name] = {"n 300+": {k: bs["n 300+"][k] for k in keep},
                                          "n 100-299": {k: bs["n 100-299"][k] for k in keep},
                                          "n 0+": {k: bs["n 0+"][k] for k in keep},
                                          "missed": missed_share(R, run, recs)}
            b = out["alpha"][str(a)][name]
            print(a, name, b["n 300+"]["switched_on"], b["n 300+"]["risk_pooled"], b["n 300+"]["risk_org_ci"],
                  b["n 0+"]["switched_on"], b["missed"], f"{time.time() - t0:.0f} s", flush=True)
    (RESULTS_DIR / "lifecycle_a2.json").write_text(json.dumps(out, indent=1, default=float), encoding="utf-8")


# ---------------------------------------------------------------- iteration 2: monitoring after switch-on (B)

B_EPS = [0.01, 0.05, 0.2]
B_SCOPE = [0, 1]
B_REPS = 5
INJ_R = {"2alpha": None, "5alpha": None, "0.2": 0.2, "0.5": 0.5}
INJ_SCOPE = ["top set", "all sets"]
INJ_DUR = [1, 3]
INJ_LAST_ONSET = LAST_DAY - 2           # onset leaves at least three days of the window
AUDIT_BUDGET_EPS = 0.05                 # <= 50 audits per 1,000 closed incidents (design note section 9 B)


def law_grid(alpha):
    return json.loads((RESULTS_DIR / "lifecycle_law.json").read_text(encoding="utf-8"))["monitoring"][str(alpha)]["grid"]


def injection_plan(F, recs, base_t, alpha, rng):
    """One injected event per eligible organization of the fold: switched on (iteration-1 betting, open loop), realized
    post-switch TP share <= alpha, an active post-switch day <= INJ_LAST_ONSET. Returns (y with injected TPs, events)."""
    y = F.y.copy()
    rec = recs.set_index("org")
    safe = base_t.set_index("org")
    events = []
    for o in np.unique(F.org):
        if o not in rec.index or np.isnan(rec.loc[o, "on_day"]):
            continue
        if not (safe.loc[o, "closed"] > 0 and safe.loc[o, "risk"] <= alpha):
            continue
        m = F.org == o
        od = rec.loc[o, "on_day"]
        days = np.unique(F.dday[m & (F.dday >= od + 1) & (F.dday <= INJ_LAST_ONSET)])
        if not len(days):
            continue
        onset = int(rng.choice(days))
        rname = rng.choice(list(INJ_R))
        r = {"2alpha": 2 * alpha, "5alpha": 5 * alpha}.get(rname, INJ_R[rname])
        scope = rng.choice(INJ_SCOPE)
        dur = int(rng.choice(INJ_DUR))
        inwin = m & (F.dday >= onset) & (F.dday < onset + dur)
        if scope == "top set":
            pre = m & (F.dday < od)
            top = pd.Series(F.sig[pre]).value_counts().index[0] if pre.any() else pd.Series(F.sig[m]).value_counts().index[0]
            inwin &= F.sig == top
        flip = inwin & (rng.random(len(y)) < r) & (y != TP)
        y[flip] = TP
        events.append({"org": o, "onset": onset, "dur": dur, "r": rname, "scope": str(scope),
                       "incidents_in_scope": int(inwin.sum()), "injected_tps": int(flip.sum()), "idx": np.flatnonzero(flip)})
    return y, events


def simulate_scope(F, p_open, grid, alpha, eps, seed, c, glob, off_bets, scope_m, y=None):
    """Closed-loop betting with the law bet grid and the scope rule m (close only detector sets with >= m graded
    labels visible at switch-on). y: injected labels (None = real)."""
    G = copy.copy(F)
    if y is not None:
        G.y = y
    return simulate(G, p_open, grid, alpha, "betting", eps, "closed", seed, c, glob, off_bets=off_bets, scope_m=scope_m)


def holm_over(tab, alpha):
    """Organizations significantly over alpha with Holm's correction over the organizations that close (exact
    binomial p-value of H0: TP share <= alpha)."""
    from scipy.stats import binom as Bn
    t = tab[tab["closed"] > 0]
    if not len(t):
        return 0
    p = np.sort(Bn.sf(t["tpc"].to_numpy() - 1, t["closed"].to_numpy(), alpha))
    k = len(p)
    rej = 0
    for i, pi in enumerate(p):
        if pi <= 0.05 / (k - i):
            rej += 1
        else:
            break
    return rej


def b_main(only_alpha=None):
    """Monitoring configurations (eps x scope rule, law bet grid; plus eps 5% with the iteration-1 bets and eps 0):
    baseline closed-loop runs on the real streams and B_REPS injection runs (one event per eligible organization)."""
    t0 = time.time()
    D, folds = load_folds()
    R = Rows(folds)
    opn = {F.f: np.load(OUT_DIR / f"open_fold{F.f}.npz") for F in folds}
    out = {"note": "iteration 2 B (design note section 9 B)", "alpha": {}}
    rows_ev, rows_org = [], []
    for a in ALPHAS:
        if only_alpha and str(a) != only_alpha:
            continue
        c = C_BET[a]
        grids, glob = fold_grids(folds, opn, a)
        base_run, base_recs = load_run(run_key(a, "betting", 0.0, "open", 0, c, "open"))
        base_t = org_table(R, base_run, base_recs, 0.0)
        configs = [(e, m, "law") for e in B_EPS for m in B_SCOPE] + [(0.05, 0, "designed"), (0.0, 0, "law"), (0.0, 1, "law")]
        for e, m, bets in configs:
            ob = law_grid(a) if bets == "law" else OFF_BETS
            name = f"eps{e} m{m} {bets}"
            for rep in range(-1, B_REPS):             # -1 = the real streams (no injection)
                rng = np.random.default_rng(1000 + rep)
                start = 0
                for F in folds:
                    sl = slice(start, start + len(F.rows))
                    start += len(F.rows)
                    bt = base_t[base_t["fold"] == F.f] if "fold" in base_t else base_t
                    recs_f = base_recs[base_recs["fold"] == F.f]
                    y, events = (None, []) if rep < 0 else injection_plan(F, recs_f, base_t, a, rng)
                    res = simulate_scope(F, opn[F.f]["p"].astype(float), grids[F.f], a, e, 10 + max(rep, 0), c,
                                         glob[F.f], ob, m, y)
                    rec = res["orgs"].set_index("org")
                    yy = F.y if y is None else y
                    tp = yy == TP
                    for ev in events:
                        o = ev["org"]
                        idx = ev["idx"]
                        offd = rec.loc[o, "off_day"]
                        missed = int((res["closed"][idx] & ~res["audited"][idx]).sum())
                        rows_ev.append({"alpha": a, "config": name, "rep": rep, "fold": F.f, "org": int(o), "onset": ev["onset"],
                                        "dur": ev["dur"], "r": ev["r"], "scope": ev["scope"],
                                        "injected_tps": ev["injected_tps"], "missed_injected": missed,
                                        "off_day": float(offd), "detected": bool(offd >= ev["onset"]) if not np.isnan(offd) else False,
                                        "delay": float(offd - ev["onset"]) if (not np.isnan(offd) and offd >= ev["onset"]) else np.nan,
                                        "off_before_onset": bool(offd < ev["onset"]) if not np.isnan(offd) else False})
                    # per-organization totals of this run (real or injected labels)
                    df = pd.DataFrame({"org": F.org, "tp": tp, "closed": res["closed"], "audited": res["audited"]})
                    df["missed"] = df["closed"] & ~df["audited"] & df["tp"]
                    df["work"] = ~df["closed"] | df["audited"]
                    g = df.groupby("org").agg(n=("tp", "size"), closed=("closed", "sum"), tpc=("missed", "size"))
                    g["tpc"] = df.assign(t=df["closed"] & df["tp"]).groupby("org")["t"].sum()
                    g["missed"] = df.groupby("org")["missed"].sum()
                    g["work"] = df.groupby("org")["work"].sum()
                    g["audits"] = df.groupby("org")["audited"].sum()
                    g = g.join(rec[["on_day", "off_day"]])
                    for o, v in g.iterrows():
                        rows_org.append({"alpha": a, "config": name, "rep": rep, "fold": F.f, "org": int(o), **v.to_dict()})
                print(a, name, "rep", rep, f"{time.time() - t0:.0f} s", flush=True)
    ev = pd.DataFrame(rows_ev)
    og = pd.DataFrame(rows_org)
    tag = "" if not only_alpha else f"_a{only_alpha}"
    ev.to_parquet(OUT_DIR / f"b_events{tag}.parquet")
    og.to_parquet(OUT_DIR / f"b_orgs{tag}.parquet")
    print("done", round(time.time() - t0), "s")


def b_readout():
    """Readouts and the selection of the operating configuration (design note section 9 B)."""
    ev = pd.concat([pd.read_parquet(p) for p in sorted(OUT_DIR.glob("b_events*.parquet"))])
    og = pd.concat([pd.read_parquet(p) for p in sorted(OUT_DIR.glob("b_orgs*.parquet"))])
    out = {"note": "iteration 2 B; injected events = one per eligible organization per repetition", "alpha": {}}
    for a in sorted(og["alpha"].unique()):
        A = out["alpha"][str(a)] = {"configs": {}}
        for name in og.loc[og["alpha"] == a, "config"].unique():
            e = ev[(ev["alpha"] == a) & (ev["config"] == name)]
            real = og[(og["alpha"] == a) & (og["config"] == name) & (og["rep"] == -1)]
            inj = og[(og["alpha"] == a) & (og["config"] == name) & (og["rep"] >= 0)]
            nall = real["n"].sum()
            tab = real.assign(risk=real["tpc"] / real["closed"].clip(lower=1))
            # false switch-off on the real streams: switched off although the realized TP share among closed <= alpha
            fso = real[real["off_day"].notna()]
            cells = {}
            for (rr, sc, du), x in e.groupby(["r", "scope", "dur"]):
                cells[f"r {rr} | {sc} | {du} d"] = {"events": int(len(x)), "detected": round(float(x["detected"].mean()), 3),
                                                   "delay_median": float(x["delay"].median()) if x["detected"].any() else None,
                                                   "missed_per_event": round(float(x["missed_injected"].mean()), 2),
                                                   "injected_per_event": round(float(x["injected_tps"].mean()), 2)}
            A["configs"][name] = {
                "real": {"orgs_switched_on": int(real["on_day"].notna().sum()), "switched_off": int(len(fso)),
                         "switched_off_with_tp_share_le_alpha": int((fso["tpc"] <= a * fso["closed"]).sum()),
                         "closed_share": round(float(real["closed"].sum() / nall), 4),
                         "tp_share_closed": round(float(real["tpc"].sum() / max(real["closed"].sum(), 1)), 5),
                         "tp_share_closed_org_ci": ratio_ci(real["tpc"].to_numpy(float), real["closed"].to_numpy(float)),
                         "missed_tps": int(real["missed"].sum()), "missed_per_1000": round(float(1000 * real["missed"].sum() / nall), 3),
                         "workload_per_1000": round(float(1000 * real["work"].sum() / nall), 1),
                         "audits_per_1000_closed": round(float(1000 * real["audits"].sum() / max(real["closed"].sum(), 1)), 1),
                         "orgs_over_alpha_holm": holm_over(tab, a),
                         "missed_without_top_org": int(real["missed"].sum() - real["missed"].max())},
                "injected": {"events": int(len(e)), "detected": round(float(e["detected"].mean()), 4) if len(e) else None,
                             "delay_median": float(e["delay"].median()) if e["detected"].any() else None,
                             "injected_tps": int(e["injected_tps"].sum()), "missed_injected": int(e["missed_injected"].sum()),
                             "missed_injected_share": round(float(e["missed_injected"].sum() / max(e["injected_tps"].sum(), 1)), 4),
                             "off_before_onset": int(e["off_before_onset"].sum()),
                             "cells": cells},
                "selection_score_missed_per_1000": round(float(1000 * (real["missed"].sum()
                                                                      + e["missed_injected"].sum() / B_REPS) / nall), 3)}
        # selection: within the audit budget, fewest missed TPs (real + injected per repetition) per 1,000 incidents
        cand = {k: v for k, v in A["configs"].items() if k.endswith(" law") and 0 < float(k.split()[0][3:]) <= AUDIT_BUDGET_EPS}
        best = min(cand, key=lambda k: (cand[k]["selection_score_missed_per_1000"], -cand[k]["real"]["closed_share"]))
        A["selected"] = best
        # selection optimism by fold rotation
        rot = []
        for f in sorted(og["fold"].unique()):
            def score(k, folds_):
                r_ = og[(og["alpha"] == a) & (og["config"] == k) & (og["rep"] == -1) & og["fold"].isin(folds_)]
                e_ = ev[(ev["alpha"] == a) & (ev["config"] == k) & ev["fold"].isin(folds_)]
                return 1000 * (r_["missed"].sum() + e_["missed_injected"].sum() / B_REPS) / max(r_["n"].sum(), 1)
            others = [x for x in og["fold"].unique() if x != f]
            pick = min(cand, key=lambda k: score(k, others))
            oracle = min(cand, key=lambda k: score(k, [f]))
            rot.append({"held_out_fold": int(f), "picked": pick, "picked_score_held_out": round(score(pick, [f]), 3),
                        "best_on_held_out": oracle, "best_score_held_out": round(score(oracle, [f]), 3)})
        A["fold_rotation"] = rot
    (RESULTS_DIR / "lifecycle_b.json").write_text(json.dumps(out, indent=1, default=float), encoding="utf-8")
    for a, A in out["alpha"].items():
        print("alpha", a, "selected", A["selected"])
        for k, v in A["configs"].items():
            print(" ", k, "real missed/1000", v["real"]["missed_per_1000"], "work/1000", v["real"]["workload_per_1000"],
                  "TP share", v["real"]["tp_share_closed"], "holm", v["real"]["orgs_over_alpha_holm"],
                  "| inj detected", v["injected"]["detected"], "delay", v["injected"]["delay_median"],
                  "missed share", v["injected"]["missed_injected_share"], "score", v["selection_score_missed_per_1000"])


# ---------------------------------------------------------------- iteration 2: label-free change detector (readout)

DET_FEATURES = ["n_alerts_24h", "n_evidence_24h", "n_titles", "n_categories"]


def detector_main():
    """Per switched-on organization and post-switch day: |z| of the day's mean of each label-free feature against the
    organization's pre-switch days (mean and SD over days); score = max |z|. Burst day (oracle) = the day's TP share
    among the organization's incidents >= 10% with >= 3 TPs; quiet day = no TP. Readouts: ROC-AUC, alarm rates at
    |z| > 3, and the real failing organizations. Features summarize the incident's first 24 h, so they are available
    within a day of its first alert, not at its first alert (a look-ahead inside the day)."""
    from sklearn.metrics import roc_auc_score
    D, folds = load_folds()
    R = Rows(folds)
    rows = np.concatenate([F.rows for F in folds])
    feat = pd.read_parquet(PROCESSED_DIR / "features.parquet", columns=DET_FEATURES).iloc[rows].reset_index(drop=True)
    out = {"features": DET_FEATURES, "alpha": {}}
    for a in ALPHAS:
        _, recs = load_run(run_key(a, "betting", 0.0, "open", 0, C_BET[a], "open"))
        on = recs.set_index("org")["on_day"].dropna()
        df = pd.concat([R.df[["org", "dday", "tp"]], feat], axis=1)
        df = df[df["org"].isin(on.index)]
        day = df.groupby(["org", "dday"]).agg(n=("tp", "size"), tps=("tp", "sum"),
                                              **{f: (f, "mean") for f in DET_FEATURES}).reset_index()
        day["on_day"] = day["org"].map(on)
        rec = []
        for o, x in day.groupby("org"):
            pre, post = x[x["dday"] < x["on_day"]], x[x["dday"] >= x["on_day"]]
            if len(pre) < 2 or not len(post):
                continue
            z = np.max(np.abs((post[DET_FEATURES].to_numpy() - pre[DET_FEATURES].mean().to_numpy())
                              / pre[DET_FEATURES].std(ddof=1).replace(0, np.nan).fillna(1e-9).to_numpy()), axis=1)
            for (_, r_), zz in zip(post.iterrows(), z):
                rec.append({"org": int(o), "day": int(r_["dday"]), "n": int(r_["n"]), "tps": int(r_["tps"]),
                            "share": r_["tps"] / r_["n"], "z": float(min(zz, 1e6))})
        t = pd.DataFrame(rec)
        burst = (t["share"] >= 0.10) & (t["tps"] >= 3)
        quiet = t["tps"] == 0
        sub = t[burst | quiet]
        auc = roc_auc_score(burst[burst | quiet], sub["z"]) if burst.any() and quiet.any() else None
        out["alpha"][str(a)] = {"org_days": int(len(t)), "burst_days": int(burst.sum()), "quiet_days": int(quiet.sum()),
                                "auc_burst_vs_quiet": round(float(auc), 4) if auc is not None else None,
                                "alarm_rate_quiet_z3": round(float((t.loc[quiet, "z"] > 3).mean()), 4),
                                "alarm_rate_burst_z3": round(float((t.loc[burst, "z"] > 3).mean()), 4) if burst.any() else None,
                                "burst_days_list": t[burst].sort_values("tps", ascending=False).head(10).round(3).to_dict("records")}
        print(a, json.dumps({k: v for k, v in out["alpha"][str(a)].items() if k != "burst_days_list"}), flush=True)
        print("  ", out["alpha"][str(a)]["burst_days_list"], flush=True)
    (RESULTS_DIR / "lifecycle_detector.json").write_text(json.dumps(out, indent=1, default=float), encoding="utf-8")


DET_MIN_DAY = 20            # a day enters the baseline or is scored only with >= this many incidents
DET_MIN_BASE_DAYS = 3


def detector2_main():
    """Label-free change detector, version 2 (after the claim check found the version-1 baseline flawed: unweighted
    per-day means over all pre-switch days, one-incident days included, zero SD filled with 1e-9). Baseline = the
    organization's pre-switch days with >= DET_MIN_DAY incidents (>= DET_MIN_BASE_DAYS such days), per feature the median
    and MAD (x 1.4826, floored at 5% of the median and 0.05) of the daily means; scored days = post-switch days with
    >= DET_MIN_DAY incidents; score = max over features of the one-sided upward z. Outcomes (oracle): burst day (>= 10%
    TP and >= 3 TPs), precursor day (the day before a burst day, itself not a burst day), quiet day (no TP). Timing: a
    day's first-24-hour features are complete at the end of the next day, so an alarm can act two days later."""
    from sklearn.metrics import roc_auc_score
    D, folds = load_folds()
    R = Rows(folds)
    rows = np.concatenate([F.rows for F in folds])
    feat = pd.read_parquet(PROCESSED_DIR / "features.parquet", columns=DET_FEATURES).iloc[rows].reset_index(drop=True)
    out = {"version": 2, "features": DET_FEATURES, "min_day": DET_MIN_DAY, "alpha": {}}
    for a in ALPHAS:
        _, recs = load_run(run_key(a, "betting", 0.0, "open", 0, C_BET[a], "open"))
        on = recs.set_index("org")["on_day"].dropna()
        df = pd.concat([R.df[["org", "dday", "tp"]], feat], axis=1)
        df = df[df["org"].isin(on.index)]
        day = df.groupby(["org", "dday"]).agg(n=("tp", "size"), tps=("tp", "sum"),
                                              **{f: (f, "mean") for f in DET_FEATURES}).reset_index()
        day["on_day"] = day["org"].map(on)
        rec, skipped = [], 0
        for o, x in day.groupby("org"):
            pre = x[(x["dday"] < x["on_day"]) & (x["n"] >= DET_MIN_DAY)]
            if len(pre) < DET_MIN_BASE_DAYS:
                skipped += 1
                continue
            med = pre[DET_FEATURES].median()
            mad = (pre[DET_FEATURES] - med).abs().median() * 1.4826
            scale = np.maximum(mad.to_numpy(), np.maximum(0.05 * med.abs().to_numpy(), 0.05))
            post = x[x["dday"] >= x["on_day"]].copy()
            post["burst"] = (post["tps"] / post["n"] >= 0.10) & (post["tps"] >= 3)
            bdays = set(post.loc[post["burst"], "dday"])
            for _, r_ in post.iterrows():
                z = float(np.max((r_[DET_FEATURES].to_numpy(float) - med.to_numpy()) / scale)) if r_["n"] >= DET_MIN_DAY else np.nan
                rec.append({"org": int(o), "day": int(r_["dday"]), "n": int(r_["n"]), "tps": int(r_["tps"]),
                            "burst": bool(r_["burst"]), "precursor": bool((r_["dday"] + 1) in bdays and not r_["burst"]),
                            "quiet": bool(r_["tps"] == 0), "z": z})
        t = pd.DataFrame(rec)
        s = t[t["z"].notna()]
        res = {"orgs_scored": int(s["org"].nunique()), "orgs_skipped_short_baseline": skipped,
               "scored_days": int(len(s)), "burst_days": int(s["burst"].sum()), "burst_orgs": int(s.loc[s["burst"], "org"].nunique()),
               "precursor_days": int(s["precursor"].sum()), "quiet_days": int(s["quiet"].sum())}
        for name, pos in [("burst", s["burst"]), ("burst_or_precursor", s["burst"] | s["precursor"])]:
            m = pos | s["quiet"]
            if pos.any() and s["quiet"].any():
                res[f"auc_{name}_vs_quiet"] = round(float(roc_auc_score(pos[m], s.loc[m, "z"])), 4)
                res[f"auc_{name}_vs_quiet_orgs"] = int(s.loc[pos, "org"].nunique())
        for thr in (3, 5):
            res[f"alarm_quiet_z{thr}"] = round(float((s.loc[s["quiet"], "z"] > thr).mean()), 4)
            res[f"alarm_burst_z{thr}"] = round(float((s.loc[s["burst"], "z"] > thr).mean()), 4) if s["burst"].any() else None
            res[f"alarm_precursor_z{thr}"] = round(float((s.loc[s["precursor"], "z"] > thr).mean()), 4) if s["precursor"].any() else None
        res["org85"] = t[t["org"] == 85].round(3).to_dict("records")
        res["burst_days_by_org"] = s[s["burst"]].groupby("org").size().to_dict()
        out["alpha"][str(a)] = res
        print(a, json.dumps({k: v for k, v in res.items() if k not in ("org85",)}, default=float), flush=True)
        print("  org 85:", [(r["day"], r["n"], r["tps"], r["z"]) for r in res["org85"]], flush=True)
    (RESULTS_DIR / "lifecycle_detector.json").write_text(json.dumps(out, indent=1, default=float), encoding="utf-8")


TRIGGER_Z = 5.0


def trigger_main():
    """POST HOC what-if (after the version-2 detector was read, incl. organization 85's precursor): the selected
    monitor (eps 5%, scope m = 1, law grid, closed loop) plus 'suspend closing for one day L days after a detector alarm'
    (z > TRIGGER_Z on a day with >= DET_MIN_DAY incidents), L = 1 (needs features within the day: not available in
    GUIDE's 24-hour summaries) and L = 2 (available). Not used for selection, not registered."""
    D, folds = load_folds()
    R = Rows(folds)
    rows = np.concatenate([F.rows for F in folds])
    feat = pd.read_parquet(PROCESSED_DIR / "features.parquet", columns=DET_FEATURES).iloc[rows].reset_index(drop=True)
    opn = {F.f: np.load(OUT_DIR / f"open_fold{F.f}.npz") for F in folds}
    out = {"note": "post hoc what-if, not registered", "trigger_z": TRIGGER_Z, "alpha": {}}
    for a in ALPHAS:
        c = C_BET[a]
        grids, glob = fold_grids(folds, opn, a)
        _, recs = load_run(run_key(a, "betting", 0.0, "open", 0, c, "open"))
        on = recs.set_index("org")["on_day"].dropna()
        df = pd.concat([R.df[["org", "dday"]], feat], axis=1)
        df = df[df["org"].isin(on.index)]
        day = df.groupby(["org", "dday"]).agg(n=("dday", "size"), **{f: (f, "mean") for f in DET_FEATURES}).reset_index()
        day["on_day"] = day["org"].map(on)
        alarms = set()
        for o, x in day.groupby("org"):
            pre = x[(x["dday"] < x["on_day"]) & (x["n"] >= DET_MIN_DAY)]
            if len(pre) < DET_MIN_BASE_DAYS:
                continue
            med = pre[DET_FEATURES].median()
            scale = np.maximum(((pre[DET_FEATURES] - med).abs().median() * 1.4826).to_numpy(),
                               np.maximum(0.05 * med.abs().to_numpy(), 0.05))
            post = x[(x["dday"] >= x["on_day"]) & (x["n"] >= DET_MIN_DAY)]
            z = ((post[DET_FEATURES].to_numpy(float) - med.to_numpy()) / scale).max(axis=1)
            alarms |= {(int(o), int(d)) for d, zz in zip(post["dday"], z) if zz > TRIGGER_Z}
        A = out["alpha"][str(a)] = {"alarms": len(alarms)}
        for L in [None, 1, 2]:
            susp = None if L is None else {(o, d + L) for o, d in alarms}
            res = [simulate(F, opn[F.f]["p"].astype(float), grids[F.f], a, "betting", 0.05, "closed", 0, c, glob[F.f],
                            off_bets=law_grid(a), scope_m=1, suspend=susp) for F in folds]
            closed = np.concatenate([v["closed"] for v in res])
            audited = np.concatenate([v["audited"] for v in res])
            tp = R.df["tp"].to_numpy()
            missed = closed & ~audited & tp
            o85 = R.df["org"].to_numpy() == 85
            A["none" if L is None else f"L{L}"] = {"missed_tps": int(missed.sum()), "closed": int(closed.sum()),
                                                   "closed_share": round(float(closed.mean()), 4),
                                                   "missed_org85": int(missed[o85].sum()),
                                                   "missed_without_org85": int(missed[~o85].sum())}
            print(a, L, A["none" if L is None else f"L{L}"], flush=True)
    (RESULTS_DIR / "lifecycle_trigger_posthoc.json").write_text(json.dumps(out, indent=1), encoding="utf-8")


# ---------------------------------------------------------------- registered run on the official TEST streams (C)

# known development events (stratum reported apart; rule in the pre-registration): organizations whose test numbers the
# reviewer read (85, 174, 43, 11, 18, 92, 220) U Holm-significant over alpha in any development configuration (43, 85,
# 92, 174) U the top-3 missed-TP organizations per alpha (85, 18, 92; 11, 174, 43) U over 1% in development (33, 201)
KNOWN_DEV_EVENTS = [11, 18, 33, 43, 85, 92, 174, 201, 220]
C_MIN_ON_1PCT = 30          # fewer switched-on organizations (>= 300 test incidents) at 1% -> 1% underpowered, 5% primary
C_BANDS = [(0, 100), (100, 300), (300, 10 ** 9), (0, 10 ** 9)]
THIN = 0.48                 # test incidents of fold organizations / development stream incidents (302,701 / 636,397)
C_MODES = {"test": "lifecycle_test.json", "test_smoke": "lifecycle_c_smoke.json",  # per-org tables: same stem + _orgs.csv.gz
           "train": "lifecycle_c_devcheck.json", "train_thin": "lifecycle_c_devcheck_thin.json"}


def test_folds(D, past_pool=False, mode="test"):
    """Each organization fold's official-TEST incidents as the streams of its organizations (organizations never in
    train are not in any fold and are excluded); pool and links as in development; own memory = test rows only.
    mode "train": the development streams; "train_thin": a seeded THIN share of each development stream."""
    from src.few_labels import org_fold_settings
    links = within_links(D)
    is_test = (D.sp["split"] == "test").to_numpy()
    rng = np.random.default_rng(7)
    out = []
    for S in org_fold_settings(D, 0):
        orgs = np.unique(D.org[S["targets"]])
        if mode.startswith("test"):
            rows = np.flatnonzero(is_test & np.isin(D.org, orgs))
        else:
            rows = np.sort(S["targets"])
            if mode == "train_thin":
                rows = rows[rng.random(len(rows)) < THIN]
        F = Fold(D, {**S, "targets": rows}, links, past_pool)
        # guard: every stream row is of the intended split; no within-organization key spans organizations
        assert (is_test[F.rows] if mode.startswith("test") else ~is_test[F.rows]).all()
        for name, (p, key) in F.links.items():
            k = pd.DataFrame({"key": key, "org": F.org[p]}).drop_duplicates()
            assert not k["key"].duplicated().any(), f"{name}: a key spans organizations"
        out.append(F)
    return out


def git_state():
    import subprocess
    head = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, cwd=ROOT_DIR).stdout.strip()
    dirty = [l for l in subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"], capture_output=True,
                                       text=True, cwd=ROOT_DIR).stdout.splitlines() if l.strip()]
    return head, dirty


def paired_missed(t1, t2, exclude=()):
    """Selected minus iteration-1 closed loop: missed TPs per 1,000 incidents, org-cluster bootstrap 95% interval."""
    a, b = t1.set_index("org"), t2.set_index("org")
    keep = [o for o in a.index if o not in set(exclude)]
    a, b = a.loc[keep], b.reindex(keep)
    bm, bs_, bn = org_boot([b["tp_hidden"].to_numpy(float), a["tp_hidden"].to_numpy(float), a["n"].to_numpy(float)])
    d = 1000 * (bm - bs_) / np.maximum(bn, 1)
    return [round(float(1000 * (b["tp_hidden"].sum() - a["tp_hidden"].sum()) / a["n"].sum()), 4)] + \
        [round(float(x), 4) for x in np.percentile(d, [2.5, 97.5])]


def c_main(mode="test", lr=False):
    """The registered test run (docs/stage4_lifecycle_test_preregistration.md), run once (mode "test"). Other modes read
    no test label: "test_smoke" runs the test path with every test label replaced by a draw from the development class
    shares (shapes and guards only); "train" / "train_thin" run the same code on the development streams. In mode
    "test" nothing is printed before the result file is written.
    lr (mode "train" only): the sensitivity arm of docs/stage4_comparator_design.md 9.3 - the likelihood-ratio chain
    as the score's org-free part (open_lr thresholds, closed-loop re-scoring with the same rule), primary pool, the
    three betting runs; written to lifecycle_c_devcheck_lr.json."""
    import types
    assert not lr or mode == "train"
    t0 = time.time()
    from src.few_labels import Data
    head, dirty = git_state()
    if mode == "test":
        assert head, "git commit hash not found"
        assert not dirty, f"tracked files modified: {dirty}"
    loud = mode != "test"
    D = Data()
    if mode == "test_smoke":
        is_test = (D.sp["split"] == "test").to_numpy()
        dev = D.y[D.proper]
        D.y = D.y.copy()
        # TP share 0.1%, the rest BP / FP in the development ratio: organizations switch on, the post-switch code runs
        sh = np.bincount(dev, minlength=3) / len(dev)
        q = np.zeros(3)
        q[TP] = 0.001
        rest = [k for k in range(3) if k != TP]
        q[rest] = 0.999 * sh[rest] / sh[rest].sum()
        D.y[is_test] = np.random.default_rng(11).choice(3, size=int(is_test.sum()), p=q)
    folds_dev = [types.SimpleNamespace(f=k) for k in range(5)]
    opn_dev = {F.f: np.load(OUT_DIR / f"{'open_lr' if lr else 'open'}_fold{F.f}.npz") for F in folds_dev}
    out = {"prereg": "docs/stage4_lifecycle_test_preregistration.md", "mode": mode, "git_head": head,
           "tracked_files_modified": dirty, "known_dev_events": KNOWN_DEV_EVENTS, "alpha": {}, "arms": {}, "grids": {}}
    det = json.loads((RESULTS_DIR / "lifecycle_detector.json").read_text(encoding="utf-8"))["alpha"]
    dev_burst = {a: [int(o) for o in det[str(a)]["burst_days_by_org"]] for a in ALPHAS}
    out["dev_burst_orgs"] = {str(a): v for a, v in dev_burst.items()}
    org_tabs = []
    for a in ALPHAS:
        g, gl = fold_grids(folds_dev, opn_dev, a)
        out["grids"][str(a)] = {"grids": {str(k): v for k, v in g.items()}, "global": {str(k): v for k, v in gl.items()}}
    for arm, pp in [("primary pool", False)] + ([] if lr else [("past-only pool", True)]):
        folds = test_folds(D, pp, mode)
        opn = {}
        for F in folds:
            allpos = np.arange(len(F.rows))
            opn[F.f] = chain_scores(F, within_counts(F, np.ones(len(F.rows), bool), allpos), allpos, lr=lr).astype(float)
        R = Rows(folds)
        out["arms"][arm] = {"incidents": int(len(R.df)), "orgs": int(R.df["org"].nunique()),
                            "orgs_ge_300": int((R.size >= BIG).sum())}
        for a in ALPHAS:
            c = C_BET[a]
            grids, glob = fold_grids(folds_dev, opn_dev, a)          # thresholds from development
            lg = law_grid(a)
            runs = {"betting open eps0": dict(rule="betting", eps=0.0, loop="open", off_bets=None, scope_m=0),
                    "betting closed eps0 m0 (iteration 1)": dict(rule="betting", eps=0.0, loop="closed", off_bets=None, scope_m=0),
                    "betting closed eps5 m1 law (selected)": dict(rule="betting", eps=0.05, loop="closed", off_bets=lg, scope_m=1)}
            if arm == "primary pool" and not lr:
                runs.update({"global open": dict(rule="global", eps=0.0, loop="open", off_bets=None, scope_m=0),
                             "global closed": dict(rule="global", eps=0.0, loop="closed", off_bets=None, scope_m=0),
                             "peeking open": dict(rule="peeking", eps=0.0, loop="open", off_bets=None, scope_m=0),
                             "bonferroni open": dict(rule="bonferroni", eps=0.0, loop="open", off_bets=None, scope_m=0),
                             "fixed-n open": dict(rule="fixed", eps=0.0, loop="open", off_bets=None, scope_m=0)})
            A = out["alpha"].setdefault(str(a), {}).setdefault(arm, {})
            store = {}
            for name, kw in runs.items():
                res = [simulate(F, opn[F.f], grids[F.f], a, kw["rule"], kw["eps"], kw["loop"], 0, c, glob[F.f],
                                off_bets=kw["off_bets"], scope_m=kw["scope_m"], lr=lr) for F in folds]
                run = {k: np.concatenate([v[k] for v in res]) for k in ["closed", "audited", "p"]}
                recs = pd.concat([v["orgs"].assign(fold=F.f) for F, v in zip(folds, res)])
                t = org_table(R, run, recs, kw["eps"])
                store[name] = t
                org_tabs.append(t[["org", "n", "on_day", "off_day", "cert_j", "labels_at_on", "elig_at_on", "closed", "tpc",
                                   "tp_hidden", "audited", "hidden"]].assign(arm=arm, alpha=a, run=name))
                bands = {}
                for lo, hi in C_BANDS:
                    for strat, keep in [("all", None), ("without known dev events", False),
                                        ("without known dev events and dev burst orgs", "burst")]:
                        b = t[(t["n"] >= lo) & (t["n"] < hi)]
                        if keep is False:
                            b = b[~b["org"].isin(KNOWN_DEV_EVENTS)]
                        elif keep == "burst":
                            b = b[~b["org"].isin(KNOWN_DEV_EVENTS + dev_burst[a])]
                        on = b[b["on"]]
                        post_tp = int(sum(((R.df["org"] == o) & (R.df["dday"] >= d) & R.df["tp"]).sum()
                                          for o, d in zip(on["org"], on["on_day"]))) if len(on) else 0
                        key = (f"n {lo}+" if hi == 10 ** 9 else f"n {lo}-{hi - 1}") + ("" if keep is None else " | " + strat)
                        bands[key] = {"orgs": int(len(b)), "switched_on": int(len(on)),
                                      "share_on": round(len(on) / max(len(b), 1), 4),
                                      "labels_to_on_median": float(on["labels_at_on"].median()) if len(on) else None,
                                      "closed_share": round(float(b["closed"].sum() / max(b["n"].sum(), 1)), 4),
                                      "workload_per_1000": round(float(1000 * (b["n"] - b["hidden"]).sum() / max(b["n"].sum(), 1)), 1),
                                      "audits_per_1000": round(float(1000 * b["audited"].sum() / max(b["n"].sum(), 1)), 2),
                                      "tp_share_closed": round(float(b["tpc"].sum() / b["closed"].sum()), 5) if b["closed"].sum() else None,
                                      "tp_share_closed_org_ci": ratio_ci(b["tpc"].to_numpy(float), b["closed"].to_numpy(float)),
                                      "missed_tps": int(b["tp_hidden"].sum()),
                                      "missed_per_1000": round(float(1000 * b["tp_hidden"].sum() / max(b["n"].sum(), 1)), 4),
                                      "missed_share_post_switch": round(float(b["tp_hidden"].sum() / max(post_tp, 1)), 4) if post_tp else None,
                                      "orgs_closing": int((b["closed"] > 0).sum()),
                                      "orgs_over_alpha_holm": holm_over(b, a),
                                      "switched_off": int(b["off_day"].notna().sum())}
                A[name] = {"bands": bands, "known_dev_events": t[t["org"].isin(KNOWN_DEV_EVENTS)][
                    ["org", "n", "on_day", "off_day", "closed", "tpc", "tp_hidden"]].to_dict("records")}
                if loud:
                    print(mode, arm, a, name, json.dumps(bands["n 300+"]), f"{time.time() - t0:.0f} s", flush=True)
            # PRIMARY: selected monitor minus iteration-1 closed loop, missed TPs per 1,000 incidents (org-cluster)
            t1, t2 = store["betting closed eps0 m0 (iteration 1)"], store["betting closed eps5 m1 law (selected)"]
            A["PRIMARY paired selected minus iteration-1 missed per 1000"] = {
                "all": paired_missed(t1, t2), "without known dev events": paired_missed(t1, t2, KNOWN_DEV_EVENTS),
                "without known dev events and dev burst orgs": paired_missed(t1, t2, KNOWN_DEV_EVENTS + dev_burst[a])}
    out["seconds"] = round(time.time() - t0, 1)
    name = C_MODES[mode].replace(".json", "_lr.json") if lr else C_MODES[mode]
    if lr:
        out["note"] = "sensitivity arm, docs/stage4_comparator_design.md section 9.3: LR chain + k score"
    (RESULTS_DIR / name).write_text(json.dumps(out, indent=1, default=float), encoding="utf-8")
    pd.concat(org_tabs).to_csv(RESULTS_DIR / name.replace(".json", "_orgs.csv.gz"), index=False)
    print("done", mode, out["seconds"], "s, written", name)


def lr_main():
    """Sensitivity arm of docs/stage4_comparator_design.md section 9.3, run (i): the iteration-1 headline (betting,
    open loop, eps 0, seed 0, both alphas) with "LR chain + k" as the score; the frozen score's files are untouched.
    Writes data/processed/lifecycle/open_lr_fold*.npz, runs/*_lr.*, results/lifecycle_lr.json."""
    import hashlib
    from sklearn.metrics import roc_auc_score
    t0 = time.time()
    RUN_DIR.mkdir(parents=True, exist_ok=True)
    D, folds = load_folds()

    def digest():
        return {F.f: hashlib.sha256((OUT_DIR / f"open_fold{F.f}.npz").read_bytes()).hexdigest() for F in folds}
    before = digest()
    z = np.load(PROCESSED_DIR / "lookups" / "org_oof.npz")
    zpos = pd.Series(np.arange(len(z["rows"])), index=z["rows"])
    for F in folds:
        allpos = np.arange(len(F.rows))
        # no own label visible: the organization factor and the within levels leave p unchanged, so the score is the
        # likelihood-ratio chain of src.org_protocol on the same rows (same pool = the other folds)
        p0 = chain_scores(F, within_counts(F, np.zeros(len(F.rows), bool), allpos), allpos, lr=True)
        assert np.allclose(p0, z["proba__LR_chain"][zpos[F.rows].to_numpy()], atol=1e-5), F.f
        path = OUT_DIR / f"open_lr_fold{F.f}.npz"
        if not path.exists():
            p = chain_scores(F, within_counts(F, np.ones(len(F.rows), bool), allpos), allpos, lr=True)
            np.savez_compressed(path, rows=F.rows, p=p.astype(np.float32), y=F.y, org=F.org)
        print(f"fold {F.f} open_lr ready {time.time() - t0:.0f} s", flush=True)
    opn = {F.f: np.load(OUT_DIR / f"open_lr_fold{F.f}.npz") for F in folds}
    opn0 = {F.f: np.load(OUT_DIR / f"open_fold{F.f}.npz") for F in folds}
    R = Rows(folds)
    out = {"design": "docs/stage4_comparator_design.md section 9.3, run (i)", "alpha": {}}
    # ranking of the open-loop p_TP: pooled and within organizations (>= 50 incidents, >= 5 TP and non-TP)
    p_lr = np.concatenate([opn[F.f]["p"][:, TP] for F in folds]).astype(float)
    p_fr = np.concatenate([opn0[F.f]["p"][:, TP] for F in folds]).astype(float)
    t = R.df["tp"].to_numpy()
    org = R.df["org"].to_numpy()
    per = []
    for o, idx in pd.Series(np.arange(len(org))).groupby(org):
        i = idx.to_numpy()
        if len(i) >= 50 and 5 <= t[i].sum() <= len(i) - 5:
            per.append((roc_auc_score(t[i], p_lr[i]), roc_auc_score(t[i], p_fr[i])))
    per = np.array(per)
    d = per[:, 0] - per[:, 1]
    rng = np.random.default_rng(0)
    w = rng.poisson(1.0, size=(N_BOOT, len(d)))
    bd = (w @ d) / np.maximum(w.sum(1), 1)
    out["tp_auc"] = {"pooled_lr": round(float(roc_auc_score(t, p_lr)), 4),
                     "pooled_frozen": round(float(roc_auc_score(t, p_fr)), 4),
                     "within_org_lr": round(float(per[:, 0].mean()), 4),
                     "within_org_frozen": round(float(per[:, 1].mean()), 4), "orgs": int(len(per)),
                     "within_org_lr_minus_frozen": [round(float(d.mean()), 4)]
                     + [round(float(x), 4) for x in np.percentile(bd, [2.5, 97.5])]}
    print(out["tp_auc"], flush=True)
    for a in ALPHAS:
        c = C_BET[a]
        g, gl = fold_grids(folds, opn, a)
        base = run_key(a, "betting", 0.0, "open", 0, c, "open")
        key = base + "_lr"
        if not (RUN_DIR / f"{key}.npz").exists():
            res = [simulate(F, opn[F.f]["p"].astype(float), g[F.f], a, "betting", 0.0, "open", 0, c, gl[F.f], lr=True)
                   for F in folds]
            np.savez_compressed(RUN_DIR / f"{key}.npz", closed=np.concatenate([x["closed"] for x in res]),
                                audited=np.concatenate([x["audited"] for x in res]),
                                p=np.concatenate([x["p"] for x in res]))
            pd.concat([x["orgs"].assign(fold=F.f) for F, x in zip(folds, res)]).to_parquet(RUN_DIR / f"{key}.parquet")
        A = out["alpha"][str(a)] = {"grids_lr": {str(k): v for k, v in g.items()}}
        sets = {}
        for name, k in [("frozen", base), ("lr", key)]:
            r, recs = load_run(k)
            tab = org_table(R, r, recs, 0.0)
            b = tab[tab["n"] >= BIG]
            sets[name] = set(b.loc[b["on"], "org"])
            s_ = band_summary(tab, a)[f"n {BIG}+"]
            tpc = b["tpc"].to_numpy(float)
            A[name] = {**{x: s_[x] for x in ["switched_on", "labels_to_on_median", "closed_share_after_on", "tp_closed",
                                               "risk_pooled", "risk_org_ci", "orgs_sig_over_alpha"]},
                       "orgs_over_alpha_holm": holm_over(b, a),
                       "missed_per_1000": round(float(1000 * b["tp_hidden"].sum() / max(b["n"].sum(), 1)), 4),
                       "worst_org": int(b["org"].to_numpy()[np.argmax(tpc)]) if tpc.sum() else None,
                       "worst_org_share_of_closed_tps": round(float(tpc.max() / tpc.sum()), 4) if tpc.sum() else None}
        u = sets["frozen"] | sets["lr"]
        A["jaccard_switched_on"] = round(len(sets["frozen"] & sets["lr"]) / max(len(u), 1), 4)
        if a == 0.01:   # text rule of section 9.3 (against C1: 119 switched on)
            lr_ = A["lr"]
            A["text_rule"] = {"jaccard_ge_0.9": A["jaccard_switched_on"] >= 0.9,
                              "switched_on_within_10pct_of_119": abs(lr_["switched_on"] - 119) <= 11.9,
                              "upper_bound_le_alpha": lr_["risk_org_ci"] is not None and lr_["risk_org_ci"][1] <= a,
                              "worst_org_40_60pct": lr_["worst_org_share_of_closed_tps"] is not None
                              and 0.4 <= lr_["worst_org_share_of_closed_tps"] <= 0.6}
            A["text_rule"]["C1_holds_with_lr"] = all(A["text_rule"].values())
        print(a, json.dumps(A), f"{time.time() - t0:.0f} s", flush=True)
    assert digest() == before, "frozen open-loop scores changed"
    out["seconds"] = round(time.time() - t0, 1)
    (RESULTS_DIR / "lifecycle_lr.json").write_text(json.dumps(out, indent=1, default=float), encoding="utf-8")
    print("done", out["seconds"], "s")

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
    elif cmd == ["forecast_split"]:
        forecast_split_main()
    elif cmd == ["a2"]:
        a2_main()
    elif cmd[:1] == ["b"]:
        b_main(cmd[1] if len(cmd) > 1 else None)
    elif cmd == ["b_readout"]:
        b_readout()
    elif cmd == ["detector"]:
        detector2_main()
    elif cmd == ["trigger_posthoc"]:
        trigger_main()
    elif cmd == ["c_devcheck"]:
        c_main("train")
    elif cmd == ["lr"]:
        lr_main()
    elif cmd == ["c_devcheck_lr"]:
        c_main("train", lr=True)
    elif cmd == ["c_devcheck_thin"]:
        c_main("train_thin")
    elif cmd == ["c_smoke"]:
        c_main("test_smoke")
    elif cmd == ["test_run"]:
        c_main("test")
    else:
        raise SystemExit(__doc__)
