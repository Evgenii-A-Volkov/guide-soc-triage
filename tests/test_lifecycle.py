"""Checks of the lifecycle code (src.lifecycle): the betting test's type-I error on i.i.d. Bernoulli streams at the
null boundary, the zero-TP floor, the switch-off test, the threshold grid, and the day loop of the simulator on a
toy fold (labels enter only after the last day; closing starts the day after certification; the global rule closes
from day one).

Usage (from the repository root):  python -m pytest tests
"""
import numpy as np
import pandas as pd

from src.lifecycle import C_BET, DELTA, LOOKS, TP, Bet, OffTest, global_threshold, grid_from, simulate


def test_betting_floors_with_zero_tps():
    # ln(10) / ln(1 + c alpha / (1 - alpha)): 254.4 at 1% (c = 0.9), 88.6 at 5% (c = 0.5); exact-test floors 230 / 45
    for alpha, floor in [(0.01, 255), (0.05, 89)]:
        b = Bet(alpha, C_BET[alpha])
        n = 0
        while b.logk < np.log(1 / DELTA):
            b.step(0.0)
            n += 1
        assert n == floor


def test_betting_type_one_error_at_the_boundary():
    rng = np.random.default_rng(1)
    hits = 0
    for _ in range(2000):
        b = Bet(0.05, 0.9)
        for x in rng.random(600) < 0.05:
            b.step(float(x))
            if b.logk >= np.log(1 / DELTA):
                hits += 1
                break
    assert hits / 2000 <= DELTA + 0.02


def test_off_test_valid_at_the_boundary_and_fires_on_tps():
    rng = np.random.default_rng(2)
    eps, a = 0.05, 0.01
    hits = 0
    for _ in range(1000):
        t = OffTest(a)
        for _ in range(3000):
            audited = rng.random() < eps
            t.step((float(rng.random() < a) / eps) if audited else 0.0)
            if t.crossed():
                hits += 1
                break
    assert hits / 1000 <= DELTA + 0.03
    t = OffTest(a)
    for _ in range(50):
        t.step(0.0)
    t.step(1 / eps)
    t.step(1 / eps)
    assert t.crossed()


def test_grid_and_global_threshold():
    rng = np.random.default_rng(3)
    p = rng.random(200000)
    y = np.where(rng.random(200000) < 0.02 * p, TP, 0)       # P(TP | p) = 0.02 p, TP share among p <= t = 0.01 t
    g = grid_from(p, y, 0.01)
    assert len(g) == 3 and g[0] < g[1] < g[2]
    for lam, f in zip(g, [0.1, 0.25, 0.5]):
        c = p <= lam
        assert (y[c] == TP).mean() <= f * 0.01
    assert global_threshold(p, y, g, 0.01) == g[-1]


class ToyFold:
    """Two organizations, days 0-9, 300 incidents per day each; org A never TP and scored 0, org B all TP-free
    at score 0 too but with a 5% TP rate."""

    def __init__(self, seed=0):
        rng = np.random.default_rng(seed)
        n_day = 300
        days = np.repeat(np.arange(10), n_day * 2)
        org = np.tile(np.r_[np.zeros(n_day, int), np.ones(n_day, int)], 10)
        y = np.where((org == 1) & (rng.random(len(org)) < 0.05), TP, 0)
        self.rows = np.arange(len(org))
        self.org, self.y = org, y
        self.first = days
        self.last = days
        self.dday = days
        self.vday = days + 1


def toy_p(F):
    p = np.zeros((len(F.rows), 3))
    p[:, 0] = 1.0
    return p


def test_simulator_switches_on_the_safe_org_only_and_after_its_labels():
    F = ToyFold()
    r = simulate(F, toy_p(F), [0.5], 0.01, "betting", 0.0, "open", 0)
    rec = r["orgs"].set_index("org")
    # org A: 300 zero-TP labels per day, visible the next day; 255 needed -> certified at the end of day 0, on day 1
    assert rec.loc[0, "on_day"] == 1
    assert rec.loc[0, "labels_at_on"] >= 255
    assert np.isnan(rec.loc[1, "on_day"])
    assert not r["closed"][F.org == 1].any()
    assert not r["closed"][(F.org == 0) & (F.dday < 1)].any()
    assert r["closed"][(F.org == 0) & (F.dday >= 1)].all()


def test_peeking_and_global_rules():
    F = ToyFold()
    g = simulate(F, toy_p(F), [0.5], 0.01, "global", 0.0, "open", 0, lam_global=0.5)
    assert g["closed"].all()
    pk = simulate(F, toy_p(F), [0.5], 0.01, "peeking", 0.0, "open", 0)
    rec = pk["orgs"].set_index("org")
    assert rec.loc[0, "on_day"] == 1                 # 300 zero-TP labels after day 0 pass the exact test at once
    assert np.isnan(rec.loc[1, "on_day"])


def test_audits_feed_the_off_test():
    F = ToyFold()
    F.y = np.where((F.org == 0) & (F.dday >= 3) & (np.arange(len(F.org)) % 5 == 0), TP, F.y)   # A turns 20% TP
    r = simulate(F, toy_p(F), [0.5], 0.01, "betting", 0.05, "open", 0)
    rec = r["orgs"].set_index("org")
    assert rec.loc[0, "on_day"] == 1
    assert rec.loc[0, "off_day"] <= 9
    assert r["audited"].sum() > 0 and not r["audited"][~r["closed"]].any()
    assert isinstance(r["orgs"], pd.DataFrame)


def test_bonferroni_waits_longer_than_peeking():
    F = ToyFold()
    bf = simulate(F, toy_p(F), [0.5], 0.01, "bonferroni", 0.0, "open", 0)
    rec = bf["orgs"].set_index("org")
    # delta / 18 needs ln(0.1 / 18) / ln(0.99) = 517 zero-TP labels: 600 by the end of day 1 -> on day 2
    assert LOOKS == 18 and rec.loc[0, "on_day"] == 2
    fx = simulate(F, toy_p(F), [0.5], 0.01, "fixed", 0.0, "open", 0)
    rec = fx["orgs"].set_index("org")
    # fixed-n: one test at 460 labels (end of day 1: 600 >= 460) -> on day 2; org B fails once and never switches on
    assert rec.loc[0, "on_day"] == 2 and bool(rec.loc[1, "fixed_failed"])


def test_off_test_with_the_law_grid_is_valid_at_the_null():
    # iteration-2 bet grid (results/lifecycle_law.json, alpha 1%): false switch-off <= delta at r = alpha, eps 1% / 5%
    grid = [0.01, 0.03, 0.09, 0.2699, 0.8097, 2.4292, 7.2876, 21.8627]
    rng = np.random.default_rng(4)
    for eps in [0.01, 0.05]:
        hits = 0
        for _ in range(400):
            t = OffTest(0.01, grid)
            for _ in range(5000):
                audited = rng.random() < eps
                t.step((float(rng.random() < 0.01) / eps) if audited else 0.0)
                if t.crossed():
                    hits += 1
                    break
        assert hits / 400 <= DELTA + 0.04


def test_injection_flips_only_inside_the_window_and_scope():
    from src.lifecycle import injection_plan
    F = ToyFold()
    F.sig = np.arange(len(F.rows)) % 3
    F.y = np.zeros(len(F.rows), int)                         # both organizations safe
    recs = pd.DataFrame({"org": [0, 1], "on_day": [1.0, 1.0]})
    base_t = pd.DataFrame({"org": [0, 1], "closed": [100, 100], "risk": [0.0, 0.0]})
    rng = np.random.default_rng(0)
    y, events = injection_plan(F, recs, base_t, 0.01, rng)
    assert len(events) == 2
    for ev in events:
        idx = ev["idx"]
        assert (F.org[idx] == ev["org"]).all()
        assert ((F.dday[idx] >= ev["onset"]) & (F.dday[idx] < ev["onset"] + ev["dur"])).all()
        assert ev["onset"] >= 2
        if ev["scope"] == "top set":
            assert len(np.unique(F.sig[idx])) <= 1
        assert (y[idx] == TP).all()
    flipped = np.concatenate([ev["idx"] for ev in events])
    assert (y[np.setdiff1d(np.arange(len(y)), flipped)] == 0).all()


class ToySets(ToyFold):
    """ToyFold with detector sets for org A: 's1' always; one 's2' incident per day from day 3 (a set first seen after
    switch-on, day 1); one 's3' incident on day 0 (before switch-on) and one per day from day 5."""

    def __init__(self):
        super().__init__()
        sig = np.array(["s1"] * len(self.rows), dtype=object)
        a = np.flatnonzero(self.org == 0)
        for d in range(10):
            rows_d = a[self.dday[a] == d]
            if d >= 3:
                sig[rows_d[0]] = "s2"
            if d == 0 or d >= 5:
                sig[rows_d[1]] = "s3"
        self.sig = sig


def test_dynamic_scope_off_or_without_new_sets_equals_frozen():
    F = ToyFold()
    F.sig = np.array(["s1"] * len(F.rows), dtype=object)
    fz = simulate(F, toy_p(F), [0.5], 0.01, "betting", 0.0, "open", 0, scope_m=1)
    dy = simulate(F, toy_p(F), [0.5], 0.01, "betting", 0.0, "open", 0, scope_m=1, scope_dynamic=True)
    assert (fz["closed"] == dy["closed"]).all()
    assert dy["admitted"] == {}


def test_dynamic_scope_admits_a_new_set_the_day_after_its_mth_grade():
    F = ToySets()
    s2 = F.sig == "s2"
    fz = simulate(F, toy_p(F), [0.5], 0.01, "betting", 0.0, "open", 0, scope_m=1)
    assert not fz["closed"][s2].any()                         # frozen: a set first seen after switch-on never closes
    d1 = simulate(F, toy_p(F), [0.5], 0.01, "betting", 0.0, "open", 0, scope_m=1, scope_dynamic=True)
    assert not d1["closed"][s2 & (F.dday == 3)].any()         # day 3: graded; its label is visible on day 4
    assert d1["closed"][s2 & (F.dday >= 4)].all()
    d3 = simulate(F, toy_p(F), [0.5], 0.01, "betting", 0.0, "open", 0, scope_m=3, scope_dynamic=True)
    assert not d3["closed"][s2 & (F.dday <= 5)].any()         # grades of days 3, 4, 5; the third visible on day 6
    assert d3["closed"][s2 & (F.dday >= 6)].all()
    for r in (fz, d1, d3):
        assert r["orgs"].set_index("org").loc[0, "on_day"] == 1


def test_dynamic_scope_is_nested_in_the_frozen_rule():
    F = ToySets()
    s3 = F.sig == "s3"
    fz3 = simulate(F, toy_p(F), [0.5], 0.01, "betting", 0.0, "open", 0, scope_m=3)
    d3 = simulate(F, toy_p(F), [0.5], 0.01, "betting", 0.0, "open", 0, scope_m=3, scope_dynamic=True)
    fz1 = simulate(F, toy_p(F), [0.5], 0.01, "betting", 0.0, "open", 0, scope_m=1)
    assert not fz3["closed"][s3].any()                        # frozen m = 3: one pre-switch grade is not enough
    assert d3["closed"][s3 & (F.dday >= 5)].all()             # dynamic m = 3 keeps what frozen m = 1 closes
    assert (d3["closed"] >= fz1["closed"]).all()
    assert d3["closed_pre_seen"][s3 & (F.dday >= 5)].all()


def test_chain_scores_without_own_labels_is_the_org_free_chain():
    """No own label visible: the organization factor and the within levels leave p unchanged, for both org-free rules
    (the lifecycle_lr assert against proba__LR_chain rests on this)."""
    import types

    from src.few_labels import ALPHA_LR, ALPHA_ORGFREE, WITHIN_CHAIN
    from src.lifecycle import chain_scores
    from src.org_protocol import XORG_CHAIN, chain, lr_chain
    rng = np.random.default_rng(0)
    n = 6
    lv = {k: rng.integers(0, 40, size=(n, 3)).astype(float) for k in ["sig"] + XORG_CHAIN}
    prior = np.array([0.45, 0.35, 0.20])
    F = types.SimpleNamespace(lv=lv, prior=prior)
    wl = {k: np.zeros((n, 3)) for k in ["org"] + WITHIN_CHAIN}
    t = np.arange(n)
    assert np.allclose(chain_scores(F, wl, t), chain(lv, prior, ALPHA_ORGFREE))
    assert np.allclose(chain_scores(F, wl, t, lr=True), lr_chain(lv, prior, ALPHA_LR))
