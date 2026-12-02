"""Checks of the stage-3 threshold code (src.auto_close): closed counts vs brute force, the binomial p-value vs the
Clopper-Pearson bound, fixed-sequence stopping, and a simulation that the certified threshold keeps
P(population risk > alpha) <= delta on i.i.d. data with a known risk curve.

Usage (from the repository root):  python -m pytest tests
"""
import numpy as np
from scipy.stats import beta

from src.auto_close import binom_pvalue, closed_counts, fixed_sequence, n_min, per_group_risk


def test_closed_counts_brute_force():
    rng = np.random.default_rng(0)
    s, tp = rng.random(500), rng.random(500) < 0.2
    grid = np.sort(rng.random(30))
    n, k = closed_counts(s, tp, grid)
    for g, nn, kk in zip(grid, n, k):
        assert nn == (s <= g).sum() and kk == (tp & (s <= g)).sum()


def test_pvalue_matches_clopper_pearson():
    alpha, delta = 0.01, 0.1
    for n in [50, 230, 1000, 5000]:
        for k in range(0, 15):
            ub = beta.ppf(1 - delta, k + 1, n - k)
            assert (binom_pvalue(np.array([k]), np.array([n]), alpha)[0] <= delta) == (ub <= alpha + 1e-12)
    assert binom_pvalue(np.array([0]), np.array([0]), alpha)[0] == 1.0


def test_n_min():
    assert n_min(0.001) == 2302 and n_min(0.005) == 460 and n_min(0.01) == 230
    assert (1 - 0.01) ** n_min(0.01) <= 0.1 < (1 - 0.01) ** (n_min(0.01) - 1)


def test_fixed_sequence_stops_at_first_failure():
    # 1000 safe incidents (score 0.1) then 100 TPs (score 0.9): any threshold above 0.9 fails
    s = np.r_[np.full(1000, 0.1), np.full(100, 0.9)]
    tp = np.r_[np.zeros(1000, bool), np.ones(100, bool)]
    last, n, k, p = fixed_sequence(s, tp, np.array([0.05, 0.2, 0.95, 0.2]), 0.01, 0.1)
    assert last == -1 and p[0] == 1.0                       # first step closes nothing -> stop at once
    last, *_ = fixed_sequence(s, tp, np.array([0.2, 0.95, 0.99]), 0.01, 0.1)
    assert last == 0


def test_guarantee_holds_in_simulation():
    """P(TP | score) = score / 5 on uniform scores: population risk R(lam) = lam / 10. Certify alpha = 1% (true
    boundary lam* = 0.1) on 3,000 calibration points, 400 times; violations R(lam_hat) > alpha <= delta + noise."""
    rng = np.random.default_rng(1)
    alpha, delta = 0.01, 0.1
    grid = np.linspace(0.02, 0.5, 97)
    over = 0
    for _ in range(400):
        s = rng.random(3000)
        tp = rng.random(3000) < s / 5
        last, *_ = fixed_sequence(s, tp, grid, alpha, delta)
        over += last >= 0 and grid[last] / 10 > alpha
    assert over / 400 <= delta + 0.04


def test_per_group_chance_level():
    rng = np.random.default_rng(2)
    g = rng.integers(0, 50, 50000)
    tp = rng.random(50000) < 0.01
    r = per_group_risk(np.ones(50000, bool), tp, g, 0.01, 200)
    assert r["groups"] == 50 and abs(r["groups_over_alpha"] - r["chance_level_over_alpha"]) < 12
