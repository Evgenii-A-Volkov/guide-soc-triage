"""Checks of the stage-4 per-group threshold code (src.group_close): the rejection count against the binomial
p-value, the development start, and a simulation that the per-group certificate keeps P(group risk > alpha) <= delta
on i.i.d. data whose risk is not monotone at the lowest scores (confident TPs at the bottom).

Usage (from the repository root):  python -m pytest tests
"""
import numpy as np
from scipy.stats import binom

from src.group_close import certify_dev, reject_count, split_draw


def test_reject_count_is_the_largest_rejecting_count():
    alpha, delta = 0.01, 0.0125
    for m in [10, 300, 437, 1000, 5000, 20000]:
        c = int(reject_count(np.array([m]), alpha, delta)[0])
        if c >= 0:
            assert binom.cdf(c, m, alpha) <= delta
        assert binom.cdf(c + 1, m, alpha) > delta
    assert reject_count(np.array([0]), alpha, delta)[0] == -1


def risk_curve(s):
    """True P(TP | score s): a bump of confident TPs at the very bottom, then increasing."""
    return np.where(s < 0.01, 0.004, 0.0005 + 0.05 * s ** 2)


def population_risk(t):
    """TP share among {s <= t} for s ~ U(0, 1) under risk_curve (numerical integral)."""
    x = np.linspace(0, t, 20001)
    return float(np.trapezoid(risk_curve(x), x) / t) if t > 0 else 0.0


def test_certificate_validity_simulation():
    rng = np.random.default_rng(1)
    alpha, delta, n_cal, n_dev = 0.01, 0.05, 20000, 40000
    over, certified = 0, 0
    for _ in range(200):
        s_dev = rng.random(n_dev)
        tp_dev = rng.random(n_dev) < risk_curve(s_dev)
        s = rng.random(n_cal)
        tp = rng.random(n_cal) < risk_curve(s)
        t, info = certify_dev(s, tp, s_dev, tp_dev, alpha, delta)
        if t is None:
            continue
        certified += 1
        over += population_risk(t) > alpha
    assert certified >= 120                      # the development start makes the certificate usable
    assert over / 200 <= delta + 0.035           # 200 draws: Monte Carlo slack


def test_split_draw_by_cluster_keeps_clusters_whole():
    rng = np.random.default_rng(0)
    clusters = rng.integers(0, 3000, 300000)
    import src.group_close as g
    old = g.N_CAL, g.DEV_SIZE
    g.N_CAL, g.DEV_SIZE = 30000, 60000
    try:
        cal, dev, ev = split_draw(rng, len(clusters), clusters)
    finally:
        g.N_CAL, g.DEV_SIZE = old
    assert not (cal & dev).any() and not (cal & ev).any() and not (dev & ev).any()
    for part in [cal, dev, ev]:
        inside = np.unique(clusters[part])
        assert not np.isin(clusters[~part], inside).any()
    assert cal.sum() >= 30000 and dev.sum() >= 60000


def test_binom_cdf_real_matches_integer_binomial():
    from src.cluster_close import binom_cdf_real
    for n in [1, 10, 237, 5000]:
        for k in [0, 1, 3, 9]:
            if k <= n:
                assert np.isclose(binom_cdf_real(k, n, 0.01), binom.cdf(k, n, 0.01), rtol=1e-9, atol=1e-12)
    assert binom_cdf_real(0, 0, 0.01) == 1.0


def test_rho_near_zero_on_independent_data():
    """Independent TPs (no organization effect): the measured intra-organization correlation is about 0, so the
    design effect stays about 1 even for large organizations."""
    from src.cluster_close import rho_curve
    rng = np.random.default_rng(0)
    org = rng.integers(0, 400, 200000)
    s = rng.random(200000)
    tp = rng.random(200000) < 0.02
    grid = np.quantile(s, np.arange(0.05, 0.96, 0.05))
    rho = rho_curve(s, tp, org, grid, np.random.default_rng(1))
    m = 200000 / 400
    assert np.all(1 + (m - 1) * rho < 2.0)
