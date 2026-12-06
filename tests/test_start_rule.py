"""Start rules of src.start_rule on toy development data."""
import numpy as np

from src.auto_close import Q_MAX, Q_STEP
from src.group_close import start_index
from src.start_rule import certify_from, start_points, wiens_fallback


def toy(n, tp_rate, seed=0):
    rng = np.random.default_rng(seed)
    s = rng.random(n)
    return s, rng.random(n) < tp_rate * (0.2 + 2 * s)


def test_r0_matches_group_close_start_index():
    s, tp = toy(20000, 0.01)
    grid, js = start_points(s, tp, 9000, 0.01, 0.0125)
    ref_grid = np.unique(np.quantile(s, np.arange(Q_STEP, Q_MAX + 1e-12, Q_STEP)))
    assert np.allclose(grid, ref_grid)
    assert js["R0"] == start_index(s, tp, ref_grid, 9000, 0.01, 0.0125)


def test_r3_falls_back_to_r2_when_r0_has_no_start():
    # zero TPs and a small calibration: power > 0 only at points with >= 477 predicted closings, never >= 0.5 here
    s = np.linspace(0, 1, 4000)
    tp = np.zeros(4000, bool)
    tp[::150] = True                                         # a TP share of about 0.7%: power low everywhere
    _, js = start_points(s, tp, 1500, 0.01, 0.0083)
    assert js["R0"] == -1 and js["R2"] >= 0 and js["R3"] == js["R2"]


def test_r2_tie_break_takes_the_most_closing_point():
    s = np.linspace(0, 1, 50000)
    tp = np.zeros(50000, bool)                               # no TP: power rounds to 1 at many points
    grid, js = start_points(s, tp, 50000, 0.01, 0.1)
    n = np.searchsorted(np.sort(s), grid, side="right")
    assert js["R2"] == len(grid) - 1 and n[js["R2"]] == n.max()


def test_start_order_and_r4_identities():
    s, tp = toy(20000, 0.01)
    grid, js = start_points(s, tp, 9000, 0.01, 0.0125)
    assert js["R2"] <= js["R0"] <= js["R1"]                  # j2 <= j0 <= j1 (closed counts non-decreasing)
    assert js["R0"] >= 0 and js["R3"] == js["R0"]
    cs, ctp = toy(9000, 0.01, seed=2)
    # R4 equals R0 when the two starts coincide, and R3 (= R2 at full delta) without an R0 point
    assert wiens_fallback(cs, ctp, grid, js["R0"], js["R0"], 0.01, 0.0125) == certify_from(cs, ctp, grid, js["R0"], 0.01, 0.0125)
    assert wiens_fallback(cs, ctp, grid, js["R2"], -1, 0.01, 0.0125) == certify_from(cs, ctp, grid, js["R2"], 0.01, 0.0125)
    # with j2 < j0, R4 never certifies a threshold beyond what the full-delta R0 sequence reaches
    t4 = wiens_fallback(cs, ctp, grid, max(js["R0"] - 40, 0), js["R0"], 0.01, 0.0125)
    t0 = certify_from(cs, ctp, grid, js["R0"], 0.01, 0.0125)
    assert t4 is None or t0 is None or t4 <= t0


def test_certify_from_none_without_start():
    s, tp = toy(5000, 0.01)
    assert certify_from(s, tp, np.array([0.1, 0.2]), -1, 0.01, 0.1) is None
