"""Synthetic checks of the partial-pooling model (docs/stage5_partial_pooling_design.md)."""
import numpy as np

from src.partial_pooling import BLOCKS, SUBSETS, Fit, Keys, block_columns, hierarchical_from, shapley_from, softmax


def synthetic(n=20000, n_org=80, n_det=60, seed=0, s_org=1.5, s_det=1.0):
    rng = np.random.default_rng(seed)
    org = rng.integers(0, n_org, n)
    det = rng.integers(0, n_det, n)
    a = rng.normal(0, s_org, (n_org, 3))
    b = rng.normal(0, s_det, (n_det, 3))
    p = softmax(a[org] + b[det])
    y = (rng.random(n)[:, None] > np.cumsum(p, 1)).sum(1)
    return org, det, y


def test_detector_block_needs_two_organizations():
    org = np.array([0, 0, 1, 1, 2])
    det = np.array([5, 6, 5, 7, 8])                       # set 5 in two orgs, 6 / 7 / 8 in one each
    keys = Keys(org, det)
    cols = block_columns(keys, np.arange(5), "det")
    assert list(cols) == [keys.det[0]]


def test_shapley_additive_blocks():
    # additive reductions: org 0.6, det 0.3, pair 0.1 -> shares 0.6 / 0.3 / 0.1
    red = {"org": 0.6, "det": 0.3, "pair": 0.1}
    ll = {s: 1.0 - sum(red[b] for b in s) for s in SUBSETS}
    sh = shapley_from(ll)
    assert all(np.isclose(sh[b], red[b]) for b in BLOCKS)


def test_fit_recovers_order_of_effects_and_marginal_prediction():
    org, det, y = synthetic()
    keys = Keys(org, det)
    rows = np.arange(len(y))
    fit_rows, new = rows[org < 70], rows[org >= 70]            # organizations 70-79 never seen
    f = Fit(keys, y, fit_rows, ("org", "det"), {"org": 1.0, "det": 1.0})
    assert f.converged
    p = f.proba(new)
    assert np.allclose(p.sum(1), 1)
    # marginal prediction differs from the median-tenant (a = 0) prediction for unseen organizations
    from src.partial_pooling import design
    eta0 = f.model.decision_function(design(keys, f.cols, new, f.blocks, f.scales))
    assert np.abs(p - softmax(eta0)).max() > 1e-3
    # the organization effects are estimated with a larger spread than the detector-set effects (s_org > s_det)
    assert f.effects("org").std() > f.effects("det").std()


def _oof_ll(org, det, y):
    from src.partial_pooling import decomposition
    keys = Keys(org, det)
    rows = np.arange(len(y))
    fold = np.random.default_rng(9).integers(0, 5, len(y))
    _, per_inc, _, _ = decomposition(keys, y, fold, rows, org, None, passes=1)
    return {s: v.sum() for s, v in per_inc.items()}


def _world(kind, rng, n=12000, n_org=40, n_det=30):
    org, det = rng.integers(0, n_org, n), rng.integers(0, n_det, n)      # every detector set in many organizations
    if kind == "org":
        eta = rng.normal(0, 2.0, (n_org, 3))[org]
    elif kind == "det":
        eta = rng.normal(0, 2.0, (n_det, 3))[det]
    else:                                                                   # pure interaction: cell effects only
        eta = rng.normal(0, 2.0, (n_org, n_det, 3))[org, det]
    p = softmax(eta)
    return org, det, (rng.random(n)[:, None] > np.cumsum(p, 1)).sum(1)


def test_hierarchical_split_recovers_known_worlds():
    rng = np.random.default_rng(4)
    org, det, y = _world("org", rng)
    h = hierarchical_from(_oof_ll(org, det, y))
    assert h["org"] > 0.85 and abs(h["det"]) < 0.05
    org, det, y = _world("det", rng)
    ll = _oof_ll(org, det, y)
    h = hierarchical_from(ll)
    assert h["det"] > 0.85 and abs(h["pair"]) < 0.1
    # the reason for v4: the three-block Shapley split credits the nested pair block in a detector-only world
    assert shapley_from(ll)["pair"] > 0.3


def test_hierarchical_split_keeps_a_pure_interaction():
    rng = np.random.default_rng(5)
    org, det, y = _world("pair", rng, n=12000, n_org=20, n_det=10)          # about 60 incidents per cell
    h = hierarchical_from(_oof_ll(org, det, y))
    assert h["pair"] > 0.5


def test_marginal_prediction_for_unseen_pair():
    org, det, y = synthetic(seed=2)
    keys = Keys(org, det)
    rows = np.arange(len(y))
    unseen_pair = (org == 0) & (det == 0)
    f = Fit(keys, y, rows[~unseen_pair], ("org", "det", "pair"), {"org": 1.0, "det": 1.0, "pair": 1.0})
    from src.partial_pooling import design
    new = rows[unseen_pair]
    p = f.proba(new)
    eta0 = f.model.decision_function(design(keys, f.cols, new, f.blocks, f.scales))
    assert np.abs(p - softmax(eta0)).max() > 1e-4 and np.allclose(p.sum(1), 1)
