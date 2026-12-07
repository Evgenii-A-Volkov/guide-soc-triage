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


def test_product_backoff_is_the_chain_backoff_and_readings():
    from src.baselines import hierarchy
    from src.partial_pooling import product_backoff, reading_cap_and_shrinkage, reading_unseen, removed
    rng = np.random.default_rng(1)
    prior = np.array([0.5, 0.3, 0.2])
    lv = {"org": rng.integers(0, 20, (6, 3)).astype(float), "sig": rng.integers(0, 20, (6, 3)).astype(float),
          "org_sig": np.zeros((6, 3))}                     # unseen pairs: the chain is its back-off
    h = hierarchy(lv, prior, 5.0)
    assert np.allclose(product_backoff(h["org"], h["sig"], prior), h["org_sig"])
    assert reading_unseen(0.002, 0.0002, 0.0018) == "the jointly fitted additive back-off produces the gain"
    assert reading_unseen(0.002, 0.0016, 0.001) == "the per-block shrinkage of the separate rates produces the gain"
    assert reading_unseen(0.002, 0.001, 0.001) == "unread" and reading_unseen(-0.001, 0, 0) == "unread"
    assert removed(-0.002, -0.02) == 0.9 and removed(-0.01, 0.001) is None
    d = lambda ba, cb, conv=True: {"removed_B_A": ba, "removed_C_B": cb, "converged_B": conv, "converged_C": conv}
    r = reading_cap_and_shrinkage([d(0.1, 0.9), d(0.05, 0.85), d(0.2, 0.1)])
    assert r["cap"] == "not the cap" and r["shrinkage"] == "the detector-set shrinkage causes the deficit"
    r = reading_cap_and_shrinkage([d(0.9, None), d(0.85, 0.1), d(0.2, 0.2, False)])
    assert r["cap"] == "the iteration cap, not the shrinkage" and r["shrinkage"] == "unread"
    assert reading_cap_and_shrinkage([d(0, 0.1), d(0, 0.2), d(0, 0.9)])["shrinkage"] == "not the shrinkage"
    assert reading_cap_and_shrinkage([d(0, 0.5), d(0, 0.9), d(0, 0.1)])["shrinkage"].startswith("partly")


def test_proba_without_pair_averaging_keeps_org_averaging():
    from src.partial_pooling import design
    org, det, y = synthetic(n=6000, n_org=30, n_det=20)
    keys = Keys(org, det)
    rows = np.arange(len(y))
    held_pair = (org == 0) & (det == 0)                     # organization 0 and set 0 seen, their pair not
    fit_rows = rows[(org < 25) & ~held_pair]
    f = Fit(keys, y, fit_rows, BLOCKS, {"org": 1.0, "det": 1.0, "pair": 1.0})
    new_pair, new_org = rows[held_pair], rows[org >= 25][:50]
    eta = f.model.decision_function(design(keys, f.cols, new_pair, f.blocks, f.scales))
    assert np.allclose(f.proba(new_pair, average=("org",)), softmax(eta))         # pair averaging dropped
    assert not np.allclose(f.proba(new_pair), softmax(eta))                       # the default averages it
    eta_o = f.model.decision_function(design(keys, f.cols, new_org, f.blocks, f.scales))
    assert not np.allclose(f.proba(new_org, average=("org",)), softmax(eta_o))    # organization averaging kept


def test_block_effects_at_and_double_count_reading():
    from src.partial_pooling import block_effects_at, reading_mechanism
    org, det, y = synthetic(n=6000, n_org=30, n_det=20)
    keys = Keys(org, det)
    rows = np.arange(len(y))
    f = Fit(keys, y, rows[org < 25], ("org",), {"org": 1.0})
    e = block_effects_at(f, "org", keys.org)
    i = int(np.flatnonzero(org < 25)[0])
    col = np.searchsorted(f.cols["org"], keys.org[i])
    assert np.allclose(e[i], f.effects("org")[col])
    assert np.isnan(e[org >= 25]).all() and not np.isnan(e[org < 25]).any()
    assert reading_mechanism({"TP vs BP": 0.5, "FP vs BP": 0.3}, {"TP vs BP": -0.1, "FP vs BP": 0.2}).startswith("the product double")
    assert reading_mechanism({"TP vs BP": -0.5, "FP vs BP": 0.3}, {"TP vs BP": 0.1, "FP vs BP": 0.2}) == "unread"
    assert reading_mechanism({"TP vs BP": 0.1, "FP vs BP": -0.1}, {"TP vs BP": 0.4, "FP vs BP": -0.3}).startswith("the product's divisor")


def test_logodds_decomposition_is_exact():
    from src.partial_pooling import block_effects_at, contrast, product_backoff
    org, det, y = synthetic(n=6000, n_org=20, n_det=10)
    keys = Keys(org, det)
    rows = np.arange(len(y))
    fo, fd = Fit(keys, y, rows, ("org",), {"org": 3.0}), Fit(keys, y, rows, ("det",), {"det": 1.0})
    fj = Fit(keys, y, rows, ("org", "det"), {"org": 3.0, "det": 1.0})
    prior = np.bincount(y, minlength=3) / len(y)
    r = rows[~np.isnan(block_effects_at(fd, "det", keys.det)[:, 0])][:200]
    p3, p4 = product_backoff(fo.proba(r), fd.proba(r), prior), fj.proba(r)
    ao, bd = block_effects_at(fo, "org", keys.org[r]), block_effects_at(fd, "det", keys.det[r])
    aj, bj = block_effects_at(fj, "org", keys.org[r]), block_effects_at(fj, "det", keys.det[r])
    mo, md, mj = fo.model.intercept_, fd.model.intercept_, fj.model.intercept_
    a, b = 2, 0
    t = (contrast(ao, a, b) - contrast(aj, a, b) + contrast(bd, a, b) - contrast(bj, a, b)
         + (mo[a] - mo[b]) + (md[a] - md[b]) - np.log(prior[a] / prior[b]) - (mj[a] - mj[b]))
    lhs = np.log(p3[:, a] / p3[:, b]) - np.log(p4[:, a] / p4[:, b])
    assert np.allclose(lhs, t, atol=1e-8)


def test_calibration_recovers_shift_and_product_readings():
    from src.partial_pooling import apply_calibration, fit_calibration, group_mean_effects, reading_product
    rng = np.random.default_rng(3)
    logits = rng.normal(0, 1.5, (20000, 3))
    true_d = np.array([0.0, 0.8, -0.5])
    p = softmax(1.3 * logits + true_d)
    y = (rng.random(len(p))[:, None] > np.cumsum(p, 1)).sum(1)
    tau, d = fit_calibration(logits, y, scale=True)
    assert abs(tau - 1.3) < 0.08 and np.allclose(d, true_d, atol=0.08)
    assert np.allclose(apply_calibration(logits, 1.0, np.zeros(3)), softmax(logits))
    g = group_mean_effects(np.array([0, 0, 1]), np.array([[1.0, 2, 3], [3, 4, np.nan], [5, 5, 5]]), np.array([1, 0, 7]))
    assert np.allclose(g, [[5, 5, 5], [2, 3, 1.5], [0, 0, 0]])
    from src.partial_pooling import crossfit, fe_slope
    fold = np.repeat(np.arange(5), 4000)
    mask = np.ones(len(fold), bool)
    y2 = y.copy()
    y2[fold == 0] = 2                                        # fold 0 labels are all class 2
    q, params = crossfit(logits, y2, fold, mask)
    d0 = [p_["delta"] for p_ in params if p_["fold"] == 0][0]
    d1 = [p_["delta"] for p_ in params if p_["fold"] == 1][0]
    assert d1[2] > d0[2]                                    # fold 0's delta never sees fold 0's (all-2) labels
    assert abs(d0[1] - true_d[1]) < 0.15 and abs(d0[2] - true_d[2]) < 0.15
    x = rng.normal(size=1000)
    assert fe_slope(x, 2 * x + np.repeat([0.0, 5.0], 500), np.repeat([0, 1], 500))[0] == 2.0
    assert reading_product(False, {}, True) == ["the product is not shown to be worse in log-loss"]
    base = {"L": 0.1, "LS": 0.2, "Lb": 0.2, "C+L": 0.2}
    assert reading_product(True, {**base, "L": 0.8}, True) == ["a level (intercept / divisor) artefact"]
    assert reading_product(True, {**base, "Lb": 0.75}, True) == ["the detector-set-only fit's shrinkage target (a size-dependent level)"]
    assert reading_product(True, {**base, "C+L": 0.6}, True) == ["the product's departure equals the other key's average carried by each separate rate"]
    assert reading_product(True, {**base, "C+L": 0.6}, False)[0].endswith("candidate untested")
    assert reading_product(True, base, True)[0].startswith("unread (stop rule")
