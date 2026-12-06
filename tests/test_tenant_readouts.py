"""Per-organization helpers of src.tenant_readouts on toy data."""
import numpy as np

from src.tenant_readouts import eligible, org_groups, paired_orgs, per_org_auc, per_org_f1


def test_org_groups_cover_every_row_once():
    org = np.array([2, 0, 1, 0, 2, 2])
    groups = org_groups(org)
    assert sorted(np.concatenate(groups).tolist()) == list(range(len(org)))
    assert all((org[g] == o).all() for o, g in enumerate(groups))


def test_eligible_sets_follow_size_and_class_minimums():
    # org 0: 60 rows, 10 TP -> both sets; org 1: 60 rows, 2 TP -> F1 set only; org 2: 10 rows -> neither
    y = np.r_[np.full(10, 2), np.zeros(50, int), np.full(2, 2), np.zeros(58, int), np.zeros(10, int)]
    org = np.r_[np.zeros(60, int), np.ones(60, int), np.full(10, 2)]
    f1_set, auc_set = eligible(y, org_groups(org))
    assert f1_set == [0, 1] and auc_set == [0]


def test_paired_orgs_mean_shares_and_interval():
    diff = np.array([0.1, -0.1, 0.0, 0.2])
    r = paired_orgs(diff)
    assert r["mean"] == 0.05 and r["n_orgs"] == 4
    assert (r["share_higher"], r["share_lower"], r["share_tied"]) == (0.5, 0.25, 0.25)
    assert r["ci"][0] <= r["mean"] <= r["ci"][1]


def test_per_org_scores_match_direct_computation():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 3, 200)
    org = np.repeat([0, 1], 100)
    p = rng.random(200)
    groups = org_groups(org)
    from sklearn.metrics import roc_auc_score
    from src.metrics import macro_f1
    assert np.allclose(per_org_auc(y, p, groups, [0, 1]), [roc_auc_score(y[:100] == 2, p[:100]),
                                                           roc_auc_score(y[100:] == 2, p[100:])])
    pred = rng.integers(0, 3, 200)
    assert np.allclose(per_org_f1(y, pred, groups, [1]), [macro_f1(y[100:], pred[100:])])


def test_tie_bounds_against_roc_auc():
    from sklearn.metrics import roc_auc_score
    from src.tenant_readouts import tie_bounds
    rng = np.random.default_rng(1)
    t = rng.random(300) < 0.3
    s = np.round(rng.random(300), 1)                         # coarse scores -> many ties
    tied, strict, opt = tie_bounds(t, s)
    assert strict <= roc_auc_score(t, s) <= opt
    assert np.isclose(strict + tied / 2, roc_auc_score(t, s)) and np.isclose(opt - strict, tied)
