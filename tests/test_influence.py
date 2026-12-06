"""Synthetic checks of the leave-organizations-out machinery (docs/stage5_influence_design.md)."""
from itertools import combinations

import numpy as np

from src.influence import (cal_paired, dinkelbach, f_diff, f_diff_of_diffs, f_ratio, greedy_path, jackknife,
                           joint_cells, k_max, le, org_codes, gt, poisson_ci, split_paired)
from src.metrics import macro_f1, paired_bootstrap


def synthetic(n=4000, n_org=40, seed=0):
    rng = np.random.default_rng(seed)
    org = rng.integers(100, 100 + n_org, n)
    y = rng.integers(0, 3, n)
    a = np.where(rng.random(n) < 0.8, y, rng.integers(0, 3, n))
    b = np.where(rng.random(n) < 0.7, y, rng.integers(0, 3, n))
    return org, y, a, b


def test_exact_jackknife_macro_f1():
    org, y, a, b = synthetic()
    oc, ids = org_codes(org)
    X = joint_cells(oc, y, a, b)
    tot = X.sum(0)
    for o in [0, 7, 39]:
        m = oc != o
        assert np.isclose(f_diff(tot - X[o]), macro_f1(y[m], a[m]) - macro_f1(y[m], b[m]), atol=1e-12)
    assert np.isclose(f_diff(tot), macro_f1(y, a) - macro_f1(y, b), atol=1e-12)
    jk = jackknife(X, f_diff, 1, 0.0)
    assert jk["jackknife_se"] > 0


def test_diff_of_diffs():
    org, y, a, b = synthetic(seed=1)
    _, _, c, d = synthetic(seed=2)
    oc, _ = org_codes(org)
    X = joint_cells(oc, y, a, b, c, d)
    want = (macro_f1(y, a) - macro_f1(y, b)) - (macro_f1(y, c) - macro_f1(y, d))
    assert np.isclose(f_diff_of_diffs(X.sum(0)), want, atol=1e-12)


def test_poisson_ci_reproduces_paired_bootstrap():
    org, y, a, b = synthetic(seed=3)
    oc, _ = org_codes(org)
    X = joint_cells(oc, y, a, b)
    d = paired_bootstrap(y, a, b, clusters=oc, n_boot=1000)
    assert poisson_ci(X, f_diff, np.ones(len(X), bool)) == [round(d["ci_low"], 4), round(d["ci_high"], 4)]
    keep = np.ones(len(X), bool)
    keep[[3, 11]] = False
    m = keep[oc]
    d2 = paired_bootstrap(y[m], a[m], b[m], clusters=org_codes(org[m])[0], n_boot=1000)
    assert poisson_ci(X, f_diff, keep) == [round(d2["ci_low"], 4), round(d2["ci_high"], 4)]


def test_greedy_breaks_at_known_k():
    # 20 clean organizations (0 / 100) and 3 dirty ones (5 / 100): pooled 15 / 2300; a "<= 1%" claim weakens by
    # removing clean organizations and fails after 9 removals (15 / 1400 = 1.07%; 8 leave 15 / 1500 = 1.0%)
    X = np.array([[0.0, 100.0]] * 20 + [[5.0, 100.0]] * 3)
    path = greedy_path(X, np.arange(len(X)), X[:, 1], f_ratio, -1, 12, le(0.01))
    assert path["breakdown_point"]["k"] == 9
    assert path["breakdown_point"]["orgs_share"] == round(9 / 23, 5)
    assert all(st["removed"] < 20 for st in path["steps"][1:])
    assert path["steps"][1]["removed"] == 0                            # ties broken by the lowest id


def test_greedy_mean_and_dinkelbach_exact():
    d = np.array([0.5, -0.1, 0.05, 0.02, 0.01, 0.0, 0.03])
    X = np.stack([d, np.ones(len(d))], 1)
    path = greedy_path(X, np.arange(len(d)), np.ones(len(d)), f_ratio, 1, 3, gt(0.0))
    assert [st["removed"] for st in path["steps"][1:3]] == [0, 2]
    assert path["breakdown_point"]["k"] == 2                           # (-0.1 + 0.02 + 0.01 + 0.03) / 5 < 0
    rng = np.random.default_rng(0)
    a, b = rng.normal(1, 2, 12), rng.uniform(1, 5, 12)
    for k in [1, 2, 3, 4]:
        for minimize in [True, False]:
            T, s = dinkelbach(a, b, k, minimize)
            vals = {c: (a.sum() - a[list(c)].sum()) / (b.sum() - b[list(c)].sum()) for c in combinations(range(12), k)}
            best = min(vals.values()) if minimize else max(vals.values())
            assert np.isclose(s, best)


def test_paired_draws():
    rng = np.random.default_rng(5)
    clusters = org_codes(rng.integers(0, 300, 20000))[0]
    n_org = clusters.max() + 1
    removed = np.zeros(n_org, bool)
    removed[[4, 9]] = True
    r0 = np.random.default_rng(1).permutation(n_org)
    cal, ev = cal_paired(np.random.default_rng(1), clusters, removed, 2000)
    assert not (cal | ev)[removed[clusters]].any()
    kept_order = [u for u in r0 if not removed[u]]
    taken = [u for u in kept_order if cal[clusters == u].any()]
    assert taken == kept_order[:len(taken)]                            # the remaining organizations keep their order


def test_split_paired_equals_stored_split():
    from src.group_close import DEV_SIZE, N_CAL, split_draw
    rng = np.random.default_rng(7)
    clusters = org_codes(rng.integers(0, 3000, 400000))[0]
    for seed in range(2):
        a = split_draw(np.random.default_rng(seed), len(clusters), clusters)
        b = split_paired(np.random.default_rng(seed), clusters, np.zeros(clusters.max() + 1, bool), N_CAL, DEV_SIZE)
        assert all((x == z).all() for x, z in zip(a, b))


def test_k_max():
    assert k_max(119) == 5 and k_max(399) == 19 and k_max(5232) == 25 and k_max(10) == 1
