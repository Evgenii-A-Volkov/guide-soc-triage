"""TYPOLOGY helpers on small synthetic tables."""
import numpy as np
import pandas as pd

from src.typology import between_var, conformity, direction_table, perm_test


def test_conformity_excludes_the_organizations_own_incidents():
    # set "A" is used by 25 organizations; org 0 grades it all TP (2) and is large; the other 24 grade it FP (1).
    org = np.r_[np.zeros(100, int), np.repeat(np.arange(1, 25), 3)]
    sig = np.array(["A"] * len(org))
    y = np.r_[np.full(100, 2), np.full(72, 1)]
    c = conformity(org, sig, y, min_other=20, min_inc=20)
    # with its own incidents counted, org 0 would make TP the majority and look fully conforming
    assert c.loc[0] == 0.0
    # the small orgs have < 20 eligible incidents -> missing
    assert c.drop(0).isna().all()


def test_conformity_needs_enough_other_organizations():
    org = np.r_[np.zeros(50, int), np.repeat(np.arange(1, 6), 10)]
    sig = np.array(["B"] * len(org))
    y = np.zeros(len(org), int)
    assert np.isnan(conformity(org, sig, y, min_other=20, min_inc=20).loc[0])


def test_direction_table_counts_gains_and_losses_against_the_rule():
    d = pd.DataFrame({"org": [1, 1, 1, 2], "y": [0, 1, 2, 0], "model": [0, 0, 2, 1], "rule_ce": [1, 1, 0, 0]})
    t = direction_table(d)
    assert t.loc[1, "gains"] == 2 and t.loc[1, "losses"] == 1 and t.loc[1, "changed"] == 3
    assert t.loc[2, "gains"] == 0 and t.loc[2, "losses"] == 1 and t.loc[2, "direction"] == 0


def test_permutation_detects_a_real_group_effect_and_not_a_null_one():
    rng = np.random.default_rng(0)
    g = np.repeat([0, 1], 60)
    w = np.ones(120)
    strata = np.zeros(120, int)
    v = np.where(g == 1, 0.8, 0.2) + rng.normal(0, 0.05, 120)
    assert perm_test(v, g, w, strata, n_perm=500)[1] < 0.01
    v0 = rng.normal(0.5, 0.1, 120)
    assert perm_test(v0, g, w, strata, n_perm=500)[1] > 0.05
    assert between_var(np.ones(10), np.repeat([0, 1], 5), np.ones(10)) == 0
