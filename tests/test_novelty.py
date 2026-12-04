"""The F4 comparison code on small synthetic pools: stripe, paired comparison, concentration, decision rule, tails."""
import numpy as np

from src.novelty import beats, compare, stripe, tail, without_top


def pool(seed=0, n=4000):
    rng = np.random.default_rng(seed)
    s = rng.random(n)
    tp = rng.random(n) < s ** 4                  # TPs concentrate at high scores
    org = rng.integers(0, 40, n)
    comp = np.arange(n)                          # every incident its own component
    closed_idx = np.flatnonzero(s <= 0.6)
    order_closed = closed_idx[np.argsort(s[closed_idx], kind="stable")]
    return s, tp, org, comp, closed_idx, order_closed


def test_stripe_is_the_top_of_the_closed_set():
    s, tp, org, comp, closed_idx, order_closed = pool()
    st = stripe(order_closed, 50)
    assert len(st) == 50
    assert s[st].min() >= np.sort(s[closed_idx])[-50]
    assert len(stripe(order_closed, 0)) == 0


def test_gate_equal_to_stripe_has_zero_difference_and_does_not_win():
    s, tp, org, comp, closed_idx, order_closed = pool()
    flag = np.zeros(len(s), bool)
    flag[stripe(order_closed, 200)] = True
    r = compare("same", flag, closed_idx, order_closed, tp, org, len(s), comp, org, 0.01)
    assert r["tp_diff_flag_minus_stripe"] == 0
    assert r["tp_diff_org_ci"] == [0.0, 0.0]
    assert not beats(r)


def test_perfect_gate_wins():
    s, tp, org, comp, closed_idx, order_closed = pool()
    flag = np.zeros(len(s), bool)
    closed_tp = closed_idx[tp[closed_idx]]
    flag[closed_tp] = True                       # flags exactly the closed TPs
    r = compare("oracle", flag, closed_idx, order_closed, tp, org, len(s), comp, org, 0.01)
    assert r["tp_flagged"] == len(closed_tp)
    assert r["tp_flagged"] > r["tp_stripe"]
    assert beats(r)


def test_without_top_removes_the_largest_positive_cluster():
    a = np.array([1, 1, 1, 0, 1, 0], bool)
    b = np.array([0, 0, 0, 1, 0, 0], bool)
    cl = np.array([0, 0, 0, 1, 2, 2])
    top, contrib, rest = without_top(a, b, cl)
    assert (top, contrib, rest) == (0, 3, 0)     # total 4 - 1 = 3; cluster 0 gives +3, cluster 1 -1, cluster 2 +1


def test_tail_counts_the_largest_org_and_orgs_over_alpha():
    tp = np.array([1] * 30 + [0] * 70 + [0] * 100, bool)
    closed = np.ones(200, bool)
    org = np.array([7] * 100 + [9] * 100)
    oc = np.array([0] * 100 + [1] * 100)
    t = tail(closed, tp, oc, org, 0.01)
    assert t["t1_org"] == 7 and t["t1_closed_tps"] == 30 and t["t1_closed"] == 100
    assert t["t2_orgs_tested"] == 2 and t["t2_orgs_over_alpha_bh"] == 1


def test_tag_rule_catches_every_held_out_incident_and_only_unseen_tags_outside():
    import pandas as pd
    from src.novelty import tag_unseen
    rng = np.random.default_rng(1)
    n = 500
    fold = rng.integers(0, 5, n)
    feats = pd.DataFrame({"tech_A": (rng.random(n) < 0.3).astype(float), "cat_B": (rng.random(n) < 0.5).astype(float),
                          "cat_rare": np.zeros(n)})
    feats.loc[7, "cat_rare"] = 1.0                 # one incident with a tag no other incident has
    in_g = feats["tech_A"].to_numpy() > 0
    u = tag_unseen(feats, list(feats.columns), fold, in_g)
    assert u[in_g].all()                           # the held-out tag is never a reference
    assert u[7]
    outside = ~in_g
    outside[7] = False
    assert not u[outside].any()                    # every other tag is seen in some other fold
