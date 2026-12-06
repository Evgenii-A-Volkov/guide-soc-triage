"""Synthetic checks of the FNR (TP-loss) certificate (docs/stage5_tp_loss_frontier_design.md)."""
import numpy as np

from src.frontier import certify_fnr, point_summary


def test_fnr_certificate_valid_on_independent_data():
    rng = np.random.default_rng(0)
    beta, delta, n_rep, over, closing = 0.02, 0.1, 300, 0, 0
    for _ in range(n_rep):
        tp_c, tp_d = rng.random(70000) < 0.1, rng.random(150000) < 0.1
        s_c = np.where(tp_c, rng.beta(5, 2, 70000), rng.beta(1, 8, 70000))
        s_d = np.where(tp_d, rng.beta(5, 2, 150000), rng.beta(1, 8, 150000))
        t = certify_fnr(s_c, tp_c, s_d, beta, delta)
        if t is None:
            continue
        closing += 1
        true_loss = __import__("scipy.stats", fromlist=["beta"]).beta.cdf(t, 5, 2)   # exact P(score <= t | TP)
        over += true_loss > beta
    assert closing > 0.9 * n_rep                                       # not vacuous
    assert over / n_rep <= delta + 2 * np.sqrt(delta * (1 - delta) / n_rep)


def test_point_summary_closing_draws_only():
    rec = [{"closed": 0, "tp_closed": 0, "n": 1000, "tps": 100},
           {"closed": 500, "tp_closed": 2, "n": 1000, "tps": 100},
           {"closed": 700, "tp_closed": 8, "n": 1000, "tps": 100}]
    s = point_summary(rec, 0.01, "precision")
    assert s["share_of_draws_closing"] == round(2 / 3, 4)
    assert s["closed_share_median_p10_p90"][0] == 0.6                  # median of 0.5 and 0.7, not of (0, 0.5, 0.7)
    assert s["closed_per_missed_tp"] == 120.0                           # 1,200 closed / 10 missed
    assert s["violation_rate"] == round(1 / 3, 4)                       # 8 / 700 > 1%


def test_eval_part_against_brute_force():
    from src.frontier import EvalPart
    rng = np.random.default_rng(1)
    s = rng.random(500)
    tp = rng.random(500) < 0.3 * (1 - s)
    E = EvalPart(s, tp, np.zeros(500, int))
    o = np.argsort(s)
    for alpha in [0.01, 0.05, 0.2]:
        best = max([m for m in range(1, 501) if tp[o[:m]].mean() <= alpha] or [0])
        assert np.isclose(E.best_precision_share(alpha), best / 500)
    for beta in [0.0, 0.1, 0.5]:
        best = max(m for m in range(0, 501) if tp[o[:m]].sum() <= beta * tp.sum())
        assert np.isclose(E.best_fnr_share(beta), best / 500)
    assert E.curve_loss_at(100) == tp[o[:100]].sum() / tp.sum()


def test_org_counts_and_noise_floor():
    from scipy.stats import binom
    from src.frontier import EvalPart, tolerance
    rng = np.random.default_rng(3)
    org = rng.integers(0, 60, 30000)
    tp = rng.random(30000) < 0.2
    s = rng.random(30000)
    E = EvalPart(s, tp, org)
    closed = s < 0.05
    n_tp, lost = E.org_counts(closed)
    want = [(int(tp[org == o].sum()), int((tp & closed)[org == o].sum())) for o in range(60) if tp[org == o].sum() >= 20]
    assert list(zip(n_tp.tolist(), lost.tolist())) == want
    obs, floor = tolerance(n_tp, lost, 0.05, (tp & closed).sum() / tp.sum())
    assert np.isclose(obs, np.mean([l / n > 0.05 for n, l in want]))
    # homogeneous loss: the observed share matches the floor on average
    sims = []
    for _ in range(200):
        l2 = rng.binomial(n_tp, 0.05)
        sims.append(tolerance(n_tp, l2, 0.05, 0.05))
    assert abs(np.mean([o - f for o, f in sims])) < 0.02
    assert np.isclose(sims[0][1], binom.sf(np.floor(0.05 * n_tp), n_tp, 0.05).mean())
