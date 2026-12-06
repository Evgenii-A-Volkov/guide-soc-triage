"""T-tol of src.tenant_certificate on simulated tenants with known heterogeneous risk (design section 3): the
certified threshold's true tolerance q stays <= epsilon in >= 1 - delta of repetitions, and the procedure closes
something when tenants are low-risk. Sizes are heavy-tailed like GUIDE organizations (median about 7 incidents)."""
import numpy as np

from src.tenant_certificate import DELTA, EPSILON, M_MIN, conformal_select, reject_count, t_tol, tenant_curves


def simulate(rng, n_incidents, risk_scale, hetero):
    """Tenants until n_incidents: scores U(0, 1), P(TP | s, tenant) = min(1, risk_scale * m * (0.05 + s ** 3))."""
    sizes, mult = [], []
    while sum(sizes) < n_incidents:
        sizes.append(int(np.clip(np.round(np.exp(rng.normal(np.log(7), 2.0))), 1, 20000)))
        mult.append(np.exp(rng.normal(0, hetero)))
    org = np.repeat(np.arange(len(sizes)), sizes)
    s = rng.random(len(org))
    p = np.minimum(1, risk_scale * np.array(mult)[org] * (0.05 + s ** 3))
    return {"s": s, "tp": rng.random(len(org)) < p, "org": org}


def true_q(ref, lam, alpha):
    n, k = tenant_curves(ref["s"], ref["tp"], ref["org"], np.array([lam]))
    elig = n[:, 0] >= M_MIN
    return (k[elig, 0] > alpha * n[elig, 0]).mean() if elig.any() else 0.0


def run(risk_scale, hetero, reps, alpha=0.01, seed=0):
    rng = np.random.default_rng(seed)
    ref = simulate(rng, 2_000_000, risk_scale, hetero)
    out = []
    for _ in range(reps):
        lam, _ = t_tol(simulate(rng, 40_000, risk_scale, hetero), simulate(rng, 80_000, risk_scale, hetero), alpha)
        out.append(None if lam is None else true_q(ref, lam, alpha))
    return out


def test_reject_count():
    assert reject_count(21) == -1 and reject_count(22) == 0          # 0.9 ** 22 = 0.098 <= 0.1
    assert reject_count(0) == -1


def test_tolerance_holds_with_heterogeneous_tenants():
    # a scenario near the boundary: about a third of the repetitions certify, at thresholds whose true q is
    # 0.05-0.08 (checked when the test was written), so the check is not vacuous
    q = run(risk_scale=0.01, hetero=1.2, reps=120)
    certified = [x for x in q if x is not None]
    assert len(certified) >= 12, len(certified)
    viol = np.mean([x > EPSILON for x in certified])
    assert viol * len(certified) / len(q) <= DELTA + 0.08, (viol, len(certified))


def test_closes_something_for_low_risk_tenants():
    q = run(risk_scale=0.004, hetero=0.3, reps=40, seed=1)
    assert np.mean([x is not None for x in q]) >= 0.5


def test_conformal_select_controls_nothing_when_all_tp():
    rng = np.random.default_rng(0)
    cal_s = rng.random(1000)
    closed = conformal_select(cal_s, np.ones(1000, bool), rng.random(500), 0.01)
    assert not closed.any()


def test_negative_control_detects_a_too_lenient_epsilon(monkeypatch):
    """With the procedure's epsilon set to 0.2 while the truth is judged at 0.1, the validity check must fail (the
    check above can catch an invalid procedure)."""
    import src.tenant_certificate as tc
    monkeypatch.setattr(tc, "EPSILON", 0.2)
    q = run(risk_scale=0.01, hetero=1.2, reps=60)
    assert np.mean([x is not None and x > EPSILON for x in q]) > DELTA + 0.08
