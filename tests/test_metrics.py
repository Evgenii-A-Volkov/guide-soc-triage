"""Checks of src/metrics.py against scikit-learn and against a plain bootstrap.

Usage (from the repository root):  python -m pytest tests
"""
import numpy as np
import pytest
import sklearn.metrics as sm

from src.metrics import CLASSES, accuracy, bootstrap_ci, log_loss, macro_f1, paired_bootstrap, report, slice_table

N = 50_000


@pytest.fixture(scope="module")
def data():
    rng = np.random.default_rng(0)
    t = rng.choice(CLASSES, N, p=[.5, .3, .2])
    p = np.where(rng.random(N) < .8, t, rng.choice(CLASSES, N))
    pr = rng.dirichlet([1, 1, 1], N)
    return rng, t, p, pr


def test_point_metrics_match_sklearn(data):
    _, t, p, pr = data
    assert np.isclose(macro_f1(t, p), sm.f1_score(t, p, average="macro"))
    assert np.isclose(accuracy(t, p), sm.accuracy_score(t, p))
    assert np.isclose(log_loss(t, pr), sm.log_loss(t, pr, labels=list(CLASSES)))
    assert np.isclose(report(t, p)["balanced_accuracy"], sm.balanced_accuracy_score(t, p))


def test_absent_class_is_not_scored_as_zero():
    a = ["BenignPositive", "FalsePositive", "FalsePositive"]
    b = ["BenignPositive", "FalsePositive", "BenignPositive"]
    assert np.isclose(macro_f1(a, b), sm.f1_score(a, b, average="macro"))


def test_bootstrap_se_matches_plain_resampling(data):
    rng, t, p, pr = data
    plain = np.std([sm.f1_score(t[i], p[i], average="macro") for i in (rng.integers(0, N, N) for _ in range(200))], ddof=1)
    assert abs(bootstrap_ci(t, p, n_boot=1000)["se"] - plain) / plain < 0.2
    many = rng.integers(0, 500_000, N)            # many clusters: Poisson batches stay fast and close
    assert abs(bootstrap_ci(t, p, clusters=many, n_boot=200)["se"] - plain) / plain < 0.25
    assert bootstrap_ci(t, proba=pr, metric="log_loss", n_boot=200)["se"] > 0


def test_paired_bootstrap(data):
    rng, t, p, _ = data
    p2 = np.where(rng.random(N) < .05, rng.choice(CLASSES, N), p)
    r = paired_bootstrap(t, p, p2, clusters=rng.integers(0, 200, N), n_boot=500)
    assert np.isclose(r["estimate"], macro_f1(t, p) - macro_f1(t, p2))
    assert r["p_below"] and r["p_value"] == 1 / 500
    assert paired_bootstrap(t, p, p, n_boot=200)["p_value"] == 1.0


def test_slice_contributions_add_up(data):
    rng, t, p, pr = data
    st = slice_table(t, p, rng.integers(0, 3, N), proba=pr)
    assert np.isclose(st["acc_contribution"].sum(), accuracy(t, p))
    assert np.isclose(st["loss_contribution"].sum(), log_loss(t, pr))


def test_to_json_writes_null_for_undefined_values():
    import json
    from src.config import to_json
    obj = {"a": float("nan"), "b": [np.float32("nan"), np.float64(np.inf), -np.inf], "c": (1, 2.5, np.int64(3)),
           "d": {"e": None, "f": "NaN", "g": True}}
    s = to_json(obj, default=float)
    assert "NaN" not in s.replace('"NaN"', "") and "Infinity" not in s
    assert json.loads(s) == {"a": None, "b": [None, None, None], "c": [1, 2.5, 3.0], "d": {"e": None, "f": "NaN", "g": True}}


def test_to_json_leaves_out_run_times():
    import json
    from src.config import to_json
    obj = {"seconds": 3.2, "total_seconds": 9, "fold3_seconds": 1.0, "rows": [{"fit_seconds": 2.0, "count_seconds": 1.0,
           "fit_seconds_total": 5, "f1": 0.9}], "timestamp_noise": {"sd_seconds": 14000}}
    assert json.loads(to_json(obj)) == {"rows": [{"f1": 0.9}], "timestamp_noise": {"sd_seconds": 14000}}
