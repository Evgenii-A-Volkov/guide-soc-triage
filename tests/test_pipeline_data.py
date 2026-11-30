"""Checks on the built data products: split invariants, lookup counts vs a direct recount, permutation margins.

Skipped when data/processed has not been built (run python -m src.run_all first).
Usage (from the repository root):  python -m pytest tests
"""
import numpy as np
import pandas as pd
import pytest

from src.config import PROCESSED_DIR
from src.metrics import CLASSES

pytestmark = pytest.mark.skipif(not (PROCESSED_DIR / "splits.parquet").exists(), reason="data products not built")
FOLDS = ["fold_official", "fold_incident", "fold_org", "fold_org_s1", "fold_org_s2"]


@pytest.fixture(scope="module")
def sp():
    return pd.read_parquet(PROCESSED_DIR / "splits.parquet")


def test_split_invariants(sp):
    proper = sp["fold_official"] >= 0
    assert not (sp["calib"] & proper).any(), "calibration rows must not be train-proper"
    assert (sp.loc[~proper, FOLDS] == -1).all().all(), "calibration and test rows are apply-only"
    assert (sp.loc[proper, FOLDS] >= 0).all().all()
    assert sp[proper].groupby("component_all")["fold_official"].nunique().max() == 1, "a train+test component spans folds"
    assert (sp["component_all"] >= 0).all()
    assert sp.loc[sp["split"] == "test", "y"].notna().all() and sp.loc[proper, "y"].notna().all()


def test_lookup_counts_match_direct_recount(sp):
    from src.baselines import K, codes, level_counts
    sig = pd.read_parquet(PROCESSED_DIR / "features.parquet", columns=["signature"])["signature"].to_numpy()
    y = sp["y"].map({c: i for i, c in enumerate(CLASSES)}).fillna(0).astype(int).to_numpy()
    fold = sp["fold_official"].to_numpy()
    proper = fold >= 0
    apply_rows = sp["calib"].to_numpy() | (sp["split"] == "test").to_numpy()
    comp = sp["component_all"].to_numpy()
    key = codes(sp["OrgId"].to_numpy(), sig)
    plain = level_counts(key, y, proper, fold, apply_rows)
    blind = level_counts(key, y, proper, fold, apply_rows, comp)
    ref = pd.DataFrame({"k": key, "y": y, "f": fold, "c": comp})[proper]
    by_key = dict(tuple(ref.groupby("k")))
    rng = np.random.default_rng(0)
    for i in rng.choice(np.flatnonzero(proper), 300, replace=False):
        r = by_key.get(key[i], ref.iloc[:0])
        assert np.array_equal(np.bincount(r["y"][r["f"] != fold[i]], minlength=K), plain[i])
    for i in rng.choice(np.flatnonzero(apply_rows), 300, replace=False):
        r = by_key.get(key[i], ref.iloc[:0])
        assert np.array_equal(np.bincount(r["y"], minlength=K), plain[i])
        assert np.array_equal(np.bincount(r["y"][r["c"] != comp[i]], minlength=K), blind[i])


def test_permutation_keeps_group_class_counts():
    from src.facts import shuffle_within
    rng = np.random.default_rng(0)
    groups = rng.integers(0, 50, 5000)
    y = rng.integers(0, 3, 5000)
    out = shuffle_within(y, groups, rng)
    assert pd.crosstab(groups, y).equals(pd.crosstab(groups, out))
    assert (out != y).mean() > 0.3, "the permutation must actually move labels"
