"""Brute-force check of src.entity_lookup.counted_levels: counts averaged over hit keys, apply-only rows never
serve as references, past-only mode never sees same-day or later references, cross-org levels skip the own org.

Usage (from the repository root):  python -m pytest tests
"""
import numpy as np
import pandas as pd
import pytest

from src.entity_lookup import counted_levels
from src.metrics import CLASSES

N = 300


def make_data(seed=3):
    rng = np.random.default_rng(seed)
    first = rng.integers(0, 10, N)
    sp = pd.DataFrame({"iid": np.arange(N), "OrgId": rng.integers(0, 4, N), "fold": rng.integers(-1, 4, N),
                       "first_day": first, "last_day": first + rng.integers(0, 3, N),
                       "component_all": rng.integers(0, 100, N)})
    sp["y"] = [CLASSES[k] for k in rng.integers(0, 3, N)]
    links = pd.DataFrame({"iid": rng.integers(0, N, 900), "key": rng.integers(0, 40, 900)}).drop_duplicates()
    return sp, links


def brute(sp, links, t, delay, cross):
    keys = links.groupby("iid")["key"].apply(set).to_dict()
    row = sp.loc[t]
    per_key = []
    for k in keys.get(t, ()):
        n = np.zeros(3)
        for r in sp.itertuples():
            if r.fold < 0 or r.iid == t or k not in keys.get(r.iid, ()):
                continue
            if cross and r.OrgId == row["OrgId"]:
                continue
            if delay is None and row["fold"] >= 0 and r.fold == row["fold"]:
                continue
            if delay is not None and not r.last_day + delay < row["first_day"]:
                continue
            n[CLASSES.index(r.y)] += 1
        per_key.append(n)
    hit = [n for n in per_key if n.sum() > 0]
    return np.sum(hit, axis=0) / len(hit) if hit else np.zeros(3)


@pytest.mark.parametrize("delay", [None, 0, 2])
@pytest.mark.parametrize("cross", [False, True])
def test_counted_levels_match_brute_force(delay, cross):
    sp, links = make_data()
    name = "xorg_test" if cross else "org_test"
    got = counted_levels(sp, {name: links}, sp["fold"].to_numpy(), delay=delay)[name]
    for t in range(N):
        assert np.allclose(got[t], brute(sp, links, t, delay, cross)), t


def test_apply_rows_labels_never_used():
    sp, links = make_data()
    a = counted_levels(sp, {"org_test": links}, sp["fold"].to_numpy())["org_test"]
    sp2 = sp.copy()
    flip = sp2["fold"] < 0
    sp2.loc[flip, "y"] = CLASSES[0]                 # change every apply-only label
    b = counted_levels(sp2, {"org_test": links}, sp2["fold"].to_numpy())["org_test"]
    assert np.array_equal(a, b)
