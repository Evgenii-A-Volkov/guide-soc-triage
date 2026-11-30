"""Brute-force check of src/memory.py: every output column, three modes and the edge cases
(unlabeled references, labeled apply-only rows, incidents without links).

Usage (from the repository root):  python -m pytest tests
"""
import numpy as np
import pandas as pd
import pytest

from src.memory import ALPHA, memory_features
from src.metrics import CLASSES

N = 400


def make_data(seed=1):
    rng = np.random.default_rng(seed)
    inc = pd.DataFrame({"iid": np.arange(N), "OrgId": rng.integers(0, 6, N), "fold": rng.integers(-1, 4, N)})
    inc["y"] = [CLASSES[k] for k in rng.integers(0, 3, N)]
    inc.loc[rng.random(N) < .1, "y"] = None
    links = pd.DataFrame({"iid": rng.integers(0, N - 20, 1500), "key": rng.integers(0, 60, 1500)}).drop_duplicates()
    comp = pd.DataFrame({"iid": np.arange(N), "key": rng.integers(0, 120, N)})
    return inc, links, comp


def brute(inc, links, comp, t, cross_org, blind):
    keys = links.groupby("iid")["key"].apply(set).to_dict()
    cmap = dict(zip(comp["iid"], comp["key"]))
    ref = inc[(inc["fold"] >= 0) & inc["y"].notna()]
    prior = ref["y"].value_counts(normalize=True).reindex(CLASSES).to_numpy()
    row = inc.loc[t]
    per_key = []
    for k in keys.get(t, ()):
        n = np.zeros(3)
        for r in ref.itertuples():
            if k not in keys.get(r.iid, ()) or r.iid == t:
                continue
            if row["fold"] >= 0 and r.fold == row["fold"]:
                continue
            if cross_org and r.OrgId == row["OrgId"]:
                continue
            if blind and row["fold"] == -1 and cmap[r.iid] == cmap[t]:
                continue
            n[CLASSES.index(r.y)] += 1
        per_key.append(n)
    tot = sum(per_key) if per_key else np.zeros(3)
    hit = [v for v in per_key if v.sum() > 0]
    tp = [(v[2] + ALPHA * prior[2]) / (v.sum() + ALPHA) for v in hit]
    fp = [(v[1] + ALPHA * prior[1]) / (v.sum() + ALPHA) for v in hit]
    rates = (tot + ALPHA * prior) / (tot.sum() + ALPHA)
    return {"n": tot.sum(), "keys_hit": len(hit), "rate_BP": rates[0], "rate_FP": rates[1], "rate_TP": rates[2],
            "tp_mean": np.mean(tp) if tp else np.nan, "tp_max": max(tp) if tp else np.nan,
            "tp_min": min(tp) if tp else np.nan, "fp_mean": np.mean(fp) if fp else np.nan}


@pytest.mark.parametrize("cross_org, blind", [(False, False), (False, True), (True, False)],
                         ids=["within-org", "component-blind", "cross-org"])
def test_memory_matches_brute_force(cross_org, blind):
    inc, links, comp = make_data()
    out = memory_features(inc, links, "m", blind_links=comp if blind else None, exclude_same_org=cross_org)
    for t in range(N):
        for c, v in brute(inc, links, comp, t, cross_org, blind).items():
            o = out.loc[t, f"m_{c}"]
            assert (np.isnan(v) and np.isnan(o)) or np.isclose(o, v), (t, c, o, v)


def test_blind_and_cross_org_together_raise():
    inc, links, comp = make_data()
    with pytest.raises(ValueError):
        memory_features(inc, links, "m", blind_links=comp, exclude_same_org=True)
