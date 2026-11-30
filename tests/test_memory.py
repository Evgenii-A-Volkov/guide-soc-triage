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


def brute_past(inc, links, t, delay, cross_org):
    keys = links.groupby("iid")["key"].apply(set).to_dict()
    ref = inc[(inc["fold"] >= 0) & inc["y"].notna()]
    row = inc.loc[t]
    vis = ref[ref["last_day"] + delay < row["first_day"]]
    cnt = vis["y"].value_counts().reindex(CLASSES, fill_value=0).to_numpy()
    prior = (cnt + 1) / (cnt.sum() + 3)
    per_key = []
    for k in keys.get(t, ()):
        n = np.zeros(3)
        for r in vis.itertuples():
            if k in keys.get(r.iid, ()) and not (cross_org and r.OrgId == row["OrgId"]):
                n[CLASSES.index(r.y)] += 1
        per_key.append(n)
    tot = sum(per_key) if per_key else np.zeros(3)
    hit = [v for v in per_key if v.sum() > 0]
    tp = [(v[2] + ALPHA * prior[2]) / (v.sum() + ALPHA) for v in hit]
    fp = [(v[1] + ALPHA * prior[1]) / (v.sum() + ALPHA) for v in hit]
    rates = (tot + ALPHA * prior) / (tot.sum() + ALPHA)
    out = {"n": tot.sum(), "keys_hit": len(hit), "rate_BP": rates[0], "rate_FP": rates[1], "rate_TP": rates[2]}
    for name, v in [("tp", tp), ("fp", fp)]:
        out.update({f"{name}_mean": np.mean(v) if v else np.nan, f"{name}_max": max(v) if v else np.nan,
                    f"{name}_min": min(v) if v else np.nan})
    return out


@pytest.mark.parametrize("delay, cross_org", [(0, False), (2, False), (1, True)],
                         ids=["d0", "d2", "d1-cross-org"])
def test_past_only_matches_brute_force(delay, cross_org):
    inc, links, _ = make_data(seed=2)
    rng = np.random.default_rng(3)
    inc["first_day"] = rng.integers(-3, 12, N)
    inc["last_day"] = inc["first_day"] + rng.choice([0, 0, 0, 1, 4], N)
    out = memory_features(inc, links, "m", exclude_same_org=cross_org, delay=delay)
    for t in range(N):
        for c, v in brute_past(inc, links, t, delay, cross_org).items():
            o = out.loc[t, f"m_{c}"]
            assert (np.isnan(v) and np.isnan(o)) or np.isclose(o, v), (t, c, o, v)


def test_past_only_never_sees_itself():
    # a labeled reference with a key no one else has, one-day span, delay 0: its own label must not count
    inc = pd.DataFrame({"iid": [0, 1, 2], "OrgId": [1, 1, 1], "fold": [0, 1, 2], "y": list(CLASSES),
                        "first_day": [5, 3, 5], "last_day": [5, 3, 5]})
    links = pd.DataFrame({"iid": [0, 1, 2], "key": [7, 8, 8]})
    out = memory_features(inc, links, "m", delay=0)
    assert out.loc[0, "m_n"] == 0          # unique key: nothing visible, not even itself
    assert out.loc[2, "m_n"] == 1          # shares key 8 with incident 1, which ended two days earlier
    assert out.loc[1, "m_n"] == 0          # incident 2 starts later, so it is invisible to incident 1


def test_lookup_past_levels_match_memory_features():
    # src.label_delay counts the lookup with past_counts directly; it must agree with memory_features(delay=d)
    from src.label_delay import past_levels
    inc, _, _ = make_data(seed=4)
    rng = np.random.default_rng(5)
    inc["first_day"] = rng.integers(-3, 12, N)
    inc["last_day"] = inc["first_day"] + rng.choice([0, 0, 1, 3], N)
    key = rng.integers(0, 25, N)
    y = inc["y"].map({c: i for i, c in enumerate(CLASSES)}).fillna(-1).astype(int).to_numpy()
    ref = (inc["fold"].to_numpy() >= 0) & (y >= 0)
    for d in [0, 2]:
        lv, _ = past_levels({"org_sig": key}, np.maximum(y, 0), ref, inc["last_day"].to_numpy(),
                            inc["first_day"].to_numpy(), d, np.ones(N, bool))
        mf = memory_features(inc, pd.DataFrame({"iid": inc["iid"], "key": key}), "m", delay=d)
        assert np.array_equal(lv["org_sig"].sum(axis=1), mf["m_n"].to_numpy())


def test_blind_and_cross_org_together_raise():
    inc, links, comp = make_data()
    with pytest.raises(ValueError):
        memory_features(inc, links, "m", blind_links=comp, exclude_same_org=True)
