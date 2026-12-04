"""Link logic of src.attack_coverage on a synthetic table (no data files needed)."""
import numpy as np
import pandas as pd

from src.attack_coverage import min_gaps, summarize


def _tables():
    # incidents: 1 = missed TP; 2 = handled (never closed) TP, same rare value, 10 h later, other component -> linked at
    # 24 h, not 6 h; 3 = handled TP sibling (same component as 1) -> sibling tier; 4 = handled FP sharing a value -> weak
    # tier only; 5 = TP in another organization with the same value -> never linked; 6 = unhandled TP 2 h away -> ceiling
    # only; 7 = audited TP (closed + audited) 1 h BEFORE incident 1, linked by a value unseen in train
    inc = pd.DataFrame({"iid": [1, 2, 3, 4, 5, 6, 7], "comp": [10, 20, 10, 40, 50, 60, 70],
                        "first_h": [100.0, 115.0, 101.0, 100.0, 100.0, 107.0, 90.0],
                        "last_h": [105.0, 116.0, 102.0, 101.0, 101.0, 108.0, 99.0],
                        "tp": [True, True, True, False, True, True, True],
                        "handled": [False, True, True, True, True, False, True],
                        "closed": [True, False, False, False, False, True, True]})
    ents = pd.DataFrame({"iid": [1, 2, 1, 3, 1, 4, 5, 6, 1, 7], "org": [0, 0, 0, 0, 0, 0, 9, 0, 0, 0],
                         "col": ["AccountSid", "AccountSid", "DeviceId", "DeviceId", "Url", "Url", "AccountSid", "Url",
                                 "IpAddress", "IpAddress"],
                         "val": ["a", "a", "d", "d", "u", "u", "a", "u", "x", "x"],
                         "seen": [True, True, True, True, True, True, True, True, False, False]})
    return inc, ents


def test_min_gaps_kinds_and_gap():
    inc, ents = _tables()
    g = min_gaps(ents, inc, [1]).iloc[0]
    assert g["g_primary"] == 1.0                  # audited TP 7: 100 - 99
    assert g["g_primary_unclosed"] == 10.0        # never-closed TP 2: 115 - 105
    assert g["g_primary_audited"] == 1.0
    assert g["g_primary_before"] == 1.0 and g["g_primary_after"] == 10.0
    assert g["g_primary_seen"] == 10.0            # the link to 7 rests on an unseen value only
    assert g["g_sibling"] == 0.0
    assert g["g_handled_any"] == 0.0              # the FP overlaps
    assert g["g_ceiling"] == 1.0


def test_same_column_only_and_other_org_ignored():
    inc, ents = _tables()
    ents = ents[ents["iid"] != 7].copy()
    ents.loc[ents["iid"] == 2, "col"] = "AccountUpn"          # same value, different column -> no link
    g = min_gaps(ents, inc, [1]).iloc[0]
    assert np.isnan(g["g_primary"])


def test_summarize_windows_tiers_and_splits():
    inc, ents = _tables()
    ents = ents[ents["iid"] != 7]
    g = min_gaps(ents, inc, [1])
    pl = min_gaps(ents, inc, [4])
    s = summarize(g, np.array([0]), np.array([True]), np.array([True]), pl)
    assert s["windows"]["6"]["linked_to_handled_tp"] == 0 and s["windows"]["6"]["sibling_only"] == 1
    w24 = s["windows"]["24"]
    assert w24["linked_to_handled_tp"] == 1 and w24["sibling_only"] == 0 and w24["linked_j_never_closed"] == 1
    assert w24["linked_only_j_after_i"] == 1 and w24["without org 85"]["linked_to_handled_tp"] == 1
    assert w24["placebo_closed_non_tp"]["n"] == 1


def test_unseen_only_link_counted():
    inc, ents = _tables()
    g = min_gaps(ents, inc, [1])
    s = summarize(g, np.array([0]), np.array([True]), np.array([True]))
    assert s["windows"]["6"]["linked_to_handled_tp"] == 1
    assert s["windows"]["6"]["linked_only_via_values_unseen_in_train"] == 1
    assert s["windows"]["6"]["linked_only_via_audited_j"] == 1


def test_query_without_entities_is_uncovered():
    inc, ents = _tables()
    g = min_gaps(ents, inc, [1, 99])
    assert len(g) == 2 and g.set_index("iid").loc[99].isna().all()
