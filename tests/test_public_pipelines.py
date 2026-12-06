"""Toy checks of the public-pipeline re-implementations (docs/stage5_public_pipelines_design.md)."""
import numpy as np
import pandas as pd

from src.public_pipelines import S_CATS, S_ENTITY, encode_rows, shrey_aggregate, target_encode


def toy_rows():
    ts = pd.to_datetime(["2024-06-01 10:00", "2024-06-01 12:30", "2024-06-02 09:00", "2024-06-08 23:00",
                         "2024-06-08 23:10"])
    df = pd.DataFrame({"inc": [0, 0, 0, 1, 1], "AlertId": [1, 1, 2, 3, 4], "DetectorId": [7, 7, 8, 9, 9],
                       "AlertTitle": [5, 6, 6, 1, 2], "Timestamp": ts,
                       "MitreTechniques": ["T1;T2", None, "T2", None, None]})
    for c in S_ENTITY:
        df[c] = [1, 1, 2, 3, 3]
    for c in S_CATS:
        df[c] = ["a", "b", "a", None, "a"] if c != "OSFamily" else [0, 0, 1, 1, 1]
    return df


def test_shrey_aggregate_by_hand():
    inc, top = shrey_aggregate(toy_rows())
    assert inc.loc[0, "n_evidence_rows"] == 3 and inc.loc[1, "n_evidence_rows"] == 2
    assert inc.loc[0, "n_alerts"] == 2 and inc.loc[1, "n_detectors"] == 1
    assert inc.loc[0, "n_mitre_techniques"] == 2 and inc.loc[1, "n_mitre_techniques"] == 0
    assert inc.loc[0, "duration_min"] == 23 * 60 and inc.loc[1, "start_is_weekend"] == 1      # 2024-06-08 = Saturday
    assert np.isclose(inc.loc[0, "share_Category_a"], 2 / 3)
    assert np.isclose(inc.loc[1, "share_Category_a"], 1.0)                                     # NaN not in denominator
    assert inc.loc[0, "dominant_alert_title"] == 6                                             # 6 twice, 5 once
    assert inc.loc[1, "dominant_alert_title"] == 1                                             # tie -> smallest


def test_target_encode_formula():
    v = np.array(list("aaabbbbccc") * 20)
    y = np.array([0, 1, 2, 0, 0, 1, 2, 2, 2, 1] * 20)
    _, applied = target_encode(v, y, np.array(["a", "z"]))
    prior = np.bincount(y, minlength=3) / len(y)
    n_a = (v == "a").sum()
    want = (np.bincount(y[v == "a"], minlength=3) + 20 * prior) / (n_a + 20)
    assert np.allclose(applied[0], want) and np.allclose(applied[1], prior)


def test_encode_rows_vocab_from_sample_and_other_code():
    sample = pd.DataFrame({"DetectorId": [1, 1, 2, np.nan], "hour": [1.0, 2.0, 3.0, 4.0]})
    other = pd.DataFrame({"DetectorId": [1, 3, np.nan], "hour": [5.0, 6.0, 7.0]})
    s, (o,) = encode_rows(sample, [other], ["DetectorId", "hour"])
    assert s["DetectorId"].tolist()[0] == 0                       # most frequent value -> code 0
    assert o["DetectorId"].tolist()[1] == 255                     # unseen -> 255
    assert o["DetectorId"].tolist()[2] == s["DetectorId"].tolist()[3]      # NaN has a code of its own
    assert o["hour"].tolist() == [5.0, 6.0, 7.0]


def test_shrey_matrix_has_no_identifiers():
    from src.public_pipelines import shrey_matrix
    inc, _ = shrey_aggregate(toy_rows())
    inc["inc"] = inc.index
    inc["OrgId"] = [7, 9]
    X = shrey_matrix(inc, inc.index.to_numpy(), [])
    n_feat = inc.shape[1] - 5                    # minus inc, start_time, two dominant codes, OrgId
    assert X.shape[1] == n_feat
    assert not np.any(np.all(X == np.array([[7], [9]]), axis=0))
