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



def test_followup_weights_and_readings():
    from src.public_pipelines import reading_b0w, reading_b4, reading_draw, row_weights
    assert np.allclose(row_weights(np.array([0, 0, 1, 2, 2, 2])), [0.5, 0.5, 1, 1 / 3, 1 / 3, 1 / 3])
    up, tie, wide, down = [0.02, 0.01, 0.03], [0.005, -0.01, 0.015], [0.02, -0.05, 0.08], [-0.02, -0.03, -0.01]
    e = lambda ci: {"pooled": ci}
    p = {"B0w - our base, TP-AUC": e(wide), "B0w - B0mw-max, TP-AUC": e(tie), "B0mw-max - our base, TP-AUC": e(up),
         "B0mw - our base, TP-AUC": e(tie), "B0mw - our base, macro-F1": down, "B0m - our base, macro-F1": tie,
         "S1 - our base, macro-F1": down, "B0w - B0, TP-AUC": e(up), "B0w share of B0 deficit closed per fold": [1, 1, 1, 0.6, 0.2]}
    r = reading_b0w(p)
    assert r["a"].startswith("not distinguishable") and r["b"] == ["the advantage does not depend on the binary objective"]
    assert r["c"] == "kept: no weaker in macro-F1" and r["e"].startswith("kept")
    p.update({"B0w - our base, TP-AUC": e(tie), "B0w - B0mw-max, TP-AUC": e(up), "B0mw-max - our base, TP-AUC": e(tie),
              "B0mw - our base, macro-F1": up, "B0w share of B0 deficit closed per fold": [1, 1, 0.4, 0.6, 0.2]})
    r = reading_b0w(p)
    assert r["a"].startswith("ties") and r["b"] == ["needs the binary objective"]
    assert r["c"].startswith("restated: B0mw") and r["e"] == "restated"
    t = {"B0": 0.62, "B2": 0.72, "B1": 0.62, "B2-ids": 0.71, "B0w": 0.715}
    P = {"B2w - B0w": e([-0.005, -0.03, 0.02]), "B0w - B2": e([-0.005, -0.03, 0.02])}
    r = reading_draw(t, P)
    assert r["a"] == "add nothing beyond row weighting" and r["b"] == "OrgId carries the gain"
    assert r["d"] == "weighted content reaches the identifier level"
    P["B2w - B0w"] = e([0.01, -0.03, 0.06])                      # upper end 0.06 >= 0.5 G = 0.05
    assert reading_draw(t, P)["a"] == "not separable"
    base = {"seed1_orgid41_tp_median": 0.0, "seed1_tp_auc": 0.95, "B4m 400": 0.99, "B4 1200": 0.95,
            "orgid41_tp_median": {"B4 1200": 0.0}, "contrib_min_over_gap": -0.2}
    assert reading_b4(base) == ["unread"]
    assert reading_b4({**base, "seed1_orgid41_tp_median": 0.9, "seed1_tp_auc": 0.988}) == ["the sample"]
    assert reading_b4({**base, "contrib_min_over_gap": -0.7}) == ["a single feature drives OrgId 41's scores"]


def test_weights_reach_the_multiclass_fit():
    from src.public_pipelines import B_SETS, baklizi_fit_predict
    rng = np.random.default_rng(0)
    n = 3000
    R = pd.DataFrame({c: rng.integers(0, 5, n) for c in B_SETS["content"]})
    R["hour"], R["n_rows_alert"] = rng.integers(0, 24, n).astype(float), rng.integers(1, 9, n).astype(float)
    y = np.where(R["DetectorId"].to_numpy() < 2, 2, rng.integers(0, 2, n))
    w = np.where(y == 2, 5.0, 1.0)
    tr = np.arange(n) < 2000
    a = baklizi_fit_predict(R, y, tr, ~tr, B_SETS["content"], "multiclass", None, n_estimators=20)
    b = baklizi_fit_predict(R, y, tr, ~tr, B_SETS["content"], "multiclass", w, n_estimators=20)
    assert a.shape == (1000, 3) and not np.allclose(a, b)


def test_b4why_readings():
    from src.public_pipelines import reading_b4why
    good = [(0.990, 0.991, 0, 10), (0.988, 0.986, 5, 15), (0.986, 0.995, 0, 50)]       # R above B4m is fine
    r = reading_b4why(0.01, good, (0.2, -3.0), [False, True, True, False])
    assert r["a"] == "a fit failure, not a generalization failure" and r["b"] == "a near-zero-hessian leaf"
    assert r["c"].startswith("reg_lambda = 1 removes") and r["d"].endswith("removes the collapse on fold 0")
    assert r["cause"] == "unregularized near-zero-hessian leaves cause the collapse" and r["model_seeds_collapsing_of_4"] == 2
    assert reading_b4why(0.01, good, (0.2, -3.0), [True, False, False, False])["cause"] == "descriptive (c) only"
    assert reading_b4why(0.01, good, (5.0, -3.0), [True, True, True, True])["cause"] == "descriptive (c) only"
    bad = [(0.990, 0.991, 30, 10)] + good[1:]                                         # residual collapse
    r = reading_b4why(0.9, bad, (0.2, -3.0), [True] * 4)
    assert r["a"] == "a generalization failure" and r["c"].startswith("reg_lambda = 1 does not")
    assert reading_b4why(0.1, [(0.99, 0.98, 0, 0)] + good[1:], (0.2, -3), [True] * 4)["c"].startswith("reg_lambda = 1 does not")


def test_leaf_path_and_split_directions_match_lightgbm():
    import lightgbm as lgb
    from src.public_pipelines import follows_path, leaf_path
    rng = np.random.default_rng(0)
    n = 4000
    X = pd.DataFrame({"c": rng.integers(0, 12, n).astype(np.int16), "x": rng.normal(size=n)})
    X.loc[rng.random(n) < 0.1, "x"] = np.nan
    yb = ((X["c"].to_numpy() % 3 == 0) ^ (np.nan_to_num(X["x"].to_numpy()) > 0.3)).astype(int)
    m = lgb.LGBMClassifier(n_estimators=5, num_leaves=8, max_cat_to_onehot=2, verbose=-1).fit(X, yb, categorical_feature=["c"])
    tree = m.booster_.dump_model()["tree_info"][3]
    leaves = m.predict(X, pred_leaf=True, start_iteration=3, num_iteration=1).reshape(-1)
    for leaf in np.unique(leaves):
        steps = follows_path(leaf_path(tree, int(leaf)), X, m.booster_.feature_name())
        assert np.array_equal(steps[-1], leaves == leaf)


def test_b4path_readings():
    from src.public_pipelines import feature_kind, reading_counterfactual, reading_path
    sp_ = [{"feature": "m3", "train_cond": 0.05, "scored_cond": 0.99, "log_ratio_share": 0.8},
           {"feature": "DetectorId", "train_cond": 0.9, "scored_cond": 0.95, "log_ratio_share": 0.2}]
    assert reading_path(sp_)[0] == "one split: m3"
    sp_[0]["log_ratio_share"] = 0.4
    sp_.append({"feature": "m7", "train_cond": 0.3, "scored_cond": 0.92, "log_ratio_share": 0.4})
    r, div = reading_path(sp_)
    assert r == "several splits" and [d["feature"] for d in div] == ["m3", "m7"]
    assert reading_path([{"feature": "x", "train_cond": 0.8, "scored_cond": 0.9, "log_ratio_share": 1.0}])[0] == "no diverging split"
    assert feature_kind("m12") == "a memory feature" and feature_kind("MitreTechniques") == "a content feature"
    assert feature_kind("n_rows_alert") == "a row-count feature"
    assert reading_counterfactual(0.05, 0.9, 0.02, 0.95) == "the nested count offset routes OrgId 41 into the leaf"
    assert reading_counterfactual(0.6, 0.1, 0.02, 0.95) == "3-fold memory as a whole"
    assert reading_counterfactual(0.6, 0.1, 0.5, 0.2) == "unread"


def test_params_reading():
    from src.public_pipelines import reading_geo, reading_params
    assert reading_params(0.705, 0.683, 0.711, [-0.006, -0.02, 0.01]).startswith("our content-only model was held back")
    assert reading_params(0.705, 0.683, 0.711, [-0.006, -0.02, -0.001]).startswith("partly")
    assert reading_params(0.686, 0.683, 0.711, [-0.025, -0.04, -0.01]).startswith("neither of two fixed settings")
    assert reading_geo(0.1, [0.025, 0.01, 0.04]) == "the lift rests on the geography codes"
    assert reading_geo(0.8, [0.005, -0.01, 0.02]) == "not the geography codes"
    assert reading_geo(0.5, [0.01, 0.001, 0.02]) == "partly"


def test_column_reading():
    from src.public_pipelines import reading_column
    assert reading_column(0.1, [0.025, 0.01, 0.04]) == "the column carries the lift"
    assert reading_column(0.1, [0.025, -0.001, 0.04]) == "partly"
    assert reading_column(0.9, [0.0, -0.01, 0.01]) == "not the column"


def test_rareorg_readings_and_flags():
    from src.public_pipelines import B_VOCAB, rare_flag_transform, reading_rw, reading_split, size_flag_transform_factory
    assert reading_split(0.8, [0.07, 0.03, 0.1], [0.01, -0.01, 0.03], 0.09).startswith("a rare / frequent")
    assert reading_split(0.1, [0.01, -0.02, 0.03], [0.08, 0.05, 0.1], 0.09) == "not reproduced"
    assert reading_split(0.5, [0.04, 0.01, 0.07], [0.04, 0.01, 0.07], 0.09) == "partly"
    assert reading_rw([0.0, -0.01, 0.01], 0.8, 0.0) == "incident size suffices (W)"
    assert reading_rw([0.04, 0.02, 0.06], 0.3, 0.45) == "organization rarity adds beyond incident size (R)"
    assert reading_rw([0.02, -0.01, 0.05], 0.4, 0.2).startswith("the rare / frequent")
    Xs = pd.DataFrame({"OrgId": [0, 1, B_VOCAB, B_VOCAB], "x": [1, 2, 3, 4]})
    Xp = pd.DataFrame({"OrgId": [B_VOCAB, B_VOCAB], "x": [5, 6]})
    a, b = rare_flag_transform(Xs, Xp, None, None)
    assert a["org_frequent"].tolist() == [1, 1, 0, 0] and b["org_frequent"].tolist() == [0, 0] and "OrgId" not in a
    tf, info = size_flag_transform_factory(np.array([1, 2, 50, 100, 7, 9]))
    a, b = tf(Xs, Xp, np.array([0, 1, 2, 3]), np.array([4, 5]))
    assert a["incident_large"].tolist() == [0, 1, 1, 1] or a["incident_large"].tolist() == [0, 0, 1, 1]
    assert b["incident_large"].tolist() == [0, 0] and info["share0_target"] == [0.5]
