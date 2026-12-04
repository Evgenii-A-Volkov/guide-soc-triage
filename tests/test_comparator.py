"""The likelihood-ratio chain and the shared-key filter of src.comparator on toy tables."""
import numpy as np
import pandas as pd

from src.baselines import smooth
from src.comparator import drop_shared_keys, lr_chain

PI = np.array([[0.5, 0.3, 0.2]])


def toy(levels):
    """levels: {name: (n, 3) counts}; detector set first."""
    return {k: np.asarray(v, float) for k, v in levels.items()}


def test_detector_set_alone_equals_smooth():
    lv = toy({"sig": [[10, 5, 5]]})
    assert np.allclose(lr_chain(lv, PI, 3, order=[]), smooth(lv["sig"], PI, 3))


def test_level_without_reference_leaves_p_unchanged():
    lv = toy({"sig": [[10, 5, 5]], "xorg_ip": [[0, 0, 0]]})
    assert np.allclose(lr_chain(lv, PI, 3, order=["xorg_ip"]), smooth(lv["sig"], PI, 3))


def test_key_with_population_mix_leaves_p_unchanged_whatever_its_count():
    lv = toy({"sig": [[10, 5, 5]], "xorg_cloud_app": [[50000, 30000, 20000]]})
    assert np.allclose(lr_chain(lv, PI, 3, order=["xorg_cloud_app"]), smooth(lv["sig"], PI, 3), atol=1e-6)


def test_pure_key_moves_p_toward_its_grade():
    lv = toy({"sig": [[10, 5, 5]], "xorg_ip": [[0, 0, 20]]})
    base = smooth(lv["sig"], PI, 3)
    p = lr_chain(lv, PI, 3, order=["xorg_ip"])
    assert p[0, 2] > base[0, 2] and p[0, 0] < base[0, 0]


def test_extreme_counts_give_finite_normalized_rows():
    lv = toy({"sig": [[1e5, 0, 0]], "xorg_ip": [[0, 1e5, 0]], "xorg_file": [[0, 0, 1e5]]})
    p = lr_chain(lv, PI, 1, order=["xorg_ip", "xorg_file"])
    assert np.isfinite(p).all() and np.allclose(p.sum(1), 1)


def test_shared_key_filter_with_infinite_x_keeps_every_link():
    links = {"xorg_ip": pd.DataFrame({"iid": [0, 1, 2, 3], "key": [7, 7, 8, 9]})}
    org = np.array([10, 11, 12, 13])
    ref = np.array([True, True, True, False])
    out = drop_shared_keys(links, org, ref, np.inf)
    assert out["xorg_ip"].equals(links["xorg_ip"])
    out1 = drop_shared_keys(links, org, ref, 1)          # key 7 is carried by 2 reference organizations
    assert set(out1["xorg_ip"]["key"]) == {8, 9}
