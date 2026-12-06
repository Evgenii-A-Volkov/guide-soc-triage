"""Partition helpers of src.partition_robustness on toy reference counts."""
import numpy as np

from src.partition_robustness import build_partitions, labels_from_edges, quantile_edges


def test_labels_from_edges():
    assert labels_from_edges([1, 5, 50]) == ["0", "1-4", "5-49", "50+"]
    assert labels_from_edges([1, 2, 4]) == ["0", "1", "2-3", "4+"]


def test_quantile_edges_start_at_one_and_increase():
    n_ref = np.r_[np.zeros(50), np.arange(1, 101)]
    e = quantile_edges(n_ref, 4)
    assert e[0] == 1 and all(a < b for a, b in zip(e, e[1:])) and len(e) == 4


def test_zero_group_and_cross_partition_codes():
    n_ref = np.array([0, 0, 3, 7, 60, 200, 1, 12])
    size = np.array([0, 2, 1, 0, 2, 1, 0, 2])
    parts, _ = build_partitions(n_ref, size)
    for name, (g, labs) in parts.items():
        assert g.min() >= 0 and g.max() < len(labs), name
        if name != "D4 x size":
            assert labs[0] == "0" and ((g == 0) == (n_ref == 0)).all(), name
    g, labs = parts["D4 x size"]
    assert len(labs) == 12 and labs[g[4]] == "50+ x >= 2,000" and labs[g[0]] == "0 x < 200"
