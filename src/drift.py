"""Distribution shift between two samples of label-free incident features: PSI and the KS statistic.

PSI (population stability index) = sum over bins of (q - p) * ln(q / p), with p, q the bin shares in the
reference and the compared sample. Bins are quantiles of the reference (ties merged, so a count feature that is
mostly zero gets few bins). Common reading: < 0.1 stable, 0.1-0.25 moderate shift, > 0.25 large shift.
KS = the largest gap between the two empirical CDFs (scipy.stats.ks_2samp). With hundreds of thousands of
incidents every p-value is tiny, so the statistic itself (an effect size) is reported, not the p-value.
"""
import numpy as np
import pandas as pd
from scipy.stats import ks_2samp

EPS = 1e-4


def psi(reference, compared, bins=10):
    """PSI with quantile bins of the reference; a feature with at most `bins` distinct values (flags, small
    counts) is binned by its values instead, otherwise a rare 0/1 flag would collapse into one bin."""
    ref = np.asarray(reference, dtype=float)
    cmp_ = np.asarray(compared, dtype=float)
    values = np.unique(np.concatenate([ref, cmp_]))
    if len(values) <= bins:
        edges = np.concatenate([[-np.inf], (values[:-1] + values[1:]) / 2, [np.inf]])
    else:
        edges = np.unique(np.quantile(ref, np.linspace(0, 1, bins + 1)))
        if len(edges) < 2:
            return 0.0
        edges[0], edges[-1] = -np.inf, np.inf
    p = np.histogram(ref, edges)[0] / len(ref)
    q = np.histogram(cmp_, edges)[0] / len(cmp_)
    p, q = np.clip(p, EPS, None), np.clip(q, EPS, None)
    return float(np.sum((q - p) * np.log(q / p)))


def drift_table(reference, compared, columns, bins=10, ks_sample=200_000, seed=0):
    """PSI and KS statistic per column, sorted by PSI."""
    rng = np.random.default_rng(seed)
    rows = []
    for c in columns:
        a, b = reference[c].to_numpy(dtype=float), compared[c].to_numpy(dtype=float)
        a_s = a if len(a) <= ks_sample else rng.choice(a, ks_sample, replace=False)
        b_s = b if len(b) <= ks_sample else rng.choice(b, ks_sample, replace=False)
        rows.append({"feature": c, "psi": psi(a, b, bins), "ks": float(ks_2samp(a_s, b_s).statistic),
                     "mean_ref": float(a.mean()), "mean_cmp": float(b.mean())})
    return pd.DataFrame(rows).sort_values("psi", ascending=False).reset_index(drop=True)
