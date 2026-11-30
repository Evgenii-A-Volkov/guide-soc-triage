"""Evaluation metrics shared by every experiment.

Point metrics: macro-F1, per-class precision / recall / F1, accuracy, balanced accuracy, log-loss.
Uncertainty:
    bootstrap_ci        - CI of one metric; resampling unit = incident, or a cluster (e.g. OrgId)
    paired_bootstrap    - CI of the difference of two predictors scored on the same incidents
Decomposition:
    slice_table         - share x score per slice (macro-F1 is not additive, accuracy and log-loss are)
Resources:
    Timer, model_size_mb, log_run  - training / inference time and model size for the report

All bootstrap code works on counts, not on rows. For hard predictions an incident contributes to one cell
(true, predicted) or (true, pred_a, pred_b); a resample is a vector of cell counts. Without clusters the
cell counts of a resample are Multinomial(n, observed cell shares), which is exactly the incident
bootstrap. With clusters, each cluster's cell counts are added with multinomial cluster weights. This is
fast for hundreds of thousands of incidents and thousands of organizations.
"""
import json
import pickle
import subprocess
import time
from contextlib import contextmanager

import numpy as np
import pandas as pd

from src.config import RESULTS_DIR, ROOT, SEED

CLASSES = ("BenignPositive", "FalsePositive", "TruePositive")
SHORT = {"BenignPositive": "BP", "FalsePositive": "FP", "TruePositive": "TP"}
K = len(CLASSES)
EPS = 1e-15


# ---------------------------------------------------------------- encoding

def encode(y):
    """Labels (strings or codes 0..K-1) -> int codes in CLASSES order."""
    y = np.asarray(y)
    if y.dtype.kind in "iu":
        return y.astype(np.int64)
    codes = pd.Categorical(y, categories=CLASSES).codes.astype(np.int64)
    if (codes < 0).any():
        raise ValueError(f"labels outside {CLASSES}: {set(y[codes < 0])}")
    return codes


def confusion(y_true, y_pred):
    """K x K confusion matrix, rows = true class, columns = predicted class."""
    t, p = encode(y_true), encode(y_pred)
    return np.bincount(t * K + p, minlength=K * K).reshape(K, K)


# ---------------------------------------------------------------- point metrics from a confusion matrix
# Functions named *_cm accept one matrix (K, K) or a stack (..., K, K) and return one value per matrix.

def per_class_cm(cm):
    """Precision, recall, F1 per class. A class with no true and no predicted cases gets F1 = 0
    (macro averages skip such classes, see macro_f1_cm)."""
    cm = np.asarray(cm, dtype=float)
    tp = np.diagonal(cm, axis1=-2, axis2=-1)
    pred = cm.sum(axis=-2)
    true = cm.sum(axis=-1)
    with np.errstate(invalid="ignore", divide="ignore"):
        precision = np.where(pred > 0, tp / pred, 0.0)
        recall = np.where(true > 0, tp / true, 0.0)
        f1 = np.where(pred + true > 0, 2 * tp / (pred + true), 0.0)
    return precision, recall, f1


def _present(cm):
    cm = np.asarray(cm, dtype=float)
    return (cm.sum(axis=-1) + cm.sum(axis=-2)) > 0


def macro_f1_cm(cm):
    """Mean F1 over classes present in the true or predicted labels (sklearn's default). On full splits all
    three classes are present; on small slices (e.g. one org with no TP) an absent class is not counted as 0."""
    f1 = per_class_cm(cm)[2]
    present = _present(cm)
    return (f1 * present).sum(axis=-1) / np.maximum(present.sum(axis=-1), 1)


def accuracy_cm(cm):
    cm = np.asarray(cm, dtype=float)
    return np.trace(cm, axis1=-2, axis2=-1) / cm.sum(axis=(-2, -1))


def balanced_accuracy_cm(cm):
    """Mean recall over classes that occur in the true labels."""
    cm = np.asarray(cm, dtype=float)
    recall = per_class_cm(cm)[1]
    present = cm.sum(axis=-1) > 0
    return (recall * present).sum(axis=-1) / np.maximum(present.sum(axis=-1), 1)


CM_METRICS = {"macro_f1": macro_f1_cm, "accuracy": accuracy_cm, "balanced_accuracy": balanced_accuracy_cm}


def macro_f1(y_true, y_pred):
    return float(macro_f1_cm(confusion(y_true, y_pred)))


def accuracy(y_true, y_pred):
    return float(accuracy_cm(confusion(y_true, y_pred)))


def log_loss(y_true, proba):
    """Mean negative log-likelihood; proba columns in CLASSES order, clipped at EPS."""
    return float(log_losses(y_true, proba).mean())


def log_losses(y_true, proba):
    """Per-incident negative log-likelihood (the additive unit used by slice_table)."""
    t = encode(y_true)
    p = np.asarray(proba, dtype=float)
    return -np.log(np.clip(p[np.arange(len(t)), t], EPS, 1.0))


def report(y_true, y_pred, proba=None):
    """One-row summary plus per-class precision / recall / F1, as a flat dict (fits a results table)."""
    cm = confusion(y_true, y_pred)
    precision, recall, f1 = per_class_cm(cm)
    out = {"n": int(cm.sum()), "macro_f1": float(macro_f1_cm(cm)), "accuracy": float(accuracy_cm(cm)),
           "balanced_accuracy": float(balanced_accuracy_cm(cm))}
    if proba is not None:
        out["log_loss"] = log_loss(y_true, proba)
    for k, name in enumerate(CLASSES):
        s = SHORT[name]
        out[f"P_{s}"], out[f"R_{s}"], out[f"F1_{s}"] = float(precision[k]), float(recall[k]), float(f1[k])
    return out


def confusion_frame(y_true, y_pred, normalize=False):
    cm = confusion(y_true, y_pred).astype(float)
    if normalize:
        cm = cm / cm.sum(axis=1, keepdims=True)
    names = [SHORT[c] for c in CLASSES]
    return pd.DataFrame(cm, index=[f"true {n}" for n in names], columns=[f"pred {n}" for n in names])


# ---------------------------------------------------------------- bootstrap machinery
# The resampling unit depends on the protocol:
#   official / temporal  - the same organizations are scored, so resample alert components (incidents linked by a
#                          shared alert) independently; each org keeps its expected size (stratified by org)
#   org-holdout          - the question is "a new set of organizations": resample whole OrgIds
# Clustered resampling uses Poisson(1) weights per cluster (the Poisson bootstrap), drawn in batches, so memory
# stays small with 500k+ clusters and every cluster is weighted independently.

POISSON_BATCH = 25


def _cluster_codes(clusters, n):
    if clusters is None:
        return None
    codes = pd.factorize(np.asarray(clusters))[0]
    if len(codes) != n:
        raise ValueError("clusters must have one value per incident")
    return codes


def effective_clusters(clusters):
    """Effective number of clusters, (sum n_c)^2 / sum n_c^2: how many equal-size clusters the data is worth."""
    sizes = np.bincount(pd.factorize(np.asarray(clusters))[0]).astype(float)
    return float(sizes.sum() ** 2 / (sizes ** 2).sum())


def _poisson_weighted(per_cluster, n_boot, rng):
    """(n_boot, d) = Poisson(1) cluster weights @ per_cluster (n_clusters, d), computed in batches."""
    out = np.empty((n_boot, per_cluster.shape[1]))
    for s in range(0, n_boot, POISSON_BATCH):
        m = min(POISSON_BATCH, n_boot - s)
        w = rng.poisson(1.0, size=(m, per_cluster.shape[0])).astype(np.float32)
        out[s:s + m] = w @ per_cluster
    return out


def _resample_counts(cells, n_cells, clusters, n_boot, rng):
    """(n_boot, n_cells) cell counts of bootstrap resamples, plus the observed counts."""
    observed = np.bincount(cells, minlength=n_cells)
    if clusters is None:
        n = observed.sum()
        return rng.multinomial(n, observed / n, size=n_boot), observed
    per_cluster = np.zeros((clusters.max() + 1, n_cells), dtype=np.float32)
    np.add.at(per_cluster, (clusters, cells), 1)
    return _poisson_weighted(per_cluster, n_boot, rng), observed


def _resample_means(values, clusters, n_boot, rng):
    """(n_boot,) resampled means of an additive per-incident value (each incident its own cluster if None)."""
    values = np.asarray(values, dtype=float)
    cl = np.arange(len(values)) if clusters is None else clusters
    n_clusters = cl.max() + 1
    per_cluster = np.stack([np.bincount(cl, weights=values, minlength=n_clusters),
                            np.bincount(cl, minlength=n_clusters)], axis=1).astype(np.float32)
    s = _poisson_weighted(per_cluster, n_boot, rng)
    return s[:, 0] / s[:, 1]


def _interval(point, samples, level):
    lo, hi = np.quantile(samples, [(1 - level) / 2, (1 + level) / 2])
    return {"estimate": float(point), "ci_low": float(lo), "ci_high": float(hi), "se": float(np.std(samples, ddof=1))}


def _unit(cl):
    return {"unit": "incident" if cl is None else "cluster",
            "n_clusters": None if cl is None else int(cl.max() + 1),
            "n_clusters_eff": None if cl is None else round(effective_clusters(cl), 1)}


def bootstrap_ci(y_true, y_pred=None, proba=None, metric="macro_f1", clusters=None,
                 n_boot=2000, level=0.95, seed=SEED):
    """Percentile bootstrap CI of a metric.

    metric: "macro_f1", "accuracy", "balanced_accuracy" (needs y_pred) or "log_loss" (needs proba).
    clusters: None = resample incidents; an array = resample clusters (alert components or OrgIds, see above).
    The result reports the number and the effective number of clusters.
    """
    rng = np.random.default_rng(seed)
    n = len(y_true)
    cl = _cluster_codes(clusters, n)
    if metric == "log_loss":
        losses = log_losses(y_true, proba)
        out = _interval(losses.mean(), _resample_means(losses, cl, n_boot, rng), level)
    else:
        fn = CM_METRICS[metric]
        cells = encode(y_true) * K + encode(y_pred)
        counts, observed = _resample_counts(cells, K * K, cl, n_boot, rng)
        out = _interval(fn(observed.reshape(K, K)), fn(counts.reshape(-1, K, K)), level)
    out.update(metric=metric, n=n, n_boot=n_boot, **_unit(cl))
    return out


def paired_bootstrap(y_true, pred_a, pred_b, metric="macro_f1", clusters=None,
                     n_boot=2000, level=0.95, seed=SEED):
    """Difference metric(a) - metric(b) on the same incidents, resampled jointly.

    For hard-label metrics pred_a / pred_b are labels; for "log_loss" they are probability matrices.
    p_value: two-sided percentile-inversion p-value of "no difference" (share of resampled differences on
    the other side of zero, doubled). If no resample crosses zero, p_value = 1 / n_boot and p_below = True,
    read as "p < 1 / n_boot".
    """
    rng = np.random.default_rng(seed)
    n = len(y_true)
    cl = _cluster_codes(clusters, n)
    if metric == "log_loss":
        diff = log_losses(y_true, pred_a) - log_losses(y_true, pred_b)
        point, samples = diff.mean(), _resample_means(diff, cl, n_boot, rng)
    else:
        fn = CM_METRICS[metric]
        t, a, b = encode(y_true), encode(pred_a), encode(pred_b)
        cells = (t * K + a) * K + b
        counts, observed = _resample_counts(cells, K ** 3, cl, n_boot, rng)

        def score(c):
            c = c.reshape(*c.shape[:-1], K, K, K)  # (.., true, a, b)
            return fn(c.sum(axis=-1)) - fn(c.sum(axis=-2))

        point, samples = score(observed), score(counts)
    out = _interval(point, samples, level)
    p = 2 * min((samples <= 0).mean(), (samples >= 0).mean())
    out.update(metric=f"{metric} (a - b)", p_value=float(max(min(1.0, p), 1 / n_boot)), p_below=bool(p == 0),
               n=n, n_boot=n_boot, **_unit(cl))
    return out


# ---------------------------------------------------------------- decomposition by slice

def slice_table(y_true, y_pred, slices, proba=None):
    """Per-slice share, accuracy, macro-F1 (and log-loss), with additive contributions.

    share * accuracy summed over slices = overall accuracy; share * log_loss summed = overall log-loss.
    Macro-F1 per slice is shown for reading, but it does not add up to the overall macro-F1.
    """
    t, p = encode(y_true), encode(y_pred)
    df = pd.DataFrame({"slice": np.asarray(slices), "t": t, "p": p})
    if proba is not None:
        df["loss"] = log_losses(t, proba)
    rows = []
    for name, g in df.groupby("slice", sort=True, observed=True):
        cm = confusion(g["t"].to_numpy(), g["p"].to_numpy())
        row = {"slice": name, "n": len(g), "share": len(g) / len(df),
               "TP_share": float((g["t"] == CLASSES.index("TruePositive")).mean()),
               "accuracy": float(accuracy_cm(cm)), "macro_f1": float(macro_f1_cm(cm))}
        if proba is not None:
            row["log_loss"] = float(g["loss"].mean())
        rows.append(row)
    out = pd.DataFrame(rows)
    out["acc_contribution"] = out["share"] * out["accuracy"]
    if proba is not None:
        out["loss_contribution"] = out["share"] * out["log_loss"]
    return out


# ---------------------------------------------------------------- time and size

class Timer:
    """with Timer() as t: ...; t.seconds"""

    def __enter__(self):
        self._start = time.perf_counter()
        return self

    def __exit__(self, *exc):
        self.seconds = time.perf_counter() - self._start
        return False


@contextmanager
def timed(log, key):
    """Add the wall time of a block to dict log[key] (seconds)."""
    start = time.perf_counter()
    yield
    log[key] = log.get(key, 0.0) + time.perf_counter() - start


def model_size_mb(model):
    """Size of the pickled model in MB (a uniform measure across libraries)."""
    return len(pickle.dumps(model, protocol=pickle.HIGHEST_PROTOCOL)) / 2 ** 20


def git_hash():
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True,
                              text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def log_run(record, path=RESULTS_DIR / "runs.jsonl", seed=SEED):
    """Append one experiment record (name, protocol, metrics, seconds, size) to results/runs.jsonl,
    stamped with the time, the seed and the git commit of the code."""
    record = {"logged_at": time.strftime("%Y-%m-%d %H:%M:%S"), "seed": seed, "git": git_hash(), **record}
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(record, default=float) + "\n")
    return record
