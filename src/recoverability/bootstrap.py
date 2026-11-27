"""Deterministic cluster bootstrap utilities."""
from __future__ import annotations

import numpy as np


def _cluster_sufficient_statistics(y_true, y_pred, clusters):
    y_true, y_pred, clusters = map(np.asarray, (y_true, y_pred, clusters))
    unique, inverse = np.unique(clusters.astype(str), return_inverse=True)
    totals = np.bincount(inverse).astype(float)
    correct = np.bincount(inverse, weights=(y_true == y_pred).astype(float))
    return unique, correct, totals


def cluster_bootstrap_accuracy(y_true, y_pred, clusters, *, replicates=10_000, seed=2025) -> dict:
    """Percentile CI after resampling whole clusters with replacement."""
    unique, correct, totals = _cluster_sufficient_statistics(y_true, y_pred, clusters)
    rng = np.random.default_rng(seed)
    distribution = np.empty(replicates, dtype=float)
    batch = 512
    for start in range(0, replicates, batch):
        stop = min(start + batch, replicates)
        draw = rng.integers(0, len(unique), size=(stop - start, len(unique)))
        distribution[start:stop] = correct[draw].sum(axis=1) / totals[draw].sum(axis=1)
    low, high = np.quantile(distribution, [0.025, 0.975])
    return {"estimate": float(np.mean(np.asarray(y_true) == np.asarray(y_pred))),
            "ci_low": float(low), "ci_high": float(high), "replicates": replicates, "seed": seed}


def paired_cluster_bootstrap_accuracy_difference(y_true, pred_a, pred_b, clusters, *, replicates=10_000, seed=2025) -> dict:
    """CI for accuracy(A)-accuracy(B), using identical cluster draws."""
    y_true, pred_a, pred_b, clusters = map(np.asarray, (y_true, pred_a, pred_b, clusters))
    unique, inverse = np.unique(clusters.astype(str), return_inverse=True)
    totals = np.bincount(inverse).astype(float)
    ca = np.bincount(inverse, weights=(y_true == pred_a).astype(float))
    cb = np.bincount(inverse, weights=(y_true == pred_b).astype(float))
    rng = np.random.default_rng(seed)
    distribution = np.empty(replicates, dtype=float)
    for start in range(0, replicates, 512):
        stop = min(start + 512, replicates)
        draw = rng.integers(0, len(unique), size=(stop - start, len(unique)))
        denom = totals[draw].sum(axis=1)
        distribution[start:stop] = ca[draw].sum(axis=1) / denom - cb[draw].sum(axis=1) / denom
    low, high = np.quantile(distribution, [0.025, 0.975])
    estimate = float(np.mean(y_true == pred_a) - np.mean(y_true == pred_b))
    return {"estimate": estimate, "ci_low": float(low), "ci_high": float(high),
            "replicates": replicates, "seed": seed}


def _confusion_by_cluster(y_true, y_pred, clusters):
    y_true, y_pred, clusters = map(np.asarray, (y_true, y_pred, clusters))
    unique, inverse = np.unique(clusters.astype(str), return_inverse=True)
    out = np.zeros((len(unique), 4), dtype=float)
    np.add.at(out, (inverse, 2 * y_true.astype(int) + y_pred.astype(int)), 1)
    return unique, out


def _metric_from_confusion(c):
    """Vectorized accuracy, balanced accuracy, and macro-F1 from [...,4]."""
    tn, fp, fn, tp = (c[..., i] for i in range(4))
    total = c.sum(axis=-1)
    accuracy = np.divide(tn + tp, total, out=np.full_like(total, np.nan), where=total > 0)
    tnr = np.divide(tn, tn + fp, out=np.full_like(total, np.nan), where=(tn + fp) > 0)
    tpr = np.divide(tp, tp + fn, out=np.full_like(total, np.nan), where=(tp + fn) > 0)
    balanced = (tnr + tpr) / 2
    f0 = np.divide(2 * tn, 2 * tn + fp + fn, out=np.zeros_like(total), where=(2 * tn + fp + fn) > 0)
    f1 = np.divide(2 * tp, 2 * tp + fp + fn, out=np.zeros_like(total), where=(2 * tp + fp + fn) > 0)
    return {"accuracy": accuracy, "balanced_accuracy": balanced, "macro_f1": (f0 + f1) / 2}


def paired_cluster_bootstrap_metric_difference(y_true, pred_a, pred_b, prob_a, prob_b,
                                               clusters, metric="accuracy", *,
                                               replicates=10_000, seed=2025) -> dict:
    """CI for metric(A)-metric(B) using the same resampled lexeme clusters."""
    y_true = np.asarray(y_true, dtype=int)
    clusters = np.asarray(clusters).astype(str)
    unique, ca = _confusion_by_cluster(y_true, pred_a, clusters)
    unique_b, cb = _confusion_by_cluster(y_true, pred_b, clusters)
    if not np.array_equal(unique, unique_b):
        raise ValueError("Paired bootstrap cluster sets differ")
    rng = np.random.default_rng(seed)
    distribution = np.empty(replicates, dtype=float)
    if metric == "correct_probability":
        pa, pb = np.asarray(prob_a, float), np.asarray(prob_b, float)
        score_a = y_true * pa + (1 - y_true) * (1 - pa)
        score_b = y_true * pb + (1 - y_true) * (1 - pb)
        _, inverse = np.unique(clusters, return_inverse=True)
        sa = np.bincount(inverse, weights=score_a, minlength=len(unique))
        sb = np.bincount(inverse, weights=score_b, minlength=len(unique))
        n = np.bincount(inverse, minlength=len(unique)).astype(float)
        point = float(score_a.mean() - score_b.mean())
    else:
        point_metrics_a = _metric_from_confusion(ca.sum(axis=0)[None, :])
        point_metrics_b = _metric_from_confusion(cb.sum(axis=0)[None, :])
        point = float(point_metrics_a[metric][0] - point_metrics_b[metric][0])
    for start in range(0, replicates, 512):
        stop = min(start + 512, replicates)
        draw = rng.integers(0, len(unique), size=(stop - start, len(unique)))
        if metric == "correct_probability":
            distribution[start:stop] = ((sa[draw].sum(axis=1) / n[draw].sum(axis=1)) -
                                        (sb[draw].sum(axis=1) / n[draw].sum(axis=1)))
        else:
            ma = _metric_from_confusion(ca[draw].sum(axis=1))[metric]
            mb = _metric_from_confusion(cb[draw].sum(axis=1))[metric]
            distribution[start:stop] = ma - mb
    finite = distribution[np.isfinite(distribution)]
    low, high = np.quantile(finite, [0.025, 0.975])
    return {"estimate": point, "ci_low": float(low), "ci_high": float(high),
            "replicates": int(replicates), "seed": int(seed),
            "finite_replicates": int(len(finite))}
