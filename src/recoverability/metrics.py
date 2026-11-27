"""Binary classification metrics."""
from __future__ import annotations

import math

import numpy as np
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, roc_auc_score


def binary_metrics(y_true, y_pred, y_prob=None) -> dict[str, float]:
    """Accuracy, balanced accuracy, macro-F1 and (when probabilities are given) ROC-AUC."""
    y_true = np.asarray(y_true, dtype=int)
    y_pred = np.asarray(y_pred, dtype=int)
    result = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "roc_auc": math.nan,
    }
    if y_prob is not None and np.unique(y_true).size == 2:
        result["roc_auc"] = float(roc_auc_score(y_true, np.asarray(y_prob, dtype=float)))
    return result


def safe_metrics(y_true, y_pred, y_prob) -> dict[str, float]:
    """Binary metrics that fall back to accuracy alone when only one class is present."""
    if np.unique(y_true).size < 2:
        return {"accuracy": float(np.mean(np.asarray(y_true) == np.asarray(y_pred))),
                "balanced_accuracy": np.nan, "macro_f1": np.nan, "roc_auc": np.nan}
    return binary_metrics(y_true, y_pred, y_prob)


def correct_class_probability(y_true, y_prob) -> float:
    """Mean probability assigned to the true class."""
    y_true = np.asarray(y_true)
    y_prob = np.asarray(y_prob, dtype=float)
    return float(np.mean(y_true * y_prob + (1 - y_true) * (1 - y_prob)))
