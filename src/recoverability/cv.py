"""Lexeme-grouped cross-validation, linear probes, permutation and speaker normalisation."""
from __future__ import annotations

from contextlib import nullcontext

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from .metrics import binary_metrics

PROBE_METRICS = ("accuracy", "balanced_accuracy", "macro_f1", "roc_auc")


def group_kfold_assignments(groups, n_splits: int = 5) -> np.ndarray:
    """Unshuffled GroupKFold test-fold index for every row."""
    groups = np.asarray(groups)
    folds = np.full(len(groups), -1, dtype=int)
    for fold, (_, test) in enumerate(GroupKFold(n_splits=n_splits).split(np.zeros(len(groups)), groups=groups)):
        folds[test] = fold
    if np.any(folds < 0):
        raise RuntimeError("Some rows received no fold")
    validate_group_folds(groups, folds)
    return folds


def validate_group_folds(groups, folds) -> None:
    """Raise if any group occurs in more than one fold."""
    seen = {}
    for group, fold in zip(groups, folds):
        previous = seen.setdefault(str(group), int(fold))
        if previous != int(fold):
            raise ValueError(f"Group {group!r} occurs in folds {previous} and {fold}")


def make_probe(seed: int, C: float = 1.0, max_iter: int = 1000) -> Pipeline:
    """Standardiser plus L2 logistic regression."""
    return Pipeline([
        ("scaler", StandardScaler()),
        ("classifier", LogisticRegression(C=C, solver="lbfgs", max_iter=max_iter, random_state=seed)),
    ])


def make_records(vowels: pd.DataFrame, fold_map: pd.Series) -> pd.DataFrame:
    """Identifier, fold and ATR-label table aligned with ``vowels``."""
    return pd.DataFrame({
        "vowel_token_id": vowels["vowel_token_id"].astype(str),
        "word_token_id": vowels["word_token_id"].astype(str),
        "lexeme_id": vowels["lexeme_id"].astype(str),
        "speaker_id": vowels["speaker_id"].astype(str),
        "fold": vowels["lexeme_id"].map(fold_map).astype(int),
        "true_label": vowels["atr_label"].astype(int),
    })


def fivefold_probe(X, records: pd.DataFrame, *, seed: int = 42, single_thread: bool = True,
                   groups_column: str = "lexeme_id"):
    """Fit fold-local probes; return OOF labels, probabilities, fold rows, pooled metrics and fold SDs."""
    X = np.asarray(X)
    y = records["true_label"].to_numpy(dtype=int)
    folds = records["fold"].to_numpy(dtype=int)
    pred = np.full(len(y), -1, dtype=int)
    prob = np.full(len(y), np.nan, dtype=float)
    rows = []
    for fold in sorted(np.unique(folds)):
        train, test = folds != fold, folds == fold
        if np.unique(y[train]).size != 2:
            raise ValueError(f"Training fold {fold} does not contain both labels")
        model = make_probe(seed)
        with threadpool_limits(limits=1) if single_thread else nullcontext():
            model.fit(X[train], y[train])
            pred[test] = model.predict(X[test])
            prob[test] = model.predict_proba(X[test])[:, 1]
        rows.append({"aggregate": "fold", "fold": int(fold), "N": int(test.sum()),
                     "N_groups": int(records.loc[test, groups_column].nunique()),
                     "class_0_count": int((y[test] == 0).sum()), "class_1_count": int((y[test] == 1).sum()),
                     **binary_metrics(y[test], pred[test], prob[test])})
    if np.any(pred < 0) or np.any(~np.isfinite(prob)):
        raise RuntimeError("Incomplete OOF predictions")
    pooled = binary_metrics(y, pred, prob)
    fold_sd = {f"{m}_fold_sd": float(np.nanstd([r[m] for r in rows], ddof=1)) for m in PROBE_METRICS}
    return pred, prob, rows, pooled, fold_sd


def fold_means(rows: list[dict]) -> dict[str, float]:
    """Mean of each probe metric across fold rows."""
    return {m: float(np.nanmean([r[m] for r in rows])) for m in PROBE_METRICS}


def permute_labels_within_groups(y: np.ndarray, groups: np.ndarray, seed: int) -> np.ndarray:
    """Shuffle labels independently inside each group."""
    rng = np.random.default_rng(seed)
    y_perm = np.asarray(y).copy()
    g = np.asarray(groups)
    for grp in np.unique(g):
        idx = np.where(g == grp)[0]
        y_perm[idx] = rng.permutation(y_perm[idx])
    return y_perm


def speaker_normalize(X, train_mask, test_mask, speakers, epsilon: float = 1e-8):
    """Z-score each speaker with training-fold statistics only; fall back to global training statistics."""
    train_idx = np.flatnonzero(train_mask)
    test_idx = np.flatnonzero(test_mask)
    Xtr = X[train_idx].copy()
    Xte = X[test_idx].copy()
    global_mean = Xtr.mean(0)
    global_sd = Xtr.std(0)
    global_sd = np.where(global_sd > epsilon, global_sd, 1.0)
    fallbacks = []
    for speaker in np.unique(speakers):
        tr_local = np.flatnonzero(speakers[train_idx] == speaker)
        te_local = np.flatnonzero(speakers[test_idx] == speaker)
        if len(tr_local) < 2:
            if len(tr_local):
                Xtr[tr_local] = (Xtr[tr_local] - global_mean) / global_sd
            if len(te_local):
                Xte[te_local] = (Xte[te_local] - global_mean) / global_sd
            fallbacks.append((speaker, "insufficient_training_observations", X.shape[1]))
            continue
        mean = Xtr[tr_local].mean(0)
        sd = Xtr[tr_local].std(0)
        bad = (~np.isfinite(sd)) | (sd <= epsilon)
        safe = np.where(bad, 1.0, sd)
        orig_tr = Xtr[tr_local].copy()
        orig_te = Xte[te_local].copy()
        Xtr[tr_local] = (orig_tr - mean) / safe
        if len(te_local):
            Xte[te_local] = (orig_te - mean) / safe
        if bad.any():
            Xtr[np.ix_(tr_local, bad)] = (orig_tr[:, bad] - global_mean[bad]) / global_sd[bad]
            if len(te_local):
                Xte[np.ix_(te_local, bad)] = (orig_te[:, bad] - global_mean[bad]) / global_sd[bad]
            fallbacks.append((speaker, "zero_or_unstable_feature_variance", int(bad.sum())))
    return train_idx, test_idx, Xtr, Xte, fallbacks


def fold_reference_baselines(y: np.ndarray, folds: np.ndarray, seed: int) -> dict[str, np.ndarray]:
    """Training-fold majority and stratified-random OOF predictions."""
    majority = np.full(len(y), -1)
    stratified = np.full(len(y), -1)
    rng = np.random.default_rng(seed)
    for fold in range(int(folds.max()) + 1):
        train, test = folds != fold, folds == fold
        majority[test] = int(np.mean(y[train]) >= .5)
        stratified[test] = rng.binomial(1, np.mean(y[train]), size=test.sum())
    return {"majority": majority, "stratified_random": stratified}
