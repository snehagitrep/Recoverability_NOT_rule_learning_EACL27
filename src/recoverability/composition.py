"""Composition of out-of-fold vowel ATR predictions into word-harmony predictions."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .bootstrap import cluster_bootstrap_accuracy
from .metrics import binary_metrics


def hard_composition(predicted_atr) -> int:
    """1 when every predicted vowel ATR value agrees, else 0."""
    values = np.asarray(predicted_atr, dtype=int)
    if values.size == 0:
        raise ValueError("Composition requires at least one vowel")
    return int(np.all(values == values[0]))


def probabilistic_harmony(p_plus) -> float:
    """Probability that all vowels share one ATR value, assuming independent vowel predictions."""
    probabilities = np.asarray(p_plus, dtype=float)
    if probabilities.size == 0 or np.any(~np.isfinite(probabilities)):
        raise ValueError("Composition requires finite vowel probabilities")
    if np.any((probabilities < 0) | (probabilities > 1)):
        raise ValueError("Probabilities must lie in [0, 1]")
    tiny = np.finfo(float).tiny
    log_all_plus = np.log(np.clip(probabilities, tiny, 1.0)).sum()
    log_all_minus = np.log(np.clip(1.0 - probabilities, tiny, 1.0)).sum()
    return float(np.exp(np.logaddexp(log_all_plus, log_all_minus)))


def compose(vowel_predictions: pd.DataFrame, words: pd.DataFrame, model: str, layer) -> pd.DataFrame:
    """Word-level hard and probabilistic composition of OOF vowel predictions."""
    required = {"vowel_token_id", "word_token_id", "true_label", "predicted_label",
                "predicted_probability", "fold", "lexeme_id"}
    if not required <= set(vowel_predictions):
        raise ValueError(f"Missing composition columns: {required - set(vowel_predictions)}")
    rows = []
    for word_id, group in vowel_predictions.groupby("word_token_id", sort=False):
        if group["fold"].nunique() != 1 or group.lexeme_id.nunique() != 1:
            raise ValueError(f"Inconsistent OOF grouping for {word_id}")
        rows.append({"word_token_id": word_id, "lexeme_id": group.lexeme_id.iloc[0],
                     "fold": int(group["fold"].iloc[0]), "n_vowels": len(group),
                     "hard_predicted_label": hard_composition(group.predicted_label),
                     "harmonized_probability": probabilistic_harmony(group.predicted_probability)})
    result = pd.DataFrame(rows)
    result["probabilistic_predicted_label"] = (result.harmonized_probability >= 0.5).astype(int)
    labels = words[["word_token_id", "word_harmony_binary", "speaker_id", "n_vowels"]].rename(
        columns={"n_vowels": "annotated_n_vowels"})
    result = result.merge(labels, on="word_token_id", validate="one_to_one")
    if not (result.n_vowels == result.annotated_n_vowels).all():
        raise ValueError("Composition vowel count mismatch")
    result["model"] = model
    result["vowel_layer"] = layer
    return result


def composition_metric_rows(frame: pd.DataFrame, model: str, layer, replicates: int, seed: int) -> list[dict]:
    """Metrics and lexeme-bootstrap CIs for hard/probabilistic composition on all and multi-vowel words."""
    rows = []
    for subset_name, subset in [("full", frame), ("multi_vowel_only", frame[frame.n_vowels > 1])]:
        for method, pred_col, prob_col in [("hard", "hard_predicted_label", None),
                                           ("probabilistic", "probabilistic_predicted_label", "harmonized_probability")]:
            metrics = binary_metrics(subset.word_harmony_binary, subset[pred_col], subset[prob_col] if prob_col else None)
            ci = cluster_bootstrap_accuracy(subset.word_harmony_binary, subset[pred_col], subset.lexeme_id,
                                            replicates=replicates, seed=seed)
            rows.append({"analysis": "word_composition", "feature_model": model, "vowel_layer": layer,
                         "method": method, "subset": subset_name, "N": len(subset),
                         "N_groups": subset.lexeme_id.nunique(), "single_vowel_count": int((frame.n_vowels == 1).sum()),
                         **metrics, "accuracy_ci_low": ci["ci_low"], "accuracy_ci_high": ci["ci_high"]})
    return rows
