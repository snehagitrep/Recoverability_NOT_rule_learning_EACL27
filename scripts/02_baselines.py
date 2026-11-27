"""Non-S3M baselines for vowel ATR and word harmony.

Majority and stratified-random references, F1-only and 39-D MFCC probes (with training-fold
speaker normalisation), and word-level composition of out-of-fold vowel predictions (F1, MFCC,
S3M at the configured vowel layers) compared with the direct word probe.
"""
from __future__ import annotations

import concurrent.futures
import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from recoverability.acoustic import estimate_f1_at_midpoint, extract_word_mfcc, pool_interval
from recoverability.bootstrap import cluster_bootstrap_accuracy, paired_cluster_bootstrap_accuracy_difference
from recoverability.cli import parse_args
from recoverability.composition import compose, composition_metric_rows
from recoverability.config import repo_path, results_dir, work_dir
from recoverability.cv import fivefold_probe, fold_reference_baselines, make_probe, speaker_normalize
from recoverability.io import (atomic_write_dataframe, eligible_vowels, eligible_words, human_feature_path,
                               load_fold_map, load_vowels, load_words)
from recoverability.metrics import binary_metrics

MFCC_COLUMNS = [f"mfcc_{i:02d}" for i in range(39)]


def _word_mfcc(task):
    audio_path, vowel_records, params = task
    centers, features = extract_word_mfcc(audio_path, params)
    return [(r["vowel_token_id"], pool_interval(centers, features, float(r["vowel_start_sec"]), float(r["vowel_end_sec"])))
            for r in vowel_records]


def _word_f1(task):
    audio_path, vowel_records, params = task
    return [{"vowel_token_id": r["vowel_token_id"],
             **estimate_f1_at_midpoint(audio_path, float(r["vowel_start_sec"]), float(r["vowel_end_sec"]), params)}
            for r in vowel_records]


def _word_tasks(config: dict, params: dict) -> tuple[list, pd.DataFrame]:
    words = load_words(config)
    vowels = load_vowels(config)
    words = words[words.saved_feature_eligibility]
    vowels = vowels[vowels.saved_feature_eligibility].copy()
    audio_dir = repo_path(config, "human_audio")
    tasks = [(str(audio_dir / row.filename),
              vowels[vowels.word_token_id == row.word_token_id][["vowel_token_id", "vowel_start_sec", "vowel_end_sec"]]
              .to_dict("records"), params) for row in words.itertuples(index=False)]
    return tasks, vowels


def human_mfcc(config: dict, workers: int) -> pd.DataFrame:
    """39-D MFCCs pooled over each eligible human vowel (cached)."""
    path = work_dir(config, "features", "mfcc") / "human_vowel_mfcc.csv.gz"
    if path.exists():
        return pd.read_csv(path, dtype={"speaker_id": str})
    tasks, vowels = _word_tasks(config, config["mfcc"])
    with concurrent.futures.ProcessPoolExecutor(max_workers=workers) as pool:
        pooled = dict(pair for result in pool.map(_word_mfcc, tasks, chunksize=4) for pair in result)
    if set(pooled) != set(vowels.vowel_token_id):
        raise ValueError("MFCC vowel IDs differ from the eligible vowel set")
    ordered = vowels[["vowel_token_id", "word_token_id", "lexeme_id", "speaker_id"]].reset_index(drop=True)
    matrix = np.vstack([pooled[v] for v in ordered.vowel_token_id])
    frame = pd.concat([ordered, pd.DataFrame(matrix, columns=MFCC_COLUMNS)], axis=1)
    atomic_write_dataframe(frame, path)
    return frame


def human_f1(config: dict, workers: int) -> pd.DataFrame:
    """Midpoint F1 for each eligible human vowel, failures retained with a reason (cached)."""
    path = work_dir(config, "features", "f1") / "human_vowel_f1.csv.gz"
    if path.exists():
        return pd.read_csv(path, dtype={"speaker_id": str})
    tasks, vowels = _word_tasks(config, config["f1"])
    with concurrent.futures.ProcessPoolExecutor(max_workers=workers) as pool:
        rows = [row for result in pool.map(_word_f1, tasks, chunksize=4) for row in result]
    per_vowel = pd.DataFrame(rows)
    meta = vowels[["vowel_token_id", "word_token_id", "lexeme_id", "speaker_id", "vowel_symbol_native", "atr_label",
                   "vowel_start_sec", "vowel_end_sec"]].rename(columns={
        "vowel_symbol_native": "vowel_identity", "atr_label": "ATR_label",
        "vowel_start_sec": "start_time", "vowel_end_sec": "end_time"})
    frame = meta.merge(per_vowel, on="vowel_token_id", validate="one_to_one")[
        ["vowel_token_id", "word_token_id", "lexeme_id", "speaker_id", "vowel_identity", "ATR_label", "start_time",
         "end_time", "midpoint_time", "F1_Hz", "extraction_status", "failure_reason"]]
    atomic_write_dataframe(frame, path)
    return frame


def oof_frame(data: pd.DataFrame, y, pred, prob, folds, model: str) -> pd.DataFrame:
    """Per-vowel out-of-fold prediction table used for composition."""
    return pd.DataFrame({"vowel_token_id": data.vowel_token_id.to_numpy(), "word_token_id": data.word_token_id.to_numpy(),
                         "true_label": y, "predicted_label": pred, "predicted_probability": prob, "fold": folds,
                         "lexeme_id": data.lexeme_id.to_numpy(), "speaker_id": data.speaker_id.to_numpy(), "model": model})


def summary_row(name: str, layer, y, pred, prob, clusters, config: dict, notes: str = "") -> dict:
    """Pooled metrics with a lexeme-clustered bootstrap CI."""
    ci = cluster_bootstrap_accuracy(y, pred, clusters, replicates=config["bootstrap"]["replicates"],
                                    seed=config["seeds"]["bootstrap"])
    return {"analysis": "vowel_atr", "feature_model": name, "layer": layer, "N": len(y),
            "N_groups": pd.Series(clusters).nunique(), **binary_metrics(y, pred, prob),
            "accuracy_ci_low": ci["ci_low"], "accuracy_ci_high": ci["ci_high"], "notes": notes}


def s3m_vowel_oof(config: dict, model: str, layer: int) -> pd.DataFrame:
    """Out-of-fold S3M vowel-ATR predictions at one layer."""
    vowels = eligible_vowels(config)
    fold_map = load_fold_map(config)
    records = pd.DataFrame({"lexeme_id": vowels.lexeme_id, "fold": vowels.lexeme_id.map(fold_map),
                            "true_label": vowels.atr_label})
    X = np.load(human_feature_path(config, model, "vowel", layer), mmap_mode="r")
    pred, prob, _, _, _ = fivefold_probe(X, records, seed=config["seeds"]["global"])
    return oof_frame(vowels, records.true_label.to_numpy(int), pred, prob, records.fold.to_numpy(int), model)


def s3m_word_oof(config: dict, model: str, layer: int) -> pd.DataFrame:
    """Out-of-fold direct word-harmony predictions at one layer."""
    words = eligible_words(config)
    fold_map = load_fold_map(config)
    records = pd.DataFrame({"lexeme_id": words.lexeme_id, "fold": words.lexeme_id.map(fold_map),
                            "true_label": words.word_harmony_binary})
    X = np.load(human_feature_path(config, model, "word", layer), mmap_mode="r")
    pred, prob, _, _, _ = fivefold_probe(X, records, seed=config["seeds"]["global"])
    return pd.DataFrame({"word_token_id": words.word_token_id, "true_label": records.true_label, "predicted_label": pred,
                         "predicted_probability": prob, "lexeme_id": words.lexeme_id})


def acoustic_probe(X, y, folds, seed: int):
    """Unrestricted-thread fold-local probe used for the acoustic baselines."""
    records = pd.DataFrame({"true_label": y, "fold": folds, "lexeme_id": np.arange(len(y))})
    pred, prob, _, _, _ = fivefold_probe(X, records, seed=seed, single_thread=False)
    return pred, prob


def main() -> int:
    """Run all baselines and write ``results/baselines_*.csv``."""
    def add(parser):
        parser.add_argument("--workers", type=int, default=20)
    args, config = parse_args(__doc__.splitlines()[0], add)
    seed, boot_seed, reps = config["seeds"]["global"], config["seeds"]["bootstrap"], config["bootstrap"]["replicates"]
    predictions = work_dir(config, "predictions")
    out = results_dir(config)
    vowels_all = load_vowels(config)
    words_all = load_words(config)
    fold_map = load_fold_map(config)
    words = words_all[words_all.saved_feature_eligibility].copy()

    mfcc = human_mfcc(config, args.workers)
    data = vowels_all[vowels_all.saved_feature_eligibility].merge(
        mfcc, on=["vowel_token_id", "word_token_id", "lexeme_id", "speaker_id"], validate="one_to_one")
    X = data[MFCC_COLUMNS].to_numpy()
    y = data.atr_label.to_numpy(dtype=int)
    folds = data.lexeme_id.map(fold_map).to_numpy(dtype=int)
    mfcc_pred, mfcc_prob = acoustic_probe(X, y, folds, seed)
    mfcc_oof = oof_frame(data, y, mfcc_pred, mfcc_prob, folds, "mfcc")

    rows = []
    for name, pred in fold_reference_baselines(y, folds, seed).items():
        rows.append(summary_row(name, "", y, pred, None, data.lexeme_id, config, "training-fold reference"))
    rows.append(summary_row("mfcc_39", "", y, mfcc_pred, mfcc_prob, data.lexeme_id, config, "39-D MFCC"))

    speakers = data.speaker_id.to_numpy(str)
    norm_pred = np.full(len(y), -1)
    norm_prob = np.full(len(y), np.nan)
    fallback_events = 0
    for fold in range(config["cv"]["n_splits"]):
        train_idx, test_idx, Xtr, Xte, fallbacks = speaker_normalize(X, folds != fold, folds == fold, speakers)
        probe = make_probe(seed)
        probe.fit(Xtr, y[train_idx])
        norm_pred[test_idx] = probe.predict(Xte)
        norm_prob[test_idx] = probe.predict_proba(Xte)[:, 1]
        fallback_events += len(fallbacks)
    rows.append(summary_row("mfcc_39_speaker_normalized", "", y, norm_pred, norm_prob, data.lexeme_id, config,
                            f"training-fold per-speaker z-scoring; {fallback_events} fallbacks"))

    f1 = human_f1(config, args.workers)
    usable = f1[f1.extraction_status == "ok"].copy()
    f1_y = usable.ATR_label.to_numpy(dtype=int)
    f1_folds = usable.lexeme_id.map(fold_map).to_numpy(dtype=int)
    f1_pred, f1_prob = acoustic_probe(usable[["F1_Hz"]].to_numpy(), f1_y, f1_folds, seed)
    f1_oof = oof_frame(usable, f1_y, f1_pred, f1_prob, f1_folds, "f1_only")
    rows.append(summary_row("f1_only", "", f1_y, f1_pred, f1_prob, usable.lexeme_id, config,
                            f"{len(f1) - len(usable)} vowels without a valid F1 estimate excluded"))

    s3m_oof = {}
    for model, layer in config["layers"]["vowel_atr"].items():
        s3m_oof[model] = s3m_vowel_oof(config, model, layer)
        p = s3m_oof[model]
        rows.append(summary_row(model, layer, p.true_label, p.predicted_label, p.predicted_probability, p.lexeme_id,
                                config, "S3M vowel probe at configured layer"))
    atomic_write_dataframe(pd.DataFrame(rows), out / "baselines_vowel_atr.csv")

    composition_rows = []
    mfcc_words = compose(mfcc_oof, words, "mfcc", "")
    composition_rows += composition_metric_rows(mfcc_words, "mfcc", "", reps, boot_seed)
    expected = vowels_all[vowels_all.saved_feature_eligibility].groupby("word_token_id").size()
    usable_counts = f1_oof.groupby("word_token_id").size()
    complete = [w for w in expected.index if usable_counts.get(w, 0) == expected[w]]
    f1_words_frame = compose(f1_oof[f1_oof.word_token_id.isin(complete)], words[words.word_token_id.isin(complete)],
                             "f1_only", "")
    composition_rows += composition_metric_rows(f1_words_frame, "f1_only", "", reps, boot_seed)
    s3m_words = {}
    for model, layer in config["layers"]["vowel_atr"].items():
        s3m_words[model] = compose(s3m_oof[model], words, model, layer)
        composition_rows += composition_metric_rows(s3m_words[model], model, layer, reps, boot_seed)
    composition = pd.DataFrame(composition_rows)
    composition["words_excluded_missing_f1"] = np.where(composition.feature_model == "f1_only",
                                                        len(words) - len(complete), 0)
    atomic_write_dataframe(composition, out / "baselines_word_composition.csv")

    comparisons = []
    for model, word_layer in config["layers"]["word_harmony"].items():
        direct = s3m_word_oof(config, model, word_layer)
        joined = direct.merge(s3m_words[model][["word_token_id", "probabilistic_predicted_label", "harmonized_probability"]],
                              on="word_token_id", validate="one_to_one")
        direct_metrics = binary_metrics(joined.true_label, joined.predicted_label, joined.predicted_probability)
        composed_metrics = binary_metrics(joined.true_label, joined.probabilistic_predicted_label, joined.harmonized_probability)
        diff = paired_cluster_bootstrap_accuracy_difference(joined.true_label, joined.predicted_label,
                                                            joined.probabilistic_predicted_label, joined.lexeme_id,
                                                            replicates=reps, seed=boot_seed)
        base = {"model": model, "N": len(joined), "N_groups": joined.lexeme_id.nunique()}
        comparisons += [
            {**base, "analysis": "direct_word_probe", "layer": word_layer, **direct_metrics},
            {**base, "analysis": "vowel_composition_probabilistic", "layer": config["layers"]["vowel_atr"][model],
             **composed_metrics},
            {**base, "analysis": "direct_minus_composition_accuracy", "layer": "", "accuracy": diff["estimate"],
             "accuracy_ci_low": diff["ci_low"], "accuracy_ci_high": diff["ci_high"]},
        ]
    atomic_write_dataframe(pd.DataFrame(comparisons), out / "baselines_direct_word_vs_composition.csv")

    atomic_write_dataframe(pd.concat([mfcc_oof, f1_oof, *s3m_oof.values()], ignore_index=True),
                           predictions / "baseline_vowel_oof.csv.gz")
    atomic_write_dataframe(pd.concat([mfcc_words, f1_words_frame, *s3m_words.values()], ignore_index=True),
                           predictions / "baseline_word_composition.csv.gz")
    logging.info("MFCC %.4f | speaker-normalised MFCC %.4f | F1 %.4f", np.mean(mfcc_pred == y), np.mean(norm_pred == y),
                 np.mean(f1_pred == f1_y))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
