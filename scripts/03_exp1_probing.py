"""Experiment 1: layerwise vowel-ATR and word-harmony probes, peak layers, and a label-permutation control."""
from __future__ import annotations

import concurrent.futures
import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from recoverability.bootstrap import cluster_bootstrap_accuracy
from recoverability.cli import parse_args
from recoverability.config import results_dir, work_dir
from recoverability.cv import fivefold_probe, fold_means, permute_labels_within_groups
from recoverability.io import atomic_write_dataframe, eligible_vowels, eligible_words, human_feature_path, load_fold_map

TASKS = {"vowel_atr": "vowel", "word_harmony": "word"}


def records_for(config: dict, task: str) -> pd.DataFrame:
    """Row identifiers, lexeme folds and labels in saved-feature order."""
    fold_map = load_fold_map(config)
    if task == "vowel_atr":
        rows = eligible_vowels(config)
        return pd.DataFrame({"unique_id": rows.vowel_token_id, "lexeme_id": rows.lexeme_id,
                             "fold": rows.lexeme_id.map(fold_map), "true_label": rows.atr_label})
    rows = eligible_words(config)
    return pd.DataFrame({"unique_id": rows.word_token_id, "lexeme_id": rows.lexeme_id,
                         "fold": rows.lexeme_id.map(fold_map), "true_label": rows.word_harmony_binary})


def probe_layer(job):
    """Five-fold probe for one model, task and layer."""
    array_path, records, model, task, layer, seed = job
    X = np.load(array_path, mmap_mode="r", allow_pickle=False)
    pred, prob, fold_rows, pooled, fold_sd = fivefold_probe(X, records, seed=seed)
    base = {"model": model, "task": task, "layer": layer,
            "layer_label": "post_feature_projection" if layer == 0 else f"transformer_{layer}"}
    y = records.true_label.to_numpy(int)
    totals = {"fold": "", "N": len(y), "N_groups": records.lexeme_id.nunique(),
              "class_0_count": int((y == 0).sum()), "class_1_count": int((y == 1).sum())}
    metric_rows = [{**base, **row} for row in fold_rows]
    metric_rows.append({**base, **totals, "aggregate": "fold_mean", **fold_means(fold_rows), **fold_sd})
    metric_rows.append({**base, **totals, "aggregate": "pooled_oof", **pooled, **fold_sd})
    oof = records[["unique_id", "lexeme_id", "fold", "true_label"]].copy()
    oof["predicted_label"], oof["predicted_probability"] = pred, prob
    oof["model"], oof["task"], oof["layer"] = model, task, layer
    return metric_rows, oof


def permutation_job(job):
    """One within-lexeme label permutation at one layer."""
    array_path, records, model, layer, permutation, seed = job
    X = np.load(array_path, mmap_mode="r", allow_pickle=False)
    permuted = records.copy()
    permuted["true_label"] = permute_labels_within_groups(records.true_label.to_numpy(), records.lexeme_id.to_numpy(),
                                                          seed + layer * 100 + permutation)
    _, _, fold_rows, pooled, _ = fivefold_probe(X, permuted, seed=seed)
    return {"model": model, "layer": layer, "permutation": permutation,
            "fold_mean_accuracy": fold_means(fold_rows)["accuracy"], "pooled_accuracy": pooled["accuracy"]}


def main() -> int:
    """Run all layers, select peaks, and run the permutation control at the configured vowel layers."""
    def add(parser):
        parser.add_argument("--workers", type=int, default=20)
    args, config = parse_args(__doc__, add)
    seed = config["seeds"]["global"]
    n_layers = config["layers"]["n_hidden_states"]
    out = results_dir(config)
    records = {task: records_for(config, task) for task in TASKS}
    jobs = [(human_feature_path(config, model, TASKS[task], layer), records[task], model, task, layer, seed)
            for model in config["models"] for task in TASKS for layer in range(n_layers)]
    metric_rows, oof = [], {task: [] for task in TASKS}
    with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers) as pool:
        for done, (rows, predictions) in enumerate(pool.map(probe_layer, jobs), 1):
            metric_rows.extend(rows)
            oof[predictions.task.iloc[0]].append(predictions)
            if done % 25 == 0:
                logging.info("Completed %d/%d model-layer probes", done, len(jobs))
    metrics = pd.DataFrame(metric_rows)
    for task in TASKS:
        atomic_write_dataframe(metrics[metrics.task == task], out / f"exp1_layerwise_{task}.csv")
        atomic_write_dataframe(pd.concat(oof[task], ignore_index=True).sort_values(["model", "layer", "fold", "unique_id"]),
                               work_dir(config, "predictions") / f"exp1_{task}_layerwise_oof.csv.gz")

    peaks = []
    all_oof = {task: pd.concat(oof[task], ignore_index=True) for task in TASKS}
    for (model, task), group in metrics[metrics["aggregate"] == "fold_mean"].groupby(["model", "task"]):
        best = group.sort_values(["accuracy", "layer"], ascending=[False, True]).iloc[0]
        pooled = metrics[(metrics.model == model) & (metrics.task == task) & (metrics.layer == best.layer)
                         & (metrics["aggregate"] == "pooled_oof")].iloc[0]
        predictions = all_oof[task]
        predictions = predictions[(predictions.model == model) & (predictions.layer == best.layer)]
        ci = cluster_bootstrap_accuracy(predictions.true_label, predictions.predicted_label, predictions.lexeme_id,
                                        replicates=config["bootstrap"]["replicates"], seed=config["seeds"]["bootstrap"])
        configured = int(config["layers"][task][model])
        peaks.append({"model": model, "task": task, "peak_layer": int(best.layer), "configured_layer": configured,
                      "peak_matches_config": int(best.layer) == configured, "peak_selection_metric": "fold_mean_accuracy",
                      "fold_mean_accuracy": best.accuracy, "pooled_accuracy": pooled.accuracy,
                      "pooled_balanced_accuracy": pooled.balanced_accuracy, "pooled_macro_f1": pooled.macro_f1,
                      "pooled_roc_auc": pooled.roc_auc, "accuracy_ci_low": ci["ci_low"], "accuracy_ci_high": ci["ci_high"],
                      "N": int(pooled.N), "N_groups": int(pooled.N_groups)})
        if int(best.layer) != configured:
            logging.warning("%s %s: data-derived peak %d differs from configured layer %d", model, task, best.layer, configured)
    atomic_write_dataframe(pd.DataFrame(peaks).sort_values(["task", "model"]), out / "exp1_peak_layers.csv")

    vowel_records = records["vowel_atr"]
    permutation_jobs = [(human_feature_path(config, model, "vowel", layer), vowel_records, model, layer, p, seed)
                        for model, layer in config["layers"]["vowel_atr"].items()
                        for p in range(config["permutation"]["n_permutations"])]
    with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers) as pool:
        permutations = pd.DataFrame(list(pool.map(permutation_job, permutation_jobs)))
    summary = []
    for (model, layer), group in permutations.groupby(["model", "layer"], sort=False):
        true_row = metrics[(metrics.model == model) & (metrics.task == "vowel_atr") & (metrics.layer == layer)]
        true_fold_mean = true_row[true_row["aggregate"] == "fold_mean"].accuracy.iloc[0]
        true_pooled = true_row[true_row["aggregate"] == "pooled_oof"].accuracy.iloc[0]
        summary.append({"model": model, "task": "vowel_atr", "layer": layer, "n_permutations": len(group),
                        "permutation_scheme": "ATR labels shuffled within lexeme",
                        "true_fold_mean_accuracy": true_fold_mean, "true_pooled_accuracy": true_pooled,
                        "permuted_fold_mean_accuracy_mean": group.fold_mean_accuracy.mean(),
                        "permuted_fold_mean_accuracy_sd": group.fold_mean_accuracy.std(ddof=1),
                        "permuted_pooled_accuracy_mean": group.pooled_accuracy.mean(),
                        "permuted_pooled_accuracy_sd": group.pooled_accuracy.std(ddof=1),
                        "selectivity_fold_mean": true_fold_mean - group.fold_mean_accuracy.mean()})
    atomic_write_dataframe(pd.DataFrame(summary), out / "exp1_permutation_control.csv")
    atomic_write_dataframe(permutations, work_dir(config, "predictions") / "exp1_permutation_runs.csv")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
