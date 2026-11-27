"""Experiment 2: target masking before versus after encoding, directionality, distance and a symbolic control.

Pre-encoding: each target vowel is replaced by RMS-matched noise in the waveform, the masked word is
encoded, and the other vowels' hidden states are pooled (all / left / right context). Post-encoding:
the target's pooled vector is removed from the unmasked encoding. All CIs resample lexemes.
"""
from __future__ import annotations

import logging
import sys
import time
from collections import OrderedDict
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from threadpoolctl import threadpool_limits

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from recoverability.bootstrap import cluster_bootstrap_accuracy, paired_cluster_bootstrap_metric_difference
from recoverability.cli import parse_args
from recoverability.config import repo_path, results_dir, work_dir
from recoverability.cv import fivefold_probe, make_records
from recoverability.io import atomic_write_dataframe, eligible_vowels, human_feature_path, load_fold_map, manifest_path
from recoverability.masking import mask_target
from recoverability.metrics import binary_metrics, correct_class_probability
from recoverability.ssl import extract_pooled_all_layers, load_frozen_ssl, resolve_device

CONTEXTS = ["all_other_vowels", "left_context", "right_context"]
PAIRED_METRICS = ("accuracy", "balanced_accuracy", "macro_f1", "correct_probability")
KEYS = ["vowel_token_id", "word_token_id", "lexeme_id", "fold", "true_label"]


def target_records(config: dict) -> tuple[pd.DataFrame, list[dict]]:
    """Eligible vowels in feature order, each with the intervals of every vowel in its word."""
    vowels = eligible_vowels(config)
    vowels["fold"] = vowels.lexeme_id.map(load_fold_map(config))
    columns = ["vowel_token_id", "vowel_position", "vowel_start_sec", "vowel_end_sec", "vowel_symbol_native", "atr_label"]
    groups = {word: g[columns].to_dict("records") for word, g in vowels.groupby("word_token_id", sort=False)}
    return vowels, [{**row._asdict(), "word_vowels": groups[row.word_token_id]} for row in vowels.itertuples(index=False)]


def load_audio(path: Path, cache: OrderedDict) -> np.ndarray:
    """16-kHz mono float32 waveform with a small LRU cache."""
    if path not in cache:
        wav, sr = sf.read(path, dtype="float32", always_2d=False)
        if sr != 16000 or wav.ndim != 1:
            raise ValueError(f"Expected 16-kHz mono WAV: {path}")
        cache[path] = wav
        if len(cache) > 128:
            cache.popitem(last=False)
    return cache[path]


def masked_waveform(record: dict, wav: np.ndarray, config: dict):
    """Waveform with the target vowel replaced by context-RMS noise."""
    others = [(v["vowel_start_sec"], v["vowel_end_sec"]) for v in record["word_vowels"]
              if int(v["vowel_position"]) != int(record["vowel_position"])]
    return mask_target(wav, start_sec=record["vowel_start_sec"], end_sec=record["vowel_end_sec"],
                       other_vowel_intervals_sec=others, sample_rate=16000, vowel_token_id=record["vowel_token_id"],
                       global_seed=config["seeds"]["masking"], mask_mode=config["mask"]["mode"],
                       crossfade_ms=config["mask"]["crossfade_ms"])


def build_mask_manifest(config: dict, records: list[dict]) -> pd.DataFrame:
    """Mask parameters and context eligibility for every target (cached)."""
    path = manifest_path(config, "masked_representation_manifest.csv")
    if path.exists():
        return pd.read_csv(path, dtype={"speaker_id": str})
    audio_dir = repo_path(config, "human_audio")
    cache, rows = OrderedDict(), []
    for record in records:
        _, meta = masked_waveform(record, load_audio(audio_dir / record["filename"], cache), config)
        rows.append({"cache_row_index": int(record["feature_row_index"]), "vowel_token_id": record["vowel_token_id"],
                     "word_token_id": record["word_token_id"], "lexeme_id": record["lexeme_id"],
                     "fold": record["fold"], "atr_label": record["atr_label"], "vowel_position": record["vowel_position"],
                     "all_other_vowels_eligible": True, "left_context_eligible": record["vowel_position"] > 0,
                     "right_context_eligible": record["vowel_position"] < len(record["word_vowels"]) - 1, **meta})
    frame = pd.DataFrame(rows).sort_values("cache_row_index")
    atomic_write_dataframe(frame, path)
    return frame


def extract_masked(config: dict, vowels: pd.DataFrame, records: list[dict], model: str, device: str, batch_size: int) -> None:
    """Encode every masked word once per target and store pooled contexts for all 25 layers (resumable)."""
    root = work_dir(config, "features", "masked", model)
    n, n_layers = len(vowels), config["layers"]["n_hidden_states"]
    arrays = {}
    for context in CONTEXTS:
        (root / context).mkdir(parents=True, exist_ok=True)
        arrays[context] = []
        for layer in range(n_layers):
            path = root / context / f"layer_{layer}.npy"
            if path.exists():
                array = np.lib.format.open_memmap(path, mode="r+")
            else:
                array = np.lib.format.open_memmap(path, mode="w+", dtype=np.float32, shape=(n, 1024))
                array[:] = np.nan
            arrays[context].append(array)
    completed_path = root / "completed.npy"
    if completed_path.exists():
        completed = np.lib.format.open_memmap(completed_path, mode="r+")
    else:
        completed = np.lib.format.open_memmap(completed_path, mode="w+", dtype=bool, shape=(n,))
        completed[:] = False
    pending = np.flatnonzero(~np.asarray(completed))
    if not len(pending):
        logging.info("%s masked cache complete; skipping", model)
        return
    extractor, network = load_frozen_ssl(config["models"][model], device, config["ssl_extraction"]["local_files_only"])
    audio_dir = repo_path(config, "human_audio")
    cache = OrderedDict()
    started = time.perf_counter()
    for offset in range(0, len(pending), batch_size):
        indices = pending[offset:offset + batch_size]
        batch = [records[i] for i in indices]
        waveforms = [masked_waveform(r, load_audio(audio_dir / r["filename"], cache), config)[0] for r in batch]
        pooled, eligible, _ = extract_pooled_all_layers(waveforms, batch, extractor, network, device)
        for layer, values in enumerate(pooled):
            for c, context in enumerate(CONTEXTS):
                valid = eligible[:, c]
                arrays[context][layer][indices[valid]] = values[valid, c]
        for context in CONTEXTS:
            for array in arrays[context]:
                array.flush()
        completed[indices] = True
        completed.flush()
    positions = vowels.vowel_position.to_numpy()
    last = vowels.groupby("word_token_id").vowel_position.transform("max").to_numpy()
    validity = {"all_other_vowels": np.ones(n, bool), "left_context": positions > 0, "right_context": positions < last}
    for context in CONTEXTS:
        for layer in range(n_layers):
            values = np.asarray(arrays[context][layer])
            if not np.isfinite(values[validity[context]]).all() or not np.isnan(values[~validity[context]]).all():
                raise RuntimeError(f"Masked cache invalid: {model} {context} layer {layer}")
    logging.info("%s masked extraction finished in %.1f s", model, time.perf_counter() - started)


def masked_layer(config: dict, model: str, context: str, layer: int) -> np.ndarray:
    """Memory-mapped pooled context array for one model, context and layer."""
    return np.load(work_dir(config, "features", "masked", model, context, create=False) / f"layer_{layer}.npy", mmap_mode="r")


def pooled_row(common: dict, records: pd.DataFrame, pred, prob, pooled: dict, fold_sd: dict, config: dict) -> dict:
    """Pooled OOF metrics plus a lexeme-bootstrap accuracy CI."""
    y = records.true_label.to_numpy(int)
    ci = cluster_bootstrap_accuracy(y, pred, records.lexeme_id, replicates=config["bootstrap"]["replicates"],
                                    seed=config["seeds"]["bootstrap"])
    return {**common, "aggregate": "pooled_oof", "fold": "", "N": len(records), "N_groups": records.lexeme_id.nunique(),
            "class_0_count": int((y == 0).sum()), "class_1_count": int((y == 1).sum()), **pooled, **fold_sd,
            "accuracy_ci_low": ci["ci_low"], "accuracy_ci_high": ci["ci_high"]}


def run_probe(X, records: pd.DataFrame, config: dict, common: dict, single_thread: bool = True):
    """Five-fold probe returning table rows and an OOF prediction frame."""
    pred, prob, fold_rows, pooled, fold_sd = fivefold_probe(X, records, seed=config["seeds"]["global"],
                                                            single_thread=single_thread)
    rows = [{**common, **row} for row in fold_rows] + [pooled_row(common, records, pred, prob, pooled, fold_sd, config)]
    oof = records.copy()
    oof["predicted_label"], oof["predicted_probability"] = pred, prob
    return rows, oof


def paired_rows(a: pd.DataFrame, b: pd.DataFrame, model: str, label_a: str, label_b: str, config: dict) -> list[dict]:
    """Paired lexeme-bootstrap differences (B minus A) for accuracy, balanced accuracy, macro-F1 and p(correct)."""
    joined = a.merge(b, on=KEYS, suffixes=("_a", "_b"), validate="one_to_one")
    y = joined.true_label.to_numpy(int)
    values = {}
    for side in ("a", "b"):
        metrics = binary_metrics(y, joined[f"predicted_label_{side}"], joined[f"predicted_probability_{side}"])
        metrics["correct_probability"] = correct_class_probability(y, joined[f"predicted_probability_{side}"])
        values[side] = metrics
    rows = []
    for metric in PAIRED_METRICS:
        ci = paired_cluster_bootstrap_metric_difference(
            y, joined.predicted_label_b, joined.predicted_label_a, joined.predicted_probability_b,
            joined.predicted_probability_a, joined.lexeme_id, metric,
            replicates=config["bootstrap"]["replicates"], seed=config["seeds"]["bootstrap"])
        rows.append({"model": model, "condition_a": label_a, "condition_b": label_b, "metric": metric, "N": len(joined),
                     "N_groups": joined.lexeme_id.nunique(), "condition_a_value": values["a"][metric],
                     "condition_b_value": values["b"][metric], "effect_b_minus_a": ci["estimate"],
                     "ci_low": ci["ci_low"], "ci_high": ci["ci_high"], "bootstrap_cluster": "lexeme_id",
                     "bootstrap_replicates": ci["replicates"]})
    return rows


def postencoding_context(config: dict, vowels: pd.DataFrame, model: str, layer: int) -> np.ndarray:
    """Mean of the other vowels' pooled vectors in each word, computed from the unmasked encoding."""
    original = np.load(human_feature_path(config, model, "vowel", layer), mmap_mode="r")
    context = np.empty_like(original, dtype=np.float32)
    for indices in vowels.groupby("word_token_id").groups.values():
        indices = indices.to_numpy()
        total = np.asarray(original[indices], dtype=np.float32).sum(axis=0)
        for i in indices:
            context[i] = (total - original[i]) / (len(indices) - 1)
    return context


def symbolic_control(config: dict, vowels: pd.DataFrame, records: pd.DataFrame):
    """Logistic regression on one-hot context-vowel identities and counts; never sees the target."""
    from recoverability.symbolic import build_symbolic_context_features
    X, categorical, numeric = build_symbolic_context_features(vowels)
    y = records.true_label.to_numpy(int)
    folds = records.fold.to_numpy(int)
    pred = np.full(len(y), -1, dtype=int)
    prob = np.full(len(y), np.nan)
    fold_rows = []
    for fold in range(config["cv"]["n_splits"]):
        train, test = folds != fold, folds == fold
        preprocess = ColumnTransformer([("categorical", OneHotEncoder(handle_unknown="ignore"), categorical),
                                        ("numeric", StandardScaler(), numeric)])
        model = Pipeline([("preprocess", preprocess),
                          ("classifier", LogisticRegression(C=1.0, solver="lbfgs", max_iter=1000,
                                                            random_state=config["seeds"]["global"]))])
        with threadpool_limits(limits=1):
            model.fit(X.loc[train], y[train])
            pred[test] = model.predict(X.loc[test])
            prob[test] = model.predict_proba(X.loc[test])[:, 1]
        fold_rows.append({"aggregate": "fold", "fold": fold, "N": int(test.sum()),
                          "N_groups": records.loc[test, "lexeme_id"].nunique(),
                          "class_0_count": int((y[test] == 0).sum()), "class_1_count": int((y[test] == 1).sum()),
                          **binary_metrics(y[test], pred[test], prob[test])})
    fold_sd = {f"{m}_fold_sd": float(np.std([r[m] for r in fold_rows], ddof=1))
               for m in ("accuracy", "balanced_accuracy", "macro_f1", "roc_auc")}
    common = {"analysis": "symbolic_context_control", "model": "surface_sequence", "layer": "",
              "context_type": "non_target_symbolic_sequence"}
    rows = [{**common, **r} for r in fold_rows]
    rows.append(pooled_row(common, records, pred, prob, binary_metrics(y, pred, prob), fold_sd, config))
    oof = records.copy()
    oof["predicted_label"], oof["predicted_probability"] = pred, prob
    return rows, oof


def main() -> int:
    """Extract masked representations if needed, then run every Experiment 2 analysis."""
    def add(parser):
        parser.add_argument("--models", nargs="+")
        parser.add_argument("--device")
        parser.add_argument("--batch-size", type=int)
        parser.add_argument("--skip-extraction", action="store_true")
    args, config = parse_args(__doc__.splitlines()[0], add)
    out = results_dir(config)
    vowels, records = target_records(config)
    manifest = build_mask_manifest(config, records).sort_values("cache_row_index").reset_index(drop=True)
    if not args.skip_extraction:
        device = resolve_device(args.device or config["ssl_extraction"]["masked_device"])
        for model in args.models or list(config["models"]):
            extract_masked(config, vowels, records, model, device, args.batch_size or config["ssl_extraction"]["masked_batch_size"])

    rec = make_records(vowels, load_fold_map(config))
    if not np.array_equal(rec.vowel_token_id.to_numpy(), manifest.vowel_token_id.astype(str).to_numpy()):
        raise RuntimeError("Masked manifest and vowel manifest are not aligned")
    left_ok = manifest.left_context_eligible.astype(bool).to_numpy()
    right_ok = manifest.right_context_eligible.astype(bool).to_numpy()
    both_ok = left_ok & right_ok
    distance = vowels.word_trigger_position.astype(int) - vowels.vowel_position.astype(int)
    distance_ok = right_ok & (vowels.word_trigger_position >= 0).to_numpy() & (distance > 0).to_numpy()
    tables = {name: [] for name in ("postencoding", "preencoding", "pre_vs_post", "directionality", "distance",
                                    "symbolic", "symbolic_vs_masked")}
    oof = []
    symbolic_rows, symbolic_oof = symbolic_control(config, vowels, rec)
    tables["symbolic"] = symbolic_rows

    for model, layer in config["layers"]["vowel_atr"].items():
        post_rows, post_oof = run_probe(postencoding_context(config, vowels, model, layer), rec, config,
                                        {"analysis": "postencoding_context_exclusion", "model": model, "layer": layer,
                                         "context_type": "all_other_vowels"}, single_thread=False)
        tables["postencoding"] += post_rows
        pre_rows, pre_oof = run_probe(masked_layer(config, model, "all_other_vowels", layer), rec, config,
                                      {"analysis": "preencoding_target_masking", "model": model, "layer": layer,
                                       "context_type": "all_other_vowels"})
        tables["preencoding"] += pre_rows
        tables["pre_vs_post"] += [{**r, "layer": layer} for r in paired_rows(
            post_oof, pre_oof, model, "postencoding_context_exclusion", "preencoding_target_masking", config)]
        tables["symbolic_vs_masked"] += [{**r, "layer": layer} for r in paired_rows(
            symbolic_oof, pre_oof, model, "symbolic_context_control", "preencoding_target_masking", config)]

        sub = rec.loc[both_ok].reset_index(drop=True)
        side_rows, side_oof = {}, {}
        for context in ("left_context", "right_context"):
            side_rows[context], side_oof[context] = run_probe(
                masked_layer(config, model, context, layer)[both_ok], sub, config,
                {"analysis": "preencoding_target_masking", "model": model, "layer": layer, "context_type": context})
        left_pool, right_pool = side_rows["left_context"][-1], side_rows["right_context"][-1]
        for row in paired_rows(side_oof["left_context"], side_oof["right_context"], model, "left_context",
                               "right_context", config):
            tables["directionality"].append({**row, "analysis": "contextual_accessibility_asymmetry", "layer": layer,
                                             "left_accuracy": left_pool["accuracy"], "right_accuracy": right_pool["accuracy"],
                                             "left_balanced_accuracy": left_pool["balanced_accuracy"],
                                             "right_balanced_accuracy": right_pool["balanced_accuracy"],
                                             "class_0_count": left_pool["class_0_count"],
                                             "class_1_count": left_pool["class_1_count"]})

        right_sub = rec.loc[right_ok].reset_index(drop=True)
        pred, prob, _, _, _ = fivefold_probe(masked_layer(config, model, "right_context", layer)[right_ok], right_sub,
                                             seed=config["seeds"]["global"])
        full = pd.DataFrame({"vowel_token_id": right_sub.vowel_token_id, "predicted_label": pred, "predicted_probability": prob})
        d = vowels.loc[distance_ok, ["vowel_token_id", "lexeme_id", "atr_label", "vowel_position", "word_trigger_position"]].copy()
        d["distance"] = (d.word_trigger_position - d.vowel_position).astype(int)
        d = d.merge(full, on="vowel_token_id", validate="one_to_one")
        d["distance_bin"] = np.where(d.distance == 1, "distance_1", np.where(d.distance == 2, "distance_2", "distance_3_plus"))
        for label in ("distance_1", "distance_2", "distance_3_plus"):
            z = d[d.distance_bin == label]
            y = z.atr_label.to_numpy(int)
            ci = cluster_bootstrap_accuracy(y, z.predicted_label, z.lexeme_id, replicates=config["bootstrap"]["replicates"],
                                            seed=config["seeds"]["bootstrap"])
            tables["distance"].append({"analysis": "masked_distance", "model": model, "layer": layer,
                                       "context_type": "right_context", "distance_bin": label, "N": len(z),
                                       "N_groups": z.lexeme_id.nunique(), "class_0_count": int((y == 0).sum()),
                                       "class_1_count": int((y == 1).sum()),
                                       **binary_metrics(y, z.predicted_label, z.predicted_probability),
                                       "accuracy_ci_low": ci["ci_low"], "accuracy_ci_high": ci["ci_high"]})
        for frame, condition in ((post_oof, "postencoding"), (pre_oof, "preencoding_all_other_vowels"),
                                 (side_oof["left_context"], "preencoding_left_context"),
                                 (side_oof["right_context"], "preencoding_right_context")):
            oof.append(frame.assign(model=model, layer=layer, condition=condition))
        logging.info("%s L%d: pre %.4f, post %.4f", model, layer, pre_rows[-1]["accuracy"], post_rows[-1]["accuracy"])

    for name, rows in tables.items():
        atomic_write_dataframe(pd.DataFrame(rows), out / f"exp2_{name}.csv")
    oof.append(symbolic_oof.assign(model="surface_sequence", layer="", condition="symbolic_context_control"))
    atomic_write_dataframe(pd.concat(oof, ignore_index=True), work_dir(config, "predictions") / "exp2_oof.csv.gz")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
