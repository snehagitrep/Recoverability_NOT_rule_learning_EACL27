"""Experiment 3: synthetic nonwords.

Within-TTS probing (5-fold GroupKFold by design family), human-to-TTS transfer of the human-trained
S3M probe, the same transfer with 39-D MFCCs, and matched /ɑ/ blocker pairs. All CIs resample
design families.
"""
from __future__ import annotations

import concurrent.futures
import json
import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold
from threadpoolctl import threadpool_limits

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from recoverability.acoustic import extract_word_mfcc, pool_interval
from recoverability.bootstrap import cluster_bootstrap_accuracy, paired_cluster_bootstrap_metric_difference
from recoverability.cli import parse_args
from recoverability.config import repo_path, results_dir, work_dir
from recoverability.cv import make_probe
from recoverability.io import (atomic_write_dataframe, eligible_vowels, human_feature_path, load_vowels, manifest_path,
                               tts_feature_dir)
from recoverability.manifests import build_synthetic_items
from recoverability.metrics import binary_metrics, correct_class_probability, safe_metrics

MFCC_COLUMNS = [f"mfcc_{i:02d}" for i in range(39)]


def conditions(config: dict):
    """``(language, system)`` pairs in table order."""
    return [(language, system) for language in config["tts"]["languages"] for system in config["tts"]["systems"]]


def load_metadata(config: dict, model: str, condition: str) -> dict:
    """Feature metadata for one model and condition."""
    return json.loads((tts_feature_dir(config, model, condition) / "metadata.json").read_text(encoding="utf-8"))


def synthetic_items(config: dict) -> pd.DataFrame:
    """Freeze the requested/retained synthetic token universe and write realisation counts."""
    metadata = {f"{language}_{system}": {model: load_metadata(config, model, f"{language}_{system}")
                                         for model in config["models"]} for language, system in conditions(config)}
    items, counts = build_synthetic_items(config, metadata)
    atomic_write_dataframe(items, manifest_path(config, "synthetic_items.csv"))
    atomic_write_dataframe(counts, results_dir(config) / "exp3_tts_realization_counts.csv")
    return items


def vowel_rows(config: dict, items: pd.DataFrame, model: str, layer: int, language: str, system: str, meta: dict) -> pd.DataFrame:
    """Design labels for each row of one condition's vowel feature array."""
    item_meta = items.set_index("synthetic_token_id")
    rows = []
    for i, v in enumerate(meta["vowel_index"]):
        token_id = f"{language}|{system}|{v['token']}"
        tm = item_meta.loc[token_id]
        rows.append({"feature_row_index": i, "synthetic_vowel_id": f"{token_id}::v{int(v['vowel_position'])}",
                     "synthetic_token_id": token_id, "item_id": v["nonword_id"], "family_id": tm.family_id,
                     "frame_id": tm.frame_id, "language": language, "tts_system": system, "model": model, "layer": layer,
                     "vowel_position": int(v["vowel_position"]), "vowel_symbol": v["gold_label"],
                     "true_label": int(v["gold_atr"]), "trigger_eligibility": tm.trigger_eligibility,
                     "blocker_presence": bool(tm.blocker_presence), "distance_bin": str(tm.target_trigger_distance),
                     "series": tm.front_back_set, "seed": int(tm.seed)})
    return pd.DataFrame(rows)


def s3m_transfer_and_within(config: dict, items: pd.DataFrame):
    """Human-trained probe applied to TTS vowels, and within-TTS family-held-out probes, at the configured layers."""
    seed, reps, boot_seed = config["seeds"]["global"], config["bootstrap"]["replicates"], config["seeds"]["bootstrap"]
    y_human = eligible_vowels(config).atr_label.to_numpy(int)
    transfer, within, predictions = [], [], []
    for model, layer in config["layers"]["vowel_atr"].items():
        X_human = np.load(human_feature_path(config, model, "vowel", layer), mmap_mode="r")
        if len(X_human) != len(y_human):
            raise RuntimeError(f"Human array/manifest mismatch for {model}")
        probe = make_probe(seed)
        with threadpool_limits(limits=1):
            probe.fit(X_human, y_human)
        for language, system in conditions(config):
            condition = f"{language}_{system}"
            meta = load_metadata(config, model, condition)
            X = np.load(tts_feature_dir(config, model, condition) / "vowel_representations" / f"layer_{layer}.npy", mmap_mode="r")
            if len(X) != len(meta["vowel_index"]):
                raise RuntimeError(f"Array/metadata mismatch {model} {condition}")
            r = vowel_rows(config, items, model, layer, language, system, meta)
            y = r.true_label.to_numpy(int)
            with threadpool_limits(limits=1):
                pred = probe.predict(X)
                prob = probe.predict_proba(X)[:, 1]
            r["predicted_label"], r["predicted_probability"] = pred, prob
            predictions.append(r)
            ci = cluster_bootstrap_accuracy(y, pred, r.family_id, replicates=reps, seed=boot_seed)
            base = {"model": model, "language": language, "tts_system": system, "layer": layer, "N": len(r),
                    "N_families": r.family_id.nunique()}
            transfer.append({"analysis": "human_to_tts_transfer", **base, "class_0_count": int((y == 0).sum()),
                             "class_1_count": int((y == 1).sum()), **binary_metrics(y, pred, prob),
                             "accuracy_ci_low": ci["ci_low"], "accuracy_ci_high": ci["ci_high"],
                             "scaler_fit_domain": "human_only"})
            oof = np.full(len(y), -1, dtype=int)
            oof_prob = np.full(len(y), np.nan)
            groups = r.family_id.to_numpy()
            for train, test in GroupKFold(n_splits=config["cv"]["n_splits"]).split(X, y, groups):
                fold_probe = make_probe(seed)
                with threadpool_limits(limits=1):
                    fold_probe.fit(X[train], y[train])
                    oof[test] = fold_probe.predict(X[test])
                    oof_prob[test] = fold_probe.predict_proba(X[test])[:, 1]
            if (oof < 0).any():
                raise RuntimeError(f"Unfilled within-TTS predictions {model} {condition}")
            ci_within = cluster_bootstrap_accuracy(y, oof, groups, replicates=reps, seed=boot_seed)
            within.append({"analysis": "within_tts", **base, **binary_metrics(y, oof, oof_prob),
                           "accuracy_ci_low": ci_within["ci_low"], "accuracy_ci_high": ci_within["ci_high"]})
    return pd.DataFrame(transfer), pd.DataFrame(within), pd.concat(predictions, ignore_index=True)


def blocker_pairs(items: pd.DataFrame) -> pd.DataFrame:
    """Pairs of +ATR-trigger items identical except that an intervening vowel is replaced by /ɑ/."""
    plus = items[items.trigger_eligibility == "TRUE_TRIGGER"]
    keys = ["language", "tts_system", "seed", "frame_id", "front_back_set", "target_trigger_distance"]
    rows = []
    for _, g in plus[plus.target_trigger_distance.astype(str).isin(["2", "3+"])].groupby(keys, sort=True):
        unblocked, blocked = g[~g.blocker_presence.astype(bool)], g[g.blocker_presence.astype(bool)]
        if len(unblocked) != 1 or len(blocked) != 1:
            continue
        ur, br = unblocked.iloc[0], blocked.iloc[0]
        uv, bv = str(ur.surface_vowels_full).split("."), str(br.surface_vowels_full).split(".")
        block_position = bv.index("ɑ")
        if len(uv) != len(bv) or uv[-1] != bv[-1]:
            continue
        for position in range(block_position):
            if uv[position] != bv[position]:
                continue
            family = f"B|{ur.frame_id}|{ur.front_back_set}|{ur.target_trigger_distance}|p{position}"
            rows.append({"blocker_pair_id": f"{ur.language}|{ur.tts_system}|s{ur.seed}|{family}",
                         "blocker_family_id": family, "language": ur.language, "tts_system": ur.tts_system,
                         "seed": ur.seed, "frame_id": ur.frame_id, "series": ur.front_back_set,
                         "distance_bin": ur.target_trigger_distance, "target_position": position,
                         "target_vowel": uv[position], "target_atr": 1, "trigger_vowel": uv[-1], "trigger_atr": 1,
                         "unblocked_item_id": ur.item_id, "blocked_item_id": br.item_id,
                         "unblocked_synthetic_token_id": ur.synthetic_token_id,
                         "blocked_synthetic_token_id": br.synthetic_token_id,
                         "only_controlled_change": f"position_{block_position}:{uv[block_position]}->ɑ"})
    return pd.DataFrame(rows)


def blocker_diagnostic(config: dict, pairs: pd.DataFrame, predictions: pd.DataFrame) -> pd.DataFrame:
    """Blocked-minus-unblocked accuracy and p(correct) on the matched target vowel, paired by blocker family."""
    reps, boot_seed = config["bootstrap"]["replicates"], config["seeds"]["bootstrap"]
    rows = []
    for (language, system, model), g in predictions.groupby(["language", "tts_system", "model"], sort=True):
        p = pairs[(pairs.language == language) & (pairs.tts_system == system)]
        sides = {}
        for side in ("unblocked", "blocked"):
            sides[side] = p.merge(g, left_on=[f"{side}_synthetic_token_id", "target_position"],
                                  right_on=["synthetic_token_id", "vowel_position"], validate="one_to_one")[
                ["blocker_pair_id", "blocker_family_id", "synthetic_vowel_id", "synthetic_token_id", "target_position",
                 "true_label", "predicted_label", "predicted_probability"]]
        j = sides["unblocked"].merge(sides["blocked"], on=["blocker_pair_id", "blocker_family_id"],
                                     suffixes=("_unblocked", "_blocked"), validate="one_to_one")
        if not j.true_label_unblocked.eq(j.true_label_blocked).all():
            raise RuntimeError("Blocker pair target labels differ")
        y = j.true_label_unblocked.to_numpy(int)
        metrics = {side: safe_metrics(y, j[f"predicted_label_{side}"], j[f"predicted_probability_{side}"])
                   for side in ("unblocked", "blocked")}
        args = (y, j.predicted_label_blocked, j.predicted_label_unblocked, j.predicted_probability_blocked,
                j.predicted_probability_unblocked, j.blocker_family_id)
        accuracy_diff = paired_cluster_bootstrap_metric_difference(*args, "accuracy", replicates=reps, seed=boot_seed)
        probability_diff = paired_cluster_bootstrap_metric_difference(*args, "correct_probability", replicates=reps, seed=boot_seed)
        rows.append({"analysis": "matched_blocker", "model": model, "language": language, "tts_system": system,
                     "layer": config["layers"]["vowel_atr"][model], "N": 2 * len(j), "N_pairs": len(j),
                     "N_families": j.blocker_family_id.nunique(),
                     "unblocked_accuracy": metrics["unblocked"]["accuracy"], "blocked_accuracy": metrics["blocked"]["accuracy"],
                     "unblocked_balanced_accuracy": metrics["unblocked"]["balanced_accuracy"],
                     "blocked_balanced_accuracy": metrics["blocked"]["balanced_accuracy"],
                     "unblocked_correct_probability": correct_class_probability(y, j.predicted_probability_unblocked),
                     "blocked_correct_probability": correct_class_probability(y, j.predicted_probability_blocked),
                     "blocked_minus_unblocked_accuracy": accuracy_diff["estimate"],
                     "accuracy_ci_low": accuracy_diff["ci_low"], "accuracy_ci_high": accuracy_diff["ci_high"],
                     "blocked_minus_unblocked_correct_probability": probability_diff["estimate"],
                     "probability_ci_low": probability_diff["ci_low"], "probability_ci_high": probability_diff["ci_high"]})
    return pd.DataFrame(rows)


def _token_mfcc(task):
    token_id, audio_path, records, params = task
    try:
        centers, features = extract_word_mfcc(audio_path, params)
        return token_id, [(r["synthetic_vowel_id"], pool_interval(centers, features, float(r["start"]), float(r["end"])))
                          for r in records], ""
    except Exception as exc:
        return token_id, [], f"{type(exc).__name__}: {exc}"


def mfcc_transfer(config: dict, items: pd.DataFrame, workers: int) -> pd.DataFrame:
    """Human-trained 39-D MFCC probe applied to TTS vowels (intervals from the S3M alignment metadata)."""
    retained = items[items.retained.astype(bool)].set_index("synthetic_token_id")
    interval_rows = []
    for language, system in conditions(config):
        meta = load_metadata(config, next(iter(config["models"])), f"{language}_{system}")
        for row in meta["vowel_index"]:
            token_id = f"{language}|{system}|{row['token']}"
            interval_rows.append({"synthetic_vowel_id": f"{token_id}::v{int(row['vowel_position'])}",
                                  "synthetic_token_id": token_id, "item_id": str(row["nonword_id"]), "language": language,
                                  "tts_system": system, "vowel_position": int(row["vowel_position"]),
                                  "vowel_symbol": row["gold_label"], "true_label": int(row["gold_atr"]),
                                  "start": float(row["start"]), "end": float(row["end"])})
    intervals = pd.DataFrame(interval_rows)
    cache = work_dir(config, "features", "mfcc") / "tts_vowel_mfcc.csv.gz"
    if cache.exists():
        mfcc = pd.read_csv(cache, dtype={"family_id": str})
    else:
        tts_audio = repo_path(config, "tts_audio")
        tasks = [(token_id, str(tts_audio / retained.loc[token_id, "audio_relpath"]),
                  g.sort_values("vowel_position")[["synthetic_vowel_id", "start", "end"]].to_dict("records"), config["mfcc"])
                 for token_id, g in intervals.groupby("synthetic_token_id", sort=True)]
        with concurrent.futures.ProcessPoolExecutor(max_workers=workers) as pool:
            results = list(pool.map(_token_mfcc, tasks, chunksize=4))
        failures = [(token, error) for token, _, error in results if error]
        if failures:
            raise RuntimeError(f"TTS MFCC extraction failed for {len(failures)} tokens, e.g. {failures[0]}")
        pooled = dict(pair for _, pairs, _ in results for pair in pairs)
        matrix = np.vstack([pooled[v] for v in intervals.synthetic_vowel_id])
        mfcc = pd.concat([intervals.reset_index(drop=True), pd.DataFrame(matrix, columns=MFCC_COLUMNS)], axis=1)
        mfcc = mfcc.merge(items[items.retained.astype(bool)][["synthetic_token_id", "family_id", "frame_id", "seed"]],
                          on="synthetic_token_id", how="left", validate="many_to_one")
        atomic_write_dataframe(mfcc, cache)
    human = pd.read_csv(work_dir(config, "features", "mfcc", create=False) / "human_vowel_mfcc.csv.gz")
    vowels = load_vowels(config)
    labels = vowels[vowels.saved_feature_eligibility.astype(bool)][["vowel_token_id", "atr_label"]]
    human = human.merge(labels, on="vowel_token_id", validate="one_to_one")
    probe = make_probe(config["seeds"]["global"])
    with threadpool_limits(limits=1):
        probe.fit(human[MFCC_COLUMNS].to_numpy(float), human.atr_label.to_numpy(int))
        pred = probe.predict(mfcc[MFCC_COLUMNS].to_numpy(float))
        prob = probe.predict_proba(mfcc[MFCC_COLUMNS].to_numpy(float))[:, 1]
    frame = mfcc.drop(columns=MFCC_COLUMNS).assign(predicted_label=pred, predicted_probability=prob)
    atomic_write_dataframe(frame, work_dir(config, "predictions") / "exp3_mfcc_transfer_predictions.csv.gz")
    rows = []
    for (language, system), g in frame.groupby(["language", "tts_system"], sort=True):
        y = g.true_label.to_numpy(int)
        ci = cluster_bootstrap_accuracy(y, g.predicted_label.to_numpy(int), g.family_id,
                                        replicates=config["bootstrap"]["replicates"], seed=config["seeds"]["bootstrap"])
        rows.append({"analysis": "human_to_tts_transfer", "model": "mfcc39", "language": language, "tts_system": system,
                     "layer": np.nan, "N": len(g), "N_families": g.family_id.nunique(), "class_0_count": int((y == 0).sum()),
                     "class_1_count": int((y == 1).sum()),
                     **binary_metrics(y, g.predicted_label.to_numpy(int), g.predicted_probability.to_numpy(float)),
                     "accuracy_ci_low": ci["ci_low"], "accuracy_ci_high": ci["ci_high"], "scaler_fit_domain": "human_only"})
    return pd.DataFrame(rows)


def main() -> int:
    """Run every Experiment 3 analysis and write ``results/exp3_*.csv``."""
    def add(parser):
        parser.add_argument("--workers", type=int, default=20)
    args, config = parse_args(__doc__.splitlines()[0], add)
    out = results_dir(config)
    items = synthetic_items(config)
    retained = items[items.retained.astype(bool)].copy()
    transfer, within, predictions = s3m_transfer_and_within(config, retained)
    atomic_write_dataframe(transfer, out / "exp3_transfer_s3m.csv")
    atomic_write_dataframe(within, out / "exp3_within_tts.csv")
    atomic_write_dataframe(predictions, work_dir(config, "predictions") / "exp3_s3m_transfer_predictions.csv.gz")
    pairs = blocker_pairs(retained)
    atomic_write_dataframe(pairs, out / "exp3_blocker_pairs.csv")
    atomic_write_dataframe(blocker_diagnostic(config, pairs, predictions), out / "exp3_blocker.csv")
    atomic_write_dataframe(mfcc_transfer(config, items, args.workers), out / "exp3_transfer_mfcc.csv")
    logging.info("Experiment 3 complete")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
