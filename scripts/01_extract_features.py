"""Extract frozen S3M hidden states (25 stored layers) mean-pooled over vowel and word intervals.

Steps: ``human`` (human corpus), ``manifests`` (canonical human manifests and lexeme folds),
``tts`` (synthetic nonwords). Existing finalised outputs are reused unless ``--force`` is given.
"""
from __future__ import annotations

import json
import logging
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from recoverability.cli import parse_args
from recoverability.config import repo_path, work_dir
from recoverability.io import atomic_write_dataframe, atomic_write_json, manifest_path
from recoverability.manifests import build_human_manifests, build_lexeme_folds
from recoverability.ssl import hidden_states, load_audio_16k, load_frozen_ssl, mean_pool, resolve_device, set_all_seeds
from recoverability.textgrid import vowel_intervals

TTS_FILENAME = re.compile(r"item(\d{3})_.*_seed(\d{3})\.wav$")


def finalized(root: Path, n_layers: int) -> bool:
    """True when every layer array and the metadata file exist."""
    return (root / "metadata.json").exists() and all(
        (root / f"{kind}_representations" / f"layer_{layer}.npy").exists()
        for kind in ("word", "vowel") for layer in range(n_layers))


def save_token_chunks(root: Path, stem: str, layers: list[np.ndarray], vowels: list[tuple[float, float]],
                      duration_sec: float, frame_rate: int) -> None:
    """Pool one token over its whole duration and over each vowel, for every layer."""
    word = np.stack([mean_pool(frames, 0.0, duration_sec, frame_rate) for frames in layers], axis=0)
    if vowels:
        vowel = np.stack([np.stack([mean_pool(frames, start, end, frame_rate) for frames in layers], axis=0)
                          for start, end in vowels], axis=0)
    else:
        vowel = np.empty((0, len(layers), layers[0].shape[1]), dtype=np.float32)
    for kind, values in (("word", word), ("vowel", vowel)):
        chunk_dir = root / f"_tmp_{kind}_chunks"
        chunk_dir.mkdir(parents=True, exist_ok=True)
        np.save(chunk_dir / f"{stem}.npy", values)


def finalize(root: Path, stems: list[str], metadata: dict, n_layers: int) -> None:
    """Concatenate per-token chunks into one ``(rows, 1024)`` array per layer and write metadata."""
    word_rows = {layer: [] for layer in range(n_layers)}
    vowel_rows = {layer: [] for layer in range(n_layers)}
    for stem in stems:
        word = np.load(root / "_tmp_word_chunks" / f"{stem}.npy")
        vowel = np.load(root / "_tmp_vowel_chunks" / f"{stem}.npy")
        for layer in range(n_layers):
            word_rows[layer].append(word[layer])
            vowel_rows[layer].extend(vowel[v, layer] for v in range(vowel.shape[0]))
    for kind, rows in (("word", word_rows), ("vowel", vowel_rows)):
        out = root / f"{kind}_representations"
        out.mkdir(parents=True, exist_ok=True)
        for layer in range(n_layers):
            values = np.stack(rows[layer], axis=0).astype(np.float32) if rows[layer] else np.empty((0, 1024), np.float32)
            np.save(out / f"layer_{layer}.npy", values)
    atomic_write_json(root / "metadata.json", metadata)


def extract_human(config: dict, model: str, device: str, force: bool) -> None:
    """Human corpus: whole-word and annotated-vowel pooling in vowel-boundary file order."""
    n_layers = config["layers"]["n_hidden_states"]
    frame_rate = config["audio"]["frame_rate"]
    root = work_dir(config, "features", "human", model)
    if finalized(root, n_layers) and not force:
        logging.info("%s human features exist; skipping", model)
        return
    boundaries = json.loads(repo_path(config, "human_vowel_boundaries").read_text(encoding="utf-8"))
    audio_dir = repo_path(config, "human_audio")
    extractor, network = load_frozen_ssl(config["models"][model], device, config["ssl_extraction"]["local_files_only"])
    token_index, vowel_index, failed = [], [], []
    for count, (token, entry) in enumerate(boundaries.items(), 1):
        audio_path = audio_dir / token
        if not audio_path.exists():
            logging.error("Missing audio file: %s", audio_path)
            failed.append(token)
            continue
        stem = token.replace("/", "__").replace("\\", "__")
        if force or not (root / "_tmp_vowel_chunks" / f"{stem}.npy").exists():
            wav = load_audio_16k(audio_path, config["audio"]["sample_rate"])
            layers = hidden_states(wav, extractor, network, device)
            spans = [(float(v["start"]), float(v["end"])) for v in entry["vowels"]]
            save_token_chunks(root, stem, layers, spans, len(wav) / config["audio"]["sample_rate"], frame_rate)
        token_index.append(token)
        vowel_index.extend({"token": token, "lexeme": entry.get("lexeme", ""), "position": int(v["position"]),
                            "label": v["label"], "atr": int(v["atr"]), "start": float(v["start"]),
                            "end": float(v["end"])} for v in entry["vowels"])
        if count % 250 == 0:
            logging.info("%s: %d/%d human tokens", model, count, len(boundaries))
    stems = [t.replace("/", "__").replace("\\", "__") for t in token_index]
    finalize(root, stems, {"token_index": token_index, "vowel_index": vowel_index, "failed_tokens": failed}, n_layers)
    logging.info("%s human: %d tokens, %d vowels, %d failed", model, len(token_index), len(vowel_index), len(failed))


def build_manifests(config: dict) -> None:
    """Canonical human word/vowel manifests and the shared lexeme fold map."""
    metadata = {model: json.loads((work_dir(config, "features", "human", model, create=False) / "metadata.json")
                                  .read_text(encoding="utf-8")) for model in config["models"]}
    words, vowels = build_human_manifests(config, metadata)
    folds, summary = build_lexeme_folds(vowels, words, config["cv"]["n_splits"], config["human_corpus"]["expected_lexemes"])
    atomic_write_dataframe(words, manifest_path(config, "human_words.csv"))
    atomic_write_dataframe(vowels, manifest_path(config, "human_vowels.csv"))
    atomic_write_dataframe(folds, manifest_path(config, "human_lexeme_folds.csv"))
    atomic_write_dataframe(summary, manifest_path(config, "human_fold_summary.csv"))
    logging.info("Manifests: %d words, %d vowels, %d lexemes", len(words), len(vowels), len(folds))


def load_stimulus_design(config: dict) -> dict[int, dict]:
    """Design rows keyed by zero-based item index (N001 -> 0)."""
    design = pd.read_csv(repo_path(config, "stimuli"))
    return {int(str(row.item_id)[1:]) - 1: {
        "item_id": str(row.item_id), "nonce_roman": str(row.nonce_roman),
        "gold_atr_sequence": [int(x) for x in str(row.gold_atr_sequence_str).split(",")],
        "surface_vowels": str(row.surface_vowels_full).split("."),
    } for row in design.itertuples(index=False)}


def extract_tts_condition(config: dict, model: str, system: str, language: str, extractor, network,
                          device: str, stimulus: dict[int, dict], force: bool) -> None:
    """One ``{language}_{system}`` condition; tokens whose TextGrid vowel count differs from the design are excluded."""
    n_layers = config["layers"]["n_hidden_states"]
    sample_rate, frame_rate = config["audio"]["sample_rate"], config["audio"]["frame_rate"]
    condition = f"{language}_{system}"
    root = work_dir(config, "features", "tts", model, condition)
    if finalized(root, n_layers) and not force:
        logging.info("%s %s features exist; skipping", model, condition)
        return
    system_cfg = config["tts"][system]
    audio_pattern = system_cfg.get("encoder_audio_dir", system_cfg["audio_dir"])
    speaker = system_cfg.get("speakers", {}).get(language, "")
    audio_dir = repo_path(config, "tts_audio") / audio_pattern.format(language=language, speaker=speaker)
    textgrid_dir = repo_path(config, "tts_textgrids") / system_cfg["textgrid_dir"][language]
    tier = system_cfg["textgrid_tier"][language]
    token_index, vowel_index, failed = [], [], []
    for wav_path in sorted(audio_dir.glob("*.wav")):
        token = wav_path.name
        match = TTS_FILENAME.match(token)
        if match is None:
            failed.append({"token": token, "reason": "filename_pattern_mismatch"})
            continue
        item_idx = int(match.group(1))
        if item_idx not in stimulus:
            failed.append({"token": token, "reason": "item_not_in_stimulus"})
            continue
        stim = stimulus[item_idx]
        textgrid = textgrid_dir / f"{wav_path.stem}.TextGrid"
        if not textgrid.exists():
            failed.append({"token": token, "reason": "missing_textgrid"})
            continue
        intervals = vowel_intervals(textgrid, tier)
        expected = len(stim["gold_atr_sequence"])
        if len(intervals) != expected:
            failed.append({"token": token, "reason": "vowel_count_mismatch", "found": len(intervals), "expected": expected})
            continue
        if force or not (root / "_tmp_vowel_chunks" / f"{wav_path.stem}.npy").exists():
            wav = load_audio_16k(wav_path, sample_rate)
            layers = hidden_states(wav, extractor, network, device)
            save_token_chunks(root, wav_path.stem, layers, [(s, e) for s, e, _ in intervals], len(wav) / sample_rate, frame_rate)
        token_index.append(token)
        vowel_index.extend({
            "token": token, "nonword_id": stim["item_id"], "language": language, "tts_system": system,
            "nonce_roman": stim["nonce_roman"], "vowel_position": pos,
            "gold_label": stim["surface_vowels"][pos] if pos < len(stim["surface_vowels"]) else "",
            "gold_atr": stim["gold_atr_sequence"][pos], "start": start, "end": end,
        } for pos, (start, end, _) in enumerate(intervals))
    finalize(root, [Path(t).stem for t in token_index],
             {"token_index": token_index, "vowel_index": vowel_index, "failed_tokens": failed}, n_layers)
    logging.info("%s %s: %d retained, %d excluded", model, condition, len(token_index), len(failed))


def extract_tts(config: dict, model: str, device: str, force: bool) -> None:
    """All TTS conditions for one model."""
    stimulus = load_stimulus_design(config)
    extractor, network = load_frozen_ssl(config["models"][model], device, config["ssl_extraction"]["local_files_only"])
    for system in config["tts"]["systems"]:
        for language in config["tts"]["languages"]:
            extract_tts_condition(config, model, system, language, extractor, network, device, stimulus, force)


def main() -> int:
    """Run the requested extraction steps."""
    def add(parser):
        parser.add_argument("--steps", nargs="+", choices=["human", "manifests", "tts"], default=["human", "manifests", "tts"])
        parser.add_argument("--models", nargs="+")
        parser.add_argument("--device", default="auto")
        parser.add_argument("--force", action="store_true")
    args, config = parse_args(__doc__.splitlines()[0], add)
    set_all_seeds(config["seeds"]["global"])
    device = resolve_device(args.device)
    models = args.models or list(config["models"])
    if "human" in args.steps:
        for model in models:
            extract_human(config, model, device, args.force)
    if "manifests" in args.steps:
        build_manifests(config)
    if "tts" in args.steps:
        for model in models:
            extract_tts(config, model, device, args.force)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
