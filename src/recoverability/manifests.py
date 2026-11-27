"""Canonical human word/vowel manifests, the shared lexeme fold map, and the synthetic token universe."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from .config import repo_path
from .cv import group_kfold_assignments, validate_group_folds


def feature_vowel_ids(metadata: dict) -> list[str]:
    """Stable ``{token}::v{position}`` identifiers for the rows of a vowel feature array."""
    ids = [f"{row['token']}::v{row.get('position', row.get('vowel_position'))}" for row in metadata["vowel_index"]]
    if len(ids) != len(set(ids)):
        raise ValueError("Duplicate vowel IDs in feature metadata")
    return ids


def build_human_manifests(config: dict, metadata_by_model: dict[str, dict]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Word and vowel manifests joined by filename to annotations and saved-feature row indices."""
    boundaries = json.loads(repo_path(config, "human_vowel_boundaries").read_text(encoding="utf-8"))
    ground = json.loads(repo_path(config, "human_ground_truth").read_text(encoding="utf-8"))
    annotations = pd.read_csv(repo_path(config, "human_annotations"), dtype={"speaker_id": str})
    if annotations["token"].duplicated().any() or set(annotations.token) != set(boundaries):
        raise ValueError("Annotation token IDs do not match the boundary JSON one-to-one")
    annotation = annotations.set_index("token").to_dict("index")
    metadata = list(metadata_by_model.values())
    token_lists = [m["token_index"] for m in metadata]
    vowel_lists = [feature_vowel_ids(m) for m in metadata]
    if any(t != token_lists[0] for t in token_lists[1:]) or any(v != vowel_lists[0] for v in vowel_lists[1:]):
        raise ValueError("Feature metadata order differs between models")
    token_row = {token: i for i, token in enumerate(token_lists[0])}
    vowel_row = {vowel: i for i, vowel in enumerate(vowel_lists[0])}
    failures = {t if isinstance(t, str) else t.get("token") for m in metadata for t in m["failed_tokens"]}
    audio_dir = repo_path(config, "human_audio")
    mapping = config["vowel_mapping"]
    word_rows, vowel_rows = [], []
    for filename, record in boundaries.items():
        derived = annotation[filename]
        lexeme = record["lexeme"]
        if derived["lexeme"] != lexeme or derived["word_type"] != record["word_type"]:
            raise ValueError(f"Annotation disagreement for {filename}")
        eligible = filename in token_row
        status = "included" if eligible else ("feature_extraction_failed" if filename in failures else "missing_saved_feature")
        audio_exists = (audio_dir / filename).is_file()
        trigger_position = int(derived["trigger_position"])
        word_rows.append({
            "word_token_id": filename, "filename": filename, "lexeme_id": lexeme,
            "lexical_form": ground.get(lexeme, {}).get("ipa_transcription", lexeme),
            "speaker_id": str(derived["speaker_id"]),
            "word_harmony_label": record["word_type"], "word_harmony_binary": int(record["word_type"] == "harmonized"),
            "n_vowels": record["n_vowels"], "has_blocker": bool(record["has_blocker"]),
            "trigger_position": trigger_position, "audio_exists": audio_exists,
            "saved_feature_eligibility": eligible, "feature_row_index": token_row.get(filename, ""),
            "exclusion_failure_status": status,
        })
        blocker_positions = set(record.get("blocker_positions", []))
        for vowel in record["vowels"]:
            position = int(vowel["position"])
            vowel_id = f"{filename}::v{position}"
            symbol = vowel["label"]
            info = mapping.get(symbol)
            if info is None:
                raise ValueError(f"Unmapped vowel symbol {symbol!r}")
            vowel_rows.append({
                "vowel_token_id": vowel_id, "word_token_id": filename, "lexeme_id": lexeme,
                "speaker_id": str(derived["speaker_id"]), "vowel_position": position,
                "vowel_symbol_native": symbol, "canonical_vowel_category": info["canonical"],
                "atr_label": int(vowel["atr"]), "vowel_start_sec": float(vowel["start"]),
                "vowel_end_sec": float(vowel["end"]), "duration_sec": float(vowel["end"]) - float(vowel["start"]),
                "word_trigger_position": trigger_position, "is_annotated_trigger_position": position == trigger_position,
                "is_trigger_symbol": bool(info.get("trigger", False)), "word_has_blocker": bool(record["has_blocker"]),
                "is_blocker": position in blocker_positions or bool(info.get("blocker", False)),
                "filename": filename, "audio_exists": audio_exists,
                "saved_feature_eligibility": vowel_id in vowel_row, "feature_row_index": vowel_row.get(vowel_id, ""),
                "exclusion_failure_status": "included" if vowel_id in vowel_row else status,
            })
    words, vowels = pd.DataFrame(word_rows), pd.DataFrame(vowel_rows)
    expected = config["human_corpus"]
    if (len(words), len(vowels)) != (expected["expected_words"], expected["expected_vowels"]):
        raise ValueError(f"Unexpected corpus size: {len(words)} words, {len(vowels)} vowels")
    if words.word_token_id.duplicated().any() or vowels.vowel_token_id.duplicated().any():
        raise ValueError("Duplicate token IDs")
    if (int(words.saved_feature_eligibility.sum()), int(vowels.saved_feature_eligibility.sum())) != (
            expected["expected_eligible_words"], expected["expected_eligible_vowels"]):
        raise ValueError("Saved-feature reconciliation failed")
    return words, vowels


def build_lexeme_folds(vowels: pd.DataFrame, words: pd.DataFrame, n_splits: int, expected_lexemes: int):
    """One unshuffled vowel-weighted GroupKFold lexeme map and its per-fold summary."""
    eligible_vowels = vowels[vowels.saved_feature_eligibility].copy()
    eligible_words = words[words.saved_feature_eligibility].copy()
    row_folds = group_kfold_assignments(eligible_vowels.lexeme_id.to_numpy(), n_splits)
    pairs = (pd.DataFrame({"lexeme_id": eligible_vowels.lexeme_id, "fold": row_folds})
             .drop_duplicates().sort_values(["fold", "lexeme_id"]).reset_index(drop=True))
    validate_group_folds(pairs.lexeme_id, pairs.fold)
    if len(pairs) != expected_lexemes:
        raise ValueError(f"Expected {expected_lexemes} lexemes in the fold map, found {len(pairs)}")
    fold_map = pairs.set_index("lexeme_id").fold
    eligible_words["fold"] = eligible_words.lexeme_id.map(fold_map)
    eligible_vowels["fold"] = eligible_vowels.lexeme_id.map(fold_map)
    summary = []
    for fold in range(n_splits):
        w = eligible_words[eligible_words.fold == fold]
        v = eligible_vowels[eligible_vowels.fold == fold]
        summary.append({"fold": fold, "lexeme_count": w.lexeme_id.nunique(), "word_count": len(w), "vowel_count": len(v),
                        "plus_atr_count": int((v.atr_label == 1).sum()), "minus_atr_count": int((v.atr_label == 0).sum()),
                        "harmonized_count": int((w.word_harmony_binary == 1).sum()),
                        "non_harmonized_count": int((w.word_harmony_binary == 0).sum())})
    return pairs, pd.DataFrame(summary)


def build_synthetic_items(config: dict, metadata_by_condition: dict[str, dict[str, dict]]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """One row per requested TTS token with design labels, alignment status and retention, plus counts."""
    atr = config["tts_vowel_atr"]
    design = pd.read_csv(repo_path(config, "stimuli"), dtype={"item_id": str, "pair_id": str})
    design["item_idx"] = np.arange(len(design))
    design_by_index = design.set_index("item_idx")
    tts_audio = repo_path(config, "tts_audio")
    all_rows, count_rows = [], []
    for system in config["tts"]["systems"]:
        generation = pd.read_csv(tts_audio / f"generation_manifest_{system}.csv")
        generation["token"] = generation.out_path.map(lambda x: Path(str(x)).name)
        for language, group in generation.groupby("language", sort=True):
            condition = f"{language}_{system}"
            metas = list(metadata_by_condition[condition].values())
            canonical = metas[0]
            tokens = canonical["token_index"]
            vowel_keys = [(x["token"], int(x["vowel_position"]), x["nonword_id"]) for x in canonical["vowel_index"]]
            for meta in metas[1:]:
                other = [(x["token"], int(x["vowel_position"]), x["nonword_id"]) for x in meta["vowel_index"]]
                if meta["token_index"] != tokens or other != vowel_keys:
                    raise RuntimeError(f"Model metadata alignment disagreement: {condition}")
            retained = set(tokens)
            failure = {x["token"]: x.get("reason", "unspecified_alignment_failure") for x in canonical["failed_tokens"]}
            reason_counts: dict[str, int] = {}
            for r in group.itertuples(index=False):
                d = design_by_index.loc[int(r.item_idx)]
                exists = (tts_audio / str(r.out_path)).exists()
                is_retained = r.token in retained
                if is_retained:
                    reason = ""
                elif r.token in failure:
                    reason = failure[r.token]
                elif not exists:
                    reason = "missing_audio"
                else:
                    reason = "not_tracked_by_alignment_metadata"
                if reason:
                    reason_counts[reason] = reason_counts.get(reason, 0) + 1
                vowels = str(d.surface_vowels_full).split(".")
                trigger = str(d.surface_trigger)
                blocker = bool(int(d.blocker_condition))
                all_rows.append({
                    "synthetic_token_id": f"{language}|{system}|{r.token}", "item_id": d.item_id, "family_id": d.pair_id,
                    "design_row_index": int(r.item_idx), "frame_id": d.frame_id, "word_template": f"{d.c1}_{d.c2}",
                    "language": language, "tts_system": system, "seed": int(r.seed), "token_filename": r.token,
                    "nonce_roman": d.nonce_roman, "nonce_ipa": d.nonce_ipa, "surface_vowels_full": d.surface_vowels_full,
                    "target_vowel": vowels[0], "target_atr": atr[vowels[0]], "target_vowels": d.surface_targets,
                    "trigger_vowel": trigger, "trigger_identity": trigger, "trigger_atr": atr[trigger],
                    "trigger_eligibility": "TRUE_TRIGGER" if trigger in ("i", "u") else (
                        "ATR_MATCHED_NONTRIGGER" if trigger in ("e", "o") else "INELIGIBLE_MINUS_ATR_CONTROL"),
                    "blocker_presence": blocker, "blocker_identity": "ɑ" if blocker else "NONE",
                    "target_trigger_distance": str(d.distance_bin), "front_back_set": d.series,
                    "audio_relpath": str(r.out_path), "audio_exists": exists,
                    "alignment_status": "successfully_aligned" if is_retained else "excluded",
                    "retained": is_retained, "excluded": not is_retained, "exclusion_reason": reason,
                })
            count_rows.append({
                "language": language, "tts_system": system, "items_requested": len(group),
                "wavs_generated": int(sum((tts_audio / str(x)).exists() for x in group.out_path)),
                "successfully_aligned": len(retained), "retained": len(retained), "excluded": len(group) - len(retained),
                "vowels_retained": len(canonical["vowel_index"]), "missing_audio": reason_counts.get("missing_audio", 0),
                "missing_textgrid": reason_counts.get("missing_textgrid", 0),
                "vowel_count_mismatch": reason_counts.get("vowel_count_mismatch", 0),
                "not_tracked_by_alignment_metadata": reason_counts.get("not_tracked_by_alignment_metadata", 0),
            })
    items = pd.DataFrame(all_rows).sort_values(["language", "tts_system", "design_row_index", "seed"]).reset_index(drop=True)
    counts = pd.DataFrame(count_rows).sort_values(["tts_system", "language"]).reset_index(drop=True)
    if len(items) != config["tts"]["expected_tokens"] or items.synthetic_token_id.nunique() != len(items):
        raise RuntimeError("Synthetic token universe has unexpected size or duplicate IDs")
    return items, counts
