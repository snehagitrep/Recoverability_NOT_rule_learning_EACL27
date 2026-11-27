"""Atomic file writers and loaders for the canonical human manifests."""
from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path

import pandas as pd

from .config import work_dir


def atomic_write_text(path: str | Path, text: str) -> None:
    """Write text through a temporary file and an atomic rename."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(dir=target.parent, prefix=f".{target.name}.")
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="") as handle:
            handle.write(text)
        os.replace(temporary, target)
    finally:
        Path(temporary).unlink(missing_ok=True)


def atomic_write_json(path: str | Path, value: object) -> None:
    """Write JSON atomically."""
    atomic_write_text(path, json.dumps(value, indent=2, ensure_ascii=False) + "\n")


def atomic_write_dataframe(frame: pd.DataFrame, path: str | Path) -> None:
    """Write a CSV (gzip when the suffix is .gz) atomically."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(dir=target.parent, prefix=f".{target.name}.")
    os.close(fd)
    try:
        compression = {"method": "gzip", "mtime": 0} if target.suffix == ".gz" else None
        frame.to_csv(temporary, index=False, compression=compression)
        os.replace(temporary, target)
    finally:
        Path(temporary).unlink(missing_ok=True)


def manifest_path(config: dict, name: str) -> Path:
    """Path of a file in ``work/manifests``."""
    return work_dir(config, "manifests") / name


def load_words(config: dict) -> pd.DataFrame:
    """All annotated human word tokens."""
    return pd.read_csv(manifest_path(config, "human_words.csv"), dtype={"speaker_id": str})


def load_vowels(config: dict) -> pd.DataFrame:
    """All annotated human vowel tokens."""
    return pd.read_csv(manifest_path(config, "human_vowels.csv"), dtype={"speaker_id": str})


def load_fold_map(config: dict) -> pd.Series:
    """Lexeme-to-fold assignment shared by every human analysis."""
    return pd.read_csv(manifest_path(config, "human_lexeme_folds.csv")).set_index("lexeme_id").fold


def eligible_words(config: dict) -> pd.DataFrame:
    """Feature-eligible words in saved-feature row order."""
    words = load_words(config)
    return words[words.saved_feature_eligibility].sort_values("feature_row_index").reset_index(drop=True)


def eligible_vowels(config: dict) -> pd.DataFrame:
    """Feature-eligible vowels in saved-feature row order."""
    vowels = load_vowels(config)
    return vowels[vowels.saved_feature_eligibility].sort_values("feature_row_index").reset_index(drop=True)


def human_feature_path(config: dict, model: str, representation: str, layer: int) -> Path:
    """Path of one stored hidden-state layer for the human corpus."""
    return work_dir(config, "features", "human", model, f"{representation}_representations", create=False) / f"layer_{layer}.npy"


def tts_feature_dir(config: dict, model: str, condition: str) -> Path:
    """Directory holding one model's features for one ``{language}_{system}`` condition."""
    return work_dir(config, "features", "tts", model, condition, create=False)
