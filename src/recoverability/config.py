"""Configuration loading and repository-relative path resolution."""
from __future__ import annotations

from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]


def load_config(path: str | Path) -> dict:
    """Load the YAML configuration as a dictionary."""
    with Path(path).open(encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    if not isinstance(config, dict):
        raise ValueError(f"Configuration must be a mapping: {path}")
    return config


def repo_path(config: dict, key: str) -> Path:
    """Resolve a ``paths`` entry relative to the repository root."""
    value = Path(config["paths"][key]).expanduser()
    return value if value.is_absolute() else REPO_ROOT / value


def work_dir(config: dict, *parts: str, create: bool = True) -> Path:
    """Return a path under the working tree, creating the directory unless ``create`` is false."""
    path = repo_path(config, "work").joinpath(*parts)
    if create:
        path.mkdir(parents=True, exist_ok=True)
    return path


def results_dir(config: dict, *parts: str) -> Path:
    """Return a directory under ``results/``, creating it if needed."""
    path = repo_path(config, "results").joinpath(*parts)
    path.mkdir(parents=True, exist_ok=True)
    return path
