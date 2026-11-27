"""Praat long-format TextGrid parsing for TTS vowel intervals."""
from __future__ import annotations

import re
import unicodedata
from pathlib import Path

ARPABET_VOWELS = {"AA", "AE", "AH", "AO", "AW", "AY", "EH", "ER", "EY", "IH", "IY", "OW", "OY", "UH", "UW"}


def parse_tier(path: Path, tier_name: str) -> list[tuple[float, float, str]]:
    """All ``(xmin, xmax, text)`` intervals of a named IntervalTier."""
    text = Path(path).read_text(encoding="utf-8")
    for block in re.split(r"item\s*\[\d+\]:", text)[1:]:
        name = re.search(r'name\s*=\s*"([^"]*)"', block)
        if not name or name.group(1) != tier_name:
            continue
        intervals = []
        for interval in re.split(r"intervals\s*\[\d+\]:", block)[1:]:
            xmin = re.search(r"xmin\s*=\s*([\d.e+-]+)", interval)
            xmax = re.search(r"xmax\s*=\s*([\d.e+-]+)", interval)
            label = re.search(r'text\s*=\s*"([^"]*)"', interval)
            if xmin and xmax and label:
                intervals.append((float(xmin.group(1)), float(xmax.group(1)),
                                  unicodedata.normalize("NFC", label.group(1))))
        return intervals
    raise ValueError(f"No '{tier_name}' tier found in {path}")


def is_vowel_label(label: str, tier: str) -> bool:
    """Non-empty labels on ``vowels_ipa``; ARPAbet vowels (stress stripped) on ``phones``."""
    label = label.strip()
    if not label:
        return False
    if tier == "vowels_ipa":
        return True
    return re.sub(r"\d+$", "", label.upper()) in ARPABET_VOWELS


def vowel_intervals(path: Path, tier: str) -> list[tuple[float, float, str]]:
    """Vowel intervals of one TextGrid in temporal order."""
    return [(xmin, xmax, label) for xmin, xmax, label in parse_tier(path, tier) if is_vowel_label(label, tier)]
