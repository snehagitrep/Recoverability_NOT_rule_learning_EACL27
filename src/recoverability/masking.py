"""Pre-encoding target masking: replace a vowel's samples with RMS-matched noise."""
from __future__ import annotations

import hashlib

import numpy as np


def stable_mask_seed(global_seed: int, vowel_token_id: str) -> int:
    """Deterministic per-target noise seed."""
    digest = hashlib.sha256(f"{global_seed}:{vowel_token_id}".encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big") % (2 ** 32)


def interval_samples(start_sec: float, end_sec: float, sample_rate: int, n_samples: int) -> tuple[int, int]:
    """Sample span ``[floor(start*sr), ceil(end*sr))`` clipped to the waveform."""
    start = max(0, min(n_samples, int(np.floor(float(start_sec) * sample_rate))))
    end = max(start + 1, min(n_samples, int(np.ceil(float(end_sec) * sample_rate))))
    if start >= n_samples or end <= start:
        raise ValueError(f"Invalid interval [{start_sec}, {end_sec}] for {n_samples} samples")
    return start, end


def _rms(values: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.asarray(values, dtype=np.float64) ** 2))) if len(values) else float("nan")


def context_rms(waveform: np.ndarray, target_start: int, target_end: int,
                other_intervals: list[tuple[int, int]], sample_rate: int) -> tuple[float, str]:
    """Median RMS of the non-target vowels, with adjacent-speech and floor fallbacks."""
    values = [_rms(waveform[s:e]) for s, e in other_intervals
              if e > s and np.isfinite(_rms(waveform[s:e])) and _rms(waveform[s:e]) > 0]
    if values:
        value = float(np.median(values))
        source = "median_other_vowels"
    else:
        width = int(round(.05 * sample_rate))
        adjacent = np.concatenate([waveform[max(0, target_start - width):target_start],
                                   waveform[target_end:min(len(waveform), target_end + width)]])
        value = _rms(adjacent)
        source = "adjacent_non_target_speech"
    scale = max(float(np.max(np.abs(waveform))) if len(waveform) else 0.0, 1.0)
    floor = max(scale * 1e-6, 1e-8)
    if not np.isfinite(value) or value <= floor:
        value = floor
        source += ":floor_applied"
    return value, source


def mask_target(waveform: np.ndarray, *, start_sec: float, end_sec: float,
                other_vowel_intervals_sec: list[tuple[float, float]], sample_rate: int,
                vowel_token_id: str, global_seed: int, mask_mode: str = "context_rms_noise",
                crossfade_ms: float = 5.0):
    """Return the masked waveform (same length) and a record of the mask parameters."""
    original = np.asarray(waveform, dtype=np.float32)
    masked = original.copy()
    start, end = interval_samples(start_sec, end_sec, sample_rate, len(original))
    other = [interval_samples(s, e, sample_rate, len(original)) for s, e in other_vowel_intervals_sec]
    rms, source = context_rms(original, start, end, other, sample_rate)
    seed = stable_mask_seed(global_seed, vowel_token_id)
    rng = np.random.default_rng(seed)
    if mask_mode == "context_rms_noise":
        replacement = rng.standard_normal(end - start).astype(np.float32)
        replacement *= np.float32(rms / max(_rms(replacement), np.finfo(np.float32).tiny))
    elif mask_mode == "zero":
        replacement = np.zeros(end - start, dtype=np.float32)
    else:
        raise ValueError(f"Unknown mask mode: {mask_mode}")
    fade = min(int(round(crossfade_ms * sample_rate / 1000)), (end - start) // 2)
    if fade > 0 and mask_mode != "zero":
        ramp = .5 - .5 * np.cos(np.linspace(0, np.pi, fade, endpoint=True, dtype=np.float32))
        if start > 0:
            replacement[:fade] = (1 - ramp) * original[start - 1] + ramp * replacement[:fade]
        if end < len(original):
            replacement[-fade:] = ramp[::-1] * replacement[-fade:] + (1 - ramp[::-1]) * original[end]
    masked[start:end] = replacement
    if len(masked) != len(original) or not np.isfinite(masked).all():
        raise RuntimeError("Mask invariant failed")
    return masked, {"start_sample": start, "end_sample": end, "context_rms": rms, "rms_source": source,
                    "stable_seed": seed, "crossfade_samples": fade, "mask_mode": mask_mode}
