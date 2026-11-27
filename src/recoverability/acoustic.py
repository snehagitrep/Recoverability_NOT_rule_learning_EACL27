"""39-D MFCC extraction with interval pooling, and LPC midpoint-F1 estimation."""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np


def _hz_to_mel(hz):
    return 2595.0 * np.log10(1.0 + np.asarray(hz) / 700.0)


def _mel_to_hz(mel):
    return 700.0 * (10.0 ** (np.asarray(mel) / 2595.0) - 1.0)


def _mel_filterbank(sr: int, n_fft: int, n_mels: int, fmin: float, fmax: float) -> np.ndarray:
    frequencies = _mel_to_hz(np.linspace(_hz_to_mel(fmin), _hz_to_mel(fmax), n_mels + 2))
    bins = np.clip(np.floor((n_fft + 1) * frequencies / sr).astype(int), 0, n_fft // 2)
    bank = np.zeros((n_mels, n_fft // 2 + 1), dtype=np.float64)
    for m in range(1, n_mels + 1):
        left, center, right = bins[m - 1], bins[m], bins[m + 1]
        if center == left:
            center = min(left + 1, n_fft // 2)
        if right == center:
            right = min(center + 1, n_fft // 2)
        if center > left:
            bank[m - 1, left:center] = (np.arange(left, center) - left) / (center - left)
        if right > center:
            bank[m - 1, center:right] = (right - np.arange(center, right)) / (right - center)
    return bank


def _delta(values: np.ndarray, width: int = 2) -> np.ndarray:
    padded = np.pad(values, ((width, width), (0, 0)), mode="edge")
    result = np.zeros_like(values)
    denominator = 2 * sum(i * i for i in range(1, width + 1))
    for i in range(1, width + 1):
        result += i * (padded[width + i:width + i + len(values)] - padded[width - i:width - i + len(values)])
    return result / denominator


def _read_mono(path: str | Path, target_sr: int) -> np.ndarray:
    import soundfile as sf
    from scipy.signal import resample_poly
    waveform, sr = sf.read(path, dtype="float64", always_2d=False)
    if waveform.ndim == 2:
        waveform = waveform.mean(axis=1)
    if sr != target_sr:
        divisor = math.gcd(int(sr), target_sr)
        waveform = resample_poly(waveform, target_sr // divisor, int(sr) // divisor)
    return waveform


def extract_word_mfcc(path: str | Path, params: dict) -> tuple[np.ndarray, np.ndarray]:
    """Frame centres (s) and 13 MFCC + delta + delta-delta over the complete word."""
    from scipy.fft import dct
    sr = int(params["sample_rate"])
    waveform = _read_mono(path, sr)
    win, hop, n_fft = int(params["win_length"]), int(params["hop_length"]), int(params["n_fft"])
    if len(waveform) < win:
        raise ValueError(f"Waveform shorter than one analysis window: {len(waveform)} samples")
    padded = np.pad(waveform, (win // 2, win // 2), mode="reflect")
    n_frames = 1 + len(waveform) // hop
    frames = np.lib.stride_tricks.sliding_window_view(padded, win)[::hop][:n_frames].copy()
    frames *= np.hanning(win)
    power = (np.abs(np.fft.rfft(frames, n=n_fft, axis=1)) ** 2) / n_fft
    bank = _mel_filterbank(sr, n_fft, int(params["n_mels"]), float(params["fmin"]), min(float(params["fmax"]), sr / 2))
    log_mel = 10.0 * np.log10(np.maximum(power @ bank.T, np.finfo(float).tiny))
    static = dct(log_mel, type=2, axis=1, norm="ortho")[:, :int(params["n_mfcc"])]
    if n_frames < 3:
        raise ValueError(f"Too few full-word frames for deltas: {n_frames}")
    delta = _delta(static)
    features = np.concatenate([static, delta, _delta(delta)], axis=1)
    centers = np.arange(n_frames) * hop / sr
    return centers, features


def pool_interval(centers: np.ndarray, features: np.ndarray, start: float, end: float) -> np.ndarray:
    """Mean of the frames whose centres fall inside ``[start, end]``."""
    if not (np.isfinite(start) and np.isfinite(end) and 0 <= start < end):
        raise ValueError(f"Invalid vowel interval [{start}, {end}]")
    selected = (centers >= start) & (centers <= end)
    if not np.any(selected):
        raise ValueError(f"No MFCC frame center lies in vowel interval [{start}, {end}]")
    pooled = features[selected].mean(axis=0)
    if pooled.shape != (39,) or not np.all(np.isfinite(pooled)):
        raise ValueError("MFCC pooling did not produce a finite 39-D vector")
    return pooled


def _lpc_autocorrelation(frame: np.ndarray, order: int) -> np.ndarray:
    x = np.asarray(frame, dtype=np.float64)
    windowed = x * np.hamming(len(x))
    autocorr = np.correlate(windowed, windowed, mode="full")[len(windowed) - 1:][:order + 1]
    if autocorr[0] <= 0 or not np.isfinite(autocorr[0]):
        raise ValueError("Degenerate frame: zero or non-finite energy")
    a = np.zeros(order + 1)
    a[0] = 1.0
    e = autocorr[0]
    for i in range(1, order + 1):
        acc = autocorr[i] + np.dot(a[1:i], autocorr[i - 1:0:-1])
        k = float(np.clip(-acc / e if e != 0 else 0.0, -1.0, 1.0))
        a_new = a.copy()
        a_new[i] = k
        for j in range(1, i):
            a_new[j] = a[j] + k * a[i - j]
        a = a_new
        e *= (1.0 - k ** 2)
        if e <= 0:
            raise ValueError("Degenerate frame: LPC prediction error collapsed to zero")
    return a


def _formants_from_lpc(a: np.ndarray, sample_rate: int, max_formant_hz: float) -> list[float]:
    roots = np.roots(a)
    roots = roots[np.abs(roots) > 1e-6]
    roots = roots[np.imag(roots) >= 0]
    freqs = np.angle(roots) * (sample_rate / (2.0 * np.pi))
    bandwidths = -0.5 * (sample_rate / np.pi) * np.log(np.clip(np.abs(roots), 1e-9, None))
    valid = (freqs > 50.0) & (freqs < max_formant_hz) & (bandwidths < 400.0) & (bandwidths > 0)
    return sorted(freqs[valid].tolist())


def _f1_failure(midpoint: float, reason: str, value: float = np.nan) -> dict:
    return {"F1_Hz": value, "midpoint_time": midpoint, "extraction_status": "failed", "failure_reason": reason}


def estimate_f1_at_midpoint(path: str | Path, start_sec: float, end_sec: float, params: dict) -> dict:
    """F1 (Hz) from one pre-emphasised LPC frame centred on the vowel midpoint, with a status field."""
    target_sr = int(params["sample_rate"])
    win = int(params["window_length_sec"] * target_sr)
    order = int(params["lpc_order"])
    low, high = params["valid_f1_range_hz"]
    if not (math.isfinite(start_sec) and math.isfinite(end_sec) and 0 <= start_sec < end_sec):
        return _f1_failure(np.nan, f"invalid interval [{start_sec}, {end_sec}]")
    midpoint = start_sec + 0.5 * (end_sec - start_sec)
    try:
        waveform = _read_mono(path, target_sr)
    except Exception as exc:
        return _f1_failure(midpoint, f"audio_read_error:{type(exc).__name__}:{exc}")
    if len(waveform) < win:
        return _f1_failure(midpoint, f"word_audio_shorter_than_window:{len(waveform)}_samples")
    frame_start = int(round(midpoint * target_sr)) - win // 2
    if frame_start < 0 or frame_start + win > len(waveform):
        frame_start = max(0, min(frame_start, len(waveform) - win))
    frame = waveform[frame_start:frame_start + win]
    if len(frame) < win or not np.all(np.isfinite(frame)):
        return _f1_failure(midpoint, "frame_extraction_out_of_bounds_or_nonfinite")
    pre_emphasized = np.append(frame[0], frame[1:] - 0.97 * frame[:-1])
    if np.allclose(pre_emphasized, 0.0):
        return _f1_failure(midpoint, "silent_frame")
    try:
        a = _lpc_autocorrelation(pre_emphasized, order)
    except ValueError as exc:
        return _f1_failure(midpoint, f"lpc_degenerate:{exc}")
    formants = _formants_from_lpc(a, target_sr, float(params["max_formant_hz"]))
    if not formants:
        return _f1_failure(midpoint, "no_stable_pole_found_below_ceiling")
    f1 = formants[0]
    if not (low <= f1 <= high):
        return _f1_failure(midpoint, f"f1_out_of_range:{f1:.1f}Hz_not_in_[{low},{high}]", float(f1))
    return {"F1_Hz": float(f1), "midpoint_time": midpoint, "extraction_status": "ok", "failure_reason": ""}
