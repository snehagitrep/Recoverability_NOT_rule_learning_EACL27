"""Frozen S3M loading, all-layer hidden states, and 50-Hz interval pooling."""
from __future__ import annotations

import random

import numpy as np
import torch


def set_all_seeds(seed: int) -> None:
    """Seed Python, NumPy and PyTorch."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def resolve_device(name: str) -> str:
    """Map ``auto`` to CUDA when available."""
    if name == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    return name


def load_frozen_ssl(hf_id: str, device: str, local_files_only: bool = False):
    """Feature extractor and frozen encoder (HubertModel for HuBERT, Wav2Vec2Model otherwise)."""
    from transformers import AutoFeatureExtractor, HubertModel, Wav2Vec2Model
    extractor = AutoFeatureExtractor.from_pretrained(hf_id, local_files_only=local_files_only)
    model_class = HubertModel if "hubert" in hf_id.lower() else Wav2Vec2Model
    model = model_class.from_pretrained(hf_id, local_files_only=local_files_only)
    model.eval()
    model.requires_grad_(False)
    model.to(device)
    return extractor, model


def load_audio_16k(path, sample_rate: int = 16000) -> np.ndarray:
    """Mono float32 waveform resampled with librosa."""
    import librosa
    wav, _ = librosa.load(str(path), sr=sample_rate, mono=True)
    return wav.astype(np.float32)


def hidden_states(wav: np.ndarray, extractor, model, device: str) -> list[np.ndarray]:
    """All 25 hidden states (index 0 = post-feature-projection) for one unpadded waveform."""
    inputs = extractor(wav, sampling_rate=extractor.sampling_rate, return_tensors="pt", padding=False)
    with torch.no_grad():
        outputs = model(inputs["input_values"].to(device), output_hidden_states=True)
    states = outputs.hidden_states
    if states is None or len(states) != 25:
        raise ValueError(f"Expected 25 hidden states, got {None if states is None else len(states)}")
    return [state[0].detach().cpu().numpy().astype(np.float32) for state in states]


def frame_span(start_sec: float, end_sec: float, n_frames: int, frame_rate: int = 50) -> tuple[int, int]:
    """Half-open frame span ``[floor(start*fr), floor(end*fr))`` with at least one frame, clipped to the utterance."""
    start = max(0, int(float(start_sec) * frame_rate))
    end = max(start + 1, int(float(end_sec) * frame_rate))
    start = min(start, n_frames - 1)
    end = min(max(end, start + 1), n_frames)
    return start, end


def mean_pool(frames: np.ndarray, start_sec: float, end_sec: float, frame_rate: int = 50) -> np.ndarray:
    """Mean hidden state over an interval."""
    start, end = frame_span(start_sec, end_sec, frames.shape[0], frame_rate)
    return frames[start:end].mean(axis=0).astype(np.float32)


def context_weight_tensor(batch_records: list[dict], n_frames: int, device: str):
    """Pooling weights giving each non-target vowel equal weight in all/left/right contexts."""
    weights = np.zeros((len(batch_records), 3, n_frames), dtype=np.float32)
    eligible = np.zeros((len(batch_records), 3), dtype=bool)
    for b, record in enumerate(batch_records):
        target = int(record["vowel_position"])
        vowels = record["word_vowels"]
        groups = [[v for v in vowels if int(v["vowel_position"]) != target],
                  [v for v in vowels if int(v["vowel_position"]) < target],
                  [v for v in vowels if int(v["vowel_position"]) > target]]
        for c, group in enumerate(groups):
            if not group:
                continue
            eligible[b, c] = True
            for vowel in group:
                start, end = frame_span(vowel["vowel_start_sec"], vowel["vowel_end_sec"], n_frames)
                weights[b, c, start:end] += 1.0 / (len(group) * (end - start))
    return torch.from_numpy(weights).to(device), eligible


def extract_pooled_all_layers(waveforms: list[np.ndarray], records: list[dict], extractor, model, device: str):
    """Batched forward pass returning per-layer (batch, 3, 1024) context means and eligibility."""
    inputs = extractor(waveforms, sampling_rate=16000, return_tensors="pt", padding=True, return_attention_mask=True)
    input_values = inputs["input_values"].to(device)
    attention = inputs.get("attention_mask")
    attention = attention.to(device) if attention is not None else None
    with torch.inference_mode():
        outputs = model(input_values, attention_mask=attention, output_hidden_states=True)
    states = outputs.hidden_states
    if states is None or len(states) != 25 or states[0].shape[-1] != 1024:
        raise ValueError("Unexpected hidden-state topology")
    weight, eligible = context_weight_tensor(records, states[0].shape[1], device)
    with torch.inference_mode():
        pooled = [torch.bmm(weight, state).detach().cpu().numpy().astype(np.float32) for state in states]
    return pooled, eligible, states[0].shape[1]
