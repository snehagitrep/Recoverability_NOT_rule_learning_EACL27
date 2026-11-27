"""Synthesise the 192 nonwords with Indic Parler-TTS and MMS-TTS in Assamese, Bengali and English.

Each (item, language, system) is realised five times with fixed seeds. Indic Parler-TTS reads the bare
nonword; MMS-TTS reads it inside a carrier phrase. Input texts come from ``stimuli/nonwords.csv``.
"""
from __future__ import annotations

import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.io.wavfile
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from recoverability.cli import parse_args
from recoverability.config import repo_path
from recoverability.ssl import resolve_device


class MMSSynthesizer:
    """MMS-TTS (VITS) with a seeded stochastic duration predictor."""

    def __init__(self, model_id: str, device: str):
        from transformers import AutoTokenizer, VitsModel
        self.model = VitsModel.from_pretrained(model_id).to(device).eval()
        self.tokenizer = AutoTokenizer.from_pretrained(model_id)
        self.device = device
        self.sampling_rate = self.model.config.sampling_rate

    @torch.inference_mode()
    def synthesize(self, text: str, seed: int) -> np.ndarray:
        """Waveform for one text and seed."""
        torch.manual_seed(seed)
        if self.device == "cuda":
            torch.cuda.manual_seed_all(seed)
        inputs = self.tokenizer(text, return_tensors="pt").to(self.device)
        return self.model(**inputs).waveform.squeeze().cpu().numpy()


class IndicParlerSynthesizer:
    """Indic Parler-TTS with the speaker named in a fixed natural-language description."""

    def __init__(self, model_id: str, description: str, device: str):
        from parler_tts import ParlerTTSForConditionalGeneration
        from transformers import AutoTokenizer
        self.model = ParlerTTSForConditionalGeneration.from_pretrained(model_id).to(device).eval()
        self.prompt_tokenizer = AutoTokenizer.from_pretrained(model_id)
        self.description_tokenizer = AutoTokenizer.from_pretrained(self.model.config.text_encoder._name_or_path)
        self.description = description
        self.device = device
        self.sampling_rate = self.model.config.sampling_rate

    @torch.inference_mode()
    def synthesize(self, text: str, speaker: str, seed: int) -> np.ndarray:
        """Waveform for one text, speaker and seed."""
        torch.manual_seed(seed)
        if self.device == "cuda":
            torch.cuda.manual_seed_all(seed)
        description = self.description_tokenizer(self.description.format(speaker=speaker), return_tensors="pt").to(self.device)
        prompt = self.prompt_tokenizer(text, return_tensors="pt").to(self.device)
        generation = self.model.generate(input_ids=description.input_ids, attention_mask=description.attention_mask,
                                         prompt_input_ids=prompt.input_ids, prompt_attention_mask=prompt.attention_mask)
        return np.atleast_1d(generation.cpu().numpy().squeeze())


def save_wav(path: Path, audio: np.ndarray, sampling_rate: int) -> None:
    """Clip to [-1, 1] and write 16-bit PCM."""
    path.parent.mkdir(parents=True, exist_ok=True)
    scipy.io.wavfile.write(str(path), sampling_rate, (np.clip(audio, -1.0, 1.0) * 32767.0).astype(np.int16))


def output_relpath(config: dict, system: str, language: str, item_idx: int, nonce_roman: str, seed: int) -> str:
    """``{system dir}/item{idx:03d}_{roman}_seed{seed:03d}.wav`` relative to the TTS audio root."""
    system_cfg = config["tts"][system]
    folder = system_cfg["audio_dir"].format(language=language, speaker=system_cfg.get("speakers", {}).get(language, ""))
    safe_roman = "".join(c for c in nonce_roman if c.isalnum() or c == "_")
    return f"{folder}/item{item_idx:03d}_{safe_roman}_seed{seed:03d}.wav"


def main() -> int:
    """Synthesise every requested system and language and write one generation manifest per system."""
    def add(parser):
        parser.add_argument("--systems", nargs="+", choices=["indic_parler", "mms"])
        parser.add_argument("--languages", nargs="+", choices=["assamese", "bengali", "english"])
        parser.add_argument("--device", default="auto")
        parser.add_argument("--resume", action="store_true")
    args, config = parse_args(__doc__.splitlines()[0], add)
    device = resolve_device(args.device)
    stimuli = pd.read_csv(repo_path(config, "stimuli"), dtype=str, keep_default_na=False)
    audio_root = repo_path(config, "tts_audio")
    seeds = [config["seeds"]["tts_first_seed"] + k for k in range(config["seeds"]["tts_n_realizations"])]
    for system in args.systems or config["tts"]["systems"]:
        system_cfg = config["tts"][system]
        rows = []
        for language in args.languages or config["tts"]["languages"]:
            if system == "mms":
                model_id = system_cfg["model_ids"][language]
                voice = system_cfg["voice_name"]
                synthesizer = MMSSynthesizer(model_id, device)
            else:
                model_id = system_cfg["model_id"]
                voice = system_cfg["speakers"][language]
                synthesizer = IndicParlerSynthesizer(model_id, system_cfg["description"], device)
            for item_idx, item in stimuli.iterrows():
                text = item[f"text_{system}_{language}"]
                for seed in seeds:
                    relpath = output_relpath(config, system, language, item_idx, item.nonce_roman, seed)
                    status = "ok"
                    if args.resume and (audio_root / relpath).exists():
                        status = "resumed"
                    else:
                        try:
                            audio = (synthesizer.synthesize(text, seed) if system == "mms"
                                     else synthesizer.synthesize(text, voice, seed))
                            save_wav(audio_root / relpath, audio, synthesizer.sampling_rate)
                        except Exception as exc:
                            status = f"error:{exc}"
                            logging.error("%s %s item %03d seed %d: %s", system, language, item_idx, seed, exc)
                    rows.append({"item_idx": item_idx, "nonce_roman": item.nonce_roman, "nonce_ipa": item.nonce_ipa,
                                 "surface_targets": item.surface_targets, "surface_trigger": item.surface_trigger,
                                 "surface_vowels_full": item.surface_vowels_full, "language": language,
                                 "input_text": text, "system": system, "voice_gender": system_cfg["voice_gender"],
                                 "voice_name": voice, "model_id": model_id, "seed": seed,
                                 "sampling_rate": synthesizer.sampling_rate, "out_path": relpath, "status": status})
            logging.info("%s %s: %d files", system, language, len(stimuli) * len(seeds))
            del synthesizer
            if device == "cuda":
                torch.cuda.empty_cache()
        manifest = pd.DataFrame(rows)
        manifest_file = audio_root / f"generation_manifest_{system}.csv"
        if manifest_file.exists():
            previous = pd.read_csv(manifest_file)
            manifest = pd.concat([previous[~previous.language.isin(manifest.language)], manifest], ignore_index=True)
        audio_root.mkdir(parents=True, exist_ok=True)
        manifest.to_csv(manifest_file, index=False)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
