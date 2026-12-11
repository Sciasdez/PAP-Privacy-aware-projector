"""
PAPDataset — LibriSpeech train-clean-360 loader for PAP training.

Yields (wav, wav_tilde, target_ids, target_length, audio_length_samples) tuples.
wav and wav_tilde are fixed-length (crop/pad to max_duration seconds at 16 kHz).
Signal transform is applied per-utterance with a fresh random seed each call,
so each epoch sees a different x_tilde for the same x.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import Dataset

from whisper_anon.utils import load_audio
from whisper_anon.pap.transforms import SignalTransform

_VOCAB_PATH = Path(__file__).parent / "char_vocab.json"


def _load_vocab() -> dict[str, int]:
    with open(_VOCAB_PATH) as f:
        v = json.load(f)
    return v["char2idx"], v["blank_idx"], v["unk_idx"]


def _tokenize(text: str, char2idx: dict[str, int], unk_idx: int) -> list[int]:
    text = text.lower().strip()
    text = re.sub(r"[^a-z' ]", "", text)
    return [char2idx.get(c, unk_idx) for c in text if c in char2idx or c not in char2idx]


def _scan_librispeech(root: str) -> list[dict[str, str]]:
    """Scan LibriSpeech directory tree, return list of {audio_path, transcript}."""
    entries = []
    root_p  = Path(root)
    for trans_file in root_p.rglob("*.trans.txt"):
        parent = trans_file.parent
        with open(trans_file) as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                utt_id, *words = line.split()
                transcript = " ".join(words)
                audio_path = parent / f"{utt_id}.flac"
                if audio_path.exists():
                    entries.append({
                        "audio_path": str(audio_path),
                        "transcript": transcript,
                        "utt_id":     utt_id,
                    })
    return entries


class PAPDataset(Dataset):
    """
    Args:
        data_dir     : path to LibriSpeech train-clean-360
        sr           : sample rate (must be 16 kHz — matches Whisper input)
        max_duration : maximum clip length in seconds; longer clips are randomly cropped
        min_duration : clips shorter than this are padded to min_duration
    """

    SR           = 16_000
    MAX_SAMPLES  : int
    MIN_SAMPLES  : int

    def __init__(
        self,
        data_dir: str,
        sr: int = 16_000,
        max_duration: float = 6.0,
        min_duration: float = 2.0,
    ) -> None:
        assert sr == self.SR, f"PAPDataset requires sr=16000, got {sr}"
        self.MAX_SAMPLES = int(max_duration * self.SR)
        self.MIN_SAMPLES = int(min_duration * self.SR)

        self.char2idx, self.blank_idx, self.unk_idx = _load_vocab()
        self.transform = SignalTransform()   # fresh random state per worker

        entries = _scan_librispeech(data_dir)
        print(f"[PAPDataset] {len(entries)} utterances found in {data_dir}")
        self.entries = entries

    def __len__(self) -> int:
        return len(self.entries)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        entry = self.entries[idx]
        wav   = load_audio(entry["audio_path"], target_sr=self.SR)  # (1, L) or (L,)
        if isinstance(wav, torch.Tensor):
            wav = wav.squeeze().numpy()
        wav = wav.squeeze().astype(np.float32)

        # Crop / pad to fixed length
        L = len(wav)
        if L > self.MAX_SAMPLES:
            start = np.random.randint(0, L - self.MAX_SAMPLES)
            wav   = wav[start : start + self.MAX_SAMPLES]
            real_len = self.MAX_SAMPLES
        elif L < self.MIN_SAMPLES:
            wav      = np.pad(wav, (0, self.MIN_SAMPLES - L))
            real_len = L
        else:
            wav      = np.pad(wav, (0, self.MAX_SAMPLES - L))
            real_len = L
        # Ensure exactly MAX_SAMPLES (handle rounding)
        wav = wav[: self.MAX_SAMPLES]
        if len(wav) < self.MAX_SAMPLES:
            wav = np.pad(wav, (0, self.MAX_SAMPLES - len(wav)))

        wav_tilde = self.transform(wav, sr=self.SR)

        target = _tokenize(entry["transcript"], self.char2idx, self.unk_idx)
        if len(target) == 0:
            target = [self.unk_idx]

        return {
            "wav":          torch.from_numpy(wav).float(),
            "wav_tilde":    torch.from_numpy(wav_tilde).float(),
            "target":       torch.tensor(target, dtype=torch.long),
            "target_length": len(target),
            "audio_length": real_len,
        }


class CachedPAPDataset(Dataset):
    """
    Cache-backed version of PAPDataset. Reads pre-computed (original, transformed)
    pairs from a manifest.jsonl produced by scripts/build_pap_transform_cache.py.

    No parselmouth / SignalTransform dependency at training time — DataLoader workers
    are pure file readers, which eliminates the Praat infinite-loop hang.

    Each utterance gets one fixed wav_tilde (deterministic transform chosen offline).
    This is acceptable per Matassoni 2024 §3 — per-epoch re-sampling is not required.
    """

    SR          = 16_000
    MAX_SAMPLES : int
    MIN_SAMPLES : int

    def __init__(
        self,
        manifest: str,
        sr: int = 16_000,
        max_duration: float = 6.0,
        min_duration: float = 2.0,
    ) -> None:
        assert sr == self.SR, f"CachedPAPDataset requires sr=16000, got {sr}"
        self.MAX_SAMPLES = int(max_duration * self.SR)
        self.MIN_SAMPLES = int(min_duration * self.SR)

        self.char2idx, self.blank_idx, self.unk_idx = _load_vocab()

        self.entries: list[dict] = []
        with open(manifest) as f:
            for line in f:
                line = line.strip()
                if line:
                    self.entries.append(json.loads(line))
        print(f"[CachedPAPDataset] {len(self.entries)} utterances loaded from {manifest}")

    def __len__(self) -> int:
        return len(self.entries)

    def __getitem__(self, idx: int) -> dict:
        entry = self.entries[idx]

        def _read(path: str) -> np.ndarray:
            import soundfile as sf
            wav, _ = sf.read(path, dtype="float32", always_2d=False)
            if wav.ndim > 1:
                wav = wav.mean(axis=1)
            return wav

        wav       = _read(entry["audio_path"])
        wav_tilde = _read(entry["transformed_path"])

        # Match lengths defensively (cache builder should guarantee equality)
        min_len = min(len(wav), len(wav_tilde))
        wav       = wav[:min_len]
        wav_tilde = wav_tilde[:min_len]

        # Crop / pad — deterministic (take from start) for cache consistency
        L = len(wav)
        if L > self.MAX_SAMPLES:
            wav       = wav[:self.MAX_SAMPLES]
            wav_tilde = wav_tilde[:self.MAX_SAMPLES]
            real_len  = self.MAX_SAMPLES
        elif L < self.MIN_SAMPLES:
            pad       = self.MIN_SAMPLES - L
            wav       = np.pad(wav,       (0, pad))
            wav_tilde = np.pad(wav_tilde, (0, pad))
            real_len  = L
        else:
            pad       = self.MAX_SAMPLES - L
            wav       = np.pad(wav,       (0, pad))
            wav_tilde = np.pad(wav_tilde, (0, pad))
            real_len  = L

        wav       = wav[:self.MAX_SAMPLES]
        wav_tilde = wav_tilde[:self.MAX_SAMPLES]
        if len(wav) < self.MAX_SAMPLES:
            wav       = np.pad(wav,       (0, self.MAX_SAMPLES - len(wav)))
            wav_tilde = np.pad(wav_tilde, (0, self.MAX_SAMPLES - len(wav_tilde)))

        target = _tokenize(entry["transcript"], self.char2idx, self.unk_idx)
        if len(target) == 0:
            target = [self.unk_idx]

        return {
            "wav":           torch.from_numpy(wav).float(),
            "wav_tilde":     torch.from_numpy(wav_tilde).float(),
            "target":        torch.tensor(target, dtype=torch.long),
            "target_length": len(target),
            "audio_length":  real_len,
        }


def pap_collate_fn(batch: list[dict]) -> dict[str, torch.Tensor]:
    """Collate variable-length targets; wavs are already fixed-length."""
    wav          = torch.stack([b["wav"]       for b in batch])
    wav_tilde    = torch.stack([b["wav_tilde"] for b in batch])
    audio_lengths = torch.tensor([b["audio_length"]  for b in batch], dtype=torch.long)
    target_lengths = torch.tensor([b["target_length"] for b in batch], dtype=torch.long)

    # Pad targets
    max_tlen = int(target_lengths.max().item())
    targets  = torch.zeros(len(batch), max_tlen, dtype=torch.long)
    for i, b in enumerate(batch):
        t = b["target"]
        targets[i, : len(t)] = t

    return {
        "wav":           wav,            # (B, MAX_SAMPLES)
        "wav_tilde":     wav_tilde,      # (B, MAX_SAMPLES)
        "targets":       targets,        # (B, max_tlen)
        "target_lengths": target_lengths, # (B,)
        "audio_lengths": audio_lengths,  # (B,)
    }
