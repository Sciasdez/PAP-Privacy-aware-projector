"""
Shared utilities for WHISPER-ANON.

load_audio: robust audio loader that bypasses torchaudio's torchcodec backend
(required for torchaudio >= 2.9 where torchcodec is the default but often
not installed).  Falls back to soundfile → numpy → torch.
"""

from __future__ import annotations

import torch
import torchaudio.functional as F_audio


def load_audio(path: str, target_sr: int = 16_000) -> torch.Tensor:
    """
    Load an audio file and return a (1, L) float32 tensor at target_sr.

    Uses soundfile for wav/flac/ogg (libsndfile handles these natively).
    Falls back to librosa for mp3 (libsndfile has no MP3 support).
    """
    import numpy as np

    if str(path).lower().endswith(".mp3"):
        import librosa
        wav_np, sr = librosa.load(path, sr=None, mono=False)
        if wav_np.ndim == 1:
            wav_np = wav_np[np.newaxis, :]          # (1, L)
        wav = torch.from_numpy(wav_np.astype(np.float32))
    else:
        import soundfile as sf
        wav_np, sr = sf.read(path, dtype="float32", always_2d=True)  # (L, C)
        wav = torch.from_numpy(wav_np.T)                              # (C, L)

    if wav.shape[0] > 1:
        wav = wav.mean(0, keepdim=True)             # (1, L)

    if sr != target_sr:
        wav = F_audio.resample(wav, sr, target_sr)

    return wav  # (1, L)
