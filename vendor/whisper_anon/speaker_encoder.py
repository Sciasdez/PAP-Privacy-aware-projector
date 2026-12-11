"""
ECAPA-TDNN speaker embedding extractor for WHISPER-ANON.

Uses the SpeechBrain pretrained model (spkrec-ecapa-voxceleb) to extract
192-dim speaker embeddings. These embeddings are used both:
  1. At inference: to identify the source speaker and select a pseudo-speaker
  2. As the speaker conditioning signal injected into the HiFi-GAN vocoder

The model is downloaded once to a local cache and reused.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import List, Optional, Union

import torch
import torchaudio.functional as F_audio

from whisper_anon.utils import load_audio

# SpeechBrain pretrained wrapper
from speechbrain.inference import EncoderClassifier

# Default cache lives inside the project repo so it survives container restarts
_PROJECT_ROOT  = Path(__file__).resolve().parents[2]   # vpc2026/
_DEFAULT_CACHE = str(_PROJECT_ROOT / "cache" / "ecapa")
_SAVEDIR       = os.environ.get("ECAPA_CACHE", _DEFAULT_CACHE)
_HF_SOURCE     = "speechbrain/spkrec-ecapa-voxceleb"

_EMB_DIM = 192  # ECAPA-TDNN embedding dimension


class SpeakerEncoder(torch.nn.Module):
    """
    Thin wrapper around the SpeechBrain ECAPA-TDNN model.

    Usage
    -----
    encoder = SpeakerEncoder(device="cuda")

    # From waveform tensor (B, L) at 16 kHz
    embeddings = encoder(wav)          # (B, 192)

    # From file path
    emb = encoder.embed_file("spk.wav")   # (1, 192)
    """

    def __init__(
        self,
        device: str = "cuda",
        savedir: str = _SAVEDIR,
    ) -> None:
        super().__init__()
        self.device = device

        self._model = EncoderClassifier.from_hparams(
            source=_HF_SOURCE,
            savedir=savedir,
            run_opts={"device": device},
        )
        self._model.eval()
        for p in self._model.parameters():
            p.requires_grad_(False)

    # ------------------------------------------------------------------
    @torch.no_grad()
    def forward(self, wav: torch.Tensor) -> torch.Tensor:
        """
        Parameters
        ----------
        wav : (B, L) float32 at 16 kHz

        Returns
        -------
        embeddings : (B, 192)
        """
        wav = wav.to(self.device)
        # SpeechBrain expects (B, L) — same as we receive
        embeddings = self._model.encode_batch(wav)          # (B, 1, 192)
        return embeddings.squeeze(1)                        # (B, 192)

    # ------------------------------------------------------------------
    @torch.no_grad()
    def embed_file(self, path: str, max_seconds: float = 30.0) -> torch.Tensor:
        """Load a wav file and return its speaker embedding (1, 192)."""
        wav = load_audio(path, target_sr=16_000)       # (1, L)
        max_len = int(max_seconds * 16_000)
        if wav.shape[1] > max_len:
            wav = wav[:, :max_len]
        return self(wav)   # (1, 192)

    # ------------------------------------------------------------------
    @torch.no_grad()
    def embed_files(
        self,
        paths: List[str],
        max_seconds: float = 30.0,
    ) -> torch.Tensor:
        """
        Extract and mean-pool embeddings from multiple utterances
        belonging to the same speaker.  Returns (1, 192).
        """
        embs = [self.embed_file(p, max_seconds) for p in paths]
        stacked = torch.cat(embs, dim=0)   # (N, 192)
        return stacked.mean(dim=0, keepdim=True)  # (1, 192)

    # ------------------------------------------------------------------
    @property
    def embedding_dim(self) -> int:
        return _EMB_DIM
