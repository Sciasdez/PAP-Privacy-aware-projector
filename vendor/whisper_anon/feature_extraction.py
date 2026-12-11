"""
Content feature extraction for WHISPER-ANON.

Wraps the existing SLAMStageExtractor to produce:
  E : Whisper encoder output  (B, T',  1280)  @ 50 fps
  Z : Linear projector output (B, T'', 2048)  @ 10 fps  (T'' = T' // 5)

The projector-level features Z are used as content input to the vocoder
because our SAM 2.0 probing showed that Z has substantially less speaker
identity leakage than E (23% vs 50.8% speaker-ID accuracy) while
preserving emotion almost identically (89.5% vs 90.6%).
"""

import sys
import os
from pathlib import Path
from typing import Optional, Tuple

import torch

# ---------------------------------------------------------------------------
# Make SLAMStageExtractor importable without installing the full SLAM-LLM pkg
# ---------------------------------------------------------------------------
_SLAM_ROOT = Path(__file__).resolve().parents[2] / "SLAM-LLM"
_SLAM_SRC  = _SLAM_ROOT / "src"
_SLAM_SAM  = _SLAM_ROOT / "examples" / "sam_privacy"

for _p in [str(_SLAM_SRC), str(_SLAM_SAM)]:
    if _p not in sys.path:
        sys.path.insert(0, _p)

from slam_stage_extractor import SLAMStageExtractor  # noqa: E402


# ---------------------------------------------------------------------------
# Default MEUSLI config (matches the trained projector checkpoint)
# ---------------------------------------------------------------------------
_DEFAULT_ENCODER_PATH   = "large-v3-turbo"
_DEFAULT_ENCODER_DIM    = 1280
_DEFAULT_LLM_DIM        = 2048
_DEFAULT_DS_RATE        = 5
_DEFAULT_MEL_SIZE       = 128

# The MEUSLI projector checkpoint (trained for SLAM-LLM, but we only need
# the projector weights — encoder (Whisper) is loaded from HuggingFace).
_DEFAULT_CKPT = (
    "/workspace/.cache/huggingface/hub/"
    "models--SpeechTek--MEUSLI_projector_v2/snapshots/"
    "5db38c6547f102734db9e4f52fd5f619fd04287d/model.pt"
)


class ContentFeatureExtractor(torch.nn.Module):
    """
    Extracts content features (E and Z) from a raw audio waveform.

    Usage
    -----
    extractor = ContentFeatureExtractor(device="cuda")
    # wav: (B, L) float32, 16 kHz
    E, Z = extractor(wav, wav_lengths)
    # E: (B, T',  1280) @ 50 fps
    # Z: (B, T'', 2048) @ 10 fps
    """

    def __init__(
        self,
        ckpt_path: Optional[str] = _DEFAULT_CKPT,
        device: str = "cuda",
        freeze: bool = True,
        meusli_d_ckpt: Optional[str] = None,
        pap_ckpt: Optional[str] = None,
    ) -> None:
        super().__init__()
        self.device = device

        self._extractor = SLAMStageExtractor(
            encoder_name="whisper",
            encoder_path=_DEFAULT_ENCODER_PATH,
            encoder_dim=_DEFAULT_ENCODER_DIM,
            llm_dim=_DEFAULT_LLM_DIM,
            encoder_projector="linear",
            encoder_projector_ds_rate=_DEFAULT_DS_RATE,
            ckpt_path=ckpt_path if (ckpt_path and os.path.exists(ckpt_path)) else None,
            mel_size=_DEFAULT_MEL_SIZE,
            device=device,
        )

        if freeze:
            for p in self._extractor.parameters():
                p.requires_grad_(False)
            self._extractor.eval()

        # Optional MEUSLI-D projector — replaces vanilla MEUSLI for Z extraction
        self._meusli_d_proj = None
        if meusli_d_ckpt and os.path.exists(meusli_d_ckpt):
            from whisper_anon.meusli_d.model import MeusliDProjector
            proj = MeusliDProjector()
            sd = torch.load(meusli_d_ckpt, map_location="cpu", weights_only=True)
            proj.load_state_dict(sd, strict=True)
            proj.eval().to(device)
            if freeze:
                for p in proj.parameters():
                    p.requires_grad_(False)
            self._meusli_d_proj = proj
            print(f"[ContentFeatureExtractor] MEUSLI-D projector loaded from {Path(meusli_d_ckpt).name}")

        # Optional PAP projector (priority: PAP > MEUSLI-D > vanilla MEUSLI)
        self._pap_proj = None
        if pap_ckpt and os.path.exists(pap_ckpt):
            from whisper_anon.pap.model import PAPProjector
            pap = PAPProjector.from_checkpoint(pap_ckpt)
            pap.eval().to(device)
            if freeze:
                for p in pap.parameters():
                    p.requires_grad_(False)
            self._pap_proj = pap
            print(f"[ContentFeatureExtractor] PAP projector loaded from {Path(pap_ckpt).name}")

    # ------------------------------------------------------------------
    def forward(
        self,
        wav: torch.Tensor,
        wav_lengths: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Parameters
        ----------
        wav        : (B, L)  float32, 16 kHz, values in [-1, 1]
        wav_lengths: (B,)    number of valid samples per item (optional)

        Returns
        -------
        E : (B, T',  1280) Whisper encoder features     @ ~50 fps
        Z : (B, T'', 2048) linear projector features    @ ~10 fps
        """
        if wav_lengths is None:
            wav_lengths = torch.full(
                (wav.shape[0],), wav.shape[1],
                dtype=torch.long, device=wav.device,
            )

        wav        = wav.to(self.device)
        wav_lengths = wav_lengths.to(self.device)

        with torch.no_grad():
            E, _ = self._extractor.extract(wav, wav_lengths, stage="encoder")
            if self._pap_proj is not None:
                Z = self._pap_proj.projector(E)
            elif self._meusli_d_proj is not None:
                Z = self._meusli_d_proj(E)
            else:
                Z, _ = self._extractor.extract(wav, wav_lengths, stage="projector")

        return E, Z

    # ------------------------------------------------------------------
    # ------------------------------------------------------------------
    def extract_Z(
        self,
        wav: torch.Tensor,
        wav_lengths: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Efficient single-pass extraction of projector features Z only.
        Use this during training/caching — avoids running Whisper encoder twice.

        Returns
        -------
        Z : (B, T'', 2048) linear projector features @ ~10 fps
        """
        if wav_lengths is None:
            wav_lengths = torch.full(
                (wav.shape[0],), wav.shape[1],
                dtype=torch.long, device=wav.device,
            )
        wav        = wav.to(self.device)
        wav_lengths = wav_lengths.to(self.device)

        with torch.no_grad():
            if self._meusli_d_proj is not None:
                E, _ = self._extractor.extract(wav, wav_lengths, stage="encoder")
                Z = self._meusli_d_proj(E)
            else:
                Z, _ = self._extractor.extract(wav, wav_lengths, stage="projector")
        return Z

    # ------------------------------------------------------------------
    def extract_E(
        self,
        wav: torch.Tensor,
        wav_lengths: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Efficient single-pass extraction of encoder features E only.

        Returns
        -------
        E : (B, T', 1280) Whisper encoder features @ ~50 fps
        """
        if wav_lengths is None:
            wav_lengths = torch.full(
                (wav.shape[0],), wav.shape[1],
                dtype=torch.long, device=wav.device,
            )
        wav        = wav.to(self.device)
        wav_lengths = wav_lengths.to(self.device)

        with torch.no_grad():
            E, _ = self._extractor.extract(wav, wav_lengths, stage="encoder")
        return E

    # ------------------------------------------------------------------
    @staticmethod
    def load_wav(path: str, target_sr: int = 16_000) -> torch.Tensor:
        """Load a wav file and return (1, L) tensor at target_sr."""
        from whisper_anon.utils import load_audio
        return load_audio(path, target_sr=target_sr)
