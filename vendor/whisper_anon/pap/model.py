"""
PAP (Privacy-Aware Projector) model.

Reuses MeusliDProjector as the backbone (same 6400→2048→2048 architecture),
adds a CTC head for content supervision.

At training: forward() returns (Z, ctc_logits).
At inference: only the projector is used (via .projector(E)).
"""

from __future__ import annotations

from pathlib import Path

import torch
import torch.nn as nn

from whisper_anon.meusli_d.model import MeusliDProjector


class PAPProjector(nn.Module):
    """
    Privacy-Aware Projector.

    Architecture:
      E (B, T, 1280)
        → MeusliDProjector [linear1(6400→2048) + relu + linear2(2048→2048)]
        → Z (B, T//5, 2048)
        → CTC head [linear(2048 → num_chars)]
        → ctc_logits (B, T//5, num_chars)

    Initialized from MEUSLI v2 vanilla weights.
    Only the projector and CTC head are trained; Whisper stays frozen externally.
    """

    def __init__(self, meusli_ckpt_path: str, num_chars: int = 30) -> None:
        super().__init__()
        self.projector = MeusliDProjector.from_meusli_checkpoint(meusli_ckpt_path)
        self.ctc_head  = nn.Linear(2048, num_chars)

    def forward(
        self, E: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        E            : (B, T, 1280) frozen Whisper encoder output
        Returns:
          Z          : (B, T//5, 2048) projector output
          ctc_logits : (B, T//5, num_chars)
        """
        Z          = self.projector(E)
        ctc_logits = self.ctc_head(Z)
        return Z, ctc_logits

    @classmethod
    def from_checkpoint(cls, ckpt_path: str) -> "PAPProjector":
        """Load a trained PAP checkpoint (state_dict key 'model')."""
        raw  = torch.load(ckpt_path, map_location="cpu", weights_only=True)
        sd   = raw.get("model", raw)
        # Reconstruct num_chars from ctc_head weight shape
        num_chars = sd["ctc_head.weight"].shape[0]
        # MEUSLI ckpt path is not needed — we load the projector from PAP sd directly
        model = cls.__new__(cls)
        nn.Module.__init__(model)
        model.projector = MeusliDProjector()
        model.ctc_head  = nn.Linear(2048, num_chars)
        model.load_state_dict(sd, strict=True)
        print(f"[PAPProjector] Loaded from {Path(ckpt_path).name}  "
              f"(num_chars={num_chars})")
        return model
