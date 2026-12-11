"""
MEUSLI-D model: trainable projector + disentanglement heads.

Architecture:
  MeusliDProjector  — replica of EncoderProjectorConcat from SLAM-LLM;
                      initialized from MEUSLI checkpoint, made trainable
  SemanticHead      — Linear(2048 → sem_dim), L2-normalized output
  EmotionHead       — Linear(2048 → 1024), L2-normalized output
  SpeakerClassifier — MLP(2048 → 512 → n_speakers) behind GRL

At inference only MeusliDProjector is used; the three heads are discarded.
"""

from __future__ import annotations
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.autograd import Function


# ---------------------------------------------------------------------------
# Gradient Reversal Layer
# ---------------------------------------------------------------------------

class _GRLFunction(Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, lam: float) -> torch.Tensor:
        ctx.lam = lam
        return x.clone()

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        return -ctx.lam * grad_output, None


def gradient_reversal(x: torch.Tensor, lam: float = 1.0) -> torch.Tensor:
    """Apply GRL: identity on forward, negated+scaled grad on backward."""
    return _GRLFunction.apply(x, lam)


# ---------------------------------------------------------------------------
# MEUSLI-D Projector
# ---------------------------------------------------------------------------

class MeusliDProjector(nn.Module):
    """
    Trainable replica of SLAM-LLM's EncoderProjectorConcat:
      E (B, T, 1280) → Z (B, T//5, 2048)

    Architecture (from projector.py):
      x = x.view(B, T//5, 5*1280)   # concat 5 frames
      x = linear1(x)                 # 6400 → 2048
      x = relu(x)
      x = linear2(x)                 # 2048 → 2048
    """
    DS_RATE = 5
    IN_DIM  = 1280
    MID_DIM = 2048
    OUT_DIM = 2048

    def __init__(self) -> None:
        super().__init__()
        self.linear1 = nn.Linear(self.IN_DIM * self.DS_RATE, self.MID_DIM)
        self.relu    = nn.ReLU()
        self.linear2 = nn.Linear(self.MID_DIM, self.OUT_DIM)

    def forward(self, E: torch.Tensor) -> torch.Tensor:
        """E: (B, T, 1280) → Z: (B, T//5, 2048)"""
        B, T, D = E.shape
        trim = T - (T % self.DS_RATE)
        if trim < T:
            E = E[:, :trim, :]
        x = E.contiguous().view(B, trim // self.DS_RATE, D * self.DS_RATE)
        return self.linear2(self.relu(self.linear1(x)))

    @classmethod
    def from_meusli_checkpoint(cls, ckpt_path: str) -> "MeusliDProjector":
        """Load projector weights from the MEUSLI model.pt checkpoint."""
        model = cls()
        raw = torch.load(ckpt_path, map_location="cpu", weights_only=True)
        sd = raw.get("model", raw)  # handle both {model: ...} and flat dicts

        # Extract encoder_projector.* keys
        proj_sd = {
            k.replace("encoder_projector.", ""): v
            for k, v in sd.items()
            if k.startswith("encoder_projector.")
        }
        if not proj_sd:
            # Fallback: keys may already be linear1/linear2
            proj_sd = {k: v for k, v in sd.items() if "linear" in k}

        missing, unexpected = model.load_state_dict(proj_sd, strict=True)
        print(f"[MeusliDProjector] Loaded from {Path(ckpt_path).name}  "
              f"missing={missing}  unexpected={unexpected}")
        return model


# ---------------------------------------------------------------------------
# Training-only heads
# ---------------------------------------------------------------------------

class SemanticHead(nn.Module):
    """Projects Z frames to semantic teacher space (L2-normalized)."""
    def __init__(self, z_dim: int = 2048, sem_dim: int = 768) -> None:
        super().__init__()
        self.proj = nn.Linear(z_dim, sem_dim)

    def forward(self, Z: torch.Tensor) -> torch.Tensor:
        return F.normalize(self.proj(Z), dim=-1)


class EmotionHead(nn.Module):
    """Projects mean-pooled Z to emotion teacher space (L2-normalized)."""
    def __init__(self, z_dim: int = 2048, emo_dim: int = 1024) -> None:
        super().__init__()
        self.proj = nn.Linear(z_dim, emo_dim)

    def forward(self, z_mean: torch.Tensor) -> torch.Tensor:
        return F.normalize(self.proj(z_mean), dim=-1)


class SpeakerClassifier(nn.Module):
    """MLP speaker classifier used adversarially.

    input_norm=True prepends a BatchNorm1d that standardizes pooled Z — the
    in-training equivalent of the StandardScaler used by the evaluation probe
    (eval_xd_v3_probe_slt.py: StandardScaler + LogisticRegression). Without it,
    Adam on raw 2048-dim z_mean (per-dim scales vary widely) converges far too
    slowly and the adversary stalls near chance — leaving nothing to confuse.
    """
    def __init__(
        self,
        in_dim: int = 2048,
        hidden_dim: int = 512,
        n_speakers: int = 921,
        input_norm: bool = False,
    ) -> None:
        super().__init__()
        self.input_norm = nn.BatchNorm1d(in_dim) if input_norm else nn.Identity()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, n_speakers),
        )

    def classify(self, z_mean: torch.Tensor) -> torch.Tensor:
        """Standardize (if enabled) then classify. Use this everywhere so the
        normalization is never bypassed by calling .net directly."""
        return self.net(self.input_norm(z_mean))

    def forward(self, z_mean: torch.Tensor, grl_lambda: float = 0.0) -> torch.Tensor:
        if grl_lambda > 0.0:
            z_mean = gradient_reversal(z_mean, grl_lambda)
        return self.classify(z_mean)


# ---------------------------------------------------------------------------
# Full MEUSLI-D model
# ---------------------------------------------------------------------------

class MeusliDModel(nn.Module):
    """
    Full MEUSLI-D model: projector + three training-only heads.

    set_phase(0): freeze projector; Phase 0 classifier warmup
    set_phase(1+): unfreeze projector; distillation + adversarial
    """

    def __init__(
        self,
        sem_dim: int = 768,
        emo_dim: int = 1024,
        n_speakers: int = 921,
        meusli_ckpt: str | None = None,
    ) -> None:
        super().__init__()
        if meusli_ckpt:
            self.projector = MeusliDProjector.from_meusli_checkpoint(meusli_ckpt)
        else:
            self.projector = MeusliDProjector()

        self.P_sem = SemanticHead(2048, sem_dim)
        self.P_emo = EmotionHead(2048, emo_dim)
        self.C     = SpeakerClassifier(2048, 512, n_speakers)

    def forward(
        self,
        E: torch.Tensor,
        grl_lambda: float = 0.0,
    ):
        """
        E: (B, T, 1280) cached Whisper encoder output

        Returns:
          Z          (B, T//5, 2048)
          sem_hat    (B, T//5, sem_dim)   L2-normalised
          emo_hat    (B, emo_dim)         L2-normalised, utterance-level
          spk_logits (B, n_speakers)
        """
        Z = self.projector(E)              # (B, T//5, 2048)
        sem_hat    = self.P_sem(Z)         # (B, T//5, sem_dim)
        z_mean     = Z.mean(dim=1)         # (B, 2048)
        emo_hat    = self.P_emo(z_mean)    # (B, emo_dim)
        spk_logits = self.C(z_mean, grl_lambda)  # (B, n_speakers)
        return Z, sem_hat, emo_hat, spk_logits

    def set_phase(self, phase: int) -> None:
        if phase == 0:
            for p in self.projector.parameters():
                p.requires_grad_(False)
            for m in (self.P_sem, self.P_emo, self.C):
                for p in m.parameters():
                    p.requires_grad_(True)
            print("[MeusliDModel] Phase 0: projector frozen, heads training")
        else:
            for p in self.parameters():
                p.requires_grad_(True)
            print(f"[MeusliDModel] Phase {phase}: all parameters training")
