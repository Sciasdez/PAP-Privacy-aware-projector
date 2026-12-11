"""
Loss functions and phase scheduler for MEUSLI-D training.

L_total = w_sem * L_sem  +  w_spk * L_spk  +  w_emo * L_emo  +  w_anchor * L_anchor

Phase schedule (mirrors vocoder warmup strategy):
  Phase 0 (ep 0-2):  projector frozen; train only classifier C (no GRL)
  Phase 1 (ep 3-7):  unfreeze projector; L_sem + L_emo + L_anchor; no GRL
  Phase 2 (ep 8-17): linearly ramp w_spk 0→0.2; anchor decays to 0 by ep 10
  Phase 3 (ep 18+):  all weights at target; train to convergence

v2 changes (30 April 2026): w_emo 0.3→1.0, grl_lambda 0.5→0.2 — first run
destroyed emotion (42.5% probe) because GRL overpowered emotion distillation.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

# Phase epoch boundaries
PHASE_0_END = 3
PHASE_1_END = 8
PHASE_2_END = 18


class PhaseScheduler:
    """Returns weight dict for the current epoch."""

    W_SEM    = 1.0
    W_SPK    = 0.2   # reduced from 0.5 — GRL was overpowering emotion distillation
    W_EMO    = 1.0   # increased from 0.3 — must match semantic weight to preserve emotion
    ANCHOR_START = 0.5  # anchor weight at phase 1 start

    def get_phase(self, epoch: int) -> int:
        if epoch < PHASE_0_END:
            return 0
        elif epoch < PHASE_1_END:
            return 1
        elif epoch < PHASE_2_END:
            return 2
        return 3

    def get_weights(self, epoch: int) -> dict:
        phase = self.get_phase(epoch)

        if phase == 0:
            # Classifier warmup only — no distillation, no GRL
            return dict(w_sem=0.0, w_spk=1.0, w_emo=0.0,
                        w_anchor=0.0, grl_lambda=0.0, phase=0)

        if phase == 1:
            return dict(w_sem=1.0, w_spk=0.0, w_emo=self.W_EMO,
                        w_anchor=self.ANCHOR_START, grl_lambda=0.0, phase=1)

        if phase == 2:
            t = (epoch - PHASE_1_END) / (PHASE_2_END - PHASE_1_END)  # 0 → 1
            w_spk   = self.W_SPK * t
            grl_lam = w_spk
            # Anchor decays across ep 8-10 (2 epochs into phase 2)
            anchor_ep_end = PHASE_1_END + 2
            if epoch < anchor_ep_end:
                t_anc    = (epoch - PHASE_1_END) / (anchor_ep_end - PHASE_1_END)
                w_anchor = self.ANCHOR_START * (1.0 - t_anc)
            else:
                w_anchor = 0.0
            return dict(w_sem=1.0, w_spk=w_spk, w_emo=self.W_EMO,
                        w_anchor=w_anchor, grl_lambda=grl_lam, phase=2)

        # Phase 3
        return dict(w_sem=1.0, w_spk=self.W_SPK, w_emo=self.W_EMO,
                    w_anchor=0.0, grl_lambda=self.W_SPK, phase=3)


# ---------------------------------------------------------------------------
# Individual loss functions
# ---------------------------------------------------------------------------

def semantic_loss(sem_hat: torch.Tensor, T_sem: torch.Tensor) -> torch.Tensor:
    """
    Frame-wise cosine distance between projected Z and teacher targets.
    sem_hat : (B, T_z, sem_dim)  already L2-normalised (from SemanticHead)
    T_sem   : (B, T_z, sem_dim)  raw teacher features (normalised inside here)
    """
    T = min(sem_hat.shape[1], T_sem.shape[1])
    a = sem_hat[:, :T, :]
    b = F.normalize(T_sem[:, :T, :].float(), dim=-1)
    cos = (a * b).sum(dim=-1)           # (B, T)
    return (1.0 - cos).mean()


def emotion_loss(emo_hat: torch.Tensor, T_emo: torch.Tensor) -> torch.Tensor:
    """
    Utterance-level cosine distance.
    emo_hat : (B, emo_dim)  already L2-normalised (from EmotionHead)
    T_emo   : (B, emo_dim)  raw emotion teacher features
    """
    b = F.normalize(T_emo.float(), dim=-1)
    cos = (emo_hat * b).sum(dim=-1)     # (B,)
    return (1.0 - cos).mean()


def speaker_loss(logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    """Cross-entropy speaker classification (used with GRL in phases 2+)."""
    return F.cross_entropy(logits, labels)


def anchor_loss(Z_new: torch.Tensor, Z_anchor: torch.Tensor) -> torch.Tensor:
    """
    MSE between new Z and original frozen MEUSLI Z (decays to 0 by ep 10).
    Both: (B, T_z, 2048)
    """
    T = min(Z_new.shape[1], Z_anchor.shape[1])
    return F.mse_loss(Z_new[:, :T, :], Z_anchor[:, :T, :].float())
