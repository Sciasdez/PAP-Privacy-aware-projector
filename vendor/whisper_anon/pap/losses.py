"""
PAP losses: cosine invariance + CTC content preservation.

Staged schedule (Fong 2022 §5.2.6):
  Phase 1 (epoch < phase1_epochs): L = L_CTC only
  Phase 2 (epoch >= phase1_epochs): L = (1-alpha)*L_CTC + alpha*L_cosine
"""

from __future__ import annotations

import torch
import torch.nn.functional as F


def cosine_loss(Z: torch.Tensor, Z_tilde: torch.Tensor,
                z_lens: torch.Tensor | None = None) -> torch.Tensor:
    """
    Speaker-invariance loss: push Z and Z_tilde (from original and transformed
    signal) to be cosine-similar.

    Mean-pools over the real frames (z_lens) before computing similarity.
    Minimizing this → projector becomes invariant to speaker-altering transforms.

    Z, Z_tilde : (B, T, 2048)
    z_lens     : (B,) number of real frames per item, or None (use all)
    Returns    : scalar in [0, 2] (0 = identical, 2 = opposite)
    """
    if z_lens is not None:
        # Mask padding before mean pool
        mask = torch.arange(Z.size(1), device=Z.device).unsqueeze(0) < z_lens.unsqueeze(1)
        mask = mask.unsqueeze(-1).float()  # (B, T, 1)
        Z_pool       = (Z       * mask).sum(1) / z_lens.unsqueeze(1).float()
        Z_tilde_pool = (Z_tilde * mask).sum(1) / z_lens.unsqueeze(1).float()
    else:
        Z_pool       = Z.mean(dim=1)       # (B, 2048)
        Z_tilde_pool = Z_tilde.mean(dim=1)

    cos_sim = F.cosine_similarity(Z_pool, Z_tilde_pool, dim=-1)  # (B,)
    return (1.0 - cos_sim).mean()


def ctc_loss_fn(
    ctc_logits: torch.Tensor,
    targets: torch.Tensor,
    input_lengths: torch.Tensor,
    target_lengths: torch.Tensor,
) -> torch.Tensor:
    """
    ctc_logits   : (B, T, V) — raw logits (NOT log-softmax)
    targets      : (sum(target_lengths),) or (B, max_target_len) packed flat
    input_lengths : (B,) — number of valid Z frames per item
    target_lengths: (B,) — number of target chars per item
    """
    log_probs = ctc_logits.log_softmax(dim=-1).permute(1, 0, 2)  # (T, B, V)
    return F.ctc_loss(
        log_probs, targets, input_lengths, target_lengths,
        blank=0, reduction="mean", zero_infinity=True,
    )


class PAPLoss(torch.nn.Module):
    """
    Combined PAP loss with staged schedule.

    Phase 1 (epoch < phase1_epochs) : L_CTC only   — warm up CTC head
    Phase 2 (epoch >= phase1_epochs): (1-alpha)*L_CTC + alpha*L_cosine
    """

    def __init__(self, alpha: float = 0.99, phase1_epochs: int = 5) -> None:
        super().__init__()
        self.alpha         = alpha
        self.phase1_epochs = phase1_epochs

    def forward(
        self,
        ctc_logits: torch.Tensor,
        targets: torch.Tensor,
        input_lengths: torch.Tensor,
        target_lengths: torch.Tensor,
        Z: torch.Tensor,
        Z_tilde: torch.Tensor,
        current_epoch: int,
        z_lens: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Returns: (total_loss, L_ctc_detached, L_cos_detached)
        """
        L_ctc = ctc_loss_fn(ctc_logits, targets, input_lengths, target_lengths)

        if current_epoch < self.phase1_epochs:
            total = L_ctc
            L_cos = torch.zeros(1, device=L_ctc.device)
        else:
            L_cos = cosine_loss(Z, Z_tilde, z_lens=z_lens)
            total = (1.0 - self.alpha) * L_ctc + self.alpha * L_cos

        return total, L_ctc.detach(), L_cos.detach()
