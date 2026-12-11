"""
Training losses for Projector-Anon vocoder.

  adversarial_loss   : generator/discriminator GAN losses
  feature_match_loss : feature matching (L1 between D feature maps)
  mel_loss           : L1 on log-mel-spectrogram (reconstruction quality)
  stft_loss          : multi-resolution STFT magnitude loss
"""

from __future__ import annotations

from typing import List

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchaudio


# ---------------------------------------------------------------------------
# Adversarial losses
# ---------------------------------------------------------------------------

def discriminator_loss(real_outs: List, fake_outs: List) -> torch.Tensor:
    losses = [torch.mean((r - 1.0) ** 2) + torch.mean(f ** 2)
              for r, f in zip(real_outs, fake_outs)]
    return sum(losses)


def generator_adversarial_loss(fake_outs: List) -> torch.Tensor:
    losses = [torch.mean((f - 1.0) ** 2) for f in fake_outs]
    return sum(losses)


# ---------------------------------------------------------------------------
# Feature matching loss
# ---------------------------------------------------------------------------

def feature_match_loss(
    real_fmaps: List[List[torch.Tensor]],
    fake_fmaps: List[List[torch.Tensor]],
) -> torch.Tensor:
    losses = [F.l1_loss(f, r.detach())
              for r_maps, f_maps in zip(real_fmaps, fake_fmaps)
              for r, f in zip(r_maps, f_maps)]
    return sum(losses)


# ---------------------------------------------------------------------------
# Mel-spectrogram reconstruction loss
# ---------------------------------------------------------------------------

class MelLoss(nn.Module):
    def __init__(
        self,
        sample_rate: int   = 24_000,
        n_fft: int         = 1024,
        hop_length: int    = 240,    # 10 ms at 24 kHz
        win_length: int    = 1024,
        n_mels: int        = 80,
        f_min: float       = 0.0,
        f_max: float       = 8000.0,
    ) -> None:
        super().__init__()
        self.mel_transform = torchaudio.transforms.MelSpectrogram(
            sample_rate=sample_rate,
            n_fft=n_fft,
            hop_length=hop_length,
            win_length=win_length,
            n_mels=n_mels,
            f_min=f_min,
            f_max=f_max,
        )

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """
        pred, target : (B, 1, T) waveforms
        """
        pred_mel   = self._safe_mel(pred.squeeze(1))
        target_mel = self._safe_mel(target.squeeze(1))
        return F.l1_loss(pred_mel, target_mel)

    def _safe_mel(self, wav: torch.Tensor) -> torch.Tensor:
        mel = self.mel_transform(wav)                  # (B, n_mels, T_mel)
        return torch.log(mel.clamp(min=1e-5))


# ---------------------------------------------------------------------------
# Multi-resolution STFT loss
# ---------------------------------------------------------------------------

class STFTLoss(nn.Module):
    def __init__(self, n_fft: int, hop: int, win: int) -> None:
        super().__init__()
        self.n_fft = n_fft
        self.hop   = hop
        self.win   = win

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        p = pred.squeeze(1)
        t = target.squeeze(1)
        p_mag = self._mag(p)
        t_mag = self._mag(t)
        sc  = F.l1_loss(p_mag, t_mag)
        mag = F.l1_loss(torch.log(p_mag + 1e-7), torch.log(t_mag + 1e-7))
        return sc + mag

    def _mag(self, wav: torch.Tensor) -> torch.Tensor:
        win = torch.hann_window(self.win, device=wav.device)
        spec = torch.stft(
            wav, self.n_fft, self.hop, self.win,
            win, return_complex=True,
        )
        return spec.abs()


class MultiResSTFTLoss(nn.Module):
    def __init__(
        self,
        fft_sizes:  List[int] = (512, 1024, 2048),
        hop_sizes:  List[int] = (60,  120,   240),
        win_sizes:  List[int] = (240, 600,  1200),
    ) -> None:
        super().__init__()
        self.losses = nn.ModuleList([
            STFTLoss(n, h, w)
            for n, h, w in zip(fft_sizes, hop_sizes, win_sizes)
        ])

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        return sum(loss(pred, target) for loss in self.losses) / len(self.losses)
