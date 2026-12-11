"""
Content upsampler: Z (10 fps, 2048-dim) → h (100 fps, hidden_dim).

The MEUSLI projector produces Z at 10 fps (rate-5 downsampling of Whisper's
50-fps encoder output).  The HiFi-GAN vocoder needs at least 50-100 fps
input to generate high-quality audio.  This module learns to upsample Z
back to 100 fps with a small two-stage ConvTranspose1d network, while also
projecting from 2048 → hidden_dim (default 256).

Architecture
------------
Z : (B, T'', 2048) at 10 fps
  → ConvTranspose1d(2048 → 1024, kernel=10, stride=5)  → 50 fps
  → GELU
  → ConvTranspose1d(1024 → hidden_dim, kernel=4, stride=2)  → 100 fps
  → LayerNorm
  → h : (B, T_h, hidden_dim) at 100 fps

This is trained jointly with the HiFi-GAN generator and discriminators.
"""

from __future__ import annotations

import torch
import torch.nn as nn


class ContentUpsampler(nn.Module):
    """
    Upsamples content features to 100 fps.

    Parameters
    ----------
    in_dim          : input feature dimension
    hidden_dim      : output dimension fed into HiFi-GAN (default 256)
    upsample_factor : total upsampling factor — 10 for Z (10→100 fps),
                      2 for E (50→100 fps)
    """

    def __init__(
        self,
        in_dim: int = 2048,
        hidden_dim: int = 256,
        upsample_factor: int = 10,
    ) -> None:
        super().__init__()
        self.upsample_factor = upsample_factor

        if upsample_factor == 10:
            mid_dim = max(hidden_dim * 4, 512)
            # 10 fps → 50 fps  (stride=5, kernel=9, padding=2 → exact 5×)
            self.up1  = nn.ConvTranspose1d(in_dim,   mid_dim,    kernel_size=9, stride=5, padding=2)
            self.act1 = nn.GELU()
            # 50 fps → 100 fps (stride=2, kernel=4, padding=1 → exact 2×)
            self.up2  = nn.ConvTranspose1d(mid_dim,  hidden_dim, kernel_size=4, stride=2, padding=1)
        elif upsample_factor == 2:
            # 50 fps → 100 fps in one step (stride=2, kernel=4, padding=1 → exact 2×)
            self.up1  = None
            self.act1 = None
            self.up2  = nn.ConvTranspose1d(in_dim, hidden_dim, kernel_size=4, stride=2, padding=1)
        else:
            raise ValueError(f"upsample_factor must be 2 or 10, got {upsample_factor}")

        self.norm = nn.LayerNorm(hidden_dim)

    def forward(self, Z: torch.Tensor) -> torch.Tensor:
        """
        Parameters
        ----------
        Z : (B, T_in, in_dim)  content features

        Returns
        -------
        h : (B, T_in * upsample_factor, hidden_dim)  upsampled to 100 fps
        """
        x = Z.transpose(1, 2)              # (B, in_dim, T_in)
        if self.upsample_factor == 10:
            x = self.act1(self.up1(x))     # (B, mid_dim, T_in*5)
        x = self.up2(x)                    # (B, hidden_dim, T_in*upsample_factor)
        x = x.transpose(1, 2)
        return self.norm(x)
