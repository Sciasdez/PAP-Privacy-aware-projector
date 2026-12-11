"""
UnitFrontEnd: discrete unit ids (mHuBERT-147 k-means, 50 fps) -> h (100 fps, hidden_dim).

Drop-in replacement for ContentUpsampler in the Unit-Anon architecture. A discrete
unit is an integer category that carries NO continuous timbre, so the HiFi-GAN
Generator is forced to take speaker identity from the AdaIN speaker embedding
(unlike the continuous MEUSLI Z path, where the vocoder reconstructs source timbre).

unit ids : (B, T) long at 50 fps
  -> nn.Embedding(num_units, embed_dim)            (B, T, embed_dim)
  -> ConvTranspose1d(embed_dim -> hidden_dim, k=4, s=2, p=1)  50 -> 100 fps
  -> LayerNorm
  -> h : (B, T*2, hidden_dim) at 100 fps    (then [h + F0] -> Generator, unchanged)
"""

from __future__ import annotations

import torch
import torch.nn as nn


class UnitFrontEnd(nn.Module):
    def __init__(
        self,
        num_units: int,
        embed_dim: int = 256,
        hidden_dim: int = 256,
    ) -> None:
        super().__init__()
        self.num_units = num_units
        self.embed = nn.Embedding(num_units, embed_dim)
        # 50 fps -> 100 fps (stride=2, kernel=4, padding=1 -> exact 2x), matches
        # ContentUpsampler(upsample_factor=2) so the Generator interface is unchanged.
        self.up = nn.ConvTranspose1d(embed_dim, hidden_dim, kernel_size=4, stride=2, padding=1)
        self.norm = nn.LayerNorm(hidden_dim)

    def forward(self, units: torch.Tensor) -> torch.Tensor:
        """
        units : (B, T) long unit ids at 50 fps
        returns h : (B, T*2, hidden_dim) at 100 fps
        """
        e = self.embed(units)            # (B, T, embed_dim)
        x = e.transpose(1, 2)            # (B, embed_dim, T)
        x = self.up(x)                   # (B, hidden_dim, T*2)
        x = x.transpose(1, 2)            # (B, T*2, hidden_dim)
        return self.norm(x)
