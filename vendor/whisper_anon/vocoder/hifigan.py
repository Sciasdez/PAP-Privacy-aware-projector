"""
Modified HiFi-GAN for Projector-Anon.

Changes from original HiFi-GAN (Kong et al., NeurIPS 2020):
  1. Input is content features h (100 fps, hidden_dim=256) + F0 (100 fps)
     instead of mel-spectrogram.
  2. Speaker embedding injected via AdaIN (Adaptive Instance Normalization)
     into each residual block, giving global speaker conditioning.
  3. Upsample rates [5, 5, 4, 3] = 300×  (100 fps × 300 = 30000 → trim to 24000 Hz)
     Wait — let's target 24000 Hz:  100 × 240 = 24000.
     Rates: [6, 5, 4, 2] = 240×   (6×5×4×2 = 240)  ✓

Reference: https://arxiv.org/abs/2010.05646
"""

from __future__ import annotations

from typing import List, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils import weight_norm, remove_weight_norm


# ---------------------------------------------------------------------------
# AdaIN speaker conditioning
# ---------------------------------------------------------------------------

class AdaIN(nn.Module):
    """
    Adaptive Instance Normalization for speaker conditioning.

    Given a speaker embedding s (B, spk_dim), learns scale and shift
    parameters that are applied channel-wise to the feature map x (B, C, T).
    """

    def __init__(self, channels: int, spk_dim: int = 192) -> None:
        super().__init__()
        self.norm = nn.InstanceNorm1d(channels, affine=False)
        self.proj = nn.Linear(spk_dim, channels * 2)   # → (γ, β)

    def forward(self, x: torch.Tensor, spk: torch.Tensor) -> torch.Tensor:
        """
        x   : (B, C, T)
        spk : (B, spk_dim)
        """
        x = self.norm(x)                              # (B, C, T)
        gamma_beta = self.proj(spk)                   # (B, C*2)
        gamma, beta = gamma_beta.chunk(2, dim=-1)     # each (B, C)
        gamma = gamma.unsqueeze(-1)                   # (B, C, 1)
        beta  = beta.unsqueeze(-1)
        return gamma * x + beta


# ---------------------------------------------------------------------------
# Residual block with multi-receptive-field fusion and AdaIN conditioning
# ---------------------------------------------------------------------------

LRELU_SLOPE = 0.1


class ResBlock(nn.Module):
    """
    HiFi-GAN residual block with dilated convolutions and AdaIN.

    kernel_size : convolution kernel size (default 3)
    dilations   : list of dilation values for each sub-layer
    spk_dim     : speaker embedding dimension (for AdaIN)
    emo_dim     : emotion embedding dimension (0 = no emotion conditioning)
    """

    def __init__(
        self,
        channels: int,
        kernel_size: int = 3,
        dilations: List[int] = (1, 3, 5),
        spk_dim: int = 192,
        emo_dim: int = 0,
    ) -> None:
        super().__init__()
        self.convs1 = nn.ModuleList([
            weight_norm(nn.Conv1d(
                channels, channels, kernel_size, dilation=d,
                padding=self._get_padding(kernel_size, d),
            ))
            for d in dilations
        ])
        self.convs2 = nn.ModuleList([
            weight_norm(nn.Conv1d(
                channels, channels, kernel_size, dilation=1,
                padding=self._get_padding(kernel_size, 1),
            ))
            for _ in dilations
        ])
        self.adain = nn.ModuleList([
            AdaIN(channels, spk_dim) for _ in dilations
        ])
        self.emo_adain: Optional[nn.ModuleList] = None
        if emo_dim > 0:
            self.emo_adain = nn.ModuleList([
                AdaIN(channels, emo_dim) for _ in dilations
            ])

    @staticmethod
    def _get_padding(kernel_size: int, dilation: int) -> int:
        return (kernel_size * dilation - dilation) // 2

    def forward(
        self,
        x: torch.Tensor,
        spk: torch.Tensor,
        emo: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        for i, (c1, c2, ada) in enumerate(zip(self.convs1, self.convs2, self.adain)):
            xt = F.leaky_relu(x, LRELU_SLOPE)
            xt = c1(xt)
            xt = ada(xt, spk)          # speaker conditioning
            if self.emo_adain is not None and emo is not None:
                xt = self.emo_adain[i](xt, emo)   # emotion conditioning
            xt = F.leaky_relu(xt, LRELU_SLOPE)
            xt = c2(xt)
            x  = x + xt
        return x

    def remove_weight_norm(self) -> None:
        for c in self.convs1:
            remove_weight_norm(c)
        for c in self.convs2:
            remove_weight_norm(c)


# ---------------------------------------------------------------------------
# Generator
# ---------------------------------------------------------------------------

class Generator(nn.Module):
    """
    HiFi-GAN generator modified for content+speaker+F0 conditioning.

    Input
    -----
    h   : (B, T_h, in_channels)   content features at 100 fps
    spk : (B, spk_dim)            speaker embedding (anonymized)
    f0  : (B, T_h)                F0 in Hz (0 for unvoiced), at 100 fps

    Output
    ------
    wav : (B, 1, T_wav)   waveform at 24 000 Hz
          T_wav ≈ T_h × 240
    """

    def __init__(
        self,
        in_channels: int     = 257,    # hidden_dim(256) + f0(1)
        upsample_rates: List[int]      = (6, 5, 4, 2),
        upsample_kernel_sizes: List[int] = (12, 10, 8, 4),
        resblock_kernel_sizes: List[int] = (3, 7, 11),
        resblock_dilations: List[List[int]] = ((1, 3, 5), (1, 3, 5), (1, 3, 5)),
        base_channels: int   = 512,
        spk_dim: int         = 192,
        emo_dim: int         = 0,
    ) -> None:
        super().__init__()

        self.num_upsamples  = len(upsample_rates)
        self.num_resblocks  = len(resblock_kernel_sizes)
        self.emo_dim        = emo_dim

        # Pre-conv: project input to base_channels
        self.conv_pre = weight_norm(
            nn.Conv1d(in_channels, base_channels, kernel_size=7, padding=3)
        )

        # Upsampling stages
        self.ups = nn.ModuleList()
        ch = base_channels
        for i, (u, k) in enumerate(zip(upsample_rates, upsample_kernel_sizes)):
            ch_out = ch // 2
            self.ups.append(weight_norm(
                nn.ConvTranspose1d(ch, ch_out, k, stride=u,
                                   padding=(k - u) // 2)
            ))
            ch = ch_out

        # Residual blocks (one set per upsample stage)
        self.resblocks = nn.ModuleList()
        ch = base_channels
        for i in range(self.num_upsamples):
            ch //= 2
            for k, d in zip(resblock_kernel_sizes, resblock_dilations):
                self.resblocks.append(ResBlock(ch, k, d, spk_dim=spk_dim, emo_dim=emo_dim))

        # Post-conv → waveform
        self.conv_post = weight_norm(
            nn.Conv1d(ch, 1, kernel_size=7, padding=3)
        )

    def forward(
        self,
        h: torch.Tensor,
        spk: torch.Tensor,
        f0: Optional[torch.Tensor] = None,
        emo: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        h   : (B, T_h, hidden_dim)
        spk : (B, spk_dim)
        f0  : (B, T_h) or None
        emo : (B, emo_dim) or None  — emotion embedding (preserved, not anonymized)
        """
        B, T_h, C = h.shape

        # Concatenate F0 as an extra channel
        if f0 is None:
            f0 = torch.zeros(B, T_h, device=h.device)
        # Align lengths: trim to the shorter of h and f0
        T_min = min(T_h, f0.shape[1])
        h   = h[:, :T_min, :]
        f0  = f0[:, :T_min]
        f0_norm = (f0 / 500.0).unsqueeze(-1)   # rough normalization, (B, T_min, 1)
        x = torch.cat([h, f0_norm], dim=-1)    # (B, T_min, C+1)
        x = x.transpose(1, 2)                  # (B, C+1, T_h)

        x = self.conv_pre(x)

        block_idx = 0
        for i, up in enumerate(self.ups):
            x = F.leaky_relu(x, LRELU_SLOPE)
            x = up(x)
            # Multi-receptive-field fusion
            xs = None
            for _ in range(self.num_resblocks):
                xr = self.resblocks[block_idx](x, spk, emo=emo)
                xs = xr if xs is None else xs + xr
                block_idx += 1
            x = xs / self.num_resblocks

        x = F.leaky_relu(x, LRELU_SLOPE)
        x = self.conv_post(x)
        x = torch.tanh(x)
        return x   # (B, 1, T_wav)

    def remove_weight_norm(self) -> None:
        remove_weight_norm(self.conv_pre)
        for up in self.ups:
            remove_weight_norm(up)
        for rb in self.resblocks:
            rb.remove_weight_norm()
        remove_weight_norm(self.conv_post)


# ---------------------------------------------------------------------------
# Discriminators (multi-period + multi-scale, standard HiFi-GAN)
# ---------------------------------------------------------------------------

class PeriodDiscriminator(nn.Module):
    def __init__(self, period: int) -> None:
        super().__init__()
        self.period = period
        ch = 32
        self.convs = nn.ModuleList()
        in_ch = 1
        for i in range(4):
            out_ch = min(ch * (2 ** i), 512)
            self.convs.append(weight_norm(nn.Conv2d(
                in_ch, out_ch, (5, 1), stride=(3, 1), padding=(2, 0)
            )))
            in_ch = out_ch
        self.convs.append(weight_norm(nn.Conv2d(in_ch, 1024, (5, 1), padding=(2, 0))))
        self.conv_post = weight_norm(nn.Conv2d(1024, 1, (3, 1), padding=(1, 0)))

    def forward(self, wav: torch.Tensor):
        # wav: (B, 1, T)
        B, C, T = wav.shape
        # Pad to multiple of period
        if T % self.period != 0:
            pad = self.period - T % self.period
            wav = F.pad(wav, (0, pad), "reflect")
            T   = T + pad
        wav = wav.view(B, C, T // self.period, self.period)

        fmaps = []
        x = wav
        for conv in self.convs:
            x = F.leaky_relu(conv(x), LRELU_SLOPE)
            fmaps.append(x)
        x = self.conv_post(x)
        fmaps.append(x)
        return x.flatten(1, -1), fmaps


class MultiPeriodDiscriminator(nn.Module):
    def __init__(self, periods=(2, 3, 5, 7, 11)) -> None:
        super().__init__()
        self.discriminators = nn.ModuleList(
            [PeriodDiscriminator(p) for p in periods]
        )

    def forward(self, real, fake):
        r_outs, f_outs, r_fmaps, f_fmaps = [], [], [], []
        for d in self.discriminators:
            r, rf = d(real)
            f, ff = d(fake)
            r_outs.append(r);  f_outs.append(f)
            r_fmaps.append(rf); f_fmaps.append(ff)
        return r_outs, f_outs, r_fmaps, f_fmaps


class ScaleDiscriminator(nn.Module):
    def __init__(self, norm_fn=weight_norm) -> None:
        super().__init__()
        self.convs = nn.ModuleList([
            norm_fn(nn.Conv1d(1,   128,  15, stride=1,  padding=7)),
            norm_fn(nn.Conv1d(128, 128,  41, stride=2,  padding=20, groups=4)),
            norm_fn(nn.Conv1d(128, 256,  41, stride=2,  padding=20, groups=16)),
            norm_fn(nn.Conv1d(256, 512,  41, stride=4,  padding=20, groups=16)),
            norm_fn(nn.Conv1d(512, 1024, 41, stride=4,  padding=20, groups=16)),
            norm_fn(nn.Conv1d(1024,1024, 41, stride=1,  padding=20, groups=16)),
            norm_fn(nn.Conv1d(1024,1024,  5, stride=1,  padding=2)),
        ])
        self.conv_post = norm_fn(nn.Conv1d(1024, 1, 3, stride=1, padding=1))

    def forward(self, wav):
        fmaps = []
        x = wav
        for conv in self.convs:
            x = F.leaky_relu(conv(x), LRELU_SLOPE)
            fmaps.append(x)
        x = self.conv_post(x)
        fmaps.append(x)
        return x.flatten(1, -1), fmaps


class MultiScaleDiscriminator(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.discriminators = nn.ModuleList([
            ScaleDiscriminator(),
            ScaleDiscriminator(norm_fn=nn.utils.spectral_norm),
            ScaleDiscriminator(norm_fn=nn.utils.spectral_norm),
        ])
        self.pools = nn.ModuleList([
            nn.AvgPool1d(4, 2, padding=2),
            nn.AvgPool1d(4, 2, padding=2),
        ])

    def forward(self, real, fake):
        r_outs, f_outs, r_fmaps, f_fmaps = [], [], [], []
        for i, d in enumerate(self.discriminators):
            r_in = real if i == 0 else self.pools[i - 1](r_in)  # type: ignore
            f_in = fake if i == 0 else self.pools[i - 1](f_in)  # type: ignore
            r, rf = d(r_in)
            f, ff = d(f_in)
            r_outs.append(r);  f_outs.append(f)
            r_fmaps.append(rf); f_fmaps.append(ff)
        return r_outs, f_outs, r_fmaps, f_fmaps
