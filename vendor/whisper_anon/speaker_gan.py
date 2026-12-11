"""
WGAN-GP speaker embedding generator for Projector-Anon-GAN.

Architecture:
  SpeakerGenerator  z (128) → s_anon (192, unit-norm)
  SpeakerCritic     s (192) → scalar Wasserstein score

Training:
  WGANGPTrainer wraps both networks and exposes .train_step() and .save()
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# Network definitions
# ---------------------------------------------------------------------------

class SpeakerGenerator(nn.Module):
    """Maps Gaussian noise → unit-norm 192-dim ECAPA-shaped speaker embedding."""

    def __init__(self, z_dim: int = 128, emb_dim: int = 192, hidden: int = 256) -> None:
        super().__init__()
        self.z_dim = z_dim
        self.emb_dim = emb_dim
        self.net = nn.Sequential(
            nn.Linear(z_dim, hidden),
            nn.LeakyReLU(0.2),
            nn.Linear(hidden, hidden),
            nn.LeakyReLU(0.2),
            nn.Linear(hidden, emb_dim),
        )

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        """z: (B, z_dim) → (B, emb_dim) unit-norm"""
        x = self.net(z)
        return F.normalize(x, dim=-1)

    @torch.no_grad()
    def sample(self, n: int, device: str = "cpu") -> torch.Tensor:
        """Draw n fresh samples, shape (n, emb_dim)."""
        z = torch.randn(n, self.z_dim, device=device)
        return self(z)


class SpeakerCritic(nn.Module):
    """Wasserstein discriminator — no sigmoid, outputs unbounded scalar."""

    def __init__(self, emb_dim: int = 192, hidden: int = 256) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(emb_dim, hidden),
            nn.LeakyReLU(0.2),
            nn.Linear(hidden, hidden),
            nn.LeakyReLU(0.2),
            nn.Linear(hidden, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (B, emb_dim) → (B, 1)"""
        return self.net(x)


# ---------------------------------------------------------------------------
# Gradient penalty
# ---------------------------------------------------------------------------

def _gradient_penalty(
    critic: SpeakerCritic,
    real: torch.Tensor,
    fake: torch.Tensor,
    lambda_gp: float = 10.0,
) -> torch.Tensor:
    """WGAN-GP gradient penalty (Gulrajani et al., 2017)."""
    B = real.shape[0]
    device = real.device
    eps = torch.rand(B, 1, device=device)
    interp = (eps * real + (1.0 - eps) * fake).requires_grad_(True)
    score = critic(interp)
    grad = torch.autograd.grad(
        outputs=score,
        inputs=interp,
        grad_outputs=torch.ones_like(score),
        create_graph=True,
        retain_graph=True,
    )[0]
    gp = ((grad.norm(dim=-1) - 1.0) ** 2).mean()
    return lambda_gp * gp


# ---------------------------------------------------------------------------
# Trainer
# ---------------------------------------------------------------------------

class WGANGPTrainer:
    """
    Encapsulates WGAN-GP training on a fixed tensor of real embeddings.

    Parameters
    ----------
    embeddings  : (N, 192) float32, L2-normalized real ECAPA embeddings
    device      : training device
    z_dim       : generator latent dimension
    hidden      : hidden width for both networks
    lr          : learning rate (Adam)
    betas       : Adam betas
    lambda_gp   : gradient penalty coefficient
    n_critic    : critic updates per generator update
    """

    def __init__(
        self,
        embeddings: torch.Tensor,
        device: str = "cuda",
        z_dim: int = 128,
        hidden: int = 256,
        lr: float = 1e-4,
        betas: tuple = (0.0, 0.9),
        lambda_gp: float = 10.0,
        n_critic: int = 5,
    ) -> None:
        self.device = device
        self.data = F.normalize(embeddings.float(), dim=-1).to(device)
        self.N = self.data.shape[0]
        self.lambda_gp = lambda_gp
        self.n_critic = n_critic

        self.gen = SpeakerGenerator(z_dim=z_dim, emb_dim=self.data.shape[1], hidden=hidden).to(device)
        self.crit = SpeakerCritic(emb_dim=self.data.shape[1], hidden=hidden).to(device)

        self.opt_g = torch.optim.Adam(self.gen.parameters(), lr=lr, betas=betas)
        self.opt_c = torch.optim.Adam(self.crit.parameters(), lr=lr, betas=betas)

        self._step = 0

    # ------------------------------------------------------------------
    def _sample_real(self, B: int) -> torch.Tensor:
        idx = torch.randint(0, self.N, (B,), device=self.device)
        return self.data[idx]

    # ------------------------------------------------------------------
    def train_steps(self, n_gen_steps: int, batch_size: int = 256) -> dict:
        """
        Run n_gen_steps generator updates (each with n_critic critic updates).
        Returns dict with last-step losses for logging.
        """
        losses: dict = {}
        for _ in range(n_gen_steps):
            # --- Critic ---
            c_losses = []
            for _ in range(self.n_critic):
                real = self._sample_real(batch_size)
                z = torch.randn(batch_size, self.gen.z_dim, device=self.device)
                fake = self.gen(z).detach()

                c_real = self.crit(real).mean()
                c_fake = self.crit(fake).mean()
                gp     = _gradient_penalty(self.crit, real, fake, self.lambda_gp)
                c_loss = c_fake - c_real + gp

                self.opt_c.zero_grad()
                c_loss.backward()
                self.opt_c.step()
                c_losses.append(c_loss.item())

            # --- Generator ---
            z = torch.randn(batch_size, self.gen.z_dim, device=self.device)
            fake = self.gen(z)
            g_loss = -self.crit(fake).mean()

            self.opt_g.zero_grad()
            g_loss.backward()
            self.opt_g.step()

            self._step += 1
            losses = {
                "step":   self._step,
                "c_loss": sum(c_losses) / len(c_losses),
                "g_loss": g_loss.item(),
            }

        return losses

    # ------------------------------------------------------------------
    def save(self, path: str) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        torch.save({
            "generator":  self.gen.state_dict(),
            "critic":     self.crit.state_dict(),
            "step":       self._step,
            "z_dim":      self.gen.z_dim,
            "emb_dim":    self.gen.emb_dim,
            "hidden":     self.crit.net[0].out_features,
        }, path)
        print(f"[WGANGPTrainer] Saved → {path}")

    # ------------------------------------------------------------------
    @classmethod
    def load_generator(cls, ckpt_path: str, device: str = "cpu") -> SpeakerGenerator:
        """Load only the generator from a saved checkpoint."""
        state = torch.load(ckpt_path, map_location=device, weights_only=True)
        gen = SpeakerGenerator(
            z_dim=state["z_dim"],
            emb_dim=state["emb_dim"],
            hidden=state["hidden"],
        )
        gen.load_state_dict(state["generator"])
        gen.eval()
        return gen.to(device)
