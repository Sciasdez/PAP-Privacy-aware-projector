"""
Speaker anonymizer for WHISPER-ANON.

Four modes:
  Pool-only (default, original behaviour):
    Select one speaker at random from the N_far most cosine-distant pool speakers.

  Blend-simple (blend_k > 1, blend_use_gmm=False):
    Randomly draw blend_k speakers from the N_far farthest pool speakers.
    Mix with Dirichlet(concentration) weights → interpolated pseudo-speaker.
    blend_k=1 reduces to pool-only. Inspired by T9 (Tan et al., VPC 2024).

  Blend-GMM (blend_k > 1, blend_use_gmm=True):
    True GMM-Blender adapted from T9 (Tan et al., VPC 2024).
    A GaussianMixture is fit on the pool embeddings once at init.
    Per utterance: find the blend_k GMM component means farthest from source,
    then pick the farthest pool speaker within each component and blend with
    Dirichlet(concentration) weights. Guarantees diversity across clusters.

  GAN + pool α-mix (second submission, Projector-Anon-GAN):
    s_pool = L2-norm(mean of K cosine-farthest pool speakers)
    s_gan  = fresh WGAN-GP sample (unit-norm, different per utterance)
    s_anon = L2-normalize(α * s_pool + (1 - α) * s_gan)

Activate blend-simple: blend_k > 1, blend_use_gmm=False (default).
Activate blend-GMM:    blend_k > 1, blend_use_gmm=True.
Activate GAN mode:     pass gan_ckpt and alpha < 1.0.
"""

from __future__ import annotations

import random
from pathlib import Path
from typing import Optional, Tuple

import torch
import torch.nn.functional as F


class SpeakerPool:
    """
    Manages the pool of pseudo-speaker embeddings.

    Pool file format (saved by data/build_speaker_pool.py):
        {
          "embeddings": Tensor (N_spk, 192),
          "speaker_ids": List[str],          # VoxCeleb speaker IDs
          "genders":     List[str],          # 'm' or 'f' per speaker (optional)
        }
    """

    def __init__(self, pool_path: str, device: str = "cuda") -> None:
        data = torch.load(pool_path, map_location="cpu", weights_only=False)
        self.embeddings: torch.Tensor = F.normalize(
            data["embeddings"].float(), dim=-1
        ).to(device)
        self.speaker_ids: list[str] = data["speaker_ids"]
        self.device = device

        genders = data.get("genders")
        if genders:
            self.genders: Optional[list[str]] = genders
            self.male_mask   = torch.tensor([g == "m" for g in genders], device=device)
            self.female_mask = torch.tensor([g == "f" for g in genders], device=device)
        else:
            self.genders = None
            self.male_mask = self.female_mask = None

    @property
    def size(self) -> int:
        return self.embeddings.shape[0]

    def get(self, idx: int) -> torch.Tensor:
        """Return the embedding for pool index idx — shape (192,)."""
        return self.embeddings[idx]


class SpeakerAnonymizer:
    """
    Speaker anonymizer supporting both pool-only and GAN+pool α-mix modes.

    Parameters
    ----------
    pool_path  : path to the prebuilt speaker pool .pt file
    n_far      : (pool-only mode) number of most-distant pool speakers to sample from
    K          : (GAN mode) number of farthest pool speakers to average into s_pool
    device     : torch device
    seed       : optional random seed for reproducible pseudo-speaker selection
    cross_gender : flip source gender in pool selection
    gan_ckpt   : path to WGAN-GP generator checkpoint (enables GAN mode if provided)
    alpha      : mixing weight; 1.0 = pure pool, 0.0 = pure synthetic

    Usage
    -----
    # Pool-only (original behaviour):
    anon = SpeakerAnonymizer("speaker_pool.pt", device="cuda")

    # GAN + pool α-mix:
    anon = SpeakerAnonymizer(
        "speaker_pool.pt", gan_ckpt="checkpoints/speaker_gan/generator.pt",
        alpha=0.5, K=10, device="cuda"
    )

    pseudo_emb, pool_idx = anon.anonymize(source_emb)
    # pseudo_emb: (1, 192) normalized
    """

    def __init__(
        self,
        pool_path: str,
        n_far: int = 200,
        K: int = 10,
        device: str = "cuda",
        seed: Optional[int] = None,
        cross_gender: bool = False,
        gan_ckpt: Optional[str] = None,
        alpha: float = 1.0,
        blend_k: int = 1,
        blend_concentration: float = 0.5,
        blend_use_gmm: bool = False,
        n_gmm_components: int = 32,
    ) -> None:
        self.pool                = SpeakerPool(pool_path, device=device)
        self.n_far               = min(n_far, self.pool.size)
        self.K                   = min(K, self.pool.size)
        self.device              = device
        self.cross_gender        = cross_gender
        self.alpha               = alpha
        self.blend_k             = min(blend_k, self.pool.size)
        self.blend_concentration = blend_concentration
        self.blend_use_gmm       = blend_use_gmm and blend_k > 1

        if cross_gender and self.pool.genders is None:
            print("[SpeakerAnonymizer] WARNING: --cross_gender requested but pool has "
                  "no gender labels — gender constraint disabled. Rebuild the pool.")
            self.cross_gender = False
        if seed is not None:
            random.seed(seed)

        # --- GMM fit (done once at init) ---
        self.gmm_means: Optional[torch.Tensor] = None
        self.pool_component_labels: Optional[torch.Tensor] = None
        if self.blend_use_gmm:
            from sklearn.mixture import GaussianMixture
            n_components = min(n_gmm_components, self.pool.size // 2)
            print(f"[SpeakerAnonymizer] Fitting GMM ({n_components} components) "
                  f"on {self.pool.size} pool speakers …", flush=True)
            embs_np = self.pool.embeddings.cpu().numpy()
            gmm = GaussianMixture(n_components=n_components, random_state=42,
                                  covariance_type="diag", max_iter=200)
            gmm.fit(embs_np)
            labels = gmm.predict(embs_np)
            self.pool_component_labels = torch.tensor(labels, device=device)
            # Normalize component means so cosine distance works correctly
            import numpy as np
            means = torch.tensor(gmm.means_, dtype=torch.float32, device=device)
            self.gmm_means = F.normalize(means, dim=-1)  # (n_components, 192)
            print(f"[SpeakerAnonymizer] GMM-Blender ready: K={blend_k}, "
                  f"concentration={blend_concentration}, "
                  f"n_components={n_components}")
        elif blend_k > 1:
            print(f"[SpeakerAnonymizer] Blend-simple mode: K={blend_k}, "
                  f"concentration={blend_concentration}, n_far={n_far}")

        # Load WGAN generator if requested
        self.generator = None
        if gan_ckpt is not None:
            from whisper_anon.speaker_gan import WGANGPTrainer
            self.generator = WGANGPTrainer.load_generator(gan_ckpt, device=device)
            print(f"[SpeakerAnonymizer] GAN mode: α={alpha}, K={K}, ckpt={gan_ckpt}")

    # ------------------------------------------------------------------
    @torch.no_grad()
    def anonymize(
        self,
        source_emb: torch.Tensor,
        source_gender: Optional[str] = None,
    ) -> Tuple[torch.Tensor, int]:
        """
        Produce a pseudo-speaker embedding for source_emb.

        Pool-only mode (gan_ckpt=None or alpha=1.0):
          Select one speaker at random from the N_far most-distant pool speakers.

        GAN+pool mode (gan_ckpt set, alpha < 1.0):
          s_pool = L2-norm(mean of K farthest pool speakers)
          s_gan  = fresh WGAN sample
          return L2-norm(α * s_pool + (1 - α) * s_gan)

        Returns
        -------
        pseudo_emb : (1, 192) normalized
        pool_idx   : int  (index of the single chosen/farthest speaker; -1 in GAN mode)
        """
        emb = source_emb.to(self.device).float()
        if emb.dim() == 1:
            emb = emb.unsqueeze(0)
        emb = F.normalize(emb, dim=-1)  # (1, 192)

        # Cosine similarity to all pool embeddings
        sims = (self.pool.embeddings @ emb.T).squeeze(1)  # (N_pool,)

        # Optionally mask to opposite-gender speakers only
        if self.cross_gender and source_gender is not None:
            opposite_mask = (
                self.pool.female_mask if source_gender == "m" else self.pool.male_mask
            )
            sims = sims.masked_fill(~opposite_mask, float("inf"))

        k = min(self.n_far, int((sims < float("inf")).sum().item()))
        _, far_indices = torch.topk(sims, k, largest=False)

        if self.blend_k > 1 and (self.generator is None or self.alpha >= 1.0):
            if self.blend_use_gmm and self.gmm_means is not None:
                # --- Blend-GMM mode (true GMM-Blender, T9-faithful) ---
                # Step 1: find blend_k component means farthest from source
                mean_sims = (self.gmm_means @ emb.T).squeeze(1)  # (n_components,)
                n_comp = self.gmm_means.shape[0]
                n_sel  = min(self.blend_k, n_comp)
                _, far_comp_idx = torch.topk(mean_sims, n_sel, largest=False)

                # Step 2: from each selected component pick the speaker farthest from source
                chosen_pool_indices = []
                for ci in far_comp_idx:
                    comp_mask = (self.pool_component_labels == ci)
                    if self.cross_gender and source_gender is not None:
                        opp = (self.pool.female_mask if source_gender == "m"
                               else self.pool.male_mask)
                        comp_mask = comp_mask & opp
                    if not comp_mask.any():
                        continue
                    masked_sims = sims.clone()
                    masked_sims[~comp_mask] = float("inf")
                    chosen_pool_indices.append(masked_sims.argmin().item())

                # Fallback: if too few components had speakers, pad from far_indices
                if len(chosen_pool_indices) < self.blend_k:
                    for idx in far_indices.tolist():
                        if idx not in chosen_pool_indices:
                            chosen_pool_indices.append(idx)
                        if len(chosen_pool_indices) == self.blend_k:
                            break

                chosen_t   = torch.tensor(chosen_pool_indices, device=self.device)
                chosen_embs = self.pool.embeddings[chosen_t]  # (blend_k, 192)
            else:
                # --- Blend-simple mode (random sample from farthest-N) ---
                perm = torch.randperm(k, device=self.device)[:self.blend_k]
                chosen_t    = far_indices[perm]
                chosen_embs = self.pool.embeddings[chosen_t]  # (blend_k, 192)

            # Dirichlet weights — concentration < 1 → sparse (corner-biased)
            concentration = torch.full(
                (chosen_embs.shape[0],), self.blend_concentration, device=self.device
            )
            weights    = torch.distributions.Dirichlet(concentration).sample()
            s_anon     = (weights.unsqueeze(1) * chosen_embs).sum(0)
            pseudo_emb = F.normalize(s_anon, dim=-1).unsqueeze(0)            # (1, 192)
            return pseudo_emb, chosen_t[0].item()

        if self.generator is None or self.alpha >= 1.0:
            # --- Pool-only mode (original behaviour) ---
            chosen = far_indices[random.randint(0, k - 1)].item()
            pseudo_emb = self.pool.get(chosen).unsqueeze(0)  # (1, 192)
            return pseudo_emb, chosen

        # --- GAN + pool α-mix mode ---
        # s_pool: average of K farthest speakers, renormalized
        k = min(self.K, int((sims < float("inf")).sum().item()))
        _, far_indices = torch.topk(sims, k, largest=False)
        chosen = far_indices[0].item()  # index of the single farthest (for logging)
        s_pool = self.pool.embeddings[far_indices].mean(dim=0)  # (192,)
        s_pool = F.normalize(s_pool, dim=-1)

        # s_gan: fresh per-utterance sample
        z = torch.randn(1, self.generator.z_dim, device=self.device)
        s_gan = self.generator(z).squeeze(0)  # (192,) unit-norm

        # α-mix and renormalize
        s_anon = self.alpha * s_pool + (1.0 - self.alpha) * s_gan
        pseudo_emb = F.normalize(s_anon, dim=-1).unsqueeze(0)  # (1, 192)
        return pseudo_emb, chosen

    # ------------------------------------------------------------------
    def anonymize_batch(
        self,
        source_embs: torch.Tensor,
        source_genders: Optional[list[str]] = None,
    ) -> torch.Tensor:
        """
        Anonymize a batch of speaker embeddings independently.

        Parameters
        ----------
        source_embs    : (B, 192)
        source_genders : optional list of 'm'/'f' per item in batch
        """
        results = []
        for i in range(source_embs.shape[0]):
            g = source_genders[i] if source_genders else None
            pseudo, _ = self.anonymize(source_embs[i], source_gender=g)
            results.append(pseudo)
        return torch.cat(results, dim=0)  # (B, 192)
