import json
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchaudio
from sklearn.metrics import accuracy_score, f1_score
from torch.utils.data import DataLoader, Dataset

IGNORE_LABEL = -100
DEFAULT_HEADS = ["gender", "age_group", "accent", "emotion", "speaker_id"]


@dataclass
class AttackConfig:
    eps: float = 0.1
    alpha: float = 0.01
    steps: int = 10
    lam: float = 1.0
    preserve_mode: str = "mean"
    relaxed_min_preserved: Optional[int] = None


class LabelEncoderDict:
    def __init__(self) -> None:
        self.encoders: Dict[str, Dict[str, int]] = {}

    def fit(self, df: pd.DataFrame, heads: List[str]) -> List[str]:
        active = []
        for head in heads:
            vals = [str(v) for v in df[head].dropna().tolist()] if head in df.columns else []
            uniq = sorted(set(vals))
            if len(uniq) == 0:
                continue
            self.encoders[head] = {v: i for i, v in enumerate(uniq)}
            active.append(head)
        return active

    def encode(self, head: str, value) -> int:
        if pd.isna(value) or head not in self.encoders:
            return IGNORE_LABEL
        return self.encoders[head].get(str(value), IGNORE_LABEL)

    def num_classes(self, head: str) -> int:
        return len(self.encoders[head])

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump({"encoders": self.encoders}, f, indent=2)


class AudioAttrDataset(Dataset):
    def __init__(
        self,
        df: pd.DataFrame,
        label_enc: LabelEncoderDict,
        heads: List[str],
        sample_rate: int = 16000,
        max_audio_seconds: float = 30.0,
    ) -> None:
        self.df = df.reset_index(drop=True)
        self.enc = label_enc
        self.heads = heads
        self.sample_rate = sample_rate
        self.max_audio_len = int(sample_rate * max_audio_seconds)

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        row = self.df.iloc[idx]
        path = str(row["audio_path"])
        wav, sr = torchaudio.load(path)
        if wav.shape[0] > 1:
            wav = wav.mean(dim=0, keepdim=True)
        wav = wav.squeeze(0)
        if sr != self.sample_rate:
            wav = torchaudio.functional.resample(wav, sr, self.sample_rate)
        wav = wav[: self.max_audio_len]

        out = {
            "audio": wav,
            "audio_len": torch.tensor(wav.shape[0], dtype=torch.long),
            "audio_path": path,
        }
        for h in self.heads:
            out[h] = torch.tensor(self.enc.encode(h, row.get(h, np.nan)), dtype=torch.long)
        return out


def collate_audio_attr(batch: List[Dict[str, torch.Tensor]]) -> Dict[str, torch.Tensor]:
    max_len = max(int(x["audio_len"].item()) for x in batch)
    wavs = []
    lens = []
    out: Dict[str, object] = {"audio_path": [x["audio_path"] for x in batch]}
    for x in batch:
        wav = x["audio"]
        pad = max_len - wav.shape[0]
        if pad > 0:
            wav = F.pad(wav, (0, pad))
        wavs.append(wav)
        lens.append(x["audio_len"])
    out["audio"] = torch.stack(wavs, dim=0)
    out["audio_len"] = torch.stack(lens, dim=0)

    heads = [k for k in batch[0].keys() if k not in {"audio", "audio_len", "audio_path"}]
    for h in heads:
        out[h] = torch.stack([x[h] for x in batch], dim=0)
    return out  # type: ignore[return-value]


class MaskedStatsPool(nn.Module):
    def __init__(self, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps

    def forward(self, x: torch.Tensor, mask: Optional[torch.Tensor]) -> torch.Tensor:
        # x: [B, T, D], mask: [B, T] bool
        if mask is None:
            mean = x.mean(dim=1)
            std = x.std(dim=1).clamp_min(self.eps)
            return torch.cat([mean, std], dim=-1)

        w = mask.float().unsqueeze(-1)
        denom = w.sum(dim=1).clamp_min(1.0)
        mean = (x * w).sum(dim=1) / denom
        var = ((x - mean.unsqueeze(1)) ** 2 * w).sum(dim=1) / denom
        std = torch.sqrt(var.clamp_min(self.eps))
        return torch.cat([mean, std], dim=-1)


class MultiHeadGatedAttnPool(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int = 256, num_heads: int = 4, dropout: float = 0.1) -> None:
        super().__init__()
        self.num_heads = num_heads
        self.heads = nn.ModuleList([
            nn.Sequential(
                nn.Linear(input_dim, hidden_dim),
                nn.Tanh(),
                nn.Dropout(dropout),
                nn.Linear(hidden_dim, 1),
            )
            for _ in range(num_heads)
        ])

    def forward(self, x: torch.Tensor, mask: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, torch.Tensor]:
        pooled = []
        attn_maps = []
        for head in self.heads:
            scores = head(x).squeeze(-1)
            if mask is not None:
                scores = scores.masked_fill(mask == 0, -1e9)
            weights = torch.softmax(scores, dim=-1)
            rep = torch.sum(x * weights.unsqueeze(-1), dim=1)
            pooled.append(rep)
            attn_maps.append(weights)
        return torch.cat(pooled, dim=-1), torch.stack(attn_maps, dim=1)


class MultiHeadProbe(nn.Module):
    def __init__(
        self,
        in_dim: int,
        head_dims: Dict[str, int],
        dropout: float = 0.2,
        probe_type: str = "linear",
        hidden_dim: Optional[int] = None,
        num_layers: int = 2,
    ) -> None:
        super().__init__()
        self.pool = MaskedStatsPool()
        self.heads = nn.ModuleDict()
        pooled_dim = 2 * in_dim
        hidden_dim = int(hidden_dim or in_dim)
        num_layers = max(int(num_layers), 1)
        if probe_type not in {"linear", "mlp", "attn_mlp"}:
            raise ValueError(f"Unsupported probe_type: {probe_type}")
        self.attn_pool: Optional[MultiHeadGatedAttnPool] = None
        if probe_type == "attn_mlp":
            attn_hidden = min(256, max(in_dim // 2, 64))
            attn_heads = 4
            self.attn_pool = MultiHeadGatedAttnPool(
                input_dim=in_dim,
                hidden_dim=attn_hidden,
                num_heads=attn_heads,
                dropout=dropout,
            )
            pooled_dim = in_dim * attn_heads

        for h, ncls in head_dims.items():
            if probe_type == "linear":
                self.heads[h] = nn.Sequential(
                    nn.Linear(pooled_dim, in_dim),
                    nn.ReLU(inplace=True),
                    nn.Dropout(dropout),
                    nn.Linear(in_dim, ncls),
                )
                continue

            layers = []
            current_dim = pooled_dim
            for _ in range(num_layers):
                layers.extend([
                    nn.Linear(current_dim, hidden_dim),
                    nn.LayerNorm(hidden_dim),
                    nn.GELU(),
                    nn.Dropout(dropout),
                ])
                current_dim = hidden_dim
            layers.append(nn.Linear(current_dim, ncls))
            self.heads[h] = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor, mask: Optional[torch.Tensor]) -> Dict[str, torch.Tensor]:
        if self.attn_pool is not None:
            z, _ = self.attn_pool(x, mask)
        else:
            z = self.pool(x, mask)
        return {h: m(z) for h, m in self.heads.items()}


class MultiTaskCriterion:
    def __init__(self, head_weights: Dict[str, float]) -> None:
        self.head_weights = head_weights

    def per_head_losses(self, outputs: Dict[str, torch.Tensor], labels: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        losses = {}
        for h, logits in outputs.items():
            if h not in labels:
                continue
            y = labels[h]
            valid = y != IGNORE_LABEL
            if valid.sum().item() == 0:
                continue
            losses[h] = F.cross_entropy(logits[valid], y[valid])
        return losses

    def total_loss(self, outputs: Dict[str, torch.Tensor], labels: Dict[str, torch.Tensor]) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        per = self.per_head_losses(outputs, labels)
        if len(per) == 0:
            loss = next(iter(outputs.values())).sum() * 0.0
        else:
            loss = sum(self.head_weights.get(h, 1.0) * l for h, l in per.items())
        return loss, per


def selective_composite_loss(
    per_head_losses: Dict[str, torch.Tensor],
    target_head: str,
    lam: float,
    preserve_mode: str,
) -> torch.Tensor:
    if target_head not in per_head_losses:
        raise ValueError(f"Target head '{target_head}' has no valid labels in batch.")
    target = per_head_losses[target_head]
    others = [v for k, v in per_head_losses.items() if k != target_head]
    if len(others) == 0:
        preserve = torch.tensor(0.0, device=target.device)
    elif preserve_mode == "sum":
        preserve = torch.stack(others).sum()
    else:
        preserve = torch.stack(others).mean()
    return target - lam * preserve


def fgsm_attack(
    model: MultiHeadProbe,
    feats: torch.Tensor,
    feat_mask: Optional[torch.Tensor],
    labels: Dict[str, torch.Tensor],
    criterion: MultiTaskCriterion,
    target_head: str,
    cfg: AttackConfig,
) -> torch.Tensor:
    x0 = feats.detach()
    x = x0.clone().detach().requires_grad_(True)
    outputs = model(x, feat_mask)
    per = criterion.per_head_losses(outputs, labels)
    loss = selective_composite_loss(per, target_head, cfg.lam, cfg.preserve_mode)
    model.zero_grad(set_to_none=True)
    loss.backward()
    adv = x + cfg.eps * x.grad.sign()
    adv = torch.max(torch.min(adv, x0 + cfg.eps), x0 - cfg.eps)
    return adv.detach()


def pgd_attack(
    model: MultiHeadProbe,
    feats: torch.Tensor,
    feat_mask: Optional[torch.Tensor],
    labels: Dict[str, torch.Tensor],
    criterion: MultiTaskCriterion,
    target_head: str,
    cfg: AttackConfig,
) -> torch.Tensor:
    x0 = feats.detach()
    x = x0.clone().detach()
    for _ in range(cfg.steps):
        x.requires_grad_(True)
        outputs = model(x, feat_mask)
        per = criterion.per_head_losses(outputs, labels)
        loss = selective_composite_loss(per, target_head, cfg.lam, cfg.preserve_mode)
        model.zero_grad(set_to_none=True)
        loss.backward()
        with torch.no_grad():
            x = x + cfg.alpha * x.grad.sign()
            delta = torch.clamp(x - x0, min=-cfg.eps, max=cfg.eps)
            x = x0 + delta
    return x.detach()


def compute_smsr_batch(
    clean_preds: Dict[str, torch.Tensor],
    adv_preds: Dict[str, torch.Tensor],
    target_head: str,
    heads: List[str],
    relaxed_min_preserved: Optional[int] = None,
) -> Tuple[int, int]:
    changed = adv_preds[target_head] != clean_preds[target_head]
    preserved = [(adv_preds[h] == clean_preds[h]).long() for h in heads if h != target_head]
    if len(preserved) == 0:
        pcount = torch.ones_like(changed, dtype=torch.long)
        required = 1
    else:
        pcount = torch.stack(preserved, dim=0).sum(dim=0)
        required = len(preserved)
    if relaxed_min_preserved is None:
        success = changed & (pcount == required)
    else:
        success = changed & (pcount >= relaxed_min_preserved)
    return int(success.sum().item()), int(success.numel())


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    if y_true.size == 0:
        return {"accuracy": float("nan"), "macro_f1": float("nan")}
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
    }


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
