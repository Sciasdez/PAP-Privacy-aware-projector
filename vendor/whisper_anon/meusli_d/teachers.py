"""
Frozen teacher models for MEUSLI-D cache building.

These run only during `scripts/build_meusli_d_cache.py` and are never
loaded during training (pre-cached features are used instead).

Teachers:
  WhisperEncoderTeacher  — Whisper-large-v3-turbo encoder → E (T, 1280) at 50fps
  WavLMSemanticTeacher   — WavLM-Large layer 9 → AvgPool5 → (T//5, 1024) at 10fps
  MHubertSemanticTeacher — mHuBERT-147 layer 9 → AvgPool5 → (T//5, 768) at 10fps
"""

from __future__ import annotations

import torch
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _avgpool5(feats: torch.Tensor) -> torch.Tensor:
    """(T, D) at 50fps → (T//5, D) at 10fps via non-overlapping average pool."""
    T, D = feats.shape
    T5 = (T // 5) * 5
    return feats[:T5].view(T5 // 5, 5, D).mean(dim=1)


# ---------------------------------------------------------------------------
# Whisper encoder (re-uses existing ContentFeatureExtractor)
# ---------------------------------------------------------------------------

class WhisperEncoderTeacher:
    """Extracts Whisper encoder output E for caching."""

    def __init__(self, device: str = "cuda") -> None:
        self.device = device
        from whisper_anon.feature_extraction import ContentFeatureExtractor
        self._ext = ContentFeatureExtractor(device=device, freeze=True)

    @torch.no_grad()
    def extract(self, wav16: torch.Tensor) -> torch.Tensor:
        """wav16: (1, L) 16 kHz → E: (T, 1280) at 50fps"""
        return self._ext.extract_E(wav16.to(self.device)).squeeze(0).cpu()


# ---------------------------------------------------------------------------
# WavLM-Large (Track 1 semantic teacher)
# ---------------------------------------------------------------------------

class WavLMSemanticTeacher:
    """WavLM-Large layer-9 features, avg-pooled 5× → 10fps."""

    LAYER = 9

    def __init__(self, device: str = "cuda") -> None:
        self.device = device
        from transformers import WavLMModel
        self._model = WavLMModel.from_pretrained("microsoft/wavlm-large")
        self._model.eval().to(device)
        for p in self._model.parameters():
            p.requires_grad_(False)
        self.dim = 1024
        print(f"[WavLMSemanticTeacher] Loaded (dim={self.dim})")

    @torch.no_grad()
    def extract(self, wav16: torch.Tensor) -> torch.Tensor:
        """wav16: (1, L) 16 kHz → (T//5, 1024) at 10fps"""
        wav = wav16.squeeze(0).to(self.device)
        out = self._model(wav.unsqueeze(0), output_hidden_states=True)
        # hidden_states[0] = embedding layer; hidden_states[1..] = transformer layers
        feats = out.hidden_states[self.LAYER + 1].squeeze(0)  # (T, 1024) at 50fps
        return _avgpool5(feats).cpu()                          # (T//5, 1024) at 10fps


# ---------------------------------------------------------------------------
# mHuBERT-147 (multilingual semantic teacher)
# ---------------------------------------------------------------------------

class MHubertSemanticTeacher:
    """mHuBERT-147 layer-9 features, avg-pooled 5× → 10fps."""

    LAYER = 9

    def __init__(self, device: str = "cuda") -> None:
        self.device = device
        from transformers import AutoModel, AutoFeatureExtractor
        self._feat_ext = AutoFeatureExtractor.from_pretrained("utter-project/mHuBERT-147")
        self._model    = AutoModel.from_pretrained("utter-project/mHuBERT-147")
        self._model.eval().to(device)
        for p in self._model.parameters():
            p.requires_grad_(False)
        # mHuBERT-147 is a base-size wav2vec2; hidden dim is 768
        self.dim = self._model.config.hidden_size
        print(f"[MHubertSemanticTeacher] Loaded (dim={self.dim})")

    @torch.no_grad()
    def extract(self, wav16: torch.Tensor) -> torch.Tensor:
        """wav16: (1, L) 16 kHz → (T//5, dim) at 10fps"""
        wav_np = wav16.squeeze(0).cpu().numpy()
        inputs = self._feat_ext(
            wav_np, sampling_rate=16_000, return_tensors="pt", padding=False
        )
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        out = self._model(**inputs, output_hidden_states=True)
        # hidden_states[0] = CNN projection; hidden_states[1..] = transformer layers
        feats = out.hidden_states[self.LAYER + 1].squeeze(0)  # (T, dim) at 50fps
        return _avgpool5(feats).cpu()                          # (T//5, dim)


# ---------------------------------------------------------------------------
# Factory
# ---------------------------------------------------------------------------

def load_semantic_teacher(name: str, device: str = "cuda"):
    """
    Load semantic teacher by short name.
      'wavlm'  → WavLM-Large (Track 1, English, 1024-dim)
      'mhubert' → mHuBERT-147 (multilingual, 768-dim)
    """
    if name == "wavlm":
        return WavLMSemanticTeacher(device=device)
    elif name == "mhubert":
        return MHubertSemanticTeacher(device=device)
    else:
        raise ValueError(f"Unknown semantic teacher '{name}'. Choose wavlm or mhubert.")
