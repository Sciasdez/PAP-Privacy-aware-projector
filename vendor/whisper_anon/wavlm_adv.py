"""Differentiable WavLM-ECAPA speaker encoder for adversarial vocoder training.

The VPC 2026 ranking attacker is a WavLM-Large(24-layer) -> ECAPA_TDNN_test
speaker verifier (evaluation/privacy/asv/). The previous adversarial fine-tune
(Phase 10 / B2) minimised cosine to a *speechbrain ECAPA* embedding, which the
semi-informed WavLM attacker simply re-adapts around. This wraps the eval's OWN
loaded WavLM + ECAPA modules and exposes a gradient-keeping waveform->embedding
forward, so the generator can be pushed away from the source in the *actual
attacker's* feature space.

Weights are frozen (eval mode, requires_grad=False); gradients still flow back to
the input waveform.
"""
from pathlib import Path
import torch
import torch.nn.functional as F

# The eval toolkit must be importable (PYTHONPATH includes vpc2026_eval).
from evaluation.privacy.asv.speechbrain_vectors import SpeechBrainVectors


class WavLMECAPAAdv:
    def __init__(self, model_path: str, device: str = "cuda:0"):
        self.device = device
        # Reuse the eval's exact construction + weights (ecapa_ssl == WavLM+ECAPA).
        self.sb = SpeechBrainVectors(vec_type="ecapa_ssl", device=device,
                                     model_path=Path(model_path))
        self.wavlm = self.sb.wavlm_.model
        self.ecapa = self.sb.extractor
        self.fbank = self.sb.fbank_computer
        self.normalizer = self.sb.normalizer
        self.cfg = self.sb.wavlm_.cfg
        for m in (self.wavlm, self.ecapa, self.fbank, self.normalizer):
            m.eval()
            for p in m.parameters():
                p.requires_grad_(False)

    @torch.no_grad()
    def _noop(self):
        pass

    def embed(self, wav16: torch.Tensor) -> torch.Tensor:
        """wav16: (B, T) waveform at 16 kHz. Returns L2-normalised (B, D) embeddings,
        differentiable w.r.t. wav16."""
        if wav16.dim() == 1:
            wav16 = wav16.unsqueeze(0)
        wav16 = wav16.to(self.device)

        # WavLM branch gets per-sample layer-normalised audio (matches _load_audio's
        # F.layer_norm(audio, audio.shape)); the fbank branch uses RAW audio (matches
        # extract_vector_batch, which feeds untouched wavs to the Fbank computer).
        wl_in = (F.layer_norm(wav16, (wav16.shape[-1],))
                 if getattr(self.cfg, "normalize", False) else wav16)

        # WavLM 24-layer features (NO no_grad -> gradients flow to the waveform).
        final_features, _ = self.wavlm.extract_features(
            wl_in, output_layer=self.wavlm.cfg.encoder_layers,
            ret_layer_results=True)
        layer_reps = [x for x, _ in final_features[1][1:]]
        layer_reps = torch.stack(layer_reps, dim=0).permute(2, 0, 1, 3)  # (B, L, T', 1024)

        # Fbank branch (RAW audio -> speechbrain Fbank + sentence normalisation).
        wav_lens = torch.ones(wav16.shape[0], device=self.device)
        fbank = self.fbank(wav16)
        fbank = self.normalizer(fbank, wav_lens)

        vec = self.ecapa(fbank, layer_reps)     # (B, 1, D)
        if vec.dim() == 3:
            vec = vec.squeeze(1)                 # (B, D)  <- correct path, not the size-1-normalize bug
        elif vec.dim() == 1:
            vec = vec.unsqueeze(0)
        return F.normalize(vec, dim=-1)
