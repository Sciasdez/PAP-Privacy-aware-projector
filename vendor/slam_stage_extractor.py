from types import SimpleNamespace
from typing import Optional, Tuple

import torch
import whisper

from slam_llm.models.slam_model import setup_encoder, setup_encoder_projector


class SLAMStageExtractor(torch.nn.Module):
    """
    Standalone feature extractor for SAM privacy experiments.
    This does not modify SLAM training/inference codepaths.
    Currently robust for whisper encoders (including MEUSLI projector checkpoints).
    """

    def __init__(
        self,
        encoder_name: str,
        encoder_path: Optional[str],
        encoder_dim: int,
        llm_dim: int,
        encoder_projector: str,
        encoder_projector_ds_rate: int,
        ckpt_path: Optional[str] = None,
        mel_size: int = 80,
        device: str = "cpu",
    ) -> None:
        super().__init__()
        self.device = device
        self.encoder_name = encoder_name
        self.encoder_projector_name = encoder_projector
        self.mel_size = mel_size

        train_cfg = SimpleNamespace(enable_fsdp=False, enable_ddp=False, freeze_encoder=True)
        model_cfg = SimpleNamespace(
            encoder_name=encoder_name,
            encoder_path=encoder_path,
            encoder_dim=encoder_dim,
            llm_dim=llm_dim,
            encoder_projector=encoder_projector,
            encoder_projector_ds_rate=encoder_projector_ds_rate,
        )

        self.encoder = setup_encoder(train_cfg, model_cfg)
        self.projector = setup_encoder_projector(train_cfg, model_cfg)
        self.encoder.eval()
        if self.projector is not None:
            self.projector.eval()

        if ckpt_path:
            self._load_ckpt(ckpt_path)

        self.to(device)

    def _load_ckpt(self, ckpt_path: str) -> None:
        sd = torch.load(ckpt_path, map_location="cpu")
        if isinstance(sd, dict) and "model_state" in sd:
            sd = sd["model_state"]
        if not isinstance(sd, dict):
            return

        enc_sd = {k.replace("encoder.", "", 1): v for k, v in sd.items() if k.startswith("encoder.")}
        if len(enc_sd) > 0:
            self.encoder.load_state_dict(enc_sd, strict=False)

        if self.projector is not None:
            prj_sd = {
                k.replace("encoder_projector.", "", 1): v
                for k, v in sd.items()
                if k.startswith("encoder_projector.")
            }
            if len(prj_sd) > 0:
                self.projector.load_state_dict(prj_sd, strict=False)

    def _whisper_mel_batch(self, audio: torch.Tensor, audio_len: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        # audio: [B, L]
        mels = []
        mel_lens = []
        for i in range(audio.shape[0]):
            wav = audio[i, : int(audio_len[i].item())].detach().cpu().numpy()
            wav = whisper.pad_or_trim(wav)
            mel = whisper.log_mel_spectrogram(wav, n_mels=self.mel_size).permute(1, 0)  # [T, n_mels]
            mels.append(mel)
            mel_lens.append(mel.shape[0])

        max_t = max(mel_lens)
        mel_pad = []
        mask = []
        for mel, tlen in zip(mels, mel_lens):
            pad_t = max_t - mel.shape[0]
            if pad_t > 0:
                mel = torch.nn.functional.pad(mel, (0, 0, 0, pad_t))
            mel_pad.append(mel)
            m = torch.zeros(max_t, dtype=torch.bool)
            m[:tlen] = True
            mask.append(m)

        return torch.stack(mel_pad, dim=0), torch.stack(mask, dim=0)

    @torch.no_grad()
    def extract(self, audio: torch.Tensor, audio_len: torch.Tensor, stage: str = "projector") -> Tuple[torch.Tensor, torch.Tensor]:
        if self.encoder_name != "whisper":
            raise NotImplementedError(
                f"SLAMStageExtractor currently supports encoder_name='whisper' for stage extraction, got '{self.encoder_name}'."
            )

        mel, mel_mask = self._whisper_mel_batch(audio, audio_len)
        mel = mel.to(self.device)
        mel_mask = mel_mask.to(self.device)

        if stage == "input_mel":
            return mel, mel_mask

        enc = self.encoder.extract_variable_length_features(mel.permute(0, 2, 1))  # [B, T, D]
        if stage == "encoder":
            mask = torch.ones(enc.shape[:2], dtype=torch.bool, device=enc.device)
            return enc, mask

        if self.projector is None:
            raise ValueError("Projector is None but stage='projector' was requested.")

        if self.encoder_projector_name == "q-former":
            pmask = torch.ones(enc.shape[:2], dtype=torch.long, device=enc.device)
            proj = self.projector(enc, pmask)
        else:
            proj = self.projector(enc)

        mask = torch.ones(proj.shape[:2], dtype=torch.bool, device=proj.device)
        return proj, mask
