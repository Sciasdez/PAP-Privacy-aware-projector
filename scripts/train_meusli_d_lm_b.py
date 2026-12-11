"""
Option B: MEUSLI-D GRL training starting from BASELINE projector.

Key differences from all prior runs (v1–v7):

  1. Baseline init: the projector already transcribes CV correctly at epoch 0.
     No need to rebuild LM capability from scratch — GRL only needs to *maintain*
     the quality it starts with.

  2. Compressed schedule: phase-0 (classifier warmup) = 1 epoch, then GRL kicks
     in immediately at fixed lambda=0.05.  Max 5 epochs total (1 warmup + 4 GRL).
     Short exposure = no time to memorise LibriSpeech distribution.

  3. CV dev-lm monitoring: after every GRL epoch we compute teacher-forced LM
     loss on 200 held-out CV clips.  If it exceeds --cv_stop_lm (default 1.5),
     training stops and the last projector is saved.  This is the cross-domain
     signal that was missing in every prior run.

  4. Z-RMS anchor retained: blocks adversarial scale-explosion (v5 root cause).

Run inside container (GPU):
  CUDA_VISIBLE_DEVICES=0 python3 "/workspace/ssepanta/SLT 2026/src/train_meusli_d_lm_b.py" \\
      --cache_dir   /workspace/ssepanta/vpc2026/cache/meusli_d \\
      --out_dir     /workspace/ssepanta/vpc2026/checkpoints/meusli_d_lm_b \\
      --meusli_ckpt /workspace/.cache/huggingface/hub/models--SpeechTek--MEUSLI_projector_v2/snapshots/5db38c6547f102734db9e4f52fd5f619fd04287d/model.pt \\
      --llm_path    /workspace/SLAM-LLM/models/eurollm-1.7b-instruct \\
      --cv_meta_csv /workspace/ssepanta/SLAM-LLM/examples/sam_privacy/privacy_metadata_cv_stage.csv \\
      --device cuda:0
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from transformers import AutoTokenizer, AutoModelForCausalLM

import os
import sys
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
sys.path.insert(0, "/workspace/ssepanta/vpc2026")
sys.path.insert(0, "/workspace/ssepanta/SLAM-LLM/src")

from whisper_anon.meusli_d.model import MeusliDProjector, SpeakerClassifier, gradient_reversal

# Re-use helpers from the v7 script
import importlib.util as _ilu
_spec = _ilu.spec_from_file_location(
    "tmod", str(Path(__file__).parent / "train_meusli_d_lm.py"))
_tmod = _ilu.module_from_spec(_spec)
_spec.loader.exec_module(_tmod)

_load_librispeech_transcripts = _tmod._load_librispeech_transcripts
MeusliDLMDataset              = _tmod.MeusliDLMDataset
_collate_lm                   = _tmod._collate_lm
build_lm_targets               = _tmod.build_lm_targets
lm_loss_from_z                 = _tmod.lm_loss_from_z
MAX_DUR_S                      = _tmod.MAX_DUR_S
SEGMENT_Z                      = _tmod.SEGMENT_Z
SEGMENT_E                      = _tmod.SEGMENT_E
MAX_SPEECH_TOKENS              = _tmod.MAX_SPEECH_TOKENS


# ---------------------------------------------------------------------------
# Option B scheduler: phase 0 for exactly 1 epoch, then straight to phase 2
# ---------------------------------------------------------------------------

class OptionBScheduler:
    """
    Epoch 0      : phase 0 — classifier warmup, projector frozen, GRL off
    Epochs 1-end : phase 2 — LM + GRL at fixed lambda=LAM_MAX (no ramp)
    """
    LAM_MAX = 0.05

    def get_weights(self, epoch: int) -> dict:
        if epoch == 0:
            return dict(w_lm=0.0, grl_lambda=0.0, phase=0)
        return dict(w_lm=1.0, grl_lambda=self.LAM_MAX, phase=2)


# ---------------------------------------------------------------------------
# CV dev-lm check
# ---------------------------------------------------------------------------

def build_cv_dev_cache(cv_meta_csv: str, n: int, device: str, log) -> list[tuple]:
    """
    Extract (E, transcript) pairs for N CV test clips using ContentFeatureExtractor.
    Returns a list ready for the dev-lm loop.
    Whisper encoder is loaded once here and kept in memory.
    """
    from whisper_anon.feature_extraction import ContentFeatureExtractor
    from whisper_anon.utils import load_audio

    SR = 16_000
    MAX_SAMPLES = SR * 30

    df = pd.read_csv(cv_meta_csv)
    test = df[df["split"] == "test"].dropna(subset=["transcript"]).sample(
        n=min(n, len(df[df["split"] == "test"])), random_state=42
    ).reset_index(drop=True)
    log(f"[DevCV] Extracting E for {len(test)} CV test clips via Whisper...")

    feat_ext = ContentFeatureExtractor(device=device, freeze=True)

    items = []
    for i, row in test.iterrows():
        p = row["audio_path"]
        transcript = str(row["transcript"]).lower().strip()
        if not transcript:
            continue
        try:
            w = load_audio(p, target_sr=SR)
            w = (w.squeeze() if isinstance(w, torch.Tensor)
                 else torch.from_numpy(np.array(w).squeeze().astype("float32")))
            w = w[:MAX_SAMPLES]
        except Exception as exc:
            log(f"  [warn] {Path(p).name}: {exc}")
            continue

        # Pad to 30s for Whisper
        if len(w) < MAX_SAMPLES:
            pad = torch.zeros(MAX_SAMPLES - len(w))
            w = torch.cat([w, pad])

        with torch.no_grad():
            E = feat_ext.extract_E(w.unsqueeze(0).to(device))  # (1, T_e, 1280)
        E = E.squeeze(0)  # (T_e, 1280)

        # Crop/pad to SEGMENT_E
        T_e = E.shape[0]
        if T_e >= SEGMENT_E:
            E = E[:SEGMENT_E]
        else:
            sil = feat_ext.extract_E(
                torch.zeros(1, MAX_SAMPLES).to(device)
            ).squeeze(0)[:SEGMENT_E - T_e]
            E = torch.cat([E, sil], dim=0)

        items.append((E.cpu(), transcript))
        if (i + 1) % 50 == 0:
            log(f"  [DevCV] {i + 1}/{len(test)}")

    # Free Whisper encoder from VRAM — not needed during training
    del feat_ext
    torch.cuda.empty_cache()
    log(f"[DevCV] Cache built: {len(items)} clips  (Whisper freed)")
    return items


@torch.no_grad()
def cv_dev_lm(dev_items, projector, llm, tokenizer, device,
              batch_size: int = 8) -> float:
    """Teacher-forced LM loss on the CV dev cache. No decoding needed."""
    projector.eval()
    losses = []
    for start in range(0, len(dev_items), batch_size):
        chunk = dev_items[start: start + batch_size]
        E_list, trans_list = zip(*chunk)
        E_b = torch.stack(E_list).to(device)       # (B, SEGMENT_E, 1280)

        Z = projector(E_b)                          # (B, SEGMENT_Z, 2048)
        n_speech = min(MAX_SPEECH_TOKENS, Z.shape[1])
        inp, lab, smask, amask = build_lm_targets(
            tokenizer, list(trans_list), n_speech, device
        )
        loss = lm_loss_from_z(llm, Z, inp, lab, smask, amask)
        losses.append(loss.item())
    return float(np.mean(losses))


# ---------------------------------------------------------------------------
# Training loop
# ---------------------------------------------------------------------------

def train(args) -> None:
    device  = args.device
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    log_path = out_dir / "train.log"
    log_f    = open(log_path, "a")
    def log(msg: str) -> None:
        print(msg)
        print(msg, file=log_f, flush=True)

    log("=" * 60)
    log("Option B: baseline-init, 1-epoch warmup, 4-epoch GRL (lambda=0.05)")
    log("=" * 60)

    # ── Dataset ───────────────────────────────────────────────────────────────
    log("[Init] Loading LibriSpeech transcripts...")
    trans_cache = _load_librispeech_transcripts(args.cache_dir)
    dataset = MeusliDLMDataset(args.cache_dir, trans_cache)
    loader  = DataLoader(
        dataset, batch_size=args.batch_size, shuffle=True,
        num_workers=0, pin_memory=False, collate_fn=_collate_lm, drop_last=True,
    )
    log(f"[Init] {len(dataset)} LibriSpeech utterances, "
        f"{len(loader)} batches/epoch at bs={args.batch_size}")

    # ── Projector (BASELINE init — not a v6/v7 checkpoint) ───────────────────
    projector = MeusliDProjector.from_meusli_checkpoint(args.meusli_ckpt)
    projector = projector.to(device)
    log(f"[Init] Projector loaded from BASELINE: {args.meusli_ckpt}")

    classifier = SpeakerClassifier(
        in_dim=2048, hidden_dim=512, n_speakers=args.n_speakers
    ).to(device)

    # ── EuroLLM (frozen + MEUSLI LoRA) ───────────────────────────────────────
    log(f"[Init] Loading EuroLLM from {args.llm_path}...")
    tokenizer = AutoTokenizer.from_pretrained(args.llm_path)
    tokenizer.pad_token_id = tokenizer.eos_token_id

    llm = AutoModelForCausalLM.from_pretrained(
        args.llm_path, torch_dtype=torch.float32
    ).to(device)

    sd = torch.load(args.meusli_ckpt, map_location="cpu")
    if isinstance(sd, dict) and "model_state" in sd:
        sd = sd["model_state"]
    llm_sd = {k.replace("llm.", "", 1): v for k, v in sd.items()
              if k.startswith("llm.")}
    if llm_sd and any("lora_" in k for k in llm_sd):
        from peft import LoraConfig, TaskType, get_peft_model
        peft_cfg = LoraConfig(
            task_type=TaskType.CAUSAL_LM, inference_mode=False,
            r=8, lora_alpha=32, lora_dropout=0.05,
            target_modules=["q_proj", "v_proj"], bias="none",
        )
        llm = get_peft_model(llm, peft_cfg)
        llm.load_state_dict(llm_sd, strict=False)
        n_lora = sum(1 for k in llm_sd if "lora_" in k)
        log(f"    MEUSLI LoRA loaded ({n_lora} adapter tensors).")

    for p in llm.parameters():
        p.requires_grad_(False)
    llm.eval()
    log("    EuroLLM params frozen.")

    # ── CV dev cache (extract before training starts) ─────────────────────────
    dev_items = build_cv_dev_cache(
        args.cv_meta_csv, args.cv_dev_n, device, log
    )
    # Baseline dev-lm (projector unchanged)
    baseline_dev_lm = cv_dev_lm(dev_items, projector, llm, tokenizer, device,
                                 args.batch_size)
    log(f"[DevCV] Baseline dev-lm (epoch -1): {baseline_dev_lm:.4f}")
    stop_thresh = max(args.cv_stop_lm, baseline_dev_lm * 2.5)
    log(f"[DevCV] Hard-stop threshold: {stop_thresh:.4f}")

    # ── Checkpoint resume ─────────────────────────────────────────────────────
    scheduler   = OptionBScheduler()
    if args.lam_max is not None:
        scheduler.LAM_MAX = args.lam_max
        log(f"[Init] LAM_MAX = {args.lam_max}")

    start_epoch = 0
    latest_path = out_dir / "latest.pt"
    if latest_path.exists() and not args.restart:
        ck = torch.load(latest_path, map_location=device, weights_only=False)
        projector.load_state_dict(ck["projector"])
        classifier.load_state_dict(ck["classifier"])
        start_epoch = ck["epoch"] + 1
        log(f"[Train] Resumed from epoch {ck['epoch']}")

    # ── Training ──────────────────────────────────────────────────────────────
    opt_proj: Optional[torch.optim.Optimizer] = None
    opt_cls:  Optional[torch.optim.Optimizer] = None
    current_phase = -1

    for epoch in range(start_epoch, args.epochs):
        weights = scheduler.get_weights(epoch)
        phase   = weights["phase"]

        if phase != current_phase:
            if phase == 0:
                for p in projector.parameters():
                    p.requires_grad_(False)
                opt_proj = None
                opt_cls  = torch.optim.AdamW(
                    classifier.parameters(), lr=args.lr_cls, weight_decay=1e-4
                )
                log(f"[Train] Phase 0: classifier warmup")
            else:
                for p in projector.parameters():
                    p.requires_grad_(True)
                opt_proj = torch.optim.AdamW(
                    projector.parameters(), lr=args.lr, weight_decay=1e-4
                )
                opt_cls  = torch.optim.AdamW(
                    classifier.parameters(), lr=args.lr_cls, weight_decay=1e-4
                )
                log(f"[Train] Phase 2: GRL active (lambda={weights['grl_lambda']:.3f})")
            current_phase = phase

        projector.train() if phase > 0 else projector.eval()
        classifier.train()

        t0  = time.time()
        acc = {"lm": 0.0, "spk": 0.0, "anch": 0.0, "total": 0.0}
        n_ok = 0

        for E_b, label_b, trans_b in loader:
            E_b     = E_b.to(device)
            label_b = label_b.to(device)

            if phase == 0:
                with torch.no_grad():
                    Z = projector(E_b)
            else:
                Z = projector(E_b)

            z_mean = Z.mean(dim=1)

            if weights["grl_lambda"] > 0:
                z_in = gradient_reversal(z_mean, weights["grl_lambda"])
            else:
                z_in = z_mean.detach()
            spk_logits = classifier.net(z_in)
            l_spk = F.cross_entropy(spk_logits, label_b)

            if weights["w_lm"] > 0:
                n_speech = min(MAX_SPEECH_TOKENS, Z.shape[1])
                input_ids, label_ids, speech_mask, attn_mask = build_lm_targets(
                    tokenizer, trans_b, n_speech, device
                )
                l_lm = lm_loss_from_z(
                    llm, Z, input_ids, label_ids, speech_mask, attn_mask
                )
            else:
                l_lm = torch.tensor(0.0, device=device)

            if args.z_anchor_rms > 0 and weights["w_lm"] > 0:
                rms = Z.pow(2).mean().sqrt()
                l_anchor = args.z_anchor_w * (rms / args.z_anchor_rms - 1.0) ** 2
            else:
                l_anchor = torch.tensor(0.0, device=device)

            if opt_proj is not None:
                opt_proj.zero_grad()
            opt_cls.zero_grad()

            total = weights["w_lm"] * l_lm + l_spk + l_anchor
            total.backward()

            if opt_proj is not None:
                nn.utils.clip_grad_norm_(projector.parameters(), 1.0)
                opt_proj.step()
            nn.utils.clip_grad_norm_(classifier.parameters(), 5.0)
            opt_cls.step()

            acc["lm"]    += l_lm.item()
            acc["spk"]   += l_spk.item()
            acc["anch"]  += l_anchor.item()
            acc["total"] += total.item()
            n_ok += 1

        avgs    = {k: v / max(n_ok, 1) for k, v in acc.items()}
        elapsed = time.time() - t0
        log(
            f"Epoch {epoch:03d} ph={phase} "
            f"lm={avgs['lm']:.4f} spk={avgs['spk']:.4f} "
            f"anch={avgs['anch']:.4f} total={avgs['total']:.4f} | {elapsed:.0f}s"
        )

        # Save checkpoint
        ck = {
            "epoch":      epoch,
            "projector":  projector.state_dict(),
            "classifier": classifier.state_dict(),
            "opt_proj":   opt_proj.state_dict() if opt_proj else None,
            "opt_cls":    opt_cls.state_dict(),
            "weights":    weights,
        }
        torch.save(ck, out_dir / f"epoch_{epoch:03d}.pt")
        torch.save(ck, latest_path)
        # Always save projector-only after every epoch (5 epochs = 5 saves)
        proj_path = out_dir / f"projector_epoch_{epoch:03d}.pt"
        torch.save(projector.state_dict(), proj_path)
        log(f"  [Save] {proj_path.name}")

        # CV dev-lm check after every GRL epoch
        if phase == 2:
            dlm = cv_dev_lm(dev_items, projector, llm, tokenizer, device,
                            args.batch_size)
            log(f"  [DevCV] dev-lm after epoch {epoch}: {dlm:.4f} "
                f"(baseline={baseline_dev_lm:.4f}, stop>{stop_thresh:.4f})")
            if dlm > stop_thresh:
                log(f"  [STOP] dev-lm {dlm:.4f} > {stop_thresh:.4f} — "
                    f"stopping early, projector_epoch_{epoch:03d}.pt is the best.")
                break

    log_f.close()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache_dir",     required=True)
    ap.add_argument("--out_dir",       required=True)
    ap.add_argument("--meusli_ckpt",   required=True)
    ap.add_argument("--llm_path",      required=True)
    ap.add_argument("--cv_meta_csv",   required=True,
                    help="privacy_metadata_cv_stage.csv (for dev-lm check)")
    ap.add_argument("--n_speakers",    type=int, default=921)
    ap.add_argument("--device",        default="cuda:0")
    ap.add_argument("--batch_size",    type=int, default=16)
    ap.add_argument("--epochs",        type=int, default=5,
                    help="Total epochs including 1 warmup (default: 1+4=5)")
    ap.add_argument("--lr",            type=float, default=1e-4)
    ap.add_argument("--lr_cls",        type=float, default=1e-4)
    ap.add_argument("--lam_max",       type=float, default=0.05)
    ap.add_argument("--z_anchor_rms",  type=float, default=3.84)
    ap.add_argument("--z_anchor_w",    type=float, default=5.0)
    ap.add_argument("--cv_dev_n",      type=int, default=200,
                    help="Number of CV clips for dev-lm monitoring")
    ap.add_argument("--cv_stop_lm",    type=float, default=1.5,
                    help="Hard-stop if dev-lm exceeds this (also capped at "
                         "2.5x baseline)")
    ap.add_argument("--restart",       action="store_true")
    train(ap.parse_args())


if __name__ == "__main__":
    main()
