"""
[X-D] entropy-confusion variant — a STABLE replacement for the GRL training that
failed across v1–v7 + Option B.

Motivation (2026-06-13, after literature check):
  Plain gradient reversal (GRL) is "known to be very unstable and sensitive to
  hyper-parameter setting" — exactly the pattern we lived through: v5 scale
  explosion, v6 suppression only at +37pp WER, Option B dead classifier / inert
  lambda. The reversed CE gradient is unbounded, so the projector can "win" by
  blowing up ||Z|| or the adversary collapses to chance and there is no signal.

Fix — two changes, both grounded in the speaker-invariance literature
(Contrastive Equilibrium / uniformity loss, KL-equalization, adaptive-GRL):

  1. ALTERNATING UPDATES instead of a single reversed-gradient pass:
       (a) classifier step  : minimise CE(speaker | z.detach())   — adversary learns
       (b) projector step   : minimise  w_lm*LM + beta*CONF + anchor
     where CONF is a BOUNDED confusion loss, NOT a reversed gradient.

  2. CONFUSION LOSS = KL( softmax(spk_logits) || uniform ) = log N - H(p).
     - 0 when the classifier output is uniform (speaker unreadable), log N when
       one-hot. Bounded in [0, log N=6.83], so its gradient w.r.t. Z is
       well-behaved: beta is an ordinary weight, not a reversal coefficient, and
       can be raised safely (we have huge utility headroom) under the dev-lm guard.
     - The projector is pushed to make the (frozen, freshly-updated) classifier
       uncertain, i.e. to remove speaker-discriminative structure from Z.

Plus a LONGER classifier warmup (default 3 epochs, was 1 in Option B): the
adversary must be genuinely alive (spk CE well below chance ~6.83, target <3)
BEFORE confusion engages, or there is nothing to confuse (Option B's failure).

MEUSLI-recipe alignment (2026-06-15): every prior X-D run FROZE the LoRA, so the
projector alone had to both suppress speaker-ID and stay LM-decodable against a
fixed decoder — the suppression-XOR-decodability wall. MEUSLI itself trains the
projector AND the q/v LoRA jointly (paper §2.2). We now match the paper exactly:
  - LLM  : EuroLLM-1.7B-Instruct (paper §2.1), frozen base.
  - LoRA : r=8, alpha=32, q_proj/v_proj — CO-TRAINED with the projector (--train_lora,
           default on). Gives the decoder the freedom to re-read a privacy-cleaned Z.
  - Prompt: "Transcribe speech to text." (MEUSLI's single training prompt; HF card),
            via --prompt; patched into build_lm_targets + the dev-lm check.

Kept from Option B: baseline projector init, Z-RMS anchor, per-epoch CV dev-lm
hard-stop, projector-only checkpoints every epoch. LoRA is saved per epoch too.

Signals to watch (phase 2):
  - spk (classifier CE) should RISE toward chance (6.83) over epochs = the
    projector is winning = speaker info being removed.
  - conf should FALL toward 0 = classifier outputs approaching uniform.
  - dev-lm should stay bounded (< stop threshold) = content survives.
A good run ends with spk near/above chance AND dev-lm near baseline.

Run inside container (GPU):
  CUDA_VISIBLE_DEVICES=0 python3 "/workspace/ssepanta/SLT 2026/src/train_meusli_d_lm_conf.py" \\
      --cache_dir   /workspace/ssepanta/vpc2026/cache/meusli_d \\
      --out_dir     /workspace/ssepanta/vpc2026/checkpoints/meusli_d_lm_conf \\
      --meusli_ckpt /workspace/.cache/huggingface/hub/models--SpeechTek--MEUSLI_projector_v2/snapshots/5db38c6547f102734db9e4f52fd5f619fd04287d/model.pt \\
      --llm_path    /workspace/SLAM-LLM/models/eurollm-1.7b-instruct \\
      --cv_meta_csv /workspace/ssepanta/SLAM-LLM/examples/sam_privacy/privacy_metadata_cv_stage.csv \\
      --device cuda:0
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from transformers import AutoTokenizer, AutoModelForCausalLM

import os
import sys
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
sys.path.insert(0, "/workspace/ssepanta/vpc2026")
sys.path.insert(0, "/workspace/ssepanta/SLAM-LLM/src")

from whisper_anon.meusli_d.model import MeusliDProjector, SpeakerClassifier

# Re-use helpers + the Option B dev-lm machinery (identical signatures).
import importlib.util as _ilu


def _load_module(name: str, filename: str):
    spec = _ilu.spec_from_file_location(name, str(Path(__file__).parent / filename))
    mod = _ilu.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


_tmod = _load_module("tmod", "train_meusli_d_lm.py")
_bmod = _load_module("bmod", "train_meusli_d_lm_b.py")

_load_librispeech_transcripts = _tmod._load_librispeech_transcripts
MeusliDLMDataset              = _tmod.MeusliDLMDataset
_collate_lm                   = _tmod._collate_lm
build_lm_targets              = _tmod.build_lm_targets
lm_loss_from_z                = _tmod.lm_loss_from_z
MAX_SPEECH_TOKENS             = _tmod.MAX_SPEECH_TOKENS
SEGMENT_E                     = _tmod.SEGMENT_E


# ---------------------------------------------------------------------------
# CV-native dataset (reads the build_cv_meusli_cache.py output).
# Mirrors MeusliDLMDataset's (E, spk_label, transcript) contract so it reuses
# _collate_lm. Transcript + spk_label live in the cache meta (not a trans_cache).
# ---------------------------------------------------------------------------

class CVMeusliDLMDataset(Dataset):
    def __init__(self, cv_cache_dir: str):
        meta = json.load(open(Path(cv_cache_dir) / "meta.json"))
        self.items = [e for e in meta if str(e.get("transcript", "")).strip()]
        info = json.load(open(Path(cv_cache_dir) / "info.json"))
        self.n_speakers = int(info["n_speakers"])
        print(f"[CVDataset] {len(self.items)} clips, n_speakers={self.n_speakers}")

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int):
        e = self.items[idx]
        E = torch.load(e["E_path"], weights_only=True).float()   # (1500,1280) <- f16
        label = torch.tensor(e["spk_label"], dtype=torch.long)
        T_e = E.shape[0]
        if T_e >= SEGMENT_E:
            E = E[:SEGMENT_E].clone()
        else:
            E = torch.cat([E, E.new_zeros(SEGMENT_E - T_e, E.shape[-1])], dim=0)
        return E, label, e["transcript"]

build_cv_dev_cache = _bmod.build_cv_dev_cache
cv_dev_lm          = _bmod.cv_dev_lm


# ---------------------------------------------------------------------------
# Scheduler: n_warmup epochs of classifier warmup, then alternating confusion.
# ---------------------------------------------------------------------------

class ConfScheduler:
    """
    Epochs 0..n_warmup-1 : phase 0 — classifier warmup, projector frozen, no conf.
    Epochs n_warmup..end : phase 2 — alternating (classifier CE) + (LM + beta*conf).
    """
    def __init__(self, n_warmup: int = 3):
        self.n_warmup = n_warmup

    def get_weights(self, epoch: int) -> dict:
        if epoch < self.n_warmup:
            return dict(w_lm=0.0, phase=0)
        return dict(w_lm=1.0, phase=2)


def confusion_loss(spk_logits: torch.Tensor, n_classes: int) -> torch.Tensor:
    """KL( softmax(spk_logits) || uniform ) = log N - H(p).  Bounded [0, log N].

    Minimised (=0) when the classifier output is uniform — i.e. the speaker is
    unreadable from the representation. Well-behaved gradient (unlike reversed CE).
    """
    logp = F.log_softmax(spk_logits, dim=1)
    p    = logp.exp()
    H    = -(p * logp).sum(dim=1).mean()          # mean entropy (nats)
    return math.log(n_classes) - H


# ---------------------------------------------------------------------------
# Training loop
# ---------------------------------------------------------------------------

def train(args) -> None:
    device  = args.device
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    log_f = open(out_dir / "train.log", "a")
    def log(msg: str) -> None:
        print(msg)
        print(msg, file=log_f, flush=True)

    log("=" * 64)
    log(f"[X-D] entropy-confusion: baseline-init, {args.n_warmup}-epoch warmup, "
        f"alternating conf (beta={args.beta})")
    log("=" * 64)

    # ── Prompt: match MEUSLI exactly ("Transcribe speech to text.") ───────────
    # MEUSLI's projector + LoRA were trained with this single prompt (HF card /
    # paper §2.2). build_lm_targets and cv_dev_lm read these module globals at
    # call time, so patching _tmod propagates to BOTH training and the dev-lm
    # check — keeping the threshold meaningful.
    _tmod.PROMPT_TEXT = args.prompt
    log(f"[Init] MEUSLI prompt: {args.prompt!r}  (template {_tmod.PROMPT_TEMPLATE!r})")

    # ── Dataset (CV-native, or legacy LibriSpeech) ───────────────────────────
    if args.corpus == "cv":
        assert args.cv_cache_dir, "--corpus cv requires --cv_cache_dir"
        log(f"[Init] CV-native corpus from {args.cv_cache_dir}")
        dataset = CVMeusliDLMDataset(args.cv_cache_dir)
        n_speakers = dataset.n_speakers   # 71 (eval-probe aligned)
    else:
        log("[Init] LibriSpeech corpus...")
        trans_cache = _load_librispeech_transcripts(args.cache_dir)
        dataset = MeusliDLMDataset(args.cache_dir, trans_cache)
        n_speakers = args.n_speakers
    loader  = DataLoader(
        dataset, batch_size=args.batch_size, shuffle=True,
        num_workers=0, pin_memory=False, collate_fn=_collate_lm, drop_last=True,
    )
    log(f"[Init] {len(dataset)} utterances, {len(loader)} batches/epoch "
        f"at bs={args.batch_size}, n_speakers={n_speakers}")

    # ── Projector (BASELINE init) + speaker classifier ───────────────────────
    projector  = MeusliDProjector.from_meusli_checkpoint(args.meusli_ckpt).to(device)
    log(f"[Init] Projector loaded from BASELINE: {args.meusli_ckpt}")
    classifier = SpeakerClassifier(
        in_dim=2048, hidden_dim=512, n_speakers=n_speakers,
        input_norm=True,   # standardize pooled Z to match the eval probe's StandardScaler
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
    lora_params: list = []
    if llm_sd and any("lora_" in k for k in llm_sd):
        from peft import LoraConfig, TaskType, get_peft_model
        peft_cfg = LoraConfig(
            task_type=TaskType.CAUSAL_LM, inference_mode=False,
            r=8, lora_alpha=32, lora_dropout=0.05,
            target_modules=["q_proj", "v_proj"], bias="none",
        )
        llm = get_peft_model(llm, peft_cfg)
        llm.load_state_dict(llm_sd, strict=False)
        log(f"    MEUSLI LoRA loaded ({sum(1 for k in llm_sd if 'lora_' in k)} tensors).")

    # Co-train the q/v LoRA with the projector — MEUSLI's own recipe (paper §2.2).
    # Freezing it (every prior X-D run) forced the projector alone to both suppress
    # speaker-ID and stay decodable against a fixed decoder. We give the decoder
    # r=8 adapters to re-read the privacy-cleaned Z; the base LLM stays frozen.
    # LoRA trains in eval() mode → no dropout, deterministic dev-lm.
    for n, p in llm.named_parameters():
        p.requires_grad_(bool(args.train_lora) and "lora_" in n)
    lora_params = [p for n, p in llm.named_parameters()
                   if "lora_" in n and p.requires_grad]
    llm.eval()
    if lora_params:
        log(f"    LoRA CO-TRAINING enabled: {len(lora_params)} tensors, "
            f"{sum(p.numel() for p in lora_params):,} params trainable; base frozen.")
    else:
        log("    EuroLLM fully frozen (LoRA NOT trained).")

    # ── CV dev cache + baseline dev-lm + hard-stop threshold ─────────────────
    dev_items = build_cv_dev_cache(args.cv_meta_csv, args.cv_dev_n, device, log)
    baseline_dev_lm = cv_dev_lm(dev_items, projector, llm, tokenizer, device,
                                args.batch_size)
    log(f"[DevCV] Baseline dev-lm: {baseline_dev_lm:.4f}")
    stop_thresh = max(args.cv_stop_lm, baseline_dev_lm * 2.5)
    log(f"[DevCV] Hard-stop threshold: {stop_thresh:.4f}")

    scheduler = ConfScheduler(n_warmup=args.n_warmup)

    # ── Resume ───────────────────────────────────────────────────────────────
    start_epoch = 0
    latest_path = out_dir / "latest.pt"
    if latest_path.exists() and not args.restart:
        ck = torch.load(latest_path, map_location=device, weights_only=False)
        projector.load_state_dict(ck["projector"])
        classifier.load_state_dict(ck["classifier"])
        if ck.get("lora") and lora_params:
            llm.load_state_dict(ck["lora"], strict=False)
            log(f"[Train] Resumed LoRA ({len(ck['lora'])} tensors)")
        start_epoch = ck["epoch"] + 1
        log(f"[Train] Resumed from epoch {ck['epoch']}")

    N = n_speakers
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
                    classifier.parameters(), lr=args.lr_cls, weight_decay=1e-4)
                log(f"[Train] Phase 0: classifier warmup")
            else:
                for p in projector.parameters():
                    p.requires_grad_(True)
                opt_proj = torch.optim.AdamW(
                    list(projector.parameters()) + lora_params,
                    lr=args.lr, weight_decay=1e-4)
                opt_cls  = torch.optim.AdamW(
                    classifier.parameters(), lr=args.lr_cls, weight_decay=1e-4)
                log(f"[Train] Phase 2: alternating confusion (beta={args.beta}); "
                    f"optimizing projector + {len(lora_params)} LoRA tensors")
            current_phase = phase

        projector.train() if phase > 0 else projector.eval()
        classifier.train()

        t0  = time.time()
        acc = {"lm": 0.0, "spk": 0.0, "conf": 0.0, "anch": 0.0}
        n_ok = 0

        for E_b, label_b, trans_b in loader:
            E_b     = E_b.to(device)
            label_b = label_b.to(device)

            # ----- Phase 0: classifier warmup only (projector frozen) ---------
            if phase == 0:
                with torch.no_grad():
                    Z = projector(E_b)
                z_mean = Z.mean(dim=1)
                spk_logits = classifier.classify(z_mean.detach())
                l_cls = F.cross_entropy(spk_logits, label_b)
                opt_cls.zero_grad()
                l_cls.backward()
                nn.utils.clip_grad_norm_(classifier.parameters(), 5.0)
                opt_cls.step()
                acc["spk"] += l_cls.item()
                n_ok += 1
                continue

            # ----- Phase 2: alternating (classifier CE) then (proj LM+conf) ---
            Z      = projector(E_b)              # (B, T_z, 2048), grad on
            z_mean = Z.mean(dim=1)

            # (a) classifier step — adversary learns from a detached view of Z.
            spk_logits_c = classifier.classify(z_mean.detach())
            l_cls = F.cross_entropy(spk_logits_c, label_b)
            opt_cls.zero_grad()
            l_cls.backward()
            nn.utils.clip_grad_norm_(classifier.parameters(), 5.0)
            opt_cls.step()

            # (b) projector step — confuse the (now updated) classifier, keep LM.
            #     Freeze classifier so its grads are not accumulated/updated here;
            #     grad still flows THROUGH it to z_mean (and thus the projector).
            for p in classifier.parameters():
                p.requires_grad_(False)
            spk_logits_p = classifier.classify(z_mean)
            l_conf = confusion_loss(spk_logits_p, N)

            n_speech = min(MAX_SPEECH_TOKENS, Z.shape[1])
            input_ids, label_ids, speech_mask, attn_mask = build_lm_targets(
                tokenizer, trans_b, n_speech, device)
            l_lm = lm_loss_from_z(llm, Z, input_ids, label_ids,
                                  speech_mask, attn_mask)

            if args.z_anchor_rms > 0:
                rms = Z.pow(2).mean().sqrt()
                l_anchor = args.z_anchor_w * (rms / args.z_anchor_rms - 1.0) ** 2
            else:
                l_anchor = torch.tensor(0.0, device=device)

            opt_proj.zero_grad()
            (l_lm + args.beta * l_conf + l_anchor).backward()
            nn.utils.clip_grad_norm_(
                list(projector.parameters()) + lora_params, 1.0)
            opt_proj.step()

            for p in classifier.parameters():
                p.requires_grad_(True)

            acc["lm"]   += l_lm.item()
            acc["spk"]  += l_cls.item()
            acc["conf"] += l_conf.item()
            acc["anch"] += l_anchor.item()
            n_ok += 1

        avgs = {k: v / max(n_ok, 1) for k, v in acc.items()}
        log(f"Epoch {epoch:03d} ph={phase} "
            f"lm={avgs['lm']:.4f} spk={avgs['spk']:.4f} "
            f"conf={avgs['conf']:.4f} anch={avgs['anch']:.4f} "
            f"| {time.time() - t0:.0f}s")

        # Save (projector + co-trained LoRA so eval can load the matching pair)
        lora_sd = ({k: v.detach().cpu()
                    for k, v in llm.state_dict().items() if "lora_" in k}
                   if lora_params else {})
        ck = {"epoch": epoch, "projector": projector.state_dict(),
              "classifier": classifier.state_dict(),
              "lora": lora_sd,
              "opt_proj": opt_proj.state_dict() if opt_proj else None,
              "opt_cls": opt_cls.state_dict()}
        torch.save(ck, out_dir / f"epoch_{epoch:03d}.pt")
        torch.save(ck, latest_path)
        torch.save(projector.state_dict(), out_dir / f"projector_epoch_{epoch:03d}.pt")
        if lora_sd:
            torch.save(lora_sd, out_dir / f"lora_epoch_{epoch:03d}.pt")
        log(f"  [Save] projector_epoch_{epoch:03d}.pt"
            + (f" + lora_epoch_{epoch:03d}.pt ({len(lora_sd)} tensors)"
               if lora_sd else ""))

        # CV dev-lm hard-stop after every confusion epoch
        if phase == 2:
            dlm = cv_dev_lm(dev_items, projector, llm, tokenizer, device,
                            args.batch_size)
            log(f"  [DevCV] dev-lm after epoch {epoch}: {dlm:.4f} "
                f"(baseline={baseline_dev_lm:.4f}, stop>{stop_thresh:.4f})")
            if dlm > stop_thresh:
                log(f"  [STOP] dev-lm {dlm:.4f} > {stop_thresh:.4f} — stopping; "
                    f"projector_epoch_{epoch:03d}.pt is the last good one.")
                break

    log_f.close()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache_dir",    required=True)
    ap.add_argument("--corpus",       choices=["librispeech", "cv"],
                    default="librispeech",
                    help="cv = CV-native training (eval-aligned 71-speaker set, "
                         "removes the LibriSpeech->CV domain tax).")
    ap.add_argument("--cv_cache_dir", default=None,
                    help="CV cache from build_cv_meusli_cache.py (required if "
                         "--corpus cv).")
    ap.add_argument("--out_dir",      required=True)
    ap.add_argument("--meusli_ckpt",  required=True)
    ap.add_argument("--llm_path",     required=True)
    ap.add_argument("--cv_meta_csv",  required=True)
    ap.add_argument("--n_speakers",   type=int,   default=921)
    ap.add_argument("--device",       default="cuda:0")
    ap.add_argument("--batch_size",   type=int,   default=16)
    ap.add_argument("--epochs",       type=int,   default=8,
                    help="Total epochs incl. warmup (default 3 warmup + 5 conf)")
    ap.add_argument("--n_warmup",     type=int,   default=3,
                    help="Classifier-warmup epochs before confusion engages")
    ap.add_argument("--lr",           type=float, default=1e-4)
    ap.add_argument("--lr_cls",       type=float, default=1e-4)
    ap.add_argument("--beta",         type=float, default=1.0,
                    help="Confusion-loss weight (bounded loss; safe to raise)")
    ap.add_argument("--z_anchor_rms", type=float, default=3.84)
    ap.add_argument("--z_anchor_w",   type=float, default=5.0)
    ap.add_argument("--cv_dev_n",     type=int,   default=200)
    ap.add_argument("--cv_stop_lm",   type=float, default=1.5)
    ap.add_argument("--prompt",       default="Transcribe speech to text.",
                    help="Inner prompt text. MEUSLI used 'Transcribe speech to text.'")
    ap.add_argument("--train_lora",   action="store_true", default=True,
                    help="Co-train the q/v LoRA with the projector (MEUSLI recipe).")
    ap.add_argument("--no_train_lora", dest="train_lora", action="store_false",
                    help="Freeze the LoRA (old behaviour) for an A/B comparison.")
    ap.add_argument("--restart",      action="store_true")
    train(ap.parse_args())


if __name__ == "__main__":
    main()
