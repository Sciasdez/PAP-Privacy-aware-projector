"""
[X-D]/LEACE — re-fit the co-LoRA on the FROZEN LEACE projector to recover WER.

The LEACE eraser (fit_leace_projector_slt.py) is folded into projector.linear2 and
the projector is FROZEN here: training only the q/v LoRA means Z never moves, so the
closed-form linear-erasure guarantee (no linear probe can read speaker) is preserved
exactly while the decoder learns to read the cleaned Z. This is the decodability half
of [X-D]/LEACE; suppression is guaranteed by the projector, not by this step.

No adversary, no confusion/GRL term — just LM loss under MEUSLI's prompt, with the
same CV-native data path and CV dev-lm hard-stop as train_meusli_d_lm_conf.py.

Run inside container (GPU):
  CUDA_VISIBLE_DEVICES=0 python3 "/workspace/ssepanta/SLT 2026/src/refit_lora_leace_slt.py" \\
      --cv_cache_dir /workspace/ssepanta/vpc2026/cache/cv_meusli_d \\
      --leace_proj   /workspace/ssepanta/vpc2026/checkpoints/meusli_d_leace/projector_leace.pt \\
      --out_dir      /workspace/ssepanta/vpc2026/checkpoints/meusli_d_leace \\
      --meusli_ckpt  /workspace/.cache/huggingface/hub/models--SpeechTek--MEUSLI_projector_v2/snapshots/5db38c6547f102734db9e4f52fd5f619fd04287d/model.pt \\
      --llm_path     /workspace/SLAM-LLM/models/eurollm-1.7b-instruct \\
      --cv_meta_csv  /workspace/ssepanta/SLAM-LLM/examples/sam_privacy/privacy_metadata_cv_stage.csv \\
      --epochs 8 --device cuda:0

Output: lora_epoch_NNN.pt per epoch (pair with projector_leace.pt in eval).
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from transformers import AutoTokenizer, AutoModelForCausalLM

import os
import sys
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
sys.path.insert(0, "/workspace/ssepanta/vpc2026")
sys.path.insert(0, "/workspace/ssepanta/SLAM-LLM/src")

from whisper_anon.meusli_d.model import MeusliDProjector

import importlib.util as _ilu


def _load_module(name: str, filename: str):
    spec = _ilu.spec_from_file_location(name, str(Path(__file__).parent / filename))
    mod = _ilu.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


_conf = _load_module("confmod", "train_meusli_d_lm_conf.py")
_tmod = _conf._tmod
CVMeusliDLMDataset = _conf.CVMeusliDLMDataset
build_cv_dev_cache = _conf.build_cv_dev_cache
cv_dev_lm          = _conf.cv_dev_lm
_collate_lm        = _tmod._collate_lm
build_lm_targets   = _tmod.build_lm_targets
lm_loss_from_z     = _tmod.lm_loss_from_z
MAX_SPEECH_TOKENS  = _tmod.MAX_SPEECH_TOKENS


def train(args) -> None:
    device  = args.device
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    log_f = open(out_dir / "refit_lora.log", "a")
    def log(msg: str) -> None:
        print(msg)
        print(msg, file=log_f, flush=True)

    log("=" * 64)
    log("[X-D]/LEACE LoRA re-fit — frozen LEACE projector, LoRA-only, LM loss")
    log("=" * 64)

    _tmod.PROMPT_TEXT = args.prompt
    log(f"[Init] MEUSLI prompt: {args.prompt!r}")

    log(f"[Init] CV-native corpus from {args.cv_cache_dir}")
    dataset = CVMeusliDLMDataset(args.cv_cache_dir)
    loader  = DataLoader(dataset, batch_size=args.batch_size, shuffle=True,
                         num_workers=0, collate_fn=_collate_lm, drop_last=True)
    log(f"[Init] {len(dataset)} utterances, {len(loader)} batches/epoch")

    # ── FROZEN LEACE projector (eraser already folded into linear2) ──────────
    projector = MeusliDProjector()
    projector.load_state_dict(
        torch.load(args.leace_proj, map_location="cpu", weights_only=True),
        strict=True)
    projector = projector.to(device).eval()
    for p in projector.parameters():
        p.requires_grad_(False)
    log(f"[Init] FROZEN LEACE projector: {args.leace_proj}")

    # ── EuroLLM (frozen base) + MEUSLI LoRA (trainable) ──────────────────────
    log(f"[Init] Loading EuroLLM from {args.llm_path}...")
    tokenizer = AutoTokenizer.from_pretrained(args.llm_path)
    tokenizer.pad_token_id = tokenizer.eos_token_id
    llm = AutoModelForCausalLM.from_pretrained(
        args.llm_path, torch_dtype=torch.float32).to(device)

    sd = torch.load(args.meusli_ckpt, map_location="cpu")
    if isinstance(sd, dict) and "model_state" in sd:
        sd = sd["model_state"]
    llm_sd = {k.replace("llm.", "", 1): v for k, v in sd.items()
              if k.startswith("llm.")}
    from peft import LoraConfig, TaskType, get_peft_model
    peft_cfg = LoraConfig(
        task_type=TaskType.CAUSAL_LM, inference_mode=False,
        r=8, lora_alpha=32, lora_dropout=0.05,
        target_modules=["q_proj", "v_proj"], bias="none")
    llm = get_peft_model(llm, peft_cfg)
    if llm_sd and any("lora_" in k for k in llm_sd):
        llm.load_state_dict(llm_sd, strict=False)
        log(f"    MEUSLI LoRA init ({sum(1 for k in llm_sd if 'lora_' in k)} tensors).")
    for n, p in llm.named_parameters():
        p.requires_grad_("lora_" in n)
    lora_params = [p for n, p in llm.named_parameters() if "lora_" in n and p.requires_grad]
    llm.eval()
    log(f"    LoRA trainable: {len(lora_params)} tensors, "
        f"{sum(p.numel() for p in lora_params):,} params; base + projector frozen.")

    # ── CV dev-lm baseline + hard-stop ───────────────────────────────────────
    dev_items = build_cv_dev_cache(args.cv_meta_csv, args.cv_dev_n, device, log)
    baseline_dev_lm = cv_dev_lm(dev_items, projector, llm, tokenizer, device,
                                args.batch_size)
    log(f"[DevCV] dev-lm with v2 LoRA on LEACE Z: {baseline_dev_lm:.4f}")
    stop_thresh = max(args.cv_stop_lm, baseline_dev_lm * 3.0)
    log(f"[DevCV] Hard-stop threshold: {stop_thresh:.4f}")

    opt = torch.optim.AdamW(lora_params, lr=args.lr, weight_decay=1e-4)
    best_dlm = baseline_dev_lm

    for epoch in range(args.epochs):
        t0 = time.time()
        tot, n_ok = 0.0, 0
        for E_b, _label_b, trans_b in loader:
            E_b = E_b.to(device)
            with torch.no_grad():
                Z = projector(E_b)               # frozen, erased Z
            n_speech = min(MAX_SPEECH_TOKENS, Z.shape[1])
            input_ids, label_ids, speech_mask, attn_mask = build_lm_targets(
                tokenizer, trans_b, n_speech, device)
            l_lm = lm_loss_from_z(llm, Z, input_ids, label_ids, speech_mask, attn_mask)
            opt.zero_grad()
            l_lm.backward()
            nn.utils.clip_grad_norm_(lora_params, 1.0)
            opt.step()
            tot += l_lm.item(); n_ok += 1
        log(f"Epoch {epoch:03d} lm={tot / max(n_ok, 1):.4f} | {time.time() - t0:.0f}s")

        lora_sd = {k: v.detach().cpu() for k, v in llm.state_dict().items() if "lora_" in k}
        torch.save(lora_sd, out_dir / f"lora_epoch_{epoch:03d}.pt")
        dlm = cv_dev_lm(dev_items, projector, llm, tokenizer, device, args.batch_size)
        log(f"  [Save] lora_epoch_{epoch:03d}.pt ({len(lora_sd)} tensors) | "
            f"dev-lm={dlm:.4f} (baseline={baseline_dev_lm:.4f})")
        if dlm < best_dlm:
            best_dlm = dlm
            torch.save(lora_sd, out_dir / "lora_best.pt")
            log(f"  [Best] dev-lm {dlm:.4f} -> lora_best.pt")
        if dlm > stop_thresh:
            log(f"  [STOP] dev-lm {dlm:.4f} > {stop_thresh:.4f}")
            break

    log_f.close()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cv_cache_dir", required=True)
    ap.add_argument("--leace_proj",   required=True)
    ap.add_argument("--out_dir",      required=True)
    ap.add_argument("--meusli_ckpt",  required=True)
    ap.add_argument("--llm_path",     required=True)
    ap.add_argument("--cv_meta_csv",  required=True)
    ap.add_argument("--device",       default="cuda:0")
    ap.add_argument("--batch_size",   type=int,   default=16)
    ap.add_argument("--epochs",       type=int,   default=8)
    ap.add_argument("--lr",           type=float, default=1e-4)
    ap.add_argument("--cv_dev_n",     type=int,   default=200)
    ap.add_argument("--cv_stop_lm",   type=float, default=2.0)
    ap.add_argument("--prompt",       default="Transcribe speech to text.")
    train(ap.parse_args())


if __name__ == "__main__":
    main()
