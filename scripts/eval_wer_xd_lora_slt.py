"""
SLT 2026 — WER for the [X-D] row with a CO-TRAINED LoRA (MEUSLI-recipe X-D).

Why this is separate from eval_wer_cv_slt.py:
  Baseline [X-proj] and Family C are *defenses applied to the deployed MEUSLI v2
  system* — they share its frozen v2 LoRA and the SAM-stage prompt, so they can
  all be decoded in one controller pass.  The MEUSLI-recipe [X-D] (see
  train_meusli_d_lm_conf.py) is a *retrained model*: its own projector + its own
  q/v LoRA, trained with MEUSLI's prompt "Transcribe speech to text.".  It cannot
  share the controller's v2 LoRA, so it gets a dedicated two-pass eval here:

    Pass A — baseline MEUSLI projector + v2 LoRA      + MEUSLI prompt  → clean WER
    Pass B — [X-D] projector        + co-trained LoRA + MEUSLI prompt  → defended WER

  ΔWER = Pass B − Pass A, both under the MEUSLI prompt, so the only difference is
  the [X-D] projector+LoRA (the suppression), making the delta interpretable.

Matches the MEUSLI paper exactly: EuroLLM-1.7B-Instruct, q/v LoRA r=8 α=32,
linear projector (ds_rate 5), prompt "Transcribe speech to text.".

Run inside container (GPU):
  CUDA_VISIBLE_DEVICES=0 python3 "/workspace/ssepanta/SLT 2026/src/eval_wer_xd_lora_slt.py" \
      --xd_ckpt /workspace/ssepanta/vpc2026/checkpoints/meusli_d_lm_conf/projector_epoch_NNN.pt \
      --xd_lora /workspace/ssepanta/vpc2026/checkpoints/meusli_d_lm_conf/lora_epoch_NNN.pt \
      --n_samples 1000 --device cuda:0

Output: results/wer_xd_lora_cv_slt.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, "/workspace/ssepanta/vpc2026")
sys.path.insert(0, "/workspace/ssepanta/SLAM-LLM/src")
sys.path.insert(0, "/workspace/ssepanta/SLAM-LLM/examples/sam_privacy")

METADATA_CSV = (
    "/workspace/ssepanta/SLAM-LLM/examples/sam_privacy/privacy_metadata_cv_stage.csv"
)
LLM_PATH = "/workspace/SLAM-LLM/models/eurollm-1.7b-instruct"
MEUSLI_CKPT = (
    "/workspace/.cache/huggingface/hub/"
    "models--SpeechTek--MEUSLI_projector_v2/snapshots/"
    "5db38c6547f102734db9e4f52fd5f619fd04287d/model.pt"
)
from slt_config import OUT_DIR  # noqa: E402
# MEUSLI's single training prompt (HF card / paper §2.2).
MEUSLI_PROMPT = "Transcribe speech to text."
SEED = 42


def _word_error_rate(ref: str, hyp: str) -> float:
    r = ref.lower().split()
    h = hyp.lower().split()
    if not r:
        return 0.0 if not h else float(len(h))
    dp = [[0] * (len(r) + 1) for _ in range(len(h) + 1)]
    for i in range(len(h) + 1):
        dp[i][0] = i
    for j in range(len(r) + 1):
        dp[0][j] = j
    for i in range(1, len(h) + 1):
        for j in range(1, len(r) + 1):
            cost = 0 if h[i - 1] == r[j - 1] else 1
            dp[i][j] = min(dp[i - 1][j] + 1, dp[i][j - 1] + 1,
                           dp[i - 1][j - 1] + cost)
    return dp[len(h)][len(r)] / len(r)


def _decode_pass(controller, loader, device, projector_fn, label):
    """Decode the whole loader with the controller's current LLM/LoRA.

    projector_fn(enc, post_mask) → Z. Returns (hyps, refs)."""
    hyps, refs_all = [], []
    print(f"\n[decode] pass: {label}")
    with torch.no_grad():
        for bi, batch in enumerate(loader):
            batch = {k: v.to(device) if isinstance(v, torch.Tensor) else v
                     for k, v in batch.items()}
            enc, post_mask = controller.encode_audio(batch)
            Z = projector_fn(enc, post_mask)
            h = controller.generate_from_stage(batch, "projector", Z, {})
            refs = batch.get("targets",
                             batch.get("target_text", [""] * len(h)))
            if bi < 2:
                for i in range(min(2, len(refs))):
                    print(f"    [{label}] REF: {refs[i][:100]}")
                    print(f"    [{label}] HYP: {h[i][:100]}")
            hyps.extend(h)
            refs_all.extend(refs)
            if bi % 25 == 0:
                print(f"    {(bi + 1) * loader.batch_size}/{len(loader.dataset)} decoded...")
    return hyps, refs_all


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--xd_ckpt", required=True,
                    help="[X-D] projector .pt (projector_epoch_NNN.pt)")
    ap.add_argument("--xd_lora", default=None,
                    help="Co-trained LoRA .pt (lora_epoch_NNN.pt). If omitted, the "
                         "v2 LoRA is used for [X-D] too (frozen-LoRA A/B baseline).")
    ap.add_argument("--prompt", default=MEUSLI_PROMPT,
                    help="Decode prompt (MEUSLI: 'Transcribe speech to text.')")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--batch_size", type=int, default=4)
    ap.add_argument("--n_samples", type=int, default=None)
    ap.add_argument("--out", default=None,
                    help="Output JSON filename (under results/). Default "
                         "wer_xd_lora_cv_slt.json; set per-run to avoid clobber.")
    ap.add_argument("--num_shards", type=int, default=1,
                    help="Split the test set into this many disjoint shards.")
    ap.add_argument("--shard_idx", type=int, default=0,
                    help="Which shard (0-based) this process decodes.")
    ap.add_argument("--skip_baseline", action="store_true",
                    help="Skip Pass A (clean baseline); use when clean WER is "
                         "already known full-test from a prior run.")
    args = ap.parse_args()

    out_dir = Path(OUT_DIR); out_dir.mkdir(parents=True, exist_ok=True)

    print("[1] Loading CV test metadata...")
    df = pd.read_csv(METADATA_CSV)
    test_df = df[df["split"] == "test"].reset_index(drop=True)
    if args.n_samples:
        test_df = test_df.sample(n=min(args.n_samples, len(test_df)),
                                 random_state=SEED)
    if args.num_shards > 1:
        test_df = test_df.iloc[args.shard_idx::args.num_shards].reset_index(drop=True)
    print(f"    Using {len(test_df)} test samples "
          f"(shard {args.shard_idx}/{args.num_shards})")

    print("\n[2] Loading StageSAMController (Whisper + MEUSLI + EuroLLM-Instruct)...")
    from stage_sam_control import StageSAMController, StageASRAttrDataset

    controller_args = argparse.Namespace(
        stage="projector", encoder_name="whisper",
        encoder_path="large-v3-turbo", encoder_dim=1280,
        encoder_projector="linear", encoder_projector_ds_rate=5,
        llm_name="eurollm-1.7b-instruct", llm_path=LLM_PATH, llm_dim=2048,
        ckpt_path=MEUSLI_CKPT, mel_size=128, probe_input_dim=2048,
        heads=["emotion"], device=args.device, batch_size=args.batch_size,
        num_workers=0, epochs=1, lr=1e-4, dropout=0.0,
        output_dir="/tmp/wer_xd_lora_slt", cache_stage_features=False,
        overwrite_stage_cache=False, attack_eval=False,
        attack_target="emotion", attack_method="pgd", attack_eps=0.08,
        attack_alpha=0.008, attack_steps=4, metadata_csv=METADATA_CSV,
        qformer_layers=2, max_new_tokens=200, num_beams=4,
        load_meusli_lora=True, meusli_lora_r=8, meusli_lora_alpha=32,
        meusli_lora_dropout=0.05, meusli_lora_target_modules=["q_proj", "v_proj"],
    )
    controller = StageSAMController(controller_args)
    controller.eval()
    controller.gen_kwargs["no_repeat_ngram_size"] = 4
    # Decode with MEUSLI's prompt (dataset builds the prompt tokens; set on the
    # controller too for any path that reads it).
    controller.prompt = args.prompt
    print(f"    Controller ready. Prompt = {args.prompt!r}")

    print(f"\n[3] Loading [X-D] projector: {args.xd_ckpt}")
    from whisper_anon.meusli_d.model import MeusliDProjector
    proj_xd = MeusliDProjector()
    proj_xd.load_state_dict(
        torch.load(args.xd_ckpt, map_location="cpu", weights_only=True), strict=True)
    proj_xd = proj_xd.to(args.device).eval()

    print("\n[4] Building dataset (MEUSLI prompt, inference mode)...")
    dataset = StageASRAttrDataset(
        test_df, controller.tokenizer, {},
        heads=[], prompt=args.prompt, mel_size=128, inference_mode=True,
    )
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False,
                        num_workers=0, collate_fn=dataset.collate)
    print(f"    {len(dataset)} samples, {len(loader)} batches.")

    # ── Pass A: baseline MEUSLI projector + v2 LoRA (controller as-is) ──────────
    if not args.skip_baseline:
        hyps_base, refs = _decode_pass(
            controller, loader, args.device,
            lambda enc, m: controller.project_audio(enc, m), "baseline (v2 LoRA)")
    else:
        hyps_base, refs = None, None
        print("\n[Pass A skipped: --skip_baseline]")

    # ── Swap in the co-trained [X-D] LoRA, then Pass B ──────────────────────────
    if args.xd_lora:
        print(f"\n[5] Loading co-trained [X-D] LoRA: {args.xd_lora}")
        xd_lora = torch.load(args.xd_lora, map_location=args.device, weights_only=True)
        missing, unexpected = controller.llm.load_state_dict(xd_lora, strict=False)
        loaded = sum(1 for k in xd_lora if "lora_" in k)
        print(f"    Loaded {loaded} LoRA tensors into controller.llm "
              f"(unexpected={len(unexpected)}).")
    else:
        print("\n[5] No --xd_lora given: [X-D] decoded with the v2 LoRA "
              "(frozen-LoRA A/B baseline).")
    controller.llm.eval()

    hyps_xd, refs_b = _decode_pass(
        controller, loader, args.device,
        lambda enc, m: proj_xd(enc), "[X-D] (co-trained LoRA)")
    if refs is None:
        refs = refs_b

    # ── WER ─────────────────────────────────────────────────────────────────────
    print("\n[6] Computing WER...")
    perutt_xd = [_word_error_rate(r, h) for r, h in zip(refs, hyps_xd)]
    wer_xd = float(np.mean(perutt_xd))
    sum_xd = float(np.sum(perutt_xd))
    if not args.skip_baseline:
        perutt_base = [_word_error_rate(r, h) for r, h in zip(refs, hyps_base)]
        wer_base, sum_base = float(np.mean(perutt_base)), float(np.sum(perutt_base))
        print(f"    baseline (MEUSLI prompt, v2 LoRA): WER = {wer_base:.4f}")
    else:
        wer_base = sum_base = None
    print(f"    [X-D] (MEUSLI prompt, co-LoRA):    WER = {wer_xd:.4f}"
          + (f" (Δ {wer_xd - wer_base:+.4f})" if wer_base is not None else ""))

    out = {
        "n_samples": len(refs),
        "count": len(refs),
        "sum_xd": sum_xd,
        "sum_base": sum_base,
        "prompt": args.prompt,
        "xd_ckpt": args.xd_ckpt,
        "xd_lora": args.xd_lora,
        "shard": {"idx": args.shard_idx, "num": args.num_shards},
        "wer": {"baseline_meusli_prompt": wer_base, "xd": wer_xd},
        "delta_xd": (wer_xd - wer_base) if wer_base is not None else None,
    }
    out_path = Path(OUT_DIR) / (args.out or "wer_xd_lora_cv_slt.json")
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\n[Done] → {out_path}")


if __name__ == "__main__":
    main()
