"""
Build a CV (Common Voice) Whisper-E cache for CV-native [X-D] training.

Why: the first [X-D] LoRA run trained on LibriSpeech and its CV WER was inflated
by a LibriSpeech->CV domain shift (train lm 0.05 vs CV dev-lm 1.04; free-running
WER 8.6%->23%). MEUSLI's released LoRA was trained on CV, so training [X-D] on CV
keeps it on the eval manifold AND aligns the adversary's speaker space with the
evaluation probe.

This caches Whisper encoder features E (B,1500,1280) for the EXACT aligned set the
eval probe uses: the 4-attribute-filtered CV speakers (label_encoders.json, 71
classes), seed-42 sample of 8192 train clips — byte-identical selection to
cv_meusli_v2.npz Z_tr (eval_wer_cv_slt.py [4] / eval_adaptive_smsr_slt.py).

Output cache layout (mirrors the LibriSpeech meusli_d cache contract):
  {out_dir}/E/{idx:06d}.pt   — float16 (1500,1280) Whisper E
  {out_dir}/meta.json        — [{idx, E_path, transcript, spk_label, dur}]
  {out_dir}/info.json        — {n_speakers, n_clips, seed, n_train}

Run inside container (GPU for Whisper):
  CUDA_VISIBLE_DEVICES=0 python3 "/workspace/ssepanta/SLT 2026/src/build_cv_meusli_cache.py" \
      --csv       /workspace/ssepanta/SLAM-LLM/examples/sam_privacy/privacy_metadata_cv_stage.csv \
      --label_enc /workspace/ssepanta/SLAM-LLM/outputs/stage_sam_cv_projector_speakerid_real/label_encoders.json \
      --out_dir   /workspace/ssepanta/vpc2026/cache/cv_meusli_d \
      --n_train 8192 --device cuda:0
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, "/workspace/ssepanta/vpc2026")
sys.path.insert(0, "/workspace/ssepanta/SLAM-LLM/src")

SR = 16_000
WHISPER_FRAMES = 1500   # Whisper-large-v3-turbo output frames for a 30s window


def build_aligned_train(df: pd.DataFrame, le: dict, n_train: int, seed: int):
    """Reproduce the eval probe's aligned train selection EXACTLY (the same
    frame behind cv_meusli_v2.npz Z_tr and Table IV's 69-way probe)."""
    dfk = df[df["speaker_id"].isin(le["speaker_id"])].copy()
    dfk["spk_label"]    = dfk["speaker_id"].map(le["speaker_id"])
    dfk["gender_label"] = dfk["gender"].map(le["gender"])
    dfk["age_label"]    = dfk["age_group"].map(le["age_group"])
    dfk["accent_label"] = dfk["accent"].map(le["accent"])
    dfk = dfk.dropna(subset=["spk_label", "gender_label",
                             "age_label", "accent_label"])
    dfk["spk_label"] = dfk["spk_label"].astype(int)
    tr = dfk[dfk["split"] == "train"].sample(n=n_train, random_state=seed)
    return tr.reset_index(drop=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True)
    ap.add_argument("--label_enc", required=True)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--n_train", type=int, default=8192)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--device", default="cuda:0")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    (out_dir / "E").mkdir(parents=True, exist_ok=True)

    print("[1] Reproducing eval-aligned train selection...")
    df = pd.read_csv(args.csv)
    le = json.load(open(args.label_enc))["encoders"]
    tr = build_aligned_train(df, le, args.n_train, args.seed)
    n_speakers = len(le["speaker_id"])   # 71 (full probe head; some test-only)
    print(f"    {len(tr)} clips | {tr['spk_label'].nunique()} speakers present "
          f"| n_speakers head = {n_speakers}")

    from whisper_anon.feature_extraction import ContentFeatureExtractor
    from whisper_anon.utils import load_audio
    feat_ext = ContentFeatureExtractor(device=args.device, freeze=True)
    MAX_SAMPLES = SR * 30

    meta_path = out_dir / "meta.json"
    meta = json.load(open(meta_path)) if meta_path.exists() else []
    done = {e["idx"] for e in meta}
    print(f"[2] Extracting E ({len(done)} already cached)...")

    for i, row in tr.iterrows():
        if i in done:
            continue
        e_path = out_dir / "E" / f"{i:06d}.pt"
        transcript = str(row["transcript"]).lower().strip()
        if not transcript:
            continue
        try:
            w = load_audio(row["audio_path"], target_sr=SR)
            w = (w.squeeze() if isinstance(w, torch.Tensor)
                 else torch.from_numpy(np.array(w).squeeze().astype("float32")))
            dur = float(len(w)) / SR
            w = w[:MAX_SAMPLES]
            if len(w) < MAX_SAMPLES:                       # pad waveform to 30s
                w = torch.cat([w, torch.zeros(MAX_SAMPLES - len(w))])
            with torch.no_grad():
                E = feat_ext.extract_E(w.unsqueeze(0).to(args.device)).squeeze(0)
            if E.shape[0] >= WHISPER_FRAMES:
                E = E[:WHISPER_FRAMES]
            E = E.to(torch.float16).cpu().contiguous()      # (1500,1280) f16 ~3.8MB
            torch.save(E, e_path)
        except Exception as exc:
            print(f"  [warn] idx {i} ({Path(str(row['audio_path'])).name}): {exc}")
            continue

        meta.append({
            "idx": int(i),
            "E_path": str(e_path),
            "transcript": transcript,
            "spk_label": int(row["spk_label"]),
            "dur": dur,
        })
        if len(meta) % 500 == 0:
            json.dump(meta, open(meta_path, "w"))
            print(f"  [{len(meta)}/{len(tr)}] cached")

    json.dump(meta, open(meta_path, "w"))
    json.dump({"n_speakers": n_speakers, "n_clips": len(meta),
               "seed": args.seed, "n_train": args.n_train},
              open(out_dir / "info.json", "w"), indent=2)
    print(f"[Done] {len(meta)} clips cached -> {out_dir}  (n_speakers={n_speakers})")


if __name__ == "__main__":
    main()
