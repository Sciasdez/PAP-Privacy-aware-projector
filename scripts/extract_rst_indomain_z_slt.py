"""
Extract clean baseline pooled Z for the RST *in-domain* test split (752 utts),
using the SAME 10s-crop / mean-pool convention and the SAME clean v2 MEUSLI
projector that produced the cached RST-train Z (rst_meusli_v2.npz Z_tr). This is
the linchpin for the RST->RST in-domain affective evaluation (replacing the
degenerate RST->AC cross-corpus setting in Table V).

The in-domain train rows are byte-identical (audio_path order) to the
rst_train_ac_test train rows, so rst_meusli_v2.npz Z_tr already aligns with the
in-domain train labels; only the 752-utt in-domain TEST needs extracting here.

Run inside container (GPU for Whisper):
  CUDA_VISIBLE_DEVICES=0 python3 \\
    "/workspace/ssepanta/SLT 2026/src/extract_rst_indomain_z_slt.py" \\
      --split test --device cuda:0

Output: results/z_cache/rst_indomain_<split>_meusli_v2.npz  (key: Z, shape (n,2048))
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch

import sys
sys.path.insert(0, "/workspace/ssepanta/vpc2026")

from slt_config import RST_META_CSV as CSV  # noqa: E402
MEUSLI_CKPT = ("/workspace/.cache/huggingface/hub/"
               "models--SpeechTek--MEUSLI_projector_v2/snapshots/"
               "5db38c6547f102734db9e4f52fd5f619fd04287d/model.pt")
Z_CACHE = "/workspace/ssepanta/SLT 2026/results/z_cache"
SR = 16_000
MAX_SAMPLES = SR * 10
BATCH_SIZE = 16


@torch.no_grad()
def extract_z(paths, feat_ext, projector, device, desc=""):
    from whisper_anon.utils import load_audio
    all_z, total = [], len(paths)
    for i in range(0, total, BATCH_SIZE):
        chunk = paths[i: i + BATCH_SIZE]
        wavs = []
        for p in chunk:
            try:
                w = load_audio(p, target_sr=SR)
                w = (w.squeeze() if isinstance(w, torch.Tensor)
                     else torch.from_numpy(np.array(w).squeeze().astype("float32")))
                w = w[:MAX_SAMPLES]
            except Exception as exc:
                print(f"\n  [warn] {Path(p).name}: {exc}")
                w = torch.zeros(SR * 3)
            wavs.append(w)
        max_len = max(len(w) for w in wavs)
        batch = torch.zeros(len(wavs), max_len)
        for j, w in enumerate(wavs):
            batch[j, :len(w)] = w
        E = feat_ext.extract_E(batch.to(device))
        Z = projector(E)
        all_z.append(Z.mean(dim=1).cpu().numpy().astype(np.float32))
        print(f"  [{desc}] {min(i + BATCH_SIZE, total)}/{total}", end="\r")
    print()
    return np.concatenate(all_z, axis=0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="test", choices=["test", "dev", "train"])
    ap.add_argument("--device", default="cuda:0")
    args = ap.parse_args()

    df = pd.read_csv(CSV)
    sub = df[df["split"] == args.split].reset_index(drop=True)
    paths = sub["audio_path"].tolist()
    print(f"[1] in-domain {args.split}: {len(paths)} utts "
          f"({sub['speaker_id'].nunique()} speakers, "
          f"{sub['emotion'].nunique()} emotions)")

    from whisper_anon.feature_extraction import ContentFeatureExtractor
    from whisper_anon.meusli_d.model import MeusliDProjector
    print("[2] Loading Whisper encoder + clean v2 MEUSLI projector...")
    feat_ext = ContentFeatureExtractor(device=args.device, freeze=True)
    proj = MeusliDProjector.from_meusli_checkpoint(MEUSLI_CKPT).to(args.device).eval()

    print("[3] Extracting pooled Z (10s crop, mean-pool)...")
    Z = extract_z(paths, feat_ext, proj, args.device, desc=args.split)
    print(f"    Z shape = {Z.shape}")

    out = Path(Z_CACHE) / f"rst_indomain_{args.split}_meusli_v2.npz"
    np.savez_compressed(out, Z=Z)
    print(f"[Done] -> {out}")


if __name__ == "__main__":
    main()
