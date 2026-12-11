"""
Family C (emotion, K=6) folded into the projector — the emotion analogue of
fit_familyc_projector_slt.py (which does CV speaker, K=20). Needed for the
emotion ±LoRA fairness cells of the in-domain Table V: fold the emotion-centroid
subspace removal into projector.linear2, freeze it, and re-fit the decoder LoRA
(refit_lora_leace_slt.py, on CV data) so we can compare Family C ±LoRA on WER
exactly as in the CV setting.

Subspace matches eval_adaptive_smsr_rst_indomain_slt.py / eval_wer_rst_indomain_slt.py:
  centroids of clean RST-train Z by emotion, top-K=6 PCA (=C-1 for 7 classes),
  P = V_K V_K^T ; keep = I - P ; fold  linear2.weight' = (I-P) Wl,
  linear2.bias' = (I-P) bl + P mu.

Run (CPU):
  python3 "/workspace/ssepanta/SLT 2026/src/fit_familyc_projector_emotion_slt.py" \\
      --clean_z /workspace/ssepanta/SLT 2026/results/z_cache/rst_meusli_v2.npz \\
      --rst_csv /workspace/ssepanta/SLAM-LLM/examples/sam_privacy/privacy_metadata_rst_indomain.csv \\
      --meusli_ckpt /workspace/.cache/huggingface/hub/models--SpeechTek--MEUSLI_projector_v2/snapshots/5db38c6547f102734db9e4f52fd5f619fd04287d/model.pt \\
      --out /workspace/ssepanta/vpc2026/checkpoints/meusli_d_familyc_emotion/projector_familyc_emotion_k6.pt
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

import sys
sys.path.insert(0, "/workspace/ssepanta/vpc2026")

K_EMOTION = 6


def fit_familyc_emotion(Z_tr, y_emo, K):
    mu = Z_tr.astype(np.float64).mean(0)
    cents = np.stack([Z_tr[y_emo == c].mean(0) for c in np.unique(y_emo)]) - mu
    _, _, Vt = np.linalg.svd(cents, full_matrices=False)
    rank = int(min(K, Vt.shape[0]))
    V_K = Vt[:rank].T
    A = V_K @ V_K.T            # removed subspace
    P = np.eye(Z_tr.shape[1]) - A
    return P, A, mu, rank


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--clean_z", required=True)
    ap.add_argument("--rst_csv", required=True)
    ap.add_argument("--meusli_ckpt", required=True)
    ap.add_argument("--K", type=int, default=K_EMOTION)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    out = Path(args.out); out.parent.mkdir(parents=True, exist_ok=True)

    Z_tr = np.load(args.clean_z)["Z_tr"]
    df = pd.read_csv(args.rst_csv)
    tr = df[df["split"] == "train"].reset_index(drop=True)
    emap = {e: i for i, e in enumerate(sorted(df["emotion"].unique()))}
    y_tr = tr["emotion"].map(emap).values.astype(np.int64)
    assert len(y_tr) == len(Z_tr), f"label/Z mismatch {len(y_tr)} vs {len(Z_tr)}"
    print(f"[1] Z_tr {Z_tr.shape}  emotions={len(emap)}")

    P, A, mu, rank = fit_familyc_emotion(Z_tr, y_tr, args.K)
    print(f"[2] emotion Family C rank={rank}  ||A||_F={np.linalg.norm(A):.3f}")

    from whisper_anon.meusli_d.model import MeusliDProjector
    proj = MeusliDProjector.from_meusli_checkpoint(args.meusli_ckpt)
    Pt = torch.from_numpy(P).float(); At = torch.from_numpy(A).float()
    mut = torch.from_numpy(mu).float()
    Wl = proj.linear2.weight.data.clone(); bl = proj.linear2.bias.data.clone()
    proj.linear2.weight.data = Pt @ Wl
    proj.linear2.bias.data = Pt @ bl + At @ mut
    torch.save(proj.state_dict(), out)
    json.dump({"method": f"Family C emotion K={rank} folded into projector.linear2",
               "K": rank, "clean_z": args.clean_z},
              open(out.parent / "familyc_emotion_meta.json", "w"), indent=2)
    print(f"[Done] -> {out}")


if __name__ == "__main__":
    main()
