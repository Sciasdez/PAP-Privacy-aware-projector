"""
Emotion-targeted PAP/LEACE for the RST->AC (affective) setting --- Table V.

Mirrors fit_leace_projector_slt.py (the CV speaker eraser) but targets EMOTION:
fit the closed-form LEACE eraser on clean RST-train pooled Z with 7-class emotion
labels, fold it into the projector's final linear layer, and save an
emotion-erased projector. This is the properly-targeted PAP for the affective
setting (the previous Table V row was the speaker-targeted projector applied
untargeted, marked provisional).

Data (eval-convention clean pooled Z, so the folded projector stays consistent
with eval_xd_v3_probe's 10s-crop extraction):
  - rst_meusli_v2.npz  Z_tr (6016 RST-train), Z_te (288 AC-test)  [clean baseline]
  - stage_cache/{train,test}_projector.pt ["emotion"]            [aligned labels]

Built-in adaptive sanity: trains an emotion probe on the ERASED RST-train Z and
evaluates on the ERASED AC-test Z (the Table V adaptive protocol, cross-corpus),
so we see emotion suppression immediately without GPU.

Run inside container (CPU, seconds; emotion labels via mmap so the 14GB stage
cache is not fully loaded):
  python3 "/workspace/ssepanta/SLT 2026/src/fit_leace_emotion_slt.py" \\
      --clean_z   "/workspace/ssepanta/SLT 2026/results/z_cache/rst_meusli_v2.npz" \\
      --meusli_ckpt /workspace/.cache/huggingface/hub/models--SpeechTek--MEUSLI_projector_v2/snapshots/5db38c6547f102734db9e4f52fd5f619fd04287d/model.pt \\
      --out /workspace/ssepanta/vpc2026/checkpoints/meusli_d_leace_emotion/projector_leace_emotion.pt

Then (GPU) the full Table V AC row:
  eval_xd_v3_probe_slt.py --ckpt .../projector_leace_emotion.pt --tag leace_emotion
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

import sys
sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, "/workspace/ssepanta/vpc2026")

from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from fit_leace_projector_slt import fit_leace

STAGE_DIR = ("/workspace/ssepanta/SLAM-LLM/outputs/"
             "rst_train_ac_test_projector_emotion/stage_cache")
N_EMOTION = 7
SEED = 42


def load_emotion_labels():
    """Emotion labels aligned to rst_meusli_v2.npz Z_tr/Z_te order (same order the
    eval pairs them in). mmap avoids loading the multi-GB feats tensors."""
    tr = torch.load(f"{STAGE_DIR}/train_projector.pt", map_location="cpu",
                    weights_only=False, mmap=True)
    te = torch.load(f"{STAGE_DIR}/test_projector.pt", map_location="cpu",
                    weights_only=False, mmap=True)
    return tr["emotion"].numpy().astype(np.int64), te["emotion"].numpy().astype(np.int64)


def emo_probe_acc(Xtr, ytr, Xte, yte):
    sc = StandardScaler().fit(Xtr)
    clf = LogisticRegression(max_iter=2000, C=1.0, n_jobs=-1,
                             random_state=SEED).fit(sc.transform(Xtr), ytr)
    return float(clf.score(sc.transform(Xte), yte))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--clean_z", required=True,
                    help="rst_meusli_v2.npz (Z_tr=RST-train, Z_te=AC-test, clean)")
    ap.add_argument("--meusli_ckpt", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--ridge", type=float, default=1e-3)
    ap.add_argument("--rank", type=int, default=0, help="0=full (<=6 for 7 classes)")
    args = ap.parse_args()

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    print("[1] Loading clean RST-train / AC-test pooled Z + emotion labels...")
    npz = np.load(args.clean_z)
    Z_tr, Z_te = npz["Z_tr"], npz["Z_te"]
    y_tr, y_te = load_emotion_labels()
    assert len(y_tr) == len(Z_tr) and len(y_te) == len(Z_te), \
        f"align: {len(y_tr)}/{len(Z_tr)} tr, {len(y_te)}/{len(Z_te)} te"
    print(f"    RST-train {Z_tr.shape} | AC-test {Z_te.shape} | "
          f"{N_EMOTION} emotions, chance={1.0/N_EMOTION:.3f}")

    print("[2] Fitting emotion LEACE eraser (closed form)...")
    P, A, mu, rank = fit_leace(Z_tr, y_tr, N_EMOTION, ridge=args.ridge,
                               max_rank=args.rank)
    print(f"    erased rank = {rank}")

    def erase(X):
        return (X.astype(np.float64) - mu) @ P.T + mu

    print("[3] Adaptive emotion sanity (cross-corpus RST->AC)...")
    clean = emo_probe_acc(Z_tr, y_tr, Z_te, y_te)
    eras  = emo_probe_acc(erase(Z_tr), y_tr, erase(Z_te), y_te)
    print(f"    emotion acc  clean {clean:.3f} -> erased {eras:.3f}  "
          f"(chance {1.0/N_EMOTION:.3f})")

    print("[4] Folding into projector.linear2...")
    from whisper_anon.meusli_d.model import MeusliDProjector
    proj = MeusliDProjector.from_meusli_checkpoint(args.meusli_ckpt)
    Pt = torch.from_numpy(P).float(); At = torch.from_numpy(A).float()
    mut = torch.from_numpy(mu).float()
    Wl = proj.linear2.weight.data.clone(); bl = proj.linear2.bias.data.clone()
    proj.linear2.weight.data = Pt @ Wl
    proj.linear2.bias.data   = Pt @ bl + At @ mut
    torch.save(proj.state_dict(), out_path)
    json.dump({"method": "emotion LEACE folded into projector.linear2",
               "n_classes": N_EMOTION, "erased_rank": rank, "ridge": args.ridge,
               "adaptive_emotion": {"clean": clean, "erased": eras,
                                    "chance": 1.0 / N_EMOTION}},
              open(out_path.parent / "leace_emotion_meta.json", "w"), indent=2)
    print(f"    saved -> {out_path}")
    print(f"\n  emotion {clean:.3f} -> {eras:.3f}. Next (GPU): eval_xd_v3_probe_slt.py "
          f"--ckpt {out_path} --tag leace_emotion  (full Table V AC row + SMSR).")


if __name__ == "__main__":
    main()
