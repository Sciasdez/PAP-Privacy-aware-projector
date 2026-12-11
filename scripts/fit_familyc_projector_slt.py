"""
Family C (VoicePrivacy subspace projection) folded into the projector — the
LoRA-fair analogue of fit_leace_projector_slt.py.

WHY (2026-06-30, reviewer fairness point): PAP reports WER *after* a decoder
LoRA re-fit, whereas Family C is evaluated with the deployed v2 LoRA, so the
PAP-vs-Family-C WER gap is confounded by the re-fit, not just the erasure.
To compare fairly we give Family C the SAME treatment: fold its subspace
removal into projector.linear2, FREEZE the projector, and re-fit only the
decoder LoRA (refit_lora_leace_slt.py, which is projector-agnostic). The
privacy numbers are unchanged — the subspace removal is identical to
eval_wer_cv_ksweep_slt.py — only WER moves.

METHOD (matches eval_wer_cv_ksweep_slt.py exactly so the K=20 privacy point is
reproduced). On clean pooled Z_tr with the seed-42, 8192-row CV speaker labels:
    mu        = mean(Z_tr)
    centroids = per-speaker mean(Z_tr) - mu
    V_K       = top-K right singular vectors of centroids   (K=20 in the paper)
    P_fc      = V_K V_K^T      (the removed attribute subspace)
    Z~        = (Z - mu)(I - P_fc) + mu = (I - P_fc) Z + P_fc mu   (column form)
Fold the affine map into projector.linear2 (per-frame; pooling is linear, so
mean_t((I-P)Z[t] + P mu) = (I-P)(pooled Z) + P mu reproduces the pooled-probe
target exactly), in the SAME convention as fit_leace_projector_slt.py:
    keep P := I - P_fc ;   removed A := P_fc
    linear2.weight' = P @ Wl ;   linear2.bias' = P @ bl + A @ mu

Run (CPU is fine; projector load needs the ckpt path):
  python3 "/workspace/ssepanta/SLT 2026/src/fit_familyc_projector_slt.py" \\
      --clean_z   /workspace/ssepanta/SLT 2026/results/z_cache/cv_meusli_v2.npz \\
      --meusli_ckpt /workspace/.cache/huggingface/hub/models--SpeechTek--MEUSLI_projector_v2/snapshots/5db38c6547f102734db9e4f52fd5f619fd04287d/model.pt \\
      --K 20 \\
      --out /workspace/ssepanta/vpc2026/checkpoints/meusli_d_familyc_k20/projector_familyc_k20.pt

Output: projector_familyc_k20.pt (drop-in for refit_lora_leace_slt.py --leace_proj
and eval_wer_xd_lora_slt.py --xd_ckpt) + familyc_meta.json.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

import sys
sys.path.insert(0, "/workspace/ssepanta/vpc2026")
sys.path.insert(0, str(Path(__file__).parent))

from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

# Reuse the EXACT seed-42 / 8192-row CV speaker-label selection that both
# fit_leace_projector_slt.py and eval_wer_cv_ksweep_slt.py use, so the centroid
# subspace (and hence the K=20 privacy point) is reproduced bit-for-bit.
from fit_leace_projector_slt import aligned_train_labels

SEED = 42


def fit_familyc(X: np.ndarray, y: np.ndarray, K: int):
    """VoicePrivacy Family C subspace removal as an affine eraser.

    Returns (P, A, mu, rank) with the fit_leace convention:
        r' = P r + A mu,   P = I - V_K V_K^T (keep),   A = V_K V_K^T (removed).
    Mirrors eval_wer_cv_ksweep_slt.py's centroid SVD exactly.
    """
    X = X.astype(np.float64)
    d = X.shape[1]
    mu = X.mean(axis=0)
    centroids = np.stack([X[y == s].mean(0) for s in np.unique(y)]) - mu
    _, _, Vt = np.linalg.svd(centroids, full_matrices=False)
    rank = int(min(K, Vt.shape[0]))
    V_K = Vt[:rank].T                          # (d x rank)
    A = V_K @ V_K.T                            # removed subspace projector
    P = np.eye(d) - A                          # keep
    return P, A, mu, rank


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--clean_z", required=True,
                    help="cv_meusli_v2.npz with Z_tr/Z_te (clean pooled Z)")
    ap.add_argument("--meusli_ckpt", required=True)
    ap.add_argument("--K", type=int, default=20,
                    help="Subspace rank (paper CV operating point: K=20)")
    ap.add_argument("--out", required=True,
                    help="Output projector_familyc_kNN.pt path")
    args = ap.parse_args()

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    print("[1] Loading clean pooled Z + aligned speaker labels...")
    npz = np.load(args.clean_z)
    Z_tr = npz["Z_tr"]
    y_tr, n_classes = aligned_train_labels()
    assert len(y_tr) == len(Z_tr), \
        f"label/Z misalignment: {len(y_tr)} labels vs {len(Z_tr)} Z rows"
    print(f"    Z_tr {Z_tr.shape}  n_speakers={n_classes}")

    print(f"[2] Fitting Family C subspace (K={args.K})...")
    P, A, mu, rank = fit_familyc(Z_tr, y_tr, args.K)
    print(f"    removed subspace rank = {rank}; ||A||_F={np.linalg.norm(A):.3f}")

    # ── Sanity: linear probe on clean vs subspace-removed train Z ────────────
    def probe_acc(X, desc):
        sc = StandardScaler().fit(X)
        clf = LogisticRegression(max_iter=2000, C=1.0, n_jobs=-1,
                                 random_state=SEED).fit(sc.transform(X), y_tr)
        acc = float(clf.score(sc.transform(X), y_tr))
        print(f"    [{desc}] train linear-probe spk acc = {acc:.4f} "
              f"(chance={1.0 / n_classes:.4f})")
        return acc

    def remove(X):
        return (X.astype(np.float64) - mu) @ P.T + mu   # P symmetric

    print("[3] Sanity probe (train set)...")
    acc_clean  = probe_acc(Z_tr, "clean")
    acc_removed = probe_acc(remove(Z_tr), "Family-C-removed")

    print("[4] Folding subspace removal into projector.linear2...")
    from whisper_anon.meusli_d.model import MeusliDProjector
    proj = MeusliDProjector.from_meusli_checkpoint(args.meusli_ckpt)
    Pt  = torch.from_numpy(P).float()
    At  = torch.from_numpy(A).float()
    mut = torch.from_numpy(mu).float()
    Wl  = proj.linear2.weight.data.clone()
    bl  = proj.linear2.bias.data.clone()
    proj.linear2.weight.data = Pt @ Wl
    proj.linear2.bias.data   = Pt @ bl + At @ mut
    torch.save(proj.state_dict(), out_path)
    print(f"    Saved Family C projector -> {out_path}")

    meta = {
        "method": f"Family C (VoicePrivacy subspace, K={rank}) folded into projector.linear2",
        "clean_z": args.clean_z, "meusli_ckpt": args.meusli_ckpt,
        "n_speakers": n_classes, "K": rank,
        "sanity_train_probe": {"clean": acc_clean, "removed": acc_removed,
                               "chance": 1.0 / n_classes},
    }
    with open(out_path.parent / "familyc_meta.json", "w") as f:
        json.dump(meta, f, indent=2)
    print(f"[Done] meta -> {out_path.parent / 'familyc_meta.json'}")
    print("  Next: refit_lora_leace_slt.py --leace_proj <this> (re-fit LoRA), "
          "then eval_wer_xd_lora_slt.py --xd_ckpt <this> --xd_lora lora_best.pt.")


if __name__ == "__main__":
    main()
