"""
[X-D] via LEACE — closed-form linear speaker erasure folded into the projector.

WHY (2026-06-16): adversarial training (entropy-confusion AND, per the literature,
gradient reversal) leaves speaker info that a retrained LINEAR probe recovers — our
cv_ep015/ep020 spk=0.756/0.764 ≈ undefended. Our evaluation attacker (Table IV
adaptive protocol) is a LINEAR logistic regression on pooled Z. LEACE (Belrose et
al., NeurIPS 2023, "Perfect linear concept erasure in closed form") provably
prevents EVERY linear classifier from recovering the concept, while changing the
embedding as little as possible (least-squares optimal). It is matched to our exact
threat model and is closed-form (no adversarial instability, seconds to fit).

METHOD
  Fit the LEACE eraser on clean pooled Z (cv_meusli_v2.npz Z_tr — the SAME 10s-crop
  representation the eval probe uses) with 69-way speaker labels:
      r' = P (r - mu) + mu,   P = I - Wp @ U U^T @ W
  where W = Sigma_XX^{-1/2} (whitening), Wp = Sigma_XX^{1/2}, and U is an
  orthonormal basis of colspace(W @ Sigma_XZ) (rank <= 68: 69 speakers with complete labels -- 2 of
  the 71 encoder IDs lack a gender label and are dropped).

  Fold the affine eraser into projector.linear2 so the projector itself emits the
  erased Z and stays a single linear MEUSLI-style module (no extra inference op):
      r = Wl h + bl   (per frame)  ->   r' = P r + A mu     (A = I - P)
      linear2.weight' = P @ Wl ;   linear2.bias' = P @ bl + A @ mu
  Because pooling is linear, mean_t(P Z[t] + A mu) = P (pooled Z) + A mu, so
  per-frame folding erases the pooled-probe target exactly.

  The projector is then FROZEN; only the co-LoRA is re-fit (refit_lora_leace_slt.py)
  so the decoder learns to read the cleaned Z WITHOUT moving Z back toward
  speaker-informative — the erasure guarantee is preserved by construction.

Run inside container (CPU is fine for the fit; projector load needs the ckpt path):
  python3 "/workspace/ssepanta/SLT 2026/src/fit_leace_projector_slt.py" \\
      --clean_z   /workspace/ssepanta/SLT 2026/results/z_cache/cv_meusli_v2.npz \\
      --meusli_ckpt /workspace/.cache/huggingface/hub/models--SpeechTek--MEUSLI_projector_v2/snapshots/5db38c6547f102734db9e4f52fd5f619fd04287d/model.pt \\
      --out /workspace/ssepanta/vpc2026/checkpoints/meusli_d_leace/projector_leace.pt

Output: projector_leace.pt (drop-in for eval_xd_v3_probe_slt --ckpt /
eval_wer_xd_lora_slt --xd_ckpt) + leace_meta.json (rank, sanity probe acc).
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

from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from slt_config import CV_META_CSV, LABEL_ENC  # noqa: E402  (repo-relative paths)
SEED        = 42
N_TRAIN     = 8192


def aligned_train_labels() -> np.ndarray:
    """Reproduce eval_xd_v3_probe_slt's CV train selection EXACTLY so the speaker
    labels are row-aligned with cv_meusli_v2.npz Z_tr (same filter/dropna/sample)."""
    with open(LABEL_ENC) as f:
        le = json.load(f)["encoders"]
    df = pd.read_csv(CV_META_CSV)
    df = df[df["speaker_id"].isin(le["speaker_id"])].copy()
    df["spk"]    = df["speaker_id"].map(le["speaker_id"])
    df["gender"] = df["gender"].map(le["gender"])
    df["age"]    = df["age_group"].map(le["age_group"])
    df["accent"] = df["accent"].map(le["accent"])
    df = df.dropna(subset=["spk", "gender", "age", "accent"])
    for c in ["spk", "gender", "age", "accent"]:
        df[c] = df[c].astype(int)
    tr = df[df["split"] == "train"].sample(n=N_TRAIN, random_state=SEED)
    return tr["spk"].values.astype(np.int64), len(le["speaker_id"])


def fit_leace(X: np.ndarray, y: np.ndarray, n_classes: int,
              ridge: float = 1e-3, max_rank: int = 0):
    """Closed-form LEACE eraser. Returns (P, A, mu, rank) as float64 arrays.

    r' = P (r - mu) + mu = P r + A mu,   A = I - P.

    max_rank > 0 truncates the erased subspace to the top-`max_rank` speaker
    directions (largest singular values of W*Sigma_xz). This gives a partial
    eraser for the privacy--utility rank sweep; 0 = full erasure (<= C-1 dims).
    """
    X = X.astype(np.float64)
    N, d = X.shape
    mu = X.mean(axis=0)
    Xc = X - mu

    # One-hot, centered concept matrix Z  (N x n_classes)
    Oneh = np.zeros((N, n_classes), dtype=np.float64)
    Oneh[np.arange(N), y] = 1.0
    Zc = Oneh - Oneh.mean(axis=0)

    Sxx = (Xc.T @ Xc) / N                      # (d x d)
    Sxz = (Xc.T @ Zc) / N                      # (d x k)

    # Symmetric whitening via eigendecomposition (ridge for stability)
    evals, evecs = np.linalg.eigh(Sxx)
    evals = np.clip(evals, 0.0, None)
    inv_sqrt = 1.0 / np.sqrt(evals + ridge)
    sqrt     = np.sqrt(evals + ridge)
    W  = (evecs * inv_sqrt) @ evecs.T          # Sigma^{-1/2}
    Wp = (evecs * sqrt) @ evecs.T              # Sigma^{+1/2}

    # Orthonormal basis U of colspace(W @ Sxz); rank <= k-1
    M = W @ Sxz                                # (d x k)
    Um, sv, _ = np.linalg.svd(M, full_matrices=False)
    tol = sv.max() * max(M.shape) * np.finfo(np.float64).eps if sv.size else 0.0
    rank = int((sv > max(tol, 1e-9)).sum())
    if max_rank and max_rank < rank:
        rank = int(max_rank)                   # partial erasure (top-r directions)
    U = Um[:, :rank]                           # (d x rank)

    A = Wp @ (U @ (U.T @ W))                   # I - P  (the part we remove)
    P = np.eye(d) - A
    return P, A, mu, rank


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--clean_z", required=True,
                    help="cv_meusli_v2.npz with Z_tr/Z_te (clean pooled Z)")
    ap.add_argument("--meusli_ckpt", required=True)
    ap.add_argument("--out", required=True,
                    help="Output projector_leace.pt path")
    ap.add_argument("--ridge", type=float, default=1e-3)
    ap.add_argument("--rank", type=int, default=0,
                    help="Erase only the top-R speaker directions (0=full, <=C-1). "
                         "Use for the privacy--utility rank sweep.")
    args = ap.parse_args()

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    print("[1] Loading clean pooled Z + aligned speaker labels...")
    npz = np.load(args.clean_z)
    Z_tr, Z_te = npz["Z_tr"], npz["Z_te"]
    y_tr, n_classes = aligned_train_labels()
    assert len(y_tr) == len(Z_tr), \
        f"label/Z misalignment: {len(y_tr)} labels vs {len(Z_tr)} Z rows"
    print(f"    Z_tr {Z_tr.shape}  Z_te {Z_te.shape}  n_speakers={n_classes}")

    print("[2] Fitting LEACE eraser (closed form)...")
    P, A, mu, rank = fit_leace(Z_tr, y_tr, n_classes,
                               ridge=args.ridge, max_rank=args.rank)
    print(f"    erased subspace rank = {rank} (of {Z_tr.shape[1]} dims); "
          f"||A||_F={np.linalg.norm(A):.3f}")

    # ── Sanity: linear probe on clean vs erased train Z (eval protocol) ──────────
    def probe_acc(Xtr, Xte, desc):
        sc = StandardScaler().fit(Xtr)
        clf = LogisticRegression(max_iter=2000, C=1.0, n_jobs=-1,
                                 random_state=SEED).fit(sc.transform(Xtr), y_tr)
        acc = clf.score(sc.transform(Xtr), y_tr)   # train-set linear separability
        print(f"    [{desc}] train linear-probe spk acc = {acc:.4f} "
              f"(chance={1.0/n_classes:.4f})")
        return float(acc)

    def erase(X):
        return (X.astype(np.float64) - mu) @ P.T + mu   # P symmetric; r' = P(r-mu)+mu

    print("[3] Sanity probe (train set)...")
    acc_clean   = probe_acc(Z_tr, Z_tr, "clean")
    acc_erased  = probe_acc(erase(Z_tr), erase(Z_tr), "LEACE-erased")

    print("[4] Folding eraser into projector.linear2...")
    from whisper_anon.meusli_d.model import MeusliDProjector
    proj = MeusliDProjector.from_meusli_checkpoint(args.meusli_ckpt)
    Pt  = torch.from_numpy(P).float()
    At  = torch.from_numpy(A).float()
    mut = torch.from_numpy(mu).float()
    Wl  = proj.linear2.weight.data.clone()     # (2048, 2048)
    bl  = proj.linear2.bias.data.clone()        # (2048,)
    proj.linear2.weight.data = Pt @ Wl                       # P @ Wl
    proj.linear2.bias.data   = Pt @ bl + At @ mut            # P @ bl + A @ mu
    torch.save(proj.state_dict(), out_path)
    print(f"    Saved LEACE projector -> {out_path}")

    meta = {
        "method": "LEACE (Belrose 2023) folded into projector.linear2",
        "clean_z": args.clean_z, "meusli_ckpt": args.meusli_ckpt,
        "n_speakers": n_classes, "erased_rank": rank, "ridge": args.ridge,
        "sanity_train_probe": {"clean": acc_clean, "erased": acc_erased,
                               "chance": 1.0 / n_classes},
    }
    with open(out_path.parent / "leace_meta.json", "w") as f:
        json.dump(meta, f, indent=2)
    print(f"[Done] meta -> {out_path.parent / 'leace_meta.json'}")
    print(f"\n  CLEAN train spk probe : {acc_clean:.4f}")
    print(f"  ERASED train spk probe: {acc_erased:.4f}  (target ~{1.0/n_classes:.4f})")
    print("  Next: refit_lora_leace_slt.py (WER), then eval_xd_v3_probe_slt "
          "--ckpt projector_leace.pt for the held-out adaptive probe.")


if __name__ == "__main__":
    main()
