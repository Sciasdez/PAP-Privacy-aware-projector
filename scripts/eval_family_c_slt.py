"""
SLT 2026 — Family C (speaker subspace subtraction) evaluation.

Experiments:
  1. CV audio:   speaker_id, gender, age_group, accent  (fresh probe + SMSR)
  2. RST→AC:     emotion (fresh probe)

SMSR uses a fixed probe trained on clean Z, evaluated on Family-C Z.
Z features are cached to disk after first extraction.

Results saved to: results/family_c_slt.json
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

from whisper_anon.feature_extraction import ContentFeatureExtractor
from whisper_anon.meusli_d.model import MeusliDProjector
from whisper_anon.utils import load_audio

from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

# ── paths ─────────────────────────────────────────────────────────────────────

MEUSLI_V2_CKPT = (
    "/workspace/.cache/huggingface/hub/"
    "models--SpeechTek--MEUSLI_projector_v2/snapshots/"
    "5db38c6547f102734db9e4f52fd5f619fd04287d/model.pt"
)
SUBSPACE_NPZ   = "/workspace/ssepanta/vpc2026/reports/family_c/subspace_k20.npz"
METADATA_CSV   = "/workspace/ssepanta/SLAM-LLM/examples/sam_privacy/privacy_metadata_cv_stage.csv"
LABEL_ENC_JSON = (
    "/workspace/ssepanta/SLAM-LLM/outputs/"
    "stage_sam_cv_projector_speakerid_real/label_encoders.json"
)
RST_CACHE_DIR  = (
    "/workspace/ssepanta/SLAM-LLM/outputs/"
    "rst_train_ac_test_projector_emotion/stage_cache"
)
OUT_DIR      = "/workspace/ssepanta/SLT 2026/results"
Z_CACHE_FILE = "/workspace/ssepanta/SLT 2026/results/z_cache/cv_meusli_v2.npz"

SR          = 16_000
MAX_SAMPLES = SR * 10
BATCH_SIZE  = 16
N_TRAIN_MAX = 8_192
SEED        = 42

CV_TARGET       = "speaker_id"
CV_NONTARGETS   = ["gender", "age_group", "accent"]


# ── Family C projection ───────────────────────────────────────────────────────

def apply_family_c(Z: np.ndarray, P: np.ndarray, mu: np.ndarray) -> np.ndarray:
    Z_c = Z - mu
    return Z_c - Z_c @ P.T + mu


# ── probing helpers ───────────────────────────────────────────────────────────

def fit_probe(X_tr: np.ndarray, y_tr: np.ndarray):
    """Fit and return (scaler, clf)."""
    scaler = StandardScaler()
    clf = LogisticRegression(max_iter=2000, C=1.0, n_jobs=-1, random_state=SEED)
    clf.fit(scaler.fit_transform(X_tr), y_tr)
    return scaler, clf


def probe_accuracy(scaler, clf, X_te: np.ndarray, y_te: np.ndarray) -> float:
    return float(clf.score(scaler.transform(X_te), y_te))


def probe_all_fresh(Z_tr: np.ndarray, labels_tr: dict,
                    Z_te: np.ndarray, labels_te: dict) -> dict:
    """Fresh probe per attribute: train on Z_tr, evaluate on Z_te."""
    return {
        attr: probe_accuracy(*fit_probe(Z_tr, y_tr), Z_te, labels_te[attr])
        for attr, y_tr in labels_tr.items()
    }


def compute_smsr(
    Z_clean_tr: np.ndarray,
    labels_tr: dict,
    Z_clean_te: np.ndarray,
    Z_mit_te: np.ndarray,
    target: str,
    nontargets: list[str],
) -> dict:
    """
    SMSR per Odyssey definition (sam_multitask_attribute_masking.py):
      target_changed    = probe(Z_clean_te) != probe(Z_mit_te)
      non-tgt preserved = probe(Z_clean_te) == probe(Z_mit_te)  [prediction unchanged]
    Probe trained on Z_clean_tr (fixed probe).

    Returns:
      joint         : P(target changed AND all non-targets unchanged)
      per_nontarget : {attr: P(target changed AND attr unchanged)}  for each non-target
    """
    probes = {
        attr: fit_probe(Z_clean_tr, labels_tr[attr])
        for attr in [target] + nontargets
    }
    s, c = probes[target]
    target_changed = (c.predict(s.transform(Z_clean_te)) !=
                      c.predict(s.transform(Z_mit_te)))

    per_attr = {}
    all_preserved = np.ones(len(Z_clean_te), dtype=bool)
    for attr in nontargets:
        s, c = probes[attr]
        unchanged = (c.predict(s.transform(Z_clean_te)) ==
                     c.predict(s.transform(Z_mit_te)))
        per_attr[attr] = float((target_changed & unchanged).mean())
        all_preserved &= unchanged

    return {
        "joint":          float((target_changed & all_preserved).mean()),
        "per_nontarget":  per_attr,
    }


# ── audio extraction ──────────────────────────────────────────────────────────

@torch.no_grad()
def extract_z(paths, feat_ext, projector, device, desc=""):
    all_z = []
    total = len(paths)
    for i in range(0, total, BATCH_SIZE):
        chunk = paths[i : i + BATCH_SIZE]
        wavs = []
        for p in chunk:
            try:
                w = load_audio(p, target_sr=SR)
                w = w.squeeze() if isinstance(w, torch.Tensor) else torch.from_numpy(
                    np.array(w).squeeze().astype("float32"))
                w = w[:MAX_SAMPLES]
            except Exception as exc:
                print(f"\n  [warn] {Path(p).name}: {exc}")
                w = torch.zeros(SR * 3)
            wavs.append(w)
        max_len = max(len(w) for w in wavs)
        batch = torch.zeros(len(wavs), max_len)
        for j, w in enumerate(wavs):
            batch[j, : len(w)] = w
        E = feat_ext.extract_E(batch.to(device))
        Z = projector(E)
        all_z.append(Z.mean(dim=1).cpu().numpy().astype(np.float32))
        print(f"  [{desc}] {min(i+BATCH_SIZE, total)}/{total}", end="\r")
    print()
    return np.concatenate(all_z, axis=0)


# ── CV data loading ───────────────────────────────────────────────────────────

def load_cv_data(n_train_max=N_TRAIN_MAX, seed=SEED):
    with open(LABEL_ENC_JSON) as f:
        le = json.load(f)["encoders"]
    spk_map    = le["speaker_id"]
    gender_map = le["gender"]
    age_map    = le["age_group"]
    accent_map = le["accent"]

    df = pd.read_csv(METADATA_CSV)
    df = df[df["speaker_id"].isin(spk_map)].copy()
    df["spk_label"]    = df["speaker_id"].map(spk_map)
    df["gender_label"] = df["gender"].map(gender_map)
    df["age_label"]    = df["age_group"].map(age_map)
    df["accent_label"] = df["accent"].map(accent_map)
    df = df.dropna(subset=["spk_label","gender_label","age_label","accent_label"])
    df[["spk_label","gender_label","age_label","accent_label"]] = (
        df[["spk_label","gender_label","age_label","accent_label"]].astype(int))

    train_df = df[df["split"]=="train"].sample(
        n=min(n_train_max, (df["split"]=="train").sum()), random_state=seed)
    test_df = df[df["split"]=="test"]

    def to_labels(sub):
        return {"speaker_id": sub["spk_label"].values,
                "gender":     sub["gender_label"].values,
                "age_group":  sub["age_label"].values,
                "accent":     sub["accent_label"].values}

    return (list(train_df["audio_path"]), to_labels(train_df),
            list(test_df["audio_path"]),  to_labels(test_df))


# ── RST stage cache ───────────────────────────────────────────────────────────

def load_rst_z(split: str):
    pt = torch.load(
        f"{RST_CACHE_DIR}/{split}_projector.pt",
        map_location="cpu", weights_only=False)
    feats, mask, emo = pt["feats"], pt["mask"], pt["emotion"]
    w = mask.float().unsqueeze(-1)
    Z = (feats * w).sum(1) / w.sum(1).clamp(min=1e-6)
    return Z.numpy().astype(np.float32), emo.numpy()


# ── main ──────────────────────────────────────────────────────────────────────

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--force_reextract", action="store_true")
    args = ap.parse_args()

    device  = args.device
    out_dir = Path(OUT_DIR);  out_dir.mkdir(parents=True, exist_ok=True)
    z_cache = Path(Z_CACHE_FILE); z_cache.parent.mkdir(parents=True, exist_ok=True)

    # ── 1. Load CV metadata (needed for centroid fitting) ─────────────────
    print("[1] Loading CV metadata...")
    tr_paths, tr_labels, te_paths, te_labels = load_cv_data()
    n_spk = len(set(tr_labels["speaker_id"]) | set(te_labels["speaker_id"]))
    print(f"    train={len(tr_paths)}, test={len(te_paths)}, n_speakers={n_spk}")

    # ── 2. Extract / load CV Z ────────────────────────────────────────────
    if not args.force_reextract and z_cache.exists():
        print(f"[3] Loading cached CV Z...")
        cached  = np.load(z_cache)
        Z_cv_tr = cached["Z_tr"]
        Z_cv_te = cached["Z_te"]
    else:
        print("[3] Extracting CV Z with MEUSLI v2...")
        feat_ext  = ContentFeatureExtractor(device=device, freeze=True)
        projector = MeusliDProjector.from_meusli_checkpoint(MEUSLI_V2_CKPT).to(device).eval()
        Z_cv_tr   = extract_z(tr_paths, feat_ext, projector, device, "train")
        Z_cv_te   = extract_z(te_paths, feat_ext, projector, device, "test")
        np.savez(z_cache, Z_tr=Z_cv_tr, Z_te=Z_cv_te)
        del projector; torch.cuda.empty_cache()
    print(f"    Z_tr={Z_cv_tr.shape}  Z_te={Z_cv_te.shape}")

    # ── 3b. Fit speaker subspace from CV centroids ────────────────────────
    print("[3b] Fitting speaker subspace from CV centroids (K=20)...")
    Z_tr64 = Z_cv_tr.astype(np.float64)
    Z_te64 = Z_cv_te.astype(np.float64)
    mu = Z_tr64.mean(0, keepdims=True)                       # (1, 2048)
    spk_ids = tr_labels["speaker_id"]
    centroids = np.stack([
        Z_tr64[spk_ids == s].mean(0) for s in np.unique(spk_ids)
    ])                                                        # (n_spk, 2048)
    C = centroids - mu
    _, S, Vt = np.linalg.svd(C, full_matrices=False)
    K = 20
    V_K = Vt[:K].T                                           # (2048, K)
    P   = V_K @ V_K.T                                        # (2048, 2048)
    explained = float((S[:K]**2).sum() / (S**2).sum())
    print(f"    K={K}, explained variance = {explained:.1%}")

    # ── 4. CV baseline (fresh probe on clean Z) ───────────────────────────
    print("[4] Probing MEUSLI v2 baseline on CV...")
    cv_baseline = probe_all_fresh(Z_tr64, tr_labels, Z_te64, te_labels)
    for attr, acc in cv_baseline.items():
        print(f"    {attr:12s}: {acc:.1%}")

    # ── 5. Family C Z ─────────────────────────────────────────────────────
    print("[5] Applying Family C K=20...")
    Z_fc_tr = apply_family_c(Z_tr64, P, mu)
    Z_fc_te = apply_family_c(Z_te64, P, mu)

    # ── 6. CV: fresh probe on Family C Z ─────────────────────────────────
    print("[6] Fresh probe on Family C CV Z...")
    cv_fc = probe_all_fresh(Z_fc_tr, tr_labels, Z_fc_te, te_labels)
    for attr, acc in cv_fc.items():
        print(f"    {attr:12s}: {acc:.1%}  (Δ {acc-cv_baseline[attr]:+.1%})")

    # ── 7. CV: SMSR (fixed probe on clean Z, evaluated on Family C Z) ─────
    print("[7] Computing CV SMSR for Family C...")
    smsr_cv = compute_smsr(Z_tr64, tr_labels, Z_te64, Z_fc_te,
                            CV_TARGET, CV_NONTARGETS)
    print(f"    SMSR joint:   {smsr_cv['joint']:.3f}")
    for attr, val in smsr_cv["per_nontarget"].items():
        print(f"    SMSR {attr:10s}: {val:.3f}")

    # ── 8. RST→AC emotion baseline ────────────────────────────────────────
    print("[8] Loading RST→AC stage cache...")
    Z_rst_tr, y_rst_tr = load_rst_z("train")
    Z_rst_te, y_rst_te = load_rst_z("test")
    rst_baseline = probe_accuracy(
        *fit_probe(Z_rst_tr.astype(np.float64), y_rst_tr),
        Z_rst_te.astype(np.float64), y_rst_te)
    print(f"    Emotion baseline: {rst_baseline:.1%}")

    # ── 9. RST→AC: fresh probe on Family C Z ─────────────────────────────
    print("[9] Family C on RST emotion Z...")
    Z_rst_fc_tr = apply_family_c(Z_rst_tr.astype(np.float64), P, mu)
    Z_rst_fc_te = apply_family_c(Z_rst_te.astype(np.float64), P, mu)
    rst_fc = probe_accuracy(
        *fit_probe(Z_rst_fc_tr, y_rst_tr), Z_rst_fc_te, y_rst_te)
    print(f"    Emotion after Family C: {rst_fc:.1%}  (Δ {rst_fc-rst_baseline:+.1%})")

    # ── 10. Save results ──────────────────────────────────────────────────
    results = {
        "method": "Family C",
        "K": 20,
        "explained_variance": explained,
        "n_train_cv": len(tr_paths),
        "n_test_cv":  len(te_paths),
        "n_speakers":  n_spk,
        "cv": {
            "meusli_v2_baseline":  cv_baseline,
            "family_c_fresh_probe": cv_fc,
            "delta": {a: cv_fc[a] - cv_baseline[a] for a in cv_baseline},
            "smsr_joint":      smsr_cv["joint"],
            "smsr_per_attr":   smsr_cv["per_nontarget"],
        },
        "rst_emotion": {
            "n_train": int(len(y_rst_tr)),
            "n_test":  int(len(y_rst_te)),
            "meusli_v2_baseline":   float(rst_baseline),
            "family_c_fresh_probe": float(rst_fc),
            "delta": float(rst_fc - rst_baseline),
        },
    }
    out_path = out_dir / "family_c_slt.json"
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\n[Done] Results → {out_path}")

    # ── summary ───────────────────────────────────────────────────────────
    print("\n" + "="*65)
    print("CV — Family C K=20")
    print("="*65)
    print(f"{'Attribute':<15} {'Baseline':>10} {'Family C':>10} {'Δ':>8}")
    print("-"*65)
    for attr in ["speaker_id","gender","age_group","accent"]:
        b, a = cv_baseline[attr], cv_fc[attr]
        print(f"{attr:<15} {b:>9.1%}  {a:>9.1%}  {a-b:>+7.1%}")
    print(f"\n  SMSR joint:   {smsr_cv['joint']:.3f}")
    for attr, val in smsr_cv["per_nontarget"].items():
        print(f"  SMSR {attr:10s}: {val:.3f}")
    print(f"\nRST→AC emotion: {rst_baseline:.1%} → {rst_fc:.1%}  (Δ {rst_fc-rst_baseline:+.1%})")
    print("="*65)


if __name__ == "__main__":
    main()
