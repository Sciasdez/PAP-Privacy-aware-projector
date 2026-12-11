"""
SLT 2026 — Family C K sweep.

Evaluates subspace rank K = 2, 5, 10, 20, 30, 50 on CV.
All computation uses the existing MEUSLI v2 Z cache — no GPU needed.

Results saved to: results/family_c_sweep_slt.json
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import sys

from slt_config import VENDOR; sys.path.insert(0, VENDOR)  # bundled whisper_anon, stage_sam_control

from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

# ── paths ─────────────────────────────────────────────────────────────────────

from slt_config import LABEL_ENC as LABEL_ENC_JSON  # noqa: E402  (bundled data/metadata/label_encoders.json)
from slt_config import CV_META_CSV as METADATA_CSV  # noqa: E402
# RST->AC cross-corpus stage cache (superseded setting, NOT shipped: the AC test
# labels are not redistributable). Optional: Figure 2a only uses the CV numbers.
# If the directory is absent, the RST emotion columns are skipped (written as null).
import os  # noqa: E402
RST_CACHE_DIR  = os.environ.get(
    "SLT_RST_AC_CACHE",
    "/workspace/ssepanta/SLAM-LLM/outputs/rst_train_ac_test_projector_emotion/stage_cache",
)
HAVE_RST = Path(RST_CACHE_DIR).is_dir()
from slt_config import Z_CACHE as Z_CACHE_BASE  # noqa: E402  (bundled data/z_cache)
from slt_config import OUT_DIR  # noqa: E402

K_VALUES       = [2, 5, 10, 20, 30, 50]
SEED           = 42
CV_TARGET      = "speaker_id"
CV_NONTARGETS  = ["gender", "age_group", "accent"]

import torch


def fit_probe(X_tr, y_tr):
    scaler = StandardScaler()
    clf    = LogisticRegression(max_iter=2000, C=1.0, n_jobs=-1, random_state=SEED)
    clf.fit(scaler.fit_transform(X_tr), y_tr)
    return scaler, clf


def probe_accuracy(scaler, clf, X_te, y_te) -> float:
    return float(clf.score(scaler.transform(X_te), y_te))


def probe_all_fresh(Z_tr, labels_tr, Z_te, labels_te) -> dict:
    return {
        attr: probe_accuracy(*fit_probe(Z_tr, y_tr), Z_te, labels_te[attr])
        for attr, y_tr in labels_tr.items()
    }


def compute_smsr(Z_clean_tr, labels_tr, Z_clean_te, Z_mit_te,
                 target, nontargets) -> dict:
    probes = {a: fit_probe(Z_clean_tr, labels_tr[a]) for a in [target] + nontargets}
    s, c   = probes[target]
    target_changed = (c.predict(s.transform(Z_clean_te)) !=
                      c.predict(s.transform(Z_mit_te)))
    per_attr      = {}
    all_preserved = np.ones(len(Z_clean_te), dtype=bool)
    for attr in nontargets:
        s, c = probes[attr]
        unchanged = (c.predict(s.transform(Z_clean_te)) ==
                     c.predict(s.transform(Z_mit_te)))
        per_attr[attr] = float((target_changed & unchanged).mean())
        all_preserved  &= unchanged
    return {
        "joint":         float((target_changed & all_preserved).mean()),
        "per_nontarget": per_attr,
    }


def fit_subspace(Z_tr, spk_labels, K):
    mu        = Z_tr.mean(0, keepdims=True)
    centroids = np.stack([Z_tr[spk_labels == s].mean(0)
                          for s in np.unique(spk_labels)])
    C         = centroids - mu
    _, S, Vt  = np.linalg.svd(C, full_matrices=False)
    V_K       = Vt[:K].T
    P         = V_K @ V_K.T
    explained = float((S[:K]**2).sum() / (S**2).sum())
    return P, mu, explained


def apply_subspace(Z, P, mu):
    Z_c = Z - mu
    return Z_c - Z_c @ P.T + mu


def load_cv_labels():
    with open(LABEL_ENC_JSON) as f:
        le = json.load(f)["encoders"]
    df = pd.read_csv(METADATA_CSV)
    df = df[df["speaker_id"].isin(le["speaker_id"])].copy()
    df["spk_label"]    = df["speaker_id"].map(le["speaker_id"])
    df["gender_label"] = df["gender"].map(le["gender"])
    df["age_label"]    = df["age_group"].map(le["age_group"])
    df["accent_label"] = df["accent"].map(le["accent"])
    df = df.dropna(subset=["spk_label","gender_label","age_label","accent_label"])
    df[["spk_label","gender_label","age_label","accent_label"]] = \
        df[["spk_label","gender_label","age_label","accent_label"]].astype(int)
    train_df = df[df["split"] == "train"].sample(
        n=min(8192, (df["split"] == "train").sum()), random_state=SEED)
    test_df  = df[df["split"] == "test"]

    def to_labels(sub):
        return {"speaker_id": sub["spk_label"].values,
                "gender":     sub["gender_label"].values,
                "age_group":  sub["age_label"].values,
                "accent":     sub["accent_label"].values}

    return to_labels(train_df), to_labels(test_df)


def load_rst_z(split):
    import torch
    pt = torch.load(f"{RST_CACHE_DIR}/{split}_projector.pt",
                    map_location="cpu", weights_only=False)
    feats, mask, emo = pt["feats"], pt["mask"], pt["emotion"]
    w = mask.float().unsqueeze(-1)
    Z = (feats * w).sum(1) / w.sum(1).clamp(min=1e-6)
    return Z.numpy().astype(np.float32), emo.numpy()


def main():
    z_base  = Path(Z_CACHE_BASE)
    out_dir = Path(OUT_DIR); out_dir.mkdir(parents=True, exist_ok=True)

    print("[1] Loading MEUSLI v2 Z cache...")
    v2      = np.load(z_base / "cv_meusli_v2.npz")
    Z_tr    = v2["Z_tr"].astype(np.float64)
    Z_te    = v2["Z_te"].astype(np.float64)
    print(f"    Z_tr={Z_tr.shape}  Z_te={Z_te.shape}")

    print("[2] Loading CV labels...")
    tr_labels, te_labels = load_cv_labels()

    if HAVE_RST:
        print("[3] Loading RST→AC stage cache...")
        Z_rst_tr, y_rst_tr = load_rst_z("train")
        Z_rst_te, y_rst_te = load_rst_z("test")
        rst_base = probe_accuracy(
            *fit_probe(Z_rst_tr.astype(np.float64), y_rst_tr),
            Z_rst_te.astype(np.float64), y_rst_te)
        print(f"    RST emotion baseline: {rst_base:.1%}")
    else:
        rst_base = None
        print(f"[3] RST→AC stage cache not found ({RST_CACHE_DIR}): skipping the RST "
              f"emotion columns (not used by Figure 2a). Set SLT_RST_AC_CACHE to include them.")

    print("[4] MEUSLI v2 baseline CV probe...")
    v2_cv = probe_all_fresh(Z_tr, tr_labels, Z_te, te_labels)
    for attr, acc in v2_cv.items():
        print(f"    {attr:12s}: {acc:.1%}")

    results = {}
    attrs   = ["speaker_id", "gender", "age_group", "accent"]

    for K in K_VALUES:
        print(f"\n[K={K}] Fitting subspace and probing...")
        P, mu, explained = fit_subspace(Z_tr, tr_labels["speaker_id"], K)
        Z_fc_tr = apply_subspace(Z_tr, P, mu)
        Z_fc_te = apply_subspace(Z_te, P, mu)

        cv_res = probe_all_fresh(Z_fc_tr, tr_labels, Z_fc_te, te_labels)
        smsr   = compute_smsr(Z_tr, tr_labels, Z_te, Z_fc_te,
                              CV_TARGET, CV_NONTARGETS)

        # RST emotion (optional, see HAVE_RST)
        if HAVE_RST:
            Z_rst_fc_tr = apply_subspace(Z_rst_tr.astype(np.float64), P, mu)
            Z_rst_fc_te = apply_subspace(Z_rst_te.astype(np.float64), P, mu)
            rst_fc = probe_accuracy(
                *fit_probe(Z_rst_fc_tr, y_rst_tr), Z_rst_fc_te, y_rst_te)
        else:
            rst_fc = None

        for attr, acc in cv_res.items():
            print(f"    {attr:12s}: {acc:.1%}  (Δ {acc - v2_cv[attr]:+.1%})")
        print(f"    SMSR joint:   {smsr['joint']:.3f}")
        if HAVE_RST:
            print(f"    RST emotion:  {rst_fc:.1%}  (Δ {rst_fc - rst_base:+.1%})")
        print(f"    Explained var: {explained:.1%}")

        results[K] = {
            "explained_variance": explained,
            "cv":                  cv_res,
            "delta_vs_v2":         {a: cv_res[a] - v2_cv[a] for a in v2_cv},
            "smsr_joint":          smsr["joint"],
            "smsr_per_attr":       smsr["per_nontarget"],
            "rst_emotion":         float(rst_fc) if HAVE_RST else None,
            "rst_emotion_delta":   float(rst_fc - rst_base) if HAVE_RST else None,
        }

    out_data = {
        "K_values":             K_VALUES,
        "meusli_v2_baseline":   v2_cv,
        "rst_emotion_baseline": float(rst_base) if HAVE_RST else None,
        "sweep":                {str(k): v for k, v in results.items()},
    }
    out_path = out_dir / "family_c_sweep_slt.json"
    with open(out_path, "w") as f:
        json.dump(out_data, f, indent=2)
    print(f"\n[Done] Results → {out_path}")

    print("\n" + "="*72)
    print("Family C K Sweep — CV")
    print("="*72)
    print(f"{'K':<6}", end="")
    for a in attrs:
        print(f"  {a[:8]:>8}", end="")
    print(f"  {'SMSR':>6}  {'RST_emo':>7}  {'Expl_var':>8}")
    print("-"*72)
    print(f"{'v2'::<6}", end="")
    for a in attrs:
        print(f"  {v2_cv[a]:>7.1%}", end="")
    rst_txt = f"{rst_base:>7.1%}" if rst_base is not None else f"{'n/a':>7}"
    print(f"  {'—':>6}  {rst_txt}  {'—':>8}")
    for K, r in results.items():
        print(f"{K:<6}", end="")
        for a in attrs:
            print(f"  {r['cv'][a]:>7.1%}", end="")
        rst_txt = f"{r['rst_emotion']:>7.1%}" if r['rst_emotion'] is not None else f"{'n/a':>7}"
        print(f"  {r['smsr_joint']:>6.3f}  {rst_txt}  {r['explained_variance']:>7.1%}")
    print("="*72)


if __name__ == "__main__":
    main()
