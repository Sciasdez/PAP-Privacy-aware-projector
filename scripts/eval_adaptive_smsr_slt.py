"""
SLT 2026 — Adaptive SMSR computation.

Computes SMSR^adapt for Family C (K=20) and [X-D] ep049 on the CV biometric
setting (target = speaker_id, non-targets = gender, age_group, accent).

SMSR^adapt uses fresh probes trained on defended representations, evaluated
against ground-truth labels:

  SMSR^adapt(k) = (1/N) sum_i  1[ f_k^(1)(Z~_i) != y_k^i
                                AND forall j!=k: f_j^(1)(Z~_i) == y_j^i ]

This isolates real information loss from representational drift, unlike the
fixed-probe SMSR^fix (which penalises methods that move the representation
even when information is preserved).

Protocol:
  1. Reconstruct defended embeddings from cached Z (same as eval_*_slt.py).
  2. Retrain fresh probes on defended train Z with random_state=42.
  3. SANITY CHECK: verify retrained accuracies match Table IV within 0.1pp.
     Halt with a clear failure message if any of the 8 numbers disagrees.
  4. Collect per-sample predictions on defended test Z.
  5. Compute adaptive SMSR (joint + per-attribute breakdown).
  6. Save to results/adaptive_smsr_slt.json.

No GPU required — all Z caches exist on disk.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, "/workspace/ssepanta/vpc2026")

from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

# ── paths ──────────────────────────────────────────────────────────────────────

METADATA_CSV   = "/workspace/ssepanta/SLAM-LLM/examples/sam_privacy/privacy_metadata_cv_stage.csv"
LABEL_ENC_JSON = (
    "/workspace/ssepanta/SLAM-LLM/outputs/"
    "stage_sam_cv_projector_speakerid_real/label_encoders.json"
)
Z_CACHE_BASE   = "/workspace/ssepanta/SLT 2026/results/z_cache"
OUT_DIR        = "/workspace/ssepanta/SLT 2026/results"

SEED           = 42
N_TRAIN_MAX    = 8_192
TARGET         = "speaker_id"
NONTARGETS     = ["gender", "age_group", "accent"]
ATTRS          = [TARGET] + NONTARGETS

# Table IV reference values (fresh-probe accuracy, from paper)
TABLE_IV = {
    "family_c": {
        "speaker_id": 0.546,
        "gender":     0.826,
        "age_group":  0.673,
        "accent":     0.646,
    },
    "xd_ep049": {
        "speaker_id": 0.459,
        "gender":     0.839,
        "age_group":  0.753,
        "accent":     0.744,
    },
}
TOLERANCE_PP = 0.1  # percentage points


# ── helpers ────────────────────────────────────────────────────────────────────

def fit_probe(X_tr: np.ndarray, y_tr: np.ndarray):
    scaler = StandardScaler()
    clf = LogisticRegression(max_iter=2000, C=1.0, n_jobs=-1, random_state=SEED)
    clf.fit(scaler.fit_transform(X_tr), y_tr)
    return scaler, clf


def predict(scaler, clf, X: np.ndarray) -> np.ndarray:
    return clf.predict(scaler.transform(X))


def accuracy(preds: np.ndarray, labels: np.ndarray) -> float:
    return float((preds == labels).mean())


def compute_adaptive_smsr(probes: dict, Z_te: np.ndarray,
                          te_labels: dict) -> dict:
    """
    Adaptive SMSR: probes trained on defended Z, evaluated against ground-truth.
      target_flipped   = probe(Z~_i) != y_target_i
      nontarget_correct = probe(Z~_i) == y_nontarget_i  (for each j != k)
    """
    # target: prediction != ground truth
    s, c = probes[TARGET]
    target_flipped = (predict(s, c, Z_te) != te_labels[TARGET])

    per_attr = {}
    all_nontargets_correct = np.ones(len(Z_te), dtype=bool)
    for attr in NONTARGETS:
        s, c = probes[attr]
        correct = (predict(s, c, Z_te) == te_labels[attr])
        per_attr[attr] = {
            "preservation_rate": float(correct.mean()),
            "joint_smsr":        float((target_flipped & correct).mean()),
        }
        all_nontargets_correct &= correct

    joint = float((target_flipped & all_nontargets_correct).mean())
    target_flip_rate = float(target_flipped.mean())

    return {
        "joint":            joint,
        "target_flip_rate": target_flip_rate,
        "per_nontarget":    per_attr,
    }


# ── data loading ───────────────────────────────────────────────────────────────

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
        n=min(N_TRAIN_MAX, (df["split"] == "train").sum()), random_state=SEED)
    test_df  = df[df["split"] == "test"]

    def to_labels(sub):
        return {
            "speaker_id": sub["spk_label"].values,
            "gender":     sub["gender_label"].values,
            "age_group":  sub["age_label"].values,
            "accent":     sub["accent_label"].values,
        }
    return to_labels(train_df), to_labels(test_df)


def fit_subspace(Z_tr: np.ndarray, spk_labels: np.ndarray, K: int = 20):
    mu = Z_tr.mean(0, keepdims=True)
    centroids = np.stack([Z_tr[spk_labels == s].mean(0)
                          for s in np.unique(spk_labels)])
    C = centroids - mu
    _, _, Vt = np.linalg.svd(C, full_matrices=False)
    V_K = Vt[:K].T
    P = V_K @ V_K.T
    return P, mu


def apply_subspace(Z: np.ndarray, P: np.ndarray, mu: np.ndarray) -> np.ndarray:
    Z_c = Z - mu
    return Z_c - Z_c @ P.T + mu


# ── sanity check ───────────────────────────────────────────────────────────────

def sanity_check(method_key: str, probes: dict,
                 Z_te: np.ndarray, te_labels: dict) -> bool:
    ref = TABLE_IV[method_key]
    print(f"\n  {'Attribute':<12}  {'Retrained':>10}  {'Table IV':>10}  {'Δ (pp)':>8}  {'OK?':>5}")
    print(f"  {'-'*52}")
    passed = True
    for attr in ATTRS:
        s, c = probes[attr]
        acc = accuracy(predict(s, c, Z_te), te_labels[attr])
        ref_acc = ref[attr]
        delta_pp = (acc - ref_acc) * 100
        ok = abs(delta_pp) <= TOLERANCE_PP
        flag = "✓" if ok else "✗ FAIL"
        print(f"  {attr:<12}  {acc:>9.1%}  {ref_acc:>9.1%}  {delta_pp:>+7.2f}  {flag:>5}")
        if not ok:
            passed = False
    return passed


# ── main ───────────────────────────────────────────────────────────────────────

def main():
    z_base  = Path(Z_CACHE_BASE)
    out_dir = Path(OUT_DIR)
    out_dir.mkdir(parents=True, exist_ok=True)

    print("[1] Loading CV labels (seed=42, same as Table IV)...")
    tr_labels, te_labels = load_cv_labels()
    print(f"    train={len(tr_labels['speaker_id'])}, test={len(te_labels['speaker_id'])}")

    print("[2] Loading Z caches...")
    v2  = np.load(z_base / "cv_meusli_v2.npz")
    xd  = np.load(z_base / "cv_meusli_d_ep049.npz")
    Z_v2_tr = v2["Z_tr"].astype(np.float64)
    Z_v2_te = v2["Z_te"].astype(np.float64)
    Z_xd_tr = xd["Z_tr"].astype(np.float64)
    Z_xd_te = xd["Z_te"].astype(np.float64)
    print(f"    [X-proj] v2:  tr={Z_v2_tr.shape}  te={Z_v2_te.shape}")
    print(f"    [X-D] ep049:  tr={Z_xd_tr.shape}  te={Z_xd_te.shape}")

    print("[3] Building Family C K=20 defended embeddings (from [X-proj] Z)...")
    P, mu = fit_subspace(Z_v2_tr, tr_labels["speaker_id"], K=20)
    Z_fc_tr = apply_subspace(Z_v2_tr, P, mu)
    Z_fc_te = apply_subspace(Z_v2_te, P, mu)

    results = {}
    all_passed = True

    for method_key, method_name, Z_tr, Z_te in [
        ("family_c", "Family C (K=20)", Z_fc_tr, Z_fc_te),
        ("xd_ep049", "[X-D] ep049",     Z_xd_tr, Z_xd_te),
    ]:
        print(f"\n{'='*60}")
        print(f"Method: {method_name}")
        print(f"{'='*60}")

        print("  Training fresh probes on defended train Z (seed=42)...")
        probes = {attr: fit_probe(Z_tr, tr_labels[attr]) for attr in ATTRS}

        print("\n  SANITY CHECK — retrained accuracies vs Table IV:")
        passed = sanity_check(method_key, probes, Z_te, te_labels)
        if not passed:
            print(f"\n  *** HALT: accuracy mismatch for {method_name}. ***")
            print("  *** Reconcile split/scaler/seed before trusting SMSR. ***")
            all_passed = False

        smsr = compute_adaptive_smsr(probes, Z_te, te_labels)

        print(f"\n  Adaptive SMSR results:")
        print(f"    Target flip rate  (spk-ID wrong): {smsr['target_flip_rate']:.3f}")
        for attr, vals in smsr["per_nontarget"].items():
            print(f"    {attr:<12} preservation: {vals['preservation_rate']:.3f}  "
                  f"joint SMSR: {vals['joint_smsr']:.3f}")
        print(f"    ─────────────────────────────────────────")
        print(f"    SMSR^adapt (joint):               {smsr['joint']:.3f}")

        results[method_key] = {
            "method":        method_name,
            "sanity_passed": passed,
            "adaptive_smsr": smsr,
        }

    # ── summary ───────────────────────────────────────────────────────────────
    print(f"\n{'='*60}")
    print("SUMMARY — Adaptive SMSR for Table IV")
    print(f"{'='*60}")
    print(f"  {'Method':<20}  {'SMSR^fix':>10}  {'SMSR^adapt':>12}")
    print(f"  {'-'*46}")
    fixed = {"family_c": 0.139, "xd_ep049": 0.064}
    for key, r in results.items():
        print(f"  {r['method']:<20}  {fixed[key]:>10.3f}  {r['adaptive_smsr']['joint']:>12.3f}")

    # ── save ──────────────────────────────────────────────────────────────────
    out = {
        "description": "Adaptive SMSR for SLT 2026 Table IV",
        "cv_setting":  "target=speaker_id, non-targets=[gender,age_group,accent]",
        "sanity_check": {
            "tolerance_pp": TOLERANCE_PP,
            "all_passed":   all_passed,
            "table_iv_reference": TABLE_IV,
        },
        "fixed_smsr": fixed,
        "results":    results,
    }
    out_path = out_dir / "adaptive_smsr_slt.json"
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\n[Done] Results → {out_path}")

    if not all_passed:
        sys.exit(1)


if __name__ == "__main__":
    main()
