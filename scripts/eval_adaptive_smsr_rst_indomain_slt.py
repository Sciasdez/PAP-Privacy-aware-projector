"""
SLT 2026 — Adaptive SMSR for the RST->RST *in-domain* affective setting
(replacement for the degenerate RST->AC Table V).

Target = emotion (7-class). Non-targets to preserve = gender (2) and
speaker (30) --- both genuinely learnable in-domain, unlike the AC cross-corpus
probes that collapsed to the majority-class floor. (Accent is not used: in RST
it only identifies the corpus; see NON_TARGETS below.) We report, for clean /
Family C (K=6) / PAP (emotion LEACE):
    - probe accuracy on defended Z for emotion + each non-target (baseline->defended)
    - SMSR^adapt = mean_i[ emotion_wrong AND gender_right AND speaker_right ]
                   over the 752 test utts
All probes are fresh logistic-regression probes trained on the *defended*
representations (adaptive attacker), emotion on RST-train, non-targets on
RST-train, all scored against ground-truth labels on RST-test.

Reuses cached RST-train Z (rst_meusli_v2.npz Z_tr, aligned with the in-domain
train rows) + the freshly extracted in-domain test Z
(rst_indomain_test_meusli_v2.npz, from extract_rst_indomain_z_slt.py). CPU only.

SAM is handled separately (needs GPU PGD masking + defended-Z extraction).

Run:  python3 "SLT 2026/src/eval_adaptive_smsr_rst_indomain_slt.py"
Output: results/adaptive_smsr_rst_indomain_slt.json
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder

import sys
sys.path.insert(0, str(Path(__file__).parent))
from fit_leace_projector_slt import fit_leace
from eval_adaptive_smsr_rst_ac_slt import (
    fit_probe, probe_acc, fit_family_c_subspace, apply_subspace,
)

from slt_config import RST_META_CSV as CSV  # noqa: E402
from slt_config import Z_CACHE  # noqa: E402
from slt_config import OUT_DIR  # noqa: E402
# Non-targets to preserve. "accent" (en-CA/en-US/en-GB) is dropped: it is not a
# genuine linguistic attribute but corpus/dataset identity (TESS/RAVDESS/SAVEE),
# trivially decodable (clean acc = 1.000) and therefore uninformative as a
# preservation target. gender and speaker are the real in-domain non-targets.
NON_TARGETS = ["gender", "speaker_id"]


def load():
    df = pd.read_csv(CSV)
    tr = df[df["split"] == "train"].reset_index(drop=True)
    te = df[df["split"] == "test"].reset_index(drop=True)

    # Emotion target: sorted-alphabetical encoding (matches the RST->AC convention)
    emo_classes = sorted(df["emotion"].unique())
    emo_map = {e: i for i, e in enumerate(emo_classes)}
    y_emo_tr = tr["emotion"].map(emo_map).values.astype(np.int64)
    y_emo_te = te["emotion"].map(emo_map).values.astype(np.int64)

    # Non-targets: LabelEncoder fit on the union so codes are consistent
    y_nt_tr, y_nt_te = {}, {}
    for col in NON_TARGETS:
        le = LabelEncoder().fit(df[col].astype(str))
        y_nt_tr[col] = le.transform(tr[col].astype(str)).astype(np.int64)
        y_nt_te[col] = le.transform(te[col].astype(str)).astype(np.int64)

    Z_tr = np.load(f"{Z_CACHE}/rst_meusli_v2.npz")["Z_tr"]
    Z_te = np.load(f"{Z_CACHE}/rst_indomain_test_meusli_v2.npz")["Z"]
    assert len(Z_tr) == len(y_emo_tr), f"train Z/label mismatch {len(Z_tr)} vs {len(y_emo_tr)}"
    assert len(Z_te) == len(y_emo_te), f"test  Z/label mismatch {len(Z_te)} vs {len(y_emo_te)}"
    n_emo = len(emo_classes)
    print(f"    Z_tr {Z_tr.shape}  Z_te {Z_te.shape}  emotions={n_emo}")
    for col in NON_TARGETS:
        print(f"    {col}: {len(np.unique(y_nt_tr[col]))} classes")
    return Z_tr, Z_te, y_emo_tr, y_emo_te, y_nt_tr, y_nt_te, n_emo


def evaluate(name, Zd_tr, Zd_te, y_emo_tr, y_emo_te, y_nt_tr, y_nt_te,
             is_defense=True):
    # Emotion (target) probe + per non-target probe, all trained on defended train Z
    emo_probe = fit_probe(Zd_tr, y_emo_tr)
    pred_emo = emo_probe[1].predict(emo_probe[0].transform(Zd_te.astype(np.float64)))
    acc_emo = float((pred_emo == y_emo_te).mean())

    accs = {"emotion": acc_emo}
    nt_right = np.ones(len(y_emo_te), dtype=bool)
    for col in NON_TARGETS:
        p = fit_probe(Zd_tr, y_nt_tr[col])
        pred = p[1].predict(p[0].transform(Zd_te.astype(np.float64)))
        accs[col] = float((pred == y_nt_te[col]).mean())
        nt_right &= (pred == y_nt_te[col])

    out = {"probe_acc_on_defended_z": accs}
    # SMSR only applies to a suppression defense: it scores selective *masking*,
    # which is undefined for the clean (undefended) baseline.
    if is_defense:
        emo_wrong = pred_emo != y_emo_te
        smsr = float((emo_wrong & nt_right).mean())
        out["adaptive_smsr"] = {
            "joint": smsr, "target_flip_rate": float(emo_wrong.mean()),
            **{f"{c}_preservation": accs[c] for c in NON_TARGETS}}
        smsr_str = f"  SMSR={smsr:.3f}"
    else:
        smsr_str = "  SMSR=n/a (clean)"
    print(f"    [{name}] emotion={acc_emo:.3f}  "
          + "  ".join(f"{c}={accs[c]:.3f}" for c in NON_TARGETS) + smsr_str)
    return out


def main():
    print("[1] Loading labels + Z...")
    Z_tr, Z_te, y_emo_tr, y_emo_te, y_nt_tr, y_nt_te, n_emo = load()

    results = {}

    print("\n[2] Clean baseline (no defense)...")
    results["clean"] = evaluate("clean", Z_tr, Z_te,
                                y_emo_tr, y_emo_te, y_nt_tr, y_nt_te,
                                is_defense=False)

    print("\n[3] Family C (K=6)...")
    P_fc, mu_fc = fit_family_c_subspace(Z_tr, y_emo_tr, K=6)
    results["family_c_k6"] = evaluate(
        "family_c_k6", apply_subspace(Z_tr, P_fc, mu_fc),
        apply_subspace(Z_te, P_fc, mu_fc),
        y_emo_tr, y_emo_te, y_nt_tr, y_nt_te)

    print("\n[4] PAP (emotion LEACE)...")
    P_le, A_le, mu_le, rank_le = fit_leace(Z_tr, y_emo_tr, n_emo, ridge=1e-3)
    er = lambda X: ((X.astype(np.float64) - mu_le) @ P_le.T + mu_le)
    print(f"    erased emotion subspace rank = {rank_le}")
    results["pap_leace"] = evaluate(
        "pap_leace", er(Z_tr), er(Z_te),
        y_emo_tr, y_emo_te, y_nt_tr, y_nt_te)

    out = {
        "description": "Adaptive SMSR, RST->RST in-domain emotion target",
        "setting": "target=emotion; non-targets=[gender, speaker]; probes on defended Z",
        "n_test": int(len(y_emo_te)),
        "results": results,
    }
    Path(OUT_DIR).mkdir(parents=True, exist_ok=True)
    p = Path(OUT_DIR) / "adaptive_smsr_rst_indomain_slt.json"
    json.dump(out, open(p, "w"), indent=2)
    print(f"\n[Done] -> {p}")


if __name__ == "__main__":
    main()
