"""
SLT 2026 — Adaptive SMSR for Table V (RST→AC affective setting).

Computes SMSR^adapt for Family C (K=6) and [X-D] ep049.
SAM is marked pending (requires SAM-defended Z extraction on GPU).

SMSR^adapt: target=emotion, non-targets=gender + language.
  For each AC test sample:
    target_wrong  = adapt_emotion_probe(Z~) != y_emo     (suppression succeeded)
    gender_right  = adapt_gender_probe(Z~)  == y_gender  (preservation)
    lang_right    = adapt_lang_probe(Z~)    == y_lang    (preservation)
  SMSR^adapt = mean(target_wrong AND gender_right AND lang_right) over samples
               where y_gender and y_lang are both valid

All probes trained on DEFENDED representations:
  - emotion probe: RST train Z (defended)
  - non-target probes: AC train Z (defended)

No GPU required — all Z are pre-cached.

Run:
    python3 "SLT 2026/src/eval_adaptive_smsr_rst_ac_slt.py"

Output: "SLT 2026/results/adaptive_smsr_rst_ac_slt.json"
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import LabelEncoder, StandardScaler

import sys
sys.path.insert(0, str(Path(__file__).parent))
from fit_leace_projector_slt import fit_leace   # closed-form emotion eraser

# ── Paths ──────────────────────────────────────────────────────────────────────

RST_META_CSV  = (
    "/raid/home/stek/ssepanta/SLAM-LLM/examples/sam_privacy/"
    "privacy_metadata_rst_train_ac_test.csv"
)
Z_CACHE_BASE  = "/raid/home/stek/ssepanta/SLT 2026/results/z_cache"
OUT_DIR       = "/raid/home/stek/ssepanta/SLT 2026/results"
SEED          = 42

# Expected sanity-check probe accs (from Table V fixed-probe results, ±2pp tolerance)
TABLE_V_REF = {
    "family_c_k6": {"emotion": 0.160, "gender": 0.560, "language": 0.597},
    "xd_ep049":    {"emotion": 0.167, "gender": 0.560, "language": 0.597},
}
TOLERANCE_PP = 0.02


# ── Helpers ────────────────────────────────────────────────────────────────────

def fit_probe(X_tr: np.ndarray, y_tr: np.ndarray):
    sc  = StandardScaler()
    clf = LogisticRegression(max_iter=2000, C=1.0, n_jobs=-1, random_state=SEED)
    clf.fit(sc.fit_transform(X_tr.astype(np.float64)), y_tr)
    return sc, clf


def probe_acc(sc, clf, X: np.ndarray, y: np.ndarray, mask=None) -> float:
    if mask is not None:
        X, y = X[mask], y[mask]
    if len(y) == 0:
        return float("nan")
    return float(clf.score(sc.transform(X.astype(np.float64)), y))


def fit_family_c_subspace(Z_tr: np.ndarray, y_emo: np.ndarray, K: int = 6):
    mu        = Z_tr.mean(0)
    classes   = np.unique(y_emo)
    centroids = np.stack([Z_tr[y_emo == c].mean(0) for c in classes]) - mu
    _, _, Vt  = np.linalg.svd(centroids, full_matrices=False)
    V_K = Vt[:K].T
    P   = V_K @ V_K.T
    return P, mu


def apply_subspace(Z: np.ndarray, P: np.ndarray, mu: np.ndarray) -> np.ndarray:
    Z_c = Z - mu
    return (Z_c - Z_c @ P.T) + mu


def compute_adaptive_smsr(
    Z_te: np.ndarray,
    y_emo_te: np.ndarray,
    y_gender_te: np.ndarray,
    y_lang_te: np.ndarray,
    emo_probe,
    gender_probe,
    lang_probe,
) -> tuple[float, dict]:
    sc_e, clf_e = emo_probe
    sc_g, clf_g = gender_probe
    sc_l, clf_l = lang_probe

    pred_emo    = clf_e.predict(sc_e.transform(Z_te.astype(np.float64)))
    pred_gender = clf_g.predict(sc_g.transform(Z_te.astype(np.float64)))
    pred_lang   = clf_l.predict(sc_l.transform(Z_te.astype(np.float64)))

    target_wrong = pred_emo != y_emo_te
    valid        = (y_gender_te != -100) & (y_lang_te != -100)
    n_valid      = int(valid.sum())
    if n_valid == 0:
        return float("nan"), {}

    gender_right = pred_gender[valid] == y_gender_te[valid]
    lang_right   = pred_lang[valid]   == y_lang_te[valid]
    emo_wrong    = target_wrong[valid]

    smsr = float((emo_wrong & gender_right & lang_right).mean())
    return smsr, {
        "target_flip_rate":    float(target_wrong.mean()),
        "gender_preservation": float(gender_right.mean()),
        "lang_preservation":   float(lang_right.mean()),
        "n_valid":             n_valid,
        "n_total":             len(y_emo_te),
    }


def sanity_check(tag: str, accs: dict):
    ref = TABLE_V_REF.get(tag, {})
    for attr, ref_val in ref.items():
        got = accs.get(attr, float("nan"))
        ok  = abs(got - ref_val) <= TOLERANCE_PP
        marker = "OK  " if ok else "FAIL"
        print(f"  [SANITY {marker}] {tag} {attr}: {got:.3f}  (ref {ref_val:.3f})")


# ── Data loading ───────────────────────────────────────────────────────────────

def load_labels():
    df = pd.read_csv(RST_META_CSV)

    # Emotion encoding: sorted alphabetical (matches xd_rst_sweep convention)
    emo_classes = sorted(df["emotion"].unique())
    emo_map     = {e: i for i, e in enumerate(emo_classes)}

    le_gender = LabelEncoder().fit(["female", "male"])   # 0=female, 1=male
    le_lang   = LabelEncoder().fit(["en", "it"])         # 0=en, 1=it

    train_df = df[df["split"] == "train"].reset_index(drop=True)
    test_df  = df[df["split"] == "test"].reset_index(drop=True)

    y_emo_tr = train_df["emotion"].map(emo_map).values.astype(np.int64)
    y_emo_te = test_df["emotion"].map(emo_map).values.astype(np.int64)

    def encode_gender(ser):
        return np.array(
            [le_gender.transform([v])[0] if v in ("female", "male") else -100
             for v in ser.fillna("unknown")], dtype=np.int64)

    def encode_lang(ser):
        return np.array(
            [le_lang.transform([v])[0] if v in ("en", "it") else -100
             for v in ser], dtype=np.int64)

    y_gender_te = encode_gender(test_df["gender"])
    y_lang_te   = encode_lang(test_df["accent"])

    print(f"    RST train: {len(y_emo_tr)} samples, {len(emo_classes)} emotion classes")
    print(f"    AC test: {len(y_emo_te)} samples  "
          f"gender_valid={(y_gender_te!=-100).sum()}  lang_valid={(y_lang_te!=-100).sum()}")
    return y_emo_tr, y_emo_te, y_gender_te, y_lang_te


def load_z():
    print("[2] Loading Z caches...")
    base    = np.load(f"{Z_CACHE_BASE}/rst_meusli_v2.npz")
    xd      = np.load(f"{Z_CACHE_BASE}/rst_meusli_d_ep049.npz")
    ac_base = np.load(f"{Z_CACHE_BASE}/ac_train_meusli_v2.npz")
    ac_xd   = np.load(f"{Z_CACHE_BASE}/ac_train_meusli_d_ep049.npz")

    Z_rst_tr_base = base["Z_tr"]    # (6016, 2048) RST train, baseline
    Z_ac_te_base  = base["Z_te"]    # (288,  2048) AC test, baseline
    Z_rst_tr_xd   = xd["Z_tr"]     # (6016, 2048) RST train, [X-D]
    Z_ac_te_xd    = xd["Z_te"]     # (288,  2048) AC test, [X-D]
    Z_ac_tr_base  = ac_base["Z_tr"] # (200,  2048) AC train, baseline
    Z_ac_tr_xd    = ac_xd["Z_tr"]  # (200,  2048) AC train, [X-D]
    y_lang_tr     = ac_base["y_lang_tr"]
    y_gender_tr   = ac_base["y_gender_tr"]

    for name, arr in [("RST tr base", Z_rst_tr_base), ("AC te base", Z_ac_te_base),
                      ("AC tr base", Z_ac_tr_base)]:
        print(f"    {name}: {arr.shape}")

    return (Z_rst_tr_base, Z_ac_te_base, Z_ac_tr_base,
            Z_rst_tr_xd,   Z_ac_te_xd,  Z_ac_tr_xd,
            y_lang_tr, y_gender_tr)


# ── Main ───────────────────────────────────────────────────────────────────────

def main():
    out_dir = Path(OUT_DIR); out_dir.mkdir(parents=True, exist_ok=True)

    print("[1] Loading labels from metadata CSV...")
    y_emo_tr, y_emo_te, y_gender_te, y_lang_te = load_labels()

    (Z_rst_tr_base, Z_ac_te_base, Z_ac_tr_base,
     Z_rst_tr_xd,   Z_ac_te_xd,  Z_ac_tr_xd,
     y_lang_tr, y_gender_tr) = load_z()

    g_mask_tr = y_gender_tr != -100
    l_mask_tr = y_lang_tr   != -100
    g_mask_te = y_gender_te != -100
    l_mask_te = y_lang_te   != -100

    results = {}

    # ── Family C K=6 ──────────────────────────────────────────────────────────
    print("\n[3] Family C K=6 ...")
    P_fc, mu_fc = fit_family_c_subspace(Z_rst_tr_base, y_emo_tr, K=6)

    Z_rst_tr_fc = apply_subspace(Z_rst_tr_base, P_fc, mu_fc)
    Z_ac_te_fc  = apply_subspace(Z_ac_te_base,  P_fc, mu_fc)
    Z_ac_tr_fc  = apply_subspace(Z_ac_tr_base,  P_fc, mu_fc)

    emo_probe_fc    = fit_probe(Z_rst_tr_fc, y_emo_tr)
    gender_probe_fc = fit_probe(Z_ac_tr_fc[g_mask_tr], y_gender_tr[g_mask_tr])
    lang_probe_fc   = fit_probe(Z_ac_tr_fc[l_mask_tr], y_lang_tr[l_mask_tr])

    acc_emo_fc    = probe_acc(*emo_probe_fc,    Z_ac_te_fc, y_emo_te)
    acc_gender_fc = probe_acc(*gender_probe_fc, Z_ac_te_fc, y_gender_te, g_mask_te)
    acc_lang_fc   = probe_acc(*lang_probe_fc,   Z_ac_te_fc, y_lang_te,   l_mask_te)
    print(f"    Probe accs — emotion={acc_emo_fc:.3f}  gender={acc_gender_fc:.3f}  lang={acc_lang_fc:.3f}")
    sanity_check("family_c_k6", {"emotion": acc_emo_fc, "gender": acc_gender_fc, "language": acc_lang_fc})

    smsr_fc, detail_fc = compute_adaptive_smsr(
        Z_ac_te_fc, y_emo_te, y_gender_te, y_lang_te,
        emo_probe_fc, gender_probe_fc, lang_probe_fc,
    )
    print(f"    SMSR^adapt = {smsr_fc:.4f}")
    results["family_c_k6"] = {
        "method": "Family C (K=6)",
        "probe_acc_on_defended_z": {
            "emotion": acc_emo_fc, "gender": acc_gender_fc, "language": acc_lang_fc,
        },
        "adaptive_smsr": {"joint": smsr_fc, **detail_fc},
    }

    # ── [X-D] ep049 ───────────────────────────────────────────────────────────
    print("\n[4] [X-D] ep049 ...")
    emo_probe_xd    = fit_probe(Z_rst_tr_xd, y_emo_tr)
    gender_probe_xd = fit_probe(Z_ac_tr_xd[g_mask_tr], y_gender_tr[g_mask_tr])
    lang_probe_xd   = fit_probe(Z_ac_tr_xd[l_mask_tr], y_lang_tr[l_mask_tr])

    acc_emo_xd    = probe_acc(*emo_probe_xd,    Z_ac_te_xd, y_emo_te)
    acc_gender_xd = probe_acc(*gender_probe_xd, Z_ac_te_xd, y_gender_te, g_mask_te)
    acc_lang_xd   = probe_acc(*lang_probe_xd,   Z_ac_te_xd, y_lang_te,   l_mask_te)
    print(f"    Probe accs — emotion={acc_emo_xd:.3f}  gender={acc_gender_xd:.3f}  lang={acc_lang_xd:.3f}")
    sanity_check("xd_ep049", {"emotion": acc_emo_xd, "gender": acc_gender_xd, "language": acc_lang_xd})

    smsr_xd, detail_xd = compute_adaptive_smsr(
        Z_ac_te_xd, y_emo_te, y_gender_te, y_lang_te,
        emo_probe_xd, gender_probe_xd, lang_probe_xd,
    )
    print(f"    SMSR^adapt = {smsr_xd:.4f}")
    results["xd_ep049"] = {
        "method": "[X-D] ep049",
        "probe_acc_on_defended_z": {
            "emotion": acc_emo_xd, "gender": acc_gender_xd, "language": acc_lang_xd,
        },
        "adaptive_smsr": {"joint": smsr_xd, **detail_xd},
    }

    # ── PAP (emotion LEACE) ───────────────────────────────────────────────────
    # Apples-to-apples with Family C: SAME clean Z, SAME probe protocol; only the
    # defense differs (closed-form linear emotion erasure instead of K-subspace).
    print("\n[5] PAP (emotion LEACE) ...")
    P_le, A_le, mu_le, rank_le = fit_leace(Z_rst_tr_base, y_emo_tr,
                                           len(np.unique(y_emo_tr)), ridge=1e-3)
    def _erase(X):
        return ((X.astype(np.float64) - mu_le) @ P_le.T + mu_le)
    Z_rst_tr_le = _erase(Z_rst_tr_base)
    Z_ac_te_le  = _erase(Z_ac_te_base)
    Z_ac_tr_le  = _erase(Z_ac_tr_base)
    print(f"    erased emotion subspace rank = {rank_le}")

    emo_probe_le    = fit_probe(Z_rst_tr_le, y_emo_tr)
    gender_probe_le = fit_probe(Z_ac_tr_le[g_mask_tr], y_gender_tr[g_mask_tr])
    lang_probe_le   = fit_probe(Z_ac_tr_le[l_mask_tr], y_lang_tr[l_mask_tr])

    acc_emo_le    = probe_acc(*emo_probe_le,    Z_ac_te_le, y_emo_te)
    acc_gender_le = probe_acc(*gender_probe_le, Z_ac_te_le, y_gender_te, g_mask_te)
    acc_lang_le   = probe_acc(*lang_probe_le,   Z_ac_te_le, y_lang_te,   l_mask_te)
    print(f"    Probe accs — emotion={acc_emo_le:.3f}  gender={acc_gender_le:.3f}  lang={acc_lang_le:.3f}")

    smsr_le, detail_le = compute_adaptive_smsr(
        Z_ac_te_le, y_emo_te, y_gender_te, y_lang_te,
        emo_probe_le, gender_probe_le, lang_probe_le,
    )
    print(f"    SMSR^adapt = {smsr_le:.4f}")
    results["pap_leace"] = {
        "method": "PAP (emotion LEACE)",
        "probe_acc_on_defended_z": {
            "emotion": acc_emo_le, "gender": acc_gender_le, "language": acc_lang_le,
        },
        "adaptive_smsr": {"joint": smsr_le, **detail_le},
    }

    # ── PAP rank sweep (for the figure's AC panel; same protocol) ──────────────
    print("\n[5b] PAP emotion-LEACE rank sweep ...")
    sweep = {}
    n_emo = len(np.unique(y_emo_tr))
    for r in [1, 2, 3, 4, 5, 6]:
        P_r, A_r, mu_r, eff = fit_leace(Z_rst_tr_base, y_emo_tr, n_emo,
                                        ridge=1e-3, max_rank=r)
        er = lambda X: ((X.astype(np.float64) - mu_r) @ P_r.T + mu_r)
        ep = fit_probe(er(Z_rst_tr_base), y_emo_tr)
        gp = fit_probe(er(Z_ac_tr_base)[g_mask_tr], y_gender_tr[g_mask_tr])
        lp = fit_probe(er(Z_ac_tr_base)[l_mask_tr], y_lang_tr[l_mask_tr])
        s, d = compute_adaptive_smsr(er(Z_ac_te_base), y_emo_te, y_gender_te,
                                     y_lang_te, ep, gp, lp)
        sweep[str(eff)] = {"emotion": probe_acc(*ep, er(Z_ac_te_base), y_emo_te),
                           "smsr_adapt": s}
        print(f"    rank {eff}: emotion={sweep[str(eff)]['emotion']:.3f}  SMSR={s:.4f}")
    results["pap_leace_sweep"] = sweep

    # ── SAM placeholder ───────────────────────────────────────────────────────
    results["sam"] = {
        "method": "SAM",
        "status": "pending",
        "reason": "Requires SAM-defended Z extraction (GPU needed). SMSR^fix=0.230 from prior eval.",
    }

    # ── Save ──────────────────────────────────────────────────────────────────
    out = {
        "description": "Adaptive SMSR for SLT 2026 Table V (RST→AC emotion target)",
        "setting":     "target=emotion, non-targets=[gender, language], probes on defended Z",
        "results":     results,
    }
    out_path = out_dir / "adaptive_smsr_rst_ac_slt.json"
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\n[Done] → {out_path}")
    print(f"\n{'='*50}")
    print(f"  Family C K=6        SMSR^adapt = {smsr_fc:.3f}")
    print(f"  [X-D] ep049         SMSR^adapt = {smsr_xd:.3f}")
    print(f"  PAP (emotion LEACE) SMSR^adapt = {smsr_le:.3f}")
    print(f"  SAM                 SMSR^adapt = pending")
    print(f"{'='*50}")


if __name__ == "__main__":
    main()
