"""
PAP/LEACE privacy-axis sweep for the privacy--utility figure (CV panel).

The LEACE eraser is a closed-form affine map on the *pooled* projector
representation, and the adaptive probe reads exactly that pooled representation.
So the privacy axis of the PAP curve --- adaptive speaker accuracy and
SMSR^adapt as a function of how many speaker directions we erase --- can be
computed entirely from the cached clean pooled Z (cv_meusli_v2.npz), with no
Whisper re-extraction, no LoRA re-fit, and no GPU. Each rank is a closed-form
fit plus a probe re-train (the adaptive attacker), in seconds.

For each rank r we:
  1. fit a rank-r LEACE eraser on clean train Z with speaker labels,
  2. apply it to clean train+test Z (per-frame folding commutes with pooling,
     so applying to pooled Z is exact),
  3. retrain fresh probes (spk 69-way + gender/age/accent) on the erased train Z
     and evaluate on the erased test Z  (adaptive protocol, Eq. SMSR^adapt),
  4. record spk accuracy, non-target accuracies, and SMSR^adapt.

The utility axis (Delta WER per rank) needs the decoder re-fit and is produced
separately by the rank-WER loop (see the module docstring of
refit_lora_leace_slt.py / the handoff command); this script writes the dense
privacy curve those few WER points are plotted against.

Run inside container (CPU, a few minutes):
  python3 scripts/sweep_leace_privacy_slt.py" \\
      --clean_z data/z_cache/cv_meusli_v2.npz" \\
      --ranks 1,2,4,8,16,32,50,70

Output: results/leace_privacy_sweep_cv_slt.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

import sys
sys.path.insert(0, str(Path(__file__).parent))

from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from fit_leace_projector_slt import fit_leace, CV_META_CSV, LABEL_ENC, SEED, N_TRAIN

from slt_config import OUT_DIR  # noqa: E402


def aligned_labels():
    """Reproduce eval_xd_v3_probe_slt's CV selection EXACTLY (row-aligned with
    cv_meusli_v2.npz Z_tr/Z_te): train = seed-42 8192-sample, test = all test."""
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
    te = df[df["split"] == "test"]
    cols = ["spk", "gender", "age", "accent"]
    return ({c: tr[c].values for c in cols},
            {c: te[c].values for c in cols},
            len(le["speaker_id"]))


def fit_probe(X, y):
    sc = StandardScaler().fit(X)
    clf = LogisticRegression(max_iter=2000, C=1.0, n_jobs=-1,
                             random_state=SEED).fit(sc.transform(X), y)
    return sc, clf


def predict(probe, X):
    sc, clf = probe
    return clf.predict(sc.transform(X))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--clean_z", required=True)
    ap.add_argument("--ranks", default="1,2,4,8,16,32,50,70",
                    help="Comma-separated erased-rank values to sweep")
    ap.add_argument("--ridge", type=float, default=1e-3)
    args = ap.parse_args()

    ranks = [int(x) for x in args.ranks.split(",")]
    npz = np.load(args.clean_z)
    Z_tr, Z_te = npz["Z_tr"].astype(np.float64), npz["Z_te"].astype(np.float64)
    y_tr, y_te, n_spk = aligned_labels()
    assert len(y_tr["spk"]) == len(Z_tr) and len(y_te["spk"]) == len(Z_te), \
        "label/Z misalignment"
    # n_spk (71) is the label-encoder size and only sets the one-hot width used by
    # LEACE; 2 of those speakers have no gender label and are dropped, so the
    # experiments see 69 speakers. Report that observed count and its chance level.
    n_obs = len(np.unique(np.concatenate([y_tr["spk"], y_te["spk"]])))
    chance = 1.0 / n_obs
    print(f"Z_tr {Z_tr.shape}  Z_te {Z_te.shape}  n_spk={n_obs} (label space {n_spk})  chance={chance:.4f}")

    # Clean (rank 0) reference point
    def eval_point(Ztr_e, Zte_e):
        probes = {c: fit_probe(Ztr_e, y_tr[c]) for c in ["spk", "gender", "age", "accent"]}
        preds  = {c: predict(probes[c], Zte_e) for c in probes}
        accs   = {c: float((preds[c] == y_te[c]).mean()) for c in probes}
        spk_wrong = preds["spk"] != y_te["spk"]
        nt_right  = ((preds["gender"] == y_te["gender"])
                     & (preds["age"] == y_te["age"])
                     & (preds["accent"] == y_te["accent"]))
        smsr = float((spk_wrong & nt_right).mean())
        return accs, smsr

    curve = []
    accs0, smsr0 = eval_point(Z_tr, Z_te)
    curve.append({"rank": 0, **accs0, "smsr_adapt": smsr0})
    print(f"  rank  0 (clean): spk={accs0['spk']:.3f} "
          f"gen={accs0['gender']:.3f} age={accs0['age']:.3f} "
          f"acc={accs0['accent']:.3f} SMSR={smsr0:.3f}")

    for r in ranks:
        P, A, mu, eff = fit_leace(Z_tr, y_tr["spk"], n_spk, ridge=args.ridge, max_rank=r)
        erase = lambda X: (X - mu) @ P.T + mu
        accs, smsr = eval_point(erase(Z_tr), erase(Z_te))
        curve.append({"rank": int(eff), **accs, "smsr_adapt": smsr})
        print(f"  rank {eff:3d}: spk={accs['spk']:.3f} gen={accs['gender']:.3f} "
              f"age={accs['age']:.3f} acc={accs['accent']:.3f} SMSR={smsr:.3f}")

    out = {"setting": "cv", "target": "speaker_id", "n_speakers": n_obs, "label_space": n_spk,
           "chance": chance, "ridge": args.ridge, "curve": curve}
    out_path = Path(OUT_DIR) / "leace_privacy_sweep_cv_slt.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\n[Done] -> {out_path}")


if __name__ == "__main__":
    main()
