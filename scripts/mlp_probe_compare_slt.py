"""
Nonlinear (MLP) adaptive-probe stress test for PAP vs Family C (CV).

WHY: PAP/LEACE provably defeats LINEAR probes; its headline 5.5% speaker accuracy
is against the linear adaptive attacker. SAM, by contrast, was stress-tested in
Table~III against a stronger nonlinear (attention-MLP) probe. To compare on equal
footing we re-evaluate the representation-level defenses against a nonlinear MLP
adaptive attacker on the SAME mean-pooled, standardized features the metric uses.

This directly tests LEACE's one limitation: linear erasure removes the linear
speaker subspace, but a nonlinear probe could still read residual nonlinear
structure. If PAP stays suppressed under the MLP probe, the defense is robust
beyond its guarantee; if it recovers, we report the gap honestly.

All three defended representations are reconstructed in closed form from the
cached clean pooled Z (cv_meusli_v2.npz), so no GPU / extraction is needed:
  - clean      : Z
  - Family C   : speaker-centroid top-K subspace removal (K=20)
  - PAP        : full-rank LEACE speaker erasure
For each we train, under the adaptive protocol (fresh probe on defended train Z,
eval on defended test Z), both a linear (logistic regression) and a nonlinear
(MLP) probe for speaker + gender/age/accent, and report target accuracy and
SMSR^adapt.

Run (CPU, ~10-15 min):
  python3 scripts/mlp_probe_compare_slt.py" \\
      --clean_z data/z_cache/cv_meusli_v2.npz"

Output: results/mlp_probe_compare_cv_slt.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

import sys
sys.path.insert(0, str(Path(__file__).parent))

from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler

from fit_leace_projector_slt import fit_leace
from sweep_leace_privacy_slt import aligned_labels

from slt_config import OUT_DIR  # noqa: E402
SEED = 42
ATTRS = ["spk", "gender", "age", "accent"]


# ── Family C (replicated from eval_adaptive_smsr_slt.py) ─────────────────────────
def fit_subspace(Z_tr, spk_labels, K=20):
    mu = Z_tr.mean(0, keepdims=True)
    centroids = np.stack([Z_tr[spk_labels == s].mean(0)
                          for s in np.unique(spk_labels)])
    C = centroids - mu
    _, _, Vt = np.linalg.svd(C, full_matrices=False)
    V_K = Vt[:K].T
    return V_K @ V_K.T, mu


def apply_subspace(Z, P, mu):
    Zc = Z - mu
    return Zc - Zc @ P.T + mu


# ── Probes ───────────────────────────────────────────────────────────────────────
def make_probe(kind):
    if kind == "linear":
        return LogisticRegression(max_iter=2000, C=1.0, n_jobs=-1, random_state=SEED)
    # Strong nonlinear attacker: must be at least as capable as the linear probe
    # where the attribute is linearly readable (clean/Family C), or the stress
    # test is not a stress test. Larger capacity, more iterations, patient
    # early-stopping so it actually fits the 69-way target (71 encoder IDs; 2 dropped for missing gender).
    return MLPClassifier(hidden_layer_sizes=(1024, 512), activation="relu",
                         alpha=1e-5, max_iter=800, early_stopping=True,
                         n_iter_no_change=25, learning_rate_init=1e-3,
                         random_state=SEED)


def eval_defense(Ztr, Zte, y_tr, y_te, kind):
    accs, preds = {}, {}
    for c in ATTRS:
        sc = StandardScaler().fit(Ztr)
        clf = make_probe(kind).fit(sc.transform(Ztr), y_tr[c])
        p = clf.predict(sc.transform(Zte))
        preds[c] = p
        accs[c] = float((p == y_te[c]).mean())
    spk_wrong = preds["spk"] != y_te["spk"]
    nt_right = ((preds["gender"] == y_te["gender"])
                & (preds["age"] == y_te["age"])
                & (preds["accent"] == y_te["accent"]))
    smsr = float((spk_wrong & nt_right).mean())
    return accs, smsr


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--clean_z", required=True)
    ap.add_argument("--ridge", type=float, default=1e-3)
    ap.add_argument("--seed", type=int, default=42,
                    help="probe seed (MLP init + val split; linear probe is convex)")
    ap.add_argument("--out", default=None,
                    help="output json path (default: results/mlp_probe_compare_cv_slt.json)")
    args = ap.parse_args()

    global SEED
    SEED = args.seed

    npz = np.load(args.clean_z)
    Z_tr, Z_te = npz["Z_tr"].astype(np.float64), npz["Z_te"].astype(np.float64)
    y_tr, y_te, n_spk = aligned_labels()
    # n_spk (71) is the label-encoder size and only sets the one-hot width used by
    # LEACE; 2 of those speakers have no gender label and are dropped, so the
    # experiments see 69 speakers. Report that observed count and its chance level.
    n_obs = len(np.unique(np.concatenate([y_tr["spk"], y_te["spk"]])))
    chance = 1.0 / n_obs
    print(f"Z_tr {Z_tr.shape} Z_te {Z_te.shape} n_spk={n_obs} (label space {n_spk}) chance={chance:.4f}")

    # Reconstruct defended representations
    Pfc, mufc = fit_subspace(Z_tr, y_tr["spk"], K=20)
    fc_tr, fc_te = apply_subspace(Z_tr, Pfc, mufc), apply_subspace(Z_te, Pfc, mufc)

    Pl, Al, mul, rank = fit_leace(Z_tr, y_tr["spk"], n_spk,
                                  ridge=args.ridge, max_rank=0)
    erase = lambda X: (X - mul) @ Pl.T + mul
    pap_tr, pap_te = erase(Z_tr), erase(Z_te)
    print(f"LEACE erased rank = {rank}")

    defenses = {
        "clean":     (Z_tr, Z_te),
        "family_c":  (fc_tr, fc_te),
        "pap":       (pap_tr, pap_te),
    }

    out = {"n_speakers": n_obs, "label_space": n_spk, "chance": chance, "seed": SEED, "results": {}}
    for name, (Ztr, Zte) in defenses.items():
        out["results"][name] = {}
        for kind in ["linear", "mlp"]:
            accs, smsr = eval_defense(Ztr, Zte, y_tr, y_te, kind)
            out["results"][name][kind] = {**accs, "smsr_adapt": smsr}
            print(f"  {name:9s} {kind:6s}: spk={accs['spk']:.3f} "
                  f"gen={accs['gender']:.3f} age={accs['age']:.3f} "
                  f"acc={accs['accent']:.3f} SMSR={smsr:.3f}")

    out_path = Path(args.out) if args.out else Path(OUT_DIR) / "mlp_probe_compare_cv_slt.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\n[Done] -> {out_path}")
    print("KEY: compare pap linear-spk vs pap mlp-spk. If mlp-spk stays low, "
          "PAP resists a nonlinear attacker beyond its linear guarantee.")


if __name__ == "__main__":
    main()
