"""
In-domain (RST->RST) linear vs two-layer MLP adaptive-probe stress test on the
EMOTION target — the in-domain replacement for mlp_probe_compare_ac_slt.py, for
the emotion rows of Table IV (nonlinear attacker). For clean / Family C (K=6) /
PAP (emotion LEACE), probe emotion with a linear (logistic-regression) and a
two-layer MLP adaptive probe on the defended in-domain Z, reporting emotion
accuracy and SMSR^adapt (non-targets gender + speaker). CPU only.

Run: python3 "SLT 2026/src/mlp_probe_compare_rst_indomain_slt.py"
Output: results/mlp_probe_compare_rst_indomain_slt.json
"""
from __future__ import annotations
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler, LabelEncoder

import sys
sys.path.insert(0, str(Path(__file__).parent))
from fit_leace_projector_slt import fit_leace
from eval_adaptive_smsr_rst_ac_slt import fit_family_c_subspace, apply_subspace

from slt_config import RST_META_CSV as CSV  # noqa: E402
from slt_config import Z_CACHE  # noqa: E402
from slt_config import OUT_DIR  # noqa: E402
NON_TARGETS = ["gender", "speaker_id"]
SEED = 42


def make_probe(kind):
    if kind == "linear":
        return LogisticRegression(max_iter=2000, C=1.0, n_jobs=-1, random_state=SEED)
    return MLPClassifier(hidden_layer_sizes=(1024, 512), activation="relu",
                         alpha=1e-5, max_iter=800, early_stopping=True,
                         n_iter_no_change=25, learning_rate_init=1e-3,
                         random_state=SEED)


def fit_probe(Xtr, ytr, kind):
    sc = StandardScaler(); clf = make_probe(kind)
    clf.fit(sc.fit_transform(Xtr.astype(np.float64)), ytr)
    return sc, clf


def load():
    df = pd.read_csv(CSV)
    tr = df[df.split == 'train'].reset_index(drop=True)
    te = df[df.split == 'test'].reset_index(drop=True)
    emap = {e: i for i, e in enumerate(sorted(df.emotion.unique()))}
    y_emo_tr = tr.emotion.map(emap).values.astype(np.int64)
    y_emo_te = te.emotion.map(emap).values.astype(np.int64)
    ynt_tr, ynt_te = {}, {}
    for c in NON_TARGETS:
        le = LabelEncoder().fit(df[c].astype(str))
        ynt_tr[c] = le.transform(tr[c].astype(str)).astype(np.int64)
        ynt_te[c] = le.transform(te[c].astype(str)).astype(np.int64)
    Z_tr = np.load(f"{Z_CACHE}/rst_meusli_v2.npz")["Z_tr"]
    Z_te = np.load(f"{Z_CACHE}/rst_indomain_test_meusli_v2.npz")["Z"]
    return Z_tr, Z_te, y_emo_tr, y_emo_te, ynt_tr, ynt_te, len(emap)


def evaluate(Zdtr, Zdte, y_emo_tr, y_emo_te, ynt_tr, ynt_te, kind):
    ep = fit_probe(Zdtr, y_emo_tr, kind)
    pe = ep[1].predict(ep[0].transform(Zdte.astype(np.float64)))
    emo = float((pe == y_emo_te).mean())
    ew = pe != y_emo_te
    ntr = np.ones(len(y_emo_te), dtype=bool)
    for c in NON_TARGETS:
        p = fit_probe(Zdtr, ynt_tr[c], kind)
        pr = p[1].predict(p[0].transform(Zdte.astype(np.float64)))
        ntr &= (pr == ynt_te[c])
    return emo, float((ew & ntr).mean())


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=42,
                    help="probe seed (MLP init + val split; linear probe is convex)")
    ap.add_argument("--out", default=None,
                    help="output json path (default: results/mlp_probe_compare_rst_indomain_slt.json)")
    args = ap.parse_args()
    global SEED
    SEED = args.seed

    Z_tr, Z_te, yetr, yete, ntr, nte, n_emo = load()
    defs = {"clean": (Z_tr, Z_te)}
    P_fc, mu_fc = fit_family_c_subspace(Z_tr, yetr, K=6)
    defs["family_c_k6"] = (apply_subspace(Z_tr, P_fc, mu_fc), apply_subspace(Z_te, P_fc, mu_fc))
    P_le, A_le, mu_le, rk = fit_leace(Z_tr, yetr, n_emo, ridge=1e-3)
    er = lambda X: ((X.astype(np.float64) - mu_le) @ P_le.T + mu_le)
    defs["pap_leace"] = (er(Z_tr), er(Z_te))

    out = {"setting": "RST->RST in-domain emotion; linear vs 2-layer MLP; non-targets gender+speaker",
           "seed": SEED, "results": {}}
    for name, (a, b) in defs.items():
        out["results"][name] = {}
        for kind in ["linear", "mlp"]:
            emo, smsr = evaluate(a, b, yetr, yete, ntr, nte, kind)
            out["results"][name][kind] = {"emotion": emo,
                                          "smsr": (None if name == "clean" else smsr)}
            print(f"    {name:13s} {kind:6s} emotion={emo:.3f}  smsr={smsr:.3f}")
    Path(OUT_DIR).mkdir(parents=True, exist_ok=True)
    p = Path(args.out) if args.out else Path(OUT_DIR) / "mlp_probe_compare_rst_indomain_slt.json"
    json.dump(out, open(p, "w"), indent=2)
    print(f"[Done] -> {p}")


if __name__ == "__main__":
    main()
