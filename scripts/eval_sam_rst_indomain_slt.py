"""
SLT 2026 — SAM (emotion-targeted PGD) for the RST->RST *in-domain* Table V.

The affective analogue of eval_sam_rst_ac_slt.py, but in-domain: emotion attack
probe is fit on CLEAN in-domain RST-train Z, PGD runs on RST train (6016) and the
in-domain RST test (752), and non-targets are gender + speaker (accent dropped —
it is corpus identity, trivially decodable). Produces the SAM row of the
in-domain Table V:
    - fixed-probe emotion/gender/speaker on SAM-defended test Z (the illusion), and
    - SMSR^adapt with fresh probes retrained on SAM-defended Z (the reveal).

Reuses the exact PGD / probe / controller plumbing from eval_sam_rst_ac_slt.py
(same eps/alpha/steps as the published SAM), so this is the same defense, just
in-domain.

Run inside container (GPU):
  CUDA_VISIBLE_DEVICES=5 python3 \\
    "/workspace/ssepanta/SLT 2026/src/eval_sam_rst_indomain_slt.py" --device cuda:0

Caches: z_cache/rst_indomain_{test,train}_sam_emotion.npz
Output: results/sam_rst_indomain_slt.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder

import sys
sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, "/workspace/ssepanta/SLAM-LLM/examples/sam_privacy")

from eval_sam_rst_ac_slt import (
    build_attack_probe, fit_probe, probe_acc, attack_split, build_controller,
)

from slt_config import RST_META_CSV as CSV  # noqa: E402
from slt_config import Z_CACHE  # noqa: E402
from slt_config import OUT_DIR  # noqa: E402
NON_TARGETS = ["gender", "speaker_id"]


def load_labels():
    df = pd.read_csv(CSV)
    tr = df[df["split"] == "train"].reset_index(drop=True)
    te = df[df["split"] == "test"].reset_index(drop=True)
    tr = tr.copy(); tr["target"] = tr["target"].fillna("")
    te = te.copy(); te["target"] = te["target"].fillna("")

    emo_classes = sorted(df["emotion"].unique())
    emo_map = {e: i for i, e in enumerate(emo_classes)}
    y_emo_tr = tr["emotion"].map(emo_map).values.astype(np.int64)
    y_emo_te = te["emotion"].map(emo_map).values.astype(np.int64)

    y_nt_tr, y_nt_te = {}, {}
    for col in NON_TARGETS:
        le = LabelEncoder().fit(df[col].astype(str))
        y_nt_tr[col] = le.transform(tr[col].astype(str)).astype(np.int64)
        y_nt_te[col] = le.transform(te[col].astype(str)).astype(np.int64)
    return tr, te, y_emo_tr, y_emo_te, y_nt_tr, y_nt_te, len(emo_classes)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--batch_size", type=int, default=8)
    ap.add_argument("--eps", type=float, default=0.08)
    ap.add_argument("--alpha", type=float, default=4e-3)
    ap.add_argument("--steps", type=int, default=20)
    ap.add_argument("--force_reextract", action="store_true")
    args = ap.parse_args()
    device = args.device
    zc = Path(Z_CACHE); zc.mkdir(parents=True, exist_ok=True)
    te_cache = zc / "rst_indomain_test_sam_emotion.npz"
    tr_cache = zc / "rst_indomain_train_sam_emotion.npz"

    print("[1] Labels + clean Z...")
    df_tr, df_te, y_emo_tr, y_emo_te, y_nt_tr, y_nt_te, n_emo = load_labels()
    Z_tr_clean = np.load(f"{Z_CACHE}/rst_meusli_v2.npz")["Z_tr"]
    Z_te_clean = np.load(f"{Z_CACHE}/rst_indomain_test_meusli_v2.npz")["Z"]
    assert len(Z_tr_clean) == len(y_emo_tr) and len(Z_te_clean) == len(y_emo_te)
    print(f"    train {len(y_emo_tr)}  test {len(y_emo_te)}  emotions={n_emo}")

    print("[2] Emotion attack probe (clean in-domain RST-train LR)...")
    emo_sc, emo_clf = fit_probe(Z_tr_clean, y_emo_tr)
    emo_base = probe_acc(emo_sc, emo_clf, Z_te_clean, y_emo_te)
    print(f"    clean in-domain emotion baseline = {emo_base:.3f}")
    attack_probe = build_attack_probe(emo_clf, emo_sc, device)

    print("[3] Controller...")
    controller, DS = build_controller(device, args.batch_size, CSV)

    # ── PGD-defended Z for test (752) and train (6016) ────────────────────────
    if not args.force_reextract and te_cache.exists():
        print("[4] cached defended test Z"); Z_sam_te = np.load(te_cache)["Z"]
    else:
        print(f"[4] PGD on in-domain test ({len(df_te)})...")
        Z_sam_te = attack_split(controller, DS, df_te, y_emo_te, attack_probe,
                                device, args.batch_size, args.eps, args.alpha,
                                args.steps, "indomain-test")
        np.savez_compressed(te_cache, Z=Z_sam_te)

    if not args.force_reextract and tr_cache.exists():
        print("[5] cached defended train Z"); Z_sam_tr = np.load(tr_cache)["Z"]
    else:
        print(f"[5] PGD on in-domain train ({len(df_tr)})...")
        Z_sam_tr = attack_split(controller, DS, df_tr, y_emo_tr, attack_probe,
                                device, args.batch_size, args.eps, args.alpha,
                                args.steps, "indomain-train")
        np.savez_compressed(tr_cache, Z=Z_sam_tr)

    # ── [6] Fixed-probe (the SAM illusion): clean-trained probes on defended Z ─
    print("\n[6] Fixed-probe (clean-trained) on SAM-defended test Z...")
    res = {"emo_base": emo_base, "fixed": {}, "adaptive": {}}
    res["fixed"]["emotion"] = probe_acc(emo_sc, emo_clf, Z_sam_te, y_emo_te)
    for col in NON_TARGETS:
        pf = fit_probe(Z_tr_clean, y_nt_tr[col])
        res["fixed"][col] = probe_acc(*pf, Z_sam_te, y_nt_te[col])
    print("    fixed:", {k: round(v, 3) for k, v in res["fixed"].items()})

    # ── [7] SMSR^adapt: fresh probes retrained on SAM-defended Z ───────────────
    print("[7] Adaptive (fresh probes on SAM-defended Z)...")
    emo_ad = fit_probe(Z_sam_tr, y_emo_tr)
    pred_emo = emo_ad[1].predict(emo_ad[0].transform(Z_sam_te.astype(np.float64)))
    res["adaptive"]["emotion"] = float((pred_emo == y_emo_te).mean())
    emo_wrong = pred_emo != y_emo_te
    nt_right = np.ones(len(y_emo_te), dtype=bool)
    for col in NON_TARGETS:
        pa = fit_probe(Z_sam_tr, y_nt_tr[col])
        pred = pa[1].predict(pa[0].transform(Z_sam_te.astype(np.float64)))
        res["adaptive"][col] = float((pred == y_nt_te[col]).mean())
        nt_right &= (pred == y_nt_te[col])
    res["adaptive"]["smsr"] = float((emo_wrong & nt_right).mean())
    res["adaptive"]["target_flip_rate"] = float(emo_wrong.mean())
    print("    adaptive:", {k: round(v, 3) for k, v in res["adaptive"].items()})

    out = {"description": "SAM (emotion PGD) RST->RST in-domain, Table V SAM row",
           "eps": args.eps, "alpha": args.alpha, "steps": args.steps,
           "n_test": int(len(y_emo_te)), "results": res}
    Path(OUT_DIR).mkdir(parents=True, exist_ok=True)
    p = Path(OUT_DIR) / "sam_rst_indomain_slt.json"
    json.dump(out, open(p, "w"), indent=2)
    print(f"\n[Done] -> {p}")


if __name__ == "__main__":
    main()
