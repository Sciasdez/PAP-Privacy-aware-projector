"""
SLT 2026 — SAM on RST->AC for Table V SAM non-target cells.

SAM in Table V targets *emotion*. The emotion-suppression cell (25.3->5.2) and
the WER cell (71.1->70.9) are already known from attack_pgd_emotion.json. This
script fills the remaining SAM cells:
    Gender, Language, Speaker ID  (non-targets, should be preserved)
    SMSR^adapt                    (joint metric under the adaptive attacker)

Protocol:
  - StageSAMController extracts Z via Whisper + MEUSLI v2 on the 288 AC test
    utterances.
  - PGD on Z (projector output) targets the EMOTION probe (the same target as
    Table V), ε=0.08, α=4e-3, 20 steps.
  - The emotion attack probe is built from a cross-corpus emotion LR trained on
    RST train Z (matching the Option B probing setup).
  - Defended (SAM) test Z is mean-pooled and cached.
  - Non-target probes (gender, language, speaker_id) are trained on AC train Z.
    * Fixed-probe baselines come from clean AC test Z.
    * SMSR^adapt is a FULLY adaptive attacker: every probe in the success
      condition is retrained on SAM-defended representations —
        emotion    on SAM-defended RST train Z (cross-corpus),
        gender/lang on SAM-defended AC  train Z (in-corpus).
      This matches how Family C / [X-D] SMSR^adapt were computed, so SAM is not
      evaluated under a weaker attacker than the other rows.
  - Because SAM is a per-sample perturbation, the "defended train Z" for each
    adaptive probe is obtained by running the same emotion-targeted PGD on the
    corresponding train split (AC train for non-targets, RST train for emotion).

Run inside container (GPU required):
  CUDA_VISIBLE_DEVICES=0 python3 "/workspace/ssepanta/SLT 2026/src/eval_sam_rst_ac_slt.py"

Output:
  results/sam_rst_ac_slt.json          — probe accs + SMSR^adapt
  z_cache/ac_test_sam_emotion.npz      — defended AC test Z (288 x 2048)
  z_cache/ac_train_sam_emotion.npz     — defended AC train Z (200 x 2048)
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, "/workspace/ssepanta/vpc2026")
sys.path.insert(0, "/workspace/ssepanta/SLAM-LLM/src")
sys.path.insert(0, "/workspace/ssepanta/SLAM-LLM/examples/sam_privacy")

from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import LabelEncoder, StandardScaler
from torch.utils.data import DataLoader

# ── Paths ──────────────────────────────────────────────────────────────────────

RST_STAGE_DIR = ("/workspace/ssepanta/SLAM-LLM/outputs/"
                 "rst_train_ac_test_projector_emotion/stage_cache")
AC_META_CSV   = ("/workspace/ssepanta/SLAM-LLM/examples/sam_privacy/"
                 "privacy_metadata_rst_train_ac_test.csv")
AC_TRAIN_META_CSV = ("/workspace/ssepanta/SLAM-LLM/examples/sam_privacy/"
                     "privacy_metadata_ac_multi_stage_en_it.csv")
Z_CACHE_BASE  = "/workspace/ssepanta/SLT 2026/results/z_cache"
OUT_DIR       = "/workspace/ssepanta/SLT 2026/results"
MEUSLI_CKPT   = ("/workspace/.cache/huggingface/hub/"
                 "models--SpeechTek--MEUSLI_projector_v2/snapshots/"
                 "5db38c6547f102734db9e4f52fd5f619fd04287d/model.pt")
LLM_PATH      = "/workspace/SLAM-LLM/models/eurollm-1.7b-instruct"

SEED          = 42
Z_DIM         = 2048

# Sanity refs (Table V baseline + SAM emotion), ±2pp
EMO_BASE_REF  = 0.253   # clean RST->AC emotion
EMO_SAM_REF   = 0.052   # SAM-defended emotion (attack_pgd_emotion.json)
GENDER_REF    = 0.560
LANG_REF      = 0.597
TOL           = 0.03


# ── PyTorch probe for PGD (emotion target) ──────────────────────────────────────

class SeqLinearProbe(nn.Module):
    def __init__(self, in_dim: int, n_classes: int):
        super().__init__()
        self.fc = nn.Linear(in_dim, n_classes)

    def forward(self, z_seq: torch.Tensor) -> torch.Tensor:
        return self.fc(z_seq.mean(dim=1))


def build_attack_probe(clf, scaler, device: str) -> SeqLinearProbe:
    """Fold StandardScaler into linear weights so probe(z_raw)==clf(scaler.tf(z_raw))."""
    W   = clf.coef_.astype(np.float64)
    b   = clf.intercept_.astype(np.float64)
    mu  = scaler.mean_.astype(np.float64)
    sig = scaler.scale_.astype(np.float64)
    W_new = W / sig[None, :]
    b_new = b - W_new @ mu
    n_cls, in_dim = W_new.shape
    p = SeqLinearProbe(in_dim, n_cls)
    p.fc.weight.data = torch.from_numpy(W_new).float()
    p.fc.bias.data   = torch.from_numpy(b_new).float()
    p = p.to(device)
    p.eval()
    for param in p.parameters():
        param.requires_grad_(False)
    return p


def pgd_z(z_seq: torch.Tensor, probe: SeqLinearProbe, y: torch.Tensor,
          eps: float, alpha: float, steps: int) -> torch.Tensor:
    """PGD on Z_seq to maximise emotion-probe loss (suppress emotion)."""
    x0 = z_seq.detach()
    x  = x0.clone()
    for _ in range(steps):
        x = x.detach().requires_grad_(True)
        loss = F.cross_entropy(probe(x), y)
        loss.backward()
        with torch.no_grad():
            x = x + alpha * x.grad.sign()
            x = x0 + (x - x0).clamp(-eps, eps)
    return x.detach()


# ── Sklearn helpers ─────────────────────────────────────────────────────────────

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


def pool_Z(pt: dict) -> np.ndarray:
    feats, mask = pt["feats"], pt["mask"]
    w = mask.float().unsqueeze(-1)
    Z = (feats * w).sum(1) / w.sum(1).clamp(min=1e-6)
    return Z.numpy().astype(np.float32)


# ── Label loading (mirrors eval_affective_option_b_slt.py) ──────────────────────

def load_emotion_labels():
    """RST train + AC test emotion labels and Z (from stage cache)."""
    pt_tr = torch.load(f"{RST_STAGE_DIR}/train_projector.pt",
                       map_location="cpu", weights_only=False)
    pt_te = torch.load(f"{RST_STAGE_DIR}/test_projector.pt",
                       map_location="cpu", weights_only=False)
    Z_rst_tr = pool_Z(pt_tr); y_emo_tr = pt_tr["emotion"].numpy()
    y_emo_te = pt_te["emotion"].numpy()
    return Z_rst_tr, y_emo_tr, y_emo_te


def load_ac_test_labels(df_test: pd.DataFrame):
    le_gender = LabelEncoder().fit(["female", "male"])
    le_lang   = LabelEncoder().fit(["en", "it"])
    le_spk    = LabelEncoder()
    y_lang = np.array([le_lang.transform([v])[0] if v in ("en", "it") else -100
                       for v in df_test["accent"].values], dtype=np.int64)
    y_gender = np.array([le_gender.transform([v])[0] if v in ("female", "male") else -100
                         for v in df_test["gender"].fillna("unknown").values], dtype=np.int64)
    y_spk = le_spk.fit_transform(df_test["speaker_id"].values).astype(np.int64)
    return y_lang, y_gender, y_spk


# ── Controller ──────────────────────────────────────────────────────────────────

def build_controller(device: str, batch_size: int, metadata_csv: str):
    from stage_sam_control import StageSAMController, StageASRAttrDataset
    args = argparse.Namespace(
        stage="projector", encoder_name="whisper", encoder_path="large-v3-turbo",
        encoder_dim=1280, encoder_projector="linear", encoder_projector_ds_rate=5,
        llm_name="eurollm-1.7b-instruct", llm_path=LLM_PATH, llm_dim=2048,
        ckpt_path=MEUSLI_CKPT, mel_size=128, probe_input_dim=2048,
        heads=["emotion"], device=device, batch_size=batch_size, num_workers=0,
        epochs=1, lr=1e-4, dropout=0.0, output_dir="/tmp/sam_rst_ac_slt",
        cache_stage_features=False, overwrite_stage_cache=False,
        attack_eval=False, attack_target="emotion", attack_method="pgd",
        attack_eps=0.08, attack_alpha=4e-3, attack_steps=20,
        metadata_csv=metadata_csv, qformer_layers=2, max_new_tokens=200,
        num_beams=4, load_meusli_lora=True, meusli_lora_r=8,
        meusli_lora_alpha=32, meusli_lora_dropout=0.05,
        meusli_lora_target_modules=["q_proj", "v_proj"],
    )
    ctrl = StageSAMController(args)
    ctrl.eval()
    return ctrl, StageASRAttrDataset


def attack_split(controller, StageASRAttrDataset, df, y_emo, attack_probe,
                 device, batch_size, eps, alpha, steps, desc):
    """Run emotion-targeted PGD over a dataframe; return mean-pooled defended Z."""
    label_enc = {}
    dataset   = StageASRAttrDataset(
        df, controller.tokenizer, label_enc,
        heads=[], prompt=None, mel_size=128, inference_mode=True,
    )
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False,
                        num_workers=0, collate_fn=dataset.collate)
    y_all = torch.from_numpy(y_emo).long().to(device)
    Z_pool = []
    for bi, batch in enumerate(loader):
        batch = {k: v.to(device) if isinstance(v, torch.Tensor) else v
                 for k, v in batch.items()}
        b_start = bi * batch_size
        b_end   = min(b_start + batch_size, len(df))
        y_b = y_all[b_start:b_end]
        with torch.no_grad():
            enc, post_mask = controller.encode_audio(batch)
            Z_seq = controller.project_audio(enc, post_mask)
        Z_adv = pgd_z(Z_seq, attack_probe, y_b, eps, alpha, steps)
        Z_pool.append(Z_adv.mean(dim=1).cpu().float().numpy())
        print(f"    [{desc}] {b_end}/{len(df)}", end="\r")
    print()
    return np.concatenate(Z_pool, axis=0).astype(np.float32)


# ── Main ───────────────────────────────────────────────────────────────────────

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device",      default="cuda:0")
    ap.add_argument("--batch_size",  type=int,   default=8)
    ap.add_argument("--eps",         type=float, default=0.08)
    ap.add_argument("--alpha",       type=float, default=4e-3)
    ap.add_argument("--steps",       type=int,   default=20)
    ap.add_argument("--force_reextract", action="store_true")
    args = ap.parse_args()

    device   = args.device
    z_base   = Path(Z_CACHE_BASE); z_base.mkdir(parents=True, exist_ok=True)
    out_dir  = Path(OUT_DIR);      out_dir.mkdir(parents=True, exist_ok=True)
    te_cache     = z_base / "ac_test_sam_emotion.npz"
    tr_cache     = z_base / "ac_train_sam_emotion.npz"
    rst_tr_cache = z_base / "rst_train_sam_emotion.npz"

    # ── [1] Emotion labels + RST train Z ──────────────────────────────────────
    print("[1] Loading emotion labels + RST train Z...")
    Z_rst_tr, y_emo_tr, y_emo_te = load_emotion_labels()
    print(f"    RST train Z={Z_rst_tr.shape}, AC test emotion={len(y_emo_te)}")

    # ── [2] AC test + train metadata / non-target labels ──────────────────────
    print("[2] Loading AC metadata...")
    df_test = pd.read_csv(AC_META_CSV)
    df_test = df_test[df_test["split"] == "test"].reset_index(drop=True)
    y_lang_te, y_gender_te, y_spk_te = load_ac_test_labels(df_test)
    assert len(df_test) == len(y_emo_te), \
        f"AC test mismatch: meta {len(df_test)} vs emotion {len(y_emo_te)}"

    df_train = pd.read_csv(AC_TRAIN_META_CSV)
    df_train = df_train[df_train["split"] == "train"].reset_index(drop=True)
    # 72/200 AC train rows have no transcript; StageASRAttrDataset requires a
    # non-NaN target even in inference mode. We never decode AC train (Z
    # extraction + PGD only), so a placeholder is safe.
    df_train["target"] = df_train["target"].fillna("")
    ac_tr_npz = np.load(z_base / "ac_train_meusli_v2.npz")
    y_lang_tr, y_gender_tr = ac_tr_npz["y_lang_tr"], ac_tr_npz["y_gender_tr"]
    y_spk_tr = ac_tr_npz["y_spk_tr"]
    # AC train emotion labels (sorted-alpha encoding to match stage cache)
    emo_classes = sorted(pd.read_csv(AC_META_CSV)["emotion"].unique())
    emo_map     = {e: i for i, e in enumerate(emo_classes)}
    y_emo_tr_ac = df_train["emotion"].map(emo_map).values.astype(np.int64)
    print(f"    AC test: gender_valid={(y_gender_te!=-100).sum()} "
          f"lang_valid={(y_lang_te!=-100).sum()} spk={len(np.unique(y_spk_te))}cls")

    # ── [3] Build emotion attack probe (cross-corpus, RST train) ──────────────
    print("[3] Building emotion attack probe from RST-train LR...")
    emo_sc, emo_clf = fit_probe(Z_rst_tr, y_emo_tr)
    Z_ac_te_clean = np.load(z_base / "rst_meusli_v2.npz")["Z_te"]   # clean AC test Z
    emo_base = probe_acc(emo_sc, emo_clf, Z_ac_te_clean, y_emo_te)
    print(f"    Clean RST->AC emotion baseline: {emo_base:.3f} (ref {EMO_BASE_REF:.3f})")
    attack_probe = build_attack_probe(emo_clf, emo_sc, device)

    # ── [4] Controller + emotion-targeted PGD on AC test ──────────────────────
    print("[4] Loading controller...")
    controller, StageASRAttrDataset = build_controller(device, args.batch_size, AC_META_CSV)
    print("    Controller ready.")

    if not args.force_reextract and te_cache.exists():
        print(f"[5] Loading cached defended AC test Z from {te_cache.name}...")
        Z_sam_te = np.load(te_cache)["Z_te"]
    else:
        print("[5] Running emotion-targeted PGD on AC test (288)...")
        Z_sam_te = attack_split(controller, StageASRAttrDataset, df_test, y_emo_te,
                                attack_probe, device, args.batch_size,
                                args.eps, args.alpha, args.steps, "ac-test")
        np.savez_compressed(te_cache, Z_te=Z_sam_te)
        print(f"    Saved → {te_cache}")

    if not args.force_reextract and tr_cache.exists():
        print(f"[6] Loading cached defended AC train Z from {tr_cache.name}...")
        Z_sam_tr = np.load(tr_cache)["Z_tr"]
    else:
        print("[6] Running emotion-targeted PGD on AC train (200)...")
        # AC train controller uses the AC-train metadata CSV for audio paths.
        ctrl_tr, DS_tr = build_controller(device, args.batch_size, AC_TRAIN_META_CSV)
        Z_sam_tr = attack_split(ctrl_tr, DS_tr, df_train, y_emo_tr_ac,
                                attack_probe, device, args.batch_size,
                                args.eps, args.alpha, args.steps, "ac-train")
        np.savez_compressed(tr_cache, Z_tr=Z_sam_tr)
        print(f"    Saved → {tr_cache}")
        del ctrl_tr; torch.cuda.empty_cache()

    # RST train, emotion-targeted PGD → defended Z for the adaptive emotion probe.
    # Uses the AC_META_CSV controller (RST train rows share that CSV's audio paths);
    # y_emo_tr from the stage cache aligns row-for-row with the split=="train" rows.
    if not args.force_reextract and rst_tr_cache.exists():
        print(f"[6b] Loading cached defended RST train Z from {rst_tr_cache.name}...")
        Z_sam_rst_tr = np.load(rst_tr_cache)["Z_tr"]
    else:
        print(f"[6b] Running emotion-targeted PGD on RST train ({len(y_emo_tr)})...")
        df_rst_train = pd.read_csv(AC_META_CSV)
        df_rst_train = df_rst_train[df_rst_train["split"] == "train"].reset_index(drop=True)
        assert len(df_rst_train) == len(y_emo_tr), \
            f"RST train mismatch: meta {len(df_rst_train)} vs emotion {len(y_emo_tr)}"
        Z_sam_rst_tr = attack_split(controller, StageASRAttrDataset, df_rst_train,
                                    y_emo_tr, attack_probe, device, args.batch_size,
                                    args.eps, args.alpha, args.steps, "rst-train")
        np.savez_compressed(rst_tr_cache, Z_tr=Z_sam_rst_tr)
        print(f"    Saved → {rst_tr_cache}")

    # ── [7] Fixed-probe evaluation (clean-trained probes on defended test Z) ──
    print("\n[7] Fixed-probe evaluation (Table V SAM cells)...")
    Z_ac_tr_clean = ac_tr_npz["Z_tr"]
    g_mask_tr = y_gender_tr != -100
    l_mask_tr = y_lang_tr   != -100
    g_mask_te = y_gender_te != -100
    l_mask_te = y_lang_te   != -100

    gender_fix = fit_probe(Z_ac_tr_clean[g_mask_tr], y_gender_tr[g_mask_tr])
    lang_fix   = fit_probe(Z_ac_tr_clean[l_mask_tr], y_lang_tr[l_mask_tr])
    spk_fix    = fit_probe(Z_ac_tr_clean, y_spk_tr)

    emo_sam    = probe_acc(emo_sc, emo_clf, Z_sam_te, y_emo_te)
    gender_sam = probe_acc(*gender_fix, Z_sam_te, y_gender_te, g_mask_te)
    lang_sam   = probe_acc(*lang_fix,   Z_sam_te, y_lang_te,   l_mask_te)
    spk_sam    = probe_acc(*spk_fix,    Z_sam_te, y_spk_te)
    print(f"    Emotion (target):  {emo_base:.3f} → {emo_sam:.3f}  (ref SAM {EMO_SAM_REF:.3f})")
    print(f"    Gender:            → {gender_sam:.3f}")
    print(f"    Language:          → {lang_sam:.3f}")
    print(f"    Speaker ID:        → {spk_sam:.3f}")

    # ── [8] SMSR^adapt (fresh probes on defended Z) ───────────────────────────
    print("\n[8] SMSR^adapt (fully adaptive attacker)...")
    # Emotion probe retrained on SAM-defended RST train Z (cross-corpus, adaptive):
    emo_adapt    = fit_probe(Z_sam_rst_tr, y_emo_tr)
    # Non-target probes retrained on SAM-defended AC train Z:
    gender_adapt = fit_probe(Z_sam_tr[g_mask_tr], y_gender_tr[g_mask_tr])
    lang_adapt   = fit_probe(Z_sam_tr[l_mask_tr], y_lang_tr[l_mask_tr])

    pred_emo    = emo_adapt[1].predict(emo_adapt[0].transform(Z_sam_te.astype(np.float64)))
    pred_gender = gender_adapt[1].predict(gender_adapt[0].transform(Z_sam_te.astype(np.float64)))
    pred_lang   = lang_adapt[1].predict(lang_adapt[0].transform(Z_sam_te.astype(np.float64)))

    # Adaptive emotion accuracy: how much a fresh emotion probe trained on
    # SAM-defended Z recovers (vs the fixed-probe emo_sam). Higher here = SAM's
    # apparent suppression was probe-specific, not structural.
    emo_adapt_acc = float((pred_emo == y_emo_te).mean())

    target_wrong = pred_emo != y_emo_te
    valid        = g_mask_te & l_mask_te
    gender_right = pred_gender[valid] == y_gender_te[valid]
    lang_right   = pred_lang[valid]   == y_lang_te[valid]
    emo_wrong_v  = target_wrong[valid]
    smsr_adapt   = float((emo_wrong_v & gender_right & lang_right).mean())
    print(f"    Emotion (adaptive probe): {emo_adapt_acc:.3f}  "
          f"(fixed-probe was {emo_sam:.3f})")
    print(f"    SMSR^adapt = {smsr_adapt:.4f}  "
          f"(emo_flip={target_wrong.mean():.3f}, "
          f"gender_keep={gender_right.mean():.3f}, lang_keep={lang_right.mean():.3f})")

    # ── [9] Save ──────────────────────────────────────────────────────────────
    out = {
        "method": "SAM (PGD emotion-targeted) on RST->AC",
        "attack": {"eps": args.eps, "alpha": args.alpha, "steps": args.steps},
        "n_test": len(df_test), "n_train": len(df_train),
        "fixed_probe": {
            "emotion":    {"clean": emo_base, "defended": emo_sam},
            "gender":     {"defended": gender_sam},
            "language":   {"defended": lang_sam},
            "speaker_id": {"defended": spk_sam},
        },
        "adaptive_smsr": {
            "joint": smsr_adapt,
            "emotion_adaptive_acc": emo_adapt_acc,
            "emotion_flip_rate": float(target_wrong.mean()),
            "gender_preservation": float(gender_right.mean()),
            "lang_preservation": float(lang_right.mean()),
            "n_valid": int(valid.sum()),
        },
    }
    out_path = out_dir / "sam_rst_ac_slt.json"
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\n[Done] → {out_path}")
    print(f"\n  Table V SAM row → Gender {gender_sam*100:.1f}  "
          f"Lang {lang_sam*100:.1f}  Spk {spk_sam*100:.1f}  "
          f"SMSR^adapt {smsr_adapt:.3f}")


if __name__ == "__main__":
    main()
