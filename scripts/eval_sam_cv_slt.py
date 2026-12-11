"""
SLT 2026 — SAM on CV for Table IV SAM row.

Runs PGD perturbation (stage=projector, target=speaker_id) on CV test samples,
then evaluates speaker_id, gender, age_group, accent + WER + SMSR^adapt with
the SLT probing setup. (Emotion is not measured here: CommonVoice has no emotion
labels; SAM's emotion cell is produced by the RST->AC SAM run instead.)

Attack: PGD on Z (projector output), ε=0.08, α=4e-3, 20 steps.
Attack probe: PyTorch linear (mean-pool → linear → 71-class) initialised from
              the sklearn LogisticRegression trained on cv_meusli_v2.npz.
Evaluation probes: sklearn LogisticRegression trained on cv_meusli_v2.npz Z_tr.

Produces:
  results/sam_cv_slt.json         — probe accs, WER, SMSR^adapt
  z_cache/cv_meusli_sam_te.npz    — defended test Z (mean-pooled, 3934 × 2048)
  z_cache/cv_meusli_sam_tr.npz    — defended train Z (mean-pooled, N_ADAPT × 2048)

Run inside container (GPU required):
  CUDA_VISIBLE_DEVICES=0 python3 "/workspace/ssepanta/SLT 2026/src/eval_sam_cv_slt.py"

Optional flags:
  --n_wer        N   (default 1000) test samples for WER (same seed as wer_cv_slt.py)
  --n_adapt      N   (default 500)  train samples for SMSR^adapt probes
  --eps          F   (default 0.08)
  --alpha        F   (default 4e-3)
  --steps        N   (default 20)
  --batch_size   N   (default 8)
  --force_reextract  skip caches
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
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader

# ── Paths ──────────────────────────────────────────────────────────────────────

from slt_config import CV_META_CSV_FULL as METADATA_CSV  # noqa: E402  (tier 2: needs audio_path/key)
from slt_config import LABEL_ENC as LABEL_ENC_JSON  # noqa: E402
from slt_config import Z_CACHE as Z_CACHE_BASE  # noqa: E402
from slt_config import OUT_DIR  # noqa: E402
MEUSLI_CKPT    = ("/workspace/.cache/huggingface/hub/"
                  "models--SpeechTek--MEUSLI_projector_v2/snapshots/"
                  "5db38c6547f102734db9e4f52fd5f619fd04287d/model.pt")
LLM_PATH       = "/workspace/SLAM-LLM/models/eurollm-1.7b-instruct"

N_TRAIN_MAX    = 8_192
SEED           = 42
Z_DIM          = 2048

# Table IV reference values (for sanity check, ±2pp)
TABLE_IV_REF = {
    "speaker_id": 0.754, "gender": 0.926, "age_group": 0.827, "accent": 0.882,
}


# ── PyTorch probe for PGD ──────────────────────────────────────────────────────

class SeqLinearProbe(nn.Module):
    """Mean-pool Z_seq → linear → logits. Used for PGD gradient flow."""
    def __init__(self, in_dim: int, n_classes: int):
        super().__init__()
        self.fc = nn.Linear(in_dim, n_classes)

    def forward(self, z_seq: torch.Tensor) -> torch.Tensor:
        return self.fc(z_seq.mean(dim=1))


def build_attack_probe(sklearn_probe, scaler, device: str) -> SeqLinearProbe:
    """
    Convert a fitted (scaler, sklearn LR) to a SeqLinearProbe that operates
    on un-scaled Z.  Folds the StandardScaler into the linear weights so that
    probe(z_raw) == clf(scaler.transform(z_raw)).
    """
    W   = sklearn_probe.coef_.astype(np.float64)    # (n_cls, D)
    b   = sklearn_probe.intercept_.astype(np.float64)  # (n_cls,)
    mu  = scaler.mean_.astype(np.float64)            # (D,)
    sig = scaler.scale_.astype(np.float64)           # (D,)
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


# ── PGD ───────────────────────────────────────────────────────────────────────

def pgd_z(z_seq: torch.Tensor, probe: SeqLinearProbe,
          y: torch.Tensor, eps: float, alpha: float, steps: int) -> torch.Tensor:
    """PGD on Z_seq (B, T, D) to maximise probe cross-entropy on the true class.

    y must be PROBE ROW indices (not raw encoder labels); -100 = no probe row
    for this sample → excluded from the loss (no perturbation gradient).
    """
    if (y == -100).all():
        return z_seq.detach()
    x0 = z_seq.detach()
    x  = x0.clone()
    for _ in range(steps):
        x = x.detach().requires_grad_(True)
        loss = F.cross_entropy(probe(x), y, ignore_index=-100)
        loss.backward()
        with torch.no_grad():
            x = x + alpha * x.grad.sign()
            x = x0 + (x - x0).clamp(-eps, eps)
    return x.detach()


# ── Sklearn probe helpers ──────────────────────────────────────────────────────

def fit_probe(X_tr: np.ndarray, y_tr: np.ndarray):
    sc  = StandardScaler()
    clf = LogisticRegression(max_iter=2000, C=1.0, n_jobs=-1, random_state=SEED)
    clf.fit(sc.fit_transform(X_tr.astype(np.float64)), y_tr)
    return sc, clf


def probe_acc(sc, clf, X: np.ndarray, y: np.ndarray) -> float:
    return float(clf.score(sc.transform(X.astype(np.float64)), y))


def _wer(ref: str, hyp: str) -> float:
    r, h = ref.lower().split(), hyp.lower().split()
    if not r:
        return 0.0 if not h else float(len(h))
    dp = [[0] * (len(r) + 1) for _ in range(len(h) + 1)]
    for i in range(len(h) + 1): dp[i][0] = i
    for j in range(len(r) + 1): dp[0][j] = j
    for i in range(1, len(h) + 1):
        for j in range(1, len(r) + 1):
            dp[i][j] = (dp[i-1][j-1] if h[i-1] == r[j-1]
                        else 1 + min(dp[i-1][j], dp[i][j-1], dp[i-1][j-1]))
    return dp[len(h)][len(r)] / len(r)


def compute_adaptive_smsr(probes, Z_te, te_labels) -> dict:
    """probes: {attr: (sc, clf)}. Target=speaker_id, non-targets=rest."""
    target = "speaker_id"
    non_targets = [k for k in probes if k != target]
    sc_t, clf_t = probes[target]
    pred_t = clf_t.predict(sc_t.transform(Z_te.astype(np.float64)))
    target_wrong = (pred_t != te_labels[target])

    all_nontarget_right = np.ones(len(Z_te), dtype=bool)
    for nt in non_targets:
        sc_n, clf_n = probes[nt]
        pred_n = clf_n.predict(sc_n.transform(Z_te.astype(np.float64)))
        all_nontarget_right &= (pred_n == te_labels[nt])

    joint = float((target_wrong & all_nontarget_right).mean())
    return {
        "joint":            joint,
        "target_flip_rate": float(target_wrong.mean()),
        "per_nontarget":    {
            nt: float((clf_n.predict(sc_n.transform(Z_te.astype(np.float64)))
                        == te_labels[nt]).mean())
            for nt, (sc_n, clf_n) in [(k, probes[k]) for k in non_targets]
        },
    }


# ── Data loading ───────────────────────────────────────────────────────────────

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
    df[["spk_label","gender_label","age_label","accent_label"]] = (
        df[["spk_label","gender_label","age_label","accent_label"]].astype(int))

    train_df = df[df["split"] == "train"].sample(n=N_TRAIN_MAX, random_state=SEED)
    test_df  = df[df["split"] == "test"]

    def labels(sub):
        return {"speaker_id": sub["spk_label"].values,
                "gender":     sub["gender_label"].values,
                "age_group":  sub["age_label"].values,
                "accent":     sub["accent_label"].values}

    return train_df, labels(train_df), test_df, labels(test_df)


# ── Controller builder ─────────────────────────────────────────────────────────

def build_controller(device: str, batch_size: int):
    from stage_sam_control import StageSAMController, StageASRAttrDataset
    args = argparse.Namespace(
        stage="projector", encoder_name="whisper", encoder_path="large-v3-turbo",
        encoder_dim=1280, encoder_projector="linear", encoder_projector_ds_rate=5,
        llm_name="eurollm-1.7b-instruct", llm_path=LLM_PATH, llm_dim=2048,
        ckpt_path=MEUSLI_CKPT, mel_size=128, probe_input_dim=2048,
        heads=["speaker_id"], device=device, batch_size=batch_size, num_workers=0,
        epochs=1, lr=1e-4, dropout=0.0, output_dir="/tmp/sam_cv_slt",
        cache_stage_features=False, overwrite_stage_cache=False,
        attack_eval=False, attack_target="speaker_id", attack_method="pgd",
        attack_eps=0.08, attack_alpha=4e-3, attack_steps=20,
        metadata_csv=METADATA_CSV, qformer_layers=2, max_new_tokens=200,
        num_beams=4, load_meusli_lora=True, meusli_lora_r=8,
        meusli_lora_alpha=32, meusli_lora_dropout=0.05,
        meusli_lora_target_modules=["q_proj", "v_proj"],
    )
    ctrl = StageSAMController(args)
    ctrl.eval()
    return ctrl, StageASRAttrDataset


# ── Main ───────────────────────────────────────────────────────────────────────

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device",           default="cuda:0")
    ap.add_argument("--batch_size",  type=int,   default=8)
    ap.add_argument("--n_wer",       type=int,   default=1000)
    ap.add_argument("--n_adapt",     type=int,   default=500,
                    help="Train samples for SMSR^adapt probe retraining")
    ap.add_argument("--eps",         type=float, default=0.08)
    ap.add_argument("--alpha",       type=float, default=4e-3)
    ap.add_argument("--steps",       type=int,   default=20)
    ap.add_argument("--force_reextract", action="store_true")
    ap.add_argument("--out", default=None,
                    help="output json path (default: results/sam_cv_slt.json)")
    args = ap.parse_args()

    device   = args.device
    z_base   = Path(Z_CACHE_BASE); z_base.mkdir(parents=True, exist_ok=True)
    out_dir  = Path(OUT_DIR);      out_dir.mkdir(parents=True, exist_ok=True)
    te_cache = z_base / "cv_meusli_sam_te.npz"
    tr_cache = z_base / f"cv_meusli_sam_tr_{args.n_adapt}.npz"

    # ── [1] Labels & clean Z ──────────────────────────────────────────────────
    print("[1] Loading CV labels...")
    train_df, tr_labels, test_df, te_labels = load_cv_labels()
    print(f"    train={len(train_df)}, test={len(test_df)}, "
          f"n_spk={len(set(tr_labels['speaker_id']))}")

    print("[2] Loading clean Z_tr from cache...")
    npz_clean = np.load(z_base / "cv_meusli_v2.npz")
    Z_cv_tr   = npz_clean["Z_tr"].astype(np.float64)   # (8192, 2048)
    print(f"    Z_cv_tr={Z_cv_tr.shape}")

    # ── [2] Train sklearn probes (evaluation probes) ──────────────────────────
    print("[3] Training sklearn probes on clean Z_tr...")
    attrs = ["speaker_id", "gender", "age_group", "accent"]
    clean_probes = {a: fit_probe(Z_cv_tr, tr_labels[a]) for a in attrs}
    for a, (sc, clf) in clean_probes.items():
        acc = probe_acc(sc, clf, npz_clean["Z_te"].astype(np.float64), te_labels[a])
        ref = TABLE_IV_REF.get(a, float("nan"))
        ok  = abs(acc - ref) <= 0.02
        print(f"    {a:12s}  clean baseline: {acc:.3f}  (ref={ref:.3f})  "
              f"{'OK' if ok else 'MISMATCH'}")

    # ── [3] Build PyTorch attack probe (from sklearn spk-ID weights) ──────────
    print("[4] Building PyTorch attack probe from sklearn spk-ID weights...")
    sc_spk, clf_spk = clean_probes["speaker_id"]
    attack_probe = build_attack_probe(clf_spk, sc_spk, device)
    n_spk_classes = clf_spk.classes_.shape[0]
    print(f"    probe: 2048 → {n_spk_classes} classes, weights transferred from sklearn")

    # sklearn orders coef_ rows by clf.classes_ (the label values seen in the
    # train subset), so raw encoder labels are NOT row indices when some
    # speakers are missing from the subsample (69 of 71 seen with seed 42).
    # Remap encoder label → probe row; unseen labels → -100 (no attack
    # gradient — the fixed probe has no row for them and can never predict them).
    cls_arr = clf_spk.classes_.astype(np.int64)
    max_lab = int(max(te_labels["speaker_id"].max(), tr_labels["speaker_id"].max()))
    lab_to_row = np.full(max_lab + 1, -100, dtype=np.int64)
    lab_to_row[cls_arr] = np.arange(len(cls_arr))
    n_unseen_te = int((lab_to_row[te_labels["speaker_id"]] == -100).sum())
    print(f"    label→row remap built; test samples w/o probe row: {n_unseen_te}")

    # ── [4] Load StageSAMController ───────────────────────────────────────────
    print("[5] Loading controller (Whisper + MEUSLI + EuroLLM)...")
    controller, StageASRAttrDataset = build_controller(device, args.batch_size)
    print("    Controller ready.")

    # ── [5] WER subset — same random seed as wer_cv_slt.py ───────────────────
    wer_subset_keys = set(
        test_df.sample(n=min(args.n_wer, len(test_df)),
                       random_state=SEED)["key"].tolist()
    )
    print(f"    WER subset: {len(wer_subset_keys)} samples")

    # ── [6] Defended test Z ───────────────────────────────────────────────────
    if not args.force_reextract and te_cache.exists():
        print(f"[6] Loading cached defended test Z from {te_cache.name}...")
        npz_sam_te = np.load(te_cache)
        Z_sam_te   = npz_sam_te["Z_te"]
        wer_clean  = float(npz_sam_te["wer_clean"])
        wer_adv    = float(npz_sam_te["wer_adv"])
        n_wer      = int(npz_sam_te["n_wer"])
    else:
        print("[6] Running PGD on test samples + WER decoding...")
        label_enc = {}
        dataset   = StageASRAttrDataset(
            test_df, controller.tokenizer, label_enc,
            heads=[], prompt=None, mel_size=128, inference_mode=True,
        )
        loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False,
                            num_workers=0, collate_fn=dataset.collate)

        Z_pool_list, refs_clean, hyps_clean, hyps_adv = [], [], [], []
        y_spk_all = torch.from_numpy(
            lab_to_row[te_labels["speaker_id"]]).long().to(device)

        for bi, batch in enumerate(loader):
            batch = {k: v.to(device) if isinstance(v, torch.Tensor) else v
                     for k, v in batch.items()}
            b_start = bi * args.batch_size
            b_end   = min(b_start + args.batch_size, len(test_df))
            y_spk_b = y_spk_all[b_start:b_end]

            with torch.no_grad():
                enc, post_mask = controller.encode_audio(batch)
                Z_seq = controller.project_audio(enc, post_mask)   # (B, T, 2048)

            Z_adv = pgd_z(Z_seq, attack_probe, y_spk_b,
                          args.eps, args.alpha, args.steps)         # (B, T, 2048)
            Z_pool_list.append(Z_adv.mean(dim=1).cpu().float().numpy())

            # WER for subset
            keys_b = [test_df.iloc[b_start + i]["key"] for i in range(b_end - b_start)]
            if any(k in wer_subset_keys for k in keys_b):
                wer_mask = [k in wer_subset_keys for k in keys_b]
                with torch.no_grad():
                    h_clean = controller.generate_from_stage(
                        batch, "projector", Z_seq, {})
                    h_adv   = controller.generate_from_stage(
                        batch, "projector", Z_adv, {})
                refs_b = batch.get("targets", [""] * len(keys_b))
                for i, keep in enumerate(wer_mask):
                    if keep:
                        refs_clean.append(refs_b[i])
                        hyps_clean.append(h_clean[i])
                        hyps_adv.append(h_adv[i])

            if bi % 25 == 0:
                print(f"    {b_end}/{len(test_df)} done...", end="\r")

        print()
        Z_sam_te  = np.concatenate(Z_pool_list, axis=0).astype(np.float32)
        wer_clean = float(np.mean([_wer(r, h) for r, h in zip(refs_clean, hyps_clean)]))
        wer_adv   = float(np.mean([_wer(r, h) for r, h in zip(refs_clean, hyps_adv)]))
        n_wer     = len(refs_clean)
        print(f"    WER clean={wer_clean:.4f}  adv={wer_adv:.4f}  (n={n_wer})")
        np.savez_compressed(te_cache, Z_te=Z_sam_te,
                            wer_clean=wer_clean, wer_adv=wer_adv, n_wer=n_wer)
        print(f"    Saved → {te_cache}")

    print(f"    Z_sam_te: {Z_sam_te.shape}")

    # ── [7] Defended train Z (for SMSR^adapt) ─────────────────────────────────
    if not args.force_reextract and tr_cache.exists():
        print(f"[7] Loading cached defended train Z from {tr_cache.name}...")
        npz_sam_tr = np.load(tr_cache)
        Z_sam_tr   = npz_sam_tr["Z_tr"]
        n_adapt    = Z_sam_tr.shape[0]
    else:
        print(f"[7] Running PGD on {args.n_adapt} train samples...")
        adapt_df = train_df.iloc[:args.n_adapt].reset_index(drop=True)
        adapt_labels_spk = torch.from_numpy(
            lab_to_row[tr_labels["speaker_id"][:args.n_adapt]]).long().to(device)

        label_enc = {}
        dataset_tr = StageASRAttrDataset(
            adapt_df, controller.tokenizer, label_enc,
            heads=[], prompt=None, mel_size=128, inference_mode=True,
        )
        loader_tr = DataLoader(dataset_tr, batch_size=args.batch_size, shuffle=False,
                               num_workers=0, collate_fn=dataset_tr.collate)

        Z_pool_tr = []
        for bi, batch in enumerate(loader_tr):
            batch = {k: v.to(device) if isinstance(v, torch.Tensor) else v
                     for k, v in batch.items()}
            b_start = bi * args.batch_size
            b_end   = min(b_start + args.batch_size, len(adapt_df))
            y_spk_b = adapt_labels_spk[b_start:b_end]

            with torch.no_grad():
                enc, post_mask = controller.encode_audio(batch)
                Z_seq = controller.project_audio(enc, post_mask)

            Z_adv = pgd_z(Z_seq, attack_probe, y_spk_b,
                          args.eps, args.alpha, args.steps)
            Z_pool_tr.append(Z_adv.mean(dim=1).cpu().float().numpy())

            if bi % 10 == 0:
                print(f"    {b_end}/{len(adapt_df)} done...", end="\r")

        print()
        Z_sam_tr = np.concatenate(Z_pool_tr, axis=0).astype(np.float32)
        n_adapt  = Z_sam_tr.shape[0]
        np.savez_compressed(tr_cache, Z_tr=Z_sam_tr)
        print(f"    Saved → {tr_cache}")

    print(f"    Z_sam_tr: {Z_sam_tr.shape}")

    # ── [8] Fixed-probe evaluation ────────────────────────────────────────────
    print("\n[8] Fixed-probe evaluation on defended test Z...")
    fixed_accs = {}
    for a, (sc, clf) in clean_probes.items():
        clean_acc = probe_acc(sc, clf, npz_clean["Z_te"].astype(np.float64),
                              te_labels[a])
        adv_acc   = probe_acc(sc, clf, Z_sam_te.astype(np.float64), te_labels[a])
        fixed_accs[a] = {"clean": clean_acc, "defended": adv_acc}
        print(f"    {a:12s}: {clean_acc:.3f} → {adv_acc:.3f}  (Δ {adv_acc-clean_acc:+.3f})")

    # ── [9] SMSR^adapt ────────────────────────────────────────────────────────
    print("\n[9] SMSR^adapt (fresh probes on defended train Z)...")
    tr_labels_adapt = {a: tr_labels[a][:n_adapt] for a in attrs}
    adapt_probes = {a: fit_probe(Z_sam_tr.astype(np.float64), tr_labels_adapt[a])
                    for a in attrs}
    smsr = compute_adaptive_smsr(adapt_probes, Z_sam_te.astype(np.float64), te_labels)
    print(f"    SMSR^adapt = {smsr['joint']:.4f}")
    print(f"    target_flip_rate = {smsr['target_flip_rate']:.3f}")
    for nt, acc in smsr["per_nontarget"].items():
        print(f"    {nt} preservation = {acc:.3f}")

    # ── [10] Save ─────────────────────────────────────────────────────────────
    out = {
        "method": "SAM (PGD projector-guided)",
        "attack": {"eps": args.eps, "alpha": args.alpha, "steps": args.steps},
        "n_test": len(test_df), "n_adapt_train": n_adapt,
        "probe_acc": {
            a: {
                "clean":    fixed_accs[a]["clean"],
                "defended": fixed_accs[a]["defended"],
                "delta":    fixed_accs[a]["defended"] - fixed_accs[a]["clean"],
            }
            for a in fixed_accs
        },
        "wer": {
            "clean":   wer_clean,
            "defended": wer_adv,
            "delta":    wer_adv - wer_clean,
            "n_samples": n_wer,
        },
        "adaptive_smsr": smsr,
    }
    out_path = Path(args.out) if args.out else Path(OUT_DIR) / "sam_cv_slt.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\n[Done] → {out_path}")

    # Summary
    print(f"\n{'='*55}")
    print(f"  {'Attribute':<14}  {'Clean':>7}  {'Defended':>8}  {'Δ':>6}")
    print(f"  {'-'*45}")
    for a, v in out["probe_acc"].items():
        print(f"  {a:<14}  {v['clean']:>7.3f}  {v['defended']:>8.3f}  {v['delta']:>+6.3f}")
    print(f"  {'WER':<14}  {wer_clean:>7.3f}  {wer_adv:>8.3f}  {wer_adv-wer_clean:>+6.3f}")
    print(f"  {'SMSR^adapt':<14}  {'':>7}  {smsr['joint']:>8.3f}")
    print(f"{'='*55}")


if __name__ == "__main__":
    main()
