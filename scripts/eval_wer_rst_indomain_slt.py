"""
SLT 2026 — WER for the RST->RST in-domain Table V (clean / Family C / PAP / SAM).

Decodes the 752-utt in-domain RST test through EuroLLM and computes WER for each
defense, the utility differentiator for the affective table.

Ground-truth transcripts:
  - TESS   : carrier phrase  "say the word <word>"      (<word> = 2nd filename token)
  - RAVDESS: statement code 01/02 -> two fixed sentences
  - SAVEE  : looked up by filename from savee_transcripts.json (built from the
             AbstractTTS/SAVEE HF dataset: file -> transcription).
So WER covers all 752 in-domain test utterances.

Defenses (all per-frame on the projector output, matched to the privacy eval):
  - Family C : subtract the K=6 emotion-centroid subspace
  - PAP      : subtract the closed-form emotion LEACE eraser (rank<=6)
  - SAM      : emotion-targeted PGD on Z_seq (same eps/alpha/steps as published SAM)

Run inside container (GPU):
  CUDA_VISIBLE_DEVICES=5 python3 \\
    "/workspace/ssepanta/SLT 2026/src/eval_wer_rst_indomain_slt.py" --device cuda:0

Output: results/wer_rst_indomain_slt.json
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, "/workspace/ssepanta/vpc2026")
sys.path.insert(0, "/workspace/ssepanta/SLAM-LLM/src")
sys.path.insert(0, "/workspace/ssepanta/SLAM-LLM/examples/sam_privacy")
sys.path.insert(0, str(Path(__file__).parent))

from fit_leace_projector_slt import fit_leace
from eval_sam_rst_ac_slt import build_attack_probe, pgd_z, fit_probe

from slt_config import RST_META_CSV as CSV  # noqa: E402
Z_CACHE = "/workspace/ssepanta/SLT 2026/results/z_cache"
OUT_DIR = "/workspace/ssepanta/SLT 2026/results"
MEUSLI_CKPT = ("/workspace/.cache/huggingface/hub/"
               "models--SpeechTek--MEUSLI_projector_v2/snapshots/"
               "5db38c6547f102734db9e4f52fd5f619fd04287d/model.pt")
LLM_PATH = "/workspace/SLAM-LLM/models/eurollm-1.7b-instruct"

RAVDESS_STMT = {"01": "kids are talking by the door",
                "02": "dogs are sitting by the door"}
SAVEE_MAP_PATH = f"{OUT_DIR}/savee_transcripts.json"


def normalize(t: str) -> str:
    """Lowercase, strip punctuation, collapse whitespace (standard WER norm) —
    essential for these very short utterances (a trailing period is ~25% WER)."""
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9 ]", " ", t.lower())).strip()


def reconstruct_gt(audio_path: str, spk: str, savee_map: dict):
    base = os.path.basename(str(audio_path))
    if spk.startswith("tess"):
        parts = base.split("_")
        return f"say the word {parts[1]}" if len(parts) >= 2 else None
    if spk.startswith("ravdess"):
        f = base.split("-")
        return RAVDESS_STMT.get(f[4]) if len(f) >= 5 else None
    if spk.startswith("savee"):
        return savee_map.get(base)
    return None


def _wer(ref: str, hyp: str) -> float:
    r, h = normalize(ref).split(), normalize(hyp).split()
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


def fit_family_c_emotion(Z_tr, y_emo, K=6):
    mu = Z_tr.mean(0, keepdims=True)
    cents = np.stack([Z_tr[y_emo == c].mean(0) for c in np.unique(y_emo)]) - mu
    _, _, Vt = np.linalg.svd(cents, full_matrices=False)
    V_K = Vt[:K].T
    return V_K @ V_K.T, mu.squeeze(0)


def build_controller(device, batch_size):
    from stage_sam_control import StageSAMController, StageASRAttrDataset
    args = argparse.Namespace(
        stage="projector", encoder_name="whisper", encoder_path="large-v3-turbo",
        encoder_dim=1280, encoder_projector="linear", encoder_projector_ds_rate=5,
        llm_name="eurollm-1.7b-instruct", llm_path=LLM_PATH, llm_dim=2048,
        ckpt_path=MEUSLI_CKPT, mel_size=128, probe_input_dim=2048,
        heads=["emotion"], device=device, batch_size=batch_size, num_workers=0,
        epochs=1, lr=1e-4, dropout=0.0, output_dir="/tmp/wer_rst_indomain",
        cache_stage_features=False, overwrite_stage_cache=False,
        attack_eval=False, attack_target="emotion", attack_method="pgd",
        attack_eps=0.08, attack_alpha=4e-3, attack_steps=20,
        metadata_csv=CSV, qformer_layers=2, max_new_tokens=200,
        num_beams=4, load_meusli_lora=True, meusli_lora_r=8,
        meusli_lora_alpha=32, meusli_lora_dropout=0.05,
        meusli_lora_target_modules=["q_proj", "v_proj"],
    )
    ctrl = StageSAMController(args)
    ctrl.eval()
    return ctrl, StageASRAttrDataset


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--batch_size", type=int, default=8)
    ap.add_argument("--eps", type=float, default=0.08)
    ap.add_argument("--alpha", type=float, default=4e-3)
    ap.add_argument("--steps", type=int, default=20)
    ap.add_argument("--skip_sam", action="store_true")
    ap.add_argument("--out", default=None,
                    help="output json path (default: results/wer_rst_indomain_slt.json)")
    args = ap.parse_args()
    device = args.device

    print("[1] Labels + GT transcripts...")
    df = pd.read_csv(CSV)
    tr = df[df["split"] == "train"].reset_index(drop=True)
    te = df[df["split"] == "test"].reset_index(drop=True)
    emap = {e: i for i, e in enumerate(sorted(df["emotion"].unique()))}
    y_emo_tr = tr["emotion"].map(emap).values.astype(np.int64)
    y_emo_te = te["emotion"].map(emap).values.astype(np.int64)
    savee_map = json.load(open(SAVEE_MAP_PATH)) if os.path.exists(SAVEE_MAP_PATH) else {}
    if not savee_map:
        print(f"    [warn] {SAVEE_MAP_PATH} missing — SAVEE will be excluded from WER")
    gt = [reconstruct_gt(p, s, savee_map)
          for p, s in zip(te["audio_path"], te["speaker_id"])]
    has_gt = np.array([g is not None for g in gt])
    # StageASRAttrDataset needs a non-NaN target; put GT (or "") so refs come back.
    te = te.copy(); te["target"] = [g if g else "" for g in gt]
    print(f"    test {len(te)}  with-GT {has_gt.sum()}  no-GT {(~has_gt).sum()}")

    print("[2] Fit Family C (K=6) + emotion LEACE from RST-train Z...")
    Z_tr = np.load(f"{Z_CACHE}/rst_meusli_v2.npz")["Z_tr"]
    P_fc, mu_fc = fit_family_c_emotion(Z_tr, y_emo_tr, K=6)
    P_le, A_le, mu_le, rk = fit_leace(Z_tr, y_emo_tr, len(emap), ridge=1e-3)
    print(f"    LEACE rank={rk}")
    Pfc_t = torch.from_numpy(P_fc).float().to(device)
    mfc_t = torch.from_numpy(mu_fc).float().to(device)
    Ple_t = torch.from_numpy(P_le).float().to(device)   # keep-projection (r'=P r + A mu)
    Ale_mu = torch.from_numpy(A_le @ mu_le).float().to(device)

    attack_probe = None
    if not args.skip_sam:
        print("[3] Emotion attack probe (clean RST-train LR) for SAM PGD...")
        sc, clf = fit_probe(Z_tr, y_emo_tr)
        attack_probe = build_attack_probe(clf, sc, device)

    print("[4] Controller...")
    controller, DS = build_controller(device, args.batch_size)
    controller.gen_kwargs["no_repeat_ngram_size"] = 4

    dataset = DS(te, controller.tokenizer, {}, heads=[], prompt=None,
                 mel_size=128, inference_mode=True)
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False,
                        num_workers=0, collate_fn=dataset.collate)
    y_all = torch.from_numpy(y_emo_te).long().to(device)

    refs, H = [], {"clean": [], "family_c": [], "pap": []}
    if not args.skip_sam:
        H["sam"] = []
    print("[5] Decoding...")
    for bi, batch in enumerate(loader):
        batch = {k: v.to(device) if isinstance(v, torch.Tensor) else v
                 for k, v in batch.items()}
        with torch.no_grad():
            enc, post_mask = controller.encode_audio(batch)
            Z = controller.project_audio(enc, post_mask)          # (B,T,D)
            B, T, D = Z.shape
            Zf = Z.reshape(B * T, D)
            Z_fc = (Zf - mfc_t - (Zf - mfc_t) @ Pfc_t.T + mfc_t).reshape(B, T, D)
            Z_pap = (Zf @ Ple_t.T + Ale_mu).reshape(B, T, D)      # r' = P r + A mu
            H["clean"].extend(controller.generate_from_stage(batch, "projector", Z, {}))
            H["family_c"].extend(controller.generate_from_stage(batch, "projector", Z_fc, {}))
            H["pap"].extend(controller.generate_from_stage(batch, "projector", Z_pap, {}))
        if not args.skip_sam:
            y_b = y_all[bi * args.batch_size: bi * args.batch_size + B]
            Z_sam = pgd_z(Z, attack_probe, y_b, args.eps, args.alpha, args.steps)
            with torch.no_grad():
                H["sam"].extend(controller.generate_from_stage(batch, "projector", Z_sam, {}))
        refs.extend(batch.get("targets", [""] * B))
        if bi % 5 == 0:
            print(f"    {len(refs)}/{len(te)} decoded...", end="\r")
    print()

    print("[6] WER (all in-domain test utts with GT)...")
    idx = np.where(has_gt)[0]
    out = {"n_test": len(te), "n_wer": int(len(idx)),
           "note": "WER over all utts with GT (TESS+RAVDESS reconstructed, SAVEE from HF map)",
           "leace_rank": rk, "wer": {}}
    for k, hyps in H.items():
        w = float(np.mean([_wer(refs[i], hyps[i]) for i in idx]))
        out["wer"][k] = w
        print(f"    {k:9s} WER = {w*100:5.1f}")
    out["delta_vs_clean"] = {k: out["wer"][k] - out["wer"]["clean"]
                             for k in out["wer"] if k != "clean"}

    p = Path(args.out) if args.out else Path(OUT_DIR) / "wer_rst_indomain_slt.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    json.dump(out, open(p, "w"), indent=2)
    print(f"[Done] -> {p}")


if __name__ == "__main__":
    main()
