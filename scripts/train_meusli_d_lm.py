"""
MEUSLI-D with LM loss (train_meusli_d_lm.py).

Replaces the CTC content loss with next-token prediction through frozen EuroLLM
so that the trained projector produces Z natively compatible with EuroLLM decoding.

Loss:
    L = w_lm * L_LM  +  L_spk      (lambda lives inside the GRL, DANN-style)

where:
    L_LM  = cross-entropy(EuroLLM(Z_injected), shifted transcript tokens)
    L_spk = cross-entropy(GRL(Z_mean), speaker_labels)

EuroLLM is kept frozen throughout; gradients flow back through its embedding
projection into Z and then into the projector weights.

Transcript injection (v3 — aligned to StageSAMController inference):
    Layout per sample (matches StageASRAttrDataset training mode exactly):
        [speech_PH x n_speech] [BOS "USER: <prompt>\n ASSISTANT:" <transcript>] [EOS]
    Z replaces the speech placeholder positions in the input embeddings.
    The LM loss is computed on the transcript + EOS tokens.
    The LLM carries the MEUSLI LoRA adapters (q/v_proj, r=8) loaded from the
    MEUSLI checkpoint — same model the controller decodes with.

v3 rationale: v2 reached lm=2.47 but decoded at 81% WER because training used
a different prompt ("Transcribe speech to text.", BOS-first layout) and a
vanilla EuroLLM (no LoRA), while eval decodes with the chat template and the
LoRA-adapted LLM. v3 removes both mismatches and warm-starts from v2 ep049.

Data:
    Reuses the meusli_d cache (cached E tensors + speaker labels).
    Transcripts are read from LibriSpeech .trans.txt files alongside the flac.

Usage:
    CUDA_VISIBLE_DEVICES=0 python3 src/train_meusli_d_lm.py \\
        --cache_dir   /workspace/ssepanta/vpc2026/cache/meusli_d \\
        --out_dir     /workspace/ssepanta/vpc2026/checkpoints/meusli_d_lm \\
        --meusli_ckpt /workspace/.cache/huggingface/hub/models--SpeechTek--MEUSLI_projector_v2/snapshots/5db38c6547f102734db9e4f52fd5f619fd04287d/model.pt \\
        --llm_path    /workspace/SLAM-LLM/models/eurollm-1.7b-instruct \\
        --device cuda:0

Resume from checkpoint (no --restart):
    re-run the same command

Force fresh start:
    add --restart
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from transformers import AutoTokenizer, AutoModelForCausalLM

import os
import sys
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
sys.path.insert(0, "/workspace/ssepanta/vpc2026")
sys.path.insert(0, "/workspace/ssepanta/SLAM-LLM/src")

from whisper_anon.meusli_d.model import MeusliDProjector, SpeakerClassifier, gradient_reversal

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

# v7: train on the cached E EXACTLY AS STORED — 1500 frames = the full 30s
# Whisper window including its REAL silence padding. This is byte-identical to
# what the eval pipeline feeds the model (same layout, same prompt position,
# same silence statistics) and matches the original MEUSLI recipe.
# History: v1-v5 paired 3s random crops with full transcripts (overshoot
# disease); v6 fixed alignment but used a 10s window + synthetic silence —
# trained at 100 speech tokens, eval at 300 → layout mismatch, garbled decode.
# MAX_DUR_S keeps the subset compute-tractable; alignment holds for any
# utterance <= 30s regardless.
MAX_DUR_S = 10.0
SEGMENT_Z = 300   # full 30 s at 10 fps
SEGMENT_E = 1500  # full 30 s at 50 fps

# Prompt — byte-identical to StageASRAttrDataset (stage_sam_control.py), which is
# what eval_wer_cv_slt.py decodes with. Trailing space in PROMPT_TEXT is intentional.
PROMPT_TEXT = (
    "Transcribe speech to text. Output the transcription directly without "
    "redundant content. Ensure that the output is not duplicated. "
)
PROMPT_TEMPLATE = "USER: {}\n ASSISTANT:"

# Number of Z frames injected into the LLM context as speech tokens.
# Must be <= SEGMENT_Z; trimmed to actual Z length at runtime.
MAX_SPEECH_TOKENS = 300   # = SEGMENT_Z (full 30 s window, matches eval layout)


# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------

def _load_librispeech_transcripts(cache_dir: str) -> dict[str, str]:
    """Build {stem: transcript} from LibriSpeech .trans.txt files.

    Paths in meta.json use /workspace/... Docker paths; we remap to host if needed.
    Returns a dict keyed on the stem (e.g. '100-121669-0001').
    """
    with open(Path(cache_dir) / "meta.json") as f:
        meta = json.load(f)

    trans_cache: dict[str, str] = {}
    trans_files_seen: set[str] = set()

    for entry in meta:
        raw_path = entry["path"]
        # Remap Docker → host path so this script works outside container too
        host_path = (
            raw_path
            .replace("/workspace/corpora/", "/workspace/corpora/")
            .replace("/workspace/ssepanta/", "/workspace/ssepanta/")
        )
        p = Path(host_path)
        trans_file = p.parent / f"{p.parent.name}-{p.parent.parent.name}.trans.txt"
        # Try the standard LibriSpeech naming: <spk>-<chapter>.trans.txt
        if not trans_file.exists():
            # fallback: any .trans.txt in the same dir
            candidates = list(p.parent.glob("*.trans.txt"))
            if candidates:
                trans_file = candidates[0]
            else:
                continue

        if str(trans_file) not in trans_files_seen:
            trans_files_seen.add(str(trans_file))
            with open(trans_file) as tf:
                for line in tf:
                    line = line.strip()
                    if not line:
                        continue
                    parts = line.split(" ", 1)
                    if len(parts) == 2:
                        trans_cache[parts[0]] = parts[1].lower()

    print(f"[Transcripts] Loaded {len(trans_cache)} entries from {len(trans_files_seen)} files")
    return trans_cache


class MeusliDLMDataset(Dataset):
    """Same as MeusliDDataset but also returns (E, spk_label, transcript)."""

    def __init__(
        self,
        cache_dir: str,
        trans_cache: dict[str, str],
        min_dur: float = 1.5,
    ) -> None:
        meta_path = Path(cache_dir) / "meta.json"
        with open(meta_path) as f:
            raw = json.load(f)

        self.items = []
        skipped = 0
        for entry in raw:
            dur = entry.get("dur", 0.0)
            if dur < min_dur or dur > MAX_DUR_S:
                skipped += 1
                continue
            stem = Path(entry["path"]).stem
            transcript = trans_cache.get(stem)
            if not transcript:
                skipped += 1
                continue
            self.items.append((entry, transcript))

        print(
            f"[Dataset] {len(self.items)} utterances "
            f"({skipped} skipped: dur outside [{min_dur}, {MAX_DUR_S}]s or no transcript)"
        )

        # Pad short utterances with Whisper-encoded SILENCE (not zeros): this is
        # exactly what the eval pipeline feeds the model after the speech ends
        # (whisper.pad_or_trim zero-pads the WAVEFORM, then encodes). Built once
        # by build_silence_E (cached in the cache dir); zeros as fallback.
        sil_path = Path(cache_dir) / "silence_E.pt"
        self.silence_E = (torch.load(sil_path, weights_only=True)
                          if sil_path.exists() else None)
        print(f"[Dataset] silence-E padding: "
              f"{'loaded' if self.silence_E is not None else 'NOT FOUND — zero padding'}")

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int):
        entry, transcript = self.items[idx]

        E      = torch.load(entry["E_path"], weights_only=True)   # (T_e, 1280)
        label  = torch.tensor(entry["spk_label"], dtype=torch.long)

        # v7: NO trimming — the cached E's 30s padding is REAL Whisper-encoded
        # silence (whisper.pad_or_trim of the waveform), byte-identical to what
        # the eval pipeline produces. Training on the full 1500-frame window
        # gives the model the exact eval layout (300 speech tokens, same prompt
        # position, same silence statistics).
        # (The v4-v6 trim was right for the crop-based variants; with full
        # windows the padding must stay.)

        # Align + crop/pad to SEGMENT length
        T_e = E.shape[0]
        T_z = T_e // 5

        if T_z > SEGMENT_Z:
            s_z = torch.randint(0, T_z - SEGMENT_Z, (1,)).item()
            s_e = s_z * 5
            # .clone(): the slice is a view of the full 1500-frame storage;
            # without it, worker->main IPC ships the whole 7.3MB tensor through
            # /dev/shm (10x traffic) and can kill workers in shm-limited containers.
            E = E[s_e : s_e + SEGMENT_E].clone()
        else:
            # T_e may be any integer now that we trim to true duration
            # (e.g. 153 for a 3.06s clip): clamp to SEGMENT_E exactly.
            if T_e >= SEGMENT_E:
                E = E[:SEGMENT_E].clone()
            else:
                pad_n = SEGMENT_E - T_e
                if self.silence_E is not None:
                    pad = self.silence_E[:pad_n].to(E.dtype)
                else:
                    pad = E.new_zeros(pad_n, E.shape[-1])
                E = torch.cat([E, pad], dim=0)

        return E, label, transcript


def _collate_lm(batch):
    E_list, label_list, trans_list = zip(*batch)
    return (
        torch.stack(E_list),      # (B, SEGMENT_E, 1280)
        torch.stack(label_list),  # (B,)
        list(trans_list),         # list[str]
    )


# ---------------------------------------------------------------------------
# LM helpers
# ---------------------------------------------------------------------------

def _get_embed_tokens(llm):
    """Return the token embedding module (works for plain and peft-wrapped models)."""
    return llm.get_input_embeddings()


def _get_lm_head(llm):
    if hasattr(llm, "lm_head"):
        return llm.lm_head
    if hasattr(llm, "cls"):
        return llm.cls
    raise AttributeError("Cannot find lm_head on the LLM")


def build_lm_targets(
    tokenizer,
    transcripts: list[str],
    n_speech_tokens: int,
    device,
    max_text_tokens: int = 128,
):
    """
    Build inputs_embeds-compatible token-id sequences and LM labels.

    Replicates StageASRAttrDataset training mode (stage_sam_control.py) exactly:
        example_ids = tokenizer.encode(prompt + transcript) + [EOS]
        seq         = [speech_PH x n_speech_tokens] + example_ids
        labels      = -100 on speech + prompt positions; transcript + EOS predicted
    where prompt = PROMPT_TEMPLATE.format(PROMPT_TEXT) and tokenizer.encode adds
    BOS at the start of the text segment (i.e. BOS sits AFTER the speech tokens,
    matching the controller — not at sequence start).

    inputs_ids : (B, seq_len)   — token ids for text positions, 0 at speech positions
    labels     : (B, seq_len)   — -100 everywhere except transcript + EOS positions
    speech_mask: (B, seq_len)   — True at speech placeholder positions
    """
    eos_id = tokenizer.eos_token_id
    pad_id = tokenizer.pad_token_id or eos_id

    prompt     = PROMPT_TEMPLATE.format(PROMPT_TEXT)
    prompt_len = len(tokenizer.encode(prompt))   # includes BOS, like the controller

    SPEECH_PH = 0   # placeholder id at speech positions (overwritten by Z embeddings)

    seqs, labels, smasks = [], [], []
    for t in transcripts:
        # Encode prompt+transcript together so tokenizer merges at the
        # "ASSISTANT:"/transcript boundary match the controller byte-for-byte.
        ex_ids = tokenizer.encode(prompt + t)
        ex_ids = ex_ids[: prompt_len + max_text_tokens]
        ex_ids.append(eos_id)

        seq   = [SPEECH_PH] * n_speech_tokens + ex_ids
        lab   = [-100] * (n_speech_tokens + prompt_len) + ex_ids[prompt_len:]
        smask = [True] * n_speech_tokens + [False] * len(ex_ids)

        seqs.append(seq); labels.append(lab); smasks.append(smask)

    max_len = max(len(s) for s in seqs)

    def pad_seq(seq, val):
        return seq + [val] * (max_len - len(seq))

    input_ids   = torch.tensor([pad_seq(s, pad_id) for s in seqs],
                               dtype=torch.long, device=device)
    label_ids   = torch.tensor([pad_seq(l, -100) for l in labels],
                               dtype=torch.long, device=device)
    speech_mask = torch.tensor([pad_seq(m, False) for m in smasks],
                               dtype=torch.bool, device=device)
    # Length-based attention mask (EuroLLM pad==eos, so identity vs pad_id is
    # ambiguous — the final EOS must stay attended).
    attn_mask = torch.tensor(
        [[1] * len(s) + [0] * (max_len - len(s)) for s in seqs],
        dtype=torch.long, device=device)

    return input_ids, label_ids, speech_mask, attn_mask


def lm_loss_from_z(
    llm,
    Z: torch.Tensor,             # (B, T_z, 2048)
    input_ids: torch.Tensor,     # (B, seq_len)
    label_ids: torch.Tensor,     # (B, seq_len)
    speech_mask: torch.Tensor,   # (B, seq_len)  True = speech position
    attn_mask: torch.Tensor,     # (B, seq_len)
) -> torch.Tensor:
    """
    Inject Z into the LLM input embeddings at speech positions and compute
    next-token cross-entropy.  EuroLLM parameters are frozen; gradients
    flow back through the embedding multiplication into Z (and hence into
    the projector).
    """
    embed_tokens = _get_embed_tokens(llm)

    # Token embeddings (B, seq_len, 2048) — no gradient for text tokens
    with torch.no_grad():
        tok_embeds = embed_tokens(input_ids.clamp(min=0))  # clamp 0 for speech PH

    # Replace speech positions with Z frames
    # speech_mask: (B, L); Z: (B, T_z, 2048); fill position-by-position
    n_speech = speech_mask[0].sum().item()
    z_len    = min(int(n_speech), Z.shape[1])

    inputs_embeds = tok_embeds.clone()
    for b in range(Z.shape[0]):
        pos_idx = speech_mask[b].nonzero(as_tuple=False).squeeze(1)  # (n_speech,)
        fill    = pos_idx[:z_len]
        inputs_embeds[b, fill] = Z[b, :z_len]

    # Forward through frozen LLM — gradients do flow through inputs_embeds
    out = llm(
        inputs_embeds=inputs_embeds,
        attention_mask=attn_mask,
        return_dict=True,
    )
    logits = out.logits  # (B, seq_len, vocab_size)

    # Shift: predict position t+1 from position t
    shift_logits = logits[:, :-1, :].contiguous()
    shift_labels = label_ids[:, 1:].contiguous()

    loss = F.cross_entropy(
        shift_logits.view(-1, shift_logits.size(-1)),
        shift_labels.view(-1),
        ignore_index=-100,
    )
    return loss


# ---------------------------------------------------------------------------
# Phase scheduler (simplified: no semantic/emo/anchor — only LM + GRL)
# ---------------------------------------------------------------------------

class LMPhaseScheduler:
    """
    Phase 0 (ep 0-2):       Classifier warmup only (projector frozen, GRL off)
    Phase 1 (ep 3-4):       LM + classifier (detached); GRL off — short, since
                            the MEUSLI-init projector is already LM-compatible
                            once the dataset trims silence padding
    Phase 2 (ep 5+):        LM + GRL; lambda ramps 0 → LAM_MAX over GRL_RAMP epochs

    Note (v4): w_spk no longer exists — the classifier loss always enters the
    total at weight 1.0; lambda only scales the reversed gradient (DANN).
    """
    LAM_MAX   = 0.2   # reversal strength cap
    GRL_RAMP  = 15
    GRL_START = 5

    def get_weights(self, epoch: int) -> dict:
        if epoch < 3:
            return dict(w_lm=0.0, grl_lambda=0.0, phase=0)
        if epoch < self.GRL_START:
            return dict(w_lm=1.0, grl_lambda=0.0, phase=1)
        t = min((epoch - self.GRL_START) / self.GRL_RAMP, 1.0)
        return dict(w_lm=1.0, grl_lambda=self.LAM_MAX * t, phase=2)


# ---------------------------------------------------------------------------
# Training loop
# ---------------------------------------------------------------------------

def train(args) -> None:
    device  = args.device
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    log_path = out_dir / "train.log"
    log_f    = open(log_path, "a")

    def log(msg: str) -> None:
        print(msg)
        print(msg, file=log_f, flush=True)

    # ── Load transcripts ──────────────────────────────────────────────────────
    log("[Init] Loading LibriSpeech transcripts...")
    trans_cache = _load_librispeech_transcripts(args.cache_dir)

    # ── Dataset & loader ──────────────────────────────────────────────────────
    dataset = MeusliDLMDataset(args.cache_dir, trans_cache)
    # num_workers=0: container shm is tight (worker bus errors at bs>=32, pin
    # thread crashes); loading is light file reads and LM epochs are
    # LLM-compute-bound, so in-process loading costs little.
    loader  = DataLoader(
        dataset, batch_size=args.batch_size, shuffle=True,
        num_workers=0, pin_memory=False, collate_fn=_collate_lm, drop_last=True,
    )

    # ── Projector + speaker classifier (trainable) ────────────────────────────
    if args.meusli_ckpt:
        projector = MeusliDProjector.from_meusli_checkpoint(args.meusli_ckpt)
    else:
        projector = MeusliDProjector()
    if args.init_projector:
        # Warm start (e.g. v2 ep049): overrides the MEUSLI init above.
        projector.load_state_dict(
            torch.load(args.init_projector, map_location="cpu", weights_only=True),
            strict=True,
        )
        print(f"[Init] Projector warm-started from {args.init_projector}")
    projector = projector.to(device)

    classifier = SpeakerClassifier(
        in_dim=2048, hidden_dim=512, n_speakers=args.n_speakers
    ).to(device)

    # ── EuroLLM (frozen, with MEUSLI LoRA) ────────────────────────────────────
    log(f"[Init] Loading EuroLLM from {args.llm_path}...")
    tokenizer = AutoTokenizer.from_pretrained(args.llm_path)
    tokenizer.pad_token_id = tokenizer.eos_token_id

    llm = AutoModelForCausalLM.from_pretrained(
        args.llm_path, torch_dtype=torch.float32
    ).to(device)

    # The deployed pipeline (StageSAMController) decodes with MEUSLI's LoRA
    # adapters loaded into EuroLLM. Training against the vanilla LLM optimises
    # Z for the wrong model (v2 root cause #2) — so load the same adapters here.
    if args.meusli_ckpt:
        sd = torch.load(args.meusli_ckpt, map_location="cpu")
        if isinstance(sd, dict) and "model_state" in sd:
            sd = sd["model_state"]
        llm_sd = {k.replace("llm.", "", 1): v for k, v in sd.items()
                  if k.startswith("llm.")}
        if llm_sd and any("lora_" in k for k in llm_sd):
            from peft import LoraConfig, TaskType, get_peft_model
            peft_cfg = LoraConfig(
                task_type=TaskType.CAUSAL_LM, inference_mode=False,
                r=8, lora_alpha=32, lora_dropout=0.05,
                target_modules=["q_proj", "v_proj"], bias="none",
            )
            llm = get_peft_model(llm, peft_cfg)
            llm.load_state_dict(llm_sd, strict=False)
            n_lora = sum(1 for k in llm_sd if "lora_" in k)
            log(f"    MEUSLI LoRA loaded ({n_lora} adapter tensors, q/v_proj r=8).")
        else:
            log("    [WARN] No LoRA keys in meusli_ckpt — training vanilla LLM "
                "(will NOT match controller decoding).")

    for p in llm.parameters():
        p.requires_grad_(False)
    llm.eval()
    log(f"    EuroLLM loaded; params frozen.")

    # ── Checkpoint resume ─────────────────────────────────────────────────────
    scheduler   = LMPhaseScheduler()
    if args.lam_max is not None:
        scheduler.LAM_MAX = args.lam_max
        log(f"[Init] LAM_MAX overridden to {args.lam_max}")
    start_epoch = 0
    latest_path = out_dir / "latest.pt"

    # Optimizer states are restored lazily: the optimizers do not exist yet
    # (they are built at the first phase boundary inside the loop), so we stash
    # the saved states here and load them right after the optimizers are created
    # for the resumed epoch. This avoids resetting Adam moments (no loss blip).
    resume_opt_proj_state = None
    resume_opt_cls_state  = None
    resume_phase          = None

    if latest_path.exists() and not args.restart:
        ck = torch.load(latest_path, map_location=device, weights_only=False)
        projector.load_state_dict(ck["projector"])
        classifier.load_state_dict(ck["classifier"])
        start_epoch = ck["epoch"] + 1
        resume_opt_proj_state = ck.get("opt_proj")
        resume_opt_cls_state  = ck.get("opt_cls")
        resume_phase          = scheduler.get_weights(start_epoch)["phase"]
        log(f"[Train] Resumed from epoch {ck['epoch']} "
            f"(restoring optimizer state for phase {resume_phase})")

    # ── Training ──────────────────────────────────────────────────────────────
    # Separate optimizers with different LRs so a classifier gradient spike
    # cannot propagate into the projector through a shared optimizer state.
    opt_proj: Optional[torch.optim.Optimizer] = None
    opt_cls:  Optional[torch.optim.Optimizer] = None
    current_phase = -1

    for epoch in range(start_epoch, args.epochs):
        weights = scheduler.get_weights(epoch)
        phase   = weights["phase"]

        # Rebuild optimizers at phase boundaries
        if phase != current_phase:
            if phase == 0:
                for p in projector.parameters():
                    p.requires_grad_(False)
                opt_proj = None
                opt_cls  = torch.optim.AdamW(
                    classifier.parameters(), lr=args.lr_cls, weight_decay=1e-4
                )
                log(f"[Train] Phase 0: classifier warmup "
                    f"({sum(p.numel() for p in classifier.parameters()):,} params)")
            else:
                for p in projector.parameters():
                    p.requires_grad_(True)
                opt_proj = torch.optim.AdamW(
                    projector.parameters(), lr=args.lr, weight_decay=1e-4
                )
                opt_cls  = torch.optim.AdamW(
                    classifier.parameters(), lr=args.lr_cls, weight_decay=1e-4
                )
                log(f"[Train] Phase {phase}: projector+classifier "
                    f"(proj={sum(p.numel() for p in projector.parameters()):,} "
                    f"cls={sum(p.numel() for p in classifier.parameters()):,})")
            current_phase = phase

            # On a resume, restore Adam moments for the optimizers just built,
            # but only if the resumed epoch is in the same phase the saved state
            # came from (optimizer param-groups differ across phases). Fire once.
            if resume_phase is not None and phase == resume_phase:
                if opt_proj is not None and resume_opt_proj_state is not None:
                    opt_proj.load_state_dict(resume_opt_proj_state)
                    log("[Train] Restored opt_proj state from checkpoint")
                if opt_cls is not None and resume_opt_cls_state is not None:
                    opt_cls.load_state_dict(resume_opt_cls_state)
                    log("[Train] Restored opt_cls state from checkpoint")
            resume_phase = None  # only attempt restore once

        projector.train() if phase > 0 else projector.eval()
        classifier.train()

        t0    = time.time()
        acc   = {"lm": 0.0, "spk": 0.0, "total": 0.0}
        n_ok  = 0

        for E_b, label_b, trans_b in loader:
            E_b     = E_b.to(device)
            label_b = label_b.to(device)

            # Forward projector
            if phase == 0:
                with torch.no_grad():
                    Z = projector(E_b)
            else:
                Z = projector(E_b)           # (B, T_z, 2048)

            z_mean = Z.mean(dim=1)           # (B, 2048)

            # Speaker adversarial loss (textbook DANN economics):
            #   - the classifier ALWAYS trains at full strength (weight 1.0);
            #   - lambda applies ONLY to the reversed gradient reaching the
            #     projector (inside gradient_reversal).
            # When GRL is off, detach so classifier gradients cannot train the
            # projector to HELP speaker identification.
            # (v1-v3 flaw: l_spk was weighted by grl_lambda in the total, which
            # scaled the classifier's own learning by lambda and the projector's
            # reversal by lambda^2.)
            if weights["grl_lambda"] > 0:
                z_in = gradient_reversal(z_mean, weights["grl_lambda"])
            else:
                z_in = z_mean.detach()
            spk_logits = classifier.net(z_in)
            l_spk = F.cross_entropy(spk_logits, label_b)

            # LM loss
            if weights["w_lm"] > 0:
                n_speech = min(MAX_SPEECH_TOKENS, Z.shape[1])
                input_ids, label_ids, speech_mask, attn_mask = build_lm_targets(
                    tokenizer, trans_b, n_speech, device
                )
                l_lm = lm_loss_from_z(llm, Z, input_ids, label_ids, speech_mask, attn_mask)
            else:
                l_lm = torch.tensor(0.0, device=device)

            # Z-scale anchor: blocks the adversarial scale-explosion escape
            # (v5 ep006: the projector beat the classifier by blowing up ||Z||,
            # spk loss 452 -> 3806, taking lm down with it). Penalizes relative
            # RMS drift from a healthy reference. Off when --z_anchor_rms 0.
            if args.z_anchor_rms > 0 and weights["w_lm"] > 0:
                rms = Z.pow(2).mean().sqrt()
                l_anchor = args.z_anchor_w * (rms / args.z_anchor_rms - 1.0) ** 2
            else:
                l_anchor = torch.tensor(0.0, device=device)

            # Separate backward passes with independent gradient clipping.
            # Classifier gets its own step so a GRL spike stays contained.
            if opt_proj is not None:
                opt_proj.zero_grad()
            opt_cls.zero_grad()

            # Classifier loss always at weight 1.0 (lambda is inside the GRL).
            total = weights["w_lm"] * l_lm + l_spk + l_anchor
            total.backward()

            if opt_proj is not None:
                nn.utils.clip_grad_norm_(projector.parameters(), 1.0)
                opt_proj.step()
            # Classifier clip at 5.0 (not 1.0): typical gradnorms are 2-6 on the
            # 921-way task; clipping to 1.0 throttled learning (v5 grid).
            nn.utils.clip_grad_norm_(classifier.parameters(), 5.0)
            opt_cls.step()

            acc["lm"]    += l_lm.item()
            acc["spk"]   += l_spk.item()
            acc["anch"]  = acc.get("anch", 0.0) + l_anchor.item()
            acc["total"] += total.item()
            n_ok += 1

        avgs    = {k: v / max(n_ok, 1) for k, v in acc.items()}
        elapsed = time.time() - t0
        log(
            f"Epoch {epoch:03d} ph={phase} "
            f"lm={avgs['lm']:.4f} spk={avgs['spk']:.4f} "
            f"anch={avgs.get('anch', 0.0):.4f} "
            f"total={avgs['total']:.4f} | {elapsed:.0f}s"
        )

        ck = {
            "epoch":      epoch,
            "projector":  projector.state_dict(),
            "classifier": classifier.state_dict(),
            "opt_proj":   opt_proj.state_dict() if opt_proj else None,
            "opt_cls":    opt_cls.state_dict(),
            "weights":    weights,
        }
        torch.save(ck, out_dir / f"epoch_{epoch:03d}.pt")
        torch.save(ck, latest_path)

        if (epoch + 1) % args.save_every == 0:
            proj_path = out_dir / f"projector_epoch_{epoch:03d}.pt"
            torch.save(projector.state_dict(), proj_path)
            log(f"  [Save] {proj_path.name}")

    log_f.close()


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main() -> None:
    ap = argparse.ArgumentParser(description="Train MEUSLI-D projector with LM loss")
    ap.add_argument("--cache_dir",   required=True,
                    help="meusli_d feature cache built by build_meusli_d_cache.py")
    ap.add_argument("--out_dir",     required=True,
                    help="Checkpoint output directory")
    ap.add_argument("--meusli_ckpt", default=None,
                    help="MEUSLI model.pt checkpoint for projector weight init "
                         "AND the LLM LoRA adapters (skip to start from random + vanilla LLM)")
    ap.add_argument("--init_projector", default=None,
                    help="Warm-start projector from a projector_epoch_*.pt state dict "
                         "(e.g. v2 ep049); overrides --meusli_ckpt projector init")
    ap.add_argument("--llm_path",    required=True,
                    help="Path to EuroLLM 1.7B (or compatible) model directory")
    ap.add_argument("--n_speakers",  type=int, default=921,
                    help="Speaker classifier classes (LibriSpeech-360 = 921)")
    ap.add_argument("--device",      default="cuda:0")
    ap.add_argument("--batch_size",  type=int, default=16,
                    help="16 matches the CTC recipe; the 921-way classifier needs "
                         "the class density (bs8+lr1e-3 = prior-thrash, v1-v4 bug). "
                         "Drop to 8 only if the LM forward OOMs.")
    ap.add_argument("--epochs",      type=int, default=50)
    ap.add_argument("--lr",          type=float, default=1e-4,
                    help="Projector learning rate")
    ap.add_argument("--lr_cls",      type=float, default=1e-4,
                    help="Classifier learning rate. 1e-4 (CTC-proven). 1e-3 causes "
                         "class-churn thrash on the 921-way task: the classifier "
                         "converges to the prior predictor and GRL never engages "
                         "(root cause of dead spk loss in v1-v4).")
    ap.add_argument("--save_every",  type=int, default=5,
                    help="Save projector-only .pt every N epochs")
    ap.add_argument("--restart",     action="store_true",
                    help="Ignore existing checkpoint and start from scratch")
    ap.add_argument("--z_anchor_rms", type=float, default=0.0,
                    help="If >0, anchor RMS(Z) to this value (blocks adversarial "
                         "scale explosion). v5-ep005 healthy reference: 6.73")
    ap.add_argument("--z_anchor_w",  type=float, default=5.0,
                    help="Weight of the Z-RMS anchor penalty")
    ap.add_argument("--lam_max",     type=float, default=None,
                    help="Override scheduler LAM_MAX (GRL reversal strength cap)")
    train(ap.parse_args())


if __name__ == "__main__":
    main()
