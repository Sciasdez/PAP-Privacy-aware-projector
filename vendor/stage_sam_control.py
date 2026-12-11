#!/usr/bin/env python3
import argparse
import json
import os
from pathlib import Path
from types import SimpleNamespace
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
import whisper
from peft import LoraConfig, TaskType, get_peft_model
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

from sam_privacy_core import (
    AttackConfig,
    IGNORE_LABEL,
    LabelEncoderDict,
    MultiHeadProbe,
    MultiTaskCriterion,
    compute_metrics,
    compute_smsr_batch,
    fgsm_attack,
    pgd_attack,
    set_seed,
)
from slam_llm.models.slam_model import setup_encoder, setup_encoder_projector, setup_llm, setup_tokenizer


DEFAULT_HEADS = ["gender", "age_group", "accent", "emotion", "speaker_id"]


class StageASRAttrDataset(Dataset):
    def __init__(
        self,
        df: pd.DataFrame,
        tokenizer,
        label_enc: LabelEncoderDict,
        heads: List[str],
        prompt: Optional[str],
        mel_size: int,
        inference_mode: bool = False,
    ):
        self.df = df.reset_index(drop=True)
        self.tokenizer = tokenizer
        self.label_enc = label_enc
        self.heads = heads
        self.prompt = prompt or "Transcribe speech to text. Output the transcription directly without redundant content. Ensure that the output is not duplicated. "
        self.prompt_template = "USER: {}\n ASSISTANT:"
        self.answer_template = "{}"
        self.mel_size = mel_size
        self.ignore_index = -100
        self.inference_mode = inference_mode

    def __len__(self):
        return len(self.df)

    def _get_audio_path(self, row: pd.Series) -> str:
        for col in ["audio_path", "source"]:
            if col in row and pd.notna(row[col]):
                return str(row[col])
        raise ValueError("metadata row missing audio_path/source")

    def _get_target(self, row: pd.Series) -> str:
        for col in ["target", "transcript"]:
            if col in row and pd.notna(row[col]):
                return str(row[col])
        raise ValueError("metadata row missing target/transcript")

    def __getitem__(self, idx: int):
        row = self.df.iloc[idx]
        audio_path = self._get_audio_path(row)
        target = self._get_target(row)
        key = str(row.get("key", idx))

        audio_raw = whisper.load_audio(audio_path)
        audio_raw = whisper.pad_or_trim(audio_raw)
        audio_mel = whisper.log_mel_spectrogram(audio_raw, n_mels=self.mel_size).permute(1, 0)
        audio_length = (audio_mel.shape[0] + 1) // 2
        audio_length = audio_length // 5
        audio_pseudo = torch.full((audio_length,), -1, dtype=torch.long)

        prompt = self.prompt_template.format(self.prompt)
        prompt_ids = self.tokenizer.encode(prompt)
        prompt_length = len(prompt_ids)

        if self.inference_mode:
            prompt_ids_t = torch.tensor(prompt_ids, dtype=torch.long)
            example_ids = torch.cat((audio_pseudo, prompt_ids_t))
            example_mask = example_ids.ge(-1)
            out = {
                "input_ids": example_ids,
                "attention_mask": example_mask,
                "audio_mel": audio_mel,
                "audio_length": audio_length,
                "prompt_length": prompt_length,
                "key": key,
                "target_text": target,
            }
        else:
            example = prompt + self.answer_template.format(target)
            example_ids = self.tokenizer.encode(example)
            example_ids.append(self.tokenizer.eos_token_id)
            example_ids = torch.tensor(example_ids, dtype=torch.long)
            example_ids = torch.cat((audio_pseudo, example_ids))

            labels_ids = example_ids.clone()
            labels_ids[: audio_length + prompt_length] = -1
            example_mask = example_ids.ge(-1)
            label_mask = labels_ids.ge(0)
            example_ids[~example_mask] = 0
            labels_ids[~label_mask] = self.ignore_index

            out = {
                "input_ids": example_ids,
                "labels": labels_ids,
                "attention_mask": example_mask,
                "audio_mel": audio_mel,
                "audio_length": audio_length,
                "prompt_length": prompt_length,
                "key": key,
                "target_text": target,
            }
        for h in self.heads:
            out[h] = torch.tensor(self.label_enc.encode(h, row.get(h, np.nan)), dtype=torch.long)
        return out

    @classmethod
    def padding(cls, sequence, padding_length, padding_idx=0, padding_side="right"):
        if isinstance(sequence, torch.Tensor):
            if sequence.ndimension() == 2:
                if padding_length >= 0:
                    sequence = torch.nn.functional.pad(sequence, (0, 0, 0, padding_length))
                else:
                    sequence = sequence[:padding_length]
            else:
                pad_tensor = torch.full(([abs(padding_length)] + list(sequence.size())[1:]), padding_idx, dtype=sequence.dtype)
                if padding_length >= 0:
                    sequence = torch.cat((pad_tensor, sequence)) if padding_side == "left" else torch.cat((sequence, pad_tensor))
                else:
                    sequence = sequence[:padding_length]
        else:
            raise TypeError("Unsupported sequence type for padding")
        return sequence

    def collate(self, samples):
        input_prompt_lengths = [s["audio_length"] + s["prompt_length"] for s in samples]
        input_answer_lengths = [len(s["input_ids"]) - s["audio_length"] - s["prompt_length"] for s in samples]
        input_prompt_max_length = max(input_prompt_lengths)
        input_answer_max_length = max(input_answer_lengths)

        input_ids = torch.stack([
            self.padding(
                self.padding(samples[i]["input_ids"], input_prompt_max_length - input_prompt_lengths[i], self.tokenizer.pad_token_id, padding_side="left"),
                input_answer_max_length - input_answer_lengths[i], self.tokenizer.pad_token_id
            ) for i in range(len(samples))
        ])
        attention_mask = torch.stack([
            self.padding(
                self.padding(samples[i]["attention_mask"], input_prompt_max_length - input_prompt_lengths[i], False, padding_side="left"),
                input_answer_max_length - input_answer_lengths[i], False
            ) for i in range(len(samples))
        ])
        audio_mel_max_length = max([s["audio_mel"].shape[0] for s in samples])
        audio_mel = torch.stack([self.padding(s["audio_mel"], audio_mel_max_length - s["audio_mel"].shape[0], 0) for s in samples])
        audio_mel_post_mask = torch.zeros(len(samples), (audio_mel_max_length + 1) // 2)
        for i, sample in enumerate(samples):
            audio_mel_post_mask[i, : (sample["audio_mel"].shape[0] + 1) // 2] = 1

        modality_mask = torch.zeros_like(attention_mask)
        for i in range(len(samples)):
            padding_left = input_prompt_max_length - input_prompt_lengths[i]
            modality_mask[i, padding_left:padding_left + samples[i]["audio_length"]] = True

        out = {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "audio_mel": audio_mel,
            "audio_mel_post_mask": audio_mel_post_mask,
            "modality_mask": modality_mask,
            "keys": [s["key"] for s in samples],
            "targets": [s["target_text"] for s in samples],
        }
        if not self.inference_mode:
            labels = torch.stack([
                self.padding(
                    self.padding(samples[i]["labels"], input_prompt_max_length - input_prompt_lengths[i], self.ignore_index, padding_side="left"),
                    input_answer_max_length - input_answer_lengths[i], self.ignore_index
                ) for i in range(len(samples))
            ])
            out["labels"] = labels
        for h in self.heads:
            out[h] = torch.stack([s[h] for s in samples], dim=0)
        return out


class CachedStageDataset(Dataset):
    def __init__(self, cache_obj: Dict[str, torch.Tensor], heads: List[str]) -> None:
        self.feats = cache_obj["feats"]
        self.mask = cache_obj["mask"]
        self.heads = heads
        self.labels = {h: cache_obj[h] for h in heads}

    def __len__(self):
        return int(self.feats.shape[0])

    def __getitem__(self, idx: int):
        out = {
            "feats": self.feats[idx],
            "mask": self.mask[idx] if self.mask is not None else None,
        }
        for h in self.heads:
            out[h] = self.labels[h][idx]
        return out


def collate_cached_stage(batch):
    out = {"feats": torch.stack([x["feats"] for x in batch], dim=0)}
    masks = [x["mask"] for x in batch]
    out["mask"] = None if masks[0] is None else torch.stack(masks, dim=0)
    for h in [k for k in batch[0].keys() if k not in {"feats", "mask"}]:
        out[h] = torch.stack([x[h] for x in batch], dim=0)
    return out


def _split_df(df: pd.DataFrame, train_name: str, dev_name: str, test_name: str):
    train_df = df[df["split"] == train_name].reset_index(drop=True)
    dev_df = df[df["split"] == dev_name].reset_index(drop=True)
    test_df = df[df["split"] == test_name].reset_index(drop=True)
    if len(dev_df) == 0:
        dev_df = test_df.copy()
    return train_df, dev_df, test_df


def _shuffle_train_labels(train_df: pd.DataFrame, head: str, seed: int) -> pd.DataFrame:
    if head not in train_df.columns:
        raise ValueError(f"Cannot shuffle labels for missing head column: {head}")
    valid_mask = train_df[head].notna()
    if int(valid_mask.sum()) <= 1:
        return train_df
    shuffled = train_df.loc[valid_mask, head].sample(frac=1.0, random_state=seed).to_numpy()
    out = train_df.copy()
    out.loc[valid_mask, head] = shuffled
    return out


def _apply_subset_policy(
    train_df: pd.DataFrame,
    dev_df: pd.DataFrame,
    test_df: pd.DataFrame,
    subset_head: Optional[str],
    subset_classes: Optional[int],
    max_train_rows: Optional[int],
    max_dev_rows: Optional[int],
    max_test_rows: Optional[int],
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    if subset_head and subset_classes:
        if subset_head not in train_df.columns:
            raise ValueError(f"subset_head '{subset_head}' not found in metadata.")
        top_classes = (
            train_df[subset_head]
            .dropna()
            .astype(str)
            .value_counts()
            .head(int(subset_classes))
            .index
            .tolist()
        )
        train_df = train_df[train_df[subset_head].astype(str).isin(top_classes)].reset_index(drop=True)
        dev_df = dev_df[dev_df[subset_head].astype(str).isin(top_classes)].reset_index(drop=True)
        test_df = test_df[test_df[subset_head].astype(str).isin(top_classes)].reset_index(drop=True)

    if max_train_rows:
        train_df = train_df.head(int(max_train_rows)).reset_index(drop=True)
    if max_dev_rows:
        dev_df = dev_df.head(int(max_dev_rows)).reset_index(drop=True)
    if max_test_rows:
        test_df = test_df.head(int(max_test_rows)).reset_index(drop=True)

    return train_df, dev_df, test_df


class StageSAMController(torch.nn.Module):
    def __init__(self, args):
        super().__init__()
        self.device = args.device
        train_cfg = SimpleNamespace(
            enable_fsdp=False,
            enable_ddp=False,
            freeze_encoder=True,
            freeze_llm=True,
            quantization=False,
            low_cpu_fsdp=False,
            use_fast_kernels=False,
            use_peft=False,
        )
        model_cfg = SimpleNamespace(
            encoder_name=args.encoder_name,
            encoder_path=args.encoder_path,
            llm_name=args.llm_name,
            llm_path=args.llm_path,
            encoder_dim=args.encoder_dim,
            llm_dim=args.llm_dim,
            encoder_projector=args.encoder_projector,
            encoder_projector_ds_rate=args.encoder_projector_ds_rate,
            qformer_layers=args.qformer_layers,
        )
        self.tokenizer = setup_tokenizer(train_cfg, model_cfg)
        self.encoder = setup_encoder(train_cfg, model_cfg)
        self.projector = setup_encoder_projector(train_cfg, model_cfg)
        self.llm = setup_llm(train_cfg, model_cfg)
        self.encoder_name = args.encoder_name
        self.projector_name = args.encoder_projector
        self.gen_kwargs = {
            "max_new_tokens": args.max_new_tokens,
            "num_beams": args.num_beams,
            "do_sample": False,
        }
        if args.ckpt_path:
            sd = torch.load(args.ckpt_path, map_location="cpu")
            if isinstance(sd, dict) and "model_state" in sd:
                sd = sd["model_state"]
            if isinstance(sd, dict):
                enc_sd = {k.replace("encoder.", "", 1): v for k, v in sd.items() if k.startswith("encoder.")}
                if enc_sd:
                    self.encoder.load_state_dict(enc_sd, strict=False)
                prj_sd = {k.replace("encoder_projector.", "", 1): v for k, v in sd.items() if k.startswith("encoder_projector.")}
                if prj_sd and self.projector is not None:
                    self.projector.load_state_dict(prj_sd, strict=False)
                llm_sd = {k.replace("llm.", "", 1): v for k, v in sd.items() if k.startswith("llm.")}
                if llm_sd and args.load_meusli_lora:
                    self._load_meusli_lora(llm_sd, args)

        self.encoder.eval()
        if self.projector is not None:
            self.projector.eval()
        self.llm.eval()
        self.to(self.device)

    def _load_meusli_lora(self, llm_sd: Dict[str, torch.Tensor], args) -> None:
        # MEUSLI paper applies LoRA to the frozen EuroLLM backend.
        # The released checkpoint stores only the LoRA adapter weights.
        if not any("lora_" in k for k in llm_sd.keys()):
            self.llm.load_state_dict(llm_sd, strict=False)
            return

        if not hasattr(self.llm, "peft_config"):
            peft_cfg = LoraConfig(
                task_type=TaskType.CAUSAL_LM,
                inference_mode=False,
                r=args.meusli_lora_r,
                lora_alpha=args.meusli_lora_alpha,
                lora_dropout=args.meusli_lora_dropout,
                target_modules=args.meusli_lora_target_modules,
                bias="none",
            )
            self.llm = get_peft_model(self.llm, peft_cfg)
            for p in self.llm.parameters():
                p.requires_grad = False
            self.llm.eval()

        missing, unexpected = self.llm.load_state_dict(llm_sd, strict=False)
        if unexpected:
            print(f"[MEUSLI LoRA] unexpected keys: {len(unexpected)}")
        if missing:
            # Missing base-model keys are expected; only adapter weights exist in checkpoint.
            print(f"[MEUSLI LoRA] missing keys after adapter load: {len(missing)}")

    def _embed_tokens(self, input_ids: torch.Tensor) -> torch.Tensor:
        if hasattr(self.llm, "shared"):
            return self.llm.shared(input_ids)
        if hasattr(self.llm.model, "embed_tokens"):
            return self.llm.model.embed_tokens(input_ids)
        if hasattr(self.llm.model.model, "embed_tokens"):
            return self.llm.model.model.embed_tokens(input_ids)
        return self.llm.model.model.model.embed_tokens(input_ids)

    def encode_audio(self, batch) -> Tuple[torch.Tensor, torch.Tensor]:
        audio_mel = batch["audio_mel"].to(self.device)
        post_mask = batch["audio_mel_post_mask"].to(self.device)
        if self.encoder_name != "whisper":
            raise NotImplementedError("stage_sam_control currently supports whisper encoder only.")
        enc = self.encoder.extract_variable_length_features(audio_mel.permute(0, 2, 1))
        return enc, post_mask

    def project_audio(self, enc: torch.Tensor, post_mask: torch.Tensor) -> torch.Tensor:
        if self.projector is None:
            return enc
        if self.projector_name == "q-former":
            return self.projector(enc, post_mask)
        return self.projector(enc)

    def build_inputs_embeds(self, batch, proj: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        input_ids = batch["input_ids"].to(self.device).clone()
        attention_mask = batch["attention_mask"].to(self.device)
        modality_mask = batch["modality_mask"].to(self.device)
        input_ids[input_ids == -1] = 0
        inputs_embeds = self._embed_tokens(input_ids)

        start_idx = (modality_mask == True).float().argmax(dim=1)
        lengths = torch.clamp(modality_mask.sum(dim=1), max=proj.shape[1]).tolist()
        proj_pad = torch.zeros_like(inputs_embeds)
        for i in range(proj.shape[0]):
            proj_pad[i, start_idx[i]:start_idx[i] + lengths[i]] = proj[i][: lengths[i]]
        inputs_embeds = proj_pad + inputs_embeds * (~modality_mask[:, :, None])
        return inputs_embeds, attention_mask

    def _pack_speech_positions(self, hidden: torch.Tensor, attention_mask: torch.Tensor, modality_mask: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        speech_pos = (modality_mask > 0) & (attention_mask > 0)
        seqs = []
        lengths = []
        for b in range(hidden.size(0)):
            sel = hidden[b][speech_pos[b]]
            seqs.append(sel)
            lengths.append(int(sel.size(0)))
        max_len = max(lengths) if lengths else 0
        if max_len == 0:
            packed = hidden.new_zeros((hidden.size(0), 1, hidden.size(-1)))
            mask = torch.zeros((hidden.size(0), 1), dtype=torch.bool, device=hidden.device)
            return packed, mask
        packed = hidden.new_zeros((hidden.size(0), max_len, hidden.size(-1)))
        mask = torch.zeros((hidden.size(0), max_len), dtype=torch.bool, device=hidden.device)
        for b, sel in enumerate(seqs):
            t = sel.size(0)
            packed[b, :t] = sel
            mask[b, :t] = True
        return packed, mask

    @torch.no_grad()
    def extract_stage(self, batch, stage: str) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, torch.Tensor]]:
        enc, post_mask = self.encode_audio(batch)
        if stage == "encoder":
            mask = torch.ones(enc.shape[:2], dtype=torch.bool, device=enc.device)
            ctx = {"post_mask": post_mask}
            return enc, mask, ctx

        proj = self.project_audio(enc, post_mask)
        if stage == "projector":
            mask = torch.ones(proj.shape[:2], dtype=torch.bool, device=proj.device)
            return proj, mask, {}

        if stage != "llm":
            raise ValueError(f"Unsupported stage: {stage}")
        inputs_embeds, attention_mask = self.build_inputs_embeds(batch, proj)
        modality_mask = batch["modality_mask"].to(self.device)
        out = self.llm(inputs_embeds=inputs_embeds, attention_mask=attention_mask, output_hidden_states=True, return_dict=True)
        hidden = out.hidden_states[-1]
        speech_hidden, speech_mask = self._pack_speech_positions(hidden, attention_mask, modality_mask)
        return speech_hidden, speech_mask, {"attention_mask": attention_mask, "proj": proj}

    @torch.no_grad()
    def generate_from_stage(self, batch, stage: str, rep: torch.Tensor, ctx: Dict[str, torch.Tensor]) -> List[str]:
        if stage == "encoder":
            proj = self.project_audio(rep, ctx["post_mask"])
            inputs_embeds, attention_mask = self.build_inputs_embeds(batch, proj)
            out_tokens = self.llm.generate(
                inputs_embeds=inputs_embeds,
                attention_mask=attention_mask,
                bos_token_id=self.tokenizer.bos_token_id,
                eos_token_id=self.tokenizer.eos_token_id,
                pad_token_id=self.tokenizer.pad_token_id,
                **self.gen_kwargs,
            )
            input_len = batch["input_ids"].shape[1]
            new_tokens = out_tokens[:, input_len:] if out_tokens.ndim == 2 and out_tokens.shape[1] > input_len else out_tokens
            return self.tokenizer.batch_decode(new_tokens, skip_special_tokens=True)

        if stage == "projector":
            inputs_embeds, attention_mask = self.build_inputs_embeds(batch, rep)
            out_tokens = self.llm.generate(
                inputs_embeds=inputs_embeds,
                attention_mask=attention_mask,
                bos_token_id=self.tokenizer.bos_token_id,
                eos_token_id=self.tokenizer.eos_token_id,
                pad_token_id=self.tokenizer.pad_token_id,
                **self.gen_kwargs,
            )
            input_len = batch["input_ids"].shape[1]
            new_tokens = out_tokens[:, input_len:] if out_tokens.ndim == 2 and out_tokens.shape[1] > input_len else out_tokens
            return self.tokenizer.batch_decode(new_tokens, skip_special_tokens=True)

        if stage == "llm":
            if "labels" not in batch:
                raise RuntimeError(
                    "LLM-stage utility generation requires teacher-forced labels. "
                    "Use --skip_utility_eval for llm-stage runs."
                )
            labels = batch["labels"].to(self.device)
            logits = self.llm.get_output_embeddings()(rep)
            pred_ids = logits.argmax(dim=-1)
            texts = []
            for i in range(pred_ids.shape[0]):
                keep = labels[i] != IGNORE_LABEL
                seq = pred_ids[i][keep].detach().cpu()
                texts.append(self.tokenizer.decode(seq, skip_special_tokens=True))
            return texts
        raise ValueError(f"Unsupported stage: {stage}")


def _word_error_rate(ref: str, hyp: str) -> float:
    r = ref.lower().split()
    h = hyp.lower().split()
    dp = [[0] * (len(r) + 1) for _ in range(len(h) + 1)]
    for i in range(len(h) + 1):
        dp[i][0] = i
    for j in range(len(r) + 1):
        dp[0][j] = j
    for i in range(1, len(h) + 1):
        for j in range(1, len(r) + 1):
            if h[i - 1] == r[j - 1]:
                dp[i][j] = dp[i - 1][j - 1]
            else:
                dp[i][j] = min(dp[i - 1][j - 1], dp[i - 1][j], dp[i][j - 1]) + 1
    return float(dp[-1][-1] / max(len(r), 1))


def _compute_wer_summary(refs: List[str], hyps: List[str]) -> Dict[str, float]:
    wers = [_word_error_rate(r, h) for r, h in zip(refs, hyps)]
    return {"mean_wer": float(np.mean(wers)) if wers else float("nan"), "num_samples": len(wers)}


def _cache_path(output_dir: str, split_name: str, stage: str) -> Path:
    return Path(output_dir) / "stage_cache" / f"{split_name}_{stage}.pt"


def _pad_cached_feat_batches(feat_batches: List[torch.Tensor], mask_batches: List[Optional[torch.Tensor]]):
    if not feat_batches:
        raise ValueError("No feature batches available for caching.")
    max_t = max(int(x.shape[1]) for x in feat_batches)
    padded_feats = []
    padded_masks = []
    any_mask = any(m is not None for m in mask_batches)
    for feats, mask in zip(feat_batches, mask_batches):
        pad_t = max_t - int(feats.shape[1])
        if pad_t > 0:
            feats = torch.nn.functional.pad(feats, (0, 0, 0, pad_t))
        padded_feats.append(feats)
        if any_mask:
            if mask is None:
                mask = torch.ones(feats.shape[0], feats.shape[1] - pad_t, dtype=torch.bool)
            if pad_t > 0:
                mask = torch.nn.functional.pad(mask, (0, pad_t), value=False)
            padded_masks.append(mask)
    return torch.cat(padded_feats, dim=0), (None if not any_mask else torch.cat(padded_masks, dim=0))


@torch.no_grad()
def materialize_stage_cache(args, controller, loader, heads: List[str], split_name: str):
    out_path = _cache_path(args.output_dir, split_name, args.stage)
    if args.cache_stage_features and out_path.exists() and not args.overwrite_stage_cache:
        print(f"Using stage cache: {out_path}")
        return torch.load(out_path, map_location="cpu")

    if args.cache_stage_features:
        out_path.parent.mkdir(parents=True, exist_ok=True)

    feats_all, mask_all = [], []
    label_all = {h: [] for h in heads}
    for batch in tqdm(loader, desc=f"Cache {split_name} [{args.stage}]", dynamic_ncols=True):
        feats, mask, _ = controller.extract_stage(batch, args.stage)
        feats_all.append(feats.cpu())
        mask_all.append(mask.cpu() if mask is not None else None)
        for h in heads:
            label_all[h].append(batch[h].cpu())

    feats_cat, mask_cat = _pad_cached_feat_batches(feats_all, mask_all)
    cache_obj = {
        "feats": feats_cat,
        "mask": mask_cat,
    }
    for h in heads:
        cache_obj[h] = torch.cat(label_all[h], dim=0)

    if args.cache_stage_features:
        torch.save(cache_obj, out_path)
        print(f"Wrote stage cache: {out_path}")
    return cache_obj


def _extract_labels(batch, heads, device):
    return {h: batch[h].to(device) for h in heads}


def train_probe(args, controller, probe, crit, train_loader, dev_loader, heads):
    opt = torch.optim.Adam(probe.parameters(), lr=args.lr)
    best_f1 = float("-inf")
    best_path = Path(args.output_dir) / "best_probe.pt"
    for epoch in range(1, args.epochs + 1):
        probe.train()
        pbar = tqdm(train_loader, desc=f"Train epoch {epoch}/{args.epochs}", dynamic_ncols=True)
        for batch in pbar:
            if "feats" in batch:
                feats = batch["feats"].to(args.device)
                mask = batch["mask"].to(args.device) if batch["mask"] is not None else None
                labels = _extract_labels(batch, heads, args.device)
            else:
                feats, mask, _ = controller.extract_stage(batch, args.stage)
                labels = _extract_labels(batch, heads, args.device)
            opt.zero_grad(set_to_none=True)
            out = probe(feats, mask)
            loss, _ = crit.total_loss(out, labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(probe.parameters(), args.grad_clip)
            opt.step()
            pbar.set_postfix(loss=f"{float(loss.item()):.4f}")

        metrics = eval_clean(args, controller, probe, dev_loader, heads)
        macro = float(np.mean([metrics[h]["macro_f1"] for h in heads]))
        print(f"epoch={epoch} dev_macro_f1={macro:.4f}")
        if macro > best_f1:
            best_f1 = macro
            torch.save({"probe": probe.state_dict()}, best_path)
    if best_path.exists():
        probe.load_state_dict(torch.load(best_path, map_location=args.device)["probe"])
    return probe


@torch.no_grad()
def eval_clean(args, controller, probe, loader, heads):
    probe.eval()
    y_true = {h: [] for h in heads}
    y_pred = {h: [] for h in heads}
    for batch in tqdm(loader, desc=f"Eval clean [{args.stage}]", dynamic_ncols=True):
        if "feats" in batch:
            feats = batch["feats"].to(args.device)
            mask = batch["mask"].to(args.device) if batch["mask"] is not None else None
        else:
            feats, mask, _ = controller.extract_stage(batch, args.stage)
        out = probe(feats, mask)
        for h in heads:
            pred = out[h].argmax(dim=-1).cpu()
            true = batch[h]
            valid = true != IGNORE_LABEL
            if valid.any():
                y_true[h].extend(true[valid].tolist())
                y_pred[h].extend(pred[valid].tolist())
    return {h: compute_metrics(np.array(y_true[h]), np.array(y_pred[h])) for h in heads}


def eval_attack(args, controller, probe, loader, utility_loader, heads):
    probe.eval()
    cfg = AttackConfig(
        eps=args.attack_eps,
        alpha=args.attack_alpha,
        steps=args.attack_steps,
        lam=args.attack_lam,
        preserve_mode=args.attack_preserve_mode,
        relaxed_min_preserved=args.relaxed_min_preserved,
    )
    crit = MultiTaskCriterion({h: 1.0 for h in heads})
    total_success, total_count = 0, 0
    per_true = {h: [] for h in heads}
    per_clean = {h: [] for h in heads}
    per_adv = {h: [] for h in heads}
    refs, hyps_clean, hyps_adv = [], [], []

    if utility_loader is not None and args.stage == "llm":
        raise RuntimeError(
            "LLM-stage utility evaluation is not supported by the current runner. "
            "Re-run llm-stage experiments with --skip_utility_eval."
        )

    iterator = zip(loader, utility_loader) if utility_loader is not None else ((batch, None) for batch in loader)
    for batch, utility_batch in tqdm(iterator, total=len(loader), desc=f"Eval attack [{args.stage}:{args.attack_target}]", dynamic_ncols=True):
        feats, mask, ctx = controller.extract_stage(batch, args.stage)
        labels = _extract_labels(batch, heads, args.device)
        valid_target = labels[args.attack_target] != IGNORE_LABEL
        if valid_target.sum().item() == 0:
            continue

        feats = feats[valid_target]
        mask = mask[valid_target] if mask is not None else None
        labels = {h: y[valid_target] for h, y in labels.items()}
        batch_small = {}
        for k, v in batch.items():
            if torch.is_tensor(v) and v.shape[0] == valid_target.shape[0]:
                batch_small[k] = v[valid_target.cpu()]
            elif isinstance(v, list) and len(v) == valid_target.shape[0]:
                idxs = valid_target.cpu().numpy().tolist()
                batch_small[k] = [vv for vv, keep in zip(v, idxs) if keep]
            else:
                batch_small[k] = v
        utility_small = None
        if utility_batch is not None:
            utility_small = {}
            for k, v in utility_batch.items():
                if torch.is_tensor(v) and v.shape[0] == valid_target.shape[0]:
                    utility_small[k] = v[valid_target.cpu()]
                elif isinstance(v, list) and len(v) == valid_target.shape[0]:
                    idxs = valid_target.cpu().numpy().tolist()
                    utility_small[k] = [vv for vv, keep in zip(v, idxs) if keep]
                else:
                    utility_small[k] = v
        ctx = {k: (v[valid_target] if torch.is_tensor(v) and v.shape[0] == valid_target.shape[0] else v) for k, v in ctx.items()}

        clean = {h: probe(feats, mask)[h].argmax(dim=-1) for h in heads}
        if args.attack_method == "fgsm":
            adv_feats = fgsm_attack(probe, feats, mask, labels, crit, args.attack_target, cfg)
        else:
            adv_feats = pgd_attack(probe, feats, mask, labels, crit, args.attack_target, cfg)
        adv = {h: probe(adv_feats, mask)[h].argmax(dim=-1) for h in heads}

        suc, cnt = compute_smsr_batch(clean, adv, args.attack_target, heads, cfg.relaxed_min_preserved)
        total_success += suc
        total_count += cnt

        if utility_small is not None:
            clean_text = controller.generate_from_stage(utility_small, args.stage, feats.detach(), ctx)
            adv_text = controller.generate_from_stage(utility_small, args.stage, adv_feats.detach(), ctx)
            hyps_clean.extend(clean_text)
            hyps_adv.extend(adv_text)
            refs.extend(utility_small["targets"])

        for h in heads:
            true = batch_small[h]
            valid = true != IGNORE_LABEL
            if valid.any():
                per_true[h].extend(true[valid].tolist())
                per_clean[h].extend(clean[h].detach().cpu()[valid].tolist())
                per_adv[h].extend(adv[h].detach().cpu()[valid].tolist())

    per_head = {}
    for h in heads:
        c = compute_metrics(np.array(per_true[h]), np.array(per_clean[h]))
        a = compute_metrics(np.array(per_true[h]), np.array(per_adv[h]))
        per_head[h] = {
            "clean_accuracy": c["accuracy"],
            "attacked_accuracy": a["accuracy"],
            "clean_macro_f1": c["macro_f1"],
            "attacked_macro_f1": a["macro_f1"],
            "absolute_acc_drop": c["accuracy"] - a["accuracy"],
        }

    utility = None
    if utility_loader is not None:
        utility = {
            "clean": _compute_wer_summary(refs, hyps_clean),
            "attacked": _compute_wer_summary(refs, hyps_adv),
        }
        utility["delta_mean_wer"] = utility["attacked"]["mean_wer"] - utility["clean"]["mean_wer"]

    return {
        "stage": args.stage,
        "attack_target": args.attack_target,
        "attack_method": args.attack_method,
        "smsr": float(total_success / max(total_count, 1)),
        "per_head": per_head,
        "utility": utility,
    }


def parse_args():
    p = argparse.ArgumentParser(description="Stage-conditional SAM control for SLAM-LLM.")
    p.add_argument("--metadata_csv", required=True, help="CSV with audio_path/source, split, transcript/target, and attribute labels.")
    p.add_argument("--output_dir", required=True)
    p.add_argument("--heads", nargs="+", default=DEFAULT_HEADS)
    p.add_argument("--train_split", default="train")
    p.add_argument("--dev_split", default="dev")
    p.add_argument("--test_split", default="test")
    p.add_argument("--stage", choices=["encoder", "projector", "llm"], default="projector")
    p.add_argument("--prompt", default=None)
    p.add_argument("--batch_size", type=int, default=4)
    p.add_argument("--num_workers", type=int, default=0)
    p.add_argument("--epochs", type=int, default=5)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--dropout", type=float, default=0.2)
    p.add_argument("--grad_clip", type=float, default=1.0)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")

    p.add_argument("--encoder_name", default="whisper")
    p.add_argument("--encoder_path", default="large-v3")
    p.add_argument("--encoder_dim", type=int, default=1280)
    p.add_argument("--encoder_projector", default="linear", choices=["linear", "cov1d-linear", "q-former"])
    p.add_argument("--encoder_projector_ds_rate", type=int, default=5)
    p.add_argument("--llm_name", required=True)
    p.add_argument("--llm_path", required=True)
    p.add_argument("--llm_dim", type=int, default=4096)
    p.add_argument("--qformer_layers", type=int, default=2)
    p.add_argument("--ckpt_path", default=None)
    p.add_argument("--load_meusli_lora", action="store_true", default=True)
    p.add_argument("--disable_meusli_lora", action="store_false", dest="load_meusli_lora")
    p.add_argument("--meusli_lora_r", type=int, default=8)
    p.add_argument("--meusli_lora_alpha", type=int, default=32)
    p.add_argument("--meusli_lora_dropout", type=float, default=0.05)
    p.add_argument("--meusli_lora_target_modules", nargs="+", default=["q_proj", "v_proj"])
    p.add_argument("--mel_size", type=int, default=128)
    p.add_argument("--probe_input_dim", type=int, default=4096)
    p.add_argument("--probe_type", choices=["linear", "mlp", "attn_mlp"], default="linear")
    p.add_argument("--probe_hidden_dim", type=int, default=None)
    p.add_argument("--probe_num_layers", type=int, default=2)
    p.add_argument("--max_new_tokens", type=int, default=200)
    p.add_argument("--num_beams", type=int, default=4)
    p.add_argument("--cache_stage_features", action="store_true", help="Cache extracted stage representations for train/dev/test probe work.")
    p.add_argument("--overwrite_stage_cache", action="store_true")
    p.add_argument("--subset_head", default=None)
    p.add_argument("--subset_classes", type=int, default=None)
    p.add_argument("--max_train_rows", type=int, default=None)
    p.add_argument("--max_dev_rows", type=int, default=None)
    p.add_argument("--max_test_rows", type=int, default=None)
    p.add_argument("--shuffle_train_labels_head", default=None, help="Shuffle training labels for one head only; dev/test labels remain unchanged.")
    p.add_argument("--shuffle_train_labels_seed", type=int, default=42)

    p.add_argument("--attack_eval", action="store_true")
    p.add_argument("--attack_target", default="speaker_id")
    p.add_argument("--attack_method", choices=["fgsm", "pgd"], default="pgd")
    p.add_argument("--attack_eps", type=float, default=0.08)
    p.add_argument("--attack_alpha", type=float, default=0.008)
    p.add_argument("--attack_steps", type=int, default=10)
    p.add_argument("--attack_lam", type=float, default=1.0)
    p.add_argument("--attack_preserve_mode", choices=["mean", "sum"], default="mean")
    p.add_argument("--relaxed_min_preserved", type=int, default=None)
    p.add_argument("--skip_utility_eval", action="store_true")
    return p.parse_args()


def main():
    args = parse_args()
    Path(args.output_dir).mkdir(parents=True, exist_ok=True)
    set_seed(args.seed)

    df = pd.read_csv(args.metadata_csv)
    required = ["split"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required metadata columns: {missing}")

    train_df, dev_df, test_df = _split_df(df, args.train_split, args.dev_split, args.test_split)
    train_df, dev_df, test_df = _apply_subset_policy(
        train_df,
        dev_df,
        test_df,
        args.subset_head,
        args.subset_classes,
        args.max_train_rows,
        args.max_dev_rows,
        args.max_test_rows,
    )
    if args.shuffle_train_labels_head is not None:
        train_df = _shuffle_train_labels(train_df, args.shuffle_train_labels_head, args.shuffle_train_labels_seed)
    label_enc = LabelEncoderDict()
    heads = label_enc.fit(train_df, args.heads)
    label_enc.save(Path(args.output_dir) / "label_encoders.json")
    if len(heads) == 0:
        raise ValueError("No active heads with training labels.")

    controller = StageSAMController(args)
    train_ds = StageASRAttrDataset(train_df, controller.tokenizer, label_enc, heads, args.prompt, args.mel_size)
    dev_ds = StageASRAttrDataset(dev_df, controller.tokenizer, label_enc, heads, args.prompt, args.mel_size)
    test_ds = StageASRAttrDataset(test_df, controller.tokenizer, label_enc, heads, args.prompt, args.mel_size)
    test_util_ds = None if args.skip_utility_eval else StageASRAttrDataset(test_df, controller.tokenizer, label_enc, heads, args.prompt, args.mel_size, inference_mode=True)
    train_audio_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers, collate_fn=train_ds.collate)
    dev_audio_loader = DataLoader(dev_ds, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers, collate_fn=dev_ds.collate)
    test_audio_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers, collate_fn=test_ds.collate)
    test_utility_loader = None if test_util_ds is None else DataLoader(test_util_ds, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers, collate_fn=test_util_ds.collate)

    if args.cache_stage_features:
        train_cache = materialize_stage_cache(args, controller, DataLoader(train_ds, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers, collate_fn=train_ds.collate), heads, "train")
        dev_cache = materialize_stage_cache(args, controller, dev_audio_loader, heads, "dev")
        test_cache = materialize_stage_cache(args, controller, test_audio_loader, heads, "test")
        train_loader = DataLoader(CachedStageDataset(train_cache, heads), batch_size=args.batch_size, shuffle=True, num_workers=0, collate_fn=collate_cached_stage)
        dev_loader = DataLoader(CachedStageDataset(dev_cache, heads), batch_size=args.batch_size, shuffle=False, num_workers=0, collate_fn=collate_cached_stage)
        test_clean_loader = DataLoader(CachedStageDataset(test_cache, heads), batch_size=args.batch_size, shuffle=False, num_workers=0, collate_fn=collate_cached_stage)
    else:
        train_loader = train_audio_loader
        dev_loader = dev_audio_loader
        test_clean_loader = test_audio_loader

    head_dims = {h: label_enc.num_classes(h) for h in heads}
    probe = MultiHeadProbe(
        in_dim=args.probe_input_dim,
        head_dims=head_dims,
        dropout=args.dropout,
        probe_type=args.probe_type,
        hidden_dim=args.probe_hidden_dim,
        num_layers=args.probe_num_layers,
    ).to(args.device)
    crit = MultiTaskCriterion({h: 1.0 for h in heads})
    probe = train_probe(args, controller, probe, crit, train_loader, dev_loader, heads)

    clean = eval_clean(args, controller, probe, test_clean_loader, heads)
    with open(Path(args.output_dir) / "clean_metrics.json", "w", encoding="utf-8") as f:
        json.dump({"stage": args.stage, "metrics": clean}, f, indent=2)
    print(json.dumps({"stage": args.stage, "clean": clean}, indent=2))

    if args.attack_eval:
        result = eval_attack(args, controller, probe, test_audio_loader, test_utility_loader, heads)
        with open(Path(args.output_dir) / f"attack_{args.attack_method}_{args.attack_target}.json", "w", encoding="utf-8") as f:
            json.dump(result, f, indent=2)
        print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
